//! One explicit runtime description shared by both sandbox arms
//! (`runs/challenges/runtime.py`), and the challenge run the reflection stage calls.
//!
//! The runtime document (settings' `SMOLMACHINES_RUNTIME`, see smol-runtime.example.json)
//! names the workspace, a content-addressed image, the timeout, network, guest environment
//! overrides, runtime files copied in, extra host variables to pass, the image's executables,
//! and each sandbox's memory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use monopole_eval::judges::review::ChatClient;
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;

use super::contracts::{
    BARE_EXECUTABLE, ChallengeResult, SetupMode, TaskMaterialPlan, content_digest,
};
use super::environment::{self, CapturedEnvironment, RuntimeFile, VersionReader};
use super::inference::{ResolveRevision, Rubric};
use super::preparation::{Fetcher, prepare_task_context};
use super::service::{Challenge, PairRunner, PreparedPair, run_challenge};
use super::workspace::{Materialize, WorkspaceSnapshot, capture_workspace, materialize_arms};
use super::{Failure, ces_record};

/// Host variables every arm gets when set: shell basics and the harnesses' API keys.
const BASE_ENVIRONMENT: [&str; 6] = ["PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ"];
const HARNESS_CREDENTIALS: [&str; 3] = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "WANDB_API_KEY"];
static IMAGE_DIGEST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^sha256:[0-9a-f]{64}$").unwrap());

fn schema_version() -> String {
    "1".into()
}

fn private_mode() -> u32 {
    0o600
}

fn default_memory() -> u64 {
    // Smol's default is about 232 MiB, too little for an agent, which was killed with exit
    // code 137 about a minute into each arm.
    4096
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeFileSource {
    pub source: PathBuf,
    pub target: String,
    #[serde(default = "private_mode")]
    pub mode: u32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxRuntime {
    #[serde(default = "schema_version")]
    pub schema_version: String,
    pub workspace_root: PathBuf,
    pub image: String,
    pub image_digest: String,
    pub timeout_seconds: i64,
    pub network_enabled: bool,
    pub environment_overrides: BTreeMap<String, String>,
    #[serde(default)]
    pub runtime_files: Vec<RuntimeFileSource>,
    /// Host variables beyond the defaults that arms need, named explicitly.
    #[serde(default)]
    pub passthrough_environment: Vec<String>,
    /// The executables the image provides. When listed, tasks may require only these.
    #[serde(default)]
    pub executables: Vec<String>,
    #[serde(default = "default_memory")]
    pub memory_mib: u64,
}

fn expand(path: &Path) -> PathBuf {
    crate::state::expand_user(&path.to_string_lossy())
}

impl SandboxRuntime {
    /// Checks the document and resolves its paths (`SandboxRuntime` validation).
    pub fn validate(mut self) -> Result<SandboxRuntime, String> {
        if self.schema_version != "1" {
            return Err("schema_version must be 1".into());
        }
        if self.timeout_seconds < 1 {
            return Err("timeout_seconds must be at least 1".into());
        }
        if self.memory_mib < 256 {
            return Err("memory_mib must be at least 256".into());
        }
        let root = expand(&self.workspace_root);
        if !root.is_dir() {
            return Err("workspace_root must be an existing directory".into());
        }
        self.workspace_root = root.canonicalize().map_err(|e| e.to_string())?;
        if !IMAGE_DIGEST.is_match(&self.image_digest) {
            return Err("image_digest must be a complete sha256 digest".into());
        }
        let local = expand(Path::new(&self.image));
        if local.is_file() {
            let local = local.canonicalize().map_err(|e| e.to_string())?;
            let bytes = std::fs::read(&local).map_err(|e| e.to_string())?;
            if content_digest(&bytes) != self.image_digest {
                return Err("local Smol image does not match image_digest".into());
            }
            self.image = local.to_string_lossy().into_owned();
        } else if !self.image.contains(&format!("@{}", self.image_digest)) {
            return Err("image must be a content-addressed OCI reference or local file".into());
        }
        let overrides = &self.environment_overrides;
        if overrides.is_empty() || overrides.keys().any(|k| k.trim().is_empty()) {
            return Err("environment_overrides must contain nonblank names".into());
        }
        if !overrides.contains_key("HOME") {
            return Err("environment_overrides must define guest HOME".into());
        }
        if overrides.get("PWD").map(String::as_str) != Some("/workspace") {
            return Err("environment_overrides must set PWD to /workspace".into());
        }
        for file in &mut self.runtime_files {
            let source = expand(&file.source);
            if !source.is_absolute() {
                return Err("runtime file source must be an absolute host path".into());
            }
            if source.is_symlink() || !source.is_file() {
                return Err(format!(
                    "runtime file source {} must be an existing non-symlink file",
                    source.display()
                ));
            }
            file.source = source.canonicalize().map_err(|e| e.to_string())?;
            RuntimeFile::new(&file.target, Vec::new(), file.mode)?;
        }
        let targets: Vec<&str> = self
            .runtime_files
            .iter()
            .map(|f| f.target.as_str())
            .collect();
        if targets
            .iter()
            .enumerate()
            .any(|(i, t)| targets[..i].contains(t))
        {
            return Err("runtime file targets must be unique".into());
        }
        let names = &self.executables;
        if names
            .iter()
            .enumerate()
            .any(|(i, n)| names[..i].contains(n) || !BARE_EXECUTABLE.is_match(n))
        {
            return Err("executables must be unique bare executable names".into());
        }
        Ok(self)
    }

    /// The host variables an arm may see, then the guest overrides. Only shell basics, the
    /// harnesses' API keys, and names the runtime declares reach the guest, so other host
    /// secrets stay out of a machine where an agent runs, possibly with network access.
    pub fn environment(&self, parent: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        let names = BASE_ENVIRONMENT
            .iter()
            .chain(&HARNESS_CREDENTIALS)
            .copied()
            .chain(self.passthrough_environment.iter().map(String::as_str));
        let mut values: BTreeMap<String, String> = names
            .filter_map(|name| parent.get(name).map(|v| (name.to_string(), v.clone())))
            .collect();
        values.extend(self.environment_overrides.clone());
        values
    }

    pub fn capture_files(&self) -> Result<Vec<RuntimeFile>, String> {
        self.runtime_files
            .iter()
            .map(|f| {
                let content =
                    std::fs::read(&f.source).map_err(|e| format!("{}: {e}", f.source.display()))?;
                RuntimeFile::new(&f.target, content, f.mode)
            })
            .collect()
    }

    pub fn guest_home(&self) -> &str {
        &self.environment_overrides["HOME"]
    }
}

/// `load_sandbox_runtime`.
pub fn load(path: &str) -> Result<SandboxRuntime, String> {
    let path = crate::state::expand_user(path);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let runtime: SandboxRuntime =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    runtime.validate()
}

/// The rubrics a run's effective configuration pins, as the challenge judges read them.
pub fn configured_rubrics(config: &Value) -> Result<Vec<Rubric>, String> {
    config["rubrics"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|descriptor| {
            let id = descriptor["id"].as_str().unwrap_or_default();
            let rubric = monopole_eval::judges::sliding::current_rubric(id)
                .ok_or_else(|| format!("unknown configured challenge rubric: {id}"))?;
            Ok(Rubric {
                scorer_name: id.into(),
                description: rubric.description.clone(),
                system_prompt: rubric.system_prompt.clone(),
            })
        })
        .collect()
}

/// The platform pieces a challenge runs on; tests replace each with a fake.
pub struct Platform<'a> {
    pub runtime: &'a SandboxRuntime,
    pub runner: &'a dyn PairRunner,
    pub version_reader: VersionReader<'a>,
    pub fetch: Fetcher<'a>,
    pub resolve_revision: ResolveRevision<'a>,
    pub host_env: &'a BTreeMap<String, String>,
    pub host_home: &'a Path,
    /// Records a decided challenge in CES; None skips the record.
    pub sink: Option<&'a dyn ces_record::Sink>,
}

/// What the reflection stage hands a challenge.
pub struct Request<'a> {
    pub baseline: &'a Value,
    pub candidate_id: &'a str,
    pub candidate: &'a Value,
    pub coaching_text: &'a str,
    pub config: &'a Value,
    pub cohort: &'a Value,
    pub resolve: &'a (dyn Fn(&str) -> Result<PathBuf, String> + Sync),
    pub author_client: &'a dyn ChatClient,
    pub judge_clients: &'a [&'a dyn ChatClient],
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
}

/// `create_challenge_runner(...)(...)`: captures the workspace, builds the arms, and runs the
/// challenge, preparing each material plan's workspace and arms before the task is authored.
pub fn run(platform: &Platform, request: &Request) -> Result<ChallengeResult, Failure> {
    let runtime = platform.runtime;
    let frozen = capture_workspace(&runtime.workspace_root)?;
    let materialize = |snapshot: &WorkspaceSnapshot, verify: bool| {
        materialize_arms(
            snapshot,
            &Materialize {
                baseline: request.baseline,
                candidate: request.candidate,
                workspace_root: &runtime.workspace_root,
                resolve: request.resolve,
                host_home: platform.host_home,
                guest_home: runtime.guest_home(),
                verify_baseline: verify,
            },
        )
    };
    let arms = materialize(&frozen, true)?;
    let env = runtime.environment(platform.host_env);
    let files = runtime.capture_files()?;
    let capture = |digest: &str| -> Result<CapturedEnvironment, String> {
        environment::capture(&environment::Inputs {
            cohort: request.cohort,
            workspace_digest: digest,
            image: &runtime.image,
            image_digest: &runtime.image_digest,
            timeout_seconds: runtime.timeout_seconds,
            runtime_env: &env,
            runtime_files: &files,
            network_enabled: runtime.network_enabled,
            version_reader: platform.version_reader,
        })
    };
    let captured = capture(&frozen.digest)?;
    let prepare = |plan: &TaskMaterialPlan| -> Result<PreparedPair, String> {
        let context = prepare_task_context(&arms.authoring, &plan.materials, platform.fetch)?;
        let prepared = match plan.setup_mode {
            SetupMode::PreparedWorkspace => context.clone(),
            SetupMode::AgentBootstrap => arms.authoring.clone(),
        };
        Ok(PreparedPair {
            authoring: context,
            arms: materialize(&prepared, false)?,
            environment: capture(&prepared.digest)?,
        })
    };
    let rubrics = configured_rubrics(request.config)?;
    let judges: Vec<Value> = request.config["models"]["challenge_judges"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let result = run_challenge(&Challenge {
        candidate_id: request.candidate_id,
        coaching_digest: request.coaching_text,
        authoring: &arms.authoring,
        arms: &arms,
        environment: &captured,
        author: &request.config["models"]["proposal_evaluator"],
        judges: &judges,
        rubrics: &rubrics,
        author_client: request.author_client,
        judge_clients: request.judge_clients,
        runner: platform.runner,
        prepare_pair: Some(&prepare),
        resolve_revision: platform.resolve_revision,
        cancelled: request.cancelled,
        sandbox_executables: &runtime.executables,
    })?;
    Ok(match platform.sink {
        Some(sink) => ces_record::record_safely(result, sink),
        None => result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::challenges::contracts::ChallengeStatus;
    use crate::challenges::inference::tests::{
        Scripted, author, plan_answer, task_answer, verdict_answer,
    };
    use crate::challenges::service::tests::{FakeRunner, panel};
    use crate::challenges::workspace::WorkspaceFile;
    use crate::challenges::workspace::tests::{bundles, resolver, workspace};
    use serde_json::json;
    use std::sync::Mutex;

    fn document(root: &Path) -> Value {
        json!({
            "workspace_root": root,
            "image": format!("ghcr.io/x/runtime@sha256:{}", "a".repeat(64)),
            "image_digest": format!("sha256:{}", "a".repeat(64)),
            "timeout_seconds": 60,
            "network_enabled": true,
            "environment_overrides": {"HOME": "/root", "PWD": "/workspace"},
        })
    }

    fn parse(value: Value) -> Result<SandboxRuntime, String> {
        serde_json::from_value::<SandboxRuntime>(value)
            .map_err(|e| e.to_string())?
            .validate()
    }

    #[test]
    fn passes_only_allowed_host_variables_then_guest_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let mut value = document(dir.path());
        value["passthrough_environment"] = json!(["EXTRA"]);
        let runtime = parse(value).unwrap();
        let host: BTreeMap<String, String> = [
            ("PATH", "/bin"),
            ("GITHUB_TOKEN", "no"),
            ("OPENAI_API_KEY", "k"),
            ("EXTRA", "e"),
            ("HOME", "/Users/me"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .into();
        let env = runtime.environment(&host);
        let names: Vec<&str> = env.keys().map(String::as_str).collect();
        assert_eq!(names, ["EXTRA", "HOME", "OPENAI_API_KEY", "PATH", "PWD"]);
        assert_eq!(env["HOME"], "/root");
        assert_eq!(runtime.memory_mib, 4096);
    }

    #[test]
    fn the_document_is_closed_and_requires_guest_environment_and_digests() {
        let dir = tempfile::tempdir().unwrap();
        let cases: Vec<(&str, Value, &str)> = vec![
            ("extra", json!("x"), "unknown field"),
            ("environment_overrides", json!({"HOME": "/root"}), "PWD"),
            (
                "environment_overrides",
                json!({"PWD": "/workspace"}),
                "HOME",
            ),
            ("image_digest", json!("sha256:short"), "complete sha256"),
            (
                "image",
                json!("ghcr.io/x/runtime:latest"),
                "content-addressed",
            ),
            (
                "workspace_root",
                json!("/does/not/exist"),
                "existing directory",
            ),
            ("executables", json!(["python", "python"]), "unique bare"),
            ("memory_mib", json!(128), "at least 256"),
        ];
        for (field, value, message) in cases {
            let mut doc = document(dir.path());
            doc[field] = value;
            let error = parse(doc).unwrap_err();
            assert!(error.contains(message), "{field}: {error}");
        }
    }

    #[test]
    fn accepts_a_digest_verified_local_image_and_captures_runtime_files() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("agent.smolmachine");
        std::fs::write(&image, b"image bytes").unwrap();
        let config = dir.path().join("config.toml");
        std::fs::write(&config, b"model = 'x'").unwrap();
        let mut doc = document(dir.path());
        doc["image"] = json!(image);
        doc["image_digest"] = json!(content_digest(b"image bytes"));
        doc["runtime_files"] = json!([{"source": config, "target": "/root/.codex/config.toml"}]);
        let runtime = parse(doc.clone()).unwrap();
        let files = runtime.capture_files().unwrap();
        assert_eq!(
            (
                files[0].path.as_str(),
                files[0].content.as_slice(),
                files[0].mode
            ),
            ("/root/.codex/config.toml", &b"model = 'x'"[..], 0o600)
        );
        doc["image_digest"] = json!(format!("sha256:{}", "b".repeat(64)));
        assert!(parse(doc.clone()).unwrap_err().contains("does not match"));
        doc["image_digest"] = json!(content_digest(b"image bytes"));
        doc["runtime_files"] = json!([{"source": config, "target": "/workspace/x"}]);
        assert!(
            parse(doc.clone())
                .unwrap_err()
                .contains("outside /workspace")
        );
        doc["runtime_files"] = json!([{"source": dir.path().join("missing"), "target": "/root/x"}]);
        assert!(
            parse(doc)
                .unwrap_err()
                .contains("must be an existing non-symlink file")
        );
    }

    #[test]
    fn a_challenge_prepares_public_material_once_before_forking_arms_and_records_it() {
        let dir = tempfile::tempdir().unwrap();
        let root = workspace(dir.path());
        let runtime = parse(document(&root)).unwrap();
        let fetched = Mutex::new(0);
        let fetch = |_: &crate::challenges::contracts::TaskMaterial| {
            *fetched.lock().unwrap() += 1;
            WorkspaceSnapshot::new(vec![
                WorkspaceFile::new("src/lib.py", b"lib\n".to_vec(), 0o644).unwrap(),
            ])
        };
        let runner = FakeRunner::ok();
        let host = BTreeMap::from([("PATH".to_string(), "/bin".to_string())]);
        struct NoSink;
        impl ces_record::Sink for NoSink {
            fn log_transcript(
                &self,
                _: crate::challenges::contracts::Harness,
                _: &str,
            ) -> Result<String, String> {
                Err("no adapter".into())
            }
            fn create_comparison(
                &self,
                _: &[(&str, &str)],
                _: &str,
                _: Value,
            ) -> Result<String, String> {
                unreachable!()
            }
            fn write_verdict(
                &self,
                _: &str,
                _: &str,
                _: monopole_ces::score::Score,
            ) -> Result<String, String> {
                unreachable!()
            }
        }
        let platform = Platform {
            runtime: &runtime,
            runner: &runner,
            version_reader: &|_| Ok("codex-cli 0.144.1".into()),
            fetch: &fetch,
            resolve_revision: &|_| Ok("a".repeat(40)),
            host_env: &host,
            host_home: dir.path(),
            sink: Some(&NoSink),
        };
        let (baseline, candidate) = bundles();
        let resolve = resolver(&root);
        let author_client = Scripted::new(vec![
            plan_answer("https://github.com/a/b.git"),
            task_answer("task/src/lib.py", "python"),
        ]);
        let judge = Scripted::new(vec![verdict_answer("tie", 0.5, 0.5)]);
        let judges: Vec<&dyn ChatClient> = vec![&judge];
        let mut evaluator = author();
        evaluator["id"] = json!("evaluator");
        let config = json!({
            "rubrics": [{"id": "judge.verification"}, {"id": "judge.tool_choice"}],
            "models": {"proposal_evaluator": evaluator, "challenge_judges": panel(1)},
        });
        let cohort = json!({"turns": [{"model": "gpt-5.6-sol", "model_family": "openai", "effort_level": null}]});
        let mut answer = verdict_answer("tie", 0.5, 0.5);
        answer["rubrics"][0]["rubric_id"] = json!("judge.tool_choice");
        *judge.answers.lock().unwrap() = vec![answer];
        let result = run(
            &platform,
            &Request {
                baseline: &baseline,
                candidate_id: "candidate-1",
                candidate: &candidate,
                coaching_text: "# Coaching Digest",
                config: &config,
                cohort: &cohort,
                resolve: &resolve,
                author_client: &author_client,
                judge_clients: &judges,
                cancelled: &|| false,
            },
        )
        .unwrap();
        assert_eq!(
            result.status,
            ChallengeStatus::Complete,
            "{:?}",
            result.reason
        );
        assert_eq!(*fetched.lock().unwrap(), 1);
        assert_eq!(result.ces_record, None);
        let task = result.task.unwrap();
        assert_eq!(task.workspace_digest, result.execution.workspace_digest);
        let sent: Value =
            serde_json::from_str(&author_client.calls.lock().unwrap()[1][1].content).unwrap();
        let manifest = sent["workspace_manifest"].as_array().unwrap();
        assert!(
            manifest.contains(&json!("task/src/lib.py")) && !manifest.contains(&json!("AGENTS.md"))
        );
    }

    #[test]
    fn unknown_configured_rubrics_are_refused() {
        let error = configured_rubrics(&json!({"rubrics": [{"id": "judge.nope"}]})).unwrap_err();
        assert_eq!(error, "unknown configured challenge rubric: judge.nope");
    }
}
