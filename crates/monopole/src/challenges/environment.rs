//! One exact, secret-safe execution identity for both comparison arms
//! (`runs/challenges/environment.py`): the evaluated model's harness and its pinned version,
//! the command, image, and timeout, and digests of every runtime value, never the values.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::Value;

use super::contracts::{Contract, ExecutionIdentity, Harness, NamedDigest, content_digest};

pub type Result<T> = std::result::Result<T, String>;

/// One file placed in a sandbox outside `/workspace`, such as a harness's config or a managed
/// instruction file under the guest home.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeFile {
    pub path: String,
    pub content: Vec<u8>,
    pub mode: u32,
}

impl RuntimeFile {
    pub fn new(path: &str, content: Vec<u8>, mode: u32) -> Result<RuntimeFile> {
        if !path.starts_with('/') || path.split('/').any(|part| part == "..") {
            return Err("runtime file target must be an absolute guest path".into());
        }
        let parts: Vec<&str> = path
            .split('/')
            .filter(|p| !p.is_empty() && *p != ".")
            .collect();
        if parts.first() == Some(&"workspace") {
            return Err("runtime files must remain outside /workspace".into());
        }
        if mode > 0o777 {
            return Err("runtime file mode must be a Unix permission mode".into());
        }
        Ok(RuntimeFile {
            path: path.into(),
            content,
            mode,
        })
    }

    pub fn digest(&self) -> String {
        content_digest(&self.content)
    }
}

/// Files sorted by path, refusing two at one path.
pub fn sorted_unique(mut files: Vec<RuntimeFile>, what: &str) -> Result<Vec<RuntimeFile>> {
    files.sort_by(|a, b| a.path.cmp(&b.path));
    if files.windows(2).any(|pair| pair[0].path == pair[1].path) {
        return Err(format!("{what} must be unique"));
    }
    Ok(files)
}

/// The identity both arms share, with the runtime values and files it digests.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedEnvironment {
    pub identity: ExecutionIdentity,
    pub runtime_env: BTreeMap<String, String>,
    pub runtime_files: Vec<RuntimeFile>,
}

/// Reads a harness's version: `<harness> --version`'s output.
pub type VersionReader<'a> = &'a (dyn Fn(&[&str]) -> Result<String> + Sync);

/// `<harness> --version` on the host, within 15 s.
pub fn read_version(command: &[&str]) -> Result<String> {
    let output = super::process::run(command, None, None, Duration::from_secs(15))
        .map_err(|error| format!("{} --version failed: {error}", command[0]))?;
    if output.code != Some(0) {
        return Err(format!(
            "{} --version exited {}",
            command[0],
            output.code.map_or("by a signal".into(), |c| c.to_string())
        ));
    }
    Ok(output.stdout.trim().to_string())
}

/// The harness command template, with `{task}` where the task text goes.
pub fn command(harness: Harness, model: &str, effort: Option<&str>, network: bool) -> Vec<String> {
    let mut command: Vec<String> = Vec::new();
    let mut push = |items: &[&str]| command.extend(items.iter().map(|s| s.to_string()));
    match harness {
        Harness::Codex => {
            push(&["codex"]);
            if network {
                push(&["--search"]);
            }
            push(&["exec", "--model", model]);
            if let Some(effort) = effort {
                push(&["-c", &format!("model_reasoning_effort=\"{effort}\"")]);
            }
            push(&[
                "--sandbox",
                "workspace-write",
                "--skip-git-repo-check",
                "--json",
                "{task}",
            ]);
        }
        Harness::Claude => {
            push(&["claude", "--print", "--model", model]);
            if let Some(effort) = effort {
                push(&["--effort", effort]);
            }
            // Claude Code refuses stream-json output in --print mode without --verbose.
            push(&["--output-format", "stream-json", "--verbose", "{task}"]);
        }
    }
    command
}

fn one_value(turns: &[Value], field: &str, label: &str) -> Result<Value> {
    let mut values: Vec<&Value> = Vec::new();
    for turn in turns {
        let value = turn.get(field).unwrap_or(&Value::Null);
        if !values.contains(&value) {
            values.push(value);
        }
    }
    if values.len() != 1 {
        return Err(format!("paired verification requires one {label}"));
    }
    Ok(values[0].clone())
}

/// What the identity is captured from.
pub struct Inputs<'a> {
    pub cohort: &'a Value,
    pub workspace_digest: &'a str,
    pub image: &'a str,
    pub image_digest: &'a str,
    pub timeout_seconds: i64,
    pub runtime_env: &'a BTreeMap<String, String>,
    pub runtime_files: &'a [RuntimeFile],
    pub network_enabled: bool,
    pub version_reader: VersionReader<'a>,
}

/// `capture_execution_environment`: the pinned cohort's one evaluated model, family, and
/// effort, its harness's host version, and digests of every runtime value and file.
pub fn capture(inputs: &Inputs) -> Result<CapturedEnvironment> {
    let turns = match inputs.cohort.get("turns") {
        Some(Value::Array(turns)) if !turns.is_empty() && turns.iter().all(Value::is_object) => {
            turns
        }
        _ => return Err("pinned cohort must contain turn execution identities".into()),
    };
    let model = match one_value(turns, "model", "evaluated model")? {
        Value::String(model) if !model.trim().is_empty() => model,
        _ => return Err("paired verification requires one nonblank evaluated model".into()),
    };
    let family = one_value(turns, "model_family", "evaluated model family")?;
    let harness = match family.as_str() {
        Some("openai") => Harness::Codex,
        Some("anthropic") => Harness::Claude,
        _ => {
            let shown = match &family {
                Value::String(text) => text.clone(),
                Value::Null => "None".into(),
                other => other.to_string(),
            };
            return Err(format!("unsupported evaluated model family: {shown}"));
        }
    };
    let effort = match one_value(turns, "effort_level", "effort level")? {
        Value::Null => None,
        Value::String(effort) if !effort.trim().is_empty() => Some(effort),
        _ => return Err("effort level must be nonblank when present".into()),
    };
    let version = (inputs.version_reader)(&[harness.name(), "--version"])?;
    if version.trim().is_empty() {
        return Err(format!("{} version could not be resolved", harness.name()));
    }
    if inputs.runtime_env.keys().any(|name| name.is_empty()) {
        return Err("runtime environment names must be nonblank strings".into());
    }
    let environment = inputs
        .runtime_env
        .iter()
        .map(|(name, value)| NamedDigest {
            name: name.clone(),
            digest: content_digest(value.as_bytes()),
        })
        .collect();
    let files = sorted_unique(inputs.runtime_files.to_vec(), "runtime file targets")?;
    let runtime_files = files
        .iter()
        .map(|file| NamedDigest {
            name: file.path.clone(),
            digest: file.digest(),
        })
        .collect();
    let identity = ExecutionIdentity {
        schema_version: "1".into(),
        execution_id: super::contracts::PENDING.into(),
        command: command(harness, &model, effort.as_deref(), inputs.network_enabled),
        model,
        model_family: family.as_str().unwrap_or_default().into(),
        harness,
        harness_version: version.trim().into(),
        effort,
        image: inputs.image.into(),
        image_digest: inputs.image_digest.into(),
        timeout_seconds: inputs.timeout_seconds,
        network_enabled: inputs.network_enabled,
        environment,
        runtime_files,
        workspace_digest: inputs.workspace_digest.into(),
    }
    .seal()?;
    Ok(CapturedEnvironment {
        identity,
        runtime_env: inputs.runtime_env.clone(),
        runtime_files: files,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    fn turn(model: &str, effort: Option<&str>) -> Value {
        let family = if model.starts_with("gpt") {
            "openai"
        } else {
            "anthropic"
        };
        json!({"model": model, "model_family": family, "effort_level": effort})
    }

    pub fn capture_with(
        turns: Vec<Value>,
        env: &[(&str, &str)],
        files: &[RuntimeFile],
        network: bool,
        version: &str,
    ) -> Result<CapturedEnvironment> {
        let cohort = json!({"turns": turns});
        let env: BTreeMap<String, String> = env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let version = version.to_string();
        let reader = move |argv: &[&str]| -> Result<String> {
            Ok(if argv[1] == "--version" {
                version.clone()
            } else {
                String::new()
            })
        };
        capture(&Inputs {
            cohort: &cohort,
            workspace_digest: "sha256:workspace",
            image: "agent-runtime:codex-0.144.1",
            image_digest: &format!("sha256:{}", "a".repeat(64)),
            timeout_seconds: 1800,
            runtime_env: &env,
            runtime_files: files,
            network_enabled: network,
            version_reader: &reader,
        })
    }

    #[test]
    fn pins_the_exact_harness_and_hashes_all_values() {
        let file =
            RuntimeFile::new("/root/.codex/config.toml", b"secret config".to_vec(), 0o600).unwrap();
        let captured = capture_with(
            vec![
                turn("gpt-5.6-sol", Some("high")),
                turn("gpt-5.6-sol", Some("high")),
            ],
            &[("TOKEN", "super-secret"), ("PATH", "/usr/bin")],
            &[file],
            true,
            "codex-cli 0.144.1\n",
        )
        .unwrap();
        let identity = &captured.identity;
        assert_eq!(identity.harness, Harness::Codex);
        assert_eq!(identity.harness_version, "codex-cli 0.144.1");
        assert_eq!(
            identity.command,
            [
                "codex",
                "--search",
                "exec",
                "--model",
                "gpt-5.6-sol",
                "-c",
                "model_reasoning_effort=\"high\"",
                "--sandbox",
                "workspace-write",
                "--skip-git-repo-check",
                "--json",
                "{task}"
            ]
        );
        let names: Vec<&str> = identity
            .environment
            .iter()
            .map(|d| d.name.as_str())
            .collect();
        assert_eq!(names, ["PATH", "TOKEN"]);
        assert_eq!(identity.runtime_files[0].name, "/root/.codex/config.toml");
        let serialized = identity.to_value().to_string();
        assert!(!serialized.contains("super-secret") && !serialized.contains("secret config"));
        assert_eq!(captured.runtime_env["TOKEN"], "super-secret");
    }

    #[test]
    fn disables_codex_search_without_network() {
        let captured = capture_with(
            vec![turn("gpt-5.6-sol", Some("high"))],
            &[("PATH", "/usr/bin")],
            &[],
            false,
            "codex-cli 0.144.1",
        )
        .unwrap();
        assert!(!captured.identity.command.contains(&"--search".to_string()));
    }

    #[test]
    fn rejects_mixed_models_efforts_families_and_missing_versions() {
        let error = |turns, version| capture_with(turns, &[], &[], true, version).unwrap_err();
        assert!(
            error(
                vec![
                    turn("gpt-5.6-sol", Some("high")),
                    turn("claude-sonnet-5", Some("high"))
                ],
                "v"
            )
            .contains("one evaluated model")
        );
        assert!(
            error(
                vec![
                    turn("gpt-5.6-sol", Some("high")),
                    turn("gpt-5.6-sol", Some("medium"))
                ],
                "v"
            )
            .contains("one effort level")
        );
        assert!(
            error(
                vec![json!({"model": "llama", "model_family": "meta", "effort_level": null})],
                "v"
            )
            .contains("unsupported evaluated model family: meta")
        );
        assert!(error(vec![turn("gpt-5.6-sol", None)], "").contains("version"));
    }

    #[test]
    fn a_claude_arm_asks_for_the_verbose_output_stream_json_requires() {
        let command = command(Harness::Claude, "claude-sonnet-5", None, false);
        assert_eq!(command[0], "claude");
        assert!(command.contains(&"--print".to_string()));
        let at = command.iter().position(|c| c == "--output-format").unwrap();
        assert_eq!(command[at + 1], "stream-json");
        assert!(command.contains(&"--verbose".to_string()));
    }

    #[test]
    fn runtime_files_stay_absolute_and_outside_the_workspace() {
        assert!(RuntimeFile::new("relative", vec![], 0o600).is_err());
        assert!(RuntimeFile::new("/workspace/x", vec![], 0o600).is_err());
        assert!(RuntimeFile::new("/workspace", vec![], 0o600).is_err());
        assert!(RuntimeFile::new("/root/../workspace/x", vec![], 0o600).is_err());
        assert!(RuntimeFile::new("/root/.codex/x", vec![], 0o1000).is_err());
        assert!(RuntimeFile::new("/workspaces/x", vec![], 0o600).is_ok());
    }
}
