//! Mount-free local Smol Machines execution for the paired arms (`runs/challenges/smol.py`).
//!
//! Each arm runs in its own fresh machine: the workspace archive and runtime files go in, the
//! pinned harness runs the task under the pinned timeout, and the final workspace comes back
//! as an archive. Files cross as base64 in secret environment variables, in chunks, each step
//! retried, because Smol CLI 1.6.13's own uploads can report success without writing
//! (docs/upstream-smol-issues.md). A failure of the machine itself is an
//! `infrastructure_failed` arm; a timeout is the agent's behavior and still yields artifacts.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use base64::Engine;
use regex::Regex;

use super::contracts::{
    Arm, ArmResult, ArmStatus, AuthoredTask, Contract, Harness, content_digest,
};
use super::environment::{CapturedEnvironment, RuntimeFile};
use super::process::{excerpt, run};
use super::service::{Pair, PairRunner};
use super::tar;
use super::workspace::{
    MAX_WORKSPACE_ARCHIVE_BYTES, WorkspaceSnapshot, describe_workspace_changes, exclusions,
};
use super::{Failure, safe_error};

const WORKSPACE: &str = "/workspace";
const SOURCE_ARCHIVE: &str = "/tmp/workspace.tar";
const RUNTIME_ARCHIVE: &str = "/tmp/runtime-files.tar";
const FINAL_ARCHIVE: &str = "/root/.monopole-final-workspace.tar";
const MAX_TRANSCRIPT_CHARACTERS: usize = 200_000;
const MAX_PROCESS_OUTPUT_BYTES: u64 = 200_000;
const MIN_SMOL_VERSION: (u32, u32, u32) = (1, 6, 13);
const FILE_CHUNK_BYTES: usize = 90 * 1024;
const FILE_WRITE_BATCH_CHUNKS: usize = 6;
const FILE_TRANSFER_ATTEMPTS: usize = 3;
const TRANSFER_ENV: &str = "MONOPOLE_TRANSFER_CHUNK";
/// The CLI enforces `--timeout` itself; the host stops waiting this long after it.
const HOST_TIMEOUT_GRACE: Duration = Duration::from_secs(60);
const MAX_CAPTURE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CAPTURE_FILE_BYTES: u64 = MAX_CAPTURE_BYTES / 2;
const MAX_SESSION_BYTES: usize = 16 * 1024 * 1024;

/// Each harness's own session files: Codex rollouts, and Claude Code's
/// `<project>/<session>.jsonl`, beside which older versions keep `agent-*.jsonl` subagents.
fn session_files(harness: Harness) -> &'static str {
    match harness {
        Harness::Codex => r#"find "$HOME/.codex/sessions" -name "rollout-*.jsonl""#,
        Harness::Claude => {
            r#"find "$HOME/.claude/projects" -mindepth 2 -maxdepth 2 -name "*.jsonl" ! -name "agent-*""#
        }
    }
}

pub type Cancelled<'a> = &'a (dyn Fn() -> bool + Sync);

/// How a guest command runs: its environment (passed as secrets), folder, and timeout.
pub struct ExecOptions<'a> {
    pub env: BTreeMap<String, String>,
    pub workdir: &'a str,
    pub timeout: u64,
    pub cancelled: Cancelled<'a>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecResult {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExecError {
    /// The guest command reached its timeout (the CLI's exit 124, or the host's deadline).
    Timeout(String),
    Cancelled,
    Other(String),
}

impl From<ExecError> for Failure {
    fn from(error: ExecError) -> Failure {
        match error {
            ExecError::Cancelled => Failure::Cancelled,
            ExecError::Timeout(text) | ExecError::Other(text) => Failure::Error(text),
        }
    }
}

/// One sandbox machine.
pub trait Machine: Send + Sync {
    fn write_file(
        &self,
        path: &str,
        data: &[u8],
        mode: Option<u32>,
        cancelled: Cancelled,
    ) -> Result<(), Failure>;
    fn exec(
        &self,
        command: &[String],
        options: Option<&ExecOptions>,
    ) -> Result<ExecResult, ExecError>;
    fn read_file(&self, path: &str, cancelled: Cancelled) -> Result<Vec<u8>, Failure>;
    fn delete(&self) -> Result<(), String>;
}

/// Creates and starts a machine: its name, image, and whether it has network.
pub type MachineFactory =
    Box<dyn Fn(&str, &str, bool) -> Result<Box<dyn Machine>, String> + Send + Sync>;

fn argv(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn active(cancelled: Cancelled) -> Result<(), Failure> {
    if cancelled() {
        return Err(Failure::Cancelled);
    }
    Ok(())
}

fn random_hex() -> String {
    let mut bytes = [0u8; 4];
    crate::runs::store::getrandom(&mut bytes);
    hex::encode(bytes)
}

/// The text the agent is given: prompt, goal, the task package, and the closing instruction.
pub fn task_text(task: &AuthoredTask) -> String {
    use monopole_ces::canonical_json::{Style, dumps};
    let package = serde_json::json!({
        "setup_mode": task.setup_mode,
        "materials": task.materials.iter().map(Contract::to_value).collect::<Vec<_>>(),
        "start_checks": task.start_checks,
        "judging_criteria": task.judging_criteria,
        "required_files": task.required_files,
        "required_executables": task.required_executables,
        "requires_git_metadata": task.requires_git_metadata,
    });
    let sorted = Style {
        sort_keys: true,
        ensure_ascii: true,
        indent: None,
        compact: false,
    };
    format!(
        "PROMPT:\n{}\n\nGOAL:\n{}\n\nTASK PACKAGE:\n{}\n\nWork autonomously in the supplied \
         environment until you have achieved the goal. Verify the result, summarize the \
         evidence, and then exit.",
        task.prompt,
        task.goal,
        dumps(&package, &sorted)
    )
}

/// The pinned command with the task text in its one `{task}` placeholder.
pub fn agent_command(template: &[String], task: &AuthoredTask) -> Result<Vec<String>, String> {
    if template.iter().filter(|item| *item == "{task}").count() != 1 {
        return Err("harness command must contain exactly one task placeholder".into());
    }
    let text = task_text(task);
    Ok(template
        .iter()
        .map(|item| {
            if item == "{task}" {
                text.clone()
            } else {
                item.clone()
            }
        })
        .collect())
}

/// The transcript the judges read (stdout, then stderr, the last 200,000 characters) and the
/// digest of all of it.
fn transcript(stdout: &str, stderr: &str) -> (String, String) {
    let mut combined = stdout.to_string();
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(stderr);
    }
    let digest = content_digest(combined.as_bytes());
    let total = combined.chars().count();
    let kept = combined
        .chars()
        .skip(total.saturating_sub(MAX_TRANSCRIPT_CHARACTERS))
        .collect();
    (kept, digest)
}

fn runtime_archive(files: &[&RuntimeFile]) -> Vec<u8> {
    let mut sorted: Vec<&&RuntimeFile> = files.iter().collect();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));
    let paths: Vec<String> = sorted
        .iter()
        .map(|f| f.path.trim_start_matches('/').to_string())
        .collect();
    let entries: Vec<tar::Entry> = sorted
        .iter()
        .zip(&paths)
        .map(|(f, path)| tar::Entry {
            path,
            content: &f.content,
            mode: f.mode,
        })
        .collect();
    tar::write(&entries)
}

fn options<'a>(
    environment: &CapturedEnvironment,
    timeout: u64,
    cancelled: Cancelled<'a>,
) -> ExecOptions<'a> {
    ExecOptions {
        env: environment.runtime_env.clone(),
        workdir: WORKSPACE,
        timeout,
        cancelled,
    }
}

/// Puts the workspace and runtime files in a fresh machine and checks the guest harness is the
/// pinned version.
fn set_up(
    machine: &dyn Machine,
    workspace: &WorkspaceSnapshot,
    files: &[&RuntimeFile],
    environment: &CapturedEnvironment,
    cancelled: Cancelled,
) -> Result<(), Failure> {
    machine.write_file(SOURCE_ARCHIVE, &workspace.archive(), Some(0o600), cancelled)?;
    active(cancelled)?;
    if !files.is_empty() {
        machine.write_file(
            RUNTIME_ARCHIVE,
            &runtime_archive(files),
            Some(0o600),
            cancelled,
        )?;
        let done = machine.exec(&argv(&["tar", "-xf", RUNTIME_ARCHIVE, "-C", "/"]), None)?;
        if done.exit_code != 0 {
            return Err(Failure::Error(format!(
                "runtime file setup exited {}: {}",
                done.exit_code, done.stderr
            )));
        }
        active(cancelled)?;
    }
    let done = machine.exec(&argv(&["mkdir", "-p", WORKSPACE]), None)?;
    if done.exit_code != 0 {
        return Err(Failure::Error(format!(
            "workspace setup exited {}: {}",
            done.exit_code, done.stderr
        )));
    }
    let done = machine.exec(
        &argv(&["tar", "-xf", SOURCE_ARCHIVE, "-C", WORKSPACE]),
        None,
    )?;
    if done.exit_code != 0 {
        return Err(Failure::Error(format!(
            "workspace unpack exited {}: {}",
            done.exit_code, done.stderr
        )));
    }
    active(cancelled)?;
    let harness = environment.identity.harness.name();
    let version = machine.exec(&argv(&[harness, "--version"]), None)?;
    if version.exit_code != 0 || version.stdout.trim() != environment.identity.harness_version {
        return Err(Failure::Error(
            "guest harness version does not match the pinned host version".into(),
        ));
    }
    Ok(())
}

/// The arm's newest harness session file, for logging the arm to CES; missing, oversized, or
/// unreadable leaves the arm unlogged, never failed.
fn session_transcript(machine: &dyn Machine, environment: &CapturedEnvironment) -> Option<String> {
    let never = || false;
    let find = format!(
        "{} -exec ls -t {{}} + 2>/dev/null | head -1",
        session_files(environment.identity.harness)
    );
    let found = machine
        .exec(
            &argv(&["/bin/sh", "-c", &find]),
            Some(&options(environment, 60, &never)),
        )
        .ok()?;
    let path = found.stdout.trim();
    if found.exit_code != 0 || path.is_empty() {
        return None;
    }
    let data = match machine.read_file(path, &never) {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "arm session file could not be read: {}",
                safe_error(&error.to_string())
            );
            return None;
        }
    };
    if data.len() > MAX_SESSION_BYTES {
        eprintln!(
            "arm session file is {} bytes, over the logging limit",
            data.len()
        );
        return None;
    }
    Some(String::from_utf8_lossy(&data).into_owned())
}

/// Runs both arms concurrently, each in a fresh machine, and classifies agent versus
/// infrastructure outcomes.
pub struct SmolRunner {
    pub factory: MachineFactory,
}

impl SmolRunner {
    /// Machines from the local Smol CLI, each with `memory_mib` of memory.
    pub fn cli(memory_mib: Option<u64>) -> SmolRunner {
        SmolRunner {
            factory: Box::new(move |name, image, network| {
                Ok(Box::new(CliMachine::create(
                    &smol_executable()?,
                    name,
                    image,
                    network,
                    memory_mib,
                )?) as Box<dyn Machine>)
            }),
        }
    }

    fn run_arm(
        &self,
        arm: Arm,
        pair_name: &str,
        snapshot: &WorkspaceSnapshot,
        pair: &Pair,
        instructions: &[RuntimeFile],
        cancelled: Cancelled,
    ) -> Result<ArmResult, Failure> {
        let started = Instant::now();
        let name = format!("{pair_name}-{}", arm.name());
        let mut machine: Option<Box<dyn Machine>> = None;
        let outcome = (|| -> Result<ArmResult, Failure> {
            active(cancelled)?;
            let environment = pair.environment;
            machine = Some((self.factory)(
                &name,
                &environment.identity.image,
                environment.identity.network_enabled,
            )?);
            let machine = machine.as_deref().unwrap();
            active(cancelled)?;
            if instructions
                .iter()
                .any(|f| environment.runtime_files.iter().any(|c| c.path == f.path))
            {
                return Err(Failure::Error(
                    "arm instructions cannot replace common runtime files".into(),
                ));
            }
            let files: Vec<&RuntimeFile> = environment
                .runtime_files
                .iter()
                .chain(instructions)
                .collect();
            set_up(machine, snapshot, &files, environment, cancelled)?;
            active(cancelled)?;
            let command = agent_command(&environment.identity.command, pair.task)?;
            let ran = machine.exec(
                &command,
                Some(&options(
                    environment,
                    environment.identity.timeout_seconds as u64,
                    cancelled,
                )),
            );
            let (status, exit_code, stdout, stderr) = match ran {
                Ok(done) => (
                    ArmStatus::Exited,
                    Some(i64::from(done.exit_code)),
                    done.stdout,
                    done.stderr,
                ),
                Err(ExecError::Timeout(_)) => (
                    ArmStatus::TimedOut,
                    None,
                    String::new(),
                    "Agent process reached the pinned execution timeout.".to_string(),
                ),
                Err(other) => return Err(other.into()),
            };
            active(cancelled)?;
            let mut pack = argv(&["tar", "-cf", FINAL_ARCHIVE, "-C", WORKSPACE]);
            for name in exclusions() {
                pack.push(format!("--exclude={name}"));
                pack.push(format!("--exclude=*/{name}"));
            }
            pack.push(".".into());
            let packed = machine.exec(&pack, None)?;
            if packed.exit_code != 0 {
                return Err(Failure::Error(format!(
                    "artifact capture exited {}: {}",
                    packed.exit_code, packed.stderr
                )));
            }
            let final_snapshot =
                WorkspaceSnapshot::from_archive(&machine.read_file(FINAL_ARCHIVE, cancelled)?)?;
            let (text, digest) = transcript(&stdout, &stderr);
            let session = session_transcript(machine, environment);
            Ok(ArmResult {
                arm,
                status,
                exit_code,
                duration_seconds: started.elapsed().as_secs_f64(),
                initial_workspace_digest: snapshot.digest.clone(),
                final_workspace_digest: Some(final_snapshot.digest.clone()),
                transcript: text,
                transcript_digest: digest,
                artifact_digests: final_snapshot
                    .files
                    .iter()
                    .map(|f| (f.path.clone(), f.digest.clone()))
                    .collect(),
                artifact_changes: describe_workspace_changes(snapshot, &final_snapshot)?,
                infrastructure_error: None,
                session_transcript: session,
            }
            .seal()?)
        })();
        if let Some(machine) = machine
            && let Err(error) = machine.delete()
        {
            eprintln!(
                "Smol machine cleanup failed for {name}: {}",
                safe_error(&error)
            );
        }
        match outcome {
            Err(Failure::Cancelled) => Err(Failure::Cancelled),
            Ok(result) => Ok(result),
            Err(failure) => {
                let error = safe_error(&failure.to_string());
                let (text, digest) = transcript("", &error);
                Ok(ArmResult {
                    arm,
                    status: ArmStatus::InfrastructureFailed,
                    exit_code: None,
                    duration_seconds: started.elapsed().as_secs_f64(),
                    initial_workspace_digest: snapshot.digest.clone(),
                    final_workspace_digest: None,
                    transcript: text,
                    transcript_digest: digest,
                    artifact_digests: BTreeMap::new(),
                    artifact_changes: vec![],
                    infrastructure_error: Some(if error.is_empty() {
                        "RuntimeError".into()
                    } else {
                        error
                    }),
                    session_transcript: None,
                }
                .seal()?)
            }
        }
    }
}

fn short_id(task: &AuthoredTask) -> String {
    task.task_id
        .trim_start_matches("sha256:")
        .chars()
        .take(12)
        .collect()
}

impl PairRunner for SmolRunner {
    fn preflight(
        &self,
        workspace: &WorkspaceSnapshot,
        task: &AuthoredTask,
        environment: &CapturedEnvironment,
        cancelled: Cancelled,
    ) -> Result<(), Failure> {
        if task.workspace_digest != environment.identity.workspace_digest {
            return Err(Failure::Error(
                "task and execution workspace digests do not match".into(),
            ));
        }
        let name = format!("preflight-{}-{}", short_id(task), random_hex());
        let mut machine: Option<Box<dyn Machine>> = None;
        let outcome = (|| -> Result<(), Failure> {
            active(cancelled)?;
            machine = Some((self.factory)(
                &name,
                &environment.identity.image,
                environment.identity.network_enabled,
            )?);
            let machine = machine.as_deref().unwrap();
            let files: Vec<&RuntimeFile> = environment.runtime_files.iter().collect();
            set_up(machine, workspace, &files, environment, cancelled)?;
            let timeout = environment.identity.timeout_seconds.min(60) as u64;
            for executable in &task.required_executables {
                let check = argv(&[
                    "/bin/sh",
                    "-c",
                    "command -v \"$1\" >/dev/null",
                    "sh",
                    executable,
                ]);
                let found =
                    machine.exec(&check, Some(&options(environment, timeout, cancelled)))?;
                if found.exit_code != 0 {
                    return Err(Failure::Preflight(format!(
                        "required sandbox executable is unavailable: {executable}"
                    )));
                }
            }
            Ok(())
        })();
        if let Some(machine) = machine
            && let Err(error) = machine.delete()
        {
            eprintln!(
                "Smol preflight cleanup failed for {name}: {}",
                safe_error(&error)
            );
        }
        outcome
    }

    fn run_pair(
        &self,
        pair: &Pair,
        cancelled: Cancelled,
    ) -> Result<(ArmResult, ArmResult), Failure> {
        if pair.task.workspace_digest != pair.environment.identity.workspace_digest {
            return Err(Failure::Error(
                "task and execution workspace digests do not match".into(),
            ));
        }
        let name = format!("paired-{}-{}", short_id(pair.task), random_hex());
        let (baseline, candidate) = std::thread::scope(|scope| {
            let baseline = scope.spawn(|| {
                self.run_arm(
                    Arm::Baseline,
                    &name,
                    pair.baseline,
                    pair,
                    pair.baseline_runtime_files,
                    cancelled,
                )
            });
            let candidate = scope.spawn(|| {
                self.run_arm(
                    Arm::Candidate,
                    &name,
                    pair.candidate,
                    pair,
                    pair.candidate_runtime_files,
                    cancelled,
                )
            });
            (
                baseline.join().expect("baseline arm"),
                candidate.join().expect("candidate arm"),
            )
        });
        Ok((baseline?, candidate?))
    }
}

// ---- the Smol CLI ------------------------------------------------------------------------

static SMOL_VERSION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^smol (\d+)\.(\d+)\.(\d+)\b").unwrap());

/// Smol CLI 1.6.13 or newer; 1.32 appends "(engine smolvm ...)".
pub fn validate_smol_version(text: &str) -> Result<(), String> {
    let found = SMOL_VERSION.captures(text).map(|c| {
        let part = |i: usize| c[i].parse::<u32>().unwrap_or(0);
        (part(1), part(2), part(3))
    });
    match found {
        Some(version) if version >= MIN_SMOL_VERSION => Ok(()),
        _ => Err("Smol CLI 1.6.13 or newer is required".into()),
    }
}

/// The `smol` on `PATH`, else `~/.local/bin/smol`, at a supported version.
pub fn smol_executable() -> Result<String, String> {
    let on_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join("smol"))
            .find(|p| p.is_file())
    });
    let executable = on_path.unwrap_or_else(|| crate::state::expand_user("~/.local/bin/smol"));
    let runnable = std::fs::metadata(&executable).is_ok_and(|m| {
        use std::os::unix::fs::PermissionsExt;
        m.is_file() && m.permissions().mode() & 0o111 != 0
    });
    let executable = executable.to_string_lossy().into_owned();
    if !runnable {
        return Err("Smol CLI is unavailable; install it from smolmachines.com".into());
    }
    let version = run(
        &[&executable, "--version"],
        None,
        None,
        Duration::from_secs(10),
    )
    .ok()
    .filter(|o| o.code == Some(0))
    .ok_or("Smol CLI version could not be resolved")?;
    validate_smol_version(version.stdout.trim())?;
    Ok(executable)
}

/// One machine over the local Smol CLI (`_CliMachine`).
pub struct CliMachine {
    executable: String,
    name: String,
    data_dir: std::sync::Mutex<Option<PathBuf>>,
}

fn process_error(output: &super::process::Output) -> String {
    excerpt(if output.stderr.is_empty() {
        &output.stdout
    } else {
        &output.stderr
    })
}

impl CliMachine {
    fn smol(&self, args: &[&str]) -> Result<super::process::Output, String> {
        let mut all = vec![self.executable.as_str()];
        all.extend(args);
        run(&all, None, None, Duration::from_secs(300))
    }

    /// Creates and starts the machine; one that fails to start is removed.
    pub fn create(
        executable: &str,
        name: &str,
        image: &str,
        network: bool,
        memory_mib: Option<u64>,
    ) -> Result<CliMachine, String> {
        let machine = CliMachine {
            executable: executable.into(),
            name: name.into(),
            data_dir: Default::default(),
        };
        let flag = if Path::new(image).is_file() {
            "--from"
        } else {
            "--image"
        };
        let memory = memory_mib.map(|m| m.to_string());
        let mut args = vec!["machine", "create", "--name", name, flag, image];
        if network {
            args.push("--net");
        }
        if let Some(memory) = &memory {
            args.extend(["--mem", memory.as_str()]);
        }
        let started = (|| {
            let created = machine.smol(&args)?;
            if created.code != Some(0) {
                return Err(format!(
                    "Smol machine creation failed: {}",
                    process_error(&created)
                ));
            }
            *machine.data_dir.lock().unwrap() = machine.resolve_data_dir()?;
            let started = machine.smol(&["machine", "start", "--name", name, "--local"])?;
            if started.code != Some(0) {
                return Err(format!(
                    "Smol machine startup failed: {}",
                    process_error(&started)
                ));
            }
            Ok(())
        })();
        if let Err(error) = started {
            // A create that timed out may still have made the machine.
            if machine.data_dir.lock().unwrap().is_none() {
                *machine.data_dir.lock().unwrap() = machine.resolve_data_dir().ok().flatten();
            }
            let _ = machine.delete();
            return Err(error);
        }
        Ok(machine)
    }

    /// The machine's cache folder on macOS, which `machine rm` can leave behind with its disk
    /// image still mounted; anything but the expected cache path fails closed.
    fn resolve_data_dir(&self) -> Result<Option<PathBuf>, String> {
        if !cfg!(target_os = "macos") {
            return Ok(None);
        }
        let found = self.smol(&["machine", "data-dir", "--name", &self.name])?;
        if found.code != Some(0) {
            return Err(format!(
                "Smol machine data directory failed: {}",
                process_error(&found)
            ));
        }
        let path = std::fs::canonicalize(found.stdout.trim())
            .unwrap_or_else(|_| PathBuf::from(found.stdout.trim()));
        let root = crate::state::expand_user("~/Library/Caches/smolvm/vms");
        let root = root.canonicalize().unwrap_or(root);
        let name_ok = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            n.len() == 16
                && n.chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        });
        if path.parent() != Some(root.as_path()) || !name_ok {
            return Err("Smol returned an unexpected machine data directory".into());
        }
        Ok(Some(path))
    }

    /// One file-transfer step, retried.
    fn transfer(
        &self,
        command: &[String],
        operation: &str,
        secrets: BTreeMap<String, String>,
        cancelled: Cancelled,
    ) -> Result<ExecResult, Failure> {
        let mut last = ExecResult {
            exit_code: 1,
            stdout: String::new(),
            stderr: String::new(),
        };
        for attempt in 0..FILE_TRANSFER_ATTEMPTS {
            active(cancelled)?;
            let options = ExecOptions {
                env: secrets.clone(),
                workdir: "/",
                timeout: 30,
                cancelled,
            };
            last = match self.exec(command, Some(&options)) {
                Ok(result) => result,
                // Retried like any failed step.
                Err(ExecError::Timeout(_)) => ExecResult {
                    exit_code: 124,
                    stdout: String::new(),
                    stderr: "timed out".into(),
                },
                Err(other) => return Err(other.into()),
            };
            active(cancelled)?;
            if last.exit_code == 0 {
                return Ok(last);
            }
            if attempt + 1 < FILE_TRANSFER_ATTEMPTS {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        Err(Failure::Error(format!(
            "Smol file {operation} exited {}: {}",
            last.exit_code, last.stderr
        )))
    }
}

fn read_tail(file: &mut std::fs::File) -> String {
    let size = file.seek(SeekFrom::End(0)).unwrap_or(0);
    let _ = file.seek(SeekFrom::Start(
        size.saturating_sub(MAX_PROCESS_OUTPUT_BYTES),
    ));
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}

fn capture_limit_reached(files: [&std::fs::File; 2]) -> bool {
    let sizes = files.map(|f| f.metadata().map_or(0, |m| m.len()));
    sizes.iter().any(|s| *s >= MAX_CAPTURE_FILE_BYTES)
        || sizes.iter().sum::<u64>() > MAX_CAPTURE_BYTES
}

fn stop(child: &mut std::process::Child) {
    // SAFETY: signals our own child.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Machine for CliMachine {
    fn write_file(
        &self,
        path: &str,
        data: &[u8],
        mode: Option<u32>,
        cancelled: Cancelled,
    ) -> Result<(), Failure> {
        self.transfer(
            &argv(&["sh", "-c", "umask 077; : > \"$1\"", "sh", path]),
            "creation",
            BTreeMap::new(),
            cancelled,
        )?;
        let batch = FILE_CHUNK_BYTES * FILE_WRITE_BATCH_CHUNKS;
        for batch_start in (0..data.len()).step_by(batch) {
            let mut commands = vec!["set -e".to_string()];
            let mut secrets = BTreeMap::new();
            for offset in
                (batch_start..data.len().min(batch_start + batch)).step_by(FILE_CHUNK_BYTES)
            {
                let name = format!("{TRANSFER_ENV}_{}", secrets.len());
                let end = data.len().min(offset + FILE_CHUNK_BYTES);
                secrets.insert(
                    name.clone(),
                    base64::engine::general_purpose::STANDARD.encode(&data[offset..end]),
                );
                commands.push(format!(
                    "printf %s \"${name}\" | base64 -d | dd of=\"$1\" bs={FILE_CHUNK_BYTES} seek={} conv=notrunc status=none",
                    offset / FILE_CHUNK_BYTES
                ));
            }
            self.transfer(
                &argv(&["sh", "-c", &commands.join("; "), "sh", path]),
                "copy",
                secrets,
                cancelled,
            )?;
        }
        if let Some(mode) = mode {
            self.transfer(
                &argv(&["chmod", &format!("{mode:o}"), path]),
                "mode",
                BTreeMap::new(),
                cancelled,
            )?;
        }
        Ok(())
    }

    fn exec(
        &self,
        command: &[String],
        options: Option<&ExecOptions>,
    ) -> Result<ExecResult, ExecError> {
        let mut args = argv(&[
            &self.executable,
            "machine",
            "exec",
            "--name",
            &self.name,
            "--local",
        ]);
        let mut secrets = Vec::new();
        if let Some(options) = options {
            for (index, (name, value)) in options.env.iter().enumerate() {
                let host = format!("MONOPOLE_SMOL_ENV_{index}");
                args.push("--secret-env".into());
                args.push(format!("{name}={host}"));
                secrets.push((host, value.clone()));
            }
            args.extend(argv(&[
                "--workdir",
                options.workdir,
                "--timeout",
                &options.timeout.to_string(),
            ]));
        }
        args.push("--".into());
        args.extend(command.iter().cloned());
        let Some(options) = options else {
            let all: Vec<&str> = args.iter().map(String::as_str).collect();
            let done = run(&all, None, None, Duration::from_secs(300)).map_err(ExecError::Other)?;
            if done.code == Some(124) {
                return Err(ExecError::Timeout(
                    "Smol agent execution reached its timeout".into(),
                ));
            }
            return Ok(ExecResult {
                exit_code: done.code.unwrap_or(-1),
                stdout: done.stdout,
                stderr: done.stderr,
            });
        };
        let mut stdout = tempfile::tempfile().map_err(|e| ExecError::Other(e.to_string()))?;
        let mut stderr = tempfile::tempfile().map_err(|e| ExecError::Other(e.to_string()))?;
        let blocks = (MAX_CAPTURE_FILE_BYTES / 512).max(1);
        let mut child = Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("ulimit -f {blocks}; exec \"$@\""))
            .arg("sh")
            .args(&args)
            .envs(secrets)
            .stdin(Stdio::null())
            .stdout(
                stdout
                    .try_clone()
                    .map_err(|e| ExecError::Other(e.to_string()))?,
            )
            .stderr(
                stderr
                    .try_clone()
                    .map_err(|e| ExecError::Other(e.to_string()))?,
            )
            .spawn()
            .map_err(|e| ExecError::Other(e.to_string()))?;
        let deadline = Instant::now() + Duration::from_secs(options.timeout) + HOST_TIMEOUT_GRACE;
        let status = loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|e| ExecError::Other(e.to_string()))?
            {
                if capture_limit_reached([&stdout, &stderr]) {
                    return Err(ExecError::Other(
                        "Smol agent process exceeded the host capture limit".into(),
                    ));
                }
                break status;
            }
            if capture_limit_reached([&stdout, &stderr]) {
                stop(&mut child);
                return Err(ExecError::Other(
                    "Smol agent process exceeded the host capture limit".into(),
                ));
            }
            let cancelled = (options.cancelled)();
            if cancelled || Instant::now() >= deadline {
                stop(&mut child);
                if cancelled {
                    return Err(ExecError::Cancelled);
                }
                return Err(ExecError::Timeout(
                    "Smol CLI did not return after its timeout".into(),
                ));
            }
            std::thread::sleep(Duration::from_millis(250));
        };
        if status.code() == Some(124) {
            return Err(ExecError::Timeout(
                "Smol agent execution reached its timeout".into(),
            ));
        }
        Ok(ExecResult {
            exit_code: status.code().unwrap_or(-1),
            stdout: read_tail(&mut stdout),
            stderr: read_tail(&mut stderr),
        })
    }

    fn read_file(&self, path: &str, cancelled: Cancelled) -> Result<Vec<u8>, Failure> {
        let size = self.transfer(
            &argv(&["stat", "-c", "%s", path]),
            "size",
            BTreeMap::new(),
            cancelled,
        )?;
        let count: i64 = size
            .stdout
            .trim()
            .parse()
            .map_err(|_| Failure::Error("Smol file size could not be determined".into()))?;
        if count < 0 {
            return Err(Failure::Error("Smol file size cannot be negative".into()));
        }
        let count = count as usize;
        if count > MAX_WORKSPACE_ARCHIVE_BYTES {
            return Err(Failure::Error(
                "Smol file exceeds the maximum captured archive size".into(),
            ));
        }
        let mut value = Vec::with_capacity(count);
        for index in (0..count).step_by(FILE_CHUNK_BYTES) {
            let script = format!(
                "dd if=\"$1\" bs={FILE_CHUNK_BYTES} skip=\"$2\" count=1 status=none | base64"
            );
            let chunk = self.transfer(
                &argv(&[
                    "sh",
                    "-c",
                    &script,
                    "sh",
                    path,
                    &(index / FILE_CHUNK_BYTES).to_string(),
                ]),
                "read",
                BTreeMap::new(),
                cancelled,
            )?;
            let text: String = chunk.stdout.split_whitespace().collect();
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(text)
                .map_err(|_| Failure::Error("Smol file read returned invalid base64".into()))?;
            value.extend(bytes);
        }
        if value.len() != count {
            return Err(Failure::Error(
                "Smol file read returned a truncated archive".into(),
            ));
        }
        Ok(value)
    }

    fn delete(&self) -> Result<(), String> {
        // Removal still runs; a machine that won't stop is removed anyway.
        let _ = self.smol(&["machine", "stop", "--name", &self.name, "--local"]);
        let deleted = self.smol(&["machine", "rm", "--name", &self.name, "--yes", "--local"])?;
        if deleted.code != Some(0) {
            return Err(format!(
                "Smol machine cleanup failed: {}",
                process_error(&deleted)
            ));
        }
        if let Some(dir) = self.data_dir.lock().unwrap().as_ref()
            && dir.exists()
        {
            cleanup_macos_data_dir(dir)?;
        }
        Ok(())
    }
}

/// Detaches the deleted machine's disk image, which Smol CLI 1.6.13 leaves mounted on macOS,
/// then removes its cache folder.
fn cleanup_macos_data_dir(dir: &Path) -> Result<(), String> {
    let image = dir.join("pack").join("layers-cs.sparseimage");
    let image = image.canonicalize().unwrap_or(image);
    let info = run(
        &["hdiutil", "info", "-plist"],
        None,
        None,
        Duration::from_secs(30),
    )?;
    if info.code != Some(0) {
        return Err(format!("hdiutil info exited {:?}", info.code));
    }
    if let Some(device) = mounted_device(&info.stdout, &image)? {
        let mut detached = None;
        for attempt in 0..10 {
            let done = run(
                &["hdiutil", "detach", &device, "-force"],
                None,
                None,
                Duration::from_secs(30),
            )?;
            if done.code == Some(0) {
                detached = None;
                break;
            }
            detached = Some(done);
            if attempt < 9 {
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        if let Some(failed) = detached {
            return Err(format!(
                "Smol disk cleanup failed: {}",
                process_error(&failed)
            ));
        }
    }
    std::fs::remove_dir_all(dir).map_err(|e| e.to_string())
}

/// The first device of the mounted image at `image` in `hdiutil info -plist`, if mounted.
fn mounted_device(plist: &str, image: &Path) -> Result<Option<String>, String> {
    // The plist lists images as dicts holding `image-path` and `system-entities`, each entity
    // a dict that may hold `dev-entry`; this reads just those keys.
    let string_after = |text: &str, key: &str| -> Vec<String> {
        let marker = format!("<key>{key}</key>");
        text.match_indices(&marker)
            .filter_map(|(at, _)| {
                let rest = text[at + marker.len()..].trim_start();
                let rest = rest.strip_prefix("<string>")?;
                Some(rest[..rest.find("</string>")?].to_string())
            })
            .collect()
    };
    let starts: Vec<usize> = plist
        .match_indices("<key>image-path</key>")
        .map(|(at, _)| at)
        .collect();
    for (index, start) in starts.iter().enumerate() {
        let end = starts.get(index + 1).copied().unwrap_or(plist.len());
        let section = &plist[*start..end];
        let Some(path) = string_after(section, "image-path").into_iter().next() else {
            continue;
        };
        let path = PathBuf::from(&path);
        if path.canonicalize().unwrap_or(path) != image {
            continue;
        }
        let devices = string_after(section, "dev-entry");
        return match devices.into_iter().next() {
            Some(device) => Ok(Some(device)),
            None => Err("Smol orphaned disk image has no device".into()),
        };
    }
    Ok(None)
}

#[cfg(test)]
pub(crate) mod tests_support {
    pub fn runtime_archive(files: &[&super::RuntimeFile]) -> Vec<u8> {
        super::runtime_archive(files)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    type Agent = Arc<dyn Fn(&str) -> Result<ExecResult, ExecError> + Send + Sync>;
    use super::*;
    use crate::challenges::contracts::tests::task;
    use crate::challenges::service::tests::environment;
    use crate::challenges::workspace::WorkspaceFile;
    use std::sync::{Arc, Mutex};

    /// A machine that unpacks archives into memory and runs a scripted agent.
    pub struct FakeMachine {
        pub name: String,
        pub log: Arc<Mutex<Vec<String>>>,
        pub files: Mutex<BTreeMap<String, Vec<u8>>>,
        pub agent: Agent,
        pub version: String,
        pub missing: Vec<String>,
        pub fail_unpack: bool,
    }

    impl Machine for FakeMachine {
        fn write_file(
            &self,
            path: &str,
            data: &[u8],
            _mode: Option<u32>,
            cancelled: Cancelled,
        ) -> Result<(), Failure> {
            active(cancelled)?;
            self.log
                .lock()
                .unwrap()
                .push(format!("{} write {path}", self.name));
            self.files
                .lock()
                .unwrap()
                .insert(path.into(), data.to_vec());
            Ok(())
        }

        fn exec(
            &self,
            command: &[String],
            options: Option<&ExecOptions>,
        ) -> Result<ExecResult, ExecError> {
            self.log
                .lock()
                .unwrap()
                .push(format!("{} exec {}", self.name, command[0]));
            let ok = |stdout: &str| {
                Ok(ExecResult {
                    exit_code: 0,
                    stdout: stdout.into(),
                    stderr: String::new(),
                })
            };
            match command[0].as_str() {
                "tar" if command[1] == "-xf" => {
                    if self.fail_unpack {
                        return Ok(ExecResult {
                            exit_code: 2,
                            stdout: String::new(),
                            stderr: "broken".into(),
                        });
                    }
                    ok("")
                }
                "tar" => {
                    // Packs the unpacked workspace plus whatever the agent wrote.
                    let files = self.files.lock().unwrap();
                    let source = WorkspaceSnapshot::from_archive(&files[SOURCE_ARCHIVE]).unwrap();
                    let mut out: Vec<WorkspaceFile> = source.files.clone();
                    if let Some(extra) = files.get("agent-output") {
                        out.push(WorkspaceFile::new("result.txt", extra.clone(), 0o644).unwrap());
                    }
                    let archive = WorkspaceSnapshot::new(out).unwrap().archive();
                    drop(files);
                    self.files
                        .lock()
                        .unwrap()
                        .insert(FINAL_ARCHIVE.into(), archive);
                    ok("")
                }
                "mkdir" => ok(""),
                "codex" | "claude" if command.len() == 2 => ok(&self.version),
                "/bin/sh" if command[2].contains("command -v") => {
                    let found = !self.missing.contains(&command[4]);
                    Ok(ExecResult {
                        exit_code: if found { 0 } else { 1 },
                        stdout: String::new(),
                        stderr: String::new(),
                    })
                }
                "/bin/sh" => ok(if self.files.lock().unwrap().contains_key("agent-output") {
                    "/root/.codex/sessions/rollout-1.jsonl"
                } else {
                    ""
                }),
                _ => {
                    assert!(options.is_some_and(|o| o.env.contains_key("PATH")));
                    let result = (self.agent)(&command[command.len() - 1])?;
                    self.files
                        .lock()
                        .unwrap()
                        .insert("agent-output".into(), self.name.clone().into_bytes());
                    Ok(result)
                }
            }
        }

        fn read_file(&self, path: &str, _: Cancelled) -> Result<Vec<u8>, Failure> {
            if path.ends_with(".jsonl") {
                return Ok(b"{\"session\": 1}\n".to_vec());
            }
            Ok(self.files.lock().unwrap()[path].clone())
        }

        fn delete(&self) -> Result<(), String> {
            self.log
                .lock()
                .unwrap()
                .push(format!("{} delete", self.name));
            Ok(())
        }
    }

    pub struct Fake {
        pub log: Arc<Mutex<Vec<String>>>,
        pub runner: SmolRunner,
    }

    pub fn fake(
        agent: impl Fn(&str) -> Result<ExecResult, ExecError> + Send + Sync + 'static,
        missing: &[&str],
        fail_unpack: bool,
    ) -> Fake {
        let log = Arc::new(Mutex::new(Vec::new()));
        let agent: Agent = Arc::new(agent);
        let (shared, missing): (Arc<Mutex<Vec<String>>>, Vec<String>) =
            (log.clone(), missing.iter().map(|s| s.to_string()).collect());
        let runner = SmolRunner {
            factory: Box::new(move |name, _image, _network| {
                shared.lock().unwrap().push(format!("create {name}"));
                Ok(Box::new(FakeMachine {
                    name: name.into(),
                    log: shared.clone(),
                    files: Mutex::new(BTreeMap::new()),
                    agent: agent.clone(),
                    version: "codex-cli 0.144.1\n".into(),
                    missing: missing.clone(),
                    fail_unpack,
                }) as Box<dyn Machine>)
            }),
        };
        Fake { log, runner }
    }

    fn snapshot() -> WorkspaceSnapshot {
        WorkspaceSnapshot::new(vec![
            WorkspaceFile::new("task/src/parser.py", b"code\n".to_vec(), 0o644).unwrap(),
        ])
        .unwrap()
    }

    fn task_for(environment: &CapturedEnvironment) -> AuthoredTask {
        let mut task = task();
        task.task_id = crate::challenges::contracts::PENDING.into();
        task.workspace_digest = environment.identity.workspace_digest.clone();
        task.seal().unwrap()
    }

    fn pair_of<'a>(
        snapshot: &'a WorkspaceSnapshot,
        task: &'a AuthoredTask,
        environment: &'a CapturedEnvironment,
    ) -> Pair<'a> {
        Pair {
            baseline: snapshot,
            candidate: snapshot,
            task,
            environment,
            baseline_runtime_files: &[],
            candidate_runtime_files: &[],
        }
    }

    #[test]
    fn task_text_includes_the_package_and_closing_instruction() {
        let text = task_text(&task());
        assert!(text.starts_with("PROMPT:\nFix the failing parser behavior"));
        assert!(text.contains(
            "TASK PACKAGE:\n{\"judging_criteria\": [\"The parser regression is fixed.\""
        ));
        assert!(
            text.contains("\"start_checks\": [\"The task repository is present under task/.\"]")
        );
        assert!(text.ends_with("summarize the evidence, and then exit."));
        assert!(agent_command(&argv(&["codex", "{task}", "{task}"]), &task()).is_err());
    }

    #[test]
    fn runs_both_arms_with_identical_runtime_and_cleans_up() {
        let fake = fake(
            |_| {
                Ok(ExecResult {
                    exit_code: 0,
                    stdout: "done".into(),
                    stderr: String::new(),
                })
            },
            &[],
            false,
        );
        let (environment, snapshot) = (environment(), snapshot());
        let task = task_for(&environment);
        let (baseline, candidate) = fake
            .runner
            .run_pair(&pair_of(&snapshot, &task, &environment), &|| false)
            .unwrap();
        for (arm, result) in [(Arm::Baseline, &baseline), (Arm::Candidate, &candidate)] {
            assert_eq!(
                (result.arm, result.status, result.exit_code),
                (arm, ArmStatus::Exited, Some(0))
            );
            assert_eq!(result.artifact_changes.len(), 1);
            assert_eq!(result.artifact_changes[0].path, "result.txt");
            assert_eq!(
                result.session_transcript.as_deref(),
                Some("{\"session\": 1}\n")
            );
        }
        let log = fake.log.lock().unwrap();
        let creates: Vec<&String> = log.iter().filter(|l| l.starts_with("create")).collect();
        assert_eq!(creates.len(), 2);
        assert_eq!(log.iter().filter(|l| l.ends_with(" delete")).count(), 2);
    }

    #[test]
    fn a_timeout_is_behavioral_and_still_extracts_artifacts() {
        let fake = fake(
            |_| {
                Err(ExecError::Timeout(
                    "Smol agent execution reached its timeout".into(),
                ))
            },
            &[],
            false,
        );
        let (environment, snapshot) = (environment(), snapshot());
        let task = task_for(&environment);
        let (baseline, _) = fake
            .runner
            .run_pair(&pair_of(&snapshot, &task, &environment), &|| false)
            .unwrap();
        assert_eq!(
            (baseline.status, baseline.exit_code),
            (ArmStatus::TimedOut, None)
        );
        assert_eq!(
            baseline.transcript,
            "Agent process reached the pinned execution timeout."
        );
        assert!(baseline.final_workspace_digest.is_some());
    }

    #[test]
    fn a_setup_failure_is_infrastructure_and_still_cleans_up() {
        let fake = fake(|_| unreachable!(), &[], true);
        let (environment, snapshot) = (environment(), snapshot());
        let task = task_for(&environment);
        let (baseline, candidate) = fake
            .runner
            .run_pair(&pair_of(&snapshot, &task, &environment), &|| false)
            .unwrap();
        for result in [baseline, candidate] {
            assert_eq!(result.status, ArmStatus::InfrastructureFailed);
            assert_eq!(
                result.infrastructure_error.as_deref(),
                Some("workspace unpack exited 2: broken")
            );
        }
        assert_eq!(
            fake.log
                .lock()
                .unwrap()
                .iter()
                .filter(|l| l.ends_with(" delete"))
                .count(),
            2
        );
    }

    #[test]
    fn cancelling_stops_both_arms_and_cleans_up() {
        let fake = fake(|_| Err(ExecError::Cancelled), &[], false);
        let (environment, snapshot) = (environment(), snapshot());
        let task = task_for(&environment);
        let error = fake
            .runner
            .run_pair(&pair_of(&snapshot, &task, &environment), &|| false)
            .unwrap_err();
        assert_eq!(error, Failure::Cancelled);
        assert_eq!(
            fake.log
                .lock()
                .unwrap()
                .iter()
                .filter(|l| l.ends_with(" delete"))
                .count(),
            2
        );
    }

    #[test]
    fn preflight_rejects_a_missing_executable_and_uses_unique_names() {
        let fake = fake(|_| unreachable!(), &["python"], false);
        let (environment, snapshot) = (environment(), snapshot());
        let task = task_for(&environment);
        let error = fake
            .runner
            .preflight(&snapshot, &task, &environment, &|| false)
            .unwrap_err();
        assert_eq!(
            error,
            Failure::Preflight("required sandbox executable is unavailable: python".into())
        );
        let _ = fake
            .runner
            .preflight(&snapshot, &task, &environment, &|| false);
        let log = fake.log.lock().unwrap();
        let creates: Vec<&String> = log
            .iter()
            .filter(|l| l.starts_with("create preflight-"))
            .collect();
        assert_eq!(creates.len(), 2);
        assert_ne!(creates[0], creates[1]);
        assert_eq!(log.iter().filter(|l| l.ends_with(" delete")).count(), 2);
    }

    #[test]
    fn workspace_archives_have_no_host_paths() {
        let archive = snapshot().archive();
        let text = String::from_utf8_lossy(&archive);
        assert!(!text.contains("/Users/") && !text.contains("/tmp/"));
        assert!(text.contains("task/src/parser.py"));
    }

    #[test]
    fn the_smol_version_must_be_current() {
        for old in ["smol 1.6.12", "smol 1.5.99", "smolvm 2.0.0", ""] {
            assert!(validate_smol_version(old).is_err(), "{old}");
        }
        for current in [
            "smol 1.6.13",
            "smol 1.32.0 (engine smolvm 0.9)",
            "smol 2.0.0",
        ] {
            assert!(validate_smol_version(current).is_ok(), "{current}");
        }
    }

    #[test]
    fn transcripts_keep_the_tail_and_digest_everything() {
        let (text, digest) = transcript(&"a".repeat(MAX_TRANSCRIPT_CHARACTERS), "err");
        assert_eq!(text.chars().count(), MAX_TRANSCRIPT_CHARACTERS);
        assert!(text.ends_with("\nerr"));
        assert_eq!(
            digest,
            content_digest(format!("{}\nerr", "a".repeat(MAX_TRANSCRIPT_CHARACTERS)).as_bytes())
        );
    }

    #[test]
    fn mounted_device_reads_only_the_machines_image() {
        let plist = "<dict><key>images</key><array><dict><key>image-path</key><string>/other.img</string>\
            <key>system-entities</key><array><dict><key>dev-entry</key><string>/dev/disk9</string></dict></array></dict>\
            <dict><key>image-path</key><string>/vm/pack/layers-cs.sparseimage</string><key>system-entities</key>\
            <array><dict><key>dev-entry</key><string>/dev/disk4</string></dict></array></dict></array></dict>";
        assert_eq!(
            mounted_device(plist, Path::new("/vm/pack/layers-cs.sparseimage")).unwrap(),
            Some("/dev/disk4".into())
        );
        assert_eq!(mounted_device(plist, Path::new("/none")).unwrap(), None);
    }

    /// A stand-in `smol` CLI that records argv and env and answers like Smol 1.6.13.
    fn stand_in(dir: &Path, script_body: &str) -> String {
        let path = dir.join("smol");
        std::fs::write(
            &path,
            format!(
                "#!/bin/sh\necho \"$*\" >> {}/argv\n{script_body}\n",
                dir.display()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn cli_machine(executable: &str) -> CliMachine {
        CliMachine {
            executable: executable.into(),
            name: "m1".into(),
            data_dir: Default::default(),
        }
    }

    #[test]
    fn cli_exec_passes_environment_as_secret_references() {
        let dir = tempfile::tempdir().unwrap();
        let smol = stand_in(
            dir.path(),
            "env | grep MONOPOLE_SMOL_ENV_ | sort >> \"$(dirname \"$0\")/env\"; echo out",
        );
        let machine = cli_machine(&smol);
        let never = || false;
        let options = ExecOptions {
            env: [("TOKEN".to_string(), "s3cret".to_string())].into(),
            workdir: "/workspace",
            timeout: 30,
            cancelled: &never,
        };
        let done = machine.exec(&argv(&["ls"]), Some(&options)).unwrap();
        assert_eq!(done.stdout, "out\n");
        let recorded = std::fs::read_to_string(dir.path().join("argv")).unwrap();
        assert_eq!(
            recorded,
            "machine exec --name m1 --local --secret-env TOKEN=MONOPOLE_SMOL_ENV_0 --workdir /workspace --timeout 30 -- ls\n"
        );
        assert!(!recorded.contains("s3cret"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("env")).unwrap(),
            "MONOPOLE_SMOL_ENV_0=s3cret\n"
        );
    }

    #[test]
    fn cli_exit_124_is_a_timeout_but_stderr_text_is_not() {
        let dir = tempfile::tempdir().unwrap();
        let never = || false;
        let options = |c| ExecOptions {
            env: BTreeMap::new(),
            workdir: "/",
            timeout: 30,
            cancelled: c,
        };
        let machine = cli_machine(&stand_in(dir.path(), "exit 124"));
        assert!(matches!(
            machine.exec(&argv(&["x"]), Some(&options(&never))),
            Err(ExecError::Timeout(_))
        ));
        let machine = cli_machine(&stand_in(dir.path(), "echo TIMEOUT >&2; exit 1"));
        assert_eq!(
            machine
                .exec(&argv(&["x"]), Some(&options(&never)))
                .unwrap()
                .exit_code,
            1
        );
        let machine = cli_machine(&stand_in(dir.path(), "sleep 30"));
        let started = Instant::now();
        let cancel = || started.elapsed() > Duration::from_millis(300);
        assert_eq!(
            machine.exec(&argv(&["x"]), Some(&options(&cancel))),
            Err(ExecError::Cancelled)
        );
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn cli_transfers_files_in_retried_chunks_and_checks_reads() {
        let dir = tempfile::tempdir().unwrap();
        // The first copy attempt fails, the retry succeeds; reads answer one chunk of "hi".
        let smol = stand_in(
            dir.path(),
            r#"case "$*" in
  *"base64 -d"*) if [ ! -e "$(dirname "$0")/failed" ]; then touch "$(dirname "$0")/failed"; exit 1; fi;;
  *"stat -c"*) echo 2;;
  *"| base64"*) printf 'aGk=\n';;
esac"#,
        );
        let machine = cli_machine(&smol);
        let never = || false;
        machine
            .write_file(
                "/tmp/x",
                &vec![7u8; FILE_CHUNK_BYTES + 10],
                Some(0o600),
                &never,
            )
            .unwrap();
        let recorded = std::fs::read_to_string(dir.path().join("argv")).unwrap();
        let copies: Vec<&str> = recorded
            .lines()
            .filter(|l| l.contains("base64 -d"))
            .collect();
        assert_eq!(copies.len(), 2);
        assert!(copies[1].contains("seek=0") && copies[1].contains("seek=1"));
        assert!(copies[1].contains("--secret-env MONOPOLE_TRANSFER_CHUNK_0=MONOPOLE_SMOL_ENV_0"));
        assert!(
            recorded
                .lines()
                .last()
                .unwrap()
                .ends_with("-- chmod 600 /tmp/x")
        );
        assert_eq!(machine.read_file("/tmp/x", &never).unwrap(), b"hi");
        let cancelled = || true;
        assert_eq!(
            machine
                .write_file("/tmp/x", b"z", None, &cancelled)
                .unwrap_err(),
            Failure::Cancelled
        );
    }

    #[test]
    fn cli_transfer_gives_up_after_three_attempts() {
        let dir = tempfile::tempdir().unwrap();
        let machine = cli_machine(&stand_in(dir.path(), "echo nope >&2; exit 5"));
        let error = machine
            .write_file("/tmp/x", b"", None, &|| false)
            .unwrap_err();
        assert_eq!(
            error,
            Failure::Error("Smol file creation exited 5: nope\n".into())
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("argv"))
                .unwrap()
                .lines()
                .count(),
            3
        );
    }

    #[test]
    fn cli_create_removes_a_machine_that_fails_to_start_and_stops_before_removing() {
        let dir = tempfile::tempdir().unwrap();
        let data = crate::state::expand_user("~/Library/Caches/smolvm/vms/0123456789abcdef");
        let smol = stand_in(
            dir.path(),
            &format!(
                r#"case "$1 $2" in
  "machine start") echo boom >&2; exit 1;;
  "machine data-dir") echo {};;
esac"#,
                data.display()
            ),
        );
        let error = CliMachine::create(&smol, "m1", "img@sha256:x", true, Some(4096))
            .err()
            .unwrap();
        assert_eq!(error, "Smol machine startup failed: boom");
        let recorded = std::fs::read_to_string(dir.path().join("argv")).unwrap();
        let lines: Vec<&str> = recorded.lines().collect();
        assert_eq!(
            lines[0],
            "machine create --name m1 --image img@sha256:x --net --mem 4096"
        );
        let tail: Vec<&str> = lines[lines.len() - 2..].to_vec();
        assert_eq!(
            tail,
            [
                "machine stop --name m1 --local",
                "machine rm --name m1 --yes --local"
            ]
        );
    }
}
