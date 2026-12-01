//! The confined local-CLI judge (`judges/process.py`, `judges/cli_backend.py`): one enum of
//! providers (claude, codex, devin) and, for each, how one attempt runs its CLI and how its
//! stdout carries the answer.
//!
//! Isolation (AGENTS.md): the child gets only platform essentials and stored credential
//! locations, never parent secrets or token/proxy variables. Claude runs tool-disabled. Codex
//! gets an isolated `HOME`, a `CODEX_HOME` outside its readable workspace, and a deny-by-default
//! permission profile. Devin, which can't turn its tools off, gets an isolated `HOME` linking
//! only its stored login, an explicit `--config` there denying every tool, an empty workspace,
//! the prompt in a file outside it, and its session deleted when the call ends.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use monopole_ces::canonical_json::{Style, dumps};
use serde_json::{Map, Value, json};

use super::http::Activity;
use super::inference::{
    JsonSchemaSpec, JudgeResponse, Message, explicit_schema_rejection_reason,
    json_output_contract_messages, parse_exact_json_object, raw_output_digest, safe_provider_text,
};
use crate::scorers::py;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Claude,
    Codex,
    Devin,
}

impl Provider {
    pub fn parse(name: &str) -> Option<Provider> {
        Some(match name {
            "claude" => Provider::Claude,
            "codex" => Provider::Codex,
            "devin" => Provider::Devin,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Provider::Claude => "claude",
            Provider::Codex => "codex",
            Provider::Devin => "devin",
        }
    }

    /// Claude answers inside a JSON envelope, with a schema-checked `structured_output`.
    fn envelope(self) -> bool {
        self == Provider::Claude
    }

    /// Devin can't enforce a schema and often fences the whole JSON reply.
    fn fenced(self) -> bool {
        self == Provider::Devin
    }

    /// Codex reads the output schema from a file in its workspace.
    fn schema_file(self) -> bool {
        self == Provider::Codex
    }
}

const PASSTHROUGH_ENV_KEYS: [&str; 10] = [
    "PATH", "USER", "LOGNAME", "SHELL", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE",
];

/// Codex's deny-by-default permission profile: tools may read only the empty workspace and the
/// minimal OS runtime paths; `CODEX_HOME` is outside the readable workspace root.
pub const CODEX_CONFINED_ARGS: [&str; 13] = [
    "--strict-config",
    "-c",
    "default_permissions=\"judge\"",
    "-c",
    "permissions.judge.filesystem={\":minimal\"=\"read\",\":workspace_roots\"={\".\"=\"read\"}}",
    "-c",
    "permissions.judge.network.enabled=false",
    "-c",
    "allow_login_shell=false",
    "-c",
    "web_search=\"disabled\"",
    "-c",
    "features.apps=false",
];

/// Devin's judge config denies every tool; `setup_complete` keeps its first-run banner off
/// stdout.
pub fn devin_judge_config() -> Value {
    json!({
        "version": 1,
        "shell": {"setup_complete": true},
        "permissions": {"deny": ["read", "edit", "grep", "glob", "exec", "Fetch(*)", "mcp__*"]},
    })
}

/// Where judging keeps its CLI state, under the user's home (`_JUDGE_*`).
#[derive(Debug, Clone)]
pub struct Paths {
    pub home: PathBuf,
    pub codex_home: PathBuf,
    pub cwd: PathBuf,
    pub devin_root: PathBuf,
}

impl Paths {
    pub fn under(home: &Path) -> Paths {
        Paths {
            home: home.to_path_buf(),
            codex_home: home.join(".codex-judge"),
            cwd: home.join(".codex-judge").join("sandbox"),
            devin_root: home.join(".devin-judge"),
        }
    }

    pub fn from_env() -> Paths {
        Paths::under(Path::new(
            &std::env::var("HOME").unwrap_or_else(|_| "/".into()),
        ))
    }

    fn devin_home(&self) -> PathBuf {
        self.devin_root.join("home")
    }

    pub fn devin_config(&self) -> PathBuf {
        self.devin_home()
            .join(".config")
            .join("devin")
            .join("config.json")
    }
}

/// Links a CLI's stored login into an isolated home, leaving an existing link alone.
fn link_credential(real: &Path, isolated: &Path) -> std::io::Result<()> {
    if !real.exists() || isolated.symlink_metadata().is_ok() {
        return Ok(());
    }
    std::fs::create_dir_all(isolated.parent().unwrap())?;
    match std::os::unix::fs::symlink(real, isolated) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        other => other,
    }
}

/// Replaces a file atomically, only when its content differs.
fn write_if_changed(path: &Path, content: &str) -> std::io::Result<()> {
    if std::fs::read_to_string(path).is_ok_and(|now| now == content) {
        return Ok(());
    }
    let parent = path.parent().unwrap();
    std::fs::create_dir_all(parent)?;
    let mut temporary = tempfile::Builder::new()
        .prefix(".config-")
        .tempfile_in(parent)?;
    temporary.write_all(content.as_bytes())?;
    temporary.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// `json.dumps(value)`.
const PY_DUMPS: Style = Style {
    sort_keys: false,
    ensure_ascii: true,
    indent: None,
    compact: false,
};

/// Creates the provider's state and its minimal child environment (`prepare_cli_subprocess`).
pub fn prepare_env(
    paths: &Paths,
    provider: Provider,
    source: &BTreeMap<String, String>,
) -> std::io::Result<BTreeMap<String, String>> {
    std::fs::create_dir_all(&paths.cwd)?;
    let mut child_home = paths.home.clone();
    match provider {
        Provider::Codex => {
            child_home = paths.cwd.join("home");
            std::fs::create_dir_all(&child_home)?;
            link_credential(
                &paths.home.join(".codex").join("auth.json"),
                &paths.codex_home.join("auth.json"),
            )?;
        }
        Provider::Devin => {
            child_home = paths.devin_home();
            let credentials = Path::new(".local/share/devin/credentials.toml");
            link_credential(
                &paths.home.join(credentials),
                &paths.devin_home().join(credentials),
            )?;
            write_if_changed(
                &paths.devin_config(),
                &dumps(&devin_judge_config(), &PY_DUMPS),
            )?;
        }
        Provider::Claude => {}
    }
    let mut env: BTreeMap<String, String> = PASSTHROUGH_ENV_KEYS
        .iter()
        .filter_map(|k| {
            source
                .get(*k)
                .filter(|v| !v.is_empty())
                .map(|v| (k.to_string(), v.clone()))
        })
        .collect();
    env.entry("PATH".into())
        .or_insert_with(|| "/bin:/usr/bin".into());
    env.insert("HOME".into(), child_home.display().to_string());
    env.insert("WEAVE_AGENT_ADAPTER_DISABLE".into(), "1".into());
    env.insert("WANDB_MODE".into(), "disabled".into());
    match provider {
        Provider::Codex => {
            env.insert("CODEX_HOME".into(), paths.codex_home.display().to_string());
        }
        Provider::Claude => {
            if let Some(dir) = source.get("CLAUDE_CONFIG_DIR").filter(|v| !v.is_empty()) {
                env.insert("CLAUDE_CONFIG_DIR".into(), dir.clone());
            }
        }
        Provider::Devin => {}
    }
    Ok(env)
}

/// One call's inputs, which every attempt reuses.
struct Call {
    model: String,
    system: String,
    user: String,
    env: BTreeMap<String, String>,
    schema: Option<JsonSchemaSpec>,
    schema_path: Option<PathBuf>,
}

/// Devin's first line. Its config denies every tool, and a denied tool request ends `devin -p`'s
/// turn at once with no answer, so a model that wants to look at a file named in the prompt (the
/// A/B task author did, in run-60bffe04) returns nothing.
const DEVIN_NO_TOOLS: &str = "You have no tools in this call. Any tool request is denied and \
ends the call with no answer. Answer from the text below alone.";

impl Call {
    fn prompt(&self) -> String {
        if self.system.is_empty() {
            self.user.clone()
        } else {
            format!("{}\n\n{}", self.system, self.user)
        }
    }

    /// The prompt as `provider` receives it.
    fn sent(&self, provider: Provider) -> String {
        match provider {
            Provider::Claude => self.user.clone(),
            Provider::Codex => self.prompt(),
            Provider::Devin => format!("{DEVIN_NO_TOOLS}\n\n{}", self.prompt()),
        }
    }
}

/// One run of a CLI: its command, stdin, and working folder, and what to clean up after it.
struct Attempt {
    argv: Vec<String>,
    stdin: String,
    cwd: PathBuf,
    /// Devin's prompt file and session export.
    devin: Option<(PathBuf, PathBuf)>,
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// `json.dumps(value, separators=(",", ":"))`.
const COMPACT_ASCII: Style = Style {
    sort_keys: false,
    ensure_ascii: true,
    indent: None,
    compact: true,
};

fn attempt(paths: &Paths, provider: Provider, call: &Call) -> std::io::Result<Attempt> {
    let cwd = paths.cwd.clone();
    Ok(match provider {
        Provider::Claude => {
            let mut argv = strings(&[
                "claude",
                "-p",
                "--output-format",
                "json",
                "--model",
                &call.model,
                "--tools",
                "",
                "--strict-mcp-config",
                "--no-session-persistence",
                "--safe-mode",
                "--disable-slash-commands",
                "--no-chrome",
            ]);
            if let Some(spec) = &call.schema {
                argv.push("--json-schema".into());
                argv.push(dumps(&spec.schema, &COMPACT_ASCII));
            }
            if !call.system.is_empty() {
                argv.push("--system-prompt".into());
                argv.push(call.system.clone());
            }
            Attempt {
                argv,
                stdin: call.user.clone(),
                cwd,
                devin: None,
            }
        }
        Provider::Codex => {
            let mut argv = strings(&[
                "codex",
                "exec",
                "--ignore-user-config",
                "--ignore-rules",
                "--ephemeral",
                "--skip-git-repo-check",
            ]);
            argv.extend(strings(&CODEX_CONFINED_ARGS));
            argv.extend(strings(&["--model", &call.model]));
            if call.schema.is_some() {
                let path = call.schema_path.as_ref().ok_or_else(|| {
                    std::io::Error::other("Codex schema mode requires an output schema file")
                })?;
                argv.push("--output-schema".into());
                argv.push(path.display().to_string());
            }
            argv.extend(strings(&["-C", &cwd.display().to_string(), "-"]));
            Attempt {
                argv,
                stdin: call.prompt(),
                cwd,
                devin: None,
            }
        }
        Provider::Devin => {
            // `devin -p` ignores stdin and a prompt can pass the argv limit, so the prompt is
            // a file, outside the workspace so the workspace stays empty. Each call starts in an
            // empty folder of its own, so a call killed before it writes its export (a timeout or
            // a cancel) still finds its session with `devin list` there (finish_attempt).
            let workspaces = paths.devin_root.join("workspace");
            let prompts = paths.devin_root.join("prompts");
            std::fs::create_dir_all(&workspaces)?;
            let workspace = tempfile::Builder::new()
                .prefix("call-")
                .tempdir_in(&workspaces)?
                .keep();
            if !prompts.exists() {
                std::fs::create_dir_all(&prompts)?;
                std::fs::set_permissions(
                    &prompts,
                    std::os::unix::fs::PermissionsExt::from_mode(0o700),
                )?;
            }
            let file = tempfile::Builder::new()
                .prefix("prompt-")
                .suffix(".txt")
                .tempfile_in(&prompts)?;
            let (mut stream, path) = file.keep().map_err(|e| e.error)?;
            stream.write_all(call.sent(provider).as_bytes())?;
            let text = path.display().to_string();
            let export = PathBuf::from(format!(
                "{}.export.json",
                text.strip_suffix(".txt").unwrap_or(&text)
            ));
            let argv = strings(&[
                "devin",
                "-p",
                "--model",
                &call.model,
                "--config",
                &paths.devin_config().display().to_string(),
                "--permission-mode",
                "auto",
                "--respect-workspace-trust",
                "false",
                "--prompt-file",
                &text,
                "--export",
                &export.display().to_string(),
            ]);
            Attempt {
                argv,
                stdin: String::new(),
                cwd: workspace,
                devin: Some((path, export)),
            }
        }
    })
}

/// Removes Devin's prompt file and its workspace, and deletes the call's session, named by its
/// export or, for a call killed before writing one, by `devin list` in its workspace, so the judge
/// home's session store doesn't grow. A failed cleanup never fails the call.
fn finish_attempt(attempt: &Attempt, env: &BTreeMap<String, String>) {
    let Some((prompt, export)) = &attempt.devin else {
        return;
    };
    let _ = std::fs::remove_file(prompt);
    let exported = std::fs::read_to_string(export)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v["session_id"].as_str().map(str::to_string));
    let sessions = match exported {
        Some(session) => vec![session],
        None => listed_sessions(&attempt.cwd, env),
    };
    let cancel = AtomicBool::new(false);
    for session in sessions {
        let argv = strings(&["devin", "rm", &session, "--force"]);
        let _ = run_process(
            &argv,
            "",
            env,
            &export.parent().unwrap().to_path_buf(),
            30.0,
            &cancel,
        );
    }
    let _ = std::fs::remove_file(export);
    let _ = std::fs::remove_dir_all(&attempt.cwd);
}

/// The sessions `devin list` names whose working folder is workspace, a call's own.
fn listed_sessions(workspace: &PathBuf, env: &BTreeMap<String, String>) -> Vec<String> {
    let argv = strings(&["devin", "list", "--format", "json"]);
    let cancel = AtomicBool::new(false);
    let Ok((stdout, _, 0)) = run_process(&argv, "", env, workspace, 30.0, &cancel) else {
        return Vec::new();
    };
    let folders = [Some(workspace.clone()), workspace.canonicalize().ok()];
    serde_json::from_str::<Vec<Value>>(&stdout)
        .unwrap_or_default()
        .into_iter()
        .filter(|s| {
            s["working_directory"]
                .as_str()
                .is_some_and(|w| folders.iter().flatten().any(|f| Path::new(w) == f))
        })
        .filter_map(|s| s["id"].as_str().map(str::to_string))
        .collect()
}

pub const MAX_CLI_RETRIES: u32 = 2;
const DIAGNOSTIC_TAIL: usize = 16_000;
const RETRYABLE_PATTERNS: [&str; 17] = [
    "error_max_structured_output_retries",
    "at capacity",
    "rate limit",
    "too many requests",
    "overloaded",
    "timed out",
    "timeout",
    "connection error",
    "connection reset",
    "network error",
    "econnreset",
    "internal server error",
    " 500",
    " 502",
    " 503",
    " 504",
    " 429",
];

fn tail(output: &str) -> String {
    let count = output.chars().count();
    output
        .chars()
        .skip(count.saturating_sub(DIAGNOSTIC_TAIL))
        .collect()
}

/// Codex echoes the prompt; a diagnostic drops it.
fn failure_diagnostic(stdout: &str, stderr: &str, prompt: &str) -> String {
    let combined = format!("{stderr}{stdout}");
    if prompt.is_empty() {
        combined
    } else {
        combined.replace(prompt, "")
    }
}

fn is_retryable(output: &str) -> bool {
    let lower = tail(output).to_lowercase();
    if lower.contains("process timed out after") {
        return false;
    }
    RETRYABLE_PATTERNS.iter().any(|p| lower.contains(p))
}

/// Why a failed attempt is worth retrying, for its transport event (`_retry_reason`).
fn retry_reason(output: &str) -> Option<&'static str> {
    let lower = tail(output).to_lowercase();
    const REASONS: [(&str, &[&str]); 7] = [
        (
            "structured_output",
            &["error_max_structured_output_retries"],
        ),
        ("rate_limit", &["rate limit", "too many requests", "429"]),
        ("capacity", &["at capacity"]),
        ("overloaded", &["overloaded"]),
        ("timeout", &["timed out", "timeout"]),
        (
            "connection",
            &[
                "connection error",
                "connection reset",
                "network error",
                "econnreset",
            ],
        ),
        (
            "server_error",
            &["internal server error", " 500", " 502", "503", " 504"],
        ),
    ];
    REASONS
        .iter()
        .find(|(_, patterns)| patterns.iter().any(|p| lower.contains(p)))
        .map(|(reason, _)| *reason)
}

fn process_error_category(output: &str, schema: bool) -> &'static str {
    let diagnostic = tail(output);
    let lower = diagnostic.to_lowercase();
    if lower.contains("error_max_structured_output_retries") {
        return "structured_output_retry_exhausted";
    }
    if schema && explicit_schema_rejection_reason(&diagnostic).is_some() {
        return "schema_output_unsupported";
    }
    if schema
        && [
            "validation failed",
            "validation error",
            "unsupported property",
            "property type is not supported",
        ]
        .iter()
        .any(|m| lower.contains(m))
    {
        return "schema_validation_error";
    }
    if is_retryable(output) {
        return "retryable_process_error";
    }
    "process_error"
}

static PROVIDER_CODE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"^[A-Za-z0-9_.-]{1,100}$").unwrap());

fn canonical_provider_message(value: &Value) -> Option<&'static str> {
    let lower = value.as_str()?.to_lowercase();
    let table: [(&str, &[&str]); 5] = [
        ("Provider request timed out.", &["timed out", "timeout"]),
        (
            "Provider connection failed.",
            &[
                "connection error",
                "connection reset",
                "network error",
                "econnreset",
            ],
        ),
        (
            "Provider rate limit was reached.",
            &["rate limit", "too many requests", "429"],
        ),
        (
            "Provider service was unavailable.",
            &[
                "at capacity",
                "overloaded",
                "internal server error",
                " 500",
                " 502",
                "503",
                " 504",
            ],
        ),
        (
            "Provider authentication failed.",
            &[
                "authentication",
                "authenticate",
                "unauthorized",
                "invalid api key",
            ],
        ),
    ];
    table
        .iter()
        .find(|(_, patterns)| patterns.iter().any(|p| lower.contains(p)))
        .map(|(message, _)| *message)
}

/// Only allowlisted fields of the last CLI provider error envelope in the output.
pub fn provider_issue(output: &str) -> Map<String, Value> {
    let mut issue = Map::new();
    let mut index = output.find('{');
    while let Some(at) = index {
        let payload = serde_json::Deserializer::from_str(&output[at..])
            .into_iter::<Value>()
            .next()
            .and_then(Result::ok);
        if let Some(Value::Object(payload)) = &payload {
            let mut candidate = Map::new();
            if let Some(Value::Object(error)) = payload.get("error") {
                if let Some(status) = payload.get("status").and_then(Value::as_i64)
                    && payload["status"].is_i64()
                    && (100..=599).contains(&status)
                {
                    candidate.insert("provider_status".into(), json!(status));
                }
                if let Some(code) = safe_provider_text(error.get("code").unwrap_or(&Value::Null)) {
                    candidate.insert("provider_error_code".into(), json!(code));
                }
                if let Some(message) =
                    safe_provider_text(error.get("message").unwrap_or(&Value::Null))
                {
                    candidate.insert("provider_error_message".into(), json!(message));
                }
            } else if payload.get("is_error") == Some(&json!(true)) {
                let code = payload
                    .get("subtype")
                    .and_then(Value::as_str)
                    .filter(|c| PROVIDER_CODE.is_match(c));
                if let Some(code) = code {
                    candidate.insert("provider_error_code".into(), json!(code));
                }
                let message = if code == Some("error_max_structured_output_retries") {
                    Some("Provider could not produce schema-valid output.")
                } else {
                    canonical_provider_message(payload.get("result").unwrap_or(&Value::Null))
                };
                if let Some(message) = message {
                    candidate.insert("provider_error_message".into(), json!(message));
                }
            }
            if !candidate.is_empty() {
                issue = candidate;
            }
        }
        index = output[at + 1..].find('{').map(|i| at + 1 + i);
    }
    issue
}

static FENCED_OBJECT: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(&format!(
        "(?s){}",
        py::pattern(r"```(?:json)?\s*(\{.*?\})\s*```")
    ))
    .unwrap()
});
static WHOLE_FENCE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(&format!(
        r"(?s)\A(?:{})\z",
        py::pattern(r"\s*```(?:json)?\s*(\{.*\})\s*```\s*")
    ))
    .unwrap()
});

/// A judge JSON object pulled out of CLI text: a fenced object first, else the first valid
/// object at any `{`, preferring one with a `score` (`_extract_json`).
pub fn extract_json(text: &str) -> Map<String, Value> {
    for found in FENCED_OBJECT.captures_iter(text) {
        if let Ok(Value::Object(map)) = serde_json::from_str(&found[1]) {
            return map;
        }
    }
    let mut best: Option<Map<String, Value>> = None;
    let mut index = text.find('{');
    while let Some(at) = index {
        if let Some(Ok(Value::Object(map))) = serde_json::Deserializer::from_str(&text[at..])
            .into_iter::<Value>()
            .next()
        {
            if map.contains_key("score") {
                return map;
            }
            best.get_or_insert(map);
        }
        index = text[at + 1..].find('{').map(|i| at + 1 + i);
    }
    best.unwrap_or_default()
}

fn unwrap_whole_json_fence(text: &str) -> String {
    match WHOLE_FENCE.captures(text) {
        Some(found) => found[1].to_string(),
        None => text.to_string(),
    }
}

/// Python's `f"{seconds:g}"` for the timeouts used here.
fn g(seconds: f64) -> String {
    if seconds.fract() == 0.0 && seconds.abs() < 1e16 {
        format!("{}", seconds as i64)
    } else {
        format!("{seconds}")
    }
}

#[derive(Debug)]
pub enum CliError {
    Cancelled,
    /// The CLI rejected schema output; the call falls back to plain JSON.
    SchemaUnsupported {
        request_count: u32,
    },
    Process {
        message: String,
        provider_issue: Map<String, Value>,
        request_count: u32,
    },
    /// The CLI couldn't run: the Python exception's name and the error's text.
    Io(&'static str, String),
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CliError::Cancelled => f.write_str("cancelled"),
            CliError::SchemaUnsupported { .. } => f.write_str("schema_output_unsupported"),
            CliError::Process { message, .. } => f.write_str(message),
            CliError::Io(_, text) => f.write_str(text),
        }
    }
}

impl From<std::io::Error> for CliError {
    fn from(error: std::io::Error) -> Self {
        let name = match error.kind() {
            std::io::ErrorKind::NotFound => "FileNotFoundError",
            std::io::ErrorKind::PermissionDenied => "PermissionError",
            _ => "OSError",
        };
        CliError::Io(name, error.to_string())
    }
}

fn signal_group(pid: u32, signal: i32) {
    // The child leads its own process group, so the CLI's helpers stop with it.
    unsafe {
        libc::killpg(pid as i32, signal);
    }
}

/// Runs one CLI to its end, its timeout, or cancellation; returns stdout, stderr, and the exit
/// code. The CLI runs in its own process group, which cancellation TERMs, then KILLs after 5 s.
fn run_process(
    argv: &[String],
    stdin: &str,
    env: &BTreeMap<String, String>,
    cwd: &PathBuf,
    timeout: f64,
    cancel: &AtomicBool,
) -> Result<(String, String, i32), CliError> {
    if cancel.load(Ordering::SeqCst) {
        return Err(CliError::Cancelled);
    }
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .env_clear()
        .envs(env)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()?;
    let pid = child.id();
    let mut input = child.stdin.take().unwrap();
    let text = stdin.to_string();
    let writer = std::thread::spawn(move || {
        if !text.is_empty() {
            let _ = input.write_all(text.as_bytes());
        }
    });
    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let out = drain(Box::new(child.stdout.take().unwrap()));
    let err = drain(Box::new(child.stderr.take().unwrap()));
    let deadline = Instant::now() + Duration::from_secs_f64(timeout);
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if cancel.load(Ordering::SeqCst) {
            signal_group(pid, libc::SIGTERM);
            let waited = Instant::now();
            while child.try_wait()?.is_none() {
                if waited.elapsed() > Duration::from_secs(5) {
                    signal_group(pid, libc::SIGKILL);
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            return Err(CliError::Cancelled);
        }
        if Instant::now() > deadline {
            signal_group(pid, libc::SIGKILL);
            timed_out = true;
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    if cancel.load(Ordering::SeqCst) {
        return Err(CliError::Cancelled);
    }
    let _ = writer.join();
    let stdout = out.join().unwrap_or_default();
    let mut stderr = err.join().unwrap_or_default();
    if timed_out {
        stderr = py::strip(&format!(
            "{stderr}\nprocess timed out after {}s",
            g(timeout)
        ))
        .to_string();
    }
    let code = std::os::unix::process::ExitStatusExt::signal(&status)
        .map_or_else(|| status.code().unwrap_or(-1), |signal| -signal);
    Ok((stdout, stderr, code))
}

/// A judge client over one confined local CLI (`CliJudgeClient`).
pub struct CliJudge {
    pub provider: Provider,
    pub paths: Paths,
    pub timeout: f64,
    /// The parent environment the child's essentials come from.
    pub source_env: BTreeMap<String, String>,
    pub cancel: AtomicBool,
    /// The first retry waits this long, doubling after.
    pub retry_base_delay: Duration,
}

impl CliJudge {
    pub fn new(provider: Provider) -> CliJudge {
        CliJudge {
            provider,
            paths: Paths::from_env(),
            timeout: 360.0,
            source_env: std::env::vars().collect(),
            cancel: AtomicBool::new(false),
            retry_base_delay: Duration::from_secs(5),
        }
    }

    pub fn chat_json(
        &self,
        model: &str,
        messages: &[Message],
        schema: Option<&JsonSchemaSpec>,
        activity: Activity,
    ) -> Result<(Map<String, Value>, JudgeResponse), CliError> {
        let messages = match schema {
            Some(spec) => json_output_contract_messages(messages, spec),
            None => messages.to_vec(),
        };
        let join = |role: &str| {
            messages
                .iter()
                .filter(|m| m.role == role)
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n\n")
        };
        let env = prepare_env(&self.paths, self.provider, &self.source_env)?;
        let schema_path = match schema {
            Some(spec) if self.provider.schema_file() => Some(self.write_schema_file(spec)?),
            _ => None,
        };
        let call = Call {
            model: model.into(),
            system: join("system"),
            user: join("user"),
            env,
            schema: schema.cloned(),
            schema_path,
        };
        let found = match self.invoke(&call, activity) {
            Ok((parsed, content, raw, count)) => Ok((
                parsed,
                content,
                raw,
                count,
                if schema.is_some() {
                    "json_schema"
                } else {
                    "json_object"
                },
                None,
            )),
            Err(CliError::SchemaUnsupported { request_count }) if schema.is_some() => {
                let plain = Call {
                    schema: None,
                    schema_path: None,
                    ..call
                };
                match self.invoke(&plain, activity) {
                    Ok((parsed, content, raw, count)) => Ok((
                        parsed,
                        content,
                        raw,
                        request_count + count,
                        "json_object_fallback",
                        Some("schema_output_unsupported"),
                    )),
                    Err(CliError::Process {
                        message,
                        provider_issue,
                        request_count: more,
                    }) => Err(CliError::Process {
                        message,
                        provider_issue,
                        request_count: request_count + more,
                    }),
                    Err(other) => Err(other),
                }
            }
            Err(other) => Err(other),
        };
        let (parsed, content, raw, count, mode, reason) = found?;
        Ok((
            parsed,
            JudgeResponse {
                content,
                model: model.into(),
                output_mode: mode,
                schema_name: schema.map(|s| s.name.clone()),
                schema_fallback_reason: reason,
                transport_request_count: count,
                raw_output_digest: raw_output_digest(&raw),
                usage: Map::new(),
                response_diagnostics: Vec::new(),
            },
        ))
    }

    /// Writes Codex's output schema inside the confined workspace; removed when the call ends.
    fn write_schema_file(&self, spec: &JsonSchemaSpec) -> std::io::Result<PathBuf> {
        let file = tempfile::Builder::new()
            .prefix(".judge-output-schema-")
            .suffix(".json")
            .tempfile_in(&self.paths.cwd)?;
        let (mut stream, path) = file.keep().map_err(|e| e.error)?;
        stream.write_all(
            dumps(
                &super::inference::strict_compatible_schema(&spec.schema),
                &PY_DUMPS,
            )
            .as_bytes(),
        )?;
        Ok(path)
    }

    fn invoke(
        &self,
        call: &Call,
        activity: Activity,
    ) -> Result<(Map<String, Value>, String, String, u32), CliError> {
        let result = self.attempts(call, activity);
        if let Some(path) = &call.schema_path {
            let _ = std::fs::remove_file(path);
        }
        result
    }

    fn attempts(
        &self,
        call: &Call,
        activity: Activity,
    ) -> Result<(Map<String, Value>, String, String, u32), CliError> {
        let sent = call.sent(self.provider);
        let schema = call.schema.is_some();
        let output_mode = if schema { "json_schema" } else { "json_object" };
        // One transport event (`_emit_transport`); `details` follow the common fields.
        let emit = |phase: &str,
                    message: String,
                    request_attempt: u32,
                    elapsed: Duration,
                    stdout: &str,
                    stderr: &str,
                    output_sha256: String,
                    details: Map<String, Value>| {
            let mut event = Map::new();
            event.insert("phase".into(), json!(phase));
            event.insert("message".into(), json!(message));
            event.insert("model".into(), json!(call.model));
            event.insert("request_attempt".into(), json!(request_attempt));
            event.insert("max_attempts".into(), json!(MAX_CLI_RETRIES + 1));
            event.insert(
                "elapsed_seconds".into(),
                json!((elapsed.as_secs_f64() * 1000.0).round() / 1000.0),
            );
            event.insert("stdout_chars".into(), json!(stdout.chars().count()));
            event.insert("stderr_chars".into(), json!(stderr.chars().count()));
            event.insert("prompt_characters".into(), json!(sent.chars().count()));
            event.insert("output_mode".into(), json!(output_mode));
            event.insert("output_sha256".into(), json!(output_sha256));
            event.extend(details);
            activity(Value::Object(event));
        };
        let invocation_started = Instant::now();
        let mut last: Option<CliError> = None;
        for index in 0..=MAX_CLI_RETRIES {
            let started = Instant::now();
            let attempt = attempt(&self.paths, self.provider, call)?;
            let ran = run_process(
                &attempt.argv,
                &attempt.stdin,
                &call.env,
                &attempt.cwd,
                self.timeout,
                &self.cancel,
            );
            finish_attempt(&attempt, &call.env);
            let (stdout, stderr, code) = ran?;
            let elapsed = started.elapsed();
            if code == 0 {
                let (parsed, content) = self.decode_output(&stdout, schema);
                if index > 0 {
                    emit(
                        "transport_recovered",
                        format!(
                            "{} recovered on request attempt {} of {}",
                            call.model,
                            index + 1,
                            MAX_CLI_RETRIES + 1
                        ),
                        index + 1,
                        invocation_started.elapsed(),
                        &stdout,
                        &stderr,
                        raw_output_digest(&stdout),
                        Map::new(),
                    );
                }
                return Ok((parsed, content, stdout, index + 1));
            }
            let diagnostic = failure_diagnostic(&stdout, &stderr, &sent);
            if schema && explicit_schema_rejection_reason(&tail(&diagnostic)).is_some() {
                return Err(CliError::SchemaUnsupported {
                    request_count: index + 1,
                });
            }
            last = Some(CliError::Process {
                message: format!(
                    "{} judge exited {code}: error_category={} process_output_sha256={}",
                    attempt.argv[0],
                    process_error_category(&diagnostic, schema),
                    raw_output_digest(&diagnostic)
                ),
                provider_issue: provider_issue(&tail(&diagnostic)),
                request_count: index + 1,
            });
            let mut issue = Map::new();
            issue.insert(
                "error_category".into(),
                json!(process_error_category(&diagnostic, schema)),
            );
            issue.insert("retry_reason".into(), json!(retry_reason(&diagnostic)));
            issue.insert("exit_code".into(), json!(code));
            issue.extend(provider_issue(&tail(&diagnostic)));
            let digest = raw_output_digest(&diagnostic);
            if index < MAX_CLI_RETRIES && is_retryable(&diagnostic) {
                emit(
                    "transport_retry",
                    format!(
                        "{} request failed after {:.1}s; retrying attempt {} of {}",
                        call.model,
                        elapsed.as_secs_f64(),
                        index + 2,
                        MAX_CLI_RETRIES + 1
                    ),
                    index + 2,
                    elapsed,
                    &stdout,
                    &stderr,
                    digest,
                    issue,
                );
                self.wait_before_retry(self.retry_base_delay * 2u32.pow(index))?;
                continue;
            }
            emit(
                "transport_failed",
                format!(
                    "{} failed after {} request attempt{}",
                    call.model,
                    index + 1,
                    if index > 0 { "s" } else { "" }
                ),
                index + 1,
                invocation_started.elapsed(),
                &stdout,
                &stderr,
                digest,
                issue,
            );
            break;
        }
        Err(last.expect("an attempt ran"))
    }

    fn wait_before_retry(&self, delay: Duration) -> Result<(), CliError> {
        let deadline = Instant::now() + delay;
        loop {
            if self.cancel.load(Ordering::SeqCst) {
                return Err(CliError::Cancelled);
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(());
            }
            std::thread::sleep((deadline - now).min(Duration::from_millis(250)));
        }
    }

    fn decode_output(&self, stdout: &str, strict: bool) -> (Map<String, Value>, String) {
        let mut content = stdout.to_string();
        if self.provider.envelope() {
            let envelope: Option<Value> = serde_json::from_str(stdout).ok();
            if strict {
                let Some(structured) = envelope
                    .as_ref()
                    .and_then(|e| e.as_object())
                    .and_then(|e| e.get("structured_output"))
                else {
                    return (Map::new(), stdout.to_string());
                };
                let content = match structured {
                    Value::String(text) => text.clone(),
                    other => dumps(
                        other,
                        &Style {
                            sort_keys: false,
                            ensure_ascii: false,
                            indent: None,
                            compact: false,
                        },
                    ),
                };
                return (parse_exact_json_object(&content), content);
            }
            if let Some(result) = envelope
                .as_ref()
                .and_then(|e| e.as_object())
                .and_then(|e| e.get("result"))
            {
                content = py::str_of(result);
            }
        }
        if strict {
            if self.provider.fenced() {
                content = unwrap_whole_json_fence(&content);
            }
            return (parse_exact_json_object(&content), content);
        }
        (extract_json(&content), content)
    }
}
