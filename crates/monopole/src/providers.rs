//! Whether each model provider Monopole calls is signed in, checked without calling a model
//! (`plugin/providers.py`), and the last check and sign-in as `providers` prints them and
//! `status` turns into blockers.
//!
//! Each local CLI runs its own status command in the environment judging gives it, so the check
//! sees the same stored login a judge call would. `claude auth status` and `devin models` ask the
//! provider; `codex login status` only reads Codex's saved file, so an expired Codex login still
//! reads as signed in. W&B and OpenAI keys are checked with `GET /models`, which spends nothing.
//! The result goes to `<state folder>/providers.json`.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jiff::{SignedDuration, Timestamp};
use monopole_ces::canonical_json::{INDENTED_ASCII, dumps};
use monopole_eval::judges::cli::{Paths, Provider, prepare_env};
use monopole_eval::judges::inference::{inference_base, openai_base};
use serde_json::{Value, json};

use crate::cards::DETAIL_LIMIT;
use crate::failure::Result as Outcome;
use crate::state::{process_alive, read_json, state_dir, write_atomic};
use crate::text::{one_line, py_splitlines, py_strip};

pub const CHECK_TIMEOUT: Duration = Duration::from_secs(10);
const CODEX_NOTE: &str =
    "Codex checks only its saved login file, so an expired login still reads as signed in.";

/// `claude auth status --text`'s own wording for a missing login.
const CLAUDE_SIGNED_OUT: &str = "Not logged in. Run claude auth login to authenticate.";

pub fn title(provider: &str) -> &'static str {
    match provider {
        "claude" => "Claude",
        "codex" => "Codex",
        "devin" => "Devin",
        "wandb" => "W&B Inference",
        "openai" => "OpenAI",
        _ => "",
    }
}

fn result(provider: &str, state: &str, detail: Option<&str>) -> Value {
    json!({
        "id": provider,
        "title": title(provider),
        "state": state,
        "detail": one_line(detail, DETAIL_LIMIT),
    })
}

/// Python's `shutil.which(name, path=path)`: the first executable file named `name` in a PATH
/// folder, or `name` itself when it holds a slash.
pub fn which(name: &str, path: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let executable = |candidate: &Path| {
        std::fs::metadata(candidate)
            .is_ok_and(|found| found.is_file() && found.permissions().mode() & 0o111 != 0)
    };
    if name.contains('/') {
        return executable(Path::new(name)).then(|| PathBuf::from(name));
    }
    path.split(':')
        .map(|folder| Path::new(if folder.is_empty() { "." } else { folder }).join(name))
        .find(|candidate| executable(candidate))
}

/// The parent environment a child's essentials come from.
pub fn parent_env() -> BTreeMap<String, String> {
    std::env::vars().collect()
}

/// Runs `argv` to its end or `timeout`; stdout, stderr, and the exit code, or None on timeout.
fn run_captured(
    program: &Path,
    argv: &[&str],
    env: &BTreeMap<String, String>,
    timeout: Duration,
) -> std::io::Result<Option<(String, String, Option<i32>)>> {
    let mut child = Command::new(program)
        .args(&argv[1..])
        .env_clear()
        .envs(env)
        .current_dir(std::env::temp_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let out = drain(Box::new(child.stdout.take().unwrap()));
    let err = drain(Box::new(child.stderr.take().unwrap()));
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let stdout = out.join().unwrap_or_default();
    let stderr = err.join().unwrap_or_default();
    Ok(Some((stdout, stderr, status.code())))
}

fn first_line(texts: &[&str]) -> Option<String> {
    texts
        .iter()
        .flat_map(|text| py_splitlines(text))
        .find(|line| !py_strip(line).is_empty())
        .map(str::to_string)
}

fn check_cli(provider: Provider, argv: &[&str]) -> Value {
    let name = provider.name();
    let env = match prepare_env(&Paths::from_env(), provider, &parent_env()) {
        Ok(env) => env,
        Err(error) => {
            return result(
                name,
                "unknown",
                Some(&format!("{} could not start: {error}", argv.join(" "))),
            );
        }
    };
    let path = env.get("PATH").cloned().unwrap_or_default();
    let Some(program) = which(argv[0], &path) else {
        return result(
            name,
            "not_installed",
            Some(&format!("{} is not on PATH", argv[0])),
        );
    };
    let command = argv.join(" ");
    let (stdout, stderr, code) = match run_captured(&program, argv, &env, CHECK_TIMEOUT) {
        Ok(Some(finished)) => finished,
        Ok(None) => {
            return result(
                name,
                "unknown",
                Some(&format!(
                    "{command} did not answer in {} s",
                    CHECK_TIMEOUT.as_secs()
                )),
            );
        }
        Err(error) => {
            return result(
                name,
                "unknown",
                Some(&format!("{command} could not start: {error}")),
            );
        }
    };
    // Claude prints JSON whose loggedIn decides: one report has the command exit non-zero while
    // signed in. Its first line is only "{", so a signed-out detail never quotes it.
    let claude = match provider {
        Provider::Claude => serde_json::from_str::<Value>(&stdout).ok(),
        _ => None,
    };
    let signed_in = match claude.as_ref().and_then(|status| status.get("loggedIn")) {
        Some(logged_in) => logged_in == &json!(true),
        None => code == Some(0),
    };
    if signed_in {
        let note = (provider == Provider::Codex).then_some(CODEX_NOTE);
        return result(name, "signed_in", note);
    }
    let detail = match &claude {
        Some(status) if status.get("loggedIn") == Some(&json!(false)) => {
            Some(CLAUDE_SIGNED_OUT.to_string())
        }
        Some(_) => first_line(&[&stderr]),
        None => first_line(&[&stderr, &stdout]),
    }
    .unwrap_or_else(|| format!("{command} reports no login"));
    result(name, "signed_out", Some(&detail))
}

/// How `GET <base>/models` with these headers went: its HTTP status, or why it failed.
pub fn get_models(base: &str, headers: &[(&str, String)]) -> std::result::Result<u16, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(CHECK_TIMEOUT))
        .build()
        .into();
    let mut request = agent.get(format!("{base}/models"));
    for (name, value) in headers {
        request = request.header(*name, value);
    }
    request
        .call()
        .map(|response| response.status().as_u16())
        .map_err(|error| error.to_string())
}

fn check_key(provider: &str, base: &str, headers: &[(&str, String)]) -> Value {
    let url = format!("{base}/models");
    match get_models(base, headers) {
        Err(error) => result(
            provider,
            "unknown",
            Some(&format!("GET {url} failed: {error}")),
        ),
        Ok(200) => result(provider, "signed_in", None),
        Ok(status @ (401 | 403)) => result(
            provider,
            "signed_out",
            Some(&format!("The key was refused (HTTP {status})")),
        ),
        Ok(status) => result(
            provider,
            "unknown",
            Some(&format!("GET {url} answered HTTP {status}")),
        ),
    }
}

/// The headers W&B Inference takes for a key: bearer auth and the project it bills.
pub fn wandb_headers(key: &str) -> Vec<(&'static str, String)> {
    let (entity, project) = crate::ces::inference_project();
    vec![
        ("Authorization", format!("Bearer {key}")),
        ("OpenAI-Project", format!("{entity}/{project}")),
    ]
}

fn check_wandb() -> Value {
    match monopole_ces::client::api_key() {
        None => result(
            "wandb",
            "no_key",
            Some("No W&B API key found. Set WANDB_API_KEY or add api.wandb.ai to ~/.netrc"),
        ),
        Some(key) => check_key("wandb", &inference_base(), &wandb_headers(&key)),
    }
}

fn check_openai() -> Value {
    match std::env::var("OPENAI_API_KEY")
        .ok()
        .filter(|key| !key.is_empty())
    {
        None => result("openai", "no_key", Some("OPENAI_API_KEY is not set")),
        Some(key) => check_key(
            "openai",
            &openai_base(),
            &[("Authorization", format!("Bearer {key}"))],
        ),
    }
}

/// Runs every check at once, saves the result in the state folder, and returns it.
pub fn check_providers() -> Outcome<Value> {
    let providers: Vec<Value> = std::thread::scope(|scope| {
        let checks = [
            scope.spawn(|| check_cli(Provider::Claude, &["claude", "auth", "status"])),
            scope.spawn(|| check_cli(Provider::Codex, &["codex", "login", "status"])),
            // `devin auth status` only looks for the credentials file and exits 0 either way.
            scope.spawn(|| check_cli(Provider::Devin, &["devin", "models"])),
            scope.spawn(check_wandb),
            scope.spawn(check_openai),
        ];
        checks
            .map(|check| check.join().expect("a check never panics"))
            .into()
    });
    let found = json!({
        "format": 1,
        "checked_at": crate::now_iso(),
        "providers": providers,
    });
    write_atomic(
        &state_dir().join("providers.json"),
        &(dumps(&found, &INDENTED_ASCII) + "\n"),
    )?;
    Ok(found)
}

/// A check older than this no longer blocks anything in Prompting Time; the user rechecks it.
const BLOCKER_MAX_AGE: SignedDuration = SignedDuration::from_hours(24);

/// The last saved check, or an empty one before the first.
pub fn last_check() -> Value {
    read_json(&state_dir().join("providers.json"))
        .unwrap_or_else(|| json!({"format": 1, "checked_at": null, "providers": []}))
}

/// The last sign-in's state. A waiting sign-in whose action process is gone, as when Prompting
/// Time quit, reads as stopped.
pub fn current_sign_in() -> Value {
    let Some(mut found) = read_json(&state_dir().join("sign-in.json")) else {
        return Value::Null;
    };
    let stopped = found.get("state") == Some(&json!("waiting")) && !process_alive(found.get("pid"));
    if stopped && let Some(map) = found.as_object_mut() {
        map.insert("state".into(), json!("stopped"));
        map.insert(
            "message".into(),
            json!("The sign-in stopped without finishing."),
        );
    }
    found
}

/// Python's `datetime.fromisoformat` for the offset timestamps Monopole writes.
pub fn parse_time(text: &str) -> Result<Timestamp, String> {
    text.parse::<Timestamp>()
        .map_err(|error| format!("Invalid isoformat string: {text:?} ({error})"))
}

/// Status-format blockers for the providers a check in the last day found signed out, and for a
/// missing W&B key, which every run needs for CES.
pub fn blockers(now: Timestamp) -> Result<Vec<Value>, String> {
    let check = last_check();
    let Some(checked_at) = check
        .get("checked_at")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
    else {
        return Ok(Vec::new());
    };
    if now.duration_since(parse_time(checked_at)?) > BLOCKER_MAX_AGE {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    let providers = check.get("providers").and_then(Value::as_array);
    for provider in providers.into_iter().flatten() {
        let state = provider.get("state").and_then(Value::as_str).unwrap_or("");
        let id = provider.get("id").and_then(Value::as_str).unwrap_or("");
        let title = match state {
            "signed_out" => format!(
                "{} is signed out",
                provider.get("title").and_then(Value::as_str).unwrap_or("")
            ),
            "no_key" if id == "wandb" => "No W&B API key".to_string(),
            _ => continue,
        };
        found.push(json!({
            "id": format!("{id}-{}", state.replace('_', "-")),
            "title": title,
            "dot": "error",
            "route": "/providers",
            "action": "check-providers",
        }));
    }
    Ok(found)
}
