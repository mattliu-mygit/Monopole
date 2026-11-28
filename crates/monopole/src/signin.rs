//! Provider sign-in from Prompting Time (`plugin/signin.py`): runs a local CLI's own login
//! command without a terminal.
//!
//! `sign-in --item <provider>` is a confirmed action. It starts `claude auth login`, `codex
//! login`, or `devin auth login` with the user's own environment, so the login lands where judging
//! reads it, and waits until the command exits, the user cancels, or ten minutes pass. `--item
//! codex --device-auth` runs `codex login --device-auth`, which prints a link and a one-time code.
//! Starting either Codex login deletes the current Codex login at once, even when cancelled.
//!
//! While it waits, it keeps `<state folder>/sign-in.json` current: the provider, the first https
//! link the CLI printed, the one-time code a device-code sign-in printed, and whether the CLI asks
//! for a pasted code. `sign-in-code` writes `<state folder>/sign-in-code` (mode 600), which the
//! waiting action reads, deletes, and types into the CLI's stdin; `sign-in-cancel` writes
//! `<state folder>/sign-in-cancel`, and the waiting action stops the CLI. When the CLI exits, the
//! action checks every provider again and prints both results.

use std::io::{Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use monopole_ces::canonical_json::{INDENTED, INDENTED_ASCII, dumps};
use regex::Regex;
use serde_json::{Value, json};

use crate::cards::DETAIL_LIMIT;
use crate::failure::{Result, refused};
use crate::providers::{check_providers, current_sign_in, title, which};
use crate::state::{state_dir, write_atomic};
use crate::text::{one_line, py_isspace, py_splitlines, py_strip};

pub const PROVIDERS: [&str; 3] = ["claude", "codex", "devin"];
/// Codex's device code lasts 15 minutes; a browser sign-in normally takes under one.
const SIGN_IN_TIMEOUT_SECONDS: f64 = 600.0;
const POLL: Duration = Duration::from_millis(250);
const STOP_GRACE: Duration = Duration::from_secs(5);
const CODEX_WARNING: &str = "Starting sign-in removes the current Codex login, even if you cancel.";
const STATE_FILE: &str = "sign-in.json";
const CODE_FILE: &str = "sign-in-code";
const CANCEL_FILE: &str = "sign-in-cancel";

fn pattern(text: &str) -> Regex {
    Regex::new(text).expect("valid pattern")
}

static LINK: LazyLock<Regex> = LazyLock::new(|| pattern(r#"https://[^\s"'<>]+"#));
static ASKS_FOR_CODE: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?i)paste|enter (the )?code"));
static ANSI: LazyLock<Regex> = LazyLock::new(|| pattern(r"\x1b\[[0-9;?]*[ -/]*[@-~]"));
// `codex login --device-auth` prints "Enter this one-time code (expires in 15 minutes)" and, on
// the next line, the code, such as BUT6-0M8K4, possibly colored.
static DEVICE_CODE: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"one-time code[^\n]*\n\s*([A-Z0-9]+(?:-[A-Z0-9]+)+)\b"));

fn command(provider: &str, device_auth: bool) -> Result<Vec<&'static str>> {
    let argv = match provider {
        "claude" => vec!["claude", "auth", "login"],
        "codex" => vec!["codex", "login"],
        "devin" => vec!["devin", "auth", "login"],
        _ => {
            return Err(refused(format!(
                "Monopole signs in to {} only, not {provider}.",
                PROVIDERS.join(", ")
            )));
        }
    };
    if device_auth {
        if provider != "codex" {
            return Err(refused("Only Codex signs in with a device code."));
        }
        return Ok(vec!["codex", "login", "--device-auth"]);
    }
    Ok(argv)
}

fn waiting(provider: Option<&str>) -> Option<Value> {
    let found = current_sign_in();
    if found.is_null() || found["state"] != json!("waiting") {
        return None;
    }
    if provider.is_some_and(|provider| found["provider"] != json!(provider)) {
        return None;
    }
    Some(found)
}

/// The request the user confirms.
pub fn sign_in_request(provider: &str, device_auth: bool) -> Result<String> {
    let argv = command(provider, device_auth)?;
    let mut request = json!({
        "action": "sign-in",
        "provider": title(provider),
        "runs": argv.join(" "),
        "waits": format!(
            "until the browser sign-in finishes, at most {} min",
            SIGN_IN_TIMEOUT_SECONDS as u64 / 60
        ),
    });
    if provider == "codex" {
        request["warning"] = json!(CODEX_WARNING);
    }
    Ok(dumps(&request, &INDENTED) + "\n")
}

fn write_state(state: &Value) -> Result<()> {
    write_atomic(
        &state_dir().join(STATE_FILE),
        &(dumps(state, &INDENTED_ASCII) + "\n"),
    )
}

fn signal_group(child: &Child, signal: i32) -> bool {
    // SAFETY: the CLI leads its own process group (process_group(0)).
    unsafe { libc::killpg(child.id() as i32, signal) == 0 }
}

/// SIGTERM to the CLI's process group, then SIGKILL after the grace period.
fn stop(child: &mut Child) {
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        if !signal_group(child, signal) {
            return;
        }
        let started = Instant::now();
        while started.elapsed() < STOP_GRACE {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn take(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let _ = std::fs::remove_file(path);
    Some(text)
}

fn remove_hand_off_files(folder: &Path) {
    for name in [CODE_FILE, CANCEL_FILE] {
        let _ = std::fs::remove_file(folder.join(name));
    }
}

/// How long a sign-in may wait: ten minutes, or what black-box tests name in
/// `MONOPOLE_TEST_SIGN_IN_TIMEOUT`.
fn timeout() -> f64 {
    std::env::var("MONOPOLE_TEST_SIGN_IN_TIMEOUT")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(SIGN_IN_TIMEOUT_SECONDS)
}

/// Python's `int(seconds)` printed, or the float as Python prints it.
fn whole_seconds(seconds: f64) -> String {
    format!("{}", seconds.trunc() as i64)
}

/// Runs the provider's login command to its end, then checks every provider again.
pub fn sign_in(provider: &str, device_auth: bool) -> Result<Value> {
    let argv = command(provider, device_auth)?;
    if waiting(None).is_some() {
        return Err(refused(
            "Another sign-in is waiting; finish or cancel it first.",
        ));
    }
    let path = std::env::var("PATH").unwrap_or_default();
    let Some(program) = which(argv[0], &path) else {
        return Err(refused(format!(
            "{} is not on PATH, so Monopole can't start its sign-in.",
            argv[0]
        )));
    };
    let folder = state_dir();
    remove_hand_off_files(&folder);
    let mut state = json!({
        "format": 1,
        "provider": provider,
        "state": "waiting",
        "started_at": crate::now_iso(),
        "finished_at": null,
        "pid": std::process::id(),
        "link": null,
        "device_code": null,
        "asks_for_code": false,
        "message": null,
    });
    write_state(&state)?;
    let (reader, writer) = std::io::pipe()?;
    let mut child = Command::new(&program)
        .args(&argv[1..])
        .env("WEAVE_AGENT_ADAPTER_DISABLE", "1")
        .current_dir(std::env::temp_dir())
        .stdin(Stdio::piped())
        .stdout(writer.try_clone()?)
        .stderr(writer)
        .process_group(0)
        .spawn()?;
    let mut stdin = child.stdin.take();
    let output = Arc::new(Mutex::new(String::new()));
    let collected = Arc::clone(&output);
    // Collects the CLI's output as it comes, including a prompt with no newline after it.
    let reading = std::thread::spawn(move || {
        let mut reader = reader;
        let mut buffer = [0u8; 4096];
        while let Ok(count) = reader.read(&mut buffer) {
            if count == 0 {
                return;
            }
            let text = String::from_utf8_lossy(&buffer[..count]).into_owned();
            collected.lock().unwrap().push_str(&text);
        }
    });
    let limit = timeout();
    let deadline = Instant::now() + Duration::from_secs_f64(limit);
    let mut outcome: Option<(&str, Option<String>)> = None;
    while child.try_wait()?.is_none() {
        let text = ANSI.replace_all(&output.lock().unwrap(), "").into_owned();
        let link = match &state["link"] {
            Value::String(link) => Some(link.clone()),
            _ => LINK.find(&text).map(|found| found.as_str().to_string()),
        };
        let asks = state["asks_for_code"] == json!(true) || ASKS_FOR_CODE.is_match(&text);
        let device_code = match &state["device_code"] {
            Value::String(code) => Some(code.clone()),
            _ if device_auth => DEVICE_CODE
                .captures(&text)
                .map(|found| found[1].to_string()),
            _ => None,
        };
        let found = json!({"link": link, "asks_for_code": asks, "device_code": device_code});
        if ["link", "asks_for_code", "device_code"]
            .iter()
            .any(|key| found[key] != state[key])
        {
            for key in ["link", "asks_for_code", "device_code"] {
                state[key] = found[key].clone();
            }
            write_state(&state)?;
        }
        if let Some(code) = take(&folder.join(CODE_FILE))
            && let Some(input) = stdin.as_mut()
        {
            let line = format!("{}\n", py_strip(&code));
            if input
                .write_all(line.as_bytes())
                .and_then(|_| input.flush())
                .is_err()
            {
                stdin = None;
            }
        }
        if take(&folder.join(CANCEL_FILE)).is_some() {
            outcome = Some(("cancelled", Some("You cancelled the sign-in.".into())));
            stop(&mut child);
            break;
        }
        if Instant::now() > deadline {
            outcome = Some((
                "timed_out",
                Some(format!(
                    "The sign-in didn't finish in {} s.",
                    whole_seconds(limit)
                )),
            ));
            stop(&mut child);
            break;
        }
        std::thread::sleep(POLL);
    }
    if child.try_wait()?.is_none() {
        stop(&mut child);
    }
    drop(stdin);
    let status = child.try_wait()?;
    // The reader ends when every holder of the pipe's write end has exited.
    let joined = Instant::now();
    while !reading.is_finished() && joined.elapsed() < STOP_GRACE {
        std::thread::sleep(Duration::from_millis(10));
    }
    let outcome = outcome.unwrap_or_else(|| {
        let text = output.lock().unwrap().clone();
        let last = py_splitlines(&text)
            .into_iter()
            .rev()
            .find(|line| !line.chars().all(py_isspace))
            .map(str::to_string);
        let code = status.map_or(-1, |status| {
            status
                .signal()
                .map_or_else(|| status.code().unwrap_or(-1), |signal| -signal)
        });
        if code == 0 {
            ("signed_in", one_line(last.as_deref(), DETAIL_LIMIT))
        } else {
            let message = format!(
                "{} exited with {code}: {}",
                argv.join(" "),
                last.unwrap_or_default()
            );
            ("failed", one_line(Some(&message), DETAIL_LIMIT))
        }
    });
    state["state"] = json!(outcome.0);
    state["message"] = json!(outcome.1);
    state["finished_at"] = json!(crate::now_iso());
    write_state(&state)?;
    remove_hand_off_files(&folder);
    let check = check_providers()?;
    Ok(json!({"format": 1, "sign_in": state, "providers": check}))
}

/// Hands a pasted code to the waiting sign-in, which types it into the CLI.
pub fn send_code(provider: &str, code: &str) -> Result<Value> {
    command(provider, false)?;
    let code = py_strip(code);
    if code.is_empty() || code.chars().any(py_isspace) {
        return Err(refused("Paste the code as one word, with no spaces."));
    }
    if waiting(Some(provider)).is_none() {
        return Err(refused(format!(
            "No {} sign-in is waiting for a code.",
            title(provider)
        )));
    }
    write_atomic(&state_dir().join(CODE_FILE), &format!("{code}\n"))?;
    Ok(json!({"format": 1, "sent": true}))
}

pub fn cancel(provider: &str) -> Result<Value> {
    command(provider, false)?;
    if waiting(Some(provider)).is_none() {
        return Err(refused(format!(
            "No {} sign-in is waiting.",
            title(provider)
        )));
    }
    write_atomic(&state_dir().join(CANCEL_FILE), "cancel\n")?;
    Ok(json!({"format": 1, "cancelling": true}))
}
