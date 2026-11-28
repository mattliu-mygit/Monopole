//! API keys for W&B Inference and OpenAI, saved from Prompting Time (`plugin/keys.py`).
//!
//! Prompting Time gives an action only its arguments, so the page hands a key over in two calls
//! that keep it out of the process list for all but a moment: `stage-key` holds the key,
//! unchecked, in `<state folder>/staged-<provider>-key` (mode 600); `set-key` takes that file,
//! deleting it at once, checks the key with `GET /models`, which spends nothing, and saves it only
//! when the provider accepts it. A held key older than five minutes belongs to a hand-off the page
//! abandoned; it is never used, and the next `stage-key`, `set-key`, or `status` deletes it. From
//! a terminal, `set-key` with nothing staged reads the key from stdin. Nothing prints the key.
//!
//! W&B goes in the `api.wandb.ai` entry of `~/.netrc`, changing only that entry's password and
//! refusing unless Python's netrc reading of the old and new text agrees that nothing else
//! changed (`monopole_ces::netrc::checked_with_key`). OpenAI goes to `<state folder>/openai-key`,
//! which every action exports as OPENAI_API_KEY; saving it restarts Monopole's server unless a
//! run is mid-stage.

use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use monopole_ces::netrc::{EditRefused, checked_with_key};
use monopole_eval::judges::inference::{inference_base, openai_base};
use serde_json::{Value, json};

use crate::failure::{Result, refused};
use crate::providers::{get_models, wandb_headers};
use crate::state::{state_dir, write_atomic};
use crate::text::{py_isspace, py_strip};

const NETRC_MACHINE: &str = "api.wandb.ai";
const OPENAI_KEY_FILE: &str = "openai-key";

pub const KEY_PROVIDERS: [&str; 2] = ["wandb", "openai"];
const STAGED_KEY_MAX_AGE: Duration = Duration::from_secs(300);

pub fn read_key(text: &str) -> Result<String> {
    let key = py_strip(text);
    if key.is_empty() {
        return Err(refused("No key given; nothing saved."));
    }
    if key.chars().any(py_isspace) {
        return Err(refused("A key has no spaces; nothing saved."));
    }
    Ok(key.to_string())
}

/// Holds the key, unchecked, replacing any key held before.
pub fn stage_key(provider: &str, key: &str) -> Result<Value> {
    discard_stale_staged_keys();
    let key = read_key(key)?;
    write_atomic(
        &state_dir().join(format!("staged-{provider}-key")),
        &(key + "\n"),
    )?;
    Ok(json!({"format": 1, "staged": provider}))
}

/// Deletes every held key older than five minutes.
pub fn discard_stale_staged_keys() {
    let Ok(entries) = std::fs::read_dir(state_dir()) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !(name.starts_with("staged-") && name.ends_with("-key") && name.len() >= 11) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|metadata| metadata.modified())
            .ok()
            .and_then(|modified| SystemTime::now().duration_since(modified).ok())
            .is_some_and(|age| age > STAGED_KEY_MAX_AGE);
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// The key `stage-key` held for `provider` within five minutes, deleted now so it never outlives
/// this call; with none held, the key typed or piped on stdin.
pub fn take_key(provider: &str) -> Result<String> {
    discard_stale_staged_keys();
    let path = state_dir().join(format!("staged-{provider}-key"));
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let _ = std::fs::remove_file(&path);
            read_key(&text)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let mut text = String::new();
            if std::io::stdin().is_terminal() {
                text = read_hidden_line("Key: ")?;
            } else {
                std::io::stdin().read_to_string(&mut text)?;
            }
            read_key(&text)
        }
        Err(error) => Err(error.into()),
    }
}

/// One line from the terminal with echo off, as `getpass.getpass` reads it.
fn read_hidden_line(prompt: &str) -> std::io::Result<String> {
    eprint!("{prompt}");
    let fd = libc::STDIN_FILENO;
    // SAFETY: termios calls on stdin, which is a terminal here; the old mode is restored below.
    let mut old: libc::termios = unsafe { std::mem::zeroed() };
    let saved = unsafe { libc::tcgetattr(fd, &mut old) } == 0;
    if saved {
        let mut quiet = old;
        quiet.c_lflag &= !libc::ECHO;
        unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, &quiet) };
    }
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line);
    if saved {
        unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, &old) };
    }
    eprintln!();
    read.map(|_| line)
}

fn check(provider: &str, key: &str) -> Result<()> {
    let (base, headers) = if provider == "wandb" {
        (inference_base(), wandb_headers(key))
    } else {
        (
            openai_base(),
            vec![("Authorization", format!("Bearer {key}"))],
        )
    };
    let url = format!("{base}/models");
    match get_models(&base, &headers) {
        Err(error) => Err(refused(format!(
            "GET {url} failed ({error}); nothing saved."
        ))),
        Ok(status @ (401 | 403)) => Err(refused(format!(
            "{url} refused the key (HTTP {status}); nothing saved."
        ))),
        Ok(200) => Ok(()),
        Ok(status) => Err(refused(format!(
            "GET {url} answered HTTP {status}; nothing saved."
        ))),
    }
}

fn save_wandb(key: &str) -> Result<String> {
    use std::os::unix::fs::PermissionsExt;
    let link = crate::state::home().join(".netrc");
    let path: PathBuf = std::fs::canonicalize(&link).unwrap_or(link);
    let text = if path.exists() {
        std::fs::read_to_string(&path)?
    } else {
        String::new()
    };
    let refusal = "Edit ~/.netrc by hand; nothing saved.";
    let new_text = checked_with_key(&text, NETRC_MACHINE, key).map_err(|error| match error {
        EditRefused::Unreadable(error) => refused(format!(
            "~/.netrc doesn't parse ({}, line {}). {refusal}",
            error.msg, error.lineno
        )),
        EditRefused::Unsafe => refused(format!(
            "Monopole can't edit this ~/.netrc safely. {refusal}"
        )),
    })?;
    write_atomic(&path, &new_text)?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    Ok(format!("Saved in the {NETRC_MACHINE} entry of ~/.netrc."))
}

fn save_openai(key: &str, run_db: &Path) -> Result<String> {
    use std::os::unix::fs::PermissionsExt;
    let path = state_dir().join(OPENAI_KEY_FILE);
    write_atomic(&path, &format!("{key}\n"))?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    Ok(format!(
        "Saved in Monopole's state folder. {}",
        restart_for_new_key(run_db)?
    ))
}

/// Checks the key, saves it, and checks every provider again. The result names where the key
/// went, never the key.
pub fn set_key(provider: &str, key: &str, run_db: &Path) -> Result<Value> {
    check(provider, key)?;
    let mut saved = if provider == "wandb" {
        save_wandb(key)?
    } else {
        save_openai(key, run_db)?
    };
    if provider == "wandb" && std::env::var("WANDB_API_KEY").is_ok_and(|v| !v.is_empty()) {
        saved.push_str(
            " WANDB_API_KEY is set in Monopole's environment and still wins over ~/.netrc.",
        );
    }
    if provider == "openai" {
        // SAFETY: the provider checks that read it start after this, and nothing else runs.
        unsafe { std::env::set_var("OPENAI_API_KEY", key) };
    }
    Ok(json!({"format": 1, "saved": saved, "providers": crate::providers::check_providers()?}))
}

/// Exports the saved OpenAI key, if any, for this action and what it starts. Runs first in
/// `main`, before any thread.
pub fn apply_saved_keys() {
    let Ok(text) = std::fs::read_to_string(state_dir().join(OPENAI_KEY_FILE)) else {
        return;
    };
    let key = py_strip(&text);
    if !key.is_empty() {
        // SAFETY: called at startup, before the process starts any thread.
        unsafe { std::env::set_var("OPENAI_API_KEY", key) };
    }
}

/// The process holding `<state>/run.lock`, from its `pid` file, when that process is alive and
/// still runs monopole-run: a word of its command line ends in exactly `monopole-run`, since a
/// lock outlives a `kill -9` and its process ID can later belong to any program.
pub fn lock_holder(state: &Path) -> Option<i32> {
    let text = std::fs::read_to_string(state.join("run.lock").join("pid")).ok()?;
    let pid: i64 = py_strip(&text).parse().ok()?;
    if pid <= 1 || pid > i64::from(i32::MAX) {
        return None;
    }
    let found = std::process::Command::new("/bin/ps")
        .args(["-o", "command=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    let stdout = String::from_utf8_lossy(&found.stdout);
    stdout
        .split(py_isspace)
        .filter(|word| !word.is_empty())
        .any(|word| {
            Path::new(word)
                .file_name()
                .is_some_and(|name| name == "monopole-run")
        })
        .then_some(pid as i32)
}

/// Asks the monopole-run holding the state folder's lock to restart its server, which reads
/// saved keys when it starts, and says what happened. A restart would interrupt a run mid-stage,
/// so then it only says a restart is needed.
pub fn restart_for_new_key(run_db: &Path) -> Result<String> {
    if crate::cards::stage_running(run_db)? {
        return Ok(
            "A run is mid-stage, so Monopole's server wasn't restarted; restart Monopole in \
                   Prompting Time after the current run so it uses the key."
                .into(),
        );
    }
    let Some(pid) = lock_holder(&state_dir()) else {
        return Ok("Monopole's server isn't running; it uses the key when it starts.".into());
    };
    // SAFETY: SIGUSR1 to the lock holder, which restarts its server on it.
    unsafe { libc::kill(pid, libc::SIGUSR1) };
    Ok("Restarted Monopole's server so it uses the key.".into())
}
