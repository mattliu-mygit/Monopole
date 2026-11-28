//! Monopole's state folder, the files in it, and the run database's path (`plugin/settings.py`).

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::failure::Result;

/// The user's home folder, `$HOME`, as Python's `Path.home()` reads it.
pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

/// `path` with a leading `~` replaced by the home folder (Python's `expanduser`).
pub fn expand_user(path: &str) -> PathBuf {
    if path == "~" {
        home()
    } else if let Some(rest) = path.strip_prefix("~/") {
        home().join(rest)
    } else {
        PathBuf::from(path)
    }
}

/// `$XDG_STATE_HOME/monopole`, else `~/.local/state/monopole`: the folder Prompting Time watches
/// and passes XDG_STATE_HOME for. A relative XDG_STATE_HOME is ignored.
pub fn state_dir() -> PathBuf {
    let root = match std::env::var("XDG_STATE_HOME") {
        Ok(base) if !base.is_empty() && Path::new(&base).is_absolute() => PathBuf::from(base),
        _ => home().join(".local").join("state"),
    };
    root.join("monopole")
}

/// Writes through a temporary file (mode 600) and a rename, so a reader never sees half a file.
pub fn write_atomic(path: &Path, text: &str) -> Result<()> {
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let mut file = tempfile::Builder::new()
        .prefix(&format!(".{name}."))
        .tempfile_in(parent)?;
    file.write_all(text.as_bytes())?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

/// Whether `pid`, as a state file recorded it, names a running process.
pub fn process_alive(pid: Option<&Value>) -> bool {
    let Some(pid) = pid.and_then(Value::as_i64) else {
        return false;
    };
    if pid <= 1 || pid > i64::from(i32::MAX) {
        return false;
    }
    // SAFETY: kill with signal 0 only checks whether the process exists.
    let result = unsafe { libc::kill(pid as libc::pid_t, 0) };
    result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// A JSON file in the state folder, or None when it is missing or not JSON.
pub fn read_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}
