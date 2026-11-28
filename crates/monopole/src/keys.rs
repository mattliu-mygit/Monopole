//! The first half of the API-key hand-off (`plugin/keys.py`): `stage-key` holds a key, unchecked,
//! in `<state folder>/staged-<provider>-key` (mode 600) for the `set-key` that follows, so the key
//! stays in the process list only briefly. A held key older than five minutes belongs to a
//! hand-off the page abandoned and is deleted by the next `stage-key`, `set-key`, or `status`.

use std::time::{Duration, SystemTime};

use serde_json::{Value, json};

use crate::failure::{Result, refused};
use crate::state::{state_dir, write_atomic};
use crate::text::{py_isspace, py_strip};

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
