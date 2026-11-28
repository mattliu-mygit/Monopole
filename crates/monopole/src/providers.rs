//! The last provider sign-in check and sign-in, as `providers` prints them and `status` turns into
//! blockers (`plugin/providers.py`, `plugin/signin.py` `current`). Checking and signing in stay in
//! Python for now.

use jiff::{SignedDuration, Timestamp};
use serde_json::{Value, json};

use crate::state::{process_alive, read_json, state_dir};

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
