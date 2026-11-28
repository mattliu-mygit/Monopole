//! Each Tools-screen tool's last run, from `<state folder>/tools.json` (`plugin/tools.py`
//! `last_runs`). Running the tools stays in Python for now.

use serde_json::{Value, json};

use crate::state::{process_alive, read_json, state_dir};

/// Each tool's last run. A run whose process is gone without finishing reads as stopped.
pub fn last_runs() -> Value {
    let mut tools = read_json(&state_dir().join("tools.json"))
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    for entry in tools
        .as_object_mut()
        .into_iter()
        .flat_map(|map| map.values_mut())
    {
        let Some(entry) = entry.as_object_mut() else {
            continue;
        };
        if entry.get("state") == Some(&json!("running")) && !process_alive(entry.get("pid")) {
            entry.insert("state".into(), json!("stopped"));
            entry.insert(
                "output".into(),
                json!("The tool stopped without finishing."),
            );
        }
    }
    json!({"format": 1, "tools": tools})
}
