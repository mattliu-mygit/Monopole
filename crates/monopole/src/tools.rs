//! Each Tools-screen tool's last run, from `<state folder>/tools.json` (`plugin/tools.py`
//! `last_runs`), and running a tool that records itself there (`run`).

use monopole_ces::canonical_json::{INDENTED_ASCII, dumps};
use serde_json::{Value, json};

use crate::failure::{Failure, Result, refused};
use crate::state::{process_alive, read_json, state_dir, write_atomic};
use crate::text::py_strip;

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

const OUTPUT_LIMIT: usize = 64 * 1024;

fn now() -> String {
    monopole_ces::time::DateTime::now().isoformat()
}

fn record(tool: &str, entry: &Value) -> Result<()> {
    let mut tools = last_runs()["tools"].clone();
    tools[tool] = entry.clone();
    write_atomic(
        &state_dir().join("tools.json"),
        &(dumps(&tools, &INDENTED_ASCII) + "\n"),
    )
}

/// How a failure reads in a tool's output, as Python prints an exception: its type and text.
fn exception(failure: &Failure) -> String {
    match failure {
        Failure::Configuration(text) => format!("ConfigurationError: {text}"),
        Failure::Ces(text) | Failure::CesStatus(_, text) => format!("CesError: {text}"),
        Failure::Refused(text) | Failure::RequestChanged(text) | Failure::ReviewConflict(text) => {
            format!("Refused: {text}")
        }
        Failure::Other(text) => format!("Error: {text}"),
        Failure::Exception(text) => text.clone(),
        Failure::Silent(code) => format!("exit {code}"),
    }
}

/// Runs a tool, recording it in tools.json when it starts and ends with what it printed, and
/// with its tables when it makes them (`plugin/tools.py` `run`). The command prints into the
/// buffer it gets and returns its exit code and tables; a failure is recorded and printed as
/// the tool's output, after what it printed before failing, not as the action's.
pub fn run(
    tool: &str,
    args: Value,
    makes_tables: bool,
    command: impl FnOnce(&mut String) -> Result<(i32, Option<Value>)>,
) -> Result<Value> {
    if last_runs()["tools"][tool]["state"] == "running" {
        return Err(refused(format!(
            "{tool} is already running; wait for it to finish."
        )));
    }
    let mut entry = json!({
        "state": "running",
        "args": args,
        "started_at": now(),
        "finished_at": null,
        "pid": std::process::id(),
        "exit_code": null,
        "output": null,
    });
    record(tool, &entry)?;
    let mut output = String::new();
    let (state, code, tables) = match command(&mut output) {
        Ok((code, tables)) => (if code == 0 { "done" } else { "failed" }, code, tables),
        Err(failure) => {
            output.push_str(&format!("\n{}\n", exception(&failure)));
            ("failed", 1, makes_tables.then(|| json!([])))
        }
    };
    output = py_strip(&output).to_string();
    if output.chars().count() > OUTPUT_LIMIT {
        output = output.chars().take(OUTPUT_LIMIT).collect::<String>() + "\n…";
    }
    entry["state"] = json!(state);
    entry["finished_at"] = json!(now());
    entry["exit_code"] = json!(code);
    entry["output"] = json!(output);
    if let Some(tables) = tables {
        entry["tables"] = tables;
    }
    record(tool, &entry)?;
    let mut answer = json!({"format": 1, "tool": tool});
    for (key, value) in entry.as_object().unwrap() {
        answer[key] = value.clone();
    }
    Ok(answer)
}
