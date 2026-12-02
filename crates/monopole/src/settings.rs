//! The plugin's settings (`plugin/settings.py`). Prompting Time draws a form from
//! `schemas/plugin-settings.json`, reads the values with `get-settings`, and saves changed fields
//! with `save-settings '<json>'`; they live in `<state folder>/settings.json`.

use std::path::PathBuf;

use monopole_ces::canonical_json::{INDENTED_ASCII, dumps};
use serde_json::{Value, json};

use crate::failure::{Result, configuration};
use crate::state::{expand_user, home, state_dir, write_atomic};

const PATH_SETTINGS: [&str; 3] = ["run_db", "target_registry", "sandbox_runtime"];
const CES_SETTINGS: [&str; 3] = ["url", "scope_ref", "dataset_id"];
/// Each `models` setting and the role its models must have.
const MODEL_SETTINGS: [(&str, &str); 4] = [
    ("judges", "judge"),
    ("ab_judges", "judge"),
    ("proposal_writer", "proposal_writer"),
    ("proposal_evaluator", "proposal_evaluator"),
];
pub const DEFAULT_PORT: i64 = 8787;

fn defaults() -> Value {
    json!({
        "run_db": "",
        "target_registry": "",
        "sandbox_runtime": "",
        "alert_webhook": "",
        "port": DEFAULT_PORT,
        "ces": {"url": "", "scope_ref": "", "dataset_id": ""},
        "models": {"judges": [], "ab_judges": [], "proposal_writer": "", "proposal_evaluator": ""},
    })
}

/// Python's `str.strip()`.
fn strip(text: &str) -> String {
    crate::text::py_strip(text).to_string()
}

/// The saved settings over the defaults: blank text and port 8787 where nothing is saved.
pub fn load() -> Result<Value> {
    let path = state_dir().join("settings.json");
    let settings = defaults();
    if !path.exists() {
        return Ok(settings);
    }
    let saved: Value = std::fs::read_to_string(&path)
        .map_err(|error| error.to_string())
        .and_then(|text| serde_json::from_str(&text).map_err(|error| error.to_string()))
        .map_err(|error| {
            configuration(format!("{} is not readable JSON: {error}", path.display()))
        })?;
    merge(settings, &saved, &path.display().to_string())
}

/// `settings` with `changes` applied, after checking each changed value's type.
fn merge(mut settings: Value, changes: &Value, source: &str) -> Result<Value> {
    let Some(changes) = changes.as_object() else {
        return Err(configuration(format!("{source} must be a JSON object")));
    };
    let merged = settings.as_object_mut().expect("defaults are an object");
    for (key, value) in changes {
        if PATH_SETTINGS.contains(&key.as_str()) {
            let Some(text) = value.as_str() else {
                return Err(configuration(format!("{key} must be text")));
            };
            merged.insert(key.clone(), json!(strip(text)));
        } else if key == "alert_webhook" {
            match value.as_str().map(strip) {
                Some(text) if text.is_empty() || text.starts_with("https://") => {
                    merged.insert(key.clone(), json!(text));
                }
                _ => {
                    return Err(configuration(
                        "alert_webhook must be blank or an https:// URL",
                    ));
                }
            }
        } else if key == "port" {
            match value.as_i64() {
                Some(port) if (1..=65535).contains(&port) => {
                    merged.insert(key.clone(), json!(port));
                }
                _ => {
                    return Err(configuration("port must be a whole number from 1 to 65535"));
                }
            }
        } else if key == "ces" {
            let Some(ces) = value.as_object() else {
                return Err(configuration("ces must be an object"));
            };
            for (ces_key, ces_value) in ces {
                match ces_value.as_str() {
                    Some(text) if CES_SETTINGS.contains(&ces_key.as_str()) => {
                        merged["ces"][ces_key] = json!(strip(text));
                    }
                    _ => {
                        return Err(configuration(format!(
                            "ces.{ces_key} is not a text setting"
                        )));
                    }
                }
            }
        } else if key == "models" {
            let Some(models) = value.as_object() else {
                return Err(configuration("models must be an object"));
            };
            for (model_key, model_value) in models {
                merged["models"][model_key] = model_setting(model_key, model_value)?;
            }
        } else {
            return Err(configuration(format!(
                "{key} is not one of Monopole's settings"
            )));
        }
    }
    Ok(settings)
}

/// One `models` setting, checked against every model the catalog lists: a model ID, or for the
/// judge panels one to three distinct IDs, each with the setting's role. Blank or empty keeps the
/// catalog's recommendation.
fn model_setting(key: &str, value: &Value) -> Result<Value> {
    let Some(&(_, role)) = MODEL_SETTINGS.iter().find(|(name, _)| *name == key) else {
        return Err(configuration(format!(
            "models.{key} is not one of Monopole's model settings"
        )));
    };
    let panel = key.ends_with("judges");
    let ids: Vec<String> = match value {
        Value::String(text) if !panel => vec![strip(text)]
            .into_iter()
            .filter(|id| !id.is_empty())
            .collect(),
        Value::Array(items) if panel => items
            .iter()
            .map(|item| item.as_str().map(strip))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| configuration(format!("models.{key} must be a list of model IDs")))?
            .into_iter()
            .filter(|id| !id.is_empty())
            .collect(),
        _ if panel => {
            return Err(configuration(format!(
                "models.{key} must be a list of model IDs"
            )));
        }
        _ => return Err(configuration(format!("models.{key} must be a model ID"))),
    };
    if ids.len() > 3 {
        return Err(configuration(format!(
            "models.{key} names at most three models"
        )));
    }
    let catalog = crate::catalog::model_catalog(|_| true, &Value::Null);
    for (index, id) in ids.iter().enumerate() {
        if ids[..index].contains(id) {
            return Err(configuration(format!("models.{key} names {id} twice")));
        }
        let model = catalog["available_models"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|model| model["id"] == json!(id));
        let Some(model) = model else {
            return Err(configuration(format!(
                "models.{key} names {id}, which is not in the model catalog"
            )));
        };
        if !model["supported_roles"]
            .as_array()
            .is_some_and(|roles| roles.contains(&json!(role)))
        {
            return Err(configuration(format!(
                "models.{key} names {id}, which can't be a {}",
                role.replace('_', " ")
            )));
        }
    }
    Ok(if panel {
        json!(ids)
    } else {
        json!(ids.first().cloned().unwrap_or_default())
    })
}

/// Checks the changed fields, refuses a path that does not exist, and saves the result.
pub fn save(changes_json: &str) -> Result<Value> {
    let changes: Value = serde_json::from_str(changes_json)
        .map_err(|error| configuration(format!("the settings are not JSON: {error}")))?;
    let settings = merge(load()?, &changes, "the settings")?;
    for key in ["target_registry", "sandbox_runtime"] {
        let value = settings[key].as_str().unwrap_or_default();
        if !value.is_empty() && !expand_user(value).is_file() {
            return Err(configuration(format!(
                "{key} names {value}, which is not a file"
            )));
        }
    }
    write_atomic(
        &state_dir().join("settings.json"),
        &(dumps(&settings, &INDENTED_ASCII) + "\n"),
    )?;
    Ok(settings)
}

/// The run database: the run_db setting, else WEAVE_AGENT_SIGNALS_RUN_DB, else
/// `~/.weave-agent-signals/runs.db` (Python applies the setting to that variable first).
pub fn run_db_path(settings: &Value) -> PathBuf {
    let setting = settings["run_db"].as_str().unwrap_or_default();
    if !setting.is_empty() {
        return expand_user(setting);
    }
    match std::env::var("WEAVE_AGENT_SIGNALS_RUN_DB") {
        Ok(value) if !value.is_empty() => expand_user(&value),
        _ => home().join(".weave-agent-signals").join("runs.db"),
    }
}

/// Sets the environment variable of each setting that is not blank (`apply_settings`), so CES
/// reads, the stages, and the Python processes the daemon starts see them.
pub fn apply(settings: &Value) {
    let paths = [
        ("run_db", "WEAVE_AGENT_SIGNALS_RUN_DB"),
        ("target_registry", "TARGET_REGISTRY"),
        ("sandbox_runtime", "SMOLMACHINES_RUNTIME"),
    ];
    for (key, variable) in paths {
        if let Some(value) = settings[key].as_str().filter(|v| !v.is_empty()) {
            // SAFETY: called once at startup, before the action starts any thread.
            unsafe { std::env::set_var(variable, expand_user(value)) };
        }
    }
    let ces = [
        ("url", "WEAVE_AGENT_SIGNALS_CES_URL"),
        ("scope_ref", "WEAVE_AGENT_SIGNALS_CES_SCOPE_REF"),
        ("dataset_id", "WEAVE_AGENT_SIGNALS_CES_DATASET_ID"),
    ];
    for (key, variable) in ces {
        if let Some(value) = settings["ces"][key].as_str().filter(|v| !v.is_empty()) {
            // SAFETY: as above.
            unsafe { std::env::set_var(variable, value) };
        }
    }
}
