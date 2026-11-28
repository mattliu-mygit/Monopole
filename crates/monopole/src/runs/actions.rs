//! The plugin actions that start, continue, and cancel runs (`plugin/newrun.py`, `commands.py`).
//! They write the run database and exit; the daemon runs the stages. Starting a run reads CES
//! to pin its cohort here, in the action, and resolves its configuration against the current
//! catalogs; a refused New run or rerun deletes the draft it created.

use std::path::Path;

use serde_json::{Value, json};

use super::cohort;
use super::config::{resolve, validate_config, validate_selection};
use super::store::{Run, Store, StoreError};
use crate::catalog::{model_catalog, rubric_catalog, which};
use crate::confirm;
use crate::failure::{Failure, Result, refused};

fn open(path: &Path) -> Result<Store> {
    Store::open(path).map_err(|e| crate::failure::configuration(e.to_string()))
}

fn store_refusal(error: StoreError) -> Failure {
    match error {
        StoreError::Database(text) => Failure::Other(text),
        StoreError::Conflict(text) | StoreError::Invalid(text) => refused(text),
    }
}

fn catalogs() -> (Value, Value) {
    let path = std::env::var("PATH").unwrap_or_default();
    (
        model_catalog(|executable| which(executable, &path)),
        rubric_catalog(),
    )
}

/// Pins a created run's cohort and effective configuration and moves it to scoring (`_start`).
fn start(store: &Store, run: &Run) -> Result<Run> {
    let (Some(selection), Some(selection_text)) = (&run.data_selection, &run.data_selection_text)
    else {
        return Err(refused("Data selection required before starting"));
    };
    let (Some(config), Some(config_text)) = (&run.run_config, &run.run_config_text) else {
        return Err(refused("Run configuration required before starting"));
    };
    let text = |key: &str| selection[key].as_str().map(str::to_string);
    let (since, until) = crate::sessions::selection_bounds(
        text("since").as_deref(),
        text("until").as_deref(),
        text("timezone").as_deref(),
    )?;
    let ids: Vec<String> = selection["session_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    let pinned = crate::ces::with_ces(|connection| {
        cohort::discover(&connection.reads(), &ids, since, until).map_err(Failure::from)
    })?
    .map_err(refused)?;
    let (models, rubrics) = catalogs();
    let effective = resolve(
        config,
        &models,
        &rubrics,
        &cohort::evaluated_models(&pinned),
    )
    .map_err(refused)?;
    store
        .start(
            &run.run_id,
            selection_text,
            config_text,
            &pinned,
            &effective,
        )
        .map_err(store_refusal)
}

/// Creates a run from New run's or a rerun's setup and starts it; a refused setup deletes the
/// draft (`start_run`).
fn start_new(store: &Store, setup: &Value) -> Result<Value> {
    let run = store.create().map_err(store_refusal)?;
    let started = (|| -> Result<Run> {
        let selection = validate_selection(&setup["selection"]).map_err(refused)?;
        store
            .save_selection(&run.run_id, &selection)
            .map_err(store_refusal)?;
        let config = validate_config(&setup["config"]).map_err(refused)?;
        let (models, rubrics) = catalogs();
        resolve(&config, &models, &rubrics, &[]).map_err(refused)?;
        store
            .save_config(&run.run_id, &config)
            .map_err(store_refusal)?;
        let created = store
            .save_auto_run(&run.run_id, setup["auto_run"].as_bool().unwrap_or(false))
            .map_err(store_refusal)?;
        start(store, &created)
    })();
    match started {
        Ok(found) => Ok(json!({
            "format": 1,
            "run_id": found.run_id,
            "status": found.status,
            "route": format!("/runs/{}", found.run_id),
        })),
        Err(error) => {
            let _ = store.delete(&run.run_id);
            Err(error)
        }
    }
}

/// New run's `{"selection", "config", "auto_run"}` (`parse_setup`).
pub fn parse_setup(text: &str) -> Result<Value> {
    let setup: Value = serde_json::from_str(text)
        .map_err(|e| refused(format!("The new run's settings are not JSON: {e}")))?;
    let keys_ok = setup.as_object().is_some_and(|o| {
        o.len() == 3
            && ["selection", "config", "auto_run"]
                .iter()
                .all(|k| o.contains_key(*k))
    });
    if !keys_ok {
        return Err(refused(
            "The new run's settings need exactly selection, config, and auto_run.",
        ));
    }
    if !setup["selection"].is_object() || !setup["config"].is_object() {
        return Err(refused("selection and config must be objects."));
    }
    if !setup["auto_run"].is_boolean() {
        return Err(refused("auto_run must be true or false."));
    }
    let nonempty = |v: &Value| match v {
        Value::Array(a) => !a.is_empty(),
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        _ => true,
    };
    if !nonempty(&setup["selection"]["session_ids"]) || !nonempty(&setup["config"]["judge_models"])
    {
        return Err(refused("Choose at least one session and one judge."));
    }
    Ok(setup)
}

fn starts(setup: &Value) -> String {
    let then = if setup["auto_run"] == json!(true) {
        "then judging and reflection follow without stopping, which call the judge models"
    } else {
        "then it stops after each stage until you continue it"
    };
    format!("A new run: scoring starts now and writes Scores to CES; {then}.")
}

fn request(action: &str, setup: &Value, from_run: Option<&str>) -> Value {
    let mut request = serde_json::Map::new();
    request.insert("action".into(), json!(action));
    if let Some(run_id) = from_run {
        request.insert("from_run".into(), json!(run_id));
    }
    request.insert("sessions".into(), setup["selection"]["session_ids"].clone());
    request.insert("judges".into(), setup["config"]["judge_models"].clone());
    request.insert("continue_automatically".into(), setup["auto_run"].clone());
    request.insert("starts".into(), json!(starts(setup)));
    request.insert("setup".into(), setup.clone());
    Value::Object(request)
}

/// `each_run`: acts on each run confirmed together, past refusals; refuses when all were.
fn each_run(run_ids: &[String], mut act: impl FnMut(&str) -> Result<Value>) -> Result<Value> {
    let mut results = Vec::new();
    let mut all_failed = true;
    for run_id in run_ids {
        match act(run_id) {
            Ok(found) => {
                all_failed = false;
                results.push(json!({"item": run_id, "result": found}));
            }
            Err(Failure::Refused(text)) => results.push(json!({"item": run_id, "error": text})),
            Err(other) => return Err(other),
        }
    }
    if all_failed {
        let joined: Vec<String> = results
            .iter()
            .map(|r| {
                format!(
                    "{}: {}",
                    r["item"].as_str().unwrap_or_default(),
                    r["error"].as_str().unwrap_or_default()
                )
            })
            .collect();
        return Err(refused(joined.join("; ")));
    }
    Ok(json!({"format": 1, "results": results}))
}

fn one_or_each(run_ids: &[String], mut act: impl FnMut(&str) -> Result<Value>) -> Result<Value> {
    if run_ids.len() == 1 {
        act(&run_ids[0])
    } else {
        each_run(run_ids, act)
    }
}

pub fn create_run(path: &Path, text: &str, flags: &confirm::Flags) -> Result<Option<Value>> {
    let setup = parse_setup(text)?;
    let request_text =
        confirm::request_text("create-run", vec![request("create-run", &setup, None)]);
    if !confirm::confirmed("create-run", &request_text, flags, "start a new run")? {
        return Ok(None);
    }
    let store = open(path)?;
    let found = start_new(&store, &setup);
    let _ = crate::notify_runs_changed();
    found.map(Some)
}

fn labels(models: &Value) -> Vec<(String, String)> {
    let mut found: Vec<&Value> = Vec::new();
    for key in ["judges", "challenge_judges"] {
        found.extend(models[key].as_array().into_iter().flatten());
    }
    for key in ["proposal_writer", "proposal_evaluator"] {
        if models.get(key).is_some() {
            found.push(&models[key]);
        }
    }
    found
        .into_iter()
        .filter_map(|m| {
            Some((
                m["id"].as_str()?.to_string(),
                m["label"].as_str()?.to_string(),
            ))
        })
        .collect()
}

/// The old run's selection, its configuration under the current catalog versions, and
/// auto-run (`rerun_setup`); refuses when a model or rubric it used left the catalog.
fn rerun_setup(path: &Path, run_id: &str, models: &Value, rubrics: &Value) -> Result<Value> {
    let rows = match crate::store::open_read(path)? {
        Some(connection) => crate::store::query(
            &connection,
            "SELECT data_selection, run_config, auto_run, \
             json_extract(effective_config, '$.models') AS models FROM runs WHERE run_id = ?",
            [run_id],
        )?,
        None => Vec::new(),
    };
    let Some(row) = rows.first() else {
        return Err(refused(format!(
            "There is no run {run_id} in {}.",
            path.display()
        )));
    };
    let text = |key: &str| {
        row.get(key)
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
    };
    let (Some(selection), Some(config)) = (text("data_selection"), text("run_config")) else {
        return Err(refused(format!(
            "{run_id} was never set up, so there is nothing to rerun."
        )));
    };
    let mut config: Value = serde_json::from_str(config).unwrap_or_default();
    let pinned: Value = text("models")
        .and_then(|m| serde_json::from_str(m).ok())
        .unwrap_or(json!({}));
    let labels = labels(&pinned);
    let name = |id: &str| match labels.iter().find(|(m, _)| m == id) {
        Some((_, label)) => format!("{label} ({id})"),
        None => id.to_string(),
    };
    let available = |id: &str| {
        models["available_models"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|m| m["id"] == json!(id))
    };
    let list = |key: &str| -> Vec<String> {
        config[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    };
    let judges = list("judge_models");
    let mut missing: Vec<String> = judges
        .iter()
        .filter(|m| !available(m))
        .map(|m| format!("judge {}", name(m)))
        .collect();
    missing.extend(
        list("challenge_judge_models")
            .iter()
            .filter(|m| !available(m) && !judges.contains(m))
            .map(|m| format!("A/B check judge {}", name(m))),
    );
    for (key, role) in [
        ("proposal_model", "proposal writer"),
        ("proposal_evaluator_model", "evaluator"),
    ] {
        let id = config[key].as_str().unwrap_or_default();
        if !available(id) {
            missing.push(format!("{role} {}", name(id)));
        }
    }
    missing.extend(
        list("rubrics")
            .iter()
            .filter(|r| {
                !rubrics["rubrics"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|x| x["id"] == json!(r))
            })
            .map(|r| format!("rubric {r}")),
    );
    if !missing.is_empty() {
        return Err(refused(format!(
            "Can't rerun {run_id}: {} {} no longer in the catalog. Use Edit and rerun to choose another.",
            missing.join(", "),
            if missing.len() == 1 { "is" } else { "are" }
        )));
    }
    config["model_catalog_version"] = models["catalog_version"].clone();
    config["rubric_catalog_version"] = rubrics["catalog_version"].clone();
    Ok(json!({
        "selection": serde_json::from_str::<Value>(selection).unwrap_or_default(),
        "config": config,
        "auto_run": row.get("auto_run").and_then(Value::as_i64).unwrap_or(0) != 0,
    }))
}

pub fn rerun(path: &Path, run_ids: &[String], flags: &confirm::Flags) -> Result<Option<Value>> {
    let (models, rubrics) = catalogs();
    let setups = run_ids
        .iter()
        .map(|run_id| rerun_setup(path, run_id, &models, &rubrics))
        .collect::<Result<Vec<_>>>()?;
    let requests = run_ids
        .iter()
        .zip(&setups)
        .map(|(run_id, setup)| request("rerun", setup, Some(run_id)))
        .collect();
    let text = confirm::request_text("rerun", requests);
    if !confirm::confirmed("rerun", &text, flags, &crate::what("rerun", run_ids))? {
        return Ok(None);
    }
    let store = open(path)?;
    let found = one_or_each(run_ids, |run_id| {
        let index = run_ids.iter().position(|r| r == run_id).unwrap_or(0);
        start_new(&store, &setups[index])
    });
    let _ = crate::notify_runs_changed();
    found.map(Some)
}

/// The Continue request: the run, its status, and the stage it starts (`continue_request`).
fn continue_request(path: &Path, run_id: &str) -> Result<Value> {
    let detail = crate::cards::get_card(path, run_id)?.and_then(|card| {
        let connection = crate::store::open_read(path).ok()??;
        crate::run_view::run_detail(&connection, card, run_id).ok()?
    });
    let Some(detail) = detail else {
        return Err(refused(format!(
            "There is no run {run_id} in {}.",
            path.display()
        )));
    };
    let Some(stage) = detail["next_stage"].as_str() else {
        return Err(refused(format!(
            "{run_id} is {}, so it isn't waiting for Continue.",
            detail["label"].as_str().unwrap_or_default()
        )));
    };
    let starts = match stage {
        "scoring" => {
            let then = if detail["auto_run"] == json!(true) {
                "then judging and reflection follow without stopping, which call the judge models"
            } else {
                "then it waits for Continue again"
            };
            format!("Scoring, which writes Scores to CES; {then}.")
        }
        "judging" => {
            let judges: Vec<&str> = detail["judges"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|j| j["label"].as_str())
                .collect();
            let judges = if judges.is_empty() {
                "the run's judges".to_string()
            } else {
                judges.join(", ")
            };
            format!("Judging, which calls the judge models: {judges}.")
        }
        _ => {
            let model = |key: &str| {
                detail["models"][key]
                    .as_str()
                    .filter(|m| !m.is_empty())
                    .unwrap_or("?")
                    .to_string()
            };
            format!(
                "Reflection, which calls the proposal writer ({}) and the evaluator ({}).",
                model("proposal_writer"),
                model("proposal_evaluator")
            )
        }
    };
    Ok(json!({
        "action": "continue",
        "run_id": run_id,
        "title": detail["title"],
        "status": detail["label"],
        "starts": starts,
    }))
}

/// `RunService.advance`: starts a set-up draft, or moves a finished stage on.
fn advance(store: &Store, run_id: &str) -> Result<Value> {
    let Some(run) = store.get(run_id).map_err(store_refusal)? else {
        return Err(refused(format!("Run {run_id} not found")));
    };
    let moved = if run.status == "created" {
        start(store, &run)?
    } else {
        let next = match run.status.as_str() {
            "scoring" => "judging",
            "judging" => "reflecting",
            "reflecting" => "complete",
            other => return Err(refused(format!("Cannot advance from {other}"))),
        };
        if run.auto_run {
            return Err(refused("Auto-run advances completed stages automatically"));
        }
        if !run.current_stage_succeeded() {
            return Err(refused(format!(
                "Run {run_id} {} has not finalized successfully",
                run.status
            )));
        }
        store
            .transition(run_id, &run.status, next)
            .map_err(store_refusal)?
    };
    Ok(
        json!({"format": 1, "run_id": run_id, "status": moved.status, "route": format!("/runs/{run_id}")}),
    )
}

pub fn continue_runs(
    path: &Path,
    run_ids: &[String],
    flags: &confirm::Flags,
) -> Result<Option<Value>> {
    let requests = run_ids
        .iter()
        .map(|run_id| continue_request(path, run_id))
        .collect::<Result<Vec<_>>>()?;
    let text = confirm::request_text("continue", requests);
    if !confirm::confirmed("continue", &text, flags, &crate::what("continue", run_ids))? {
        return Ok(None);
    }
    let store = open(path)?;
    let found = one_or_each(run_ids, |run_id| advance(&store, run_id));
    let _ = crate::notify_runs_changed();
    found.map(Some)
}

/// Cancels each run in the database; the daemon stops its stage within one poll.
pub fn cancel(path: &Path, run_ids: &[String]) -> Result<Value> {
    let store = open(path)?;
    let found = one_or_each(run_ids, |run_id| {
        if store.get(run_id).map_err(store_refusal)?.is_none() {
            return Err(refused(format!("There is no run {run_id}.")));
        }
        let run = store.cancel_if_safe(run_id).map_err(store_refusal)?;
        Ok(json!({"format": 1, "run_id": run_id, "status": run.status}))
    });
    let _ = crate::notify_runs_changed();
    found
}
