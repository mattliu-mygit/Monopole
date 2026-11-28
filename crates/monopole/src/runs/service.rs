//! Running one claimed stage to its end (`RunService.execute_stage`), and resolving the active
//! runs an earlier daemon left (`recover_interrupted_runs`) without repeating paid work.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use serde_json::Value;

use super::config::PIPELINE_VERSION;
use super::stage::{Context, StageError};
use super::store::{Run, Store, StoreError};
use super::{judging, scoring};

/// How the reflection stage runs while it is still Python: a command given the run ID.
pub struct Reflection {
    pub command: Vec<String>,
}

impl Reflection {
    /// TEMPORARY until reflection is ported: `<checkout>/bin/monopole run-reflection --item`,
    /// which runs the Python reflection stage; MONOPOLE_REFLECTION_COMMAND (tests) replaces the
    /// command.
    pub fn from_env() -> Reflection {
        if let Ok(command) = std::env::var("MONOPOLE_REFLECTION_COMMAND")
            && !command.is_empty()
        {
            return Reflection {
                command: command.split_whitespace().map(str::to_string).collect(),
            };
        }
        let root = std::env::current_exe()
            .ok()
            .and_then(|exe| Some(exe.parent()?.parent()?.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        Reflection {
            command: vec![
                root.join("bin")
                    .join("monopole")
                    .to_string_lossy()
                    .into_owned(),
                "run-reflection".into(),
                "--item".into(),
            ],
        }
    }
}

fn configuration_error(run: &Run) -> Option<String> {
    let config = run.effective_config.as_ref()?;
    if config["pipeline_version"] != PIPELINE_VERSION {
        return Some("Pinned pipeline version does not match this server; start a new run.".into());
    }
    None
}

fn missing_config(run: &Run) -> Option<String> {
    if run.effective_config.is_none() {
        return Some("Run has no pinned effective configuration".into());
    }
    configuration_error(run)
}

/// `_fail_active`: fails the run if it is still in the stage; a run cancelled meanwhile stays
/// cancelled.
pub fn fail_active(store: &Store, run_id: &str, stage: &str, error: &str) {
    match store.get(run_id) {
        Ok(Some(run)) if run.status == stage => {}
        _ => return,
    }
    if let Err(conflict) = store.fail(run_id, stage, error) {
        let cancelled = matches!(store.get(run_id), Ok(Some(run)) if run.status == "cancelled");
        if !cancelled {
            eprintln!("Run {run_id} could not be failed: {conflict}");
        }
    }
}

/// `_persisted_result_is_successful`: a completed result that missed its final status write.
fn persisted_success(run: &Run) -> bool {
    let Some(result) = run.stage_result(&run.status) else {
        return false;
    };
    let count = |value: &Value| value.as_i64().filter(|n| *n >= 0 && !value.is_f64());
    match run.status.as_str() {
        "scoring" => {
            let cohort = run.turn_cohort.clone().unwrap_or_default();
            count(&result["turns_scored"]).is_some()
                && result["turns_scored"] == cohort["turn_count"]
                && count(&result["sessions_scored"]).is_some()
                && result["sessions_scored"] == cohort["session_count"]
                && count(&result["scores_written"]).is_some()
                && count(&result["errors"]) == Some(0)
                && result["turn_details"].is_array()
        }
        "judging" => {
            let Some(plan) = &run.judging_plan else {
                return false;
            };
            result["plan_id"].is_string()
                && result["plan_id"] == plan["plan_id"]
                && result["coverage_complete"] == Value::Bool(true)
                && count(&result["planned_rubrics"]).is_some()
                && count(&result["rubrics_completed"]).is_some()
                && result["rubrics_completed"] == result["planned_rubrics"]
                && result["failure_count"] == 0
                && result["write_failure_count"] == 0
        }
        _ => false,
    }
}

/// What recovery decided for an active run an earlier daemon claimed.
#[derive(Debug, PartialEq)]
pub enum Recovered {
    /// Left as it is: waiting for Continue, or failed.
    Settled,
    /// Handed back to the queue to run (again).
    Queued,
}

/// `recover_interrupted_runs` for one run claimed by a daemon that is gone.
pub fn recover(store: &Store, run: &Run) -> Result<Recovered, StoreError> {
    let stage = run.status.as_str();
    let claim = run.stage_claim.clone().unwrap_or_default();
    if let Some(error) = missing_config(run) {
        fail_active(store, &run.run_id, stage, &error);
        return Ok(Recovered::Settled);
    }
    if run.current_stage_succeeded() {
        return Ok(Recovered::Settled);
    }
    let Some(result) = run.stage_result(stage) else {
        fail_active(
            store,
            &run.run_id,
            stage,
            &format!("Server stopped before {stage} completed. Start a new run."),
        );
        return Ok(Recovered::Settled);
    };
    if stage == "reflecting" {
        // The reflection stage validates the evidence and finishes any missing review
        // initialization without running inference again.
        store.release_claim(&run.run_id, stage, &claim)?;
        return Ok(Recovered::Queued);
    }
    if !persisted_success(run) {
        let reason = result["status_message"]
            .as_str()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Persisted {stage} result is incomplete"));
        fail_active(
            store,
            &run.run_id,
            stage,
            &format!("{reason}. Start a new run."),
        );
        return Ok(Recovered::Settled);
    }
    let finalized = store.finalize_stage_success(&run.run_id, stage, run.auto_run)?;
    Ok(
        if finalized.is_active() && finalized.stage_claim.is_none() {
            Recovered::Queued
        } else {
            Recovered::Settled
        },
    )
}

/// Runs the stage `stage` of the claimed run `run_id` to its end, then finalizes it (advancing
/// when the run continues automatically, or always after reflection) or fails it. A cancel ends
/// it quietly. Reflection runs `reflection` and finalizes itself.
pub fn execute_stage(
    store: &Store,
    run_id: &str,
    stage: &'static str,
    cancel: &AtomicBool,
    reflection: &Reflection,
    on_child: &dyn Fn(Option<u32>),
) {
    let run = match store.get(run_id) {
        Ok(Some(run)) => run,
        Ok(None) => return,
        Err(error) => {
            eprintln!("Run {run_id}: {error}");
            return;
        }
    };
    if run.status == "cancelled" {
        return;
    }
    if run.status != stage {
        eprintln!(
            "Run {run_id} expected {stage}; current status is {}",
            run.status
        );
        return;
    }
    if let Some(error) = missing_config(&run) {
        fail_active(store, run_id, stage, &error);
        return;
    }
    if stage == "reflecting" {
        run_reflection(store, run_id, reflection, cancel, on_child);
        return;
    }
    let config = run.effective_config.clone().unwrap_or_default();
    let context = Context {
        store,
        run_id,
        stage,
        cancel,
    };
    let outcome = crate::ces::with_fresh_ces(|connection| {
        let reads = connection.reads();
        Ok(match stage {
            "scoring" => scoring::run(&context, &reads, config["force"].as_bool().unwrap_or(false)),
            _ => {
                let (entity, project) = crate::ces::inference_project();
                let make = |judge: &Value| {
                    crate::judge::make_client(judge, &entity, &project).map_err(|f| match f {
                        crate::failure::Failure::Configuration(text)
                        | crate::failure::Failure::Other(text) => text,
                        other => other.to_string(),
                    })
                };
                judging::run(&context, &reads, &config, &make)
            }
        })
    })
    .unwrap_or_else(|failure| Err(StageError::Failed(failure_text(&failure))));
    match outcome {
        Ok(()) => {
            let advance = run.auto_run;
            if let Err(error) = store.finalize_stage_success(run_id, stage, advance) {
                fail_active(store, run_id, stage, &error.to_string());
            }
        }
        Err(StageError::Cancelled) => eprintln!("Run {run_id} cancelled during {stage}"),
        Err(StageError::Failed(error)) => {
            eprintln!("Run {run_id} stage {stage} failed: {error}");
            fail_active(store, run_id, stage, &error);
        }
    }
}

fn failure_text(failure: &crate::failure::Failure) -> String {
    use crate::failure::Failure;
    match failure {
        Failure::Configuration(text)
        | Failure::Other(text)
        | Failure::Exception(text)
        | Failure::Ces(text)
        | Failure::CesStatus(_, text)
        | Failure::Refused(text)
        | Failure::RequestChanged(text)
        | Failure::ReviewConflict(text) => text.clone(),
        Failure::Silent(code) => format!("exit {code}"),
    }
}

/// TEMPORARY until reflection is ported: the Python reflection stage in its own process,
/// which writes the run's progress, result, review, and status itself. A cancel reaches it as
/// SIGTERM (see the daemon). A process that ends with the run still reflecting and unfinalized
/// fails the run with its last stderr line, unless the daemon stopped it (`cancel` set by a
/// cancel or a daemon shutdown): a shutdown leaves the run to the next daemon's recovery.
fn run_reflection(
    store: &Store,
    run_id: &str,
    reflection: &Reflection,
    cancel: &AtomicBool,
    on_child: &dyn Fn(Option<u32>),
) {
    use std::os::unix::process::CommandExt;
    let Some((program, args)) = reflection.command.split_first() else {
        fail_active(store, run_id, "reflecting", "no reflection command");
        return;
    };
    let child = std::process::Command::new(program)
        .args(args)
        .arg(run_id)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .process_group(0)
        .spawn();
    let mut child = match child {
        Ok(child) => child,
        Err(error) => {
            fail_active(
                store,
                run_id,
                "reflecting",
                &format!("Reflection could not start: {error}"),
            );
            return;
        }
    };
    on_child(Some(child.id()));
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stderr.take() {
        use std::io::Read;
        let _ = pipe.read_to_string(&mut stderr);
    }
    let status = child.wait();
    on_child(None);
    eprint!("{stderr}");
    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let still_open = matches!(store.get(run_id), Ok(Some(run)) if run.status == "reflecting" && !run.succeeded[2]);
    if still_open {
        let last = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim()
            .to_string();
        let message = if last.is_empty() {
            format!("Reflection ended without finishing ({status:?})")
        } else {
            last
        };
        fail_active(store, run_id, "reflecting", &message);
    }
}
