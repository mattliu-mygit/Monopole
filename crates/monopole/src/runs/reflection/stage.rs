//! The reflection stage (`runs/stages/reflection.py`): pins the cohort's evaluation feedback,
//! the target registry, and baseline A once, then reflects; a provisional B is checked against
//! A in the paired sandbox, whose verdict replaces the predicted recommendation. The stage
//! records progress and activity, persists the result, and starts the pending review.
//!
//! A run recovered after a crash with its result persisted only finishes the review; inputs
//! that changed since pinning fail it instead of reflecting again.

use std::sync::LazyLock;

use monopole_ces::canonical_json;
use monopole_eval::judges::review::ChatClient;
use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::engine::{self, NO_IMPROVEMENT_PATIENCE, ReflectionError};
use crate::challenges::{Failure, contracts::ChallengeResult};
use crate::runs::events;
use crate::runs::stage::{Context, StageError, StageResult};
use crate::runs::store::{Run, StoreError};
use crate::targets::{LocatorError, Registry};

const COUNTERS: [&str; 4] = ["attempted", "valid", "rejected", "scored"];

/// A paired challenge: the provisional candidate's ID and bundle, the coaching text, and the
/// author and judge clients. Returns the challenge or why it couldn't run.
pub struct ChallengeCall<'a> {
    pub baseline: &'a Value,
    pub candidate_id: &'a str,
    pub candidate: &'a Value,
    pub coaching_text: &'a str,
    pub config: &'a Value,
    pub cohort: &'a Value,
    pub registry: &'a Registry,
    pub author_client: &'a dyn ChatClient,
    pub judge_clients: &'a [&'a dyn ChatClient],
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
}

pub type Feedback<'a> = &'a dyn Fn(&[String]) -> Result<Vec<Value>, String>;
pub type MakeClient<'a> = &'a dyn Fn(&Value) -> Result<Box<dyn ChatClient>, String>;
pub type Challenger<'a> = &'a dyn Fn(&ChallengeCall) -> Result<ChallengeResult, Failure>;

/// What the stage reads and calls.
pub struct Deps<'a> {
    pub registry: &'a Registry,
    /// The cohort sessions' Scores, as feedback-shaped records.
    pub feedback: Feedback<'a>,
    pub make_client: MakeClient<'a>,
    pub challenge: Challenger<'a>,
}

/// How the stage failed: `Mismatch` keeps its own message; any other failure is shown as a
/// safe summary.
enum Stop {
    Cancelled,
    Mismatch(String),
    Evaluation(String),
    Invalid(String),
    Unexpected(String),
}

impl From<StageError> for Stop {
    fn from(error: StageError) -> Stop {
        match error {
            StageError::Cancelled => Stop::Cancelled,
            StageError::Failed(text) => Stop::Unexpected(text),
        }
    }
}

static HTTP_STATUS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bhttp\s+(\d{3})\b").unwrap());
static PROCESS_EXIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bprocess exited\s+(-?\d+)\b").unwrap());

/// `_terminal_progress_message`: the failure described without arbitrary exception text.
fn terminal_message(stop: &Stop) -> String {
    match stop {
        Stop::Mismatch(_) => "Reflection inputs no longer match the pinned run evidence".into(),
        Stop::Evaluation(text) => {
            let lowered = text.to_lowercase();
            let role = if lowered.contains("evaluator") {
                "Proposal evaluator"
            } else {
                "Reflection model"
            };
            if lowered.contains("credits are disabled") {
                return format!(
                    "{role} failed: CoreWeave Serverless Inference credits are disabled"
                );
            }
            if lowered.contains("credits or quota exhausted") {
                return format!("{role} failed: provider credits or quota exhausted");
            }
            if lowered.contains("timed out") || lowered.contains("invocation timeout") {
                return "Reflection model invocation timed out".into();
            }
            if let Some(found) = HTTP_STATUS.captures(&lowered) {
                return format!("Reflection model transport returned HTTP {}", &found[1]);
            }
            if let Some(found) = PROCESS_EXIT.captures(&lowered) {
                return format!("Reflection model process exited {}", &found[1]);
            }
            if lowered.contains("valid rated signal") {
                return "Reflection requires at least one valid rated evaluation signal".into();
            }
            "Reflection evaluation failed".into()
        }
        Stop::Invalid(_) => "Reflection inputs or model output were invalid".into(),
        Stop::Cancelled | Stop::Unexpected(_) => "Reflection failed unexpectedly".into(),
    }
}

/// Persists counters (never lowered) and appends bounded activity rows
/// (`_ReflectionProgress`). A failure to record never affects the stage, except a cancel.
struct Recorder<'a> {
    context: &'a Context<'a>,
    base: Map<String, Value>,
    started_at: String,
    counts: [i64; 4],
    total_attempts: i64,
}

impl Recorder<'_> {
    fn record(
        &mut self,
        phase: &str,
        message: &str,
        mut details: Map<String, Value>,
    ) -> StageResult<()> {
        let counter = |value: Option<Value>| {
            value.and_then(|v| v.as_i64().filter(|n| *n >= 0 && !v.is_f64()))
        };
        for (index, name) in COUNTERS.iter().enumerate() {
            if let Some(n) = counter(details.remove(*name)) {
                self.counts[index] = self.counts[index].max(n);
            }
        }
        if let Some(n) = counter(details.remove("total_attempts")) {
            self.total_attempts = self.total_attempts.max(n);
        }
        let event = match events::sanitize("reflecting", phase, message, details) {
            Ok(event) => event,
            Err(error) => {
                eprintln!("Could not persist reflection progress: {error}");
                return Ok(());
            }
        };
        if let Err(error) = self
            .context
            .store
            .append_run_event(self.context.run_id, &event)
        {
            eprintln!("Could not persist reflection progress: {error}");
            return Ok(());
        }
        let mut progress = self.base.clone();
        progress.insert("phase".into(), json!(event.phase));
        progress.insert("status_message".into(), json!(event.message));
        progress.insert("started_at".into(), json!(self.started_at));
        for (index, name) in COUNTERS.iter().enumerate() {
            progress.insert((*name).into(), json!(self.counts[index]));
        }
        progress.insert("total_attempts".into(), json!(self.total_attempts));
        match self.context.record(&Value::Object(progress), false) {
            Err(StageError::Cancelled) => Err(StageError::Cancelled),
            Err(StageError::Failed(error)) => {
                eprintln!("Could not persist reflection progress: {error}");
                Ok(())
            }
            Ok(_) => Ok(()),
        }
    }

    fn handle(&mut self, event: Value) -> StageResult<()> {
        let mut details = event.as_object().cloned().unwrap_or_default();
        let text = |v: Option<Value>| match v {
            Some(Value::String(s)) => s,
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let phase = text(details.remove("phase"));
        let message = text(details.remove("message"));
        self.record(&phase, &message, details)
    }
}

/// `_feedback_identity`: the record's IDs and a digest of all of it.
fn feedback_identity(record: &Value) -> Result<Value, Stop> {
    let field = |name: &str| record[name].as_str().filter(|s| !s.is_empty());
    let (Some(id), Some(target), Some(kind)) =
        (field("id"), field("target_id"), field("feedback_type"))
    else {
        return Err(Stop::Invalid(
            "Reflection feedback requires id, target_id, and feedback_type".into(),
        ));
    };
    let digest = Sha256::digest(canonical_json::to_string(record).as_bytes());
    Ok(json!({"id": id, "target_id": target, "feedback_type": kind,
              "digest": format!("sha256:{}", hex::encode(digest))}))
}

/// `_cohort_targets`: each turn's first Case, then each session Trajectory; and the sessions.
fn cohort_targets(cohort: &Value) -> Result<(Vec<String>, Vec<String>), Stop> {
    let (Some(turns), Some(sessions)) = (cohort["turns"].as_array(), cohort["sessions"].as_array())
    else {
        return Err(Stop::Invalid(
            "Pinned cohort has invalid turn or session identities".into(),
        ));
    };
    let mut targets = Vec::new();
    for (item, key) in turns
        .iter()
        .map(|t| (t, "trace_id"))
        .chain(sessions.iter().map(|s| (s, "conversation_id")))
    {
        let Some(target) = item[key].as_str().filter(|s| !s.is_empty()) else {
            return Err(Stop::Invalid(format!(
                "Pinned cohort entries require {key}"
            )));
        };
        if targets.iter().any(|t| t == target) {
            return Err(Stop::Invalid("Pinned cohort targets must be unique".into()));
        }
        targets.push(target.to_string());
    }
    let sessions = targets[turns.len()..].to_vec();
    Ok((targets, sessions))
}

/// `_selected_feedback`: eligible records on the cohort's targets, with their identities,
/// sorted by target, type, ID, and digest.
fn selected_feedback(
    records: Vec<Value>,
    refs: &[String],
) -> Result<(Vec<Value>, Vec<Value>), Stop> {
    let mut identified = Vec::new();
    for record in records {
        let on_cohort = record["target_id"]
            .as_str()
            .is_some_and(|t| refs.iter().any(|r| r == t));
        if on_cohort && monopole_eval::patterns::eligible(&record) {
            let identity = feedback_identity(&record)?;
            identified.push((record, identity));
        }
    }
    let key = |identity: &Value| {
        ["target_id", "feedback_type", "id", "digest"]
            .map(|k| identity[k].as_str().unwrap_or("").to_string())
    };
    identified.sort_by_key(|(_, identity)| key(identity));
    Ok(identified.into_iter().unzip())
}

fn mismatch<T>(text: &str) -> Result<T, Stop> {
    Err(Stop::Mismatch(text.into()))
}

/// The pinned input's baseline, when the cohort, feedback, and registry still match it.
fn pinned_baseline(
    input: &Value,
    cohort: &Value,
    identities: &[Value],
    registry: &Value,
) -> Result<Value, Stop> {
    if input["cohort_id"] != cohort["cohort_id"] {
        return mismatch("Pinned reflection input does not match the run cohort");
    }
    if input["feedback"] != Value::Array(identities.to_vec()) {
        return mismatch("Evaluation feedback changed after the reflection input was pinned");
    }
    if &input["target_registry"] != registry {
        return mismatch("Pinned reflection target registry does not match the current registry");
    }
    Ok(input["baseline"].clone())
}

fn pending_review(selected: &str) -> Value {
    json!({"status": "pending", "selected_candidate_id": selected, "draft": null})
}

fn selected_candidate(result: &Value) -> Option<String> {
    result["recommended_candidate_id"]
        .as_str()
        .or(result["provisional_candidate_id"].as_str())
        .map(str::to_string)
}

/// `_finalize_persisted_result`: finishes the review of a result persisted before a crash.
fn finalize_persisted(context: &Context, run: &Run) -> Result<bool, Stop> {
    let Some(evidence) = &run.result[2] else {
        return Ok(false);
    };
    if run.reflection_review.is_some() {
        return Ok(true);
    }
    let empty = evidence["attempts"].as_array().is_none_or(Vec::is_empty);
    if empty && !evidence["reason"].is_null() {
        return Ok(true);
    }
    if let Some(selected) = selected_candidate(evidence) {
        context
            .store
            .write_reflection_review(
                &run.run_id,
                &pending_review(&selected),
                run.reflection_review_revision,
                true,
            )
            .map_err(|e| Stop::Unexpected(e.to_string()))?;
    }
    Ok(true)
}

fn store_error(context: &Context, error: StoreError) -> Stop {
    context.translate(error).into()
}

fn execute(
    context: &Context,
    run: &Run,
    config: &Value,
    deps: &Deps,
    recorder: &mut Recorder,
) -> Result<(), Stop> {
    let registry = deps.registry.contract_manifest();
    if let Some(input) = &run.reflection_input {
        if input["target_registry"] != registry {
            return mismatch(
                "Pinned reflection target registry does not match the current registry",
            );
        }
    } else if run.result[2].is_some() {
        return mismatch("Persisted reflection result has no pinned target registry");
    }
    if finalize_persisted(context, run)? {
        return Ok(());
    }
    let cohort = run
        .turn_cohort
        .clone()
        .filter(Value::is_object)
        .ok_or_else(|| Stop::Invalid(format!("Run {} has no pinned turn cohort", run.run_id)))?;
    let (refs, sessions) = cohort_targets(&cohort)?;
    recorder.record(
        "loading_feedback",
        "Loading evaluation feedback for the pinned cohort",
        Map::new(),
    )?;
    let records = (deps.feedback)(&sessions).map_err(Stop::Unexpected)?;
    let (feedback, identities) = selected_feedback(records, &refs)?;
    context.require_active()?;
    let baseline = match &run.reflection_input {
        Some(input) => pinned_baseline(input, &cohort, &identities, &registry)?,
        None => {
            let baseline = deps.registry.capture().map_err(Stop::Invalid)?;
            context.require_active()?;
            let input = json!({
                "cohort_id": cohort["cohort_id"],
                "captured_at": crate::runs::store::now(),
                "feedback": identities,
                "target_registry": registry,
                "baseline": baseline,
            });
            context
                .store
                .pin_reflection_input(&run.run_id, &input)
                .map_err(|e| store_error(context, e))?;
            baseline
        }
    };
    let targets = baseline["targets"].as_array().cloned().unwrap_or_default();
    recorder.record(
        "inputs_pinned",
        &format!(
            "Pinned {} feedback signals and {} targets",
            feedback.len(),
            targets.len()
        ),
        Map::new(),
    )?;
    let finish_empty = |recorder: &mut Recorder, phase: &str, reason: &str| -> Result<(), Stop> {
        context.require_active()?;
        recorder.record(phase, reason, Map::new())?;
        let result = json!({
            "baseline": baseline, "attempts": [], "evaluations": [],
            "recommended_candidate_id": null, "baseline_won": false, "reason": reason,
            "score_basis": "predicted_evaluator", "provisional_candidate_id": null, "challenge": null,
        });
        context.record(&result, true)?;
        Ok(())
    };
    if feedback.is_empty() {
        return finish_empty(
            recorder,
            "no_feedback",
            "No evaluation feedback was found for the pinned cohort.",
        );
    }
    if !targets.iter().any(|t| t["exists"] == true) {
        return finish_empty(
            recorder,
            "no_targets",
            "No managed instruction targets were found.",
        );
    }
    recorder.record(
        "building_digest",
        "Preparing the evaluation evidence for reflection",
        Map::new(),
    )?;
    let coaching_text = monopole_eval::patterns::record_coaching_digest(&feedback);
    context.require_active()?;
    let budget = config["candidate_budget"].as_i64().unwrap_or(3);
    recorder.record(
        "starting_reflection",
        &format!("Starting up to {budget} proposal attempts"),
        Map::new(),
    )?;
    let models = &config["models"];
    let writer = (deps.make_client)(&models["proposal_writer"]).map_err(Stop::Invalid)?;
    let evaluator = (deps.make_client)(&models["proposal_evaluator"]).map_err(Stop::Invalid)?;
    let cancelled = || context.cancelled();
    // The engine reports progress through a plain callback; a cancel it causes is seen by the
    // engine's own cancel check.
    let recorder_cell = std::cell::RefCell::new(&mut *recorder);
    let progress = |event: Value| {
        let _ = recorder_cell.borrow_mut().handle(event);
    };
    let resolve = |locator: &str, create: bool| -> Result<(), LocatorError> {
        deps.registry.resolve_locator(locator, create).map(|_| ())
    };
    let outcome = {
        engine::run(&engine::Inputs {
            baseline: &baseline,
            feedback: &feedback,
            coaching_text: &coaching_text,
            scope_policy: &registry,
            writer: &models["proposal_writer"],
            evaluator: &models["proposal_evaluator"],
            writer_client: writer.as_ref(),
            evaluator_client: evaluator.as_ref(),
            resolve: &resolve,
            candidate_budget: budget,
            progress: &progress,
            cancelled: &cancelled,
        })
    };
    let recorder = recorder_cell.into_inner();
    let mut result = outcome.map_err(|error| match error {
        ReflectionError::Cancelled => Stop::Cancelled,
        ReflectionError::Evaluation(text) => Stop::Evaluation(text),
        ReflectionError::Invalid(text) => Stop::Invalid(text),
    })?;
    if let Some(provisional) = result["provisional_candidate_id"]
        .as_str()
        .map(str::to_string)
    {
        let judge_clients: Vec<Box<dyn ChatClient>> = models["challenge_judges"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|judge| (deps.make_client)(judge))
            .collect::<Result<_, _>>()
            .map_err(Stop::Invalid)?;
        let judges: Vec<&dyn ChatClient> = judge_clients.iter().map(|c| c.as_ref()).collect();
        let candidate = result["attempts"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|a| a["candidate_id"] == provisional.as_str())
            .map(|a| a["bundle"].clone())
            .ok_or_else(|| Stop::Invalid("provisional candidate is not present".into()))?;
        context.require_active()?;
        recorder.record(
            "starting_challenge",
            "Running the provisional bundle against the baseline in paired sandboxes",
            Map::new(),
        )?;
        let challenge = (deps.challenge)(&ChallengeCall {
            baseline: &baseline,
            candidate_id: &provisional,
            candidate: &candidate,
            coaching_text: &coaching_text,
            config,
            cohort: &cohort,
            registry: deps.registry,
            author_client: evaluator.as_ref(),
            judge_clients: &judges,
            cancelled: &cancelled,
        })
        .map_err(|failure| match failure {
            Failure::Cancelled => Stop::Cancelled,
            other => {
                eprintln!("Run {} paired challenge failed: {other}", run.run_id);
                Stop::Invalid(other.to_string())
            }
        })?;
        if challenge.candidate_id != provisional {
            return Err(Stop::Invalid(
                "challenge does not target the provisional candidate".into(),
            ));
        }
        let recommended = challenge.recommendation().map(str::to_string);
        result["baseline_won"] = json!(recommended.is_none());
        result["recommended_candidate_id"] = json!(recommended);
        result["challenge"] = crate::challenges::contracts::Contract::to_value(&challenge);
    }
    context.require_active()?;
    let attempts = result["attempts"].as_array().cloned().unwrap_or_default();
    let count = |status: &str| attempts.iter().filter(|a| a["status"] == status).count();
    let scored = attempts
        .iter()
        .filter(|a| a["candidate_id"].is_string())
        .count();
    let counters = || {
        Map::from_iter([
            ("attempted".to_string(), json!(attempts.len())),
            ("valid".to_string(), json!(count("succeeded"))),
            ("rejected".to_string(), json!(count("failed"))),
            ("scored".to_string(), json!(scored)),
            ("total_attempts".to_string(), json!(budget)),
        ])
    };
    recorder.record(
        "finalizing_reflection",
        "Persisting evaluated bundle evidence",
        counters(),
    )?;
    let persisted = context.record(&result, true)?;
    if let Some(selected) = selected_candidate(&result) {
        context
            .store
            .write_reflection_review(
                &run.run_id,
                &pending_review(&selected),
                persisted.reflection_review_revision,
                true,
            )
            .map_err(|e| store_error(context, e))?;
    }
    let message = match result["reason"].as_str() {
        Some(reason) => reason.to_string(),
        None if result["baseline_won"] == true => {
            "Reflection complete; the evaluated baseline remains best".into()
        }
        None => "Reflection complete; a proposal is ready for review".into(),
    };
    recorder.record("reflection_complete", &message, counters())?;
    Ok(())
}

/// `run_reflection_stage`: the stage, its failures shown only as safe messages.
pub fn run(context: &Context, config: &Value, deps: &Deps) -> StageResult<()> {
    let run = context.require_active()?;
    let prior = run.progress[2].clone().unwrap_or_default();
    let budget = config["candidate_budget"].as_i64().unwrap_or(3);
    let mut recorder = Recorder {
        context,
        base: Map::from_iter([
            (
                "proposal_writer".to_string(),
                config["models"]["proposal_writer"]["id"].clone(),
            ),
            (
                "proposal_evaluator".to_string(),
                config["models"]["proposal_evaluator"]["id"].clone(),
            ),
            (
                "no_improvement_patience".to_string(),
                json!(NO_IMPROVEMENT_PATIENCE),
            ),
        ]),
        started_at: prior["started_at"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map_or_else(crate::runs::store::now, str::to_string),
        counts: COUNTERS.map(|name| prior[name].as_i64().unwrap_or(0)),
        total_attempts: budget.max(prior["total_attempts"].as_i64().unwrap_or(0)),
    };
    match execute(context, &run, config, deps, &mut recorder) {
        Ok(()) => Ok(()),
        Err(Stop::Cancelled) => Err(StageError::Cancelled),
        Err(stop) => {
            if let Stop::Unexpected(text) | Stop::Invalid(text) | Stop::Evaluation(text) = &stop {
                eprintln!("Run {} reflection failed: {text}", run.run_id);
            }
            let message = terminal_message(&stop);
            let details = Map::from_iter([
                (
                    "error_type".to_string(),
                    json!(match &stop {
                        Stop::Mismatch(_) => "ReflectionInputMismatchError",
                        Stop::Evaluation(_) => "ReflectionEvaluationError",
                        Stop::Invalid(_) => "ValueError",
                        _ => "RuntimeError",
                    }),
                ),
                ("error".to_string(), json!(message)),
            ]);
            if recorder.record("reflection_failed", &message, details) == Err(StageError::Cancelled)
            {
                return Err(StageError::Cancelled);
            }
            Err(StageError::Failed(match stop {
                Stop::Mismatch(text) => text,
                _ => message,
            }))
        }
    }
}
