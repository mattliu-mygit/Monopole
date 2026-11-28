//! Model judging of a run's pinned cohort (`runs/stages/judging.py`): pins the judging plan (or
//! reuses the one a resumed run pinned), reviews every planned session rubric with the pinned
//! panel, reusing stored calls, and writes the finished reviews' Scores once, inside the write
//! barrier. Any failed rubric fails the stage before anything is written.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use monopole_ces::reads::{Reads, SubagentCounts};
use monopole_ces::score::{Score, ScoreValue};
use monopole_eval::judges::plan::{build_judging_plan, judging_plan_totals};
use monopole_eval::judges::review::{ChatClient, Failure, JudgeError, NotEvaluable, SessionReview};
use monopole_eval::judges::windowing::Policy;
use serde_json::{Map, Value, json};

use super::cohort;
use super::events;
use super::stage::{Context, StageError, StageResult, object};
use super::store::StoreError;

const MAX_OUTCOMES: usize = 100;
const MAX_USAGE_FIELDS: usize = 20;
const MAX_EVIDENCE_IDS: usize = 100;
const MAX_STEPS: usize = 500;
const TEXT_LIMIT: usize = 500;

/// Makes one judge's client: a confined local CLI, or HTTP inference.
pub type ClientFactory<'a> = &'a dyn Fn(&Value) -> Result<Box<dyn ChatClient>, String>;

#[derive(Default)]
struct State {
    totals: Value,
    rubrics_completed: i64,
    rated: i64,
    not_evaluable: i64,
    reviewer_attempts_completed: i64,
    digest: i64,
    window: i64,
    merge: i64,
    scores_written: i64,
    write_failures: i64,
    failures: Vec<Value>,
    attempt_summaries: Vec<Value>,
    attempt_summary_count: i64,
    failure_details: Vec<Value>,
    failure_detail_count: i64,
    completed_calls: HashSet<String>,
    pending: Vec<(Score, String)>,
    phase: String,
    message: String,
    started_at: String,
}

impl State {
    fn payload(&self, plan_id: &str, coverage_complete: bool) -> Value {
        let t = &self.totals;
        json!({
            "plan_id": plan_id,
            "planned_rubrics": t["planned_rubrics"],
            "rubrics_completed": self.rubrics_completed,
            "rated_rubrics": self.rated,
            "not_evaluable_rubrics": self.not_evaluable,
            "minimum_reviewer_attempts": t["minimum_reviewer_attempts"],
            "maximum_reviewer_attempts": t["maximum_reviewer_attempts"],
            "reviewer_attempts_completed": self.reviewer_attempts_completed,
            "digest_steps_completed": self.digest,
            "maximum_digest_steps": t["maximum_digest_calls"],
            "window_steps_completed": self.window,
            "maximum_window_steps": t["maximum_window_calls"],
            "merge_steps_completed": self.merge,
            "maximum_merge_steps": t["maximum_merge_calls"],
            "scores_written": self.scores_written,
            "failure_count": self.failures.len(),
            "write_failure_count": self.write_failures,
            "coverage_complete": coverage_complete,
            "phase": self.phase,
            "status_message": self.message,
            "started_at": self.started_at,
            "attempt_summary_count": self.attempt_summary_count,
            "attempt_summaries_truncated": self.attempt_summary_count > self.attempt_summaries.len() as i64,
            "attempt_summaries": self.attempt_summaries,
            "failure_detail_count": self.failure_detail_count,
            "failure_details_truncated": self.failure_detail_count > self.failure_details.len() as i64,
            "failure_details": self.failure_details,
        })
    }

    /// `_record_phase_call`: counts a succeeded call once.
    fn record_phase_call(&mut self, request_id: &str, phase: &str) -> bool {
        if self.completed_calls.contains(request_id) {
            return false;
        }
        match phase {
            "digest" => self.digest += 1,
            "window" => self.window += 1,
            "merge" => self.merge += 1,
            _ => return false,
        }
        self.completed_calls.insert(request_id.to_string());
        true
    }
}

/// Python's `str(value)[:500]`, or None.
fn text(value: &Value) -> Value {
    let rendered = match value {
        Value::Null => return Value::Null,
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(_) => monopole_ces::canonical_json::to_string(value),
        other => other.to_string(),
    };
    json!(rendered.chars().take(TEXT_LIMIT).collect::<String>())
}

fn usage(value: &Value) -> Value {
    let Some(map) = value.as_object() else {
        return json!({});
    };
    let mut pairs: Vec<(&String, &Value)> = map.iter().collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    let bounded: Map<String, Value> = pairs
        .into_iter()
        .take(MAX_USAGE_FIELDS)
        .map(|(key, item)| {
            let kept = match item {
                Value::Number(_) | Value::Bool(_) | Value::Null => item.clone(),
                other => text(other),
            };
            (key.chars().take(80).collect(), kept)
        })
        .collect();
    Value::Object(bounded)
}

fn evidence_ids(value: &Value) -> Value {
    let Some(items) = value.as_array() else {
        return json!([]);
    };
    Value::Array(items.iter().take(MAX_EVIDENCE_IDS).map(text).collect())
}

/// `_attempts`: each reviewer attempt, bounded for the stage's progress.
fn attempts(values: &[Value]) -> Vec<Value> {
    values
        .iter()
        .map(|value| {
            let Some(map) = value.as_object() else {
                return json!({"status": "invalid", "message": text(value)});
            };
            let get = |key: &str| map.get(key).cloned().unwrap_or(Value::Null);
            let mut record = Map::new();
            for key in [
                "position",
                "role",
                "trigger",
                "requested_model",
                "requested_family",
                "requested_backend",
                "status",
                "skip_reason",
                "resolved_model",
                "resolved_family",
                "score",
                "transport_request_count",
                "verdict_schema_version",
            ] {
                record.insert(key.into(), get(key));
            }
            record.insert("usage".into(), usage(&get("usage")));
            record.insert("rationale".into(), text(&get("rationale")));
            record.insert("evidence_ids".into(), evidence_ids(&get("evidence_ids")));
            for key in [
                "output_mode",
                "schema_name",
                "schema_fallback_reason",
                "raw_output_digest",
                "error_type",
                "message",
            ] {
                record.insert(key.into(), text(&get(key)));
            }
            let feedback = get("behavioral_feedback");
            record.insert(
                "behavioral_feedback".into(),
                if feedback.is_object() {
                    feedback
                } else {
                    Value::Null
                },
            );
            let steps: Vec<Value> = map
                .get("steps")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .take(MAX_STEPS)
                .filter(|s| s.is_object())
                .cloned()
                .collect();
            record.insert("steps".into(), json!(steps));
            Value::Object(record)
        })
        .collect()
}

fn completed(attempts: &[Value]) -> i64 {
    attempts.iter().filter(|a| a["status"] != "skipped").count() as i64
}

fn bounded_push(items: &mut Vec<Value>, value: Value) {
    if items.len() < MAX_OUTCOMES {
        items.push(value);
    }
}

fn record_failure(
    state: &mut State,
    rubric: &str,
    error_type: &str,
    message: &str,
    raw: &[Value],
    conversation_id: &str,
) {
    let attempts = attempts(raw);
    let successful = attempts
        .iter()
        .filter(|a| a["status"] == "succeeded")
        .count();
    state.failures.push(json!({"rubric": rubric}));
    state.reviewer_attempts_completed += completed(&attempts);
    state.attempt_summary_count += 1;
    bounded_push(
        &mut state.attempt_summaries,
        json!({
            "scope": "session",
            "rubric": rubric,
            "review_status": "failed",
            "rating": null,
            "attempt_count": attempts.len(),
            "successful_reviewer_count": successful,
            "attempts": attempts,
            "conversation_id": conversation_id,
        }),
    );
    state.failure_detail_count += 1;
    bounded_push(
        &mut state.failure_details,
        json!({
            "scope": "session",
            "rubric": rubric,
            "error_type": error_type,
            "message": text(&json!(message)),
            "attempt_count": attempts.len(),
            "attempts": attempts,
            "conversation_id": conversation_id,
        }),
    );
}

fn score_number(score: &Score) -> f64 {
    match score.value {
        ScoreValue::Number(n) => n,
        ScoreValue::Bool(b) => f64::from(u8::from(b)),
        ScoreValue::Text(_) => f64::NAN,
    }
}

/// `_consume`: each expected rubric's outcome, recorded; returns the accepted Scores.
fn consume(
    state: &mut State,
    expected: &[Value],
    scores: Vec<Score>,
    failures: &[Failure],
    not_evaluable: &[NotEvaluable],
    conversation_id: &str,
) -> Vec<Score> {
    let mut accepted = Vec::new();
    let expected_ids: BTreeSet<&str> = expected.iter().filter_map(|r| r["id"].as_str()).collect();
    for descriptor in expected {
        let id = descriptor["id"].as_str().unwrap_or_default();
        let rubric_scores: Vec<&Score> = scores.iter().filter(|s| s.scorer == id).collect();
        let rubric_failures: Vec<&Failure> = failures.iter().filter(|f| f.rubric == id).collect();
        let rubric_non: Vec<&NotEvaluable> =
            not_evaluable.iter().filter(|n| n.rubric == id).collect();
        if let Some(failure) = rubric_failures.first() {
            record_failure(
                state,
                &failure.rubric,
                &failure.error_type,
                &failure.message,
                &failure.attempts,
                conversation_id,
            );
        } else if rubric_non.len() == 1 && rubric_scores.is_empty() {
            let attempts = attempts(&rubric_non[0].attempts);
            state.not_evaluable += 1;
            state.reviewer_attempts_completed += completed(&attempts);
            state.attempt_summary_count += 1;
            bounded_push(
                &mut state.attempt_summaries,
                json!({
                    "scope": "session",
                    "rubric": id,
                    "review_status": "not_evaluable",
                    "rating": null,
                    "attempt_count": attempts.len(),
                    "successful_reviewer_count": 0,
                    "attempts": attempts,
                    "conversation_id": conversation_id,
                }),
            );
        } else if rubric_scores.len() == 1 && rubric_non.is_empty() {
            let score = rubric_scores[0].clone();
            let raw = score
                .metadata
                .get("attempts")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let attempts = attempts(&raw);
            state.rated += 1;
            state.reviewer_attempts_completed += completed(&attempts);
            state.attempt_summary_count += 1;
            bounded_push(
                &mut state.attempt_summaries,
                json!({
                    "scope": "session",
                    "rubric": score.scorer,
                    "review_status": score.metadata.get("review_status").cloned().unwrap_or(json!("complete")),
                    "rating": score_number(&score),
                    "attempt_count": attempts.len(),
                    "successful_reviewer_count": score.metadata.get("successful_reviewer_count").cloned().unwrap_or(Value::Null),
                    "attempts": attempts,
                    "conversation_id": conversation_id,
                }),
            );
            accepted.push(score);
        } else {
            let duplicate = !rubric_scores.is_empty();
            record_failure(
                state,
                id,
                if duplicate {
                    "DuplicateJudgeScore"
                } else {
                    "MissingJudgeScore"
                },
                &format!(
                    "Judge returned {} for planned rubric {id}",
                    if duplicate {
                        "duplicate scores"
                    } else {
                        "no score"
                    }
                ),
                &[],
                conversation_id,
            );
        }
    }
    let mut unplanned: BTreeSet<&str> = BTreeSet::new();
    unplanned.extend(scores.iter().map(|s| s.scorer.as_str()));
    unplanned.extend(failures.iter().map(|f| f.rubric.as_str()));
    unplanned.extend(not_evaluable.iter().map(|n| n.rubric.as_str()));
    for rubric in unplanned.difference(&expected_ids) {
        record_failure(
            state,
            rubric,
            "UnexpectedJudgeOutcome",
            &format!("Judge returned unplanned rubric {rubric}"),
            &[],
            conversation_id,
        );
    }
    state.rubrics_completed += expected.len() as i64;
    accepted
}

/// Python's `f"{value:g}"`.
pub fn python_g(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let trim = |text: String| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        }
    };
    if (-4..6).contains(&exponent) {
        let decimals = (5 - exponent).max(0) as usize;
        trim(format!("{value:.decimals$}"))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa.to_string()), exponent.abs())
    }
}

/// `_failure_message`: the first failed rubric and what each of its reviewers did.
fn failure_message(state: &State, config: &Value) -> String {
    let failure = &state.failure_details[0];
    let rubric_id = failure["rubric"]
        .as_str()
        .filter(|r| !r.is_empty())
        .unwrap_or("Rubric");
    let rubric_label = config["rubrics"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|r| r["id"] == json!(rubric_id))
        .and_then(|r| r["label"].as_str())
        .unwrap_or(rubric_id);
    let labels: HashMap<&str, &str> = config["models"]["judges"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|j| Some((j["id"].as_str()?, j["label"].as_str()?)))
        .collect();
    let mut outcomes = Vec::new();
    for attempt in failure["attempts"].as_array().into_iter().flatten() {
        if !attempt.is_object() {
            continue;
        }
        let model = attempt["requested_model"]
            .as_str()
            .filter(|m| !m.is_empty())
            .unwrap_or("reviewer");
        let label = labels.get(model).copied().unwrap_or(model);
        match attempt["status"].as_str() {
            Some("succeeded") => outcomes.push(match &attempt["score"] {
                Value::Number(n) if n.is_f64() => {
                    format!("{label} scored {}", python_g(n.as_f64().unwrap()))
                }
                _ => format!("{label} succeeded"),
            }),
            Some("abstained") => outcomes.push(format!("{label} abstained")),
            Some("skipped") => outcomes.push(format!("{label} skipped")),
            _ => {
                let error_type = attempt["error_type"]
                    .as_str()
                    .filter(|e| !e.is_empty())
                    .unwrap_or("provider error");
                let requests = match &attempt["transport_request_count"] {
                    Value::Number(n) if !n.is_f64() && n.as_i64().unwrap_or(0) > 0 => {
                        format!(" after {} provider requests", n)
                    }
                    _ => String::new(),
                };
                let detail = match attempt["message"].as_str() {
                    Some(m) if !m.is_empty() => format!(": {m}"),
                    _ => String::new(),
                };
                outcomes.push(format!("{label} failed {error_type}{requests}{detail}"));
            }
        }
    }
    let mut message = format!("{rubric_label} failed");
    if !outcomes.is_empty() {
        message += &format!(": {}", outcomes.join("; "));
    }
    if state.failures.len() > 1 {
        message += &format!("; {} additional rubric failures", state.failures.len() - 1);
    }
    message
}

struct Judging<'a> {
    context: &'a Context<'a>,
    state: Mutex<State>,
    plan_id: String,
}

impl Judging<'_> {
    /// Records an event and the progress it implies, the state already locked.
    fn progress_locked(
        &self,
        state: &mut State,
        phase: &str,
        message: &str,
        coverage_complete: bool,
        details: Map<String, Value>,
    ) -> StageResult<()> {
        let event =
            events::sanitize("judging", phase, message, details).map_err(StageError::Failed)?;
        self.context
            .store
            .append_run_event(self.context.run_id, &event)
            .map_err(|e| self.context.translate(e))?;
        state.phase = event.phase;
        state.message = event.message;
        self.context
            .record(&state.payload(&self.plan_id, coverage_complete), false)?;
        Ok(())
    }

    fn progress(
        &self,
        phase: &str,
        message: &str,
        coverage_complete: bool,
        details: Map<String, Value>,
    ) -> StageResult<()> {
        let mut state = self.state.lock().unwrap();
        self.progress_locked(&mut state, phase, message, coverage_complete, details)
    }

    /// A client's or reviewer's activity event; one the event schema refuses is skipped.
    fn activity(&self, event: Value) {
        let mut value = event.as_object().cloned().unwrap_or_default();
        let phase = value
            .shift_remove("phase")
            .map(|p| render(&p))
            .unwrap_or("None".into());
        let message = value
            .shift_remove("message")
            .map(|m| render(&m))
            .unwrap_or("None".into());
        value.shift_remove("raw_output");
        if let Err(error) = self.progress(&phase, &message, false, value) {
            eprintln!(
                "Run {} skipped a judge activity event: {error:?}",
                self.context.run_id
            );
        }
    }

    /// `fail_if_needed`.
    fn fail_if_needed(&self, config: &Value) -> StageResult<()> {
        let mut state = self.state.lock().unwrap();
        if state.failures.is_empty() {
            return Ok(());
        }
        let message = failure_message(&state, config);
        self.progress_locked(&mut state, "judging_failed", &message, false, Map::new())?;
        let failed = state.payload(&self.plan_id, false);
        self.context.record(&failed, false)?;
        self.context.record(&failed, true)?;
        Err(StageError::Failed(format!(
            "{} rubric(s) failed and 0 were not evaluable",
            state.failures.len()
        )))
    }
}

fn render(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => text(other).as_str().unwrap_or_default().to_string(),
    }
}

/// `run_judging_stage`.
pub fn run(
    context: &Context,
    reads: &Reads,
    config: &Value,
    make_client: ClientFactory,
) -> StageResult<()> {
    let run = context.require_active()?;
    let Some(pinned) = run.turn_cohort.as_ref() else {
        return Err(StageError::Failed(format!(
            "Run {} has no pinned turn cohort",
            run.run_id
        )));
    };
    let counts = SubagentCounts::default();
    let (_, sessions) =
        cohort::hydrate(reads, pinned, Some(&counts)).map_err(StageError::Failed)?;
    context.require_active()?;

    let rubrics: Vec<Value> = config["rubrics"].as_array().cloned().unwrap_or_default();
    let judges: Vec<Value> = config["models"]["judges"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let policy = Policy::default();
    let views: Vec<&monopole_ces::sessions::SessionView> = sessions.values().collect();
    let built = build_judging_plan(
        &views,
        pinned["cohort_id"].as_str().unwrap_or_default(),
        &rubrics,
        &judges,
        &policy,
    )
    .map_err(|e| StageError::Failed(e.to_string()))?;
    let pinned_run = context
        .store
        .pin_judging_plan(context.run_id, &built)
        .map_err(|e| context.translate(e))?;
    let plan = pinned_run.judging_plan.clone().unwrap_or(built);
    context.require_active()?;

    let mut state = State {
        totals: judging_plan_totals(&plan),
        ..State::default()
    };
    for call in context.store.list_judge_calls(context.run_id)? {
        if call["status"] == "succeeded" {
            state.record_phase_call(
                call["request_id"].as_str().unwrap_or_default(),
                call["phase"].as_str().unwrap_or_default(),
            );
        }
    }
    let initial = pinned_run
        .stage_progress("judging")
        .cloned()
        .unwrap_or(json!({}));
    let nonempty = |key: &str| {
        initial[key]
            .as_str()
            .filter(|v| !v.is_empty())
            .map(str::to_string)
    };
    state.phase = nonempty("phase").unwrap_or("waiting".into());
    state.message = nonempty("status_message").unwrap_or("Waiting for judging activity".into());
    state.started_at = nonempty("started_at").unwrap_or_else(super::store::now);
    let planned = state.totals["planned_rubrics"].clone();
    let judging = Judging {
        context,
        state: Mutex::new(state),
        plan_id: plan["plan_id"].as_str().unwrap_or_default().to_string(),
    };
    judging.progress(
        "judging_started",
        &format!("Starting {} planned rubric judgment(s)", planned),
        false,
        Map::new(),
    )?;
    let applicable = plan["sessions"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|s| s["reviewers"].as_array().into_iter().flatten())
        .any(|r| r["status"] == "planned");
    context.require_active()?;

    let owned: Vec<(String, Box<dyn ChatClient>)> = if applicable {
        judges
            .iter()
            .map(|judge| {
                Ok((
                    judge["id"].as_str().unwrap_or_default().to_string(),
                    make_client(judge)?,
                ))
            })
            .collect::<Result<_, String>>()
            .map_err(StageError::Failed)?
    } else {
        Vec::new()
    };
    let clients: HashMap<String, &dyn ChatClient> = owned
        .iter()
        .map(|(id, c)| (id.clone(), c.as_ref()))
        .collect();
    let finished = AtomicBool::new(false);
    let reviewed: StageResult<()> = std::thread::scope(|scope| {
        // A cancel stops every client's requests at once.
        scope.spawn(|| {
            while !finished.load(Ordering::SeqCst) {
                if context.cancelled() {
                    for client in clients.values() {
                        client.abort();
                    }
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        let result = review_sessions(
            &judging, &plan, &sessions, &clients, &judges, &policy, config,
        );
        finished.store(true, Ordering::SeqCst);
        result
    });
    reviewed?;

    context.require_active()?;
    judging.fail_if_needed(config)?;
    let pending = std::mem::take(&mut judging.state.lock().unwrap().pending);
    if !pending.is_empty() {
        write_judge_scores(
            &judging,
            reads,
            &pending,
            config["force"].as_bool().unwrap_or(false),
        )?;
    }
    context.require_active()?;
    let mut state = judging.state.lock().unwrap();
    let failed_writes = state.write_failures;
    let (phase, message) = if failed_writes == 0 {
        ("judging_complete", "Judging complete")
    } else {
        ("score_writes_failed", "Judge feedback write incomplete")
    };
    judging.progress_locked(&mut state, phase, message, true, Map::new())?;
    let last = state.payload(&judging.plan_id, true);
    context.record(&last, false)?;
    context.record(&last, true)?;
    if failed_writes > 0 {
        return Err(StageError::Failed(format!(
            "Judge feedback write incomplete: {failed_writes} failure(s)"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn review_sessions(
    judging: &Judging,
    plan: &Value,
    sessions: &cohort::Sessions,
    clients: &HashMap<String, &dyn ChatClient>,
    judges: &[Value],
    policy: &Policy,
    config: &Value,
) -> StageResult<()> {
    let context = judging.context;
    let expected: Vec<Value> = plan["rubrics"].as_array().cloned().unwrap_or_default();
    for session_plan in plan["sessions"].as_array().into_iter().flatten() {
        let conversation_id = session_plan["conversation_id"].as_str().unwrap_or_default();
        let Some(session) = sessions.get(conversation_id) else {
            return Err(StageError::Failed(format!(
                "Pinned judging session is missing: {conversation_id}"
            )));
        };
        if expected.is_empty() {
            continue;
        }
        context.require_active()?;
        let evidence: Vec<Value> = session_plan["turns"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| t["trace_id"].clone())
            .collect();
        judging.progress(
            "session_started",
            &format!(
                "Reviewing session {conversation_id} with {} rubric(s)",
                expected.len()
            ),
            false,
            object([("conversation_id", json!(conversation_id))]),
        )?;
        let load = |request_id: &str| -> Result<Option<Value>, String> {
            context.require_active().map_err(|e| format!("{e:?}"))?;
            context
                .store
                .get_judge_call(context.run_id, request_id)
                .map_err(|e| e.to_string())
        };
        let record = |call: Value| -> Result<(), String> {
            context
                .store
                .record_judge_call(context.run_id, &call)
                .map_err(|e: StoreError| format!("{:?}", context.translate(e)))?;
            let mut state = judging.state.lock().unwrap();
            let request_id = call["request_id"].as_str().unwrap_or_default();
            let phase = call["phase"].as_str().unwrap_or_default();
            if call["status"] == "succeeded" && state.record_phase_call(request_id, phase) {
                judging
                    .progress_locked(
                        &mut state,
                        &format!("{phase}_completed"),
                        &format!("Completed {phase} call"),
                        false,
                        object([
                            ("artifact_id", json!(request_id)),
                            ("model", call["requested_model_id"].clone()),
                            ("conversation_id", json!(conversation_id)),
                        ]),
                    )
                    .map_err(|e| format!("{e:?}"))?;
            }
            Ok(())
        };
        let cancel_requested = || context.cancelled();
        let activity = |event: Value| judging.activity(event);
        let review = SessionReview {
            session,
            clients,
            rubrics: &expected,
            judges,
            plan,
            policy,
            load: &load,
            record: &record,
            cancel_requested: &cancel_requested,
            activity: Some(&activity),
        };
        let outcome = review.run();
        context.require_active()?;
        let accepted = {
            let mut state = judging.state.lock().unwrap();
            match outcome {
                Ok(scores) => consume(&mut state, &expected, scores, &[], &[], conversation_id),
                Err(JudgeError::Execution {
                    scores,
                    failures,
                    not_evaluable,
                }) => {
                    let mut done: BTreeSet<&str> = BTreeSet::new();
                    done.extend(scores.iter().map(|s| s.scorer.as_str()));
                    done.extend(failures.iter().map(|f| f.rubric.as_str()));
                    done.extend(not_evaluable.iter().map(|n| n.rubric.as_str()));
                    let finished: Vec<Value> = expected
                        .iter()
                        .filter(|r| done.contains(r["id"].as_str().unwrap_or_default()))
                        .cloned()
                        .collect();
                    let scores = scores.clone();
                    consume(
                        &mut state,
                        &finished,
                        scores,
                        &failures,
                        &not_evaluable,
                        conversation_id,
                    )
                }
                Err(JudgeError::Cancelled) => {
                    return Err(StageError::Failed(
                        "sliding reviewer inference cancelled".into(),
                    ));
                }
                Err(JudgeError::Invalid(text)) => return Err(StageError::Failed(text)),
            }
        };
        judging.fail_if_needed(config)?;
        let run_time = session.turns.first().map(|t| t.started_at);
        let mut state = judging.state.lock().unwrap();
        for mut score in accepted {
            score.stamp(
                session.config_version.as_deref(),
                session.git_branch.as_deref(),
                run_time.as_ref(),
            );
            score
                .metadata
                .insert("plan_id".into(), plan["plan_id"].clone());
            score
                .metadata
                .insert("evaluation_unit".into(), json!("session"));
            score
                .metadata
                .insert("evidence_trace_ids".into(), json!(evidence));
            state.pending.push((score, conversation_id.to_string()));
        }
        let message = format!(
            "Judged {} of {} planned rubrics",
            state.rubrics_completed, state.totals["planned_rubrics"]
        );
        judging.progress_locked(
            &mut state,
            "rubrics_completed",
            &message,
            false,
            object([("conversation_id", json!(conversation_id))]),
        )?;
    }
    Ok(())
}

/// `_write_judge_scores`: the finished reviews' Scores, inside the write barrier.
fn write_judge_scores(
    judging: &Judging,
    reads: &Reads,
    pending: &[(Score, String)],
    force: bool,
) -> StageResult<()> {
    let context = judging.context;
    let (catalog, writes) = reads
        .plan_judge_writes(pending, force)
        .map_err(|e| StageError::Failed(e.to_string()))?;
    context.require_active()?;
    if writes.is_empty() {
        return Ok(());
    }
    let count: usize = writes.iter().map(|(_, s)| s.len()).sum();
    judging.progress(
        "score_writes_started",
        &format!("Writing {count} judge score(s)"),
        true,
        Map::new(),
    )?;
    let writer = Reads {
        client: reads.client,
        catalog: &catalog,
        names: reads.names,
    };
    context.barrier(|| {
        for (sid, scores) in &writes {
            let written = writer.write_scores(context.run_id, "trajectory", sid, scores);
            let mut state = judging.state.lock().unwrap();
            match written {
                Ok(_) => state.scores_written += scores.len() as i64,
                Err(error) => {
                    state.write_failures += scores.len() as i64;
                    eprintln!("Run {} judge score write failed: {error}", context.run_id);
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{MAX_OUTCOMES, State, python_g, record_failure};
    use serde_json::json;

    #[test]
    fn a_resumed_call_is_counted_once() {
        let mut state = State::default();
        assert!(state.record_phase_call("req-1", "window"));
        assert!(
            !state.record_phase_call("req-1", "window"),
            "already counted"
        );
        assert!(state.record_phase_call("req-2", "digest"));
        assert!(
            !state.record_phase_call("req-3", "other"),
            "not a judging phase"
        );
        assert_eq!((state.digest, state.window, state.merge), (1, 1, 0));
    }

    #[test]
    fn failure_summaries_are_bounded_but_counted_in_full() {
        let mut state = State::default();
        let failed = MAX_OUTCOMES + 5;
        for index in 0..failed {
            let session = format!("s{index}");
            record_failure(
                &mut state,
                "judge.verification",
                "parse",
                "bad",
                &[],
                &session,
            );
        }
        let payload = state.payload("plan", false);
        assert_eq!(payload["failure_count"], json!(failed));
        assert_eq!(payload["attempt_summary_count"], json!(failed));
        assert_eq!(payload["failure_detail_count"], json!(failed));
        assert_eq!(
            payload["attempt_summaries"].as_array().unwrap().len(),
            MAX_OUTCOMES
        );
        assert_eq!(
            payload["failure_details"].as_array().unwrap().len(),
            MAX_OUTCOMES
        );
        assert_eq!(payload["attempt_summaries_truncated"], true);
        assert_eq!(payload["failure_details_truncated"], true);
        // The first failures are the ones kept.
        assert_eq!(payload["failure_details"][0]["conversation_id"], "s0");
    }

    #[test]
    fn g_formatting_matches_python() {
        for (value, expected) in [
            (0.75, "0.75"),
            (1.0, "1"),
            (0.123456789, "0.123457"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1234567.0, "1.23457e+06"),
            (100000.0, "100000"),
        ] {
            assert_eq!(python_g(value), expected);
        }
    }
}
