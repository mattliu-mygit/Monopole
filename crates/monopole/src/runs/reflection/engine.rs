//! Reflection over one exact managed instruction bundle (`runs/reflection.py`): the writer and
//! evaluator boundaries, the attempt ledger, and selection, around the native GEPA loop.
//!
//! The writer proposes complete bundle changes; each answer is validated and applied to baseline
//! A before the evaluator sees it, a rejected answer goes back to the writer as a correction,
//! and the evaluator scores every distinct revision once. Selection is Monopole's: the
//! first-best candidate scoring strictly above the baseline. The loop stops after the candidate
//! budget, a terminal writer or evaluator failure, a cancel, or two consecutive scored distinct
//! candidates without a better score.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use monopole_ces::canonical_json;
use monopole_eval::judges::http::{ErrorKind, InferenceError};
use monopole_eval::judges::inference::{JsonSchemaSpec, Message};
use monopole_eval::judges::review::{ChatClient, model_family};
use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::gepa::{self, Program};
use super::proposals::{self, Change, ProposalError};
use crate::targets::LocatorError;

pub const NO_IMPROVEMENT_PATIENCE: usize = 2;
pub const NO_VALID_PROPOSAL_REASON: &str = "No valid proposal generated";
const MAX_EXCERPT: usize = 1_000;
const CORRECTION_LIMIT: usize = 500;
const FENCE: &str = "```";
const QUOTA_EXHAUSTED_MESSAGE: &str =
    "Provider credits or quota are exhausted; add credits or raise the limit, then run again.";

const OBJECTIVE: &str = "Improve the complete managed instruction bundle to increase the agent's \
evaluation scores. Treat every target as part of one coherent configuration. The bundle may \
contain project instructions, commands, skills, and other adapter-managed prompt files.\n\n\
Current evaluation summary:\n{coaching_text}\n\n\
Propose specific, actionable edits to the lowest-scoring dimensions.\n\n\
Contract rules:\n\
- `changes` contains only files changed by the proposal, and each locator appears once.\n\
- create requires a locator admitted by the pinned target registry and absent from baseline A, \
with complete string content.\n\
- update requires a locator present in baseline A and changed complete replacement string \
content.\n\
- The complete change list is one atomic multi-file proposal; every change must be valid \
together.\n\
- An empty or no-op writer proposal is invalid.\n\
- Return JSON only, with exactly `schema_version` and `changes` at the top level and exactly \
`action`, `locator`, and `content` for every change.\n\
- Do not change unrelated documentation merely to improve an evaluator score.\n";
const BACKGROUND: &str = "The target adapter defines the complete managed instruction scope. \
Instructions should be clear, specific, non-redundant, and focused on verification, error \
handling, and effective tool use. Human review gates every promotion.\n\n\
Pinned baseline A complete inventory and contents:\n{baseline_contents}\n\n\
Pinned scope policy:\n{scope_policy}\n";
const EVALUATOR_SYSTEM: &str = "Predict how well a complete proposed managed instruction bundle \
will improve the coding agent's measured behavior. Score the bundle from 0.0 to 1.0 and briefly \
justify the score. Do not reward changes to unrelated documentation that cannot plausibly affect \
the evaluated agent behavior.";

fn evaluator_schema() -> JsonSchemaSpec {
    JsonSchemaSpec {
        name: "reflection_bundle_evaluation".into(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "rationale": {"type": "string"},
            },
            "required": ["score", "rationale"],
        }),
        examples: vec![json!({
            "score": 0.75,
            "rationale": "The proposal directly addresses the measured verification gap.",
        })],
    }
}

/// How reflection ended without a result.
#[derive(Debug, Clone, PartialEq)]
pub enum ReflectionError {
    /// `ReflectionCancelled`.
    Cancelled,
    /// `ReflectionEvaluationError`, with its message.
    Evaluation(String),
    /// `ValueError`: the inputs were invalid.
    Invalid(String),
}

/// What one reflection reads and calls.
pub struct Inputs<'a> {
    pub baseline: &'a Value,
    pub feedback: &'a [Value],
    pub coaching_text: &'a str,
    pub scope_policy: &'a Value,
    pub writer: &'a Value,
    pub evaluator: &'a Value,
    pub writer_client: &'a dyn ChatClient,
    pub evaluator_client: &'a dyn ChatClient,
    pub resolve: &'a dyn Fn(&str, bool) -> Result<(), LocatorError>,
    pub candidate_budget: i64,
    pub progress: &'a dyn Fn(Value),
    pub cancelled: &'a dyn Fn() -> bool,
}

/// A finished reflection: `ReflectionResultRecord.from_result(...).model_dump(mode="json")`
/// without a challenge.
pub type ResultRecord = Value;

// ---- text hygiene --------------------------------------------------------------------------

static SECRET_ASSIGNMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(\b(?:[a-z0-9_.-]*(?:api[_-]?key|token|secret|password|authorization|credential)[a-z0-9_.-]*)\b\s*[:=]\s*)(?:\\?["']?)([^\s,}\]\\"']+)"#,
    )
    .unwrap()
});
static BEARER_SECRET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)\bbearer\s+[^\s,}\]\\"']+"#).unwrap());
static URL_CREDENTIALS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(https?://)[^/@\s]+:[^/@\s]+@").unwrap());
static JUDGE_PROCESS_FAILURE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b[\w.-]+\s+judge exited\s+(-?\d+)\b").unwrap());

/// Python's `str.isprintable` for one character, for the characters writers and providers
/// plausibly print: controls, separators other than space, format characters, surrogates'
/// replacement, and private use count as unprintable.
fn printable(c: char) -> bool {
    let code = c as u32;
    !(code < 0x20
        || (0x7f..=0xa0).contains(&code)
        || code == 0xad
        || code == 0x1680
        || (0x2000..=0x200f).contains(&code)
        || (0x2028..=0x202f).contains(&code)
        || (0x205f..=0x2064).contains(&code)
        || (0x2066..=0x206f).contains(&code)
        || code == 0x3000
        || code == 0xfeff
        || (0xfff9..=0xfffb).contains(&code)
        || (0x0600..=0x0605).contains(&code)
        || code == 0x061c
        || code == 0x06dd
        || code == 0x070f
        || code == 0x180e
        || (0xe000..=0xf8ff).contains(&code)
        || code >= 0xf0000)
}

/// `_sanitized_text`: unprintable characters (but newlines and tabs) as spaces, common
/// credential forms redacted, at most `limit` characters.
pub fn sanitized_text(value: &str, limit: usize) -> String {
    let text: String = value
        .chars()
        .map(|c| {
            if printable(c) || matches!(c, '\n' | '\r' | '\t') {
                c
            } else {
                ' '
            }
        })
        .collect();
    let text = SECRET_ASSIGNMENT.replace_all(&text, "${1}[REDACTED]");
    let text = BEARER_SECRET.replace_all(&text, "Bearer [REDACTED]");
    let text = URL_CREDENTIALS.replace_all(&text, "${1}[REDACTED]@");
    text.chars().take(limit).collect()
}

fn error_text(type_name: &str, text: &str) -> String {
    let cleaned = sanitized_text(text, MAX_EXCERPT);
    let cleaned = crate::text::py_strip(&cleaned);
    if cleaned.is_empty() {
        type_name.to_string()
    } else {
        cleaned.to_string()
    }
}

fn redacted(value: &Value, field: Option<&str>) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| {
                    let folded = key.to_lowercase();
                    let item = if folded == "content" {
                        json!("[REDACTED]")
                    } else {
                        redacted(item, Some(&folded))
                    };
                    (key.clone(), item)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|i| redacted(i, None)).collect()),
        Value::String(_) if !matches!(field, Some("action" | "locator")) => json!("[REDACTED]"),
        other => other.clone(),
    }
}

/// `_sanitized_proposal_excerpt`: the answer's JSON structure with every body redacted, or a
/// description of malformed output.
fn proposal_excerpt(response: &str) -> String {
    match super::pyjson::loads(response) {
        Ok(parsed) => sanitized_text(
            &canonical_json::to_string(&redacted(&parsed, None)),
            MAX_EXCERPT,
        ),
        Err(_) => {
            let detected: Vec<&str> = ["schema_version", "changes", "action", "locator", "content"]
                .into_iter()
                .filter(|field| {
                    Regex::new(&format!(r#"(?i)(?:["']\s*)?{field}(?:\s*["'])?\s*:"#))
                        .unwrap()
                        .is_match(response)
                })
                .collect();
            let fields = if detected.is_empty() {
                "unknown".to_string()
            } else {
                detected.join(",")
            };
            let text = format!(
                "[malformed proposal output redacted; characters={}; lines={}; detected_fields={fields}]",
                response.chars().count(),
                response.matches('\n').count() + 1
            );
            text.chars().take(MAX_EXCERPT).collect()
        }
    }
}

fn response_digest(response: &str) -> String {
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(response.as_bytes()))
    )
}

/// `_best_effort_changed_paths`.
fn best_effort_changed_paths(response: &str) -> Vec<String> {
    let Ok(Value::Object(parsed)) = super::pyjson::loads(response) else {
        return Vec::new();
    };
    let Some(Value::Array(changes)) = parsed.get("changes") else {
        return Vec::new();
    };
    let mut paths: Vec<String> = changes
        .iter()
        .filter_map(|item| item.get("locator")?.as_str())
        .filter(|locator| !locator.is_empty())
        .map(str::to_string)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    paths.sort();
    paths
}

/// `str(exc)` for a client failure.
fn failure_text(error: &InferenceError) -> String {
    if let Some(message) = &error.message {
        return message.clone();
    }
    match &error.kind {
        ErrorKind::Cancelled => "cancelled".into(),
        ErrorKind::ContextExceeded => "provider context capacity exceeded".into(),
        ErrorKind::OutputExceeded => "provider output limit exhausted".into(),
        _ => String::new(),
    }
}

/// A failure the writer or evaluator boundary turns into its terminal message.
struct Raised {
    type_name: String,
    text: String,
    status: Option<u16>,
    provider_message: Option<String>,
}

impl Raised {
    fn value_error(text: impl Into<String>) -> Raised {
        Raised {
            type_name: "ValueError".into(),
            text: text.into(),
            status: None,
            provider_message: None,
        }
    }

    fn from_inference(error: &InferenceError) -> Raised {
        Raised {
            type_name: error.type_name().to_string(),
            text: failure_text(error),
            status: match error.kind {
                ErrorKind::Status(status) => Some(status),
                _ => None,
            },
            provider_message: error.provider_error_message.clone(),
        }
    }

    /// `_actionable_failure`.
    fn actionable(&self, role: &str) -> String {
        if let Some(status) = self.status {
            if self.provider_message.as_deref() == Some(QUOTA_EXHAUSTED_MESSAGE) {
                return format!("{role} credits or quota exhausted (HTTP {status})");
            }
            return format!("{role} transport returned HTTP {status}");
        }
        if self.type_name == "TimeoutExpired" {
            return format!("{role} invocation timed out");
        }
        if let Some(found) = JUDGE_PROCESS_FAILURE.captures(&self.text) {
            return format!("{role} process exited {}", &found[1]);
        }
        error_text(&self.type_name, &self.text)
    }
}

fn nonblank(value: &str, name: &str) -> Result<String, Raised> {
    if crate::text::py_strip(value).is_empty() {
        return Err(Raised::value_error(format!(
            "{name} must be a nonblank string"
        )));
    }
    Ok(value.to_string())
}

/// `_usage`: the provider's top-level `*_tokens` counters.
fn usage(value: &Map<String, Value>) -> Result<Map<String, Value>, Raised> {
    let mut copied = Map::new();
    for (key, count) in value {
        if key.is_empty() {
            return Err(Raised::value_error("usage keys must be nonblank strings"));
        }
        if !key.ends_with("_tokens") {
            continue;
        }
        match count.as_u64() {
            Some(n) if count.is_i64() || count.is_u64() => {
                copied.insert(key.clone(), json!(n));
            }
            _ => {
                return Err(Raised::value_error(
                    "usage values must be non-negative integers",
                ));
            }
        }
    }
    Ok(copied)
}

fn score(value: Option<&Value>, name: &str) -> Result<f64, Raised> {
    match value {
        Some(Value::Number(n)) => match n.as_f64() {
            Some(f) if f.is_finite() && (0.0..=1.0).contains(&f) => Ok(f),
            _ => Err(Raised::value_error(format!(
                "{name} must be a finite number from 0.0 to 1.0"
            ))),
        },
        _ => Err(Raised::value_error(format!(
            "{name} must be a finite number from 0.0 to 1.0"
        ))),
    }
}

fn content_map(bundle: &Value) -> Map<String, Value> {
    bundle["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t["exists"] == true && t["content"].is_string())
        .map(|t| {
            (
                t["locator"].as_str().unwrap_or_default().to_string(),
                t["content"].clone(),
            )
        })
        .collect()
}

fn candidate_id(attempt_id: &str, revision: &str) -> String {
    let digest = Sha256::digest(format!("{attempt_id}\n{revision}").as_bytes());
    format!("candidate-{}", hex::encode(digest))
}

// ---- the ledger ----------------------------------------------------------------------------

#[derive(Default)]
struct Attempt {
    attempt_id: String,
    number: usize,
    status: Option<&'static str>,
    resolved_model: Option<String>,
    resolved_family: Option<String>,
    resolved_backend: Option<String>,
    usage: Map<String, Value>,
    bundle: Option<Value>,
    changed_paths: Vec<String>,
    response_digest: Option<String>,
    response_excerpt: Option<String>,
    error_type: Option<String>,
    error: Option<String>,
    rejected: bool,
}

struct Evaluation {
    record: Value,
    score: f64,
    side_info: Value,
}

struct Reflection<'a> {
    inputs: &'a Inputs<'a>,
    baseline_revision: String,
    baseline_transport: String,
    total: usize,
    attempts: Vec<Attempt>,
    by_transport: HashMap<String, usize>,
    by_revision: HashMap<String, usize>,
    evaluations: HashMap<String, Evaluation>,
    evaluation_order: Vec<String>,
    evaluation_count: usize,
    last_rejection: Option<String>,
    terminal: Option<ReflectionError>,
    patience_seen: HashSet<String>,
    patience_best: f64,
    patience_misses: usize,
}

/// Optional detail fields of one progress event, the rest null.
#[derive(Default)]
struct Detail<'b> {
    attempt: Option<usize>,
    evaluation_id: Option<&'b str>,
    score: Option<f64>,
    error_type: Option<&'b str>,
    error: Option<&'b str>,
    changed_paths: Option<&'b [String]>,
    response_digest: Option<&'b str>,
    response_excerpt: Option<&'b str>,
}

fn text_or_null(value: Option<&str>) -> Value {
    value.map_or(Value::Null, |text| json!(text))
}

impl<'a> Reflection<'a> {
    fn writer_id(&self) -> &str {
        self.inputs.writer["id"].as_str().unwrap_or_default()
    }

    fn evaluator_id(&self) -> &str {
        self.inputs.evaluator["id"].as_str().unwrap_or_default()
    }

    fn valid_count(&self) -> usize {
        self.attempts
            .iter()
            .filter(|a| a.status == Some("succeeded"))
            .count()
    }

    fn rejected_count(&self) -> usize {
        self.attempts.iter().filter(|a| a.rejected).count()
    }

    fn scored_count(&self) -> usize {
        self.evaluation_order
            .iter()
            .filter(|r| **r != self.baseline_revision)
            .count()
    }

    fn counters(&self) -> [(&'static str, Value); 5] {
        [
            ("attempted", json!(self.attempts.len())),
            ("valid", json!(self.valid_count())),
            ("rejected", json!(self.rejected_count())),
            ("scored", json!(self.scored_count())),
            ("total_attempts", json!(self.total)),
        ]
    }

    /// `_AttemptLedger.emit`.
    fn emit(&self, phase: &str, message: &str, role: &str, model: &str, detail: Detail) {
        let attempt = detail.attempt.map(|index| &self.attempts[index]);
        let mut event = Map::new();
        event.insert("phase".into(), json!(phase));
        event.insert("message".into(), json!(message));
        event.insert(
            "candidate".into(),
            attempt.map_or(Value::Null, |a| json!(a.number)),
        );
        event.insert(
            "attempt_id".into(),
            attempt.map_or(Value::Null, |a| json!(a.attempt_id)),
        );
        event.insert("evaluation_id".into(), text_or_null(detail.evaluation_id));
        event.insert("model".into(), json!(model));
        event.insert("acting_role".into(), json!(role));
        event.insert(
            "score".into(),
            detail.score.map_or(Value::Null, crate::text::float),
        );
        event.insert("error_type".into(), text_or_null(detail.error_type));
        event.insert("error".into(), text_or_null(detail.error));
        event.insert(
            "changed_paths".into(),
            detail.changed_paths.map_or(Value::Null, |p| json!(p)),
        );
        event.insert(
            "response_digest".into(),
            text_or_null(detail.response_digest),
        );
        event.insert(
            "response_excerpt".into(),
            text_or_null(detail.response_excerpt),
        );
        for (key, value) in self.counters() {
            event.insert(key.into(), value);
        }
        (self.inputs.progress)(Value::Object(event));
    }

    fn record_terminal(&mut self, error: ReflectionError) {
        if self.terminal.is_none() {
            self.terminal = Some(error);
        }
    }

    fn check_cancel(&self) -> Result<(), ReflectionError> {
        if (self.inputs.cancelled)() {
            return Err(ReflectionError::Cancelled);
        }
        Ok(())
    }

    fn fail(&mut self, index: usize, error_type: &str, error: &str) {
        let attempt = &mut self.attempts[index];
        attempt.status = Some("failed");
        attempt.error_type = Some(error_type.into());
        attempt.error = Some(error.into());
    }

    fn reject(&mut self, index: usize, response: &str, error: &ProposalError, paths: Vec<String>) {
        let message = error_text(error.type_name(), &error.text());
        let type_name = error.type_name();
        {
            let attempt = &mut self.attempts[index];
            attempt.changed_paths = paths.clone();
            attempt.response_digest = Some(response_digest(response));
            attempt.response_excerpt = Some(proposal_excerpt(response));
            attempt.rejected = true;
        }
        self.fail(index, type_name, &message);
        self.last_rejection = Some(
            format!("{type_name}: {message}")
                .chars()
                .take(CORRECTION_LIMIT)
                .collect(),
        );
        let attempt = &self.attempts[index];
        let model = attempt
            .resolved_model
            .clone()
            .unwrap_or_else(|| self.writer_id().to_string());
        self.emit(
            "candidate_rejected",
            &format!("Rejected candidate {}: {message}", attempt.number),
            "proposal_writer",
            &model,
            Detail {
                attempt: Some(index),
                error_type: Some(type_name),
                error: Some(&message),
                changed_paths: Some(&paths),
                response_digest: attempt.response_digest.as_deref(),
                response_excerpt: attempt.response_excerpt.as_deref(),
                ..Detail::default()
            },
        );
    }

    /// `accept_writer_response`: the canonical transport text of a valid, new proposal; a
    /// rejection (`Ok(None)`) when it isn't one; a `KeyError` it can't handle.
    fn accept(&mut self, index: usize, response: &str) -> Result<Option<String>, ProposalError> {
        let mut paths = best_effort_changed_paths(response);
        let outcome = proposals::parse(response).and_then(|changes| {
            paths = changes.iter().map(|c| c.locator.clone()).collect();
            let bundle =
                proposals::materialize(&changes, self.inputs.baseline, self.inputs.resolve)?;
            let revision = bundle["revision"].as_str().unwrap_or_default().to_string();
            if self.by_revision.contains_key(&revision) {
                self.attempts[index].bundle = Some(bundle);
                return Err(ProposalError::Duplicate(format!(
                    "duplicate candidate bundle revision: {revision}"
                )));
            }
            Ok((changes, bundle))
        });
        let (changes, bundle): (Vec<Change>, Value) = match outcome {
            Ok(found) => found,
            Err(ProposalError::Key(locator)) => return Err(ProposalError::Key(locator)),
            Err(error) => {
                self.reject(index, response, &error, paths);
                return Ok(None);
            }
        };
        let canonical = proposals::serialize(&changes);
        let revision = bundle["revision"].as_str().unwrap_or_default().to_string();
        let mut sorted = paths;
        sorted.sort();
        {
            let attempt = &mut self.attempts[index];
            attempt.bundle = Some(bundle);
            attempt.changed_paths = sorted.clone();
            attempt.status = Some("succeeded");
        }
        self.by_transport.insert(canonical.clone(), index);
        self.by_revision.insert(revision, index);
        let attempt = &self.attempts[index];
        let model = attempt
            .resolved_model
            .clone()
            .unwrap_or_else(|| self.writer_id().to_string());
        self.emit(
            "candidate_valid",
            &format!(
                "Validated candidate {} with {} changed paths",
                attempt.number,
                sorted.len()
            ),
            "proposal_writer",
            &model,
            Detail {
                attempt: Some(index),
                changed_paths: Some(&sorted),
                ..Detail::default()
            },
        );
        Ok(Some(canonical))
    }

    /// `_WriterLM.__call__`; `None` stands for any exception GEPA swallows.
    fn write(&mut self, prompt: &str) -> Option<String> {
        if self.check_cancel().is_err() {
            return None;
        }
        if self.terminal.is_some() || self.attempts.len() >= self.total {
            return None;
        }
        let number = self.attempts.len() + 1;
        self.attempts.push(Attempt {
            attempt_id: format!("attempt-{number}"),
            number,
            ..Attempt::default()
        });
        let index = number - 1;
        let writer_id = self.writer_id().to_string();
        self.emit(
            "generating_candidate",
            &format!(
                "Starting proposal attempt {number} of up to {} with {writer_id}",
                self.total
            ),
            "proposal_writer",
            &writer_id,
            Detail {
                attempt: Some(index),
                ..Detail::default()
            },
        );
        let mut messages = vec![Message::new("user", prompt)];
        if let Some(correction) = self.last_rejection.take() {
            messages.push(Message::new(
                "user",
                &format!(
                    "Correct the previous proposal rejection: {correction}. Return a complete \
                     valid JSON proposal."
                ),
            ));
        }
        let model = self.inputs.writer["provider_model"]
            .as_str()
            .unwrap_or_default();
        let answer = self.inputs.writer_client.chat_json(
            model,
            &messages,
            0.0,
            4096,
            &proposals::schema(),
            "default",
            &|_| {},
        );
        let failure = match answer {
            Err(error) if error.kind == ErrorKind::Cancelled => None,
            Err(error) => Some(Raised::from_inference(&error)),
            Ok((_, response)) => match self.writer_provenance(index, &response) {
                Err(raised) => Some(raised),
                Ok(()) if (self.inputs.cancelled)() => None,
                Ok(()) => match self.accept(index, &response.content) {
                    Ok(found) => return found.map(|canonical| safe_candidate(&canonical)),
                    Err(error) => Some(Raised {
                        type_name: error.type_name().into(),
                        text: error.text(),
                        status: None,
                        provider_message: None,
                    }),
                },
            },
        };
        match failure {
            None => {
                let attempt = &mut self.attempts[index];
                attempt.status = Some("cancelled");
                attempt.error_type = Some("cancelled".into());
                attempt.error = Some("Reflection cancelled".into());
                self.record_terminal(ReflectionError::Cancelled);
                self.emit(
                    "candidate_generation_cancelled",
                    &format!("Candidate {number} generation was cancelled"),
                    "proposal_writer",
                    &writer_id,
                    Detail {
                        attempt: Some(index),
                        error_type: Some("cancelled"),
                        error: Some("Reflection cancelled"),
                        ..Detail::default()
                    },
                );
            }
            Some(raised) => {
                let message = format!(
                    "Proposal writer failed: {}",
                    raised.actionable("proposal writer")
                );
                self.fail(index, &raised.type_name, &message);
                self.record_terminal(ReflectionError::Evaluation(message.clone()));
                self.emit(
                    "candidate_generation_failed",
                    &message,
                    "proposal_writer",
                    &writer_id,
                    Detail {
                        attempt: Some(index),
                        error_type: Some(&raised.type_name),
                        error: Some(&message),
                        ..Detail::default()
                    },
                );
            }
        }
        None
    }

    fn writer_provenance(
        &mut self,
        index: usize,
        response: &monopole_eval::judges::inference::JudgeResponse,
    ) -> Result<(), Raised> {
        let model = nonblank(&response.model, "resolved writer model")?;
        let family = model_family(&model).to_string();
        let backend = self
            .inputs
            .writer_client
            .backend()
            .map(str::to_string)
            .unwrap_or_else(|| {
                self.inputs.writer["provider"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string()
            });
        let backend = nonblank(&backend, "resolved writer backend")?;
        let attempt = &mut self.attempts[index];
        attempt.resolved_model = Some(model);
        attempt.resolved_family = Some(family);
        attempt.resolved_backend = Some(backend);
        attempt.usage = usage(&response.usage)?;
        Ok(())
    }

    /// `_AttemptLedger.claim`: the bundle a candidate text names and its attempt.
    fn claim(&self, candidate: &str) -> Option<(Value, Option<usize>)> {
        let candidate = unwrap_candidate(candidate);
        if candidate == self.baseline_transport {
            return Some((self.inputs.baseline.clone(), None));
        }
        let index = *self.by_transport.get(candidate)?;
        Some((self.attempts[index].bundle.clone()?, Some(index)))
    }

    /// The evaluator GEPA calls.
    fn evaluate_candidate(&mut self, candidate: &str) -> Result<(f64, Value), ReflectionError> {
        self.check_cancel()?;
        let evaluator_id = self.evaluator_id().to_string();
        let Some((bundle, attempt)) = self.claim(candidate) else {
            let message = "Proposal evaluator received a candidate that was not validated by \
                           the writer boundary";
            let error = ReflectionError::Evaluation(message.into());
            self.record_terminal(error.clone());
            self.emit(
                "evaluation_failed",
                message,
                "proposal_evaluator",
                &evaluator_id,
                Detail {
                    error_type: Some("ReflectionEvaluationError"),
                    error: Some(message),
                    ..Detail::default()
                },
            );
            return Err(error);
        };
        let revision = bundle["revision"].as_str().unwrap_or_default().to_string();
        if let Some(cached) = self.evaluations.get(&revision) {
            return Ok((cached.score, cached.side_info.clone()));
        }
        self.evaluation_count += 1;
        let evaluation_id = format!("evaluation-{}", self.evaluation_count);
        let (phase, label) = match attempt {
            None => ("evaluating_baseline", "current bundle".to_string()),
            Some(index) => (
                "evaluating_candidate",
                format!("candidate {}", self.attempts[index].number),
            ),
        };
        self.emit(
            phase,
            &format!("Evaluating {label} with {evaluator_id}"),
            "proposal_evaluator",
            &evaluator_id,
            Detail {
                attempt,
                evaluation_id: Some(&evaluation_id),
                ..Detail::default()
            },
        );
        let bundle_text = bundle["targets"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|t| t["exists"] == true)
            .map(|t| {
                format!(
                    "## {}\n{}",
                    t["locator"].as_str().unwrap_or_default(),
                    t["content"].as_str().unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let messages = [
            Message::new("system", EVALUATOR_SYSTEM),
            Message::new(
                "user",
                &format!(
                    "## Evaluation evidence\n\n{}\n\n## Complete managed instruction bundle\n\n{bundle_text}",
                    self.inputs.coaching_text
                ),
            ),
        ];
        let model = self.inputs.evaluator["provider_model"]
            .as_str()
            .unwrap_or_default();
        let answer = self.inputs.evaluator_client.chat_json(
            model,
            &messages,
            0.0,
            512,
            &evaluator_schema(),
            "default",
            &|_| {},
        );
        let outcome = match answer {
            Err(error) if error.kind == ErrorKind::Cancelled => {
                self.record_terminal(ReflectionError::Cancelled);
                return Err(ReflectionError::Cancelled);
            }
            Err(error) => Err(Raised::from_inference(&error)),
            Ok((parsed, response)) => {
                self.evaluator_record(&evaluation_id, &revision, &parsed, &response)
            }
        };
        let (record, quality, rationale, resolved) = match outcome {
            Ok(found) => found,
            Err(raised) => {
                let message = format!(
                    "Proposal evaluator failed: {}",
                    raised.actionable("proposal evaluator")
                );
                let error = ReflectionError::Evaluation(message.clone());
                self.record_terminal(error.clone());
                self.emit(
                    "evaluation_failed",
                    &message,
                    "proposal_evaluator",
                    &evaluator_id,
                    Detail {
                        attempt,
                        evaluation_id: Some(&evaluation_id),
                        error_type: Some(&raised.type_name),
                        error: Some(&message),
                        ..Detail::default()
                    },
                );
                return Err(error);
            }
        };
        let side_info = json!({
            "predicted_quality": quality,
            "evaluator_rationale": rationale,
            "evaluation_id": evaluation_id,
            "target_revision": revision,
            "complete_bundle": content_map(&bundle),
        });
        self.evaluations.insert(
            revision.clone(),
            Evaluation {
                record,
                score: quality,
                side_info: side_info.clone(),
            },
        );
        self.evaluation_order.push(revision);
        self.emit(
            if attempt.is_none() {
                "baseline_evaluated"
            } else {
                "candidate_evaluated"
            },
            &format!("Evaluated {label}: {quality:.2} with {resolved}"),
            "proposal_evaluator",
            &resolved,
            Detail {
                attempt,
                evaluation_id: Some(&evaluation_id),
                score: Some(quality),
                ..Detail::default()
            },
        );
        Ok((quality, side_info))
    }

    /// The evaluator's answer as an `EvaluatorRecord` (without its target), checked as the
    /// Python record checks it.
    fn evaluator_record(
        &self,
        evaluation_id: &str,
        revision: &str,
        parsed: &Map<String, Value>,
        response: &monopole_eval::judges::inference::JudgeResponse,
    ) -> Result<(Value, f64, String, String), Raised> {
        let quality = score(parsed.get("score"), "evaluator score")?;
        let rationale = match parsed.get("rationale") {
            None => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(_) => return Err(Raised::value_error("evaluator rationale must be a string")),
        };
        let evaluator = self.inputs.evaluator;
        let field = |name: &str| evaluator[name].as_str().unwrap_or_default().to_string();
        let backend = self
            .inputs
            .evaluator_client
            .backend()
            .map(str::to_string)
            .unwrap_or_else(|| field("provider"));
        let backend = nonblank(&backend, "resolved evaluator backend")?;
        let family = model_family(&response.model).to_string();
        for (name, value) in [
            ("requested_model", field("id")),
            ("requested_family", field("family")),
            ("requested_backend", field("provider")),
            ("resolved_model", response.model.clone()),
            ("resolved_family", family.clone()),
        ] {
            nonblank(&value, name)?;
        }
        let usage = usage(&response.usage)?;
        let record = json!({
            "evaluation_id": evaluation_id,
            "target_revision": revision,
            "requested_model": field("id"),
            "requested_family": field("family"),
            "requested_backend": field("provider"),
            "resolved_model": response.model,
            "resolved_family": family,
            "resolved_backend": backend,
            "score": quality,
            "rationale": rationale,
            "usage": usage,
        });
        Ok((record, quality, rationale, response.model.clone()))
    }

    /// `_ScoredNoImprovementStopper`.
    fn patience(&mut self) -> bool {
        for revision in &self.evaluation_order {
            if !self.patience_seen.insert(revision.clone()) {
                continue;
            }
            let score = self.evaluations[revision].score;
            if score > self.patience_best {
                self.patience_best = score;
                self.patience_misses = 0;
            } else if *revision != self.baseline_revision {
                self.patience_misses += 1;
            }
        }
        self.patience_misses >= NO_IMPROVEMENT_PATIENCE
    }
}

impl Program for Reflection<'_> {
    type Error = ReflectionError;

    fn evaluate(&mut self, candidate: &str) -> Result<(f64, Value), ReflectionError> {
        self.evaluate_candidate(candidate)
    }

    fn propose(&mut self, prompt: &str) -> Option<String> {
        self.write(prompt)
    }

    fn should_stop(&mut self) -> bool {
        self.terminal.is_some() || (self.inputs.cancelled)() || self.patience()
    }
}

/// `_gepa_safe_candidate`.
fn safe_candidate(candidate: &str) -> String {
    if candidate.contains(FENCE) {
        format!("{FENCE}\n{candidate}\n{FENCE}")
    } else {
        candidate.to_string()
    }
}

fn unwrap_candidate(candidate: &str) -> &str {
    candidate
        .strip_prefix("```\n")
        .and_then(|rest| rest.strip_suffix("\n```"))
        .unwrap_or(candidate)
}

/// `template.format(**fields)` for a template whose only braces are its fields: one pass, so
/// a value's own braces stay as they are.
fn fill(template: &str, fields: &[(&str, &str)]) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let close = rest[open..].find('}').map_or(rest.len(), |i| open + i);
        let name = &rest[open + 1..close];
        match fields.iter().find(|(key, _)| *key == name) {
            Some((_, value)) => out.push_str(value),
            None => out.push_str(&rest[open..=close.min(rest.len() - 1)]),
        }
        rest = &rest[(close + 1).min(rest.len())..];
    }
    out.push_str(rest);
    out
}

fn prompt_json(value: &Value) -> String {
    canonical_json::dumps(
        value,
        &canonical_json::Style {
            sort_keys: true,
            ensure_ascii: true,
            indent: Some(2),
            compact: false,
        },
    )
}

fn supports(descriptor: &Value, role: &str) -> bool {
    descriptor["supported_roles"]
        .as_array()
        .is_some_and(|roles| roles.iter().any(|r| r == role))
}

/// `run_reflection`: proposes, validates, evaluates, and selects; returns the persisted
/// record.
pub fn run(inputs: &Inputs) -> Result<ResultRecord, ReflectionError> {
    let baseline_contents = content_map(inputs.baseline);
    if baseline_contents.is_empty() {
        return Err(ReflectionError::Invalid(
            "baseline must contain at least one existing managed target".into(),
        ));
    }
    if !supports(inputs.writer, "proposal_writer") {
        return Err(ReflectionError::Invalid(
            "requested writer must support proposal_writer".into(),
        ));
    }
    if !supports(inputs.evaluator, "proposal_evaluator") {
        return Err(ReflectionError::Invalid(
            "requested evaluator must support proposal_evaluator".into(),
        ));
    }
    if !(1..=super::super::config::MAX_CANDIDATE_BUDGET).contains(&inputs.candidate_budget) {
        return Err(ReflectionError::Invalid(
            "candidate_budget must be an integer between 1 and 10".into(),
        ));
    }
    if !inputs.scope_policy.is_object() {
        return Err(ReflectionError::Invalid(
            "scope policy must be a mapping".into(),
        ));
    }
    let baseline_text = prompt_json(&Value::Object(baseline_contents));
    let scope_text = prompt_json(inputs.scope_policy);
    if !inputs
        .feedback
        .iter()
        .any(monopole_eval::patterns::eligible)
    {
        return Err(ReflectionError::Evaluation(
            "Reflection requires at least one valid rated signal".into(),
        ));
    }
    if (inputs.cancelled)() {
        return Err(ReflectionError::Cancelled);
    }
    let total = inputs.candidate_budget as usize;
    let seed = proposals::serialize(&[]);
    let mut reflection = Reflection {
        inputs,
        baseline_revision: inputs.baseline["revision"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        baseline_transport: seed.clone(),
        total,
        attempts: Vec::new(),
        by_transport: HashMap::new(),
        by_revision: HashMap::new(),
        evaluations: HashMap::new(),
        evaluation_order: Vec::new(),
        evaluation_count: 0,
        last_rejection: None,
        terminal: None,
        patience_seen: HashSet::new(),
        patience_best: f64::NEG_INFINITY,
        patience_misses: 0,
    };
    gepa::optimize(
        &mut reflection,
        &seed,
        &fill(OBJECTIVE, &[("coaching_text", inputs.coaching_text)]),
        &fill(
            BACKGROUND,
            &[
                ("baseline_contents", &baseline_text),
                ("scope_policy", &scope_text),
            ],
        ),
        total,
    )?;
    reflection.check_cancel()?;
    if let Some(error) = reflection.terminal.take() {
        return Err(error);
    }
    finish(&reflection)
}

fn finish(reflection: &Reflection) -> Result<ResultRecord, ReflectionError> {
    let inputs = reflection.inputs;
    let Some(baseline) = reflection.evaluations.get(&reflection.baseline_revision) else {
        return Err(ReflectionError::Evaluation(
            "Reflection completed without baseline evaluator evidence".into(),
        ));
    };
    let baseline_score = baseline.score;
    let mut candidates: Vec<(usize, String, f64, Value)> = Vec::new();
    for (index, attempt) in reflection.attempts.iter().enumerate() {
        if attempt.status != Some("succeeded") {
            continue;
        }
        let bundle = attempt.bundle.as_ref().ok_or_else(|| {
            ReflectionError::Evaluation("Candidate is missing writer provenance".into())
        })?;
        let revision = bundle["revision"].as_str().unwrap_or_default();
        let cached = reflection.evaluations.get(revision).ok_or_else(|| {
            ReflectionError::Evaluation(format!(
                "Validated candidate {} was not evaluated",
                attempt.number
            ))
        })?;
        candidates.push((
            index,
            candidate_id(&attempt.attempt_id, revision),
            cached.score,
            cached.record.clone(),
        ));
    }
    let reason = candidates.is_empty().then_some(NO_VALID_PROPOSAL_REASON);
    let mut selected: Option<usize> = None;
    let mut best = baseline_score;
    for (position, candidate) in candidates.iter().enumerate() {
        if candidate.2 > best {
            best = candidate.2;
            selected = Some(position);
        }
    }
    let baseline_won = !candidates.is_empty() && selected.is_none();
    let recommended = selected.map(|position| candidates[position].1.clone());
    let total = reflection.total;
    let counts = |event: &mut Map<String, Value>| {
        for (key, value) in reflection.counters() {
            event.insert(key.into(), value);
        }
    };
    if reflection.patience_misses >= NO_IMPROVEMENT_PATIENCE && reflection.attempts.len() < total {
        let mut event = Map::new();
        event.insert("phase".into(), json!("early_stop"));
        event.insert(
            "message".into(),
            json!("Stopped after two consecutive attempts without a better predicted score"),
        );
        counts(&mut event);
        (inputs.progress)(Value::Object(event));
    }
    let selection_message = match (reason, selected) {
        (Some(reason), _) => reason.to_string(),
        (None, None) => "Kept the evaluated baseline over evaluated candidates".to_string(),
        (None, Some(position)) => format!(
            "Selected candidate {}",
            reflection.attempts[candidates[position].0].attempt_id
        ),
    };
    let mut event = Map::new();
    event.insert("phase".into(), json!("selection_complete"));
    event.insert("message".into(), json!(selection_message));
    event.insert(
        "candidate".into(),
        selected.map_or(Value::Null, |position| {
            json!(reflection.attempts[candidates[position].0].number)
        }),
    );
    event.insert("score".into(), crate::text::float(best));
    counts(&mut event);
    (inputs.progress)(Value::Object(event));

    let by_attempt: HashMap<usize, &(usize, String, f64, Value)> =
        candidates.iter().map(|c| (c.0, c)).collect();
    let attempts: Vec<Value> = reflection
        .attempts
        .iter()
        .enumerate()
        .map(|(index, attempt)| {
            let candidate = by_attempt.get(&index);
            let (status, error_type, error) = match attempt.status {
                Some(status) => (status, attempt.error_type.clone(), attempt.error.clone()),
                None => (
                    "failed",
                    Some("writer_attempt_incomplete".to_string()),
                    Some("Writer attempt did not finish".to_string()),
                ),
            };
            let mut paths = attempt.changed_paths.clone();
            paths.sort();
            json!({
                "attempt_id": attempt.attempt_id,
                "number": attempt.number,
                "status": status,
                "requested_writer": inputs.writer,
                "resolved_model": attempt.resolved_model,
                "resolved_family": attempt.resolved_family,
                "resolved_backend": attempt.resolved_backend,
                "usage": attempt.usage,
                "candidate_id": candidate.map(|c| c.1.clone()),
                "bundle": candidate.and(attempt.bundle.clone()),
                "changed_paths": paths,
                "response_digest": attempt.response_digest,
                "response_excerpt": attempt.response_excerpt,
                "error_type": error_type,
                "error": error,
            })
        })
        .collect();
    let evaluation = |record: &Value, target_id: &str| {
        let mut record = record.clone();
        let object = record.as_object_mut().expect("an evaluator record");
        object.shift_remove("target_revision");
        let mut ordered = Map::new();
        ordered.insert("evaluation_id".into(), object["evaluation_id"].clone());
        ordered.insert("target_id".into(), json!(target_id));
        for (key, value) in object.iter() {
            if key != "evaluation_id" {
                ordered.insert(key.clone(), value.clone());
            }
        }
        Value::Object(ordered)
    };
    let mut evaluations = vec![evaluation(&baseline.record, "baseline")];
    evaluations.extend(candidates.iter().map(|c| evaluation(&c.3, &c.1)));
    Ok(json!({
        "baseline": inputs.baseline,
        "attempts": attempts,
        "evaluations": evaluations,
        "recommended_candidate_id": recommended,
        "baseline_won": baseline_won,
        "reason": reason,
        "score_basis": "predicted_evaluator",
        "provisional_candidate_id": recommended,
        "challenge": null,
    }))
}
