//! One session's fixed-panel review (`judges/runner.py`, `judges/review.py`,
//! `judges/records.py`, and `SlidingReviewer` in `judges/sliding.py`): each positioned reviewer
//! digests every planned window once, finds evidence per rubric and window, and merges one
//! verdict per rubric; the panel's valid scores average into one session Score per rubric.
//!
//! Every model request is reused when a call record with its exact identity exists, and every
//! request's outcome is recorded, so a resumed review never pays twice for the same request.
//! Rubrics and reviewers run concurrently; one reviewer's failure aborts the session's other
//! requests, and the failed rubric reports every attempt.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::time::Duration;

use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::SessionView;
use monopole_ces::time::DateTime;
use serde_json::{Map, Value, json};

use super::cli::{CliError, CliJudge};
use super::contracts::{
    CHUNK_DIGEST_SCHEMA, ChunkDigest, ContractError, MERGED_VERDICT_SCHEMA, MergedVerdict,
    SLIDING_CONTRACT_SCHEMA_VERSION, WindowFindings, bind_merged_verdict_schema,
    bind_window_findings_schema, parse_chunk_digest, parse_merged_verdict, parse_window_findings,
};
use super::http::{Activity, ErrorKind, HttpJudge, InferenceError};
use super::inference::{JsonSchemaSpec, JudgeResponse, Message};
use super::plan::{build_judging_plan, plan_id_matches, policy_dump};
use super::sliding::{
    JUDGE_TEMPERATURE, JudgeModel, Prompts, Rubric, SLIDING_PROTOCOL_VERSION, canonical_json,
    current_rubric, judge_request_id, messages_fit, pinned_rubric, same_descriptor,
};
use super::windowing::{PlanError, Policy, build_window_plan};
use crate::scorers::py;

pub const PANEL_CONTRACT_VERSION: &str = "1";
const REASON_LIMIT: usize = 1200;
const ERROR_TEXT_LIMIT: usize = 500;
const MAX_VALIDATION_ATTEMPTS: u32 = 3;
const PROVIDER_CONCURRENCY: [(&str, usize); 2] = [("wandb", 4), ("codex", 2)];

/// A judge transport (`ChatClient`): one JSON answer per request, and an abort that stops the
/// client's requests for good.
pub trait ChatClient: Sync {
    #[allow(clippy::too_many_arguments)]
    fn chat_json(
        &self,
        model: &str,
        messages: &[Message],
        temperature: f64,
        max_tokens: i64,
        schema: &JsonSchemaSpec,
        reasoning: &str,
        activity: Activity,
    ) -> Result<(Map<String, Value>, JudgeResponse), InferenceError>;

    fn abort(&self);

    /// The client's `backend` attribute: `wandb` or `openai` over HTTP, a local CLI's name.
    fn backend(&self) -> Option<&str> {
        None
    }
}

impl ChatClient for HttpJudge {
    fn chat_json(
        &self,
        model: &str,
        messages: &[Message],
        temperature: f64,
        max_tokens: i64,
        schema: &JsonSchemaSpec,
        reasoning: &str,
        activity: Activity,
    ) -> Result<(Map<String, Value>, JudgeResponse), InferenceError> {
        HttpJudge::chat_json(
            self,
            model,
            messages,
            temperature,
            max_tokens,
            Some(schema),
            reasoning,
            activity,
        )
    }

    fn abort(&self) {
        self.cancel_flag().store(true, Ordering::SeqCst);
    }

    fn backend(&self) -> Option<&str> {
        Some(self.backend)
    }
}

impl ChatClient for CliJudge {
    fn chat_json(
        &self,
        model: &str,
        messages: &[Message],
        _temperature: f64,
        _max_tokens: i64,
        schema: &JsonSchemaSpec,
        _reasoning: &str,
        activity: Activity,
    ) -> Result<(Map<String, Value>, JudgeResponse), InferenceError> {
        CliJudge::chat_json(self, model, messages, Some(schema), activity).map_err(cli_error)
    }

    fn abort(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// The provider's name, as Python's `CliJudgeClient.backend`.
    fn backend(&self) -> Option<&str> {
        Some(self.provider.name())
    }
}

/// A local CLI's failure as the Python client raises it.
fn cli_error(error: CliError) -> InferenceError {
    match error {
        CliError::Cancelled => InferenceError::new(ErrorKind::Cancelled, 1),
        CliError::SchemaUnsupported { request_count } => {
            InferenceError::new(ErrorKind::Other("_SchemaOutputUnsupported"), request_count)
        }
        CliError::Process {
            message,
            provider_issue,
            request_count,
        } => {
            let text = |key: &str| {
                provider_issue
                    .get(key)
                    .and_then(Value::as_str)
                    .map(str::to_string)
            };
            let mut found = InferenceError::new(ErrorKind::Other("RuntimeError"), request_count);
            found.provider_error_code = text("provider_error_code");
            found.provider_error_message = text("provider_error_message");
            found.message = Some(message);
            found
        }
        CliError::Io(name, text) => {
            let mut found = InferenceError::new(ErrorKind::Other(name), 1);
            found.message = Some(text);
            found
        }
    }
}

/// Finds a stored call record (`JudgeCallRecord.model_dump(mode="json")`) by request ID. An
/// error names the Python exception the store raised.
pub type CallLoader<'a> = &'a (dyn Fn(&str) -> Result<Option<Value>, String> + Sync);
/// Stores one call record; an error names the Python exception the store raised.
pub type CallRecorder<'a> = &'a (dyn Fn(Value) -> Result<(), String> + Sync);

/// `datetime.now(timezone.utc)` as pydantic's JSON mode writes it.
fn record_time() -> String {
    let text = DateTime::now().isoformat();
    match text.strip_suffix("+00:00") {
        Some(base) => format!("{base}Z"),
        None => text,
    }
}

pub fn model_family(model_id: &str) -> &'static str {
    const PREFIXES: [(&str, &str); 18] = [
        ("claude", "anthropic"),
        ("gpt-oss", "openai"),
        ("gpt-5", "openai"),
        ("gpt-4", "openai"),
        ("gpt-3", "openai"),
        ("o1", "openai"),
        ("o3", "openai"),
        ("o4", "openai"),
        ("deepseek", "deepseek"),
        ("qwen", "qwen"),
        ("llama", "meta"),
        ("granite", "ibm"),
        ("gemma", "google"),
        ("gemini", "google"),
        ("mistral", "mistral"),
        ("mixtral", "mistral"),
        ("phi", "microsoft"),
        ("command", "cohere"),
    ];
    if model_id.is_empty() {
        return "unknown";
    }
    let lower = model_id.to_lowercase();
    let name = lower.rsplit('/').next().unwrap_or_default();
    PREFIXES
        .iter()
        .find(|(prefix, _)| name.starts_with(prefix))
        .map_or("unknown", |(_, family)| family)
}

/// The usage counts a record keeps: nonblank keys with nonnegative integer counts.
fn normalized_usage(usage: &Map<String, Value>) -> Map<String, Value> {
    usage
        .iter()
        .filter(|(key, value)| !py::strip(key).is_empty() && value.is_u64())
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn add_usage(total: &mut Map<String, Value>, addition: &Map<String, Value>) {
    for (key, value) in addition {
        let sum = total.get(key).and_then(Value::as_u64).unwrap_or(0) + value.as_u64().unwrap_or(0);
        total.insert(key.clone(), json!(sum));
    }
}

/// `_bounded_error` of a `ValueError`'s text.
fn bounded(text: &str) -> String {
    let joined: String = py::split(text)
        .join(" ")
        .chars()
        .take(ERROR_TEXT_LIMIT)
        .collect();
    if joined.is_empty() {
        "ValueError".into()
    } else {
        joined
    }
}

/// One request's audit (`JudgeCallAudit`).
#[derive(Debug, Clone)]
struct Audit {
    resolved_model: Option<String>,
    usage: Map<String, Value>,
    output_mode: Option<String>,
    schema_name: String,
    schema_fallback_reason: Option<String>,
    transport_request_count: i64,
    raw_output_digest: Option<String>,
    response_diagnostics: Vec<Value>,
    error_type: Option<String>,
    message: Option<String>,
}

fn text_of(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string)
}

impl Audit {
    fn from_response(response: &JudgeResponse, schema: &JsonSchemaSpec) -> Audit {
        Audit {
            resolved_model: Some(response.model.clone()),
            usage: normalized_usage(&response.usage),
            output_mode: Some(response.output_mode.to_string()),
            schema_name: response
                .schema_name
                .clone()
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| schema.name.clone()),
            schema_fallback_reason: response.schema_fallback_reason.map(str::to_string),
            transport_request_count: i64::from(response.transport_request_count),
            raw_output_digest: Some(response.raw_output_digest.clone()),
            response_diagnostics: response.response_diagnostics.clone(),
            error_type: None,
            message: None,
        }
    }

    fn from_stored(audit: &Value) -> Audit {
        Audit {
            resolved_model: text_of(&audit["resolved_model"]),
            usage: audit["usage"].as_object().cloned().unwrap_or_default(),
            output_mode: text_of(&audit["output_mode"]),
            schema_name: text_of(&audit["schema_name"]).unwrap_or_default(),
            schema_fallback_reason: text_of(&audit["schema_fallback_reason"]),
            transport_request_count: audit["transport_request_count"].as_i64().unwrap_or(0),
            raw_output_digest: text_of(&audit["raw_output_digest"]),
            response_diagnostics: audit["response_diagnostics"]
                .as_array()
                .cloned()
                .unwrap_or_default(),
            error_type: text_of(&audit["error_type"]),
            message: text_of(&audit["message"]),
        }
    }

    fn dump(&self) -> Value {
        json!({
            "resolved_model": self.resolved_model,
            "usage": self.usage,
            "output_mode": self.output_mode,
            "schema_name": self.schema_name,
            "schema_fallback_reason": self.schema_fallback_reason,
            "transport_request_count": self.transport_request_count,
            "raw_output_digest": self.raw_output_digest,
            "response_diagnostics": self.response_diagnostics,
            "error_type": self.error_type,
            "message": self.message,
        })
    }

    fn step(&self, phase: &'static str, artifact_id: &str, model: &str, reused: bool) -> Step {
        Step {
            phase,
            artifact_id: artifact_id.into(),
            requested_model: model.into(),
            resolved_model: self.resolved_model.clone(),
            usage: self.usage.clone(),
            output_mode: self.output_mode.clone(),
            schema_name: self.schema_name.clone(),
            schema_fallback_reason: self.schema_fallback_reason.clone(),
            transport_request_count: self.transport_request_count,
            raw_output_digest: self.raw_output_digest.clone(),
            response_diagnostics: self.response_diagnostics.clone(),
            reused,
        }
    }
}

/// One request a review made or reused (`InferenceStepAudit`).
#[derive(Debug, Clone)]
pub struct Step {
    pub phase: &'static str,
    pub artifact_id: String,
    pub requested_model: String,
    pub resolved_model: Option<String>,
    pub usage: Map<String, Value>,
    pub output_mode: Option<String>,
    pub schema_name: String,
    pub schema_fallback_reason: Option<String>,
    pub transport_request_count: i64,
    pub raw_output_digest: Option<String>,
    pub response_diagnostics: Vec<Value>,
    pub reused: bool,
}

impl Step {
    /// `_step_record`: the step's set fields, then its response diagnostics.
    pub fn record(&self) -> Value {
        let mut out = Map::new();
        let mut put = |key: &str, value: Option<Value>| {
            if let Some(value) = value {
                out.insert(key.into(), value);
            }
        };
        put("phase", Some(json!(self.phase)));
        put("artifact_id", Some(json!(self.artifact_id)));
        put("requested_model", Some(json!(self.requested_model)));
        put(
            "resolved_model",
            self.resolved_model.as_ref().map(|v| json!(v)),
        );
        put("usage", Some(Value::Object(self.usage.clone())));
        put("output_mode", self.output_mode.as_ref().map(|v| json!(v)));
        put("schema_name", Some(json!(self.schema_name)));
        put(
            "schema_fallback_reason",
            self.schema_fallback_reason.as_ref().map(|v| json!(v)),
        );
        put(
            "transport_request_count",
            Some(json!(self.transport_request_count)),
        );
        put(
            "raw_output_digest",
            self.raw_output_digest.as_ref().map(|v| json!(v)),
        );
        put("reused", Some(json!(self.reused)));
        out.insert(
            "response_diagnostics".into(),
            json!(self.response_diagnostics),
        );
        Value::Object(out)
    }
}

/// One reviewer's final answer for one rubric (`AttemptObservation`).
#[derive(Debug, Clone, Default)]
pub struct Observation {
    /// "succeeded", "abstained", "failed", or "skipped".
    pub status: &'static str,
    pub skip_reason: Option<&'static str>,
    pub resolved_model: Option<String>,
    pub score: Option<f64>,
    pub rationale: Option<String>,
    pub evidence_ids: Vec<String>,
    pub usage: Map<String, Value>,
    pub error_type: Option<String>,
    pub message: Option<String>,
    pub output_mode: Option<String>,
    pub schema_name: Option<String>,
    pub schema_fallback_reason: Option<String>,
    pub transport_request_count: i64,
    pub verdict_schema_version: Option<i64>,
    pub raw_output_digest: Option<String>,
    pub behavioral_feedback: Option<Value>,
    pub steps: Vec<Step>,
}

impl Observation {
    fn capacity_skip() -> Observation {
        Observation {
            status: "skipped",
            skip_reason: Some("insufficient_context_capacity"),
            ..Observation::default()
        }
    }
}

/// The session's run was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// Why a review stopped before its verdict.
enum Stop {
    Cancelled,
    /// The request can't fit, or the provider said it didn't (`InferenceContextExceeded`).
    Context,
    /// The provider call failed (`_JudgeInvocationFailure`).
    Invocation {
        error_type: String,
        message: String,
    },
    /// A record callback failed (`_ReviewInfrastructureFailure`), naming its exception.
    Infrastructure(String),
    /// Any other failure: the exception's name and bounded text.
    Other {
        error_type: String,
        message: String,
    },
}

impl From<ContractError> for Stop {
    fn from(error: ContractError) -> Stop {
        Stop::Other {
            error_type: error.type_name.into(),
            message: error.message,
        }
    }
}

fn value_error(text: &str) -> Stop {
    Stop::Other {
        error_type: "ValueError".into(),
        message: bounded(text),
    }
}

impl From<PlanError> for Stop {
    fn from(error: PlanError) -> Stop {
        match error {
            PlanError::Inapplicable => Stop::Other {
                error_type: "WindowPlanInapplicable".into(),
                message: "sliding review failed".into(),
            },
            PlanError::Invalid(text) => value_error(&text),
        }
    }
}

/// A request awaiting its parse before its success is recorded (`_PendingCall`).
struct Pending {
    request_id: String,
    phase: &'static str,
    rubric_id: Option<String>,
    audit: Audit,
}

/// A counting gate on one provider's concurrent requests.
struct Gate {
    free: Mutex<usize>,
    released: Condvar,
}

impl Gate {
    fn new(limit: usize) -> Gate {
        Gate {
            free: Mutex::new(limit),
            released: Condvar::new(),
        }
    }

    fn acquire(&self, timeout: Duration) -> bool {
        let free = self.free.lock().unwrap();
        let (mut free, _) = self
            .released
            .wait_timeout_while(free, timeout, |free| *free == 0)
            .unwrap();
        if *free == 0 {
            return false;
        }
        *free -= 1;
        true
    }

    fn release(&self) {
        *self.free.lock().unwrap() += 1;
        self.released.notify_one();
    }
}

struct Held<'a>(&'a Gate);

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.release();
    }
}

type Emit<'a> = &'a (dyn Fn(Map<String, Value>) + Sync);

/// The phase target or rubric one request serves.
#[derive(Clone, Copy)]
struct Request<'a> {
    phase: &'static str,
    rubric: Option<(&'a str, &'a str)>,
    item: Option<(i64, usize)>,
}

/// Every raw window and one final merge for one positioned reviewer (`SlidingReviewer`).
struct Reviewer<'a> {
    session: &'a SessionView,
    judge: JudgeModel,
    plan_id: String,
    window_plan: Value,
    policy: Policy,
    client: &'a dyn ChatClient,
    load: CallLoader<'a>,
    record: CallRecorder<'a>,
    is_cancelled: &'a (dyn Fn() -> bool + Sync),
    emit: Emit<'a>,
    gate: Option<&'a Gate>,
    digests: Mutex<Option<(Vec<ChunkDigest>, Vec<Step>)>>,
}

/// The fields a reviewer's slim pinned window plan keeps.
fn slim_window_plan(plan: &Value) -> Value {
    let mut out = Map::new();
    for key in [
        "input_cap_tokens",
        "raw_budget_tokens",
        "target_raw_tokens",
        "token_counter",
        "capacity_reserve_tokens",
        "merge_input_tokens",
    ] {
        out.insert(key.into(), plan[key].clone());
    }
    let windows: Vec<Value> = plan["windows"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|w| {
            json!({
                "index": w["index"],
                "core_trace_ids": w["core_trace_ids"],
                "raw_trace_ids": w["raw_trace_ids"],
                "raw_tokens": w["raw_tokens"],
            })
        })
        .collect();
    out.insert("windows".into(), json!(windows));
    Value::Object(out)
}

/// The judge fields the reviewer reads from a pinned positioned judge.
pub fn judge_model(judge: &Value) -> JudgeModel {
    JudgeModel {
        id: judge["id"].as_str().unwrap_or_default().into(),
        provider: judge["provider"].as_str().unwrap_or_default().into(),
        provider_model: judge["provider_model"].as_str().unwrap_or_default().into(),
        label: judge["label"].as_str().unwrap_or_default().into(),
        max_input_tokens: judge["max_input_tokens"].as_i64().unwrap_or(0),
        token_counter: judge["token_counter"].as_str().unwrap_or_default().into(),
        window_budget_tokens: judge["window_budget_tokens"].as_i64(),
        position: judge["position"].as_i64().unwrap_or(0),
    }
}

impl<'a> Reviewer<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        session: &'a SessionView,
        judge: JudgeModel,
        plan_id: &str,
        window_plan: &Value,
        policy: &Policy,
        client: &'a dyn ChatClient,
        load: CallLoader<'a>,
        record: CallRecorder<'a>,
        is_cancelled: &'a (dyn Fn() -> bool + Sync),
        emit: Emit<'a>,
        gate: Option<&'a Gate>,
    ) -> Result<Reviewer<'a>, String> {
        if !plan_id.starts_with("sha256:") {
            return Err("pinned judging plan ID is invalid".into());
        }
        let expected = build_window_plan(
            session,
            policy,
            judge.max_input_tokens,
            &judge.token_counter,
            judge.window_budget_tokens,
        )
        .map_err(|error| error.to_string())?;
        if &slim_window_plan(&expected) != window_plan {
            return Err(
                "pinned window plan does not match current session evidence and policy".into(),
            );
        }
        Ok(Reviewer {
            session,
            judge,
            plan_id: plan_id.into(),
            window_plan: expected,
            policy: *policy,
            client,
            load,
            record,
            is_cancelled,
            emit,
            gate,
            digests: Mutex::new(None),
        })
    }

    fn prompts(&self) -> Prompts<'_> {
        Prompts::new(
            self.session,
            &self.plan_id,
            &self.window_plan,
            &self.judge.token_counter,
        )
    }

    fn windows(&self) -> &[Value] {
        self.window_plan["windows"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn check_cancelled(&self) -> Result<(), Stop> {
        if (self.is_cancelled)() {
            return Err(Stop::Cancelled);
        }
        Ok(())
    }

    fn base_event(&self, phase: &str, message: String) -> Map<String, Value> {
        let mut event = Map::new();
        event.insert("phase".into(), json!(phase));
        event.insert("message".into(), json!(message));
        event.insert("model".into(), json!(self.judge.id));
        event.insert(
            "conversation_id".into(),
            json!(self.session.conversation_id),
        );
        event
    }

    fn call_record(
        &self,
        request_id: &str,
        phase: &str,
        rubric_id: Option<&str>,
        result: Option<&Value>,
        audit: &Audit,
    ) -> Result<(), Stop> {
        let record = json!({
            "request_id": request_id,
            "phase": phase,
            "conversation_id": self.session.conversation_id,
            "reviewer_position": self.judge.position,
            "requested_model_id": self.judge.id,
            "rubric_id": rubric_id,
            "status": if result.is_some() { "succeeded" } else { "failed" },
            "reusable": result.is_some(),
            "result": result,
            "audit": audit.dump(),
            "created_at": record_time(),
        });
        (self.record)(record).map_err(Stop::Infrastructure)
    }

    #[allow(clippy::too_many_arguments)]
    fn infer(
        &self,
        request: Request,
        messages: &[Message],
        max_tokens: i64,
        schema: &JsonSchemaSpec,
        steps: &mut Vec<Step>,
        usage: &mut Map<String, Value>,
        reasoning_override: Option<&'static str>,
    ) -> Result<(Value, Option<Pending>), Stop> {
        let phase = request.phase;
        let estimated = messages_fit(&self.judge, &self.policy, messages, max_tokens, schema)
            .ok_or(Stop::Context)?;
        let reasoning = reasoning_override
            .unwrap_or_else(|| super::sliding::reasoning(&self.judge.provider, phase, 1));
        let request_id = judge_request_id(
            &self.judge.id,
            &self.judge.provider_model,
            messages,
            schema,
            JUDGE_TEMPERATURE,
            max_tokens,
            reasoning,
            SLIDING_PROTOCOL_VERSION,
        );
        if let Some(stored) = (self.load)(&request_id).map_err(Stop::Infrastructure)? {
            let result = stored["result"].clone();
            if result.is_null() {
                return Err(value_error("reusable judge call has no result"));
            }
            let audit = Audit::from_stored(&stored["audit"]);
            steps.push(audit.step(phase, &request_id, &self.judge.id, true));
            return Ok((result, None));
        }
        self.check_cancelled()?;
        let label = &self.judge.label;
        let (index, total) = request.item.unwrap_or((0, 0));
        let rubric_label = request.rubric.map_or("", |(_, label)| label);
        let message = match phase {
            "digest" => format!("{label} is digesting chunk {index} of {total}"),
            "window" => {
                format!("{label} is reviewing window {index} of {total} for {rubric_label}")
            }
            _ => format!("{label} is merging {rubric_label}"),
        };
        let mut event = self.base_event(&format!("{phase}_started"), message);
        event.insert("artifact_id".into(), json!(request_id));
        event.insert("estimated_input_tokens".into(), json!(estimated));
        event.insert("max_output_tokens".into(), json!(max_tokens));
        event.insert(
            "model_context_tokens".into(),
            json!(self.judge.max_input_tokens),
        );
        if let Some((id, _)) = request.rubric {
            event.insert("rubric".into(), json!(id));
        }
        if let Some((index, total)) = request.item {
            event.insert("item_index".into(), json!(index));
            event.insert("item_total".into(), json!(total));
        }
        (self.emit)(event.clone());
        let context: Map<String, Value> = event
            .iter()
            .filter(|(key, _)| !matches!(key.as_str(), "phase" | "message"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let contextual = |transport: Value| {
            let mut merged = transport.as_object().cloned().unwrap_or_default();
            for (key, value) in &context {
                merged.insert(key.clone(), value.clone());
            }
            (self.emit)(merged);
        };
        let answer = {
            let _held = match self.gate {
                Some(gate) => {
                    while !gate.acquire(Duration::from_millis(100)) {
                        self.check_cancelled()?;
                    }
                    let held = Held(gate);
                    self.check_cancelled()?;
                    Some(held)
                }
                None => None,
            };
            self.client.chat_json(
                &self.judge.provider_model,
                messages,
                JUDGE_TEMPERATURE,
                max_tokens,
                schema,
                reasoning,
                &contextual,
            )
        };
        let rubric_id = request.rubric.map(|(id, _)| id);
        let (parsed, response) = match answer {
            Ok(found) => found,
            Err(error) if error.kind == ErrorKind::Cancelled => return Err(Stop::Cancelled),
            Err(error) => {
                return Err(self.failed_call(
                    request,
                    &event,
                    &request_id,
                    schema,
                    error,
                    steps,
                    usage,
                ));
            }
        };
        let audit = Audit::from_response(&response, schema);
        add_usage(usage, &audit.usage);
        steps.push(audit.step(phase, &request_id, &self.judge.id, false));
        Ok((
            Value::Object(parsed),
            Some(Pending {
                request_id,
                phase,
                rubric_id: rubric_id.map(str::to_string),
                audit,
            }),
        ))
    }

    /// Records a failed provider call and returns why the review stops.
    #[allow(clippy::too_many_arguments)]
    fn failed_call(
        &self,
        request: Request,
        event: &Map<String, Value>,
        request_id: &str,
        schema: &JsonSchemaSpec,
        error: InferenceError,
        steps: &mut Vec<Step>,
        usage: &mut Map<String, Value>,
    ) -> Stop {
        let phase = request.phase;
        let count = if error.transport_request_count > 0 {
            i64::from(error.transport_request_count)
        } else {
            1
        };
        let failure_type = error
            .provider_error_code
            .clone()
            .filter(|code| !code.is_empty())
            .unwrap_or_else(|| error.type_name().to_string());
        let failure_message = error
            .provider_error_message
            .clone()
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| "judge invocation failed".into());
        let (index, total) = request.item.unwrap_or((0, 0));
        let target = match phase {
            "digest" => format!("digest chunk {index} of {total}"),
            "window" => format!("window {index} of {total}"),
            _ => "verdict merge".into(),
        };
        let mut failed = event.clone();
        failed.insert("phase".into(), json!("provider_failed"));
        failed.insert(
            "message".into(),
            json!(format!(
                "{} failed {target} after {count} provider attempt{}: {}",
                self.judge.label,
                if count != 1 { "s" } else { "" },
                error.type_name()
            )),
        );
        failed.insert("request_attempt".into(), json!(count));
        failed.insert("max_attempts".into(), json!(count));
        failed.insert("retry_reason".into(), json!(phase));
        failed.insert("error_category".into(), json!(failure_type));
        failed.insert("provider_error_message".into(), json!(failure_message));
        (self.emit)(failed);
        let output_exceeded = error.kind == ErrorKind::OutputExceeded;
        let audit = match error.response.as_deref() {
            Some(response) => {
                let mut audit = Audit::from_response(response, schema);
                if !output_exceeded {
                    audit.transport_request_count = count;
                }
                audit
            }
            None => Audit {
                resolved_model: None,
                usage: Map::new(),
                output_mode: None,
                schema_name: schema.name.clone(),
                schema_fallback_reason: None,
                transport_request_count: count,
                raw_output_digest: None,
                response_diagnostics: Vec::new(),
                error_type: None,
                message: None,
            },
        };
        let audit = Audit {
            error_type: Some(failure_type.clone()),
            message: Some(failure_message.clone()),
            ..audit
        };
        add_usage(usage, &audit.usage);
        steps.push(audit.step(phase, request_id, &self.judge.id, false));
        if let Err(stop) = self.call_record(
            request_id,
            phase,
            request.rubric.map(|(id, _)| id),
            None,
            &audit,
        ) {
            return stop;
        }
        match error.kind {
            ErrorKind::ContextExceeded => Stop::Context,
            ErrorKind::OutputExceeded => Stop::Other {
                error_type: "InferenceOutputExceeded".into(),
                message: "provider output limit exhausted".into(),
            },
            _ => Stop::Invocation {
                error_type: failure_type,
                message: failure_message,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_validated<T>(
        &self,
        request: Request,
        messages: Vec<Message>,
        schema: &JsonSchemaSpec,
        parse: impl Fn(&Value) -> Result<T, ContractError>,
        steps: &mut Vec<Step>,
        usage: &mut Map<String, Value>,
    ) -> Result<T, Stop> {
        let max_tokens = self.policy.generation_budget(self.judge.max_input_tokens);
        let wandb = self.judge.provider == "wandb";
        let mut active = messages.clone();
        for attempt in 1..=MAX_VALIDATION_ATTEMPTS {
            let reasoning = (attempt > 1 && wandb).then_some("disabled");
            let (payload, pending) = self.infer(
                request, &active, max_tokens, schema, steps, usage, reasoning,
            )?;
            let error = match parse(&payload) {
                Ok(result) => {
                    if let Some(pending) = &pending {
                        self.call_record(
                            &pending.request_id,
                            pending.phase,
                            pending.rubric_id.as_deref(),
                            Some(&payload),
                            &pending.audit,
                        )?;
                    }
                    return Ok(result);
                }
                Err(error) => error,
            };
            let Some(pending) = pending else {
                return Err(error.into());
            };
            let audit = Audit {
                error_type: Some(error.type_name.into()),
                message: Some(error.message.clone()),
                ..pending.audit.clone()
            };
            self.call_record(
                &pending.request_id,
                pending.phase,
                pending.rubric_id.as_deref(),
                None,
                &audit,
            )?;
            if attempt == MAX_VALIDATION_ATTEMPTS {
                return Err(error.into());
            }
            let mut event = self.base_event(
                "validation_retry",
                format!(
                    "{} returned JSON that failed schema validation; retrying correction attempt {} of {MAX_VALIDATION_ATTEMPTS}",
                    self.judge.label,
                    attempt + 1
                ),
            );
            event.insert("rubric".into(), json!(request.rubric.map(|(id, _)| id)));
            event.insert("artifact_id".into(), json!(pending.request_id));
            event.insert("request_attempt".into(), json!(attempt + 1));
            event.insert("max_attempts".into(), json!(MAX_VALIDATION_ATTEMPTS));
            event.insert("error_category".into(), json!(error.type_name));
            event.insert("provider_error_message".into(), json!(error.message));
            event.insert("retry_reason".into(), json!("schema_validation"));
            event.insert("output_mode".into(), json!(pending.audit.output_mode));
            (self.emit)(event);
            active = messages.clone();
            active.push(Message::new("assistant", &canonical_json(&payload)));
            active.push(Message::new(
                "user",
                &format!(
                    "Correction attempt {} of {MAX_VALIDATION_ATTEMPTS}. The prior JSON failed validation: {}. Correct only the invalid fields and return the complete JSON object.",
                    attempt + 1,
                    error.message
                ),
            ));
        }
        unreachable!("the last validation attempt returns")
    }

    fn ensure_digests(
        &self,
        steps: &mut Vec<Step>,
        usage: &mut Map<String, Value>,
    ) -> Result<Vec<ChunkDigest>, Stop> {
        let mut cached = self.digests.lock().unwrap();
        if let Some((digests, digest_steps)) = cached.as_ref() {
            steps.extend(digest_steps.iter().map(|step| Step {
                reused: true,
                ..step.clone()
            }));
            return Ok(digests.clone());
        }
        let first = steps.len();
        let prompts = self.prompts();
        let total = self.windows().len();
        let mut digests = Vec::new();
        for window in self.windows() {
            let chunk_id = prompts.chunk_id(window);
            let messages = prompts.digest_messages(&prompts.core_text(window));
            let request = Request {
                phase: "digest",
                rubric: None,
                item: Some((window["index"].as_i64().unwrap_or(0), total)),
            };
            digests.push(self.infer_validated(
                request,
                messages,
                &CHUNK_DIGEST_SCHEMA,
                |payload| parse_chunk_digest(payload, &chunk_id),
                steps,
                usage,
            )?);
        }
        *cached = Some((digests.clone(), steps[first..].to_vec()));
        Ok(digests)
    }

    fn verdict(
        &self,
        descriptor: &Value,
        steps: &mut Vec<Step>,
        usage: &mut Map<String, Value>,
    ) -> Result<MergedVerdict, Stop> {
        let rubric: &Rubric = pinned_rubric(descriptor).map_err(|text| value_error(&text))?;
        let id = descriptor["id"].as_str().unwrap_or_default();
        let label = descriptor["label"].as_str().unwrap_or_default();
        let digests = self.ensure_digests(steps, usage)?;
        let prompts = self.prompts();
        let total = self.windows().len();
        let mut found: Vec<WindowFindings> = Vec::new();
        for (index, window) in self.windows().iter().enumerate() {
            let (messages, aliases, raw_text) =
                prompts.window_messages(rubric, index, window, &digests)?;
            let labels: Vec<String> = aliases.iter().map(|(label, _)| label.clone()).collect();
            let schema = bind_window_findings_schema(&labels)?;
            let window_id = window["window_id"].as_str().unwrap_or_default();
            let request = Request {
                phase: "window",
                rubric: Some((id, label)),
                item: Some((index as i64 + 1, total)),
            };
            found.push(self.infer_validated(
                request,
                messages,
                &schema,
                |payload| {
                    parse_window_findings(
                        payload,
                        &aliases,
                        &raw_text,
                        self.policy.finding_max_tokens,
                        window_id,
                    )
                },
                steps,
                usage,
            )?);
        }
        let findings = Prompts::deduplicated_findings(&found);
        let finding_evidence: Vec<(String, Vec<String>)> = findings
            .iter()
            .map(|f| (f.finding_id.clone(), f.evidence_ids.clone()))
            .collect();
        let ids: Vec<String> = finding_evidence.iter().map(|(id, _)| id.clone()).collect();
        let schema = bind_merged_verdict_schema(&ids)?;
        let request = Request {
            phase: "merge",
            rubric: Some((id, label)),
            item: None,
        };
        self.infer_validated(
            request,
            prompts.merge_messages(rubric, &digests, &findings),
            &schema,
            |payload| parse_merged_verdict(payload, &finding_evidence),
            steps,
            usage,
        )
    }

    /// Reviews one pinned rubric, failing closed into the observation.
    fn review(&self, descriptor: &Value) -> Result<Observation, Cancelled> {
        let mut steps = Vec::new();
        let mut usage = Map::new();
        let found = self.verdict(descriptor, &mut steps, &mut usage);
        let rubric_id = descriptor["id"].as_str().unwrap_or_default();
        let rubric_label = descriptor["label"].as_str().unwrap_or_default();
        let transport: i64 = steps
            .iter()
            .filter(|s| !s.reused)
            .map(|s| s.transport_request_count)
            .sum();
        let last = steps.last().cloned();
        let from_last = |observation: Observation| Observation {
            resolved_model: last.as_ref().and_then(|s| s.resolved_model.clone()),
            output_mode: last.as_ref().and_then(|s| s.output_mode.clone()),
            schema_name: last.as_ref().map(|s| s.schema_name.clone()),
            schema_fallback_reason: last.as_ref().and_then(|s| s.schema_fallback_reason.clone()),
            raw_output_digest: last.as_ref().and_then(|s| s.raw_output_digest.clone()),
            transport_request_count: transport,
            usage: usage.clone(),
            steps: steps.clone(),
            ..observation
        };
        let verdict = match found {
            Ok(verdict) => verdict,
            Err(Stop::Cancelled) => return Err(Cancelled),
            Err(Stop::Context) => {
                let mut event = self.base_event(
                    "context_capacity_skipped",
                    format!("{} exceeded its context capacity", self.judge.label),
                );
                event.insert("rubric".into(), json!(rubric_id));
                (self.emit)(event);
                return Ok(from_last(Observation::capacity_skip()));
            }
            Err(stop) => {
                let (error_type, message, provider) = match stop {
                    Stop::Invocation {
                        error_type,
                        message,
                    } => (error_type, message, true),
                    Stop::Infrastructure(name) => {
                        (name, "review infrastructure failed".into(), true)
                    }
                    Stop::Other {
                        error_type,
                        message,
                    } => (error_type, message, false),
                    Stop::Cancelled | Stop::Context => unreachable!(),
                };
                if let (Some(step), false) = (&last, provider) {
                    let mut event = self.base_event(
                        "validation_failed",
                        format!(
                            "{} returned invalid {} output for {rubric_label}",
                            self.judge.label, step.phase
                        ),
                    );
                    event.insert("rubric".into(), json!(rubric_id));
                    event.insert("artifact_id".into(), json!(step.artifact_id));
                    event.insert("error_category".into(), json!(error_type));
                    event.insert("provider_error_message".into(), json!(message));
                    event.insert("output_mode".into(), json!(step.output_mode));
                    event.insert("output_sha256".into(), json!(step.raw_output_digest));
                    if let Some(diagnostic) = step.response_diagnostics.last() {
                        event.insert("finish_reason".into(), diagnostic["finish_reason"].clone());
                        event.insert(
                            "completion_tokens".into(),
                            diagnostic["usage"]["completion_tokens"].clone(),
                        );
                        event.insert(
                            "reasoning_tokens".into(),
                            diagnostic["completion_details"]["reasoning_tokens"].clone(),
                        );
                    }
                    (self.emit)(event);
                }
                return Ok(from_last(Observation {
                    status: "failed",
                    error_type: Some(error_type),
                    message: Some(message),
                    ..Observation::default()
                }));
            }
        };
        let common = Observation {
            resolved_model: Some(
                last.as_ref()
                    .map_or(Some(self.judge.id.clone()), |s| s.resolved_model.clone())
                    .unwrap_or_default(),
            ),
            usage: usage.clone(),
            evidence_ids: verdict.evidence_ids.clone(),
            output_mode: last.as_ref().and_then(|s| s.output_mode.clone()),
            schema_name: Some(MERGED_VERDICT_SCHEMA.name.clone()),
            schema_fallback_reason: last.as_ref().and_then(|s| s.schema_fallback_reason.clone()),
            transport_request_count: transport,
            verdict_schema_version: Some(SLIDING_CONTRACT_SCHEMA_VERSION),
            raw_output_digest: last.as_ref().and_then(|s| s.raw_output_digest.clone()),
            rationale: Some(verdict.rationale.clone()),
            steps,
            ..Observation::default()
        };
        if verdict.status == "insufficient_evidence" {
            return Ok(Observation {
                status: "abstained",
                ..common
            });
        }
        Ok(Observation {
            status: "succeeded",
            score: verdict.score.as_ref().and_then(|n| n.as_f64()),
            behavioral_feedback: verdict.feedback.as_ref().map(|f| f.dump()),
            ..common
        })
    }
}

/// One reviewer's observation in a panel (`ReviewAttempt`).
#[derive(Debug, Clone)]
pub struct Attempt {
    pub position: i64,
    pub role: String,
    pub requested_model: String,
    pub requested_family: String,
    pub requested_backend: String,
    pub observation: Observation,
}

impl Attempt {
    /// `_attempt_record`: the attempt as a Score's details keep it.
    pub fn record(&self) -> Value {
        let o = &self.observation;
        json!({
            "position": self.position,
            "role": self.role,
            "trigger": "panel",
            "requested_model": self.requested_model,
            "requested_family": self.requested_family,
            "requested_backend": self.requested_backend,
            "status": o.status,
            "skip_reason": o.skip_reason,
            "resolved_model": o.resolved_model,
            "resolved_family": o.resolved_model.as_deref().filter(|m| !m.is_empty()).map(model_family),
            "score": o.score,
            "rationale": o.rationale,
            "evidence_ids": o.evidence_ids,
            "usage": o.usage,
            "output_mode": o.output_mode,
            "schema_name": o.schema_name,
            "schema_fallback_reason": o.schema_fallback_reason,
            "transport_request_count": o.transport_request_count,
            "verdict_schema_version": o.verdict_schema_version,
            "raw_output_digest": o.raw_output_digest,
            "error_type": o.error_type,
            "message": o.message,
            "behavioral_feedback": o.behavioral_feedback,
            "steps": o.steps.iter().map(Step::record).collect::<Vec<_>>(),
        })
    }
}

/// A panel's aggregate for one rubric (`PanelOutcome`).
#[derive(Debug, Clone)]
pub struct PanelOutcome {
    pub rating: Option<f64>,
    /// "complete", "degraded", "not_evaluable", or "failed".
    pub status: &'static str,
    pub attempts: Vec<Attempt>,
    pub successful_count: usize,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub spread: Option<f64>,
}

impl PanelOutcome {
    fn unrated(status: &'static str, attempts: Vec<Attempt>, successful_count: usize) -> Self {
        PanelOutcome {
            rating: None,
            status,
            attempts,
            successful_count,
            minimum: None,
            maximum: None,
            spread: None,
        }
    }
}

/// Invokes the panel concurrently and aggregates its valid observations (`execute_panel`). The
/// first failed observation or cancellation stops the reviewers still running.
fn execute_panel(
    judges: &[Value],
    invoke: &(dyn Fn(&Value) -> Result<Observation, Cancelled> + Sync),
    cancel_pending: &(dyn Fn() + Sync),
) -> Result<PanelOutcome, Cancelled> {
    let mut observations: HashMap<i64, Observation> = HashMap::new();
    let mut first_error = false;
    let mut failure_seen = false;
    let mut cancelling = false;
    let cancel_outstanding = |cancelling: &mut bool| {
        if !*cancelling {
            *cancelling = true;
            cancel_pending();
        }
    };
    std::thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel();
        for judge in judges {
            let sender = sender.clone();
            scope.spawn(move || {
                let _ = sender.send((judge["position"].as_i64().unwrap_or(0), invoke(judge)));
            });
        }
        drop(sender);
        for (position, found) in receiver {
            match found {
                Err(Cancelled) => {
                    if !failure_seen && !first_error {
                        first_error = true;
                        cancel_outstanding(&mut cancelling);
                    }
                }
                Ok(observation) => {
                    let failed = observation.status == "failed";
                    observations.insert(position, observation);
                    if failed && !failure_seen {
                        failure_seen = true;
                        cancel_outstanding(&mut cancelling);
                    }
                }
            }
        }
    });
    if first_error {
        return Err(Cancelled);
    }
    let attempts: Vec<Attempt> = judges
        .iter()
        .filter_map(|judge| {
            let position = judge["position"].as_i64().unwrap_or(0);
            observations.remove(&position).map(|observation| Attempt {
                position,
                role: judge["role"].as_str().unwrap_or("judge").into(),
                requested_model: judge["id"].as_str().unwrap_or_default().into(),
                requested_family: judge["family"].as_str().unwrap_or_default().into(),
                requested_backend: judge["provider"].as_str().unwrap_or_default().into(),
                observation,
            })
        })
        .collect();
    if failure_seen {
        let successful = attempts
            .iter()
            .filter(|a| a.observation.status == "succeeded")
            .count();
        return Ok(PanelOutcome::unrated("failed", attempts, successful));
    }
    let scores: Vec<f64> = attempts
        .iter()
        .filter(|a| a.observation.status == "succeeded")
        .filter_map(|a| a.observation.score)
        .collect();
    let eligible: Vec<&Attempt> = attempts
        .iter()
        .filter(|a| a.observation.status != "skipped")
        .collect();
    if eligible.is_empty() || eligible.iter().all(|a| a.observation.status == "abstained") {
        return Ok(PanelOutcome::unrated("not_evaluable", attempts, 0));
    }
    if scores.is_empty() {
        return Ok(PanelOutcome::unrated("failed", attempts, 0));
    }
    let minimum = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let status = if scores.len() == attempts.len() {
        "complete"
    } else {
        "degraded"
    };
    Ok(PanelOutcome {
        rating: Some(scores.iter().sum::<f64>() / scores.len() as f64),
        status,
        successful_count: scores.len(),
        attempts,
        minimum: Some(minimum),
        maximum: Some(maximum),
        spread: Some(maximum - minimum),
    })
}

/// A rubric no reviewer scored validly (`JudgeFailure`).
#[derive(Debug, Clone)]
pub struct Failure {
    pub rubric: String,
    pub message: String,
    pub error_type: String,
    pub attempts: Vec<Value>,
}

/// A rubric every eligible reviewer abstained on (`JudgeNotEvaluable`).
#[derive(Debug, Clone)]
pub struct NotEvaluable {
    pub rubric: String,
    pub attempts: Vec<Value>,
}

#[derive(Debug)]
pub enum JudgeError {
    Cancelled,
    /// The request doesn't match its pinned plan (`ValueError`).
    Invalid(String),
    /// Some rubrics failed or weren't evaluable; the finished rubrics' Scores are kept
    /// (`JudgeExecutionError`).
    Execution {
        scores: Vec<Score>,
        failures: Vec<Failure>,
        not_evaluable: Vec<NotEvaluable>,
    },
}

impl std::fmt::Display for JudgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JudgeError::Cancelled => f.write_str("sliding reviewer inference cancelled"),
            JudgeError::Invalid(text) => f.write_str(text),
            JudgeError::Execution {
                failures,
                not_evaluable,
                ..
            } => write!(
                f,
                "{} rubric(s) failed and {} were not evaluable",
                failures.len(),
                not_evaluable.len()
            ),
        }
    }
}

fn reason(attempts: &[Attempt]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for attempt in attempts {
        let Some(feedback) = attempt
            .observation
            .behavioral_feedback
            .as_ref()
            .filter(|_| attempt.observation.status == "succeeded")
        else {
            continue;
        };
        for (label, key) in [
            ("Success", "success"),
            ("Problem", "problem"),
            ("Next", "desired_behavior"),
        ] {
            if let Some(value) = feedback[key].as_str().filter(|v| !v.is_empty()) {
                let part = format!("{label}: {}", py::split(value).join(" "));
                if !parts.contains(&part) {
                    parts.push(part);
                }
            }
        }
    }
    parts.join(" | ").chars().take(REASON_LIMIT).collect()
}

fn failure_message(rubric_id: &str, attempts: &[Attempt], successful: usize) -> String {
    let failed: Vec<&Attempt> = attempts
        .iter()
        .filter(|a| a.observation.status == "failed")
        .collect();
    if failed.is_empty() {
        return format!("No reviewer produced a valid score for {rubric_id}");
    }
    let note = match successful {
        0 => String::new(),
        1 => " after 1 reviewer succeeded".into(),
        n => format!(" after {n} reviewers succeeded"),
    };
    let details: Vec<String> = failed
        .iter()
        .map(|a| {
            format!(
                "{} ({}): {}",
                a.requested_model,
                a.observation.error_type.as_deref().unwrap_or("None"),
                a.observation.message.as_deref().unwrap_or("None")
            )
        })
        .collect();
    format!(
        "Review failed for {rubric_id}{note}: {}",
        details.join("; ")
    )
}

/// One session's review request against its pinned plan.
pub struct SessionReview<'a> {
    pub session: &'a SessionView,
    /// Each judge's client, by judge model ID.
    pub clients: &'a HashMap<String, &'a dyn ChatClient>,
    /// Pinned rubric catalog descriptors.
    pub rubrics: &'a [Value],
    /// Pinned positioned judges.
    pub judges: &'a [Value],
    /// The pinned judging plan (`JudgingPlan.model_dump(mode="json")`).
    pub plan: &'a Value,
    pub policy: &'a Policy,
    pub load: CallLoader<'a>,
    pub record: CallRecorder<'a>,
    pub cancel_requested: &'a (dyn Fn() -> bool + Sync),
    pub activity: Option<&'a (dyn Fn(Value) + Sync)>,
}

impl SessionReview<'_> {
    fn emit(&self, event: Map<String, Value>) {
        if let Some(activity) = self.activity {
            activity(Value::Object(event));
        }
    }

    /// The session's row in the plan, after checking the request against the plan.
    fn authenticate(&self) -> Result<Value, String> {
        let plan = self.plan;
        if !plan_id_matches(plan) {
            return Err("judging plan_id does not match its content".into());
        }
        if plan["context_policy"] != policy_dump(self.policy) {
            return Err("context policy does not match the pinned judging plan".into());
        }
        let pinned = plan["rubrics"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        if pinned.len() != self.rubrics.len()
            || pinned
                .iter()
                .zip(self.rubrics)
                .any(|(a, b)| !same_descriptor(a, b))
        {
            return Err("rubrics do not match the pinned judging plan".into());
        }
        if plan["reviewers"].as_array().map(Vec::as_slice) != Some(self.judges) {
            return Err("ordered judges do not match the pinned judging plan".into());
        }
        let id = &self.session.conversation_id;
        let Some(row) = plan["sessions"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|s| s["conversation_id"] == json!(id))
        else {
            return Err("session is not uniquely pinned in the judging plan".into());
        };
        let expected = build_judging_plan(
            &[self.session],
            plan["cohort_id"].as_str().unwrap_or_default(),
            self.rubrics,
            self.judges,
            self.policy,
        )?;
        if row != &expected["sessions"][0] {
            return Err(
                "session evidence or reviewer plans do not match the pinned judging plan".into(),
            );
        }
        Ok(row.clone())
    }

    /// One merged Score per requested rubric (`judge_session`).
    pub fn run(&self) -> Result<Vec<Score>, JudgeError> {
        if self.rubrics.is_empty() {
            return Ok(Vec::new());
        }
        let row = self.authenticate().map_err(JudgeError::Invalid)?;
        let reviewer_rows = row["reviewers"].as_array().cloned().unwrap_or_default();
        let skipped: HashSet<String> = self
            .judges
            .iter()
            .zip(&reviewer_rows)
            .filter(|(_, r)| r["status"] == "skipped")
            .map(|(j, _)| j["id"].as_str().unwrap_or_default().to_string())
            .collect();
        let gates: HashMap<&str, Gate> = PROVIDER_CONCURRENCY
            .iter()
            .map(|(provider, limit)| (*provider, Gate::new(*limit)))
            .collect();
        let stage_abort = AtomicBool::new(false);
        let abort_lock = Mutex::new(());
        let abort_stage = || {
            let _guard = abort_lock.lock().unwrap();
            if stage_abort.swap(true, Ordering::SeqCst) {
                return;
            }
            for client in self.clients.values() {
                client.abort();
            }
        };
        let is_cancelled = || (self.cancel_requested)() || stage_abort.load(Ordering::SeqCst);
        let emit = |event: Map<String, Value>| self.emit(event);
        let plan_id = self.plan["plan_id"].as_str().unwrap_or_default();
        let mut reviewers: HashMap<String, Reviewer> = HashMap::new();
        for (judge, reviewer_row) in self.judges.iter().zip(&reviewer_rows) {
            let model = judge_model(judge);
            if skipped.contains(&model.id) {
                continue;
            }
            let Some(client) = self.clients.get(&model.id) else {
                return Err(JudgeError::Invalid(format!(
                    "missing chat client for judge {}",
                    model.id
                )));
            };
            let gate = gates.get(model.provider.as_str());
            let id = model.id.clone();
            let reviewer = Reviewer::new(
                self.session,
                model,
                plan_id,
                &reviewer_row["window_plan"],
                self.policy,
                *client,
                self.load,
                self.record,
                &is_cancelled,
                &emit,
                gate,
            )
            .map_err(JudgeError::Invalid)?;
            reviewers.insert(id, reviewer);
        }
        let conversation_id = &self.session.conversation_id;
        let evaluate = |descriptor: &Value| -> Result<Option<PanelOutcome>, Cancelled> {
            let id = descriptor["id"].as_str().unwrap_or_default();
            let label = descriptor["label"].as_str().unwrap_or_default();
            let mut started = Map::new();
            started.insert("phase".into(), json!("rubric_started"));
            started.insert("message".into(), json!(format!("Reviewing {label}")));
            started.insert("conversation_id".into(), json!(conversation_id));
            started.insert("rubric".into(), json!(id));
            self.emit(started);
            let invoke = |judge: &Value| -> Result<Observation, Cancelled> {
                let judge_id = judge["id"].as_str().unwrap_or_default();
                match reviewers.get(judge_id) {
                    Some(reviewer) if !skipped.contains(judge_id) => reviewer.review(descriptor),
                    _ => Ok(Observation::capacity_skip()),
                }
            };
            let outcome = match execute_panel(self.judges, &invoke, &abort_stage) {
                Ok(outcome) => outcome,
                Err(Cancelled) => {
                    if stage_abort.load(Ordering::SeqCst) && !(self.cancel_requested)() {
                        return Ok(None);
                    }
                    return Err(Cancelled);
                }
            };
            let mut completed = Map::new();
            completed.insert("phase".into(), json!("rubric_completed"));
            completed.insert(
                "message".into(),
                json!(format!(
                    "Completed {label}: {}",
                    outcome.status.replace('_', " ")
                )),
            );
            completed.insert("conversation_id".into(), json!(conversation_id));
            completed.insert("rubric".into(), json!(id));
            completed.insert("status".into(), json!(outcome.status));
            self.emit(completed);
            Ok(Some(outcome))
        };
        let evaluated: Vec<Result<Option<PanelOutcome>, Cancelled>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .rubrics
                .iter()
                .map(|descriptor| scope.spawn(|| evaluate(descriptor)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a rubric review panicked"))
                .collect()
        });
        let mut outcomes = Vec::new();
        for found in evaluated {
            outcomes.push(found.map_err(|_| JudgeError::Cancelled)?);
        }
        self.scores(&row, outcomes)
    }

    fn scores(
        &self,
        row: &Value,
        outcomes: Vec<Option<PanelOutcome>>,
    ) -> Result<Vec<Score>, JudgeError> {
        let session = self.session;
        let mut scores = Vec::new();
        let mut failures = Vec::new();
        let mut not_evaluable = Vec::new();
        let mut models: Vec<String> = session
            .turns
            .iter()
            .filter_map(|t| t.model.clone().filter(|m| !m.is_empty()))
            .collect();
        models.sort();
        models.dedup();
        let mut families: Vec<&str> = session
            .turns
            .iter()
            .map(|t| model_family(t.model.as_deref().unwrap_or_default()))
            .collect();
        families.sort();
        families.dedup();
        let judge_ids: Vec<&Value> = self.judges.iter().map(|j| &j["id"]).collect();
        let coverage: Vec<Value> = row["turns"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| t["trace_id"].clone())
            .collect();
        for (descriptor, outcome) in self.rubrics.iter().zip(outcomes) {
            let Some(outcome) = outcome else { continue };
            let id = descriptor["id"].as_str().unwrap_or_default();
            if descriptor["evaluation_unit"] != "session" {
                return Err(JudgeError::Invalid(
                    "judge_session requires current session rubrics".into(),
                ));
            }
            let Some(rubric) = current_rubric(id) else {
                return Err(JudgeError::Invalid(
                    "judge_session requires current session rubrics".into(),
                ));
            };
            if !same_descriptor(descriptor, &rubric.descriptor) {
                return Err(JudgeError::Invalid(format!(
                    "Pinned rubric {id} does not match current prompt content"
                )));
            }
            let attempts: Vec<Value> = outcome.attempts.iter().map(Attempt::record).collect();
            let Some(rating) = outcome.rating else {
                if outcome.status == "not_evaluable" {
                    not_evaluable.push(NotEvaluable {
                        rubric: id.into(),
                        attempts,
                    });
                } else {
                    failures.push(Failure {
                        rubric: id.into(),
                        message: failure_message(id, &outcome.attempts, outcome.successful_count),
                        error_type: "ReviewFailed".into(),
                        attempts,
                    });
                }
                continue;
            };
            let threshold = descriptor["pass_threshold"].as_f64().unwrap_or(0.0);
            let tags = if rating < threshold {
                rubric.tags_on_low.clone()
            } else {
                rubric.tags_on_high.clone()
            };
            let evidence: Vec<&String> = outcome
                .attempts
                .iter()
                .flat_map(|a| &a.observation.evidence_ids)
                .collect();
            let feedback: Vec<&Value> = outcome
                .attempts
                .iter()
                .filter_map(|a| a.observation.behavioral_feedback.as_ref())
                .collect();
            let metadata = json!({
                "rubric_id": id,
                "rubric_version": descriptor["version"],
                "rubric_threshold": descriptor["pass_threshold"],
                "evaluation_unit": "session",
                "panel_contract_version": PANEL_CONTRACT_VERSION,
                "requested_judge_models": judge_ids,
                "panel_size": self.judges.len(),
                "aggregate": "mean",
                "review_status": outcome.status,
                "minimum": outcome.minimum,
                "maximum": outcome.maximum,
                "spread": outcome.spread,
                "attempt_count": outcome.attempts.len(),
                "successful_reviewer_count": outcome.successful_count,
                "attempts": attempts,
                "behavioral_feedback": feedback,
                "evidence_trace_ids": evidence,
                "raw_coverage_trace_ids": coverage,
                "plan_id": self.plan["plan_id"],
                "reviewer_context": self.plan["reviewers"],
                "evaluated_models": models,
                "evaluated_families": families,
                "scored_at": DateTime::now().isoformat(),
            });
            scores.push(Score {
                scorer: id.into(),
                value: ScoreValue::Number(rating),
                tags,
                metadata: metadata.as_object().cloned().unwrap_or_default(),
                granularity: "session",
                confidence: None,
                reason: reason(&outcome.attempts),
                version: "v1",
            });
        }
        if !failures.is_empty() || !not_evaluable.is_empty() {
            return Err(JudgeError::Execution {
                scores,
                failures,
                not_evaluable,
            });
        }
        Ok(scores)
    }
}
