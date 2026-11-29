//! The chat-completions judge client for CoreWeave Serverless Inference (W&B) and OpenAI
//! (`judges/inference.InferenceClient`): strict named JSON schemas (without `uniqueItems`, which
//! W&B and OpenAI reject), the retry rules (three attempts; HTTP 429 backs off exponentially,
//! honoring Retry-After, but never retries an out-of-credits 429 such as `insufficient_quota`;
//! 500/502/503/504 and transport errors wait one second; every other status, 402 "credits disabled"
//! included, fails at once), W&B's concise JSON recovery mode on retries, a schema fallback only
//! for an explicit schema-capability rejection, typed context rejections, and one or two more
//! attempts when the output budget ran out without valid JSON. Activity events match Python's.
//!
//! W&B requests carry bearer W&B auth and `OpenAI-Project: {entity}/{project}`. Cancellation is
//! checked before each attempt and around each wait; ureq can't abort a request in flight, so
//! cancel lands at the next attempt or the request's timeout.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::inference::{
    JsonSchemaSpec, JudgeResponse, Message, NON_FALLBACK_FAILURE_TERMS, SCHEMA_TOKEN,
    SCHEMA_VALIDATION_FAILURE_TERMS, explicit_schema_rejection_reason, inference_base,
    json_output_contract_messages, openai_base, parse_exact_json_object, raw_output_digest,
    safe_provider_text, strict_compatible_schema,
};
use crate::scorers::py;

pub const SCHEMA_FALLBACK_UNSUPPORTED: &str = "schema_output_unsupported";
pub const SCHEMA_FALLBACK_RETRY: &str = "retry_recovery";
pub const QUOTA_EXHAUSTED_MESSAGE: &str =
    "Provider credits or quota are exhausted; add credits or raise the limit, then run again.";
const QUOTA_EXHAUSTED_CODES: [&str; 4] = [
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_hard_limit_reached",
    "billing_not_active",
];
const MAX_ATTEMPTS: u32 = 3;
const BASE_DELAY: f64 = 1.0;

/// Models that turn reasoning down with `reasoning_effort` instead of `enable_thinking=false`.
fn wandb_reasoning_effort(model: &str) -> Option<&'static str> {
    match model {
        "reflection/Beam-1.0-501B-A23B" => Some("minimal"),
        "zai-org/GLM-5.3"
        | "zai-org/GLM-5.3-Flash"
        | "openai/gpt-oss-20b"
        | "openai/gpt-oss-120b" => Some("low"),
        _ => None,
    }
}

/// Why a call failed, under the Python exception's name, with what it carried.
#[derive(Debug, Clone, PartialEq)]
pub enum ErrorKind {
    Cancelled,
    ContextExceeded,
    OutputExceeded,
    /// The provider answered this HTTP error status.
    Status(u16),
    /// No answer: "ReadTimeout", "ConnectError", or "RemoteProtocolError".
    Transport(&'static str),
    /// The answer wasn't JSON.
    Decode,
    /// The JSON wasn't a completion: "KeyError", "IndexError", or "TypeError".
    Malformed(&'static str),
    /// Any other failure, under its Python exception's name (a local CLI's `RuntimeError`).
    Other(&'static str),
}

#[derive(Debug, Clone, PartialEq)]
pub struct InferenceError {
    pub kind: ErrorKind,
    pub transport_request_count: u32,
    pub provider_error_code: Option<String>,
    pub provider_error_message: Option<String>,
    /// The earlier answer an output-limit retry kept, or the exhausted answer itself.
    pub response: Option<Box<JudgeResponse>>,
    /// The Python exception's text (`str(exc)`) when the type name alone doesn't carry it, such
    /// as a local CLI's exit message.
    pub message: Option<String>,
}

impl InferenceError {
    pub fn new(kind: ErrorKind, count: u32) -> InferenceError {
        InferenceError {
            kind,
            transport_request_count: count,
            provider_error_code: None,
            provider_error_message: None,
            response: None,
            message: None,
        }
    }

    /// The Python exception's class name.
    pub fn type_name(&self) -> &'static str {
        match &self.kind {
            ErrorKind::Cancelled => "InferenceCancelled",
            ErrorKind::ContextExceeded => "InferenceContextExceeded",
            ErrorKind::OutputExceeded => "InferenceOutputExceeded",
            ErrorKind::Status(_) => "HTTPStatusError",
            ErrorKind::Transport(name) | ErrorKind::Malformed(name) | ErrorKind::Other(name) => {
                name
            }
            ErrorKind::Decode => "JSONDecodeError",
        }
    }
}

impl std::fmt::Display for InferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            ErrorKind::Status(status) => write!(f, "HTTP {status}"),
            _ => f.write_str(self.type_name()),
        }
    }
}

type Outcome<T> = Result<T, InferenceError>;

/// One provider answer: status, the Retry-After header, and the body text.
struct Answer {
    status: u16,
    retry_after: Option<String>,
    text: String,
}

impl Answer {
    /// The body's `error` object, or the body itself when it has none; empty otherwise.
    fn detail(&self) -> Map<String, Value> {
        match serde_json::from_str::<Value>(&self.text) {
            Ok(Value::Object(map)) => match map.get("error") {
                Some(Value::Object(detail)) => detail.clone(),
                Some(_) => Map::new(),
                None => map,
            },
            _ => Map::new(),
        }
    }

    fn quota_exhausted(&self) -> bool {
        self.status == 429 && {
            let detail = self.detail();
            ["code", "type"].iter().any(|key| {
                detail
                    .get(*key)
                    .and_then(Value::as_str)
                    .is_some_and(|v| QUOTA_EXHAUSTED_CODES.contains(&v))
            })
        }
    }

    /// Only an explicit client-side schema-capability rejection falls back to JSON mode.
    fn schema_rejection_reason(&self) -> Option<&'static str> {
        if ![400, 404, 405, 415, 422].contains(&self.status) {
            return None;
        }
        let detail = self.detail();
        let field = |key: &str| detail.get(key).and_then(Value::as_str).map(str::to_string);
        let message = field("message").unwrap_or_else(|| self.text.clone());
        let param = field("param").unwrap_or_default();
        let code = field("code").unwrap_or_default();
        let kind = field("type").unwrap_or_default();
        let category = format!("{message} {code} {kind}").to_lowercase();
        if NON_FALLBACK_FAILURE_TERMS
            .iter()
            .any(|t| category.contains(t))
            || SCHEMA_VALIDATION_FAILURE_TERMS
                .iter()
                .any(|t| category.contains(t))
        {
            return None;
        }
        static TOKEN: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(&format!("(?i){SCHEMA_TOKEN}")).unwrap());
        let code = code.to_lowercase();
        if TOKEN.is_match(&param)
            && [
                "unsupported_value",
                "unsupported_parameter",
                "unknown_parameter",
                "unsupported_response_format",
            ]
            .contains(&code.as_str())
        {
            return Some(SCHEMA_FALLBACK_UNSUPPORTED);
        }
        explicit_schema_rejection_reason(&message).map(|_| SCHEMA_FALLBACK_UNSUPPORTED)
    }

    fn context_rejection(&self) -> bool {
        if ![400, 413, 422].contains(&self.status) {
            return false;
        }
        let detail = self.detail();
        let text = if detail.is_empty() {
            self.text.clone()
        } else {
            ["message", "code", "type"]
                .iter()
                .map(|key| match detail.get(*key) {
                    None => String::new(),
                    Some(Value::Null) => "None".into(),
                    Some(value) => py::str_of(value),
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let lowered = py::split(&text.to_lowercase()).join(" ");
        static NEGATIVE: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"max_tokens must be at least 1, got -[0-9]+").unwrap()
        });
        NEGATIVE.is_match(&lowered)
            || [
                "context_length_exceeded",
                "maximum context length",
                "context window",
                "too many tokens",
                "input is too long",
                "prompt is too long",
            ]
            .iter()
            .any(|marker| lowered.contains(marker))
    }
}

/// The request fields that turn a W&B model's reasoning off, or as far down as it goes.
fn wandb_reasoning_off(model: &str) -> Map<String, Value> {
    let mut fields = Map::new();
    match wandb_reasoning_effort(model) {
        Some(effort) => fields.insert("reasoning_effort".into(), json!(effort)),
        None => fields.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": false}),
        ),
    };
    fields
}

fn messages_value(messages: &[Message]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|m| json!({"role": m.role, "content": m.content}))
            .collect(),
    )
}

/// The messages with the schema format's schema attached, for a JSON-object request.
fn recovery_messages(messages: &[Message], format: &Value) -> Vec<Message> {
    match &format["json_schema"]["schema"] {
        schema @ Value::Object(_) => json_output_contract_messages(
            messages,
            &JsonSchemaSpec {
                name: String::new(),
                schema: schema.clone(),
                examples: Vec::new(),
            },
        ),
        _ => messages.to_vec(),
    }
}

fn token_counts(value: &Value) -> Map<String, Value> {
    let Some(map) = value.as_object() else {
        return Map::new();
    };
    map.iter()
        .filter(|(key, count)| {
            !py::strip(key).is_empty()
                && (count.as_u64().is_some() || count.as_i64().is_some_and(|c| c >= 0))
        })
        .map(|(key, count)| (key.clone(), count.clone()))
        .collect()
}

fn combined_usage(a: &Map<String, Value>, b: &Map<String, Value>) -> Map<String, Value> {
    let mut combined: Map<String, Value> = Map::new();
    for value in [a, b] {
        for (key, count) in token_counts(&Value::Object(value.clone())) {
            let total = combined.get(&key).and_then(Value::as_u64).unwrap_or(0)
                + count.as_u64().unwrap_or(0);
            combined.insert(key, json!(total));
        }
    }
    combined
}

fn completion_limit_reached(response: &JudgeResponse, max_tokens: i64) -> bool {
    response
        .usage
        .get("completion_tokens")
        .and_then(Value::as_i64)
        .is_some_and(|tokens| tokens >= max_tokens)
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round_ties_even() / 1000.0
}

pub type Activity<'a> = &'a (dyn Fn(Value) + Sync);

/// A judge client over one HTTP backend (`InferenceClient`).
pub struct HttpJudge {
    pub backend: &'static str,
    base: String,
    headers: Vec<(&'static str, String)>,
    agent: ureq::Agent,
    sleep: Box<dyn Fn(f64) + Send + Sync>,
    cancel: Arc<AtomicBool>,
    schema_recovery: Mutex<HashSet<(String, String)>>,
}

impl HttpJudge {
    /// A client for "wandb" (CoreWeave Serverless Inference, billed to `entity/project`) or
    /// "openai"; refuses when the backend's key is missing.
    pub fn new(backend: &str, entity: &str, project: &str) -> Result<HttpJudge, String> {
        let (backend, base, headers): (&'static str, String, Vec<(&'static str, String)>) =
            match backend {
                "wandb" => {
                    let key = monopole_ces::client::api_key().ok_or(
                        "No W&B API key found. Set WANDB_API_KEY or add api.wandb.ai to ~/.netrc",
                    )?;
                    (
                        "wandb",
                        inference_base(),
                        vec![
                            ("Authorization", format!("Bearer {key}")),
                            ("OpenAI-Project", format!("{entity}/{project}")),
                        ],
                    )
                }
                "openai" => {
                    let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
                    if key.is_empty() {
                        return Err(
                            "OPENAI_API_KEY not set. Export it or use --judge-backend=wandb".into(),
                        );
                    }
                    (
                        "openai",
                        openai_base(),
                        vec![("Authorization", format!("Bearer {key}"))],
                    )
                }
                other => return Err(format!("unsupported judge backend: {other}")),
            };
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_send_body(Some(Duration::from_secs(60)))
            .timeout_recv_response(Some(Duration::from_secs(300)))
            .timeout_recv_body(Some(Duration::from_secs(300)))
            .build()
            .into();
        Ok(HttpJudge {
            backend,
            base,
            headers,
            agent,
            sleep: Box::new(|seconds| std::thread::sleep(Duration::from_secs_f64(seconds))),
            cancel: Arc::new(AtomicBool::new(false)),
            schema_recovery: Mutex::new(HashSet::new()),
        })
    }

    /// Replaces the wait between attempts, so tests don't sleep.
    pub fn with_sleep(mut self, sleep: impl Fn(f64) + Send + Sync + 'static) -> Self {
        self.sleep = Box::new(sleep);
        self
    }

    /// The flag that cancels the next attempt or wait.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    fn check_cancelled(&self, count: u32) -> Outcome<()> {
        if self.cancel.load(Ordering::SeqCst) {
            return Err(InferenceError::new(ErrorKind::Cancelled, count));
        }
        Ok(())
    }

    fn wait(&self, seconds: f64, count: u32) -> Outcome<()> {
        self.check_cancelled(count)?;
        (self.sleep)(seconds);
        self.check_cancelled(count)
    }

    fn send(&self, body: &Value) -> Result<Answer, &'static str> {
        let mut request = self.agent.post(format!("{}/chat/completions", self.base));
        for (name, value) in &self.headers {
            request = request.header(*name, value);
        }
        let sent = request
            .header("Content-Type", "application/json")
            .send(body.to_string());
        let mut response = sent.map_err(|error| match error {
            ureq::Error::Timeout(_) => "ReadTimeout",
            ureq::Error::ConnectionFailed | ureq::Error::HostNotFound => "ConnectError",
            ureq::Error::Io(ref io) if io.kind() == std::io::ErrorKind::ConnectionRefused => {
                "ConnectError"
            }
            _ => "RemoteProtocolError",
        })?;
        let status = response.status().as_u16();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let text = response
            .body_mut()
            .with_config()
            .limit(256 * 1024 * 1024)
            .read_to_string()
            .map_err(|error| match error {
                ureq::Error::Timeout(_) => "ReadTimeout",
                _ => "RemoteProtocolError",
            })?;
        Ok(Answer {
            status,
            retry_after,
            text,
        })
    }

    /// One POST with `_post_with_retry`'s rules; the completion JSON and the attempts it took.
    fn post_with_retry(&self, body: &Value, activity: Activity) -> Outcome<(Value, u32)> {
        let started = Instant::now();
        let model = match &body["model"] {
            Value::String(text) if !text.is_empty() => text.clone(),
            _ => "inference model".into(),
        };
        let wandb = self.backend == "wandb";
        let schema_retry = wandb && body["response_format"]["type"] == "json_schema";
        let retry_note = if wandb {
            " in concise JSON recovery mode"
        } else {
            ""
        };
        let with_retry_fields = |mut event: Value| {
            if schema_retry {
                event["output_mode"] = json!("json_object_fallback");
            }
            event
        };
        let mut count = 0u32;
        loop {
            self.check_cancelled(count)?;
            count += 1;
            let retry_mode = wandb && count > 1;
            let request_body = if retry_mode {
                self.wandb_retry_body(body)
            } else {
                body.clone()
            };
            let output_mode = (retry_mode && schema_retry).then_some("json_object_fallback");
            let note = if retry_mode { retry_note } else { "" };
            let attempt_started = Instant::now();
            let mut event = json!({
                "phase": "transport_attempt_started",
                "message": format!("{model} provider request attempt {count} started{note}"),
                "model": model,
                "request_attempt": count,
                "max_attempts": MAX_ATTEMPTS,
                "elapsed_seconds": round3(attempt_started.duration_since(started).as_secs_f64()),
            });
            if let Some(mode) = output_mode {
                event["output_mode"] = json!(mode);
            }
            activity(event);
            let answer = match self.send(&request_body) {
                Ok(answer) => answer,
                Err(name) => {
                    self.check_cancelled(count)?;
                    let took = attempt_started.elapsed().as_secs_f64();
                    activity(json!({
                        "phase": "transport_attempt_completed",
                        "message": format!("{model} provider request attempt {count} failed after {took:.1}s"),
                        "model": model,
                        "request_attempt": count,
                        "max_attempts": MAX_ATTEMPTS,
                        "elapsed_seconds": round3(took),
                        "error_category": name,
                        "status": "failed",
                    }));
                    let elapsed = started.elapsed().as_secs_f64();
                    if count < MAX_ATTEMPTS {
                        activity(with_retry_fields(json!({
                            "phase": "transport_retry",
                            "message": format!("{model} {name} after {elapsed:.1}s; retrying attempt {} of {MAX_ATTEMPTS}{retry_note}", count + 1),
                            "model": model,
                            "request_attempt": count + 1,
                            "max_attempts": MAX_ATTEMPTS,
                            "elapsed_seconds": round3(elapsed),
                            "error_category": name,
                            "retry_reason": "transport_error",
                        })));
                        self.wait(BASE_DELAY, count)?;
                        continue;
                    }
                    activity(json!({
                        "phase": "transport_failed",
                        "message": format!("{model} failed after {count} provider attempts: {name}"),
                        "model": model,
                        "request_attempt": count,
                        "max_attempts": MAX_ATTEMPTS,
                        "elapsed_seconds": round3(elapsed),
                        "error_category": name,
                        "retry_reason": "transport_error",
                    }));
                    return Err(InferenceError::new(ErrorKind::Transport(name), count));
                }
            };
            let took = attempt_started.elapsed().as_secs_f64();
            let status = answer.status;
            let mut event = json!({
                "phase": "transport_attempt_completed",
                "message": format!("{model} provider request attempt {count} completed in {took:.1}s"),
                "model": model,
                "request_attempt": count,
                "max_attempts": MAX_ATTEMPTS,
                "elapsed_seconds": round3(took),
                "provider_status": status,
                "status": if status < 400 { "succeeded" } else { "failed" },
            });
            if let Some(mode) = output_mode {
                event["output_mode"] = json!(mode);
            }
            activity(event);
            let quota = answer.quota_exhausted();
            if status == 429 && count < MAX_ATTEMPTS && !quota {
                let mut delay = BASE_DELAY * f64::from(1u32 << (count - 1));
                if let Some(after) = answer
                    .retry_after
                    .as_deref()
                    .and_then(|v| py::strip(v).parse::<f64>().ok())
                {
                    delay = delay.max(after);
                }
                let elapsed = started.elapsed().as_secs_f64();
                activity(with_retry_fields(json!({
                    "phase": "transport_retry",
                    "message": format!("{model} received HTTP 429 after {elapsed:.1}s; retrying attempt {} of {MAX_ATTEMPTS}{retry_note}", count + 1),
                    "model": model,
                    "request_attempt": count + 1,
                    "max_attempts": MAX_ATTEMPTS,
                    "elapsed_seconds": round3(elapsed),
                    "error_category": "rate_limit",
                    "retry_reason": "http_429",
                    "provider_status": 429,
                })));
                self.wait(delay, count)?;
                continue;
            }
            if [500, 502, 503, 504].contains(&status) && count < MAX_ATTEMPTS {
                let elapsed = started.elapsed().as_secs_f64();
                activity(with_retry_fields(json!({
                    "phase": "transport_retry",
                    "message": format!("{model} received HTTP {status} after {elapsed:.1}s; retrying attempt {} of {MAX_ATTEMPTS}{retry_note}", count + 1),
                    "model": model,
                    "request_attempt": count + 1,
                    "max_attempts": MAX_ATTEMPTS,
                    "elapsed_seconds": round3(elapsed),
                    "error_category": "server_error",
                    "retry_reason": format!("http_{status}"),
                    "provider_status": status,
                })));
                self.wait(BASE_DELAY, count)?;
                continue;
            }
            if status >= 400 {
                let elapsed = started.elapsed().as_secs_f64();
                let quota_note = if quota {
                    ": credits or quota exhausted"
                } else {
                    ""
                };
                activity(json!({
                    "phase": "transport_failed",
                    "message": format!("{model} failed after {count} provider attempts: HTTP {status}{quota_note}"),
                    "model": model,
                    "request_attempt": count,
                    "max_attempts": MAX_ATTEMPTS,
                    "elapsed_seconds": round3(elapsed),
                    "error_category": if quota { "quota_exhausted" } else { "http_error" },
                    "retry_reason": format!("http_{status}"),
                    "provider_status": status,
                }));
                if answer.context_rejection() {
                    return Err(InferenceError::new(ErrorKind::ContextExceeded, count));
                }
                let detail = answer.detail();
                let mut error = InferenceError::new(ErrorKind::Status(status), count);
                let field = |key: &str| safe_provider_text(detail.get(key).unwrap_or(&Value::Null));
                error.provider_error_code = field("code");
                error.provider_error_message = if quota {
                    Some(QUOTA_EXHAUSTED_MESSAGE.into())
                } else {
                    field("message")
                };
                return Err(self.with_answer(error, answer));
            }
            let Some(data) = py::loads(&answer.text) else {
                let elapsed = started.elapsed().as_secs_f64();
                activity(json!({
                    "phase": "transport_failed",
                    "message": format!("{model} returned a non-JSON provider response"),
                    "model": model,
                    "request_attempt": count,
                    "max_attempts": MAX_ATTEMPTS,
                    "elapsed_seconds": round3(elapsed),
                    "error_category": "invalid_provider_response",
                    "retry_reason": "response_json",
                    "provider_status": status,
                }));
                return Err(InferenceError::new(ErrorKind::Decode, count));
            };
            if count > 1 {
                let mut event = json!({
                    "phase": "transport_recovered",
                    "message": format!("{model} recovered on provider attempt {count}{retry_note}"),
                    "model": model,
                    "request_attempt": count,
                    "max_attempts": MAX_ATTEMPTS,
                    "elapsed_seconds": round3(started.elapsed().as_secs_f64()),
                });
                if let Some(mode) = output_mode {
                    event["output_mode"] = json!(mode);
                }
                activity(event);
            }
            return Ok((data, count));
        }
    }

    /// Keeps the error body for a schema-fallback decision.
    fn with_answer(&self, error: InferenceError, answer: Answer) -> InferenceError {
        LAST_ANSWER.with(|last| *last.borrow_mut() = Some(answer));
        error
    }

    fn wandb_retry_body(&self, body: &Value) -> Value {
        let mut recovered = body.clone();
        let model = body["model"].as_str().unwrap_or_default();
        for (key, value) in wandb_reasoning_off(model) {
            recovered[key] = value;
        }
        if body["response_format"]["type"] == "json_schema" {
            recovered["response_format"] = json!({"type": "json_object"});
            let messages: Vec<Message> = body["messages"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|m| {
                    Message::new(
                        m["role"].as_str().unwrap_or_default(),
                        m["content"].as_str().unwrap_or_default(),
                    )
                })
                .collect();
            recovered["messages"] =
                messages_value(&recovery_messages(&messages, &body["response_format"]));
        }
        recovered
    }

    /// One chat completion (`InferenceClient.chat`).
    #[allow(clippy::too_many_arguments)]
    fn chat(
        &self,
        model: &str,
        messages: &[Message],
        temperature: f64,
        max_tokens: i64,
        format: &Value,
        reasoning: &str,
        activity: Activity,
    ) -> Outcome<JudgeResponse> {
        let mut body = json!({
            "model": model,
            "messages": messages_value(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        });
        if !format.is_null() {
            body["response_format"] = format.clone();
        }
        if self.backend == "wandb" && reasoning == "disabled" {
            for (key, value) in wandb_reasoning_off(model) {
                body[key] = value;
            }
        }
        let (data, count) = self.post_with_retry(&body, activity)?;
        let malformed = |name| InferenceError::new(ErrorKind::Malformed(name), count);
        let Value::Object(data) = data else {
            return Err(malformed("TypeError"));
        };
        let choice = match data.get("choices") {
            None => return Err(malformed("KeyError")),
            Some(Value::Array(choices)) => {
                choices.first().ok_or_else(|| malformed("IndexError"))?
            }
            Some(Value::Object(choices)) => {
                choices.get("0").ok_or_else(|| malformed("KeyError"))?
            }
            Some(_) => return Err(malformed("TypeError")),
        };
        let message = match choice {
            Value::Object(map) => map.get("message").ok_or_else(|| malformed("KeyError"))?,
            _ => return Err(malformed("TypeError")),
        };
        let content = match message {
            Value::Object(map) => map.get("content").ok_or_else(|| malformed("KeyError"))?,
            _ => return Err(malformed("TypeError")),
        };
        let content = content.as_str().unwrap_or_default().to_string();
        let finish_reason = choice["finish_reason"]
            .as_str()
            .map(|reason| reason.chars().take(100).collect::<String>());
        let usage = data
            .get("usage")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let used_schema_retry =
            self.backend == "wandb" && count > 1 && format["type"] == "json_schema";
        let resolved = match data.get("model") {
            Some(Value::String(text)) => text.clone(),
            Some(other) => py::str_of(other),
            None => model.to_string(),
        };
        Ok(JudgeResponse {
            model: resolved,
            transport_request_count: count,
            raw_output_digest: raw_output_digest(&content),
            response_diagnostics: vec![json!({
                "finish_reason": finish_reason,
                "usage": token_counts(&Value::Object(usage.clone())),
                "completion_details": token_counts(usage.get("completion_tokens_details").unwrap_or(&Value::Null)),
                "content_characters": content.chars().count(),
            })],
            usage,
            output_mode: if used_schema_retry {
                "json_object_fallback"
            } else {
                "json_object"
            },
            schema_name: None,
            schema_fallback_reason: used_schema_retry.then_some(SCHEMA_FALLBACK_RETRY),
            content,
        })
    }

    /// One JSON answer (`chat_json`): the parsed object (empty when the answer wasn't one) and
    /// the response audit.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_json(
        &self,
        model: &str,
        messages: &[Message],
        temperature: f64,
        max_tokens: i64,
        schema: Option<&JsonSchemaSpec>,
        reasoning: &str,
        activity: Activity,
    ) -> Outcome<(Map<String, Value>, JudgeResponse)> {
        let started = Instant::now();
        let (format, messages) = match schema {
            None => (json!({"type": "json_object"}), messages.to_vec()),
            Some(spec) => (
                json!({"type": "json_schema", "json_schema": {"name": spec.name, "strict": true, "schema": strict_compatible_schema(&spec.schema)}}),
                json_output_contract_messages(messages, spec),
            ),
        };
        let wandb = self.backend == "wandb";
        let recovery_key = schema
            .filter(|_| wandb)
            .map(|spec| (model.to_string(), spec.name.clone()));
        let reuse = recovery_key
            .as_ref()
            .is_some_and(|key| self.schema_recovery.lock().unwrap().contains(key));
        let mut fallback_reason: Option<&'static str> = None;
        let mut schema_request_count = 0;
        let first = if reuse {
            fallback_reason = Some(SCHEMA_FALLBACK_RETRY);
            activity(json!({
                "phase": "schema_recovery_reused",
                "message": format!("{model} is reusing concise JSON recovery mode for {}", schema.unwrap().name),
                "model": model,
                "retry_reason": "prior_schema_recovery",
                "output_mode": "json_object_fallback",
            }));
            self.chat(
                model,
                &recovery_messages(&messages, &format),
                temperature,
                max_tokens,
                &json!({"type": "json_object"}),
                "disabled",
                activity,
            )
        } else {
            self.chat(
                model,
                &messages,
                temperature,
                max_tokens,
                &format,
                reasoning,
                activity,
            )
        };
        let mut resp = match first {
            Ok(resp) => resp,
            Err(error) => {
                let answer = LAST_ANSWER.with(|last| last.borrow_mut().take());
                let reason = match (&error.kind, schema, &answer) {
                    (ErrorKind::Status(_), Some(_), Some(answer)) => {
                        answer.schema_rejection_reason()
                    }
                    _ => None,
                };
                let Some(reason) = reason else {
                    return Err(error);
                };
                fallback_reason = Some(reason);
                schema_request_count = error.transport_request_count;
                self.chat(
                    model,
                    &recovery_messages(&messages, &format),
                    temperature,
                    max_tokens,
                    &json!({"type": "json_object"}),
                    reasoning,
                    activity,
                )
                .map_err(|mut e| {
                    e.transport_request_count += schema_request_count;
                    e
                })?
            }
        };
        if let Some(reason) = fallback_reason {
            resp.output_mode = "json_object_fallback";
            resp.schema_fallback_reason = Some(reason);
            resp.transport_request_count += schema_request_count;
        } else if schema.is_some() && resp.output_mode != "json_object_fallback" {
            resp.output_mode = "json_schema";
        }
        resp.schema_name = schema.map(|s| s.name.clone());
        if let Some(key) = &recovery_key
            && resp.output_mode == "json_object_fallback"
        {
            self.schema_recovery.lock().unwrap().insert(key.clone());
        }
        let mut parsed = parse_exact_json_object(&resp.content);
        if parsed.is_empty() && completion_limit_reached(&resp, max_tokens) {
            let retry_reasoning = if wandb { "disabled" } else { reasoning };
            let retry_note = if retry_reasoning != reasoning {
                " with thinking disabled"
            } else {
                ""
            };
            let mode_note = if wandb {
                " in concise JSON recovery mode"
            } else {
                retry_note
            };
            let retry_format = if wandb || fallback_reason.is_some() {
                json!({"type": "json_object"})
            } else {
                format.clone()
            };
            let max_attempts = if wandb && wandb_reasoning_effort(model).is_some() {
                3
            } else {
                2
            };
            let mut attempt = 2;
            let mut retry_exhausted = false;
            while attempt <= max_attempts {
                let previous = resp.clone();
                let diagnostic = previous
                    .response_diagnostics
                    .last()
                    .cloned()
                    .unwrap_or(Value::Null);
                activity(json!({
                    "phase": "transport_retry",
                    "message": format!("{model} exhausted {max_tokens} output tokens without valid JSON; retrying structured output attempt {attempt} of {max_attempts}{mode_note}"),
                    "model": model,
                    "request_attempt": attempt,
                    "max_attempts": max_attempts,
                    "elapsed_seconds": round3(started.elapsed().as_secs_f64()),
                    "error_category": "output_limit",
                    "retry_reason": "structured_output",
                    "finish_reason": diagnostic["finish_reason"],
                    "completion_tokens": diagnostic["usage"]["completion_tokens"],
                    "reasoning_tokens": diagnostic["completion_details"]["reasoning_tokens"],
                    "output_sha256": previous.raw_output_digest,
                    "output_mode": if wandb { "json_object_fallback" } else { previous.output_mode },
                }));
                let retry_messages = if retry_format["type"] == "json_object" {
                    recovery_messages(&messages, &format)
                } else {
                    messages.clone()
                };
                let mut retry = self
                    .chat(
                        model,
                        &retry_messages,
                        temperature,
                        max_tokens,
                        &retry_format,
                        retry_reasoning,
                        activity,
                    )
                    .map_err(|mut error| {
                        LAST_ANSWER.with(|last| last.borrow_mut().take());
                        error.transport_request_count += previous.transport_request_count;
                        error.response = Some(Box::new(previous.clone()));
                        error
                    })?;
                retry_exhausted = completion_limit_reached(&retry, max_tokens);
                retry.output_mode = if wandb {
                    "json_object_fallback"
                } else {
                    previous.output_mode
                };
                retry.schema_name = previous.schema_name.clone();
                retry.schema_fallback_reason = if wandb {
                    Some(SCHEMA_FALLBACK_RETRY)
                } else {
                    previous.schema_fallback_reason
                };
                retry.transport_request_count += previous.transport_request_count;
                retry.usage = combined_usage(&previous.usage, &retry.usage);
                let mut diagnostics = previous.response_diagnostics.clone();
                diagnostics.extend(retry.response_diagnostics);
                retry.response_diagnostics = diagnostics;
                resp = retry;
                parsed = parse_exact_json_object(&resp.content);
                if !parsed.is_empty()
                    && let Some(key) = &recovery_key
                    && resp.output_mode == "json_object_fallback"
                {
                    self.schema_recovery.lock().unwrap().insert(key.clone());
                }
                if !parsed.is_empty() || !retry_exhausted {
                    break;
                }
                attempt += 1;
            }
            let attempt = attempt.min(max_attempts);
            if parsed.is_empty() && retry_exhausted {
                let diagnostic = resp
                    .response_diagnostics
                    .last()
                    .cloned()
                    .unwrap_or(Value::Null);
                let attempts = if max_attempts == 2 {
                    "both".to_string()
                } else {
                    format!("all {max_attempts}")
                };
                activity(json!({
                    "phase": "transport_failed",
                    "message": format!("{model} exhausted {max_tokens} output tokens on {attempts} structured output attempts"),
                    "model": model,
                    "request_attempt": attempt,
                    "max_attempts": max_attempts,
                    "elapsed_seconds": round3(started.elapsed().as_secs_f64()),
                    "error_category": "output_limit",
                    "retry_reason": "structured_output",
                    "finish_reason": diagnostic["finish_reason"],
                    "completion_tokens": diagnostic["usage"]["completion_tokens"],
                    "reasoning_tokens": diagnostic["completion_details"]["reasoning_tokens"],
                    "output_sha256": resp.raw_output_digest,
                    "output_mode": resp.output_mode,
                }));
                let mut error =
                    InferenceError::new(ErrorKind::OutputExceeded, resp.transport_request_count);
                error.response = Some(Box::new(resp));
                return Err(error);
            }
            if !parsed.is_empty() {
                activity(json!({
                    "phase": "transport_recovered",
                    "message": format!("{model} returned valid JSON on structured output attempt {attempt}"),
                    "model": model,
                    "request_attempt": attempt,
                    "max_attempts": max_attempts,
                    "elapsed_seconds": round3(started.elapsed().as_secs_f64()),
                    "output_sha256": resp.raw_output_digest,
                    "output_mode": resp.output_mode,
                }));
            }
        }
        Ok((parsed, resp))
    }
}

thread_local! {
    /// The HTTP error answer the last failed request on this thread got, for the schema
    /// fallback decision in `chat_json`.
    static LAST_ANSWER: std::cell::RefCell<Option<Answer>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt_oss_turns_reasoning_down_with_reasoning_effort() {
        // GPT-OSS ignores `enable_thinking`; only `reasoning_effort` shortens its reasoning,
        // which otherwise fills a small `max_tokens`, such as the A/B task planner's 512.
        for model in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"] {
            assert_eq!(
                Value::Object(wandb_reasoning_off(model)),
                json!({"reasoning_effort": "low"}),
                "{model}"
            );
        }
    }
}
