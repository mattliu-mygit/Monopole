//! Sanitized run activity events (`runs/events.py`): each stage's allowed detail fields,
//! normalized, with secrets redacted from every text.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value, json};

/// One event ready to append (`RunEventDraft`): `at` is `datetime.isoformat()` in UTC.
#[derive(Debug, Clone)]
pub struct Event {
    pub stage: &'static str,
    pub at: String,
    pub phase: String,
    pub message: String,
    pub details: Map<String, Value>,
}

static PHASE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z][a-z0-9_]{0,63}$").unwrap());
static SHA256: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9a-f]{64}$").unwrap());
static SECRET_ASSIGNMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(\b(?:[a-z0-9_.-]*(?:api[_-]?key|token|secret|password|authorization|credential)[a-z0-9_.-]*)\b\s*[:=]\s*)(?:\\?["']?)([^\s,}\]\\"']+)"#,
    )
    .unwrap()
});
static BEARER_SECRET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bbearer\s+[^\s,;}]+").unwrap());
static URL_CREDENTIALS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(https?://)[^/@\s]+:[^/@\s]+@").unwrap());

const SCORING: [&str; 11] = [
    "trace_id",
    "conversation_id",
    "model",
    "total",
    "scored",
    "written",
    "errors",
    "tokens",
    "tool_count",
    "steering",
    "denials",
];
const JUDGING: [&str; 27] = [
    "model",
    "conversation_id",
    "rubric",
    "artifact_id",
    "item_index",
    "item_total",
    "request_attempt",
    "max_attempts",
    "elapsed_seconds",
    "error_category",
    "retry_reason",
    "provider_status",
    "provider_error_code",
    "provider_error_message",
    "finish_reason",
    "completion_tokens",
    "reasoning_tokens",
    "output_sha256",
    "exit_code",
    "stdout_chars",
    "stderr_chars",
    "prompt_characters",
    "output_mode",
    "estimated_input_tokens",
    "max_output_tokens",
    "model_context_tokens",
    "status",
];
const REFLECTION: [&str; 12] = [
    "candidate",
    "model",
    "acting_role",
    "attempt_id",
    "evaluation_id",
    "score",
    "status",
    "error_type",
    "error",
    "changed_paths",
    "response_digest",
    "response_excerpt",
];
const TEXT: [&str; 18] = [
    "trace_id",
    "conversation_id",
    "model",
    "rubric",
    "artifact_id",
    "error_category",
    "retry_reason",
    "provider_error_code",
    "provider_error_message",
    "finish_reason",
    "output_mode",
    "status",
    "acting_role",
    "attempt_id",
    "evaluation_id",
    "error_type",
    "error",
    "response_excerpt",
];
const POSITIVE: [&str; 9] = [
    "item_index",
    "item_total",
    "request_attempt",
    "max_attempts",
    "prompt_characters",
    "estimated_input_tokens",
    "max_output_tokens",
    "model_context_tokens",
    "candidate",
];
const NONNEGATIVE: [&str; 12] = [
    "total",
    "scored",
    "written",
    "errors",
    "tokens",
    "tool_count",
    "steering",
    "denials",
    "completion_tokens",
    "reasoning_tokens",
    "stdout_chars",
    "stderr_chars",
];

/// Python's `str.isspace`, which `str.split()` splits on.
fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// `_text`: whitespace collapsed, secrets redacted, cut to `limit` characters.
fn text(value: &Value, limit: usize) -> Result<String, String> {
    let Some(value) = value.as_str() else {
        return Err("event text must be a string".into());
    };
    let joined = value
        .split(python_space)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let redacted = SECRET_ASSIGNMENT.replace_all(&joined, "${1}[REDACTED]");
    let redacted = BEARER_SECRET.replace_all(&redacted, "Bearer [REDACTED]");
    let redacted = URL_CREDENTIALS.replace_all(&redacted, "${1}[REDACTED]@");
    if redacted.is_empty() {
        return Err("event text must be nonblank".into());
    }
    Ok(redacted.chars().take(limit).collect())
}

fn integer(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) if !n.is_f64() => n.as_i64(),
        _ => None,
    }
}

fn details(stage: &str, value: Map<String, Value>) -> Result<Map<String, Value>, String> {
    let allowed: &[&str] = match stage {
        "scoring" => &SCORING,
        "judging" => &JUDGING,
        _ => &REFLECTION,
    };
    if value.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("unexpected {stage} event fields"));
    }
    let mut out = Map::new();
    for (key, item) in value {
        if item.is_null() {
            continue;
        }
        let k = key.as_str();
        let normalized = if TEXT.contains(&k) {
            json!(text(
                &item,
                if k == "response_excerpt" { 1000 } else { 500 }
            )?)
        } else if POSITIVE.contains(&k) {
            match integer(&item) {
                Some(n) if n > 0 => json!(n),
                _ => return Err(format!("{k} must be a positive integer")),
            }
        } else if NONNEGATIVE.contains(&k) {
            match integer(&item) {
                Some(n) if n >= 0 => json!(n),
                _ => return Err(format!("{k} must be a nonnegative integer")),
            }
        } else if k == "elapsed_seconds" || k == "score" {
            let Some(number) = item.as_f64() else {
                return Err(format!("{k} must be finite"));
            };
            let maximum = if k == "score" { 1.0 } else { f64::INFINITY };
            if !number.is_finite() || !(0.0..=maximum).contains(&number) {
                return Err(format!("{k} must be finite and nonnegative"));
            }
            json!(number)
        } else if k == "provider_status" {
            match integer(&item) {
                Some(n) if (100..=599).contains(&n) => json!(n),
                _ => return Err("provider_status must be an HTTP status".into()),
            }
        } else if k == "exit_code" {
            match integer(&item) {
                Some(n) => json!(n),
                None => return Err("exit_code must be an integer".into()),
            }
        } else if k == "output_sha256" || k == "response_digest" {
            let prefix = if k == "response_digest" {
                "sha256:"
            } else {
                ""
            };
            let digest = item
                .as_str()
                .map(|s| s.strip_prefix(prefix).unwrap_or(s))
                .unwrap_or_default();
            if !SHA256.is_match(digest) {
                return Err(format!("{k} must be a SHA-256 digest"));
            }
            item
        } else if k == "changed_paths" {
            let Some(items) = item.as_array() else {
                return Err("changed_paths must be a sequence".into());
            };
            let paths = items
                .iter()
                .map(|path| text(path, 500))
                .collect::<Result<Vec<_>, _>>()?;
            let mut unique = paths.clone();
            unique.sort();
            unique.dedup();
            if paths.len() > 50 || unique.len() != paths.len() {
                return Err("changed_paths must be bounded and unique".into());
            }
            json!(paths)
        } else {
            return Err(format!("unsupported {stage} event field: {k}"));
        };
        out.insert(key, normalized);
    }
    Ok(out)
}

/// `sanitize_event`, stamped now.
pub fn sanitize(
    stage: &'static str,
    phase: &str,
    message: &str,
    detail: Map<String, Value>,
) -> Result<Event, String> {
    if !PHASE.is_match(phase) {
        return Err("event phase is invalid".into());
    }
    Ok(Event {
        stage,
        at: super::store::now(),
        phase: phase.to_string(),
        message: text(&json!(message), 500)?,
        details: details(stage, detail)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_are_collapsed_and_secrets_redacted() {
        let found = text(
            &json!(
                "call  failed:\napi_key=sk-123, Bearer abc.def https://u:p@host/x token: \"zz\""
            ),
            500,
        )
        .unwrap();
        assert_eq!(
            found,
            "call failed: api_key=[REDACTED], Bearer [REDACTED] https://[REDACTED]@host/x token: [REDACTED]\""
        );
    }

    #[test]
    fn fields_outside_the_stage_or_out_of_range_are_refused() {
        let map = |value: Value| value.as_object().unwrap().clone();
        assert_eq!(
            sanitize("scoring", "x", "m", map(json!({"rubric": "r"}))).unwrap_err(),
            "unexpected scoring event fields"
        );
        assert_eq!(
            sanitize("judging", "x", "m", map(json!({"item_index": 0}))).unwrap_err(),
            "item_index must be a positive integer"
        );
        assert_eq!(
            sanitize("judging", "Bad", "m", Map::new()).unwrap_err(),
            "event phase is invalid"
        );
        let event = sanitize(
            "judging",
            "x",
            "m",
            map(json!({"elapsed_seconds": 2, "model": null})),
        )
        .unwrap();
        assert_eq!(
            Value::Object(event.details),
            json!({"elapsed_seconds": 2.0})
        );
    }
}
