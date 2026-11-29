//! The pieces of `judges/inference.py` the local CLI judge shares with the HTTP one: schema
//! specs and the output contract attached to messages, output digests, exact JSON parsing, and
//! provider text a diagnostic may keep.

use std::sync::LazyLock;

use monopole_ces::canonical_json::{Style, dumps};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::scorers::py;

/// A named JSON Schema requested at the model transport boundary (`JsonSchemaSpec`).
#[derive(Debug, Clone, PartialEq)]
pub struct JsonSchemaSpec {
    pub name: String,
    pub schema: Value,
    pub examples: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// CoreWeave Serverless Inference, which takes bearer W&B auth and `OpenAI-Project`.
pub const INFERENCE_BASE: &str = "https://api.inference.wandb.ai/v1";
pub const OPENAI_BASE: &str = "https://api.openai.com/v1";
pub const DEFAULT_ENTITY: &str = "weave-team";
pub const DEFAULT_PROJECT: &str = "agent-sessions";

/// `INFERENCE_BASE`, or a local stand-in that black-box tests name in
/// `MONOPOLE_TEST_INFERENCE_BASE`, so no test reaches the real service.
pub fn inference_base() -> String {
    std::env::var("MONOPOLE_TEST_INFERENCE_BASE").unwrap_or_else(|_| INFERENCE_BASE.into())
}

/// `OPENAI_BASE`, or the stand-in named in `MONOPOLE_TEST_OPENAI_BASE`.
pub fn openai_base() -> String {
    std::env::var("MONOPOLE_TEST_OPENAI_BASE").unwrap_or_else(|_| OPENAI_BASE.into())
}

/// What a judge call answered (`JudgeResponse`).
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeResponse {
    pub content: String,
    pub model: String,
    pub output_mode: &'static str,
    pub schema_name: Option<String>,
    pub schema_fallback_reason: Option<&'static str>,
    pub transport_request_count: u32,
    pub raw_output_digest: String,
    /// The provider's usage object as it answered it (empty for a local CLI).
    pub usage: Map<String, Value>,
    /// One `InferenceResponseDiagnostic` per provider answer, as JSON.
    pub response_diagnostics: Vec<Value>,
}

const OUTPUT_CONTRACT_MARKER: &str = "REQUIRED_JSON_SCHEMA:";
/// `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
const CONTRACT: Style = Style {
    sort_keys: true,
    ensure_ascii: false,
    indent: None,
    compact: true,
};

/// The messages with one exact schema and its canonical examples attached to the system
/// message, once (`json_output_contract_messages`).
pub fn json_output_contract_messages(messages: &[Message], spec: &JsonSchemaSpec) -> Vec<Message> {
    let mut found = messages.to_vec();
    if found
        .iter()
        .any(|m| m.role == "system" && m.content.contains(OUTPUT_CONTRACT_MARKER))
    {
        return found;
    }
    let mut sections = vec![format!(
        "{OUTPUT_CONTRACT_MARKER}\n{}",
        dumps(&spec.schema, &CONTRACT)
    )];
    for (index, example) in spec.examples.iter().enumerate() {
        sections.push(format!(
            "CANONICAL_JSON_EXAMPLE_{}:\n{}",
            index + 1,
            dumps(example, &CONTRACT)
        ));
    }
    let instruction = sections.join("\n");
    match found.first_mut() {
        Some(first) if first.role == "system" => {
            first.content = format!("{}\n\n{instruction}", first.content);
        }
        _ => found.insert(0, Message::new("system", &instruction)),
    }
    found
}

/// `schema` without the keywords strict structured output rejects: W&B, OpenAI, and Codex all
/// refuse `uniqueItems`. Callers that need unique items check the parsed answer themselves.
pub fn strict_compatible_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(k, _)| *k != "uniqueItems")
                .map(|(k, v)| {
                    // `properties` maps names to schemas; a property may be named `uniqueItems`.
                    let v = match (k.as_str(), v) {
                        ("properties", Value::Object(properties)) => Value::Object(
                            properties
                                .iter()
                                .map(|(name, s)| (name.clone(), strict_compatible_schema(s)))
                                .collect(),
                        ),
                        _ => strict_compatible_schema(v),
                    };
                    (k.clone(), v)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(strict_compatible_schema).collect()),
        other => other.clone(),
    }
}

pub fn raw_output_digest(raw: &str) -> String {
    hex::encode(Sha256::digest(raw.as_bytes()))
}

/// One complete JSON object, or empty when the text is anything else.
pub fn parse_exact_json_object(text: &str) -> Map<String, Value> {
    match serde_json::from_str(text) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

static SECRET_ASSIGNMENT: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(&py::pattern(
        r"(?i)(\b(?:api[_-]?key|token|secret|password|authorization|credential)\b\s*[:=]\s*)[^\s,;}]+",
    ))
    .unwrap()
});
static BEARER_SECRET: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(&py::pattern(r"(?i)\bbearer\s+[^\s,;}]+")).unwrap());

/// Provider text a diagnostic may keep: one line, secrets redacted, at most 500 characters.
pub fn safe_provider_text(value: &Value) -> Option<String> {
    let text = py::split(value.as_str()?).join(" ");
    let text = SECRET_ASSIGNMENT.replace_all(&text, "${1}[REDACTED]");
    let text = BEARER_SECRET.replace_all(&text, "Bearer [REDACTED]");
    let kept: String = text.chars().take(500).collect();
    (!kept.is_empty()).then_some(kept)
}

pub(crate) const SCHEMA_TOKEN: &str = r"(?:json[_ -]?schema|response[_ -]?format|structured[- ]outputs?|schema[- ]output|output[- ]schema|--json-schema|--output-schema)";
const WHOLE_FEATURE_END: &str = r"(?:$|[.;\n]|(?:by|for|on)\s+(?:(?:this|the)\s+)?(?:model|backend|provider|cli|command|version|endpoint)\b)";

/// `_SCHEMA_REJECTION_PATTERNS`; two hold lookaheads, so these use fancy-regex.
static SCHEMA_REJECTION: LazyLock<Vec<fancy_regex::Regex>> = LazyLock::new(|| {
    let (t, end) = (SCHEMA_TOKEN, WHOLE_FEATURE_END);
    [
        r"\bgrammar error:\s*unimplemented keys?\s*:".to_string(),
        format!(r#"(?:unknown|unexpected|unrecognized)\s+(?:option|argument|parameter)\s*[:=]?\s*['"]?{t}"#),
        format!(
            r"{t}(?:[ \t]+(?:mode|feature|type))?[ \t]+(?:(?:(?:is|are|was|were)[ \t]+)?not[ \t]+supported|(?:(?:is|are|was|were)[ \t]+)?(?:unsupported|unavailable)(?=[ \t]*{end}))"
        ),
        format!(
            r"(?:model|backend|provider|cli|command|version|endpoint)\b[^.;\n]{{0,80}}\b(?:does\s+not|doesn't|cannot|can't)\s+support\s+(?:the\s+)?{t}"
        ),
        format!(
            r#"\bunsupported\s+(?:(?:option|argument|parameter|feature)\s*[:=]?\s*)?['"]?{t}(?=[ \t]*{end})"#
        ),
        format!(r"\bsupport\s+for\s+(?:the\s+)?{t}\s+(?:is\s+)?(?:unsupported|unavailable)"),
    ]
    .iter()
    // Python's `$` without MULTILINE also matches before a final newline.
    .map(|p| {
        let rust = py::pattern(&p.replace("(?:$|", "(?:\\Z|")).replace(r"\Z", r"(?=\n?\z)");
        fancy_regex::Regex::new(&format!("(?i){rust}")).expect("valid pattern")
    })
    .collect()
});

static NOT_PERMITTED: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(&py::pattern(
        r#"(?i)['"][A-Za-z][A-Za-z0-9_-]*['"]\s+is not permitted\b"#,
    ))
    .unwrap()
});

pub(crate) const NON_FALLBACK_FAILURE_TERMS: [&str; 18] = [
    "authentication",
    "api key",
    "unauthorized",
    "forbidden",
    "rate limit",
    "too many requests",
    "429",
    "server error",
    "internal server",
    "service unavailable",
    "overloaded",
    "502",
    "503",
    "504",
    "timeout",
    "timed out",
    "cancelled",
    "canceled",
];
pub(crate) const SCHEMA_VALIDATION_FAILURE_TERMS: [&str; 10] = [
    "validation failed",
    "validation error",
    "failed validation",
    "failed to validate",
    "invalid_json_schema",
    "invalid json schema",
    "invalid schema",
    "schema is invalid",
    "schema mismatch",
    "does not conform",
];

/// A bounded explicit schema-unsupported diagnostic, if the text holds one.
pub fn explicit_schema_rejection_reason(text: &str) -> Option<String> {
    let reason = py::split(text).join(" ");
    let lowered = reason.to_lowercase();
    if NON_FALLBACK_FAILURE_TERMS
        .iter()
        .any(|t| lowered.contains(t))
    {
        return None;
    }
    let bounded = || reason.chars().take(500).collect::<String>();
    if lowered.contains("invalid_json_schema") && NOT_PERMITTED.is_match(&reason) {
        return Some(bounded());
    }
    if SCHEMA_VALIDATION_FAILURE_TERMS
        .iter()
        .any(|t| lowered.contains(t))
    {
        return None;
    }
    if !SCHEMA_REJECTION
        .iter()
        .any(|p| p.is_match(text).unwrap_or(false))
    {
        return None;
    }
    Some(bounded())
}
