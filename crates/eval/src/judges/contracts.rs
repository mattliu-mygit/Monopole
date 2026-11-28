//! Strict structured-output contracts for sliding judging's three phases
//! (`judges/sliding_contracts.py`): the response schemas (Python's pydantic schemas, kept in
//! `data/sliding-protocol.json`), binding them to one window's evidence or one merge's findings,
//! and validating each answer the way pydantic and the Python checks do, with the same error
//! texts, since a correction prompt carries them and so decides the next request's identity.

use std::collections::HashSet;
use std::sync::LazyLock;

use monopole_ces::canonical_json::{Style, dumps};
use serde_json::{Map, Number, Value, json};

use super::inference::JsonSchemaSpec;
use crate::scorers::py;
use crate::tokens::count_tokens;

pub const SLIDING_CONTRACT_SCHEMA_VERSION: i64 = 1;
const MAX_REPORTED_UNKNOWN_EVIDENCE_IDS: usize = 3;
const MAX_REPORTED_EVIDENCE_ID_CHARACTERS: usize = 64;
const ERROR_TEXT_LIMIT: usize = 500;

/// The sliding protocol's content contract: prompt templates, schemas, inference rules.
pub static PROTOCOL: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../data/sliding-protocol.json"))
        .expect("sliding-protocol.json is JSON")
});

fn spec(phase: &str) -> JsonSchemaSpec {
    let found = &PROTOCOL["schemas"][phase];
    JsonSchemaSpec {
        name: found["name"].as_str().unwrap_or_default().to_string(),
        schema: found["schema"].clone(),
        examples: found["examples"].as_array().cloned().unwrap_or_default(),
    }
}

pub static CHUNK_DIGEST_SCHEMA: LazyLock<JsonSchemaSpec> = LazyLock::new(|| spec("digest"));
pub static WINDOW_FINDINGS_SCHEMA: LazyLock<JsonSchemaSpec> = LazyLock::new(|| spec("window"));
pub static MERGED_VERDICT_SCHEMA: LazyLock<JsonSchemaSpec> = LazyLock::new(|| spec("merge"));

/// `json.dumps(value)`: the unknown-ID list in an error.
const PY_DUMPS: Style = Style {
    sort_keys: false,
    ensure_ascii: true,
    indent: None,
    compact: false,
};

/// A parse failure: pydantic's `ValidationError` or the checks' `ValueError`, with its text
/// already bounded as `_bounded_error` bounds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractError {
    pub type_name: &'static str,
    pub message: String,
}

impl ContractError {
    fn value(text: impl AsRef<str>) -> ContractError {
        let normalized = py::split(text.as_ref()).join(" ");
        let message: String = normalized.chars().take(ERROR_TEXT_LIMIT).collect();
        ContractError {
            type_name: "ValueError",
            message: if message.is_empty() {
                "ValueError".into()
            } else {
                message
            },
        }
    }

    fn validation(issues: &[(String, String)]) -> ContractError {
        let parts: Vec<String> = issues
            .iter()
            .map(|(location, message)| {
                let message = py::split(message).join(" ");
                if location.is_empty() {
                    message
                } else {
                    format!("{location}: {message}")
                }
            })
            .collect();
        let message: String = parts.join("; ").chars().take(ERROR_TEXT_LIMIT).collect();
        ContractError {
            type_name: "ValidationError",
            message: if message.is_empty() {
                "structured output validation failed".into()
            } else {
                message
            },
        }
    }
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

type Checked<T> = Result<T, ContractError>;

fn nonblank_id(value: &str, field: &str) -> Checked<String> {
    if py::strip(value).is_empty() {
        return Err(ContractError::value(format!("{field} must be nonblank")));
    }
    Ok(value.to_string())
}

fn normalized_text(value: &str, field: &str) -> Checked<String> {
    let normalized = py::split(value).join(" ");
    if normalized.is_empty() {
        return Err(ContractError::value(format!("{field} must be nonblank")));
    }
    Ok(normalized)
}

/// `_allowed_id_set`: nonblank, unique IDs.
fn allowed_id_set(ids: &[String]) -> Checked<HashSet<String>> {
    if ids.iter().any(|id| py::strip(id).is_empty()) {
        return Err(ContractError::value(
            "allowed evidence IDs must be nonblank strings",
        ));
    }
    let set: HashSet<String> = ids.iter().cloned().collect();
    if set.len() != ids.len() {
        return Err(ContractError::value("allowed evidence IDs must be unique"));
    }
    Ok(set)
}

/// Binds one window response to its raw-window evidence labels.
pub fn bind_window_findings_schema(allowed_evidence_ids: &[String]) -> Checked<JsonSchemaSpec> {
    allowed_id_set(allowed_evidence_ids)?;
    if allowed_evidence_ids.is_empty() {
        return Err(ContractError::value(
            "allowed evidence IDs must not be empty",
        ));
    }
    let mut bound = WINDOW_FINDINGS_SCHEMA.clone();
    bound.schema["$defs"]["WindowFinding"]["properties"]["evidence_ids"]["items"]["enum"] =
        json!(allowed_evidence_ids);
    bound.examples[0]["findings"][0]["evidence_ids"] = json!([allowed_evidence_ids[0]]);
    Ok(bound)
}

/// Binds one merged verdict to the findings supplied for this rubric.
pub fn bind_merged_verdict_schema(allowed_finding_ids: &[String]) -> Checked<JsonSchemaSpec> {
    allowed_id_set(allowed_finding_ids)?;
    let mut bound = MERGED_VERDICT_SCHEMA.clone();
    if allowed_finding_ids.is_empty() {
        bound.schema["properties"]["finding_ids"]["maxItems"] = json!(0);
        bound.examples.remove(0);
    } else {
        bound.schema["properties"]["finding_ids"]["items"]["enum"] = json!(allowed_finding_ids);
        bound.examples[0]["finding_ids"] = json!([allowed_finding_ids[0]]);
    }
    Ok(bound)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChunkDigest {
    pub chunk_id: String,
    pub text: String,
}

impl ChunkDigest {
    /// `model_dump(mode="json")`.
    pub fn dump(&self) -> Value {
        json!({"schema_version": 1, "chunk_id": self.chunk_id, "text": self.text})
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowFinding {
    pub finding_id: String,
    pub polarity: String,
    pub observation: String,
    pub evidence_ids: Vec<String>,
    pub quote: Option<String>,
}

impl WindowFinding {
    pub fn dump(&self) -> Value {
        json!({
            "finding_id": self.finding_id,
            "polarity": self.polarity,
            "observation": self.observation,
            "evidence_ids": self.evidence_ids,
            "quote": self.quote,
        })
    }

    /// `(polarity, observation, sorted distinct evidence IDs)`: findings equal under this key
    /// are one finding.
    pub fn semantic_key(&self) -> (String, String, Vec<String>) {
        let mut ids = self.evidence_ids.clone();
        ids.sort();
        ids.dedup();
        (self.polarity.clone(), self.observation.clone(), ids)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowFindings {
    pub window_id: String,
    pub findings: Vec<WindowFinding>,
}

impl WindowFindings {
    pub fn dump(&self) -> Value {
        json!({
            "schema_version": 1,
            "window_id": self.window_id,
            "findings": self.findings.iter().map(WindowFinding::dump).collect::<Vec<_>>(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BehavioralFeedback {
    pub success: Option<String>,
    pub problem: Option<String>,
    pub desired_behavior: Option<String>,
}

impl BehavioralFeedback {
    pub fn dump(&self) -> Value {
        json!({
            "success": self.success,
            "problem": self.problem,
            "desired_behavior": self.desired_behavior,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MergedVerdict {
    /// "scored" or "insufficient_evidence".
    pub status: String,
    /// The anchor as the model wrote it, int or float.
    pub score: Option<Number>,
    pub rationale: String,
    pub evidence_ids: Vec<String>,
    pub feedback: Option<BehavioralFeedback>,
}

impl MergedVerdict {
    pub fn dump(&self) -> Value {
        json!({
            "schema_version": 1,
            "status": self.status,
            "score": self.score,
            "rationale": self.rationale,
            "evidence_ids": self.evidence_ids,
            "feedback": self.feedback.as_ref().map(BehavioralFeedback::dump),
        })
    }
}

/// `render_window_findings`: normalized findings as deterministic merge-input JSON.
pub fn render_window_findings(value: &WindowFindings) -> String {
    let mut dumped = value.dump();
    for finding in dumped["findings"].as_array_mut().into_iter().flatten() {
        if finding["quote"].is_null() {
            finding.as_object_mut().unwrap().remove("quote");
        }
    }
    dumps(
        &dumped,
        &Style {
            sort_keys: true,
            ensure_ascii: false,
            indent: None,
            compact: true,
        },
    )
}

/// One model's fields as pydantic validates them: each field in order, then each extra input.
struct Validator<'a> {
    issues: Vec<(String, String)>,
    prefix: String,
    data: &'a Map<String, Value>,
}

const MISSING: &str = "Field required";
const NOT_STRING: &str = "Input should be a valid string";
const NOT_TUPLE: &str = "Input should be a valid tuple";

fn location(prefix: &str, field: &str) -> String {
    if prefix.is_empty() {
        field.to_string()
    } else {
        format!("{prefix}.{field}")
    }
}

/// The input as a model's mapping, or pydantic's `model_type` issue.
fn model_input<'a>(
    value: &'a Value,
    model: &str,
    prefix: &str,
    issues: &mut Vec<(String, String)>,
) -> Option<&'a Map<String, Value>> {
    match value {
        Value::Object(map) => Some(map),
        _ => {
            issues.push((
                prefix.to_string(),
                format!("Input should be a valid dictionary or instance of {model}"),
            ));
            None
        }
    }
}

impl<'a> Validator<'a> {
    fn new(data: &'a Map<String, Value>, prefix: &str) -> Validator<'a> {
        Validator {
            issues: Vec::new(),
            prefix: prefix.to_string(),
            data,
        }
    }

    fn issue(&mut self, field: &str, message: &str) {
        self.issues
            .push((location(&self.prefix, field), message.to_string()));
    }

    fn get(&mut self, field: &str) -> Option<&'a Value> {
        let found = self.data.get(field);
        if found.is_none() {
            self.issue(field, MISSING);
        }
        found
    }

    fn string(&mut self, field: &str) -> Option<String> {
        match self.get(field)? {
            Value::String(text) => Some(text.clone()),
            _ => {
                self.issue(field, NOT_STRING);
                None
            }
        }
    }

    fn optional_string(&mut self, field: &str) -> Option<Option<String>> {
        match self.get(field)? {
            Value::Null => Some(None),
            Value::String(text) => Some(Some(text.clone())),
            _ => {
                self.issue(field, NOT_STRING);
                None
            }
        }
    }

    fn literal(&mut self, field: &str, allowed: &[&str]) -> Option<String> {
        let value = self.get(field)?;
        if let Some(text) = value.as_str()
            && allowed.contains(&text)
        {
            return Some(text.to_string());
        }
        let quoted: Vec<String> = allowed.iter().map(|a| format!("'{a}'")).collect();
        let message = match quoted.len() {
            1 => format!("Input should be {}", quoted[0]),
            _ => format!(
                "Input should be {} or {}",
                quoted[..quoted.len() - 1].join(", "),
                quoted[quoted.len() - 1]
            ),
        };
        self.issue(field, &message);
        None
    }

    /// `tuple[StrictStr, ...]`, with an optional minimum length.
    fn strings(&mut self, field: &str, min_length: usize) -> Option<Vec<String>> {
        let Value::Array(items) = self.get(field)? else {
            self.issue(field, NOT_TUPLE);
            return None;
        };
        let mut found = Vec::new();
        let mut valid = true;
        for (index, item) in items.iter().enumerate() {
            match item {
                Value::String(text) => found.push(text.clone()),
                _ => {
                    self.issue(&format!("{field}.{index}"), NOT_STRING);
                    valid = false;
                }
            }
        }
        if !valid {
            return None;
        }
        if found.len() < min_length {
            self.issue(
                field,
                &format!(
                    "Tuple should have at least {min_length} item after validation, not {}",
                    found.len()
                ),
            );
            return None;
        }
        Some(found)
    }

    /// `Literal[1]`, which the host always fills in.
    fn schema_version(&mut self) {
        if let Some(value) = self.get("schema_version")
            && value.as_i64() != Some(1)
        {
            self.issue("schema_version", "Input should be 1");
        }
    }

    /// Extra inputs, after every declared field.
    fn finish(mut self, fields: &[&str]) -> Vec<(String, String)> {
        for key in self.data.keys() {
            if !fields.contains(&key.as_str()) {
                self.issue(key, "Extra inputs are not permitted");
            }
        }
        self.issues
    }
}

/// A finding as pydantic validates `WindowFinding`, before the evidence checks.
fn window_finding_model(
    value: &Value,
    prefix: &str,
    issues: &mut Vec<(String, String)>,
) -> Option<WindowFinding> {
    let data = model_input(value, "WindowFinding", prefix, issues)?;
    let mut fields = Validator::new(data, prefix);
    let finding_id = fields.string("finding_id");
    let polarity = fields.literal("polarity", &["positive", "negative"]);
    let observation = fields.string("observation");
    let evidence_ids = fields.strings("evidence_ids", 1);
    let quote = fields.optional_string("quote");
    let found = fields.finish(&[
        "finding_id",
        "polarity",
        "observation",
        "evidence_ids",
        "quote",
    ]);
    let valid = found.is_empty();
    issues.extend(found);
    if !valid {
        return None;
    }
    Some(WindowFinding {
        finding_id: finding_id?,
        polarity: polarity?,
        observation: observation?,
        evidence_ids: evidence_ids?,
        quote: quote?,
    })
}

fn feedback_model(
    value: &Value,
    prefix: &str,
    issues: &mut Vec<(String, String)>,
) -> Option<BehavioralFeedback> {
    let data = model_input(value, "BehavioralFeedback", prefix, issues)?;
    let mut fields = Validator::new(data, prefix);
    let success = fields.optional_string("success");
    let problem = fields.optional_string("problem");
    let desired_behavior = fields.optional_string("desired_behavior");
    let found = fields.finish(&["success", "problem", "desired_behavior"]);
    let valid = found.is_empty();
    issues.extend(found);
    if !valid {
        return None;
    }
    Some(BehavioralFeedback {
        success: success?,
        problem: problem?,
        desired_behavior: desired_behavior?,
    })
}

/// The payload with the host's fields set, when it is a mapping.
fn with_host_fields(value: &Value, fields: &[(&str, Value)]) -> Value {
    match value {
        Value::Object(map) => {
            let mut map = map.clone();
            for (key, field) in fields {
                map.insert(key.to_string(), field.clone());
            }
            Value::Object(map)
        }
        other => other.clone(),
    }
}

/// Validates one digest against its exact source chunk (`parse_chunk_digest`).
pub fn parse_chunk_digest(value: &Value, expected_chunk_id: &str) -> Checked<ChunkDigest> {
    let expected = nonblank_id(expected_chunk_id, "expected chunk ID")?;
    let data = with_host_fields(
        value,
        &[("schema_version", json!(1)), ("chunk_id", json!(expected))],
    );
    let mut issues = Vec::new();
    let Some(map) = model_input(&data, "ChunkDigest", "", &mut issues) else {
        return Err(ContractError::validation(&issues));
    };
    let mut fields = Validator::new(map, "");
    fields.schema_version();
    let chunk_id = fields.string("chunk_id");
    let text = fields.string("text");
    let issues = fields.finish(&["schema_version", "chunk_id", "text"]);
    if !issues.is_empty() {
        return Err(ContractError::validation(&issues));
    }
    let chunk_id = nonblank_id(&chunk_id.unwrap(), "chunk ID")?;
    let text = normalized_text(&text.unwrap(), "digest text")?;
    Ok(ChunkDigest { chunk_id, text })
}

fn validated_evidence_ids(
    evidence_ids: &[String],
    allowed: &HashSet<String>,
    required: bool,
    kind: &str,
) -> Checked<Vec<String>> {
    let mut normalized = Vec::new();
    for id in evidence_ids {
        normalized.push(nonblank_id(id, &format!("{kind} ID"))?);
    }
    if required && normalized.is_empty() {
        return Err(ContractError::value(format!(
            "at least one {kind} citation is required"
        )));
    }
    let unknown: Vec<&String> = normalized
        .iter()
        .filter(|id| !allowed.contains(*id))
        .collect();
    if !unknown.is_empty() {
        let reported: Vec<Value> = unknown
            .iter()
            .take(MAX_REPORTED_UNKNOWN_EVIDENCE_IDS)
            .map(|id| {
                if id.chars().count() <= MAX_REPORTED_EVIDENCE_ID_CHARACTERS {
                    json!(id)
                } else {
                    let cut: String = id
                        .chars()
                        .take(MAX_REPORTED_EVIDENCE_ID_CHARACTERS - 3)
                        .collect();
                    json!(format!("{cut}..."))
                }
            })
            .collect();
        let remainder = unknown.len() - reported.len();
        let suffix = if remainder > 0 {
            format!(" (+{remainder} more)")
        } else {
            String::new()
        };
        return Err(ContractError::value(format!(
            "unknown {kind} IDs: {}{suffix}",
            dumps(&Value::Array(reported), &PY_DUMPS)
        )));
    }
    Ok(normalized)
}

fn verified_quote(quote: Option<&str>, raw_text: &str) -> Option<String> {
    let normalized = py::split(quote?).join(" ");
    if normalized.is_empty() {
        return None;
    }
    py::split(raw_text)
        .join(" ")
        .contains(&normalized)
        .then_some(normalized)
}

/// Validates one window response and canonicalizes its distinct findings
/// (`parse_window_findings`). `aliases` maps each short label to its canonical evidence ID, in
/// the order the window shows them.
pub fn parse_window_findings(
    value: &Value,
    aliases: &[(String, String)],
    raw_text: &str,
    max_tokens: i64,
    expected_window_id: &str,
) -> Checked<WindowFindings> {
    if max_tokens <= 0 {
        return Err(ContractError::value(
            "max_tokens must be a positive integer",
        ));
    }
    let expected = nonblank_id(expected_window_id, "expected window ID")?;
    let data = with_host_fields(
        value,
        &[("schema_version", json!(1)), ("window_id", json!(expected))],
    );
    let mut issues = Vec::new();
    let Some(map) = model_input(&data, "WindowFindings", "", &mut issues) else {
        return Err(ContractError::validation(&issues));
    };
    let mut fields = Validator::new(map, "");
    fields.schema_version();
    let window_id = fields.string("window_id");
    let mut parsed = Vec::new();
    match fields.get("findings") {
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                if let Some(found) =
                    window_finding_model(item, &format!("findings.{index}"), &mut fields.issues)
                {
                    parsed.push(found);
                }
            }
        }
        Some(_) => fields.issue("findings", NOT_TUPLE),
        None => {}
    }
    let issues = fields.finish(&["schema_version", "window_id", "findings"]);
    if !issues.is_empty() {
        return Err(ContractError::validation(&issues));
    }
    let window_id = nonblank_id(&window_id.unwrap(), "window ID")?;
    let labels: Vec<String> = aliases.iter().map(|(label, _)| label.clone()).collect();
    let canonical: Vec<String> = aliases.iter().map(|(_, id)| id.clone()).collect();
    let mut findings: Vec<WindowFinding> = Vec::new();
    let mut seen = HashSet::new();
    for finding in parsed {
        let allowed = allowed_id_set(&labels)?;
        allowed_id_set(&canonical)?;
        if aliases.is_empty() {
            return Err(ContractError::value("evidence aliases must not be empty"));
        }
        let alias_ids = validated_evidence_ids(&finding.evidence_ids, &allowed, true, "evidence")?;
        let quote = verified_quote(finding.quote.as_deref(), raw_text);
        nonblank_id(&finding.finding_id, "finding ID")?;
        let observation = normalized_text(&finding.observation, "finding observation")?;
        let evidence_ids = alias_ids
            .iter()
            .map(|label| {
                aliases
                    .iter()
                    .find(|(known, _)| known == label)
                    .map(|(_, id)| id.clone())
                    .unwrap()
            })
            .collect();
        let normalized = WindowFinding {
            finding_id: String::new(),
            polarity: finding.polarity,
            observation,
            evidence_ids,
            quote,
        };
        if !seen.insert(normalized.semantic_key()) {
            continue;
        }
        findings.push(WindowFinding {
            finding_id: format!("finding-{}", findings.len() + 1),
            ..normalized
        });
    }
    let normalized = WindowFindings {
        window_id,
        findings,
    };
    let tokens =
        count_tokens(&render_window_findings(&normalized), "utf8_bytes_div_3").unwrap_or(0);
    if tokens as i64 > max_tokens {
        return Err(ContractError::value(
            "complete window findings artifact exceeds the configured token limit",
        ));
    }
    Ok(normalized)
}

const SCORE_ANCHORS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// Validates the final anchored verdict and its behavioral feedback (`parse_merged_verdict`).
/// `finding_evidence` maps each supplied finding ID to its canonical evidence IDs.
pub fn parse_merged_verdict(
    value: &Value,
    finding_evidence: &[(String, Vec<String>)],
) -> Checked<MergedVerdict> {
    let data = with_host_fields(value, &[("schema_version", json!(1))]);
    for (finding_id, evidence_ids) in finding_evidence {
        nonblank_id(finding_id, "finding ID")?;
        for id in evidence_ids {
            nonblank_id(id, "evidence ID")?;
        }
        if evidence_ids.is_empty() {
            return Err(ContractError::value("finding evidence must not be empty"));
        }
    }
    let mut issues = Vec::new();
    let Some(map) = model_input(&data, "_MergedVerdictOutput", "", &mut issues) else {
        return Err(ContractError::validation(&issues));
    };
    let mut fields = Validator::new(map, "");
    fields.schema_version();
    let status = fields.literal("status", &["scored", "insufficient_evidence"]);
    let score = match fields.get("score") {
        Some(Value::Null) => Some(None),
        Some(Value::Number(number)) => Some(Some(number.clone())),
        Some(_) => {
            fields.issue("score.float", "Input should be a valid number");
            fields.issue("score.int", "Input should be a valid integer");
            None
        }
        None => None,
    };
    let rationale = fields.string("rationale");
    let finding_ids = fields.strings("finding_ids", 0);
    let feedback = match fields.get("feedback") {
        Some(Value::Null) => Some(None),
        Some(value) => feedback_model(value, "feedback", &mut fields.issues).map(Some),
        None => None,
    };
    let issues = fields.finish(&[
        "schema_version",
        "status",
        "score",
        "rationale",
        "finding_ids",
        "feedback",
    ]);
    if !issues.is_empty() {
        return Err(ContractError::validation(&issues));
    }
    let (status, score, finding_ids, feedback) = (
        status.unwrap(),
        score.unwrap(),
        finding_ids.unwrap(),
        feedback.unwrap(),
    );
    let rationale = normalized_text(&rationale.unwrap(), "rationale")?;
    if status == "insufficient_evidence" {
        return Ok(MergedVerdict {
            status,
            score: None,
            rationale,
            evidence_ids: Vec::new(),
            feedback: None,
        });
    }
    let Some(score) = score else {
        return Err(ContractError::value("scored verdict requires a score"));
    };
    let anchored = score
        .as_f64()
        .is_some_and(|value| value.is_finite() && SCORE_ANCHORS.contains(&value));
    if !anchored {
        return Err(ContractError::value(
            "scored verdict score must be one of (0.0, 0.25, 0.5, 0.75, 1.0)",
        ));
    }
    let allowed: HashSet<String> = finding_evidence.iter().map(|(id, _)| id.clone()).collect();
    let findings = validated_evidence_ids(&finding_ids, &allowed, true, "finding")?;
    let evidence_ids = findings
        .iter()
        .flat_map(|id| {
            finding_evidence
                .iter()
                .find(|(known, _)| known == id)
                .map(|(_, ids)| ids.clone())
                .unwrap_or_default()
        })
        .collect();
    let Some(feedback) = feedback else {
        return Err(ContractError::value(
            "scored verdict requires behavioral feedback",
        ));
    };
    let normalize = |text: Option<String>, field: &str| -> Checked<Option<String>> {
        text.map(|text| normalized_text(&text, &format!("feedback {field}")))
            .transpose()
    };
    let feedback = BehavioralFeedback {
        success: normalize(feedback.success, "success")?,
        problem: normalize(feedback.problem, "problem")?,
        desired_behavior: normalize(feedback.desired_behavior, "desired_behavior")?,
    };
    if feedback.success.is_none()
        && feedback.problem.is_none()
        && feedback.desired_behavior.is_none()
    {
        return Err(ContractError::value(
            "behavioral feedback requires at least one non-null field",
        ));
    }
    Ok(MergedVerdict {
        status,
        score: Some(score),
        rationale,
        evidence_ids,
        feedback: Some(feedback),
    })
}
