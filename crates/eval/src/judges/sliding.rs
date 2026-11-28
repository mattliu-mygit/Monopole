//! One reviewer's digest-window-merge prompts (`judges/sliding.py`): the protocol's content
//! digest, the chunk IDs, the short evidence labels a window shows, each phase's messages, the
//! deduplicated findings a merge cites, each request's input estimate, and the request identity
//! a stored call is reused under. Every byte matches Python, since the identities and the
//! protocol digest authenticate stored judging artifacts.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use monopole_ces::canonical_json::{Style, dumps};
use monopole_ces::sessions::{SessionView, TurnSpan};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::contracts::{ChunkDigest, PROTOCOL, WindowFinding, WindowFindings};
use super::inference::{JsonSchemaSpec, Message, json_output_contract_messages};
use super::windowing::{PlanError, Policy, render_raw_window, turn_evidence_ids};
use crate::render::render_raw_turn;
use crate::tokens::count_tokens;

pub const SLIDING_PROTOCOL_VERSION: &str = "19";
pub const JUDGE_TEMPERATURE: f64 = 0.2;

/// `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
pub const CANONICAL: Style = Style {
    sort_keys: true,
    ensure_ascii: false,
    indent: None,
    compact: true,
};

pub fn canonical_json(value: &Value) -> String {
    dumps(value, &CANONICAL)
}

/// `"sha256:" + sha256(canonical_json(value))`.
pub fn sha256_id(value: &Value) -> String {
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(canonical_json(value).as_bytes()))
    )
}

/// The protocol manifest each judging plan pins and shows.
pub fn protocol_manifest() -> &'static Value {
    &PROTOCOL
}

/// The content digest bound into every sliding artifact ID.
pub fn protocol_digest() -> String {
    sha256_id(&PROTOCOL)
}

fn template(name: &str) -> &'static str {
    PROTOCOL["prompt_templates"][name]
        .as_str()
        .expect("the protocol has every template")
}

/// Python's `str.format` for templates whose only braces are `{name}` fields: one pass, so a
/// value holding braces is never formatted again.
fn format(template: &str, fields: &[(&str, &str)]) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let end = rest[start..]
            .find('}')
            .map(|e| start + e)
            .expect("closed field");
        let name = &rest[start + 1..end];
        let value = fields
            .iter()
            .find(|(field, _)| *field == name)
            .map(|(_, value)| *value)
            .expect("every field is given");
        out.push_str(value);
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

/// A session rubric's prompt text and the catalog descriptor a pinned rubric must equal.
#[derive(Debug, Clone)]
pub struct Rubric {
    pub description: String,
    pub system_prompt: String,
    pub criteria_text: String,
    /// The tags a Score below the threshold carries, and at or above it.
    pub tags_on_low: Vec<String>,
    pub tags_on_high: Vec<String>,
    pub descriptor: Value,
}

static RUBRICS: LazyLock<HashMap<String, Rubric>> = LazyLock::new(|| {
    let data: Value = serde_json::from_str(include_str!("../../data/session-rubrics.json"))
        .expect("session-rubrics.json is JSON");
    data.as_object()
        .unwrap()
        .iter()
        .map(|(id, rubric)| {
            (
                id.clone(),
                Rubric {
                    description: rubric["description"].as_str().unwrap().into(),
                    system_prompt: rubric["system_prompt"].as_str().unwrap().into(),
                    criteria_text: rubric["criteria_text"].as_str().unwrap().into(),
                    tags_on_low: strings(&rubric["tags_on_low"]),
                    tags_on_high: strings(&rubric["tags_on_high"]),
                    descriptor: rubric["descriptor"].clone(),
                },
            )
        })
        .collect()
});

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

/// The rubric a pinned descriptor names, refused when its content changed since pinning.
pub fn pinned_rubric(descriptor: &Value) -> Result<&'static Rubric, String> {
    let id = descriptor["id"].as_str().unwrap_or_default();
    let Some(rubric) = RUBRICS.get(id) else {
        return Err(format!("unknown pinned rubric: {id}"));
    };
    if !same_descriptor(descriptor, &rubric.descriptor) {
        return Err(format!(
            "pinned rubric {id} does not match current prompt content"
        ));
    }
    Ok(rubric)
}

/// The current catalog descriptor of a session rubric, or None for an unknown rubric.
pub fn current_rubric(id: &str) -> Option<&'static Rubric> {
    RUBRICS.get(id)
}

/// Descriptor equality as pydantic compares models: field values, with numbers by value.
pub fn same_descriptor(a: &Value, b: &Value) -> bool {
    match (a.as_object(), b.as_object()) {
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter().all(|(key, value)| {
                    b.get(key).is_some_and(|other| match (value, other) {
                        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
                        _ => value == other,
                    })
                })
        }
        _ => false,
    }
}

/// The judge fields the prompts and request identities use (`PositionedJudge`).
#[derive(Debug, Clone)]
pub struct JudgeModel {
    pub id: String,
    pub provider: String,
    pub provider_model: String,
    pub label: String,
    pub max_input_tokens: i64,
    pub token_counter: String,
    pub window_budget_tokens: Option<i64>,
    pub position: i64,
}

fn messages_value(messages: &[Message]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|m| json!({"role": m.role, "content": m.content}))
            .collect(),
    )
}

/// The exact identity of a model request that may be safely reused (`judge_request_id`).
#[allow(clippy::too_many_arguments)]
pub fn judge_request_id(
    requested_model_id: &str,
    provider_model: &str,
    messages: &[Message],
    schema: &JsonSchemaSpec,
    temperature: f64,
    max_tokens: i64,
    reasoning: &str,
    protocol_version: &str,
) -> String {
    sha256_id(&json!({
        "requested_model_id": requested_model_id,
        "provider_model": provider_model,
        "messages": messages_value(messages),
        "response_schema": {"name": schema.name, "schema": schema.schema},
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": reasoning,
        "protocol_version": protocol_version,
    }))
}

/// The reasoning setting a phase's request uses: W&B digests, merges, and correction attempts
/// run with reasoning disabled.
pub fn reasoning(provider: &str, phase: &str, validation_attempt: u32) -> &'static str {
    let wandb = provider == "wandb";
    if (validation_attempt > 1 && wandb) || (wandb && matches!(phase, "digest" | "merge")) {
        "disabled"
    } else {
        "default"
    }
}

/// The request's input-token estimate, or None when it, the output budget, and the safety
/// reserve don't fit the judge's context (`_messages_fit`).
pub fn messages_fit(
    judge: &JudgeModel,
    policy: &Policy,
    messages: &[Message],
    max_tokens: i64,
    schema: &JsonSchemaSpec,
) -> Option<i64> {
    let contract = json_output_contract_messages(messages, schema);
    let text = canonical_json(&json!({
        "messages": messages_value(&contract),
        "response_schema": schema.schema,
    }));
    let tokens = count_tokens(&text, &judge.token_counter).unwrap_or(0) as i64;
    let total = tokens + max_tokens + policy.safety_reserve(judge.max_input_tokens);
    (total <= judge.max_input_tokens).then_some(tokens)
}

fn redact_evidence_ids(text: &str, evidence_ids: &HashSet<String>) -> String {
    let mut ordered: Vec<&String> = evidence_ids.iter().collect();
    ordered.sort_by(|a, b| py_len(b).cmp(&py_len(a)).then_with(|| a.cmp(b)));
    let mut text = text.to_string();
    for id in ordered {
        text = text.replace(id.as_str(), "[citation omitted]");
    }
    text
}

/// Python's `len(str)` ordering in `_redact_evidence_ids` counts characters, not bytes.
fn py_len(text: &str) -> usize {
    text.chars().count()
}

fn value(text: &str) -> String {
    canonical_json(&json!(text))
}

/// One window's messages, its label-to-evidence aliases in window order, and its aliased raw
/// text, which quotes are checked against.
pub type WindowPrompt = (Vec<Message>, Vec<(String, String)>, String);

/// The prompts for one session under one pinned plan.
pub struct Prompts<'a> {
    pub session: &'a SessionView,
    pub plan_id: String,
    /// The full window plan (`build_window_plan`'s value).
    pub plan: &'a Value,
    pub token_counter: String,
    positions: HashMap<&'a str, usize>,
    turns: HashMap<&'a str, &'a TurnSpan>,
    all_evidence_ids: Vec<String>,
}

impl<'a> Prompts<'a> {
    pub fn new(
        session: &'a SessionView,
        plan_id: &str,
        plan: &'a Value,
        token_counter: &str,
    ) -> Self {
        Prompts {
            session,
            plan_id: plan_id.to_string(),
            plan,
            token_counter: token_counter.to_string(),
            positions: session
                .turns
                .iter()
                .enumerate()
                .map(|(i, t)| (t.trace_id.as_str(), i + 1))
                .collect(),
            turns: session
                .turns
                .iter()
                .map(|t| (t.trace_id.as_str(), t))
                .collect(),
            all_evidence_ids: session.turns.iter().flat_map(turn_evidence_ids).collect(),
        }
    }

    pub fn windows(&self) -> &'a [Value] {
        self.plan["windows"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn chunk_id(&self, window: &Value) -> String {
        sha256_id(&json!({
            "plan_id": self.plan_id,
            "index": window["index"],
            "core_trace_ids": window["core_trace_ids"],
        }))
    }

    fn trace_ids(window: &Value, key: &str) -> Vec<String> {
        window[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|id| id.as_str().map(str::to_string))
            .collect()
    }

    /// The window's core turns rendered, which its digest summarizes.
    pub fn core_text(&self, window: &Value) -> String {
        Self::trace_ids(window, "core_trace_ids")
            .iter()
            .map(|id| render_raw_turn(self.turns[id.as_str()], self.positions[id.as_str()]))
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    pub fn digest_messages(&self, raw_text: &str) -> Vec<Message> {
        vec![
            Message::new("system", template("digest_system")),
            Message::new(
                "user",
                &format(template("digest_user"), &[("raw_text", raw_text)]),
            ),
        ]
    }

    /// Each turn labeled `t<position>`, its heading number, and the replies, tool calls, and
    /// subagents inside it `t<position>.1`, `t<position>.2`, ..., in window order.
    fn evidence_labels(&self, raw_trace_ids: &[String]) -> Vec<(String, String)> {
        let mut labels = Vec::new();
        for trace_id in raw_trace_ids {
            let position = self.positions[trace_id.as_str()];
            let ids = turn_evidence_ids(self.turns[trace_id.as_str()]);
            labels.push((ids[0].clone(), format!("t{position}")));
            for (n, item) in ids[1..].iter().enumerate() {
                labels.push((item.clone(), format!("t{position}.{}", n + 1)));
            }
        }
        labels
    }

    /// One window's messages, its label-to-evidence aliases in order, and its aliased raw
    /// text, which quotes are checked against.
    pub fn window_messages(
        &self,
        rubric: &Rubric,
        window_index: usize,
        window: &Value,
        digests: &[ChunkDigest],
    ) -> Result<WindowPrompt, PlanError> {
        let (raw_text, raw_evidence) =
            render_raw_window(self.session, window, &self.token_counter)?;
        let labels = self.evidence_labels(&Self::trace_ids(window, "raw_trace_ids"));
        let mut aliased = raw_text;
        for (evidence_id, label) in &labels {
            aliased = aliased.replace(
                &format!("[evidence_id={evidence_id}]"),
                &format!("[evidence_id={label}]"),
            );
            aliased = aliased.replace(
                &format!("trace_id: {}\n", value(evidence_id)),
                &format!("trace_id: {}\n", value(label)),
            );
        }
        let aliases: Vec<(String, String)> = labels
            .iter()
            .map(|(id, label)| (label.clone(), id.clone()))
            .collect();
        let shown: HashSet<&String> = raw_evidence.iter().collect();
        let hidden: HashSet<String> = self
            .all_evidence_ids
            .iter()
            .filter(|id| !shown.contains(id))
            .cloned()
            .collect();
        let mut sections: Vec<String> = Vec::new();
        for (index, digest) in digests.iter().enumerate() {
            sections.push(format!("CHUNK_INDEX: {}", index + 1));
            if index == window_index {
                sections.push("CONTEXT_KIND: raw_window".into());
                sections.push(aliased.clone());
            } else {
                sections.push("CONTEXT_KIND: chunk_digest".into());
                sections.push(format!("CHUNK_ID: {}", digest.chunk_id));
                sections.push(redact_evidence_ids(&digest.text, &hidden));
            }
        }
        let allowed: Vec<&String> = aliases.iter().map(|(label, _)| label).collect();
        let messages = vec![
            Message::new(
                "system",
                &format(
                    template("window_system"),
                    &[("rubric_system", &rubric.system_prompt)],
                ),
            ),
            Message::new(
                "user",
                &format(
                    template("window_user"),
                    &[
                        ("example_evidence_id", &aliases[0].0),
                        ("allowed_evidence_ids", &canonical_json(&json!(allowed))),
                        ("rubric_criteria", &rubric.criteria_text),
                        ("sections", &sections.join("\n\n")),
                    ],
                ),
            ),
        ];
        Ok((messages, aliases, aliased))
    }

    /// Every window's findings, first of each meaning kept, scoped by window ID.
    pub fn deduplicated_findings(values: &[WindowFindings]) -> Vec<WindowFinding> {
        let mut ordered = Vec::new();
        let mut seen = HashSet::new();
        for window in values {
            for finding in &window.findings {
                if !seen.insert(finding.semantic_key()) {
                    continue;
                }
                ordered.push(WindowFinding {
                    finding_id: format!("{}:{}", window.window_id, finding.finding_id),
                    ..finding.clone()
                });
            }
        }
        ordered
    }

    pub fn merge_messages(
        &self,
        rubric: &Rubric,
        digests: &[ChunkDigest],
        findings: &[WindowFinding],
    ) -> Vec<Message> {
        let digest_context: Vec<Value> = digests.iter().map(ChunkDigest::dump).collect();
        let finding_context: Vec<Value> = findings
            .iter()
            .map(|finding| {
                let mut dumped = finding.dump();
                let map = dumped.as_object_mut().unwrap();
                map.shift_remove("evidence_ids");
                if finding.quote.is_none() {
                    map.shift_remove("quote");
                }
                dumped
            })
            .collect();
        let manifest = json!({
            "plan_id": self.plan_id,
            "window_ids": self.windows().iter().map(|w| w["window_id"].clone()).collect::<Vec<_>>(),
            "raw_coverage_trace_ids": self.plan["raw_coverage_trace_ids"],
        });
        let ids: Vec<&String> = findings.iter().map(|f| &f.finding_id).collect();
        vec![
            Message::new(
                "system",
                &format(
                    template("merge_system"),
                    &[("rubric_system", &rubric.system_prompt)],
                ),
            ),
            Message::new(
                "user",
                &format(
                    template("merge_user"),
                    &[
                        ("coverage_manifest", &canonical_json(&manifest)),
                        ("digest_context", &canonical_json(&json!(digest_context))),
                        ("finding_context", &canonical_json(&json!(finding_context))),
                        ("allowed_finding_ids", &canonical_json(&json!(ids))),
                        ("rubric_criteria", &rubric.criteria_text),
                    ],
                ),
            ),
        ]
    }
}
