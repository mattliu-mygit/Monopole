//! Raw-window planning and rendering for sliding judging (`judges/windowing.py`): a
//! deterministic, overlap-aware, fixed-point split of a session's rendered turns into windows
//! that fit the judge's capacity, each window and the plan named by a digest of its content, and
//! a planned window rendered again only when the session's evidence still matches it.

use std::collections::{HashMap, HashSet};

use monopole_ces::canonical_json::{Style, dumps};
use monopole_ces::sessions::{SessionView, TurnSpan};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::render::render_raw_turn;
use crate::scorers::py;
use crate::tokens::count_tokens;

pub const WINDOW_PLAN_CONTRACT_VERSION: &str = "3";

/// The judging context policy's sizes (`run_config.JudgingContextPolicy`).
#[derive(Debug, Clone, Copy)]
pub struct Policy {
    pub large_model_threshold_tokens: i64,
    pub digest_max_tokens: i64,
    pub finding_max_tokens: i64,
    pub overlap_turns: i64,
    pub max_chunks: i64,
}

impl Default for Policy {
    fn default() -> Policy {
        Policy {
            large_model_threshold_tokens: 200_000,
            digest_max_tokens: 1_000,
            finding_max_tokens: 10_000,
            overlap_turns: 1,
            max_chunks: 40,
        }
    }
}

fn clamp(value: f64, low: i64, high: i64) -> i64 {
    (value.round_ties_even() as i64).clamp(low, high)
}

impl Policy {
    /// The prompt, generation, and safety reserve for a model capacity.
    pub fn capacity_reserve(&self, model_limit: i64) -> i64 {
        clamp(0.15 * model_limit as f64, 2_000, 6_000)
            + self.generation_budget(model_limit)
            + self.safety_reserve(model_limit)
    }

    /// The structured-generation allowance for a model capacity.
    pub fn generation_budget(&self, model_limit: i64) -> i64 {
        let cap = if model_limit > self.large_model_threshold_tokens {
            32_000
        } else {
            4_000
        };
        clamp(0.10 * model_limit as f64, 1_000, cap)
    }

    /// The token-estimate safety margin for a model capacity.
    pub fn safety_reserve(&self, model_limit: i64) -> i64 {
        clamp(0.05 * model_limit as f64, 1_000, 8_000)
    }
}

#[derive(Debug, PartialEq)]
pub enum PlanError {
    /// Valid raw evidence can't fit the judge's context capacity.
    Inapplicable,
    Invalid(String),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Inapplicable => f.write_str("insufficient_context_capacity"),
            PlanError::Invalid(text) => f.write_str(text),
        }
    }
}

fn invalid(text: impl Into<String>) -> PlanError {
    PlanError::Invalid(text.into())
}

/// `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
const DIGESTED: Style = Style {
    sort_keys: true,
    ensure_ascii: false,
    indent: None,
    compact: true,
};

fn canonical_digest(value: &Value) -> String {
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(dumps(value, &DIGESTED).as_bytes()))
    )
}

fn text_digest(text: &str) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}

/// A turn's evidence IDs: the turn, then its replies, tool calls, and subagents.
pub fn turn_evidence_ids(turn: &TurnSpan) -> Vec<String> {
    let mut ids = vec![turn.trace_id.clone()];
    ids.extend(turn.chat_spans.iter().map(|c| c.span_id.clone()));
    ids.extend(turn.tool_calls.iter().map(|t| t.span_id.clone()));
    ids.extend(turn.subagents.iter().map(|s| s.span_id.clone()));
    ids
}

fn validate_session_evidence_ids(session: &SessionView) -> Result<(), PlanError> {
    let scope = "session evidence";
    let ids: Vec<String> = session.turns.iter().flat_map(turn_evidence_ids).collect();
    if ids.iter().any(|id| py::strip(id).is_empty()) {
        return Err(invalid(format!("{scope} IDs must be nonblank")));
    }
    let mut seen = HashSet::new();
    let mut duplicates: Vec<&String> = Vec::new();
    for id in &ids {
        if !seen.insert(id) && !duplicates.contains(&id) {
            duplicates.push(id);
        }
    }
    if !duplicates.is_empty() {
        let joined: Vec<&str> = duplicates.iter().map(|d| d.as_str()).collect();
        return Err(invalid(format!(
            "{scope} IDs must be globally unique: {}",
            joined.join(", ")
        )));
    }
    Ok(())
}

/// The token counts of rendered turn ranges, each counted once.
struct Ranges<'a> {
    rendered: &'a [String],
    counter: &'a str,
    cache: HashMap<(usize, usize), i64>,
}

impl Ranges<'_> {
    fn tokens(&mut self, start: usize, end: usize) -> i64 {
        if let Some(found) = self.cache.get(&(start, end)) {
            return *found;
        }
        let text = self.rendered[start..=end].join("\n\n");
        let found = count_tokens(&text, self.counter).unwrap_or(0) as i64;
        self.cache.insert((start, end), found);
        found
    }
}

fn partition_cores(
    ranges: &mut Ranges,
    count: usize,
    raw_budget: i64,
    target: i64,
) -> Result<Vec<(usize, usize)>, PlanError> {
    let mut cores = Vec::new();
    let mut start = 0;
    while start < count {
        if ranges.tokens(start, start) > raw_budget {
            return Err(invalid("core turn exceeds the raw window budget"));
        }
        let mut end = start;
        while end + 1 < count && ranges.tokens(start, end + 1) <= target {
            end += 1;
        }
        cores.push((start, end));
        start = end + 1;
    }
    Ok(cores)
}

/// Adds neighboring turns while each expanded range stays within budget.
fn expand_raw_bounds(
    ranges: &mut Ranges,
    count: usize,
    core: (usize, usize),
    raw_budget: i64,
    overlap_turns: i64,
) -> (usize, usize) {
    let (mut start, mut end) = core;
    for _ in 0..overlap_turns {
        if start > 0 && ranges.tokens(start - 1, end) <= raw_budget {
            start -= 1;
        }
        if end + 1 < count && ranges.tokens(start, end + 1) <= raw_budget {
            end += 1;
        }
    }
    (start, end)
}

/// A deterministic overlap-aware fixed-point raw-window plan (`build_window_plan`).
pub fn build_window_plan(
    session: &SessionView,
    policy: &Policy,
    model_limit: i64,
    token_counter: &str,
    window_budget_tokens: Option<i64>,
) -> Result<Value, PlanError> {
    if model_limit <= 0 {
        return Err(invalid("model_limit must be a positive integer"));
    }
    if window_budget_tokens.is_some_and(|b| b <= 0) {
        return Err(invalid("window_budget_tokens must be a positive integer"));
    }
    if count_tokens("", token_counter).is_none() {
        return Err(invalid(format!("unknown token counter: {token_counter}")));
    }
    validate_session_evidence_ids(session)?;
    let trace_ids: Vec<&String> = session.turns.iter().map(|t| &t.trace_id).collect();
    let input_cap = model_limit;
    let base_reserve = policy.capacity_reserve(model_limit);
    let rendered: Vec<String> = session
        .turns
        .iter()
        .enumerate()
        .map(|(i, t)| render_raw_turn(t, i + 1))
        .collect();
    let mut ranges = Ranges {
        rendered: &rendered,
        counter: token_counter,
        cache: HashMap::new(),
    };
    let turn_tokens: Vec<i64> = rendered
        .iter()
        .map(|r| count_tokens(r, token_counter).unwrap_or(0) as i64)
        .collect();
    let raw_turns: Vec<Value> = session
        .turns
        .iter()
        .enumerate()
        .map(|(i, turn)| {
            json!({
                "trace_id": turn.trace_id,
                "position": i + 1,
                "estimated_tokens": turn_tokens[i],
                "raw_digest": text_digest(&rendered[i]),
            })
        })
        .collect();
    let Some(window_budget) = window_budget_tokens else {
        return Err(PlanError::Inapplicable);
    };
    if input_cap - base_reserve <= 0 {
        return Err(PlanError::Inapplicable);
    }
    let with_id = |body: Value| {
        let mut plan = json!({"plan_id": canonical_digest(&body)});
        for (key, value) in body.as_object().unwrap() {
            plan[key] = value.clone();
        }
        plan
    };
    if session.turns.is_empty() {
        return Ok(with_id(json!({
            "contract_version": WINDOW_PLAN_CONTRACT_VERSION,
            "conversation_id": session.conversation_id,
            "input_cap_tokens": input_cap,
            "raw_budget_tokens": input_cap - base_reserve,
            "target_raw_tokens": window_budget.min(input_cap - base_reserve),
            "chunk_count": 0,
            "overlap_turns": policy.overlap_turns,
            "token_counter": token_counter,
            "capacity_reserve_tokens": base_reserve,
            "merge_input_tokens": base_reserve,
            "raw_turns": raw_turns,
            "raw_coverage_trace_ids": [],
            "windows": [],
        })));
    }
    let mut chunk_count: i64 = 1;
    let mut seen: HashSet<i64> = HashSet::new();
    let (cores, capacity_reserve, raw_budget, target) = loop {
        if !seen.insert(chunk_count) {
            return Err(invalid("window planning did not converge"));
        }
        let capacity_reserve = base_reserve + (chunk_count - 1).max(0) * policy.digest_max_tokens;
        let raw_budget = input_cap - capacity_reserve;
        if raw_budget <= 0 || turn_tokens.iter().any(|t| *t > raw_budget) {
            return Err(PlanError::Inapplicable);
        }
        let target = window_budget.min(raw_budget);
        let cores = partition_cores(&mut ranges, rendered.len(), raw_budget, target)?;
        let planned = cores.len() as i64;
        if planned > policy.max_chunks {
            return Err(PlanError::Inapplicable);
        }
        if planned == chunk_count {
            break (cores, capacity_reserve, raw_budget, target);
        }
        chunk_count = planned;
    };
    let merge_input_tokens =
        base_reserve + chunk_count * (policy.digest_max_tokens + policy.finding_max_tokens);
    if merge_input_tokens > input_cap {
        return Err(PlanError::Inapplicable);
    }
    let mut windows = Vec::new();
    let mut covered: Vec<&String> = Vec::new();
    for (index, core) in cores.iter().enumerate() {
        let (raw_start, raw_end) = expand_raw_bounds(
            &mut ranges,
            rendered.len(),
            *core,
            target,
            policy.overlap_turns,
        );
        let raw_tokens = ranges.tokens(raw_start, raw_end);
        covered.extend(&trace_ids[core.0..=core.1]);
        let body = json!({
            "index": index + 1,
            "core_trace_ids": trace_ids[core.0..=core.1],
            "raw_trace_ids": trace_ids[raw_start..=raw_end],
            "raw_turn_digests": (raw_start..=raw_end)
                .map(|p| raw_turns[p]["raw_digest"].clone())
                .collect::<Vec<_>>(),
            "raw_tokens": raw_tokens,
        });
        let mut window = json!({"window_id": canonical_digest(&body)});
        for (key, value) in body.as_object().unwrap() {
            window[key] = value.clone();
        }
        windows.push(window);
    }
    Ok(with_id(json!({
        "contract_version": WINDOW_PLAN_CONTRACT_VERSION,
        "conversation_id": session.conversation_id,
        "input_cap_tokens": input_cap,
        "raw_budget_tokens": raw_budget,
        "target_raw_tokens": target,
        "chunk_count": chunk_count,
        "overlap_turns": policy.overlap_turns,
        "token_counter": token_counter,
        "capacity_reserve_tokens": capacity_reserve,
        "merge_input_tokens": merge_input_tokens,
        "raw_turns": raw_turns,
        "raw_coverage_trace_ids": covered,
        "windows": windows,
    })))
}

fn is_sha256(value: &Value) -> bool {
    value.as_str().is_some_and(|t| {
        t.strip_prefix("sha256:").is_some_and(|hex| {
            hex.len() == 64
                && hex
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
    })
}

fn positive_int(value: &Value) -> Option<i64> {
    value.as_i64().filter(|_| value.is_i64() || value.is_u64())
}

fn trace_list<'v>(value: &'v Value, what: &str) -> Result<Vec<&'v str>, PlanError> {
    let ids: Option<Vec<&str>> = value.as_array().and_then(|items| {
        items
            .iter()
            .map(|i| i.as_str().filter(|s| !py::strip(s).is_empty()))
            .collect()
    });
    match ids {
        Some(ids) if !ids.is_empty() => Ok(ids),
        _ => Err(invalid(format!(
            "window {what} must be a nonempty list of nonblank strings"
        ))),
    }
}

fn contiguous(positions: &[usize]) -> bool {
    positions.windows(2).all(|w| w[1] == w[0] + 1)
}

/// One planned window rendered in session order, with every evidence ID it shows, after
/// checking the window against the session's current evidence (`render_raw_window`).
pub fn render_raw_window(
    session: &SessionView,
    window: &Value,
    token_counter: &str,
) -> Result<(String, Vec<String>), PlanError> {
    const FIELDS: [&str; 6] = [
        "window_id",
        "index",
        "core_trace_ids",
        "raw_trace_ids",
        "raw_turn_digests",
        "raw_tokens",
    ];
    let fields = window
        .as_object()
        .map(|m| m.keys().map(String::as_str).collect::<HashSet<_>>());
    if fields != Some(FIELDS.into_iter().collect()) {
        return Err(invalid(
            "window fields must exactly match the planned schema",
        ));
    }
    if !is_sha256(&window["window_id"]) {
        return Err(invalid("window_id must be a SHA-256 digest"));
    }
    let index = positive_int(&window["index"]).filter(|i| *i > 0);
    let Some(index) = index else {
        return Err(invalid("window index must be a positive integer"));
    };
    let core_ids = trace_list(&window["core_trace_ids"], "core_trace_ids")?;
    let raw_ids = trace_list(&window["raw_trace_ids"], "raw_trace_ids")?;
    if raw_ids.iter().collect::<HashSet<_>>().len() != raw_ids.len() {
        return Err(invalid("window raw_trace_ids must be unique"));
    }
    let Some(digests) = window["raw_turn_digests"].as_array() else {
        return Err(invalid("window raw_turn_digests must be a list"));
    };
    if !digests.iter().all(is_sha256) {
        return Err(invalid(
            "window raw_turn_digests must contain SHA-256 digests",
        ));
    }
    let Some(raw_tokens) = positive_int(&window["raw_tokens"]).filter(|t| *t >= 0) else {
        return Err(invalid("window raw_tokens must be a nonnegative integer"));
    };
    validate_session_evidence_ids(session)?;
    let positions: HashMap<&str, usize> = session
        .turns
        .iter()
        .enumerate()
        .map(|(i, t)| (t.trace_id.as_str(), i + 1))
        .collect();
    let turns: HashMap<&str, &TurnSpan> = session
        .turns
        .iter()
        .map(|t| (t.trace_id.as_str(), t))
        .collect();
    if core_ids.iter().collect::<HashSet<_>>().len() != core_ids.len() {
        return Err(invalid("window core_trace_ids must be unique"));
    }
    let missing: Vec<&str> = core_ids
        .iter()
        .copied()
        .filter(|id| !turns.contains_key(id))
        .collect();
    if !missing.is_empty() {
        return Err(invalid(format!(
            "window core_trace_ids reference missing trace IDs: {}",
            missing.join(", ")
        )));
    }
    let core_positions: Vec<usize> = core_ids.iter().map(|id| positions[id]).collect();
    if !core_positions.is_sorted() {
        return Err(invalid("window core_trace_ids must follow session order"));
    }
    if !contiguous(&core_positions) {
        return Err(invalid(
            "window core_trace_ids must form a contiguous session range",
        ));
    }
    let missing: Vec<&str> = raw_ids
        .iter()
        .copied()
        .filter(|id| !turns.contains_key(id))
        .collect();
    if !missing.is_empty() {
        return Err(invalid(format!(
            "window references missing trace IDs: {}",
            missing.join(", ")
        )));
    }
    let raw_positions: Vec<usize> = raw_ids.iter().map(|id| positions[id]).collect();
    if !raw_positions.is_sorted() {
        return Err(invalid("window raw_trace_ids must follow session order"));
    }
    if !contiguous(&raw_positions) {
        return Err(invalid(
            "window raw_trace_ids must form a contiguous session range",
        ));
    }
    let (first, last) = (core_positions[0], *core_positions.last().unwrap());
    let starts = [first, first.saturating_sub(1).max(1)];
    let ends = [last, (last + 1).min(session.turns.len())];
    if !starts.contains(&raw_positions[0]) || !ends.contains(raw_positions.last().unwrap()) {
        return Err(invalid(
            "window raw_trace_ids must equal the core range plus at most one neighboring turn \
             on each side",
        ));
    }
    let selected: Vec<&TurnSpan> = raw_ids.iter().map(|id| turns[id]).collect();
    let rendered: Vec<String> = selected
        .iter()
        .map(|t| render_raw_turn(t, positions[t.trace_id.as_str()]))
        .collect();
    let expected: Vec<Value> = rendered.iter().map(|r| json!(text_digest(r))).collect();
    if digests != &expected {
        return Err(invalid(
            "window raw_turn_digests do not match current session evidence",
        ));
    }
    let text = rendered.join("\n\n");
    if Some(raw_tokens as usize) != count_tokens(&text, token_counter) {
        return Err(invalid(
            "window raw_tokens do not match current session rendering",
        ));
    }
    let body = json!({
        "index": index,
        "core_trace_ids": core_ids,
        "raw_trace_ids": raw_ids,
        "raw_turn_digests": digests,
        "raw_tokens": raw_tokens,
    });
    if window["window_id"].as_str() != Some(canonical_digest(&body).as_str()) {
        return Err(invalid("window_id does not match canonical window body"));
    }
    let evidence = selected.iter().flat_map(|t| turn_evidence_ids(t)).collect();
    Ok((text, evidence))
}
