//! Monopole's sessions and turns, rebuilt from the Cases weave-agent-adapter writes to CES
//! (`ces_sessions.py`, types from `models.py`).
//!
//! A session Case roots the session Trajectory S, whose member Cases each hold one user message,
//! assistant message, tool call, or compaction, and each subagent run is a child Trajectory. A
//! turn is the Cases sharing `turn_id`, ordered by `step_index`; its first Case carries the turn
//! totals and its ID is the turn's identity. Nothing here reads CES.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::canonical_json::{PRINTED, dumps};
use crate::time::DateTime;

#[derive(Clone, Debug)]
pub struct ToolSpan {
    pub span_id: String,
    pub tool_name: String,
    pub arguments: String,
    pub result: String,
    pub status_code: String,
    pub started_at: DateTime,
    pub ended_at: Option<DateTime>,
    pub exit_code: Option<i64>,
    pub permission_decision: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ChatSpan {
    pub span_id: String,
    pub model: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_creation_tokens: i64,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SubagentSpan {
    pub span_id: String,
    pub agent_type: Option<String>,
    /// None when only the subagent's type and tool-call count were read.
    pub tool_calls: Option<Vec<ToolSpan>>,
    pub tokens: Option<i64>,
    pub counted_tool_calls: i64,
}

impl SubagentSpan {
    pub fn tool_call_count(&self) -> i64 {
        match &self.tool_calls {
            Some(calls) => calls.len() as i64,
            None => self.counted_tool_calls,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpanEvent {
    pub name: String,
    pub timestamp: Option<DateTime>,
}

#[derive(Clone, Debug)]
pub struct TurnSpan {
    pub trace_id: String,
    pub conversation_id: String,
    pub started_at: DateTime,
    pub ended_at: Option<DateTime>,
    pub model: Option<String>,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub status_code: String,
    pub config_version: Option<String>,
    pub git_branch: Option<String>,
    pub effort_level: Option<String>,
    pub session_id: Option<String>,
    pub steering_count: i64,
    pub denial_count: i64,
    pub tool_error_count: i64,
    pub events: Vec<SpanEvent>,
    pub tool_calls: Vec<ToolSpan>,
    pub chat_spans: Vec<ChatSpan>,
    pub subagents: Vec<SubagentSpan>,
    pub user_input: Option<String>,
    pub assistant_output: Option<String>,
    pub trace_role: String,
    pub case_ids: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SessionView {
    pub conversation_id: String,
    pub turns: Vec<TurnSpan>,
    pub config_version: Option<String>,
    pub git_branch: Option<String>,
}

pub const AGENT_SESSION: &str = "agent_session";
const TRACE_ROLES: [&str; 5] = [
    "agent_session",
    "signal_evaluation",
    "judge_evaluation",
    "reflection_evaluation",
    "other_system",
];
const LEGACY_ROLE_PREFIXES: [(&str, &str); 3] = [
    ("## Scoring criteria", "judge_evaluation"),
    (
        "You are an expert optimization assistant.",
        "reflection_evaluation",
    ),
    (
        "You are a high recall evaluation rater for an AI agent.",
        "signal_evaluation",
    ),
];

/// Whether every turn is an agent session's (`session_is_evaluable`).
pub fn session_is_evaluable(turns: &[TurnSpan]) -> bool {
    !turns.is_empty() && turns.iter().all(|turn| turn.trace_role == AGENT_SESSION)
}

fn resolve_trace_role(explicit: &Value, user_input: Option<&str>) -> String {
    if !explicit.is_null() {
        return match explicit.as_str() {
            Some(role) if TRACE_ROLES.contains(&role) => role.to_string(),
            _ => "other_system".to_string(),
        };
    }
    if let Some(text) = user_input {
        for (prefix, role) in LEGACY_ROLE_PREFIXES {
            if text.starts_with(prefix) {
                return role.to_string();
            }
        }
    }
    AGENT_SESSION.to_string()
}

/// An integer field, or 0 for anything else (booleans included), as `_int`.
fn int(value: &Value) -> i64 {
    value.as_i64().unwrap_or(0)
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string)
}

fn time(value: &Value) -> Option<DateTime> {
    value.as_str().and_then(DateTime::parse)
}

/// Python's truthiness for a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// `a or b or c`: the first truthy value, else the last.
fn or_chain<'a>(values: &[&'a Value]) -> &'a Value {
    values
        .iter()
        .copied()
        .find(|value| truthy(value))
        .unwrap_or(values[values.len() - 1])
}

fn input(case: &Value) -> &Value {
    let found = &case["input"];
    if found.is_object() {
        found
    } else {
        &Value::Null
    }
}

fn output(case: &Value) -> &Value {
    let found = &case["output"];
    if truthy(found) { found } else { &Value::Null }
}

fn case_id(case: &Value) -> String {
    case["case_id"].as_str().unwrap_or_default().to_string()
}

/// A reply or tool call whose Case ID is also its turn's ID gets a suffix, so every evidence ID
/// stays unique.
fn span_id(case_id: &str, turn_id: Option<&str>) -> String {
    if Some(case_id) == turn_id {
        format!("{case_id}/span")
    } else {
        case_id.to_string()
    }
}

fn tool_span(case: &Value, turn_id: Option<&str>) -> ToolSpan {
    let (case_in, out) = (input(case), output(case));
    let arguments = &case_in["arguments"];
    let error = &out["error"];
    let status = &out["status"];
    ToolSpan {
        span_id: span_id(&case_id(case), turn_id),
        tool_name: or_chain(&[&case_in["tool_name"], &json!("")])
            .as_str()
            .unwrap_or_default()
            .to_string(),
        arguments: if arguments.is_null() {
            String::new()
        } else {
            dumps(arguments, &PRINTED)
        },
        result: match or_chain(&[&out["output"], error, &json!("")]) {
            Value::String(text) => text.clone(),
            other => dumps(other, &PRINTED),
        },
        status_code: if !error.is_null() || status == "failed" {
            "ERROR"
        } else if status == "completed" {
            "OK"
        } else {
            "UNSET"
        }
        .to_string(),
        started_at: time(&case_in["started_at"]).unwrap_or_else(DateTime::now),
        ended_at: time(&case_in["ended_at"]),
        exit_code: out["exit_code"].as_i64(),
        permission_decision: text(&out["permission_decision"]),
    }
}

/// Whether a Case is a step of a turn: it has a turn ID and isn't the session Case.
fn is_turn_case(case: &Value) -> bool {
    let case_in = input(case);
    truthy(&case_in["turn_id"]) && case_in["kind"] != "session"
}

/// A turn whose fields its first Case holds, with the rest left empty.
fn turn_from_first(
    trajectory_id: &str,
    first_case: &Value,
    user_input: Option<String>,
) -> TurnSpan {
    let (first, totals) = (input(first_case), output(first_case));
    let trace_role = resolve_trace_role(&first["trace_role"], user_input.as_deref());
    TurnSpan {
        trace_id: case_id(first_case),
        conversation_id: trajectory_id.to_string(),
        started_at: DateTime::now(),
        ended_at: None,
        model: text(&first["model"]),
        input_tokens: int(&totals["turn_input_tokens"]),
        output_tokens: int(&totals["turn_output_tokens"]),
        cache_read_tokens: int(&totals["turn_cache_read_tokens"]),
        status_code: match totals["turn_status"].as_str() {
            Some("completed") => "OK",
            Some("aborted") => "ERROR",
            _ => "UNSET",
        }
        .to_string(),
        config_version: text(&first["config_version"]),
        git_branch: text(&first["git_branch"]),
        effort_level: text(&first["effort"]),
        session_id: text(&first["session_id"]),
        steering_count: int(&totals["turn_steering_count"]),
        denial_count: int(&totals["turn_denial_count"]),
        tool_error_count: int(&totals["turn_tool_error_count"]),
        events: Vec::new(),
        tool_calls: Vec::new(),
        chat_spans: Vec::new(),
        subagents: Vec::new(),
        user_input,
        assistant_output: None,
        trace_role,
        case_ids: vec![case_id(first_case)],
    }
}

fn subagent_span(child: &str, cases: &[Value]) -> SubagentSpan {
    SubagentSpan {
        span_id: child.to_string(),
        agent_type: cases
            .first()
            .and_then(|case| text(&input(case)["agent_id"])),
        tool_calls: Some(
            cases
                .iter()
                .filter(|case| input(case)["kind"] == "tool_call")
                .map(|case| tool_span(case, None))
                .collect(),
        ),
        tokens: Some(
            cases
                .iter()
                .map(|case| {
                    int(&output(case)["turn_input_tokens"])
                        + int(&output(case)["turn_output_tokens"])
                })
                .sum(),
        ),
        counted_tool_calls: 0,
    }
}

/// Each subagent Trajectory's type and tool-call count without reading its Cases
/// (`SubagentIndex`): only for a subagent nothing about is in doubt.
pub struct SubagentIndex {
    agents: HashMap<String, (String, String)>,
    cases: HashMap<(String, String), Map<String, Value>>,
}

static SUBAGENT_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\S+ subagent (\S+)$").expect("a valid pattern"));

impl SubagentIndex {
    /// `trajectories` is the Dataset's Trajectory listing by ID; `cases` counts Cases by
    /// (session Trajectory, agent ID) and kind.
    pub fn new(
        trajectories: &HashMap<String, Value>,
        cases: HashMap<(String, String), Map<String, Value>>,
    ) -> SubagentIndex {
        let parents: HashSet<&str> = trajectories
            .values()
            .filter_map(|t| t["parent_trajectory_id"].as_str())
            .collect();
        let session_of = |tid: &str| -> Option<String> {
            let mut seen = HashSet::new();
            let mut current = trajectories.get(tid);
            while let Some(trajectory) = current {
                let Some(parent) = trajectory["parent_trajectory_id"]
                    .as_str()
                    .filter(|p| !p.is_empty())
                else {
                    break;
                };
                let id = trajectory["trajectory_id"].as_str().unwrap_or_default();
                if !seen.insert(id.to_string()) {
                    return None;
                }
                current = trajectories.get(parent);
            }
            let found = current?["trajectory_id"].as_str()?.to_string();
            (found != tid).then_some(found)
        };
        let mut agents = HashMap::new();
        for (tid, trajectory) in trajectories {
            let name = trajectory["name"].as_str().unwrap_or_default();
            if let (Some(found), Some(session)) = (SUBAGENT_NAME.captures(name), session_of(tid)) {
                agents.insert(tid.clone(), (session, found[1].to_string()));
            }
        }
        let mut repeated: HashMap<&(String, String), usize> = HashMap::new();
        for key in agents.values() {
            *repeated.entry(key).or_default() += 1;
        }
        let agents = agents
            .iter()
            .filter(|(tid, key)| repeated[key] == 1 && !parents.contains(tid.as_str()))
            .map(|(tid, key)| (tid.clone(), key.clone()))
            .collect();
        SubagentIndex { agents, cases }
    }

    pub fn span(&self, session_id: &str, child: &str) -> Option<SubagentSpan> {
        let key = self.agents.get(child)?;
        if key.0 != session_id {
            return None;
        }
        let kinds = self.cases.get(key).filter(|kinds| !kinds.is_empty())?;
        Some(SubagentSpan {
            span_id: child.to_string(),
            agent_type: Some(key.1.clone()),
            tool_calls: None,
            tokens: None,
            counted_tool_calls: kinds.get("tool_call").map_or(0, int),
        })
    }
}

/// Which subagent Trajectories each Case launched, indexed once per session read.
struct SubagentTree<'a> {
    children: &'a [(String, Vec<Value>)],
    spans: &'a HashMap<String, SubagentSpan>,
    position: HashMap<&'a str, usize>,
    launches: HashMap<String, Vec<(String, String)>>,
}

impl<'a> SubagentTree<'a> {
    fn new(
        session_id: &str,
        cases: &'a [Value],
        children: &'a [(String, Vec<Value>)],
        spans: &'a HashMap<String, SubagentSpan>,
    ) -> Self {
        let position: HashMap<&str, usize> = children
            .iter()
            .enumerate()
            .map(|(index, (child, _))| (child.as_str(), index))
            .collect();
        let mut owner: HashMap<String, &str> = HashMap::new();
        for (child, child_cases) in children {
            for case in child_cases {
                owner.insert(case_id(case), child);
            }
        }
        // Python's dict comprehension: the last launch of a child wins, kept at its first place.
        let mut launched: Vec<(String, String)> = Vec::new();
        let all = cases.iter().chain(
            children
                .iter()
                .flat_map(|(_, child_cases)| child_cases.iter()),
        );
        for case in all {
            for child in case["child_trajectory_ids"]
                .as_array()
                .into_iter()
                .flatten()
            {
                let Some(child) = child.as_str() else {
                    continue;
                };
                if !position.contains_key(child) {
                    continue;
                }
                match launched.iter_mut().find(|(known, _)| known == child) {
                    Some(entry) => entry.1 = case_id(case),
                    None => launched.push((child.to_string(), case_id(case))),
                }
            }
        }
        let mut launches: HashMap<String, Vec<(String, String)>> = HashMap::new();
        for (child, case) in launched {
            let parent = owner.get(&case).copied().unwrap_or(session_id).to_string();
            launches.entry(parent).or_default().push((case, child));
        }
        SubagentTree {
            children,
            spans,
            position,
            launches,
        }
    }

    /// Each Case of this Trajectory that launched subagents, with every subagent below it.
    fn below(&self, trajectory_id: &str) -> HashMap<String, Vec<String>> {
        let mut attached: HashMap<String, Vec<String>> = HashMap::new();
        let mut seen: HashSet<String> = HashSet::from([trajectory_id.to_string()]);
        for (case, child) in self.launches.get(trajectory_id).into_iter().flatten() {
            let mut stack = vec![child.clone()];
            while let Some(current) = stack.pop() {
                if !seen.insert(current.clone()) {
                    continue;
                }
                attached
                    .entry(case.clone())
                    .or_default()
                    .push(current.clone());
                stack.extend(
                    self.launches
                        .get(&current)
                        .into_iter()
                        .flatten()
                        .map(|(_, kid)| kid.clone()),
                );
            }
        }
        for subagents in attached.values_mut() {
            subagents.sort_by_key(|child| self.position[child.as_str()]);
        }
        attached
    }

    fn cases_of(&self, child: &str) -> &[Value] {
        self.children
            .iter()
            .find(|(known, _)| known == child)
            .map(|(_, cases)| cases.as_slice())
            .unwrap_or_default()
    }
}

/// Rebuild Monopole's turns from S's Cases and its subagents' Cases (`session_view`).
/// `children` lists each subagent Trajectory's Cases in read order; a subagent in `spans`
/// wasn't read and takes that span instead.
pub fn session_view(
    trajectory_id: &str,
    cases: &[Value],
    children: &[(String, Vec<Value>)],
    spans: &HashMap<String, SubagentSpan>,
) -> SessionView {
    let tree = SubagentTree::new(trajectory_id, cases, children, spans);
    view(trajectory_id, cases, &tree)
}

/// S's view, and each subagent Trajectory below S as its own view with its own subagents
/// (`session_tree`), for scoring.
pub fn session_tree(
    trajectory_id: &str,
    cases: &[Value],
    children: &[(String, Vec<Value>)],
) -> (SessionView, Vec<SessionView>) {
    let spans = HashMap::new();
    let tree = SubagentTree::new(trajectory_id, cases, children, &spans);
    let session = view(trajectory_id, cases, &tree);
    let below = children
        .iter()
        .map(|(child, child_cases)| view(child, child_cases, &tree))
        .collect();
    (session, below)
}

fn view(trajectory_id: &str, cases: &[Value], tree: &SubagentTree) -> SessionView {
    let mut members: Vec<&Value> = cases.iter().filter(|case| is_turn_case(case)).collect();
    members.sort_by_key(|case| {
        (
            int(&input(case)["turn_index"]),
            int(&input(case)["step_index"]),
        )
    });
    let mut turns: Vec<(String, Vec<&Value>)> = Vec::new();
    for case in members {
        let turn_id = dumps(&input(case)["turn_id"], &PRINTED);
        match turns.iter_mut().find(|(known, _)| *known == turn_id) {
            Some((_, steps)) => steps.push(case),
            None => turns.push((turn_id, vec![case])),
        }
    }
    let attached = tree.below(trajectory_id);
    let mut built = Vec::new();
    for (_, steps) in turns {
        let first_id = case_id(steps[0]);
        let first = input(steps[0]);
        let kind = |case: &Value, name: &str| input(case)["kind"] == name;
        let user_input = steps
            .iter()
            .filter(|case| kind(case, "user_message"))
            .map(|case| &input(case)["text"])
            .find(|text| truthy(text))
            .and_then(text);
        let assistant_output = steps
            .iter()
            .rev()
            .filter(|case| kind(case, "assistant_message"))
            .map(|case| &output(case)["text"])
            .find(|text| truthy(text))
            .and_then(text);
        let stamps: Vec<DateTime> = steps
            .iter()
            .flat_map(|case| {
                [
                    time(&input(case)["started_at"]),
                    time(&input(case)["ended_at"]),
                ]
            })
            .flatten()
            .collect();
        let mut launched: Vec<&String> = Vec::new();
        for case in &steps {
            for child in attached.get(&case_id(case)).into_iter().flatten() {
                if !launched.contains(&child) {
                    launched.push(child);
                }
            }
        }
        launched.sort_by_key(|child| tree.position[child.as_str()]);
        let mut turn = turn_from_first(trajectory_id, steps[0], user_input);
        // Python's min and max keep the first of equal instants.
        turn.started_at = stamps
            .iter()
            .copied()
            .reduce(|kept, next| if next < kept { next } else { kept })
            .unwrap_or_else(DateTime::now);
        turn.ended_at = stamps
            .iter()
            .copied()
            .reduce(|kept, next| if next > kept { next } else { kept });
        turn.events = steps
            .iter()
            .filter(|case| kind(case, "compaction"))
            .map(|case| SpanEvent {
                name: "compaction".into(),
                timestamp: time(&input(case)["started_at"]),
            })
            .collect();
        turn.tool_calls = steps
            .iter()
            .filter(|case| kind(case, "tool_call"))
            .map(|case| tool_span(case, Some(&first_id)))
            .collect();
        turn.chat_spans = steps
            .iter()
            .filter(|case| kind(case, "assistant_message"))
            .map(|case| {
                let out = output(case);
                ChatSpan {
                    span_id: span_id(&case_id(case), Some(&first_id)),
                    model: or_chain(&[&first["model"], &json!("")])
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                    input_tokens: int(&out["input_tokens"]),
                    output_tokens: int(&out["output_tokens"]),
                    cache_read_tokens: int(&out["cache_read_tokens"]),
                    cache_creation_tokens: int(&out["cache_write_tokens"]),
                    finish_reason: text(&out["finish_reason"]),
                }
            })
            .collect();
        turn.subagents = launched
            .iter()
            .map(|child| {
                tree.spans
                    .get(child.as_str())
                    .cloned()
                    .unwrap_or_else(|| subagent_span(child, tree.cases_of(child)))
            })
            .collect();
        turn.assistant_output = assistant_output;
        turn.case_ids = steps.iter().map(|case| case_id(case)).collect();
        built.push(turn);
    }
    SessionView {
        conversation_id: trajectory_id.to_string(),
        config_version: built.first().and_then(|turn| turn.config_version.clone()),
        git_branch: built.first().and_then(|turn| turn.git_branch.clone()),
        turns: built,
    }
}

/// The subagent Trajectories these Cases launched, in launch order.
pub fn child_ids(cases: &[Value]) -> Vec<String> {
    cases
        .iter()
        .flat_map(|case| {
            case["child_trajectory_ids"]
                .as_array()
                .into_iter()
                .flatten()
        })
        .filter_map(|child| child.as_str().map(str::to_string))
        .collect()
}

/// A session's own turns, in order, from their rows, each the turn's first Case
/// (`turns_from_rows`). Subagent turns carry an agent ID and are left out.
pub fn turns_from_rows(trajectory_id: &str, rows: &[Value]) -> Vec<TurnSpan> {
    let mut own: Vec<&Value> = rows
        .iter()
        .filter(|row| is_turn_case(row) && input(row)["agent_id"].is_null())
        .collect();
    own.sort_by_key(|row| int(&input(row)["turn_index"]));
    own.into_iter()
        .map(|row| {
            let (first, totals) = (input(row), output(row));
            let started = time(&first["started_at"]).unwrap_or_else(DateTime::now);
            let user_input = if first["kind"] == "user_message" {
                text(&first["text"])
            } else {
                None
            };
            let mut turn = turn_from_first(trajectory_id, row, user_input);
            turn.started_at = started;
            let duration = &totals["turn_duration_ms"];
            turn.ended_at = duration
                .as_f64()
                .filter(|_| duration.is_number())
                .map(|ms| started.plus_micros((ms * 1000.0).round_ties_even() as i64));
            turn
        })
        .collect()
}

fn iso(value: &Option<DateTime>) -> Value {
    value.map_or(Value::Null, |value| json!(value.isoformat()))
}

fn tool_json(tool: &ToolSpan) -> Value {
    json!({
        "span_id": tool.span_id, "tool_name": tool.tool_name, "arguments": tool.arguments,
        "result": tool.result, "status_code": tool.status_code,
        "started_at": tool.started_at.isoformat(), "ended_at": iso(&tool.ended_at),
        "exit_code": tool.exit_code, "permission_decision": tool.permission_decision,
    })
}

/// The turn as `dataclasses.asdict` holds it, with datetimes as `isoformat()`, for comparing
/// with Python.
pub fn turn_json(turn: &TurnSpan) -> Value {
    json!({
        "trace_id": turn.trace_id,
        "conversation_id": turn.conversation_id,
        "started_at": turn.started_at.isoformat(),
        "ended_at": iso(&turn.ended_at),
        "model": turn.model,
        "input_tokens": turn.input_tokens,
        "output_tokens": turn.output_tokens,
        "cache_read_tokens": turn.cache_read_tokens,
        "status_code": turn.status_code,
        "config_version": turn.config_version,
        "git_branch": turn.git_branch,
        "effort_level": turn.effort_level,
        "session_id": turn.session_id,
        "steering_count": turn.steering_count,
        "denial_count": turn.denial_count,
        "tool_error_count": turn.tool_error_count,
        "events": turn.events.iter().map(|event| json!({"name": event.name, "timestamp": iso(&event.timestamp)})).collect::<Vec<_>>(),
        "tool_calls": turn.tool_calls.iter().map(tool_json).collect::<Vec<_>>(),
        "chat_spans": turn.chat_spans.iter().map(|chat| json!({
            "span_id": chat.span_id, "model": chat.model, "input_tokens": chat.input_tokens,
            "output_tokens": chat.output_tokens, "cache_read_tokens": chat.cache_read_tokens,
            "cache_creation_tokens": chat.cache_creation_tokens, "finish_reason": chat.finish_reason,
        })).collect::<Vec<_>>(),
        "subagents": turn.subagents.iter().map(|sub| json!({
            "span_id": sub.span_id, "agent_type": sub.agent_type,
            "tool_calls": sub.tool_calls.as_ref().map(|calls| calls.iter().map(tool_json).collect::<Vec<_>>()),
            "tokens": sub.tokens, "counted_tool_calls": sub.counted_tool_calls,
        })).collect::<Vec<_>>(),
        "user_input": turn.user_input,
        "assistant_output": turn.assistant_output,
        "trace_role": turn.trace_role,
        "case_ids": turn.case_ids,
    })
}
