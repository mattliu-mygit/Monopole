//! Efficiency scorers (`scorers/efficiency.py`): error loops (three or more similar, mostly
//! failing calls of one tool in a row) and repeated reads of an unchanged file, as waste.

use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::{SessionView, ToolSpan, TurnSpan};
use monopole_ces::time::DateTime;
use serde_json::{Map, Value, json};

use super::py;
use crate::difflib::ratio;
use crate::patterns::round_to;
use crate::stats::py_sum;

pub struct ErrorLoop {
    pub tool_name: String,
    pub attempt_count: usize,
    pub similarity: f64,
    pub all_failed: bool,
}

pub fn detect_error_loops(calls: &[&ToolSpan]) -> Vec<ErrorLoop> {
    let mut groups: Vec<Vec<&ToolSpan>> = Vec::new();
    for call in calls {
        match groups.last_mut() {
            Some(group) if group[0].tool_name == call.tool_name => group.push(call),
            _ => groups.push(vec![call]),
        }
    }
    let mut loops = Vec::new();
    for group in groups {
        if group.len() < 3 {
            continue;
        }
        let sims: Vec<f64> = group[1..]
            .iter()
            .map(|call| ratio(&group[0].arguments, &call.arguments))
            .collect();
        let average = py_sum(sims.iter().copied()) / sims.len() as f64;
        if average < 0.5 {
            continue;
        }
        let failed = group.iter().filter(|t| t.status_code == "ERROR").count();
        if (failed as f64) / (group.len() as f64) < 0.6 {
            continue;
        }
        loops.push(ErrorLoop {
            tool_name: group[0].tool_name.clone(),
            attempt_count: group.len(),
            similarity: average,
            all_failed: failed == group.len(),
        });
    }
    loops
}

/// A path as a Python dict key: equal numbers and booleans are one key.
#[derive(PartialEq)]
enum Key {
    Text(String),
    Number(f64),
}

fn key(path: &Value) -> Result<Key, String> {
    match path {
        Value::String(text) => Ok(Key::Text(text.clone())),
        Value::Bool(b) => Ok(Key::Number(f64::from(u8::from(*b)))),
        Value::Number(n) => Ok(Key::Number(n.as_f64().unwrap_or_default())),
        other => Err(format!("unhashable type: '{}'", py::type_name(other))),
    }
}

/// `args.get("file_path") or args.get("path")`; None when the arguments aren't JSON.
fn extract_path(arguments: &str) -> Result<Option<Value>, String> {
    let Some(args) = py::loads(arguments) else {
        return Ok(None);
    };
    let Value::Object(args) = args else {
        return Err(format!(
            "'{}' object has no attribute 'get'",
            py::type_name(&args)
        ));
    };
    let first = args.get("file_path").cloned().unwrap_or(Value::Null);
    Ok(Some(if py::truthy(&first) {
        first
    } else {
        args.get("path").cloned().unwrap_or(Value::Null)
    }))
}

pub fn detect_repeated_reads(
    calls: &[&ToolSpan],
    compactions: &[DateTime],
) -> Result<Vec<(Value, usize)>, String> {
    let mut times: Vec<DateTime> = compactions.to_vec();
    let mut reads: Vec<(Key, Value, usize)> = Vec::new();
    let mut writes: Vec<Key> = Vec::new();
    for call in calls {
        if let Some(at) = times.iter().find(|ct| call.started_at >= **ct).copied() {
            reads.clear();
            writes.clear();
            times.retain(|t| *t > at);
        }
        let read = call.tool_name == "Read";
        if !read && call.tool_name != "Edit" && call.tool_name != "Write" {
            continue;
        }
        let path = extract_path(&call.arguments)?.unwrap_or(Value::Null);
        if !py::truthy(&path) {
            continue;
        }
        let k = key(&path)?;
        if read {
            if !writes.contains(&k) {
                match reads.iter_mut().find(|(known, _, _)| *known == k) {
                    Some(entry) => entry.2 += 1,
                    None => reads.push((k, path, 1)),
                }
            } else {
                writes.retain(|w| *w != key(&path).unwrap());
            }
        } else {
            reads.retain(|(known, _, _)| *known != k);
            if !writes.contains(&k) {
                writes.push(k);
            }
        }
    }
    Ok(reads
        .into_iter()
        .filter(|(_, _, count)| *count >= 2)
        .map(|(_, path, count)| (path, count))
        .collect())
}

fn token_efficiency(turn: &TurnSpan) -> f64 {
    if turn.input_tokens == 0 {
        return 0.0;
    }
    round_to(turn.output_tokens as f64 / turn.input_tokens as f64, 4)
}

pub fn score_turn_efficiency(turn: &TurnSpan) -> Result<Score, String> {
    let compactions: Vec<DateTime> = turn
        .events
        .iter()
        .filter(|e| e.name == "compaction")
        .filter_map(|e| e.timestamp)
        .collect();
    let own: Vec<&ToolSpan> = turn.tool_calls.iter().collect();
    let mut loops = detect_error_loops(&own);
    let mut repeats = detect_repeated_reads(&own, &compactions)?;
    for sub in &turn.subagents {
        let calls: Vec<&ToolSpan> = sub.tool_calls.iter().flatten().collect();
        loops.extend(detect_error_loops(&calls));
        repeats.extend(detect_repeated_reads(&calls, &[])?);
    }
    let all = super::outcome::turn_calls(turn).len();
    let loop_waste: usize = loops.iter().map(|l| l.attempt_count - 1).sum();
    let repeat_waste: usize = repeats.iter().map(|(_, count)| count - 1).sum();
    let waste_ratio = ((loop_waste + repeat_waste) as f64 / all.max(1) as f64).min(1.0);
    let mut tags = Vec::new();
    let mut parts = Vec::new();
    if !loops.is_empty() {
        tags.push("error_loop".to_string());
        parts.push(format!("{} error loop(s)", loops.len()));
    }
    if !repeats.is_empty() {
        tags.push("repeated_reads".to_string());
        parts.push(format!("{} repeated read(s)", repeats.len()));
    }
    if tags.is_empty() {
        tags.push("efficient".into());
    }
    let reason = if parts.is_empty() {
        "no waste detected".to_string()
    } else {
        parts.join("; ")
    };
    let mut meta = Map::new();
    meta.insert(
        "error_loops".into(),
        loops
            .iter()
            .map(|l| {
                json!({
                    "tool_name": l.tool_name,
                    "attempt_count": l.attempt_count,
                    "similarity": round_to(l.similarity, 2),
                    "all_failed": l.all_failed,
                })
            })
            .collect(),
    );
    meta.insert(
        "repeated_reads".into(),
        repeats
            .iter()
            .map(|(path, count)| json!({"path": path, "count": count}))
            .collect(),
    );
    meta.insert("waste_ratio".into(), json!(round_to(waste_ratio, 3)));
    meta.insert("tool_call_count".into(), json!(all));
    meta.insert("token_efficiency".into(), json!(token_efficiency(turn)));
    Ok(Score {
        scorer: "efficiency".into(),
        value: ScoreValue::Number(round_to(1.0 - waste_ratio, 3)),
        tags,
        metadata: meta,
        granularity: "turn",
        confidence: Some(0.9),
        reason,
        version: "v1",
    })
}

pub fn score_session_efficiency(session: &SessionView) -> Result<Score, String> {
    let turn_scores = session
        .turns
        .iter()
        .map(score_turn_efficiency)
        .collect::<Result<Vec<_>, _>>()?;
    let value = |s: &Score| match s.value {
        ScoreValue::Number(n) => n,
        _ => unreachable!(),
    };
    let average = if turn_scores.is_empty() {
        1.0
    } else {
        py_sum(turn_scores.iter().map(value)) / turn_scores.len() as f64
    };
    let length = |s: &Score, field: &str| s.metadata[field].as_array().map_or(0, Vec::len);
    let loops: usize = turn_scores.iter().map(|s| length(s, "error_loops")).sum();
    let repeats: usize = turn_scores
        .iter()
        .map(|s| length(s, "repeated_reads"))
        .sum();
    let mut tags = Vec::new();
    let mut parts = Vec::new();
    if loops > 0 {
        tags.push("has_error_loops".to_string());
        parts.push(format!("{loops} error loop(s)"));
    }
    if repeats > 0 {
        tags.push("has_repeated_reads".to_string());
        parts.push(format!("{repeats} repeated read(s)"));
    }
    if tags.is_empty() {
        tags.push("efficient_session".into());
    }
    let summary = if parts.is_empty() {
        "no waste detected".to_string()
    } else {
        parts.join("; ")
    };
    let mut meta = Map::new();
    meta.insert("total_error_loops".into(), json!(loops));
    meta.insert("total_repeated_reads".into(), json!(repeats));
    meta.insert("turn_count".into(), json!(session.turns.len()));
    meta.insert("avg_turn_efficiency".into(), json!(round_to(average, 3)));
    Ok(Score {
        scorer: "efficiency.session".into(),
        value: ScoreValue::Number(round_to(average, 3)),
        tags,
        metadata: meta,
        granularity: "session",
        confidence: Some(0.85),
        reason: format!("{} turns, {summary}", session.turns.len()),
        version: "v1",
    })
}
