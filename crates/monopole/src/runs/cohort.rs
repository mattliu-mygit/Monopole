//! A run's immutable turn cohort (`runs/cohort.py`): the selection resolved to exact turns and
//! named by a digest of them, and the pinned turns read back from CES with any drift refused.
//! A turn's identity is its first Case ID, and the cohort pins every member Case ID.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use monopole_ces::canonical_json;
use monopole_ces::reads::{Reads, SubagentCounts};
use monopole_ces::sessions::{SessionView, TurnSpan, session_is_evaluable};
use monopole_ces::time::DateTime;
use monopole_eval::judges::review::model_family;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const SCHEMA_VERSION: i64 = 3;

/// The pinned sessions, by conversation ID in order.
pub type Sessions = BTreeMap<String, SessionView>;

fn ordered(mut turns: Vec<TurnSpan>) -> Vec<TurnSpan> {
    turns.sort_by(|a, b| {
        a.started_at
            .cmp(&b.started_at)
            .then_with(|| a.trace_id.cmp(&b.trace_id))
    });
    turns
}

/// `_session_views`: the turns grouped by session, each in time order.
fn session_views(turns: &[TurnSpan]) -> Sessions {
    let mut grouped: BTreeMap<String, Vec<TurnSpan>> = BTreeMap::new();
    for turn in turns {
        grouped
            .entry(turn.conversation_id.clone())
            .or_default()
            .push(turn.clone());
    }
    grouped
        .into_iter()
        .map(|(id, turns)| {
            let turns = ordered(turns);
            let view = SessionView {
                conversation_id: id.clone(),
                config_version: turns[0].config_version.clone(),
                git_branch: turns[0].git_branch.clone(),
                turns,
            };
            (id, view)
        })
        .collect()
}

/// `_with_inferred_agent`: a turn with no model takes the model and effort of the closest
/// earlier turn in its session, else the first later one. Turns must be in time order.
fn with_inferred_agent(turns: Vec<TurnSpan>) -> Vec<TurnSpan> {
    let mut first: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    for turn in &turns {
        if turn.model.as_deref().is_some_and(|m| !m.is_empty()) {
            first
                .entry(turn.conversation_id.clone())
                .or_insert((turn.model.clone(), turn.effort_level.clone()));
        }
    }
    let mut last: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    turns
        .into_iter()
        .map(|mut turn| {
            if turn.model.as_deref().is_some_and(|m| !m.is_empty()) {
                last.insert(
                    turn.conversation_id.clone(),
                    (turn.model.clone(), turn.effort_level.clone()),
                );
            } else if let Some((model, effort)) = last
                .get(&turn.conversation_id)
                .or_else(|| first.get(&turn.conversation_id))
            {
                turn.model = model.clone();
                turn.effort_level = effort.clone();
            }
            turn
        })
        .collect()
}

fn turn_entry(turn: &TurnSpan) -> Value {
    json!({
        "trace_id": turn.trace_id,
        "case_ids": turn.case_ids,
        "conversation_id": turn.conversation_id,
        "started_at": turn.started_at.isoformat(),
        "model": turn.model,
        "model_family": model_family(turn.model.as_deref().unwrap_or_default()),
        "effort_level": turn.effort_level,
    })
}

fn session_entries(sessions: &Sessions) -> Vec<Value> {
    sessions
        .iter()
        .map(|(id, s)| json!({"conversation_id": id, "turn_count": s.turns.len()}))
        .collect()
}

fn cohort_id(identity: &Value) -> String {
    let canonical = canonical_json::to_string(identity);
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(canonical.as_bytes()))
    )
}

/// `_build_cohort`.
fn build(turns: Vec<TurnSpan>) -> Result<Value, String> {
    if turns.is_empty() {
        return Err("selection matched no turns".into());
    }
    let turns = ordered(turns);
    let mut traces = BTreeSet::new();
    let mut cases = BTreeSet::new();
    for turn in &turns {
        if turn.trace_id.is_empty() || turn.conversation_id.is_empty() {
            return Err("cohort turns require trace and conversation IDs".into());
        }
        if turn.case_ids.first() != Some(&turn.trace_id) {
            return Err("cohort turns require their CES Case IDs".into());
        }
        if traces.contains(&turn.trace_id) || turn.case_ids.iter().any(|c| cases.contains(c)) {
            return Err("cohort turn identities must be unique".into());
        }
        traces.insert(turn.trace_id.clone());
        cases.extend(turn.case_ids.iter().cloned());
    }
    let sessions = session_entries(&session_views(&turns));
    let entries: Vec<Value> = with_inferred_agent(turns).iter().map(turn_entry).collect();
    let identity = json!({
        "schema_version": SCHEMA_VERSION,
        "turn_count": entries.len(),
        "session_count": sessions.len(),
        "turns": entries,
        "sessions": sessions,
    });
    let mut cohort = identity.clone();
    cohort["cohort_id"] = json!(cohort_id(&identity));
    cohort["pinned_at"] = json!(super::store::now());
    Ok(cohort)
}

/// `discover_turn_cohort`: the selection's sessions read without their subagents, their turns
/// inside the window, as one content-addressed cohort. `Err` is a CES failure (outer) or the
/// reason the selection can't start (inner).
pub fn discover(
    reads: &Reads,
    session_ids: &[String],
    since: Option<DateTime>,
    until: Option<DateTime>,
) -> Result<Result<Value, String>, monopole_ces::client::CesError> {
    let mut sessions: Vec<(String, Option<SessionView>)> = Vec::new();
    for sid in session_ids {
        sessions.push((sid.clone(), reads.session_turns_or_none(sid)?));
    }
    let mut filtered = Vec::new();
    for (_, session) in &sessions {
        for turn in session.iter().flat_map(|s| &s.turns) {
            if since.is_some_and(|since| turn.started_at < since)
                || until.is_some_and(|until| turn.started_at > until)
            {
                continue;
            }
            filtered.push(turn.clone());
        }
    }
    if filtered.is_empty() {
        return Ok(Err("selection matched no turns".into()));
    }
    let found: BTreeSet<&str> = filtered
        .iter()
        .map(|t| t.conversation_id.as_str())
        .collect();
    let missing: BTreeSet<&str> = session_ids
        .iter()
        .map(String::as_str)
        .filter(|sid| !found.contains(sid))
        .collect();
    if !missing.is_empty() {
        return Ok(Err(format!(
            "missing selected sessions: {}",
            missing.into_iter().collect::<Vec<_>>().join(", ")
        )));
    }
    let ineligible: BTreeSet<&str> = sessions
        .iter()
        .filter(|(_, s)| !session_is_evaluable(s.as_ref().map_or(&[][..], |s| &s.turns)))
        .map(|(sid, _)| sid.as_str())
        .collect();
    if !ineligible.is_empty() {
        return Ok(Err(format!(
            "selected sessions are not evaluable: {}",
            ineligible.into_iter().collect::<Vec<_>>().join(", ")
        )));
    }
    Ok(build(filtered))
}

fn invalid<T>(label: &str) -> Result<T, String> {
    Err(format!("invalid pinned turn cohort: {label}"))
}

fn aware_time(value: &Value, label: &str) -> Result<DateTime, String> {
    match value
        .as_str()
        .filter(|t| !t.is_empty())
        .and_then(DateTime::parse_zoned)
    {
        Some((parsed, true)) => Ok(parsed),
        _ => invalid(label),
    }
}

/// `_validated_cohort`: the stored cohort's exact shape, ordering, and digest.
fn validated(cohort: &Value) -> Result<(Vec<Value>, Vec<Value>), String> {
    const KEYS: [&str; 7] = [
        "schema_version",
        "cohort_id",
        "pinned_at",
        "turn_count",
        "session_count",
        "turns",
        "sessions",
    ];
    const TURN_KEYS: [&str; 7] = [
        "trace_id",
        "case_ids",
        "conversation_id",
        "started_at",
        "model",
        "model_family",
        "effort_level",
    ];
    let keys_are = |value: &Value, keys: &[&str]| {
        value
            .as_object()
            .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k)))
    };
    if !keys_are(cohort, &KEYS) {
        return invalid("top-level shape");
    }
    if cohort["schema_version"] != json!(SCHEMA_VERSION) {
        return invalid("schema version");
    }
    aware_time(&cohort["pinned_at"], "pinned_at")?;
    let turns = cohort["turns"].as_array().cloned().unwrap_or_default();
    let sessions = cohort["sessions"].as_array().cloned().unwrap_or_default();
    if !cohort["turns"].is_array() || turns.is_empty() {
        return invalid("turns");
    }
    if !cohort["sessions"].is_array() || sessions.is_empty() {
        return invalid("sessions");
    }
    if !count_equals(&cohort["turn_count"], turns.len()) {
        return invalid("turn count");
    }
    if !count_equals(&cohort["session_count"], sessions.len()) {
        return invalid("session count");
    }
    let mut traces = BTreeSet::new();
    let mut seen_cases = BTreeSet::new();
    let mut times: Vec<(DateTime, String)> = Vec::new();
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    for entry in &turns {
        if !keys_are(entry, &TURN_KEYS) {
            return invalid("turn metadata");
        }
        let text = |key: &str| entry[key].as_str().filter(|v| !v.is_empty());
        let (Some(trace), Some(session), Some(family)) = (
            text("trace_id"),
            text("conversation_id"),
            text("model_family"),
        ) else {
            return invalid("turn metadata");
        };
        let case_ids: Vec<&str> = entry["case_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|c| !c.is_empty())
            .collect();
        if case_ids.is_empty()
            || entry["case_ids"].as_array().map(Vec::len) != Some(case_ids.len())
            || case_ids[0] != trace
        {
            return invalid("case IDs");
        }
        let model = &entry["model"];
        if !(model.is_null() || text("model").is_some()) {
            return invalid("model");
        }
        if !(entry["effort_level"].is_null() || text("effort_level").is_some()) {
            return invalid("effort level");
        }
        if family != model_family(model.as_str().unwrap_or_default()) {
            return invalid("model family");
        }
        let unique: BTreeSet<&str> = case_ids.iter().copied().collect();
        if traces.contains(trace)
            || case_ids.iter().any(|c| seen_cases.contains(*c))
            || unique.len() != case_ids.len()
        {
            return invalid("duplicate turn identity");
        }
        traces.insert(trace.to_string());
        seen_cases.extend(case_ids.iter().map(|c| c.to_string()));
        times.push((
            aware_time(&entry["started_at"], "turn started_at")?,
            trace.to_string(),
        ));
        *counts.entry(session.to_string()).or_default() += 1;
    }
    let mut sorted = times.clone();
    sorted.sort();
    if sorted
        .iter()
        .zip(&times)
        .any(|(a, b)| a.0 != b.0 || a.1 != b.1)
    {
        return invalid("turn ordering");
    }
    let mut seen_sessions: Vec<String> = Vec::new();
    for entry in &sessions {
        let id = entry["conversation_id"].as_str().filter(|v| !v.is_empty());
        let count = match &entry["turn_count"] {
            Value::Number(n) if !n.is_f64() => n.as_i64(),
            _ => None,
        };
        let shaped = entry.as_object().is_some_and(|o| {
            o.len() == 2 && o.contains_key("conversation_id") && o.contains_key("turn_count")
        });
        match (shaped, id, count) {
            (true, Some(id), Some(count))
                if count >= 1
                    && !seen_sessions.iter().any(|s| s == id)
                    && counts.get(id) == Some(&count) =>
            {
                seen_sessions.push(id.to_string());
            }
            _ => return invalid("session metadata"),
        }
    }
    let members: BTreeSet<&String> = seen_sessions.iter().collect();
    if members != counts.keys().collect::<BTreeSet<_>>() {
        return invalid("session membership");
    }
    let mut ordered_ids = seen_sessions.clone();
    ordered_ids.sort();
    if ordered_ids != seen_sessions {
        return invalid("session ordering");
    }
    let identity = json!({
        "schema_version": cohort["schema_version"],
        "turn_count": cohort["turn_count"],
        "session_count": cohort["session_count"],
        "turns": turns,
        "sessions": sessions,
    });
    if cohort["cohort_id"] != json!(cohort_id(&identity)) {
        return invalid("cohort ID");
    }
    Ok((turns, sessions))
}

/// `hydrate_turn_cohort`: exactly the pinned turns read back from CES, in pinned order, with
/// their sessions. Turns added to a pinned session since are ignored; a pinned session or turn
/// CES no longer returns, or whose metadata changed, fails closed. With `counts`, subagents
/// carry only their type and tool-call count, all judging renders; scoring reads their calls.
pub fn hydrate(
    reads: &Reads,
    cohort: &Value,
    counts: Option<&SubagentCounts>,
) -> Result<(Vec<TurnSpan>, Sessions), String> {
    let (turn_entries, pinned_sessions) = validated(cohort)?;
    let mut live: Vec<(String, Option<SessionView>)> = Vec::new();
    for entry in &pinned_sessions {
        let sid = entry["conversation_id"].as_str().unwrap_or_default();
        let found = reads
            .session_or_none(sid, counts)
            .map_err(|error| error.to_string())?;
        live.push((sid.to_string(), found));
    }
    let gone: Vec<&str> = live
        .iter()
        .filter(|(_, s)| s.is_none())
        .map(|(sid, _)| sid.as_str())
        .collect();
    if !gone.is_empty() {
        return Err(format!(
            "Pinned turn cohort sessions are missing: {}",
            gone.join(", ")
        ));
    }
    let by_trace: HashMap<&str, &TurnSpan> = live
        .iter()
        .flat_map(|(_, s)| s.iter().flat_map(|s| &s.turns))
        .map(|t| (t.trace_id.as_str(), t))
        .collect();
    let missing: Vec<&str> = turn_entries
        .iter()
        .filter_map(|e| e["trace_id"].as_str())
        .filter(|t| !by_trace.contains_key(t))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "Pinned turn cohort is incomplete; missing trace IDs: {}",
            missing.join(", ")
        ));
    }
    let pinned: Vec<TurnSpan> = turn_entries
        .iter()
        .map(|e| (*by_trace[e["trace_id"].as_str().unwrap_or_default()]).clone())
        .collect();
    let turns = with_inferred_agent(pinned);
    let sessions = session_views(&turns);
    let ineligible: Vec<&str> = sessions
        .iter()
        .filter(|(_, s)| !session_is_evaluable(&s.turns))
        .map(|(id, _)| id.as_str())
        .collect();
    if !ineligible.is_empty() {
        return Err(format!(
            "Pinned turn cohort contains sessions that are not evaluable: {}",
            ineligible.join(", ")
        ));
    }
    let changed: Vec<&str> = turn_entries
        .iter()
        .zip(&turns)
        .filter(|(entry, turn)| turn_entry(turn) != **entry)
        .map(|(_, turn)| turn.trace_id.as_str())
        .collect();
    if !changed.is_empty() {
        return Err(format!(
            "Pinned turn cohort metadata changed for trace IDs: {}",
            changed.join(", ")
        ));
    }
    if session_entries(&sessions) != pinned_sessions {
        return Err("Pinned turn cohort session metadata changed".into());
    }
    Ok((turns, sessions))
}

/// Each cohort turn's model ID and family, for the selection warnings.
pub fn evaluated_models(cohort: &Value) -> Vec<(Option<String>, String)> {
    cohort["turns"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            (
                t["model"].as_str().map(str::to_string),
                t["model_family"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

/// Python's `count != len(...)`: a float or a boolean equal to the length matches too, and the
/// cohort ID, computed over the value as written, decides whether it was tampered with.
fn count_equals(count: &Value, len: usize) -> bool {
    match count {
        Value::Number(number) if number.is_f64() => number.as_f64() == Some(len as f64),
        Value::Number(number) => number.as_u64() == Some(len as u64),
        Value::Bool(flag) => usize::from(*flag) == len,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    /// The Python-generated corpus (scripts/golden_cohort.py): a pinned cohort and tampered
    /// copies, refused with Python's messages before any CES read.
    #[test]
    fn pinned_cohort_validation_matches_python() {
        let cases: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/cohort-golden.json")).unwrap();
        for case in cases.as_array().unwrap() {
            let found = match super::validated(&case["cohort"]) {
                Ok(_) => "ok".to_string(),
                Err(error) => error,
            };
            let name = case["name"].as_str().unwrap();
            assert_eq!(
                found,
                case["outcome"].as_str().unwrap(),
                "{name} {}",
                case["recomputed"]
            );
        }
    }
}
