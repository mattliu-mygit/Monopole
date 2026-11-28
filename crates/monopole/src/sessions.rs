//! The `sessions` and `session-estimates` actions, which New run reads: the sessions a run can
//! choose, newest first, with low turn Scores as signal evidence, and each chosen session's
//! judging token estimates (`routes/inspection.py`, `plugin/newrun.py`). They read CES directly.

use monopole_ces::reads::{ByTrajectory, SubagentCounts};
use monopole_ces::sessions::{TurnSpan, session_is_evaluable, turns_from_rows};
use monopole_ces::time::DateTime;
use monopole_eval::render::render_raw_turn;
use monopole_eval::tokens::{TOKEN_COUNTERS, count_tokens};
use serde_json::{Map, Value, json};

use crate::cards::DETAIL_LIMIT;
use crate::ces::with_ces;
use crate::failure::{Result, refused};
use crate::run_view::{printed_bytes, shorten};

/// The scan reads at most this many times `limit` sessions, so one list's CES reads stay bounded.
const SESSION_SCAN_FACTOR: usize = 3;
/// The most sessions one estimates request may name: the list's own limit.
const ESTIMATE_REQUEST_LIMIT: usize = 100;
const SIGNAL_THRESHOLD: f64 = 0.5;
/// The most `sessions` prints, well under the 8 MiB Prompting Time passes a page.
const SESSIONS_BYTES: usize = 1_000_000;
/// The most signal evidence each session keeps, from most to least, while fitting.
const EVIDENCE_LIMITS: [usize; 4] = [1_000, 32, 8, 0];
const FEEDBACK_PREFIX: &str = "weave_agent_signals.";

/// The list window (`parse_selection_bounds`): an IANA time zone must exist, and each bound
/// must be an ISO 8601 time with an offset.
pub fn selection_bounds(
    since: Option<&str>,
    until: Option<&str>,
    timezone: Option<&str>,
) -> Result<(Option<DateTime>, Option<DateTime>)> {
    if let Some(name) = timezone
        && jiff::tz::TimeZone::get(name).is_err()
    {
        return Err(refused(format!("Unknown IANA timezone: {name}")));
    }
    let parse = |value: Option<&str>| -> Result<Option<DateTime>> {
        let Some(value) = value.filter(|v| !v.trim().is_empty()) else {
            return Ok(None);
        };
        match DateTime::parse_zoned(value) {
            None => Err(refused(format!("Cannot parse datetime: {value}"))),
            Some((_, false)) => Err(refused(
                "Selection boundaries must include a timezone offset",
            )),
            Some((parsed, true)) => Ok(Some(parsed)),
        }
    };
    let (since, until) = (parse(since)?, parse(until)?);
    if let (Some(since), Some(until)) = (since, until)
        && since > until
    {
        return Err(refused("since must not be after until"));
    }
    Ok((since, until))
}

fn session_summary(conversation_id: &str, turns: &[TurnSpan]) -> Map<String, Value> {
    let mut ordered: Vec<&TurnSpan> = turns.iter().collect();
    ordered.sort_by(|a, b| (a.started_at, &a.trace_id).cmp(&(b.started_at, &b.trace_id)));
    let (first, last) = (ordered[0], ordered[ordered.len() - 1]);
    let mut models: Vec<&str> = ordered
        .iter()
        .filter_map(|t| t.model.as_deref().filter(|m| !m.is_empty()))
        .collect();
    models.sort();
    models.dedup();
    let model = match models.len() {
        0 => Value::Null,
        _ => json!(models.join(", ")),
    };
    let mut summary = Map::new();
    summary.insert("conversation_id".into(), json!(conversation_id));
    summary.insert("session_id".into(), json!(first.session_id));
    summary.insert("turn_count".into(), json!(ordered.len()));
    summary.insert("started_at".into(), json!(first.started_at.isoformat()));
    summary.insert(
        "ended_at".into(),
        last.ended_at.map_or(Value::Null, |t| json!(t.isoformat())),
    );
    summary.insert("last_activity".into(), json!(last.started_at.isoformat()));
    summary.insert("model".into(), model);
    summary.insert("effort_level".into(), json!(first.effort_level));
    summary.insert("config_version".into(), json!(first.config_version));
    summary.insert("git_branch".into(), json!(first.git_branch));
    summary.insert(
        "total_tokens".into(),
        json!(
            ordered
                .iter()
                .map(|t| t.input_tokens + t.output_tokens)
                .sum::<i64>()
        ),
    );
    summary.insert("input_preview".into(), json!(first.user_input));
    summary
}

/// Turn Scores at or below the threshold that carry a reason, in turn order.
fn signal_evidence(turns: &[TurnSpan], records: &[Value]) -> Vec<Value> {
    let mut evidence = Vec::new();
    for turn in turns {
        for record in records
            .iter()
            .filter(|r| r["target_id"] == turn.trace_id.as_str())
        {
            let payload = &record["payload"];
            let (Some(rating), reason) = (payload["rating"].as_f64(), &payload["reason"]) else {
                continue;
            };
            let reason_given = match reason {
                Value::Null => false,
                Value::String(text) => !text.is_empty(),
                Value::Bool(b) => *b,
                Value::Number(n) => n.as_f64() != Some(0.0),
                Value::Array(a) => !a.is_empty(),
                Value::Object(o) => !o.is_empty(),
            };
            if rating > SIGNAL_THRESHOLD || !reason_given {
                continue;
            }
            let version = match &payload["scorer_version"] {
                Value::String(text) if !text.is_empty() => json!(text),
                Value::Null | Value::String(_) => json!("v1"),
                other => other.clone(),
            };
            let signal = record["feedback_type"].as_str().unwrap_or_default();
            evidence.push(json!({
                "signal": signal.strip_prefix(FEEDBACK_PREFIX).unwrap_or(signal),
                "version": version,
                "rating": rating,
                "reason": reason,
                "turn_id": turn.trace_id,
                "turn_started_at": turn.started_at.isoformat(),
            }));
        }
    }
    let key = |item: &Value| {
        ["turn_started_at", "signal", "version", "turn_id"]
            .map(|k| item[k].as_str().unwrap_or_default().to_string())
    };
    evidence.sort_by_key(key);
    evidence
}

/// The newest sessions with an evaluable turn in the window, at most `limit` (`build_listing`).
pub fn listing(since: Option<DateTime>, until: Option<DateTime>, limit: usize) -> Result<Value> {
    with_ces(|connection| {
        let reads = connection.reads();
        let scan = limit * SESSION_SCAN_FACTOR;
        let (scanned, complete) = reads.recent_turn_rows(since, until, Some(scan), None)?;
        let session_ids: Vec<String> = scanned.iter().map(|(s, _)| s.clone()).collect();
        let mut visible: Vec<(Map<String, Value>, Vec<TurnSpan>)> = Vec::new();
        let mut visible_rows: ByTrajectory = Vec::new();
        let mut read = 0;
        while read < session_ids.len() && visible.len() < limit {
            let end = (read + limit - visible.len()).min(session_ids.len());
            let batch = &session_ids[read..end];
            read = end;
            let batch_rows: ByTrajectory = if complete {
                scanned
                    .iter()
                    .filter(|(s, _)| batch.contains(s))
                    .cloned()
                    .collect()
            } else {
                reads.session_turn_rows(batch, None)?
            };
            for (sid, rows) in batch_rows {
                let turns = turns_from_rows(&sid, &rows);
                if !session_is_evaluable(&turns) {
                    continue;
                }
                let in_window: Vec<TurnSpan> = turns
                    .into_iter()
                    .filter(|t| {
                        since.is_none_or(|s| t.started_at >= s)
                            && until.is_none_or(|u| t.started_at <= u)
                    })
                    .collect();
                if !in_window.is_empty() {
                    visible.push((session_summary(&sid, &in_window), in_window));
                    visible_rows.push((sid, rows));
                }
            }
        }
        let records = reads.turn_row_scores(&visible_rows)?;
        let sessions: Vec<Value> = visible
            .into_iter()
            .map(|(mut summary, turns)| {
                summary.insert(
                    "signal_evidence".into(),
                    json!(signal_evidence(&turns, &records)),
                );
                Value::Object(summary)
            })
            .collect();
        Ok(json!({
            "sessions": sessions,
            "total": session_ids.len(),
            "truncated": read < session_ids.len() || session_ids.len() == scan,
            "limit": limit,
        }))
    })
}

/// The list in at most SESSIONS_BYTES (`fit_sessions`): texts cut to DETAIL_LIMIT characters
/// and evidence to the fewest items that fit; None when even no evidence fits.
pub fn fit_sessions(found: &Value) -> Option<Value> {
    let sessions = found["sessions"].as_array().cloned().unwrap_or_default();
    for evidence_limit in EVIDENCE_LIMITS {
        let fitted: Vec<Value> = sessions
            .iter()
            .map(|item| shorten(item, DETAIL_LIMIT, evidence_limit, None))
            .collect();
        let mut view = found.clone();
        let shortened = fitted != sessions;
        view["sessions"] = Value::Array(fitted);
        view["shortened"] = json!(shortened);
        if printed_bytes(&view) <= SESSIONS_BYTES {
            return Some(view);
        }
    }
    None
}

pub fn sessions(
    since: Option<&str>,
    until: Option<&str>,
    timezone: Option<&str>,
    limit: i64,
) -> Result<Value> {
    if !(1..=100).contains(&limit) {
        return Err(refused("--limit must be from 1 to 100."));
    }
    let (since, until) = selection_bounds(since, until, timezone)?;
    let found = listing(since, until, limit as usize)?;
    fit_sessions(&found)
        .ok_or_else(|| refused("The session list is too large to show here; list fewer sessions."))
}

fn judging_token_estimates(turns: &[TurnSpan]) -> Value {
    let rendered: Vec<String> = turns
        .iter()
        .enumerate()
        .map(|(at, turn)| render_raw_turn(turn, at + 1))
        .collect();
    let mut estimates = Map::new();
    for counter in TOKEN_COUNTERS {
        let counts: Vec<usize> = rendered
            .iter()
            .map(|text| count_tokens(text, counter).unwrap_or(0))
            .collect();
        estimates.insert(
            counter.into(),
            json!({
                "total_tokens": counts.iter().sum::<usize>(),
                "largest_turn_tokens": counts.iter().max().copied().unwrap_or(0),
                "turn_tokens": counts,
            }),
        );
    }
    Value::Object(estimates)
}

/// Each named session's judging token estimates by token counter; a session CES doesn't know
/// is left out. Each subagent's type and tool-call count come from counts every session here
/// shares.
pub fn session_estimates(session_ids: &[String]) -> Result<Value> {
    if session_ids.len() > ESTIMATE_REQUEST_LIMIT {
        return Err(refused(format!(
            "Name at most {ESTIMATE_REQUEST_LIMIT} sessions."
        )));
    }
    let mut unique: Vec<String> = Vec::new();
    for id in session_ids {
        if !unique.contains(id) {
            unique.push(id.clone());
        }
    }
    with_ces(|connection| {
        let reads = connection.reads();
        let columns = json!({"input": ["session_trajectory_id"]});
        let rows = reads.session_turn_rows(&unique, Some(&columns))?;
        let counts = SubagentCounts::default();
        let mut found = Map::new();
        for (sid, session_rows) in rows {
            if session_rows.is_empty() {
                continue;
            }
            let Some(session) = reads.session_or_none(&sid, Some(&counts))? else {
                continue;
            };
            if session.turns.is_empty() {
                continue;
            }
            found.insert(sid, judging_token_estimates(&session.turns));
        }
        Ok(Value::Object(found))
    })
}
