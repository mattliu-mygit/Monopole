//! Deterministic scoring of a run's pinned cohort (`runs/stages/scoring.py`). Score writes run
//! inside the store's write barrier, keyed by the run, so a cancel never lands among them and a
//! retried stage replays them instead of adding copies.

use std::collections::{BTreeSet, HashMap, HashSet};

use monopole_ces::reads::Reads;
use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::{SessionView, TurnSpan};
use monopole_ces::time::DateTime;
use monopole_eval::scorers::{score_session, score_turn};
use serde_json::{Value, json};

use super::cohort;
use super::stage::{Context, StageError, StageResult, object};
use crate::text::round4;

type Target = (&'static str, String);
type Pending = Vec<(Target, Vec<Score>)>;

fn progress(
    total: usize,
    scored: usize,
    written: usize,
    message: &str,
    details: &[Value],
) -> Value {
    json!({
        "total": total,
        "scored": scored,
        "written": written,
        "status_message": message,
        "turn_details": details,
    })
}

fn chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

/// `_turn_detail`.
fn turn_detail(turn: &TurnSpan, scores: &[Score]) -> Value {
    let mut tools: Vec<&str> = turn
        .tool_calls
        .iter()
        .map(|c| c.tool_name.as_str())
        .collect();
    for subagent in &turn.subagents {
        tools.extend(
            subagent
                .tool_calls
                .iter()
                .flatten()
                .map(|c| c.tool_name.as_str()),
        );
    }
    let used: Vec<&str> = tools
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .take(8)
        .collect();
    let input = turn.user_input.clone().unwrap_or_default();
    let ellipsis = if input.chars().count() > 120 {
        "..."
    } else {
        ""
    };
    let values: serde_json::Map<String, Value> = scores
        .iter()
        .filter_map(|score| {
            let number = match score.value {
                ScoreValue::Number(n) => n,
                ScoreValue::Bool(b) => f64::from(u8::from(b)),
                ScoreValue::Text(_) => return None,
            };
            Some((score.scorer.clone(), json!(round4(number))))
        })
        .collect();
    json!({
        "trace_id": chars(&turn.trace_id, 12),
        "conversation_id": chars(&turn.conversation_id, 12),
        "model": turn.model,
        "user_input": format!("{}{ellipsis}", chars(&input, 120)),
        "tokens": turn.input_tokens + turn.output_tokens,
        "tool_count": tools.len(),
        "tools_used": used,
        "errors": turn.tool_error_count,
        "steering": turn.steering_count,
        "denials": turn.denial_count,
        "scores": values,
    })
}

#[allow(clippy::too_many_arguments)]
fn queue(
    scores: Vec<Score>,
    target: Target,
    config_version: Option<&str>,
    git_branch: Option<&str>,
    run_time: Option<&DateTime>,
    existing: Option<&HashSet<String>>,
    force: bool,
    pending: &mut Pending,
) {
    for mut score in scores {
        score.stamp(config_version, git_branch, run_time);
        if !force && existing.is_some_and(|e| e.contains(&score.scorer)) {
            continue;
        }
        match pending.iter_mut().find(|(t, _)| *t == target) {
            Some((_, list)) => list.push(score),
            None => pending.push((target.clone(), vec![score])),
        }
    }
}

/// `_existing_scores`: the Scorers that already scored each target, so a rerun skips them.
fn existing_scores(
    reads: &Reads,
    sessions: &cohort::Sessions,
) -> Result<HashMap<Target, HashSet<String>>, String> {
    let mut existing = HashMap::new();
    for sid in sessions.keys() {
        for (case_id, rows) in reads.turn_scores(sid, false).map_err(|e| e.to_string())? {
            existing.insert(("case", case_id), reads.catalog.scored(&rows));
        }
    }
    let ids: Vec<String> = sessions.keys().cloned().collect();
    for (sid, rows) in reads
        .session_scores(&ids, false)
        .map_err(|e| e.to_string())?
    {
        existing.insert(("trajectory", sid), reads.catalog.scored(&rows));
    }
    Ok(existing)
}

/// Writes each target's Scores in one request, 10 at a time; returns (written, errors).
fn write_scores(reads: &Reads, run_id: &str, pending: &Pending) -> (usize, usize) {
    let mut written = 0;
    let mut errors = 0;
    for chunk in pending.chunks(10) {
        let results: Vec<(usize, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|((kind, id), scores)| {
                    scope.spawn(move || match reads.write_scores(run_id, kind, id, scores) {
                        Ok(_) => (scores.len(), 0),
                        Err(error) => {
                            eprintln!("Run {run_id} score write failed: {error}");
                            (0, scores.len())
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or((0, 0)))
                .collect()
        });
        for (w, e) in results {
            written += w;
            errors += e;
        }
    }
    (written, errors)
}

/// `run_scoring_stage`: scores the exact pinned cohort.
pub fn run(context: &Context, reads: &Reads, force: bool) -> StageResult<()> {
    let run = context.require_active()?;
    let Some(pinned) = run.turn_cohort.as_ref() else {
        return Err(StageError::Failed(format!(
            "Run {} has no pinned turn cohort",
            run.run_id
        )));
    };
    let (turns, sessions) = cohort::hydrate(reads, pinned, None).map_err(StageError::Failed)?;
    context.require_active()?;
    let total = turns.len();
    context.event(
        "scoring_started",
        &format!("Scoring {total} turns"),
        object([("total", json!(total))]),
    );
    let mut details: Vec<Value> = Vec::new();
    context.record(
        &progress(total, 0, 0, &format!("Scoring {total} turns..."), &details),
        false,
    )?;
    let existing = if force {
        HashMap::new()
    } else {
        existing_scores(reads, &sessions).map_err(StageError::Failed)?
    };
    context.require_active()?;
    let mut pending: Pending = Vec::new();
    let mut errors = 0;
    for (index, turn) in turns.iter().enumerate() {
        context.require_active()?;
        let target: Target = ("case", turn.trace_id.clone());
        match score_turn(turn) {
            Ok(scores) => {
                details.push(turn_detail(turn, &scores));
                queue(
                    scores,
                    target.clone(),
                    turn.config_version.as_deref(),
                    turn.git_branch.as_deref(),
                    Some(&turn.started_at),
                    existing.get(&target),
                    force,
                    &mut pending,
                );
                let detail = details.last().unwrap();
                context.event(
                    "turn_scored",
                    &format!("Scored turn {} of {total}", index + 1),
                    object([
                        ("trace_id", json!(turn.trace_id)),
                        ("conversation_id", json!(turn.conversation_id)),
                        ("model", json!(turn.model)),
                        ("scored", json!(index + 1)),
                        ("total", json!(total)),
                        ("errors", json!(errors)),
                        ("tokens", detail["tokens"].clone()),
                        ("tool_count", detail["tool_count"].clone()),
                        ("steering", detail["steering"].clone()),
                        ("denials", detail["denials"].clone()),
                    ]),
                );
            }
            Err(error) => {
                errors += 1;
                eprintln!(
                    "Run {} score error on {}: {error}",
                    run.run_id,
                    chars(&turn.trace_id, 12)
                );
                context.event(
                    "turn_failed",
                    &format!("Turn {} could not be scored", index + 1),
                    object([
                        ("trace_id", json!(turn.trace_id)),
                        ("conversation_id", json!(turn.conversation_id)),
                        ("model", json!(turn.model)),
                        ("scored", json!(index + 1)),
                        ("total", json!(total)),
                        ("errors", json!(errors)),
                    ]),
                );
            }
        }
        context.record(
            &progress(
                total,
                index + 1,
                0,
                &format!("Scored turn {} of {total}", index + 1),
                &details,
            ),
            false,
        )?;
    }
    for session in sessions.values() {
        context.require_active()?;
        errors += score_one_session(session, &existing, force, &mut pending, &run.run_id);
    }
    context.require_active()?;
    let count: usize = pending.iter().map(|(_, s)| s.len()).sum();
    context.record(
        &progress(
            total,
            total,
            0,
            &format!("Writing {count} scores..."),
            &details,
        ),
        false,
    )?;
    let (written, write_errors) = if pending.is_empty() {
        (0, 0)
    } else {
        context.barrier(|| write_scores(reads, &run.run_id, &pending))?
    };
    errors += write_errors;

    context.require_active()?;
    let label = if errors == 1 { "error" } else { "errors" };
    let message = if errors > 0 {
        format!("Scoring failed: {errors} {label}; {written} scores written.")
    } else {
        format!("Scoring complete: {written} scores written.")
    };
    context.record(&progress(total, total, written, &message, &details), false)?;
    context.record(
        &json!({
            "turns_scored": total,
            "sessions_scored": sessions.len(),
            "scores_written": written,
            "errors": errors,
            "turn_details": details,
            "status_message": message,
        }),
        true,
    )?;
    context.event(
        if errors > 0 {
            "scoring_failed"
        } else {
            "scoring_complete"
        },
        &message,
        object([
            ("total", json!(total)),
            ("scored", json!(total)),
            ("written", json!(written)),
            ("errors", json!(errors)),
        ]),
    );
    if errors > 0 {
        return Err(StageError::Failed(format!(
            "Scoring completed with {errors} {label}"
        )));
    }
    Ok(())
}

fn score_one_session(
    session: &SessionView,
    existing: &HashMap<Target, HashSet<String>>,
    force: bool,
    pending: &mut Pending,
    run_id: &str,
) -> usize {
    match score_session(session) {
        Ok(scores) => {
            let target: Target = ("trajectory", session.conversation_id.clone());
            queue(
                scores,
                target.clone(),
                session.config_version.as_deref(),
                session.git_branch.as_deref(),
                session.turns.first().map(|t| &t.started_at),
                existing.get(&target),
                force,
                pending,
            );
            0
        }
        Err(error) => {
            eprintln!(
                "Run {run_id} session score error on {}: {error}",
                chars(&session.conversation_id, 12)
            );
            1
        }
    }
}
