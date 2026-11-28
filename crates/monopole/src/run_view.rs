//! The page's run view (`plugin/runs.py` `run_page` and `fit_run_view`): the run's card and
//! summary, plus the run as the run serializer writes it (`routes/__init__.py` `serialize_run`,
//! with the views of `routes/run_views.py`), validated through `RunResponse` (`shapes.rs`), with
//! a pending review's live drift check, cut to fit about 1 MB.
//!
//! The stored JSON columns are the Python domain models' own dumps, so they stand for those
//! models here unchanged; only the derived views are computed.

use std::path::Path;
use std::sync::LazyLock;

use monopole_ces::canonical_json::{self, PRINTED, Style};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::cards::get_card;
use crate::failure::{Failure, Result};
use crate::store::{self, Row, STAGES};
use crate::text::{float, one_line};

/// What a run view may print, with room for `{"format": 1, "run": ...}` around it.
pub const RUN_VIEW_BYTES: usize = 1_000_000;
/// The longest text and list each try at fitting keeps, from most to least.
const SHORTENINGS: [(usize, usize); 4] = [(16_384, 512), (4_096, 128), (1_024, 32), (256, 8)];

static PROTOCOL: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/sliding-protocol.json"))
        .expect("sliding-protocol.json is JSON")
});

fn stage_messages(stage: &str) -> String {
    format!(
        "json_extract({stage}_result, '$.status_message') AS {stage}_result_message, \
         json_extract({stage}_progress, '$.status_message') AS {stage}_progress_message"
    )
}

fn detail_columns() -> String {
    let messages: Vec<String> = STAGES.iter().map(|stage| stage_messages(stage)).collect();
    format!(
        r#"
    auto_run,
    json((SELECT json_group_object(json_extract(value, '$.id'), json_extract(value, '$.label'))
        FROM json_each(effective_config, '$.rubrics'))) AS rubric_labels,
    json_extract(effective_config, '$.models.proposal_writer.label') AS proposal_writer,
    json_extract(effective_config, '$.models.proposal_evaluator.label') AS proposal_evaluator,
    json((SELECT json_group_array(json_object(
        'rubric', json_extract(value, '$.rubric'),
        'conversation_id', json_extract(value, '$.conversation_id'),
        'rating', json_extract(value, '$.rating'),
        'review_status', json_extract(value, '$.review_status')))
        FROM json_each(judging_result, '$.attempt_summaries'))) AS rubric_reviews,
    status, scoring_succeeded, judging_succeeded, reflecting_succeeded,
    {}
"#,
        messages.join(", ")
    )
}

fn get<'a>(row: &'a Row, column: &str) -> &'a Value {
    row.get(column).unwrap_or(&Value::Null)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        _ => true,
    }
}

/// A JSON text column parsed, or `empty` parsed when the column is null.
fn parsed(row: &Row, column: &str, empty: &str) -> Result<Value> {
    let text = get(row, column).as_str().unwrap_or(empty);
    serde_json::from_str(text)
        .map_err(|error| Failure::Other(format!("{column} isn't JSON: {error}")))
}

fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

/// One run's card plus its stages, rubric ratings, and models (`run_detail`).
fn run_detail(
    connection: &rusqlite::Connection,
    card: Map<String, Value>,
    run_id: &str,
) -> Result<Option<Map<String, Value>>> {
    let rows = store::query(
        connection,
        &format!("SELECT {} FROM runs WHERE run_id = ?", detail_columns()),
        [run_id],
    )?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let rubric_labels = parsed(row, "rubric_labels", "{}")?;
    let status = get(row, "status").as_str().unwrap_or_default();
    let failed = (status == "failed").then(|| crate::cards::failed_stage(row));
    let stages: Vec<Value> = STAGES
        .iter()
        .map(|stage| {
            let state = if truthy(get(row, &format!("{stage}_succeeded"))) {
                "done"
            } else if status == *stage {
                "running"
            } else if failed == Some(*stage) {
                "failed"
            } else {
                "not_started"
            };
            let result = get(row, &format!("{stage}_result_message"));
            let message = if truthy(result) {
                result
            } else {
                get(row, &format!("{stage}_progress_message"))
            };
            json!({"stage": stage, "state": state, "message": one_line(message.as_str(), 2_000)})
        })
        .collect();
    let rubrics: Vec<Value> = match store::sqlite_rendered(parsed(row, "rubric_reviews", "[]")?) {
        Value::Array(reviews) => reviews
            .into_iter()
            .map(|review| {
                let mut review = object(review);
                let rubric = review.get("rubric").cloned().unwrap_or(Value::Null);
                let label = rubric
                    .as_str()
                    .and_then(|id| rubric_labels.get(id))
                    .cloned()
                    .unwrap_or(rubric);
                review.insert("label".into(), label);
                Value::Object(review)
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut detail = card;
    detail.insert("auto_run".into(), json!(truthy(get(row, "auto_run"))));
    detail.insert("stages".into(), Value::Array(stages));
    detail.insert("rubrics".into(), Value::Array(rubrics));
    detail.insert(
        "models".into(),
        json!({
            "proposal_writer": get(row, "proposal_writer"),
            "proposal_evaluator": get(row, "proposal_evaluator"),
        }),
    );
    Ok(Some(detail))
}

/// `sha256:` and the hex SHA-256 of `json.dumps(value, sort_keys=True, separators=(",", ":"),
/// ensure_ascii=False)`, the digest of `run_views.py` and `judges/plan.py`.
fn digest(value: &Value) -> String {
    const STYLE: Style = Style {
        sort_keys: true,
        ensure_ascii: false,
        indent: None,
        compact: true,
    };
    let text = canonical_json::dumps(value, &STYLE);
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

/// The plan's progress bounds (`judges/plan.py` `judging_plan_totals`).
fn plan_totals(plan: &Value) -> Value {
    let sessions = items(&plan["sessions"]);
    let rubrics = items(&plan["rubrics"]).len() as i64;
    let reviewers = || {
        sessions
            .iter()
            .flat_map(|session| items(&session["reviewers"]))
    };
    let windows: i64 = reviewers()
        .map(|reviewer| items(&reviewer["window_plan"]["windows"]).len() as i64)
        .sum();
    let attempts = reviewers()
        .filter(|reviewer| reviewer["status"] == "planned")
        .count() as i64
        * rubrics;
    let turns: i64 = sessions
        .iter()
        .map(|session| items(&session["turns"]).len() as i64)
        .sum();
    json!({
        "sessions_planned": sessions.len(),
        "turns_considered": turns,
        "windows_planned": windows,
        "planned_rubrics": sessions.len() as i64 * rubrics,
        "minimum_reviewer_attempts": attempts,
        "maximum_reviewer_attempts": attempts,
        "maximum_digest_calls": windows,
        "maximum_window_calls": windows * rubrics,
        "maximum_merge_calls": attempts,
    })
}

/// The detailed plan view (`run_views.py` `judging_plan_view`).
fn judging_plan_view(plan: &Value) -> Value {
    let plan_id = &plan["plan_id"];
    let sessions: Vec<Value> = items(&plan["sessions"])
        .iter()
        .map(|session| {
            let turns = items(&session["turns"]);
            let coverage: Vec<Value> = turns.iter().map(|turn| turn["trace_id"].clone()).collect();
            let turn_digest = |trace_id: &Value| {
                turns
                    .iter()
                    .find(|turn| &turn["trace_id"] == trace_id)
                    .map(|turn| turn["raw_digest"].clone())
                    .unwrap_or(Value::Null)
            };
            let applicable = items(&session["reviewers"])
                .iter()
                .filter(|reviewer| reviewer["status"] == "planned")
                .count();
            let reviewers: Vec<Value> = items(&plan["reviewers"])
                .iter()
                .zip(items(&session["reviewers"]))
                .map(|(descriptor, reviewer)| {
                    let value = &reviewer["window_plan"];
                    let mut window_count = 0;
                    let window_plan = if value.is_null() {
                        Value::Null
                    } else {
                        let windows = items(&value["windows"]);
                        window_count = windows.len();
                        let window_plan_id = digest(&json!({
                            "plan_id": plan_id,
                            "conversation_id": session["conversation_id"],
                            "reviewer_position": reviewer["position"],
                        }));
                        let windows: Vec<Value> = windows
                            .iter()
                            .map(|window| {
                                let mut identity = Map::new();
                                identity.insert("window_plan_id".into(), json!(window_plan_id));
                                identity.extend(object(window.clone()));
                                let mut view = Map::new();
                                view.insert(
                                    "window_id".into(),
                                    json!(digest(&Value::Object(identity))),
                                );
                                view.extend(object(window.clone()));
                                view.insert(
                                    "raw_turn_digests".into(),
                                    items(&window["raw_trace_ids"])
                                        .iter()
                                        .map(turn_digest)
                                        .collect(),
                                );
                                Value::Object(view)
                            })
                            .collect();
                        json!({
                            "plan_id": window_plan_id,
                            "contract_version": "3",
                            "conversation_id": session["conversation_id"],
                            "input_cap_tokens": value["input_cap_tokens"],
                            "raw_budget_tokens": value["raw_budget_tokens"],
                            "target_raw_tokens": value["target_raw_tokens"],
                            "chunk_count": window_count,
                            "overlap_turns": plan["context_policy"]["overlap_turns"],
                            "token_counter": value["token_counter"],
                            "capacity_reserve_tokens": value["capacity_reserve_tokens"],
                            "merge_input_tokens": value["merge_input_tokens"],
                            "raw_turns": turns,
                            "raw_coverage_trace_ids": coverage,
                            "windows": windows,
                        })
                    };
                    json!({
                        "ordinal": reviewer["position"],
                        "judge": descriptor,
                        "status": reviewer["status"],
                        "skip_reason": reviewer.get("skip_reason").cloned().unwrap_or(Value::Null),
                        "window_plan": window_plan,
                        "work_bounds": {
                            "digest_calls": window_count,
                            "window_calls_per_rubric": window_count,
                            "merge_calls_per_rubric": if window_count > 0 { 1 } else { 0 },
                        },
                    })
                })
                .collect();
            let rubrics: Vec<Value> = items(&plan["rubrics"])
                .iter()
                .map(|rubric| {
                    let mut rubric = object(rubric.clone());
                    rubric.insert("minimum_reviewer_attempts".into(), json!(applicable));
                    rubric.insert("maximum_reviewer_attempts".into(), json!(applicable));
                    Value::Object(rubric)
                })
                .collect();
            json!({
                "conversation_id": session["conversation_id"],
                "turn_count": turns.len(),
                "raw_coverage_trace_ids": coverage,
                "rubrics": rubrics,
                "reviewers": reviewers,
            })
        })
        .collect();
    json!({
        "plan_id": plan_id,
        "schema_version": plan["protocol_version"],
        "cohort_id": plan["cohort_id"],
        "panel_size": items(&plan["reviewers"]).len(),
        "requested_rubrics": plan["rubrics"],
        "input_policy": plan["context_policy"],
        "protocol": *PROTOCOL,
        "totals": plan_totals(plan),
        "sessions": sessions,
    })
}

/// Reflection's candidates joined with their evaluations (`reflection_result_view`).
fn reflection_result_view(result: &Value) -> Value {
    let evaluations = items(&result["evaluations"]);
    if evaluations.is_empty() {
        let reason = match &result["reason"] {
            Value::String(text) if !text.is_empty() => json!(text),
            _ => json!("Reflection produced no result"),
        };
        return json!({"candidates": [], "reason": reason});
    }
    let evaluation_of = |target_id: &str| {
        evaluations
            .iter()
            .find(|evaluation| evaluation["target_id"] == target_id)
            .cloned()
            .unwrap_or(Value::Null)
    };
    let evaluation_view = |evaluation: &Value, revision: &Value| {
        let mut view = object(evaluation.clone());
        view.shift_remove("target_id");
        view.insert("target_revision".into(), revision.clone());
        Value::Object(view)
    };
    let baseline = evaluation_of("baseline");
    let attempts = items(&result["attempts"]);
    let candidates: Vec<Value> = attempts
        .iter()
        .filter(|attempt| attempt["status"] == "succeeded" && attempt["candidate_id"].is_string())
        .map(|attempt| {
            let candidate_id = attempt["candidate_id"].as_str().unwrap_or_default();
            let evaluation = evaluation_of(candidate_id);
            let score_delta = match (evaluation["score"].as_f64(), baseline["score"].as_f64()) {
                (Some(score), Some(base)) => float(score - base),
                _ => Value::Null,
            };
            let or_empty = |value: &Value| {
                if value.is_null() {
                    json!("")
                } else {
                    value.clone()
                }
            };
            json!({
                "candidate_id": candidate_id,
                "bundle": attempt["bundle"],
                "score": evaluation["score"],
                "score_delta": score_delta,
                "rationale": evaluation["rationale"],
                "generation_attempt_id": attempt["attempt_id"],
                "requested_writer": attempt["requested_writer"],
                "resolved_writer_model": or_empty(&attempt["resolved_model"]),
                "resolved_writer_family": or_empty(&attempt["resolved_family"]),
                "resolved_writer_backend": or_empty(&attempt["resolved_backend"]),
                "evaluation": evaluation_view(&evaluation, &attempt["bundle"]["revision"]),
            })
        })
        .collect();
    let field = |value: &Value, key: &str| value.get(key).cloned().unwrap_or(Value::Null);
    let generation_attempts: Vec<Value> = attempts
        .iter()
        .map(|attempt| {
            json!({
                "attempt_id": attempt["attempt_id"],
                "number": attempt["number"],
                "status": attempt["status"],
                "requested_writer": attempt["requested_writer"],
                "resolved_model": field(attempt, "resolved_model"),
                "resolved_family": field(attempt, "resolved_family"),
                "resolved_backend": field(attempt, "resolved_backend"),
                "usage": attempt.get("usage").cloned().unwrap_or_else(|| json!({})),
                "candidate_revision": attempt["bundle"]["revision"],
                "changed_paths": attempt.get("changed_paths").cloned().unwrap_or_else(|| json!([])),
                "response_digest": field(attempt, "response_digest"),
                "response_excerpt": field(attempt, "response_excerpt"),
                "error_type": field(attempt, "error_type"),
                "error": field(attempt, "error"),
            })
        })
        .collect();
    json!({
        "baseline": result["baseline"],
        "baseline_score": baseline["score"],
        "baseline_evaluation": evaluation_view(&baseline, &result["baseline"]["revision"]),
        "candidates": candidates,
        "generation_attempts": generation_attempts,
        "recommended_candidate_id": field(result, "recommended_candidate_id"),
        "provisional_candidate_id": field(result, "provisional_candidate_id"),
        "baseline_won": result["baseline_won"],
        "reason": field(result, "reason"),
        "score_basis": result.get("score_basis").cloned().unwrap_or_else(|| json!("predicted_evaluator")),
        "challenge": field(result, "challenge"),
    })
}

/// `progress` with the stage's events (`progress_with_events`).
fn with_events(progress: Value, events: &[Value]) -> Value {
    if progress.is_null() {
        return progress;
    }
    let mut progress = object(progress);
    progress.insert("events".into(), Value::Array(events.to_vec()));
    Value::Object(progress)
}

fn stage_events(
    connection: &rusqlite::Connection,
    run_id: &str,
    stage: &str,
) -> Result<Vec<Value>> {
    let rows = store::query(
        connection,
        "SELECT sequence, at, phase, message, details_json FROM run_events \
         WHERE run_id = ? AND stage = ? ORDER BY sequence",
        [run_id, stage],
    )?;
    rows.iter()
        .map(|row| {
            let mut event = Map::new();
            event.insert("id".into(), get(row, "sequence").clone());
            event.insert("at".into(), get(row, "at").clone());
            event.insert("phase".into(), get(row, "phase").clone());
            event.insert("message".into(), get(row, "message").clone());
            event.extend(object(parsed(row, "details_json", "{}")?));
            Ok(Value::Object(event))
        })
        .collect()
}

/// The run as the run serializer writes it, with a pending review's drift check.
fn serialize_run(
    connection: &rusqlite::Connection,
    row: &Row,
    registry: Option<&str>,
) -> Result<Value> {
    let run_id = get(row, "run_id").as_str().unwrap_or_default();
    let status = get(row, "status").as_str().unwrap_or_default();
    let succeeded = |stage: &str| truthy(get(row, &format!("{stage}_succeeded")));
    let current_stage_succeeded = match status {
        "scoring" => succeeded("scoring"),
        "judging" => succeeded("judging"),
        "reflecting" | "complete" => succeeded("reflecting"),
        _ => false,
    };
    let column = |name: &str| parsed(row, name, "null");
    let judging_events = stage_events(connection, run_id, "judging")?;
    let reflection_events = stage_events(connection, run_id, "reflecting")?;
    let data_selection = match column("data_selection")? {
        Value::Null => Value::Null,
        stored => {
            let mut selection = Map::new();
            for (key, empty) in [
                ("since", Value::Null),
                ("until", Value::Null),
                ("timezone", Value::Null),
                ("session_ids", json!([])),
            ] {
                selection.insert(key.into(), stored.get(key).cloned().unwrap_or(empty));
            }
            Value::Object(selection)
        }
    };
    let plan = column("judging_plan")?;
    let reflecting_result = column("reflecting_result")?;
    let review = crate::targets::overlay(
        column("reflection_review")?,
        reflecting_result.get("baseline"),
        registry,
    )
    .map_err(Failure::Other)?;
    Ok(json!({
        "run_id": run_id,
        "status": status,
        "current_stage_succeeded": current_stage_succeeded,
        "created_at": get(row, "created_at"),
        "auto_run": truthy(get(row, "auto_run")),
        "data_selection": data_selection,
        "run_config": column("run_config")?,
        "effective_config": column("effective_config")?,
        "turn_cohort": column("turn_cohort")?,
        "judging_plan": if plan.is_null() { plan } else { judging_plan_view(&plan) },
        "scoring_progress": column("scoring_progress")?,
        "scoring_result": column("scoring_result")?,
        "judging_progress": with_events(column("judging_progress")?, &judging_events),
        "judging_result": with_events(column("judging_result")?, &judging_events),
        "reflecting_progress": with_events(column("reflecting_progress")?, &reflection_events),
        "reflecting_result": if reflecting_result.is_null() { reflecting_result } else { reflection_result_view(&reflecting_result) },
        "reflection_review": review,
        "reflection_review_revision": get(row, "reflection_review_revision"),
        "error": get(row, "error"),
    }))
}

/// What the page's run view shows, or None when there is no such run (`run_page`).
pub fn run_page(path: &Path, run_id: &str, registry: Option<&str>) -> Result<Option<Value>> {
    let Some(card) = get_card(path, run_id)? else {
        return Ok(None);
    };
    let Some(connection) = store::open_read(path)? else {
        return Ok(None);
    };
    let Some(mut detail) = run_detail(&connection, card, run_id)? else {
        return Ok(None);
    };
    let rows = store::query(&connection, "SELECT * FROM runs WHERE run_id = ?", [run_id])?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let full = crate::shapes::run_response(serialize_run(&connection, row, registry)?);
    detail.extend(object(full));
    Ok(Some(Value::Object(detail)))
}

pub fn printed_bytes(value: &Value) -> usize {
    canonical_json::dumps(value, &PRINTED).len()
}

/// Python's `f"{n:,}"`.
fn thousands(number: usize) -> String {
    let digits = number.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// `value` with every text cut to `text_limit` characters and every list to `list_limit`
/// items: the newest events, which come last, and the first items of any other list.
pub fn shorten(value: &Value, text_limit: usize, list_limit: usize, key: Option<&str>) -> Value {
    match value {
        Value::String(text) => {
            let length = text.chars().count();
            if length <= text_limit {
                return value.clone();
            }
            let kept: String = text.chars().take(text_limit).collect();
            json!(format!(
                "{kept}… ({} more characters)",
                thousands(length - text_limit)
            ))
        }
        Value::Array(list) => {
            let kept = if key == Some("events") {
                &list[list.len().saturating_sub(list_limit)..]
            } else {
                &list[..list.len().min(list_limit)]
            };
            Value::Array(
                kept.iter()
                    .map(|item| shorten(item, text_limit, list_limit, None))
                    .collect(),
            )
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(name, item)| {
                    (
                        name.clone(),
                        shorten(item, text_limit, list_limit, Some(name)),
                    )
                })
                .collect(),
        ),
        _ => value.clone(),
    }
}

/// `run` as the page reads it, in at most RUN_VIEW_BYTES, or None when even the shortest cut
/// doesn't fit (`fit_run_view`).
pub fn fit_run_view(run: Value) -> Option<Value> {
    let mut view = object(run);
    view.insert("shortened".into(), json!(false));
    for stage in ["scoring", "judging"] {
        if view
            .get(&format!("{stage}_result"))
            .is_some_and(|result| !result.is_null())
        {
            view.insert(format!("{stage}_progress"), Value::Null);
        }
    }
    if let Some(Value::Object(cohort)) = view.get("turn_cohort")
        && !cohort.is_empty()
    {
        let kept: Map<String, Value> = cohort
            .iter()
            .filter(|(key, _)| *key != "turns" && *key != "sessions")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        view.insert("turn_cohort".into(), Value::Object(kept));
    }
    let view = Value::Object(view);
    if printed_bytes(&view) <= RUN_VIEW_BYTES {
        return Some(view);
    }
    for (text_limit, list_limit) in SHORTENINGS {
        let mut shortened = object(shorten(&view, text_limit, list_limit, None));
        shortened.insert("shortened".into(), json!(true));
        let shortened = Value::Object(shortened);
        if printed_bytes(&shortened) <= RUN_VIEW_BYTES {
            return Some(shortened);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitting_cuts_long_texts_and_keeps_the_newest_events() {
        let events: Vec<Value> = (0..1_000).map(|index| json!({"id": index})).collect();
        let run = json!({
            "run_id": "run-1",
            "turn_cohort": {"cohort_id": "c", "turn_count": 2, "turns": [{"trace_id": "t"}, {"trace_id": "t"}]},
            "scoring_progress": {"turn_details": []},
            "scoring_result": {"turn_details": []},
            "judging_progress": null,
            "judging_result": {"events": events},
            "reflecting_result": {"challenge": {"baseline": {"transcript": "x".repeat(2_000_000)}}},
        });
        let view = fit_run_view(run).unwrap();
        assert_eq!(view["shortened"], json!(true));
        assert_eq!(
            view["turn_cohort"],
            json!({"cohort_id": "c", "turn_count": 2})
        );
        assert_eq!(view["scoring_progress"], Value::Null);
        assert_eq!(
            view["judging_result"]["events"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()["id"],
            json!(999)
        );
        let transcript = view["reflecting_result"]["challenge"]["baseline"]["transcript"]
            .as_str()
            .unwrap();
        assert!(transcript.chars().count() < 20_000 && transcript.ends_with("more characters)"));
        assert_eq!(
            fit_run_view(json!({"run_id": "run-2"})).unwrap(),
            json!({"run_id": "run-2", "shortened": false})
        );
    }

    #[test]
    fn thousands_groups_digits_as_python_does() {
        assert_eq!(thousands(7), "7");
        assert_eq!(thousands(1_984_000), "1,984,000");
    }
}
