//! Runs as the plugin's page and Prompting Time's status list show them (`plugin/runs.py`).
//!
//! Each read projects only the fields a card needs with SQLite's JSON functions, because a run's
//! full row holds megabytes of judging evidence, and `status` and `runs` run again after every
//! change.

use std::path::Path;

use jiff::Timestamp;
use jiff::civil::Date;
use jiff::tz::TimeZone;
use monopole_ces::time::DateTime;
use serde_json::{Map, Value, json};

use crate::failure::{Result, configuration};
use crate::store::{self, Row, STAGES};
use crate::text::{capitalize, first_sentence, float, one_line, round4, rounded_difference};

pub const TITLE_LIMIT: usize = 120;
pub const DETAIL_LIMIT: usize = 240;
/// The reflection reason of a run whose writer produced nothing valid (`runs/reflection.py`).
const NO_VALID_PROPOSAL_REASON: &str = "No valid proposal generated";

/// Why a waiting run needs the user, as Prompting Time's Needs you lists it.
pub fn waiting_reason(stage: &str) -> &'static str {
    match stage {
        "judging" => "Ready to judge — Continue to start",
        _ => "Ready to reflect — Continue to start",
    }
}

fn stage_messages(stage: &str) -> String {
    format!(
        "json_extract({stage}_result, '$.status_message') AS {stage}_result_message, \
         json_extract({stage}_progress, '$.status_message') AS {stage}_progress_message"
    )
}

fn card_columns() -> String {
    let messages: Vec<String> = STAGES.iter().map(|stage| stage_messages(stage)).collect();
    format!(
        r#"
    run_id, status, created_at, error, auto_run,
    data_selection IS NOT NULL AND run_config IS NOT NULL AS set_up,
    scoring_succeeded, judging_succeeded, reflecting_succeeded,
    coalesce(
        (SELECT max(at) FROM run_events WHERE run_events.run_id = runs.run_id), created_at
    ) AS updated_at,
    json_extract(scoring_result, '$.turn_details[0].user_input') AS first_prompt,
    coalesce(
        json_extract(turn_cohort, '$.sessions[0].conversation_id'),
        json_extract(data_selection, '$.session_ids[0]')
    ) AS first_session,
    coalesce(
        json_extract(turn_cohort, '$.session_count'),
        json_array_length(data_selection, '$.session_ids')
    ) AS session_count,
    json_extract(turn_cohort, '$.turn_count') AS turns,
    json((SELECT json_group_array(json_object(
        'id', json_extract(value, '$.id'),
        'label', json_extract(value, '$.label'),
        'provider', json_extract(value, '$.provider')))
        FROM json_each(effective_config, '$.models.judges'))) AS judges,
    json((SELECT json_group_object(json_extract(value, '$.id'), json_extract(value, '$.label'))
        FROM json_each(effective_config, '$.rubrics'))) AS rubric_labels,
    (SELECT avg(json_extract(value, '$.rating'))
        FROM json_each(judging_result, '$.attempt_summaries')) AS mean_score,
    (SELECT count(json_extract(value, '$.rating'))
        FROM json_each(judging_result, '$.attempt_summaries')) AS rated,
    json_extract(judging_result, '$.failure_details[0].rubric') AS failed_rubric,
    {},
    json_extract(reflection_review, '$.status') AS review_status,
    reflecting_result IS NOT NULL AS reflected,
    json_extract(reflecting_result, '$.baseline_won') AS baseline_won,
    json_extract(reflecting_result, '$.reason') AS reflection_reason,
    json_extract(reflecting_result, '$.recommended_candidate_id') AS recommended_candidate_id,
    json_extract(reflecting_result, '$.provisional_candidate_id') AS provisional_candidate_id,
    json((SELECT json_group_array(json_object(
        'target_id', json_extract(value, '$.target_id'),
        'score', json_extract(value, '$.score'),
        'rationale', json_extract(value, '$.rationale')))
        FROM json_each(reflecting_result, '$.evaluations'))) AS evaluations,
    json_extract(reflecting_result, '$.challenge.status') AS challenge_status,
    json_extract(reflecting_result, '$.challenge.winner') AS challenge_winner,
    json_extract(reflecting_result, '$.challenge.reason') AS challenge_reason
"#,
        messages.join(", ")
    )
}

/// Python's truthiness for a column value.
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

fn get<'a>(row: &'a Row, column: &str) -> &'a Value {
    row.get(column).unwrap_or(&Value::Null)
}

fn text<'a>(row: &'a Row, column: &str) -> Option<&'a str> {
    get(row, column).as_str()
}

/// The first truthy text of `columns`, as Python's `a or b or c`.
fn first_text<'a>(row: &'a Row, columns: &[&str]) -> Option<&'a str> {
    columns
        .iter()
        .map(|column| get(row, column))
        .find(|value| truthy(value))
        .and_then(Value::as_str)
}

fn parsed(row: &Row, column: &str, empty: &str) -> Value {
    store::sqlite_rendered(
        serde_json::from_str(text(row, column).unwrap_or(empty)).unwrap_or(Value::Null),
    )
}

pub fn failed_stage(row: &Row) -> &'static str {
    STAGES
        .into_iter()
        .find(|stage| !truthy(get(row, &format!("{stage}_succeeded"))))
        .unwrap_or("reflecting")
}

fn label_of(labels: &Value, id: &Value) -> Value {
    id.as_str()
        .and_then(|key| labels.get(key))
        .cloned()
        .unwrap_or_else(|| id.clone())
}

fn failure(row: &Row, rubric_labels: &Value) -> Value {
    let stage = failed_stage(row);
    let cause = first_text(
        row,
        &[
            &format!("{stage}_result_message"),
            &format!("{stage}_progress_message"),
            "error",
        ],
    );
    let rubric = if stage == "judging" {
        get(row, "failed_rubric").clone()
    } else {
        Value::Null
    };
    let stopped_at = if truthy(&rubric) {
        label_of(rubric_labels, &rubric)
    } else {
        json!(capitalize(stage))
    };
    json!({
        "stage": stage,
        "stopped_at": stopped_at,
        "cause": one_line(cause, 2_000).unwrap_or_else(|| "The run stopped without a message.".into()),
    })
}

/// How the best proposal compared with the current instructions, by the evaluator's predicted
/// score, and whether the A/B check in the sandbox confirmed it.
fn proposal(row: &Row) -> Value {
    if !truthy(get(row, "reflected")) {
        return Value::Null;
    }
    let evaluations = parsed(row, "evaluations", "[]");
    let evaluations = evaluations.as_array().cloned().unwrap_or_default();
    let target = |evaluation: &Value| evaluation.get("target_id").cloned().unwrap_or_default();
    let baseline = evaluations
        .iter()
        .find(|evaluation| target(evaluation) == json!("baseline"));
    let candidates: Vec<&Value> = evaluations
        .iter()
        .filter(|evaluation| target(evaluation) != json!("baseline"))
        .collect();
    let recommended = get(row, "recommended_candidate_id");
    let chosen = if truthy(recommended) {
        recommended.clone()
    } else {
        get(row, "provisional_candidate_id").clone()
    };
    let score = |evaluation: &Value| evaluation["score"].as_f64().unwrap_or(f64::NEG_INFINITY);
    let best = candidates
        .iter()
        .find(|evaluation| target(evaluation) == chosen)
        .copied()
        .or_else(|| {
            // Python's max keeps the first of equal scores.
            candidates
                .iter()
                .copied()
                .fold(None, |kept: Option<&Value>, next| match kept {
                    Some(kept) if score(next) <= score(kept) => Some(kept),
                    _ => Some(next),
                })
        });
    let current = baseline.map_or(Value::Null, |found| found["score"].clone());
    let proposed = best.map_or(Value::Null, |found| found["score"].clone());
    let check = if truthy(get(row, "challenge_status")) {
        json!({
            "status": get(row, "challenge_status"),
            "winner": get(row, "challenge_winner"),
            "reason": one_line(text(row, "challenge_reason"), DETAIL_LIMIT),
        })
    } else {
        Value::Null
    };
    let note_source = match best {
        Some(found) => found["rationale"].as_str(),
        None => text(row, "reflection_reason"),
    };
    let change = if current.is_null() || proposed.is_null() {
        Value::Null
    } else {
        rounded_difference(&proposed, &current)
    };
    json!({
        "current": current,
        "proposed": proposed,
        "change": change,
        "candidates": candidates.len(),
        "check": check,
        "recommended": !recommended.is_null(),
        "note": first_sentence(note_source, DETAIL_LIMIT),
    })
}

fn title(row: &Row) -> String {
    if let Some(prompt) = one_line(text(row, "first_prompt"), TITLE_LIMIT) {
        return prompt;
    }
    match text(row, "first_session").filter(|session| !session.is_empty()) {
        Some(session) => format!("Session {}", session.chars().take(12).collect::<String>()),
        None => format!("Run {}", text(row, "run_id").unwrap_or_default()),
    }
}

/// The stage Continue starts, as the server's advance route would: scoring for a draft that is
/// set up, and the next stage for a run that finished scoring or judging without continuing
/// automatically. None when the run isn't waiting.
fn next_stage(row: &Row) -> Option<&'static str> {
    let status = text(row, "status").unwrap_or_default();
    if status == "created" {
        return truthy(get(row, "set_up")).then_some("scoring");
    }
    let next = match status {
        "scoring" => "judging",
        "judging" => "reflecting",
        _ => return None,
    };
    (truthy(get(row, &format!("{status}_succeeded"))) && !truthy(get(row, "auto_run")))
        .then_some(next)
}

/// Where a run's proposal review stands, from its status and reflection fields
/// (`routes/__init__.py` `review_state`).
fn review_state(row: &Row) -> &'static str {
    match text(row, "review_status") {
        Some("pending") => return "review-needed",
        Some("promoted") => return "promoted",
        Some("partial") => return "partial",
        Some("dismissed") => return "dismissed",
        _ => {}
    }
    if text(row, "status") == Some("complete") {
        if text(row, "reflection_reason") == Some(NO_VALID_PROPOSAL_REASON) {
            return "no-valid-proposal";
        }
        let baseline_won = get(row, "baseline_won");
        if !baseline_won.is_null() && truthy(baseline_won) {
            return "no-change";
        }
    }
    "none"
}

fn review_label(review: &str) -> &'static str {
    match review {
        "review-needed" => "Review needed",
        "promoted" => "Promoted",
        "partial" => "Partially applied",
        "dismissed" => "Dismissed",
        "no-change" => "No change",
        "no-valid-proposal" => "No valid proposal",
        _ => "Complete",
    }
}

/// One run as the page's card and Prompting Time's item read it.
pub fn card(row: &Row) -> Map<String, Value> {
    let status = text(row, "status").unwrap_or_default();
    let rubric_labels = parsed(row, "rubric_labels", "{}");
    let review = review_state(row);
    let failure = (status == "failed").then(|| failure(row, &rubric_labels));
    let next = next_stage(row);
    let mut progress = None;
    let (label, dot, group): (String, &str, Option<&str>) = if status == "created" {
        ("Draft".into(), "idle", None)
    } else if let Some(stage) = next {
        let label = if stage == "judging" {
            "Waiting to judge"
        } else {
            "Waiting to reflect"
        };
        (label.into(), "attention", Some("waiting"))
    } else if STAGES.contains(&status) {
        progress = one_line(
            text(row, &format!("{status}_progress_message")),
            DETAIL_LIMIT,
        );
        (capitalize(status), "running", Some("running"))
    } else if let Some(failure) = &failure {
        let stage = failure["stage"].as_str().unwrap_or_default();
        (format!("Failed at {stage}"), "error", Some("failed"))
    } else if status == "cancelled" {
        ("Cancelled".into(), "idle", Some("done"))
    } else if review == "review-needed" {
        ("Review needed".into(), "attention", Some("review"))
    } else {
        (review_label(review).into(), "success", Some("done"))
    };
    let mean = get(row, "mean_score").as_f64();
    let rated = get(row, "rated");
    let card = json!({
        "run_id": get(row, "run_id"),
        "status": status,
        "label": label,
        "dot": dot,
        "group": group,
        "created_at": get(row, "created_at"),
        "updated_at": get(row, "updated_at"),
        "title": title(row),
        "session_count": get(row, "session_count"),
        "turns": get(row, "turns"),
        "judges": parsed(row, "judges", "[]"),
        "rated": if truthy(rated) { rated.clone() } else { json!(0) },
        "mean_score": mean.map_or(Value::Null, |mean| float(round4(mean))),
        "progress": progress,
        "failure": failure,
        "review_state": review,
        "proposal": proposal(row),
        "deletable": !STAGES.contains(&status),
        "next_stage": next,
    });
    match card {
        Value::Object(map) => map,
        _ => unreachable!("json! of an object literal is an object"),
    }
}

/// The newest `limit` runs that are not drafts as cards, and whether older runs were left out.
pub fn list(path: &Path, limit: usize) -> Result<(Vec<Map<String, Value>>, bool)> {
    let Some(connection) = store::open_read(path)? else {
        return Ok((Vec::new(), false));
    };
    let rows = store::query(
        &connection,
        &format!(
            "SELECT {} FROM runs WHERE status != 'created' ORDER BY created_at DESC LIMIT ?",
            card_columns()
        ),
        [limit as i64 + 1],
    )?;
    let truncated = rows.len() > limit;
    Ok((rows.iter().take(limit).map(card).collect(), truncated))
}

/// The time `runs --since` names: an ISO 8601 time with its offset or Z, or a date alone, which
/// starts at midnight in the system's time zone.
pub fn since_time(text: &str) -> Result<Timestamp> {
    if let Ok(when) = text.parse::<Timestamp>() {
        return Ok(when);
    }
    // jiff reads the date out of any text that starts with one, such as a time without its
    // offset, so only a date alone names a day.
    let midnight = (text.len() == "2026-11-29".len())
        .then(|| text.parse::<Date>().ok())
        .flatten()
        .and_then(|day| day.to_zoned_datetime(TimeZone::system()).ok());
    midnight.map(|zoned| zoned.timestamp()).ok_or_else(|| {
        configuration(format!(
            "--since takes a time with its offset, such as 2026-11-29T00:00:00-05:00, or a \
             date, such as 2026-11-29, not {text}"
        ))
    })
}

/// What `runs` prints for the page's run list: every run created at or after `since`, or every
/// run without it, and each older run that isn't done (failed, waiting for review or Continue,
/// running, or a draft), so a short window never hides a run that needs the user; newest first,
/// none left out. `since` prints as the run database writes times, and `last_run_at` dates the
/// newest run that isn't a draft, listed or not, for the page's status line. It prints the whole
/// list at once, about 1 KB a run, so the 8 MiB Prompting Time passes a page holds about 8,000
/// runs; page the output if a window nears that.
pub fn listing(path: &Path, since: Option<Timestamp>) -> Result<Value> {
    let since = since.map(|when| {
        DateTime {
            micros: when.as_microsecond(),
            offset_seconds: 0,
        }
        .isoformat()
    });
    let mut runs = Vec::new();
    let mut last_run_at = None;
    if let Some(connection) = store::open_read(path)? {
        let rows = match &since {
            // card() decides which runs are done; the WHERE only skips the rows that surely are,
            // so a short window doesn't read every finished run's JSON.
            Some(since) => store::query(
                &connection,
                &format!(
                    "SELECT {}, julianday(created_at) >= julianday(?1) AS in_window FROM runs \
                     WHERE julianday(created_at) >= julianday(?1) \
                     OR status NOT IN ('complete', 'cancelled') \
                     OR json_extract(reflection_review, '$.status') = 'pending' \
                     ORDER BY created_at DESC",
                    card_columns()
                ),
                [since],
            )?,
            None => store::query(
                &connection,
                &format!(
                    "SELECT {}, 1 AS in_window FROM runs ORDER BY created_at DESC",
                    card_columns()
                ),
                rusqlite::params![],
            )?,
        };
        runs = rows
            .iter()
            .filter_map(|row| {
                let card = card(row);
                (truthy(get(row, "in_window")) || card["group"] != json!("done")).then_some(card)
            })
            .collect();
        last_run_at = connection.query_row(
            "SELECT max(created_at) FROM runs WHERE status != 'created'",
            [],
            |row| row.get::<_, Option<String>>(0),
        )?;
    }
    Ok(json!({"format": 1, "since": since, "runs": runs, "last_run_at": last_run_at}))
}

pub fn get_card(path: &Path, run_id: &str) -> Result<Option<Map<String, Value>>> {
    let Some(connection) = store::open_read(path)? else {
        return Ok(None);
    };
    let rows = store::query(
        &connection,
        &format!("SELECT {} FROM runs WHERE run_id = ?", card_columns()),
        [run_id],
    )?;
    Ok(rows.first().map(card))
}
