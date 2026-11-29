//! `runs`: runs as the page's cards (ported from `tests/plugin/test_runs.py`).

mod common;

use common::*;
use serde_json::{Value, json};

fn card(plugin: &Plugin, run_id: &str) -> Value {
    let printed = plugin.run(&["runs"]).json();
    printed["runs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|card| card["run_id"] == run_id)
        .cloned()
        .expect("the run's card")
}

#[test]
fn a_run_that_failed_in_judging_names_the_rubric_and_the_judges_message() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-1",
        "failed",
        "2026-11-05T22:00:56+00:00",
        columns(&[started_default(), failed_judging()]),
    );
    let card = card(&plugin, "run-1");
    assert_eq!(card["label"], "Failed at judging");
    assert_eq!(
        (&card["dot"], &card["group"]),
        (&json!("error"), &json!("failed"))
    );
    assert_eq!(card["title"], "Fix the flaky login test");
    assert_eq!(
        card["failure"],
        json!({"stage": "judging", "stopped_at": "Session Outcome Quality", "cause": JUDGING_FAILURE})
    );
    let labels: Vec<&Value> = card["judges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| &j["label"])
        .collect();
    assert_eq!(
        labels,
        [&json!("DeepSeek V4.1 Flash"), &json!("GPT-5.6 Sol")]
    );
    assert_eq!(
        (&card["turns"], &card["rated"], &card["mean_score"]),
        (&json!(12), &json!(0), &Value::Null)
    );
    assert_eq!(card["deletable"], true);
}

#[test]
fn a_failure_without_a_stage_message_shows_the_runs_error() {
    let plugin = Plugin::new();
    let error = "Server error '503 Service Unavailable' for url 'https://evaluations.wandb.ai/x'";
    plugin.add_run(
        "run-1",
        "failed",
        "2026-11-05T20:41:30+00:00",
        json!({"error": error, "data_selection": {"session_ids": ["01a1ad21-1a23-7c9c"]}}),
    );
    let card = card(&plugin, "run-1");
    assert_eq!(
        card["failure"],
        json!({"stage": "scoring", "stopped_at": "Scoring", "cause": error})
    );
    // No scoring result means no first prompt, so the session names the run.
    assert_eq!(card["title"], "Session 01a1ad21-1a2");
}

#[test]
fn a_proposal_compares_the_best_candidate_with_the_current_instructions() {
    let plugin = Plugin::new();
    let challenge = json!({"status": "incomplete", "winner": "tie", "reason": "Sandbox preflight infrastructure failed"});
    plugin.add_run(
        "run-1",
        "complete",
        "2026-11-05T20:50:59+00:00",
        columns(&[
            started_default(),
            judged((0.75, 0.5)),
            reflected(challenge.clone(), Some("pending")),
        ]),
    );
    let card = card(&plugin, "run-1");
    assert_eq!(
        (&card["label"], &card["dot"], &card["group"]),
        (
            &json!("Review needed"),
            &json!("attention"),
            &json!("review")
        )
    );
    assert_eq!(
        (&card["rated"], &card["mean_score"]),
        (&json!(2), &json!(0.625))
    );
    assert_eq!(
        card["proposal"],
        json!({
            "current": 0.15, "proposed": 0.35, "change": 0.2, "candidates": 2, "check": challenge,
            "recommended": false, "note": "Targets outcome.command and outcome.test.",
        })
    );
}

#[test]
fn integer_scores_keep_an_integer_change_and_a_recommendation_wins() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-1",
        "complete",
        CREATED_AT,
        json!({
            "reflecting_result": {"evaluations": [
                {"target_id": "baseline", "score": 1},
                {"target_id": "c-1", "score": 5, "rationale": "Higher, but not chosen."},
                {"target_id": "c-2", "score": 3, "rationale": "Wow! ok"},
            ], "recommended_candidate_id": "c-2", "baseline_won": false},
            "reflection_review": {"status": "promoted"},
            "reflecting_succeeded": 1,
        }),
    );
    let card = card(&plugin, "run-1");
    assert_eq!(card["label"], "Promoted");
    assert_eq!(card["proposal"]["change"], json!(2));
    assert_eq!(card["proposal"]["recommended"], true);
    assert_eq!(card["proposal"]["note"], "Wow!");
}

#[test]
fn a_finished_run_without_a_pending_review_is_done() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-1",
        "complete",
        "2026-11-05T20:50:59+00:00",
        columns(&[
            started_default(),
            judged((0.75, 0.5)),
            reflected(Value::Null, None),
        ]),
    );
    plugin.add_run(
        "run-2",
        "cancelled",
        "2026-11-05T21:00:00+00:00",
        started_default(),
    );
    plugin.add_run(
        "run-3",
        "complete",
        "2026-11-05T21:00:00+00:00",
        json!({"reflecting_result": {"reason": "No valid proposal generated", "evaluations": []}}),
    );
    let first = card(&plugin, "run-1");
    assert_eq!(
        (&first["label"], &first["dot"], &first["group"]),
        (&json!("No change"), &json!("success"), &json!("done"))
    );
    assert_eq!(first["proposal"]["check"], Value::Null);
    let second = card(&plugin, "run-2");
    assert_eq!(
        (&second["label"], &second["group"]),
        (&json!("Cancelled"), &json!("done"))
    );
    assert_eq!(card(&plugin, "run-3")["label"], "No valid proposal");
}

#[test]
fn running_waiting_and_draft_runs() {
    let plugin = Plugin::new();
    let mut judging = started_default();
    judging["judging_progress"] = json!({"status_message": "Judging 2 of 6 rubrics"});
    plugin.add_run("run-1", "judging", "2026-11-05T21:00:00+00:00", judging);
    plugin.add_run("run-2", "created", "2026-11-05T22:00:00+00:00", json!({}));
    plugin.add_run(
        "run-3",
        "created",
        "2026-11-05T22:00:00+00:00",
        json!({"data_selection": {"session_ids": ["s"]}, "run_config": {}}),
    );
    let mut scored = started_default();
    scored["auto_run"] = json!(0);
    plugin.add_run("run-4", "scoring", CREATED_AT, scored);
    let running = card(&plugin, "run-1");
    assert_eq!(
        (&running["label"], &running["dot"], &running["group"]),
        (&json!("Judging"), &json!("running"), &json!("running"))
    );
    assert_eq!(running["progress"], "Judging 2 of 6 rubrics");
    assert_eq!(running["deletable"], false);
    let draft = card(&plugin, "run-2");
    assert_eq!(
        (&draft["label"], &draft["group"], &draft["title"]),
        (&json!("Draft"), &Value::Null, &json!("Run run-2"))
    );
    assert_eq!(draft["next_stage"], Value::Null);
    assert_eq!(card(&plugin, "run-3")["next_stage"], "scoring");
    let waiting = card(&plugin, "run-4");
    assert_eq!(
        (&waiting["label"], &waiting["group"], &waiting["next_stage"]),
        (
            &json!("Waiting to judge"),
            &json!("waiting"),
            &json!("judging")
        )
    );
}

#[test]
fn a_long_first_prompt_becomes_one_short_line() {
    let plugin = Plugin::new();
    let prompt = format!("Review   this\nstack {}", "x".repeat(200));
    plugin.add_run("run-1", "complete", CREATED_AT, started(Some(&prompt), 12));
    let title = card(&plugin, "run-1")["title"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(title.starts_with("Review this stack xxx"));
    assert_eq!(title.chars().count(), 120);
    assert!(title.ends_with('…'));
}

fn ids(printed: &Value) -> Vec<&str> {
    printed["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|card| card["run_id"].as_str().unwrap())
        .collect()
}

#[test]
fn runs_lists_every_run_newest_first_without_a_window() {
    let plugin = Plugin::new();
    for day in 1..=3 {
        plugin.add_run(
            &format!("run-{day}"),
            "complete",
            &format!("2026-11-0{day}T00:00:00+00:00"),
            json!({}),
        );
    }
    let printed = plugin.run(&["runs"]).json();
    assert_eq!(ids(&printed), ["run-3", "run-2", "run-1"]);
    assert_eq!(
        (&printed["format"], &printed["since"]),
        (&json!(1), &Value::Null)
    );
}

#[test]
fn since_lists_the_window_and_every_older_run_that_isnt_done() {
    let plugin = Plugin::new();
    let mut waiting = started_default();
    waiting["auto_run"] = json!(0);
    let old = |run_id: &str, status: &str, day: u32, columns: Value| {
        plugin.add_run(
            run_id,
            status,
            &format!("2026-11-{day:02}T12:00:00+00:00"),
            columns,
        )
    };
    old(
        "old-promoted",
        "complete",
        1,
        reflected(Value::Null, Some("promoted")),
    );
    old("old-cancelled", "cancelled", 2, started_default());
    old(
        "old-failed",
        "failed",
        3,
        columns(&[started_default(), failed_judging()]),
    );
    old(
        "old-review",
        "complete",
        4,
        reflected(Value::Null, Some("pending")),
    );
    old("old-running", "judging", 5, started_default());
    old("old-waiting", "scoring", 6, waiting);
    old("old-draft", "created", 7, json!({}));
    old("old-complete", "complete", 8, json!({}));
    // A run at the window's first instant is in it; one a microsecond before is not.
    plugin.add_run(
        "edge-in",
        "complete",
        "2026-11-29T05:00:00+00:00",
        json!({}),
    );
    plugin.add_run(
        "edge-out",
        "complete",
        "2026-11-29T04:59:59.999999+00:00",
        json!({}),
    );
    plugin.add_run(
        "today",
        "complete",
        "2026-11-29T15:00:00.250000+00:00",
        json!({}),
    );

    let printed = plugin
        .run(&["runs", "--since", "2026-11-29T00:00:00-05:00"])
        .json();
    assert_eq!(
        ids(&printed),
        [
            "today",
            "edge-in",
            "old-draft",
            "old-waiting",
            "old-running",
            "old-review",
            "old-failed",
        ]
    );
    let groups: Vec<&Value> = printed["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|card| &card["group"])
        .collect();
    assert_eq!(
        groups,
        [
            &json!("done"),
            &json!("done"),
            &Value::Null,
            &json!("waiting"),
            &json!("running"),
            &json!("review"),
            &json!("failed"),
        ]
    );
    // The window's start prints as the run database writes times.
    assert_eq!(printed["since"], "2026-11-29T05:00:00+00:00");
    // Widening the window lists the finished runs inside it too.
    let wider = plugin
        .run(&["runs", "--since", "2026-11-04T00:00:00Z"])
        .json();
    assert_eq!(
        ids(&wider),
        [
            "today",
            "edge-in",
            "edge-out",
            "old-complete",
            "old-draft",
            "old-waiting",
            "old-running",
            "old-review",
            "old-failed",
        ]
    );
    assert_eq!(ids(&plugin.run(&["runs"]).json()).len(), 11);
}

#[test]
fn a_date_starts_at_midnight_here_and_a_time_needs_its_offset() {
    let plugin = Plugin::new();
    let since = |text: &str, zone: &str| {
        plugin
            .run_with(&["runs", "--since", text], &[("TZ", zone)])
            .json()["since"]
            .clone()
    };
    assert_eq!(since("2026-11-29", "UTC"), "2026-11-29T00:00:00+00:00");
    assert_eq!(
        since("2026-11-29", "America/New_York"),
        "2026-11-29T05:00:00+00:00"
    );
    assert_eq!(
        since("2026-11-29T05:00:00.5Z", "UTC"),
        "2026-11-29T05:00:00.500000+00:00"
    );
    for wrong in ["2026-11-29T05:00:00", "yesterday", "2026-13-01"] {
        let refused = plugin.run(&["runs", "--since", wrong]);
        assert_eq!(refused.code, 2, "{wrong}");
        assert_eq!(
            refused.err.trim(),
            format!(
                "Configuration error: --since takes a time with its offset, such as \
                 2026-11-29T00:00:00-05:00, or a date, such as 2026-11-29, not {wrong}"
            )
        );
    }
}

#[test]
fn last_run_at_dates_the_newest_run_that_isnt_a_draft_listed_or_not() {
    let plugin = Plugin::new();
    plugin.add_run("done", "complete", "2026-11-20T08:00:00+00:00", json!({}));
    plugin.add_run("older", "complete", "2026-11-10T08:00:00+00:00", json!({}));
    plugin.add_run("draft", "created", "2026-11-25T08:00:00+00:00", json!({}));
    let printed = plugin.run(&["runs", "--since", "2026-11-28"]).json();
    assert_eq!(ids(&printed), ["draft"]);
    assert_eq!(printed["last_run_at"], "2026-11-20T08:00:00+00:00");
}

#[test]
fn the_last_event_dates_a_cards_update() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "complete", CREATED_AT, json!({}));
    plugin.sql("INSERT INTO run_events VALUES ('run-1', 1, 'scoring', '2026-11-06T01:00:00+00:00', 'x', 'm', '{}')");
    assert_eq!(
        card(&plugin, "run-1")["updated_at"],
        "2026-11-06T01:00:00+00:00"
    );
}

#[test]
fn reads_leave_the_database_unchanged() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-1",
        "failed",
        CREATED_AT,
        columns(&[started_default(), failed_judging()]),
    );
    let before = std::fs::read(plugin.db()).unwrap();
    for action in ["runs", "status", "providers", "tools"] {
        assert_eq!(plugin.run(&[action]).code, 0);
    }
    assert_eq!(std::fs::read(plugin.db()).unwrap(), before);
    assert!(!plugin.folder.path().join("runs.db-wal").exists());
}

#[test]
fn no_database_yet_means_no_runs_and_creates_nothing() {
    let plugin = Plugin::bare();
    assert_eq!(
        plugin.run(&["runs", "--since", "2026-11-29"]).json(),
        json!({"format": 1, "since": "2026-11-29T00:00:00+00:00", "runs": [], "last_run_at": null})
    );
    assert!(!plugin.db().exists());
}

#[test]
fn a_database_of_another_schema_is_refused() {
    let plugin = Plugin::bare();
    rusqlite::Connection::open(plugin.db())
        .unwrap()
        .execute_batch("PRAGMA user_version = 10")
        .unwrap();
    let refused = plugin.run(&["runs"]);
    assert_eq!(refused.code, 2);
    assert!(
        refused.err.contains("unsupported run database schema: 10"),
        "{}",
        refused.err
    );
}

#[test]
fn output_matches_pythons_json_dumps_spacing_and_unicode() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-1",
        "complete",
        CREATED_AT,
        started(Some("Café ünïcode"), 12),
    );
    let out = plugin.run(&["runs"]).out;
    assert!(
        out.starts_with("{\"format\": 1, \"since\": null, \"runs\": [{\"run_id\": \"run-1\", "),
        "{out}"
    );
    assert!(out.contains("\"title\": \"Café ünïcode\""));
}
