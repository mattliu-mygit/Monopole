//! `delete` and Prompting Time's confirmation convention (ported from
//! `tests/plugin/test_delete.py` and the delete cases of `tests/plugin/test_batch.py`).

mod common;

use common::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn items<'a>(action: &'a str, run_ids: &[&'a str], tail: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![action];
    for run_id in run_ids {
        args.extend(["--item", run_id]);
    }
    args.extend(tail);
    args
}

#[test]
fn print_saves_the_request_whose_sha256_is_the_fingerprint_and_deletes_nothing() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, started_default());
    let printed = plugin.run(&["delete", "--item", "run-1", "--print"]);
    let fingerprint = printed.fingerprint();
    let request = plugin.state().join("delete-request.json");
    // Prompting Time finds the request by the absolute path the output names.
    let words: Vec<&str> = printed
        .out
        .split_whitespace()
        .map(|w| w.trim_end_matches([';', ',', ':', '.']))
        .collect();
    assert!(words.contains(&request.to_str().unwrap()));
    let bytes = std::fs::read(&request).unwrap();
    assert_eq!(hex::encode(Sha256::digest(&bytes)), fingerprint);
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains("\"run_id\": \"run-1\""));
    assert!(text.starts_with("{\n  \"action\": \"delete\",\n"));
    assert_eq!(plugin.run_ids(), ["run-1"]);
}

#[test]
fn expect_deletes_the_confirmed_run_and_reports_the_change() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, started_default());
    plugin.sql("INSERT INTO run_events VALUES ('run-1', 1, 'scoring', 'x', 'p', 'm', '{}')");
    let fingerprint = plugin
        .run(&["delete", "--item", "run-1", "--print"])
        .fingerprint();
    let done = plugin.run(&["delete", "--item", "run-1", "--expect", &fingerprint]);
    assert_eq!((done.code, done.out.trim()), (0, "Deleted run-1."));
    assert!(plugin.run_ids().is_empty());
    assert!(!plugin.state().join("delete-request.json").exists());
    assert!(plugin.state().join("runs-changed").exists());
    let connection = rusqlite::Connection::open(plugin.db()).unwrap();
    let events: i64 = connection
        .query_row("SELECT count(*) FROM run_events", [], |r| r.get(0))
        .unwrap();
    assert_eq!(events, 0);
}

#[test]
fn expect_refuses_when_the_run_changed_after_the_confirmation() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "complete", CREATED_AT, started_default());
    let fingerprint = plugin
        .run(&["delete", "--item", "run-1", "--print"])
        .fingerprint();
    plugin.sql("UPDATE runs SET reflection_review = '{\"status\": \"pending\"}'");
    // Exit 13 tells Prompting Time to preview the new request and ask again.
    let refused = plugin.run(&["delete", "--item", "run-1", "--expect", &fingerprint]);
    assert_eq!(refused.code, 13);
    assert!(
        refused
            .err
            .contains("changed after you confirmed; nothing ran")
    );
    assert_eq!(plugin.run_ids(), ["run-1"]);
}

#[test]
fn expect_checks_the_rebuilt_request_not_the_file_a_later_preview_replaced() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, started_default());
    plugin.add_run("run-2", "failed", CREATED_AT, started_default());
    let fingerprint = plugin
        .run(&["delete", "--item", "run-1", "--print"])
        .fingerprint();
    plugin
        .run(&["delete", "--item", "run-2", "--print"])
        .fingerprint();
    assert_eq!(
        plugin
            .run(&["delete", "--item", "run-1", "--expect", &fingerprint])
            .code,
        0
    );
    assert_eq!(plugin.run_ids(), ["run-2"]);
}

#[test]
fn a_running_or_missing_run_is_refused_before_anything_is_saved() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "judging", CREATED_AT, json!({}));
    let running = plugin.run(&["delete", "--item", "run-1", "--print"]);
    assert_eq!(running.code, 1);
    assert!(running.err.contains("is judging; cancel it"));
    let missing = plugin.run(&["delete", "--item", "run-9", "--print"]);
    assert_eq!(missing.code, 1);
    assert!(missing.err.contains("There is no run run-9"));
    assert!(!plugin.state().join("delete-request.json").exists());
}

#[test]
fn delete_runs_only_through_the_confirmation() {
    let plugin = Plugin::new();
    assert_eq!(plugin.run(&["delete", "--item", "run-1"]).code, 2);
    // Prompting Time blocks only the full spellings, so no abbreviation is accepted.
    assert_eq!(plugin.run(&["delete", "--item", "run-1", "--pri"]).code, 2);
    assert_eq!(
        plugin
            .run(&["delete", "--item", "run-1", "--exp", "x"])
            .code,
        2
    );
}

#[test]
fn delete_confirms_several_runs_once_and_deletes_them_all() {
    let plugin = Plugin::new();
    for run_id in ["run-1", "run-2", "run-3"] {
        plugin.add_run(run_id, "failed", CREATED_AT, started_default());
    }
    let fingerprint = plugin
        .run(&items("delete", &["run-1", "run-2"], &["--print"]))
        .fingerprint();
    let request: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("delete-request.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        (&request["action"], &request["count"]),
        (&json!("delete"), &json!(2))
    );
    let ids: Vec<&Value> = request["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| &r["run_id"])
        .collect();
    assert_eq!(ids, [&json!("run-1"), &json!("run-2")]);
    let done = plugin.run(&items(
        "delete",
        &["run-1", "run-2"],
        &["--expect", &fingerprint],
    ));
    assert_eq!(done.out.trim(), "Deleted run-1, run-2.");
    assert_eq!(plugin.run_ids(), ["run-3"]);
}

#[test]
fn one_fingerprint_covers_every_run_so_a_change_to_any_refuses_all() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, started_default());
    plugin.add_run("run-2", "complete", CREATED_AT, started_default());
    let fingerprint = plugin
        .run(&items("delete", &["run-1", "run-2"], &["--print"]))
        .fingerprint();
    plugin.sql(
        "UPDATE runs SET reflection_review = '{\"status\": \"pending\"}' WHERE run_id = 'run-2'",
    );
    let refused = plugin.run(&items(
        "delete",
        &["run-1", "run-2"],
        &["--expect", &fingerprint],
    ));
    assert_eq!(refused.code, 13);
    assert!(
        refused
            .err
            .contains("delete 2 runs changed after you confirmed; nothing ran")
    );
    assert_eq!(plugin.run_ids(), ["run-1", "run-2"]);
}

#[test]
fn a_run_that_cant_be_deleted_refuses_the_whole_request() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, started_default());
    plugin.add_run("run-2", "judging", CREATED_AT, started_default());
    let refused = plugin.run(&items("delete", &["run-1", "run-2"], &["--print"]));
    assert_eq!(refused.code, 1);
    assert!(refused.err.contains("run-2 is judging; cancel it"));
    assert!(!plugin.state().join("delete-request.json").exists());
}

#[test]
fn a_run_given_twice_is_refused() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, started_default());
    let refused = plugin.run(&items("delete", &["run-1", "run-1"], &["--print"]));
    assert_eq!(refused.code, 1);
    assert!(refused.err.contains("--item run-1 is given more than once"));
}

#[test]
fn a_request_too_large_for_prompting_time_to_show_is_refused() {
    // Enough runs to pass 1 MiB even with a short run database path, as on Linux.
    let plugin = Plugin::new();
    let ids: Vec<String> = (0..4000).map(|index| format!("run-{index:04}")).collect();
    {
        let mut connection = rusqlite::Connection::open(plugin.db()).unwrap();
        let transaction = connection.transaction().unwrap();
        for id in &ids {
            transaction
                .execute(
                    "INSERT INTO runs (run_id, status, created_at) VALUES (?, 'failed', ?)",
                    (id, CREATED_AT),
                )
                .unwrap();
        }
        transaction.commit().unwrap();
    }
    let run_ids: Vec<&str> = ids.iter().map(String::as_str).collect();
    let refused = plugin.run(&items("delete", &run_ids, &["--print"]));
    assert_eq!(refused.code, 1);
    assert!(
        refused
            .err
            .contains("more than the 1 MiB Prompting Time shows in a confirmation")
    );
    assert!(refused.err.contains("check fewer runs"));
    assert!(!plugin.state().join("delete-request.json").exists());
    assert_eq!(plugin.run_ids().len(), 4000);
}
