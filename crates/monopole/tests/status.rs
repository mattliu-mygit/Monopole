//! `status`: Prompting Time's status format 2 (ported from `tests/plugin/test_status.py`).

mod common;

use common::*;
use serde_json::{Value, json};

const MANIFEST: &str = include_str!("../../../prompting-time-plugin.json");

fn by_id(printed: &Value) -> std::collections::HashMap<String, Value> {
    printed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| (item["id"].as_str().unwrap().to_string(), item.clone()))
        .collect()
}

#[test]
fn status_fits_the_manifests_groups_and_actions() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-failed",
        "failed",
        "2026-11-05T22:00:00+00:00",
        columns(&[started_default(), failed_judging()]),
    );
    plugin.add_run(
        "run-review",
        "complete",
        "2026-11-05T21:00:00+00:00",
        columns(&[
            started_default(),
            judged((0.75, 0.5)),
            reflected(Value::Null, Some("pending")),
        ]),
    );
    let mut judging = started_default();
    judging["judging_progress"] = json!({"status_message": "Judging 2 of 6 rubrics"});
    plugin.add_run(
        "run-judging",
        "judging",
        "2026-11-05T20:00:00+00:00",
        judging,
    );
    plugin.add_run(
        "run-done",
        "complete",
        "2026-11-05T19:00:00+00:00",
        columns(&[
            started_default(),
            judged((0.75, 0.5)),
            reflected(Value::Null, None),
        ]),
    );
    plugin.add_run(
        "run-draft",
        "created",
        "2026-11-05T23:00:00+00:00",
        json!({}),
    );
    let mut scored = started_default();
    scored["auto_run"] = json!(0);
    plugin.add_run("run-scored", "scoring", "2026-11-05T18:00:00+00:00", scored);

    let printed = plugin.run(&["status"]).json();

    let manifest: Value = serde_json::from_str(MANIFEST).unwrap();
    let groups: Vec<&Value> = manifest["status"]["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| &g["id"])
        .collect();
    let allowed = manifest["status"]["item_actions"].as_array().unwrap();
    let items = by_id(&printed);
    for item in items.values() {
        assert!(groups.contains(&&item["group"]));
        assert!(
            item["actions"]
                .as_array()
                .unwrap()
                .iter()
                .all(|a| allowed.contains(a))
        );
    }
    // A draft is still being set up by create-run, so Prompting Time does not list it.
    let mut ids: Vec<&String> = items.keys().collect();
    ids.sort();
    assert_eq!(
        ids,
        [
            "run-done",
            "run-failed",
            "run-judging",
            "run-review",
            "run-scored"
        ]
    );
    assert!(
        items["run-failed"]["detail"]
            .as_str()
            .unwrap()
            .starts_with("Session Outcome Quality failed:")
    );
    assert_eq!(
        items["run-review"]["detail"],
        "A proposal waits for your review · predicted 0.35 vs 0.15 now · 2 ratings · mean 0.62"
    );
    assert_eq!(
        items["run-judging"],
        json!({
            "id": "run-judging", "group": "running", "title": "Fix the flaky login test",
            "detail": "Judging 2 of 6 rubrics", "dot": "running", "project": null,
            "updated_at": "2026-11-05T20:00:00+00:00", "route": "/runs/run-judging",
            "actions": ["cancel", "rerun"],
        })
    );
    assert_eq!(
        (&items["run-done"]["actions"], &items["run-done"]["dot"]),
        (&json!(["rerun", "delete"]), &json!("success"))
    );
    let scored = &items["run-scored"];
    assert_eq!(
        (&scored["group"], &scored["dot"], &scored["detail"]),
        (
            &json!("waiting"),
            &json!("attention"),
            &json!("Ready to judge — Continue to start")
        )
    );
    assert_eq!(scored["actions"], json!(["continue", "cancel", "rerun"]));
    // A waiting run isn't counted as running.
    assert_eq!(
        printed["agent"],
        json!({"words": "Running 1 run", "dot": "running"})
    );
    assert_eq!(printed["blockers"], json!([]));
    assert_eq!(printed["format"], 2);
}

#[test]
fn status_lists_the_newest_50_and_says_it_left_the_rest_out() {
    let plugin = Plugin::new();
    for index in 0..51 {
        let created = format!("2026-11-01T{:02}:{:02}:00+00:00", index / 60, index % 60);
        plugin.add_run(&format!("run-{index:02}"), "complete", &created, json!({}));
    }
    let printed = plugin.run(&["status"]).json();
    assert_eq!(printed["items"].as_array().unwrap().len(), 50);
    assert_eq!(printed["items"][0]["id"], "run-50");
    assert_eq!(printed["truncated"], true);
    // TZ=UTC in the harness.
    assert_eq!(
        printed["agent"],
        json!({"words": "Idle · last run Nov 1, 12:50 AM", "dot": "idle"})
    );
}

fn save_check(plugin: &Plugin, hours_ago: i64, providers: Value) {
    let checked_at = jiff::Timestamp::now() - jiff::SignedDuration::from_hours(hours_ago);
    plugin.write_state(
        "providers.json",
        &json!({"format": 1, "checked_at": checked_at.to_string(), "providers": providers}),
    );
}

#[test]
fn a_recent_check_that_found_providers_signed_out_blocks_every_run() {
    let plugin = Plugin::new();
    save_check(
        &plugin,
        1,
        json!([
            {"id": "codex", "title": "Codex", "state": "signed_out", "detail": "Not logged in"},
            {"id": "wandb", "title": "W&B Inference", "state": "no_key", "detail": null},
            {"id": "openai", "title": "OpenAI", "state": "no_key", "detail": null},
            {"id": "devin", "title": "Devin", "state": "not_installed", "detail": null},
        ]),
    );
    let printed = plugin.run(&["status"]).json();
    assert_eq!(
        printed["blockers"],
        json!([
            {"id": "codex-signed-out", "title": "Codex is signed out", "dot": "error", "route": "/providers", "action": "check-providers"},
            {"id": "wandb-no-key", "title": "No W&B API key", "dot": "error", "route": "/providers", "action": "check-providers"},
        ])
    );
    assert_eq!(
        printed["agent"],
        json!({"words": "Idle · no runs yet · 2 blockers", "dot": "error"})
    );
}

#[test]
fn a_check_older_than_a_day_blocks_nothing() {
    let plugin = Plugin::new();
    save_check(
        &plugin,
        25,
        json!([{"id": "codex", "title": "Codex", "state": "signed_out", "detail": null}]),
    );
    assert_eq!(plugin.run(&["status"]).json()["blockers"], json!([]));
}

#[test]
fn providers_prints_the_last_check_and_a_dead_sign_in_as_stopped() {
    let plugin = Plugin::new();
    assert_eq!(
        plugin.run(&["providers"]).json(),
        json!({"format": 1, "checked_at": null, "providers": [], "sign_in": null})
    );
    plugin.write_state(
        "sign-in.json",
        &json!({"provider": "codex", "state": "waiting", "pid": 999_999_999}),
    );
    let sign_in = &plugin.run(&["providers"]).json()["sign_in"];
    assert_eq!(
        *sign_in,
        json!({"provider": "codex", "state": "stopped", "pid": 999_999_999, "message": "The sign-in stopped without finishing."})
    );
}

#[test]
fn tools_reads_a_tool_whose_process_is_gone_as_stopped() {
    let plugin = Plugin::new();
    assert_eq!(
        plugin.run(&["tools"]).json(),
        json!({"format": 1, "tools": {}})
    );
    plugin.write_state(
        "tools.json",
        &json!({"score": {"state": "running", "pid": 999_999_999, "output": null}, "monitor": {"state": "done", "output": "ok"}}),
    );
    assert_eq!(
        plugin.run(&["tools"]).json()["tools"],
        json!({
            "score": {"state": "stopped", "pid": 999_999_999, "output": "The tool stopped without finishing."},
            "monitor": {"state": "done", "output": "ok"},
        })
    );
}
