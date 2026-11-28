//! The `score`, `backfill`, and `monitor` tools against the CES stand-in serving the synthetic
//! Dataset (ported from tests/plugin/test_tools.py, with the real commands instead of fakes);
//! scripts/shadow_ces.py checks the same output and requests, Score bodies and keys included,
//! against Python.

mod common;

use common::{Plugin, Ran};
use monopole_ces_fake::Fake;
use serde_json::{Value, json};

const DATASET: &str = include_str!("../../ces-fake/fixtures/dataset.json");
const PASS: &str = "00000000-0000-4000-8000-0000000000aa";

fn dataset() -> Value {
    serde_json::from_str(DATASET).unwrap()
}

fn env(url: &str) -> Vec<(&str, &str)> {
    vec![
        ("WEAVE_AGENT_SIGNALS_CES_URL", url),
        ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
        ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
        ("WANDB_API_KEY", "fake-key"),
        ("WEAVE_AGENT_SIGNALS_PASS_ID", PASS),
    ]
}

/// `--print`, then `--expect` with its fingerprint, as Prompting Time runs a confirmed action.
fn confirmed(plugin: &Plugin, url: &str, args: &[&str]) -> Ran {
    let fingerprint = plugin
        .run_with(&[args, &["--print"]].concat(), &env(url))
        .fingerprint();
    plugin.run_with(&[args, &["--expect", &fingerprint]].concat(), &env(url))
}

fn score_writes(fake: &Fake) -> Vec<Value> {
    fake.requests()
        .into_iter()
        .filter(|r| r["method"] == "POST" && r["path"].as_str().unwrap().ends_with("/scores"))
        .collect()
}

#[test]
fn score_confirms_then_writes_scores_under_one_pass_and_records_it() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let preview = plugin.run_with(&["score", "--hours", "168", "--print"], &env(fake.url()));
    preview.fingerprint();
    let request: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("score-request.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(request["hours"], 168);
    assert_eq!(request["scope"], "team/project");
    assert!(
        score_writes(&fake).is_empty(),
        "nothing runs before the confirmation"
    );

    let ran = confirmed(&plugin, fake.url(), &["score", "--hours", "168"]);

    let printed = ran.json();
    assert_eq!(printed["state"], "done");
    assert_eq!(printed["exit_code"], 0);
    let output = printed["output"].as_str().unwrap();
    assert!(output.starts_with("Scored "), "{output}");
    let writes = score_writes(&fake);
    assert!(!writes.is_empty());
    for write in &writes {
        let key = write["key"].as_str().unwrap();
        assert!(key.starts_with(&format!("score-v2:{PASS}:")), "{key}");
        // Each Score is its value and its details, on one target.
        let scores = write["body"]["scores"].as_array().unwrap();
        assert_eq!(scores.len() % 2, 0);
    }
    let tools: Value =
        serde_json::from_str(&std::fs::read_to_string(plugin.state().join("tools.json")).unwrap())
            .unwrap();
    assert_eq!(tools["score"]["state"], "done");

    // A second pass finds every Score it would write already there.
    let before = writes.len();
    let again = confirmed(&plugin, fake.url(), &["score", "--hours", "168"]).json();
    assert_eq!(again["state"], "done");
    assert_eq!(score_writes(&fake).len(), before);
    assert!(again["output"].as_str().unwrap().contains("Wrote 0."));
}

#[test]
fn backfill_scores_whole_days_and_refuses_bad_ranges() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let ran = confirmed(&plugin, fake.url(), &["backfill", "--start", "2026-11-01"]);

    let output = ran.json()["output"].as_str().unwrap().to_string();
    assert!(output.starts_with("Backfilled "), "{output}");
    assert!(output.contains("Bash coverage: "), "{output}");
    let refused = plugin.run_with(
        &[
            "backfill",
            "--start",
            "2026-10-31",
            "--end",
            "2026-10-01",
            "--print",
        ],
        &env(fake.url()),
    );
    assert_eq!(refused.code, 1);
    assert!(refused.err.contains("--end must be on or after --start"));
    let bad = plugin.run_with(
        &["backfill", "--start", "11/01", "--print"],
        &env(fake.url()),
    );
    assert_eq!(bad.code, 1);
    assert!(
        bad.err
            .contains("--start must be a date such as 2026-11-01, not '11/01'.")
    );
}

#[test]
fn an_empty_range_writes_nothing() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let ran = confirmed(&plugin, fake.url(), &["backfill", "--start", "2027-01-01"]);

    assert_eq!(ran.json()["output"], "No turns found in date range.");
    assert!(score_writes(&fake).is_empty());
}

#[test]
fn monitor_alerts_once_and_keeps_its_state_in_the_state_folder() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let first = confirmed(&plugin, fake.url(), &["monitor"]).json();

    let output = first["output"].as_str().unwrap();
    assert!(output.contains("ALERT trend down: "), "{output}");
    assert!(output.ends_with("new significant regression(s) alerted."));
    let state: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("monitor-state.json")).unwrap(),
    )
    .unwrap();
    assert!(!state.as_array().unwrap().is_empty());
    let second = confirmed(&plugin, fake.url(), &["monitor"]).json();
    assert!(
        second["output"]
            .as_str()
            .unwrap()
            .starts_with("No new significant regressions (")
    );
}

#[test]
fn a_failed_webhook_post_is_not_marked_so_the_alert_is_sent_again() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let saved = plugin.run(&[
        "save-settings",
        &json!({"alert_webhook": "https://127.0.0.1:9/hook"}).to_string(),
    ]);
    assert_eq!(saved.code, 0, "{}", saved.err);
    let preview = plugin.run_with(&["monitor", "--print"], &env(fake.url()));
    preview.fingerprint();
    let request: Value = serde_json::from_str(
        &std::fs::read_to_string(plugin.state().join("monitor-request.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(request["webhook_host"], "127.0.0.1:9");

    let ran = confirmed(&plugin, fake.url(), &["monitor"]).json();

    let output = ran["output"].as_str().unwrap();
    assert!(output.contains("Alert webhook failed for "), "{output}");
    assert!(output.ends_with("0 new significant regression(s) alerted."));
    let again = confirmed(&plugin, fake.url(), &["monitor"]).json();
    assert!(again["output"].as_str().unwrap().contains("ALERT "));
}

#[test]
fn monitor_asks_again_when_the_webhook_changed_after_the_confirmation() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let fingerprint = plugin
        .run_with(&["monitor", "--print"], &env(fake.url()))
        .fingerprint();
    plugin.run(&[
        "save-settings",
        &json!({"alert_webhook": "https://hooks.example/abc"}).to_string(),
    ]);

    let ran = plugin.run_with(&["monitor", "--expect", &fingerprint], &env(fake.url()));

    assert_eq!(ran.code, 13, "{}", ran.err);
}

#[test]
fn a_failing_tool_is_recorded_as_failed_with_its_error() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    // A URL under another path, where the stand-in answers every request 404.
    let url = format!("{}/elsewhere", fake.url());

    let ran = confirmed(&plugin, &url, &["backfill", "--start", "2026-11-01"]).json();

    assert_eq!(ran["state"], "failed");
    assert_eq!(ran["exit_code"], 1);
    assert!(
        ran["output"]
            .as_str()
            .unwrap()
            .starts_with("CesError: CES answered HTTP 404")
    );
}

#[test]
fn a_running_tool_is_not_started_twice() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    plugin.write_state(
        "tools.json",
        &json!({"score": {"state": "running", "pid": std::process::id()}}),
    );

    let fingerprint = plugin
        .run_with(&["score", "--print"], &env(fake.url()))
        .fingerprint();
    let ran = plugin.run_with(&["score", "--expect", &fingerprint], &env(fake.url()));

    assert_eq!(ran.code, 1);
    assert!(ran.err.contains("score is already running"));
}
