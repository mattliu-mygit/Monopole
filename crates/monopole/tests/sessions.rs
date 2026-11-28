//! `sessions` and `session-estimates` against the CES stand-in (`monopole-ces-fake`) serving the
//! synthetic Dataset; scripts/shadow_ces.py checks the same answers and requests against Python.

mod common;

use common::{Plugin, Ran};
use monopole_ces_fake::Fake;
use serde_json::{Value, json};

const DATASET: &str = include_str!("../../ces-fake/fixtures/dataset.json");

fn dataset() -> Value {
    serde_json::from_str(DATASET).unwrap()
}

fn run(plugin: &Plugin, fake: &Fake, args: &[&str]) -> Ran {
    plugin.run_with(
        args,
        &[
            ("WEAVE_AGENT_SIGNALS_CES_URL", fake.url()),
            ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
            ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
            ("WANDB_API_KEY", "fake-key"),
        ],
    )
}

fn creates(fake: &Fake) -> usize {
    fake.requests()
        .iter()
        .filter(|r| r["method"] != "GET" && !r["path"].as_str().unwrap().ends_with("/search"))
        .filter(|r| !r["path"].as_str().unwrap().ends_with("/queries"))
        .count()
}

#[test]
fn sessions_lists_the_newest_evaluable_sessions_with_their_low_turn_scores() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let found = run(&plugin, &fake, &["sessions", "--limit", "3"]).json();

    let ids: Vec<&str> = found["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["conversation_id"].as_str().unwrap())
        .collect();
    // 01a3-traj-05 is a background task, not an agent session, so it is skipped.
    assert_eq!(ids, ["01a3-traj-06", "01a3-traj-04", "01a3-traj-03"]);
    assert_eq!(found["truncated"], json!(true));
    let evidence = &found["sessions"][1]["signal_evidence"];
    assert!(
        evidence
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["rating"].as_f64().unwrap() <= 0.5)
    );
}

#[test]
fn a_second_action_reuses_the_kept_catalog_instead_of_setting_it_up() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let first = run(&plugin, &fake, &["sessions", "--limit", "2"]).json();
    let setup = creates(&fake);
    assert_eq!(
        setup,
        2 + 2 * 18 + 2,
        "two Evaluations, 36 Scorers, two selections"
    );

    let again = run(&plugin, &fake, &["sessions", "--limit", "2"]).json();

    assert_eq!(again, first);
    assert_eq!(
        creates(&fake),
        setup,
        "no create or selection the second time"
    );
}

#[test]
fn a_kept_catalog_ces_no_longer_knows_is_set_up_again() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let first = run(&plugin, &fake, &["sessions", "--limit", "2"]).json();
    let path = plugin.state().join("ces-catalog.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut kept: Value = serde_json::from_str(&text).unwrap();
    for entry in kept.as_object_mut().unwrap().values_mut() {
        entry["turns_evaluation_id"] = json!("evaluation-deleted");
    }
    std::fs::write(&path, kept.to_string()).unwrap();

    let again = run(&plugin, &fake, &["sessions", "--limit", "2"]).json();

    assert_eq!(again, first);
    let kept: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let entry = kept.as_object().unwrap().values().next().unwrap();
    assert_ne!(entry["turns_evaluation_id"], json!("evaluation-deleted"));
}

#[test]
fn pages_shrink_when_ces_refuses_a_large_page() {
    let mut faulty = dataset();
    faulty["faults"] = json!({"storage_limit": 40});
    let (plugin, fake) = (Plugin::new(), Fake::start(faulty));

    let found = run(&plugin, &fake, &["sessions", "--limit", "2"]).json();

    assert_eq!(found["sessions"].as_array().unwrap().len(), 2);
    let limits: Vec<u64> = fake
        .requests()
        .iter()
        .filter(|r| r["path"].as_str().unwrap().ends_with("/rows/search"))
        .map(|r| r["body"]["limit"].as_u64().unwrap())
        .collect();
    assert_eq!(&limits[..6], [1000, 500, 250, 125, 62, 31]);
}

#[test]
fn a_bad_window_is_refused_before_ces_is_read() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    for (args, message) in [
        (
            vec!["--timezone", "Nope/Zone"],
            "Unknown IANA timezone: Nope/Zone",
        ),
        (
            vec!["--since", "2026-11-14"],
            "Selection boundaries must include a timezone offset",
        ),
        (
            vec!["--since", "yesterday"],
            "Cannot parse datetime: yesterday",
        ),
        (
            vec![
                "--since",
                "2026-11-14T00:00:00Z",
                "--until",
                "2026-11-13T00:00:00Z",
            ],
            "since must not be after until",
        ),
        (vec!["--limit", "0"], "--limit must be from 1 to 100."),
    ] {
        let ran = run(&plugin, &fake, &[&["sessions"], args.as_slice()].concat());
        assert_eq!((ran.code, ran.err.trim()), (1, message));
    }
    assert!(fake.requests().is_empty());
}

#[test]
fn without_ces_settings_the_action_is_a_configuration_error() {
    let ran = Plugin::new().run(&["sessions"]);
    assert_eq!(ran.code, 2, "{}", ran.err);
    assert!(ran.err.starts_with("Configuration error: CES needs"));
}

#[test]
fn estimates_count_each_known_sessions_rendered_turns_and_leave_out_unknown_ones() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let found = run(
        &plugin,
        &fake,
        &["session-estimates", "01a3-traj-00", "nope", "01a3-traj-00"],
    )
    .json();

    let estimates = found.as_object().unwrap();
    assert_eq!(estimates.keys().collect::<Vec<_>>(), ["01a3-traj-00"]);
    let counts = &found["01a3-traj-00"];
    assert_eq!(
        counts.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["utf8_bytes_div_3", "o200k_base", "o200k_harmony"]
    );
    let turns = counts["o200k_base"]["turn_tokens"].as_array().unwrap();
    assert_eq!(turns.len(), 2);
    assert_eq!(counts["o200k_base"], counts["o200k_harmony"]);
}

#[test]
fn a_ces_error_exits_3() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let elsewhere = format!("{}/elsewhere", fake.url());
    let ran = plugin.run_with(
        &["sessions"],
        &[
            ("WEAVE_AGENT_SIGNALS_CES_URL", elsewhere.as_str()),
            ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
            ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
            ("WANDB_API_KEY", "fake-key"),
        ],
    );
    assert_eq!(ran.code, 3, "{}", ran.err);
}
