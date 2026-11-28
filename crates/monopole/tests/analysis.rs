//! `trends` and the `insights` tool against the CES stand-in serving the synthetic Dataset;
//! scripts/shadow_ces.py checks the same answers and requests against Python.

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

#[test]
fn trends_summarize_every_rating_with_day_trends_and_coaching() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let found = run(&plugin, &fake, &["trends"]).json();

    let scorers: Vec<&str> = found["summary"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["scorer"].as_str().unwrap())
        .collect();
    assert!(scorers.contains(&"judge.verification.panel-aaaa000001"));
    assert!(
        !scorers
            .iter()
            .any(|s| s.starts_with("measure.") || s.starts_with("dim."))
    );
    let configs: Vec<&str> = found["ab_leaderboard"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["config_version"].as_str().unwrap())
        .collect();
    assert_eq!(configs, ["cfg-a", "cfg-b", "unknown"]);
    assert!(!found["trends"].as_array().unwrap().is_empty());
    let coaching = found["coaching_markdown"].as_str().unwrap();
    assert!(coaching.starts_with("# Coaching Digest"));
    assert!(coaching.contains("## Behavioral feedback"));
    // CES has no stddev aggregation, so each continuous Scorer gets a value histogram.
    assert!(fake.requests().iter().any(|r| {
        r["body"]["name"]
            .as_str()
            .is_some_and(|n| n.starts_with("monopole efficiency values by config"))
    }));
}

#[test]
fn a_dataset_without_the_day_field_is_refused_with_how_to_fix_it() {
    let mut old = dataset();
    for case in old["cases"].as_array_mut().unwrap() {
        case["input"].as_object_mut().unwrap().remove("day");
    }
    let (plugin, fake) = (Plugin::new(), Fake::start(old));

    let ran = run(&plugin, &fake, &["trends"]);

    assert_eq!(ran.code, 1, "{}", ran.err);
    assert!(
        ran.err
            .contains("predates weave-agent-adapter's `day` field")
    );
}

#[test]
fn insights_record_their_tables_and_text_in_tools_json() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));

    let found = run(&plugin, &fake, &["insights", "--kind", "judges"]).json();

    assert_eq!(found["tool"], json!("insights"));
    assert_eq!(found["state"], json!("done"));
    assert_eq!(found["args"], json!({"kind": "judges"}));
    assert_eq!(found["tables"][0]["title"], json!("Judge agreement"));
    assert!(
        found["output"]
            .as_str()
            .unwrap()
            .starts_with("Judge agreement")
    );
    let kept: Value =
        serde_json::from_str(&std::fs::read_to_string(plugin.state().join("tools.json")).unwrap())
            .unwrap();
    assert_eq!(kept["insights"]["tables"], found["tables"]);
    let tools = run(&plugin, &fake, &["tools"]).json();
    assert_eq!(tools["tools"]["insights"]["state"], json!("done"));
}

#[test]
fn a_failed_insight_is_recorded_as_the_tools_output() {
    let plugin = Plugin::new();

    let found = plugin.run(&["insights", "--kind", "segments"]).json();

    assert_eq!(found["state"], json!("failed"));
    assert_eq!(found["exit_code"], json!(1));
    assert_eq!(found["tables"], json!([]));
    assert!(
        found["output"]
            .as_str()
            .unwrap()
            .starts_with("ConfigurationError: CES needs")
    );
}

#[test]
fn an_unknown_insight_kind_is_a_usage_error() {
    let ran = Plugin::new().run(&["insights", "--kind", "nope"]);
    assert_eq!(ran.code, 2);
}

#[test]
fn a_value_histogram_too_large_for_ces_falls_back_to_a_conservative_stddev() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let exact = run(&plugin, &fake, &["analyze"]);
    assert_eq!(exact.code, 0, "{}", exact.err);
    assert!(!exact.out.contains(", conservative"), "{}", exact.out);

    let mut refused = dataset();
    refused["faults"] = json!({"histogram_too_large": true});
    let (plugin, fake) = (Plugin::new(), Fake::start(refused));
    let bounded = run(&plugin, &fake, &["analyze"]);

    assert_eq!(bounded.code, 0, "{}", bounded.err);
    assert!(bounded.out.contains(", conservative"), "{}", bounded.out);
    // Only the stddevs change; every count and mean is the same.
    let strip = |text: &str| text.replace(", conservative", "");
    assert_eq!(
        strip(&bounded.out).lines().count(),
        exact.out.lines().count()
    );
}
