//! The terminal `judge` command against the CES stand-in serving the synthetic Dataset and an
//! inference stand-in that answers every sliding-judging request validly from its prompt (ported
//! from tests/interfaces/test_cli_judge.py, with real reviews instead of a mocked runner);
//! scripts/shadow_judge.py checks the same output and requests against Python.

mod common;

use common::Plugin;
use common::inference::Inference;
use monopole_ces_fake::Fake;
use serde_json::{Value, json};

const DATASET: &str = include_str!("../../ces-fake/fixtures/dataset.json");
const PANEL: [&str; 4] = [
    "--judge-model",
    "wandb:GLM-5.3",
    "--judge-model",
    "wandb:gpt-oss-120b",
];

fn env<'a>(fake: &'a Fake, inference: &'a Inference) -> Vec<(&'a str, &'a str)> {
    vec![
        ("WEAVE_AGENT_SIGNALS_CES_URL", fake.url()),
        ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
        ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
        ("WANDB_API_KEY", "fake-key"),
        ("MONOPOLE_TEST_INFERENCE_BASE", &inference.url),
    ]
}

fn judge_writes(fake: &Fake) -> Vec<Value> {
    fake.requests()
        .into_iter()
        .filter(|r| r["method"] == "POST" && r["path"].as_str().unwrap().ends_with("/scores"))
        .collect()
}

#[test]
fn judge_writes_each_finished_review_under_its_panel_scorer() {
    let plugin = Plugin::new();
    let fake = Fake::start(serde_json::from_str(DATASET).unwrap());
    let inference = Inference::start(None);
    let args = [
        &["judge", "--since", "2000-01-01", "--limit", "4"][..],
        &PANEL,
    ]
    .concat();

    let ran = plugin.run_with(&args, &env(&fake, &inference));

    assert_eq!(ran.code, 0, "{}", ran.err);
    assert_eq!(
        ran.out,
        "Judged 3 sessions across 6 reviewer windows (18 rubric scores). Wrote 18.\n"
    );
    let writes = judge_writes(&fake);
    assert_eq!(writes.len(), 3, "one write per session");
    for write in &writes {
        let scores = write["body"]["scores"].as_array().unwrap();
        assert_eq!(scores.len(), 12, "a value and a details Score per rubric");
        let details = &scores[1]["value"]["details"];
        assert_eq!(details["review_status"], "complete");
        assert_eq!(
            details["requested_judge_models"],
            json!(["wandb:GLM-5.3", "wandb:gpt-oss-120b"])
        );
    }
    let auth: Vec<Value> = inference.seen.lock().unwrap().clone();
    assert!(!auth.is_empty());

    // A second run finds every panel Scorer already scored and writes nothing; --force writes.
    let again = plugin.run_with(&args, &env(&fake, &inference));
    assert_eq!(again.code, 0, "{}", again.err);
    assert!(again.out.ends_with("Wrote 0.\n"), "{}", again.out);
    assert_eq!(judge_writes(&fake).len(), 3);
    let forced = plugin.run_with(
        &[&args[..], &["--force", "--rubric", "judge.verification"]].concat(),
        &env(&fake, &inference),
    );
    assert_eq!(forced.code, 0, "{}", forced.err);
    assert!(forced.out.ends_with("Wrote 3.\n"), "{}", forced.out);
}

#[test]
fn a_failed_review_does_not_cancel_later_sessions() {
    let plugin = Plugin::new();
    let fake = Fake::start(serde_json::from_str(DATASET).unwrap());
    let inference = Inference::start(Some("pytest -q"));
    let args = [
        &["judge", "--since", "2000-01-01", "--limit", "4"][..],
        &PANEL,
    ]
    .concat();

    let ran = plugin.run_with(&args, &env(&fake, &inference));

    assert_eq!(ran.code, 1);
    assert_eq!(
        ran.out,
        "Judged 3 sessions across 6 reviewer windows (6 rubric scores). Wrote 6.\n  Errors: 2 (use -v for details)\n"
    );
    assert_eq!(ran.err.lines().count(), 2, "{}", ran.err);
    assert!(ran.err.starts_with("Error judging session "), "{}", ran.err);
    assert_eq!(
        judge_writes(&fake).len(),
        1,
        "only the finished session writes"
    );
}

#[test]
fn unknown_rubrics_and_judges_are_refused_before_ces() {
    let plugin = Plugin::new();
    let unreachable = [
        ("WEAVE_AGENT_SIGNALS_CES_URL", "http://127.0.0.1:9"),
        ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
        ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
        ("WANDB_API_KEY", "fake-key"),
    ];
    let rubric = plugin.run_with(
        &[
            &["judge", "--rubric", "judge.verification,judge.unknown"][..],
            &PANEL,
        ]
        .concat(),
        &unreachable,
    );
    assert_eq!(rubric.code, 2);
    assert!(
        rubric
            .out
            .starts_with("Unknown rubric(s): judge.unknown. Available: judge.verification, "),
        "{}",
        rubric.out
    );
    for (models, message) in [
        (vec!["wandb:nope"], "Unknown judge model: wandb:nope"),
        (
            vec!["wandb:GLM-5.3", "wandb:GLM-5.3"],
            "judge model IDs must be unique",
        ),
        (
            vec!["wandb:GLM-5.3"; 4],
            "judge_models must contain one through three models",
        ),
    ] {
        let mut args = vec!["judge"];
        for model in &models {
            args.extend(["--judge-model", model]);
        }
        let ran = plugin.run_with(&args, &unreachable);
        assert_eq!(ran.code, 2, "{models:?}");
        assert_eq!(ran.err, format!("Configuration error: {message}\n"));
    }
}
