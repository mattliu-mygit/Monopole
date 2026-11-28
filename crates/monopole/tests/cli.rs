//! The terminal commands `inspect`, `analyze`, `reflect`, and terminal `score`, `backfill`, and
//! `monitor` against the CES stand-in serving the synthetic Dataset. The expected output is what
//! the Python CLI printed for the same commands (fixtures/cli-golden.json, saved by the retired
//! scripts/shadow_cli.py, which also compared the requests each side sent).

mod common;

use std::path::Path;

use common::inference::Inference;
use common::{Plugin, Ran};
use monopole_ces_fake::Fake;
use serde_json::{Value, json};

const DATASET: &str = include_str!("../../ces-fake/fixtures/dataset.json");
const GOLDEN: &str = include_str!("fixtures/cli-golden.json");
const AGENTS: &str = "# Project\n\nRun the tests.\n";

fn dataset() -> Value {
    serde_json::from_str(DATASET).unwrap()
}

fn registry(folder: &Path, name: &str, id: &str, file: &str) -> String {
    let path = folder.join(name);
    let document = json!({"schema_version": "1",
                          "targets": [{"kind": "file", "id": id, "path": file}]});
    std::fs::write(&path, document.to_string()).unwrap();
    path.display().to_string()
}

fn run(plugin: &Plugin, fake: &Fake, args: &[String], extra: &[(&str, &str)]) -> Ran {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut env = vec![
        ("PATH", "/usr/bin:/bin"),
        ("WEAVE_AGENT_SIGNALS_CES_URL", fake.url()),
        ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "wandb/fake"),
        ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
        (
            "WEAVE_AGENT_ADAPTER_EVALUATIONS_STATE",
            "/nonexistent/none.json",
        ),
        ("WANDB_API_KEY", "fake-key"),
        (
            "WEAVE_AGENT_SIGNALS_PASS_ID",
            "00000000-0000-4000-8000-00000000beef",
        ),
    ];
    env.extend_from_slice(extra);
    plugin.run_with(&args, &env)
}

#[test]
fn terminal_commands_print_what_the_python_cli_printed() {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let first_session = dataset()["trajectories"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["parent_trajectory_id"].is_null())
        .unwrap()["trajectory_id"]
        .as_str()
        .unwrap()
        .to_string();
    let shared = tempfile::tempdir().unwrap();
    std::fs::write(shared.path().join("AGENTS.md"), AGENTS).unwrap();
    let registry_path = registry(shared.path(), "targets.json", "project-agents", "AGENTS.md");
    let empty = registry(shared.path(), "empty.json", "gone", "GONE.md");
    let cases = golden["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for case in cases {
        let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
        let tmp = plugin.folder.path().display().to_string();
        let resolved = std::fs::canonicalize(plugin.folder.path())
            .unwrap()
            .display()
            .to_string();
        let commands = case["commands"].as_array().unwrap();
        for (command, step) in commands.iter().zip(case["steps"].as_array().unwrap()) {
            let args: Vec<String> = command
                .as_array()
                .unwrap()
                .iter()
                .map(|a| {
                    a.as_str()
                        .unwrap()
                        .replace("{tmp}", &tmp)
                        .replace("{registry}", &registry_path)
                        .replace("{empty_registry}", &empty)
                        .replace("{first_session}", &first_session)
                })
                .collect();
            // Every command starts without a kept catalog, as Python did.
            let _ = std::fs::remove_dir_all(plugin.folder.path().join("state"));
            let ran = run(&plugin, &fake, &args, &[]);
            let err = ran.err.replace(&resolved, "<tmp>").replace(&tmp, "<tmp>");
            let label = args.join(" ");
            assert_eq!(
                ran.out,
                step["stdout"].as_str().unwrap(),
                "stdout of {label}"
            );
            assert_eq!(err, step["stderr"].as_str().unwrap(), "stderr of {label}");
            assert_eq!(
                i64::from(ran.code),
                step["exit"].as_i64().unwrap(),
                "exit of {label}"
            );
        }
    }
}

#[test]
fn reflect_previews_a_proposal_and_writes_nothing() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let inference = Inference::start(None);
    let folder = plugin.folder.path();
    std::fs::write(folder.join("CLAUDE.md"), AGENTS).unwrap();
    let registry = registry(folder, "targets.json", "claude", "CLAUDE.md");
    let args: Vec<String> = [
        "reflect",
        "--target-registry",
        &registry,
        "--candidate-budget",
        "2",
    ]
    .iter()
    .map(|a| a.to_string())
    .collect();

    let ran = run(
        &plugin,
        &fake,
        &args,
        &[("MONOPOLE_TEST_INFERENCE_BASE", &inference.url)],
    );

    assert_eq!(ran.code, 0, "{}", ran.err);
    assert!(ran.out.starts_with("Current state:\n# Coaching Digest"));
    assert!(ran.out.contains("Found 1 managed target(s): file:claude\n"));
    // The stand-in scores the proposal no better than the baseline.
    assert!(ran.out.contains(
        "Kept the current baseline because none of the generated candidates scored higher."
    ));
    assert!(
        ran.out
            .ends_with("generate its own proposal for review and promotion.\n")
    );
    assert_eq!(
        std::fs::read_to_string(folder.join("CLAUDE.md")).unwrap(),
        AGENTS
    );
    assert!(!inference.seen.lock().unwrap().is_empty());
    // Reflect only reads CES.
    assert!(
        !fake.requests().iter().any(|r| r["method"] == "POST"
            && r["path"].as_str().unwrap_or_default().ends_with("/scores"))
    );
}

#[test]
fn plugin_runs_refuse_terminal_only_flags() {
    let (plugin, fake) = (Plugin::new(), Fake::start(dataset()));
    let args: Vec<String> = ["score", "--print", "--force"]
        .iter()
        .map(|a| a.to_string())
        .collect();

    let ran = run(&plugin, &fake, &args, &[]);

    assert_eq!(ran.code, 2);
    assert!(ran.err.contains("are for terminal runs"), "{}", ran.err);
    assert!(fake.requests().is_empty());
}
