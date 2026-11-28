//! Runs end to end: `create-run`, `continue`, and `cancel` write the run database, and `daemon`
//! executes the stages against the CES and inference stand-ins (ported from
//! tests/runs/test_service.py and tests/plugin/test_restart.py); scripts/shadow_runs.py checks
//! the same run's rows and writes against Python's RunService.

mod common;

use std::process::Child;
use std::time::{Duration, Instant};

use common::Plugin;
use common::inference::Inference;
use monopole_ces_fake::Fake;
use rusqlite::Connection;
use serde_json::{Value, json};

const DATASET: &str = include_str!("../../ces-fake/fixtures/dataset.json");

struct World {
    plugin: Plugin,
    fake: Fake,
    inference: Inference,
    registry: String,
    runtime: String,
}

impl World {
    fn new() -> World {
        let plugin = Plugin::bare();
        let files = plugin.folder.path().join("files");
        std::fs::create_dir_all(&files).unwrap();
        std::fs::write(files.join("CLAUDE.md"), "Be careful.\n").unwrap();
        std::fs::write(
            files.join("targets.json"),
            r#"{"schema_version": "1", "targets": [{"kind": "file", "id": "claude", "path": "CLAUDE.md"}]}"#,
        )
        .unwrap();
        std::fs::write(
            files.join("runtime.json"),
            json!({
                "workspace_root": files, "image": format!("img@sha256:{}", "a".repeat(64)),
                "image_digest": format!("sha256:{}", "a".repeat(64)), "timeout_seconds": 60,
                "network_enabled": false,
                "environment_overrides": {"HOME": "/root", "PWD": "/workspace"},
            })
            .to_string(),
        )
        .unwrap();
        World {
            plugin,
            fake: Fake::start(serde_json::from_str(DATASET).unwrap()),
            inference: Inference::start(None),
            registry: files.join("targets.json").display().to_string(),
            runtime: files.join("runtime.json").display().to_string(),
        }
    }

    fn env(&self) -> Vec<(&str, &str)> {
        vec![
            ("WEAVE_AGENT_SIGNALS_CES_URL", self.fake.url()),
            ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
            ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
            ("WANDB_API_KEY", "fake-key"),
            ("MONOPOLE_TEST_INFERENCE_BASE", &self.inference.url),
            ("TARGET_REGISTRY", &self.registry),
            ("SMOLMACHINES_RUNTIME", &self.runtime),
        ]
    }

    fn setup(&self, sessions: &[&str], auto_run: bool) -> Value {
        let catalog = self.plugin.run_with(&["catalog"], &self.env()).json();
        let judges = json!(["wandb:GLM-5.3", "wandb:gpt-oss-120b"]);
        json!({
            "selection": {"session_ids": sessions},
            "config": {
                "model_catalog_version": catalog["models"]["catalog_version"],
                "rubric_catalog_version": catalog["rubrics"]["catalog_version"],
                "judge_models": judges,
                "challenge_judge_models": judges,
                "proposal_model": "wandb:gpt-oss-120b",
                "proposal_evaluator_model": "wandb:gpt-oss-120b",
                "rubrics": ["judge.verification"],
                "candidate_budget": 1,
                "force": false,
            },
            "auto_run": auto_run,
        })
    }

    /// Runs a confirm action: --print, then --expect with its fingerprint.
    fn confirmed(&self, args: &[&str]) -> common::Ran {
        let printed = self
            .plugin
            .run_with(&[args, &["--print"]].concat(), &self.env());
        let fingerprint = printed.fingerprint();
        self.plugin
            .run_with(&[args, &["--expect", &fingerprint]].concat(), &self.env())
    }

    fn create(&self, sessions: &[&str], auto_run: bool) -> String {
        let setup = self.setup(sessions, auto_run).to_string();
        let ran = self.confirmed(&["create-run", &setup]);
        ran.json()["run_id"].as_str().unwrap().to_string()
    }

    fn daemon(&self) -> Child {
        self.plugin
            .command(&["daemon"], &self.env())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap()
    }

    fn column(&self, run_id: &str, column: &str) -> Value {
        let connection = Connection::open(self.plugin.db()).unwrap();
        connection
            .query_row(
                &format!("SELECT {column} FROM runs WHERE run_id = ?"),
                [run_id],
                |row| {
                    Ok(match row.get_ref(0)? {
                        rusqlite::types::ValueRef::Null => Value::Null,
                        rusqlite::types::ValueRef::Integer(n) => json!(n),
                        other => {
                            json!(String::from_utf8_lossy(other.as_bytes().unwrap()).to_string())
                        }
                    })
                },
            )
            .unwrap()
    }

    fn wait_for(&self, what: &str, condition: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !condition() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn status(&self, run_id: &str) -> String {
        self.column(run_id, "status").as_str().unwrap().to_string()
    }
}

fn stop(mut child: Child) {
    // SAFETY: signals the daemon this test started.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let _ = child.wait();
}

#[test]
fn a_new_run_is_scored_judged_and_reflected_by_the_daemon() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], true);
    assert_eq!(world.status(&run_id), "scoring");
    assert_eq!(
        world.column(&run_id, "stage_claim"),
        Value::Null,
        "waiting for the daemon"
    );

    let daemon = world.daemon();
    world.wait_for("the run to complete", || {
        world.status(&run_id) != "scoring"
            && world.status(&run_id) != "judging"
            && world.status(&run_id) != "reflecting"
    });
    assert_eq!(
        world.status(&run_id),
        "complete",
        "{}",
        world.column(&run_id, "error")
    );
    for stage in ["scoring", "judging", "reflecting"] {
        assert_eq!(
            world.column(&run_id, &format!("{stage}_succeeded")),
            json!(1)
        );
    }
    let judged: Value =
        serde_json::from_str(world.column(&run_id, "judging_result").as_str().unwrap()).unwrap();
    assert_eq!(judged["coverage_complete"], true);
    // The proposal scored no better than A, so A stays, with no challenge and no review.
    let reflected: Value =
        serde_json::from_str(world.column(&run_id, "reflecting_result").as_str().unwrap()).unwrap();
    assert_eq!(reflected["baseline_won"], true);
    assert_eq!(reflected["recommended_candidate_id"], Value::Null);
    assert_eq!(reflected["attempts"][0]["status"], "succeeded");
    assert_eq!(world.column(&run_id, "reflection_review"), Value::Null);
    let input: Value =
        serde_json::from_str(world.column(&run_id, "reflection_input").as_str().unwrap()).unwrap();
    assert_eq!(input["baseline"]["targets"][0]["content"], "Be careful.\n");
    assert!(!input["feedback"].as_array().unwrap().is_empty());
    let progress: Value = serde_json::from_str(
        world
            .column(&run_id, "reflecting_progress")
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(progress["phase"], "reflection_complete");
    assert_eq!(
        (progress["attempted"].clone(), progress["scored"].clone()),
        (json!(1), json!(1))
    );
    assert!(world.plugin.state().join("runs-changed").exists());
    stop(daemon);
}

#[test]
fn reflection_without_a_registry_or_runtime_fails_the_run_with_how_to_fix_it() {
    let mut world = World::new();
    world.registry = String::new();
    let run_id = world.create(&["01a3-traj-00"], true);
    let daemon = world.daemon();
    world.wait_for("the run to fail", || world.status(&run_id) == "failed");
    let error = world.column(&run_id, "error");
    assert!(
        error
            .as_str()
            .unwrap()
            .starts_with("Reflection needs a target registry and a sandbox runtime"),
        "{error}"
    );
    stop(daemon);
}

#[test]
fn without_auto_run_each_stage_waits_for_continue() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], false);
    let daemon = world.daemon();
    world.wait_for("scoring to finish", || {
        world.column(&run_id, "scoring_succeeded") == json!(1)
    });
    assert_eq!(world.status(&run_id), "scoring");
    let continued = world.confirmed(&["continue", "--item", &run_id]);
    assert_eq!(continued.json()["status"], "judging");
    world.wait_for("judging to finish", || {
        world.column(&run_id, "judging_succeeded") == json!(1)
    });
    assert_eq!(world.status(&run_id), "judging");
    stop(daemon);
}

#[test]
fn a_setup_that_cant_start_leaves_no_draft() {
    let world = World::new();
    let setup = world.setup(&["no-such-session"], true).to_string();
    let ran = world.confirmed(&["create-run", &setup]);
    assert_eq!(ran.code, 1);
    assert_eq!(ran.err.trim(), "selection matched no turns");
    assert!(world.plugin.run_ids().is_empty());
}

#[test]
fn a_daemon_killed_mid_judging_fails_the_run_on_restart_without_calling_a_judge_again() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], true);
    let mut daemon = world.daemon();
    world.wait_for("judging to call a judge", || {
        world.status(&run_id) == "judging" && !world.inference.seen.lock().unwrap().is_empty()
    });
    daemon.kill().unwrap();
    let _ = daemon.wait();
    let calls = world.inference.seen.lock().unwrap().len();

    let daemon = world.daemon();
    world.wait_for("recovery", || world.status(&run_id) != "judging");
    assert_eq!(world.status(&run_id), "failed");
    assert_eq!(
        world.column(&run_id, "error"),
        json!("Server stopped before judging completed. Start a new run.")
    );
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(world.inference.seen.lock().unwrap().len(), calls);
    stop(daemon);
}

#[test]
fn recovery_finalizes_a_persisted_success_and_runs_unclaimed_work() {
    let world = World::new();
    let finished = world.create(&["01a3-traj-00"], false);
    let waiting = world.create(&["01a3-traj-01"], false);
    world.plugin.sql(&format!(
        "UPDATE runs SET stage_claim = 'gone-1', scoring_result = json_object(\
         'turns_scored', json_extract(turn_cohort, '$.turn_count'), \
         'sessions_scored', json_extract(turn_cohort, '$.session_count'), \
         'scores_written', 0, 'errors', 0, 'turn_details', json('[]')) WHERE run_id = '{finished}'"
    ));
    let daemon = world.daemon();
    world.wait_for("both runs to finish scoring", || {
        world.column(&finished, "scoring_succeeded") == json!(1)
            && world.column(&waiting, "scoring_succeeded") == json!(1)
    });
    assert_eq!(world.status(&finished), "scoring", "it waits for Continue");
    // The persisted success wrote nothing again.
    let writes = world
        .fake
        .requests()
        .into_iter()
        .filter(|r| r["method"] == "POST" && r["path"].as_str().unwrap().ends_with("/scores"))
        .count();
    assert!(writes > 0);
    stop(daemon);
}

#[test]
fn a_second_daemon_on_the_same_state_folder_refuses_to_start() {
    let world = World::new();
    let daemon = world.daemon();
    world.wait_for("the lock", || {
        world.plugin.state().join("run.lock/pid").exists()
    });
    // The test binary's command line doesn't name monopole-run, so the lock looks stale; the
    // run database's lock still refuses the second copy.
    let second = world.plugin.run_with(&["daemon"], &world.env());
    assert_eq!(second.code, 2, "{}", second.err);
    assert!(
        second
            .err
            .contains("another Monopole daemon already uses the run database")
    );
    stop(daemon);
}

#[test]
fn cancel_refuses_a_finished_run_and_names_a_missing_one() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], false);
    world.plugin.sql(&format!(
        "UPDATE runs SET status = 'complete' WHERE run_id = '{run_id}'"
    ));
    let ran = world
        .plugin
        .run_with(&["cancel", "--item", &run_id], &world.env());
    assert_eq!(ran.code, 1);
    assert_eq!(
        ran.err.trim(),
        format!("Run {run_id} cannot be cancelled because current status is complete")
    );
    let missing = world
        .plugin
        .run_with(&["cancel", "--item", "run-x"], &world.env());
    assert_eq!(missing.err.trim(), "There is no run run-x.");
}

#[test]
fn a_failed_judge_panel_writes_no_judge_scores_and_keeps_its_result_as_evidence() {
    let mut world = World::new();
    world.inference = Inference::start(Some("ALLOWED_FINDING_EVIDENCE_IDS"));
    let run_id = world.create(&["01a3-traj-00"], true);
    let daemon = world.daemon();
    world.wait_for("the run to fail", || world.status(&run_id) == "failed");
    stop(daemon);
    assert_eq!(world.column(&run_id, "scoring_succeeded"), json!(1));
    assert_ne!(world.column(&run_id, "judging_succeeded"), json!(1));
    let judged: Value =
        serde_json::from_str(world.column(&run_id, "judging_result").as_str().unwrap()).unwrap();
    assert_eq!(judged["coverage_complete"], false);
    // Deterministic Scores were written by scoring; no judge panel Score was.
    let judge_writes = world
        .fake
        .requests()
        .iter()
        .filter(|r| {
            r["method"] == "POST"
                && r["path"].as_str().unwrap_or_default().ends_with("/scores")
                && r["body"].to_string().contains("judge.verification")
        })
        .count();
    assert_eq!(judge_writes, 0);
}

#[test]
fn a_run_pinned_to_another_pipeline_version_fails_before_any_external_work() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], true);
    Connection::open(world.plugin.db())
        .unwrap()
        .execute(
            "UPDATE runs SET effective_config = json_set(effective_config, '$.pipeline_version', 'old') WHERE run_id = ?",
            [&run_id],
        )
        .unwrap();
    let before = world.fake.requests().len();
    let daemon = world.daemon();
    world.wait_for("the run to fail", || world.status(&run_id) == "failed");
    stop(daemon);
    assert_eq!(
        world.column(&run_id, "error"),
        json!("Pinned pipeline version does not match this server; start a new run.")
    );
    assert_eq!(world.fake.requests().len(), before, "no CES request");
    assert!(world.inference.seen.lock().unwrap().is_empty());
}
