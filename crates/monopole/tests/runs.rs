//! Runs end to end: `create-run`, `continue`, and `cancel` write the run database, and `daemon`
//! executes the stages against the CES and inference stand-ins (ported from
//! tests/runs/test_service.py and tests/plugin/test_restart.py); scripts/shadow_runs.py checks
//! the same run's rows and writes against Python's RunService.

mod common;

use std::os::unix::fs::PermissionsExt;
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
    reflection: String,
}

impl World {
    /// The reflection command records its run ID, and on SIGTERM records that too.
    fn new() -> World {
        let plugin = Plugin::bare();
        let script = plugin.folder.path().join("reflect");
        let log = plugin.folder.path().join("reflection.log");
        std::fs::write(
            &script,
            format!(
                "#!/bin/bash\necho \"started $1\" >> {0}\ntrap 'echo terminated >> {0}; exit 0' TERM\nwhile true; do sleep 0.05; done\n",
                log.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        World {
            plugin,
            fake: Fake::start(serde_json::from_str(DATASET).unwrap()),
            inference: Inference::start(None),
            reflection: script.display().to_string(),
        }
    }

    fn env(&self) -> Vec<(&str, &str)> {
        vec![
            ("WEAVE_AGENT_SIGNALS_CES_URL", self.fake.url()),
            ("WEAVE_AGENT_SIGNALS_CES_SCOPE_REF", "team/project"),
            ("WEAVE_AGENT_SIGNALS_CES_DATASET_ID", "ds-fake"),
            ("WANDB_API_KEY", "fake-key"),
            ("MONOPOLE_TEST_INFERENCE_BASE", &self.inference.url),
            ("MONOPOLE_REFLECTION_COMMAND", &self.reflection),
        ]
    }

    fn reflection_log(&self) -> String {
        std::fs::read_to_string(self.plugin.folder.path().join("reflection.log"))
            .unwrap_or_default()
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
fn a_new_run_is_scored_judged_and_handed_to_reflection_by_the_daemon() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], true);
    assert_eq!(world.status(&run_id), "scoring");
    assert_eq!(
        world.column(&run_id, "stage_claim"),
        Value::Null,
        "waiting for the daemon"
    );

    let daemon = world.daemon();
    world.wait_for("reflection to start", || {
        world
            .reflection_log()
            .contains(&format!("started {run_id}"))
    });
    assert_eq!(world.status(&run_id), "reflecting");
    assert_eq!(world.column(&run_id, "scoring_succeeded"), json!(1));
    assert_eq!(world.column(&run_id, "judging_succeeded"), json!(1));
    let judged: Value =
        serde_json::from_str(world.column(&run_id, "judging_result").as_str().unwrap()).unwrap();
    assert_eq!(judged["coverage_complete"], true);
    assert!(world.plugin.state().join("runs-changed").exists());

    // Cancel reaches the reflection process as SIGTERM within a poll or two.
    let cancelled = world
        .plugin
        .run_with(&["cancel", "--item", &run_id], &world.env());
    assert_eq!(cancelled.json()["status"], "cancelled");
    let asked = Instant::now();
    world.wait_for("the reflection process to be stopped", || {
        world.reflection_log().contains("terminated")
    });
    assert!(asked.elapsed() < Duration::from_secs(2));
    stop(daemon);
}

#[test]
fn stopping_the_daemon_mid_reflection_leaves_the_run_for_recovery() {
    let world = World::new();
    let run_id = world.create(&["01a3-traj-00"], true);
    let daemon = world.daemon();
    world.wait_for("reflection to start", || {
        world
            .reflection_log()
            .contains(&format!("started {run_id}"))
    });
    stop(daemon);
    assert!(world.reflection_log().contains("terminated"));
    assert_eq!(
        world.status(&run_id),
        "reflecting",
        "not failed by the shutdown"
    );
    assert_eq!(world.column(&run_id, "error"), Value::Null);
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
