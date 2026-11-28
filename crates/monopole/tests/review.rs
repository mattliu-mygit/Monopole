//! Proposal review and promotion actions (tests/plugin/test_review.py): a complete run whose
//! pending review has two proposals for CLAUDE.md under a registry of CLAUDE.md and one skill;
//! proposal 1 is the A/B check's recommendation.

mod common;

use common::Plugin;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// `revision_hash` of a value whose keys are already in sorted order and whose text is ASCII.
fn rev(value: &Value) -> String {
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(serde_json::to_string(value).unwrap()))
    )
}

fn target(locator: &str, content: &str) -> Value {
    let revision =
        rev(&json!({"content": content, "exists": true, "kind": "file", "locator": locator}));
    json!({"kind": "file", "locator": locator, "display_name": locator.rsplit('/').next().unwrap(),
           "path": null, "exists": true, "content": content, "revision": revision})
}

fn bundle(claude: &str, scope: &Value) -> Value {
    let targets = vec![
        target("file:claude", claude),
        target("skills:skills/audit/SKILL.md", "audit past\n"),
    ];
    let identity: Vec<Value> = targets
        .iter()
        .map(|t| json!([t["kind"], t["locator"], t["revision"]]))
        .collect();
    json!({"scope": scope, "targets": targets, "revision": rev(&Value::Array(identity))})
}

struct World {
    plugin: Plugin,
    files: std::path::PathBuf,
}

impl World {
    fn new() -> World {
        let plugin = Plugin::new();
        let files = plugin.folder.path().join("files");
        std::fs::create_dir_all(files.join("skills/audit")).unwrap();
        std::fs::write(files.join("CLAUDE.md"), "past\n").unwrap();
        std::fs::write(files.join("skills/audit/SKILL.md"), "audit past\n").unwrap();
        std::fs::write(
            files.join("targets.json"),
            r#"{"schema_version": "1", "targets": [{"kind": "file", "id": "claude", "path": "CLAUDE.md"}, {"kind": "skill_collection", "id": "skills", "root": "skills"}]}"#,
        )
        .unwrap();
        let digest = rev(&json!({"schema_version": "1", "targets": [
            {"id": "claude", "kind": "file", "path": "CLAUDE.md"},
            {"id": "skills", "kind": "skill_collection", "root": "skills"},
        ]}));
        let scope = json!({"kind": "registry", "target_id": digest, "patterns": []});
        let writer = json!({"id": "w", "supported_roles": ["proposal_writer"]});
        let attempts: Vec<Value> = ["one\n", "two\n"]
            .iter()
            .enumerate()
            .map(|(index, content)| {
                json!({"attempt_id": format!("attempt-{}", index + 1), "number": index + 1,
                       "status": "succeeded", "requested_writer": writer,
                       "candidate_id": format!("candidate-{}", index + 1),
                       "bundle": bundle(content, &scope), "changed_paths": ["file:claude"]})
            })
            .collect();
        let result = json!({"baseline": bundle("past\n", &scope), "attempts": attempts,
                            "evaluations": [], "recommended_candidate_id": "candidate-1",
                            "baseline_won": false, "reason": null,
                            "score_basis": "predicted_evaluator",
                            "provisional_candidate_id": "candidate-1", "challenge": null});
        plugin.add_run(
            "run-1",
            "complete",
            "2026-11-05T22:00:00+00:00",
            json!({
                "reflecting_result": result.to_string(),
                "reflecting_succeeded": 1,
                "reflection_review": json!({"status": "pending", "selected_candidate_id": "candidate-1", "draft": null}).to_string(),
                "reflection_review_revision": 1,
            }),
        );
        World { plugin, files }
    }

    fn run(&self, args: &[&str]) -> common::Ran {
        let registry = self.files.join("targets.json").display().to_string();
        self.plugin
            .run_with(args, &[("TARGET_REGISTRY", registry.as_str())])
    }

    fn review(&self) -> (Value, i64) {
        let connection = rusqlite::Connection::open(self.plugin.db()).unwrap();
        connection
            .query_row(
                "SELECT reflection_review, reflection_review_revision FROM runs",
                [],
                |row| {
                    Ok((
                        serde_json::from_str(&row.get::<_, String>(0)?).unwrap(),
                        row.get(1)?,
                    ))
                },
            )
            .unwrap()
    }

    fn promote_print(&self, extra: &[&str], revision: &str) -> (Value, String) {
        let mut args = vec!["promote", "--item", "run-1", "--revision", revision];
        args.extend_from_slice(extra);
        args.push("--print");
        let printed = self.run(&args);
        assert_eq!(printed.code, 0, "{}", printed.err);
        let request =
            std::fs::read_to_string(self.plugin.state().join("promote-request.json")).unwrap();
        (
            serde_json::from_str(&request).unwrap(),
            printed.fingerprint(),
        )
    }
}

fn pending(selected: &str) -> Value {
    json!({"status": "pending", "selected_candidate_id": selected, "draft": null})
}

#[test]
fn select_save_and_reset_draft_each_move_the_review_revision() {
    let world = World::new();
    let selected = world.run(&[
        "select-candidate",
        "--item",
        "run-1",
        "--revision",
        "1",
        "--candidate",
        "candidate-2",
    ]);
    assert_eq!(selected.code, 0, "{}", selected.err);
    assert_eq!(selected.json()["revision"], 2);
    assert!(world.plugin.state().join("runs-changed").exists());

    let contents =
        json!({"file:claude": "edited\n", "skills:skills/audit/SKILL.md": "audit past\n"});
    let saved = world.run(&[
        "save-draft",
        "--item",
        "run-1",
        "--revision",
        "2",
        &contents.to_string(),
    ]);
    assert_eq!(saved.code, 0, "{}", saved.err);
    let saved = saved.json();
    let draft = saved["review"]["draft"].clone();
    assert_eq!(
        (saved["revision"].clone(), draft["candidate_id"].clone()),
        (json!(3), json!("candidate-2"))
    );

    let reset = world.run(&[
        "reset-draft",
        "--item",
        "run-1",
        "--revision",
        "3",
        "--draft-revision",
        draft["revision"].as_str().unwrap(),
    ]);
    assert_eq!(reset.code, 0, "{}", reset.err);
    assert_eq!(world.review(), (pending("candidate-2"), 4));
}

#[test]
fn a_stale_revision_exits_10_so_the_page_reads_the_run_again() {
    let world = World::new();
    let found = world.run(&["dismiss", "--item", "run-1", "--revision", "0"]);
    assert_eq!(found.code, 10);
    assert!(found.err.contains("Read the run again"), "{}", found.err);
    assert_eq!(world.review(), (pending("candidate-1"), 1));
}

#[test]
fn selecting_another_candidate_over_a_draft_needs_discard_draft() {
    let world = World::new();
    let contents =
        json!({"file:claude": "edited\n", "skills:skills/audit/SKILL.md": "audit past\n"});
    assert_eq!(
        world
            .run(&[
                "save-draft",
                "--item",
                "run-1",
                "--revision",
                "1",
                &contents.to_string()
            ])
            .code,
        0
    );
    let refused = world.run(&[
        "select-candidate",
        "--item",
        "run-1",
        "--revision",
        "2",
        "--candidate",
        "candidate-2",
    ]);
    assert_eq!(refused.code, 10, "{}", refused.err);
    let discarded = world.run(&[
        "select-candidate",
        "--item",
        "run-1",
        "--revision",
        "2",
        "--candidate",
        "candidate-2",
        "--discard-draft",
    ]);
    assert_eq!(discarded.code, 0, "{}", discarded.err);
    assert_eq!(world.review(), (pending("candidate-2"), 3));
    let unknown = world.run(&[
        "select-candidate",
        "--item",
        "run-1",
        "--revision",
        "3",
        "--candidate",
        "nope",
    ]);
    assert_eq!(unknown.code, 1);
    assert!(
        unknown
            .err
            .contains("Reflection candidate 'nope' does not exist"),
        "{}",
        unknown.err
    );
}

#[test]
fn a_draft_that_drops_a_file_is_refused() {
    let world = World::new();
    let found = world.run(&[
        "save-draft",
        "--item",
        "run-1",
        "--revision",
        "1",
        r#"{"file:claude": "x"}"#,
    ]);
    assert_eq!(found.code, 1);
    assert!(
        found.err.contains("exactly the evaluated targets"),
        "{}",
        found.err
    );
}

#[test]
fn promote_previews_each_file_with_a_diff_and_writes_it_once_confirmed() {
    let world = World::new();
    let (request, fingerprint) = world.promote_print(&[], "1");
    assert_eq!(request["promotes"], "proposal candidate-1");
    assert_eq!(request["warnings"], json!([]));
    assert_eq!(request["files"].as_array().unwrap().len(), 1);
    assert_eq!(request["files"][0]["locator"], "file:claude");
    assert_eq!(request["files"][0]["action"], "update");
    assert_eq!(
        request["files"][0]["diff"],
        "--- file:claude\n+++ file:claude\n@@ -1 +1 @@\n-past\n+one\n"
    );
    assert_eq!(
        std::fs::read_to_string(world.files.join("CLAUDE.md")).unwrap(),
        "past\n"
    );

    let done = world.run(&[
        "promote",
        "--item",
        "run-1",
        "--revision",
        "1",
        "--expect",
        &fingerprint,
    ]);
    assert_eq!(done.code, 0, "{}", done.err);
    assert_eq!(
        std::fs::read_to_string(world.files.join("CLAUDE.md")).unwrap(),
        "one\n"
    );
    let (saved, revision) = world.review();
    assert_eq!((saved["status"].clone(), revision), (json!("promoted"), 2));
    assert_eq!(saved["receipt"]["outcomes"][0]["status"], "applied");
    assert_eq!(saved["receipt"]["sandbox_verified"], true);
}

#[test]
fn promoting_an_edited_draft_warns_that_no_evaluator_scored_it() {
    let world = World::new();
    let contents =
        json!({"file:claude": "edited\n", "skills:skills/audit/SKILL.md": "audit past\n"});
    let saved = world.run(&[
        "save-draft",
        "--item",
        "run-1",
        "--revision",
        "1",
        &contents.to_string(),
    ]);
    let draft = saved.json()["review"]["draft"]["revision"]
        .as_str()
        .unwrap()
        .to_string();

    let (request, fingerprint) = world.promote_print(&["--draft-revision", &draft], "2");
    assert_eq!(
        request["warnings"],
        json!(["The edited draft was not scored by the evaluator."])
    );
    let done = world.run(&[
        "promote",
        "--item",
        "run-1",
        "--revision",
        "2",
        "--draft-revision",
        &draft,
        "--expect",
        &fingerprint,
    ]);
    assert_eq!(done.code, 0, "{}", done.err);
    assert_eq!(
        std::fs::read_to_string(world.files.join("CLAUDE.md")).unwrap(),
        "edited\n"
    );
    assert_eq!(world.review().0["receipt"]["promoted_was_evaluated"], false);
}

#[test]
fn promoting_an_unverified_proposal_warns_and_records_it() {
    let world = World::new();
    assert_eq!(
        world
            .run(&[
                "select-candidate",
                "--item",
                "run-1",
                "--revision",
                "1",
                "--candidate",
                "candidate-2"
            ])
            .code,
        0
    );
    let (request, fingerprint) = world.promote_print(&[], "2");
    assert_eq!(
        request["warnings"],
        json!(["The proposal did not pass the A/B check in the sandbox."])
    );
    let done = world.run(&[
        "promote",
        "--item",
        "run-1",
        "--revision",
        "2",
        "--expect",
        &fingerprint,
    ]);
    assert_eq!(done.code, 0, "{}", done.err);
    assert_eq!(
        world.review().0["receipt"]["unverified_b_acknowledged"],
        true
    );
}

#[test]
fn promote_refuses_when_a_managed_file_changed_after_evaluation() {
    let world = World::new();
    let (_, fingerprint) = world.promote_print(&[], "1");
    std::fs::write(
        world.files.join("skills/audit/SKILL.md"),
        "changed by hand\n",
    )
    .unwrap();
    let found = world.run(&[
        "promote",
        "--item",
        "run-1",
        "--revision",
        "1",
        "--expect",
        &fingerprint,
    ]);
    assert_eq!(found.code, 10);
    assert!(found.err.contains("managed scope changed"), "{}", found.err);
    assert_eq!(
        std::fs::read_to_string(world.files.join("CLAUDE.md")).unwrap(),
        "past\n"
    );
    assert_eq!(world.review().0["status"], "pending");
}

#[test]
fn a_promoted_review_refuses_further_decisions() {
    let world = World::new();
    let (_, fingerprint) = world.promote_print(&[], "1");
    assert_eq!(
        world
            .run(&[
                "promote",
                "--item",
                "run-1",
                "--revision",
                "1",
                "--expect",
                &fingerprint
            ])
            .code,
        0
    );
    let found = world.run(&["dismiss", "--item", "run-1", "--revision", "2"]);
    assert_eq!(found.code, 10);
    assert!(found.err.contains("no longer pending"), "{}", found.err);
}
