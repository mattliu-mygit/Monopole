//! `get-settings`, `save-settings`, and `stage-key` (ported from `tests/plugin/test_settings.py`
//! and the staging cases of `tests/plugin/test_keys.py`).

mod common;

use std::time::{Duration, SystemTime};

use common::*;
use serde_json::json;

#[test]
fn get_settings_prints_blank_fields_and_the_default_port() {
    let plugin = Plugin::new();
    assert_eq!(
        plugin.run(&["get-settings"]).out,
        "{\"run_db\": \"\", \"target_registry\": \"\", \"sandbox_runtime\": \"\", \"alert_webhook\": \"\", \"port\": 8787, \"ces\": {\"url\": \"\", \"scope_ref\": \"\", \"dataset_id\": \"\"}, \"models\": {\"judges\": [], \"ab_judges\": [], \"proposal_writer\": \"\", \"proposal_evaluator\": \"\"}}\n"
    );
}

#[test]
fn save_settings_merges_the_changed_fields_and_the_run_db_setting_wins() {
    let plugin = Plugin::new();
    let registry = plugin.folder.path().join("targets.json");
    std::fs::write(&registry, "{}").unwrap();
    let first = json!({"target_registry": registry, "port": 8790}).to_string();
    assert_eq!(plugin.run(&["save-settings", &first]).code, 0);
    let other_db = plugin.folder.path().join("v11.db");
    let second = json!({"ces": {"dataset_id": " dataset-1 "}, "run_db": other_db}).to_string();
    let saved = plugin.run(&["save-settings", &second]).json();
    assert_eq!(saved["target_registry"], json!(registry));
    assert_eq!(saved["port"], 8790);
    assert_eq!(
        saved["ces"],
        json!({"url": "", "scope_ref": "", "dataset_id": "dataset-1"})
    );
    let file = std::fs::read_to_string(plugin.state().join("settings.json")).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&file).unwrap(),
        saved
    );
    assert!(file.starts_with("{\n  \"run_db\": "));
    assert_eq!(plugin.run(&["get-settings"]).json(), saved);
    // The run_db setting names a database that doesn't exist yet: no runs, nothing created.
    assert_eq!(plugin.run(&["runs"]).json()["runs"], json!([]));
    assert!(!other_db.exists());
}

#[test]
fn save_settings_refuses_what_does_not_fit_and_keeps_the_saved_file() {
    let plugin = Plugin::new();
    for (changes, message) in [
        (json!({"port": 0}), "port must be"),
        (json!({"port": true}), "port must be"),
        (json!({"port": "x"}), "port must be a whole number"),
        (json!({"port": 8787.0}), "port must be"),
        (
            json!({"target_registry": "/no/such/file.json"}),
            "not a file",
        ),
        (json!({"ces": {"region": "x"}}), "ces.region"),
        (json!({"surprise": 1}), "not one of Monopole's settings"),
        (
            json!({"alert_webhook": "http://x"}),
            "alert_webhook must be blank or an https:// URL",
        ),
        (json!([1]), "the settings must be a JSON object"),
        (
            json!({"models": {"judges": "wandb:GLM-5.3"}}),
            "models.judges must be a list",
        ),
        (
            json!({"models": {"proposal_writer": ["x"]}}),
            "models.proposal_writer must be a model ID",
        ),
        (
            json!({"models": {"writer": ""}}),
            "models.writer is not one of",
        ),
        (
            json!({"models": {"judges": ["wandb:GLM-5.3", "wandb:GLM-5.3"]}}),
            "models.judges names wandb:GLM-5.3 twice",
        ),
        (
            json!({"models": {"ab_judges": ["a", "b", "c", "d"]}}),
            "names at most three models",
        ),
        (
            json!({"models": {"proposal_evaluator": "devin:claude-sonnet-6"}}),
            "which is not in the model catalog",
        ),
        (
            json!({"models": {"proposal_writer": "devin:claude-sonnet-5-medium"}}),
            "which can't be a proposal writer",
        ),
    ] {
        let refused = plugin.run(&["save-settings", &changes.to_string()]);
        assert_eq!(refused.code, 2, "{changes}");
        assert!(
            refused.err.starts_with("Configuration error: "),
            "{}",
            refused.err
        );
        assert!(refused.err.contains(message), "{changes}: {}", refused.err);
        assert!(!plugin.state().join("settings.json").exists());
    }
}

#[test]
fn save_settings_keeps_model_ids_trimmed_and_drops_blank_lines() {
    let plugin = Plugin::new();
    let changes = json!({"models": {"judges": [" devin:claude-sonnet-5-medium ", "", "codex:gpt-5.6-sol"], "proposal_writer": " "}});
    let saved = plugin.run(&["save-settings", &changes.to_string()]).json();
    assert_eq!(
        saved["models"],
        json!({"judges": ["devin:claude-sonnet-5-medium", "codex:gpt-5.6-sol"], "ab_judges": [], "proposal_writer": "", "proposal_evaluator": ""})
    );
}

#[test]
fn unreadable_saved_settings_stop_every_action() {
    let plugin = Plugin::new();
    std::fs::create_dir_all(plugin.state()).unwrap();
    std::fs::write(plugin.state().join("settings.json"), "{").unwrap();
    let refused = plugin.run(&["status"]);
    assert_eq!(refused.code, 2);
    assert!(refused.err.contains("is not readable JSON"));
}

#[test]
fn stage_key_holds_the_key_in_a_600_file_and_never_prints_it() {
    use std::os::unix::fs::PermissionsExt;
    let plugin = Plugin::new();
    let staged = plugin.run(&["stage-key", "--item", "openai", "--key", " sk-test "]);
    assert_eq!(staged.json(), json!({"format": 1, "staged": "openai"}));
    assert!(!staged.out.contains("sk-test"));
    let path = plugin.state().join("staged-openai-key");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "sk-test\n");
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn an_empty_key_one_with_spaces_or_an_unknown_provider_is_refused() {
    let plugin = Plugin::new();
    let empty = plugin.run(&["stage-key", "--item", "wandb", "--key", "  "]);
    assert_eq!(
        (empty.code, empty.err.trim()),
        (1, "No key given; nothing saved.")
    );
    let spaced = plugin.run(&["stage-key", "--item", "wandb", "--key", "a b"]);
    assert_eq!(
        (spaced.code, spaced.err.trim()),
        (1, "A key has no spaces; nothing saved.")
    );
    assert_eq!(
        plugin
            .run(&["stage-key", "--item", "claude", "--key", "k"])
            .code,
        2
    );
}

#[test]
fn stage_key_and_status_delete_a_held_key_the_page_abandoned() {
    let plugin = Plugin::new();
    std::fs::create_dir_all(plugin.state()).unwrap();
    let stale = plugin.state().join("staged-wandb-key");
    let fresh = plugin.state().join("staged-openai-key");
    for path in [&stale, &fresh] {
        std::fs::write(path, "k\n").unwrap();
    }
    let old = SystemTime::now() - Duration::from_secs(301);
    std::fs::File::options()
        .write(true)
        .open(&stale)
        .unwrap()
        .set_modified(old)
        .unwrap();
    assert_eq!(plugin.run(&["status"]).code, 0);
    assert!(!stale.exists());
    assert!(fresh.exists());
    std::fs::File::options()
        .write(true)
        .open(&fresh)
        .unwrap()
        .set_modified(old)
        .unwrap();
    plugin
        .run(&["stage-key", "--item", "wandb", "--key", "new"])
        .json();
    assert!(!fresh.exists());
    assert!(stale.exists());
}
