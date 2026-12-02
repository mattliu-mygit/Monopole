//! `catalog`: the models and rubrics a new run can choose, with local CLIs found on PATH.

mod common;

use std::os::unix::fs::PermissionsExt;

use common::Plugin;
use serde_json::Value;

fn providers(printed: &Value) -> Vec<String> {
    let mut found: Vec<String> = printed["models"]["available_models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["provider"].as_str().unwrap().to_string())
        .collect();
    found.sort();
    found.dedup();
    found
}

fn catalog(plugin: &Plugin, path: &std::path::Path) -> Value {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_monopole"))
        .arg("catalog")
        .env_clear()
        .env("PATH", path)
        .env("HOME", plugin.folder.path().join("home"))
        .env("XDG_STATE_HOME", plugin.folder.path().join("state"))
        .output()
        .unwrap();
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn local_cli_models_are_listed_only_while_their_executable_is_on_path() {
    let plugin = Plugin::new();
    let bin = plugin.folder.path().join("home").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let without = catalog(&plugin, &bin);
    assert_eq!(providers(&without), ["openai", "wandb"]);
    let claude = bin.join("claude");
    std::fs::write(&claude, "#!/bin/sh\n").unwrap();
    std::fs::set_permissions(&claude, std::fs::Permissions::from_mode(0o644)).unwrap();
    // A file that isn't executable doesn't count.
    assert_eq!(catalog(&plugin, &bin), without);
    std::fs::set_permissions(&claude, std::fs::Permissions::from_mode(0o755)).unwrap();
    let with = catalog(&plugin, &bin);
    assert!(providers(&with).contains(&"claude".to_string()));
    // Claude Code models stay selectable, but no recommendation runs on Claude Code.
    assert!(
        !with["models"]["recommended_judges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|judge| judge.as_str().unwrap().starts_with("claude:"))
    );
    assert_ne!(
        with["models"]["catalog_version"],
        without["models"]["catalog_version"]
    );
    assert_eq!(with["rubrics"], without["rubrics"]);
    assert_eq!(with["format"], 1);
}

#[test]
fn the_models_setting_picks_new_runs_models_while_their_cli_is_on_path() {
    let plugin = Plugin::new();
    let bin = plugin.folder.path().join("home").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let before = catalog(&plugin, &bin);
    let chosen = serde_json::json!({"models": {
        "judges": ["devin:claude-opus-5-5-medium", "wandb:GLM-5.3"],
        "ab_judges": ["devin:claude-sonnet-5-medium"],
        "proposal_writer": "wandb:Kimi-K2.6",
        "proposal_evaluator": "devin:claude-sonnet-5-medium",
    }});
    let saved = plugin.run(&["save-settings", &chosen.to_string()]);
    assert_eq!(saved.code, 0, "{}", saved.err);
    // devin isn't on PATH: its choices keep the catalog's picks, the W&B ones apply.
    let without = catalog(&plugin, &bin)["models"].clone();
    assert_eq!(
        without["recommended_judges"],
        serde_json::json!(["wandb:GLM-5.3"])
    );
    assert_eq!(
        without["recommended_challenge_judges"],
        serde_json::json!(["wandb:GLM-5.3"])
    );
    assert_eq!(without["recommended_proposal_model"], "wandb:Kimi-K2.6");
    assert_eq!(
        without["proposal_evaluator_preferences"],
        before["models"]["proposal_evaluator_preferences"]
    );
    let devin = bin.join("devin");
    std::fs::write(&devin, "#!/bin/sh\n").unwrap();
    std::fs::set_permissions(&devin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let with = catalog(&plugin, &bin)["models"].clone();
    assert_eq!(with["recommended_judges"], chosen["models"]["judges"]);
    assert_eq!(
        with["recommended_challenge_judges"],
        chosen["models"]["ab_judges"]
    );
    assert_eq!(
        with["proposal_evaluator_preferences"],
        serde_json::json!(["devin:claude-sonnet-5-medium"])
    );
}
