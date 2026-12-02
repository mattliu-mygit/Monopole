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
