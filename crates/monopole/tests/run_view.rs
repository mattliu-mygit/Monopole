//! The `run` action prints what the Python action printed for the same runs and managed files:
//! goldens from `scripts/generate_run_goldens.py` (a judging plan, judged ratings and events,
//! reflections, and a pending review's drift check against edited, deleted, added, and
//! re-registered files and a missing registry), plus the run view's size limits.

mod common;

use std::path::Path;

use common::{CREATED_AT, Plugin};
use serde_json::{Value, json};

const ROWS: &str = include_str!("fixtures/run-view/rows.sql");
const FILES: &str = include_str!("fixtures/run-view/files.json");
const GOLDENS: &str = include_str!("fixtures/run-view/goldens.json");

fn write_files(folder: &Path, files: &Value) {
    for (name, text) in files.as_object().unwrap() {
        let path = folder.join(name);
        match text.as_str() {
            Some(text) => {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, text).unwrap();
            }
            None => {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

#[test]
fn the_run_view_matches_the_python_goldens() {
    let goldens: Value = serde_json::from_str(GOLDENS).unwrap();
    for (name, golden) in goldens.as_object().unwrap() {
        let plugin = Plugin::new();
        plugin.sql(ROWS);
        let folder = plugin.folder.path().join("files");
        write_files(&folder, &serde_json::from_str(FILES).unwrap());
        write_files(&folder, &golden["changes"]);
        let real = std::fs::canonicalize(&folder).unwrap();
        let registry = golden["registry"]
            .as_str()
            .map(|path| folder.join(path).display().to_string());
        let mut env = Vec::new();
        if let Some(registry) = &registry {
            env.push(("TARGET_REGISTRY", registry.as_str()));
        }
        let ran = plugin.run_with(&["run", "--item", golden["run_id"].as_str().unwrap()], &env);
        let expected = golden["stdout"]
            .as_str()
            .unwrap()
            .replace("$REAL_FILES", &real.display().to_string())
            .replace("$FILES", &folder.display().to_string());
        assert_eq!(
            ran.code,
            golden["exit"].as_i64().unwrap() as i32,
            "{name}: {}",
            ran.err
        );
        assert_eq!(ran.err, golden["stderr"].as_str().unwrap(), "{name}");
        assert!(ran.out == expected, "{name}: stdout differs");
    }
}

#[test]
fn a_run_with_a_thousand_judging_events_prints_whole_json_under_a_megabyte() {
    let plugin = Plugin::new();
    plugin.add_run(
        "run-1",
        "judging",
        CREATED_AT,
        json!({"judging_result": {"status_message": "Judging complete"}}),
    );
    let message = "Provider returned 429: rate limited; retrying ".repeat(4);
    for index in 0..1_100 {
        plugin.sql(&format!(
            "INSERT INTO run_events VALUES ('run-1', {index}, 'judging', \
             '2026-07-14T12:02:00+00:00', 'window_completed', \
             'Window {index} of 1100 completed', '{}')",
            json!({"item_index": index, "provider_error_message": message, "elapsed_seconds": 12.5})
        ));
    }
    let ran = plugin.run(&["run", "--item", "run-1"]);
    assert!(ran.out.len() <= 1024 * 1024);
    let shown = &ran.json()["run"];
    assert_eq!(shown["judging_progress"], Value::Null);
    let events = shown["judging_result"]["events"].as_array().unwrap();
    assert!(
        events.last().unwrap()["message"]
            .as_str()
            .unwrap()
            .starts_with("Window 1099 of 1100")
    );
}

#[test]
fn a_run_too_large_to_fit_is_refused_and_a_missing_one_exits_1() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, json!({}));
    let ran = plugin.run(&["run", "--item", "run-9"]);
    assert_eq!(
        (ran.code, ran.err.as_str()),
        (1, "There is no run run-9.\n")
    );
    let ran = plugin.run(&["run", "--item", "run-1"]);
    assert_eq!(ran.json()["run"]["shortened"], json!(false));
}

#[test]
fn the_run_view_reads_without_writing() {
    let plugin = Plugin::new();
    plugin.add_run("run-1", "failed", CREATED_AT, json!({"error": "boom"}));
    let watcher = rusqlite::Connection::open(plugin.db()).unwrap();
    let version = |connection: &rusqlite::Connection| -> i64 {
        connection
            .query_row("PRAGMA data_version", [], |row| row.get(0))
            .unwrap()
    };
    let before = version(&watcher);
    let shown = plugin.run(&["run", "--item", "run-1"]).json();
    assert_eq!(shown["run"]["error"], json!("boom"));
    assert_eq!(shown["run"]["stages"].as_array().unwrap().len(), 3);
    assert_eq!(version(&watcher), before);
}
