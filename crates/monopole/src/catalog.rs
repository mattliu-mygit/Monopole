//! The models and rubrics a new run can choose (`catalogs.py` `build_model_catalog`,
//! `build_rubric_catalog`), as the `catalog` action prints them. `data/catalog.json` holds the
//! descriptors, preferences, and the roles each model is unrecommended for. A local CLI's models
//! are listed only while its executable is on PATH.

use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

use monopole_ces::canonical_json::{Style, dumps};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

static DATA: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/catalog.json")).expect("catalog data is JSON")
});

/// Python's `_digest`: `json.dumps(value, sort_keys=True, separators=(",", ":"),
/// ensure_ascii=False)`, hashed.
fn digest(value: &Value) -> String {
    let style = Style {
        sort_keys: true,
        ensure_ascii: false,
        indent: None,
        compact: true,
    };
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(dumps(value, &style).as_bytes()))
    )
}

fn strings(value: &Value) -> Vec<&str> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

fn has_role(model: &Value, role: &str) -> bool {
    strings(&model["supported_roles"]).contains(&role)
}

/// Python's `shutil.which`: an executable file named `name` in a PATH folder.
pub fn which(name: &str, path: &str) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.split(':').any(|folder| {
        let folder = if folder.is_empty() { "." } else { folder };
        std::fs::metadata(Path::new(folder).join(name))
            .is_ok_and(|found| found.is_file() && found.permissions().mode() & 0o111 != 0)
    })
}

/// Known preferences first, then every other model by ID.
fn ordered<'a>(models: &[&'a Value], preferred: &[&str]) -> Vec<&'a Value> {
    let mut remaining: Vec<&Value> = models.to_vec();
    let mut found = Vec::new();
    for id in preferred {
        if let Some(index) = remaining.iter().position(|model| model["id"] == *id) {
            found.push(remaining.remove(index));
        }
    }
    remaining.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    found.extend(remaining);
    found
}

fn ids(models: &[&Value]) -> Vec<Value> {
    models.iter().map(|model| model["id"].clone()).collect()
}

/// The model catalog, given which executables are installed.
pub fn model_catalog(installed: impl Fn(&str) -> bool) -> Value {
    let data = &*DATA;
    let executables = &data["local_executables"];
    let installed: HashSet<&str> = executables
        .as_object()
        .into_iter()
        .flat_map(Map::values)
        .filter_map(Value::as_str)
        .filter(|executable| installed(executable))
        .collect();
    let available: Vec<&Value> = data["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|model| {
            let id = model["id"].as_str().unwrap_or_default();
            executables
                .get(id)
                .and_then(Value::as_str)
                .is_none_or(|executable| installed.contains(executable))
        })
        .collect();
    // A model `unrecommended` for a role is never that role's pick, and one unrecommended as a
    // writer or judge is listed last, where the page's fallback picks, which follow the listing,
    // reach it only when nothing else fits.
    let unrecommended = |model: &Value, role: &str| {
        let id = model["id"].as_str().unwrap_or_default();
        strings(&data["unrecommended"][id]).contains(&role)
    };
    let (mut models, last): (Vec<&Value>, Vec<&Value>) =
        ordered(&available, &strings(&data["proposal_preferences"]))
            .into_iter()
            .partition(|model| {
                !unrecommended(model, "proposal_writer") && !unrecommended(model, "judge")
            });
    models.extend(last);
    let proposal = models
        .iter()
        .find(|model| {
            has_role(model, "proposal_writer") && !unrecommended(model, "proposal_writer")
        })
        .map_or(Value::Null, |model| model["id"].clone());
    let judges: Vec<Value> = strings(&data["judge_preferences"])
        .into_iter()
        .filter_map(|id| models.iter().find(|model| model["id"] == id))
        .filter(|model| has_role(model, "judge") && !unrecommended(model, "judge"))
        .take(3)
        .map(|model| model["id"].clone())
        .collect();
    let challenge: Vec<Value> = judges.iter().take(1).cloned().collect();
    let evaluators: Vec<&Value> = models
        .iter()
        .copied()
        .filter(|model| {
            has_role(model, "proposal_evaluator") && !unrecommended(model, "proposal_evaluator")
        })
        .collect();
    let evaluators = ids(&ordered(
        &evaluators,
        &strings(&data["evaluator_preferences"]),
    ));
    let available_models: Vec<Value> = models.iter().map(|model| (*model).clone()).collect();
    let version = digest(&json!({
        "schema_version": data["model_schema_version"],
        "available_models": available_models,
        "judging_context": data["judging_context"],
        "recommended_proposal_model": proposal,
        "recommended_judges": judges,
        "recommended_challenge_judges": challenge,
        "proposal_evaluator_preferences": evaluators,
    }));
    json!({
        "catalog_version": version,
        "available_models": available_models,
        "judging_context": data["judging_context"],
        "recommended_proposal_model": proposal,
        "recommended_judges": judges,
        "recommended_challenge_judges": challenge,
        "proposal_evaluator_preferences": evaluators,
    })
}

pub fn rubric_catalog() -> Value {
    let data = &*DATA;
    json!({
        "catalog_version": digest(&json!({
            "schema_version": data["rubric_schema_version"],
            "rubrics": data["rubrics"],
        })),
        "rubrics": data["rubrics"],
    })
}

/// What the `catalog` action prints, with local CLIs looked up on `path`.
pub fn catalog(path: &str) -> Value {
    json!({
        "format": 1,
        "models": model_catalog(|executable| which(executable, path)),
        "rubrics": rubric_catalog(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The goldens the Python catalogs wrote, since updated only for intended catalog changes.
    #[test]
    fn the_catalog_matches_pythons_for_each_set_of_installed_clis() {
        let goldens: Value =
            serde_json::from_str(include_str!("../tests/fixtures/catalog-golden.json")).unwrap();
        let cases: [(&str, &[&str]); 3] = [
            ("all", &["claude", "codex", "devin"]),
            ("none", &[]),
            ("claude", &["claude"]),
        ];
        for (name, installed) in cases {
            let printed = json!({
                "format": 1,
                "models": model_catalog(|executable| installed.contains(&executable)),
                "rubrics": rubric_catalog(),
            });
            let style = monopole_ces::canonical_json::PRINTED;
            assert_eq!(
                dumps(&printed, &style),
                dumps(&goldens[name], &style),
                "{name}"
            );
        }
    }

    #[test]
    fn unrecommended_models_stay_selectable_but_are_never_recommended_for_their_roles() {
        let models = model_catalog(|_| true);
        let available = ids(&models["available_models"]
            .as_array()
            .unwrap()
            .iter()
            .collect::<Vec<_>>());
        for id in ["wandb:DeepSeek-V4-Pro-0813", "wandb:gpt-oss-120b"] {
            assert!(available.contains(&json!(id)), "{id} stays selectable");
            assert!(
                !models["proposal_evaluator_preferences"]
                    .as_array()
                    .unwrap()
                    .contains(&json!(id)),
                "{id} is not a recommended evaluator"
            );
        }
        // W&B Inference lists DeepSeek-V4-Pro but answers HTTP 404, so it is no role's pick, and
        // the page's fallback picks, which follow the listing, reach it last.
        assert_eq!(available.last(), Some(&json!("wandb:DeepSeek-V4-Pro-0813")));
        assert!(
            !strings(&models["recommended_judges"]).contains(&"wandb:DeepSeek-V4-Pro-0813")
                && models["recommended_proposal_model"] != "wandb:DeepSeek-V4-Pro-0813"
        );
        // gpt-oss-120b stays the recommended proposal writer.
        assert_eq!(models["recommended_proposal_model"], "wandb:gpt-oss-120b");
    }

    #[test]
    fn digest_hashes_sorted_compact_unescaped_json() {
        let expected = format!(
            "sha256:{}",
            hex::encode(Sha256::digest("{\"a\":\"é\",\"b\":[1,2.5]}".as_bytes()))
        );
        assert_eq!(digest(&json!({"b": [1, 2.5], "a": "é"})), expected);
    }

    #[test]
    fn the_model_catalog_version_tracks_the_installed_clis_and_nothing_else() {
        let version = |installed: &[&str]| {
            model_catalog(|executable| installed.contains(&executable))["catalog_version"].clone()
        };
        assert_eq!(version(&["codex"]), version(&["codex"]));
        assert_ne!(version(&["codex"]), version(&[]));
        assert_ne!(version(&["codex"]), version(&["claude"]));
        // An executable no model needs changes nothing.
        assert_eq!(version(&["codex", "git"]), version(&["codex"]));
    }

    #[test]
    fn preferences_come_first_then_every_other_model_by_id() {
        let (a, b, c) = (json!({"id": "a"}), json!({"id": "b"}), json!({"id": "c"}));
        let found = ordered(&[&c, &a, &b], &["b", "missing"]);
        assert_eq!(ids(&found), [json!("b"), json!("a"), json!("c")]);
    }

    #[test]
    fn which_finds_only_executable_files_on_path() {
        use std::os::unix::fs::PermissionsExt;
        let folder = tempfile::tempdir().unwrap();
        let tool = folder.path().join("tool");
        std::fs::write(&tool, "").unwrap();
        std::fs::create_dir(folder.path().join("dir")).unwrap();
        let path = format!("/nonexistent:{}", folder.path().display());
        assert!(!which("tool", &path), "not executable yet");
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(which("tool", &path));
        assert!(!which("dir", &path), "a folder is not a program");
        assert!(!which("tool", "/nonexistent"));
    }
}
