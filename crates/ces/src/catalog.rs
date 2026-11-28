//! Monopole's scorers as CES Scorers (`ces_catalog.py`), and the catalog setup
//! (`CesClient.ensure_catalog` / `add_scorers`): two Evaluations on the adapter's Dataset and a
//! value and a details Scorer per scorer, each created by exact replay of a content key.

use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::{Value, json};

use crate::canonical_json::content_digest;
use crate::client::{CesClient, CesError};
use crate::keys::{evaluation_key, scorer_key};

pub const DETAILS_SUFFIX: &str = ".details";
const PANEL: &str = ".panel-";
/// Independent creates and reads run this many at once (`CONCURRENT_READS`).
pub const CONCURRENT_READS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Rating,
    Measurement,
    Dimension,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScorerSpec {
    pub name: String,
    /// "number", "boolean", or "string".
    pub value_type: &'static str,
    /// "turn", "session", or "comparison".
    pub granularity: &'static str,
    pub description: Option<String>,
    pub binary: bool,
    pub kind: Kind,
}

impl ScorerSpec {
    pub fn target_kind(&self) -> &'static str {
        match self.granularity {
            "turn" => "case",
            "session" => "trajectory",
            _ => "comparison",
        }
    }
}

fn spec(
    name: &str,
    value_type: &'static str,
    granularity: &'static str,
    binary: bool,
    kind: Kind,
) -> ScorerSpec {
    ScorerSpec {
        name: name.into(),
        value_type,
        granularity,
        description: None,
        binary,
        kind,
    }
}

/// `DETERMINISTIC`, in its order.
pub fn deterministic() -> Vec<ScorerSpec> {
    use Kind::*;
    vec![
        spec("efficiency", "number", "turn", false, Rating),
        spec("outcome.test", "number", "turn", true, Rating),
        spec("outcome.build", "number", "turn", true, Rating),
        spec("outcome.lint", "number", "turn", true, Rating),
        spec("outcome.install", "number", "turn", true, Rating),
        spec("outcome.git", "number", "turn", true, Rating),
        spec("outcome.command", "number", "turn", true, Rating),
        spec("efficiency.session", "number", "session", false, Rating),
        spec(
            "implicit.correction_free_rate",
            "number",
            "session",
            false,
            Rating,
        ),
        spec("implicit.completion", "boolean", "session", true, Rating),
        spec(
            "outcome.session_tests_passed",
            "boolean",
            "session",
            true,
            Rating,
        ),
        spec(
            "outcome.session_no_failed_builds",
            "boolean",
            "session",
            true,
            Rating,
        ),
        spec("measure.turns", "number", "session", false, Measurement),
        spec("measure.tokens", "number", "session", false, Measurement),
        spec(
            "measure.duration_s",
            "number",
            "session",
            false,
            Measurement,
        ),
        spec("dim.repo", "string", "session", false, Dimension),
        spec("dim.git_branch", "string", "session", false, Dimension),
        spec("dim.day", "string", "session", false, Dimension),
    ]
}

/// Scorers whose Scores never join a rating path (`NOT_RATINGS`).
pub fn not_rating(name: &str) -> bool {
    deterministic()
        .iter()
        .any(|spec| spec.name == name && spec.kind != Kind::Rating)
}

/// Whether a Scorer name is a judge panel's, `<rubric>.panel-<digest>`.
pub fn is_panel(name: &str) -> bool {
    name.contains(PANEL)
}

/// The rubric a judge panel Scorer rates, or the name itself for any other Scorer.
pub fn rubric_of(name: &str) -> &str {
    name.split(PANEL).next().unwrap_or(name)
}

/// The Scorer for one rubric judged by one panel (`judge_spec`), so a saved query's average
/// covers one panel: a different panel, panel contract, or rubric version gets a different
/// Scorer, `<rubric>.panel-<digest>`.
pub fn judge_spec(scorer: &str, metadata: &serde_json::Map<String, Value>) -> ScorerSpec {
    let models: Vec<Value> = match metadata.get("requested_judge_models") {
        Some(Value::Array(models)) => models.clone(),
        _ => Vec::new(),
    };
    let field = |key: &str| metadata.get(key).cloned().unwrap_or(Value::Null);
    let panel = json!([
        field("panel_contract_version"),
        field("rubric_version"),
        models
    ]);
    let style = crate::canonical_json::Style {
        sort_keys: false,
        ensure_ascii: true,
        indent: None,
        compact: false,
    };
    let digest = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(
        crate::canonical_json::dumps(&panel, &style).as_bytes(),
    ));
    // Python's str() of each part.
    let text = |value: &Value| match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".into(),
        other => crate::canonical_json::dumps(other, &style),
    };
    let names: Vec<String> = models.iter().map(text).collect();
    let judged_by = if names.is_empty() {
        "no models".to_string()
    } else {
        names.join(", ")
    };
    ScorerSpec {
        name: format!("{scorer}{PANEL}{}", &digest[..10]),
        value_type: "number",
        granularity: "session",
        description: Some(format!(
            "{scorer} v{} judged by {judged_by}",
            text(&panel[1])
        )),
        binary: false,
        kind: Kind::Rating,
    }
}

/// The turn outcome Scorers' tags by value: (failure tag, success tag) (`OUTCOME_TAGS`).
pub fn outcome_tags(name: &str) -> Option<(&'static str, Option<&'static str>)> {
    Some(match name {
        "outcome.test" => ("test_failure", Some("test_pass")),
        "outcome.build" => ("build_failure", Some("build_pass")),
        "outcome.lint" => ("lint_issues", Some("lint_clean")),
        "outcome.install" => ("install_failure", Some("install_success")),
        "outcome.git" => ("git_failure", Some("git_success")),
        "outcome.command" => ("command_failure", None),
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScorerRef {
    pub spec: ScorerSpec,
    pub scorer_id: String,
    pub version_id: String,
    pub details_scorer_id: String,
    pub details_version_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Catalog {
    pub turns_evaluation_id: String,
    pub sessions_evaluation_id: String,
    /// In creation order, as Python's dict keeps them.
    pub scorers: Vec<(String, ScorerRef)>,
    pub dataset_id: String,
}

impl Catalog {
    pub fn get(&self, name: &str) -> Option<&ScorerRef> {
        self.scorers.iter().find(|(n, _)| n == name).map(|(_, r)| r)
    }

    pub fn evaluation_for(&self, target_kind: &str) -> &str {
        if target_kind == "case" {
            &self.turns_evaluation_id
        } else {
            &self.sessions_evaluation_id
        }
    }

    /// CES scorer ID → (Monopole scorer name, whether it is the details Scorer).
    pub fn by_scorer_id(&self) -> HashMap<String, (String, bool)> {
        let mut found = HashMap::new();
        for (name, r) in &self.scorers {
            found.insert(r.scorer_id.clone(), (name.clone(), false));
            found.insert(r.details_scorer_id.clone(), (name.clone(), true));
        }
        found
    }

    /// Names of the scorers whose value Score appears among a target's Score rows.
    pub fn scored(&self, rows: &[Value]) -> std::collections::HashSet<String> {
        let names = self.by_scorer_id();
        rows.iter()
            .filter_map(|r| names.get(r["scorer_id"].as_str()?))
            .filter(|(_, details)| !details)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Each scorer's scorer-specific details (`payload.details`), from its details Score among
    /// a target's Score rows (`recorded`); a later row of one scorer wins.
    pub fn recorded(&self, rows: &[Value]) -> HashMap<String, Value> {
        let names = self.by_scorer_id();
        let mut found = HashMap::new();
        for row in rows {
            let Some((name, true)) = row["scorer_id"].as_str().and_then(|id| names.get(id)) else {
                continue;
            };
            if let Some(value) = row.get("value").and_then(Value::as_object) {
                let details = match value.get("details") {
                    Some(d) if crate::reads::truthy(d) => d.clone(),
                    _ => Value::Object(Default::default()),
                };
                found.insert(name.clone(), details);
            }
        }
        found
    }

    /// The catalog as the state folder keeps it, so a short-lived action can skip the setup.
    pub fn to_cache(&self) -> Value {
        let scorers: serde_json::Map<String, Value> = self
            .scorers
            .iter()
            .map(|(name, r)| {
                (
                    name.clone(),
                    json!([
                        r.scorer_id,
                        r.version_id,
                        r.details_scorer_id,
                        r.details_version_id
                    ]),
                )
            })
            .collect();
        json!({
            "turns_evaluation_id": self.turns_evaluation_id,
            "sessions_evaluation_id": self.sessions_evaluation_id,
            "dataset_id": self.dataset_id,
            "scorers": scorers,
        })
    }

    /// A kept catalog for these specs, or None when it doesn't hold exactly them.
    pub fn from_cache(value: &Value, specs: &[ScorerSpec]) -> Option<Catalog> {
        let mut scorers = Vec::new();
        for spec in specs {
            let ids = value["scorers"][&spec.name].as_array()?;
            let id = |at: usize| ids.get(at).and_then(Value::as_str).map(str::to_string);
            scorers.push((
                spec.name.clone(),
                ScorerRef {
                    spec: spec.clone(),
                    scorer_id: id(0)?,
                    version_id: id(1)?,
                    details_scorer_id: id(2)?,
                    details_version_id: id(3)?,
                },
            ));
        }
        Some(Catalog {
            turns_evaluation_id: value["turns_evaluation_id"].as_str()?.into(),
            sessions_evaluation_id: value["sessions_evaluation_id"].as_str()?.into(),
            scorers,
            dataset_id: value["dataset_id"].as_str()?.into(),
        })
    }
}

/// What a catalog setup's specs are: any change to a name, type, target, or description makes
/// a new version, so a kept catalog is reused only for the same Scorers.
pub fn catalog_version(specs: &[ScorerSpec]) -> String {
    let listed: Vec<Value> = specs
        .iter()
        .map(|s| json!([s.name, s.value_type, s.target_kind(), s.description]))
        .collect();
    content_digest(&json!(listed))
}

/// Scorer version names by (scorer ID, version ID), which never change once made.
#[derive(Default)]
pub struct Names(pub Mutex<HashMap<(String, String), String>>);

impl Names {
    pub fn insert(&self, scorer_id: &str, version_id: &str, name: &str) {
        self.0
            .lock()
            .unwrap()
            .insert((scorer_id.into(), version_id.into()), name.into());
    }

    pub fn get(&self, scorer_id: &str, version_id: &str) -> Option<String> {
        self.0
            .lock()
            .unwrap()
            .get(&(scorer_id.to_string(), version_id.to_string()))
            .cloned()
    }

    /// Learns every catalog Scorer's name, which needs no lookup.
    pub fn learn(&self, catalog: &Catalog) {
        for (name, r) in &catalog.scorers {
            self.insert(&r.scorer_id, &r.version_id, name);
            self.insert(
                &r.details_scorer_id,
                &r.details_version_id,
                &format!("{name}{DETAILS_SUFFIX}"),
            );
        }
    }
}

/// Create, or find again by exact replay, the two Evaluations and the Scorers.
pub fn ensure_catalog(
    client: &CesClient,
    dataset_id: &str,
    specs: &[ScorerSpec],
    names: &Names,
) -> Result<Catalog, CesError> {
    let mut evaluations = Vec::new();
    for (kind, label) in [("case", "turns"), ("trajectory", "sessions")] {
        let body = json!({
            "name": format!("monopole {label}"),
            "primary_target_kind": kind,
            "source": {"kind": "live", "dataset_id": dataset_id},
        });
        let made = client.post(
            "/evaluations",
            &body,
            Some(&evaluation_key(dataset_id, label)),
        )?;
        evaluations.push(
            made["evaluation_id"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        );
    }
    let catalog = Catalog {
        turns_evaluation_id: evaluations[0].clone(),
        sessions_evaluation_id: evaluations[1].clone(),
        scorers: Vec::new(),
        dataset_id: dataset_id.into(),
    };
    add_scorers(client, catalog, specs, names)
}

fn create_scorer(
    client: &CesClient,
    name: &str,
    value_type: &str,
    spec: &ScorerSpec,
    names: &Names,
) -> Result<(String, String), CesError> {
    let mut body = json!({
        "name": name,
        "value_type": value_type,
        "allowed_target_kinds": [spec.target_kind()],
    });
    if let Some(description) = spec.description.as_deref().filter(|d| !d.is_empty()) {
        body["description"] = json!(description);
    }
    let made = client.post(
        "/scorers",
        &body,
        Some(&scorer_key(name, value_type, spec.target_kind())),
    )?;
    let ids = (
        made["scorer_id"].as_str().unwrap_or_default().to_string(),
        made["version_id"].as_str().unwrap_or_default().to_string(),
    );
    names.insert(&ids.0, &ids.1, name);
    Ok(ids)
}

/// Create each spec's value and details Scorers, concurrently, and add them to the matching
/// Evaluation.
pub fn add_scorers(
    client: &CesClient,
    mut catalog: Catalog,
    specs: &[ScorerSpec],
    names: &Names,
) -> Result<Catalog, CesError> {
    let jobs: Vec<(usize, String, &str)> = specs
        .iter()
        .enumerate()
        .flat_map(|(at, spec)| {
            [
                (at, spec.name.clone(), spec.value_type),
                (at, format!("{}{DETAILS_SUFFIX}", spec.name), "json"),
            ]
        })
        .collect();
    let made = run_concurrently(&jobs, |(at, name, value_type)| {
        create_scorer(client, name, value_type, &specs[*at], names)
    })?;
    let mut selected: [(&str, Vec<Value>); 2] = [("case", Vec::new()), ("trajectory", Vec::new())];
    for (at, spec) in specs.iter().enumerate() {
        let (value, details) = (&made[2 * at], &made[2 * at + 1]);
        let reference = ScorerRef {
            spec: spec.clone(),
            scorer_id: value.0.clone(),
            version_id: value.1.clone(),
            details_scorer_id: details.0.clone(),
            details_version_id: details.1.clone(),
        };
        match catalog.scorers.iter_mut().find(|(n, _)| *n == spec.name) {
            Some(slot) => slot.1 = reference,
            None => catalog.scorers.push((spec.name.clone(), reference)),
        }
        if let Some((_, list)) = selected.iter_mut().find(|(k, _)| *k == spec.target_kind()) {
            for (scorer_id, version_id) in [value, details] {
                list.push(json!({"scorer_id": scorer_id, "version_id": version_id}));
            }
        }
    }
    for (kind, scorers) in selected {
        if !scorers.is_empty() {
            select_scorers(client, catalog.evaluation_for(kind), &scorers)?;
        }
    }
    Ok(catalog)
}

/// Add Scorer versions to the Evaluation and return every version it now selects.
pub fn select_scorers(
    client: &CesClient,
    evaluation_id: &str,
    scorers: &[Value],
) -> Result<Vec<Value>, CesError> {
    let answer = client.patch(
        &format!("/evaluations/{evaluation_id}/scorers"),
        &json!({"scorers": scorers}),
    )?;
    Ok(answer["scorers"].as_array().cloned().unwrap_or_default())
}

/// `work` over every item, CONCURRENT_READS at a time, results in item order; the first error
/// wins.
pub fn run_concurrently<T: Sync, R: Send>(
    items: &[T],
    work: impl Fn(&T) -> Result<R, CesError> + Sync,
) -> Result<Vec<R>, CesError> {
    let mut results = Vec::with_capacity(items.len());
    for chunk in items.chunks(CONCURRENT_READS) {
        let found: Vec<Result<R, CesError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|item| scope.spawn(|| work(item)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a read thread"))
                .collect()
        });
        for result in found {
            results.push(result?);
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Names and descriptions Python's `judge_spec` gives for the same metadata.
    #[test]
    fn judge_spec_names_a_panel_as_python_does() {
        let cases = [
            (
                "judge.session_outcome",
                json!({"panel_contract_version": "1", "rubric_version": "3",
                       "requested_judge_models": ["claude:claude-sonnet-5", "codex:gpt-5.6-sol"]}),
                "judge.session_outcome.panel-fe9ebc1c5d",
                "judge.session_outcome v3 judged by claude:claude-sonnet-5, codex:gpt-5.6-sol",
            ),
            (
                "judge.x",
                json!({}),
                "judge.x.panel-abb3cf2ec1",
                "judge.x vNone judged by no models",
            ),
            (
                "judge.y",
                json!({"panel_contract_version": "1", "rubric_version": 2,
                       "requested_judge_models": ["wandb:Qwen–ü"]}),
                "judge.y.panel-b89351462a",
                "judge.y v2 judged by wandb:Qwen–ü",
            ),
            (
                "judge.z",
                json!({"rubric_version": null, "requested_judge_models": null}),
                "judge.z.panel-abb3cf2ec1",
                "judge.z vNone judged by no models",
            ),
        ];
        for (scorer, metadata, name, description) in cases {
            let spec = judge_spec(scorer, metadata.as_object().unwrap());
            assert_eq!(spec.name, name);
            assert_eq!(spec.description.as_deref(), Some(description));
            assert_eq!((spec.value_type, spec.granularity), ("number", "session"));
            assert!(is_panel(&spec.name) && rubric_of(&spec.name) == scorer);
        }
    }
}
