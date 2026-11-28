//! A Score as the scorers make it and `write_scores` sends it (`models.Score`,
//! `CesClient.write_scores`): each Score is two CES Scores on its target, its value under the
//! Scorer and its details under the Scorer's details Scorer, in one request keyed by the pass,
//! the target, and a digest of the request's Scores.

use serde_json::{Map, Value, json};

use crate::catalog::{Catalog, add_scorers, judge_spec};
use crate::client::CesError;
use crate::keys::score_key;
use crate::reads::Reads;
use crate::time::DateTime;

#[derive(Debug, Clone, PartialEq)]
pub enum ScoreValue {
    Number(f64),
    Bool(bool),
    Text(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub scorer: String,
    pub value: ScoreValue,
    pub tags: Vec<String>,
    /// `payload.details`, in Python's insertion order.
    pub metadata: Map<String, Value>,
    pub granularity: &'static str,
    pub confidence: Option<f64>,
    pub reason: String,
    /// The scorer's version, recorded as `scorer_version`.
    pub version: &'static str,
}

impl Score {
    /// Records the run's config, branch, and start in the details unless already there.
    pub fn stamp(
        &mut self,
        config_version: Option<&str>,
        git_branch: Option<&str>,
        run_time: Option<&DateTime>,
    ) {
        let meta = &mut self.metadata;
        if !meta.contains_key("config_version") {
            meta.insert("config_version".into(), json!(config_version));
        }
        if !meta.contains_key("git_branch") {
            meta.insert("git_branch".into(), json!(git_branch));
        }
        if let Some(run_time) = run_time
            && !meta.contains_key("turn_started_at")
        {
            meta.insert("turn_started_at".into(), json!(run_time.isoformat()));
        }
    }
}

/// A Score write that failed: a Score the catalog can't take, or CES's refusal.
#[derive(Debug)]
pub enum WriteError {
    Invalid(String),
    Ces(CesError),
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::Invalid(text) => f.write_str(text),
            WriteError::Ces(error) => error.fmt(f),
        }
    }
}

/// Python's `repr` of a Score value, for the type-mismatch message.
fn repr(value: &ScoreValue) -> String {
    match value {
        ScoreValue::Number(n) => {
            crate::canonical_json::dumps(&json!(n), &crate::canonical_json::CANONICAL)
        }
        ScoreValue::Bool(true) => "True".into(),
        ScoreValue::Bool(false) => "False".into(),
        ScoreValue::Text(text) => format!("'{text}'"),
    }
}

impl Reads<'_> {
    /// Each Score and its details in one request; nothing is sent for no Scores. The pass ID
    /// keeps a later pass's equal value from replaying an earlier Score and hiding a newer one.
    pub fn write_scores(
        &self,
        pass_id: &str,
        target_kind: &str,
        target_id: &str,
        scores: &[Score],
    ) -> Result<Vec<Value>, WriteError> {
        if scores.is_empty() {
            return Ok(Vec::new());
        }
        let mut body = Vec::new();
        for score in scores {
            let reference = self
                .catalog
                .get(&score.scorer)
                .filter(|r| r.spec.target_kind() == target_kind)
                .ok_or_else(|| {
                    WriteError::Invalid(format!(
                        "scorer '{}' is not in the CES catalog for {target_kind} targets",
                        score.scorer
                    ))
                })?;
            let (value_type, value) = match &score.value {
                ScoreValue::Bool(b) => ("boolean", json!(b)),
                ScoreValue::Text(t) => ("string", json!(t)),
                ScoreValue::Number(n) => ("number", json!(n)),
            };
            if value_type != reference.spec.value_type {
                return Err(WriteError::Invalid(format!(
                    "scorer '{}' is {}, got {}",
                    score.scorer,
                    reference.spec.value_type,
                    repr(&score.value)
                )));
            }
            let details = json!({
                "scorer_version": score.version,
                "tags": score.tags,
                "reason": score.reason,
                "confidence": score.confidence,
                "granularity": score.granularity,
                "details": score.metadata,
            });
            let target = json!({"kind": target_kind, "id": target_id});
            body.push(json!({
                "scorer_id": reference.scorer_id,
                "scorer_version_id": reference.version_id,
                "target": target,
                "value": value,
            }));
            body.push(json!({
                "scorer_id": reference.details_scorer_id,
                "scorer_version_id": reference.details_version_id,
                "target": target,
                "value": details,
            }));
        }
        let body = Value::Array(body);
        let key = score_key(pass_id, target_kind, target_id, &body);
        let result = self
            .client
            .post("/scores", &json!({ "scores": body }), Some(&key))
            .map_err(WriteError::Ces)?;
        Ok(result["score_ids"].as_array().cloned().unwrap_or_default())
    }
}

/// Scores by session Trajectory, in first-seen order.
pub type ScoresBySession = Vec<(String, Vec<Score>)>;

impl Reads<'_> {
    /// Judge Scores to write, by session Trajectory in first-seen order, and the catalog that
    /// holds their Scorers (`plan_judge_writes`). Only finished reviews (`review_status`
    /// complete) write, so a degraded or failed review leaves the session's last finished
    /// Scores in place. Each rubric and panel has its own Scorer (`judge_spec`). Without
    /// `force`, a panel Scorer that already has a Score on the session is skipped.
    pub fn plan_judge_writes(
        &self,
        pending: &[(Score, String)],
        force: bool,
    ) -> Result<(Catalog, ScoresBySession), CesError> {
        let mut by_session: Vec<(String, Vec<Score>)> = Vec::new();
        let mut specs: Vec<crate::catalog::ScorerSpec> = Vec::new();
        for (score, session_id) in pending {
            if score.metadata.get("review_status") != Some(&json!("complete")) {
                continue;
            }
            let spec = judge_spec(&score.scorer, &score.metadata);
            let renamed = Score {
                scorer: spec.name.clone(),
                ..score.clone()
            };
            match specs.iter_mut().find(|s| s.name == spec.name) {
                Some(slot) => *slot = spec,
                None => specs.push(spec),
            }
            match by_session.iter_mut().find(|(sid, _)| sid == session_id) {
                Some((_, scores)) => scores.push(renamed),
                None => by_session.push((session_id.clone(), vec![renamed])),
            }
        }
        if by_session.is_empty() {
            return Ok((self.catalog.clone(), Vec::new()));
        }
        let catalog = add_scorers(self.client, self.catalog.clone(), &specs, self.names)?;
        let existing = if force {
            Default::default()
        } else {
            let ids: Vec<String> = by_session.iter().map(|(sid, _)| sid.clone()).collect();
            Reads {
                client: self.client,
                catalog: &catalog,
                names: self.names,
            }
            .session_scores(&ids, false)?
        };
        let writes = by_session
            .into_iter()
            .filter_map(|(sid, scores)| {
                let have = catalog.scored(existing.get(&sid).map_or(&[][..], Vec::as_slice));
                let todo: Vec<Score> = scores
                    .into_iter()
                    .filter(|score| force || !have.contains(&score.scorer))
                    .collect();
                (!todo.is_empty()).then_some((sid, todo))
            })
            .collect();
        Ok((catalog, writes))
    }
}
