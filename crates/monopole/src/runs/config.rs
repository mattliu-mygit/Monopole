//! A new run's requested configuration (`RunConfig`) and selection, checked as the Python
//! server's request models check them, and their resolution against the current catalogs into
//! the immutable effective configuration a run pins (`run_config.resolve_run_config`).

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

/// The pipeline version runs pin; a stage refuses a run pinned under another.
pub const PIPELINE_VERSION: &str = "9";
pub const MAX_CANDIDATE_BUDGET: i64 = 10;
const CONFIG_FIELDS: [&str; 9] = [
    "model_catalog_version",
    "rubric_catalog_version",
    "judge_models",
    "challenge_judge_models",
    "proposal_model",
    "proposal_evaluator_model",
    "rubrics",
    "candidate_budget",
    "force",
];

fn strings(value: &Value, field: &str) -> Result<Vec<String>, String> {
    let Some(items) = value.as_array() else {
        return Err(format!("{field}: Input should be a valid tuple"));
    };
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("{field}: Input should be a valid string"))
        })
        .collect()
}

fn nonblank_unique(values: &[String], field: &str) -> Result<(), String> {
    if values.iter().any(|v| v.trim().is_empty()) {
        return Err(format!(
            "Value error, {field} must contain nonblank strings"
        ));
    }
    let unique: BTreeSet<&String> = values.iter().collect();
    if unique.len() != values.len() {
        return Err(format!("Value error, {field} must be unique"));
    }
    Ok(())
}

/// `RunConfig.model_validate(value)` and its `model_dump(mode="json")`, in field order.
pub fn validate_config(value: &Value) -> Result<Value, String> {
    let Some(object) = value.as_object() else {
        return Err("Input should be a valid dictionary".into());
    };
    if let Some(extra) = object.keys().find(|k| !CONFIG_FIELDS.contains(&k.as_str())) {
        return Err(format!("{extra}: Extra inputs are not permitted"));
    }
    if let Some(missing) = CONFIG_FIELDS.iter().find(|k| !object.contains_key(**k)) {
        return Err(format!("{missing}: Field required"));
    }
    let text = |field: &str| -> Result<String, String> {
        object[field]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("{field}: Input should be a valid string"))
    };
    let model_catalog_version = text("model_catalog_version")?;
    let rubric_catalog_version = text("rubric_catalog_version")?;
    let judge_models = strings(&object["judge_models"], "judge_models")?;
    let challenge_judge_models =
        strings(&object["challenge_judge_models"], "challenge_judge_models")?;
    let proposal_model = text("proposal_model")?;
    let proposal_evaluator_model = text("proposal_evaluator_model")?;
    let rubrics = strings(&object["rubrics"], "rubrics")?;
    let budget = match &object["candidate_budget"] {
        Value::Number(n) if !n.is_f64() => n.as_i64().unwrap_or(0),
        _ => return Err("candidate_budget: Input should be a valid integer".into()),
    };
    if !(1..=MAX_CANDIDATE_BUDGET).contains(&budget) {
        return Err(format!(
            "candidate_budget: Input should be {}",
            if budget < 1 {
                "greater than or equal to 1".to_string()
            } else {
                format!("less than or equal to {MAX_CANDIDATE_BUDGET}")
            }
        ));
    }
    let Some(force) = object["force"].as_bool() else {
        return Err("force: Input should be a valid boolean".into());
    };
    for (field, value) in [
        ("model_catalog_version", &model_catalog_version),
        ("rubric_catalog_version", &rubric_catalog_version),
        ("proposal_model", &proposal_model),
        ("proposal_evaluator_model", &proposal_evaluator_model),
    ] {
        if value.trim().is_empty() {
            return Err(format!("Value error, {field} must be nonblank"));
        }
    }
    nonblank_unique(&judge_models, "judge_models")?;
    nonblank_unique(&challenge_judge_models, "challenge_judge_models")?;
    nonblank_unique(&rubrics, "rubrics")?;
    if !(1..=3).contains(&judge_models.len()) {
        return Err("Value error, judge_models must contain one through three models".into());
    }
    if !(1..=3).contains(&challenge_judge_models.len()) {
        return Err(
            "Value error, challenge_judge_models must contain one through three models".into(),
        );
    }
    Ok(json!({
        "model_catalog_version": model_catalog_version,
        "rubric_catalog_version": rubric_catalog_version,
        "judge_models": judge_models,
        "challenge_judge_models": challenge_judge_models,
        "proposal_model": proposal_model,
        "proposal_evaluator_model": proposal_evaluator_model,
        "rubrics": rubrics,
        "candidate_budget": budget,
        "force": force,
    }))
}

/// The routes' `SelectionRequest`: its fields and the selection window's checks.
pub fn validate_selection(value: &Value) -> Result<Value, String> {
    let Some(object) = value.as_object() else {
        return Err("Input should be a valid dictionary".into());
    };
    const FIELDS: [&str; 4] = ["since", "until", "timezone", "session_ids"];
    if let Some(extra) = object.keys().find(|k| !FIELDS.contains(&k.as_str())) {
        return Err(format!("{extra}: Extra inputs are not permitted"));
    }
    let optional = |field: &str| -> Result<Option<String>, String> {
        match object.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(text)) => Ok(Some(text.clone())),
            Some(_) => Err(format!("{field}: Input should be a valid string")),
        }
    };
    let since = optional("since")?;
    let until = optional("until")?;
    let timezone = optional("timezone")?;
    let Some(ids) = object.get("session_ids") else {
        return Err("session_ids: Field required".into());
    };
    let ids = strings(ids, "session_ids")?;
    if ids.is_empty() {
        return Err("Value error, Select at least one session".into());
    }
    if ids.iter().any(|id| id.trim().is_empty()) {
        return Err("Value error, Session IDs must be nonblank".into());
    }
    if ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
        return Err("Value error, Session IDs must be unique".into());
    }
    crate::sessions::selection_bounds(since.as_deref(), until.as_deref(), timezone.as_deref())
        .map_err(|error| format!("Value error, {error}"))?;
    Ok(json!({"since": since, "until": until, "timezone": timezone, "session_ids": ids}))
}

fn find<'a>(catalog: &'a Value, list: &str, id: &str) -> Option<&'a Value> {
    catalog[list]
        .as_array()
        .into_iter()
        .flatten()
        .find(|item| item["id"] == json!(id))
}

fn supports(model: &Value, role: &str) -> bool {
    model["supported_roles"]
        .as_array()
        .is_some_and(|roles| roles.contains(&json!(role)))
}

fn family(model: &Value) -> &str {
    model["family"].as_str().unwrap_or_default()
}

fn warning(
    code: String,
    message: String,
    roles: Vec<String>,
    ids: Vec<String>,
    families: Vec<String>,
) -> Value {
    json!({
        "code": code,
        "message": message,
        "affected_roles": roles,
        "selected_model_ids": ids,
        "compared_families": families,
    })
}

/// `_panel_selection_warnings`. `evaluated` holds each cohort turn's model ID and family.
fn panel_warnings(
    judges: &[&Value],
    evaluated: &[(Option<String>, String)],
    code_prefix: &str,
    role_prefix: &str,
    panel: &str,
) -> Vec<Value> {
    let mut warnings = Vec::new();
    let families: Vec<&str> = judges.iter().map(|j| family(j)).collect();
    let repeated: Vec<String> = families
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|f| *f != "unknown" && families.iter().filter(|g| *g == f).count() > 1)
        .map(str::to_string)
        .collect();
    let role = |position: usize| format!("{role_prefix}_{position}");
    if !repeated.is_empty() {
        warnings.push(warning(
            format!("{code_prefix}judge_family_overlap"),
            format!("Multiple selected {panel} judges share a model family."),
            judges
                .iter()
                .enumerate()
                .filter(|(_, j)| repeated.iter().any(|f| f == family(j)))
                .map(|(i, _)| role(i + 1))
                .collect(),
            judges
                .iter()
                .filter(|j| repeated.iter().any(|f| f == family(j)))
                .map(|j| j["id"].as_str().unwrap_or_default().to_string())
                .collect(),
            repeated.clone(),
        ));
    }
    let known: BTreeSet<&str> = families
        .iter()
        .copied()
        .filter(|f| *f != "unknown")
        .collect();
    if judges.len() > 1 && known.len() < judges.len() {
        warnings.push(warning(
            format!("low_{code_prefix}judge_family_diversity"),
            format!("The selected {panel} judge panel has fewer families than models."),
            (1..=judges.len()).map(role).collect(),
            judges
                .iter()
                .map(|j| j["id"].as_str().unwrap_or_default().to_string())
                .collect(),
            known.iter().map(|f| f.to_string()).collect(),
        ));
    }
    let evaluated_families: BTreeSet<&str> = evaluated
        .iter()
        .map(|(_, f)| f.as_str())
        .filter(|f| *f != "unknown")
        .collect();
    let overlaps: Vec<&str> = known.intersection(&evaluated_families).copied().collect();
    if !overlaps.is_empty() {
        let mut roles: Vec<String> = judges
            .iter()
            .enumerate()
            .filter(|(_, j)| overlaps.contains(&family(j)))
            .map(|(i, _)| role(i + 1))
            .collect();
        roles.push("evaluated_agent".into());
        let mut ids: Vec<String> = judges
            .iter()
            .filter(|j| overlaps.contains(&family(j)))
            .map(|j| j["id"].as_str().unwrap_or_default().to_string())
            .collect();
        ids.extend(
            evaluated
                .iter()
                .filter(|(id, f)| id.is_some() && overlaps.contains(&f.as_str()))
                .filter_map(|(id, _)| id.clone()),
        );
        warnings.push(warning(
            format!("{code_prefix}judge_evaluated_family_overlap"),
            format!("A selected {panel} judge shares a family with an evaluated model."),
            roles,
            ids,
            overlaps.iter().map(|f| f.to_string()).collect(),
        ));
    }
    warnings
}

fn positioned(models: &[&Value]) -> Vec<Value> {
    models
        .iter()
        .enumerate()
        .map(|(index, model)| {
            let mut judge: Map<String, Value> = model.as_object().cloned().unwrap_or_default();
            judge.insert("role".into(), json!("judge"));
            judge.insert("position".into(), json!(index + 1));
            Value::Object(judge)
        })
        .collect()
}

/// `resolve_run_config`: the requested configuration (validated) resolved against the
/// catalogs, without substitution. `evaluated` holds each cohort turn's model ID and family.
pub fn resolve(
    requested: &Value,
    models: &Value,
    rubrics: &Value,
    evaluated: &[(Option<String>, String)],
) -> Result<Value, String> {
    if requested["model_catalog_version"] != models["catalog_version"] {
        return Err("stale model catalog version".into());
    }
    if requested["rubric_catalog_version"] != rubrics["catalog_version"] {
        return Err("stale rubric catalog version".into());
    }
    let ids = |field: &str| -> Vec<String> {
        requested[field]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    };
    let mut judges = Vec::new();
    for id in ids("judge_models") {
        let model = find(models, "available_models", &id)
            .ok_or_else(|| format!("judge model {id} is unknown or unavailable"))?;
        if !supports(model, "judge") {
            return Err(format!("model {id} does not support judging"));
        }
        judges.push(model);
    }
    let mut challenge = Vec::new();
    for id in ids("challenge_judge_models") {
        let model = find(models, "available_models", &id)
            .ok_or_else(|| format!("challenge judge model {id} is unknown or unavailable"))?;
        if !supports(model, "judge") {
            return Err(format!("model {id} does not support challenge judging"));
        }
        challenge.push(model);
    }
    let writer_id = requested["proposal_model"].as_str().unwrap_or_default();
    let writer = find(models, "available_models", writer_id)
        .filter(|m| supports(m, "proposal_writer"))
        .ok_or_else(|| format!("unknown or unavailable proposal model: {writer_id}"))?;
    let evaluator_id = requested["proposal_evaluator_model"]
        .as_str()
        .unwrap_or_default();
    let evaluator = find(models, "available_models", evaluator_id)
        .ok_or_else(|| format!("proposal evaluator {evaluator_id} is unknown or unavailable"))?;
    if !supports(evaluator, "proposal_evaluator") {
        return Err(format!(
            "model {evaluator_id} does not support proposal evaluation"
        ));
    }
    let requested_rubrics = ids("rubrics");
    let selected: Vec<Value> = if requested_rubrics.is_empty() {
        rubrics["rubrics"].as_array().cloned().unwrap_or_default()
    } else {
        requested_rubrics
            .iter()
            .map(|id| {
                find(rubrics, "rubrics", id)
                    .cloned()
                    .ok_or_else(|| format!("unknown rubric: {id}"))
            })
            .collect::<Result<_, _>>()?
    };
    let mut warnings = panel_warnings(&judges, evaluated, "", "judge", "session");
    warnings.extend(panel_warnings(
        &challenge,
        evaluated,
        "challenge_",
        "challenge_judge",
        "A/B verification",
    ));
    if family(writer) != "unknown" && family(writer) == family(evaluator) {
        warnings.push(warning(
            "proposal_evaluator_writer_family_overlap".into(),
            "The proposal writer and evaluator share a model family.".into(),
            vec!["proposal_writer".into(), "proposal_evaluator".into()],
            vec![writer_id.into(), evaluator_id.into()],
            vec![family(writer).into()],
        ));
    }
    if selected.is_empty() {
        return Err("effective configuration must contain at least one rubric".into());
    }
    Ok(json!({
        "schema_version": "5",
        "pipeline_version": PIPELINE_VERSION,
        "model_catalog_version": models["catalog_version"],
        "rubric_catalog_version": rubrics["catalog_version"],
        "models": {
            "proposal_writer": writer,
            "judges": positioned(&judges),
            "challenge_judges": positioned(&challenge),
            "proposal_evaluator": evaluator,
        },
        "rubrics": selected,
        "selection_warnings": warnings,
        "judging_context": monopole_eval::judges::plan::policy_dump(&monopole_eval::judges::windowing::Policy::default()),
        "candidate_budget": requested["candidate_budget"],
        "force": requested["force"],
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    /// The Python-generated corpus (scripts/golden_config.py): the same requests accepted, and
    /// the same effective configuration for each, with every local CLI installed.
    #[test]
    fn validation_and_resolution_match_python() {
        let cases: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/config-golden.json")).unwrap();
        let models = crate::catalog::model_catalog(|_| true, &Value::Null);
        let rubrics = crate::catalog::rubric_catalog();
        for (index, case) in cases.as_array().unwrap().iter().enumerate() {
            let validated = super::validate_config(&case["request"]);
            assert_eq!(
                validated.is_ok(),
                case["valid"] == true,
                "case {index}: {validated:?} {}",
                case["request"]
            );
            let Ok(validated) = validated else { continue };
            let evaluated: Vec<(Option<String>, String)> = case["evaluated"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e["id"].as_str().map(str::to_string),
                        e["family"].as_str().unwrap().to_string(),
                    )
                })
                .collect();
            let effective = super::resolve(&validated, &models, &rubrics, &evaluated).ok();
            assert_eq!(
                effective.unwrap_or(Value::Null),
                case["effective"],
                "case {index}: {}",
                case["request"]
            );
        }
    }
}
