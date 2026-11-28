//! The terminal `judge` command (`cli.py` `cmd_judge`): reviews the newest sessions with a
//! fixed judge panel and writes each finished review's Score under its panel's Scorer.
//!
//! Each session gets fresh judge clients: a failed panel aborts its clients for good, and that
//! must not cancel the sessions after it. Finished reviews are written even when another session
//! failed, so a rerun doesn't pay to judge them again; a failed session writes nothing.

use std::collections::HashMap;
use std::sync::Mutex;

use monopole_ces::reads::{Reads, SubagentCounts};
use monopole_ces::score::{Score, WriteError};
use monopole_ces::sessions::{SessionView, session_is_evaluable};
use monopole_ces::time::DateTime;
use monopole_eval::judges::cli::{CliJudge, Provider};
use monopole_eval::judges::http::HttpJudge;
use monopole_eval::judges::plan::{build_judging_plan, judging_plan_totals};
use monopole_eval::judges::review::{ChatClient, JudgeError, SessionReview};
use monopole_eval::judges::windowing::Policy;
use serde_json::{Value, json};

use crate::catalog::{model_catalog, rubric_catalog, which};
use crate::ces::with_fresh_ces;
use crate::failure::{Failure, Result, configuration};
use crate::scoring::pass_id;

pub struct Args {
    pub since: Option<DateTime>,
    pub limit: usize,
    pub rubric: Option<String>,
    pub judge_models: Vec<String>,
    pub force: bool,
    pub entity: Option<String>,
    pub project: Option<String>,
}

/// `--since`'s formats (`_parse_datetime`), all UTC.
pub fn parse_since(text: &str) -> std::result::Result<DateTime, String> {
    let shape = regex::Regex::new(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}Z?)?$").unwrap();
    shape
        .is_match(text)
        .then(|| DateTime::parse(text.trim_end_matches('Z')))
        .flatten()
        .ok_or_else(|| format!("Cannot parse datetime: {text}"))
}

/// The ordered judge panel, resolved through the current model catalog
/// (`_resolve_judge_panel`), each as a positioned judge's dump.
fn judge_panel(requested: &[String]) -> Result<Vec<Value>> {
    let path = std::env::var("PATH").unwrap_or_default();
    let catalog = model_catalog(|executable| which(executable, &path));
    let ids: Vec<String> = if requested.is_empty() {
        catalog["recommended_judges"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    } else {
        requested.to_vec()
    };
    if !(1..=3).contains(&ids.len()) {
        return Err(configuration(
            "judge_models must contain one through three models",
        ));
    }
    let mut judges = Vec::new();
    for (position, id) in ids.iter().enumerate() {
        let Some(model) = catalog["available_models"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|model| model["id"] == json!(id))
        else {
            return Err(configuration(format!("Unknown judge model: {id}")));
        };
        let roles = model["supported_roles"].as_array();
        if !roles.is_some_and(|roles| roles.contains(&json!("judge"))) {
            return Err(configuration(format!(
                "Model {id} does not support judging"
            )));
        }
        let mut judge = model.clone();
        judge["role"] = json!("judge");
        judge["position"] = json!(position + 1);
        judges.push(judge);
    }
    for (index, id) in ids.iter().enumerate() {
        if ids[..index].contains(id) {
            return Err(configuration("judge model IDs must be unique"));
        }
    }
    Ok(judges)
}

/// The rubrics `--rubric` names, in order and each once, or every rubric; Err holds the
/// unknown-rubric line to print.
fn selected_rubrics(rubric: Option<&str>) -> std::result::Result<Vec<Value>, String> {
    let all = rubric_catalog()["rubrics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let Some(rubric) = rubric else {
        return Ok(all);
    };
    let mut requested: Vec<&str> = Vec::new();
    for part in rubric.split(',').map(str::trim) {
        if !requested.contains(&part) {
            requested.push(part);
        }
    }
    let find = |name: &str| all.iter().find(|r| r["id"] == json!(name)).cloned();
    let unknown: Vec<&str> = requested
        .iter()
        .copied()
        .filter(|name| find(name).is_none())
        .collect();
    if requested.iter().any(|name| name.is_empty()) || !unknown.is_empty() {
        let rendered = if unknown.is_empty() {
            rubric.to_string()
        } else {
            unknown.join(", ")
        };
        let available: Vec<&str> = all.iter().filter_map(|r| r["id"].as_str()).collect();
        return Err(format!(
            "Unknown rubric(s): {rendered}. Available: {}",
            available.join(", ")
        ));
    }
    Ok(requested.into_iter().filter_map(find).collect())
}

/// The W&B entity and project for judge inference: the flags, then the adapter's project, then
/// the default (`ces_commands.inference_project`).
pub fn inference_project(entity: Option<&str>, project: Option<&str>) -> (String, String) {
    let (adapter_entity, adapter_project) = crate::ces::adapter_project();
    let pick = |given: Option<&str>, adapter: &str, default: &str| {
        [given.unwrap_or_default(), adapter, default]
            .into_iter()
            .find(|v| !v.is_empty())
            .unwrap_or_default()
            .to_string()
    };
    (
        pick(
            entity,
            &adapter_entity,
            monopole_eval::judges::inference::DEFAULT_ENTITY,
        ),
        pick(
            project,
            &adapter_project,
            monopole_eval::judges::inference::DEFAULT_PROJECT,
        ),
    )
}

/// One chat client for a judge (`_make_model_client`): a confined local CLI, or HTTP inference.
pub fn make_client(judge: &Value, entity: &str, project: &str) -> Result<Box<dyn ChatClient>> {
    let provider = judge["provider"].as_str().unwrap_or_default();
    if let Some(local) = Provider::parse(provider) {
        return Ok(Box::new(CliJudge::new(local)));
    }
    match HttpJudge::new(provider, entity, project) {
        Ok(client) => Ok(Box::new(client)),
        Err(message) if message.starts_with("unsupported judge backend") => {
            Err(Failure::Other(message))
        }
        Err(message) => Err(configuration(message)),
    }
}

/// The newest `limit` sessions with a turn since `since` that are agent sessions throughout
/// (`sessions_to_judge`). The judge renders each subagent's type and tool-call count only, so
/// counts stand in for their Cases.
fn sessions_to_judge(reads: &Reads, since: DateTime, limit: usize) -> Result<Vec<SessionView>> {
    let counts = SubagentCounts::default();
    let mut found = Vec::new();
    for sid in reads.find_sessions(Some(since), None, Some(limit))? {
        let session = reads.read_session(&sid, Some(&counts))?;
        if !session.turns.is_empty() && session_is_evaluable(&session.turns) {
            found.push(session);
        }
    }
    Ok(found)
}

/// Each finished Score with its session's ID.
type Pending = Vec<(Score, String)>;

fn short(id: &str) -> String {
    id.chars().take(12).collect()
}

/// Judges each session with the panel (`_judge_sessions`): the plan, each finished Score with
/// its session ID, and how many sessions failed.
fn judge_sessions(
    args: &Args,
    sessions: &[SessionView],
    judges: &[Value],
    rubrics: &[Value],
) -> Result<(Value, Pending, usize)> {
    let mut trace_ids: Vec<&str> = sessions
        .iter()
        .flat_map(|s| s.turns.iter().map(|t| t.trace_id.as_str()))
        .collect();
    trace_ids.sort();
    let policy = Policy::default();
    let refs: Vec<&SessionView> = sessions.iter().collect();
    let plan = build_judging_plan(
        &refs,
        &format!("cli-direct:{}", trace_ids.join(",")),
        rubrics,
        judges,
        &policy,
    )
    .map_err(|e| Failure::Other(e.to_string()))?;
    let (entity, project) = inference_project(args.entity.as_deref(), args.project.as_deref());
    let calls: Mutex<HashMap<String, Value>> = Mutex::new(HashMap::new());
    let load = |request_id: &str| Ok(calls.lock().unwrap().get(request_id).cloned());
    let record = |call: Value| {
        let id = call["request_id"].as_str().unwrap_or_default().to_string();
        let mut calls = calls.lock().unwrap();
        match calls.get(&id) {
            Some(existing) if *existing != call => Err("ValueError".to_string()),
            Some(_) => Ok(()),
            None => {
                calls.insert(id, call);
                Ok(())
            }
        }
    };
    let mut pending = Vec::new();
    let mut errors = 0;
    for session in sessions {
        let owned = judges
            .iter()
            .map(|judge| {
                Ok((
                    judge["id"].as_str().unwrap_or_default().to_string(),
                    make_client(judge, &entity, &project)?,
                ))
            })
            .collect::<Result<Vec<(String, Box<dyn ChatClient>)>>>()?;
        let clients: HashMap<String, &dyn ChatClient> = owned
            .iter()
            .map(|(id, client)| (id.clone(), client.as_ref()))
            .collect();
        let review = SessionReview {
            session,
            clients: &clients,
            rubrics,
            judges,
            plan: &plan,
            policy: &policy,
            load: &load,
            record: &record,
            cancel_requested: &|| false,
            activity: None,
        };
        let scores = match review.run() {
            Ok(scores) => scores,
            Err(JudgeError::Execution {
                scores, failures, ..
            }) if failures.is_empty() => scores,
            Err(error) => {
                errors += 1;
                eprintln!(
                    "Error judging session {}: {error}",
                    short(&session.conversation_id)
                );
                continue;
            }
        };
        let run_time = session.turns.first().map(|t| t.started_at);
        for mut score in scores {
            score.stamp(
                session.config_version.as_deref(),
                session.git_branch.as_deref(),
                run_time.as_ref(),
            );
            pending.push((score, session.conversation_id.clone()));
        }
    }
    Ok((plan, pending, errors))
}

/// Runs `judge`; returns the exit code.
pub fn judge(args: &Args) -> Result<i32> {
    let since = args
        .since
        .unwrap_or_else(|| DateTime::now().plus_micros(-24 * 3600 * 1_000_000));
    let judges = judge_panel(&args.judge_models)?;
    let rubrics = match selected_rubrics(args.rubric.as_deref()) {
        Ok(rubrics) => rubrics,
        Err(line) => {
            println!("{line}");
            return Ok(2);
        }
    };
    with_fresh_ces(|connection| {
        let reads = connection.reads();
        let sessions = sessions_to_judge(&reads, since, args.limit)?;
        if sessions.is_empty() {
            println!("No eligible agent sessions found.");
            return Ok(0);
        }
        let (plan, pending, errors) = judge_sessions(args, &sessions, &judges, &rubrics)?;
        let (catalog, writes) = reads.plan_judge_writes(&pending, args.force)?;
        let writer = Reads {
            client: reads.client,
            catalog: &catalog,
            names: reads.names,
        };
        let pass = pass_id();
        let mut written = 0;
        for (sid, scores) in &writes {
            writer
                .write_scores(&pass, "trajectory", sid, scores)
                .map_err(|error| match error {
                    WriteError::Ces(error) => Failure::from(error),
                    WriteError::Invalid(text) => Failure::Other(text),
                })?;
            written += scores.len();
        }
        let totals = judging_plan_totals(&plan);
        println!(
            "Judged {} sessions across {} reviewer windows ({} rubric scores). Wrote {written}.",
            totals["sessions_planned"],
            totals["windows_planned"],
            pending.len()
        );
        if errors > 0 {
            println!("  Errors: {errors} (use -v for details)");
        }
        Ok(if errors > 0 { 1 } else { 0 })
    })
}

#[cfg(test)]
mod tests {
    use super::selected_rubrics;

    fn ids(found: Vec<serde_json::Value>) -> Vec<String> {
        found
            .iter()
            .map(|rubric| rubric["id"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn rubric_keeps_the_requested_order_once_each() {
        let found = selected_rubrics(Some(
            " judge.tool_choice,judge.verification , judge.tool_choice",
        ));
        assert_eq!(
            ids(found.unwrap()),
            ["judge.tool_choice", "judge.verification"]
        );
        let all = ids(selected_rubrics(None).unwrap());
        assert!(all.len() > 2 && all.contains(&"judge.error_recovery".to_string()));
    }

    #[test]
    fn rubric_refuses_unknown_and_empty_names() {
        let unknown = selected_rubrics(Some("judge.verification,nope,nope")).unwrap_err();
        assert!(
            unknown.starts_with("Unknown rubric(s): nope. Available: judge.verification, "),
            "{unknown}"
        );
        // An empty name is unknown too, rendered as Python's ", ".join did.
        let empty = selected_rubrics(Some("judge.verification,,nope")).unwrap_err();
        assert!(
            empty.starts_with("Unknown rubric(s): , nope. Available: "),
            "{empty}"
        );
    }
}
