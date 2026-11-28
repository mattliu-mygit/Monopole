//! Deterministic session-only plans for sliding-window judging (`judges/plan.py`): every
//! session's turns with their rendered digests and token estimates, and each positioned
//! reviewer's window plan or capacity skip, named by a digest of the whole content so a stored
//! plan authenticates its evidence, models, rubrics, and policy.

use monopole_ces::sessions::SessionView;
use serde_json::{Value, json};

use super::sliding::{current_rubric, same_descriptor, sha256_id};
use super::windowing::{PlanError, Policy, build_window_plan};
use crate::render::render_raw_turn;
use crate::tokens::count_tokens;

pub const PLAN_SCHEMA_VERSION: &str = "3";

/// `JudgingContextPolicy.model_dump(mode="json")`.
pub fn policy_dump(policy: &Policy) -> Value {
    json!({
        "contract_version": "4",
        "large_model_threshold_tokens": policy.large_model_threshold_tokens,
        "digest_max_tokens": policy.digest_max_tokens,
        "finding_max_tokens": policy.finding_max_tokens,
        "overlap_turns": policy.overlap_turns,
        "max_chunks": policy.max_chunks,
    })
}

fn text_digest(text: &str) -> String {
    sha256_id(&json!(text))
}

fn reviewer_plan(session: &SessionView, judge: &Value, policy: &Policy) -> Result<Value, String> {
    let position = judge["position"].clone();
    let found = build_window_plan(
        session,
        policy,
        judge["max_input_tokens"].as_i64().unwrap_or(0),
        judge["token_counter"].as_str().unwrap_or_default(),
        judge["window_budget_tokens"].as_i64(),
    );
    let plan = match found {
        Err(PlanError::Inapplicable) => {
            return Ok(json!({
                "position": position,
                "status": "skipped",
                "skip_reason": "insufficient_context_capacity",
                "window_plan": null,
            }));
        }
        Err(PlanError::Invalid(text)) => return Err(text),
        Ok(plan) => plan,
    };
    let windows: Vec<Value> = plan["windows"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|w| {
            json!({
                "index": w["index"],
                "core_trace_ids": w["core_trace_ids"],
                "raw_trace_ids": w["raw_trace_ids"],
                "raw_tokens": w["raw_tokens"],
            })
        })
        .collect();
    Ok(json!({
        "position": position,
        "status": "planned",
        "skip_reason": null,
        "window_plan": {
            "input_cap_tokens": plan["input_cap_tokens"],
            "raw_budget_tokens": plan["raw_budget_tokens"],
            "target_raw_tokens": plan["target_raw_tokens"],
            "token_counter": plan["token_counter"],
            "capacity_reserve_tokens": plan["capacity_reserve_tokens"],
            "merge_input_tokens": plan["merge_input_tokens"],
            "windows": windows,
        },
    }))
}

fn body(plan: &Value) -> Value {
    json!({
        "protocol_version": plan["protocol_version"],
        "cohort_id": plan["cohort_id"],
        "context_policy": plan["context_policy"],
        "rubrics": plan["rubrics"],
        "reviewers": plan["reviewers"],
        "sessions": plan["sessions"],
    })
}

/// The one authoritative judging plan, as `JudgingPlan.model_dump(mode="json")`. `rubrics`
/// are pinned catalog descriptors and `judges` pinned positioned judges, both as stored.
pub fn build_judging_plan(
    sessions: &[&SessionView],
    cohort_id: &str,
    rubrics: &[Value],
    judges: &[Value],
    policy: &Policy,
) -> Result<Value, String> {
    if cohort_id.is_empty() {
        return Err("cohort_id is required".into());
    }
    if !(1..=3).contains(&judges.len()) {
        return Err("judge_models must contain one through three judges".into());
    }
    let positions: Vec<Option<i64>> = judges.iter().map(|j| j["position"].as_i64()).collect();
    let expected: Vec<Option<i64>> = (1..=judges.len() as i64).map(Some).collect();
    if positions != expected {
        return Err("judge positions must be contiguous and ordered from 1".into());
    }
    let distinct: std::collections::HashSet<String> =
        judges.iter().map(|j| j["id"].to_string()).collect();
    if distinct.len() != judges.len() {
        return Err("judge model IDs must be unique".into());
    }
    if rubrics.is_empty() {
        return Err("rubrics must not be empty".into());
    }
    let rubric_ids: std::collections::HashSet<String> =
        rubrics.iter().map(|r| r["id"].to_string()).collect();
    if rubric_ids.len() != rubrics.len() {
        return Err("rubric IDs must be unique".into());
    }
    for descriptor in rubrics {
        let id = descriptor["id"].as_str().unwrap_or_default();
        let Some(current) = current_rubric(id) else {
            return Err(format!("Unknown session rubric: {id}"));
        };
        if !same_descriptor(descriptor, &current.descriptor) {
            return Err(format!("Pinned rubric {id} does not match current content"));
        }
    }
    let mut ordered: Vec<&SessionView> = sessions.to_vec();
    ordered.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
    let counter = judges[0]["token_counter"].as_str().unwrap_or_default();
    let mut planned = Vec::new();
    for session in ordered {
        let turns: Vec<Value> = session
            .turns
            .iter()
            .enumerate()
            .map(|(index, turn)| {
                let rendered = render_raw_turn(turn, index + 1);
                json!({
                    "trace_id": turn.trace_id,
                    "position": index + 1,
                    "estimated_tokens": count_tokens(&rendered, counter).unwrap_or(0),
                    "raw_digest": text_digest(&rendered),
                })
            })
            .collect();
        let reviewers = judges
            .iter()
            .map(|judge| reviewer_plan(session, judge, policy))
            .collect::<Result<Vec<_>, _>>()?;
        planned.push(json!({
            "conversation_id": session.conversation_id,
            "turns": turns,
            "reviewers": reviewers,
        }));
    }
    let mut plan = json!({
        "plan_id": null,
        "protocol_version": PLAN_SCHEMA_VERSION,
        "cohort_id": cohort_id,
        "context_policy": policy_dump(policy),
        "rubrics": rubrics,
        "reviewers": judges,
        "sessions": planned,
    });
    plan["plan_id"] = json!(sha256_id(&body(&plan)));
    Ok(plan)
}

/// Whether a stored plan's ID still names its content (`JudgingPlan._valid_identity`).
pub fn plan_id_matches(plan: &Value) -> bool {
    plan["plan_id"].as_str() == Some(sha256_id(&body(plan)).as_str())
}

/// Progress bounds derived from a plan instead of stored counters (`judging_plan_totals`).
pub fn judging_plan_totals(plan: &Value) -> Value {
    let sessions = plan["sessions"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let rubrics = plan["rubrics"].as_array().map_or(0, Vec::len);
    let reviewers = || {
        sessions
            .iter()
            .flat_map(|s| s["reviewers"].as_array().into_iter().flatten())
    };
    let windows: usize = reviewers()
        .filter_map(|r| r["window_plan"]["windows"].as_array())
        .map(Vec::len)
        .sum();
    let attempts = reviewers().filter(|r| r["status"] == "planned").count() * rubrics;
    let turns: usize = sessions
        .iter()
        .map(|s| s["turns"].as_array().map_or(0, Vec::len))
        .sum();
    json!({
        "sessions_planned": sessions.len(),
        "turns_considered": turns,
        "windows_planned": windows,
        "planned_rubrics": sessions.len() * rubrics,
        "minimum_reviewer_attempts": attempts,
        "maximum_reviewer_attempts": attempts,
        "maximum_digest_calls": windows,
        "maximum_window_calls": windows * rubrics,
        "maximum_merge_calls": attempts,
    })
}

/// The pinned plan of one session and reviewer, as `SessionPlan.reviewer` finds it.
pub fn reviewer_window_plan<'a>(
    plan: &'a Value,
    conversation_id: &str,
    position: i64,
) -> Option<&'a Value> {
    plan["sessions"]
        .as_array()?
        .iter()
        .find(|s| s["conversation_id"] == conversation_id)?["reviewers"]
        .as_array()?
        .iter()
        .find(|r| r["position"] == position)
}
