//! The Python-generated corpus (scripts/golden_plan.py): canonical judging plans, their totals
//! and IDs, invalid requests' errors, and tampered plans' authentication must match Python.

use monopole_ces::sessions::{SessionView, session_tree};
use monopole_eval::judges::plan::{build_judging_plan, judging_plan_totals, plan_id_matches};
use monopole_eval::judges::windowing::Policy;
use serde_json::{Value, json};

fn session(entry: &Value) -> SessionView {
    let children: Vec<(String, Vec<Value>)> = entry[2]
        .as_object()
        .unwrap()
        .iter()
        .map(|(c, cases)| (c.clone(), cases.as_array().unwrap().clone()))
        .collect();
    session_tree(
        entry[0].as_str().unwrap(),
        entry[1].as_array().unwrap(),
        &children,
    )
    .0
}

fn policy(dump: &Value) -> Policy {
    Policy {
        large_model_threshold_tokens: dump["large_model_threshold_tokens"].as_i64().unwrap(),
        digest_max_tokens: dump["digest_max_tokens"].as_i64().unwrap(),
        finding_max_tokens: dump["finding_max_tokens"].as_i64().unwrap(),
        overlap_turns: dump["overlap_turns"].as_i64().unwrap(),
        max_chunks: dump["max_chunks"].as_i64().unwrap(),
    }
}

#[test]
fn judging_plans_match_python() {
    let golden: Value = serde_json::from_str(include_str!("fixtures/plan-golden.json")).unwrap();
    let rubrics = golden["rubrics"].as_array().unwrap();
    for case in golden["cases"].as_array().unwrap() {
        let sessions: Vec<SessionView> = case["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .map(session)
            .collect();
        let refs: Vec<&SessionView> = sessions.iter().collect();
        let plan = build_judging_plan(
            &refs,
            case["cohort_id"].as_str().unwrap(),
            rubrics,
            case["judges"].as_array().unwrap(),
            &policy(&case["policy"]),
        )
        .unwrap();
        assert_eq!(plan, case["plan"]);
        assert_eq!(plan["plan_id"], case["plan"]["plan_id"]);
        assert_eq!(judging_plan_totals(&plan), case["totals"]);
    }
    let first = &golden["cases"][0]["sessions"][0];
    let one = session(first);
    for error in golden["errors"].as_array().unwrap() {
        let found = build_judging_plan(
            &[&one],
            error["cohort_id"].as_str().unwrap(),
            error["rubrics"].as_array().unwrap(),
            error["judges"].as_array().unwrap(),
            &Policy::default(),
        );
        assert_eq!(json!(found.err()), error["error"], "{}", error["name"]);
    }
    for tampered in golden["tampered"].as_array().unwrap() {
        assert_eq!(
            json!(plan_id_matches(&tampered[1])),
            tampered[2],
            "{}",
            tampered[0]
        );
    }
}
