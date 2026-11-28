//! The Python-generated corpus (scripts/golden_windows.py): sliding judging's raw-window plans,
//! each planned window's rendering, and tampered windows' errors must match Python exactly.

use monopole_ces::sessions::session_tree;
use monopole_eval::judges::windowing::{PlanError, Policy, build_window_plan, render_raw_window};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[test]
fn window_plans_and_renderings_match_python() {
    let golden: Value = serde_json::from_str(include_str!("fixtures/windows-golden.json")).unwrap();
    for sc in golden["sessions"].as_array().unwrap() {
        let sid = sc["trajectory_id"].as_str().unwrap();
        let children: Vec<(String, Vec<Value>)> = sc["children"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(c, cases)| (c.clone(), cases.as_array().unwrap().clone()))
            .collect();
        let (session, _) = session_tree(sid, sc["cases_in"].as_array().unwrap(), &children);
        for case in sc["plans"].as_array().unwrap() {
            let mut policy = Policy::default();
            let fields = &case["policy"];
            if let Some(n) = fields["max_chunks"].as_i64() {
                policy.max_chunks = n;
            }
            if let Some(n) = fields["digest_max_tokens"].as_i64() {
                policy.digest_max_tokens = n;
            }
            if let Some(n) = fields["finding_max_tokens"].as_i64() {
                policy.finding_max_tokens = n;
            }
            let counter = case["counter"].as_str().unwrap();
            let what = format!("{sid} {}", case);
            let what = &what[..what.len().min(200)];
            let found = build_window_plan(
                &session,
                &policy,
                case["model_limit"].as_i64().unwrap(),
                counter,
                case["budget"].as_i64(),
            );
            let plan = match found {
                Err(PlanError::Inapplicable) => {
                    assert!(case.get("inapplicable").is_some(), "{what}: Python planned");
                    continue;
                }
                Err(PlanError::Invalid(text)) => {
                    assert_eq!(json!(text), case["error"], "{what}");
                    continue;
                }
                Ok(plan) => plan,
            };
            assert_eq!(plan, case["plan"], "{what}: plan");
            for (window, want) in plan["windows"]
                .as_array()
                .unwrap()
                .iter()
                .zip(case["renders"].as_array().unwrap())
            {
                let (text, evidence) = render_raw_window(&session, window, counter).unwrap();
                assert_eq!(
                    json!(hex::encode(Sha256::digest(text.as_bytes()))),
                    want["text_sha256"],
                    "{what}: render"
                );
                assert_eq!(json!(evidence), want["evidence_ids"], "{what}: evidence");
            }
            for item in case["tampered"].as_array().into_iter().flatten() {
                let found = render_raw_window(&session, &item[1], counter);
                let got = match found {
                    Ok(_) => Value::Null,
                    Err(error) => json!(error.to_string()),
                };
                assert_eq!(got, item[2], "{what}: tampered {}", item[0]);
            }
        }
    }
}
