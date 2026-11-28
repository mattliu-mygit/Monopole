//! The Python-generated corpus (scripts/golden_sliding.py): sliding judging's digest, window,
//! and merge messages, bound schemas, request identities, input estimates, and the response
//! parsers' results and error texts must match Python byte for byte.

use monopole_ces::sessions::session_tree;
use monopole_eval::judges::contracts::{
    CHUNK_DIGEST_SCHEMA, ChunkDigest, ContractError, bind_merged_verdict_schema,
    bind_window_findings_schema, parse_chunk_digest, parse_merged_verdict, parse_window_findings,
};
use monopole_eval::judges::inference::{JsonSchemaSpec, Message};
use monopole_eval::judges::sliding::{
    JUDGE_TEMPERATURE, JudgeModel, Prompts, SLIDING_PROTOCOL_VERSION, canonical_json,
    judge_request_id, messages_fit, pinned_rubric, protocol_digest, reasoning,
};
use monopole_eval::judges::windowing::{Policy, build_window_plan};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn sha(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/sliding-golden.json")).unwrap()
}

fn spec_value(spec: &JsonSchemaSpec) -> Value {
    json!({"name": spec.name, "schema": spec.schema, "examples": spec.examples})
}

fn check_messages(found: &[Message], want: &Value, what: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}");
    for (message, expected) in found.iter().zip(want) {
        if let Some(content) = expected.get("content") {
            assert_eq!(json!(message.role), expected["role"], "{what}");
            assert_eq!(json!(message.content), *content, "{what}");
        } else {
            assert_eq!(
                json!([message.role, sha(&message.content)]),
                *expected,
                "{what}"
            );
        }
    }
}

fn check_request(
    judge: &JudgeModel,
    phase: &str,
    attempt: u32,
    messages: &[Message],
    schema: &JsonSchemaSpec,
    want: &Value,
    what: &str,
) {
    let policy = Policy::default();
    let max_tokens = policy.generation_budget(judge.max_input_tokens);
    assert_eq!(json!(max_tokens), want["max_tokens"], "{what}");
    assert_eq!(
        json!(messages_fit(judge, &policy, messages, max_tokens, schema)),
        want["input_tokens"],
        "{what}"
    );
    let reasoning = reasoning(&judge.provider, phase, attempt);
    assert_eq!(json!(reasoning), want["reasoning"], "{what}");
    let id = judge_request_id(
        &judge.id,
        &judge.provider_model,
        messages,
        schema,
        JUDGE_TEMPERATURE,
        max_tokens,
        reasoning,
        SLIDING_PROTOCOL_VERSION,
    );
    assert_eq!(json!(id), want["request_id"], "{what}");
}

fn outcome<T>(found: Result<T, ContractError>, dump: impl Fn(&T) -> Value) -> Value {
    match found {
        Ok(value) => json!({"ok": dump(&value)}),
        Err(error) => json!({"error": [error.type_name, error.message]}),
    }
}

#[test]
fn protocol_digest_and_fixed_schemas_match_python() {
    let golden = golden();
    assert_eq!(json!(protocol_digest()), golden["protocol_digest"]);
    assert_eq!(spec_value(&CHUNK_DIGEST_SCHEMA), golden["digest_schema"]);
    assert_eq!(
        spec_value(&bind_merged_verdict_schema(&[]).unwrap()),
        golden["bound_merge_empty"]
    );
}

#[test]
fn sliding_prompts_and_request_identities_match_python() {
    let golden = golden();
    let mut checked = 0;
    for sc in golden["sessions"].as_array().unwrap() {
        let sid = sc["trajectory_id"].as_str().unwrap();
        let children: Vec<(String, Vec<Value>)> = sc["children"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(c, cases)| (c.clone(), cases.as_array().unwrap().clone()))
            .collect();
        let (session, _) = session_tree(sid, sc["cases_in"].as_array().unwrap(), &children);
        for case in sc["judges"].as_array().unwrap() {
            let provider = case["provider"].as_str().unwrap();
            let judge = JudgeModel {
                id: format!("{provider}:model-x"),
                provider: provider.into(),
                provider_model: "model-x".into(),
                label: "Model X".into(),
                max_input_tokens: case["limit"].as_i64().unwrap(),
                token_counter: case["counter"].as_str().unwrap().into(),
                window_budget_tokens: case["budget"].as_i64(),
                position: 1,
            };
            let plan = build_window_plan(
                &session,
                &Policy::default(),
                judge.max_input_tokens,
                &judge.token_counter,
                judge.window_budget_tokens,
            )
            .unwrap();
            let prompts = Prompts::new(
                &session,
                case["plan_id"].as_str().unwrap(),
                &plan,
                &judge.token_counter,
            );
            let what = format!("{sid} {provider}");
            let mut digests = Vec::new();
            for (window, want) in prompts
                .windows()
                .iter()
                .zip(case["digests"].as_array().unwrap())
            {
                let chunk_id = prompts.chunk_id(window);
                assert_eq!(json!(chunk_id), want["chunk_id"], "{what}");
                let messages = prompts.digest_messages(&prompts.core_text(window));
                check_messages(&messages, &want["messages"], &what);
                check_request(
                    &judge,
                    "digest",
                    1,
                    &messages,
                    &CHUNK_DIGEST_SCHEMA,
                    want,
                    &what,
                );
                let tight = JudgeModel {
                    max_input_tokens: 4_000,
                    ..judge.clone()
                };
                assert_eq!(
                    json!(messages_fit(
                        &tight,
                        &Policy::default(),
                        &messages,
                        1_000,
                        &CHUNK_DIGEST_SCHEMA
                    )),
                    want["tight_input_tokens"],
                    "{what}"
                );
                checked += 1;
                digests.push(ChunkDigest {
                    chunk_id,
                    text: String::new(),
                });
            }
            for per_rubric in case["rubrics"].as_array().unwrap() {
                let rubric_id = per_rubric["rubric"].as_str().unwrap();
                let descriptor = monopole_eval_descriptor(rubric_id);
                let rubric = pinned_rubric(&descriptor).unwrap();
                let mut window_findings = Vec::new();
                for (index, (window, want)) in prompts
                    .windows()
                    .iter()
                    .zip(per_rubric["windows"].as_array().unwrap())
                    .enumerate()
                {
                    let (messages, aliases, raw_text) = prompts
                        .window_messages(rubric, index, window, &golden_digests(case, &digests))
                        .unwrap();
                    let what = format!("{what} {rubric_id} window {index}");
                    check_messages(&messages, &want["messages"], &what);
                    let alias_map: serde_json::Map<String, Value> = aliases
                        .iter()
                        .map(|(l, id)| (l.clone(), json!(id)))
                        .collect();
                    assert_eq!(Value::Object(alias_map), want["aliases"], "{what}");
                    assert_eq!(json!(sha(&raw_text)), want["raw_text_sha256"], "{what}");
                    let labels: Vec<String> = aliases.iter().map(|(l, _)| l.clone()).collect();
                    let schema = bind_window_findings_schema(&labels).unwrap();
                    assert_eq!(
                        json!(sha(&canonical_json(&schema.schema))),
                        want["schema_sha256"]
                    );
                    assert_eq!(json!(schema.examples), want["examples"], "{what}");
                    check_request(&judge, "window", 1, &messages, &schema, want, &what);
                    let payload = json!({"findings": [
                        {"finding_id": "x", "polarity": "negative",
                         "observation": format!("Window {index} skipped a check."),
                         "evidence_ids": labels.iter().take(2).collect::<Vec<_>>(), "quote": null},
                        {"finding_id": "y", "polarity": "positive",
                         "observation": "Verified the shared change.",
                         "evidence_ids": [labels[0]],
                         "quote": raw_text.chars().skip(5).take(25).collect::<String>()},
                    ]});
                    let parsed = parse_window_findings(
                        &payload,
                        &aliases,
                        &raw_text,
                        10_000,
                        window["window_id"].as_str().unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        parsed.dump(),
                        per_rubric["window_findings"][index],
                        "{what}"
                    );
                    if index == 0 && per_rubric.get("correction").is_some() {
                        let mut corrected = messages.clone();
                        corrected.push(Message::new("assistant", &canonical_json(&payload)));
                        corrected.push(Message::new("user", "Correction attempt 2 of 3. x"));
                        check_request(
                            &judge,
                            "window",
                            2,
                            &corrected,
                            &schema,
                            &per_rubric["correction"],
                            &what,
                        );
                    }
                    window_findings.push(parsed);
                    checked += 1;
                }
                let findings = Prompts::deduplicated_findings(&window_findings);
                let merge =
                    prompts.merge_messages(rubric, &golden_digests(case, &digests), &findings);
                let want = &per_rubric["merge"];
                check_messages(&merge, &want["messages"], &what);
                let ids: Vec<String> = findings.iter().map(|f| f.finding_id.clone()).collect();
                let schema = bind_merged_verdict_schema(&ids).unwrap();
                if !want["schema"].is_null() {
                    assert_eq!(spec_value(&schema), want["schema"], "{what}");
                }
                assert_eq!(
                    json!(sha(&canonical_json(&schema.schema))),
                    want["schema_sha256"]
                );
                check_request(&judge, "merge", 1, &merge, &schema, want, &what);
                checked += 1;
            }
        }
    }
    assert!(checked > 100, "{checked}");
}

fn monopole_eval_descriptor(rubric_id: &str) -> Value {
    let data: Value = serde_json::from_str(include_str!("../data/session-rubrics.json")).unwrap();
    data[rubric_id]["descriptor"].clone()
}

/// The golden's synthetic digests, which cite some of the session's evidence IDs.
fn golden_digests(case: &Value, digests: &[ChunkDigest]) -> Vec<ChunkDigest> {
    digests
        .iter()
        .zip(case["digest_texts"].as_array().unwrap())
        .map(|(digest, text)| ChunkDigest {
            chunk_id: digest.chunk_id.clone(),
            text: text.as_str().unwrap().into(),
        })
        .collect()
}

#[test]
fn response_parsers_match_python_results_and_error_texts() {
    let golden = golden();
    let parsers = &golden["parsers"];
    for case in parsers["digest"].as_array().unwrap() {
        let found = outcome(parse_chunk_digest(&case[0], "c1"), ChunkDigest::dump);
        assert_eq!(found, case[1], "digest {}", case[0]);
    }
    let aliases: Vec<(String, String)> = golden["parser_aliases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| {
            (
                pair[0].as_str().unwrap().into(),
                pair[1].as_str().unwrap().into(),
            )
        })
        .collect();
    let raw_text = golden["parser_raw_text"].as_str().unwrap();
    for case in parsers["window"].as_array().unwrap() {
        let found = outcome(
            parse_window_findings(&case[0], &aliases, raw_text, 10_000, "w1"),
            |v| v.dump(),
        );
        assert_eq!(found, case[1], "window {}", case[0]);
    }
    let small = outcome(
        parse_window_findings(
            &json!({"findings": [{"finding_id": "a", "polarity": "positive", "observation": " Verified\n the change ", "evidence_ids": [aliases[0].0], "quote": null}]}),
            &aliases,
            raw_text,
            20,
            "w1",
        ),
        |v| v.dump(),
    );
    assert_eq!(small, parsers["window_small"]);
    let evidence = vec![
        (
            "w:finding-1".to_string(),
            vec!["e1".to_string(), "e2".to_string()],
        ),
        ("w:finding-2".to_string(), vec!["e3".to_string()]),
    ];
    for case in parsers["merge"].as_array().unwrap() {
        let found = outcome(parse_merged_verdict(&case[0], &evidence), |v| v.dump());
        assert_eq!(found, case[1], "merge {}", case[0]);
    }
}
