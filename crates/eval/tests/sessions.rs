//! The Python-generated corpus (scripts/golden_sessions.py): sessions and turns rebuilt from
//! synthetic Cases and turn rows, each turn's rendering, its token counts under every counter,
//! and compacted tool texts must match Python exactly.

use std::collections::HashMap;

use monopole_ces::sessions::{SubagentSpan, session_view, turn_json, turns_from_rows};
use monopole_eval::render::{compact_tool_text, render_raw_turn};
use monopole_eval::tokens::{TOKEN_COUNTERS, count_tokens};
use serde_json::Value;

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/sessions-golden.json")).unwrap()
}

fn spans(value: &Value) -> HashMap<String, SubagentSpan> {
    value
        .as_object()
        .into_iter()
        .flatten()
        .map(|(child, span)| {
            assert!(
                span["tool_calls"].is_null(),
                "golden spans are counted ones"
            );
            let found = SubagentSpan {
                span_id: span["span_id"].as_str().unwrap().into(),
                agent_type: span["agent_type"].as_str().map(str::to_string),
                tool_calls: None,
                tokens: span["tokens"].as_i64(),
                counted_tool_calls: span["counted_tool_calls"].as_i64().unwrap(),
            };
            (child.clone(), found)
        })
        .collect()
}

#[test]
fn sessions_turns_renderings_and_token_counts_match_python() {
    let golden = golden();
    for scenario in golden["sessions"].as_array().unwrap() {
        let name = scenario["name"].as_str().unwrap();
        let trajectory = scenario["trajectory_id"].as_str().unwrap();
        let turns = if let Some(rows) = scenario["rows"].as_array() {
            turns_from_rows(trajectory, rows)
        } else {
            let children: Vec<(String, Vec<Value>)> = scenario["children"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(child, cases)| (child.clone(), cases.as_array().unwrap().clone()))
                .collect();
            let view = session_view(
                trajectory,
                scenario["cases"].as_array().unwrap(),
                &children,
                &spans(&scenario["spans"]),
            );
            assert_eq!(
                view.config_version.as_deref(),
                scenario["config_version"].as_str()
            );
            assert_eq!(view.git_branch.as_deref(), scenario["git_branch"].as_str());
            view.turns
        };
        let expected = scenario["turns"].as_array().unwrap();
        assert_eq!(turns.len(), expected.len(), "{name}");
        for (position, (turn, want)) in turns.iter().zip(expected).enumerate() {
            assert_eq!(turn_json(turn), want["turn"], "{name} turn {position}");
            let rendered = render_raw_turn(turn, position + 1);
            assert_eq!(
                rendered,
                want["rendered"].as_str().unwrap(),
                "{name} turn {position}"
            );
            for counter in TOKEN_COUNTERS {
                assert_eq!(
                    count_tokens(&rendered, counter).unwrap() as u64,
                    want["tokens"][counter].as_u64().unwrap(),
                    "{name} turn {position} {counter}"
                );
            }
        }
    }
}

#[test]
fn compacted_texts_and_token_counts_match_python() {
    for case in golden()["texts"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        assert_eq!(compact_tool_text(text), case["compact"].as_str().unwrap());
        for counter in TOKEN_COUNTERS {
            assert_eq!(
                count_tokens(text, counter).unwrap() as u64,
                case["tokens"][counter].as_u64().unwrap(),
                "{counter}"
            );
        }
    }
}
