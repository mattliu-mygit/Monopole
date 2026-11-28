//! The Python-generated corpus (scripts/golden_scorers.py): every regex in `scorers/outcome.py`
//! on shared commands and outputs, each command's classification, the Scores `score` and
//! `backfill` compute for synthetic sessions, and remote URL paths must match Python exactly.

use monopole_ces::canonical_json::{CANONICAL, dumps};
use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::session_tree;
use monopole_eval::scorers::outcome::{all_patterns, classify_command};
use monopole_eval::scorers::session::{remote_path, scored_turns, session_dimensions};
use monopole_eval::scorers::{score_session, score_trajectory, score_turn};
use serde_json::{Value, json};

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/scorers-golden.json")).unwrap()
}

#[test]
fn every_outcome_regex_matches_as_python_does() {
    let golden = golden();
    let texts: Vec<&str> = golden["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    let python = golden["regexes"].as_array().unwrap();
    let rust = all_patterns();
    let mut python_set: Vec<(String, u64)> = python
        .iter()
        .map(|p| {
            (
                p["pattern"].as_str().unwrap().into(),
                p["flags"].as_u64().unwrap(),
            )
        })
        .collect();
    let mut rust_set: Vec<(String, u64)> = rust
        .iter()
        .map(|p| (p.source.to_string(), u64::from(p.flags)))
        .collect();
    python_set.sort();
    python_set.dedup();
    rust_set.sort();
    rust_set.dedup();
    assert_eq!(rust_set, python_set, "the Rust patterns are outcome.py's");
    for entry in python {
        let source = entry["pattern"].as_str().unwrap();
        let flags = entry["flags"].as_u64().unwrap() as u8;
        let pattern = rust
            .iter()
            .find(|p| p.source == source && p.flags == flags)
            .unwrap();
        for (index, text) in texts.iter().enumerate() {
            let want = &entry["matches"][index.to_string()];
            let found = pattern.search(text);
            if want.is_null() {
                assert!(
                    found.is_none(),
                    "{source:?} on {text:?}: Python finds nothing"
                );
                continue;
            }
            let found = found.unwrap_or_else(|| panic!("{source:?} on {text:?}: no match"));
            let first = &want["first"];
            let got = json!({
                "start": found.start,
                "end": found.end,
                "groups": found.groups,
            });
            assert_eq!(&got, first, "{source:?} on {text:?}");
            assert_eq!(
                pattern.finditer(text).len() as u64,
                want["count"].as_u64().unwrap(),
                "{source:?} count on {text:?}"
            );
            assert_eq!(
                pattern.match_start(text).is_some(),
                want["match"].as_bool().unwrap(),
                "{source:?} match on {text:?}"
            );
        }
    }
}

#[test]
fn commands_classify_as_python_classifies_them() {
    for pair in golden()["classify"].as_array().unwrap() {
        let command = pair[0].as_str().unwrap();
        let found = classify_command(command).map(|k| k.name());
        assert_eq!(found, pair[1].as_str(), "{command:?}");
    }
}

fn score_dict(score: &Score) -> Value {
    let value = match &score.value {
        ScoreValue::Number(n) => json!(n),
        ScoreValue::Bool(b) => json!(b),
        ScoreValue::Text(t) => json!(t),
    };
    json!({
        "scorer": score.scorer,
        "value": value,
        "tags": score.tags,
        "metadata": score.metadata,
        "granularity": score.granularity,
        "confidence": score.confidence,
        "reason": score.reason,
        "version": score.version,
    })
}

fn scores_or_error(found: Result<Vec<Score>, String>) -> (Option<Value>, Option<String>) {
    match found {
        Ok(scores) => (Some(scores.iter().map(score_dict).collect()), None),
        Err(error) => (None, Some(error)),
    }
}

#[test]
fn sessions_score_as_python_scores_them() {
    for sc in golden()["scenarios"].as_array().unwrap() {
        let sid = sc["trajectory_id"].as_str().unwrap();
        let children: Vec<(String, Vec<Value>)> = sc["children"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(c, cases)| (c.clone(), cases.as_array().unwrap().clone()))
            .collect();
        let (session, subagents) = session_tree(sid, sc["cases"].as_array().unwrap(), &children);
        let mut turns = Vec::new();
        for turn in &session.turns {
            let found = score_turn(turn).map(|mut scores| {
                for s in &mut scores {
                    s.stamp(
                        turn.config_version.as_deref(),
                        turn.git_branch.as_deref(),
                        Some(&turn.started_at),
                    );
                }
                scores
            });
            turns.push(match scores_or_error(found) {
                (Some(scores), _) => json!({"id": turn.trace_id, "scores": scores}),
                (_, error) => json!({"id": turn.trace_id, "error": error}),
            });
        }
        let expected = &sc["expected"];
        let got = match session_dimensions(&session, &sc["root"]) {
            Err(error) => json!({"turns": turns, "dimensions_error": error, "trajectories": []}),
            Ok(dimensions) => {
                let mut trajectories = Vec::new();
                for (index, view) in std::iter::once(&session).chain(&subagents).enumerate() {
                    let scored = scored_turns(view);
                    let found = score_trajectory(view, &dimensions).and_then(|mut whole| {
                        for s in &mut whole {
                            s.metadata.insert("scored_turns".into(), scored.clone());
                        }
                        let mut scores = if index == 0 {
                            score_session(view)?
                        } else {
                            Vec::new()
                        };
                        scores.extend(whole);
                        let run_time = view.turns.first().map(|t| t.started_at);
                        for s in &mut scores {
                            s.stamp(
                                session.config_version.as_deref(),
                                session.git_branch.as_deref(),
                                run_time.as_ref(),
                            );
                        }
                        Ok(scores)
                    });
                    trajectories.push(match scores_or_error(found) {
                        (Some(scores), _) => json!({
                            "id": view.conversation_id, "scored_turns": scored, "scores": scores,
                        }),
                        (_, error) => json!({"id": view.conversation_id, "error": error}),
                    });
                }
                let dims: Vec<Value> = dimensions
                    .iter()
                    .map(|(f, v, s)| json!([f, v, s]))
                    .collect();
                json!({"turns": turns, "dimensions": dims, "trajectories": trajectories})
            }
        };
        assert_eq!(
            dumps(&got, &CANONICAL),
            dumps(expected, &CANONICAL),
            "session {sid}"
        );
    }
}

#[test]
fn remote_paths_match_python() {
    for entry in golden()["remotes"].as_array().unwrap() {
        let url = entry["url"].as_str().unwrap();
        match remote_path(url) {
            Ok(path) => assert_eq!(json!(path), entry["path"], "{url:?}"),
            Err(error) => assert_eq!(json!(error), entry["error"], "{url:?}"),
        }
    }
}
