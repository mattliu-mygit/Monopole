//! The Python-generated corpus (scripts/golden_ces.py): every canonical text, digest, and key
//! must match byte for byte, or idempotency keys and revisions would drift from Python's.

use monopole_ces::{canonical_json, keys};
use serde_json::Value;

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/golden.json")).expect("golden.json is JSON")
}

#[test]
fn canonical_text_and_digest_match_python_for_every_value() {
    let golden = golden();
    let cases = golden["canonical"].as_array().unwrap();
    assert!(cases.len() > 300);
    for case in cases {
        let value: Value = serde_json::from_str(case["input"].as_str().unwrap()).unwrap();
        assert_eq!(
            canonical_json::to_string(&value),
            case["canonical"].as_str().unwrap(),
            "input {}",
            case["input"]
        );
        assert_eq!(
            canonical_json::content_digest(&value),
            case["digest"].as_str().unwrap()
        );
    }
}

#[test]
fn score_and_query_keys_match_python() {
    let golden = golden();
    let score = &golden["keys"]["score"];
    assert_eq!(
        keys::score_key(
            score["pass_id"].as_str().unwrap(),
            score["target_kind"].as_str().unwrap(),
            score["target_id"].as_str().unwrap(),
            &score["scores"],
        ),
        score["key"].as_str().unwrap()
    );
    let query = &golden["keys"]["query"];
    assert_eq!(
        keys::query_key(query["evaluation_id"].as_str().unwrap(), &query["body"]),
        query["key"].as_str().unwrap()
    );
}
