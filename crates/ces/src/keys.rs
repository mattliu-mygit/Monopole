//! The Idempotency-Keys CES creates carry, as `ces_client.py` and `ces_queries.py` build them.
//! Each holds a content digest where content can change, so a retry replays its create and a
//! changed body writes anew; never reuse a key for different content.

use serde_json::{Value, json};

use crate::canonical_json::content_digest;

/// One target's Score write: the pass, the target, and a digest of every Score in the request.
pub fn score_key(pass_id: &str, target_kind: &str, target_id: &str, scores: &Value) -> String {
    let digest = content_digest(&json!({ "scores": scores }));
    format!("score-v2:{pass_id}:{target_kind}:{target_id}:{digest}")
}

/// An EvaluationQuery on an Evaluation, keyed by its whole request body.
pub fn query_key(evaluation_id: &str, body: &Value) -> String {
    format!("monopole-query-v1:{evaluation_id}:{}", content_digest(body))
}

/// The Evaluation Monopole keeps on a Dataset for one label.
pub fn evaluation_key(dataset_id: &str, label: &str) -> String {
    format!("monopole-evaluation-v1:{dataset_id}:{label}")
}

/// A Scorer, by name, value type, and target kind.
pub fn scorer_key(name: &str, value_type: &str, target_kind: &str) -> String {
    format!("monopole-scorer-v1:{name}:{value_type}:{target_kind}")
}
