//! Implicit session scorers (`scorers/implicit.py`): how often the user corrected the agent,
//! and whether the session ended in an error.

use monopole_ces::score::{Score, ScoreValue};
use monopole_ces::sessions::SessionView;
use serde_json::{Map, json};

use crate::patterns::round_to;

pub fn score_session_implicit(session: &SessionView) -> Vec<Score> {
    let turns = &session.turns;
    let abandoned = match turns.last() {
        None => true,
        Some(_) if turns.len() <= 2 => false,
        Some(last) => last.status_code == "ERROR",
    };
    let density = if turns.len() <= 1 {
        0.0
    } else {
        let corrected = turns
            .iter()
            .filter(|t| t.steering_count > 0 || t.denial_count > 0)
            .count();
        corrected as f64 / turns.len() as f64
    };
    let steerings: i64 = turns.iter().map(|t| t.steering_count).sum();
    let denials: i64 = turns.iter().map(|t| t.denial_count).sum();
    let corrections = steerings + denials;
    let density_reason = if corrections != 0 {
        format!("{corrections} corrections across {} turns", turns.len())
    } else {
        format!("no corrections in {} turns", turns.len())
    };
    let abandon_reason = if abandoned {
        "session ended with error status".to_string()
    } else {
        format!("session completed normally ({} turns)", turns.len())
    };
    let mut density_meta = Map::new();
    density_meta.insert("turn_count".into(), json!(turns.len()));
    density_meta.insert("total_steerings".into(), json!(steerings));
    density_meta.insert("total_denials".into(), json!(denials));
    density_meta.insert("correction_density".into(), json!(density));
    let mut abandon_meta = Map::new();
    abandon_meta.insert("is_abandoned".into(), json!(abandoned));
    vec![
        Score {
            scorer: "implicit.correction_free_rate".into(),
            value: ScoreValue::Number(round_to(1.0 - density, 4)),
            tags: vec![],
            metadata: density_meta,
            granularity: "session",
            confidence: Some(0.9),
            reason: density_reason,
            version: "v1",
        },
        Score {
            scorer: "implicit.completion".into(),
            value: ScoreValue::Bool(!abandoned),
            tags: vec![if abandoned { "abandoned" } else { "completed" }.into()],
            metadata: abandon_meta,
            granularity: "session",
            confidence: Some(0.8),
            reason: abandon_reason,
            version: "v1",
        },
    ]
}
