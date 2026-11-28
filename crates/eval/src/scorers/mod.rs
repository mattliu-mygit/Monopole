//! Monopole's deterministic scorers (`scorers/`), each giving the Scores Python's gives, byte
//! for byte once encoded. A scorer fails where Python's raises, with Python's message.

pub mod difflib;
pub mod efficiency;
pub mod implicit;
pub mod outcome;
pub mod py;
pub mod session;

use monopole_ces::score::Score;
use monopole_ces::sessions::{SessionView, TurnSpan};

pub fn score_turn(turn: &TurnSpan) -> Result<Vec<Score>, String> {
    let mut scores = outcome::score_turn_outcomes(turn)?;
    scores.push(efficiency::score_turn_efficiency(turn)?);
    Ok(scores)
}

pub fn score_session(session: &SessionView) -> Result<Vec<Score>, String> {
    let mut scores = implicit::score_session_implicit(session);
    scores.push(efficiency::score_session_efficiency(session)?);
    Ok(scores)
}

/// Scores that need every turn of a session or subagent Trajectory, with its session's
/// dimensions (`session_dimensions`); `score` and `backfill` write them.
pub fn score_trajectory(
    trajectory: &SessionView,
    dimensions: &[(String, String, &'static str)],
) -> Result<Vec<Score>, String> {
    if trajectory.turns.is_empty() {
        return Ok(Vec::new());
    }
    let mut scores = session::score_session_outcomes(trajectory)?;
    scores.extend(session::score_session_measures(trajectory));
    scores.extend(session::score_dimensions(dimensions));
    Ok(scores)
}
