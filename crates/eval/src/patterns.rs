//! Pattern analysis over query stats and Score records (`patterns.py`): summaries, the A/B
//! leaderboard, day trends, the coaching digest, judge agreement, segment and subagent gaps.
//! Pure computation; text is formatted as Python formats it.

use monopole_ces::time::DateTime;
use serde_json::Value;

use crate::queries::{ConfigStats, Day, Ordered, Stats};
use crate::stats::{
    Stat, difference_ci, excludes_zero, mean_ci, pool_stats, ratings_stat, wilson_ci,
};

const FEEDBACK_PREFIX: &str = "weave_agent_signals.";
pub const MIN_CONFIDENT_SAMPLES: i64 = 5;
pub const MIN_SEGMENT_SESSIONS: i64 = 10;
pub const TREND_WINDOW_DAYS: i64 = 7;
const PANEL_CONTRACT_VERSION: &str = "1";
const CONTEXT_FIELDS: [&str; 5] = [
    "rubric_version",
    "rubric_threshold",
    "panel_contract_version",
    "requested_judge_models",
    "panel_size",
];
const MAX_EXAMPLES: usize = 3;
const MAX_EVIDENCE_IDS: usize = 5;
const MAX_ID_CHARS: usize = 160;
const MAX_SUCCESS_CHARS: usize = 300;
const MAX_BEHAVIOR_CHARS: usize = 500;

pub fn short_history_text() -> String {
    format!(
        "not enough history for a trend yet: needs ratings in each of the two \
         {TREND_WINDOW_DAYS}-day windows ending on its latest rated day"
    )
}

/// Python's `f"{value:.0%}"`.
pub fn percent(value: f64) -> String {
    format!("{:.0}%", value * 100.0)
}

/// Python's `round(value, digits)` for a float.
pub fn round_to(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap_or(value)
}

#[derive(Debug, Clone)]
pub struct ScoreSummary {
    pub scorer: String,
    pub count: i64,
    pub mean: f64,
    pub tag_counts: Ordered<i64>,
    pub binary: bool,
    pub ci: (f64, f64),
    pub conservative: bool,
}

impl ScoreSummary {
    pub fn pass_rate(&self) -> Option<f64> {
        self.binary.then_some(self.mean)
    }
    pub fn confident(&self) -> bool {
        self.count >= MIN_CONFIDENT_SAMPLES
    }
}

fn summary(scorer: &str, stat: &Stat, tags: Ordered<i64>) -> ScoreSummary {
    ScoreSummary {
        scorer: scorer.into(),
        count: stat.count,
        mean: stat.mean,
        tag_counts: tags,
        binary: stat.binary,
        ci: mean_ci(stat),
        conservative: stat.conservative,
    }
}

fn scorer_of(record: &Value) -> Option<&str> {
    record["feedback_type"]
        .as_str()?
        .strip_prefix(FEEDBACK_PREFIX)
}

fn payload(record: &Value) -> &Value {
    match &record["payload"] {
        Value::Object(_) => &record["payload"],
        _ => &Value::Null,
    }
}

fn details(record: &Value) -> &Value {
    match &payload(record)["details"] {
        v @ Value::Object(_) => v,
        _ => &Value::Null,
    }
}

fn is_judgment(record: &Value) -> bool {
    scorer_of(record).is_some_and(|s| s.starts_with("judge."))
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn has_complete_context(record: &Value) -> bool {
    if !is_judgment(record) {
        return false;
    }
    let d = details(record);
    if CONTEXT_FIELDS.iter().any(|f| d.get(f).is_none()) {
        return false;
    }
    let markers = payload(record)["granularity"] == "session" && d["evaluation_unit"] == "session";
    let threshold =
        number(&d["rubric_threshold"]).is_some_and(|t| t.is_finite() && (0.0..=1.0).contains(&t));
    let judges = d["requested_judge_models"].as_array();
    let valid_judges = judges.is_some_and(|judges| {
        (1..=3).contains(&judges.len())
            && judges
                .iter()
                .all(|j| j.as_str().is_some_and(|s| !s.trim().is_empty()))
            && {
                let mut seen: Vec<&Value> = Vec::new();
                judges.iter().all(|j| {
                    let new = !seen.contains(&j);
                    seen.push(j);
                    new
                })
            }
    });
    let version = d["rubric_version"]
        .as_str()
        .is_some_and(|v| !v.trim().is_empty());
    let size = d["panel_size"]
        .as_i64()
        .filter(|_| d["panel_size"].is_i64() || d["panel_size"].is_u64());
    markers
        && version
        && threshold
        && d["panel_contract_version"] == PANEL_CONTRACT_VERSION
        && valid_judges
        && size == judges.map(|j| j.len() as i64)
}

fn is_complete_judgment(record: &Value) -> bool {
    is_judgment(record)
        && details(record)["review_status"] == "complete"
        && has_complete_context(record)
}

fn rating(record: &Value) -> Option<f64> {
    number(&payload(record)["rating"]).filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
}

/// Whether a Score record is valid evidence for analytics (`is_evaluation_feedback_eligible`).
pub fn eligible(record: &Value) -> bool {
    let Some(scorer) = scorer_of(record) else {
        return false;
    };
    if rating(record).is_none() {
        return false;
    }
    !scorer.starts_with("judge.") || is_complete_judgment(record)
}

fn tags(record: &Value) -> Vec<String> {
    match &payload(record)["tags"] {
        Value::Array(list) => list
            .iter()
            .map(|t| t.as_str().unwrap_or_default().to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn run_time(record: &Value) -> Value {
    let d = details(record);
    for value in [
        &d["turn_started_at"],
        &d["scored_at"],
        &payload(record)["scored_at"],
    ] {
        if truthy(value) {
            return value.clone();
        }
    }
    Value::String(String::new())
}

/// Each Scorer's summary across every config; tags from the records (`stat_summaries`).
pub fn stat_summaries(stats: &ConfigStats, records: &[Value]) -> Ordered<ScoreSummary> {
    let mut by_scorer: Ordered<Vec<Stat>> = Ordered::default();
    for (_, scorers) in stats.by_config.iter() {
        for (scorer, stat) in scorers.iter() {
            by_scorer.entry_or(scorer, Vec::new).push(*stat);
        }
    }
    let mut tag_counts: Ordered<Ordered<i64>> = Ordered::default();
    for record in records {
        if let Some(name) = details(record)["ces_scorer"].as_str()
            && eligible(record)
        {
            let counts = tag_counts.entry_or(name, Ordered::default);
            for tag in tags(record) {
                *counts.entry_or(&tag, || 0) += 1;
            }
        }
    }
    Ordered(
        by_scorer
            .0
            .iter()
            .map(|(scorer, group)| {
                let found = tag_counts.get(scorer).cloned().unwrap_or_default();
                (scorer.clone(), summary(scorer, &pool_stats(group), found))
            })
            .collect(),
    )
}

pub struct ABResult {
    pub config_version: String,
    pub evaluated_target_count: i64,
    pub scores: Ordered<ScoreSummary>,
}

/// Each config's summaries, configs in name order (`stat_leaderboard`).
pub fn stat_leaderboard(stats: &ConfigStats) -> Vec<ABResult> {
    let mut configs: Vec<&(String, Stats)> = stats.by_config.0.iter().collect();
    configs.sort_by(|a, b| a.0.cmp(&b.0));
    configs
        .into_iter()
        .map(|(config, scorers)| ABResult {
            config_version: config.clone(),
            evaluated_target_count: stats.targets.get(config).copied().unwrap_or(0),
            scores: Ordered(
                scorers
                    .iter()
                    .map(|(s, stat)| (s.clone(), summary(s, stat, Ordered::default())))
                    .collect(),
            ),
        })
        .collect()
}

fn window(day: Day, latest: Day) -> Option<&'static str> {
    let back = latest - day;
    if back < TREND_WINDOW_DAYS {
        Some("recent")
    } else if back < 2 * TREND_WINDOW_DAYS {
        Some("older")
    } else {
        None
    }
}

pub fn covers_trend_windows(days: &[(Day, Stat)]) -> bool {
    let Some(latest) = days.iter().map(|(d, _)| *d).max() else {
        return false;
    };
    let windows: Vec<Option<&str>> = days.iter().map(|(d, _)| window(*d, latest)).collect();
    windows.contains(&Some("recent")) && windows.contains(&Some("older"))
}

fn merged_days(stats: &ConfigStats) -> Ordered<Vec<(Day, Stat)>> {
    let mut merged = stats.turn_days.clone().unwrap_or_default();
    for (scorer, days) in stats.days.iter().flat_map(|d| d.iter()) {
        merged.insert(scorer, days.clone());
    }
    merged
}

/// Rating Scorers whose days don't yet cover both trend windows (`short_history`).
pub fn short_history(stats: &ConfigStats) -> Vec<String> {
    let mut found: Vec<String> = merged_days(stats)
        .iter()
        .filter(|(_, days)| !covers_trend_windows(days))
        .map(|(s, _)| s.clone())
        .collect();
    found.sort();
    found
}

fn split_days(days: &[(Day, Stat)], min_samples: i64) -> Option<(Stat, Stat)> {
    let mut ordered: Vec<(Day, Stat)> = days.to_vec();
    ordered.sort_by_key(|(d, _)| *d);
    let latest = ordered.last()?.0;
    let pick = |name: &str| -> Vec<Stat> {
        ordered
            .iter()
            .filter(|(d, _)| window(*d, latest) == Some(name))
            .map(|(_, s)| *s)
            .collect()
    };
    let (recent, older) = (pick("recent"), pick("older"));
    let total_of = |s: &[Stat]| s.iter().map(|s| s.count).sum::<i64>();
    if total_of(&recent) >= min_samples && total_of(&older) >= min_samples {
        return Some((pool_stats(&older), pool_stats(&recent)));
    }
    let total: i64 = ordered.iter().map(|(_, s)| s.count).sum();
    let (mut before, mut split): (i64, Option<(usize, i64)>) = (0, None);
    for index in 1..ordered.len() {
        before += ordered[index - 1].1.count;
        if before < min_samples || total - before < min_samples {
            continue;
        }
        if split.is_none_or(|(_, b)| (2 * before - total).abs() < (2 * b - total).abs()) {
            split = Some((index, before));
        }
    }
    let (at, _) = split?;
    let stats: Vec<Stat> = ordered.iter().map(|(_, s)| *s).collect();
    Some((pool_stats(&stats[..at]), pool_stats(&stats[at..])))
}

pub struct Trend {
    pub scorer: String,
    pub regression: bool,
    pub older_mean: f64,
    pub recent_mean: f64,
    pub delta: f64,
    pub sample_count: i64,
    pub significant: bool,
}

/// Each Scorer's change from its older to its recent days (`day_trends`).
pub fn day_trends(by_day: &Ordered<Vec<(Day, Stat)>>) -> Vec<Trend> {
    let (min_samples, threshold) = (2, 0.2);
    let mut found = Vec::new();
    for (scorer, days) in by_day.iter() {
        if days.is_empty() || days.iter().map(|(_, s)| s.count).sum::<i64>() < min_samples * 2 {
            continue;
        }
        let Some((older, recent)) = split_days(days, min_samples) else {
            continue;
        };
        let delta = recent.mean - older.mean;
        if delta.abs() >= threshold {
            found.push(Trend {
                scorer: scorer.clone(),
                regression: delta < 0.0,
                older_mean: round_to(older.mean, 3),
                recent_mean: round_to(recent.mean, 3),
                delta: round_to(delta, 3),
                sample_count: older.count + recent.count,
                significant: excludes_zero(difference_ci(&recent, &older)),
            });
        }
    }
    found
}

/// The trends from the day queries, each Scorer once its days cover both windows (`trends`).
pub fn trends(stats: &ConfigStats) -> Vec<Trend> {
    let merged = merged_days(stats);
    day_trends(&Ordered(
        merged
            .0
            .into_iter()
            .filter(|(_, days)| covers_trend_windows(days))
            .collect(),
    ))
}

/// Python's `str.isspace` for one character.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python's `" ".join(value.split())[:limit]`, or None when empty or not text.
fn bounded_text(value: &Value, limit: usize) -> Option<String> {
    let text = value.as_str()?;
    let joined = text
        .split(py_isspace)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if joined.is_empty() {
        return None;
    }
    Some(joined.chars().take(limit).collect())
}

fn bounded_id(value: &Value) -> Option<String> {
    let text = value.as_str()?;
    bounded_text(&Value::String(text.replace('`', "'")), MAX_ID_CHARS)
}

#[derive(PartialEq, PartialOrd)]
enum ExecutionKey {
    Parsed(i64),
    Unparsed(String, String),
}

fn execution_key(record: &Value) -> ExecutionKey {
    let raw = run_time(record);
    if let Some(parsed) = raw.as_str().and_then(DateTime::parse) {
        return ExecutionKey::Parsed(parsed.micros);
    }
    let type_name = match &raw {
        Value::String(_) => "str",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
        Value::Null => "NoneType",
    };
    let fallback = monopole_ces::canonical_json::to_string(&raw);
    ExecutionKey::Unparsed(
        type_name.into(),
        fallback.chars().take(MAX_ID_CHARS).collect(),
    )
}

struct Example {
    rating: f64,
    key: ExecutionKey,
    session_id: String,
    evidence: Vec<String>,
    successes: Vec<String>,
    problems: Vec<String>,
    desired: Vec<String>,
}

fn behavior_values(feedback: &[&Value], field: &str, limit: usize) -> Vec<String> {
    let mut values = Vec::new();
    for item in feedback {
        if let Some(value) = bounded_text(&item[field], limit)
            && !values.contains(&value)
        {
            values.push(value);
        }
    }
    values
}

fn behavioral_examples(records: &[&Value]) -> Ordered<Vec<Example>> {
    let mut by_rubric: Ordered<Vec<Example>> = Ordered::default();
    for record in records {
        if !eligible(record) || !is_judgment(record) {
            continue;
        }
        let (Some(scorer), Some(rating)) = (scorer_of(record), rating(record)) else {
            continue;
        };
        let d = details(record);
        let Some(threshold) = number(&d["rubric_threshold"]).filter(|t| t.is_finite()) else {
            continue;
        };
        if rating >= threshold {
            continue;
        }
        let feedback: Vec<&Value> = match (
            d["requested_judge_models"].as_array(),
            d["behavioral_feedback"].as_array(),
        ) {
            (Some(judges), Some(raw)) => raw
                .iter()
                .take(judges.len().min(3))
                .filter(|item| {
                    item.as_object().is_some_and(|map| {
                        map.len() == 3
                            && ["success", "problem", "desired_behavior"]
                                .iter()
                                .all(|k| map.contains_key(*k))
                            && map.values().all(|v| v.is_null() || v.is_string())
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        let problems = behavior_values(&feedback, "problem", MAX_BEHAVIOR_CHARS);
        let desired = behavior_values(&feedback, "desired_behavior", MAX_BEHAVIOR_CHARS);
        if problems.is_empty() && desired.is_empty() {
            continue;
        }
        let successes = behavior_values(&feedback, "success", MAX_SUCCESS_CHARS)
            .into_iter()
            .filter(|v| !problems.contains(v) && !desired.contains(v))
            .collect();
        let mut evidence: Vec<String> = Vec::new();
        if let Some(raw) = d["evidence_trace_ids"].as_array() {
            for raw_id in raw {
                if let Some(value) = bounded_id(raw_id)
                    && !evidence.contains(&value)
                {
                    evidence.push(value);
                }
                if evidence.len() == MAX_EVIDENCE_IDS {
                    break;
                }
            }
        }
        let session_id = record["target_id"]
            .as_str()
            .and_then(|t| bounded_text(&Value::String(t.replace('`', "'")), MAX_ID_CHARS))
            .unwrap_or_else(|| "unknown".into());
        by_rubric.entry_or(scorer, Vec::new).push(Example {
            rating,
            key: execution_key(record),
            session_id,
            evidence,
            successes,
            problems,
            desired,
        });
    }
    for (_, examples) in by_rubric.0.iter_mut() {
        examples.sort_by(|a, b| {
            a.rating
                .partial_cmp(&b.rating)
                .unwrap()
                .then_with(|| a.key.partial_cmp(&b.key).unwrap())
                .then_with(|| a.session_id.cmp(&b.session_id))
        });
        examples.truncate(MAX_EXAMPLES);
    }
    by_rubric
}

/// `_evaluation_context_identity`: a complete session judgment's readable configuration.
fn context_identity(record: &Value) -> Option<String> {
    if !is_complete_judgment(record) {
        return None;
    }
    let d = details(record);
    let text = |value: &Value, threshold: bool| -> String {
        match value {
            Value::Null => "none".into(),
            Value::Number(n) if threshold || n.is_f64() => {
                let f = n.as_f64().unwrap_or(0.0);
                py_g(f)
            }
            Value::String(s) => s.clone(),
            other => py_str(other),
        }
    };
    let judges = match &d["requested_judge_models"] {
        Value::Array(list) => list
            .iter()
            .map(|m| text(m, false))
            .collect::<Vec<_>>()
            .join(" → "),
        other => text(other, false),
    };
    Some(format!(
        "rubric {}, threshold {}; panel {}; judges {judges}",
        text(&d["rubric_version"], false),
        text(&d["rubric_threshold"], true),
        text(&d["panel_contract_version"], false),
    ))
}

/// Python's `f"{value:g}"`.
fn py_g(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-4..6).contains(&exponent) {
        let decimals = (5 - exponent).max(0) as usize;
        let text = format!("{value:.decimals$}");
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        };
        return text;
    }
    let text = format!("{value:.5e}");
    let (mantissa, exp) = text.split_once('e').unwrap();
    let mantissa = if mantissa.contains('.') {
        mantissa.trim_end_matches('0').trim_end_matches('.')
    } else {
        mantissa
    };
    let exp: i32 = exp.parse().unwrap();
    format!(
        "{mantissa}e{}{:02}",
        if exp < 0 { '-' } else { '+' },
        exp.abs()
    )
}

/// `_analytics_scorer`: the Scorer, with a judgment's configuration identity.
fn analytics_scorer(record: &Value) -> Option<String> {
    if !eligible(record) {
        return None;
    }
    let scorer = scorer_of(record)?;
    Some(match context_identity(record) {
        Some(context) => format!("{scorer} [{context}]"),
        None => scorer.to_string(),
    })
}

/// `aggregate_scores`: each analytics Scorer's summary from raw ratings, with tag counts.
fn aggregate_scores(records: &[&Value]) -> Ordered<ScoreSummary> {
    let mut by_scorer: Ordered<(Vec<f64>, Ordered<i64>)> = Ordered::default();
    for record in records.iter().filter(|r| eligible(r)) {
        let (Some(scorer), Some(value)) = (analytics_scorer(record), rating(record)) else {
            continue;
        };
        let (ratings, counts) = by_scorer.entry_or(&scorer, || (Vec::new(), Ordered::default()));
        ratings.push(value);
        for tag in tags(record) {
            *counts.entry_or(&tag, || 0) += 1;
        }
    }
    Ordered(
        by_scorer
            .0
            .into_iter()
            .filter(|(_, (ratings, _))| !ratings.is_empty())
            .map(|(scorer, (ratings, counts))| {
                let found = summary(&scorer, &ratings_stat(&ratings, None), counts);
                (scorer, found)
            })
            .collect(),
    )
}

/// `ab_leaderboard`: summaries per `config_version`, configs in name order.
fn ab_leaderboard(records: &[&Value]) -> Vec<ABResult> {
    let mut by_config: Ordered<Vec<&Value>> = Ordered::default();
    for record in records.iter().filter(|r| eligible(r)) {
        let config = match &details(record)["config_version"] {
            Value::String(s) if !s.is_empty() => s.clone(),
            v if truthy(v) => py_str(v),
            _ => "unknown".into(),
        };
        by_config.entry_or(&config, Vec::new).push(record);
    }
    by_config.0.sort_by(|a, b| a.0.cmp(&b.0));
    by_config
        .0
        .into_iter()
        .map(|(config, found)| {
            let targets: std::collections::BTreeSet<String> = found
                .iter()
                .filter_map(|r| match &r["target_id"] {
                    Value::Null => None,
                    Value::String(s) if s.is_empty() => None,
                    other => Some(other.to_string()),
                })
                .collect();
            ABResult {
                config_version: config,
                evaluated_target_count: targets.len() as i64,
                scores: aggregate_scores(&found),
            }
        })
        .collect()
}

/// `day_stats`: each analytics Scorer's Stat per UTC day the agent ran.
fn day_stats(records: &[&Value]) -> Ordered<Vec<(Day, Stat)>> {
    let binary: Vec<String> = monopole_ces::catalog::deterministic()
        .into_iter()
        .filter(|spec| spec.binary)
        .map(|spec| spec.name)
        .collect();
    let mut ratings: Ordered<Vec<(Day, Vec<f64>)>> = Ordered::default();
    for record in records.iter().filter(|r| eligible(r)) {
        let (Some(scorer), Some(value)) = (analytics_scorer(record), rating(record)) else {
            continue;
        };
        let Some(time) = run_time(record).as_str().and_then(DateTime::parse) else {
            continue;
        };
        let day = time.micros.div_euclid(86_400_000_000);
        let days = ratings.entry_or(&scorer, Vec::new);
        match days.iter_mut().find(|(d, _)| *d == day) {
            Some((_, found)) => found.push(value),
            None => days.push((day, vec![value])),
        }
    }
    Ordered(
        ratings
            .0
            .into_iter()
            .map(|(scorer, days)| {
                let is_binary = binary.contains(&scorer);
                let stats = days
                    .into_iter()
                    .map(|(day, found)| (day, ratings_stat(&found, Some(is_binary))))
                    .collect();
                (scorer, stats)
            })
            .collect(),
    )
}

/// The coaching digest from query stats and the newest Score records (`coaching_digest` with
/// stats).
pub fn coaching_digest(records: &[Value], stats: &ConfigStats) -> String {
    let representative: Vec<&Value> = records.iter().filter(|r| eligible(r)).collect();
    let owned: Vec<Value> = representative.iter().map(|r| (*r).clone()).collect();
    let summaries = stat_summaries(stats, &owned).0;
    render_digest(
        &representative,
        summaries,
        trends(stats),
        short_history(stats),
        stat_leaderboard(stats),
    )
}

/// The coaching digest from raw Score records alone (`coaching_digest` without stats), as
/// reflection needs: every section must describe exactly the records it pinned.
pub fn record_coaching_digest(records: &[Value]) -> String {
    let representative: Vec<&Value> = records.iter().filter(|r| eligible(r)).collect();
    let summaries = aggregate_scores(&representative).0;
    let regressions = day_trends(&day_stats(&representative));
    let ab = ab_leaderboard(&representative);
    render_digest(&representative, summaries, regressions, Vec::new(), ab)
}

fn render_digest(
    representative: &[&Value],
    mut summaries: Vec<(String, ScoreSummary)>,
    regressions: Vec<Trend>,
    short: Vec<String>,
    ab: Vec<ABResult>,
) -> String {
    if summaries.is_empty() {
        return "No scores found.".into();
    }
    summaries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut lines: Vec<String> = ["# Coaching Digest", "", "## Summary", ""]
        .map(String::from)
        .to_vec();
    for (scorer, s) in &summaries {
        let (lo, hi) = s.ci;
        let low_n = if s.confident() { "" } else { "  ⚠ low n" };
        match s.pass_rate() {
            Some(rate) => lines.push(format!(
                "- **{scorer}**: {} pass rate (n={}, 95% CI {}–{}){low_n}",
                percent(rate),
                s.count,
                percent(lo),
                percent(hi)
            )),
            None => {
                let bound = if s.conservative { ", conservative" } else { "" };
                lines.push(format!(
                    "- **{scorer}**: mean={:.2} (n={}, 95% CI {lo:.2}–{hi:.2}{bound}){low_n}",
                    s.mean, s.count
                ));
            }
        }
        let mut top: Vec<&(String, i64)> = s.tag_counts.0.iter().collect();
        top.sort_by_key(|(_, c)| -c);
        if !top.is_empty() {
            let text: Vec<String> = top
                .iter()
                .take(5)
                .map(|(t, c)| format!("{t}={c}"))
                .collect();
            lines.push(format!("  Tags: {}", text.join(", ")));
        }
    }
    let mut examples = behavioral_examples(representative).0;
    if !examples.is_empty() {
        examples.sort_by(|a, b| a.0.cmp(&b.0));
        lines.extend(["".into(), "## Behavioral feedback".into(), "".into()]);
        for (scorer, found) in &examples {
            lines.push(format!("### {scorer}"));
            for example in found {
                let evidence = if example.evidence.is_empty() {
                    "none".into()
                } else {
                    example
                        .evidence
                        .iter()
                        .map(|v| format!("`{v}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                lines.push(format!(
                    "- Session `{}` · score {:.2} · evidence {evidence}",
                    example.session_id, example.rating
                ));
                for (label, values) in [
                    ("Success", &example.successes),
                    ("Problem", &example.problems),
                    ("Desired behavior", &example.desired),
                ] {
                    for value in values {
                        lines.push(format!("  - {label}: {value}"));
                    }
                }
            }
        }
    }
    if !regressions.is_empty() || !short.is_empty() {
        lines.extend(["".into(), "## Trends".into(), "".into()]);
        for r in &regressions {
            let arrow = if r.regression { "↓" } else { "↑" };
            let mark = if r.significant {
                ""
            } else {
                "  (tentative — interval includes 0)"
            };
            lines.push(format!(
                "- {arrow} **{}**: {:.2} → {:.2} ({:+.2}, n={}){mark}",
                r.scorer, r.older_mean, r.recent_mean, r.delta, r.sample_count
            ));
        }
        for scorer in short {
            lines.push(format!("- **{scorer}**: {}", short_history_text()));
        }
    }
    if ab.len() > 1 {
        lines.extend(["".into(), "## A/B Comparison".into(), "".into()]);
        for result in &ab {
            lines.push(format!(
                "### Config: `{}` ({} evaluated targets)",
                result.config_version, result.evaluated_target_count
            ));
            let mut scores: Vec<&(String, ScoreSummary)> = result.scores.0.iter().collect();
            scores.sort_by(|a, b| a.0.cmp(&b.0));
            for (scorer, s) in scores {
                lines.push(format!("  - {scorer}: mean={:.2} (n={})", s.mean, s.count));
            }
        }
    }
    lines.join("\n")
}

pub struct Agreement {
    pub judge: String,
    pub reference: String,
    pub count: i64,
    pub agree: i64,
    pub passing: Option<Stat>,
    pub failing: Option<Stat>,
}

impl Agreement {
    pub fn ci(&self) -> (f64, f64) {
        wilson_ci(self.agree as f64, self.count)
    }
    pub fn gap_ci(&self) -> Option<(f64, f64)> {
        difference_ci(self.passing.as_ref()?, self.failing.as_ref()?)
    }
}

fn as_rating(value: &Value) -> f64 {
    match value {
        Value::Bool(b) => f64::from(u8::from(*b)),
        other => other.as_f64().unwrap_or(f64::NAN),
    }
}

/// How a judge panel's ratings line up with a reference's (`agreement`); every rubric and
/// binary reference passes at 0.5.
pub fn agreement(judge: &str, reference: &str, joint: &[(Value, Value, i64)]) -> Agreement {
    let threshold = 0.5;
    let mut agree = 0;
    let (mut passing, mut failing): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for (reference_rating, judge_rating, sessions) in joint {
        let reference_passes = as_rating(reference_rating) >= threshold;
        let judge_rating = as_rating(judge_rating);
        if (judge_rating >= threshold) == reference_passes {
            agree += sessions;
        }
        let side = if reference_passes {
            &mut passing
        } else {
            &mut failing
        };
        side.extend(std::iter::repeat_n(judge_rating, *sessions as usize));
    }
    let stat = |ratings: &[f64]| (!ratings.is_empty()).then(|| ratings_stat(ratings, Some(false)));
    Agreement {
        judge: judge.into(),
        reference: reference.into(),
        count: joint.iter().map(|(_, _, n)| n).sum(),
        agree,
        passing: stat(&passing),
        failing: stat(&failing),
    }
}

pub struct Gap {
    pub config: String,
    pub segment: Value,
    pub scorer: String,
    pub binary: bool,
    pub mean: f64,
    pub rest_mean: f64,
    pub delta: f64,
    pub difference_ci: Option<(f64, f64)>,
    pub sample_count: i64,
    pub rest_sample_count: i64,
    pub significant: bool,
}

/// Python's `str(value)` for a segment value.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) if n.is_f64() => {
            monopole_ces::canonical_json::python_float_repr(n.as_f64().unwrap())
        }
        other => other.to_string(),
    }
}

fn round_ci(ci: Option<(f64, f64)>) -> Option<(f64, f64)> {
    ci.map(|(lo, hi)| (round_to(lo, 3), round_to(hi, 3)))
}

/// Each segment's mean per Scorer against the rest of its config (`segment_gaps`).
pub fn segment_gaps(segments: &[((String, Value), Stats)]) -> Vec<Gap> {
    type ByScorer = Vec<((String, String), Vec<(Value, Stat)>)>;
    let mut by_scorer: ByScorer = Vec::new();
    for ((config, value), scorers) in segments {
        for (scorer, stat) in scorers.iter() {
            let key = (config.clone(), scorer.clone());
            let slot = match by_scorer.iter().position(|(k, _)| *k == key) {
                Some(at) => &mut by_scorer[at].1,
                None => {
                    by_scorer.push((key, Vec::new()));
                    &mut by_scorer.last_mut().unwrap().1
                }
            };
            match slot.iter_mut().find(|(v, _)| v == value) {
                Some(found) => found.1 = *stat,
                None => slot.push((value.clone(), *stat)),
            }
        }
    }
    by_scorer.sort_by(|a, b| a.0.cmp(&b.0));
    let mut gaps = Vec::new();
    for ((config, scorer), stats) in by_scorer {
        let mut ordered = stats.clone();
        ordered.sort_by_key(|(v, _)| py_str(v));
        for (value, stat) in &ordered {
            let others: Vec<Stat> = stats
                .iter()
                .filter(|(k, _)| k != value)
                .map(|(_, s)| *s)
                .collect();
            if stat.count < MIN_SEGMENT_SESSIONS || others.is_empty() {
                continue;
            }
            let rest = pool_stats(&others);
            if rest.count < MIN_SEGMENT_SESSIONS {
                continue;
            }
            let ci = difference_ci(stat, &rest);
            gaps.push(Gap {
                config: config.clone(),
                segment: value.clone(),
                scorer: scorer.clone(),
                binary: stat.binary,
                mean: round_to(stat.mean, 3),
                rest_mean: round_to(rest.mean, 3),
                delta: round_to(stat.mean - rest.mean, 3),
                difference_ci: round_ci(ci),
                sample_count: stat.count,
                rest_sample_count: rest.count,
                significant: excludes_zero(ci),
            });
        }
    }
    gaps
}

pub struct SubagentGap {
    pub scorer: String,
    pub binary: bool,
    pub session_mean: f64,
    pub subagent_mean: f64,
    pub delta: f64,
    pub difference_ci: Option<(f64, f64)>,
    pub session_count: i64,
    pub subagent_count: i64,
    pub significant: bool,
}

/// Each outcome's rate in sessions against subagents (`subagent_gaps`).
pub fn subagent_gaps(by_depth: &[(i64, &Stats)]) -> Vec<SubagentGap> {
    let empty = Stats::default();
    let sessions = by_depth
        .iter()
        .find(|(d, _)| *d == 0)
        .map_or(&empty, |(_, s)| *s);
    let mut names: Vec<&String> = sessions.0.iter().map(|(n, _)| n).collect();
    names.sort();
    let mut gaps = Vec::new();
    for scorer in names {
        let deeper: Vec<Stat> = by_depth
            .iter()
            .filter(|(d, _)| *d != 0)
            .filter_map(|(_, stats)| stats.get(scorer).copied())
            .collect();
        if deeper.is_empty() {
            continue;
        }
        let (session, subagent) = (*sessions.get(scorer).unwrap(), pool_stats(&deeper));
        let ci = difference_ci(&subagent, &session);
        gaps.push(SubagentGap {
            scorer: scorer.clone(),
            binary: session.binary && subagent.binary,
            session_mean: round_to(session.mean, 3),
            subagent_mean: round_to(subagent.mean, 3),
            delta: round_to(subagent.mean - session.mean, 3),
            difference_ci: round_ci(ci),
            session_count: session.count,
            subagent_count: subagent.count,
            significant: excludes_zero(ci),
        });
    }
    gaps
}

/// Each config's latest agent run time among these Score records, configs in first-seen order
/// (`config_latest`). CES queries have no time, so this orders configs for config regressions.
pub fn config_latest(records: &[Value]) -> Vec<(String, DateTime)> {
    let mut latest: Vec<(String, DateTime)> = Vec::new();
    for record in records.iter().filter(|r| eligible(r)) {
        let config = &details(record)["config_version"];
        let config = if truthy(config) {
            py_str(config)
        } else {
            "unknown".to_string()
        };
        let Some(time) = run_time(record).as_str().and_then(DateTime::parse) else {
            continue;
        };
        match latest.iter_mut().find(|(c, _)| *c == config) {
            Some(entry) if time > entry.1 => entry.1 = time,
            Some(_) => {}
            None => latest.push((config, time)),
        }
    }
    latest
}

pub struct ConfigRegression {
    pub scorer: String,
    pub config: String,
    pub prev_config: String,
    pub new_mean: f64,
    pub prev_mean: f64,
    pub delta: f64,
    pub difference_ci: Option<(f64, f64)>,
    pub sample_count: i64,
    pub prev_sample_count: i64,
    pub significant: bool,
}

/// Each Scorer's newest two configs compared, configs ordered by their latest run time; drops
/// of at least 0.2 only (`config_regressions`).
pub fn config_regressions(
    stats: &ConfigStats,
    latest: &[(String, DateTime)],
) -> Vec<ConfigRegression> {
    let time_of = |config: &str| latest.iter().find(|(c, _)| c == config).map(|(_, t)| *t);
    let mut ordered: Vec<(&String, DateTime)> = stats
        .by_config
        .iter()
        .filter(|(config, _)| *config != "unknown")
        .filter_map(|(config, _)| time_of(config).map(|t| (config, t)))
        .collect();
    ordered.sort_by_key(|(_, t)| *t);
    let mut scorers: Vec<&String> = ordered
        .iter()
        .flat_map(|(config, _)| stats.by_config.get(config).unwrap().iter().map(|(s, _)| s))
        .collect();
    scorers.sort();
    scorers.dedup();
    let mut found = Vec::new();
    for scorer in scorers {
        let having: Vec<&(&String, DateTime)> = ordered
            .iter()
            .filter(|(config, _)| stats.by_config.get(config).unwrap().contains(scorer))
            .collect();
        if having.len() < 2 {
            continue;
        }
        let (new_cfg, prev_cfg) = (having[having.len() - 1], having[having.len() - 2]);
        if new_cfg.1 == prev_cfg.1 {
            continue;
        }
        let new = stats.by_config.get(new_cfg.0).unwrap().get(scorer).unwrap();
        let prev = stats
            .by_config
            .get(prev_cfg.0)
            .unwrap()
            .get(scorer)
            .unwrap();
        let delta = new.mean - prev.mean;
        if delta > -0.2 {
            continue;
        }
        let ci = difference_ci(new, prev);
        found.push(ConfigRegression {
            scorer: scorer.clone(),
            config: new_cfg.0.clone(),
            prev_config: prev_cfg.0.clone(),
            new_mean: round_to(new.mean, 3),
            prev_mean: round_to(prev.mean, 3),
            delta: round_to(delta, 3),
            difference_ci: ci.map(|(lo, hi)| (round_to(lo, 3), round_to(hi, 3))),
            sample_count: new.count,
            prev_sample_count: prev.count,
            significant: ci.is_some_and(|(_, hi)| hi < 0.0),
        });
    }
    found
}

#[cfg(test)]
mod digest_golden {
    /// The Python-generated corpus (scripts/golden_digest.py): reflection's digest from raw
    /// records, byte for byte.
    #[test]
    fn record_digest_matches_python() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/digest-golden.json")).unwrap();
        for (index, case) in cases.as_array().unwrap().iter().enumerate() {
            let records = case["records"].as_array().unwrap();
            assert_eq!(
                super::record_coaching_digest(records),
                case["digest"].as_str().unwrap(),
                "case {index}"
            );
        }
    }
}
