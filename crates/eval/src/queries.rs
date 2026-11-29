//! Score stats by config version that CES computes with EvaluationQueries (`ces_queries.py`):
//! a turn query grouped by config, a session query grouped by config and depth, day queries for
//! trends, and the insights' Trajectory queries. While CES lacks a spread aggregation, each
//! continuous Scorer gets a value-histogram query for an exact stddev. A query's create key holds
//! its Evaluation and a digest of its body, so reruns replay to the same query.

use std::collections::HashMap;

use monopole_ces::catalog::{
    Catalog, DETAILS_SUFFIX, Kind, ScorerRef, is_panel, rubric_of, select_scorers,
};
use monopole_ces::client::CesError;
use monopole_ces::keys::query_key;
use monopole_ces::reads::{Reads, in_slots};
use serde_json::{Value, json};

use crate::stats::{Stat, conservative_stat, histogram_stat, pool_stats};

const STDDEV: &str = "stddev";
const MAX_METRICS: usize = 100;
const HISTOGRAM_MAX_ROWS: usize = 5000;
pub const SESSION_TESTS: &str = "outcome.session_tests_passed";
pub const SESSION_OUTCOMES: [&str; 2] = [SESSION_TESTS, "outcome.session_no_failed_builds"];
pub const COMPLETION: &str = "implicit.completion";

fn config_column() -> Value {
    json!({"kind": "dataset_field", "source": "input", "name": "config_version"})
}
fn depth_column() -> Value {
    json!({"kind": "depth"})
}
fn score_column(name: &str) -> Value {
    json!({"kind": "score", "name": name})
}

/// A map that keeps insertion order, as Python's dict does; printed orders depend on it.
#[derive(Debug, Clone, PartialEq)]
pub struct Ordered<V>(pub Vec<(String, V)>);

impl<V> Default for Ordered<V> {
    fn default() -> Self {
        Ordered(Vec::new())
    }
}

impl<V> Ordered<V> {
    pub fn get(&self, key: &str) -> Option<&V> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.0.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
    /// Sets the value, keeping an existing key's place.
    pub fn insert(&mut self, key: &str, value: V) {
        match self.get_mut(key) {
            Some(slot) => *slot = value,
            None => self.0.push((key.to_string(), value)),
        }
    }
    pub fn entry_or(&mut self, key: &str, make: impl FnOnce() -> V) -> &mut V {
        if !self.contains(key) {
            self.0.push((key.to_string(), make()));
        }
        self.get_mut(key).unwrap()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.0.iter().map(|(k, v)| (k, v))
    }
}

pub type Stats = Ordered<Stat>;

#[derive(Debug, Clone, PartialEq)]
pub struct QueryScorer {
    pub name: String,
    pub scorer_id: String,
    pub version_id: String,
    pub binary: bool,
}

/// One result group: its group-by values, how many targets it holds, and each Scorer's Stat.
#[derive(Debug, Clone)]
pub struct Group {
    pub values: Vec<Value>,
    pub targets: i64,
    pub stats: Stats,
}

/// What one process learns: query IDs by create key, and whether CES has the spread
/// aggregation (None until a create naming it answers).
#[derive(Default)]
pub struct QueryState {
    ids: HashMap<String, String>,
    pub stddev: Option<bool>,
}

/// Each config's Stats per Scorer, and how many turns and sessions it scored (`ConfigStats`).
#[derive(Debug, Clone, Default)]
pub struct ConfigStats {
    pub by_config: Ordered<Stats>,
    pub targets: HashMap<String, i64>,
    /// {Scorer: {day: Stat}} for session and turn Scorers, for trends.
    pub days: Option<Ordered<Vec<(Day, Stat)>>>,
    pub turn_days: Option<Ordered<Vec<(Day, Stat)>>>,
}

/// A day as days since 1970-01-01 (`date`).
pub type Day = i64;
/// {Scorer: [(day, Stat)]}, Scorers in first-seen order.
pub type DayStats = Ordered<Vec<(Day, Stat)>>;
/// Session Stats by (config, dimension value).
pub type Segments = Vec<((String, Value), Stats)>;

/// A `dim.day` value, YYYY-MM-DD, as a day; None for anything else (`_date`).
pub fn parse_day(value: &Value) -> Option<Day> {
    let text = value.as_str()?;
    let (year, month, day) = match text.len() {
        10 if text.as_bytes()[4] == b'-' && text.as_bytes()[7] == b'-' => {
            (&text[..4], &text[5..7], &text[8..])
        }
        8 => (&text[..4], &text[4..6], &text[6..]),
        _ => return None,
    };
    let all_digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    if ![year, month, day].iter().all(|s| all_digits(s)) {
        return None;
    }
    let (y, m, d): (i64, i64, i64) = (year.parse().ok()?, month.parse().ok()?, day.parse().ok()?);
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days_in = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if y < 1 || !(1..=12).contains(&m) || d < 1 || d > days_in[(m - 1) as usize] {
        return None;
    }
    let (y, m) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * m + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

fn metrics(scorers: &[QueryScorer], stddev: bool) -> Vec<Value> {
    let mut found = Vec::new();
    for scorer in scorers {
        let mut aggregations = vec!["mean", "count"];
        if stddev && !scorer.binary {
            aggregations.push(STDDEV);
        }
        for aggregation in aggregations {
            found.push(json!({
                "name": format!("{}:{aggregation}", scorer.name),
                "scorer_version_id": scorer.version_id,
                "aggregation": aggregation,
            }));
        }
    }
    found
}

fn rejects_stddev(error: &CesError) -> bool {
    matches!(error.status(), Some(400 | 422)) && error.body().contains("aggregation")
}

fn too_large(error: &CesError) -> bool {
    error.status() == Some(400) && error.body().contains("result rows")
}

pub struct Queries<'a> {
    pub reads: Reads<'a>,
    pub state: std::sync::Mutex<QueryState>,
}

fn group_key(values: &[Value]) -> String {
    Value::Array(values.to_vec()).to_string()
}

/// A group's config version, "unknown" when the adapter didn't record one.
pub fn config_key(config: &Value) -> String {
    match config {
        Value::String(text) if !text.is_empty() => text.clone(),
        Value::Null | Value::String(_) => "unknown".into(),
        Value::Bool(false) => "unknown".into(),
        other => other.to_string(),
    }
}

pub fn query_scorer(reference: &ScorerRef) -> QueryScorer {
    QueryScorer {
        name: reference.spec.name.clone(),
        scorer_id: reference.scorer_id.clone(),
        version_id: reference.version_id.clone(),
        binary: reference.spec.binary,
    }
}

impl Queries<'_> {
    fn catalog(&self) -> &Catalog {
        self.reads.catalog
    }

    fn create(
        &self,
        evaluation_id: &str,
        name: &str,
        definition: Value,
    ) -> Result<String, CesError> {
        let body = json!({"name": name, "definition": definition});
        let key = query_key(evaluation_id, &body);
        if let Some(id) = self.state.lock().unwrap().ids.get(&key) {
            return Ok(id.clone());
        }
        let id = self.reads.create_query(evaluation_id, &body, &key)?;
        self.state.lock().unwrap().ids.insert(key, id.clone());
        Ok(id)
    }

    /// Each group's Stat per Scorer, from one query per 33 Scorers (`run_query`).
    pub fn run_query(
        &self,
        evaluation_id: &str,
        name: &str,
        target_kind: &str,
        group_by: &[Value],
        scorers: &[QueryScorer],
        limit: Option<usize>,
    ) -> Result<Vec<Group>, CesError> {
        let chunk = MAX_METRICS / 3;
        let mut targets: HashMap<String, i64> = HashMap::new();
        let mut groups: Vec<(String, Vec<Value>, Stats)> = Vec::new();
        for (index, part) in scorers.chunks(chunk).enumerate() {
            let title = format!("{name} {}", index + 1);
            let definition = |stddev: bool| {
                json!({"v": 2, "target_kind": target_kind, "group_by": group_by,
                       "metrics": metrics(part, stddev)})
            };
            let known = self.state.lock().unwrap().stddev;
            let wants = known != Some(false) && part.iter().any(|s| !s.binary);
            let query_id = match self.create(evaluation_id, &title, definition(wants)) {
                Ok(id) => {
                    if wants {
                        self.state.lock().unwrap().stddev = Some(true);
                    }
                    id
                }
                Err(error) if wants && rejects_stddev(&error) => {
                    self.state.lock().unwrap().stddev = Some(false);
                    self.create(evaluation_id, &title, definition(false))?
                }
                Err(error) => return Err(error),
            };
            for row in self.reads.query_results(evaluation_id, &query_id, limit)? {
                let values = row["group"].as_array().cloned().unwrap_or_default();
                let key = group_key(&values);
                targets.insert(key.clone(), row["targets"].as_i64().unwrap_or(0));
                if !groups.iter().any(|(k, _, _)| *k == key) {
                    groups.push((key.clone(), values, Stats::default()));
                }
                let stats = &mut groups.iter_mut().find(|(k, _, _)| *k == key).unwrap().2;
                let cells: HashMap<&str, &Value> = row["metrics"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|cell| Some((cell["name"].as_str()?, &cell["value"])))
                    .collect();
                for scorer in part {
                    let cell = |aggregation: &str| {
                        cells
                            .get(format!("{}:{aggregation}", scorer.name).as_str())
                            .copied()
                    };
                    let count = cell("count").and_then(Value::as_f64).unwrap_or(0.0);
                    let mean = cell("mean").filter(|v| !v.is_null());
                    if count != 0.0
                        && let Some(mean) = mean.and_then(Value::as_f64)
                    {
                        let stddev = cell(STDDEV).and_then(Value::as_f64);
                        stats.insert(
                            &scorer.name,
                            Stat::new(count as i64, mean, scorer.binary, stddev),
                        );
                    }
                }
            }
        }
        Ok(groups
            .into_iter()
            .map(|(key, values, stats)| Group {
                targets: targets[&key],
                values,
                stats,
            })
            .collect())
    }

    /// Each turn rating Scorer in the catalog, by name.
    pub fn turn_scorers(&self) -> Vec<QueryScorer> {
        let mut found: Vec<QueryScorer> = self
            .catalog()
            .scorers
            .iter()
            .filter(|(_, r)| r.spec.target_kind() == "case" && r.spec.kind == Kind::Rating)
            .map(|(_, r)| query_scorer(r))
            .collect();
        found.sort_by(|a, b| a.name.cmp(&b.name));
        found
    }

    /// Every session rating Scorer the sessions Evaluation selects, judge panels included
    /// (`session_scorers`).
    pub fn session_scorers(&self) -> Result<Vec<QueryScorer>, CesError> {
        let catalog = self.catalog();
        let sessions: Vec<&ScorerRef> = catalog
            .scorers
            .iter()
            .filter(|(_, r)| r.spec.target_kind() == "trajectory")
            .map(|(_, r)| r)
            .collect();
        let mut scorers: Vec<QueryScorer> = sessions
            .iter()
            .filter(|r| r.spec.kind == Kind::Rating)
            .map(|r| query_scorer(r))
            .collect();
        let known: Vec<&str> = sessions
            .iter()
            .flat_map(|r| [r.scorer_id.as_str(), r.details_scorer_id.as_str()])
            .collect();
        let selection = select_scorers(
            self.reads.client,
            &catalog.sessions_evaluation_id,
            &scorers
                .iter()
                .map(|s| json!({"scorer_id": s.scorer_id, "version_id": s.version_id}))
                .collect::<Vec<_>>(),
        )?;
        for item in selection {
            let (scorer_id, version_id) = (
                item["scorer_id"].as_str().unwrap_or_default(),
                item["version_id"].as_str().unwrap_or_default(),
            );
            if known.contains(&scorer_id) {
                continue;
            }
            if let Some(name) = self.reads.scorer_name(scorer_id, version_id)?
                && is_panel(&name)
                && !name.ends_with(DETAILS_SUFFIX)
            {
                scorers.push(QueryScorer {
                    name,
                    scorer_id: scorer_id.into(),
                    version_id: version_id.into(),
                    binary: false,
                });
            }
        }
        scorers.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(scorers)
    }

    fn trajectory_groups(
        &self,
        name: &str,
        group_by: &[Value],
        scorers: &[QueryScorer],
    ) -> Result<Vec<Group>, CesError> {
        let evaluation = self.catalog().sessions_evaluation_id.clone();
        self.run_query(&evaluation, name, "trajectory", group_by, scorers, None)
    }

    /// Each group's exact Stat for a continuous Scorer from its value histogram, keyed by the
    /// group's values with depth left out and the config as `config_key`; None when too large
    /// (`_value_stats`).
    fn value_stats(
        &self,
        evaluation_id: &str,
        name: &str,
        target_kind: &str,
        group_by: &[Value],
        scorer: &QueryScorer,
    ) -> Result<Option<HashMap<String, Stat>>, CesError> {
        let mut by = group_by.to_vec();
        by.push(score_column(&scorer.name));
        let groups = match self.run_query(
            evaluation_id,
            name,
            target_kind,
            &by,
            std::slice::from_ref(scorer),
            Some(HISTOGRAM_MAX_ROWS + 1),
        ) {
            Ok(groups) => groups,
            Err(error) if too_large(&error) => return Ok(None),
            Err(error) => return Err(error),
        };
        if groups.len() > HISTOGRAM_MAX_ROWS {
            return Ok(None);
        }
        let depth_at = group_by.iter().position(|g| *g == depth_column());
        let mut counts: Vec<(String, Vec<(f64, i64)>)> = Vec::new();
        for group in groups {
            let mut key = group.values.clone();
            let value = key.pop().unwrap_or(Value::Null);
            if let Some(at) = depth_at {
                let depth = key.remove(at);
                if depth.as_f64() != Some(0.0) {
                    continue;
                }
            }
            if let Some(stat) = group.stats.get(&scorer.name) {
                let mut named = vec![json!(config_key(&key[0]))];
                named.extend(key[1..].iter().cloned());
                let named = group_key(&named);
                let value = match value {
                    Value::Bool(b) => f64::from(u8::from(b)),
                    other => other.as_f64().unwrap_or(f64::NAN),
                };
                let slot = match counts.iter_mut().position(|(k, _)| *k == named) {
                    Some(at) => &mut counts[at].1,
                    None => {
                        counts.push((named, Vec::new()));
                        &mut counts.last_mut().unwrap().1
                    }
                };
                match slot.iter_mut().find(|(v, _)| *v == value) {
                    Some(found) => found.1 = stat.count,
                    None => slot.push((value, stat.count)),
                }
            }
        }
        Ok(Some(
            counts
                .into_iter()
                .map(|(key, values)| (key, histogram_stat(&values)))
                .collect(),
        ))
    }

    /// Replaces each continuous Scorer's Stat in `by_key` with the exact one from its value
    /// histogram, or a conservative one when that is too large (`_fill_exact_stddevs`). The
    /// histogram queries run QUERY_SLOTS at a time.
    #[allow(clippy::too_many_arguments)]
    fn fill_exact_stddevs(
        &self,
        evaluation_id: &str,
        label: &str,
        target_kind: &str,
        group_by: &[Value],
        scorers: &[QueryScorer],
        by_key: &mut [(String, Stats)],
    ) -> Result<(), CesError> {
        let wanted: Vec<&QueryScorer> = scorers
            .iter()
            .filter(|s| !s.binary && by_key.iter().any(|(_, stats)| stats.contains(&s.name)))
            .collect();
        let found = in_slots(&wanted, |scorer| {
            self.value_stats(
                evaluation_id,
                &format!("monopole {} values by {label}", scorer.name),
                target_kind,
                group_by,
                scorer,
            )
        })?;
        for (scorer, exact) in wanted.into_iter().zip(found) {
            for (key, stats) in by_key.iter_mut() {
                if let Some(current) = stats.get(&scorer.name).copied() {
                    let found = exact.as_ref().and_then(|e| e.get(key)).copied();
                    stats.insert(
                        &scorer.name,
                        found.unwrap_or_else(|| conservative_stat(&current)),
                    );
                }
            }
        }
        Ok(())
    }

    /// Every config's turn and session Stats, main agent only (`config_stats`).
    pub fn config_stats(&self, session_scorers: &[QueryScorer]) -> Result<ConfigStats, CesError> {
        let catalog = self.catalog();
        let turn_scorers = self.turn_scorers();
        let turns = self.run_query(
            &catalog.turns_evaluation_id,
            "monopole turns by config",
            "case",
            &[config_column()],
            &turn_scorers,
            None,
        )?;
        let sessions = self.trajectory_groups(
            "monopole sessions by config",
            &[config_column(), depth_column()],
            session_scorers,
        )?;
        let mut by_config: Ordered<Stats> = Ordered::default();
        let mut targets: HashMap<String, i64> = HashMap::new();
        let main = turns.iter().chain(
            sessions
                .iter()
                .filter(|g| g.values[1].as_f64() == Some(0.0)),
        );
        for group in main.filter(|g| !g.stats.is_empty()) {
            let config = config_key(&group.values[0]);
            let stats = by_config.entry_or(&config, Stats::default);
            for (name, stat) in group.stats.iter() {
                stats.insert(name, *stat);
            }
            *targets.entry(config).or_default() +=
                group.stats.iter().map(|(_, s)| s.count).max().unwrap_or(0);
        }
        if self.state.lock().unwrap().stddev == Some(false) {
            let mut by_key: Vec<(String, Stats)> = by_config
                .0
                .iter()
                .map(|(config, stats)| (group_key(&[json!(config)]), stats.clone()))
                .collect();
            let histograms = [
                (
                    catalog.turns_evaluation_id.clone(),
                    "case",
                    vec![config_column()],
                    turn_scorers.clone(),
                ),
                (
                    catalog.sessions_evaluation_id.clone(),
                    "trajectory",
                    vec![config_column(), depth_column()],
                    session_scorers.to_vec(),
                ),
            ];
            for (evaluation_id, target_kind, group_by, scorers) in histograms {
                self.fill_exact_stddevs(
                    &evaluation_id,
                    "config",
                    target_kind,
                    &group_by,
                    &scorers,
                    &mut by_key,
                )?;
            }
            for ((_, stats), (_, filled)) in by_config.0.iter_mut().zip(by_key) {
                *stats = filled;
            }
        }
        by_config.0.retain(|(_, stats)| !stats.is_empty());
        Ok(ConfigStats {
            by_config,
            targets,
            days: None,
            turn_days: None,
        })
    }

    /// Each Scorer's Stat per day, every config pooled (`_day_stats`).
    fn day_stats(
        &self,
        evaluation_id: &str,
        name: &str,
        target_kind: &str,
        group_by: &[Value],
        scorers: &[QueryScorer],
    ) -> Result<Ordered<Vec<(Day, Stat)>>, CesError> {
        let depth = group_by.contains(&depth_column());
        let groups = self.run_query(evaluation_id, name, target_kind, group_by, scorers, None)?;
        let mut by_key: Vec<(String, Stats)> = Vec::new();
        let mut days_of: HashMap<String, Value> = HashMap::new();
        for group in groups {
            let values = &group.values;
            let (config, day) = (&values[0], &values[values.len() - 1]);
            let main = !depth || values[1].as_f64() == Some(0.0);
            if main && !group.stats.is_empty() && parse_day(day).is_some() {
                let key = group_key(&[json!(config_key(config)), day.clone()]);
                days_of.insert(key.clone(), day.clone());
                match by_key.iter_mut().find(|(k, _)| *k == key) {
                    Some(slot) => slot.1 = group.stats.clone(),
                    None => by_key.push((key, group.stats.clone())),
                }
            }
        }
        if self.state.lock().unwrap().stddev == Some(false) {
            self.fill_exact_stddevs(
                evaluation_id,
                "config and day",
                target_kind,
                group_by,
                scorers,
                &mut by_key,
            )?;
        }
        let mut by_day: Ordered<Vec<(Day, Vec<Stat>)>> = Ordered::default();
        for (key, stats) in &by_key {
            let day = parse_day(&days_of[key]).unwrap();
            for (scorer, stat) in stats.iter() {
                let days = by_day.entry_or(scorer, Vec::new);
                match days.iter_mut().find(|(d, _)| *d == day) {
                    Some(slot) => slot.1.push(*stat),
                    None => days.push((day, vec![*stat])),
                }
            }
        }
        Ok(Ordered(
            by_day
                .0
                .into_iter()
                .map(|(scorer, days)| {
                    (
                        scorer,
                        days.into_iter()
                            .map(|(d, found)| (d, pool_stats(&found)))
                            .collect(),
                    )
                })
                .collect(),
        ))
    }

    /// Each session rating Scorer's Stat per day its sessions started (`session_day_stats`).
    pub fn session_day_stats(
        &self,
        scorers: &[QueryScorer],
    ) -> Result<Ordered<Vec<(Day, Stat)>>, CesError> {
        let evaluation = self.catalog().sessions_evaluation_id.clone();
        self.day_stats(
            &evaluation,
            "monopole sessions by config and day",
            "trajectory",
            &[config_column(), depth_column(), score_column("dim.day")],
            scorers,
        )
    }

    /// Each turn rating Scorer's Stat per day its turns started (`turn_day_stats`). A Dataset
    /// without the `day` field gives `Ok(None)`.
    pub fn turn_day_stats(&self) -> Result<Option<DayStats>, CesError> {
        let evaluation = self.catalog().turns_evaluation_id.clone();
        let scorers = self.turn_scorers();
        match self.day_stats(
            &evaluation,
            "monopole turns by config and day",
            "case",
            &[
                config_column(),
                json!({"kind": "dataset_field", "source": "input", "name": "day"}),
            ],
            &scorers,
        ) {
            Ok(found) => Ok(Some(found)),
            Err(error) if error.status() == Some(400) && mentions_day(error.body()) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Each config's Trajectories by depth (`subagent_outcomes`).
    pub fn subagent_outcomes(&self) -> Result<Ordered<Vec<(i64, Group)>>, CesError> {
        let scorers: Vec<QueryScorer> = SESSION_OUTCOMES
            .iter()
            .filter_map(|name| self.catalog().get(name).map(query_scorer))
            .collect();
        let groups = self.trajectory_groups(
            "monopole trajectory outcomes by config and depth",
            &[config_column(), depth_column()],
            &scorers,
        )?;
        let mut by_config: Ordered<Vec<(i64, Group)>> = Ordered::default();
        for group in groups {
            let depth = group.values[1].as_i64().unwrap_or(0);
            let depths = by_config.entry_or(&config_key(&group.values[0]), Vec::new);
            match depths.iter_mut().find(|(d, _)| *d == depth) {
                Some(slot) => slot.1 = group,
                None => depths.push((depth, group)),
            }
        }
        Ok(by_config)
    }

    /// For each judge panel and reference, sessions per (reference value, judge value)
    /// (`judge_tables`).
    pub fn judge_tables(&self, scorers: &[QueryScorer]) -> Result<Vec<JudgeTable>, CesError> {
        let mut judges: Vec<&QueryScorer> = scorers.iter().filter(|s| is_panel(&s.name)).collect();
        judges.sort_by(|a, b| a.name.cmp(&b.name));
        let has = |name: &str| scorers.iter().any(|s| s.name == name);
        let references: Vec<&str> = SESSION_OUTCOMES
            .iter()
            .chain([COMPLETION].iter())
            .copied()
            .filter(|n| has(n))
            .collect();
        let mut pairs: Vec<(&QueryScorer, String)> = Vec::new();
        for judge in &judges {
            for reference in &references {
                pairs.push((judge, reference.to_string()));
            }
        }
        for (i, a) in judges.iter().enumerate() {
            for b in &judges[i + 1..] {
                if rubric_of(&a.name) == rubric_of(&b.name) {
                    pairs.push((a, b.name.clone()));
                }
            }
        }
        let mut tables = Vec::new();
        for (judge, reference) in pairs {
            let groups = self.trajectory_groups(
                &format!("monopole {} by {reference}", judge.name),
                &[score_column(&reference), score_column(&judge.name)],
                std::slice::from_ref(judge),
            )?;
            let joint: Vec<(Value, Value, i64)> = groups
                .iter()
                .filter(|g| !g.values[0].is_null())
                .filter_map(|g| {
                    let stat = g.stats.get(&judge.name)?;
                    Some((g.values[0].clone(), g.values[1].clone(), stat.count))
                })
                .collect();
            tables.push(JudgeTable {
                judge: judge.name.clone(),
                reference,
                joint,
            });
        }
        Ok(tables)
    }

    /// Each config's sessions split by `outcome.session_tests_passed`, with what they spent
    /// (`session_success_by_config`). One query groups sessions by config, depth, and that
    /// Score's value; a measurement's sum is its mean times its count. Subagents are left out:
    /// a session's tokens already include them.
    pub fn session_success_by_config(&self) -> Result<Ordered<SessionSuccess>, CesError> {
        let scorers: Vec<QueryScorer> = MEASURES
            .iter()
            .filter_map(|name| self.catalog().get(name).map(query_scorer))
            .collect();
        let groups = self.trajectory_groups(
            "monopole session success and spend by config",
            &[config_column(), depth_column(), score_column(SESSION_TESTS)],
            &scorers,
        )?;
        let mut by_config: Ordered<Vec<(Value, Group)>> = Ordered::default();
        for group in groups {
            if group.values[1].as_f64() != Some(0.0) {
                continue;
            }
            let passed = group.values[2].clone();
            let found = by_config.entry_or(&config_key(&group.values[0]), Vec::new);
            // Python's dict keys: true equals 1 and false equals 0.
            let same = |v: &Value| match (v, &passed) {
                (Value::Bool(a), other) | (other, Value::Bool(a)) if other.is_number() => {
                    other.as_f64() == Some(f64::from(u8::from(*a)))
                }
                (a, b) => a == b,
            };
            match found.iter_mut().find(|(v, _)| same(v)) {
                Some(slot) => slot.1 = group,
                None => found.push((passed, group)),
            }
        }
        Ok(Ordered(
            by_config
                .0
                .into_iter()
                .map(|(config, groups)| (config, session_success(&groups)))
                .collect(),
        ))
    }

    /// Session Stats by config and the session's `dim.<field>` Score (`segment_stats`).
    pub fn segment_stats(
        &self,
        scorers: &[QueryScorer],
        field: &str,
    ) -> Result<Segments, CesError> {
        let dimension = format!("dim.{field}");
        let groups = self.trajectory_groups(
            &format!("monopole sessions by config and {dimension}"),
            &[config_column(), depth_column(), score_column(&dimension)],
            scorers,
        )?;
        let mut segments: Segments = Vec::new();
        for group in groups {
            if group.values[1].as_f64() == Some(0.0) && !group.stats.is_empty() {
                let key = (config_key(&group.values[0]), group.values[2].clone());
                match segments.iter_mut().find(|(k, _)| *k == key) {
                    Some(slot) => slot.1 = group.stats,
                    None => segments.push((key, group.stats)),
                }
            }
        }
        Ok(segments)
    }
}

/// Measurements session success divides by successes.
pub const MEASURES: [&str; 3] = ["measure.turns", "measure.tokens", "measure.duration_s"];

/// One config's sessions by `outcome.session_tests_passed`: passed, failed, or no test run (no
/// Score), and each measurement summed over the sessions that ran a test (`SessionSuccess`).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSuccess {
    pub passed: i64,
    pub failed: i64,
    pub untested: i64,
    pub spent: HashMap<String, f64>,
}

impl SessionSuccess {
    pub fn rate(&self) -> Option<f64> {
        let tested = self.passed + self.failed;
        (tested != 0).then(|| self.passed as f64 / tested as f64)
    }

    pub fn ci(&self) -> (f64, f64) {
        crate::stats::wilson_ci(self.passed as f64, self.passed + self.failed)
    }

    pub fn per_success(&self, measure: &str) -> Option<f64> {
        if self.passed == 0 {
            return None;
        }
        self.spent
            .get(measure)
            .map(|spent| spent / self.passed as f64)
    }
}

/// `session_success`: groups by the Score's value (true, false, or null for none).
pub fn session_success(groups: &[(Value, Group)]) -> SessionSuccess {
    let (mut passed, mut failed, mut untested) = (0, 0, 0);
    let mut spent: HashMap<String, f64> = HashMap::new();
    for (value, group) in groups {
        let side = match value {
            Value::Null => None,
            Value::Bool(b) => Some(*b),
            Value::Number(n) => Some(n.as_f64() != Some(0.0)),
            Value::String(s) => Some(!s.is_empty()),
            Value::Array(a) => Some(!a.is_empty()),
            Value::Object(o) => Some(!o.is_empty()),
        };
        match side {
            None => untested += group.targets,
            Some(true) => passed += group.targets,
            Some(false) => failed += group.targets,
        }
        if side.is_some() {
            for (measure, stat) in group.stats.iter() {
                *spent.entry(measure.clone()).or_insert(0.0) += stat.mean * stat.count as f64;
            }
        }
    }
    SessionSuccess {
        passed,
        failed,
        untested,
        spent,
    }
}

pub struct JudgeTable {
    pub judge: String,
    pub reference: String,
    /// (reference value, judge value, sessions), in result order.
    pub joint: Vec<(Value, Value, i64)>,
}

/// CES's answer to a group-by field missing from the Dataset (`_NO_DAY`): `input."day"`, its
/// quotes maybe escaped, or `input.day`, as a whole word.
fn mentions_day(body: &str) -> bool {
    let mut rest = body;
    while let Some(at) = rest.find("input.") {
        let mut after = &rest[at + 6..];
        after = after.strip_prefix('\\').unwrap_or(after);
        after = after.strip_prefix('"').unwrap_or(after);
        if let Some(tail) = after.strip_prefix("day") {
            let next = tail.chars().next();
            if next.is_none_or(|c| !(c.is_alphanumeric() || c == '_')) {
                return true;
            }
        }
        rest = &rest[at + 6..];
    }
    false
}
