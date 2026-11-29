//! The `trends` action, the Analysis page's summaries, A/B leaderboard, trends, and coaching
//! (`routes/inspection.py` `get_analysis`), and the `insights` tool's tables (`insights.py`).
//! Both read CES directly.

use std::sync::Mutex;

use monopole_eval::patterns::{
    MIN_SEGMENT_SESSIONS, agreement, coaching_digest, percent, py_str, round_to, segment_gaps,
    stat_leaderboard, stat_summaries, subagent_gaps, trends,
};
use monopole_eval::queries::{Queries, QueryScorer, QueryState};
use monopole_eval::stats::excludes_zero;
use serde_json::{Map, Value, json};

use crate::ces::{Connection, with_ces};
use crate::failure::{Result, refused};

/// Newest turns whose Scores feed coaching examples and tag counts.
const FEED_LIMIT: usize = 1000;
pub const INSIGHT_KINDS: [&str; 3] = ["subagents", "judges", "segments"];

fn queries(connection: &Connection) -> Queries<'_> {
    Queries {
        reads: connection.reads(),
        state: Mutex::new(QueryState::default()),
    }
}

fn r4(value: f64) -> Value {
    json!(round_to(value, 4))
}

pub fn trends_view() -> Result<Value> {
    with_ces(|connection| {
        let q = queries(connection);
        // The coaching feed's pages and the stats' queries share CES's QUERY_SLOTS, so they
        // run side by side rather than one after another.
        let (stats, turn_days, feedback) = std::thread::scope(|scope| {
            let feed = scope.spawn(|| q.reads.read_all_scores(Some(FEED_LIMIT), false));
            let turn_days = scope.spawn(|| q.turn_day_stats());
            let stats = (|| {
                let scorers = q.session_scorers()?;
                let (stats, days) = std::thread::scope(|inner| {
                    let days = inner.spawn(|| q.session_day_stats(&scorers));
                    (
                        q.config_stats(&scorers),
                        days.join().expect("a query thread"),
                    )
                });
                let mut stats = stats?;
                stats.days = Some(days?);
                Ok::<_, monopole_ces::client::CesError>(stats)
            })();
            (
                stats,
                turn_days.join().expect("a query thread"),
                feed.join().expect("a read thread"),
            )
        });
        let (mut stats, feedback) = (stats?, feedback?);
        let Some(turn_days) = turn_days? else {
            return Err(refused(
                "This Dataset predates weave-agent-adapter's `day` field, so turn trends can't \
                 group turns by day. Rerun `weave-agent-adapter evaluations setup`, which \
                 declares the field on the Dataset.",
            ));
        };
        stats.turn_days = Some(turn_days);
        if stats.by_config.is_empty() && feedback.is_empty() {
            return Ok(json!({
                "summary": [], "ab_leaderboard": [], "trends": [], "coaching_markdown": "",
            }));
        }
        let mut summaries = stat_summaries(&stats, &feedback).0;
        summaries.sort_by(|a, b| a.0.cmp(&b.0));
        let summary: Vec<Value> = summaries
            .iter()
            .map(|(scorer, s)| {
                let tags: Map<String, Value> = s
                    .tag_counts
                    .iter()
                    .map(|(t, c)| (t.clone(), json!(c)))
                    .collect();
                json!({
                    "scorer": scorer,
                    "count": s.count,
                    "mean": r4(s.mean),
                    "ci": [r4(s.ci.0), r4(s.ci.1)],
                    "binary": s.binary,
                    "pass_rate": s.pass_rate().map_or(Value::Null, r4),
                    "tag_counts": tags,
                    "confident": s.confident(),
                })
            })
            .collect();
        let leaderboard: Vec<Value> = stat_leaderboard(&stats)
            .iter()
            .map(|item| {
                let scores: Map<String, Value> = item
                    .scores
                    .iter()
                    .map(|(scorer, s)| {
                        (
                            scorer.clone(),
                            json!({"mean": r4(s.mean), "count": s.count}),
                        )
                    })
                    .collect();
                json!({
                    "config_version": item.config_version,
                    "evaluated_target_count": item.evaluated_target_count,
                    "scores": scores,
                })
            })
            .collect();
        let trend: Vec<Value> = trends(&stats)
            .iter()
            .map(|t| {
                json!({
                    "scorer": t.scorer,
                    "direction": if t.regression { "regression" } else { "improvement" },
                    "older_mean": r4(t.older_mean),
                    "recent_mean": r4(t.recent_mean),
                    "delta": r4(t.delta),
                    "sample_count": t.sample_count,
                    "significant": t.significant,
                })
            })
            .collect();
        Ok(json!({
            "summary": summary,
            "ab_leaderboard": leaderboard,
            "trends": trend,
            "coaching_markdown": coaching_digest(&feedback, &stats),
        }))
    })
}

fn interval(ci: Option<(f64, f64)>) -> String {
    ci.map_or("—".into(), |(lo, hi)| format!("{lo:+.2} to {hi:+.2}"))
}

fn rate(mean: f64, binary: bool) -> String {
    if binary {
        percent(mean)
    } else {
        format!("{mean:.2}")
    }
}

fn table(title: &str, columns: &[&str], rows: Vec<Vec<String>>) -> Value {
    json!({"title": title, "columns": columns, "rows": rows})
}

/// The insights `analyze --subagents/--judges/--segments` asks for.
pub struct Insights<'a> {
    pub subagents: bool,
    pub judges: bool,
    /// The `dim.<field>` segments are grouped by.
    pub segments: Option<&'a str>,
}

/// The asked-for insights' tables, and a note for each with nothing to show
/// (`insight_report`): notes first, then subagents', judges', and segments' tables.
pub fn insight_report(
    q: &Queries,
    asked: &Insights,
    session_scorers: &dyn Fn() -> Result<Vec<QueryScorer>>,
) -> Result<(Vec<Value>, Vec<String>)> {
    let (mut tables, mut notes) = (Vec::new(), Vec::new());
    let scorers = if asked.judges || asked.segments.is_some() {
        session_scorers()?
    } else {
        Vec::new()
    };
    if asked.subagents {
        let found = q.subagent_outcomes()?;
        if found.is_empty() {
            notes.push("No Trajectories found.".into());
        } else {
            let mut configs: Vec<_> = found.0.iter().collect();
            configs.sort_by(|a, b| a.0.cmp(&b.0));
            let (mut counts, mut gaps) = (Vec::new(), Vec::new());
            for (config, depths) in configs {
                let sessions = depths
                    .iter()
                    .find(|(d, _)| *d == 0)
                    .map_or(0, |(_, g)| g.targets);
                let subagents: i64 = depths
                    .iter()
                    .filter(|(d, _)| *d > 0)
                    .map(|(_, g)| g.targets)
                    .sum();
                let per_session = if sessions != 0 {
                    format!("{:.2}", subagents as f64 / sessions as f64)
                } else {
                    "—".into()
                };
                counts.push(vec![
                    config.clone(),
                    sessions.to_string(),
                    subagents.to_string(),
                    per_session,
                ]);
                let by_depth: Vec<(i64, &_)> = depths.iter().map(|(d, g)| (*d, &g.stats)).collect();
                for g in subagent_gaps(&by_depth) {
                    gaps.push(vec![
                        config.clone(),
                        g.scorer.clone(),
                        format!("{} (n={})", rate(g.session_mean, g.binary), g.session_count),
                        format!(
                            "{} (n={})",
                            rate(g.subagent_mean, g.binary),
                            g.subagent_count
                        ),
                        format!("{:+.2}", g.delta),
                        interval(g.difference_ci),
                        if g.significant { "yes" } else { "" }.into(),
                    ]);
                }
            }
            tables.push(table(
                "Sessions and subagents by config",
                &["Config", "Sessions", "Subagents", "Per session"],
                counts,
            ));
            if !gaps.is_empty() {
                tables.push(table(
                    "Outcomes in sessions vs subagents",
                    &[
                        "Config",
                        "Scorer",
                        "Sessions",
                        "Subagents",
                        "Difference",
                        "95% interval",
                        "Significant",
                    ],
                    gaps,
                ));
            }
        }
    }
    if asked.judges {
        let found = q.judge_tables(&scorers)?;
        if found.is_empty() {
            notes.push("No judge panel Scorers found.".into());
        } else {
            let mut rows = Vec::new();
            for t in &found {
                let item = agreement(&t.judge, &t.reference, &t.joint);
                let (mut agree, mut passes, mut fails, mut gap, mut significant) = (
                    "—".to_string(),
                    "—".to_string(),
                    "—".to_string(),
                    "—".to_string(),
                    "",
                );
                if item.count != 0 {
                    let (lo, hi) = item.ci();
                    agree = format!(
                        "{} ({}–{})",
                        percent(item.agree as f64 / item.count as f64),
                        percent(lo),
                        percent(hi)
                    );
                }
                if let (Some(p), Some(f)) = (item.passing, item.failing) {
                    passes = format!("{:.2}", p.mean);
                    fails = format!("{:.2}", f.mean);
                    gap = format!("{:+.2} ({})", p.mean - f.mean, interval(item.gap_ci()));
                    significant = if excludes_zero(item.gap_ci()) {
                        "yes"
                    } else {
                        ""
                    };
                }
                rows.push(vec![
                    item.judge.clone(),
                    item.reference.clone(),
                    item.count.to_string(),
                    agree,
                    passes,
                    fails,
                    gap,
                    significant.into(),
                ]);
            }
            tables.push(table(
                "Judge agreement",
                &[
                    "Judge",
                    "Reference",
                    "Sessions",
                    "Agree (95% interval)",
                    "Judge mean, reference passes",
                    "Judge mean, reference fails",
                    "Gap (95% interval)",
                    "Significant",
                ],
                rows,
            ));
        }
    }
    if let Some(field) = asked.segments {
        {
            let segments = q.segment_stats(&scorers, field)?;
            let gaps = segment_gaps(&segments);
            if segments.is_empty() {
                notes.push("No scored sessions found.".into());
            } else if segments.iter().all(|((_, value), _)| value.is_null()) {
                notes.push(format!(
                    "No scored session has a dim.{field} Score yet; `backfill` writes it."
                ));
            } else if gaps.is_empty() {
                notes.push(format!(
                    "No segment has enough sessions on both sides (at least \
                     {MIN_SEGMENT_SESSIONS} rated sessions each)."
                ));
            }
            let rows: Vec<Vec<String>> = gaps
                .iter()
                .map(|g| {
                    vec![
                        g.config.clone(),
                        if g.segment.is_null() {
                            "unknown".into()
                        } else {
                            py_str(&g.segment)
                        },
                        g.scorer.clone(),
                        format!("{} (n={})", rate(g.mean, g.binary), g.sample_count),
                        format!(
                            "{} (n={})",
                            rate(g.rest_mean, g.binary),
                            g.rest_sample_count
                        ),
                        format!("{:+.2}", g.delta),
                        interval(g.difference_ci),
                        if g.significant { "yes" } else { "" }.into(),
                    ]
                })
                .collect();
            if !rows.is_empty() {
                tables.push(table(
                    &format!("Segments by {field}, each against the rest of its config"),
                    &[
                        "Config",
                        &crate::text::capitalize(field),
                        "Scorer",
                        "Segment",
                        "Rest",
                        "Difference",
                        "95% interval",
                        "Significant",
                    ],
                    rows,
                ));
            }
        }
    }
    Ok((tables, notes))
}

/// The tables as aligned text, after the notes (`render`).
pub fn render(tables: &[Value], notes: &[String]) -> String {
    let mut lines: Vec<String> = notes.to_vec();
    for table in tables {
        let cells = |row: &Value| -> Vec<String> {
            row.as_array()
                .into_iter()
                .flatten()
                .map(|c| c.as_str().unwrap_or_default().to_string())
                .collect()
        };
        let mut rows = vec![cells(&table["columns"])];
        rows.extend(table["rows"].as_array().into_iter().flatten().map(cells));
        let widths: Vec<usize> = (0..rows[0].len())
            .map(|i| rows.iter().map(|r| r[i].chars().count()).max().unwrap_or(0))
            .collect();
        lines.push(String::new());
        lines.push(table["title"].as_str().unwrap_or_default().into());
        for row in rows {
            let line: Vec<String> = row
                .iter()
                .zip(&widths)
                .map(|(cell, width)| format!("{cell}{}", " ".repeat(width - cell.chars().count())))
                .collect();
            lines.push(line.join("  ").trim_end().to_string());
        }
    }
    lines.join("\n").trim_matches('\n').to_string()
}

/// The `insights` tool: one insight as `analyze` prints it, with its tables recorded.
pub fn insights(kind: &str) -> Result<Value> {
    if !INSIGHT_KINDS.contains(&kind) {
        return Err(refused(format!(
            "--kind is one of {}.",
            INSIGHT_KINDS.join(", ")
        )));
    }
    crate::tools::run("insights", json!({"kind": kind}), true, |out| {
        let asked = Insights {
            subagents: kind == "subagents",
            judges: kind == "judges",
            segments: (kind == "segments").then_some("repo"),
        };
        let (tables, notes) = with_ces(|connection| {
            let q = queries(connection);
            insight_report(&q, &asked, &|| Ok(q.session_scorers()?))
        })?;
        out.push_str(&(render(&tables, &notes) + "\n"));
        Ok((0, Some(json!(tables))))
    })
}
