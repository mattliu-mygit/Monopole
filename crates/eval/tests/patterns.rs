//! The query-based analysis against the Python-generated corpus (scripts/golden_patterns.py):
//! trends, short history, config regressions, judge agreement, segment and subagent gaps,
//! summaries, the A/B leaderboard, and session success, value for value.

use std::collections::HashMap;

use monopole_ces::time::DateTime;
use monopole_eval::patterns::{
    agreement, config_regressions, segment_gaps, short_history, stat_leaderboard, stat_summaries,
    subagent_gaps, trends,
};
use monopole_eval::queries::{ConfigStats, Group, Ordered, Stats, parse_day, session_success};
use monopole_eval::stats::Stat;
use serde_json::{Value, json};

fn stat(value: &Value) -> Stat {
    let mut found = Stat::new(
        value[0].as_i64().unwrap(),
        value[1].as_f64().unwrap(),
        value[2].as_bool().unwrap(),
        value[3].as_f64(),
    );
    found.conservative = value[4].as_bool().unwrap();
    found
}

fn stat_json(stat: &Stat) -> Value {
    json!([
        stat.count,
        stat.mean,
        stat.binary,
        stat.stddev,
        stat.conservative
    ])
}

fn stats(value: &Value) -> Stats {
    Ordered(
        value
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), stat(v)))
            .collect(),
    )
}

fn day_stats(value: &Value) -> Ordered<Vec<(i64, Stat)>> {
    Ordered(
        value
            .as_object()
            .unwrap()
            .iter()
            .map(|(scorer, days)| {
                let days = days
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(day, s)| (parse_day(&json!(day)).unwrap(), stat(s)))
                    .collect();
                (scorer.clone(), days)
            })
            .collect(),
    )
}

fn ci(value: Option<(f64, f64)>) -> Value {
    value.map_or(Value::Null, |(lo, hi)| json!([lo, hi]))
}

#[test]
fn query_analysis_matches_python() {
    let cases: Value = serde_json::from_str(include_str!("fixtures/patterns-golden.json")).unwrap();
    for (index, case) in cases.as_array().unwrap().iter().enumerate() {
        let input = &case["input"];
        let config_stats = ConfigStats {
            by_config: Ordered(
                input["by_config"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(c, m)| (c.clone(), stats(m)))
                    .collect(),
            ),
            targets: input["targets"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(c, n)| (c.clone(), n.as_i64().unwrap()))
                .collect::<HashMap<_, _>>(),
            days: Some(day_stats(&input["days"])),
            turn_days: Some(day_stats(&input["turn_days"])),
        };

        let found: Vec<Value> = trends(&config_stats)
            .iter()
            .map(|t| {
                json!({"scorer": t.scorer,
                       "direction": if t.regression { "regression" } else { "improvement" },
                       "older_mean": t.older_mean, "recent_mean": t.recent_mean,
                       "delta": t.delta, "sample_count": t.sample_count,
                       "significant": t.significant})
            })
            .collect();
        assert_eq!(json!(found), case["trends"], "trends, case {index}");
        assert_eq!(
            json!(short_history(&config_stats)),
            case["short_history"],
            "short history, case {index}"
        );

        let latest: Vec<(String, DateTime)> = input["latest"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(c, t)| (c.clone(), DateTime::parse(t.as_str().unwrap()).unwrap()))
            .collect();
        let found: Vec<Value> = config_regressions(&config_stats, &latest)
            .iter()
            .map(|r| {
                json!({"scorer": r.scorer, "config": r.config, "prev_config": r.prev_config,
                       "new_mean": r.new_mean, "prev_mean": r.prev_mean, "delta": r.delta,
                       "difference_ci": ci(r.difference_ci), "sample_count": r.sample_count,
                       "prev_sample_count": r.prev_sample_count, "significant": r.significant})
            })
            .collect();
        assert_eq!(
            json!(found),
            case["config_regressions"],
            "config regressions, case {index}"
        );

        let joint: Vec<(Value, Value, i64)> = input["joint"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].clone(), p[1].clone(), p[2].as_i64().unwrap()))
            .collect();
        let a = agreement(
            input["judge"].as_str().unwrap(),
            input["reference"].as_str().unwrap(),
            &joint,
        );
        let found = json!({"count": a.count, "agree": a.agree,
            "passing": a.passing.as_ref().map_or(Value::Null, stat_json),
            "failing": a.failing.as_ref().map_or(Value::Null, stat_json),
            "ci": ci(Some(a.ci())), "gap_ci": ci(a.gap_ci())});
        assert_eq!(found, case["agreement"], "agreement, case {index}");

        let segments: Vec<((String, Value), Stats)> = input["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| ((s[0].as_str().unwrap().into(), s[1].clone()), stats(&s[2])))
            .collect();
        let found: Vec<Value> = segment_gaps(&segments)
            .iter()
            .map(|g| {
                json!({"config": g.config, "segment": g.segment, "scorer": g.scorer,
                       "binary": g.binary, "mean": g.mean, "rest_mean": g.rest_mean,
                       "delta": g.delta, "difference_ci": ci(g.difference_ci),
                       "sample_count": g.sample_count, "rest_sample_count": g.rest_sample_count,
                       "significant": g.significant})
            })
            .collect();
        assert_eq!(
            json!(found),
            case["segment_gaps"],
            "segment gaps, case {index}"
        );

        let depths: Vec<(i64, Stats)> = input["by_depth"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| (d[0].as_i64().unwrap(), stats(&d[1])))
            .collect();
        let by_depth: Vec<(i64, &Stats)> = depths.iter().map(|(d, s)| (*d, s)).collect();
        let found: Vec<Value> = subagent_gaps(&by_depth)
            .iter()
            .map(|g| {
                json!({"scorer": g.scorer, "binary": g.binary, "session_mean": g.session_mean,
                       "subagent_mean": g.subagent_mean, "delta": g.delta,
                       "difference_ci": ci(g.difference_ci), "session_count": g.session_count,
                       "subagent_count": g.subagent_count, "significant": g.significant})
            })
            .collect();
        let mut expected = case["subagent_gaps"].clone();
        // Key order is not compared.
        for (want, got) in expected.as_array_mut().unwrap().iter_mut().zip(&found) {
            for (key, value) in got.as_object().unwrap() {
                assert_eq!(&want[key], value, "subagent gap {key}, case {index}");
            }
        }
        assert_eq!(
            found.len(),
            expected.as_array().unwrap().len(),
            "case {index}"
        );

        let summaries: Vec<(String, Value)> = stat_summaries(&config_stats, &[])
            .0
            .iter()
            .map(|(scorer, s)| {
                (
                    scorer.clone(),
                    json!({"scorer": s.scorer, "count": s.count, "mean": s.mean,
                           "tag_counts": {}, "binary": s.binary, "ci": ci(Some(s.ci)),
                           "conservative": s.conservative, "pass_rate": s.pass_rate(),
                           "confident": s.confident()}),
                )
            })
            .collect();
        let want: Vec<(String, Value)> = case["summaries"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(summaries, want, "summaries, case {index}");

        let found: Vec<Value> = stat_leaderboard(&config_stats)
            .iter()
            .map(|r| {
                let scores: serde_json::Map<String, Value> = r
                    .scores
                    .0
                    .iter()
                    .map(|(s, v)| {
                        (
                            s.clone(),
                            json!([v.count, v.mean, ci(Some(v.ci)), v.conservative]),
                        )
                    })
                    .collect();
                json!({"config_version": r.config_version,
                       "evaluated_target_count": r.evaluated_target_count, "scores": scores})
            })
            .collect();
        assert_eq!(
            json!(found),
            case["leaderboard"],
            "leaderboard, case {index}"
        );

        let groups: Vec<(Value, Group)> = input["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| {
                (
                    g[0].clone(),
                    Group {
                        values: Vec::new(),
                        targets: g[1].as_i64().unwrap(),
                        stats: stats(&g[2]),
                    },
                )
            })
            .collect();
        let s = session_success(&groups);
        let found = json!({"passed": s.passed, "failed": s.failed, "untested": s.untested,
                           "rate": s.rate(), "ci": ci(Some(s.ci())),
                           "per_tokens": s.per_success("measure.tokens")});
        assert_eq!(found, case["success"], "session success, case {index}");
    }
}
