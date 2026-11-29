//! Interval statistics and Python's compensated float `sum`, bit for bit on macOS against
//! `stats.py` on seeded random inputs (scripts/golden_stats.py).

use monopole_eval::stats::{
    Stat, difference_ci, histogram_stat, mean_ci, pool_stats, py_sum, ratings_stat, wilson_ci,
};
use serde_json::{Value, json};

fn stat_json(s: &Stat) -> Value {
    json!([s.count, s.mean, s.binary, s.stddev, s.conservative])
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn pair(ci: Option<(f64, f64)>) -> Value {
    ci.map_or(Value::Null, |(lo, hi)| json!([lo, hi]))
}

/// Equal on macOS, where the golden values were made. Python's `x ** 2` calls the platform's
/// `pow`, which macOS rounds differently from glibc in the last bit, so elsewhere numbers need
/// only agree to a few units in the last place.
fn assert_matches(found: &Value, want: &Value, what: &str) {
    if cfg!(target_os = "macos") {
        assert_eq!(found, want, "{what}");
        return;
    }
    match (found, want) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{what}");
            for (x, y) in a.iter().zip(b) {
                assert_matches(x, y, what);
            }
        }
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!(
                (x - y).abs() <= 4.0 * f64::EPSILON * y.abs().max(1.0),
                "{what}: {x} is not {y}"
            );
        }
        _ => assert_eq!(found, want, "{what}"),
    }
}

#[test]
fn every_statistic_matches_python_bit_for_bit() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/stats-golden.json")).unwrap();
    for case in &cases {
        let ratings = floats(&case["ratings"]);
        let binary = floats(&case["binary"]);
        let stats: Vec<Stat> = case["stats"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                Stat::new(
                    s[0].as_i64().unwrap(),
                    s[1].as_f64().unwrap(),
                    false,
                    s[3].as_f64(),
                )
            })
            .collect();
        let (a, b) = (ratings_stat(&ratings, None), ratings_stat(&binary, None));
        let mut histogram: Vec<(f64, i64)> = Vec::new();
        for value in &ratings {
            match histogram.iter_mut().find(|(v, _)| v == value) {
                Some(slot) => slot.1 += 1,
                None => histogram.push((*value, 1)),
            }
        }
        let mut reversed: Vec<f64> = ratings.iter().rev().copied().collect();
        reversed.push(0.5);
        let mut shifted: Vec<f64> = binary[1..].to_vec();
        shifted.push(1.0);
        let (k, n) = (case["k"].as_f64().unwrap(), case["n"].as_i64().unwrap());
        let found = json!({
            "sum": py_sum(ratings.iter().copied()),
            "ratings_stat": stat_json(&a),
            "binary_stat": stat_json(&b),
            "histogram": stat_json(&histogram_stat(&histogram)),
            "pool": stat_json(&pool_stats(&stats)),
            "wilson": pair(Some(wilson_ci(k, n))),
            "mean_ci": pair(Some(mean_ci(&a))),
            "binary_mean_ci": pair(Some(mean_ci(&b))),
            "difference": pair(difference_ci(&a, &ratings_stat(&reversed, None))),
            "binary_difference": pair(difference_ci(&b, &ratings_stat(&shifted, None))),
        });
        for (key, value) in found.as_object().unwrap() {
            assert_matches(value, &case[key], &format!("{key} for {case}"));
        }
    }
}
