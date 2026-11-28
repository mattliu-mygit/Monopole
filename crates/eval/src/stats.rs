//! Interval statistics for Score summaries (`stats.py`): a Scorer's count, mean, and spread, 95%
//! intervals for a mean and a difference of means, and exact or bounded spreads from value
//! histograms and pooled groups. Pure computation; sums run in Python's order so results match
//! to the last bit.

const Z_95: f64 = 1.96;

/// Python's `sum()` of floats, which since 3.12 adds with Neumaier's compensation, so a sum
/// matches Python's to the last bit.
pub fn py_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut c) = (0.0_f64, 0.0_f64);
    for x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            c += (total - t) + x;
        } else {
            c += (x - t) + total;
        }
        total = t;
    }
    if c != 0.0 && c.is_finite() {
        total += c;
    }
    total
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stat {
    pub count: i64,
    pub mean: f64,
    pub binary: bool,
    pub stddev: Option<f64>,
    /// The stddev is an upper bound (`conservative_stat`).
    pub conservative: bool,
}

impl Stat {
    pub fn new(count: i64, mean: f64, binary: bool, stddev: Option<f64>) -> Stat {
        Stat {
            count,
            mean,
            binary,
            stddev,
            conservative: false,
        }
    }
}

/// 95% Wilson score interval for k successes in n trials.
pub fn wilson_ci(k: f64, n: i64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let (n, z) = (n as f64, Z_95);
    let p = k / n;
    let denom = 1.0 + z * z / n;
    let center = (p + z * z / (2.0 * n)) / denom;
    let margin = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / denom;
    ((center - margin).max(0.0), (center + margin).min(1.0))
}

/// The exact Stat of continuous ratings given as (value, how many times it occurs), in order.
pub fn histogram_stat(counts: &[(f64, i64)]) -> Stat {
    let n: i64 = counts.iter().map(|(_, c)| c).sum();
    let mean = py_sum(counts.iter().map(|(v, c)| v * *c as f64)) / n as f64;
    if n < 2 {
        return Stat::new(n, mean, false, None);
    }
    let squares = py_sum(counts.iter().map(|(v, c)| *c as f64 * (v - mean).powf(2.0)));
    Stat::new(n, mean, false, Some((squares / (n - 1) as f64).sqrt()))
}

/// The Stat with the largest stddev ratings in [0, 1] with its mean can have.
pub fn conservative_stat(stat: &Stat) -> Stat {
    if stat.count < 2 {
        return Stat::new(stat.count, stat.mean, false, None);
    }
    let mean = stat.mean.clamp(0.0, 1.0);
    let variance = stat.count as f64 / (stat.count - 1) as f64 * mean * (1.0 - mean);
    Stat {
        count: stat.count,
        mean: stat.mean,
        binary: false,
        stddev: Some(variance.sqrt()),
        conservative: true,
    }
}

/// The Stat of observed ratings; without `binary`, ratings all 0 or 1 are binary.
pub fn ratings_stat(ratings: &[f64], binary: Option<bool>) -> Stat {
    let n = ratings.len() as i64;
    let mean = py_sum(ratings.iter().copied()) / n as f64;
    let binary = binary.unwrap_or_else(|| ratings.iter().all(|r| *r == 0.0 || *r == 1.0));
    if binary || n < 2 {
        return Stat::new(n, mean, binary, None);
    }
    let squares = py_sum(ratings.iter().map(|r| (r - mean).powf(2.0)));
    Stat::new(n, mean, false, Some((squares / (n - 1) as f64).sqrt()))
}

/// A 95% interval for the mean: Wilson for a binary Scorer, else the normal approximation.
pub fn mean_ci(stat: &Stat) -> (f64, f64) {
    if stat.binary {
        return wilson_ci(stat.mean * stat.count as f64, stat.count);
    }
    let margin = stat
        .stddev
        .map_or(0.0, |s| Z_95 * s / (stat.count as f64).sqrt());
    ((stat.mean - margin).max(0.0), (stat.mean + margin).min(1.0))
}

/// The Stat of several groups' ratings taken together, exact for the sample variance.
pub fn pool_stats(stats: &[Stat]) -> Stat {
    let n: i64 = stats.iter().map(|s| s.count).sum();
    let mean = py_sum(stats.iter().map(|s| s.count as f64 * s.mean)) / n as f64;
    let binary = stats.iter().all(|s| s.binary);
    if binary || n < 2 || stats.iter().any(|s| s.stddev.is_none() && s.count > 1) {
        return Stat::new(n, mean, binary, None);
    }
    let squares = py_sum(stats.iter().map(|s| {
        (s.count - 1) as f64 * s.stddev.unwrap_or(0.0).powf(2.0)
            + s.count as f64 * (s.mean - mean).powf(2.0)
    }));
    Stat {
        count: n,
        mean,
        binary: false,
        stddev: Some((squares / (n - 1) as f64).sqrt()),
        conservative: stats.iter().any(|s| s.conservative),
    }
}

/// Whether a difference interval lies wholly above or below 0.
pub fn excludes_zero(ci: Option<(f64, f64)>) -> bool {
    ci.is_some_and(|(lo, hi)| lo > 0.0 || hi < 0.0)
}

/// Python's `math.hypot(x, y)`, which CPython computes with lossless scaling, squaring, and
/// summing and a final correction (`vector_norm`), so it can differ from libm's in the last bit.
pub fn py_hypot(x: f64, y: f64) -> f64 {
    let (x, y) = (x.abs(), y.abs());
    let max = x.max(y);
    if max.is_infinite() {
        return max;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    let max_e = frexp_exponent(max);
    if max_e < -1023 {
        let tiny = f64::MIN_POSITIVE;
        return tiny * py_hypot(x / tiny, y / tiny);
    }
    let scale = f64::from_bits(((1023 - max_e) as u64) << 52);
    let (mut csum, mut frac1, mut frac2) = (1.0_f64, 0.0_f64, 0.0_f64);
    for value in [x, y] {
        let v = value * scale;
        let (hi, lo) = (v * v, v.mul_add(v, -(v * v)));
        let sum = csum + hi;
        frac2 += (csum - sum) + hi;
        csum = sum;
        frac1 += lo;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let (hi, lo) = (-h * h, (-h).mul_add(h, h * h));
    let sum = csum + hi;
    frac2 += (csum - sum) + hi;
    csum = sum;
    frac1 += lo;
    let correction = csum - 1.0 + (frac1 + frac2);
    h += correction / (2.0 * h);
    h / scale
}

/// The exponent C's `frexp` gives a positive finite value: `value = m * 2^e` with m in [0.5, 1).
fn frexp_exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent == 0 {
        return frexp_exponent(value * 2f64.powi(54)) - 54;
    }
    exponent - 1022
}

/// A 95% interval for `new.mean - prev.mean` (`difference_ci`): Newcombe for binary sides,
/// Welch otherwise; None when a continuous side lacks a stddev or two ratings.
pub fn difference_ci(new: &Stat, prev: &Stat) -> Option<(f64, f64)> {
    let delta = new.mean - prev.mean;
    if new.binary && prev.binary {
        let (new_lo, new_hi) = mean_ci(new);
        let (prev_lo, prev_hi) = mean_ci(prev);
        return Some((
            delta - py_hypot(new.mean - new_lo, prev_hi - prev.mean),
            delta + py_hypot(new_hi - new.mean, prev.mean - prev_lo),
        ));
    }
    let (Some(a), Some(b)) = (new.stddev, prev.stddev) else {
        return None;
    };
    if new.count.min(prev.count) < 2 {
        return None;
    }
    let se = (a.powf(2.0) / new.count as f64 + b.powf(2.0) / prev.count as f64).sqrt();
    Some((delta - Z_95 * se, delta + Z_95 * se))
}
