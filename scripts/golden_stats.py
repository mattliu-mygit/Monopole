"""Write crates/eval/tests/fixtures/stats-golden.json: interval statistics (`stats.py`) and
Python's float `sum` on seeded random inputs, which the Rust port must reproduce bit for bit.
Temporary: it goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_stats.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from weave_agent_signals.stats import (
    Stat,
    difference_ci,
    histogram_stat,
    mean_ci,
    pool_stats,
    ratings_stat,
    wilson_ci,
)

OUT = Path(__file__).resolve().parents[1] / "crates" / "eval" / "tests" / "fixtures"
OUT = OUT / "stats-golden.json"


def stat(value: Stat) -> list:
    return [value.count, value.mean, value.binary, value.stddev, value.conservative]


def text() -> str:
    rng = random.Random(7)
    cases = []
    for _ in range(300):
        n = rng.randint(1, 60)
        ratings = [round(rng.random(), rng.choice([1, 2, 3, 4])) for _ in range(n)]
        binary = [float(rng.random() < 0.4) for _ in range(rng.randint(1, 60))]
        stats = [
            Stat(rng.randint(1, 30), rng.random(), False, rng.choice([None, rng.random() / 2]))
            for _ in range(rng.randint(1, 5))
        ]
        a, b = ratings_stat(ratings), ratings_stat(binary)
        histogram = {}
        for value in ratings:
            histogram[value] = histogram.get(value, 0) + 1
        k = rng.randint(0, n)
        cases.append(
            {
                "ratings": ratings,
                "binary": binary,
                "stats": [stat(s) for s in stats],
                "k": k,
                "n": n,
                "sum": sum(ratings),
                "ratings_stat": stat(a),
                "binary_stat": stat(b),
                "histogram": stat(histogram_stat(histogram)),
                "pool": stat(pool_stats(stats)),
                "wilson": list(wilson_ci(k, n)),
                "mean_ci": list(mean_ci(a)),
                "binary_mean_ci": list(mean_ci(b)),
                "difference": difference_ci(a, ratings_stat(ratings[::-1] + [0.5])),
                "binary_difference": difference_ci(b, ratings_stat(binary[1:] + [1.0])),
            }
        )
    return json.dumps(cases, indent=0) + "\n"


if __name__ == "__main__":
    OUT.write_text(text(), encoding="utf-8")
