"""Write crates/eval/tests/fixtures/patterns-golden.json: the query-based analysis (`patterns.py`:
trends and short history from day Stats, config regressions, judge agreement, segment and
subagent gaps, summaries and the A/B leaderboard, session success) on seeded random inputs,
which the Rust port must reproduce exactly. Temporary: it goes with the Python package.

    .venv/bin/python scripts/golden_patterns.py
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from weave_agent_signals.patterns import (
    ConfigStats,
    agreement,
    config_regressions,
    segment_gaps,
    session_success,
    short_history,
    stat_leaderboard,
    stat_summaries,
    subagent_gaps,
    trends,
)
from weave_agent_signals.stats import Stat

OUT = Path(__file__).resolve().parents[1] / "crates/eval/tests/fixtures/patterns-golden.json"
SCORERS = [
    "efficiency",
    "outcome.test",
    "implicit.completion",
    "judge.verification.panel-aaaa000001",
    "judge.verification.panel-bbbb000002",
]
BINARY = {"outcome.test", "implicit.completion"}


def random_stat(rng: random.Random, scorer: str) -> Stat:
    count = rng.choice([1, 2, 3, 5, 8, 12, 30])
    if scorer in BINARY:
        return Stat(count, rng.randint(0, count) / count, True)
    mean = round(rng.random(), rng.choice([2, 3, 6]))
    stddev = None if count < 2 else rng.choice([None, round(rng.random() / 3, 4)])
    return Stat(count, mean, False, stddev, rng.random() < 0.15)


def stat_json(stat: Stat) -> list:
    return [stat.count, stat.mean, stat.binary, stat.stddev, stat.conservative]


def days(rng: random.Random, scorer: str) -> dict[date, Stat]:
    latest = date(2026, 11, 20)
    span = rng.choice([1, 5, 9, 14, 20])
    return {
        latest - timedelta(days=offset): random_stat(rng, scorer)
        for offset in sorted(rng.sample(range(span), rng.randint(1, min(span, 8))))
    }


def case(rng: random.Random) -> dict:
    configs = rng.sample(["cfg-a", "cfg-b", "cfg-c", "unknown"], rng.randint(1, 4))
    by_config = {
        config: {
            scorer: random_stat(rng, scorer)
            for scorer in rng.sample(SCORERS, rng.randint(1, len(SCORERS)))
        }
        for config in configs
    }
    targets = {config: rng.randint(1, 40) for config in configs}
    session_days = {s: days(rng, s) for s in rng.sample(SCORERS, rng.randint(0, 3))}
    turn_days = {s: days(rng, s) for s in rng.sample(SCORERS, rng.randint(0, 3))}
    stats = ConfigStats(by_config, targets, days=session_days, turn_days=turn_days)
    base = datetime(2026, 11, 1, tzinfo=timezone.utc)
    latest = {
        config: base + timedelta(hours=rng.choice([1, 2, 2, 5, 9]))
        for config in configs
        if rng.random() < 0.9
    }
    judge = rng.choice(SCORERS[3:])
    reference = rng.choice(["outcome.session_tests_passed", "implicit.completion", SCORERS[4]])
    anchors = [0.0, 0.25, 0.5, 0.75, 1.0, 0.625]
    joint = {}
    for _ in range(rng.randint(0, 8)):
        ref = rng.choice([True, False, 0.0, 1.0, 0.75, 0.25])
        joint[(ref, rng.choice(anchors))] = rng.randint(1, 9)
    segments = {
        (config, rng.choice(["repo-a", "repo-b", "repo-c", None, 3])): {
            scorer: random_stat(rng, scorer) for scorer in rng.sample(SCORERS, 2)
        }
        for config in configs
        for _ in range(rng.randint(1, 3))
    }
    for value in segments.values():
        for scorer, stat in list(value.items()):
            if rng.random() < 0.5:
                value[scorer] = Stat(stat.count + 10, stat.mean, stat.binary, stat.stddev)
    by_depth = {
        depth: {scorer: random_stat(rng, scorer) for scorer in rng.sample(SCORERS[:3], 2)}
        for depth in sorted(rng.sample([0, 1, 2], rng.randint(1, 3)))
    }
    groups = {
        value: (rng.randint(0, 9), {"measure.tokens": random_stat(rng, "efficiency")})
        for value in rng.sample([True, False, None], rng.randint(1, 3))
    }
    summaries = stat_summaries(stats)
    return {
        "input": {
            "by_config": {c: {s: stat_json(v) for s, v in m.items()} for c, m in by_config.items()},
            "targets": targets,
            "days": {s: {d.isoformat(): stat_json(v) for d, v in m.items()} for s, m in session_days.items()},
            "turn_days": {s: {d.isoformat(): stat_json(v) for d, v in m.items()} for s, m in turn_days.items()},
            "latest": {c: t.isoformat() for c, t in latest.items()},
            "judge": judge,
            "reference": reference,
            "joint": [[r, j, n] for (r, j), n in joint.items()],
            "segments": [[c, v, {s: stat_json(x) for s, x in m.items()}] for (c, v), m in segments.items()],
            "by_depth": [[d, {s: stat_json(x) for s, x in m.items()}] for d, m in by_depth.items()],
            "groups": [[v, n, {s: stat_json(x) for s, x in m.items()}] for v, (n, m) in groups.items()],
        },
        "trends": trends([], stats),
        "short_history": short_history(stats),
        "config_regressions": [
            {**r, "difference_ci": list(r["difference_ci"]) if r["difference_ci"] else None}
            for r in config_regressions(stats, latest)
        ],
        "agreement": (lambda a: {
            "count": a.count,
            "agree": a.agree,
            "passing": stat_json(a.passing) if a.passing else None,
            "failing": stat_json(a.failing) if a.failing else None,
            "ci": list(a.ci),
            "gap_ci": list(a.gap_ci) if a.gap_ci else None,
        })(agreement(judge, reference, joint)),
        "segment_gaps": [
            {**g, "difference_ci": list(g["difference_ci"]) if g["difference_ci"] else None}
            for g in segment_gaps(segments)
        ],
        "subagent_gaps": [
            {**g, "difference_ci": list(g["difference_ci"]) if g["difference_ci"] else None}
            for g in subagent_gaps(by_depth)
        ],
        "summaries": {
            s: {**asdict(v), "ci": list(v.ci), "pass_rate": v.pass_rate, "confident": v.confident}
            for s, v in summaries.items()
        },
        "leaderboard": [
            {
                "config_version": r.config_version,
                "evaluated_target_count": r.evaluated_target_count,
                "scores": {s: [v.count, v.mean, list(v.ci), v.conservative] for s, v in r.scores.items()},
            }
            for r in stat_leaderboard(stats)
        ],
        "success": (lambda s: {
            "passed": s.passed,
            "failed": s.failed,
            "untested": s.untested,
            "rate": s.rate,
            "ci": list(s.ci),
            "per_tokens": s.per_success("measure.tokens"),
        })(session_success(groups)),
    }


def main() -> None:
    rng = random.Random(11)
    cases = [case(rng) for _ in range(250)]
    OUT.write_text(json.dumps(cases, indent=None, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
