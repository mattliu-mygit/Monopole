"""Write crates/eval/tests/fixtures/digest-golden.json: `coaching_digest(feedback)` without
stats (reflection's digest) over seeded random Score records, which the Rust port must print
byte for byte.

    .venv/bin/python scripts/golden_digest.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from weave_agent_signals.patterns import coaching_digest

OUT = Path(__file__).resolve().parents[1] / "crates/eval/tests/fixtures/digest-golden.json"
DETERMINISTIC = ["outcome.tests_passed", "outcome.build_passed", "efficiency", "implicit.retries"]


def record(rng: random.Random, index: int) -> dict:
    day = rng.randint(1, 28)
    judge = rng.random() < 0.4
    scorer = rng.choice(["judge.verification", "judge.tool_choice"]) if judge else rng.choice(DETERMINISTIC)
    binary = scorer.startswith("outcome.")
    rating = float(rng.randint(0, 1)) if binary else round(rng.random(), rng.choice([1, 2, 6]))
    details = {
        "config_version": rng.choice(["cfg-a", "cfg-b", None, ""]),
        "turn_started_at": rng.choice([f"2026-11-{day:02d}T{rng.randint(0, 23):02d}:00:00Z", f"2026-11-{day:02d}T10:00:00+05:00", None]),
    }
    if judge:
        details.update({
            "evaluation_unit": "session", "review_status": rng.choice(["complete", "complete", "degraded"]),
            "rubric_version": "3", "rubric_threshold": rng.choice([0.7, 1, 0.65]),
            "panel_contract_version": "1",
            "requested_judge_models": rng.choice([["gpt-5"], ["gpt-5", "claude-sonnet-5"]]),
        })
        details["panel_size"] = len(details["requested_judge_models"])
    return {
        "id": f"s{index}", "target_id": f"t{rng.randint(0, 12)}",
        "feedback_type": "weave_agent_signals." + scorer,
        "payload": {"rating": rating if rng.random() > 0.05 else "x", "tags": rng.sample(["slow", "retry", "ok", "pass"], rng.randint(0, 2)),
                    "granularity": "session" if judge else "turn", "details": details},
    }


def main() -> None:
    cases = []
    for seed in range(40):
        rng = random.Random(seed)
        records = [record(rng, i) for i in range(rng.choice([0, 3, 20, 80]))]
        cases.append({"records": records, "digest": coaching_digest(records)})
    OUT.write_text(json.dumps(cases, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
