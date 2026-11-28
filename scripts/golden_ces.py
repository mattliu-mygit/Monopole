"""Write crates/ces/tests/fixtures/golden.json: canonical JSON text, content digests, and
Idempotency-Keys as the Python code computes them, which the Rust port must reproduce byte for
byte. Every value is synthetic. Temporary: it goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_ces.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from weave_agent_signals.ces_client import content_digest

OUT = Path(__file__).resolve().parents[1] / "crates" / "ces" / "tests" / "fixtures" / "golden.json"

FLOATS = [
    0.0,
    -0.0,
    1.0,
    0.1,
    0.5,
    1 / 3,
    2 / 3,
    1e-5,
    1e-4,
    0.0001234,
    1e15,
    1e16,
    1.5e16,
    123456789.123,
    9007199254740993.0,
    1e300,
    5e-324,
    2.2250738585072014e-308,
    0.875,
    100.0,
    1e22,
    12345678901234567890.0,
    -42.25,
    3.141592653589793,
]
STRINGS = [
    "",
    "plain",
    'quote " backslash \\ slash /',
    "new\nline\ttab\rret\bbs\ffeed",
    "\x00\x01\x1f\x7f",
    "é ü ß",
    "中文",
    "😀 emoji",
    "\ud7ff\ue000\uffff",
    "𝄞 clef",
]


def _random_value(rng: random.Random, depth: int):
    kind = rng.choice(
        ["int", "float", "str", "bool", "null", "list", "dict"]
        if depth < 3
        else ["int", "float", "str", "bool", "null"]
    )
    if kind == "int":
        return rng.choice([0, 1, -1, 7, 2**31, -(2**53), 2**63 - 1, rng.randint(-(10**6), 10**6)])
    if kind == "float":
        return rng.choice(
            FLOATS + [rng.uniform(-1e6, 1e6), rng.random() * 10 ** rng.randint(-12, 20)]
        )
    if kind == "str":
        return rng.choice(STRINGS + ["".join(chr(rng.randint(32, 0x2FFF)) for _ in range(5))])
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "list":
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {
        rng.choice(STRINGS + ["k", "Z", "a", "é"]) + str(i): _random_value(rng, depth + 1)
        for i in range(rng.randint(0, 4))
    }


def main() -> None:
    rng = random.Random(20261128)
    values = [*FLOATS, *STRINGS, {"b": 1, "a": 2, "B": 3}, [1, 1.0, True, None]]
    values += [_random_value(rng, 0) for _ in range(300)]
    canonical = [
        {
            # Insertion order and non-ASCII text as written, so the Rust side sorts and escapes.
            "input": json.dumps(value, ensure_ascii=False),
            "canonical": json.dumps(value, sort_keys=True, separators=(",", ":")),
            "digest": content_digest(value),
        }
        for value in values
    ]
    scores = [
        {
            "scorer_id": "s-1",
            "scorer_version_id": "v-1",
            "target": {"case_id": "c-1"},
            "value": 0.75,
        },
        {
            "scorer_id": "s-2",
            "scorer_version_id": "v-2",
            "target": {"case_id": "c-1"},
            "value": {
                "reason": "ran tests ✓",
                "tags": ["outcome.test"],
                "scored_at": "2026-11-28 12:00:00+00:00",
            },
        },
    ]
    query = {
        "name": "config-stats",
        "definition": {"group_by": ["i.config_version"], "aggregations": [{"op": "mean"}]},
    }
    keys = {
        # As CesClient.write_scores, ces_queries._create, and the catalog creates build them.
        "score": {
            "pass_id": "pass-1",
            "target_kind": "case",
            "target_id": "c-1",
            "scores": scores,
            "key": f"score-v2:pass-1:case:c-1:{content_digest({'scores': scores})}",
        },
        "query": {
            "evaluation_id": "ev-1",
            "body": query,
            "key": f"monopole-query-v1:ev-1:{content_digest(query)}",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"canonical": canonical, "keys": keys}, indent=1, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
