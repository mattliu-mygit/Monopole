"""Write crates/eval/tests/fixtures/difflib-golden.json: `difflib.unified_diff` over
`splitlines(keepends=True)` of seeded random texts, which the Rust port must print byte for byte.

    python3 scripts/golden_difflib.py
"""

from __future__ import annotations

import difflib
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "crates" / "eval" / "tests" / "fixtures"
OUT = OUT / "difflib-golden.json"
ENDINGS = ["\n", "\n", "\n", "\r\n", "\r", "\x0c", "\u2028", "\x85"]


def text(rng: random.Random, vocabulary: list[str], lines: int) -> str:
    parts = [rng.choice(vocabulary) + rng.choice(ENDINGS) for _ in range(lines)]
    value = "".join(parts)
    if value and rng.random() < 0.3:
        value = value.rstrip("\n\r\x0c\u2028\x85")
    return value


def mutate(rng: random.Random, value: str, vocabulary: list[str]) -> str:
    lines = value.splitlines(keepends=True)
    for _ in range(rng.randint(0, 6)):
        kind = rng.random()
        index = rng.randint(0, len(lines))
        if kind < 0.4:
            lines.insert(index, rng.choice(vocabulary) + "\n")
        elif kind < 0.7 and lines:
            del lines[min(index, len(lines) - 1)]
        elif lines:
            lines[min(index, len(lines) - 1)] = rng.choice(vocabulary) + "\n"
    return "".join(lines)


def cases() -> list[dict]:
    rng = random.Random(7)
    found = []
    fixed = [
        ("", ""),
        ("", "one\n"),
        ("one\n", ""),
        ("a\nb\nc\n", "a\nb\nc\n"),
        ("a\nb", "a\nc"),
        ("same\n" * 300, "same\n" * 150 + "new\n" + "same\n" * 150),
        ("".join(f"line {i}\n" for i in range(40)), "".join(f"line {i}\n" for i in range(40) if i % 9)),
    ]
    for a, b in fixed:
        found.append({"a": a, "b": b, "from": "file:a", "to": "file:a"})
    for index in range(200):
        size = rng.choice([3, 8, 30, 120, 260])
        vocabulary = [f"w{i}" for i in range(rng.choice([2, 5, 20, 400]))]
        a = text(rng, vocabulary, rng.randint(0, size))
        b = mutate(rng, a, vocabulary) if rng.random() < 0.8 else text(rng, vocabulary, size)
        create = rng.random() < 0.1
        found.append(
            {
                "a": "" if create else a,
                "b": b,
                "from": "/dev/null" if create else f"skills:s{index}/SKILL.md",
                "to": f"skills:s{index}/SKILL.md",
            }
        )
    for case in found:
        case["diff"] = "".join(
            difflib.unified_diff(
                case["a"].splitlines(keepends=True),
                case["b"].splitlines(keepends=True),
                fromfile=case["from"],
                tofile=case["to"],
            )
        )
    return found


if __name__ == "__main__":
    OUT.write_text(json.dumps({"cases": cases()}, indent=0) + "\n", encoding="utf-8")
