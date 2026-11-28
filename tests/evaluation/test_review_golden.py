"""The Rust port's session-review golden (scripts/golden_review.py) matches what a session review
gives now (temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_review_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_review", ROOT / "scripts" / "golden_review.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/review-golden.json is stale; run scripts/golden_review.py"
    )
