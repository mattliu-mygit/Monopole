"""The Rust port's scorers golden (scripts/golden_scorers.py) matches what the scorers gives now
(temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_scorers_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_scorers", ROOT / "scripts" / "golden_scorers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/scorers-golden.json is stale; run scripts/golden_scorers.py"
    )
