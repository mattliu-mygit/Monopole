"""The Rust port's stats golden (scripts/golden_stats.py) matches what `stats.py` gives now
(temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_stats_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_stats", ROOT / "scripts" / "golden_stats.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/stats-golden.json is stale; run scripts/golden_stats.py"
    )
