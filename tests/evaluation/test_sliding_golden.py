"""The Rust port's sliding golden (scripts/golden_sliding.py) matches the prompts, schemas,
request identities, and parser results sliding judging gives now (temporary, until the
cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_sliding_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_sliding", ROOT / "scripts" / "golden_sliding.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/sliding-golden.json is stale; run scripts/golden_sliding.py"
    )
