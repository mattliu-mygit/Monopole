"""The Rust port's reflection golden (scripts/golden_reflection.py) matches what reflection over
the real gepa loop gives now (temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_reflection_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_reflection", ROOT / "scripts" / "golden_reflection.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/monopole/tests/fixtures/reflection-golden.json is stale; "
        "run scripts/golden_reflection.py"
    )
