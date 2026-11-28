"""The Rust port's sessions golden (scripts/golden_sessions.py) matches what the Python session
rebuild, rendering, and token counting give now (temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_sessions_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_sessions", ROOT / "scripts" / "golden_sessions.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/sessions-golden.json is stale; run scripts/golden_sessions.py"
    )
