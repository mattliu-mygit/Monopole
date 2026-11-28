"""The Rust port's windows golden (scripts/golden_windows.py) matches what the window
planning gives now (temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_windows_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_windows", ROOT / "scripts" / "golden_windows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/windows-golden.json is stale; run scripts/golden_windows.py"
    )
