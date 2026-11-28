"""The Rust port's netrc golden (scripts/golden_netrc.py) matches what Python's netrc module and
set-key's edit give now (temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_netrc_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_netrc", ROOT / "scripts" / "golden_netrc.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/ces/tests/fixtures/netrc-golden.json is stale; run scripts/golden_netrc.py"
    )
