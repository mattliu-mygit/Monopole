"""The Rust port's HTTP judge-client golden (scripts/golden_http_inference.py) matches what
the Python client does now (temporary, until the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_sliding_golden_is_current():
    spec = importlib.util.spec_from_file_location(
        "golden_http_inference", ROOT / "scripts" / "golden_http_inference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.text(), (
        "crates/eval/tests/fixtures/http-inference-golden.json is stale; "
        "run scripts/golden_http_inference.py"
    )
