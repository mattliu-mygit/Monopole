"""The Rust binary's run-view data and goldens match the Python models and `run` action
(temporary, until the Python package goes at the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script", ["generate_run_data", "generate_run_goldens"])
def test_the_rust_run_view_data_and_goldens_are_current(script):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path, text in module.files().items():
        assert path.read_text(encoding="utf-8") == text, (
            f"{path.relative_to(ROOT)} is stale; run scripts/{script}.py"
        )
