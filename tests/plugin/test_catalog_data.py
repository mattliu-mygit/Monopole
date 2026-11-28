"""The Rust binary's catalog data and goldens match the Python catalogs (temporary, until the
data file becomes the source at the cutover)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_catalog_data_and_goldens_are_current():
    spec = importlib.util.spec_from_file_location(
        "generate_catalog_data", ROOT / "scripts" / "generate_catalog_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path, text in module.files().items():
        assert path.read_text(encoding="utf-8") == text, (
            f"{path.relative_to(ROOT)} is stale; run scripts/generate_catalog_data.py"
        )
