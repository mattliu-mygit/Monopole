"""Write the model and rubric catalogs' data for the Rust binary, and goldens of the `catalog`
action's output, from the Python catalogs (`catalogs.py`), which stay the source until judging is
ported. `tests/plugin/test_catalog_data.py` fails when the files are stale; rerun this then.
Temporary: it goes with the Python package at the cutover, when the data file becomes the source.

    .venv/bin/python scripts/generate_catalog_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

from weave_agent_signals import catalogs
from weave_agent_signals.routes.models import ModelCatalogResponse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates" / "monopole" / "data" / "catalog.json"
GOLDEN = ROOT / "crates" / "monopole" / "tests" / "fixtures" / "catalog-golden.json"
# Which local CLIs are installed, for each golden: all, none, and only Claude.
INSTALLED = {"all": None, "none": (), "claude": ("claude",)}


def data() -> dict:
    return {
        "model_schema_version": catalogs.MODEL_CATALOG_SCHEMA_VERSION,
        "rubric_schema_version": catalogs.RUBRIC_CATALOG_SCHEMA_VERSION,
        "judging_context": catalogs.DEFAULT_JUDGING_CONTEXT_POLICY.model_dump(mode="json"),
        "models": [model.model_dump(mode="json") for model in catalogs._MODEL_DESCRIPTORS],
        "local_executables": dict(catalogs._LOCAL_MODEL_EXECUTABLES),
        "judge_preferences": list(catalogs._JUDGE_PREFERENCES),
        "evaluator_preferences": list(catalogs._EVALUATOR_PREFERENCES),
        "proposal_preferences": list(catalogs._PROPOSAL_PREFERENCES),
        "rubrics": [
            rubric.model_dump(mode="json") for rubric in catalogs.build_rubric_catalog().rubrics
        ],
    }


def catalog_action(installed: tuple[str, ...] | None) -> dict:
    """What `bin/monopole catalog` prints, as the server's catalog routes answer it."""

    def which(executable: str) -> str | None:
        return f"/bin/{executable}" if installed is None or executable in installed else None

    models = catalogs.build_model_catalog(which).model_dump(mode="json")
    return {
        "format": 1,
        "models": ModelCatalogResponse.model_validate(models).model_dump(mode="json"),
        "rubrics": catalogs.build_rubric_catalog().model_dump(mode="json"),
    }


def files() -> dict[Path, str]:
    goldens = {name: catalog_action(installed) for name, installed in INSTALLED.items()}
    return {
        DATA: json.dumps(data(), indent=2, ensure_ascii=False) + "\n",
        GOLDEN: json.dumps(goldens, indent=2, ensure_ascii=False) + "\n",
    }


if __name__ == "__main__":
    for path, text in files().items():
        path.write_text(text, encoding="utf-8")
        print(path.relative_to(ROOT))
