"""Generate or check page/src/shared/api.gen.ts, the TypeScript types of the JSON the plugin's
actions print, from the pydantic models that print it.

    .venv/bin/python scripts/generate_page_types.py [--check]

The models' JSON schemas go into an OpenAPI document with no paths, which openapi-typescript (a
dev dependency of page/) turns into `components["schemas"][...]` types.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from pydantic.json_schema import models_json_schema

from weave_agent_signals.routes.models import (
    AnalysisResponse,
    ModelCatalogResponse,
    RunResponse,
    SessionEstimatesResponse,
)
from weave_agent_signals.run_config import RubricCatalog, RunConfig

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "page"
GENERATED = PAGE / "src" / "shared" / "api.gen.ts"
# `run`, `catalog`, `trends`, and `session-estimates` print these; create-run takes a RunConfig.
MODELS = (
    RunResponse,
    ModelCatalogResponse,
    RubricCatalog,
    RunConfig,
    AnalysisResponse,
    SessionEstimatesResponse,
)


def _generate(output: Path) -> None:
    _, schema = models_json_schema(
        [(model, "validation") for model in MODELS],
        ref_template="#/components/schemas/{model}",
    )
    # openapi-typescript makes a field with a default required, since an action always prints
    # it; a field whose default is null stays optional, as the page's fixtures leave it out.
    for definition in schema["$defs"].values():
        for field in definition.get("properties", {}).values():
            if "default" in field and field["default"] is None:
                del field["default"]
    document = {
        "openapi": "3.1.0",
        "info": {"title": "Monopole plugin actions", "version": "1"},
        "paths": {},
        "components": {"schemas": schema["$defs"]},
    }
    with tempfile.TemporaryDirectory(prefix="monopole-types-") as temporary:
        source = Path(temporary) / "schema.json"
        source.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        subprocess.run(
            [
                str(PAGE / "node_modules" / ".bin" / "openapi-typescript"),
                str(source),
                "-o",
                str(output),
            ],
            check=True,
            cwd=PAGE,
            capture_output=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        _generate(GENERATED)
        return
    with tempfile.TemporaryDirectory(prefix="monopole-types-") as temporary:
        fresh = Path(temporary) / "api.gen.ts"
        _generate(fresh)
        if not GENERATED.exists() or fresh.read_bytes() != GENERATED.read_bytes():
            raise SystemExit(f"{GENERATED.relative_to(ROOT)} is stale; run {Path(__file__).name}")


if __name__ == "__main__":
    main()
