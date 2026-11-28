"""Write the data the Rust binary's `run` action needs from the Python models, which stay the
source until runs are ported: the shape of every model the run view validates through
(`RunResponse`: field order, defaults, and which fields are floats), the sliding-window
protocol manifest each judging plan shows, and each session rubric's prompt text.
`tests/plugin/test_run_data.py` fails when the files are stale; rerun this then.
Temporary: it goes with the Python package at the cutover.

    .venv/bin/python scripts/generate_run_data.py
"""

from __future__ import annotations

import collections.abc
import datetime
import enum
import json
import types
import typing
from pathlib import Path

from pydantic import BaseModel, RootModel
from pydantic_core import PydanticUndefined

from weave_agent_signals.catalogs import build_rubric_catalog
from weave_agent_signals.judges.rubrics import SESSION_RUBRICS
from weave_agent_signals.judges.sliding import sliding_protocol_contract_manifest
from weave_agent_signals.routes.models import RunResponse

ROOT = Path(__file__).resolve().parents[1]
SHAPES = ROOT / "crates" / "monopole" / "data" / "run-shapes.json"
PROTOCOL = ROOT / "crates" / "eval" / "data" / "sliding-protocol.json"
RUBRICS = ROOT / "crates" / "eval" / "data" / "session-rubrics.json"
_SEQUENCES = (list, tuple, collections.abc.Sequence)
_MAPPINGS = (dict, collections.abc.Mapping)


def shapes(root: type[BaseModel]) -> dict:
    """Each model as its fields in order: `[name, shape, has_default, default]`, where a shape
    is "str", "int", "float", "bool", "any", "excluded" (never printed), {"model": name},
    {"list": shape}, {"tuple": [...]}, {"dict": shape}, or {"union": [...], "null": bool}."""

    models: dict[str, list] = {}

    def default(field) -> list:
        if field.default is not PydanticUndefined:
            value = field.default
        elif field.default_factory is not None:
            value = field.default_factory()
        else:
            return [False, None]
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        elif isinstance(value, enum.Enum):
            value = value.value
        return [True, list(value) if isinstance(value, tuple) else value]

    def shape(annotation) -> object:
        origin, arguments = typing.get_origin(annotation), typing.get_args(annotation)
        if origin is typing.Annotated:
            return shape(arguments[0])
        if annotation is float:
            return "float"
        if annotation is int:
            return "int"
        if annotation is bool:
            return "bool"
        if annotation is str or (
            isinstance(annotation, type) and issubclass(annotation, enum.Enum)
        ):
            return "str"
        if annotation in (typing.Any, object, datetime.datetime) or origin is typing.Literal:
            return "any"
        if isinstance(annotation, type) and issubclass(annotation, RootModel):
            return shape(annotation.model_fields["root"].annotation)
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            name = annotation.__name__
            if name not in models:
                models[name] = []
                if annotation.model_config.get("extra") == "allow":
                    raise TypeError(f"{name} allows extra fields, which shapes don't describe")
                models[name] = [
                    [
                        field.serialization_alias or key,
                        "excluded" if field.exclude else shape(field.annotation),
                        *default(field),
                    ]
                    for key, field in annotation.model_fields.items()
                ]
            return {"model": name}
        if origin is tuple and not (len(arguments) == 2 and arguments[1] is Ellipsis):
            return {"tuple": [shape(argument) for argument in arguments]}
        if origin in _SEQUENCES:
            return {"list": shape(arguments[0])}
        if origin in _MAPPINGS:
            return {"dict": shape(arguments[1])}
        if origin in (typing.Union, types.UnionType):
            return {
                "union": [shape(argument) for argument in arguments if argument is not type(None)],
                "null": type(None) in arguments,
            }
        raise TypeError(f"no shape for {annotation!r}")

    return {"root": shape(root), "models": models}


def rubrics() -> dict:
    """Each session rubric's prompt text, the tags its Score carries below and at or above
    its threshold, and its catalog descriptor, which a pinned rubric
    must still equal."""

    catalog = build_rubric_catalog()
    return {
        rubric_id: {
            "description": rubric.description,
            "system_prompt": rubric.system_prompt,
            "criteria_text": rubric.criteria_text,
            "tags_on_low": rubric.tags_on_low,
            "tags_on_high": rubric.tags_on_high,
            "descriptor": catalog.rubric(rubric_id).model_dump(mode="json"),
        }
        for rubric_id, rubric in SESSION_RUBRICS.items()
    }


def files() -> dict[Path, str]:
    return {
        SHAPES: json.dumps(shapes(RunResponse), indent=1, ensure_ascii=False) + "\n",
        PROTOCOL: json.dumps(sliding_protocol_contract_manifest(), indent=1, ensure_ascii=False)
        + "\n",
        RUBRICS: json.dumps(rubrics(), indent=1, ensure_ascii=False) + "\n",
    }


if __name__ == "__main__":
    for path, text in files().items():
        path.write_text(text, encoding="utf-8")
        print(path.relative_to(ROOT))
