"""Python's answers for the read actions against the CES stand-in (`crates/ces-fake`), which
scripts/shadow compares with the Rust binary's. Prints one JSON object: each case's output (or
`{"error": message}`) and the requests the fake saw while computing it. Temporary: it goes with
the Python package.

    .venv/bin/python scripts/fake_parity.py <case> [args...]

Cases: sessions [--since S] [--until U] [--timezone Z] [--limit N]; session-estimates ID...;
trends; insights KIND. CES settings come from the environment, as the plugin reads them.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from weave_agent_signals import ces_commands
from weave_agent_signals.plugin import newrun, tools
from weave_agent_signals.routes.inspection import create_inspection_router


def client() -> TestClient:
    app = FastAPI()
    app.include_router(create_inspection_router(ces_commands.open_session))
    return TestClient(app)


def detail(response) -> dict:
    found = response.json().get("detail")
    if isinstance(found, dict):
        return {"error": found.get("message")}
    return {"error": str(found)}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="case", required=True)
    listed = sub.add_parser("sessions")
    listed.add_argument("--since")
    listed.add_argument("--until")
    listed.add_argument("--timezone")
    listed.add_argument("--limit", type=int, default=50)
    sizes = sub.add_parser("session-estimates")
    sizes.add_argument("ids", nargs="+")
    sub.add_parser("trends")
    insight = sub.add_parser("insights")
    insight.add_argument("kind")
    args = parser.parse_args()
    if args.case == "sessions":
        params = {
            "since": args.since,
            "until": args.until,
            "timezone": args.timezone,
            "limit": args.limit,
        }
        response = client().get("/api/sessions", params={k: v for k, v in params.items() if v})
        if response.status_code >= 400:
            out = detail(response)
        else:
            out = newrun.fit_sessions(response.json())
    elif args.case == "session-estimates":
        response = client().post("/api/sessions/estimates", json={"session_ids": args.ids})
        out = detail(response) if response.status_code >= 400 else response.json()
    elif args.case == "trends":
        response = client().get("/api/analyze")
        out = detail(response) if response.status_code >= 400 else response.json()
    else:
        command, tables = tools.insights_command(args.kind)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            command()
        out = {"output": printed.getvalue().strip(), "tables": tables}
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main()
