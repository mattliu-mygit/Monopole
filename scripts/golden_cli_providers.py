"""Write crates/eval/tests/fixtures/cli-providers-golden.json: what the claude, codex, and devin
CLIs receive from Python's confined CLI judge (`judges/cli_backend.py`) for a set of calls, and
what the judge makes of their answers and the transport events it emits. A stand-in CLI (crates/eval/tests/fixtures/fake-judge-cli)
records each call's argv, environment, working folder, stdin, prompt/schema/config files, and its
HOME's tree, from a parent environment holding secrets and proxies the child must not get. The
Rust port must give each CLI the same, temp paths masked. Every value is synthetic. Temporary: it
goes with the Python package at the cutover.

    .venv/bin/python scripts/golden_cli_providers.py
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "eval" / "tests" / "fixtures" / "cli-providers-golden.json"
FAKE = ROOT / "crates" / "eval" / "tests" / "fixtures" / "fake-judge-cli"

SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "note": {"type": "string", "description": "ünïcode — 日本"},
    },
    "required": ["score"],
    "additionalProperties": False,
}
EXAMPLES = [{"score": 0.5, "tags": ["a"], "note": "é"}]
SYSTEM = {"role": "system", "content": "You rate agent sessions.\nBe strict. 😀"}
USER = {"role": "user", "content": "Rate this turn:\n$ pytest -q\n12 passed"}


def answer(out: str = "", err: str = "", code: int = 0) -> dict:
    return {"out": out, "err": err, "code": code}


SCENARIOS = [
    {
        "name": "claude schema envelope",
        "provider": "claude",
        "model": "claude-opus-5",
        "messages": [SYSTEM, USER],
        "schema": True,
        "answers": [answer(json.dumps({"structured_output": {"score": 0.75, "tags": ["ok"]}}))],
    },
    {
        "name": "claude plain result text",
        "provider": "claude",
        "model": "claude-sonnet-5",
        "messages": [USER, {"role": "user", "content": "second"}],
        "schema": False,
        "answers": [answer(json.dumps({"result": 'Here: {"x": 1} then {"score": 2}'}))],
    },
    {
        "name": "claude schema missing structured output",
        "provider": "claude",
        "model": "claude-opus-5",
        "messages": [SYSTEM, USER],
        "schema": True,
        "answers": [answer('{"result": "no structure"}')],
    },
    {
        "name": "codex schema file and prose",
        "provider": "codex",
        "model": "gpt-5.5",
        "messages": [SYSTEM, USER],
        "schema": True,
        "answers": [answer('{"score": 1, "tags": []}')],
    },
    {
        "name": "codex plain fenced",
        "provider": "codex",
        "model": "gpt-5.5",
        "messages": [USER],
        "schema": False,
        "answers": [answer('thinking {not json}\n```json\n{"score": 0.25}\n```\ndone')],
    },
    {
        "name": "codex rejects schema then answers plain",
        "provider": "codex",
        "model": "gpt-5.5",
        "messages": [SYSTEM, USER],
        "schema": True,
        "answers": [
            answer(err="error: unknown option '--output-schema'", code=2),
            answer('{"score": 0.5}'),
        ],
    },
    {
        "name": "codex failure with provider envelope, prompt echo dropped",
        "provider": "codex",
        "model": "gpt-5.5",
        "messages": [USER],
        "schema": False,
        "answers": [
            answer(
                out="Rate this turn:\n$ pytest -q\n12 passed",
                err='{"status": 401, "error": {"code": "unauthorized", "message": '
                '"bad token=abc123 here"}}',
                code=1,
            )
        ],
    },
    {
        "name": "devin fenced schema answer and session cleanup",
        "provider": "devin",
        "model": "claude-opus-5",
        "messages": [SYSTEM, USER],
        "schema": True,
        "answers": [answer('```json\n{"score": 0.9}\n```\n')],
    },
    {
        "name": "devin retries a rate limit",
        "provider": "devin",
        "model": "claude-opus-5",
        "messages": [USER],
        "schema": False,
        "answers": [
            answer(err="Error: rate limit reached (429)", code=1),
            answer('{"score": 0.1, "why": "x"}'),
        ],
    },
    {
        "name": "claude structured output retries exhausted",
        "provider": "claude",
        "model": "claude-opus-5",
        "messages": [USER],
        "schema": True,
        "answers": [
            answer(
                '{"is_error": true, "subtype": "error_max_structured_output_retries", '
                '"result": "x"}',
                code=1,
            )
        ]
        * 3,
    },
]


def source_env(tmp: str, home: str, bin_dir: str) -> dict[str, str]:
    return {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": home,
        "USER": "judge",
        "LANG": "en_US.UTF-8",
        "TMPDIR": tmp,
        "SHELL": "/bin/zsh",
        "LC_ALL": "",
        "OPENAI_API_KEY": "sk-secret",
        "ANTHROPIC_API_KEY": "secret",
        "WANDB_API_KEY": "wandb-secret",
        "HTTPS_PROXY": "http://proxy:8080",
        "CLAUDE_CONFIG_DIR": f"{home}/claude-config",
    }


def setup(tmp: Path, scenario: dict) -> tuple[Path, Path]:
    """A home with stored logins and a bin folder of stand-in CLIs with the scenario's answers."""
    home, bin_dir = tmp / "home", tmp / "bin"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "auth.json").write_text('{"token": "codex"}')
    (home / ".local" / "share" / "devin").mkdir(parents=True)
    (home / ".local" / "share" / "devin" / "credentials.toml").write_text("token = 'devin'\n")
    (bin_dir / "answers").mkdir(parents=True)
    for name in ("claude", "codex", "devin"):
        shutil.copy(FAKE, bin_dir / name)
        (bin_dir / name).chmod(0o755)
    for index, found in enumerate(scenario["answers"], 1):
        (bin_dir / "answers" / f"{index}.out").write_text(found["out"])
        (bin_dir / "answers" / f"{index}.err").write_text(found["err"])
        (bin_dir / "answers" / f"{index}.code").write_text(str(found["code"]))
    return home, bin_dir


def mask(text: str, tmp: Path) -> str:
    for root in sorted({str(tmp.resolve()), str(tmp)}, key=len, reverse=True):
        text = text.replace(root, "<TMP>")
    text = re.sub(r"prompt-[A-Za-z0-9_]+\.", "prompt-X.", text)
    return re.sub(r"\.judge-output-schema-[A-Za-z0-9_]+", ".judge-output-schema-X", text)


def dumps(bin_dir: Path, tmp: Path) -> list[dict]:
    calls = []
    root = bin_dir / "dump"
    for number in sorted((int(p.name) for p in root.iterdir()), key=int):
        folder = root / str(number)
        call = {}
        for part in ("name", "argv", "env", "cwd", "stdin", "prompt", "schema", "config", "home"):
            path = folder / part
            if path.exists():
                call[part] = mask(path.read_text(encoding="utf-8"), tmp)
        call["argv"] = call["argv"].split("\0")[:-1]
        # The shell adds its own bookkeeping variables; the rest is what the judge passed.
        call["env"] = [
            line
            for line in call["env"].splitlines()
            if not line.startswith(("_=", "SHLVL=", "PWD=", "OLDPWD="))
        ]
        call["links"] = mask((folder / "links").read_text(encoding="utf-8"), tmp)
        calls.append(call)
    return calls


def run(scenario: dict) -> dict:
    saved = dict(os.environ)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        home, bin_dir = setup(tmp, scenario)
        os.environ.clear()
        os.environ.update(source_env(str(tmp), str(home), str(bin_dir)))
        try:
            from weave_agent_signals.judges import cli_backend, inference

            cli_backend = importlib.reload(cli_backend)
            cli_backend.RETRY_BASE_DELAY = 0.0
            client = cli_backend.CliJudgeClient(scenario["provider"], timeout=30)
            events: list[dict] = []
            client.set_activity(events.append)
            schema = (
                inference.JsonSchemaSpec("judge", SCHEMA, tuple(EXAMPLES))
                if scenario["schema"]
                else None
            )
            try:
                parsed, response = client.chat_json(
                    model=scenario["model"],
                    messages=scenario["messages"],
                    response_schema=schema,
                )
                result = {
                    "parsed": parsed,
                    "content": response.content,
                    "output_mode": response.output_mode,
                    "schema_name": response.schema_name,
                    "schema_fallback_reason": response.schema_fallback_reason,
                    "transport_request_count": response.transport_request_count,
                    "raw_output_digest": response.raw_output_digest,
                }
            except RuntimeError as error:
                result = {
                    "error": str(error),
                    "provider_issue": {
                        key: getattr(error, f"_{key}")
                        for key in (
                            "provider_status",
                            "provider_error_code",
                            "provider_error_message",
                        )
                        if hasattr(error, f"_{key}")
                    },
                    "transport_request_count": getattr(error, "_transport_request_count", None),
                }
            left = sorted(
                mask(str(p.relative_to(tmp)), tmp)
                for p in tmp.rglob("*")
                if "dump" not in p.parts and "answers" not in p.parts
            )
            # Elapsed time is the only part of an event that varies between runs.
            for event in events:
                event.pop("elapsed_seconds")
                event["message"] = re.sub(r"after \d+\.\ds", "after Ns", event["message"])
            return {
                **scenario,
                "result": result,
                "events": events,
                "calls": dumps(bin_dir, tmp),
                "left": left,
            }
        finally:
            os.environ.clear()
            os.environ.update(saved)


def text() -> str:
    golden = {"schema": SCHEMA, "examples": EXAMPLES, "scenarios": [run(s) for s in SCENARIOS]}
    return json.dumps(golden, ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    OUT.write_text(text(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
