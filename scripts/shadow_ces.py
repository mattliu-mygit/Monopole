"""Temporary, for the Rust port (deleted with Python in phase 9): runs CES-reading actions
through Python (scripts/fake_parity.py) and the Rust binary, each against its own fresh CES
stand-in (`crates/ces-fake`) serving the same Dataset, and compares their output and the
requests each sent. The Rust side runs twice: the first run sets the catalog up, as Python does
on every call, and must send exactly Python's requests; the second reuses the kept catalog and
must send them less the setup's creates and selections. The actions that write or alert
(score, backfill, monitor) confirm first: each side runs `--print`, then `--expect` with the
fingerprint it printed, and both write under one fixed pass ID (WEAVE_AGENT_SIGNALS_PASS_ID), so
their Score writes must match in body and Idempotency-Key; score and backfill run once, since
a second run would find the first run's Scores.

    .venv/bin/python scripts/shadow_ces.py [--dataset F] [--binary B] -- <action args> [-- ...]

Exits 1 when any case differs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "target" / "debug" / "ces-fake"


class Fake:
    def __init__(self, dataset: Path, log: Path, port: int = 0):
        self.process = subprocess.Popen(
            [str(FAKE), str(dataset), "--log", str(log), "--port", str(port)],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.url = self.process.stdout.readline().strip()
        self.log = log

    def requests(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines() if line]

    def close(self) -> None:
        self.process.kill()
        self.process.wait()


def env(url: str, home: Path) -> dict:
    return {
        **{k: v for k, v in os.environ.items() if not k.startswith("WEAVE_AGENT")},
        "WEAVE_AGENT_SIGNALS_CES_URL": url,
        "WEAVE_AGENT_SIGNALS_CES_SCOPE_REF": "wandb/fake",
        "WEAVE_AGENT_SIGNALS_CES_DATASET_ID": "ds-fake",
        "WANDB_API_KEY": "fake-key",
        "HOME": str(home),
        "WEAVE_AGENT_SIGNALS_PASS_ID": "00000000-0000-4000-8000-00000000beef",
        "XDG_STATE_HOME": str(home / "state"),
    }


def canon(request: dict) -> str:
    request = dict(request)
    request["path"] = request["path"].split("/scopes/", 1)[1]
    return json.dumps(request, sort_keys=True)


def kind(request: dict) -> tuple[str, str]:
    return request["method"], request["path"].rstrip("/").rsplit("/", 1)[-1]


def parse(text: str):
    try:
        found = json.loads(text)
    except ValueError:
        return text
    if isinstance(found, dict) and "tool" in found:
        # A tool's record holds when it ran and its process.
        for key in ("started_at", "finished_at", "pid"):
            found[key] = "masked"
    return found


def without_setup(requests: list[dict]) -> list[dict]:
    """The requests less the catalog setup's: its creates and its first two selections, and the
    Scorer name lookups the kept names answer."""
    kept, patches = [], 0
    for request in requests:
        if request["method"] == "GET" and "/versions/" in request["path"]:
            continue
        if kind(request) in {("POST", "evaluations"), ("POST", "scorers")}:
            continue
        if request["method"] == "PATCH" and patches < 2:
            patches += 1
            continue
        kept.append(request)
    return kept


def compare(attempt, expected, python_requests, rust, rust_requests) -> list[str]:
    problems = []
    found = parse(rust.stdout) if rust.returncode == 0 else {"error": rust.stderr.strip()}
    if isinstance(expected, dict) and "error" in expected:
        if rust.returncode == 0:
            problems.append(f"{attempt}: Python failed ({expected}) but Rust printed output")
        return problems
    if found != expected:
        shown = [json.dumps(v, ensure_ascii=False, indent=1)[:4000] for v in (expected, found)]
        problems.append(f"{attempt}: output differs\n--- python\n{shown[0]}\n--- rust\n{shown[1]}")
    want = Counter(
        canon(r) for r in (without_setup(python_requests) if attempt == "kept" else python_requests)
    )
    if attempt == "kept":
        rust_requests = [
            r for r in rust_requests if not (r["method"] == "GET" and "/versions/" in r["path"])
        ]
    got = Counter(canon(r) for r in rust_requests)
    if want != got:
        missing = list((want - got).elements())
        extra = list((got - want).elements())
        problems.append(
            f"{attempt}: requests differ\n  python only: {missing[:8]}\n  rust only: {extra[:8]}"
        )
    return problems


CONFIRMED = {"score", "backfill", "monitor"}


def confirmed_run(command: list[str], environment: dict) -> subprocess.CompletedProcess:
    """`--print`, then `--expect` with the fingerprint printed, as Prompting Time runs it."""
    preview = subprocess.run([*command, "--print"], env=environment, capture_output=True, text=True)
    if preview.returncode != 0:
        return preview
    fingerprint = preview.stdout.strip().splitlines()[-1].removeprefix("fingerprint: ")
    return subprocess.run(
        [*command, "--expect", fingerprint], env=environment, capture_output=True, text=True
    )


def run_case(args: list[str], dataset: Path, binary: Path) -> list[str]:
    problems = []
    confirms = args[0] in CONFIRMED
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        home, rust_home = tmp / "home", tmp / "rust-home"
        home.mkdir()
        rust_home.mkdir()
        writes = args[0] in {"score", "backfill"}
        # Score writes run twice on each side: the second run finds the first run's Scores.
        runs = ("first", "again") if writes else ("first",)
        fake = Fake(dataset, tmp / "python.log")
        python_runs = []
        try:
            for _ in runs:
                seen = len(fake.requests())
                if confirms:
                    python = confirmed_run(
                        [str(ROOT / ".venv/bin/weave-agent-signals"), "plugin", *args],
                        env(fake.url, home),
                    )
                else:
                    python = subprocess.run(
                        [
                            str(ROOT / ".venv/bin/python"),
                            "-W",
                            "ignore",
                            str(ROOT / "scripts/fake_parity.py"),
                            *args,
                        ],
                        env=env(fake.url, home),
                        capture_output=True,
                        text=True,
                    )
                found = fake.requests()[seen:]
                written = sum(
                    r["method"] == "POST" and r["path"].endswith("/scores") for r in found
                )
                if written:
                    print(f"  ({written} Score writes)")
                expected = (
                    parse(python.stdout)
                    if python.returncode == 0
                    else {"error": python.stderr.strip().splitlines()[-1:]}
                )
                python_runs.append((expected, found))
        finally:
            fake.close()
        # One fake for both Rust runs, as one CES would be: the kept catalog's selections
        # must still be there.
        fake = Fake(dataset, tmp / "rust.log")
        try:
            attempts = runs if writes else ("first", "kept")
            for index, attempt in enumerate(attempts):
                expected, python_requests = python_runs[min(index, len(python_runs) - 1)]
                seen = len(fake.requests())
                if attempt == "kept":
                    # A second monitor would find the first one's alerts already sent.
                    (rust_home / "state" / "monopole" / "monitor-state.json").unlink(
                        missing_ok=True
                    )
                if confirms:
                    rust = confirmed_run([str(binary), *args], env(fake.url, rust_home))
                else:
                    rust = subprocess.run(
                        [str(binary), *args],
                        env=env(fake.url, rust_home),
                        capture_output=True,
                        text=True,
                    )
                rust_requests = fake.requests()[seen:]
                problems += compare(attempt, expected, python_requests, rust, rust_requests)
        finally:
            fake.close()
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "crates/ces-fake/fixtures/dataset.json"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/monopole")
    parser.add_argument("cases", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cases, current = [], []
    for word in args.cases:
        if word == "--":
            if current:
                cases.append(current)
            current = []
        else:
            current.append(word)
    if current:
        cases.append(current)
    failed = False
    for case in cases:
        problems = run_case(case, args.dataset, args.binary)
        print(("DIFF " if problems else "same ") + " ".join(case))
        for problem in problems:
            print("  " + problem.replace("\n", "\n  "))
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
