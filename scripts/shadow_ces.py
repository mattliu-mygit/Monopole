"""Temporary, for the Rust port (deleted with Python in phase 9): runs CES-reading actions
through Python (scripts/fake_parity.py) and the Rust binary, each against its own fresh CES
stand-in (`crates/ces-fake`) serving the same Dataset, and compares their output and the
requests each sent. The Rust side runs twice: the first run sets the catalog up, as Python does
on every call, and must send exactly Python's requests; the second reuses the kept catalog and
must send them less the setup's creates and selections.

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
SETUP = {("POST", "evaluations"), ("POST", "scorers"), ("PATCH", "scorers")}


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
        return json.loads(text)
    except ValueError:
        return text


def run_case(args: list[str], dataset: Path, binary: Path) -> list[str]:
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        home = tmp / "home"
        home.mkdir()
        fake = Fake(dataset, tmp / "python.log")
        try:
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
            python_requests = fake.requests()
        finally:
            fake.close()
        expected = (
            parse(python.stdout)
            if python.returncode == 0
            else {"error": python.stderr.strip().splitlines()[-1:]}
        )
        port = 0
        for attempt in ("first", "kept"):
            # The same URL both times, since the kept catalog is keyed by it.
            fake = Fake(dataset, tmp / f"rust-{attempt}.log", port)
            port = int(fake.url.rsplit(":", 1)[1])
            try:
                rust = subprocess.run(
                    [str(binary), *args], env=env(fake.url, home), capture_output=True, text=True
                )
                rust_requests = fake.requests()
            finally:
                fake.close()
            found = parse(rust.stdout) if rust.returncode == 0 else {"error": rust.stderr.strip()}
            if isinstance(expected, dict) and "error" in expected:
                if rust.returncode == 0:
                    problems.append(
                        f"{attempt}: Python failed ({expected}) but Rust printed output"
                    )
                continue
            if found != expected:
                shown = [
                    json.dumps(v, ensure_ascii=False, indent=1)[:4000] for v in (expected, found)
                ]
                problems.append(
                    f"{attempt}: output differs\n--- python\n{shown[0]}\n--- rust\n{shown[1]}"
                )
            want = Counter(canon(r) for r in python_requests)
            if attempt == "kept":
                want = Counter({k: n for k, n in want.items() if kind(json.loads(k)) not in SETUP})
            got = Counter(canon(r) for r in rust_requests)
            if want != got:
                missing = list((want - got).elements())
                extra = list((got - want).elements())
                problems.append(
                    f"{attempt}: requests differ\n  python only: {missing[:8]}"
                    f"\n  rust only: {extra[:8]}"
                )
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
