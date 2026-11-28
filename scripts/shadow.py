"""scripts/shadow's comparison; see that script. Temporary, deleted with Python in phase 9."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "target" / "debug" / "monopole"


def copy_state(source_state: Path, db: Path | None, into: Path) -> dict[str, str]:
    state = into / "state" / "monopole"
    shutil.copytree(source_state, state, ignore=shutil.ignore_patterns("run.lock"))
    settings_file = state / "settings.json"
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    source_db = db or (Path(settings["run_db"]).expanduser() if settings.get("run_db") else None)
    env = {"XDG_STATE_HOME": str(into / "state")}
    if source_db and source_db.exists():
        copied = into / source_db.name
        # SQLite's backup copies a consistent snapshot, WAL included.
        subprocess.run(["sqlite3", str(source_db), f".backup '{copied}'"], check=True)
        settings["run_db"] = str(copied)
        settings_file.write_text(json.dumps(settings, indent=2) + "\n")
    return env


def run(side: str, args: list[str], env: dict[str, str]) -> tuple[int, str, str]:
    command = (
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "weave_agent_signals", "plugin", *args]
        if side == "python"
        else [str(RUST), *args]
    )
    done = subprocess.run(
        command, env={**os.environ, **env}, capture_output=True, text=True, cwd=ROOT
    )
    return done.returncode, done.stdout, done.stderr


def main(argv: list[str]) -> int:
    state = Path.home() / ".local" / "state" / "monopole"
    db = None
    while argv and argv[0] != "--":
        flag, value, *argv = argv
        if flag == "--state":
            state = Path(value)
        elif flag == "--db":
            db = Path(value)
        else:
            raise SystemExit(f"shadow: unknown option {flag}")
    actions: list[list[str]] = []
    for word in argv:
        if word == "--":
            actions.append([])
        else:
            actions[-1].append(word)
    differ = 0
    for args in actions:
        results = {}
        for side in ("python", "rust"):
            # The same path on both sides, since outputs name the copied database.
            with tempfile.TemporaryDirectory() as parent:
                folder = Path(parent).parent / "monopole-shadow"
                shutil.rmtree(folder, ignore_errors=True)
                folder.mkdir()
                try:
                    env = copy_state(state, db, folder)
                    results[side] = run(side, args, env)
                finally:
                    shutil.rmtree(folder, ignore_errors=True)
        python, rust = results["python"], results["rust"]
        same = python == rust
        print(f"{'same' if same else 'DIFF'}: {' '.join(args)}")
        if not same:
            differ = 1
            for name, a, b in zip(("exit", "stdout", "stderr"), python, rust, strict=True):
                if a != b:
                    print(f"  {name}:\n    python: {a!r}\n    rust:   {b!r}")
    return differ


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
