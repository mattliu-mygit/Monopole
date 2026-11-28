"""The Rust port's CLI-provider golden (scripts/golden_cli_providers.py) matches what the
confined CLI judge gives the stand-in CLIs now (temporary, until the cutover). The script
reloads the judge module under a synthetic environment, so it runs in its own process."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_rust_cli_providers_golden_is_current():
    path = str(ROOT / "scripts" / "golden_cli_providers.py")
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('g', {path!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "sys.exit(0 if m.OUT.read_text(encoding='utf-8') == m.text() else 1)\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, (
        "crates/eval/tests/fixtures/cli-providers-golden.json is stale; "
        "run scripts/golden_cli_providers.py\n" + done.stderr[-2000:]
    )
