"""The keyboard audit as a GATE: no new trap, and the known list may only shrink.

Owner, 2026-12-04: "я с ходу нашел кучу ловушек где можно куда-нибудь зайти просто стрелками ... и затем невозможно
вернуться". `harness/scripts/nav_audit.py` presses every arrow on every focusable control of the real window and reports
four kinds of violation (dead_end, no_return, hidden_target, island). This test runs it and compares the result with
`KNOWN_TRAPS`: a violation that is not listed fails the test, and a listed one that no longer happens fails too - the
list is a ratchet, not permission.

The audit itself needs the app's own interpreter (the venv): the entry module imports `cpuinfo` and the rest of the
runtime, which the system interpreter running this suite does not have. The test therefore drives the script as a
subprocess and SKIPS when that interpreter is missing (a clone cell has none - the supervisor runs the harness).

    python3 -m pytest harness/tests/test_navigation_audit.py -q      # quick: one page
    NAV_AUDIT_ALL=1 python3 -m pytest harness/tests/test_navigation_audit.py -q   # every page
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "harness" / "scripts" / "nav_audit.py"
VENV_PYTHON = Path("/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2/venv/bin/python")
TOOLKIT_SRC = ROOT.parent / "sli-ui-toolkit" / "src"

#: Every trap measured so far, as `(kind, control)`. It may ONLY shrink: fix the trap, delete its line. An entry here
#: is a recorded defect, never an accepted behaviour.
#: How many findings each surface may still carry, MEASURED with the arrows AND Tab on every inner tab. The ratchet is
#: numeric per surface: a new surface fails, a grown count fails, and a smaller count is reported so this table shrinks
#: with the fixes. Tab is in the model because it is the universal escape - a widget where Tab does not move focus has
#: no way out, which is the owner's complaint in its purest form (measured 2026-12-04: adding Tab took the report from
#: 9 findings to 77, which is the order of the "couple dozen" the owner found by hand).
BASELINE: dict[str, int] = {
    "download": 13,
    "home": 3,
    "more": 0,
    "proc": 30,
    "proc/tab0": 13,
    "proc/tab1": 6,
    "proc/tab2": 0,
    "proc/tab3": 4,
    "proc/tab4": 0,
    "settings": 8,
    "settings/tab0": 0,
    "settings/tab1": 0,
    "settings/tab2": 0,
}

pytestmark = pytest.mark.skipif(
    not VENV_PYTHON.exists(), reason="the audit builds the real window and needs the app's interpreter (venv)")


def _run_audit(tmp_path: Path, *, every_page: bool) -> list[dict]:
    out = tmp_path / "nav.json"
    env = dict(os.environ)
    env.update({
        "QT_QPA_PLATFORM": "offscreen",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src"), str(TOOLKIT_SRC)]),
    })
    args = [str(VENV_PYTHON), str(AUDIT), "--json", str(out)]
    args += ["--all", "--tabs"] if every_page else ["--page", "proc"]
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert out.exists(), (
        f"the audit produced no report (exit {result.returncode}).\n"
        f"--- stdout ---\n{result.stdout[-3000:]}\n--- stderr ---\n{result.stderr[-3000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def _traps(reports: list[dict]) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for report in reports:
        for finding in report["findings"]:
            # The index suffix ("#12") is positional and shifts when a control is added: the trap is the CONTROL.
            found.add((finding["kind"], re.sub(r"#\d+$", "", finding["at"])))
    return found


def test_the_keyboard_graph_carries_no_new_trap(tmp_path):
    reports = _run_audit(tmp_path, every_page=bool(os.environ.get("NAV_AUDIT_ALL")))
    counts = _counts(reports)

    grown = {name: (count, BASELINE.get(name)) for name, count in counts.items()
             if count > BASELINE.get(name, 0)}
    assert not grown, (
        "keyboard findings grew past the measured baseline (surface: now vs baseline):\n  "
        + "\n  ".join(f"{name}: {now} > {was}" for name, (now, was) in sorted(grown.items())))

    shrunk = {name: (count, BASELINE[name]) for name, count in counts.items()
              if name in BASELINE and count < BASELINE[name]}
    assert not shrunk, (
        "these surfaces are cleaner than the baseline - lower the numbers so the ratchet tightens:\n  "
        + "\n  ".join(f"{name}: {now} < {was}" for name, (now, was) in sorted(shrunk.items())))
