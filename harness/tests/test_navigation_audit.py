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
KNOWN_TRAPS: frozenset[tuple[str, str]] = frozenset({
    # The preview column: focusable, Tab-reachable, and no row in the graph - filed as `app-nav-preview-column`
    # (`QueueRow` measured: with focus on any of these, Down/Up/Right leave focus where it was).
    ("dead_end", "VideoPreviewSurface:previewLabel"),
    ("dead_end", "DoubleSpinBox:startTimeSpinBox"),
    ("dead_end", "DoubleSpinBox:endTimeSpinBox"),
    ("dead_end", "StepButton"),
    ("dead_end", "Button:renderPreviewBtn"),
    # The queue card's pin. `infoQueueStrip` IS the table's header (`RenderQueueTable.header()`), so the table's own row
    # list starts with the pin: the island's first row is the pin itself, and Down from the pin returns to it. Left from
    # the pin leaves the page for the rail. Both are measured transitions, not guesses; the fix is to make the island
    # start at the table's BODY, not at its header.
    ("no_return", "RenderQueueTable:videoInfoQueueRows"),
})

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
    args += ["--all"] if every_page else ["--page", "proc"]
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
    found = _traps(reports)

    new = sorted(found - KNOWN_TRAPS)
    assert not new, (
        "new keyboard traps (fix them, or add them to KNOWN_TRAPS with the measurement):\n  "
        + "\n  ".join(f"{kind}: {name}" for kind, name in new))

    fixed = sorted(KNOWN_TRAPS - found)
    assert not fixed, (
        "these traps are gone - delete them from KNOWN_TRAPS so the ratchet tightens:\n  "
        + "\n  ".join(f"{kind}: {name}" for kind, name in fixed))
