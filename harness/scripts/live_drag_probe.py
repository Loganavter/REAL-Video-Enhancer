"""Measure ONE drag step inside the running app — the gesture, not one handler.

Why this exists: a leased display delivers no pointer motion (see
`harness/docs/LIVE-TESTING.md`, trap 8), so `xdotool mousemove` and the control
channel's `drag_from_to` cannot reproduce a selection drag. QTest drives the QPA
layer inside the process, so the event takes the same parent-chain walk a real
pointer does, and the probe can count what that walk costs.

Modes (`PROBE_MODE`):
  widget  - drag over the deepest visible widget of the current page (default)
  field   - switch to the page holding a painted line field and drag THAT
  idle    - no mouse at all: what an empty event-loop iteration costs

`PROBE_PROFILE=1` wraps the loop in cProfile and reports the top frames by
tottime, which separates Python work (a hover sweep, an index lookup) from C++
paint. `PROBE_COORDINATOR=off` stubs the app-wide hover filter, the arm that
answers "is the sweep the cost?".

Run through the app's own front-end interpreter, from the repository root:

    PROBE_MODE=field PROBE_OUT=/tmp/opencode/probe.json \
        "$RVE_FRONT_PYTHON" harness/scripts/live_drag_probe.py

It writes JSON (median, p90, max, per-step passes/deliveries) and exits; a drag
that no longer selects shows up as an empty `selected`.
"""

from __future__ import annotations

import cProfile
import importlib
import io
import json
import os
import pstats
import runpy
import sys
import time

from PySide6.QtCore import QEvent, QObject, QPoint, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStackedWidget

# The app's venv does not have the toolkit installed; the app resolves a sibling
# checkout through its own boot helper, so the probe must do the same.
sys.path.insert(0, os.getcwd())
from src.ui import toolkit_boot  # noqa: E402

toolkit_boot.ensure()

from sli_ui_toolkit.ui.widgets.atomic.custom_line_edit import CustomLineEdit  # noqa: E402

MODE = os.environ.get("PROBE_MODE", "widget")
PROFILE = os.environ.get("PROBE_PROFILE", "") == "1"
OUT = os.environ.get("PROBE_OUT", "/tmp/opencode/live-hover-probe.json")
STEPS = int(os.environ.get("PROBE_STEPS", "12"))
DELAY_MS = int(os.environ.get("PROBE_DELAY_MS", "7000"))

hcmod = importlib.import_module("sli_ui_toolkit.ui.widgets.helpers.hover_coordinator")
coordinator = hcmod.hover_coordinator()

if os.environ.get("PROBE_COORDINATOR", "on").lower() == "off":
    hcmod.HoverCoordinator.eventFilter = lambda self, watched, event: False

stats: dict = {
    "mode": MODE,
    "passes_per_step": [],
    "deliveries_per_step": [],
    "ms_per_step": [],
    "widget": None,
    "depth": 0,
    "registered": 0,
}
passes = {"n": 0}
real_reconcile = coordinator.reconcile


def counting_reconcile(*args, **kwargs):
    passes["n"] += 1
    return real_reconcile(*args, **kwargs)


coordinator.reconcile = counting_reconcile

deliveries = {"n": 0}


class _DeliveryCounter(QObject):
    """Counts MouseMove deliveries reaching an application filter: one per hop."""

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.MouseMove:
            deliveries["n"] += 1
        return False


def depth_of(widget) -> int:
    depth = 0
    while widget is not None:
        depth += 1
        widget = widget.parentWidget()
    return depth


def field_page(app):
    """Switch to the page that owns a painted line field and return it.

    Candidates are collected first and pages switched afterwards: switching while
    scanning leaves an earlier page current, so the field already chosen is no
    longer visible by the time it is returned, and an A/B then compares two
    different widgets (measured 2026-12-09: depth 21 against 27).
    """
    preferred = ("inputFileText", "outputFileText")
    candidates = []
    for stack in app.allWidgets():
        if not isinstance(stack, QStackedWidget) or stack.count() < 3:
            continue
        for index in range(stack.count()):
            page = stack.widget(index)
            if page is None:
                continue
            fields = [
                w for w in page.findChildren(CustomLineEdit)
                if w.isVisibleTo(page) and w.width() > 120
            ]
            if not fields:
                continue
            named = [w for w in fields if w.objectName() in preferred]
            candidates.append((stack, index, named or fields, bool(named)))
    candidates.sort(key=lambda item: not item[3])
    for stack, index, fields, _preferred in candidates:
        stack.setCurrentIndex(index)
        app.processEvents()
        live = [w for w in fields if w.isVisible() and w.width() > 120]
        if live:
            return live[0], f"CustomLineEdit:{live[0].objectName() or 'unnamed'}"
    return None, None


def deepest(app):
    widgets = [w for w in app.allWidgets() if w.isVisible() and w.width() > 120 and w.height() > 24]
    if not widgets:
        return None, None
    target = max(widgets, key=depth_of)
    return target, f"{type(target).__name__}"


def run_loop(app, target) -> None:
    """Press, then STEPS moves (or STEPS empty iterations in idle mode)."""
    if MODE == "idle":
        for _ in range(STEPS):
            before = passes["n"]
            started = time.perf_counter()
            app.processEvents()
            stats["ms_per_step"].append((time.perf_counter() - started) * 1000)
            stats["passes_per_step"].append(passes["n"] - before)
            stats["deliveries_per_step"].append(0)
        return

    if MODE == "field":
        if len(target.text()) < 4:
            # An empty path field selects nothing; measure a field with words in it.
            target.setText("two words here")
            app.processEvents()
        start = QPoint(6, target.rect().center().y())
    else:
        start = target.rect().center()
    QTest.mousePress(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    app.processEvents()
    step = start
    for index in range(STEPS):
        if MODE == "field":
            step = start + QPoint(8 * (index + 1), 0)
        else:
            step = start + QPoint(4 + index * 6, 0)
        before_passes = passes["n"]
        before_deliveries = deliveries["n"]
        started = time.perf_counter()
        QTest.mouseMove(target, step)
        app.processEvents()
        stats["ms_per_step"].append((time.perf_counter() - started) * 1000)
        stats["passes_per_step"].append(passes["n"] - before_passes)
        stats["deliveries_per_step"].append(deliveries["n"] - before_deliveries)
    QTest.mouseRelease(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, step)
    app.processEvents()


def probe(attempt: int = 1) -> None:
    app = QApplication.instance()
    try:
        target, kind = field_page(app) if MODE == "field" else deepest(app)
    except Exception:
        target, kind = None, None
    if target is None and attempt < 10:
        QTimer.singleShot(2000, lambda: probe(attempt + 1))
        return
    try:
        stats["widget"] = kind
        stats["widget_name"] = target.objectName()
        stats["depth"] = depth_of(target)
        stats["registered"] = len(coordinator._widgets)
        stats["size"] = [target.width(), target.height()]
        counter = _DeliveryCounter()
        app.installEventFilter(counter)
        profiler = None
        if PROFILE:
            profiler = cProfile.Profile()
            profiler.enable()
        run_loop(app, target)
        if profiler is not None:
            profiler.disable()
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats("tottime").print_stats(12)
            stats["profile"] = stream.getvalue().splitlines()[-14:]
        app.removeEventFilter(counter)
        if MODE == "field":
            stats["selected"] = target.selectedText()
        stats["ok"] = True
    except Exception as exc:  # a probe must report, never take the app down silently
        stats["ok"] = False
        stats["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        finish()


def finish() -> None:
    ordered = sorted(stats["ms_per_step"])
    stats["median_ms"] = ordered[len(ordered) // 2] if ordered else None
    stats["p90_ms"] = ordered[max(0, int(len(ordered) * 0.9) - 1)] if ordered else None
    stats["max_ms"] = ordered[-1] if ordered else None
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    print("PROBE:", json.dumps(stats), flush=True)
    # The app's own teardown can block for the whole timeout; the numbers are on disk.
    os._exit(0)


real_exec = QApplication.exec


def exec_with_probe(self=None):
    QTimer.singleShot(DELAY_MS, probe)
    return real_exec()


QApplication.exec = exec_with_probe
runpy.run_path("REAL-Video-Enhancer.py", run_name="__main__")
