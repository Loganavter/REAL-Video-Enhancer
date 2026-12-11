"""`RVE_QUEUE_TRACE=1`: one line per interaction, saying where the queue's milliseconds went.

The owner's instrument: flicking the list from one end to the other is the gesture, and the question "что там
добавляет времени" needs the phases of the pass, not a profiler attached. `queue_trace` accumulates a burst and writes
one line when it goes quiet; this file pins that the line carries the phases that cost the time, that the decoder's
counters are on it, and that nothing is measured or written while the flag is off (a timer pair per row paint is real
work on a list that rebinds twenty rows per jump).
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui import queue_trace  # noqa: E402
from src.ui.queue_rows import RenderQueueTable  # noqa: E402


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture(autouse=True)
def _trace_off():
    """Every test states its own flag; a leaked one would time every later suite's paints."""
    queue_trace.configure(enabled=None, writer=None)
    yield
    queue_trace.configure(enabled=None, writer=None)


@pytest.fixture()
def captured():
    """The lines the trace wrote."""
    lines: list[str] = []
    queue_trace.configure(enabled=True, writer=lines.append)
    return lines


def _table(qapp, count: int = 300) -> RenderQueueTable:
    table = RenderQueueTable(visible_rows=None, selection_mode="extended")
    table.resize(520, 460)
    table.show()
    _settle(qapp)
    table.set_rows([f"D:/videos/clip_{index:03d}.mkv" for index in range(count)])
    _settle(qapp)
    return table


def test_the_trace_is_off_by_default(qapp, monkeypatch):
    """No flag, no line - and `span`/`count` are no-ops that do not even start a burst."""
    monkeypatch.delenv(queue_trace.ENABLE_ENV, raising=False)
    queue_trace.configure(enabled=None)
    assert queue_trace.enabled() is False

    table = _table(qapp, count=60)
    bar = table.body().verticalScrollBar()
    bar.setValue(int(bar.maximum()))
    _settle(qapp)
    assert queue_trace.flush() == "", "a burst was written with the trace off"


def test_a_jump_reports_the_phases_that_cost_the_time(qapp, captured):
    """One line: the window pass, the rebind, the restate and the pixels - with counts and milliseconds each.

    The counts are the contract the measurement rests on: a jump must say HOW MANY rows it rebound and restated, or
    "17 ms" has no denominator (a jump across the list touches a page of rows, not one).
    """
    table = _table(qapp)
    bar = table.body().verticalScrollBar()
    bar.setValue(int(bar.maximum()))
    _settle(qapp)

    line = queue_trace.flush()
    assert line.startswith("[queue-trace] burst "), line
    for field in ("wall=", "scrolls=", "refresh=", "bound=", "released=", "restate=", "paints="):
        assert field in line, f"{field} is missing from {line}"
    # The counts are numbers, not flags: a jump of 300 rows into a page must say more than two rows moved, and the rows
    # it left are counted apart from the ones it took.
    bound = int(line.split("bound=")[1].split()[0])
    assert bound > 5, line


def test_the_decoders_counters_land_in_the_same_line(qapp, captured):
    """A decode is started, landed or dropped - and the burst says which, without timing a worker thread.

    `decodes` counts the starts the GUI thread made; `landed`/`dropped` are counted where the answer arrives (on the
    GUI thread), which is what keeps a burst lock-free.
    """
    from PySide6.QtGui import QImage

    table = _table(qapp, count=40)

    def provider(path):
        image = QImage(64, 36, QImage.Format.Format_RGB32)
        image.fill(0)
        return image

    cache = table.thumbnail_cache()
    cache.set_provider(provider)
    table.refresh()
    _settle(qapp)
    # One frame decodes without waiting for a pool thread: the counter is the GUI thread's own bookkeeping.
    cache.request("/tmp/does-not-matter.mkv")
    for _ in range(200):
        qapp.processEvents()
        if cache.pool().activeThreadCount() == 0 and not cache._pending:
            break
    line = queue_trace.flush()
    assert "decodes=" in line, line
