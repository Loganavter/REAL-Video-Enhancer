"""One task state, one widget, one clock: the four queue-UI defects of 2026-12-08, pinned.

The owner reported four things about the render queue that all came down to the same habit - each surface keeping
its own copy of one fact:

1. **fps in four places, disagreeing.** The queue cell divided `progress * frames / elapsed` itself, the run card
   painted `ProcessTab.fps` (an `int(round(...))`), the log line painted `ProcessTab.fps_value` (the core's float) and
   the row's summary painted nothing. One moment could read 24.6 fps on the row and 24 on the card. The decision: the
   number is the PROCESSING CORE's (`RenderVideo._status_snapshot` -> the render-status block) and every UI site READS
   it from the queue's one `JobState` - `RenderQueue.update_progress(fps=...)` is its only writer. `task_rate()` is the
   only reader; a second computation anywhere is the defect.
2. **One queue widget.** Both hosts already built `RenderQueueTable`; what was left was each host restating the
   constructor. `render_queue(rows=N)` states the widget once, and `rows` is how many rows are visible before the
   scrollbar, not a cap on the queue.
3. **Elapsed counted the whole pass.** The card's clock was `ProcessTab._render_started_mono`, set when the PASS
   started, so the second queued video inherited the first one's time. `JobState.started_mono` is per task (stamped by
   `take_next_pending`/`mark_rendering`), and the card now reads the current task's `elapsed()`.
4. **Start did not select the first queued item.** The preview follows `currentRowChanged`, and nothing moved the row
   cursor when a pass took its first task. `RenderQueue.follow_current_task()` moves it once per task (the model owns
   "which task is current"), so the pane follows the row the pass is rendering.

Offscreen only. The pane's own behaviour, the real render and the owner's display are `LIVE-PROOF WANTED:` in
`DONE.md` - this file proves the calls and the numbers, not the picture.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The app checkout root - `GeneralSettingsPage` imports the app's `src.constants`; the suite's conftest puts the
#: backend's `src` first, so the app root goes first for this module (the same preamble as `test_run_card_lifecycle`).
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.render_jobs import fps_number, fps_text, state_text, task_rate  # noqa: E402
from src.ui.render.RenderQueue import JobState, RenderQueue  # noqa: E402
from src.ui.queue.queue_rows import (  # noqa: E402
    QueueRowMetrics,
    QueueRowSource,
    RenderQueueTable,
    queue_row_status,
    render_queue,
)
from src.ui.pages.general_settings import INFO_QUEUE_ROWS  # noqa: E402
from src.ui.render.render_log import status_text  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

#: The rate the fixture's core published. One number, four readers: they must all state THIS.
PUBLISHED_RATE = 24.0


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _job(name: str, *, frames: int = 48, fps: int = 24) -> types.SimpleNamespace:
    """A queue job at exactly the attribute surface `RenderQueue.add` reads."""
    return types.SimpleNamespace(inputFile=name, outputPath=name.replace(".mkv", "_out.mkv"),
                                 videoFrameCount=frames, videoFps=fps, interpolateTimes=1,
                                 modelScale=2, overrideUpscaleScale=None, encoderCommand="")


def _fixture_state(*, elapsed: float = 10.0) -> JobState:
    """One task at 50 %, ten seconds in, with the rate the core published for it."""
    return JobState(status="rendering", progress=0.5, source_seconds=20.0,
                    started_mono=time.monotonic() - elapsed, fps=PUBLISHED_RATE)


@pytest.fixture()
def language(qapp):
    from src.ui.text import i18n

    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp):
    """The REAL General Settings page: the run card the user reads, not a recorder that agrees with the test."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.pages.general_settings import GeneralSettingsPage
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    from src.ui.text import i18n

    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root          # keep the root alive for the duration of the test
    return page


def _bound_queue(page, *names: str) -> tuple[RenderQueue, list]:
    queue = RenderQueue(page.infoQueueRows)
    jobs = [_job(name) for name in names]
    for job in jobs:
        queue.add(job)
    page.infoQueueRows.bind(QueueRowSource(queue))
    return queue, jobs


# --- (3) one rate, four readers, from one fixture -------------------------------------------------


def test_the_row_the_card_the_log_and_the_summary_state_the_core_rate(language, qapp):
    """ONE fixture, four surfaces, one number - this is the acceptance's equality test.

    Breaks it: the pre-fix row, whose `queue_row_status` computed `progress * frames / elapsed` (the fixture's 24
    frames in 10 s at 50 % reads 24.0 by luck; the card's `int(round())` of a 24.6 core sample read 25). Here the core
    published 24.0 and the row's own arithmetic would read `0.5 * 48 / 10 = 24.0` too, so the fixture is chosen with a
    DIFFERENT arithmetic answer (`frames=61` -> 30.5 fps) to prove the row is not recomputing.
    """
    state = _fixture_state()
    job = _job("clip.mkv", frames=61)      # 0.5 * 61 / 10 = 30.5 fps if anyone still divides

    # the queue cell (the status column's bottom line)
    _time, cell = queue_row_status(job, state)
    # the run card's number (the page formats the bare number, its label carries the unit)
    card = fps_number(task_rate(state))
    # the log line's speed half
    log = status_text(task=state, eta="0:00:10", frame=24, total=48)
    # the row's summary (the hover line the queue shows for the same task)
    summary = state_text(state, now=time.time())

    number = task_rate(state)
    assert number == PUBLISHED_RATE
    assert cell == fps_text(PUBLISHED_RATE), cell
    assert card == "24.0", card
    assert f"{PUBLISHED_RATE:.1f} fps" in log, log
    assert f"at {fps_text(PUBLISHED_RATE)}" in summary, summary

    # the same number reached every surface: nothing recomputed 30.5 from the fixture's own frames
    for text in (cell, card, log, summary):
        assert "30.5" not in text, f"a surface recomputed the rate instead of reading it: {text!r}"
    assert cell.startswith("24.0"), cell


def test_the_rate_is_written_once_and_every_reader_follows(language, qapp):
    """`update_progress(fps=...)` is the state's only writer; the row and the summary read the new number at once."""
    page = _page(qapp)
    queue, jobs = _bound_queue(page, "one.mkv")
    job = jobs[0]
    queue.mark_rendering(job)
    queue.update_progress(job, 0.5, fps=18.5)

    state = queue.current_task_state()
    assert state is not None and task_rate(state) == 18.5
    assert queue_row_status(job, state)[1] == "18.5fps"

    queue.update_progress(job, 0.75, fps=21.25)
    assert task_rate(queue.current_task_state()) == 21.25
    assert queue_row_status(job, queue.current_task_state())[1] == "21.2fps"
    # one decimal, capped at two integer digits (the column's budget) - and no other spelling exists
    assert fps_text(123.4) == "99.9fps"


def test_the_tick_publishes_the_core_rate_and_the_card_paints_the_provider(language, qapp):
    """The glue's own line writes the state; the card then paints what it wrote - one write, one read.

    This is the seam the supervisor asked to verify rather than assume: `ProcessTab` reads the render-status block in
    `_sync_render_status` (the processing core's number, no arithmetic here) and its tick publishes `fps_value` /
    `eta_seconds` into `JobState` through `update_progress`. The card no longer rounds: it reads `JobState.fps` and the
    task's own clock, so the field the tick wrote and the number on the plate cannot drift.
    """
    from types import SimpleNamespace

    page = _page(qapp)
    queue, jobs = _bound_queue(page, "one.mkv")
    job = jobs[0]
    queue.mark_rendering(job)
    job.state.started_mono = time.monotonic() - 5.0

    from src.ui.tabs.ProcessTab import ProcessTab

    tab = object.__new__(ProcessTab)
    tab.parent = SimpleNamespace(
        renderQueue=queue,
        shell=SimpleNamespace(procPage_page=SimpleNamespace(generalSettings_page=page)),
    )
    tab.renderProcess = None
    tab.currentRenderOptions = job
    tab.currentFrame = 24
    tab.max_value = 48
    tab.fps_value = 24.0
    tab.fps = 24
    tab.eta = "0:01:30"
    tab.eta_seconds = 90.0
    tab.status = "Rendering"
    tab._render_started_mono = time.monotonic() - 600.0   # the PASS started ten minutes ago
    tab._run_card_state = None
    tab._run_card_final = None

    # the tick's publish statement, verbatim (this is the call the supervisor asked to land)
    tab.parent.renderQueue.update_progress(
        job, tab.currentFrame / max(1, tab.max_value),
        fps=tab.fps_value, eta_seconds=tab.eta_seconds)
    state = queue.current_task_state()
    assert (state.fps, state.eta_seconds, state.progress) == (24.0, 90.0, 0.5)

    # the card's tuple reads the core value, not `self.fps` (the int copy)
    assert tab._run_card_values()[4] == "24.0"

    tab._update_run_card()
    assert page.infoFps.text() == "24.0", page.infoFps.text()
    # the plate's clock is the TASK's five seconds, not the pass's ten minutes
    assert page.infoElapsed.text().startswith("0:00:05"), page.infoElapsed.text()
    assert "0:10:00" not in page.infoElapsed.text()


# --- (4) one widget, `rows` visible before the scrollbar -------------------------------------------


def test_render_queue_is_one_widget_with_a_visible_row_box(language, qapp):
    """`render_queue(rows=N)` builds the one class both hosts use; N is the box, not a cap on the queue."""
    table = render_queue(rows=3)
    try:
        assert isinstance(table, RenderQueueTable)
        metrics = QueueRowMetrics.resolve()
        assert table.row_height() == metrics.height
        table.resize(480, 400)
        table.show()
        _settle(qapp)
        # Five rows in a three-row box: the box stays three rows tall and the rest scrolls.
        table.set_rows([f"clip_{index}.mkv" for index in range(5)])
        _settle(qapp)
        assert table.count() == 5, "the box capped the queue instead of letting it scroll"
        assert table.body().height() == table.body().content_height_for(3), (
            f"the three-row box is {table.body().height()} px against "
            f"{table.body().content_height_for(3)}")
        assert table.scroll_maximum() > 0, "five rows in a three-row box must scroll"
    finally:
        table.deleteLater()

    page = _page(qapp)
    assert isinstance(page.infoQueueRows, RenderQueueTable), (
        "the General tab's queue is a RenderQueueTable (the factory's one class)")
    assert page.queue_preview_rows() == INFO_QUEUE_ROWS, (
        f"the card states its visible-row box: {page.queue_preview_rows()} against {INFO_QUEUE_ROWS}")
    assert page.infoQueueRows.row_height() == QueueRowMetrics.resolve().height


# --- (10) elapsed is the TASK's clock --------------------------------------------------------------


def test_the_card_elapsed_is_the_current_task_clock_not_the_pass_clock(language, qapp):
    """Two tasks in sequence: the second card starts at 0:00:00, whatever clock the pass handed over.

    Breaks it: the pre-fix card, which painted `format_eta(now - ProcessTab._render_started_mono)` - the pass started
    `7:00:00` ago for the second video, and it inherited that. The page now reads `JobState.elapsed()`, stamped when
    the task was TAKEN.
    """
    page = _page(qapp)
    queue, jobs = _bound_queue(page, "first.mkv", "second.mkv")
    first, second = jobs

    # task 1 renders for ten minutes
    queue.mark_rendering(first)
    first.state.started_mono = time.monotonic() - 600.0
    queue.update_progress(first, 0.5, fps=24.0)
    page.set_run_status(frame=24, total=48, percent=50, eta="0:10:00", fps="24",
                        status="Rendering", elapsed="7:00:00")
    assert page.infoElapsed.text().startswith("0:10:00"), page.infoElapsed.text()
    assert "7:00:00" not in page.infoElapsed.text(), "the pass clock reached the first task's card"

    # task 2 starts: its box is zero, even though the PASS has been running 7h in the tick's own numbers
    queue.mark_finished(first, ok=True)
    # the frozen card describes the job that just ended - its OWN duration, not the pass's
    page.set_run_status(status="Idle", elapsed="7:10:05")
    assert page.infoElapsed.text().startswith("0:10:0"), page.infoElapsed.text()
    assert "0:10:00 left" not in page.infoRemainingLine.text(), (
        f"a finished task kept the mid-render ETA: {page.infoRemainingLine.text()!r}")
    assert page.infoRemainingLine.text() == "100% · 0:00:00 left", page.infoRemainingLine.text()

    queue.mark_rendering(second)
    page.set_run_status(frame=0, total=48, percent=0, eta="", fps="",
                        status="Preparing", elapsed="7:10:00")
    assert page.infoElapsed.text().startswith("0:00:00"), (
        f"the second task inherited the first one's clock: {page.infoElapsed.text()!r}")
    assert second.state.elapsed() < 1.0


# --- (1) the pass selects the task that is current -------------------------------------------------


def test_starting_the_pass_moves_the_current_row_to_the_task_it_renders(language, qapp):
    """The preview follows `currentRowChanged`; the model moves the cursor to each task it takes, once.

    Breaks it: the pre-fix start, which left the cursor where the user last clicked (or nowhere), so the pane kept
    the previous file while the backend rendered the first queued one.
    """
    page = _page(qapp)
    queue, jobs = _bound_queue(page, "first.mkv", "second.mkv")
    first, second = jobs
    assert page.infoQueueRows.currentRow() == -1

    queue.mark_rendering(first)
    assert page.infoQueueRows.currentRow() == 0, (
        f"start did not select the first queued video: current row is {page.infoQueueRows.currentRow()}")
    # a click on another row during the render is respected: the follow is once per task, not once per tick
    page.infoQueueRows.setCurrentRow(1)
    queue.update_progress(first, 0.4, fps=20.0)
    assert page.infoQueueRows.currentRow() == 1

    # the NEXT task pulls the pane to itself (the user's click above is not undone mid-task)
    queue.mark_finished(first, ok=True)
    page.infoQueueRows.setCurrentRow(0)
    queue.mark_rendering(second)
    assert page.infoQueueRows.currentRow() == 1
    assert queue.current_task() is second


def test_follow_current_task_answers_the_row_it_moved_to(language, qapp):
    """The model's own contract, without a window: one move per task, `None` for a no-op and for an empty queue."""
    class _Rows:
        def __init__(self) -> None:
            self.items: list[str] = []
            self.current = -1

        def addItem(self, text: str) -> None:
            self.items.append(text)

        def insertItem(self, index: int, text: str) -> None:
            self.items.insert(index, text)

        def clear(self) -> None:
            self.items.clear()
            self.current = -1

        def setItems(self, items) -> None:
            self.items = list(items)
            self.current = -1

        def selectedRows(self):
            return [] if self.current < 0 else [self.current]

        def setSelectedRows(self, rows) -> None:
            pass

        def setCurrentRow(self, index: int) -> None:
            self.current = int(index)

        def currentRow(self) -> int:
            return self.current

    rows = _Rows()
    queue = RenderQueue(rows)
    assert queue.follow_current_task() is None
    job = _job("a.mkv")
    queue.add(job)
    queue.mark_rendering(job)
    assert queue.follow_current_task() is None, "the task row is already current: no re-emit, no re-seek"
    assert rows.current == 0
