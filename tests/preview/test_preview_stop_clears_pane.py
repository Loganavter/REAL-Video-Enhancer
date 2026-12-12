"""A forced stop empties the pane; a pause keeps it. And the once-a-second status row is WRITTEN, not replaced.

Two facts measured 2026-12-08 in one window:

* a render stopped before its clip was complete left the LAST PAINTED FRAME on the pane while the plate read
  `Video is not processed yet` - the notice and the picture contradicted each other. The stop path never cleared: the
  job's end logged that it kept the last painted frame, and the hand-over then fed the pane AGAIN - a preview's PARTIAL
  output opened held at 0 s, a cancelled queue item resolved to its INPUT;
* the log replaced its previous status row instead of writing a new one, so a run left ONE row and the history of
  fps / ETA / frame was gone. Rows are now kept in a bounded window (`ProcessTab.LOG_STATUS_ROWS_KEPT`).

What this file pins:

1. the stop decision (`preview.render_job.pane_keeps_its_frame`) - only a COMPLETED clip keeps its last picture;
2. `finish` performs it: a pass that did not complete calls the page's clear, a completed one does not;
3. `ProcessTab._clear_incomplete_job_pane` stops every painter of the finished job and empties the pane, and the plate
   that stands after the stop stands over that empty pane;
4. a PAUSE still keeps its frame (the stop-clear must not swallow the sibling path);
5. the status rows: N seconds of rows are all kept, the window is bounded, a paused pane writes nothing new, and the
   events above the rows survive.

Offscreen, no render and no process: the page is driven through `object.__new__` (the house style for tab-level pins)
with a pane double, and the job's host is a recording double. What only a window can show is in DONE.md's
`LIVE-PROOF WANTED`.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

# The app and the backend both live in a `src` namespace package: the suite's conftest puts the backend first, so the
# app root goes first for this module (the same preamble as `test_unprocessed_preview.py` / `test_render_job.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {"brand_raw": "unknown"}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.tabs import ProcessTab as process_tab_module
from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.jobs import render_job  # noqa: E402
from src.jobs.render_job import RenderJobController, pane_keeps_its_frame  # noqa: E402
from src.preview.engine import EngineState, JobFinished, Source, step  # noqa: E402
from src.preview.state import PreviewBackendKind, PreviewPhase, PreviewState  # noqa: E402
from src.preview.timeline import position_unprocessed  # noqa: E402
from src.ui.render.render_log import LEVEL_STATUS, LogLine  # noqa: E402

CLIP = 20.0
FPS = 24.0


# --- the two doubles the page needs ---------------------------------------------------------------


class _Pane:
    """The pane as the page touches it: a picture (or not), the public clear, and the hidden progress strip."""

    def __init__(self, *, holds: bool = True) -> None:
        self._frame = "the last painted frame" if holds else None
        self.progress = None
        self.clears = 0

    def has_frame(self) -> bool:
        return self._frame is not None

    def shown_time(self):
        return None

    def set_result(self, result) -> None:
        if result is None:
            self._frame = None
            self.clears += 1
        else:  # pragma: no cover - this file never paints a picture through `set_result`
            self._frame = "picture"

    def set_progress(self, **fields) -> None:
        self.progress = dict(fields)


class _Bridge:
    """A file follower (the live tail / the finished-file playback): only its stop is this file's subject."""

    def __init__(self) -> None:
        self.stops = 0

    def stop(self) -> None:
        self.stops += 1


class _Queue:
    """The queue controller's two calls the clear makes."""

    def __init__(self) -> None:
        self.stops = 0
        self.position_resets = 0
        #: Whether the Render Queue tab owns the pane (the queue's `owns()`): a stop must not clear ANOTHER owner's
        #: picture (measured 2026-12-10).
        self.owned = False

    def owns(self) -> bool:
        return bool(self.owned)

    #: What the page asked the queue controller to show again (the stop path's own hand-back to the selection).
    shown: list = None

    def selection(self):
        return "/in/selected.mkv"

    def show_item(self, path, position=None) -> None:
        if self.shown is None:
            self.shown = []
        self.shown.append((path, position))

    def _stop_queue_decoder(self) -> None:
        self.stops += 1

    def reset_position(self) -> None:
        self.position_resets += 1


def _stop_tab(*, holds: bool = True):
    """A `ProcessTab` whose preview pane holds a frame and whose three painters are recording doubles."""
    tab = object.__new__(ProcessTab)
    pane = _Pane(holds=holds)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab._tail_bridge = _Bridge()
    tab._file_bridge = _Bridge()
    tab._queue = _Queue()
    tab._sink = None
    tab._preview_playhead = 7.5
    tab._preview_paused = False
    tab.observed = []
    tab._shadow_observe = lambda event, view: tab.observed.append(type(event).__name__)
    tab._shadow_owner_view = lambda: None
    tab.synced = 0
    tab._sync_preview_transport = lambda: setattr(tab, "synced", tab.synced + 1)
    return tab, pane


# --- 1. the stop decision: only a COMPLETED clip keeps its picture --------------------------------


def test_only_a_completed_clip_keeps_its_last_picture():
    """A signal death, a cancel, a crash - or a pass where one job of several did not finish - clears.

    `[]` (no job ran) keeps: there is no picture of this pass to clear. `0` and the Windows ncnn code are the backend's
    own success pair, the same pair `finish` already reads.
    """
    assert pane_keeps_its_frame([]) is True, "no job ran, so there is nothing of this pass to clear"
    assert pane_keeps_its_frame([0]) is True
    assert pane_keeps_its_frame([0, 3221225477]) is True
    assert pane_keeps_its_frame([-15]) is False, "a killed render did not finish its clip"
    assert pane_keeps_its_frame([0, -15]) is False, "a pass with one stopped job has no complete result"
    assert pane_keeps_its_frame([-9]) is False


def test_a_stopped_row_is_cancelled_never_done_and_never_failed():
    """The transport's cross stops a pass without cancelling the row: the row must end `cancelled`.

    Measured 2026-12-12 on the owner's run: the stop wrote `render failed` (code -15 plus ffmpeg's broken pipe), then,
    once a stop stopped counting as a failure, the row became `done` - "finished at 4% of its frames". Neither is a
    stop: `mark_cancelled` is its own terminal state, with the numbers it reached kept and `requeue_selected` to put it
    back.
    """
    from src.ui.render.RenderQueue import RenderQueue

    class _Options:
        def __init__(self) -> None:
            self.inputFile = "/tmp/clip.mov"
            self.outputPath = "/tmp/clip.mkv"
            self.state = SimpleNamespace(status="rendering", progress=0.04, error="")

    queue = RenderQueue()
    row = _Options()
    queue.queue.append(row)
    queue.mark_cancelled(row)
    assert row.state.status == "cancelled", row.state.status
    assert queue.getQueue() == [row], "the row keeps its place (requeue puts it back)"
    assert row.state.progress == 0.04, "and the numbers it reached are not rewritten as a finish"


def test_the_pass_verdict_is_one_answer_for_the_log_the_card_and_the_pane():
    """A SIGTERM'd pass is NOT "completed successfully", and the pane keeps nothing - one verdict, not three.

    Measured 2026-12-12 on the owner's log: a SIGTERM at 4.5 s printed `render failed: ... SIGTERM` and then
    `All render processes completed successfully` (because `all([])` is True and `finish` never read the failure),
    while the pane kept a frame of a clip that was never produced.
    """
    killed = render_job.pass_verdict([-15], failures=["killed by SIGTERM (outside the app)"])
    assert (killed.completed, killed.failed, killed.stopped, killed.keep_frame) == (False, True, False, False)

    empty = render_job.pass_verdict([])
    assert empty.completed is False, "no job ran is not 'completed successfully'"
    assert empty.failed is False, "and it is not a failure to report either"
    assert empty.keep_frame is True, "there is no picture of this pass to clear"

    stopped = render_job.pass_verdict([-15], user_killed=True)
    assert stopped.stopped is True and stopped.failed is False and stopped.completed is False
    assert stopped.keep_frame is False, "a stopped clip is still incomplete"

    clean = render_job.pass_verdict([0])
    assert (clean.completed, clean.failed, clean.keep_frame) == (True, False, True)

    errored = render_job.pass_verdict([0], failures=["Error closing file: Broken pipe"])
    assert errored.completed is False and errored.failed is True, "a failure line is a failure even on code 0"
    assert errored.keep_frame is False


def test_one_job_is_clean_only_with_an_accepted_code_and_no_failure_line():
    assert render_job.job_ok(0) is True
    assert render_job.job_ok(3221225477) is True, "the Windows ncnn code is the backend's own success"
    assert render_job.job_ok(-15) is False, "a signal death did not process the clip"
    assert render_job.job_ok(0, "Error closing file: Broken pipe") is False


# --- 2. `finish` performs the decision ------------------------------------------------------------


class _Widget:
    def __init__(self) -> None:
        self.enabled = True

    def setEnabled(self, value) -> None:  # noqa: N802 - Qt spelling
        self.enabled = bool(value)


class _FinishHost:
    """The page as `finish` calls it: every call is recorded, and the clear is the fact this file asserts."""

    def __init__(self, *, readable: bool = False) -> None:
        self.calls: list[str] = []
        self.events: list = []
        self.settings = None
        self.userKilled = False
        self._readable = readable
        self.parent = SimpleNamespace(enableProcessPage=lambda: self.calls.append("enableProcessPage"))
        self.page_handles = SimpleNamespace(
            general=SimpleNamespace(outputFileText=_Widget(), inputFileText=_Widget()))
        self._render_started_mono = 1.0
        self._render_failures: list[str] = []
        self._backend_reason = ""
        self._backend_last_error = ""

    def _show_finished_job_on_queue_pane(self) -> None:
        self.calls.append("_show_finished_job_on_queue_pane")

    def _set_render_controls(self, state: str) -> None:
        self.calls.append(f"controls:{state}")

    def _sync_render_status(self) -> None:
        self.calls.append("_sync_render_status")

    def display(self):
        return SimpleNamespace(clear_pending=lambda: self.calls.append("clear_pending"))

    def log_line(self) -> None:
        self.calls.append("log_line")

    def notify_failure(self, text: str) -> None:
        self.calls.append("popup")

    def _shadow_observe(self, event, view) -> None:
        self.events.append(event)
        self.calls.append(f"shadow:{type(event).__name__}")

    def _shadow_view(self):
        return None

    def _shadow_job_readable(self) -> bool:
        return self._readable

    def _clear_incomplete_job_pane(self) -> None:
        self.calls.append("clear_incomplete_job_pane")


def _finished(monkeypatch, return_codes, *, readable: bool = False):
    host = _FinishHost(readable=readable)
    controller = RenderJobController(host)
    controller.return_codes = list(return_codes)
    controller.currentRenderOptions = SimpleNamespace(isPreview=True, outputPath="/out/partial.mp4")
    controller.end_painters = lambda: host.calls.append("end_painters")
    controller.freeze_card = lambda status: host.calls.append(f"card:{status}")
    monkeypatch.setattr(render_job.job, "on_job_finished", lambda page: host.calls.append("hand_over"))
    controller.finish()
    return host, controller


def test_finish_empties_the_pane_when_the_pass_did_not_complete(monkeypatch):
    """A killed pass: the hand-over still runs (its own rules are unchanged), and THEN the page is told to clear.

    The pass's output IS readable - a killed render leaves a partial file - which is exactly why "a file is there"
    cannot be the page's answer: the exit codes say the clip never completed, so the pane refuses the fragment.

    Breaks it: the pre-fix body, which claimed to keep the last painted frame and left the partial output's first frame
    (or a cancelled queue item's input) on the pane under a plate that said nothing had been processed.
    """
    host, _controller = _finished(monkeypatch, [-15], readable=True)
    assert "hand_over" in host.calls, f"the hand-over must keep its place: {host.calls}"
    assert "clear_incomplete_job_pane" in host.calls, f"a stopped pass kept its picture: {host.calls}"
    assert host.calls.index("hand_over") < host.calls.index("clear_incomplete_job_pane"), (
        f"the clear must come AFTER the hand-over fed the pane: {host.calls}")


def test_finish_keeps_the_picture_when_the_pass_completed(monkeypatch):
    """A clean pass hands its finished file to the pane and nothing clears it (the 2026-11-24 rule is untouched)."""
    host, _controller = _finished(monkeypatch, [0])
    assert "clear_incomplete_job_pane" not in host.calls, f"a completed pass lost its result: {host.calls}"
    assert host.calls.index("end_painters") < host.calls.index("hand_over"), (
        f"the painters stop before the hand-over: {host.calls}")


# --- 3. the page's clear: every painter stops, the pane is emptied --------------------------------


def test_the_stop_clear_stops_every_painter_and_empties_the_pane():
    """The finished job's three possible painters go, and the sink/pane are emptied through the page's own clear.

    Breaks it: a clear that only empties the picture while a decoder, a tail or the queue's input decoder can still
    paint the next frame over it - the pane would be fed again a tick later.
    """
    tab, pane = _stop_tab()
    tab._clear_incomplete_job_pane()

    assert pane.has_frame() is False, "the last painted frame survived the stop"
    assert pane.clears == 1, "the pane's public clear was not the one used"
    assert tab._tail_bridge.stops == 1, "the live tail was not stopped"
    assert tab._file_bridge.stops == 1, "the finished-file playback over the partial output was not stopped"
    assert tab._queue.stops == 1, "the queue decoder could repaint the item's input over the empty pane"
    assert tab._preview_playhead == 0.0, "an empty pane stands on a moment"
    assert tab.synced == 1, "the transport was not re-pushed after the clear"
    assert "Cleared" in tab.observed, "the shadow never saw the empty pane"


def test_the_plate_after_a_stop_stands_over_an_empty_pane():
    """The pair the owner asked for: where the plate is up, the pane holds nothing.

    A cancelled queue item has no produced output, so the page's own band is 0 s and the plate is up at every
    position; after the stop-clear the pane it stands over is empty.
    """
    tab, pane = _stop_tab()
    tab._clear_incomplete_job_pane()

    # The state the page pushes for a cancelled queue item: `_queue_output_missing` is true, so the band is 0 s
    # (`_produced_for_band` returns 0.0 there - pinned in `test_unprocessed_preview.py`).
    state = PreviewState(phase=PreviewPhase.READY, backend=PreviewBackendKind.QUEUE_FILE, duration=CLIP,
                         produced=0.0, playhead=3.0, played=3.0, fps=FPS)
    assert position_unprocessed(state) is True, "this state is exactly the one that shows the plate"
    assert pane.has_frame() is False, "the plate stood over a picture"


def test_a_preview_stop_leaves_an_empty_pane_and_no_plate():
    """A preview killed at 7.5 s: nothing owns the pane, so the clip's produced band is positive and no plate shows.

    The plate appears only when a moment is past what was produced; at 0 s with some band, the honest state is just
    the empty pane. The point here is that the TWO are read from the same numbers - a cleared pane cannot end up under
    a plate that claims nothing was produced.
    """
    tab, pane = _stop_tab()
    tab._clear_incomplete_job_pane()

    state = PreviewState(phase=PreviewPhase.IDLE, backend=PreviewBackendKind.NONE, duration=CLIP,
                         produced=7.5, playhead=0.0, played=None, fps=FPS)
    assert position_unprocessed(state) is False
    assert pane.has_frame() is False


# --- 4. the sibling path: a PAUSE keeps its frame -------------------------------------------------


def test_a_pause_keeps_its_frame():
    """The stop-clear must not swallow the pause: a pause holds the picture on purpose (2026-12-02 rule)."""
    tab, pane = _stop_tab()
    tab.pausedSharedMemory = SimpleNamespace(buf=[0])
    tab._set_render_controls = lambda state: None
    tab.setStatus = lambda status: None

    tab.pauseRender()

    assert tab.pausedSharedMemory.buf[0] == 1, "the backend was not told to hold"
    assert pane.has_frame() is True, "a pause cleared the picture it exists to hold"
    assert pane.clears == 0


# --- 5. the status row is written and kept, in a bounded window -----------------------------------


@pytest.fixture()
def status_tab():
    """`ProcessTab._append_status_line` over a tab built with `object.__new__`: the shipped method, no window."""
    tab = object.__new__(ProcessTab)
    tab.renderLogLines = []
    tab._render_started_mono = time.monotonic()
    tab.fps = 0
    tab.fps_value = 0.53
    tab.eta = "0:12:10"
    tab.currentFrame = 120
    tab.max_value = 493
    return tab


def _status_rows(tab):
    return [entry for entry in tab.renderLogLines if entry.level == LEVEL_STATUS]


def _tick(tab, clock, *, frame=None, fps=0.53, eta="0:12:10", advance=1.0):
    clock["t"] = clock["t"] + advance
    tab.fps_value = fps
    tab.eta = eta
    if frame is not None:
        tab.currentFrame = frame
    tab._append_status_line()


def test_n_status_rows_one_second_apart_are_all_kept(monkeypatch, status_tab):
    """Three seconds of a run leave THREE rows, newest last, above the event that preceded them.

    Breaks it: the pre-fix `_append_status_line`, which removed the previous status row before appending the new one.
    """
    clock = {"t": 0.0}
    monkeypatch.setattr(process_tab_module.time, "monotonic", lambda: clock["t"])
    status_tab.renderLogLines.append(LogLine("BACKEND: Rendering"))

    for frame in (121, 122, 123):
        _tick(status_tab, clock, frame=frame)

    rows = _status_rows(status_tab)
    assert len(rows) == 3, f"the history was replaced instead of written: {[row.text for row in rows]}"
    assert "frame 121/493" in rows[0].text and "frame 123/493" in rows[2].text, [row.text for row in rows]
    assert status_tab.renderLogLines[0].text == "BACKEND: Rendering", "the event above the rows was touched"


def test_the_status_window_is_bounded(monkeypatch, status_tab):
    """A long run keeps the LAST `LOG_STATUS_ROWS_KEPT` rows - the model cannot grow with the run's clock.

    Breaks it: an append-only history (a 10-hour render would hold 36 000 rows) and a window that drops the wrong end.
    """
    kept = ProcessTab.LOG_STATUS_ROWS_KEPT
    assert isinstance(kept, int) and kept >= 3, "the window is a named constant, and it holds a readable history"

    clock = {"t": 0.0}
    monkeypatch.setattr(process_tab_module.time, "monotonic", lambda: clock["t"])
    total = kept + 5
    # The line clamps `frame` to `max_value`, so a tab whose clip ends inside the window writes the SAME text for
    # every later second - and the duplicate-text gate then keeps only the first ~394 rows (measured: the test asked
    # for 600 and got exactly `max_value - 100 + 1`). A long window needs a clip long enough to name every second.
    status_tab.max_value = 100 + total + 1000
    for second in range(total):
        _tick(status_tab, clock, frame=100 + second)

    rows = _status_rows(status_tab)
    assert len(rows) == kept, f"the window is {kept} rows, got {len(rows)}"
    assert f"frame {100 + total - kept}/" in rows[0].text, "the OLDEST kept row is not the window's first"
    assert f"frame {100 + total - 1}/" in rows[-1].text, "the newest row is missing"
    assert all(f"frame {100 + second}/" not in row.text
               for row in rows for second in range(total - kept)), (
        "a row from before the window survived")


def test_a_paused_pane_writes_nothing_new(monkeypatch, status_tab):
    """The same numbers on the next second are the same row: no second copy, no growth.

    The cadence gate answers a row once a second; the text gate is what a paused pane needs, because its numbers do not
    move while the clock does.
    """
    clock = {"t": 0.0}
    monkeypatch.setattr(process_tab_module.time, "monotonic", lambda: clock["t"])
    _tick(status_tab, clock, frame=120)
    assert len(_status_rows(status_tab)) == 1

    for _ in range(3):
        _tick(status_tab, clock, frame=120)
    assert len(_status_rows(status_tab)) == 1, "a held pane stacked identical rows"


def test_the_status_rows_all_reach_the_console(qapp, monkeypatch, status_tab):
    """The real console at the end of the chain: the window's rows all arrive, the event above them untouched.

    `syncRenderConsole` appends the new rows; dropping the oldest one rewrites the prefix, which is the rebuild this
    file's docstring names as the once-a-second cost.
    """
    from sli_ui_toolkit.ui.widgets.composite.console_view import ConsoleView

    console = ConsoleView()
    console.set_max_lines(4000)
    status_tab.page_handles = SimpleNamespace(logs=SimpleNamespace(renderOutput=console))
    status_tab.renderLogLines.append(LogLine("BACKEND: Rendering"))
    clock = {"t": 0.0}
    monkeypatch.setattr(process_tab_module.time, "monotonic", lambda: clock["t"])
    status_tab._ensure_console_theme_relay = lambda console: None
    status_tab._console_theme_relay = None

    for frame in (121, 122, 123):
        _tick(status_tab, clock, frame=frame)
        status_tab.syncRenderConsole()

    texts = [line.text for line in console.lines()]
    assert texts[0] == "BACKEND: Rendering", texts
    status = [text for text in texts if "fps" in text]
    assert len(status) == 3, f"the console holds the window's rows, got {status}"
    assert "frame 121/493" in status[0] and "frame 123/493" in status[-1], status


def test_the_stop_clear_leaves_a_queue_item_on_the_pane():
    """A stopped pass does not clear the picture the QUEUE tab owns - its item is not that job's result.

    Breaks it: the stop path clearing unconditionally. Measured 2026-12-10 in the owner's log: `show_item` put the
    selected item back at 4.254 s, and the stopped pass's end afterwards logged "the pane is emptied - the pass stopped
    before its clip was complete", stopped the item's decoder and zeroed the playhead - so the Render Queue tab showed
    an empty field over a file that exists in full.
    """
    tab, pane = _stop_tab()
    tab._queue.owned = True
    tab._queue.shown = []
    tab._queue_pane_position = 4.254
    tab._clear_incomplete_job_pane()

    assert pane.clears == 0, "the pane's public clear ran over the queue's item"
    assert tab._queue.stops == 0, "the selected item's decoder was stopped by an unrelated job's end"
    assert tab._queue.shown == [("/in/selected.mkv", 4.254)], (
        f"the stop did not put the selected item back on the pane: {tab._queue.shown}")
    assert tab._preview_playhead == 7.5, "the queue item's remembered position was zeroed by the stop"
    # The pass's OWN painters still stop: they belong to the job that ended.
    assert tab._tail_bridge.stops == 1, "the live tail survived the stop"
    assert tab._file_bridge.stops == 1, "the finished-file playback survived the stop"


# --- 6. a stopped pass shows the CLIP, not a fragment of its output --------------------------------

def _stopped_with_input(tmp_path, *, readable: bool = True):
    """A stopped page whose job has a real INPUT and a PARTIAL output on disk - the state a cancel leaves."""
    tab, pane = _stop_tab()
    source = tmp_path / "clip.mov"
    output = tmp_path / "clip_out.mkv"
    if readable:
        source.write_bytes(b"input")
    output.write_bytes(b"partial")
    tab.currentRenderOptions = SimpleNamespace(inputFile=str(source), outputPath=str(output), isPreview=True)
    opened: list = []
    tab._start_preview_playback = opened.append
    return tab, pane, opened, str(source), str(output)


def test_a_stopped_pass_shows_the_whole_clip_in_the_original(tmp_path):
    """REPORTED 2026-12-11: after a cancel the pane showed the job's PARTIAL OUTPUT - its produced prefix as frames and
    the plate past the killed edge - instead of the clip. The clip itself goes on the pane, held, unprocessed.

    Breaks it: the 2026-12-08 clear alone (an empty pane) - the person loses the subject of the task; and the hand-over
    that opened the partial file - a fragment presented as the clip.
    """
    tab, pane, opened, source, _output = _stopped_with_input(tmp_path)

    tab._clear_incomplete_job_pane()

    assert opened == [source], f"the pane must open the job's INPUT, opened {opened}"
    assert tab._preview_paused is True, "the clip stands held, not playing"
    assert tab._preview_playhead == pytest.approx(7.5), "the clip's own moment is a position in the same clip"
    assert pane.clears == 0, "the pane is not emptied when there is a clip to show"


def test_a_stopped_pass_with_no_readable_input_still_empties_the_pane(tmp_path):
    """The fallback: no input to show means the honest empty state, exactly as the 2026-12-08 rule had it."""
    tab, pane, opened, _source, _output = _stopped_with_input(tmp_path, readable=False)

    tab._clear_incomplete_job_pane()

    assert opened == [], "nothing readable was opened"
    assert pane.has_frame() is False and pane.clears == 1
    assert tab._preview_playhead == 0.0


def test_a_stopped_preview_does_not_open_its_partial_output():
    """The hand-over itself must not open the fragment; `_clear_incomplete_job_pane` is what puts the INPUT up.

    Measured 2026-12-11: `on_job_finished` opened a preview's output whether or not the pass finished, and a killed
    preview's output is a PARTIAL file - so its produced prefix painted as frames and the plate stood past the killed
    edge, a fragment presented as the clip. The completed case keeps its hand-over untouched.
    """
    from src.preview.use_cases import job as job_use_case

    stopped = SimpleNamespace(_preview_playhead=4.0, _preview_paused=False, return_codes=[-15],
                              currentRenderOptions=SimpleNamespace(isPreview=True, outputPath="/out/partial.mp4"),
                              _restoreQueueAfterPreview=lambda: None,
                              _start_preview_playback=lambda path: setattr(stopped, "opened", path))
    stopped.opened = None
    job_use_case.on_job_finished(stopped)
    assert stopped.opened is None, f"a stopped preview opened its partial output: {stopped.opened}"
    assert stopped._preview_playhead == pytest.approx(4.0), "the position is the stop-clear's to decide, not this one's"

    finished = SimpleNamespace(_preview_playhead=4.0, _preview_paused=False, return_codes=[0],
                               currentRenderOptions=SimpleNamespace(isPreview=True, outputPath="/out/full.mp4"),
                               _restoreQueueAfterPreview=lambda: None,
                               _start_preview_playback=lambda path: setattr(finished, "opened", path))
    finished.opened = None
    job_use_case.on_job_finished(finished)
    assert finished.opened == "/out/full.mp4", "a completed preview still hands its finished file to the pane"
    assert finished._preview_playhead == 0.0, "it opens held at 0 s"


# --- 7. the engine and the page give ONE answer to a finished pass (wave W4a) ---------------------

#: The exit-code sets a pass can end with, including the ones the brief names: no job ran, a clean job, two clean jobs,
#: a kill from outside, a plain failure, the Windows ncnn crash code `finish` already accepts, and a pass of two jobs
#: where one was killed.
PASS_EXIT_CODE_SETS = ([], [0], [0, 0], [-15], [1], [3221225477], [0, -15])


@pytest.mark.parametrize("return_codes", PASS_EXIT_CODE_SETS, ids=lambda codes: f"codes={codes}")
def test_the_engine_and_the_page_answer_a_finished_pass_the_same_way(return_codes):
    """The gate: rule 6's hand-over and `pane_keeps_its_frame` are one verdict, row by row.

    Red before (wave W4a, on the W3.5 tip): the engine read only `readable`, so a pass killed from outside (`-15`), a
    cancelled or crashed one still has a PARTIAL file at the output path and rule 6 handed the pane to it while the
    page cleared the pane - two answers to one question. The event now carries the page's verdict (`completed`), and
    the engine hands over only when the pass completed AND there is a file to hand over to.
    """
    state = EngineState(source=Source.TAIL, serial=7, paused=True, has_picture=True, moment=4.0,
                        picture_serial=7)
    finished, _effects = step(state, JobFinished(readable=True, completed=pane_keeps_its_frame(return_codes)))
    hands_over = finished.source is Source.FILE
    keeps = pane_keeps_its_frame(return_codes)
    assert hands_over == keeps, (
        f"codes {return_codes}: the engine {'handed the pane to the file' if hands_over else 'kept the picture'} "
        f"while pane_keeps_its_frame says {'keep' if keeps else 'clear'}")


@pytest.mark.parametrize("return_codes,expected", [([-15], False), ([1], False), ([0, -15], False),
                                                   ([0], True), ([], True)],
                         ids=["-15", "1", "0-and-15", "0", "no-job"])
def test_finish_reports_the_page_verdict_on_the_finished_event(monkeypatch, return_codes, expected):
    """The event carries `pane_keeps_its_frame`'s answer, not only "a file is there".

    A killed pass still leaves a PARTIAL file, so `readable` is True for every row here; `completed` is what the
    engine's rule 6 reads, and the page's own clear puts the job's INPUT up for the rows where it is False.
    """
    host, _controller = _finished(monkeypatch, return_codes, readable=True)
    event = host.events[-1]
    assert isinstance(event, JobFinished), f"the shadow was told about {type(event).__name__}, not the finish"
    assert event.readable is True, "the partial file of a killed pass is still a readable file"
    assert event.completed is expected, f"codes {return_codes}: completed={event.completed!r}"
    assert ("clear_incomplete_job_pane" in host.calls) is (not expected), (
        f"codes {return_codes}: the pane was cleared by the same verdict the event carries: {host.calls}")
