"""The render job's owner: the start's order, the finish's order, and the one result token.

Phase 5b-4 moved `ProcessTab.run` / `renderToPipeThread` / `guiChangesOnRenderCompletion` / the start hold and the run
card into `src/preview/render_job.py`. The three contract suites (`test_process_tab_queue_start`,
`test_run_card_lifecycle`, `test_preview_after_start`) pin the PAGE's behaviour unchanged; this module pins the new
object's own contract, which those suites cannot see:

* **the start** prepares the page's block, applies the hold and spawns exactly ONE worker - and the person's question
  comes first, so a refused start reaches none of that;
* **the finish** stops the painters, freezes the card and hands the pane over, in that order (the tail must stop before
  the card states the run's last numbers, and the finished file opens after both);
* **the generation** rises at the two landing sites the job owns - a queue row that starts, and a seek a route actually
  served - and never on a refusal (audit 2026-11-27 §6.3).

Offscreen, no window and no process: the host is a double that records every call the controller makes, and the worker
is a plain `Thread` double injected at the seam the shipped page uses (`spawn_render_worker`), exactly as
`test_process_tab_queue_start` fakes `ProcessTab.Thread`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

# The app and the backend both live in a `src` namespace package: the suite's conftest puts the backend first, so the
# app root goes first for this module (the same preamble as `test_display_wiring.py` / `test_preview_after_start.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.jobs import render_job  # noqa: E402
from src.jobs.render_job import RenderJobController  # noqa: E402
from src.preview.source_register import SourceRegister  # noqa: E402
from src.preview.use_cases import seek  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


# --- fakes ------------------------------------------------------------------------------------------


class _Thread:
    """`threading.Thread` as the start's seam uses it: constructed and started, never run here."""

    made: list["_Thread"] = []

    def __init__(self, target=None, **_ignored) -> None:
        self.target = target
        self.started = False
        _Thread.made.append(self)

    def start(self) -> None:
        self.started = True


class _Bridge:
    """The display channel as the job drives it: this job's loan, the pending seek and the block's release."""

    def __init__(self, *, installed: bool = True) -> None:
        self._installed = bool(installed)
        self.loans: list[float | None] = []
        self.cleared = 0
        self.resets = 0

    def installed(self) -> bool:
        return self._installed

    def start_loan(self, fraction) -> None:
        self.loans.append(fraction)

    def clear_pending(self) -> None:
        self.cleared += 1

    def reset_loan(self) -> None:
        self.resets += 1


class _Widget:
    def __init__(self) -> None:
        self.enabled = True

    def setEnabled(self, value) -> None:      # noqa: N802 - Qt's spelling
        self.enabled = bool(value)


class _Queue:
    """The queue row source the worker reads live: one row, then nothing pending."""

    def __init__(self, rows=()) -> None:
        self.rows = list(rows)
        self.finished: list[tuple] = []

    def take_next_pending(self):
        return self.rows.pop(0) if self.rows else None

    def mark_finished(self, row, *, ok, error) -> None:
        self.finished.append((row, bool(ok), error))


class _Popen:
    """`subprocess.Popen` for one job that prints nothing and exits 0."""

    def __init__(self, command, **kwargs) -> None:
        self.command = list(command)
        self.kwargs = kwargs
        self.stdout = SimpleNamespace(readline=lambda: "")

    def wait(self) -> int:
        return 0

    def poll(self):
        return 0


class _Ticket:
    def __init__(self) -> None:
        self.route = None
        self.refusals: list[str] = []
        self.open = True

    def decide(self, **fields) -> None:
        self.route = fields.get("route")

    def refused(self, reason: str) -> None:
        self.refusals.append(reason)
        self.open = False

    def watch(self, seconds) -> None:
        pass


class _Session:
    """The pane's press session as the seek route drives it."""

    def __init__(self) -> None:
        self.tickets: list[_Ticket] = []
        self.watches: list[float] = []

    def press(self, **_fields) -> _Ticket:
        ticket = _Ticket()
        self.tickets.append(ticket)
        return ticket

    def watch(self, seconds) -> None:
        self.watches.append(float(seconds))


class _Tail:
    """The live tail as the seek route drives it: what it has produced, and where it was asked to go."""

    def __init__(self, *, produced: float = 0.0) -> None:
        self.produced_seconds = float(produced)
        self.seeks: list[float] = []

    def seek(self, target) -> None:
        self.seeks.append(float(target))


class _Host:
    """The page as the job calls it: every call is recorded, and the seven declared accessors are here too."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._bridge = _Bridge()
        self.settings = SimpleNamespace(readSettings=lambda: self.calls.append("readSettings"))
        self.parent = SimpleNamespace(enableProcessPage=lambda: self.calls.append("enableProcessPage"))
        self.page_handles = SimpleNamespace(
            general=SimpleNamespace(outputFileText=_Widget(), inputFileText=_Widget()))
        self._queue = SimpleNamespace(forget_released_playback=lambda: self.calls.append("forget_playback"))
        #: Page fields the moved bodies read and write (the job writes them through `_set_host`).
        self.userKilled = False
        self._render_failures: list[str] = []
        self._backend_last_error = ""
        self._backend_reason = ""
        self._preview_paused = False
        self._preview_playhead = 0.0
        self._render_started_mono = None
        self.currentFrame = 0
        self.max_value = 0
        self.fps = 0
        self.fps_value = 0.0
        self.eta = 0
        self.isPreview = False
        self.currentRenderOptions = None
        self.renderProcess = None
        self._source_register = SourceRegister(8)
        self._live_tail = None
        self._preview_decoder = None
        self._display = None
        self._press = None
        self._press_session = _Session
        self._log_filter = None
        self.renderLogLines: list = []
        self._log_status_entry = None

    # -- the seven declared accessors -----------------------------------------------------------------

    def display(self):
        return self._bridge

    def tail(self):
        return self._bridge

    def file(self):
        return self._bridge

    def sink(self):
        return "sink"

    def pane(self):
        return None                     # no window: the hold is applied inline, as on a harness double

    def update_page(self) -> None:
        self.calls.append("update_page")

    def log_line(self) -> None:
        self.calls.append("log_line")

    # -- the page methods the moved bodies already called ---------------------------------------------

    def checkForOverwrite(self, queue) -> bool:
        self.calls.append("checkForOverwrite")
        return True

    def _open_render_queue_tab_on_start(self, queue) -> None:
        self.calls.append("open_queue_tab")

    def _stop_preview_playback(self) -> None:
        self.calls.append("_stop_preview_playback")

    def _stop_live_tail(self) -> None:
        self.calls.append("_stop_live_tail")

    def _ensure_queue(self):
        return self._queue

    def _sync_preview_transport(self) -> None:
        self.calls.append("_sync_preview_transport")

    def setStatus(self, text: str) -> None:
        self.calls.append(f"status:{text}")

    def _set_render_controls(self, state: str) -> None:
        self.calls.append(f"controls:{state}")

    def startDiscordRPC(self) -> None:
        self.calls.append("startDiscordRPC")

    def _prepare_display_state(self) -> None:
        self.calls.append("_prepare_display_state")

    def startGUIUpdate(self) -> None:
        self.calls.append("startGUIUpdate")

    def spawn_render_worker(self, target) -> None:
        """The page's one `Thread(...)` site: here it is the injectable double."""
        self.calls.append("spawn")
        _Thread(target=target).start()

    def borders_box(self, line: str):
        return None

    def notify_failure(self, text: str) -> None:
        self.calls.append("popup")
        self.popup = str(text)

    def _show_finished_job_on_queue_pane(self) -> None:
        self.calls.append("_show_finished_job_on_queue_pane")

    def _sync_render_status(self) -> None:
        self.calls.append("_sync_render_status")

    def _reset_press_for_job(self) -> None:
        self.calls.append("_reset_press_for_job")

    def _close_display_state(self) -> None:
        self.calls.append("_close_display_state")

    def _shadow_observe(self, event, view) -> None:
        self.calls.append(f"shadow:{type(event).__name__}")

    def _shadow_view(self, **_kwargs):
        return None

    def _shadow_job_readable(self) -> bool:
        return False

    def _preview_enabled(self) -> bool:
        return False

    def _followable(self, options) -> bool:
        return False

    def refreshQueueRows(self) -> None:
        self.calls.append("refreshQueueRows")

    def build_command(self, options, preflight_extra_frames: int = 0):
        self.calls.append("build_command")
        return ["rve-backend", str(options.inputFile)]

    def _annotate_build_line(self, line: str) -> str:
        return line

    def createPausedSharedMemory(self) -> None:
        self.calls.append("createPausedSharedMemory")

    def closePausedSharedMemory(self) -> None:
        self.calls.append("closePausedSharedMemory")

    def onRenderCompletion(self) -> None:
        self.calls.append("onRenderCompletion")

    def _request_display_seek(self, fraction, *, hold: bool) -> bool:
        self.calls.append("request_display_seek")
        return True

    def _restoreQueueAfterPreview(self) -> None:
        self.calls.append("_restoreQueueAfterPreview")

    def _clip_duration(self, owner=None) -> float:
        return 10.0

    def _live_produced_fraction(self) -> float:
        return 0.5

    def _live_timeline(self, edge: float) -> float:
        return 10.0


def _job(host=None):
    """A controller over the recording host, with the page's mint hook wired to the controller's token."""
    host = host or _Host()
    controller = RenderJobController(host)

    def mint() -> int:
        host.calls.append("mint")
        return controller.generation()

    host._next_result_generation = mint
    return controller, host


def _row(name: str = "clip.mkv", *, preview: bool = False):
    return SimpleNamespace(inputFile=f"/in/{name}", outputPath=f"/out/{name}", isPreview=preview,
                           videoFrameCount=120, interpolateTimes=2, videoFps=24)


# --- row 1: the start prepares the block, holds, and spawns ONE worker -------------------------------


def test_start_prepares_the_block_holds_and_spawns_exactly_one_worker(monkeypatch):
    """`run`'s body: the question, the tab, the card, the block, the hold, then exactly one worker.

    The order is the contract, not the sequence of lucky calls: the pane's block exists before the worker does (a frame
    published into a block nobody sized is a lost first frame), and the hold is written on the GUI thread before the
    worker can paint into the gap.

    Breaks it: a start that spawns before `_prepare_display_state` (the worker would `Popen` into an unallocated
    block), one that leaves the transport playing (autoplay, user 2026-12-02), one that spawns twice, and one that
    reaches any of it after the person said "No" to the overwrite question.
    """
    _Thread.made.clear()
    controller, host = _job()
    queue = _Queue([_row()])

    controller.start(queue)

    assert _Thread.made and len(_Thread.made) == 1, f"the start must spawn exactly one worker: {len(_Thread.made)}"
    assert _Thread.made[0].started is True, "the worker was constructed but never started"
    assert host.calls[0] == "checkForOverwrite", f"the question must come first: {host.calls[:3]}"
    assert host.calls.index("_prepare_display_state") < host.calls.index("spawn"), (
        f"the worker was spawned before the pane's block existed: {host.calls}")
    held_at = host.calls.index("spawn")
    assert host._preview_paused is True, "the start left the transport playing"
    assert host._preview_playhead == 0.0, "the start did not stand on 0 s"
    assert "controls:running" in host.calls[:held_at], "the transport pair was not switched to running before the pass"

    # THE WORKER'S TARGET IS THE PASS BODY, for the queue the caller handed in - and running it is what reads the rows.
    ran: list = []
    controller.worker = lambda given: ran.append(given)
    _Thread.made[0].target()
    assert ran == [queue], f"the worker target does not run the pass for this queue: {ran}"

    # THE REFUSED QUESTION: none of the above, not even the tab (user 2026-11-28: a "No" leaves the window as it was).
    _Thread.made.clear()
    controller, host = _job()
    asked: list = []
    host.checkForOverwrite = lambda queue: asked.append(queue) or False
    controller.start(_Queue([_row()]))
    assert _Thread.made == [], "a refused start still spawned the render pass"
    assert asked, "the refused start never asked the person"
    assert host.calls == [], f"a refused start changed the page: {host.calls}"


# --- row 2: the finish stops the painters, freezes the card, then hands over -------------------------


def test_finish_stops_the_painters_freezes_the_card_and_hands_over_in_that_order(monkeypatch):
    """`guiChangesOnRenderCompletion`'s body: painters, then the card's last numbers, then the finished file.

    The tail must stop before the block is released (its queued frames would paint over the finished picture), and the
    card must freeze the run's OWN counters - read `finish`'s numbers here, the widget half is
    `test_run_card_lifecycle`'s - before the hand-over replaces what the pane shows. `log_line` pushes the accumulated
    console before the hand-over's own lines, as the page always did.

    Breaks it: a finish that hands the file over before the block is released, one that freezes the card from cleared
    counters (`0 / 0`, `0 %`), and one that skips the painters (a tail outliving its job paints its lagging cluster over
    the finished export - measured live 2026-11-24).
    """
    controller, host = _job()
    host.currentRenderOptions = SimpleNamespace(isPreview=False, outputPath="/out/clip.mkv")
    host.max_value = 493
    host.currentFrame = 493
    host.fps = 24
    host._render_started_mono = time.monotonic() - 754.0        # 0:12:34 elapsed
    controller.return_codes = [0]

    monkeypatch.setattr(render_job.job, "on_job_finished", lambda page: host.calls.append("hand_over"))

    controller.finish()

    calls = host.calls
    assert "hand_over" in calls, f"the finish never handed the pane over: {calls}"
    assert calls.index("_reset_press_for_job") < calls.index("_close_display_state") < calls.index("hand_over"), (
        f"the painters were not stopped before the hand-over: {calls}")
    assert calls.index("_close_display_state") < calls.index("status:Idle") < calls.index("hand_over"), (
        f"the card was frozen before the block was released, or after the hand-over: {calls}")
    assert calls.index("log_line") < calls.index("hand_over"), f"the console push came after the hand-over: {calls}"
    assert host._bridge.resets == 1, "the job's one-frame loan outlived its block"
    assert host._bridge.cleared == 1, "the pending seek was not dropped with the block"

    # THE CARD KEEPS THE RUN'S LAST NUMBERS, with the honest state word (never a stale `Rendering`).
    assert controller._run_card_final == (493, 493, 100, "", "24.0", "Idle", "0:12:34"), (
        f"the finished card lost the run's numbers: {controller._run_card_final!r}")
    assert host._render_started_mono is None, "the render clock outlived the pass"
    assert host.page_handles.general.inputFileText.enabled is True
    assert "popup" not in calls, f"a successful pass must not raise the failure popup: {calls}"


def test_a_failed_pass_names_the_cause_in_one_popup(monkeypatch):
    """The popup is the page's (`notify_failure`), and the sentence is the job's: the code's meaning plus the line.

    Breaks it: a finish that keeps the old "check the logs" text (user 2026-11-27: a `-15` kill read as nothing at
    all), and one that shows a popup per failed row instead of one per pass.
    """
    controller, host = _job()
    host.currentRenderOptions = SimpleNamespace(isPreview=False, outputPath="/out/clip.mkv")
    host._render_failures = ["the render process was killed by SIGTERM (earlyoom)"]
    controller.return_codes = [-15]
    monkeypatch.setattr(render_job.job, "on_job_finished", lambda page: None)

    controller.finish()

    assert host.calls.count("popup") == 1, f"one popup per finished pass: {host.calls}"
    assert host.popup.startswith("Rendering failed: ")
    assert "SIGTERM" in host.popup and "earlyoom" in host.popup, host.popup
    assert "check the logs" not in host.popup.lower()
    assert controller._run_card_final[-2] == "Failed", controller._run_card_final


# --- row 3: the generation rises at landing sites only -----------------------------------------------


class _ShortPopen(_Popen):
    """A backend that stated the full total, then exited 0 after fewer frames (its reader stopped early)."""

    def __init__(self, command, **kwargs) -> None:
        super().__init__(command, **kwargs)
        lines = iter([
            "BACKEND: Total Output Frames: 9752\n",
            "BACKEND: Time to complete render: 4.0\n",
        ])
        self.stdout = SimpleNamespace(readline=lambda: next(lines, ""))


def test_a_clean_exit_short_of_the_stated_total_is_failed_not_finished(monkeypatch):
    """A zero exit code is not a finished clip: the row must fail when fewer frames than the backend stated landed.

    Measured 2026-12-14 on a denoise render: the reader treated a dead pipe as EOF, the backend exited 0, the queue
    row said `Finished 100%` and the card printed `frame 6377 / 9752`; the output file held 6377 packets (265.888 s
    of 406.74 s). The worker now compares the last rendered frame count against the renderer's own stated total.
    """
    monkeypatch.setattr(render_job.subprocess, "Popen", _ShortPopen)
    controller, host = _job()
    host.currentFrame = 6377
    queue = _Queue([_row()])
    controller.worker(queue)
    assert queue.finished and queue.finished[0][1] is False, f"an incomplete render was marked finished: {queue.finished}"
    assert queue.finished[0][2] == "renderer stopped after 6377 of 9752 frames"


def test_one_start_renders_every_pending_row_in_the_queue(monkeypatch):
    """The pass takes the live queue one row at a time: a second pending row starts after the first ends.

    The log of run (5) at 2026-12-14 showed one backend process for one pending row; this pins the loop itself so
    "it stopped after the first job" can never be a silent worker-loop exit. Rows queued mid-run are covered by
    tests/queue/test_render_queue_add_during_run.py.
    """
    spawned: list = []

    class _CountingPopen(_Popen):
        def __init__(self, command, **kwargs) -> None:
            super().__init__(command, **kwargs)
            spawned.append(list(command))

    monkeypatch.setattr(render_job.subprocess, "Popen", _CountingPopen)
    controller, host = _job()
    first, second = _row("a.mkv"), _row("b.mkv")
    queue = _Queue([first, second])

    controller.worker(queue)

    assert len(spawned) == 2, f"the pass did not start the second pending row: {spawned}"
    assert [entry[0] for entry in queue.finished] == [first, second]
    assert all(entry[1] for entry in queue.finished), queue.finished
    assert "onRenderCompletion" in host.calls


def test_the_gpu_yield_setting_reaches_the_backend_environment(monkeypatch):
    """The Advanced tab's `gpu_yield_percent` becomes the child's `RVE_GPU_YIELD_PERCENT`; 0 adds nothing.

    The backend reads the env itself (`utils/GpuPacing.py`), so the switch only has to travel with the spawn. `0` is
    the shipped default and must leave the environment untouched, or every render would carry a dead variable.
    """
    monkeypatch.setattr(render_job.subprocess, "Popen", _Popen)
    controller, host = _job()
    host.settings.settings = {"gpu_yield_percent": "10"}
    controller.worker(_Queue([_row()]))
    assert controller.renderProcess.kwargs["env"]["RVE_GPU_YIELD_PERCENT"] == "10"

    controller, host = _job()
    host.settings.settings = {"gpu_yield_percent": "0"}
    controller.worker(_Queue([_row()]))
    assert "RVE_GPU_YIELD_PERCENT" not in controller.renderProcess.kwargs["env"]


def test_a_frozen_build_popen_environment_restores_original_library_path(monkeypatch):
    """The render child gets the sanitized env: no bundled lib dir and no `_ORIG` marker when frozen."""
    monkeypatch.setattr(render_job.subprocess, "Popen", _Popen)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", "/opt/rve/_internal", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rve/_internal:/usr/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    controller, host = _job()
    host.settings.settings = {"gpu_yield_percent": "0"}

    controller.worker(_Queue([_row()]))

    env = controller.renderProcess.kwargs["env"]
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env


def test_the_generation_rises_on_a_job_start_and_a_served_seek_and_never_on_a_refusal(monkeypatch):
    """The ONE result token: a queue row that starts mints, a seek a route served mints, a refusal mints nothing.

    Audit 2026-11-27 §6.3: the bump used to run at the top of the press, so a press nothing could answer took
    generation 7 -> 8 and cleared the compare register while the screen did not move. The job's own landing site is
    the row's start - minted before the process exists, so every frame of the job is stamped with it.

    Breaks it: a mint at the attempt instead of the landing (the refusal row below would rise), a mint per frame, and a
    start that never mints (the job's first pictures would belong to the previous file's generation).
    """
    monkeypatch.setattr(render_job.subprocess, "Popen", _Popen)
    controller, host = _job()

    # A REFUSED PRESS: a preview with no block, no tail and no decoder - there is no route, so nothing moves.
    host.isPreview = True
    host._source_register.offer(1.0, object(), "decoder", generation=0)
    before = controller._result_generation
    assert seek.on_preview_seek(host, 0.4) is False, "the fixture's press was answerable; the refusal row is moot"
    assert controller._result_generation == before, "a refused press minted a token"
    assert "mint" not in host.calls, f"the refused press reached the mint: {host.calls}"
    assert len(host._source_register) == 1, "a refused press destroyed the compare register"

    # A SERVED PRESS: the live tail takes the target, and the route mints exactly once for it.
    host._live_tail = _Tail(produced=5.0)
    assert seek.on_preview_seek(host, 0.5) is True, "the tail route did not take a press it could answer"
    assert controller._result_generation == before + 1, "a served press did not mint"
    assert host._live_tail.seeks == [pytest.approx(5.0)], host._live_tail.seeks
    assert host.calls.count("mint") == 1, f"one mint per served press, not more: {host.calls}"

    # A JOB START: the first row mints before its process exists, so the pass stamps its frames from that number.
    host.calls.clear()
    started_at = controller._result_generation
    controller.worker(_Queue([_row()]))
    assert controller._result_generation == started_at + 1, (
        f"the job start did not mint one token: {started_at} -> {controller._result_generation}")
    assert host.calls.index("mint") < host.calls.index("build_command")
    assert controller.return_codes == [0], f"the fake process did not close the pass cleanly: {controller.return_codes}"


def test_start_snapshots_pending_process_page_edits_for_the_worker(monkeypatch):
    """The Fast combo lives on the Process page and is pending until Apply; the pass must snapshot it on the GUI thread."""
    _Thread.made.clear()
    controller, host = _job()
    seen = []

    class _SettingsTab:
        def pending_changes(self):
            seen.append("pending")
            return {"quality_preset": "fast"}

    host.parent = SimpleNamespace(enableProcessPage=lambda: None, settingsTab=_SettingsTab())
    controller.worker = lambda queue: None

    controller.start(_Queue([_row()]))

    assert seen == ["pending"], "the pending harvest was not read at start"
    assert host._render_pending_settings == {"quality_preset": "fast"}
    assert "readSettings" in host.calls, "the store was not still re-read for the pass"
