"""The render job's owner: the worker thread, the process, the generation token, the return codes and the run card.

Moved out of ``ProcessTab`` (phase 5b-4). The page used to keep the job's state in fields three thousand lines away
from the methods that moved them - ``run`` opened the pass, ``renderToPipeThread`` was the thread body,
``guiChangesOnRenderCompletion`` closed it, and the run card's snapshot sat in another block entirely. One object now
owns those facts and the order they move in; the page keeps what a job may NOT own: the widgets, the console, the
queue, the compare, the display gates and the progress policy.

The bodies are the page's old ones with only ``self`` changed: ``self`` is this controller, and page work goes through
``self._host``. The order of every call inside ``start``/``worker``/``finish`` is the page's order, unchanged. The
worker is still one plain ``threading.Thread`` - built by the host's ``spawn_render_worker``, which is the one place
``Thread`` is constructed, so a harness that fakes ``ProcessTab.Thread`` still controls the pass - and the start hold is
still scheduled on the pane widget (``QTimer.singleShot(0, pane, ...)``), never written from the worker.

The host is injected in ``__init__``; this module never imports ``ProcessTab``, so there is no import cycle. Its
declared surface is seven calls - ``display()``, ``tail()``, ``file()``, ``sink()``, ``pane()``, ``update_page()`` and
``log_line()`` - plus the page methods the moved bodies already called, which keep their names. No display gate, no
compare rule and no queue decision lives here: the controller asks those surfaces, in the page's own order.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass

from PySide6.QtCore import QObject

from ..preview.diagnostics import log
from ..constants import PLATFORM
from ..ui.files import output_path as output_path_io
from ..ui.render.inference_limit import backend_environment, limit_process
from ..ui.render.render_failure import describe_exit, describe_failure
from ..ui.render.render_log import LiveStatus, RenderLogFilter
from ..preview.transport.channel import format_eta
from ..preview.engine import JobFinished, JobStarted, SerialMinted
from ..preview.inputs import inputs_of
from ..preview.owner import owner_of
from ..preview.port import PreviewHostPort
from ..preview.shadow import MismatchView, ShadowEngine
from ..preview.state import PreviewBackendKind
from ..preview.use_cases import job
from ..render_jobs import fps_number

__all__ = ["PassVerdict", "RenderJobController", "job_ok", "pane_keeps_its_frame", "pass_verdict"]


#: The exit codes a completed pass may carry: a clean 0, and the Windows ncnn code the backend reports as success.
COMPLETED_EXIT_CODES = (0, 3221225477)


def job_ok(code, failure: str = "") -> bool:
    """Whether ONE job of a pass exited cleanly: an accepted code AND no failure line of its own.

    The worker's own answer (`render_job`'s reader loop): a backend that printed `Error ...`/`Traceback` and then
    exited 0 did not process the clip, and the row must say so.
    """
    return code in COMPLETED_EXIT_CODES and not failure


@dataclass(frozen=True)
class PassVerdict:
    """THE one verdict of a finished pass: what the log says, what the card says, what the pane keeps.

    Three consumers used to answer "did this pass succeed" independently - the worker (`job_ok`, which knew the
    backend's own failure line), the log/card (`all(codes) or userKilled`, which knew neither the failure nor that an
    empty code list is not a success), and the pane (`pane_keeps_its_frame`, codes only). Measured 2026-12-12 on the
    user's log: a SIGTERM at 4.5 s printed `render failed: ... SIGTERM`, then `All render processes completed
    successfully`, and the pane kept a frame of a clip that was never produced - three answers to one question.

    * `completed` - every job exited with an accepted code AND the pass recorded no failure line;
    * `stopped` - the person stopped it (the ✕). NOT a failure, but NOT "completed successfully" either;
    * `failed` - neither: the pass stopped before its clip, and the person must be told;
    * `keep_frame` - may the pane keep its last picture: a completed pass may, and a pass with NO job at all may too
      (there is no picture of this pass to clear).
    """

    completed: bool
    failed: bool
    stopped: bool
    keep_frame: bool


def pass_verdict(return_codes, *, failures=(), user_killed: bool = False) -> PassVerdict:
    """By the pass's own facts, the verdict above - one reading for the log, the card, the popup and the pane."""
    codes = [int(code) for code in (return_codes or ())]
    recorded = bool(failures)
    completed = bool(codes) and all(job_ok(code) for code in codes) and not recorded
    stopped = bool(user_killed) and not completed
    return PassVerdict(
        completed=completed,
        # `[]` (no job ran) is neither a success nor a failure: there is no pass to judge.
        failed=bool(codes) and not completed and not stopped,
        stopped=stopped,
        # `[]` keeps: no job ran, so there is no result of this pass to take off the pane.
        keep_frame=completed or not codes,
    )


def pane_keeps_its_frame(return_codes, *, failures=()) -> bool:
    """Whether a finished pass may leave its last picture on the pane: only a COMPLETED clip may.

    Anything else - a kill from outside (`-15`, the memory killer or the transport's cross), a cancel, a crash, a
    backend error line - stopped before the clip was complete, so the pane has no result to keep. The rule is
    `pass_verdict`'s (`keep_frame`), not a second spelling of the code check.
    """
    return pass_verdict(return_codes, failures=failures).keep_frame


class RenderJobController(QObject):
    """The render job's state and behaviour. Construction-time host injection, no import of the page."""

    def __init__(self, host) -> None:
        super().__init__()
        self._host = host
        #: The job's process (`subprocess.Popen`), or None before the first render. One job at a time: the worker
        #: replaces it per queue row, and every reader (the run card's fallback poster, the seek's answerer, the
        #: completion path) asks THIS field rather than a copy.
        self.renderProcess = None
        #: The queue row the live job came from, or None. The completion path reads it (`isPreview`, `outputPath`)
        #: after the process is gone, so it outlives the row's own state.
        self.currentRenderOptions = None
        #: One exit code per job of the pass, in the order the jobs ended. The completion path's success rule and the
        #: failure popup both read it.
        self.return_codes: list[int] = []
        #: The generation of the pane's current result: a new render/file/seek starts the next one, and both pictures
        #: must belong to it. Minted here (`generation`) at landing sites only, never by an attempt that was refused.
        self._result_generation = 0
        #: The once-a-second status row's own clock (`LiveStatus`): the tick asks it for a line at most once a second,
        #: and a new job resets it so the previous job's second is not this one's.
        self._live_status = LiveStatus()
        #: The run-card tuple last handed to the pane (`_run_card_values`), so the 100 ms tick only repaints a card
        #: when one of its numbers moved; `("idle",)` after the reset, so the reset itself happens once.
        self._run_card_state = None
        #: The FINISHED job's card (`freeze_card`), or None. A job that ended leaves its last numbers on the card
        #: (measured 2026-12-02): `493 / 493`, `100 %`, the final rate, the total elapsed - with the honest state word, never a stale
        #: `Rendering`. It is a SNAPSHOT because `currentFrame`/`max_value`/`fps`/`eta` keep being the next job's own
        #: numbers; the reset is the exception and has three explicit owners (another render starts, the queue is
        #: cleared, a clip is loaded anew).
        self._run_card_final = None

    # -- the declared host surface --------------------------------------------------------------------

    def display(self):
        """The pane's display block and the chain over it (the page owns the handle and the gates)."""
        return self._host.display()

    def tail(self):
        """The live tail's follower (the page owns the decoder and its thread)."""
        return self._host.tail()

    def file(self):
        """The finished-file follower (the page owns the decoder and its clock)."""
        return self._host.file()

    def sink(self):
        """The pane's ONE presenter (the page owns the policy it asks)."""
        return self._host.sink()

    def pane(self):
        """The widget the result is painted on; None when there is no pane to hold."""
        return self._host.pane()

    def update_page(self) -> None:
        """Repaint the readouts a job change just moved (the page's run-card pass is their one writer)."""
        self._host.update_page()

    def log_line(self) -> None:
        """Push the console lines a finished job left behind (the page's one console writer)."""
        self._host.log_line()

    # -- the page's fields the moved bodies own the WRITE of ------------------------------------------

    def _set_host(self, name: str, value) -> None:
        """Write a fact the host owns (a page field), never a field of this controller's."""
        setattr(self._host, name, value)

    def _host_field(self, name, default=None):
        """Read a fact the host owns (a page field), with the default a missing one answers."""
        return getattr(self._host, name, default)

    @property
    def _source_register(self):
        """The compare's register: the host's, read here only because the mint clears it (one token, one clear)."""
        return getattr(self._host, "_source_register", None)

    # -- the ONE result token -------------------------------------------------------------------------

    def generation(self) -> int:
        """Mint the next result generation: the job/file/seek that landed owns this number.

        The rule and the register clear are `use_cases/job.next_result_generation`'s, unchanged - the controller is
        the user of ``_result_generation`` now, so it is handed in as the tab that function reads. The page's
        ``_next_result_generation`` is the one caller that also announces the mint to the shadow (plan P3d).
        """
        return int(job.next_result_generation(self))

    # -- the run card ---------------------------------------------------------------------------------

    def start_card(self) -> None:
        """A NEW render starts: the previous job's frozen card is replaced by this pass's own numbers.

        (measured 2026-12-02). The counters are zeroed here rather
        than when the first status record lands, so the card reads this pass from its first tick and can never show the
        previous job's `100 %` under a fresh `Preparing`. `fps` is zero for the honest reason the report line gives: a
        rate measures FRAMES, and this pass has rendered none.
        """
        self._run_card_final = None
        self._run_card_state = None
        self._set_host("currentFrame", 0)
        self._set_host("max_value", 0)
        self._set_host("fps", 0)
        self._set_host("fps_value", 0.0)
        self._set_host("eta", 0)
        self._set_host("reused_frames", 0)
        self._set_host("processed_frames", 0)
        self._set_host("_render_started_mono", time.monotonic())

    def freeze_card(self, status: str) -> None:
        """The pass is over: keep its LAST numbers on the card, with the state word the job actually ended in.

        The one place that decides what a finished render leaves on the plate (measured 2026-12-02). `Idle`/`Failed` is the honest word for "this job is not running"; `Rendering` would be the lie the
        old `_render_started_mono`-cleared branch existed to prevent. The reset this replaces is now the EXCEPTION, and
        `clear_card` is its only writer (another render starts, the queue is cleared, a clip is loaded anew).
        """
        started = self._host_field("_render_started_mono")
        total = max(0, int(self._host_field("max_value", 0) or 0))
        frame = max(0, int(self._host_field("currentFrame", 0) or 0))
        if total:
            frame = min(frame, total)
        percent = int(round(100.0 * frame / total)) if total else 0
        elapsed = format_eta(max(0.0, time.monotonic() - started)) if started is not None else "0:00:00"
        eta = self._host_field("eta", 0)
        # The card's ONE fps spelling (`24.0`, not the int copy `self.fps`): the finished job froze `24` while the
        # live tick printed `24.0`, so the decimal vanished the moment the pass ended (measured 2026-12-14).
        fps = fps_number(self._host_field("fps_value", 0.0) or self._host_field("fps", 0))
        self._run_card_final = (
            frame,
            total,
            percent,
            str(eta) if eta else "",
            fps,
            str(status),
            elapsed,
        )
        self._host.setStatus(str(status))
        self._set_host("_render_started_mono", None)
        self.update_page()

    def clear_card(self) -> None:
        """Return the card to its idle plate - the state half of the page's `_reset_run_card` (the EXCEPTION).

        The page keeps the widget half (`reset_run_status` on the settings page): the card is its plate, this object
        only owns the snapshot the page's ``_update_run_card`` compares against. Its three owners are the same ones
        the page names: another render starts, the queue is cleared, a clip is loaded anew.
        """
        if getattr(self, "_run_card_final", None) is None:
            return                  # nothing frozen: the tick's own idle branch already owns the card
        self._run_card_final = None
        self._run_card_state = ("idle",)

    # -- the start: `ProcessTab.run`'s body ------------------------------------------------------------

    def start(self, renderQueue, *, confirm_overwrite: bool = True):
        """Run the queue. `confirm_overwrite=False` means the caller already asked the person.

        The window asks BEFORE it touches the page (`startRender`), so the modal no longer arrives after the UI has
        switched to "rendering"; this flag keeps the direct callers (and the tests) on the old single-call contract.
        """
        host = self._host
        # THE QUESTION FIRST, for every caller: nothing below this line may run before the person has said yes. It
        # used to sit after the transport was switched to "running" and the pane's playback was stopped, so a "No" had
        # to undo a state nobody had asked for (and the window's own path had already disabled the page).
        if confirm_overwrite and not host.checkForOverwrite(renderQueue):
            return

        # USER (2026-12-02): a queue render opens on the Render Queue tab. It sits AFTER the question - a "No" leaves
        # the window exactly as it was, tab included - and BEFORE any state change, so the list is the first thing the
        # start shows. A preview render and a row added are not this path (`_open_render_queue_tab_on_start`).
        host._open_render_queue_tab_on_start(renderQueue)

        self.return_codes = [] # reset return codes
        self._set_host("userKilled", False) # reset userkilled
        # A START clears both transport latches: the previous pass's pause or cancel must not hold this one.
        self._set_host("_pass_cancelled", False)
        self._set_host("_pass_paused", False)
        #: One sentence per FAILED job, built where the job dies (`describe_exit`), so the popup at the end of the pass
        #: can say WHAT happened instead of "check the logs" ((measured 2026-11-27)
        #: killer read as a plain "Rendering failed").
        self._set_host("_render_failures", [])
        #: The backend's own last word for the job in flight: its `RENDER FAILED` summary or the last error line it
        #: printed. Reset per job.
        self._set_host("_backend_last_error", "")
        #: The strongest of those lines (the one that names a CAUSE), preferred for the failure sentence.
        self._set_host("_backend_reason", "")
        # The previous job's picture must not keep playing into this one's pane: a finished preview left a file
        # decoder running, and its frames would land on top of the live render (and onto the transport's state).
        host._stop_preview_playback()
        host._stop_live_tail()
        # A render is an owner of the pane from its first thumbnail, so the transport must say so now rather than
        # keep a state left over from the previous job (an enabled button that holds nothing is the trap this closes).
        host._sync_preview_transport()
        # gui changes
        # A new render REPLACES the finished job's card (measured 2026-12-02), and it starts this pass's clock at zero frames - see `start_card`.
        self.start_card()
        host.setStatus("Preparing")
        host._set_render_controls("running")

        host.startDiscordRPC()
        # Capture the Process page's pending edits on the GUI thread for this pass: Encoder Options / Quality Preset
        # live on the Process page while the one Apply button lives on the Settings page. The job must run what the
        # controls show (the log's command used to say `--quality_preset best` while the combo showed Fast, because
        # `build_command` read only the store and the widget edit was never harvested). This is a read-only snapshot:
        # it does not write the store or settings.txt, and `readSettings()` below must not erase it.
        pending = {}
        try:
            tab = getattr(getattr(host, "parent", None), "settingsTab", None)
            reader = getattr(tab, "pending_changes", None)
            if callable(reader):
                pending = dict(reader())
        except Exception:
            pending = {}
        self._set_host("_render_pending_settings", pending)
        host.settings.readSettings()

        # The pane's block must exist before the first backend does: the renderer only attaches and publishes into
        # what the GUI sized, so allocating after `Popen` would lose the first frames (and `wanted` would be a byte in
        # a block nobody owns). This runs on the GUI thread, where the pane's size and the reader's signal belong.
        # A preview render leaves `wanted` at 0 - its tail owns the pane - but the flags go on every job.
        host._prepare_display_state()

        # A START is a still (measured 2026-12-02). The hold is GUI state and is applied
        # HERE, before the worker exists, so no streaming frame can paint into the gap; the worker's start-hold (below)
        # only fills in the frame-0 loan, which needs the process it has just started.
        self._set_host("_preview_paused", True)
        # A job START resets the pane's SHOWN moment to zero through the fact's one setter.
        PreviewHostPort(self._host).set_shown_moment(0.0, why="job-start")

        host.startGUIUpdate()
        # The pass runs on its own plain thread; the host constructs it, so `Thread` keeps resolving in the page's
        # module (the harness's own seam).
        host.spawn_render_worker(lambda: self.worker(renderQueue))

    # -- the worker: `ProcessTab.renderToPipeThread`'s body ---------------------------------------------

    def worker(self, renderQueue):
        """The render pass: one column of jobs per queue row, read to EOF, until nothing is pending."""
        host = self._host
        host.createPausedSharedMemory()

        # One row at a time, from the LIVE list: a row added while this pass runs is rendered by the same pass, in
        # order (measured 2026-11-26). The old loop iterated
        # `pending_jobs()` - a snapshot taken once - so a mid-run row was never seen by that pass. `take_next_pending`
        # also marks the row `rendering` (status + start time) in the same critical section as the scan. The pass
        # still ends when nothing is pending; a row added after it ended needs a start, as before.
        while True:
            # THE PASS ITSELF obeys the two transport buttons (measured 2026-12-09): pause holds the QUEUE, not only the
            # job in flight, and cancel stops the pass instead of letting the next row start on a killed process.
            if self._host_field("_pass_cancelled", False):
                break
            while self._host_field("_pass_paused", False) and not self._host_field("_pass_cancelled", False):
                time.sleep(0.05)        # a QThread: a slice long enough not to spin, short enough to answer a press
            if self._host_field("_pass_cancelled", False):
                break
            renderOptions = renderQueue.take_next_pending()
            if renderOptions is None:
                break
            pass


            self._set_host("isPreview", renderOptions.isPreview)
            self.currentRenderOptions = renderOptions
            # A job's crop belongs to THAT job: the next render's box arrives in its own log, and until it
            # does the compare must not reuse the previous job's rectangle.
            self._set_host("_source_crop", None)
            self._set_host("_source_crop_path", None)
            self._set_host("_source_crop_unknown_logged", False)
            # The previous job's playhead and duration say nothing about this clip, and the compare's clock must
            # start from this job's first picture rather than from a stale second.
            PreviewHostPort(self._host).set_shown_moment(0.0, why="new-row")
            self._set_host("_preview_duration", 0.0)
            # A new job is a new input file: the previous file's source pictures are not answers for this one.
            host._next_result_generation()
            # A new job means a new input file: the next tick warms its own compare decoder.
            self._set_host("_source_warm_tried", False)
            self.display().clear_pending()
            # `take_next_pending` already marked the row rendering (status and start time are written in the same
            # critical section as the scan); the list only has to repaint the new state.
            host.refreshQueueRows()

            # The display block is allocated once for the render pass at the pane's box (see `start`), and its size is
            # in every job's command; here only the progress denominator belongs to the job.
            self._set_host("max_value", renderOptions.videoFrameCount * renderOptions.interpolateTimes)
            preflight_extra_frames = 0
            try:
                preflight_extra_frames = int(renderQueue.preflight_extra_frames(renderOptions) or 0)
            except Exception:
                preflight_extra_frames = 0
            command = host.build_command(renderOptions, preflight_extra_frames=preflight_extra_frames)
            log(str(command))

            kwargs = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "universal_newlines": True,
                "text": True,                 # return str instead of bytes
                "encoding": "utf-8",          # decode using utf-8
                "errors": "replace",
                # The backend may infer on every thread the math libraries can open, which starves the UI. The
                # environment caps the pools (torch reads OMP_NUM_THREADS at import) and `limit_process` puts the
                # child below normal on all but one CPU; ffmpeg inherits both. See `ui/inference_limit`.
                "env": backend_environment(),
            }

            if PLATFORM == "win32":
                kwargs["startupinfo"] = subprocess.STARTUPINFO()
                kwargs["startupinfo"].dwFlags |= subprocess.STARTF_USESHOWWINDOW


            # The GPU yield (advanced settings, 0 = off): the child reads `RVE_GPU_YIELD_PERCENT` itself, so the
            # switch reaches it through the environment the same way the thread caps do.
            try:
                yield_share = str(
                    getattr(getattr(host, "settings", None), "settings", {}).get("gpu_yield_percent", "0") or "0")
                if yield_share not in ("", "0"):
                    kwargs["env"]["RVE_GPU_YIELD_PERCENT"] = yield_share
            except Exception:
                pass

            self.renderProcess = subprocess.Popen(
                command,
                **kwargs,
            )
            limit_process(self.renderProcess)
            owner = owner_of(inputs_of(host))
            # A job STARTS HELD once its process exists: the pane is a still picture at 0 s and nothing plays by
            # itself (measured 2026-12-02). An
            # EXPORT's pane used to turn the transport to "playing" here, so it followed the display feed at the
            # render's own pace; a PREVIEW's tail now stands on the file's first frame instead of running at the media
            # rate. The tail half is read by the GUI tick that builds it (`_ensure_live_tail`); a display-fed export
            # also gets its frame 0 through the one-frame loan (see `hold_at_start`).
            # The hold itself is already applied in `start()` (GUI). What is left needs the live process - the frame-0
            # loan - and must still be applied on the GUI thread: the worker never writes the pane's transport state
            # (two writers lost a pause between them, 2026-12-03 review).
            self.request_start_hold(display_fed=owner.kind is PreviewBackendKind.DISPLAY_FEED)
            if (host._preview_enabled() and host._followable(renderOptions)
                    and (bool(getattr(renderOptions, "isPreview", False)) or not owner.may_seek_any)):
                # A PREVIEW follows its own file: the tail decodes what the renderer has written so far, which is the
                # pane's only painter there. An EXPORT whose pane the display block feeds does NOT start one (measured
                # 2026-11-24: two painters, one surface); one whose block could not be allocated keeps the tail as its
                # fallback, which is what stopped the pane going black on a plain render.
                host._start_live_tail(renderOptions.outputPath)
            else:
                # One picture, one painter: this job's pane is fed by the display block (or by nothing), and a tail
                # left over from the previous job in the same pass would paint on top of it. The previous job's press
                # cannot outlive the hand-over either (plan P4).
                host._reset_press_for_job()
                host._stop_live_tail()
            textOutput = []
            host._log_filter = RenderLogFilter()
            host.renderLogLines = []
            #: A new job's first tick may write its status row at once; the previous job's second is not this one's.
            self._live_status.reset()
            self._set_host("_log_status_entry", None)
            #: The window of status rows this job has written - the job's own, so the previous run's rows cannot
            #: count against this one's bound (they are not in `renderLogLines` any more).
            self._set_host("_log_status_rows", [])
            render_failure = ""
            expected_frames: int | None = None
            self._set_host("_backend_last_error", "")
            self._set_host("_backend_reason", "")
            # The backend's raw stream, kept in its own file: the tab filter decides what a person reads, this keeps
            # what the backend actually printed (measured 2026-11-25).
            terminal_log = None
            try:
                from ..ui.render.terminal_log import TerminalLog

                terminal_log = TerminalLog()
            except Exception as exc:
                log(f"terminal log: not available ({exc}); the backend stream stays on its tab only")
            # Read to EOF, not "until poll() says the process is gone": the old loop checked poll()
            # BEFORE handling the line it had just read, so the last lines of a dying render - the
            # `RENDER FAILED: ...` summary included - were dropped on the floor and the job ended
            # with no reason anywhere (2026-11-22). `readline` returns "" at EOF in text mode, which
            # is the sentinel that actually terminates this iterator.
            for line in iter(self.renderProcess.stdout.readline, ""):
                try:
                    if terminal_log is not None:
                        terminal_log.write(line)
                    line = str(line.strip())
                    if line.startswith("Total Output Frames:") or line.startswith("BACKEND: Total Output Frames:"):
                        # The renderer's OWN denominator for this job (it already accounts for the interpolation
                        # factor and any segment trim). Kept for the end-of-job completeness check below.
                        try:
                            expected_frames = int(line.rsplit(":", 1)[1].strip())
                        except (IndexError, ValueError):
                            pass
                    if line.startswith("Using Device:"):
                        # The engine-build history is keyed per GPU, and this is the one line that names it.
                        self._set_host("_gpu_name", line.split(":", 1)[1].strip())
                    if "BORDERS" in line:
                        # The crop the backend actually handed its reader, kept with this job so the LMB
                        # compare decodes the same rectangle. Parsed here, before the log filter, because the
                        # filter's job is what a person reads - this record is the job's own state.
                        box = host.borders_box(line)
                        if box is not None:
                            self._set_host("_source_crop", box)
                            # Tagged with the file it describes: the box is only valid for THIS job's output, and
                            # the queue tab can put another job's picture on the pane (see `_source_crop_for_pane`).
                            self._set_host("_source_crop_path",
                                           str(getattr(renderOptions, "outputPath", "") or "") or None)
                    if "RENDER FAILED" in line:
                        # The backend's thread wrapper wrote its one summary line: this job is over,
                        # whatever else arrives belongs to a traceback the pane should show.
                        render_failure = line[len("BACKEND: "):] if line.startswith("BACKEND: ") else line
                        self._set_host("_backend_last_error", render_failure)
                        host.setStatus("Failed")
                    elif host._is_backend_error(line):
                        # Not the summary, but a symptom: ffmpeg's own error, a traceback's last line, a broken pipe.
                        # Kept so an exit code that carries no text (`-15`) can still be explained in words - with the
                        # STRONGER line (`_is_backend_reason`) preferred when the job printed one.
                        detail = line[len("BACKEND: "):] if line.startswith("BACKEND: ") else line
                        if host._is_backend_reason(line) or not self._host_field("_backend_reason"):
                            self._set_host("_backend_reason", detail)
                        self._set_host("_backend_last_error", detail)
                    if "it/s" in line:
                        textOutput = textOutput[:-1]
                    # FPS, ETA, the frame count and the status words are NOT parsed out of this stream any
                    # more: the backend writes them to its status block (`video/channel.py: STATUS`) and
                    # `_sync_render_status` reads them on the 100 ms tick. The render log below still gets
                    # every event, and the status lines are still printed for the log file a person reads.
                    #
                    # The pane gets the EVENTS, not the telemetry: per-frame timings, the live progress line it already
                    # shows as FPS/ETA, and the setup chatter repeats are dropped here (src/ui/render/render_log.py explains
                    # each class and the numbers behind them).
                    for entry in host._log_filter.feed(host._annotate_build_line(line)):
                        textOutput.append(entry.text)
                        host.renderLogLines.append(entry)
                    host.renderTextOutputList = textOutput.copy()
                except Exception as e:
                    pass
                if "Time to complete render" in line:
                    break
            if terminal_log is not None:
                terminal_log.close()
            self.return_codes.append(self.renderProcess.wait())
            code = self.return_codes[-1]
            # A STOP IS NOT A FAILURE (the same rule `pass_verdict` states for the pass): the person's cross sends
            # SIGTERM, ffmpeg answers with a broken pipe, and the job would otherwise be recorded as a failure - which
            # is what made the pane keep the plate after a stop and post the failed caption (`failed=1`) although the
            # row was cancelled and its own file is perfectly watchable (measured 2026-12-12 on the user's run).
            stopped = bool(self._host_field("userKilled")) or bool(self._host_field("_pass_cancelled"))
            if stopped:
                render_failure = ""
            ok = job_ok(code, render_failure) and not stopped
            if ok and expected_frames:
                # A clean exit code is not a finished clip: the reader treats a dead ffmpeg or a short read as EOF,
                # so a render that stopped at 6377 of 9752 frames exited 0 with no error line, the queue row said
                # Finished 100% and the card printed `frame 6377 / 9752` beside it (measured 2026-12-14 on the
                # user's denoise render: the output file held 6377 packets, 265.888 s of 406.74 s). Judge the
                # pass by the frames the renderer actually wrote against its own stated total.
                frames = None
                try:
                    status = self.display().status()
                    if isinstance(status, dict):
                        frames = status.get("frames_rendered")
                except Exception:
                    frames = None
                if not isinstance(frames, int):
                    frames = self._host_field("currentFrame", None)
                if isinstance(frames, int) and frames < int(expected_frames):
                    ok = False
                    render_failure = _trf("ui.render.jobs.renderer_stopped", frames=frames, expected=int(expected_frames))
                    host.setStatus("Failed")
            if not ok and not stopped and not render_failure:
                # The MEANING of the code, not the number: `-15` is "killed by SIGTERM (stopped from outside - on this
                # machine that is usually the memory killer)", and the backend's own last error line follows it.
                render_failure = describe_exit(code, self._host_field("_backend_reason")
                                               or self._host_field("_backend_last_error"), tr=_tr, trf=_trf)
                host.setStatus("Failed")
            if not ok and not stopped:
                # Whatever the exit code, the row's hover line and the popup both read this: the
                # mark_finished(ok=False) path IS the error surface (src/ui/render/render_jobs.py state_text
                # appends state.error to the row's line).
                log(f"render failed: {render_failure}")
                failures = self._host_field("_render_failures")
                if failures is not None:
                    failures.append(render_failure)
            summary = host._log_filter.hidden_summary()
            if summary is not None:
                textOutput.append(summary.text)
                host.renderLogLines.append(summary)
                host.renderTextOutputList = textOutput.copy()
            for line in textOutput:
                if len(line) > 2:
                    log(line)

            if stopped:
                renderQueue.mark_cancelled(renderOptions)
            else:
                renderQueue.mark_finished(renderOptions, ok=ok, error="" if ok else render_failure)
            host.refreshQueueRows()

        host.closePausedSharedMemory()

        # NO automatic `renderQueue.clear()`: a finished job stays in the list with its final state (measured 2026-11-22),
        # and a job that never ran because the render stopped must stay too. Clearing is a USER action - the context
        # menu's "Clear queue" or removing the selection. Two automatic clears used to wipe the queue at the end of every
        # pass, which is exactly the "items disappear without me deleting them" report.
        host.onRenderCompletion()

    # -- the end: `ProcessTab.guiChangesOnRenderCompletion`'s body --------------------------------------

    def finish(self):
        """The pass is over (the update thread's `finished`): the last numbers, the hand-over and the popups."""
        host = self._host
        # THE LAST EXPORT FOLDER (measured 2026-12-02): the Encoder page's folder row is gone, and the next export
        # defaults to where the last one went. A preview writes into `temp/` and must not move the user's folder,
        # so only a real export records it; an empty path changes nothing.
        settings = getattr(host, "settings", None)
        if settings is not None and not bool(getattr(self.currentRenderOptions, "isPreview", False)):
            output_path_io.record_export(
                settings, str(getattr(self.currentRenderOptions, "outputPath", "") or "")
            )
        # THE QUEUE TAB SHOWS THE PRODUCED OUTPUT after its job (measured 2026-12-03). Resolving the
        # item through `_show_queue_item` opens the OUTPUT once it exists, which stamps the current generation.
        host._show_finished_job_on_queue_pane()
        # THE PASS'S ONE VERDICT, read once here and carried by the log, the card and the popup. The three used to
        # answer differently: this line printed "success" for an EMPTY code list (`all([])`) and for any stop, while
        # the worker had already logged the backend's own failure - so a SIGTERM'd pass read as a success and the pane
        # kept a frame the pass never produced (measured 2026-12-12 on the user's log).
        verdict = pass_verdict(self.return_codes, failures=self._host_field("_render_failures", ()),
                              user_killed=bool(self._host_field("userKilled")))
        if verdict.completed:
            log("All render processes completed successfully")
        elif verdict.stopped:
            log("The pass was stopped: not a failure, and not a completed clip")
        else:
            log("Some render processes failed: Error code: " + str(self.return_codes))
            # WHAT, not "check the logs": the sentence names the exit code's meaning (a signal death says which signal
            # and the usual cause) and carries the backend's own last error line. Measured on the user's own failure
            # (2026-11-27): `-15` was the system's memory killer, and nothing on screen said so.
            host.notify_failure(_tr("ui.render.jobs.failure_prefix") + describe_failure(
                self.return_codes, self._host_field("_render_failures", ()),
                self._host_field("_backend_reason", "") or self._host_field("_backend_last_error", ""), tr=_tr, trf=_trf))
        # The row goes back to its idle state: start usable, the cancel pair visible but disabled.
        host._set_render_controls("idle")
        host.page_handles.general.outputFileText.setEnabled(True)
        host.page_handles.general.inputFileText.setEnabled(True)
        # The job is over: no backend publishes any more, so the block and the seek request are released here (the
        # GUI thread) rather than left for a tick that may never come - and whoever followed the job's file stops
        # with it (see `end_painters`). The pane's own clear below follows.
        # Read the LAST record the backend wrote before the block is released (`end_painters` drops it): the card
        # is frozen from these counters a few lines below, and the tick that normally reads them stops with the job, so
        # without this the frozen frame could be the last one a tick happened to catch (`492 / 493` on a final record
        # that said 493). It is a no-op when the tick already read that generation.
        host._sync_render_status()
        self.display().clear_pending()
        self.end_painters()
        # The pane KEEPS the last picture at the end of a COMPLETED job. It used to be cleared here unconditionally,
        # which left an empty pane after every plain render - "the preview is cleared when processing ends, even when it
        # is the only video in the queue" (measured 2026-11-24). The frame is replaced by the next job's first frame;
        # nothing stale is left behind. A pass that did NOT finish its clip is the other half of the rule and is
        # cleared at the end of `finish` (a stop is not a pause).
        # THE PASS'S ONE VERDICT, read once and carried by the event: `pane_keeps_its_frame` answers "may this pass leave
        # a result on the pane", and the engine's rule 6 asks the same question (`JobFinished.completed`). Computed here
        # rather than three times, so the log, the clear and the shadow cannot disagree.
        completed = verdict.keep_frame
        if completed:
            log("preview: keeping the last painted frame at the end of the job")
        host.parent.enableProcessPage()
        finished_ok = not verdict.failed
        # THE FINISHED JOB KEEPS ITS NUMBERS ON THE CARD (measured 2026-12-02). The 100 ms tick ends WITH the job
        # (`UpdateGUIThread.finished` is this method), so this is the last chance to state them - and the old body
        # stated the opposite: it cleared the render clock and let `_update_run_card` reset the card to `0 / 493`,
        # `0 %`, `0:00:00 elapsed`, throwing away the numbers of a run that had just finished. The state word is the
        # job's own outcome (`Idle`/`Failed`), never a stale `Rendering`; `clear_card` is the exception now and
        # fires only when another render starts, the queue is cleared or a clip is loaded anew.
        self.freeze_card("Idle" if finished_ok else "Failed")
        # The failure line has to be ON SCREEN, not only in the list: the pane is fed by the update
        # thread's 100 ms tick and the last lines of a dying render can arrive after its last tick
        # (2026-11-22: the process page showed `Status: Rendering` with no error). This runs on the
        # GUI thread, so pushing the accumulated log here is legal and cannot be skipped.
        try:
            self.log_line()
        except Exception:
            pass

        # What the finished job leaves on the pane (queue restored, playback or output file). The logic - and the
        # success rule it re-derives - lives in `preview.use_cases.job`.
        job.on_job_finished(host)
        # AND AGAIN NOW: the first call ran before the muxer had given the file its final name, so on a real render it
        # declined ("is not readable at this moment") and the pane stayed on the job's INPUT while the pane state said
        # the item was done - `compare.ask` then refused the finished item. Idempotent: the same path reuses the open
        # decoder and the hand-over's moment is the position it opens at.
        host._show_finished_job_on_queue_pane()
        # A STOP IS NOT A PAUSE: the hand-over above feeds whatever file exists, and a pass that stopped before its
        # clip was complete has no result to feed. The pane is emptied instead, so the plate and the picture cannot
        # contradict each other (measured 2026-12-08: the last frame stayed under "Video is not processed yet"). The
        # host seam is skipped on a harness double that has no page method - the double's own pins are about order.
        if not completed:
            clear = getattr(host, "_clear_incomplete_job_pane", None)
            if callable(clear):
                clear()
        host._shadow_observe(JobFinished(readable=host._shadow_job_readable(), completed=completed),
                             host._shadow_view())

    # -- the job's painters and the start hold ---------------------------------------------------------

    def end_painters(self) -> None:
        """Stop whoever followed the finished job's file, then release the block the renderer published into.

        A tail outliving its job keeps decoding a file nobody writes any more, and its frames land on the pane after
        the picture was finished - measured live (2026-11-24): the export's last display frame stood at 18.9 s while
        the tail, still running, painted its own lagging cluster at 8.97 s over it. The tail goes FIRST: the block is
        what a still-live tail's frames would have been painted over, and `_on_preview_frame` refuses frames once no
        owner is current, so a frame already queued by the stopped tail is not painted either.

        The job's press is closed here too (plan P4): nothing that has not answered by the end of its job can answer
        after it, and the marker must fall back to the picture rather than the request.
        """
        host = self._host
        host._reset_press_for_job()
        host._stop_live_tail()
        host._close_display_state()
        # A job's one-frame loan cannot outlive its block: whoever owns the pane next asks its own question.
        self.display().reset_loan()

    def request_start_hold(self, *, display_fed: bool) -> None:
        """Apply the job's start hold ON THE GUI THREAD (called from the render's worker).

        `ProcessTab` is not a `QObject`, and a bare `QTimer.singleShot(0, callable)` fired from the render's plain
        `threading.Thread` lands in a thread with no Qt event loop and never runs (the 2026-11-23 tail bug). The pane
        widget is the context object, exactly like `sync_preview_transport`: the retry lands on its own thread.
        """
        pane = self.pane()
        if pane is None:
            self.hold_at_start(display_fed=display_fed)     # a harness double: there is no second thread
            return
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, pane, lambda: self.hold_at_start(display_fed=display_fed))

    def hold_at_start(self, *, display_fed: bool = False) -> None:
        """A render START leaves the pane a STILL picture at 0 s: no autoplay (measured 2026-12-02).

        The user's report: "нужно ещё исправить логику включения превью после старта инференса - не включать
        автоматическое воспроизведение. Просто сик на 0 секунде." So the transport is PAUSED and the playhead is 0 for
        BOTH job kinds - an export's feed no longer follows the renderer frame by frame and a preview's tail no longer
        runs at the media rate. What starts playback is exactly one thing: a press on the transport's Play
        (`transport.on_preview_pause_toggled` -> `decoder.play()` / `tail.set_paused(False)`). The strip still scrubs
        (a press is a one-frame loan, or a tail seek); a tab switch no longer pauses anything - ownership follows
        the queue selection, not the open tab.

        `display_fed` is the EXPORT whose pane the display block feeds. A held pane paints only the one frame it ASKED
        for, so that pane needs frame 0 through the one-frame loan - `_on_display_frame` paints it and holds again, and
        the strip's presses use the same route. A PREVIEW is not asked: its tail owns the pane, and a tail created with
        `paused=True` still reads until the FIRST frame exists and then holds it, which is the still at 0 s.

        State only for the tail half, and deliberately so: this runs in the render's worker thread, where a widget
        write would be a cross-thread write. The tail is built later, on the GUI tick (`_ensure_live_tail`), and reads
        the flag when it is created.
        """
        host = self._host
        self._set_host("_preview_paused", True)
        # The hold-at-START is a lifecycle reset of SHOWN, written through the fact's one setter; it is a state-only
        # write (no widget), so it is safe from this worker thread.
        PreviewHostPort(self._host).set_shown_moment(0.0, why="hold-at-start")
        # The loan below is THIS job's question: a previous job's fraction must not be what a retry re-asks.
        # The intent is recorded BEFORE the ask (the first write can fail right after `Popen`); the body and its
        # comments moved to `preview/display_bridge.py::start_loan`.
        self.display().start_loan(0.0 if display_fed else None)
        log("preview: the pane holds frame 0 after the start (paused); press Play to follow the render")
        # Plan P3b: a job is a new epoch for the shadow too. A FRESH engine, so the previous job's serial and loan
        # cannot colour this job's lines. The page keeps deciding; the engine only watches and speaks.
        self._set_host("_shadow", ShadowEngine())
        display = self.display()
        process = self.renderProcess
        host._shadow_observe(
            JobStarted(preview=bool(self._host_field("isPreview", False)),
                       display_attached=display.installed(),
                       rendering=process is not None and process.poll() is None,
                       # The job may start on the Render Queue tab, but the TAB owning the field is not the same fact as
                       # an ITEM painting it: with an empty field and a live render the user table names the FEED (live
                       # 2026-12-03: `_queue_pane_owns` alone made the fresh engine QUEUE while the page accepted a feed
                       # frame, `source=queue->feed`). Ask the one decision which painter is named.
                       queue_owns=(owner_of(inputs_of(host)).kind is PreviewBackendKind.QUEUE_FILE)),
            host._shadow_view(source=None),   # a start has not named a sink source yet: nothing to compare
        )
        # Plan P3d: a FRESH engine numbers its own start at 1, while the page's generation is the job's (it was minted
        # before this hold). The mint is what puts the engine's epoch on the page's number, before any frame of it.
        host._shadow_observe(SerialMinted(serial=int(self._result_generation)), MismatchView())
        host._sync_preview_transport()
        if display_fed:
            # Nothing is asked when the block is absent, the process is gone or the clip length is unknown - the
            # request says so and leaves the seek slot alone.
            host._request_display_seek(0.0, hold=True)



def _tr(key: str) -> str:
    """Translate one semantic catalogue key through the configured toolkit backend, else the English pack."""
    from sli_ui_toolkit.i18n import tr as toolkit_tr

    translated = toolkit_tr(key)
    if translated != key:
        return translated
    from ..render_jobs import tr as english_tr

    return english_tr(key)


def _trf(template: str, **fields) -> str:
    """Translate a template and fill its fields; a missing key falls back to the English template."""
    translated = _tr(template)
    try:
        return translated.format(**fields)
    except (KeyError, IndexError, ValueError):
        try:
            return template.format(**fields)
        except (KeyError, IndexError, ValueError):
            return template
