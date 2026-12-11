"""After a render: the card keeps the finished job, the start's still paints, the compare asks again.

Three reports from ONE owner session (2026-12-02), and the one rule they share: a state that is over must say so
without throwing away what it knows.

1. **The card reset to zero.** A finished 493-frame run read `frame 0 / 493`, `0 %`, `Idle`, `0:00:00 elapsed` the
   moment its process ended. The numbers were never lost - `currentFrame`/`max_value`/`fps` keep the job's last write -
   the card threw them away by treating "no render is live" as "nothing happened" (`_run_card_values` -> `("idle",)`
   -> `GeneralSettingsPage.reset_run_status`). A finished job now leaves `493 / 493`, `100 %`, the final rate and the
   total elapsed on the plate, with the HONEST state word (`Idle`/`Failed`), until another render starts, the queue is
   cleared, or a clip is loaded anew.

2. **The empty pane after a start.** A render started HELD at 0 s - correct, and unchanged - but the one-frame loan
   that is supposed to paint that still was written right after `Popen`: seconds before the backend exists as a
   process, let alone attaches the seek block. `backend/src/utils/DisplayChannel.SeekState` takes
   `last_generation = generation()` AT ATTACH as its baseline and only acts on a NEWER generation, so that request was
   consumed silently; `_display_seek_pending` then stayed set for the whole render and the frame gate refused every
   published picture (`seek_answer=None` is a streaming frame, not a seek's answer). Log evidence: `preview: the pane
   holds frame 0 after the start (paused)` three times and not one frame after it. The tick now re-asks the loan until
   a picture answers it, and the transport is still paused.

3. **The compare asked nothing.** `compare fill asks=0 arrivals=0 held=0 held_block=0 held_decoder=0 playhead=3.003
   held_newest=- target=3.003 span=0`, repeating, with `draw mode=sbs half=held result_t=3.003 ... generation=2
   pair_commits=0`. The fill's per-target budget (`COMPARE_FILL_MAX_TRIES`) was spent in the PREVIOUS result generation
   (the cold source open at 3.003), and it was keyed to the MOMENT only: the seek minted generation 2 and emptied the
   register, and every ask for 3.003 in the new generation was refused by the old generation's give-up. The budget is
   now scoped to the generation it was counted in, so a paused pane whose own moment is a gap asks again.

What is NOT weakened, and is pinned below as such: a queue pane whose selected job has produced no output still stands
down with one line (its input beside itself is not a comparison), and inside ONE generation the budget still bounds the
asks a decoder that keeps answering the wrong moment is given.

Offscreen only. The three live looks are `LIVE-PROOF WANTED` in `DONE.md`.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

# The page module imports the compiled resource bundle; the app ships it at build time and no UI test has it.
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The app checkout root: `ProcessTab` pulls `src.constants`, and the suite's conftest puts the backend's `src`
#: first (the same seam `test_general_settings_info.py` / `test_preview_after_start.py` resolve). The app's optional
#: runtime imports are stubbed only when this interpreter lacks them.
_ROOT = str(Path(__file__).resolve().parents[2])
#: The app and the backend both live in a `src` namespace package: the suite's conftest puts the backend first, so the
#: app root goes first for this module (the same preamble as `test_preview_after_start.py` / `test_display_wiring.py`).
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

from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.ui.text import i18n
from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview.source_register import SourceRegister  # noqa: E402
from src.preview.use_cases import supply  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

TOTAL_FRAMES = 493
RUN_SECONDS = 754.0                  # 0:12:34 of wall clock


def _picture(colour: str = "#204060") -> QImage:
    image = QImage(8, 8, QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


class _Process:
    """`subprocess.Popen` as the tab reads it: alive until somebody says otherwise."""

    def __init__(self, alive: bool = True) -> None:
        self.alive = bool(alive)

    def poll(self):
        return None if self.alive else 0


# --- 1. the finished card ---------------------------------------------------------------------------


@pytest.fixture()
def language(qapp):
    """The real i18n module in English, restored afterwards (the page paints catalogue words)."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp):
    """The REAL General Settings page: the card the user reads, not a recorder that agrees with the test."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.pages.general_settings import GeneralSettingsPage
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    for _ in range(8):
        qapp.processEvents()
    page._test_root = root          # keep the root alive for the duration of the test
    return page


def _card_tab(page, *, jobs=None):
    """The tab's card ownership, through the page the shell hands it (`_general_settings_page`)."""
    tab = object.__new__(ProcessTab)
    tab.parent = SimpleNamespace(
        shell=SimpleNamespace(procPage_page=SimpleNamespace(generalSettings_page=page)),
        renderQueue=SimpleNamespace(getQueue=lambda: list(jobs or [])),
    )
    tab.currentFrame = 0
    tab.max_value = 0
    tab.fps = 0
    tab.fps_value = 0.0
    tab.eta = 0
    tab.status = "Idle"
    tab._run_card_state = None
    tab._run_card_final = None
    tab._render_started_mono = None
    return tab


def test_a_finished_job_leaves_its_last_numbers_on_the_card(language, qapp):
    """493 / 493, 100 %, the final rate and the total elapsed stay after the process ended - and NO phase word.

    The 2026-12-02 decision pinned an `Idle` word beside those numbers; the owner removed that word on 2026-12-04
    (*"нужно не писать idle, когда ещё ничего не обрабатывается"*). The NUMBERS are unchanged - that is the part of
    the decision this row still guards - and the word is now empty, because a finished pass is not a phase either.

    Breaks it: the pre-fix card, whose `_run_card_values` answered `("idle",)` as soon as `_render_started_mono` was
    cleared and whose completion path then called `reset_run_status()` - the owner's screenshot (`frame 0 / 493`,
    `0 %`, `Idle`, `0:00:00 elapsed` right after a 493-frame run). It also breaks if the freeze renames the job's
    outcome: `Rendering` after the process is gone is the stale word this path exists to prevent.
    """
    page = _page(qapp)
    # A finished job STAYS in the queue (no automatic clear), so the card has a job to describe - the reset is the
    # exception, exercised in the row below.
    tab = _card_tab(page, jobs=[SimpleNamespace(inputFile="/in/clip.mkv", outputPath="/out/clip.mkv")])

    tab._render_started_mono = time.monotonic() - RUN_SECONDS
    tab.currentFrame = TOTAL_FRAMES
    tab.max_value = TOTAL_FRAMES
    tab.fps = 24
    tab.status = "Rendering"
    tab._update_run_card()                                  # the card while the job runs
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}"), page.infoFrameLine.text()

    tab._freeze_run_card("Idle")                            # the pass is over (guiChangesOnRenderCompletion)

    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}"), (
        f"a finished job's frame counter was thrown away: {page.infoFrameLine.text()!r}")
    assert "100%" in page.infoRemainingLine.text(), page.infoRemainingLine.text()
    assert page.infoFps.text() == "24", f"the final rate was lost: {page.infoFps.text()!r}"
    assert "0:12:34" in page.infoElapsed.text(), (
        f"the total elapsed was lost: {page.infoElapsed.text()!r}")
    assert page.infoStatus.text() == "", (
        f"the idle word must not reach the card: {page.infoStatus.text()!r}")
    assert page.infoStatus.text() != "Rendering"

    for _ in range(5):                                      # idle ticks must not repaint it away
        tab._update_run_card()
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}")
    assert "100%" in page.infoRemainingLine.text()

    # ANOTHER RENDER STARTS: the finished numbers are replaced by this pass's own, from zero frames.
    tab._start_run_card()
    tab.setStatus("Preparing")
    tab._update_run_card()
    assert f"{TOTAL_FRAMES} / {TOTAL_FRAMES}" not in page.infoFrameLine.text(), (
        f"the previous job's card survived the next render's start: {page.infoFrameLine.text()!r}")
    assert "0 / " in page.infoFrameLine.text(), page.infoFrameLine.text()
    assert "0%" in page.infoRemainingLine.text(), page.infoRemainingLine.text()
    assert "0:12:34" not in page.infoElapsed.text(), page.infoElapsed.text()
    assert page.infoStatus.text() == "Preparing", page.infoStatus.text()


def test_the_completion_path_keeps_the_final_rate_for_the_card(language, qapp):
    """`onRenderCompletion` runs BEFORE the freeze (it stops the thread whose signal calls it) - it must not eat the rate.

    Breaks it: the pre-fix body, which zeroed `self.eta`/`self.fps` as its first two statements. The freeze then found a
    rate of 0 and the card read `493 / 493, 100 %` with no rate - the owner's "the final rate" was the one number of
    the three that never survived. The counters are the job's last write; only `_start_run_card` states the next one.
    """
    page = _page(qapp)
    tab = _card_tab(page, jobs=[SimpleNamespace(inputFile="/in/clip.mkv", outputPath="/out/clip.mkv")])
    tab._render_started_mono = time.monotonic() - RUN_SECONDS
    tab.currentFrame = TOTAL_FRAMES
    tab.max_value = TOTAL_FRAMES
    tab.fps = 24
    tab.eta = "0:00:00"
    tab.status = "Rendering"
    # The shipped teardown the render thread runs at the end of a pass, with only its process/thread edges stubbed.
    tab.settings = SimpleNamespace(settings={"discord_rich_presence": "False"})
    tab.renderProcess = _Process(False)
    tab.workerThread = SimpleNamespace(stop=lambda: None, quit=lambda: None, wait=lambda: None)
    tab.discordRPC = None

    tab.onRenderCompletion()
    assert tab.fps == 24, "the completion path threw the final rate away before the card could freeze it"

    tab._freeze_run_card("Idle")
    assert page.infoFps.text() == "24", f"the finished card lost the final rate: {page.infoFps.text()!r}"
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}")
    assert "100%" in page.infoRemainingLine.text()

    # The NEXT render starts at zero again: the kept rate is the finished job's, not a standing one.
    tab._start_run_card()
    tab.setStatus("Preparing")
    tab._update_run_card()
    assert f"{TOTAL_FRAMES} / {TOTAL_FRAMES}" not in page.infoFrameLine.text(), (
        f"the previous job's card survived the next render's start: {page.infoFrameLine.text()!r}")
    assert "0 / " in page.infoFrameLine.text(), page.infoFrameLine.text()
    assert "0%" in page.infoRemainingLine.text(), page.infoRemainingLine.text()
    assert "0:12:34" not in page.infoElapsed.text(), page.infoElapsed.text()
    assert page.infoStatus.text() == "Preparing", page.infoStatus.text()


def test_the_finished_card_is_reset_only_by_a_cleared_queue_or_a_new_clip(language, qapp):
    """The reset is the EXCEPTION: those two events, and nothing else, return the plate to idle.

    Breaks it: a reset on any idle tick (the pre-fix behaviour - it fired on the tick after every job) and a card that
    outlives the queue it describes. The queue is a REAL list of one job here, so "cleared" is the list becoming empty
    rather than an absent queue (an absent queue means "no answer", which must keep the card).
    """
    page = _page(qapp)
    job = SimpleNamespace(inputFile="/in/clip.mkv", outputPath="/out/clip.mkv")
    jobs = [job]
    tab = _card_tab(page, jobs=jobs)
    tab._render_started_mono = time.monotonic() - RUN_SECONDS
    tab.currentFrame = TOTAL_FRAMES
    tab.max_value = TOTAL_FRAMES
    tab.fps = 24
    tab._freeze_run_card("Idle")
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}")

    tab._update_run_card()                                  # the queue still holds the job: nothing resets
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}")

    jobs.clear()                                            # "Clear queue"
    tab._update_run_card()
    assert "0 / " in page.infoFrameLine.text(), (
        f"a cleared queue kept the finished job's card: {page.infoFrameLine.text()!r}")
    assert page.infoStatus.text() == "", "and its idle plate states no phase word either"

    # A CLIP LOADED ANEW (the input field's own textChanged) resets the same plate, before the tick can re-state it.
    jobs.append(SimpleNamespace(inputFile="/in/next.mkv", outputPath="/out/next.mkv"))   # the new clip's own job
    tab._render_started_mono = time.monotonic() - RUN_SECONDS
    tab.currentFrame = TOTAL_FRAMES
    tab.max_value = TOTAL_FRAMES
    tab._freeze_run_card("Idle")
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}")
    tab._on_input_file_changed()
    assert "0 / " in page.infoFrameLine.text(), (
        f"the previous clip's card survived a clip load: {page.infoFrameLine.text()!r}")
    assert "0:12:34" not in page.infoElapsed.text()


def test_no_state_puts_the_idle_word_on_the_card(language, qapp):
    """The owner's 2026-12-04 rule: the run card never says `Idle` - before a job, during one, or after one.

    Breaks it: the constructor's `setStatus("Idle")` (and the page's own built-in idle plate), the live tuple's
    `str(self.status)` while the job is over, and the frozen snapshot the job writes with `freeze_card("Idle")` -
    every path that used to reach `infoStatus`.
    """
    page = _page(qapp)
    job = SimpleNamespace(inputFile="/in/clip.mkv", outputPath="/out/clip.mkv")
    tab = _card_tab(page, jobs=[job])
    assert page.infoStatus.text() == "Idle", (
        "the page builds its idle plate with the word; the tab is what must take it off")

    tab._clear_run_card_idle_word()                          # what `ProcessTab.__init__` runs after QConnect
    assert page.infoStatus.text() == "", (
        f"the constructor's clear must take the word off: {page.infoStatus.text()!r}")
    assert page.infoFrameLine.text().endswith("0 / \u2014"), (
        f"the numbers keep their placeholders: {page.infoFrameLine.text()!r}")

    tab._update_run_card()                                   # the tick's idle branch, before any job
    assert page.infoStatus.text() == "", "the idle branch must not re-state the word"

    tab._render_started_mono = time.monotonic() - RUN_SECONDS
    tab.currentFrame = TOTAL_FRAMES
    tab.max_value = TOTAL_FRAMES
    tab.fps = 24
    tab.status = "Rendering"
    tab._update_run_card()
    assert page.infoStatus.text() == "Rendering", "a live phase is still stated"

    tab._freeze_run_card("Idle")                             # what the job's own completion does
    tab._update_run_card()
    assert page.infoStatus.text() == "", (
        f"a finished job's frozen word must be blanked: {page.infoStatus.text()!r}")
    assert page.infoFrameLine.text().endswith(f"{TOTAL_FRAMES} / {TOTAL_FRAMES}"), (
        "and its numbers stay")

    # The exception paths that reset the plate (a cleared queue / a new clip) go through the same idle painter.
    tab._on_input_file_changed()
    assert page.infoStatus.text() == "", "a clip load must not bring the word back"
    tab._reset_run_card()
    assert page.infoStatus.text() == ""


# --- 2. the still after a start: the loan is re-asked and it paints ---------------------------------


class _Pane:
    """The pane's API as the TAB uses it (`set_result`/`shown_time`), with what it was handed."""

    def __init__(self) -> None:
        self.moments: list[float | None] = []
        self.progress: list[dict] = []

    def width(self) -> int:
        return 320

    def height(self) -> int:
        return 180

    def devicePixelRatioF(self) -> float:
        return 1.0

    def isVisible(self) -> bool:                            # noqa: N802 - Qt spelling
        return True

    def set_result(self, result) -> None:
        self.moments.append(None if result is None or result.moment is None else float(result.moment))

    def set_frame(self, *_args, **_kwargs) -> None:
        """The legacy picture API every REAL pane still carries; `_pane_result` prefers `set_result`."""
        raise AssertionError("the loan must reach the pane's result API (`set_result`), not the legacy `set_frame`")

    def set_progress(self, **values) -> None:
        self.progress.append(values)

    def shown_time(self) -> float | None:
        return self.moments[-1] if self.moments else None

    def view_mode(self) -> str:
        return "single"


class _Channel:
    """The display chain as `seek`/`_on_display_frame` read it: the seek slot, `wanted`, and one picture.

    Doubles as the reader (`_display`, the seek block's owner) and the feed (`_feed`, the accepted picture), which is
    how the two compose in the app: `PreviewFeed` forwards `request_seek`/`set_wanted` to the `DisplayReader` and keeps
    the identity of the picture it accepted.
    """

    attached = True

    def __init__(self) -> None:
        self.seeks: list[float] = []
        self.wants: list[bool] = []
        self.generation = 0
        self._image = _picture()
        self._time: float | None = None
        self._seek_answer: int | None = None

    # the seek slot
    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        self.generation += 1
        return self.generation

    def seek_generation(self) -> int:
        return self.generation

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))

    # the accepted picture
    def poll(self):
        return None

    def image(self):
        return self._image

    def shown(self):
        return ("seq", 1)

    def shown_time(self) -> float | None:
        return self._time

    def shown_seek(self) -> int | None:
        return self._seek_answer

    def publish(self, moment: float | None, *, answers: int | None) -> None:
        """One published picture: its media time, and the seek generation it answers (`None` = streaming)."""
        self._time = moment
        self._seek_answer = answers


def _still_tab(pane=None, channel=None) -> ProcessTab:
    """The tab's fields for the start's still, with the shipped methods (only the widget/thread edges are stubbed)."""
    channel = channel or _Channel()
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane or _Pane()))
    tab.parent = SimpleNamespace()
    tab.isPreview = False
    tab._preview_paused = False
    tab._preview_playhead = 0.0
    tab._preview_duration = 0.0
    tab.renderProcess = _Process(True)
    tab._display = channel
    tab._feed = channel
    tab._live_tail = None
    tab._preview_decoder = None
    tab._preview_playback_path = None
    tab._queue_pane_decoder = None
    tab._queue_pane_owns = False
    tab._playback_tail = False
    tab._display_seek_pending = False
    tab._seek_generation = None
    tab._display_loan_fraction = None
    tab._display_loan_at = 0.0
    tab._display_loan_retried = False
    tab._display_loan_paid = False
    tab._display_loan_asks = 0
    tab._press = None
    tab._seek_pressed_at = None
    tab.currentFrame = 0
    tab.max_value = TOTAL_FRAMES
    tab.videoFrameCount = TOTAL_FRAMES
    tab.fps = 24
    tab._source_register = SourceRegister(8)
    tab._result_generation = 0
    tab._source_fill_pending = None
    tab._source_fill_tries = (None, 0)
    tab._source_fill_gave_up = None
    tab._compare_from_tick = False
    tab._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": 0.0}
    tab._source_decoder = None
    tab._source_crop = None
    tab._source_crop_path = None
    tab._source_crop_unknown_logged = False
    tab.currentRenderOptions = SimpleNamespace(videoFrameCount=TOTAL_FRAMES, videoFps=24,
                                               inputFile="/in/clip.mkv", outputPath="/out/clip.mkv",
                                               isPreview=False)
    tab._pane_display_box = lambda: (320, 180)
    tab._sync_preview_transport = lambda: None
    tab._push_preview_state = lambda: None
    tab._update_display_wanted = lambda: None
    tab._source_paint_pair = lambda *args, **kwargs: None
    # The compare's decoder is never opened in a unit test: its ask is a tuple, and a real `VideoDecoder` would need
    # the sheet's file and its own thread.
    tab._asked: list[tuple[float, bool]] = []
    tab._on_original_requested = lambda seconds, span=False: tab._asked.append((float(seconds), bool(span)))
    return tab


def test_the_start_loan_is_asked_again_and_the_returned_frame_paints_the_pane():
    """The still at 0 s: the loan written before the renderer attached is re-asked, and its answer paints.

    The first ask goes out at the start, when the backend has not attached the seek block yet - `SeekState` reads that
    generation as its baseline and never acts on it, so a pane that only asks ONCE stands empty for the whole render,
    refusing every streaming picture at its seek gate (the owner's log: "the pane holds frame 0 ... (paused)" three
    times, no frame after). The tick re-writes the request; the answer (a picture that NAMES that generation) is
    painted through the pane's result API, and the transport is still paused.

    Breaks it: the pre-fix one-shot loan (no second `request_seek`, so nothing ever paints) and any "fix" that paints
    a streaming frame instead - the frame on the plate would then be the render's head, not the held 0 s.
    """
    pane = _Pane()
    channel = _Channel()
    tab = _still_tab(pane=pane, channel=channel)

    tab._hold_pane_at_the_start(display_fed=True)
    assert channel.seeks == [0.0], f"the still at 0 s was not asked for: {channel.seeks}"
    assert tab._display_seek_pending is True
    assert tab._preview_paused is True, "the start must leave the transport PAUSED"

    # A STREAMING picture arrives first: it answers no seek, so it may not take the plate (that is the gate, and it is
    # the reason the pane stayed empty once the loan was lost).
    channel.publish(4.046, answers=None)
    tab._on_display_frame()
    assert pane.moments == [], f"a streaming frame was painted as the still: {pane.moments}"

    # The renderer has attached late and is now PRODUCING (its first frame is on the status block): the loan is
    # older than its retry window, so the tick asks again. Before that first frame the block is still the writer's
    # baseline and the renewal deliberately waits (the supersede row below pins that half).
    tab.currentFrame = 3
    tab._display_loan_at = time.monotonic() - (ProcessTab.START_LOAN_RETRY_S + 1.0)
    tab._tick_display()
    assert len(channel.seeks) == 2, f"the unanswered loan was not asked again: {channel.seeks}"
    assert channel.seeks[-1] == pytest.approx(0.0), "the retry moved off frame 0"
    assert tab._seek_generation == channel.generation, "the retry did not record the generation it waits for"
    assert tab._display_seek_pending is True

    # THE ANSWER: frame 0, naming the generation the retry wrote.
    channel.publish(0.0, answers=tab._seek_generation)
    tab._on_display_frame()

    assert pane.moments == [pytest.approx(0.0)], (
        f"the loan's answer did not reach the pane's result API: {pane.moments}")
    assert tab._preview_paused is True, "painting the still must not resume the transport"
    assert tab._display_seek_pending is False, "the pane kept waiting for a loan that was answered"
    assert tab._display_loan_fraction is not None, "the loan's own record was dropped before it could be renewed"


def test_the_start_loan_written_before_the_renderer_attaches_is_the_baseline():
    """The mechanism the retry exists for, measured on BOTH sides of the real contract (not on a stub).

    The GUI's slot (`src.preview.transport.channel.DisplayReader.request_seek`, what the start writes) and the writer's reader
    (`backend/src/utils/DisplayChannel.SeekState`, what the render process runs) are the shipped classes here: the
    request written before the process attached becomes the BASELINE the writer never acts on, and the very next
    generation is acted on. Without the retry the still at 0 s is therefore never decoded - the pane stays empty while
    the gate refuses every streaming picture (`seek_answer=None`).

    Breaks it: a writer that starts acting on its attach-time generation (then the retry is merely harmless, but this
    row would still be a lie and must be rewritten), or a GUI that reuses a generation instead of bumping it.
    """
    import os

    from backend.src.utils.DisplayChannel import SeekState
    from src.preview.transport.channel import DisplayReader

    name = f"/rve-loan-test-{os.getpid()}"
    reader = DisplayReader("rve_loan_display", box=(32, 18), seek_name=name)
    state = None
    try:
        assert reader.attached
        assert reader.request_seek(0.0) == 1, "the start loan is the first generation in a fresh block"
        state = SeekState(name)
        assert state.attached
        assert state.last_generation == 1, "the writer's attach-time generation is not the baseline any more"
        assert state.pending() is None, (
            "the writer acted on the request that was already in the block when it attached - the retry this module "
            "pins would be unnecessary")
        assert reader.request_seek(0.0) == 2
        assert state.pending() == pytest.approx(0.0), (
            "the writer ignored the generation written AFTER it attached - the loan could never be answered")
    finally:
        if state is not None:
            state.close()
        reader.release()


def test_an_answered_start_loan_is_not_asked_again():
    """Once a picture answers the loan, the tick stops asking: the retry is for an EMPTY plate, not a standing poll.

    Breaks it: a renewal keyed on a clock alone, which would re-ask a renderer that already painted and make every
    held pane pay a decode per window for ever.
    """
    pane = _Pane()
    channel = _Channel()
    tab = _still_tab(pane=pane, channel=channel)

    tab._hold_pane_at_the_start(display_fed=True)
    channel.publish(0.0, answers=tab._seek_generation)
    tab._on_display_frame()
    assert pane.moments == [pytest.approx(0.0)]

    tab._display_loan_at = time.monotonic() - (ProcessTab.START_LOAN_RETRY_S + 1.0)
    tab._tick_display()
    tab._tick_display()
    assert len(channel.seeks) == 1, f"an answered loan was asked again: {channel.seeks}"


def test_the_renewal_waits_for_the_first_frame_and_never_supersedes_its_own_ask():
    """The renewal is a bounded repair, not a poll: it waits for the renderer, asks once, and stops on payment.

    Measured live (2026-12-02, a 96-frame 1080p export): the once-a-second renewal wrote ELEVEN generations during
    one 11 s render, every one of them before the backend's first frame - so each write was the seek block's
    attach-time baseline, and every answer to a previous write was refused as older than the newest ask
    (`_picture_answers_seek` is `>=` the current generation). The pane followed the render instead of holding
    frame 0.

    Breaks it: a renewal keyed on a clock alone (the eleven-write render), one that asks while `currentFrame` is 0
    (a write nobody will ever act on), and one that keeps asking after the answer painted (a standing decode per
    window). The cap is asserted too: a lost write gets a second chance, not a poll.
    """
    pane = _Pane()
    channel = _Channel()
    tab = _still_tab(pane=pane, channel=channel)

    tab._hold_pane_at_the_start(display_fed=True)
    assert channel.seeks == [0.0], f"the still at 0 s was not asked for: {channel.seeks}"
    asked = len(channel.seeks)

    # The renderer has produced nothing yet: the seek block is not attached, so this write would be its baseline.
    tab._display_loan_at = time.monotonic() - (ProcessTab.START_LOAN_RETRY_S + 1.0)
    tab._tick_display()
    assert len(channel.seeks) == asked, (
        f"the renewal wrote before the renderer's first frame (it would be the baseline): {channel.seeks}")

    # The first frame is on the status block: ONE post-attach ask goes out.
    tab.currentFrame = 1
    tab._tick_display()
    assert len(channel.seeks) == asked + 1, "the first post-attach ask was not written"
    answered = tab._seek_generation

    # A second tick inside the window must not supersede it: an answer older than the newest ask is refused.
    tab._tick_display()
    assert len(channel.seeks) == asked + 1, f"the renewal superseded its own ask: {channel.seeks}"

    channel.publish(0.0, answers=answered)
    tab._on_display_frame()
    assert pane.moments == [pytest.approx(0.0)], f"the loan's answer did not reach the pane: {pane.moments}"
    assert tab._display_loan_paid is True

    tab._display_loan_at = time.monotonic() - (ProcessTab.START_LOAN_RETRY_S + 1.0)
    tab._tick_display()
    assert len(channel.seeks) == asked + 1, f"a paid loan was asked again: {channel.seeks}"
    assert tab._display_loan_asks <= 3, "the ask cap was not honoured"


# --- 3. the compare: a paused pane asks its own moment again in a NEW generation ---------------------


class _ComparePane:
    """The pane's side of the compare contract: its own moment, its mode, and the one source API."""

    def __init__(self, moment: float | None, mode: str = "sbs") -> None:
        self._moment = moment
        self._mode = mode
        self.sources: list[object] = []

    def shown_time(self) -> float | None:
        return self._moment

    def shown_moment(self) -> float | None:
        return self._moment

    def shown(self) -> str:
        return "result"

    def view_mode(self) -> str:
        return self._mode

    def isVisible(self) -> bool:                            # noqa: N802 - Qt spelling
        return True

    def set_source(self, snapshot) -> None:
        self.sources.append(snapshot)


def _fill_tab(pane, register, *, generation: int = 2, paused: bool = True) -> ProcessTab:
    """A compare owner with the REAL supply/present wired in, carrying what they read (no window, no decoder)."""
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.parent = SimpleNamespace()
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mkv")
    tab.isPreview = False
    tab._queue_pane_owns = False
    tab._queue_pane_path = None
    tab._queue_pane_input = None
    tab._queue_pane_output = None
    tab._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": 0.0}
    tab._source_register = register
    tab._source_decoder = SimpleNamespace(fps=24.0)
    tab._source_crop_for_pane = lambda: None
    tab._compare_watch = None
    tab._compare_watch_at = None
    tab._compare_ask_generation = None
    tab._compare_from_tick = False
    tab._source_fill_pending = None
    tab._source_fill_tries = (None, 0)
    tab._source_fill_gave_up = None
    tab._source_fill_last = None
    tab._preview_paused = bool(paused)
    tab._preview_playhead = 0.0
    tab._result_generation = int(generation)
    tab.renderProcess = _Process(True)
    tab._display = None
    tab._display_seek_pending = False
    tab._asked: list[tuple[float, bool]] = []
    tab._on_original_requested = lambda seconds, span=False: tab._asked.append((float(seconds), bool(span)))
    return tab


def test_a_paused_pane_asks_its_own_moment_again_in_a_new_generation():
    """The owner's log line, reproduced from the ASKS: an EMPTY register at 3.003, paused, budget spent in generation 1.

    `compare fill asks=0 arrivals=0 held=0 playhead=3.003 held_newest=- target=3.003 span=0` repeating, with
    `generation=2` on the pane - the three asks at 3.003 belonged to generation 1 (the cold source open), the seek
    minted generation 2 and emptied the register, and the old give-up refused every ask from then on. A budget is a
    statement about a picture; a new generation is a new picture, so it gets its own.

    The budget is spent through the SHIPPED path (three real asks in generation 1, each with its pending window closed
    by "nothing arrived"), not by seeding a tuple - the tuple is an implementation detail, the asks are the contract.

    Breaks it: the pre-fix `_source_fill_tries` keyed to the moment alone - the fill stands down on a paused pane whose
    own moment is exactly the gap it exists to fill.
    """
    register = SourceRegister(capacity=48)                 # EMPTY: the seek's generation bump cleared it
    pane = _ComparePane(3.003)
    tab = _fill_tab(pane, register, generation=1, paused=True)

    for _ in range(supply.COMPARE_FILL_MAX_TRIES):
        supply.source_fill(tab, 3.003)
        tab._source_fill_pending = None                    # the ask was answered by a different moment: nothing held
    assert len(tab._asked) == supply.COMPARE_FILL_MAX_TRIES, (
        f"the budget was not spent in generation 1: {tab._asked}")

    supply.source_fill(tab, 3.003)                         # SAME generation: the give-up holds (the bound is real)
    assert len(tab._asked) == supply.COMPARE_FILL_MAX_TRIES, (
        f"an exhausted budget asked again inside its own generation: {tab._asked}")

    tab._result_generation = 2                             # the seek's bump; the register is still empty
    supply.supply_compare_source(tab)                      # the WHOLE entry path: mode, source, playhead, fill

    assert len(tab._asked) == supply.COMPARE_FILL_MAX_TRIES + 1, (
        f"a paused pane with an empty register asked nothing in its new generation: {tab._asked}")
    assert tab._asked[-1] == (pytest.approx(3.003), False), f"the ask went somewhere else: {tab._asked[-1]}"
    assert tab._source_fill_pending is not None, "the ask was not left in flight"
    assert tab._source_fill_pending[0] == pytest.approx(3.003)
    assert tab._compare_fill_stats["asks"] == supply.COMPARE_FILL_MAX_TRIES + 1, (
        "the ask did not go through the fill's counter")
    assert tab._source_fill_tries[2] == 2, "the new budget was not recorded against the new generation"


def test_the_budget_still_bounds_the_asks_inside_one_generation():
    """The legitimate half: within ONE generation a moment the decoder cannot reach is not asked for for ever.

    `COMPARE_FILL_MAX_TRIES` exists because the arrival re-asks (once per window, ~12 a second) and a decoder that
    keeps answering a different moment would be asked for as long as the button is held. Re-arming per generation does
    not remove that bound - this row is the guard against "fixing" the stale budget by deleting the budget. It drives
    the same asks the fill itself makes, so a deleted budget shows up as a fourth ask.
    """
    register = SourceRegister(capacity=48)
    pane = _ComparePane(3.003)
    tab = _fill_tab(pane, register, generation=2, paused=True)

    for _ in range(supply.COMPARE_FILL_MAX_TRIES + 2):
        supply.source_fill(tab, 3.003)
        tab._source_fill_pending = None

    assert len(tab._asked) == supply.COMPARE_FILL_MAX_TRIES, (
        f"the per-target budget stopped bounding the asks: {tab._asked}")
    assert tab._compare_fill_stats["asks"] == supply.COMPARE_FILL_MAX_TRIES


# --- 4. the legitimate stand-down: a queue item with no produced output -----------------------------


def test_a_queue_pane_with_no_produced_output_still_stands_down_with_one_line(monkeypatch):
    """A pending/rendering queue item's INPUT beside itself is not a comparison: one line, no ask, no decoder.

    `supply_compare_source` stands down when the queue owns the pane and the file on it is not the job's produced
    output - the one stand-down the owner's report 3 does NOT license touching (a source decoder opened there could
    never paint a half). The line is the tab's own (`_log_queue_compare_no_result`) and it is said ONCE per picture,
    however many ticks ask: a per-tick line would be the same unreadable wall the fill's own counters exist to end.

    Breaks it: deleting the queue guard (the fill then climbs the counters with no arrival behind them - the defect
    `3f4619ee` fixed), and a guard that logs on every tick.
    """
    lines: list[str] = []
    monkeypatch.setattr("src.ui.tabs.ProcessTab.log", lambda message: lines.append(str(message)))

    pane = _ComparePane(2.0, mode="sbs")
    tab = _fill_tab(pane, SourceRegister(capacity=48), generation=1, paused=True)
    tab._queue_pane_owns = True
    tab._queue_pane_input = "/queue/pending.mkv"
    tab._queue_pane_path = "/queue/pending.mkv"            # the pane opened the INPUT
    tab._queue_pane_output = None                          # ... and the job has produced nothing
    tab._queue_compare_no_result_for = None

    for _ in range(3):
        supply.supply_compare_source(tab)

    assert tab._asked == [], f"the fill asked for a half a queue input cannot paint: {tab._asked}"
    assert tab._compare_fill_stats["asks"] == 0
    said = [line for line in lines if "has no produced output yet" in line]
    assert len(said) == 1, f"the stand-down was not said exactly once: {lines}"
    assert "/queue/pending.mkv" in said[0], said[0]
