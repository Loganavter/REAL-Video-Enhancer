"""The compare's owner: the ask's record, the arrival's offer, and the presentation the page asks for.

Phase 5b-5 moved `_on_original_requested` / `_on_original_frame` / `_sync_compare_source` / `_source_fill` / the press
ticket helpers out of `ProcessTab` into `src/preview/compare.py`. The four contract suites
(`test_compare_source_lag`, `test_compare_presentation`, `test_preview_contracts`, `test_queue_pane_compare`) pin the
PAGE's behaviour unchanged; this module pins the new object's own contract, which those suites cannot see:

* **the ask** records what it asked, WHEN, and under which generation - and hands the decoder the parameters the page
  used: a point ask (the LMB flash) names its own frame and carries no lead, a span ask (the fill) keeps the lead;
* **the arrival** offers the picture with the ASK's generation, and `sync()` presents it to the pane THROUGH the host,
  so the page keeps the pane, the sink and the poster rule;
* **the press** is still the session's record: a refused press opens no OPEN ticket and mints nothing (audit §6.3).

Offscreen, no window, no decoder: the host is the shipped `ProcessTab` shell the other suites build with
`object.__new__`, so the real page methods the controller calls are the ones under test.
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
# app root goes first for this module (the same preamble as `test_render_job.py` / `test_queue_pane_compare.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when this interpreter does not carry them (the house pattern).
try:  # pragma: no cover - the branch taken depends on the interpreter
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence
try:  # pragma: no cover
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo

from PySide6.QtGui import QImage  # noqa: E402

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview import compare as compare_module  # noqa: E402
from src.preview.compare import COMPARE_LEAD_FRAMES, CompareController  # noqa: E402
from src.preview.source_register import SourceRegister  # noqa: E402
from src.preview.use_cases import supply  # noqa: E402
from src.preview.use_cases import transport  # noqa: E402
from src.preview.transport import telemetry  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

FPS = 24.0
ASK = 6.548                                   # the user's ask, and the moment the pane shows
LEAD_S = COMPARE_LEAD_FRAMES / FPS


# --- fakes ------------------------------------------------------------------------------------------


class _Pane:
    """The pane's side of the compare contract: its own moment, its mode, and the one source API."""

    def __init__(self, moment: float | None = ASK, mode: str = "single",
                 ask_reason: str = "playhead") -> None:
        self._moment = moment
        self._mode = mode
        #: Why the last `originalRequested` went out: the pane's own answer (`original_ask_reason`), "mode" on an open.
        self.ask_reason = ask_reason
        #: Every `set_source` payload, in order. `None` is the gap the pane paints when nothing answers its moment.
        self.sources: list[object] = []

    def shown_time(self) -> float | None:
        return self._moment

    def shown_moment(self) -> float | None:
        return self._moment

    def shown(self) -> str:
        return "result"

    def view_mode(self) -> str:
        return self._mode

    def original_ask_reason(self) -> str:
        return str(self.ask_reason)

    def set_source(self, snapshot) -> None:
        self.sources.append(snapshot)


class _Decoder:
    """The decoder's request slot as `ask` uses it: one call per ask, every argument kept."""

    fps = FPS

    def __init__(self) -> None:
        self.requests: list[tuple[float, dict]] = []

    def request_frame(self, seconds, **kwargs) -> None:
        self.requests.append((float(seconds), dict(kwargs)))


class _Ticket:
    """The press record as the seek route writes it: ONE open ticket, closed by its refusal."""

    def __init__(self, target_s=None) -> None:
        self.open = True
        self.route = None
        self.target_s = target_s
        self.refused_for = None

    def decide(self, **fields) -> None:
        self.route = fields.get("route", self.route)

    def refused(self, reason: str) -> None:
        self.refused_for = reason
        self.open = False


class _Session:
    """The press session's two calls the page's route makes; the real one is `preview/session.py`."""

    def press(self, **fields):
        return _Ticket(fields.get("target_s"))

    def watch(self, seconds) -> None:
        pass


def _picture(tag: int = 90) -> QImage:
    image = QImage(4, 4, QImage.Format.Format_RGBA8888)
    image.fill(tag)
    return image


def _frame(pts: float, *, index: int | None = None):
    """One decoder frame as `on_frame` reads it: RGB888 bytes, a size, a stride and its moment."""
    return SimpleNamespace(buffer=bytes(4 * 2 * 3), width=4, height=2, stride=4 * 3,
                           pts=float(pts), index=index)


def _tab(pane: _Pane | None = None, *, generation: int = 7) -> ProcessTab:
    """A page with the shipped methods and only the fields the compare's bodies read."""
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane or _Pane()))
    tab.isPreview = False
    tab.renderProcess = None
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mkv", outputPath="/out/clip.mkv")
    tab._preview_paused = True
    tab._preview_playhead = 0.0
    tab._result_generation = int(generation)
    tab._queue_pane_owns = False
    tab._queue_pane_path = None
    tab._queue_pane_input = None
    tab._source_crop = None
    tab._source_crop_path = None
    tab._source_fill_pending = None
    tab._source_fill_tries = (None, 0)
    tab._source_fill_gave_up = None
    tab._source_fill_last = None
    tab._compare_watch = None
    tab._compare_watch_at = None
    tab._compare_ask_generation = None
    tab._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": 0.0}
    tab._compare_from_tick = False
    tab._source_decoder = None
    tab._source_thread = None
    tab._source_register = SourceRegister(32)
    tab._press = None
    tab._seek_watch = None
    tab._seek_pressed_at = None
    tab._seek_generation = None
    tab._seek_target_frame = None
    tab._seek_target_s = None
    tab.max_value = 0
    tab.currentFrame = 0
    tab.videoFrameCount = 0
    tab._display_seek_pending = False
    # The page-side operations `seek.on_preview_seek` asks before it can answer "no route".
    tab._clip_duration = lambda *args, **kwargs: 0.0
    tab._live_produced_fraction = lambda: 0.0
    tab._preview_session_local = None
    return tab


# --- (a) the ask records itself and names the frame the page asked for ------------------------------


def test_ask_records_the_ask_and_hands_the_decoder_the_pages_parameters(monkeypatch):
    """The ask is the decoder request PLUS its record: what, when, and under which generation.

    The page's two shapes are pinned here because they are not the same request: a POINT ask (the LMB flash, no tick)
    names its own frame (`tail_s=0`, exact), while a SPAN ask (the fill) keeps the compare's lead so the next pair's
    source is already decoded.
    """
    pane = _Pane(moment=ASK, mode="single")
    tab = _tab(pane)
    decoder = _Decoder()
    tab._source_decoder = decoder
    lines: list[str] = []
    monkeypatch.setattr(compare_module, "log", lines.append)

    assert isinstance(tab._compare, CompareController), "the page's compare owner was not constructed"

    tab._compare.ask(ASK)

    assert len(decoder.requests) == 1, f"one ask, one decoder request: {decoder.requests}"
    seconds, kwargs = decoder.requests[-1]
    assert seconds == pytest.approx(ASK)
    assert kwargs["span"] is False
    assert kwargs["exact"] is True, "a point ask names a frame's own name"
    assert kwargs["tail_s"] == 0.0, "a point ask carried the compare's lead: its walk would start before the frame"
    assert tab._compare_watch == pytest.approx(ASK), "the ask did not record what it asked for"
    assert tab._compare_ask_generation == 7, "the ask did not record the generation it belongs to"
    assert isinstance(tab._compare_watch_at, float), "the ask did not record when it went out"
    assert lines and f"asked for the source at {ASK:.3f}s" in lines[-1], lines

    # The FILL's ask is a span with the lead, and it is not exact (its walk is a live grid, not a frame's name).
    tab._compare_from_tick = True
    tab._compare.ask(ASK + LEAD_S, span=True)
    seconds, kwargs = decoder.requests[-1]
    assert seconds == pytest.approx(ASK + LEAD_S)
    assert kwargs["span"] is True
    assert kwargs["tail_s"] == pytest.approx(LEAD_S), "the continuous fill lost its lead"
    assert kwargs["exact"] is False


def test_a_single_mode_press_parks_playback_before_the_source_ask(monkeypatch):
    """Measured 2026-12-19: the single-mode LMB press during playback asked the source at a moving playhead and did
    not pause (paused=0 through 30.1 -> 40.0 s, holds at 34.451/36.453/37.788). The flash's moment is the picture on
    screen; a tail that keeps advancing turns the ask into a chase. The press parks playback BEFORE the ask, while a
    compare mode's playhead ask leaves playback to the pan gesture."""
    pane = _Pane(moment=ASK, mode="single")
    tab = _tab(pane)
    decoder = _Decoder()
    tab._source_decoder = decoder
    tab._preview_paused = False
    order: list[str] = []
    tab._pause_pane_transport = lambda: order.append("pause")
    original = decoder.request_frame

    def request_frame(seconds, **kwargs):
        order.append("ask")
        original(seconds, **kwargs)

    decoder.request_frame = request_frame
    monkeypatch.setattr(compare_module, "log", lambda message: None)

    tab._on_original_requested(ASK)

    assert order == ["pause", "ask"], f"the single-mode flash must pause before asking, got {order}"

    # A compare mode's ask is the standing fill's; its LMB is a pan (announced by `panStarted`), not the flash.
    pane._mode = "sbs"
    order.clear()
    tab._compare_from_tick = False
    tab._sync_compare_source = lambda: None
    tab._source_fill = lambda seconds: order.append("fill")

    tab._on_original_requested(ASK)

    assert order == ["fill"], f"a compare-mode ask must not take the single-mode press's pause, got {order}"


def test_a_pan_started_signal_always_goes_through_the_one_pause_path():
    """The pane's `panStarted` (middle button, compare-mode LMB, single-mode drag) parks playback.

    Called even when the flag already says paused: the flag and the decoders can disagree, and the pan must stop a
    decoder that is nevertheless playing (the reported single-mode pan bug).
    """
    tab = _tab(_Pane(moment=ASK, mode="single"))
    calls: list[int] = []
    tab._pause_pane_transport = lambda: calls.append(1)

    tab._preview_paused = False
    tab._on_preview_pan_started()
    assert calls == [1], "a pan during playback must pause the transport through the one path"

    calls.clear()
    tab._preview_paused = True
    tab._on_preview_pan_started()
    assert calls == [1], "even with the flag paused, the pan checks the decoders through the same path"


# --- (b) the arrival is offered with the ASK's generation, and sync() paints it through the host ----


def test_on_frame_offers_the_picture_with_the_asks_generation_and_sync_paints_the_pair(monkeypatch):
    """One arrival, one offer, one presentation - and the offer's generation is the ASK's, not a fresh echo.

    "Which generation does this picture answer?" is the fact that decided the 2026-12-02 hold (`pair hold half=result
    why=no-source`): a frame decoded for an ask made before a seek arrives after the bump, and stamping it with the
    tab's CURRENT token made a picture of the previous moment answerable in the new one. The ask's own generation is
    what travels with it.
    """
    pane = _Pane(moment=ASK, mode="single")
    tab = _tab(pane, generation=7)
    tab._source_decoder = _Decoder()
    monkeypatch.setattr(compare_module, "log", lambda message: None)
    monkeypatch.setattr(transport, "_log", lambda message, level="info": None)

    tab._compare.ask(ASK)                       # the ask's record: 6.548, generation 7
    tab._on_original_frame(_frame(ASK, index=157))

    held = tab._source_register.picture_for(ASK, 0.5 / FPS, generation=7)
    assert held is not None, "the arrival was not offered in the generation its ask was made in"
    assert held.origin == "decoder"
    assert tab._compare_fill_stats["arrivals"] >= 1, "the arrival counter did not move at the only site that has one"
    assert pane.sources and pane.sources[-1] is held, "the pane was not handed the picture of its own moment"

    # `sync()` is the pair presentation, and it goes through the HOST: the pane is the page's, and `present` decides
    # picture-versus-gap from the register's own bounded lookup.
    pane.sources.clear()
    assert tab._compare.sync() is False, "the register path owned a publication"
    assert pane.sources and pane.sources[-1] is held, "sync() did not present the held picture through the host"


# --- (c) a compare mode's OPEN asks for its own moment, with a budget of its own ----------------------


def test_entering_a_compare_mode_asks_for_the_source_at_the_panes_own_moment(monkeypatch):
    """A mode switch is a gesture for a pair: it asks NOW, for the moment the pane shows.

    Red before: `CompareController.ask` discarded a compare-mode ask and delegated to the fill
    (`compare.py:186-202` of the recon's HEAD), so a switch onto a cold register spent the fill's three asks in
    ~240 ms and stood down - the user's `view mode=sbs` / `compare fill asks=1 ... held=0` / then `asks=0` for 3 000
    records, with the pair appearing only when a scrub 50 minutes later minted a generation. The cold switch is the row
    below; this one pins the moment and the ask's SHAPE: the transport's clock (0.042 here) is NOT the picture's own
    moment (6.548), the ask must name the latter or every lookup would miss the pane's half, and it must go out even
    while the fill's one-in-flight window is still open - a gesture is not a retry.
    """
    pane = _Pane(moment=ASK, mode="sbs", ask_reason="mode")
    tab = _tab(pane, generation=4)
    decoder = _Decoder()
    tab._source_decoder = decoder
    tab._preview_playhead = 0.042
    # A fill ask sent a moment ago is still inside its 80 ms window: before the fix the switch delegated to the fill,
    # which saw this pending request and asked nothing at all.
    tab._source_fill_pending = (ASK, time.monotonic())
    lines: list[str] = []
    monkeypatch.setattr(compare_module, "log", lines.append)

    # The page's entry point, as the pane's signal reaches it after `set_view_mode("sbs")`.
    tab._on_original_requested(0.042)

    assert len(decoder.requests) == 1, f"the switch issued {len(decoder.requests)} asks: {decoder.requests}"
    seconds, kwargs = decoder.requests[-1]
    assert seconds == pytest.approx(ASK), (
        f"the switch asked for the transport's clock, not the picture's own moment: {seconds}")
    assert kwargs["span"] is False and kwargs["tail_s"] == 0.0, (
        "a mode entry is one point ask; a span would walk away from the moment on screen")
    assert kwargs["exact"] is False, (
        "a mode entry names the pane's moment (a derived grid on a live tail), not a press's frame name")
    assert tab._compare_watch == pytest.approx(ASK), "the ask's record did not name the moment it asked for"
    assert tab._compare_ask_generation == 4
    assert tab._source_fill_pending is None, "the gesture's ask left the previous request's window in place"
    assert lines and f"asked for the source at {ASK:.3f}s" in lines[-1], lines


def test_a_mode_entry_re_arms_the_fill_and_a_late_answer_still_completes_the_pair(monkeypatch):
    """The three-ask budget is spent per (moment, generation); an OPEN is a new gesture and gets a new one.

    Red before: `_source_fill_tries` was keyed to the moment and the generation only, and a mode switch mints neither.
    A cold open (a few hundred ms on a 1440p source) or a keyframe rewind (median 176 ms) outlives the three asks'
    240 ms window, so the entry inherited a spent budget and never asked again - while the SAME grammar a scrub gets
    (a new generation) always recovered. Here the budget is spent first, the switch re-arms it, and the source that
    answers on the next tick completes the pair on the pane.
    """
    pane = _Pane(moment=ASK, mode="sbs", ask_reason="mode")
    tab = _tab(pane, generation=4)
    decoder = _Decoder()
    tab._source_decoder = decoder
    monkeypatch.setattr(compare_module, "log", lambda message: None)

    for _ in range(supply.COMPARE_FILL_MAX_TRIES):
        tab._source_fill(ASK)
        tab._source_fill_pending = None       # the ask went unanswered: its one-in-flight window is over
    assert len(decoder.requests) == supply.COMPARE_FILL_MAX_TRIES, f"the budget did not spend: {decoder.requests}"
    assert tab._source_fill_tries[1] == supply.COMPARE_FILL_MAX_TRIES

    # A fourth ask at the SAME moment and generation is refused: that is the stand-down the user saw.
    tab._source_fill(ASK)
    tab._source_fill_pending = None
    assert len(decoder.requests) == supply.COMPARE_FILL_MAX_TRIES, "the spent budget did not bound the fill"
    assert tab._source_fill_gave_up == pytest.approx(round(ASK, 3))

    # The switch: the fill gets its own budget, and the pane's moment is asked for here and now.
    tab._on_original_requested(ASK)

    assert tab._source_fill_gave_up is None, "the entry kept the previous attempt's give-up marker"
    assert len(decoder.requests) == supply.COMPARE_FILL_MAX_TRIES + 1, (
        f"the switch did not ask: {decoder.requests}")

    # The fill's next tick after the entry is the FOURTH ask at this moment - and the source answers it.
    tab._source_fill(ASK)
    assert len(decoder.requests) == supply.COMPARE_FILL_MAX_TRIES + 2, (
        f"the re-armed fill stood down: {decoder.requests}")
    assert tab._source_fill_tries[1] == 1, "the new budget was not recorded from the entry"

    tab._on_original_frame(_frame(ASK, index=157))
    held = tab._source_register.picture_for(ASK, 0.5 / FPS, generation=4)
    assert held is not None and held.origin == "decoder", "the late answer was not offered in the ask's generation"
    assert pane.sources and pane.sources[-1] is held, "the pair did not complete on the pane"


def test_a_source_that_cannot_open_says_why_in_the_preview_log():
    """`answer=none` with a REASON: the log must decide "never published" from "published late".

    The open verdict and the source path lived only in `log.txt` (`compare.py:382-392` of the recon's HEAD), so the
    user's failing session could not say whether the ask ever reached the decoder - the recon's own kill condition.
    A pane that names no input is the deterministic branch of that exit; the line carries the reason, the moment and
    the generation, so one grep on the next run's `preview-log.txt` answers it.
    """
    pane = _Pane(moment=ASK, mode="sbs", ask_reason="mode")
    tab = _tab(pane, generation=4)
    tab.currentRenderOptions = SimpleNamespace(inputFile="", outputPath="")
    records: list[str] = []
    telemetry.set_writer(lambda line, _which: records.append(line))
    try:
        tab._on_original_requested(ASK)
    finally:
        telemetry.set_writer(None)

    failures = [line for line in records if line.startswith("preview: compare source ask failed ")]
    assert len(failures) == 1, f"the failed ask wrote {failures} (all records: {records})"
    fields = telemetry.parse(failures[0])
    assert fields["answer"] == "none"
    assert fields["reason"] == "no-source-file", fields
    assert fields["wanted"] == f"{ASK:.3f}"
    assert fields["path"] == "-" and fields["mode"] == "sbs" and fields["generation"] == "4"


# --- (d) a refused press opens no OPEN ticket and mints nothing -------------------------------------


def test_a_refused_press_opens_no_ticket_and_mints_nothing():
    """Audit §6.3: a press no route can serve must not move the result token or touch the register.

    The ticket is the session's record of the ATTEMPT (it exists, and says why it was refused); what a refusal may not
    do is leave it OPEN, mint a generation or empty the register - the blank left half after a click, and a register
    wiped 10-60x/second during a drag.
    """
    tab = _tab(_Pane(moment=ASK, mode="sbs"), generation=3)
    minted: list[int] = []
    tab._next_result_generation = lambda: minted.append(1) or 4
    tab._press_session = _Session
    register = tab._source_register
    register.offer(ASK, _picture(), "decoder", generation=3)

    served = tab._on_preview_seek(0.5)          # no tail, no decoder, no renderer: every route refuses

    assert served is False, "a press nothing can answer was reported as accepted"
    assert minted == [], "a refused press minted a result generation"
    assert tab._result_generation == 3, "a refused press moved the result token"
    ticket = tab._compare.ticket()
    assert ticket is not None, "the attempt was not recorded at all (the user needs the line)"
    assert ticket.open is False, "the refused press left an OPEN ticket: the marker would stand on it"
    assert ticket.refused_for == "no-render-and-no-file-decoder", ticket.refused_for
    assert len(register) == 1, "a refused press emptied the compare register"
    assert register.picture_for(ASK, 0.5 / FPS, generation=3) is not None
