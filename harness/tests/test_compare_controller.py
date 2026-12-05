"""The compare's owner: the ask's record, the arrival's offer, and the presentation the page asks for.

Phase 5b-5 moved `_on_original_requested` / `_on_original_frame` / `_sync_compare_source` / `_source_fill` / the press
ticket helpers out of `ProcessTab` into `src/ui/preview/compare.py`. The four contract suites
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

from src.ui.ProcessTab import ProcessTab  # noqa: E402
from src.ui.preview import compare as compare_module  # noqa: E402
from src.ui.preview.compare import COMPARE_LEAD_FRAMES, CompareController  # noqa: E402
from src.ui.preview.source_register import SourceRegister  # noqa: E402
from src.ui.preview.use_cases import transport  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

FPS = 24.0
ASK = 6.548                                   # the owner's ask, and the moment the pane shows
LEAD_S = COMPARE_LEAD_FRAMES / FPS


# --- fakes ------------------------------------------------------------------------------------------


class _Pane:
    """The pane's side of the compare contract: its own moment, its mode, and the one source API."""

    def __init__(self, moment: float | None = ASK, mode: str = "single") -> None:
        self._moment = moment
        self._mode = mode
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
    monkeypatch.setattr(transport, "_log", lambda message: None)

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


# --- (c) a refused press opens no OPEN ticket and mints nothing -------------------------------------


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
    assert ticket is not None, "the attempt was not recorded at all (the owner needs the line)"
    assert ticket.open is False, "the refused press left an OPEN ticket: the marker would stand on it"
    assert ticket.refused_for == "no-render-and-no-file-decoder", ticket.refused_for
    assert len(register) == 1, "a refused press emptied the compare register"
    assert register.picture_for(ASK, 0.5 / FPS, generation=3) is not None
