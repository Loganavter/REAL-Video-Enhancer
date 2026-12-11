"""A press past the produced band parks on its moment: the picture must arrive once the render reaches it.

Measured 2026-12-10: a strip press ahead of the produced edge paints the dark "not processed" plate (2026-12-08), the
render then PASSES that time and the frame exists - and the pane stays a placeholder, because a HELD pane receives no
streaming frames and nothing ever reads the block again except another seek. The tick is the only clock a held pane
has, so it carries the re-read: one ask when the produced edge reaches the parked moment, bounded, and the parked state
ends as soon as a picture at-or-after that moment is on screen.

Offscreen: the page is built with `object.__new__` (the house style of `test_seek_ceiling.py`) against a fake pane and
a fake bridge, so no block, no window and no render are involved.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The app's `ProcessTab` needs ITS `src.constants`, so the app root goes first for this module (see test_seek_ceiling).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - the branch taken depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

CLIP_SECONDS = 100.0


class _Pane:
    """Enough of the shipped surface: the picture write and the moment it names."""

    def __init__(self, moment: float | None = None) -> None:
        self._moment = moment
        self.cleared = 0

    def shown_time(self) -> float | None:
        return self._moment

    def set_frame(self, image, **_kwargs) -> None:
        if image is None:
            self.cleared += 1
            self._moment = None

    def width(self) -> int:  # noqa: N802 - Qt spelling
        return 800

    def height(self) -> int:  # noqa: N802 - Qt spelling
        return 600

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt spelling
        return 1.0


def _tab(*, paused: bool = True, moment: float | None = None) -> tuple[ProcessTab, _Pane, list]:
    """An export page whose pane is fed by the display feed, with the block's asks recorded instead of written."""
    pane = _Pane(moment)
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.isPreview = False
    tab.__dict__["_queue"] = SimpleNamespace(
        _queue_pane_output=None, _queue_pane_input="", _queue_pane_path="", _queue_pane_position=0.0,
        owns=lambda: False, jobs=lambda: [], reopen_at_current=lambda: None, reset_position=lambda: None,
    )
    tab.renderProcess = SimpleNamespace(poll=lambda: None)
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mov", outputPath="/out/clip.mkv")
    tab.__dict__["_preview_paused"] = bool(paused)
    tab.fps = 25.0
    tab.max_value = 1000.0
    tab.currentFrame = 200.0                    # 20 % produced: 20 s of a 100 s clip
    tab._clip_duration = lambda owner=None: CLIP_SECONDS
    asks: list = []

    def ask(fraction, hold=True):
        asks.append((float(fraction), bool(hold)))
        return True

    tab._display_bridge = SimpleNamespace(announce_box=lambda box: None, ask=ask)
    tab._display = SimpleNamespace(attached=True)
    tab._live_tail = None
    tab._preview_decoder = None
    tab._display_seek_pending = False
    tab._pane_panning = False
    return tab, pane, asks


def test_a_press_past_the_band_parks_the_moment_it_asked_for():
    """The dark plate is a PLACEHOLDER FOR A TIME, not an empty pane: the page remembers which time it stands on."""
    tab, pane, _ = _tab()

    tab._show_unprocessed(42.0)

    assert pane.cleared == 1, "the plate replaces the picture"
    assert tab._preview_playhead == pytest.approx(42.0)
    assert getattr(tab, "_parked_moment", None) == pytest.approx(42.0), (
        "the moment must survive the press: nothing else carries it to the next tick")


def test_the_parked_moment_is_not_read_again_while_the_render_has_not_reached_it():
    """The unproduced region is the dark plate on purpose (2026-12-08): asking there would decode what does not exist."""
    tab, _pane, asks = _tab()
    tab._show_unprocessed(42.0)                 # 20 s produced, 42 s parked

    tab._reask_parked_moment()

    assert asks == [], "the block was asked for a moment the render has not produced"


def test_the_parked_moment_is_asked_again_the_moment_production_reaches_it():
    """The frame exists once the render passes the time; the held pane gets no stream, so the tick asks for it."""
    tab, _pane, asks = _tab()
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0                    # 42.1 % produced: the edge has just passed 42 s

    tab._reask_parked_moment()

    assert asks == [(pytest.approx(0.42), True)], (
        f"one ask for the parked moment (42 s of 100 s), held, got {asks}")


def test_one_ask_holds_the_tick_off_until_its_own_deadline():
    """The pane's watch is 1.5 s: a second ask inside that window would supersede the first one's answer."""
    tab, _pane, asks = _tab()
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    tab._reask_parked_moment()
    tab._reask_parked_moment()

    assert len(asks) == 1, f"the tick asked twice for one frame: {asks}"


def test_the_asks_are_bounded_and_then_the_plate_stands():
    """A renderer that cannot answer must not be asked for ever: three tries, then the plate is the honest picture."""
    tab, _pane, asks = _tab()
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    for _ in range(tab.PARKED_ASKS + 2):
        tab._parked_asked_at = 0.0              # every retry window elapsed
        tab._reask_parked_moment()

    assert len(asks) == tab.PARKED_ASKS, f"asks must stop at {tab.PARKED_ASKS}, got {len(asks)}"


def test_the_parked_state_ends_when_the_picture_arrives():
    """A picture at-or-after the parked moment is the answer: the waiting is over and no ask is made."""
    tab, pane, asks = _tab()
    tab._show_unprocessed(42.0)
    pane._moment = 42.0                         # the block answered and the pane painted that frame
    tab.currentFrame = 421.0

    tab._reask_parked_moment()

    assert getattr(tab, "_parked_moment", None) is None, "a painted moment must end the wait"
    assert asks == [], "a picture on screen is not a reason to ask the block again"


def test_a_playing_pane_is_never_asked_for_a_frame_it_receives():
    """A following pane gets the frames from the stream; the parked re-read is for the HELD pane only."""
    tab, _pane, asks = _tab(paused=False)
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    tab._reask_parked_moment()

    assert asks == [], "a playing pane was asked for a still it already receives"


def test_a_new_press_supersedes_the_parked_moment():
    """Another press parks somewhere else; the old plate must not be asked for afterwards."""
    tab, _pane, asks = _tab()
    tab._show_unprocessed(42.0)
    tab.max_value = 1000.0
    tab.currentFrame = 421.0

    tab._on_preview_seek(0.5)                   # a press: 50 % of the clip, past the 42.1 % edge

    assert getattr(tab, "_parked_moment", None) == pytest.approx(50.0), (
        "the new press parks on ITS moment")
    assert all(fraction == pytest.approx(0.5) for fraction, _hold in asks), (
        f"only the new moment may be asked for, got {asks}")


def test_a_cleared_pane_forgets_the_parked_moment():
    """The empty field (a stop, nothing selected) has no moment to wait for."""
    tab, _pane, _asks = _tab()
    tab._show_unprocessed(42.0)

    tab._clear_pane()

    assert getattr(tab, "_parked_moment", None) is None


def test_an_open_press_owns_the_ask_and_its_record():
    """A press that is still open already wrote its record: a second ask would fight its route facts and its deadline.

    The press past the band closes as `route="unprocessed"` and lives until the session's 1.5 s deadline; asking inside
    that window makes the block answer a request nothing will close - the log then reads `seek abandoned` while the
    picture actually arrived.
    """
    tab, _pane, asks = _tab()
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0
    tab._press = type("_Ticket", (), {"open": True, "decide": lambda self, **_kw: self})()

    tab._reask_parked_moment()

    assert asks == [], "the tick asked while a press was still open"
    assert getattr(tab, "_parked_moment", None) == pytest.approx(42.0), (
        "the moment stays parked: the press's own deadline ends before the next ask")
