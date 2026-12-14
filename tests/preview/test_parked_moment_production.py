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


def _tab(*, paused: bool = True, moment: float | None = None,
         live_tail: bool = False) -> tuple[ProcessTab, _Pane, list]:
    """An export page whose pane is fed by the display feed, with the tail's seeks recorded instead of written."""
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
    seeks: list = []
    tail = SimpleNamespace(seek=lambda seconds, **kw: seeks.append(
        (float(seconds), bool(kw.get("attempt_past_edge", False)))))
    tab._display_bridge = SimpleNamespace(announce_box=lambda box: None, ask=lambda fraction, hold=True: True)
    tab._display = SimpleNamespace(attached=True)
    tab._live_tail = tail if live_tail else None
    tab._preview_decoder = None
    tab._display_seek_pending = False
    tab._pane_panning = False
    mints: list = []
    tab._mints = mints
    tab._next_result_generation = lambda: (mints.append(1), 7)[1]
    return tab, pane, seeks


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
    tab, _pane, seeks = _tab(live_tail=True)
    tab._show_unprocessed(42.0)                 # 20 s produced, 42 s parked

    tab._reask_parked_moment()

    assert seeks == [], "the tail was asked for a moment the render has not produced"


def test_the_parked_moment_is_asked_again_the_moment_production_reaches_it():
    """The frame exists once the render passes the time; the held pane gets no stream, so the tick re-reads it.

    The re-read goes through the LIVE TAIL reading the growing output file, not through the removed on-demand display
    ask: the old path answered "nothing to ask" three times and the dark plate stood forever (live 2026-12-14).
    `attempt_past_edge` is required because a held tail stops polling, so its published edge is behind the writer.
    """
    tab, _pane, seeks = _tab(live_tail=True)
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0                    # 42.1 % produced: the edge has just passed 42 s

    tab._reask_parked_moment()

    assert seeks == [(pytest.approx(42.0), True)], (
        f"one tail seek at the parked moment, past the stale edge, got {seeks}")
    assert tab._mints == [1], "a served re-read mints the generation like every served seek"


def test_a_parked_moment_without_a_tail_starts_one_on_the_output_file():
    """The tail may not exist yet when the press parked; the recovery opens it on the render's output path."""
    tab, _pane, seeks = _tab()
    started: list = []
    tail = SimpleNamespace(seek=lambda seconds, **kw: seeks.append(
        (float(seconds), bool(kw.get("attempt_past_edge", False)))))

    def start(path, *, reset_press=True):
        started.append((str(path), bool(reset_press)))

    def ensure():
        if started and tab._live_tail is None:
            tab._live_tail = tail

    tab._start_live_tail = start
    tab._ensure_live_tail = ensure
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    tab._reask_parked_moment()

    assert started == [("/out/clip.mkv", False)], (
        f"the tail starts on the output file without dropping the parked state, got {started}")
    assert seeks == [(pytest.approx(42.0), True)], f"the new tail is asked for the parked moment, got {seeks}"


def test_a_parked_moment_never_asks_a_non_streamable_output():
    """An MP4 grows without a readable index until close; the plate is honest there, not a seek that can never answer."""
    tab, _pane, seeks = _tab(live_tail=True)
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mov", outputPath="/out/clip.mp4")
    tab._live_tail = None
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    tab._reask_parked_moment()

    assert seeks == [], f"a growing MP4 cannot answer a tail seek, got {seeks}"
    assert getattr(tab, "_parked_moment", None) == pytest.approx(42.0)


def test_one_ask_holds_the_tick_off_until_its_own_deadline():
    """The pane's watch is 1.5 s: a second ask inside that window would supersede the first one's answer."""
    tab, _pane, seeks = _tab(live_tail=True)
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    tab._reask_parked_moment()
    tab._reask_parked_moment()

    assert len(seeks) == 1, f"the tick asked twice for one frame: {seeks}"


def test_the_asks_are_bounded_and_then_the_plate_stands():
    """A renderer that cannot answer must not be asked for ever: three tries, then the plate is the honest picture."""
    tab, _pane, seeks = _tab(live_tail=True)
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    for _ in range(tab.PARKED_ASKS + 2):
        tab._parked_asked_at = 0.0              # every retry window elapsed
        tab._reask_parked_moment()

    assert len(seeks) == tab.PARKED_ASKS, f"asks must stop at {tab.PARKED_ASKS}, got {len(seeks)}"


def test_the_parked_state_ends_when_the_picture_arrives():
    """A picture at-or-after the parked moment is the answer: the waiting is over and no ask is made."""
    tab, pane, seeks = _tab(live_tail=True)
    tab._show_unprocessed(42.0)
    pane._moment = 42.0                         # the block answered and the pane painted that frame
    tab.currentFrame = 421.0

    tab._reask_parked_moment()

    assert getattr(tab, "_parked_moment", None) is None, "a painted moment must end the wait"
    assert seeks == [], "a picture on screen is not a reason to ask the block again"


def test_a_playing_pane_is_never_asked_for_a_frame_it_receives():
    """A following pane gets the frames from the stream; the parked re-read is for the HELD pane only."""
    tab, _pane, seeks = _tab(paused=False, live_tail=True)
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0

    tab._reask_parked_moment()

    assert seeks == [], "a playing pane was asked for a still it already receives"


def test_a_new_press_supersedes_the_parked_moment():
    """Another press parks somewhere else; the old plate must not be asked for afterwards."""
    tab, _pane, seeks = _tab()
    tab._show_unprocessed(42.0)
    tab.max_value = 1000.0
    tab.currentFrame = 421.0

    tab._on_preview_seek(0.5)                   # a press: 50 % of the clip, past the 42.1 % edge

    assert getattr(tab, "_parked_moment", None) == pytest.approx(50.0), (
        "the new press parks on ITS moment")
    assert seeks == [], (
        f"the new press parks its own moment; the old one is not read again, got {seeks}")


def test_a_cleared_pane_forgets_the_parked_moment():
    """The empty field (a stop, nothing selected) has no moment to wait for."""
    tab, _pane, _seeks = _tab()
    tab._show_unprocessed(42.0)

    tab._clear_pane()

    assert getattr(tab, "_parked_moment", None) is None


def test_an_open_press_owns_the_ask_and_its_record():
    """A press that is still open already wrote its record: a second ask would fight its route facts and its deadline.

    The press past the band closes as `route="unprocessed"` and lives until the session's 1.5 s deadline; asking inside
    that window makes the block answer a request nothing will close - the log then reads `seek abandoned` while the
    picture actually arrived.
    """
    tab, _pane, seeks = _tab(live_tail=True)
    tab._show_unprocessed(42.0)
    tab.currentFrame = 421.0
    tab._press = type("_Ticket", (), {"open": True, "decide": lambda self, **_kw: self})()

    tab._reask_parked_moment()

    assert seeks == [], "the tick asked while a press was still open"
    assert getattr(tab, "_parked_moment", None) == pytest.approx(42.0), (
        "the moment stays parked: the press's own deadline ends before the next ask")
