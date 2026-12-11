"""Wave W4b: ONE moment baseline. The picture on screen owns the moment; the engine and the page derive from it.

Before the wave "is this picture older than the one on screen" was answered twice with two tolerances - the pane's
learned half frame (`decision.may_paint`) and the engine's `EngineState.half_frame`, which only a `LoanAsked` ever wrote
and so stayed `0.0` until somebody pressed. One picture inside the pane's half frame was therefore refused by the engine
and admitted by the pane (or the reverse), and the page copied the PRODUCER's number into its marker without asking the
pane whether it had accepted the picture - so a refused picture moved the marker to a moment nothing stood at.

The tests are written against names both trees have (`_decide_frame`, `_on_display_frame`, `shown_moment`) so they run on
the pre-change src and fail on its ANSWERS.
"""

from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

_ROOTS = pathlib.Path(__file__).resolve().parents[2]
# BOTH the app and the backend own a `src` directory; the app's `ProcessTab` needs ITS `src.constants` (the house
# order of `test_pause_answers_requests.py`).
_ORIGINAL_SYS_PATH = list(sys.path)
if str(_ROOTS) in sys.path:
    sys.path.remove(str(_ROOTS))
sys.path.insert(0, str(_ROOTS))
sys.modules.pop("src.constants", None)
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *args, **kwargs: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _key, _value in _attrs.items():
            setattr(_module, _key, _value)
        sys.modules[_name] = _module

pytest.importorskip("PySide6")

from PySide6.QtGui import QImage                                            # noqa: E402

from src.preview.decision import Picture, may_paint                          # noqa: E402
from src.ui.tabs.ProcessTab import ProcessTab                               # noqa: E402
from tests.preview.page_presenter import install_presenter                  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _RefusingPane:
    """A pane that HOLDS its 1.0 s picture and refuses every offer: the refusal `may_paint` cannot model.

    The engine admits a picture against its own baseline; the pane can still refuse one (its own moment rule, a pair
    without a moment). A real `VideoPreviewSurface` does this through `set_result`; this double keeps the same API -
    `shown_moment()`/`shown_time()` name the picture that stayed, and `set_result`/`set_frame` record the refusal.
    """

    def __init__(self, moment: float = 1.0, half_frame: float = 0.5 / 24.0) -> None:
        self.moment = float(moment)
        self.half_frame = float(half_frame)
        self.offers: list[object] = []

    def set_result(self, result) -> None:
        self.offers.append(result)          # refused: the shown moment does not move

    def set_frame(self, image, **kwargs) -> None:
        self.offers.append(("frame", kwargs.get("media_time")))

    def shown_moment(self) -> float:
        return self.moment

    def shown_time(self) -> float:
        return self.moment

    def source_half_frame_s(self) -> float:
        return float(self.half_frame)

    def set_progress(self, **kwargs) -> None:
        pass

    def isVisible(self) -> bool:  # noqa: N802 - Qt spelling
        return True

    def width(self) -> int:  # noqa: N802 - Qt spelling
        return 800

    def height(self) -> int:  # noqa: N802 - Qt spelling
        return 600

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt spelling
        return 1.0

    def zoom_is_fit(self) -> bool:
        return False


class _Session:
    def observe(self, event) -> None:
        pass


def _feed_page(*, pane=None, paused: bool = True, offered: float = 0.0) -> ProcessTab:
    """An EXPORT page whose pane is painted by the display feed, with the shipped engine installed."""
    pane = pane if pane is not None else _RefusingPane(0.0)
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.isPreview = False
    tab._display = SimpleNamespace(attached=True, seek_answer=None, media_time=float(offered), seq=1)
    tab._feed = None
    tab._live_tail = None
    tab._preview_decoder = None
    tab.renderProcess = SimpleNamespace(poll=lambda: None)
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mov", videoWidth=1440, videoHeight=1080,
                                               modelScale=2, outputPath="/out/clip.mkv", overrideUpscaleScale=0)
    tab.__dict__["_preview_paused"] = bool(paused)
    tab._pane_panning = False
    tab._clip_duration = lambda owner=None: 10.0
    tab.currentFrame = 95
    tab.max_value = 100
    tab._result_generation = 0
    tab._seek_generation = None
    tab._preview_playhead = float(pane.shown_moment() or 0.0)
    tab._pane_moment_known = True
    tab._source_fill = lambda *args, **kwargs: None
    tab._source_paint_pair = lambda *args, **kwargs: None
    tab._press_session = lambda: _Session()
    tab._result_playhead = lambda owner=None: float(pane.shown_moment() or 0.0)
    tab._update_display_wanted = lambda: None
    tab._sync_preview_transport = lambda: None
    tab._queue_pane_owns = False
    tab._queue_pane_path = ""
    tab._queue_pane_input = None
    tab._queue_pane_output = None
    tab._queue_pane_position = 0.0
    tab.__dict__["_queue"] = SimpleNamespace(inputs=lambda: (False, "", None, None, None))
    install_presenter(tab)
    return tab


def _picture() -> QImage:
    image = QImage(2, 2, QImage.Format.Format_RGB32)
    image.fill(0)
    return image


# -- one tolerance for one picture -------------------------------------------------------------------

def test_the_engine_uses_the_panes_tolerance_not_its_own_stale_copy():
    """The engine judges a picture with the tolerance that TRAVELLED WITH IT, not the one an old ask left behind.

    Red on `0ed74f1a` in the shape it can be shown: `EngineState.half_frame` was written only by `LoanAsked`, so a
    tolerance recorded at a press (or the `0.0` a fresh engine starts with) decided pictures long after the pane's
    cadence had changed. Here the state carries a WIDE 0.5 from an old ask and the picture carries the pane's real
    1/48: a picture 0.2 s behind the standing one is admitted by the engine's old copy and refused by the pane's rule.
    """
    from src.preview.engine import EngineState, FrameArrived, Source, step

    #: A HELD pane with an open ask: the moment rule is the held pane's gate (`_not_passed`), and the ask admits the
    #: picture into it - the frame below carries the ask's generation.
    state = EngineState(source=Source.FEED, serial=4, paused=True, has_picture=True, moment=1.0,
                        picture_serial=4, half_frame=0.5, loan_pending=True, loan_source=Source.FEED, loan_seek=5)
    pane_half = 0.5 / 24.0
    behind = 1.0 - 0.2
    stale, _ = step(state, FrameArrived(source=Source.FEED, serial=4, moment=behind, seek_answer=5))
    fresh, _ = step(state, FrameArrived(source=Source.FEED, serial=4, moment=behind, seek_answer=5,
                                        half_frame=pane_half))
    assert stale.has_picture and stale.moment == behind, "the wide copy admits a picture the pane has passed"
    assert fresh is state, "the pane's tolerance refuses it - the engine must not admit what the pane refuses"
    verdict = may_paint(Picture(source="feed", epoch=4, moment=behind, seek_answer=5),
                        tabbed_pane_state(moment=1.0, half_frame=pane_half, epoch=4))
    assert verdict.paint is False, "the pane's own rule is the one the engine must agree with"


def test_the_page_passes_the_cadence_the_pane_has_now_not_the_ones_its_ask_named():
    """The ask records a tolerance; the pane's cadence can change before the answer. The engine must use the CURRENT.

    Red on `0ed74f1a` through the page: `_shadow_loan_asked` left the pane's old half frame in the engine, the pane then
    learned a slower cadence, and a picture 50 ms behind the standing one was refused by the engine and admitted by the
    pane - the pane's own rule said "same picture" and the engine kept the pane on the old one.
    """
    pane = _RefusingPane(moment=1.0, half_frame=0.5 / 24.0)
    tab = _feed_page(pane=pane, paused=False)
    assert tab._decide_frame("feed", 1.0) is True
    tab._ensure_host().set_paused(True)                 # the hold (no mint: the epoch is unchanged)
    tab._seek_generation = 3
    tab._shadow_loan_asked(0.0)                         # the ask, recorded with the 24 fps half frame
    pane.half_frame = 0.5 / 6.0                         # ... the pane learns a 6 fps cadence afterwards
    behind = 1.0 - 0.05
    engine = tab._decide_frame("feed", behind, seek_answer=3)
    pane_verdict = may_paint(
        Picture(source="feed", epoch=0, moment=behind),
        tab._pane_decision_state(paused=True, seek_pending=True, moment=1.0, half_frame=pane.half_frame))
    assert engine is pane_verdict.paint, (
        f"the engine answered {engine} with the tolerance its ask recorded and the pane answered "
        f"{pane_verdict.paint} ({pane_verdict.code}) with the one it has now")
    assert engine is True, "the pane holds this picture: a 50 ms step inside its current half frame"


def tabbed_pane_state(*, moment, half_frame, epoch):
    """The pane's frozen state for the comparison above: a FEED painter, permitted, not held, epoch `epoch`."""
    from src.preview.decision import PaneState

    return PaneState(painter="feed", permitted=True, queue_empty=False, panning=False, epoch=int(epoch),
                     moment=float(moment), half_frame=float(half_frame), paused=True, seek_pending=True,
                     seek_generation=None, names_seek=False, pair_required=False)


def test_an_equal_moment_is_not_a_pass():
    """A re-offer of the moment already on screen is the same picture, not an older one (the `>=` boundary)."""
    from src.preview.decision import older_than

    assert older_than(1.0, 1.0, 0.0) is False
    assert older_than(1.0 - 0.02, 1.0, 0.5 / 24.0) is False
    assert older_than(1.0 - 0.03, 1.0, 0.5 / 24.0) is True
    assert older_than(None, 1.0, 0.5) is False, "a picture with no time is judged by the ask, not the moment"
    assert older_than(0.5, None, 0.5) is False, "an empty pane has nothing to be behind"


# -- the page's marker derives from the pane ---------------------------------------------------------

def test_the_page_marker_reads_the_pane_not_the_producer():
    """A picture the pane REFUSED must not move the page's playhead: the marker names the picture on screen.

    Red on `0ed74f1a`: `_display_commit` copied the reader's `shown_time()` into `_preview_playhead` after the commit,
    without asking the pane whether it had accepted the picture - a fresh engine admits an offer the pane's own moment
    rule refuses (a job start replaces the engine and leaves the picture), and the marker jumped to it.
    """
    pane = _RefusingPane(moment=1.0)
    tab = _feed_page(pane=pane, paused=False, offered=0.5)
    assert tab._preview_playhead == pytest.approx(1.0), "the fixture starts on the pane's picture"

    tab._on_display_frame(_picture())

    assert pane.offers, "the offer must reach the pane, or this test proves nothing"
    assert tab._preview_playhead == pytest.approx(1.0), (
        "the page moved its marker to a moment the pane refused: it copies the producer's number, not the pane's")
