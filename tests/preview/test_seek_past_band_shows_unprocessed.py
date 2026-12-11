"""A seek past the produced band shows the dark "not processed" screen instead of decoding a frame.

The strip already paints a grey band over what the render has not produced yet. A press there used to ask the
renderer for one on-demand frame (a model pass) and show it over that band - a picture the export does not contain.
The decision (2026-12-08) is the opposite: the unprocessed region shows the dark screen instead of a decode, and
nothing is decoded for it.

Two halves are pinned: the band test (what counts as "not produced yet", with one frame of tolerance so the boundary
does not flicker), and the page's own effect (the pane is emptied - its matte IS the dark surface - and the playhead
moves to the asked moment).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


def _process_tab():
    try:  # pragma: no cover - depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        stub = types.ModuleType("pypresence")
        stub.Presence = object
        sys.modules["pypresence"] = stub
    from src.ui.tabs.ProcessTab import ProcessTab

    return ProcessTab


def test_the_band_test_is_a_frame_of_tolerance_around_the_edge():
    from src.preview.use_cases.seek import _past_the_produced_band

    tab = types.SimpleNamespace(fps=24.0)
    assert _past_the_produced_band(tab, 5.0, 10.0) is False, "inside the produced band"
    assert _past_the_produced_band(tab, 10.0, 10.0) is False, "the edge itself is produced"
    assert _past_the_produced_band(tab, 10.01, 10.0) is False, "half a frame past the edge is still the edge"
    assert _past_the_produced_band(tab, 11.0, 10.0) is True, "a second past the edge is not produced"
    # Unknown inputs keep the old routing: there is nothing to compare against.
    assert _past_the_produced_band(tab, None, 10.0) is False
    assert _past_the_produced_band(tab, 5.0, None) is False


def test_the_page_empties_the_pane_and_moves_the_playhead():
    ProcessTab = _process_tab()
    tab = ProcessTab.__new__(ProcessTab)
    calls: list[object] = []
    pane = types.SimpleNamespace(set_frame=lambda image: calls.append(image))
    tab.pane = lambda: pane
    synced: list[int] = []
    tab._sync_preview_transport = lambda: synced.append(1)

    tab._show_unprocessed(12.5)

    assert calls == [None], "the pane must be emptied - its matte is the dark screen"
    assert tab._preview_playhead == pytest.approx(12.5)
    assert synced == [1], "the transport/marker must be synced to the moment that was asked for"


class _RecordingSink:
    """Enough of the presenter for these rows: what the page cleared and what fallback it asked for."""

    def __init__(self) -> None:
        self.cleared = 0
        self.poster_asks: list[str] = []

    def clear(self) -> None:
        self.cleared += 1

    def current_source(self):
        return None

    def ensure_poster(self, path, *, generation: int = 0) -> None:
        self.poster_asks.append(str(path))

    def set_refusal_reason(self, reason) -> None:
        return


def test_the_plate_drops_the_sink_painter_and_tells_the_engine(qapp):
    """The dark plate empties the pane AND the sink: one event, or the two disagree about who paints.

    The plate wrote `pane.set_frame(None)` alone, so the sink kept naming its last painter (`_current_source`) while
    the pane showed nothing - and the engine was never told, so it kept `has_picture=True` at the plate's moment. Both
    lies cancelled each other until either side changed: a poster that may paint again, a late frame judged against a
    picture that is not there.
    """
    from src.preview.engine import FrameArrived, JobStarted, LoanAsked, Source
    from src.preview.frame import FrameRef
    from src.preview.shadow import MismatchView, ShadowEngine
    from src.preview.sink import FEED, PreviewSink

    painted: list[tuple] = []
    sink = PreviewSink(active_source=lambda: FEED,
                       current_serial=lambda: 0,
                       commit=lambda moment, image, generation: painted.append((moment, generation)))
    ProcessTab = _process_tab()
    tab = ProcessTab.__new__(ProcessTab)
    pane = types.SimpleNamespace(set_frame=lambda image: painted.append((None, image)))
    tab.pane = lambda: pane
    tab._sync_preview_transport = lambda: None
    tab.__dict__["_preview_paused"] = True
    tab.__dict__["_sink"] = sink
    tab.__dict__["_shadow"] = ShadowEngine()
    tab._active_picture_source = lambda: "feed"     # the owner table's answer on this hand-built tab

    # A held feed pane with one picture on it: the state the plate replaces. The frame names the ask it answers
    # (a FEED picture with no seek answer is a streaming frame and is refused by rule 3).
    tab._shadow.observe(JobStarted(display_attached=True, rendering=True), page=MismatchView())
    tab._shadow.observe(FrameArrived(source=Source.FEED, serial=0, moment=1.0, seek_answer=1),
                        page=MismatchView())
    assert tab._shadow.state.has_picture is True, "the fixture needs a picture on the pane"
    assert sink.present(FEED, frame=FrameRef(source=FEED, serial=0, pts=1.0)) is True
    assert sink.current_source() == FEED, "the fixture needs a named painter"

    tab._show_unprocessed(12.5)

    assert sink.current_source() is None, "the sink still names a painter the plate took off the pane"
    assert tab._shadow.state.has_picture is False, "the engine still holds a picture the plate took off the pane"
    assert tab._shadow.state.moment is None
    assert tab._shadow.state.serial == 0, "a clear moves no epoch"

    # The plate is not a dead end - the recovery `_reask_parked_moment` depends on: one owner read (the tick) names
    # the painter again, and the parked ask's answer is admitted.
    tab._shadow_owner_named()
    assert tab._shadow.state.source is Source.FEED, "the tick's owner read must name the painter the plate dropped"
    tab._shadow.observe(LoanAsked(source=Source.FEED, serial=0, target_s=12.5, seek=2, half_frame=0.0),
                        page=MismatchView())
    tab._shadow.observe(FrameArrived(source=Source.FEED, serial=0, moment=12.5, seek_answer=2),
                        page=MismatchView())
    assert tab._shadow.state.has_picture is True, "the parked moment's answer must be admitted"
    assert tab._shadow.state.moment == pytest.approx(12.5)


def test_the_plate_is_not_replaced_by_the_poster_fallback():
    """A live render's fallback decodes frame 0 when nothing painted - and a parked moment is not "nothing".

    The plate is a deliberate picture (the dark screen for a time the render has not produced), and its recovery is
    the bounded re-ask from the tick, not a local decode at 0 s: the poster would paint the clip's first frame over the
    band the strip says is unproduced, which is the decode the 2026-12-08 decision removed.
    """
    sink = _RecordingSink()
    ProcessTab = _process_tab()
    tab = ProcessTab.__new__(ProcessTab)
    tab.page_handles = types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=None))
    tab.parent = types.SimpleNamespace(
        shell=types.SimpleNamespace(procPage_page=types.SimpleNamespace(generalSettings_page=types.SimpleNamespace())))
    tab.renderProcess = types.SimpleNamespace(poll=lambda: None)      # a live render: the fallback is eligible
    tab.currentRenderOptions = types.SimpleNamespace(inputFile="/in/clip.mov", outputPath="/out/clip.mkv")
    tab.__dict__["_sink"] = sink
    tab.__dict__["_preview_paused"] = True
    tab._sync_preview_transport = lambda: None
    tab.fps = 25.0
    tab.max_value = 1000.0
    tab.currentFrame = 200.0
    tab._render_started_mono = None
    tab._run_card_final = None
    tab._run_card_state = ("idle",)          # the card has nothing new to paint: the fallback is this tick's only work

    tab._show_unprocessed(42.0)
    tab._update_run_card()

    assert sink.cleared == 1, "the plate must clear the presenter"
    assert sink.poster_asks == [], (
        f"the fallback painted over the plate: {sink.poster_asks} - a parked moment is the picture the page chose")
