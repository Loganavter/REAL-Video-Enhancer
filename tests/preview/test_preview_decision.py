"""W3: ONE comparison reads the picture's triple against the pane's current state.

The wave deletes four re-askings of the same question - the sink's name re-AND, `_active_picture_source`'s
`may_paint` re-AND, `display_bridge.picture_answers_seek`'s `>=`, and the pane's `_result_refusal` - and leaves one
pure function (`preview.decision.may_paint`) that answers them all. Each test below fails on the merge point
(`884c1a73`) for the reason its docstring names.

The table tests drive the pure function directly (a plain snapshot, no window). The integration tests drive the
shipped page and sink, because the defect they pin is that two sites answer one question differently.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - the branch depends on the interpreter
    __import__("cpuinfo")
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *a, **k: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    __import__("pypresence")
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

pytest.importorskip("PySide6")

from src.preview import decision  # noqa: E402
from src.preview.engine import JobStarted  # noqa: E402
from src.preview.frame import FrameRef  # noqa: E402
from src.preview.shadow import ShadowEngine  # noqa: E402
from src.preview.sink import FEED, PreviewSink  # noqa: E402
from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402


def _state(**fields):
    """A pane snapshot with the neutral answer named once; a test overrides only the fact it is about."""
    base = dict(painter=FEED, permitted=True, queue_empty=False, panning=False, epoch=4, moment=None,
                half_frame=0.0, paused=False, seek_pending=False, seek_generation=None, names_seek=False,
                pair_required=False)
    base.update(fields)
    return decision.PaneState(**base)


def _picture(**fields):
    base = dict(source=FEED, epoch=4, moment=1.0, seek_answer=None)
    base.update(fields)
    return decision.Picture(**base)


def _page(*, panning: bool = False, attached: bool = True, preview: bool = False) -> ProcessTab:
    """A page as `inputs_of` and the sink read it, with an engine that has already named FEED."""
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=SimpleNamespace()))
    tab.isPreview = preview
    tab._preview_paused = False
    tab.renderProcess = SimpleNamespace(poll=lambda: None)
    tab._display = SimpleNamespace(attached=attached)
    tab._feed = None
    tab._live_tail = None
    tab._preview_decoder = None
    tab._queue = None
    tab._queue_pane_owns = False
    tab._queue_pane_path = None
    tab._queue_pane_input = None
    tab._queue_pane_output = None
    tab._queue_pane_decoder = None
    tab._display_seek_pending = False
    tab._pane_panning = bool(panning)
    tab._result_generation = 4
    tab._sink = None
    tab._shadow = ShadowEngine()
    tab._shadow.decide(JobStarted(preview=preview, display_attached=attached, rendering=True))
    return tab


# --- the pure table: one function, one answer per fact ------------------------------------------------


def test_the_one_reader_admits_only_the_panes_own_triple():
    """Identity is the triple: this source, this epoch, this moment - and a picture behind the pane is refused.

    Red before: `preview.decision` did not exist; the four rules lived in four modules with `==`, `>=`, epoch-only
    and moment-monotone spellings.
    """
    assert decision.may_paint(_picture(), _state()).paint is True

    stranger = decision.may_paint(_picture(source="tail"), _state())
    assert stranger.paint is False and stranger.code == "source"

    behind = decision.may_paint(_picture(epoch=3), _state())
    assert behind.paint is False and behind.code == "epoch"
    assert behind.why == "older generation", "the pane's own word for it is kept"

    passed = decision.may_paint(_picture(moment=0.5), _state(moment=1.0, half_frame=0.02))
    assert passed.paint is False and passed.code == "moment"


def test_a_pan_and_an_empty_field_are_the_readers_answer_not_a_second_and():
    """CLOSES B.1 and B.7: the gesture and the empty queue field are inputs of the ONE comparison.

    Red before: `_active_picture_source` ANDed `may_paint` into the NAME (`None` instead of `feed`), and
    `_queue_field_is_empty` was spelled in four places - so the sink answered `why=source` for a pan and the engine
    was asked about a picture the field could not hold.
    """
    panned = decision.may_paint(_picture(), _state(permitted=False, panning=True))
    assert panned.paint is False and panned.code == "panning"

    empty = decision.may_paint(_picture(source="queue"), _state(painter="queue", queue_empty=True))
    assert empty.paint is False and empty.code == "queue-empty"


def test_the_held_feed_closes_only_on_the_exact_generation_it_asked_for():
    """A9: the answer to an open ask is `==`, never `>=` - an answer to a NEWER ask is a different ask.

    Red before: `display_bridge.picture_answers_seek` answered `answer >= wanted`.
    """
    held = _state(paused=True, seek_pending=True, seek_generation=7, names_seek=True)

    assert decision.may_paint(_picture(seek_answer=7), held).paint is True
    newer = decision.may_paint(_picture(seek_answer=8), held)
    assert newer.paint is False and newer.code == "seek"
    older = decision.may_paint(_picture(seek_answer=6), held)
    assert older.paint is False and older.code == "seek"
    streaming = decision.may_paint(_picture(seek_answer=None), held)
    assert streaming.paint is False and streaming.code == "seek"


# --- the sink asks the reader at commit ---------------------------------------------------------------


def test_the_sink_asks_the_one_reader_and_names_its_reason():
    """`PreviewSink.present` hands the picture's triple to the reader; the refusal carries the reader's code.

    Red before: the sink asked `active_source` for a NAME and re-ANDed it, and the epoch in a second branch.
    """
    seen: list[decision.Picture] = []

    def decide(picture, *, name_only=False):
        seen.append(picture)
        return decision.may_paint(picture, _state(permitted=False, panning=True))

    sink = PreviewSink(active_source=lambda: FEED, commit=lambda *a, **k: None, decide=decide)
    assert sink.present(FEED, frame=FrameRef(FEED, 4, pts=1.0)) is False
    assert seen and seen[0] == decision.Picture(source=FEED, epoch=4, moment=1.0, seek_answer=None)


# --- the page no longer refuses twice ----------------------------------------------------------------


def test_a_pan_makes_the_page_still_name_feed_and_the_sink_refuse_as_panning():
    """A23/B.7: the page names the painter; the ONE reader refuses it for the gesture.

    Red before: `_active_picture_source` returned `None` for FEED when `owner_of(...).may_paint` was false - a SECOND
    refusal in front of the sink - so the pane reported `why=source` and the painter's real name was erased.
    """
    tab = _page(panning=True)

    assert tab._active_picture_source() == FEED, (
        "the page must still name the painter; standing it down is the comparison's job, not the name's")

    sink = PreviewSink(active_source=tab._active_picture_source, commit=lambda *a, **k: None,
                       decide=tab._admit_picture)
    tab._sink = sink
    assert sink.present(FEED, frame=FrameRef(FEED, tab._result_generation, pts=1.0)) is False
    assert sink.dropped(FEED) == 1


# --- the pane asks the same reader ----------------------------------------------------------------


def test_the_pane_compares_a_result_with_the_one_reader(monkeypatch, qapp):
    """`VideoPreviewSurface.set_result` asks `preview.decision.may_paint`, not a local `_result_refusal`.

    Red before: the pane owned its own generation/pair/moment predicate, so the same picture could be admitted by the
    sink and refused by the pane for a rule spelled differently. The monkeypatched reader records the triple and
    refuses; the pane must keep its last picture and report the reader's reason.
    """
    from PySide6.QtGui import QImage

    from src.preview.source_register import ResultPicture
    from src.preview.widgets import video_preview

    calls = []

    def reader(picture, pane):
        calls.append((picture, pane))
        return decision.Verdict(False, "epoch", "older generation")

    monkeypatch.setattr(video_preview.decision, "may_paint", reader)

    pane = video_preview.VideoPreviewSurface()
    image = QImage(2, 2, QImage.Format.Format_RGBA8888)
    image.fill("#101010")
    pane.set_result(ResultPicture(moment=1.0, picture=image, generation=4))

    assert calls, "the pane did not ask the one comparison"
    assert calls[0][0] == decision.Picture(source="result", epoch=4, moment=1.0)
    assert pane.has_frame() is False, "the reader refused and the pane painted anyway"
    assert pane._result_gap is True, "a refusal marks the half as a gap"
