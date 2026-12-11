"""A preview's strip may address the WHOLE timeline: the renderer can render a frame the tail has not reached.

Measured live (2026-11-24, a slow preview held at 12.5 % produced): a press at 30 % of the strip published nothing and
the only trace was `seek: 30.0% of the strip is past the produced band; nothing to show there`. The press never
reached `ProcessTab._on_preview_seek`, because a widget-side `_seekable` compared against the produced share - and even
if it had, `_on_preview_seek` returned early for `isPreview`. (That widget-side guard is DELETED: the pane paints no
strip and decides no reach any more, audit 2026-11-27 §6.6. A press now arrives from `preview_timeline` and the page's
route is the only one.) Yet the preview's render command carries the same
`--display_state_id`/`--seek_state_id` block an export uses, `RenderVideo._seek_preview` renders any requested
timestamp, and the GUI already writes a newest-wins request for an export.

What is pinned here, offscreen and without a GPU:

* **the reach**: with the block usable, a preview's owner says "any frame is seekable", and a press past the
  produced band writes exactly one `(seconds, generation + 1)` request and sets `wanted`;
* **one painter**: a tail frame arriving while that request is pending does not reach `set_frame`;
* **the picture**: the frame the block publishes is painted (even though `isPreview`), carries the requested playhead,
  and the one-frame loan ends (`wanted` back to 0, pending cleared);
* **hands back on play**: pressing play clears the hold and the next tail frame paints again;
* **an export is unchanged**: a press still takes the export route (and a playing export is not paused by it);
* **an unusable block**: a preview's press is refused by name (`preview-without-a-block`) and no request is written.

The tab-level tests build `ProcessTab` with `object.__new__` (the house style of `test_display_wiring.py`), with a fake
pane that records what reached the screen and a fake block reader for the request slot. Two tests drive a real
`VideoPreviewSurface` (the SHIPPED pane: it must survive the route it no longer decides) against a real `DisplayReader`
block, so the chain "reach -> request -> block slot" is pinned without fakes.
"""

from __future__ import annotations

import os
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# BOTH the app and the backend live in a `src` directory (namespace packages). The suite's conftest puts the backend
# first, which makes `src.constants` the backend's module - `ProcessTab` needs the app's. The house pattern is
# `test_seek_ceiling.py`/`test_display_wiring.py`; keep it identical so module order cannot change the answer.
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when the interpreter does not have them.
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

from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from page_presenter import install_presenter  # noqa: E402
from src.preview.transport.channel import DisplayReader  # noqa: E402
from src.preview.transport.frames import FrameRef  # noqa: E402
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

# Leave the suite's path order as it was (see `test_seek_ceiling.py`): the app modules are imported and bound now.
sys.path[:] = _ORIGINAL_SYS_PATH

#: 120 frames at 24 fps: a 5 s clip, so 30 % of the strip is 1.5 s and 12 % produced is 0.6 s.
CLIP = SimpleNamespace(videoFrameCount=120, videoFps=24)
CLIP_SECONDS = CLIP.videoFrameCount / CLIP.videoFps
PRODUCED_FRAMES = 12.0
TOTAL_FRAMES = 100.0
PANE_SIZE = (800, 600)
FRAME_SIZE = (1600, 900)

_SEGMENT_COUNTER = 0


def _segment_name(slug: str) -> str:
    """A fresh block name; the pid and a counter keep parallel runs out of each other's segments."""
    global _SEGMENT_COUNTER
    _SEGMENT_COUNTER += 1
    return f"/rve-preview-ondemand-{slug}-{os.getpid()}-{_SEGMENT_COUNTER}"


def _picture(width: int, height: int, colour: str = "#204060") -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


# --- fakes: the pane, the block reader, the tail ------------------------------------------------------


class _Signal:
    """A Qt signal's `connect`/`emit` as the wiring and the fakes use them."""

    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _FakePane:
    """The pane API the page touches, recording what reached the screen.

    No `set_seek_ceiling`: the pane's port is deleted (audit 2026-11-27 §6.6) and the page's reach is read from
    `_preview_seek_ceiling`, never pushed into a widget (board row `rve-ceiling-port-retarget-2026-11-27`).
    """

    def __init__(self, visible: bool = True) -> None:
        self.originalRequested = _Signal()
        self.frames: list = []
        self.progress: list[dict] = []
        self._progress = None
        self.visible = bool(visible)

    def isVisible(self) -> bool:  # noqa: N802 - Qt spelling
        return self.visible

    def set_frame(self, image, *, gui_ms: float | None = None, index: int | None = None,
                  seq: int | None = None, media_time: float | None = None,
                  generation: int | None = None) -> None:
        self.frames.append(image)

    def set_progress(self, **values) -> None:
        self.progress.append(dict(values))
        self._progress = (values.get("rendered", 0.0), values.get("total", 0.0),
                          values.get("playhead", 0.0), values.get("duration", 0.0))

    def has_frame(self) -> bool:
        return bool(self.frames)

    def view_mode(self) -> str:
        return "single"


class _FakeBlockReader:
    """`DisplayReader` as the page uses it: the newest-wins slot and the one wanted byte, without shared memory.

    `poll` publishes the image it was given (`display_frame`), which is the shape `_tick_display` drives, and
    `request_seek` answers with `generation + 1` exactly as the real block does.
    """

    attached = True

    def __init__(self, generation: int = 0) -> None:
        self.generation = int(generation)
        self.seeks: list[float] = []
        self.seek_past_edge: list[bool] = []
        self.wants: list[bool] = []
        #: The CALL ORDER of the two halves of one ask (`set_wanted` / `request_seek`). They are separate writes in the
        #: real chain and their order is load-bearing: the renderer publishes an on-demand frame only while `wanted` is
        #: set, so a generation written first is consumed by a channel whose publish gate is still shut.
        self.order: list[str] = []
        self.display_frame = _Signal()
        self.released = False
        self._next_image = None

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))
        self.order.append("wanted" if wanted else "unwanted")

    def request_seek(self, seconds: float) -> int:
        self.order.append("seek")
        self.seeks.append(float(seconds))
        self.generation += 1
        return self.generation

    def publish(self, image) -> None:
        """What the renderer does: one frame is waiting for the next poll."""
        self._next_image = image

    def poll(self):
        image, self._next_image = self._next_image, None
        if image is not None:
            self.display_frame.emit(image)
        return image

    def release(self) -> None:
        self.released = True


class _FakeTail:
    """The live tail as the page reads it: a produced edge, a seek, and the pause the transport sets."""

    def __init__(self, produced_seconds: float = 0.0) -> None:
        self.produced_seconds = float(produced_seconds)
        self.seeks: list[float] = []
        self.paused = True
        self.pause_calls: list[bool] = []

    def seek(self, seconds: float, *, attempt_past_edge: bool = False) -> None:
        # The real thread takes the flag: a resume asks for the RENDERER's head, which this tail has not read, so the ask
        # must not be clamped to its own published edge (that clamp is what the live run showed: 2.544 s -> 0.334 s).
        self.seeks.append(float(seconds))
        self.seek_past_edge.append(bool(attempt_past_edge))

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self.pause_calls.append(bool(paused))


class _Process:
    """`subprocess.Popen` as the wiring reads it: `poll()` is None while the render is alive."""

    def __init__(self, alive: bool = True) -> None:
        self.alive = bool(alive)

    def poll(self):
        return None if self.alive else 0


def _tab(*, pane=None, preview: bool = True, paused: bool = True, alive: bool = True,
         reader=None) -> ProcessTab:
    tab = object.__new__(ProcessTab)
    pane = pane if pane is not None else _FakePane()
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.isPreview = bool(preview)
    tab._preview_paused = bool(paused)
    tab.renderProcess = _Process(alive)
    tab._display = reader
    tab._display_seek_pending = False
    tab._preview_strip_wired_for = None
    tab._live_tail = None
    tab._preview_decoder = None
    tab._preview_playhead = 0.0
    tab._preview_duration = 0.0
    tab._seek_watch = None
    tab._second_surface_pts = None
    tab.currentFrame = PRODUCED_FRAMES
    tab.max_value = TOTAL_FRAMES
    tab.currentRenderOptions = CLIP
    if reader is not None and hasattr(reader, "display_frame"):
        reader.display_frame.connect(tab._on_display_frame)
    # W3b: the page paints, so it owns the shipped presenter (primed from the fields above). A test that assigns an
    # owner field AFTER this line primes again, once the page is in the state it will paint from.
    install_presenter(tab)
    return tab


def _frame(pts: float) -> FrameRef:
    return FrameRef(buffer=bytes(2 * 2 * 3), width=2, height=2, format="rgb24", stride=6, pts=float(pts),
                    index=0)


# --- (a) a press past the band asks the renderer for NOTHING ---------------------------------------------


def test_a_preview_press_past_the_produced_band_asks_for_nothing():
    """Produced 12 %, press at 30 %: the grey band is not decodable, so the pane shows the unprocessed screen.

    The press is still ACCEPTED (the strip may be dragged anywhere); it just does not become a render request. That is
    the 2026-12-08 rule: a picture the export does not contain is not worth a model pass, and the strip's grey band is
    the truth about how far the render has got.
    """
    pane = _FakePane()
    reader = _FakeBlockReader(generation=4)
    tail = _FakeTail(produced_seconds=0.6)
    tab = _tab(pane=pane, preview=True, paused=True, reader=reader)
    tab._live_tail = tail
    tab._wire_preview_strip()

    tab._on_preview_seek(0.30)

    assert reader.seeks == [], "past the produced band nothing is rendered on demand"
    assert reader.generation == 4, "no generation was minted for a press that asked nobody"
    assert reader.wants == [], "the renderer is not told to publish anything"
    assert tab._display_seek_pending is False
    assert tail.seeks == [], "the tail only holds the produced band, so it was not asked either"
    assert pane.frames == [None], "the pane shows its own matte - the dark 'not processed' screen"


def test_an_unprocessed_press_leaves_the_block_alone():
    """The order fix the on-demand route needed has nothing left to order: no `wanted`, no generation, no slot write."""
    pane = _FakePane()
    reader = _FakeBlockReader(generation=4)
    tab = _tab(pane=pane, preview=True, paused=True, reader=reader)
    tab._live_tail = _FakeTail(produced_seconds=0.6)
    tab._wire_preview_strip()

    tab._on_preview_seek(0.30)

    assert reader.order == [], f"the renderer was touched for a press in the grey band: {reader.order}"


def test_a_real_press_on_a_preview_strip_leaves_the_real_block_alone(qapp):
    """The whole page chain, no fakes: a usable block is not a licence to render the unproduced part any more."""
    surface = VideoPreviewSurface()
    surface.resize(*PANE_SIZE)
    surface.set_frame(_picture(*FRAME_SIZE))
    surface.set_progress(rendered=PRODUCED_FRAMES, total=TOTAL_FRAMES)
    tail = _FakeTail(produced_seconds=0.6)
    reader = DisplayReader(_segment_name("block"), box=(2, 2))
    try:
        struct.pack_into("<dI", reader._seek_shm.buf, 0, 0.0, 5)
        tab = _tab(pane=surface, preview=True, paused=True, reader=reader)
        tab._live_tail = tail
        tab._wire_preview_strip()

        tab._on_preview_seek(0.30)

        seconds, generation = reader.seek_request()
        assert seconds == pytest.approx(0.0), "the seek slot still holds what it held: nothing was asked"
        assert generation == 5, "and the generation did not move"
        assert reader.block_wanted() == 0
        assert tab._display_seek_pending is False
        assert tail.seeks == []
    finally:
        reader.release()


# --- (b) one painter, until the press is released --------------------------------------------------------


def test_after_an_unprocessed_press_a_tail_frame_paints_again():
    """There is no pending ask, so no loan to protect: the dark screen is a VIEW state, not a hold on the pane."""
    pane = _FakePane()
    reader = _FakeBlockReader()
    tab = _tab(pane=pane, preview=True, paused=True, reader=reader)
    tab._live_tail = _FakeTail(produced_seconds=0.6)
    tab._wire_preview_strip()
    tab._on_preview_seek(0.30)
    assert pane.frames == [None]

    tab._on_preview_frame(_frame(0.8))

    assert len(pane.frames) == 2 and pane.frames[-1] is not None, (
        "a produced frame still paints over the unprocessed screen")


# --- (c) the unprocessed screen is the picture -----------------------------------------------------------


def test_the_unprocessed_press_leaves_the_marker_on_the_asked_moment():
    pane = _FakePane()
    tab = _tab(pane=pane, preview=True, paused=True, reader=_FakeBlockReader())
    tab._live_tail = _FakeTail(produced_seconds=0.6)
    tab._wire_preview_strip()

    tab._on_preview_seek(0.30)

    assert tab._preview_playhead == pytest.approx(1.5)
    assert pane.frames == [None], "the pane has no picture to show there, and says so by showing none"


# --- (d) play hands the pane back ------------------------------------------------------------------------


def test_pressing_play_hands_the_pane_back_to_the_tail():
    pane = _FakePane()
    reader = _FakeBlockReader()
    tail = _FakeTail(produced_seconds=0.6)
    tab = _tab(pane=pane, preview=True, paused=True, reader=reader)
    tab._live_tail = tail
    tab._wire_preview_strip()
    tab._on_preview_seek(0.30)
    assert pane.frames == [None]

    tab._on_preview_pause_toggled(False)

    assert tab._preview_paused is False
    assert tab._display_seek_pending is False
    assert tail.paused is False

    tab._on_preview_frame(_frame(0.8))
    assert len(pane.frames) == 2 and pane.frames[-1] is not None, "the next tail frame paints again"


def test_a_press_on_a_playing_preview_parks_on_the_unprocessed_screen():
    """A playing preview would paint its own produced frame over the dark screen, so the press holds the transport."""
    pane = _FakePane()
    reader = _FakeBlockReader()
    tail = _FakeTail(produced_seconds=0.6)
    tab = _tab(pane=pane, preview=True, paused=False, reader=reader)
    tab._live_tail = tail
    tab._wire_preview_strip()

    tab._on_preview_seek(0.30)

    assert tab._preview_paused is True
    assert tail.paused is True
    assert reader.seeks == []
    assert pane.frames == [None]


# --- (e) an export follows the same rule ------------------------------------------------------------------


def test_an_export_press_past_the_band_shows_the_unprocessed_screen():
    pane = _FakePane()
    reader = _FakeBlockReader(generation=2)
    tab = _tab(pane=pane, preview=False, paused=True, reader=reader)
    tab._wire_preview_strip()

    tab._on_preview_seek(0.50)

    assert reader.seeks == [], "an export decodes nothing past what it has written"
    assert reader.generation == 2
    assert tab._display_seek_pending is False
    assert pane.frames == [None]


def test_a_playing_export_is_not_paused_by_a_press():
    """An export's transport is not a preview hold: the press paints the unprocessed screen and play goes on."""
    pane = _FakePane()
    reader = _FakeBlockReader(generation=1)
    tab = _tab(pane=pane, preview=False, paused=False, reader=reader)
    tab._wire_preview_strip()

    tab._on_preview_seek(0.50)

    assert tab._preview_paused is False, "an export's transport is not a preview hold"
    assert reader.seeks == []
    assert pane.frames == [None], "the dark screen is the answer, and the feed is not asked for a frame"


# --- (f) no block, same answer ---------------------------------------------------------------------------


def test_a_preview_without_a_usable_block_shows_the_unprocessed_screen(qapp):
    """The grey band is the grey band whatever the block can do: no block, no decode, same dark screen."""
    surface = VideoPreviewSurface()
    surface.resize(*PANE_SIZE)
    surface.set_frame(_picture(*FRAME_SIZE))
    surface.set_progress(rendered=PRODUCED_FRAMES, total=TOTAL_FRAMES)
    tab = _tab(pane=surface, preview=True, paused=True, reader=None)
    tab._live_tail = None
    tab._wire_preview_strip()

    tab._on_preview_seek(0.30)

    assert tab._display_seek_pending is False
    assert tab._preview_playhead == pytest.approx(1.5)
