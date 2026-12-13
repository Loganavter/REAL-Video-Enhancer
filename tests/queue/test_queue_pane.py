"""The process page's preview pane follows the QUEUE SELECTION, not the open settings tab.

(2026-11-24, tab-capture removed 2026-12-13)

The pane used to be captured by whichever inner tab was open: entering the Render Queue tab took it (and paused
every switch); leaving handed it back. Ownership now follows the item's own lifecycle - selecting a row shows
that file on any settings page, and losing the selection hands the pane back to the render owner. What is pinned
here, offscreen and with fakes (no GPU, no `av`, no window):

(a) with no selection the queue does not own the pane, and selecting a row captures it;
(b) a selected item is shown at its remembered playhead, held;
(c) a row click loads that row's file, the playhead is remembered per PATH, and the decoder survives (there is
    no leave anymore) - re-selecting the same file reuses it at the remembered position;
(d) losing the selection pauses and hands the pane back to the render owner at ITS position (the produced edge);
(f) one painter: a render frame arriving while the queue owns the pane never reaches `set_frame`, and a queue
    frame arriving after the pane was released does not either;
(g) the queue decoder opens at the PANE's box, not the file's full resolution (the playback-cost cap).

The tests build `ProcessTab` with `object.__new__` (the house style of `test_display_wiring.py`), so the
methods under test are the shipped ones and nothing else is constructed.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The app and the backend both live in a `src` namespace package; the suite's conftest puts the backend first. The
# app's `ProcessTab` needs the app's `src.constants`, so the app root goes first for this module (same pattern as
# `test_display_wiring.py` / `test_preview_frame_on_demand.py`).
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

from src.preview import transport as video_package  # noqa: E402
from src.ui.tabs.ProcessTab import ProcessTab, _pane_result  # noqa: E402
from page_presenter import install_presenter  # noqa: E402
from src.preview.transport.decode import VideoDecoder  # noqa: E402
from src.preview.transport.frames import FrameRef  # noqa: E402
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

# Leave the suite's path order as it was (the app modules are imported and bound now).
sys.path[:] = _ORIGINAL_SYS_PATH

_QUEUE_TAB = 2  # General, Encoder Options, Render Queue, Advanced, Logs


# --- fakes ------------------------------------------------------------------------------------------


class _Signal:
    """A Qt signal's `connect`/`emit` as the wiring and the fakes use them."""

    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _Pane:
    """The pane API the page touches, recording what reached the screen.

    No strip, no seek signal, no ceiling: the shipped `VideoPreviewSurface` answers none of those any more (audit
    2026-11-27 §6.6), so a double that offers them would model a pane that does not exist. The seek in these tests is
    the page's own route (`_on_preview_seek`), which is what the transport bar's backend calls.
    """

    def __init__(self) -> None:
        self.originalRequested = _Signal()
        self.frames: list = []
        self.progress: list[dict] = []

    def set_frame(self, image, *, gui_ms: float | None = None, index: int | None = None,
                  seq: int | None = None, media_time: float | None = None,
                  generation: int | None = None) -> None:
        self.frames.append(image)

    def set_progress(self, **values) -> None:
        self.progress.append(dict(values))

    def has_frame(self) -> bool:
        return bool(self.frames) and self.frames[-1] is not None

    def view_mode(self) -> str:
        return "single"

    def isVisible(self) -> bool:  # noqa: N802 - Qt spelling
        return True


class _Reader:
    """`DisplayReader` as the page reads it: one wanted byte and the newest-wins seek slot."""

    attached = True

    def __init__(self) -> None:
        self.wants: list[bool] = []
        self.seeks: list[float] = []
        self.generation = 0

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        self.generation += 1
        return self.generation


class _Process:
    """`subprocess.Popen` as the wiring reads it: `poll()` is None while the render is alive."""

    def __init__(self, alive: bool = False) -> None:
        self.alive = bool(alive)

    def poll(self):
        return None if self.alive else 0


class _Tail:
    """The live tail as the page reads it: a produced edge, a seek, and the pause the transport sets."""

    def __init__(self, produced_seconds: float = 0.0) -> None:
        self.produced_seconds = float(produced_seconds)
        self.seeks: list[float] = []
        self.sought_past_edge: list[bool] = []
        self.paused = True
        self.pause_calls: list[bool] = []

    def seek(self, seconds: float, *, attempt_past_edge: bool = False) -> None:
        self.seeks.append(float(seconds))
        self.sought_past_edge.append(bool(attempt_past_edge))

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self.pause_calls.append(bool(paused))


class _FakeDecoder:
    """`VideoDecoder` as the queue pane uses it: open/close, one held frame per seek, play/pause.

    The class records every instance it built (the tests read the LAST one), and `seek` emits a frame at the target -
    which is what the real decoder does while paused: one published frame at the requested PTS.
    """

    instances: list["_FakeDecoder"] = []

    def __init__(self, *args, **kwargs) -> None:
        self.kwargs = dict(kwargs)
        self.frame_ready = _Signal()
        self.opened = _Signal()
        self.seeked = _Signal()
        self.error = _Signal()
        self.path: str | None = None
        self.playing = False
        self.closed = False
        self.seeks: list[float] = []
        self.pause_calls: list[bool] = []
        self._duration = 0.0
        self._pts = 0.0
        _FakeDecoder.instances.append(self)

    def open(self, path: str) -> bool:
        self.path = str(path)
        self._duration = 10.0
        self.opened.emit(self._duration, 24.0, 240.0)
        return True

    def close(self) -> None:
        self.closed = True
        self.playing = False

    def seek(self, seconds: float) -> None:
        self.seeks.append(float(seconds))
        self._pts = float(seconds)
        self.frame_ready.emit(_frame(float(seconds)))

    def play(self) -> None:
        self.playing = True

    def pause(self) -> None:
        self.playing = False
        self.pause_calls.append(True)

    def is_playing(self) -> bool:
        return self.playing

    @property
    def duration(self) -> float:
        return self._duration


def _frame(pts: float) -> FrameRef:
    return FrameRef(buffer=bytes(2 * 2 * 3), width=2, height=2, format="rgb24", stride=6, pts=float(pts),
                    index=0)


def _job(path: str):
    return SimpleNamespace(inputFile=path)


def _tab(*, pane=None, queue=None, paused=False, alive=False, reader=None, tail=None,
         decoder=None) -> ProcessTab:
    tab = object.__new__(ProcessTab)
    pane = pane if pane is not None else _Pane()
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.parent = SimpleNamespace(renderQueue=queue)
    tab.isPreview = False
    tab._preview_paused = bool(paused)
    tab.renderProcess = _Process(alive)
    tab._display = reader
    tab._display_box = (960, 540)
    tab.currentRenderOptions = None
    tab.currentFrame = 0
    tab.max_value = 0
    tab._preview_playhead = 0.0
    tab._preview_duration = 10.0
    tab._preview_decoder = decoder
    tab._live_tail = tail
    tab._display_seek_pending = False
    tab._second_surface_pts = None
    tab._preview_strip_wired_for = None
    tab._queue_tab_index = _QUEUE_TAB
    tab._queue_pane_path = None
    tab._queue_pane_positions = {}
    tab._queue_pane_decoder = None
    tab._queue_pane_decoder_path = None
    tab._queue_pane_owns = False
    tab._queue_pane_position = 0.0
    tab._queue_pane_duration = 0.0
    # W3b: the page paints, so it owns the shipped presenter (primed from the fields above).
    install_presenter(tab)
    return tab


@pytest.fixture()
def fake_decoder(monkeypatch):
    """Patch the decoder the pane builds: the module object is what the lazy `from .video.decode import` resolves."""
    _FakeDecoder.instances = []
    monkeypatch.setattr(video_package.decode, "VideoDecoder", _FakeDecoder)
    return _FakeDecoder


# --- (a) ownership follows the selection, never a tab -------------------------------------------------


def test_no_selection_means_the_queue_does_not_own_the_pane(fake_decoder):
    """The capture is the row click now, not a tab: nothing selected, nothing captured.

    The tab-driven version paused the transport and cleared the pane on entry; both effects belonged to the tab
    capture that no longer exists. What remains is the state read itself: with no row ever chosen the queue
    owns nothing, no decoder opens, and the standing picture is the render's.
    """
    pane = _Pane()
    pane.set_frame(QImage(2, 2, QImage.Format.Format_RGB888))       # the render's standing picture
    tab = _tab(pane=pane, paused=False)

    assert tab._queue_owns_pane() is False
    assert fake_decoder.instances == [], "no selection, no queue decoder"
    assert pane.frames[-1] is not None, "the render's picture was never cleared by an absent selection"


def test_selecting_a_row_captures_the_pane_from_any_settings_page(fake_decoder):
    """The click IS the capture: ownership follows the item wherever the settings tabs stand."""
    pane = _Pane()
    queue = SimpleNamespace(getQueue=lambda: [_job("/in/a.mkv")])
    tab = _tab(pane=pane, queue=queue, paused=False)

    tab._on_queue_row_changed(0)

    assert tab._queue_owns_pane() is True
    assert fake_decoder.instances[-1].path == "/in/a.mkv"


# --- (b) a remembered selection comes back at its own playhead ---------------------------------------


def test_a_remembered_queue_selection_is_shown_at_its_position_paused(fake_decoder):
    pane = _Pane()
    queue = SimpleNamespace(getQueue=lambda: [_job("/in/a.mkv")])
    tab = _tab(pane=pane, queue=queue, paused=False)
    tab._queue_pane_positions["/in/a.mkv"] = 3.5

    tab._on_queue_row_changed(0)

    decoder = fake_decoder.instances[-1]
    assert decoder.path == "/in/a.mkv"
    assert decoder.seeks == [pytest.approx(3.5)], "the remembered playhead is the frame shown"
    assert decoder.playing is False, "a queue item is shown held, never auto-playing"
    assert len(pane.frames) == 1 and pane.frames[-1] is not None
    assert pane.progress[-1]["playhead"] == pytest.approx(3.5)
    assert pane.progress[-1]["duration"] == pytest.approx(10.0)


# --- (c) a click loads a row; the position is remembered per path ------------------------------------


def test_clicking_a_row_loads_it_and_remembers_the_position(fake_decoder):
    pane = _Pane()
    queue = SimpleNamespace(getQueue=lambda: [_job("/in/a.mkv"), _job("/in/b.mkv")])
    tab = _tab(pane=pane, queue=queue, paused=True)

    tab._on_queue_row_changed(1)
    first = fake_decoder.instances[-1]
    assert first.path == "/in/b.mkv"
    assert tab._queue_pane_path == "/in/b.mkv"
    assert tab._queue_owns_pane() is True, "the click itself is the capture; no tab is involved"

    # playback reaches 4.2 s; re-selecting the same row reuses the one decoder at the remembered position
    tab._on_queue_pane_frame(_frame(4.2))
    assert tab._queue_pane_positions["/in/b.mkv"] == pytest.approx(4.2)

    tab._on_queue_row_changed(1)
    assert fake_decoder.instances[-1] is first, "there is no leave/return any more: one decoder per file"
    assert first.closed is False
    assert first.seeks[-1] == pytest.approx(4.2)
    assert first.playing is False


# --- (d) leaving: pause, and the render owner repaints at ITS position -------------------------------


def test_losing_the_selection_pauses_and_the_tail_repaints_at_the_render_head(fake_decoder):
    """The hand-back trigger is the item leaving the queue, not a tab switch.

    The row is removed (the list empties, `currentRowChanged` says -1): the release pauses, stops the item's
    decoder and points the tail at the render's own head - never at the queue item's position.
    """
    pane = _Pane()
    tail = _Tail(produced_seconds=1.0)
    items = [_job("/in/a.mkv")]
    queue = SimpleNamespace(getQueue=lambda: list(items))
    tab = _tab(pane=pane, queue=queue, paused=False, tail=tail)
    tab.max_value = 100
    tab.currentFrame = 60                                           # 60 % of a 10 s clip = 6.0 s
    tab._on_queue_row_changed(0)
    queue_decoder = fake_decoder.instances[-1]
    assert tab._queue_owns_pane() is True

    items.clear()
    tab._on_queue_row_changed(-1)

    assert tab._queue_owns_pane() is False
    assert queue_decoder.closed is True
    assert tab._preview_paused is True, "the hand-back holds the render's picture"
    assert tail.paused is True
    assert tail.seeks == [pytest.approx(6.0)], "the render owner stands at ITS produced edge, not at the queue item's"
    assert tail.sought_past_edge == [True], "the head is the renderer's, not the tail's own stale edge"


def test_losing_the_selection_hands_the_render_edge_to_the_tail_not_the_display_feed(fake_decoder):
    """The hand-back points the pane at what can answer the render's edge - the tail, never a display ask.

    The on-demand feed used to be handed a seek for the produced edge and a one-frame loan. No renderer decodes a
    frame on demand, so the hand-back goes to the live tail, which reads the frame from the growing output file.
    """
    pane = _Pane()
    reader = _Reader()
    tail = _Tail(produced_seconds=2.0)
    items = [_job("/in/a.mkv")]
    queue = SimpleNamespace(getQueue=lambda: list(items))
    tab = _tab(pane=pane, queue=queue, paused=False, reader=reader, alive=True, tail=tail)
    tab.max_value = 100
    tab.currentFrame = 60                                           # 60 % of a 10 s clip = 6.0 s
    tab._on_queue_row_changed(0)

    items.clear()
    tab._on_queue_row_changed(-1)

    assert tab._queue_owns_pane() is False
    assert tail.seeks == [pytest.approx(6.0)], "the tail is pointed at the render's produced edge"
    assert tail.paused is True
    assert tab._preview_paused is True, "the hand-back holds the render's picture"
    assert reader.seeks == [], "no on-demand frame is asked of the display feed"
    assert not any(reader.wants), "the held pane never arms the request byte"
    assert tab._display_seek_pending is False and tab._seek_generation is None


# --- (f) one painter ---------------------------------------------------------------------------------


def test_a_render_frame_does_not_reach_the_pane_while_the_queue_owns_it(fake_decoder):
    pane = _Pane()
    reader = _Reader()
    tail = _Tail(produced_seconds=2.0)
    queue = SimpleNamespace(getQueue=lambda: [_job("/in/a.mkv")])
    tab = _tab(pane=pane, queue=queue, paused=False, reader=reader, tail=tail, alive=True)
    tab.currentRenderOptions = SimpleNamespace(videoFrameCount=240, videoFps=24)
    image = QImage(2, 2, QImage.Format.Format_RGB888)

    tab._on_queue_row_changed(0)
    painted = len(pane.frames)

    tab._on_display_frame(image)                                    # the export feed's frame
    tab._on_preview_frame(_frame(1.0))                              # the tail's frame

    assert len(pane.frames) == painted, "the queue item is the pane's one owner while it is selected"
    assert reader.wants[-1] is False, "and the renderer is asked to stage nothing"


def test_a_queue_frame_does_not_reach_the_pane_once_the_selection_was_lost(fake_decoder):
    pane = _Pane()
    items = [_job("/in/a.mkv")]
    queue = SimpleNamespace(getQueue=lambda: list(items))
    tab = _tab(pane=pane, queue=queue, paused=True)
    tab._on_queue_row_changed(0)
    decoder = fake_decoder.instances[-1]

    items.clear()
    tab._on_queue_row_changed(-1)                                   # the release stops the decoder
    painted = len(pane.frames)

    decoder.frame_ready.emit(_frame(5.0))                           # a queued delivery after the hand-back

    assert len(pane.frames) == painted, "a retired queue decoder is not a painter"


def test_clearing_the_queue_empties_the_pane_but_keeps_the_remembered_path(fake_decoder):
    pane = _Pane()
    items = [_job("/in/a.mkv")]
    queue = SimpleNamespace(getQueue=lambda: list(items))
    tab = _tab(pane=pane, queue=queue, paused=True)
    tab._on_queue_row_changed(0)
    assert pane.frames[-1] is not None

    items.clear()
    tab._on_queue_row_changed(-1)                                   # `setItems`/`clear` emit "nothing current"

    assert pane.frames[-1] is None, "a cleared queue must not leave a picture of an item that is gone"
    assert tab._queue_pane_path == "/in/a.mkv", "the selection memory is the path, not the row"


# --- (g) the decode cap: the pane's box, not the file's full resolution -------------------------------


class _StubFrame:
    """A decoded frame only through the duck-typed surface `_fit` reads (no PyAV needed)."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.reformatted: list[tuple[int, int]] = []

    def reformat(self, *, width: int, height: int):
        self.reformatted.append((int(width), int(height)))
        return SimpleNamespace(width=int(width), height=int(height), reformatted=self.reformatted)


def test_the_queue_decoder_caps_the_decode_size_to_the_pane():
    decoder = VideoDecoder(max_size=(960, 540))
    frame = _StubFrame(3840, 2160)

    fitted = decoder._fit(frame)

    assert frame.reformatted == [(960, 540)], "a 4K file decodes at the pane's box, aspect kept"
    assert (fitted.width, fitted.height) == (960, 540)


def test_the_queue_decoder_leaves_a_frame_that_already_fits_alone():
    decoder = VideoDecoder(max_size=(960, 540))
    frame = _StubFrame(640, 360)

    assert decoder._fit(frame) is frame
    assert frame.reformatted == []


def test_without_a_cap_the_decoder_is_unchanged():
    decoder = VideoDecoder()
    frame = _StubFrame(3840, 2160)

    assert decoder._fit(frame) is frame
    assert frame.reformatted == []


def test_the_queue_pane_opens_its_decoder_at_the_pane_box(fake_decoder):
    pane = _Pane()
    queue = SimpleNamespace(getQueue=lambda: [_job("/in/a.mkv")])
    tab = _tab(pane=pane, queue=queue, paused=True)
    tab._queue_pane_owns = True

    tab._on_queue_row_changed(0)

    decoder = fake_decoder.instances[-1]
    assert decoder.kwargs.get("max_size") == (960, 540), (
        "the pane's box is the decode cap: playback must not cost a full-resolution decode")


def test_a_press_on_the_queue_item_seeks_it(app=None):
    """The strip belongs to the pane's owner: with the queue item up, a press seeks THAT decoder.

    Measured live (2026-11-24): the queue item showed its first frame and the strip appeared, but a press at 40 % left
    the playhead at 0.0 - the host's seek route had no queue branch at the top and fell through to the render's owners,
    none of which was alive. The press is one decoder seek at `fraction * duration`, and the position it lands on is what
    the remembered map keeps.
    """
    _FakeDecoder.instances.clear()
    pane = _Pane()
    tab = _tab(pane=pane)
    tab._queue_pane_owns = True
    tab._queue_pane_path = "/films/a.mkv"
    tab._queue_pane_duration = 20.0
    decoder = _FakeDecoder()
    decoder._duration = 20.0
    tab._queue_pane_decoder = decoder

    tab._on_preview_seek(0.40)

    assert decoder.seeks == [8.0], f"the press must reach the queue decoder at 40 % of 20 s, got {decoder.seeks}"
    # The remembered position is written by the frame the decoder publishes (`_on_queue_pane_frame`), not by the press -
    # a press that lands nowhere must not move the map either.


def test_the_finished_preview_decoder_is_capped_to_the_pane_box(fake_decoder):
    """The preview PLAYBACK reads the render's 4K output; it must decode at the box the pane can show.

    Measured live 2026-11-25: the finished playback delivered 24 frames/s but the pane painted only ~9/s, and the
    picture jumped two to three frames per paint. A 2880x2160 frame costs 24.9 MB to pack and 33 MB to convert to
    RGBA and upload; at the pane's box the same frame costs 1.8 MB. The queue decoder has carried this cap since it
    existed - the playback path was the one that did not.
    """
    tab = _tab(paused=True)
    tab._stop_preview_playback = lambda: None
    tab._wire_preview_strip = lambda: None
    tab._sync_preview_transport = lambda: None

    tab._start_preview_playback("/out/preview.mkv")

    decoder = fake_decoder.instances[-1]
    assert decoder.kwargs.get("max_size") == (960, 540), (
        "the playback decoder must be capped to the pane's box, not the file's 4K resolution")
    assert decoder.kwargs.get("max_frames_per_tick") == 1, (
        "one frame per tick: on the GUI thread a burst is painted once and the rest are lost")
    assert decoder.kwargs.get("content_time") is True, "a rendered output is read in content time"
    assert decoder.path == "/out/preview.mkv"


def test_a_remembered_path_the_queue_no_longer_holds_does_not_capture_the_pane(fake_decoder):
    """The selection memory is the PATH (`_on_queue_row_changed(-1)` keeps it); a file nobody queued is not an item.

    Measured live 2026-11-27: a preview job puts itself in the Render Queue and its end restores the previous queue, so
    the remembered path outlives the row. The memory stays (choosing the file again later is the 2026-11-24
    behaviour), but while the queue does not hold it the memory captures nothing: no decoder opens and the queue
    does not own the pane.

    Breaks it: `owns()` answering from the remembered path alone, without the queue still holding the file.
    """
    pane = _Pane()
    queue = SimpleNamespace(getQueue=lambda: [])
    tab = _tab(pane=pane, queue=queue, paused=True)
    tab._queue_pane_path = "/in/gone.mkv"
    tab._queue_pane_input = "/in/gone.mkv"
    tab._queue_pane_positions["/in/gone.mkv"] = 3.5
    tab._queue_pane_owns = True
    assert tab._queue_owns_pane() is True, "the remembered selection still reads as owned until a row change re-asks"

    tab._on_queue_row_changed(-1)

    assert tab._queue_owns_pane() is False, "the release drops ownership once the item is gone from the queue"
    assert fake_decoder.instances == [], "a decoder was opened for a file the queue no longer holds"
    assert tab._queue_pane_path == "/in/gone.mkv", "the selection memory is the path, not the row: it is kept"


def test_the_queue_pane_shows_the_result_through_any_path_spelling():
    """One path identity (2026-12-03 review): `owner_of` compares `realpath`s, this check compared raw strings."""
    class _Sink:
        def current_source(self):
            return "queue"

    tab = object.__new__(ProcessTab)
    tab._sink = _Sink()
    tab._queue_pane_path = "/tmp/a/clip.mkv"
    tab._queue_pane_output = "/tmp/a/./clip.mkv"
    assert tab._queue_pane_shows_result() is True, "the same file spelled two ways is still the result"
