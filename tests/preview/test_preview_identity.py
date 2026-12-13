"""The picture's identity, minted where the picture is PRODUCED (wave W2 of the previewer plan).

Why this file exists. `FrameRef.serial` used to be read from the page's `_result_generation` at the moment a
picture was DELIVERED (`ProcessTab._pane_result`), so the sink's epoch check was a tautology for every producer
except the display feed: a frame a superseded decoder had emitted before it was closed arrived after its successor
existed, was stamped with the SUCCESSOR's epoch, painted on it, and pinned the pane's moment there - the fresh
frame at 0.042 s was then refused as "already passed" (`producer-surface.md` section D, D1).

The rules pinned here:

* every producer instance is stamped with the epoch it was born under (and re-stamped by `next_result_generation`
  while it is still the page's painter), and the stamp travels WITH the signal into the one funnel;
* a superseded instance's queued frame is refused before it can paint or move the playhead (`D1`);
* the sink still refuses a picture whose stamp is not the page's current epoch - now a real check, not a tautology;
* a held picture survives an epoch change only while its content belongs to the current source, and a poster is
  re-decoded for the epoch it is shown in - never re-shown under a newer one (`D1`, sticky identity).

Offscreen, no decoder, no GPU: the doubles below are the same shapes `test_file_bridge.py` and
`test_queue_pane_controller.py` use.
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

from PySide6.QtGui import QImage  # noqa: E402

import src.preview.transport.decode as decode_module  # noqa: E402
import src.preview.transport.tail as tail_module  # noqa: E402
from src.preview.file_bridge import FileBridge, TailBridge  # noqa: E402
from src.preview.frame import FrameRef  # noqa: E402
from src.preview.queue_pane import QueuePaneController  # noqa: E402
from src.preview.sink import FEED, FILE, POSTER, QUEUE, TAIL, PreviewSink  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _Signal:
    """A Qt signal's connect/emit, for the injected decoder and tail."""

    def __init__(self) -> None:
        self.slots = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _Frame:
    def __init__(self, pts: float, index: int = 1) -> None:
        self.pts = pts
        self.index = index
        self.format = "rgb24"
        self.buffer = bytes(2 * 2 * 3)
        self.width = 2
        self.height = 2
        self.stride = 6


# -- the two followers ------------------------------------------------------------------------------


class _Tail:
    def __init__(self, path, *, paused, target_size, pixel_format, **kwargs) -> None:
        self.path = path
        self.frame_ready = _Signal()
        self.error = _Signal()
        self.seek_unavailable = _Signal()
        self.reached_edge = _Signal()
        self.seeks = []
        self.started = 0
        self.released = False
        self.media_origin = None

    def start(self) -> None:
        self.started += 1

    def seek(self, seconds, *, attempt_past_edge=False) -> None:
        self.seeks.append((seconds, attempt_past_edge))

    def stop_and_wait(self) -> None:
        self.released = True


class _Decoder:
    instances: list["_Decoder"] = []

    def __init__(self, **kwargs) -> None:
        self.frame_ready = _Signal()
        self.opened = _Signal()
        self.error = _Signal()
        self.seeks = []
        self.plays = 0
        self.closed = False
        _Decoder.instances.append(self)

    def open(self, path: str) -> bool:
        return True

    def seek(self, seconds: float) -> bool:
        self.seeks.append(float(seconds))
        return True

    def play(self) -> None:
        self.plays += 1

    def close(self) -> None:
        self.closed = True


class _Pane:
    def set_progress(self, **values) -> None:
        pass

    def set_frame_planes(self, *args, **kwargs) -> None:
        pass

    def set_frame(self, *args, **kwargs) -> None:
        pass


class _Process:
    def poll(self):
        return None


class _FollowHost:
    """The page surface the two followers reach: the epoch, the funnel and the commit."""

    def __init__(self, generation: int = 1) -> None:
        self._result_generation = int(generation)
        self._preview_paused = True
        self._preview_playhead = 3.0
        self._preview_duration = 0.0
        self.currentFrame = 0
        self.max_value = 0
        self.renderProcess = _Process()
        self.pane_obj = _Pane()
        self.commits: list[tuple] = []
        self.epochs: list[int | None] = []
        self.tail = None
        self.file = None

    # the epoch the page is in
    def generation(self) -> int:
        return int(self._result_generation)

    def _next_result_generation(self) -> int:
        self._result_generation += 1
        return self._result_generation

    # the page's funnel name (the signal connection lands here first)
    def _on_preview_frame(self, frame, source=None, epoch=None) -> None:
        self.epochs.append(epoch)
        follower = self.tail if source == TAIL else self.file
        if follower is not None:
            follower.on_frame(frame, epoch=epoch)

    # the follower's six accessors
    def pane(self):
        return self.pane_obj

    def commit_planes(self, frame, source, gui_ms, *, pane=None, planes_frame=None, epoch=None) -> None:
        self.commits.append((source, getattr(frame, "pts", None), epoch))

    def produced_fraction(self) -> float:
        return 0.5

    def paused(self) -> bool:
        return bool(self._preview_paused)

    def wire_strip(self) -> None:
        pass

    def _pane_display_box(self):
        return (320, 180)

    def _clip_duration(self) -> float:
        return 10.0

    def _live_duration_estimate(self) -> float:
        return 5.0

    def _push_preview_state(self) -> None:
        pass

    def _sync_preview_transport(self) -> None:
        pass

    def _reset_press_for_job(self) -> None:
        pass

    def _shadow_observe(self, event, view=None) -> None:
        pass

    def _ensure_queue(self):
        return SimpleNamespace(forget_released_playback=lambda: None)

    def _stop_source_decoder(self) -> None:
        pass

    def _warm_source_decoder(self) -> None:
        pass


def _followers(generation: int = 1):
    host = _FollowHost(generation)
    tail = TailBridge(host)
    file = FileBridge(host)
    host.tail, host.file = tail, file
    return host, tail, file


def test_a_superseded_tails_queued_frame_carries_its_own_epoch_and_never_paints(monkeypatch):
    """D1, the live-tail instance: job A's tail is replaced, then delivers a frame it emitted before."""
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    host, tail, _ = _followers(generation=1)

    tail.start("/out/a.mkv")
    tail.ensure()
    first = tail._field("_live_tail")

    # job B is a new epoch and a new tail
    host._result_generation = 2
    tail.start("/out/b.mkv")
    tail.ensure()
    successor = tail._field("_live_tail")
    assert successor is not first

    first.frame_ready.emit(_Frame(9.0))
    assert host.commits == [], "a superseded tail's queued frame paints on its successor"
    assert host._preview_playhead == 3.0, "and it must not move the playhead to the stale moment"


def test_a_superseded_files_queued_frame_carries_its_own_epoch_and_never_paints(monkeypatch):
    """D1, the finished-file decoder: the same shape, after a hand-back opened another decoder."""
    _Decoder.instances = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _Decoder)
    host, _, file = _followers(generation=1)

    file.start("/out/a.mkv")
    first = file._field("_preview_decoder")

    host._result_generation = 2
    file.start("/out/b.mkv")
    successor = file._field("_preview_decoder")
    assert successor is not first

    first.frame_ready.emit(_Frame(0.042))
    assert host.commits == [], "a closed decoder's queued frame paints on its successor"
    assert host._preview_playhead == 3.0


# -- the sink: the one funnel reads the stamp -------------------------------------------------------


def _sink(current: dict, *, picture=None):
    """A sink over a page whose epoch is `current["serial"]` and whose painter is `current["source"]`."""
    poster_pictures, posters = [], []

    def decode(path):
        if picture is not None:
            return picture
        image = QImage(2, 2, QImage.Format.Format_RGB888)
        poster_pictures.append(path)
        return image

    sink = PreviewSink(
        active_source=lambda: current["source"],
        current_serial=lambda: current["serial"],
        commit=lambda moment, image, generation: current.setdefault(
            "commits", []).append((moment, generation)),
        poster_commit=lambda image, generation: posters.append((image, generation)),
        poster_provider=decode,
        decode_runner=lambda runnable: runnable.run(),      # the answer lands inline in this test
    )
    return sink, posters


def test_the_sink_refuses_a_superseded_stamp_and_admits_the_current_one():
    """The epoch check stops being a tautology: the number comes from the producer, not from the page at delivery."""
    current = {"serial": 2, "source": QUEUE, "commits": []}
    sink, _ = _sink(current)

    stale = FrameRef(source=QUEUE, serial=1, seq=0, pts=9.0, index=0, path_key="/q/a.mkv")
    assert sink.present(QUEUE, frame=stale) is False
    assert current["commits"] == []

    fresh = FrameRef(source=QUEUE, serial=2, seq=1, pts=0.042, index=1, path_key="/q/b.mkv")
    assert sink.present(QUEUE, frame=fresh) is True
    assert current["commits"] == [(0.042, 2)]
    assert sink.current_source() == QUEUE


def test_an_epoch_change_drops_a_held_file_picture_whose_content_the_source_cannot_own():
    """D1's consequence, fail closed: the previous job's file picture must not block the next job's poster."""
    current = {"serial": 1, "source": FILE, "commits": []}
    sink, posters = _sink(current)

    held = FrameRef(source=FILE, serial=1, seq=0, pts=12.0, index=0, path_key="/out/previous.mkv")
    assert sink.present(FILE, frame=held) is True

    # a new job: a new epoch, and the pane's source is the feed (no picture of it yet)
    current["serial"] = 2
    current["source"] = FEED
    assert sink.current_source() == FILE
    sink.ensure_poster("/in/next.mkv", generation=2)
    assert sink.current_source() is None, (
        "the previous job's file picture was kept as a painter the new source cannot own")
    sink._poster_at -= sink.POSTER_AFTER_S
    sink.ensure_poster("/in/next.mkv", generation=2)
    assert posters == [(posters[0][0], 2)], "the dropped picture did not hand the pane to the current source's poster"


def test_a_poster_is_decoded_for_the_epoch_it_is_shown_in_and_never_reused_across_one():
    """The poster's epoch is captured BEFORE the picture exists (the recon's B row), so a newer page epoch re-decodes."""
    current = {"serial": 1, "source": FEED, "commits": []}
    sink, posters = _sink(current)

    sink.ensure_poster("/in/clip.mkv", generation=1)      # armed; one second later the decode runs
    sink._poster_at -= sink.POSTER_AFTER_S
    sink.ensure_poster("/in/clip.mkv", generation=1)
    assert [generation for _image, generation in posters] == [1]

    # the same path under a NEW epoch must not re-show the cached picture under the new number
    current["serial"] = 2
    sink.ensure_poster("/in/clip.mkv", generation=2)
    sink._poster_at -= sink.POSTER_AFTER_S
    sink.ensure_poster("/in/clip.mkv", generation=2)
    assert [generation for _image, generation in posters] == [1, 2], (
        "the poster decoded under epoch 1 was re-committed under epoch 2")


# -- the queue controller: the same stamp, its own gate ---------------------------------------------


class _QueueSignal(_Signal):
    pass


class _QueueDecoder:
    instances: list["_QueueDecoder"] = []

    def __init__(self, *args, **kwargs) -> None:
        self.frame_ready = _QueueSignal()
        self.opened = _Signal()
        self.error = _Signal()
        self.closed = False
        _QueueDecoder.instances.append(self)

    def open(self, path: str) -> bool:
        return True

    def pause(self) -> None:
        pass

    def seek(self, seconds: float) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _QueueHost:
    """The controller's host: the six public methods, the internal hooks and the page's epoch."""

    def __init__(self) -> None:
        self.generation_value = 0
        self.pictures: list[tuple] = []
        self.controller = None

    def generation(self) -> int:
        return int(self.generation_value)

    def mint_generation(self) -> int:
        self.generation_value += 1
        return self.generation_value

    def sink_accepts(self, source) -> bool:
        return True

    def reset_press(self) -> None:
        pass

    def wire_strip(self) -> None:
        pass

    def name_owner(self) -> None:
        pass

    def pane_box(self) -> tuple[int, int]:
        return (320, 180)

    def show_picture(self, source, moment, image, *, index=None, gui_ms=None, epoch=None) -> None:
        self.pictures.append((source, moment, epoch))

    def facts(self):
        return SimpleNamespace(has_queue=False, has_sink=True, sink_source=None, live_tail=None,
                               preview_decoder=None, preview_playhead=0.0, playback_path=None,
                               playback_tail=False, source_decoder=None, source_decoder_path=None,
                               rendering=False, form_input="", form_output="", display_attached=False)

    def queue_jobs(self):
        return []

    def new_decoder(self):
        return self.controller.new_decoder()

    def show_item(self, path) -> None:
        self.controller.show_item(path)

    def follow_source(self) -> None:
        pass

    def observe_owner(self, event, view=None) -> None:
        pass

    def observe_source_opened(self) -> None:
        pass

    def observe_painted(self, pts, index) -> None:
        pass

    def clear_pane(self) -> None:
        pass

    def update_wanted(self) -> None:
        pass

    def forget_source_crop(self) -> None:
        pass

    def push_state(self) -> None:
        pass

    def show_still(self, *args, **kwargs) -> None:
        pass


def test_a_superseded_queue_decoders_queued_frame_never_paints(monkeypatch):
    """D1, the queue item (the frequent case): a row change makes A's queued frame paint on B."""
    _QueueDecoder.instances = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _QueueDecoder)
    host = _QueueHost()
    controller = QueuePaneController(host)
    host.controller = controller
    controller._queue_pane_owns = True

    controller.show_item("/q/a.mkv")
    first = controller._queue_pane_decoder
    controller.show_item("/q/b.mkv")
    successor = controller._queue_pane_decoder
    assert successor is not first

    host.pictures.clear()
    first.frame_ready.emit(_Frame(9.0))
    assert host.pictures == [], "a superseded queue decoder's queued frame paints on its successor"

    # the current decoder's own frame still paints, stamped with the epoch it was born under
    successor.frame_ready.emit(_Frame(0.042))
    assert host.pictures == [(QUEUE, 0.042, 2)]
