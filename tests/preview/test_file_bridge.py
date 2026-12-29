"""The tail/file split: the two followers own their decoder, and the page owns the picture path.

Offscreen, no GPU and no decoder: the three rows drive the bridges with a small host that implements the six accessors
the page exposes (`pane`, `commit_planes`, `observe`, `wire_strip`, `produced_fraction`, `paused`). What is pinned is
the seam phase 5b-3 moved out of `ProcessTab`: a tail is built on the GUI tick, once; a stopped tail publishes nothing;
a finished file opens HELD at the page's position and closes with its decoder. The unchanged four contract suites pin
the page still calls the bridges correctly.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest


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

from src.preview.file_bridge import FileBridge, TailBridge  # noqa: E402
from src.preview.sink import FILE, TAIL  # noqa: E402
import src.preview.transport.decode as decode_module  # noqa: E402
import src.preview.transport.tail as tail_module  # noqa: E402



class _Signal:
    """A Qt signal's connect/emit for the injected loop and decoder."""

    def __init__(self) -> None:
        self.slots = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _Frame:
    def __init__(self, pts: float) -> None:
        self.pts = pts
        self.index = 1
        self.format = "rgb24"
        self.buffer = bytes(2 * 2 * 3)
        self.width = 2
        self.height = 2
        self.stride = 6


class _Tail:
    """`LiveTailThread` as `TailBridge.ensure` drives it."""

    def __init__(self, path, *, paused, target_size, pixel_format, **kwargs) -> None:
        self.path = path
        self.paused = paused
        self.target_size = target_size
        self.pixel_format = pixel_format
        self.frame_ready = _Signal()
        self.error = _Signal()
        self.seek_unavailable = _Signal()
        self.reached_edge = _Signal()
        self.started = 0
        self.seeks: list[tuple] = []
        self.released = False
        self.media_origin = None

    def start(self) -> None:
        self.started += 1

    def seek(self, seconds, *, attempt_past_edge=False) -> None:
        self.seeks.append((seconds, attempt_past_edge))

    def stop_and_wait(self) -> None:
        self.released = True


class _Decoder:
    """`VideoDecoder` as `FileBridge.start` drives it."""

    made: list["_Decoder"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = dict(kwargs)
        self.frame_ready = _Signal()
        self.opened = _Signal()
        self.error = _Signal()
        self.opened_path: str | None = None
        self.seeks: list[float] = []
        self.plays = 0
        self.closed = False
        _Decoder.made.append(self)

    def open(self, path: str) -> bool:
        self.opened_path = str(path)
        return True

    def seek(self, seconds: float) -> bool:
        self.seeks.append(float(seconds))
        return True

    def play(self) -> None:
        self.plays += 1

    def close(self) -> None:
        self.closed = True


class _Pane:
    """The pane's API as the follower's commit uses it."""

    def __init__(self) -> None:
        self.progress: list[dict] = []

    def set_progress(self, **values) -> None:
        self.progress.append(values)

    def set_frame_planes(self, *args, **kwargs) -> None:
        pass

    def set_frame(self, *args, **kwargs) -> None:
        pass


class _Process:
    def poll(self):
        return None


class _Host:
    """The page surface the six accessors and the page-work calls land on."""

    def __init__(self) -> None:
        self.pane_obj = _Pane()
        self._preview_paused = True
        self._preview_playhead = 3.0
        self._preview_duration = 0.0
        self.currentFrame = 0
        self.max_value = 0
        self.renderProcess = _Process()
        self.calls: list = []
        self.commits: list[tuple] = []
        self.observed: list[str] = []
        self.names: list[str | None] = []
        self.wired = 0
        self.generations = 0
        self.tail: TailBridge | None = None
        self.file: FileBridge | None = None

    # the six named host accessors
    def pane(self):
        return self.pane_obj

    def commit_planes(self, frame, source, gui_ms, *, pane=None, planes_frame=None, epoch=None) -> None:
        self.commits.append((source, getattr(frame, "pts", None), planes_frame))

    def observe(self, source) -> None:
        self.observed.append(source)

    def wire_strip(self) -> None:
        self.wired += 1

    def produced_fraction(self) -> float:
        return 0.5

    def paused(self) -> bool:
        return bool(self._preview_paused)

    # the page work the bridge bodies call through `self._host`
    def _on_preview_frame(self, frame, source=None, epoch=None) -> None:
        self.names.append(source)
        if source == TAIL and self.tail is not None:
            self.tail.on_frame(frame, epoch=epoch)
        elif source == FILE and self.file is not None:
            self.file.on_frame(frame, epoch=epoch)

    def _pane_display_box(self):
        return (320, 180)

    def _clip_duration(self) -> float:
        return 10.0

    def _live_duration_estimate(self) -> float:
        return 5.0

    def _push_preview_state(self) -> None:
        self.calls.append("push_state")

    def _sync_preview_transport(self) -> None:
        self.calls.append("sync_transport")

    def _reset_press_for_job(self) -> None:
        self.calls.append("reset_press")

    def _shadow_observe(self, event, view=None) -> None:
        self.calls.append(("shadow_opened", event))

    def _next_result_generation(self) -> int:
        self.generations += 1
        return self.generations

    def _ensure_queue(self):
        return SimpleNamespace(forget_released_playback=lambda: self.calls.append("forget"))

    def _stop_source_decoder(self) -> None:
        self.calls.append("stop_source")

    def _warm_source_decoder(self) -> None:
        self.calls.append("warm_source")


def _host_with_followers() -> tuple[_Host, TailBridge, FileBridge]:
    host = _Host()
    tail = TailBridge(host)
    file = FileBridge(host)
    host.tail, host.file = tail, file
    return host, tail, file


def test_tail_ensure_builds_once_and_delegates_the_loop_frame_with_the_tail_name(monkeypatch):
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    host, tail, _ = _host_with_followers()

    tail.start("/out/clip.mkv")
    tail.ensure()
    tail.ensure()

    built = tail._field("_live_tail")
    assert isinstance(built, _Tail) and built.started == 1, "ensure builds the loop once, on the GUI tick"
    assert host.wired == 1, "the strip is wired with the loop, not once per tick"
    assert built.seeks == [(3.0, True)], "playback starts at the page's held position"
    assert host._preview_playhead == 3.0, "a build does not move the picture"

    built.frame_ready.emit(_Frame(1.25))
    assert host.names[-1] == TAIL, "the producer name travels with the loop's frame"
    assert host.commits == [(TAIL, 1.25, False)], "the loop's frame reaches the host's commit with the tail's name"
    # 3f step 2/4: the frame's admission is the ENGINE's, decided once at the commit funnel (`_pane_result` ->
    # `_decide_frame`). The follower no longer reports the picture at the page's exit - a second observation would move
    # the same fact twice, which is the `engine=refuse page=admit` line this wave removed.
    assert host.observed == [], "the follower does not report the frame a second time"
    assert host._preview_playhead == 1.25, "the frame names the playhead"


def test_tail_stop_releases_the_loop_and_a_later_frame_is_a_no_op(monkeypatch):
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    host, tail, _ = _host_with_followers()
    tail.start("/out/clip.mkv")
    tail.ensure()
    built = tail._field("_live_tail")

    tail.stop()
    assert built.released is True, "stop releases the loop"
    assert tail._field("_live_tail") is None, "the tail is no longer the pane's owner"
    assert tail._field("_tail_origin_logged") is False, "the next tail gets its own origin line"
    assert "sync_transport" in host.calls

    commits = list(host.commits)
    observed = list(host.observed)
    built.frame_ready.emit(_Frame(2.0))
    assert host.commits == commits, "a frame emitted before the stop paints nothing"
    assert host.observed == observed, "and is not reported at the page's exit"


def test_file_start_opens_held_at_the_page_position_and_stop_closes(monkeypatch):
    _Decoder.made = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _Decoder)
    host, _, file = _host_with_followers()

    file.start("/out/clip.mkv")

    decoder = file._field("_preview_decoder")
    assert decoder.opened_path == "/out/clip.mkv"
    assert decoder.kwargs["content_time"] is True and decoder.kwargs["max_frames_per_tick"] == 1
    assert decoder.seeks == [3.0] and decoder.plays == 0, "a finished file opens HELD at the page's position"
    assert file._field("_preview_playback_path") == "/out/clip.mkv"
    assert host.wired == 1

    decoder.opened.emit(10.0, 24.0, 240)
    assert file._field("_preview_duration") == 10.0 and "warm_source" in host.calls

    file.stop()
    assert decoder.closed is True and "stop_source" in host.calls
    assert file._field("_preview_decoder") is None
    assert file._field("_preview_playback_path") is None

    # a decoder frame emitted before the close has no owner left to paint it
    commits = list(host.commits)
    decoder.frame_ready.emit(_Frame(4.0))
    assert host.commits == commits


# -- raster fallback: planar YUV must reach the pixmap label as RGB, never as stacked YUV read as RGB ----------


class _RasterPane:
    """The raster `ImageLabel` shape: pixmap only, no `set_frame`/`set_result`."""

    def __init__(self) -> None:
        self.pixmaps: list = []
        self.progress: list[dict] = []

    def setPixmap(self, pixmap) -> None:  # noqa: N802 - Qt spelling
        self.pixmaps.append(pixmap)

    def set_progress(self, **values) -> None:
        self.progress.append(values)


def _planar_frame(fmt: str):
    from src.preview.transport.frames import FrameRef

    width = height = 4
    depth = 2 if fmt == "yuv420p10le" else 1
    luma_code = 940 if depth == 2 else 235
    chroma_code = 512 if depth == 2 else 128
    def sample(code):
        return bytes([code]) if depth == 1 else int(code).to_bytes(2, "little")

    luma = sample(luma_code) * (width * height)
    chroma = sample(chroma_code) * ((width // 2) * (height // 2))
    stride = width * depth
    chroma_stride = (width // 2) * depth
    return FrameRef(buffer=luma + chroma + chroma, width=width, height=height, format=fmt,
                    stride=stride, pts=0.5, index=1, planes=(luma, chroma, chroma),
                    strides=(stride, chroma_stride, chroma_stride), color_space="bt709", color_range="tv")


@pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le"])
def test_the_raster_fallback_renders_planar_yuv_as_rgb(qapp, fmt):
    """Old branch wrapped `frame.buffer` (stacked YUV) as RGB888: the raster preview painted garbage."""
    from types import SimpleNamespace

    pane = _RasterPane()
    host = SimpleNamespace(pane=lambda: pane, _preview_playhead=0.0,
                           _push_preview_state=lambda: None)
    frame = _planar_frame(fmt)

    FileBridge(host)._on_frame(frame, FILE, epoch=None)

    assert len(pane.pixmaps) == 1, "the raster branch paints the planar frame once"
    image = pane.pixmaps[0].toImage()
    assert (image.width(), image.height()) == (4, 4)
    colour = image.pixelColor(1, 1)
    assert min(colour.red(), colour.green(), colour.blue()) >= 245, (
        f"limited-range white ({fmt}) must decode to white RGB, got "
        f"{(colour.red(), colour.green(), colour.blue())}")


@pytest.mark.parametrize("fmt,width,height", [
    ("yuv422p", 5, 3),
    ("yuv444p", 5, 3),
    ("yuv422p10le", 5, 3),
    ("yuv444p10le", 5, 3),
])
@pytest.mark.parametrize("stacked", [False, True])
def test_planar_frame_view_uses_the_format_layout_for_422_and_444(fmt, width, height, stacked):
    """The raster fallback's FrameRef->PyAV view must size/offset 4:2:2 and 4:4:4 chroma from the layout."""
    from src.preview.file_bridge import _planar_frame_view
    from src.preview.transport.frames import SAMPLE_BYTES, FrameRef, plane_sizes, rgb24_buffer

    sample_bytes = SAMPLE_BYTES[fmt]
    luma_code = 235 if sample_bytes == 1 else 940
    chroma_code = 128 if sample_bytes == 1 else 512

    def enc(code: int) -> bytes:
        return bytes([code]) if sample_bytes == 1 else int(code).to_bytes(2, "little")

    (luma_w, luma_h), (chroma_w, chroma_h) = plane_sizes(fmt, width, height)
    luma = enc(luma_code) * (luma_w * luma_h)
    chroma_u = enc(chroma_code) * (chroma_w * chroma_h)
    chroma_v = enc(chroma_code) * (chroma_w * chroma_h)
    luma_stride = luma_w * sample_bytes
    chroma_stride = chroma_w * sample_bytes
    if stacked:
        frame = FrameRef(buffer=luma + chroma_u + chroma_v, width=width, height=height, format=fmt,
                         stride=luma_stride, pts=0.5, index=1, planes=None, strides=None,
                         color_space="bt709", color_range="tv")
    else:
        frame = FrameRef(buffer=luma + chroma_u + chroma_v, width=width, height=height, format=fmt,
                         stride=luma_stride, pts=0.5, index=1, planes=(luma, chroma_u, chroma_v),
                         strides=(luma_stride, chroma_stride, chroma_stride),
                         color_space="bt709", color_range="tv")

    view = _planar_frame_view(frame)

    assert [bytes(plane) for plane in view.planes] == [luma, chroma_u, chroma_v]
    assert [int(plane.line_size) for plane in view.planes] == [luma_stride, chroma_stride, chroma_stride]
    rgb = rgb24_buffer(view, color_space="bt709", color_range="tv")
    assert len(rgb) == width * height * 3
    assert min(rgb) >= 250, f"{fmt} limited white must convert to white, got min {min(rgb)}"


@pytest.mark.parametrize("stream_format,expected", [
    ("yuv420p10le", "yuv420p10le"),
    ("p010le", "yuv420p10le"),
    ("yuv420p", "yuv420p"),
    ("yuvj420p", "yuv420p"),
    ("yuv422p", "yuv422p"),
    ("yuvj422p", "yuv422p"),
    ("yuv422p10le", "yuv422p10le"),
    ("p210le", "yuv422p10le"),
    ("yuv444p", "yuv444p"),
    ("yuvj444p", "yuv444p"),
    ("yuv444p10le", "yuv444p10le"),
    ("p410le", "yuv444p10le"),
    ("rgb24", "rgb24"),
    ("something-else", "rgb24"),
    (None, "rgb24"),
])
def test_finished_file_decoder_format_follows_the_probed_stream(monkeypatch, stream_format, expected):
    _Decoder.made = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _Decoder)
    probed = []
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format",
                        lambda path: probed.append(path) or stream_format)
    host, _, file = _host_with_followers()

    file.start("/out/gpu.mkv")

    assert probed == ["/out/gpu.mkv"], "the finished file's own path is probed once"
    assert _Decoder.made[-1].kwargs["pixel_format"] == expected, (
        f"stream {stream_format!r} on a GPU pane must be decoded as {expected!r}")
    file.stop()


@pytest.mark.parametrize("stream_format,expected", [
    ("yuv420p10le", "yuv420p10le"),
    ("p010le", "yuv420p10le"),
    ("yuv420p", "yuv420p"),
    ("yuvj420p", "yuv420p"),
    ("yuv422p", "yuv422p"),
    ("yuvj422p", "yuv422p"),
    ("yuv422p10le", "yuv422p10le"),
    ("p210le", "yuv422p10le"),
    ("yuv444p", "yuv444p"),
    ("yuvj444p", "yuv444p"),
    ("yuv444p10le", "yuv444p10le"),
    ("p410le", "yuv444p10le"),
    ("rgb24", "rgb24"),
    ("something-else", "rgb24"),
    (None, "rgb24"),
])
def test_live_tail_format_follows_the_probed_stream(monkeypatch, stream_format, expected):
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    probed = []
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format",
                        lambda path: probed.append(path) or stream_format)
    host, tail, _ = _host_with_followers()

    tail.start("/out/gpu.mkv")
    tail.ensure()

    assert probed == ["/out/gpu.mkv"], "the live tail's own path is probed once"
    assert tail._field("_live_tail").pixel_format == expected, (
        f"stream {stream_format!r} on a GPU pane must be decoded as {expected!r}")
    tail.stop()


@pytest.mark.parametrize("stream_format", ["yuv420p10le", "yuv422p", None])
def test_raster_pane_asks_both_decoders_for_rgb_and_skips_the_probe(monkeypatch, stream_format):
    _Decoder.made = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _Decoder)
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    probed = []
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format",
                        lambda path: probed.append(path) or stream_format)
    host, tail, file = _host_with_followers()
    host.pane_obj = _RasterPane()

    file.start("/out/gpu.mkv")
    assert _Decoder.made[-1].kwargs["pixel_format"] == "rgb24"
    file.stop()

    tail.start("/out/gpu.mkv")
    tail.ensure()
    assert tail._field("_live_tail").pixel_format == "rgb24"
    tail.stop()

    assert probed == [], "a raster pane never probes: rgb24 is requested by construction"


def test_absent_probe_keeps_the_safe_rgb24_default_for_both_paths(monkeypatch):
    """Without PyAV (or on a nonexistent path) `probe_stream_format` returns None -> rgb24, never lossy 420."""
    _Decoder.made = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _Decoder)
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format", lambda path: None)
    host, tail, file = _host_with_followers()

    file.start("/out/not-there.mkv")
    assert _Decoder.made[-1].kwargs["pixel_format"] == "rgb24"
    file.stop()

    tail.start("/out/not-there.mkv")
    tail.ensure()
    assert tail._field("_live_tail").pixel_format == "rgb24"
    tail.stop()


def test_real_probe_on_a_nonexistent_path_stays_rgb24_for_both_paths(monkeypatch):
    """The real `probe_stream_format` (with or without PyAV) returns None for a missing path."""
    _Decoder.made = []
    monkeypatch.setattr(decode_module, "VideoDecoder", _Decoder)
    monkeypatch.setattr(tail_module, "LiveTailThread", _Tail)
    host, tail, file = _host_with_followers()

    file.start("/out/a-path-that-does-not-exist.mkv")
    assert _Decoder.made[-1].kwargs["pixel_format"] == "rgb24"
    file.stop()

    tail.start("/out/a-path-that-does-not-exist.mkv")
    tail.ensure()
    assert tail._field("_live_tail").pixel_format == "rgb24"
    tail.stop()


def test_tail_request_stop_does_not_wait_for_a_blocking_tail():
    """The render start's non-blocking stop returns at once; a tail that only offers stop_and_wait joins in background."""
    import threading

    released = threading.Event()
    joined = threading.Event()

    class _BlockingTail:
        def stop_and_wait(self) -> None:
            released.set()
            joined.wait(5)

    host, tail, _ = _host_with_followers()
    tail._live_tail = _BlockingTail()
    started_at = __import__("time").monotonic()
    tail.request_stop()
    elapsed = __import__("time").monotonic() - started_at
    assert elapsed < 0.25, f"request_stop blocked the GUI thread for {elapsed:.2f}s"
    assert tail._field("_live_tail") is None, "ownership is released without waiting"
    assert released.wait(2), "the blocking tail was never asked to stop"
    joined.set()
    assert joined.wait(2)


def test_file_request_stop_does_not_wait_for_a_blocking_decoder_shutdown():
    """A finished-file decoder's blocking close/join is retired off the GUI thread."""
    import threading
    import time

    released = threading.Event()
    joined = threading.Event()

    class _BlockingHandle:
        def shutdown(self, *, close: bool = True) -> None:
            released.set()
            joined.wait(5)

    host, _, file = _host_with_followers()
    handle = _BlockingHandle()
    file._decoder_handle = handle
    file._preview_decoder = object()
    started_at = time.monotonic()
    file.request_stop()
    elapsed = time.monotonic() - started_at
    assert elapsed < 0.25, f"request_stop blocked the GUI thread for {elapsed:.2f}s"
    assert released.wait(2), "the blocking decoder handle was never asked to shut down"
    assert file._field("_preview_decoder") is None
    joined.set()
    assert joined.wait(2)
