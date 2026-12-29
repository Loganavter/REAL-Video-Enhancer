"""The finished-file decoder on its own thread (wave D1b).

Pins that `FileBridge.start` moves the finished-file `VideoDecoder` to a `QThread`, controls it only through
queued/invoked slots on that thread, and delivers its frames through `FrameRelay` on the GUI thread. The decoder
double is a real `VideoDecoder` subclass with a tiny synthetic planar stream, so the production `_pump`,
`_seek_and_publish`, `_pack_decoded` and `pack_frame` run; PyAV is not needed.
"""

from __future__ import annotations

import sys
import threading
import time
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

from PySide6.QtCore import QThread  # noqa: E402

from src.preview.file_bridge import FileBridge  # noqa: E402
from src.preview.sink import FILE  # noqa: E402
from src.preview.transport import decode as decode_module  # noqa: E402
from src.preview.transport.decode import VideoDecoder  # noqa: E402
from src.preview.transport.frames import FrameRef  # noqa: E402



class _Process:
    def poll(self):
        return None


class _GpuPane:
    def __init__(self) -> None:
        self.frames: list[tuple] = []
        self.progress: list[dict] = []

    def set_frame_planes(self, planes, strides, width, height, **kwargs) -> None:
        self.frames.append(("planes", planes, strides, width, height, kwargs))

    def set_frame(self, image, **kwargs) -> None:
        self.frames.append(("image", image, kwargs))

    def set_progress(self, **values) -> None:
        self.progress.append(values)

    def shown_time(self):
        return None


class _Host:
    def __init__(self, pane) -> None:
        self.pane_obj = pane
        self._preview_paused = True
        self._preview_playhead = 0.0
        self._preview_duration = 0.0
        self.currentFrame = 0
        self.max_value = 0
        self.renderProcess = _Process()
        self.commits: list[tuple] = []
        self.delivery_threads: list[int] = []
        self.push_threads: list[int] = []
        self.file = None

    def pane(self):
        return self.pane_obj

    def commit_planes(self, frame, source, gui_ms, *, pane=None, planes_frame=None, epoch=None) -> None:
        self.commits.append((source, float(getattr(frame, "pts", 0.0)), bool(planes_frame),
                             str(getattr(frame, "format", "")), threading.get_ident()))

    def _on_preview_frame(self, frame, source=None, epoch=None) -> None:
        self.delivery_threads.append(threading.get_ident())
        if self.file is not None:
            self.file.on_frame(frame, epoch=epoch)

    def _push_preview_state(self) -> None:
        self.push_threads.append(threading.get_ident())

    def _sync_preview_transport(self) -> None:
        pass

    def wire_strip(self) -> None:
        pass

    def _stop_source_decoder(self) -> None:
        pass

    def _warm_source_decoder(self) -> None:
        pass

    def _shadow_observe(self, *args, **kwargs) -> None:
        pass

    def _next_result_generation(self) -> int:
        self._result_generation = int(getattr(self, "_result_generation", 0)) + 1
        return self._result_generation

    def generation(self) -> int:
        return int(getattr(self, "_result_generation", 0))

    def _live_duration_estimate(self) -> float:
        return 10.0


class _DecodedFrame:
    """A PyAV-shaped planar frame (4x4 yuv420p10le) for the production packer."""

    width = 4
    height = 4
    format = SimpleNamespace(name="yuv420p10le")

    def __init__(self, index: int) -> None:
        self.time = int(index) / 24.0
        self.planes = (bytes(32), bytes(8), bytes(8))


class _ProbeDecoder(VideoDecoder):
    """A real `VideoDecoder` with its PyAV-free seam replaced by a 10-second synthetic stream."""

    instances: list["_ProbeDecoder"] = []

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.events: list[tuple[str, int, object]] = []
        _ProbeDecoder.instances.append(self)

    def _note(self, name: str, detail=None) -> None:
        self.events.append((name, threading.get_ident(), detail))

    def open(self, path: str) -> bool:
        self._note("open", str(path))
        self._container = object()
        self._stream = SimpleNamespace()
        self._duration = 10.0
        self._fps = 24.0
        self._interval = 1.0 / 24.0
        self._frames_total = 240.0
        self._origin = 0.0
        self._media_origin = 0.0
        self._at_eof = False
        self._decode_pts = 0.0
        self._packed = 0
        self._held = None
        self._pending_seek = None
        self._pending_step = None
        self._pending_exact = False
        self._pending_step_exact = False
        self._request = None
        self._playing = False
        self._pump_pending = False
        now = time.monotonic()
        self._clock.start(now, 0.0)
        self._clock.pause(now)
        self._reset_stream()
        self.opened.emit(10.0, 24.0, 240.0)
        return True

    def _reset_stream(self) -> None:
        self._frame_iter = iter(_DecodedFrame(i) for i in range(240))

    def _rewind(self, target: float) -> None:
        self._note("rewind", float(target))
        self._held = None
        self._reset_stream()

    def _take_decoded(self):
        item = super()._take_decoded()
        if item is not None:
            self._note("decode", item[1])
        return item

    def _pack_decoded(self, decoded, pts, index):
        self._note("pack", float(pts))
        return super()._pack_decoded(decoded, pts, index)

    def close(self) -> None:
        self._note("close")
        super().close()


@pytest.fixture(autouse=True)
def _use_probe_decoder(monkeypatch):
    monkeypatch.setattr(decode_module, "VideoDecoder", _ProbeDecoder)
    # `_ProbeDecoder` synthesises a 10-bit 4:2:0 stream, so the bridge's format probe must name it as such;
    # the fake path on disk has no container header to read.
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format", lambda path: "yuv420p10le")


def _wait_until(qapp, predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    qapp.processEvents()
    return bool(predicate())


def _host_with_bridge(pane=None) -> tuple[_Host, FileBridge]:
    host = _Host(pane if pane is not None else _GpuPane())
    file = FileBridge(host)
    host.file = file
    return host, file


def test_the_finished_file_decoder_decodes_packs_and_delivers_off_the_gui_thread(qapp):
    main = threading.get_ident()
    _ProbeDecoder.instances.clear()
    host, file = _host_with_bridge()
    try:
        host._preview_playhead = 3.0
        file.start("/out/clip.mkv")
        decoder = file._field("_preview_decoder")
        assert isinstance(decoder, _ProbeDecoder)
        handle = file._decoder_handle
        assert handle is not None and handle.thread.isRunning(), "the decoder owns a running QThread"
        assert decoder.thread() is handle.thread, "the decoder was moved onto that thread"
        assert decoder.thread() is not QThread.currentThread()

        opened = [event for event in decoder.events if event[0] == "open"]
        assert len(opened) == 1 and opened[0][1] != main, (
            f"open must run on the decoder's thread, got {opened}")
        assert host.commits == [], "no frame paints before the GUI event loop delivers it"

        assert _wait_until(
            qapp,
            lambda: bool(host.commits) and host.commits[-1][1] == pytest.approx(3.0),
        ), "the held seek published the frame at 3.0 s through FrameRelay"
        decoded = [event for event in decoder.events if event[0] == "decode"]
        packed = [event for event in decoder.events if event[0] == "pack"]
        assert decoded and all(event[1] != main for event in decoded), (
            "decode ran on the GUI thread")
        assert packed and all(event[1] != main for event in packed), (
            "pack ran on the GUI thread")
        source, pts, planes_frame, fmt, commit_thread = host.commits[-1]
        assert source == FILE and planes_frame is True and fmt == "yuv420p10le", (
            "the GPU surface still receives a planar frame")
        assert pts == pytest.approx(3.0), "the held seek landed on the page's 3.0 s"
        assert all(entry[4] == main for entry in host.commits), "a frame committed on a worker thread"
        assert host.delivery_threads and set(host.delivery_threads) == {main}, (
            "frame delivery and the pane commit must run on the GUI thread")
        assert decoder.is_playing() is False, "a held open publishes one still and stays paused"

        thread = handle.thread
        file.stop()
        assert not thread.isRunning(), "stop joins the decoder thread"
        assert decoder._container is None, "the decoder was closed on its own thread"
        closes = [event for event in decoder.events if event[0] == "close"]
        assert closes and closes[-1][1] != main, "close ran on the decoder's thread, not the GUI thread"
        commits = len(host.commits)
        decoder.frame_ready.emit(FrameRef(buffer=bytes(24), width=2, height=2, format="rgb24",
                                          stride=6, pts=4.0, index=1))
        qapp.processEvents()
        assert len(host.commits) == commits, "a stopped decoder paints nothing late"
    finally:
        file.stop()


def test_gui_controls_are_queued_and_handover_replaces_the_decoder_thread(qapp):
    main = threading.get_ident()
    _ProbeDecoder.instances.clear()
    host, file = _host_with_bridge()
    try:
        host._preview_playhead = 0.0
        file.start("/out/a.mkv")
        decoder = file._field("_preview_decoder")
        handle = file._decoder_handle
        assert isinstance(decoder, _ProbeDecoder) and handle is not None
        assert _wait_until(qapp, lambda: bool(host.commits))

        # A direct GUI seek (the strip / `_reposition_after_still` route) is dispatched onto the worker.
        decoder.seek(1.25, exact=True)
        assert _wait_until(qapp, lambda: any(event[0] == "rewind" and event[2] == pytest.approx(1.25)
                                             for event in decoder.events)), (
            "the exact reposition never reached the decoder's thread")
        rewinds = [event for event in decoder.events if event[0] == "rewind"]
        assert rewinds[-1][1] != main, "seek ran on the GUI thread"
        assert all(event[1] != main for event in decoder.events if event[0] in ("open", "decode", "pack"))

        # play/pause called straight from the GUI are queued onto the decoder's thread too.
        resumes: list[int] = []
        pauses: list[int] = []
        clock = decoder._clock
        original_resume, original_pause = clock.resume, clock.pause
        clock.resume = lambda now: (resumes.append(threading.get_ident()), original_resume(now))
        clock.pause = lambda now: (pauses.append(threading.get_ident()), original_pause(now))
        committed = len(host.commits)
        decoder.play()
        assert _wait_until(qapp, lambda: bool(resumes)), "play() never reached the decoder thread"
        assert resumes[0] != main, "play() ran on the GUI thread"
        assert _wait_until(qapp, lambda: len(host.commits) > committed), "playing publishes frames"
        decoder.pause()
        assert _wait_until(qapp, lambda: bool(pauses)), "pause() never reached the decoder thread"
        assert pauses[0] != main, "pause() ran on the GUI thread"

        # Hand-over: a second file replaces the decoder and joins the old thread.
        old_thread = handle.thread
        old_decoder = decoder
        host._preview_playhead = 0.5
        before = len(host.commits)
        file.start("/out/b.mkv")
        successor = file._field("_preview_decoder")
        successor_handle = file._decoder_handle
        assert successor is not old_decoder
        assert successor_handle is not None and successor_handle.thread is not old_thread
        assert not old_thread.isRunning(), "a hand-over joins the replaced decoder's thread"
        assert successor_handle.thread.isRunning()
        assert any(event[0] == "close" for event in old_decoder.events)
        assert _wait_until(
            qapp,
            lambda: len(host.commits) > before and host.commits[-1][1] == pytest.approx(0.5),
        ), f"the new file opens held at 0.5 s, got {host.commits[-2:] if host.commits else []}"
    finally:
        file.stop()
