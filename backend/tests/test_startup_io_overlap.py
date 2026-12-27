"""W4 startup overlap: reader prefetch before engine setup, with deterministic fake I/O.

No real ffmpeg, torch model or GPU is used. The fake child's stdout blocks on an
event until the reader thread drains it, and every handoff is an `Event`, so the
suite has no wall-clock sleeps and no timing assertions.
"""

from __future__ import annotations

import queue
import re
import sys
import threading
import types
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The system interpreter here has no cv2, while `render_video` imports it at module level.
# Install a stub only while importing the backend modules, then restore `sys.modules` so
# other suites' `pytest.importorskip("cv2")` still sees the real environment.
_had_cv2 = "cv2" in sys.modules
try:
    import cv2  # noqa: F401
except ImportError:
    sys.modules["cv2"] = types.ModuleType("cv2")
    _injected_cv2 = True
else:
    _injected_cv2 = False

import backend.rve_backend.io.ffmpeg_read as ffmpeg_read  # noqa: E402
import backend.rve_backend.io.ffmpeg_write as ffmpeg_write  # noqa: E402
import backend.rve_backend.render_video as rv  # noqa: E402
import backend.rve_backend.utils.util as util  # noqa: E402

if _injected_cv2:
    del sys.modules["cv2"]
    assert not _had_cv2
from backend.rve_backend.utils.DisplayChannel import (  # noqa: E402
    PHASE_BUILDING_ENGINE,
    PHASE_FAILED,
    PHASE_PREPARING,
)


class FakeFrame:
    """Minimal stand-in for `backend.rve_backend.utils.frame.Frame`."""

    def __init__(self, backend, width, height, device, gpu_id, hdr_mode, dtype,
                 high_bitdepth=False):
        self.backend = backend
        self.width = width
        self.height = height
        self.device = device
        self.gpu_id = gpu_id
        self.hdr_mode = hdr_mode
        self.dtype = dtype
        self.high_bitdepth = high_bitdepth
        self.yuv10_input = False
        self.pts = None
        self._bytes = None

    def set_frame_bytes(self, chunk):
        self._bytes = chunk

    def get_frame_bytes(self):
        return self._bytes


class FakeStdout:
    """A pipe that hands out fixed-size chunks and blocks on `allow` when it runs dry."""

    def __init__(self, chunks, chunk_size, allow=None):
        self._data = b"".join(chunks)
        self._chunk_size = chunk_size
        self._pos = 0
        self._allow = allow or threading.Event()
        self.closed = False
        self.reads = 0

    def read(self, size):
        self.reads += 1
        if self.closed:
            raise ValueError("read of closed file")
        if self._pos >= len(self._data) or size != self._chunk_size:
            self._allow.wait(timeout=5.0)
            return b""
        end = min(self._pos + size, len(self._data))
        out = self._data[self._pos:end]
        self._pos = end
        return out

    def close(self):
        self.closed = True
        self._allow.set()


class FakeStderr:
    def __init__(self, lines=()):
        self._lines = [line.encode("utf-8") for line in lines]
        self.closed = False

    def readline(self):
        return self._lines.pop(0) if self._lines else b""

    def close(self):
        self.closed = True


class FakeChild:
    """Fake ffmpeg child with an observable lifecycle and a registry for leak checks."""

    registry: list["FakeChild"] = []

    def __init__(self, chunks, chunk_size, pts=(), allow=None, exit_code=0):
        self.stdout = FakeStdout(chunks, chunk_size, allow)
        self.stderr = FakeStderr(
            [f"[Parsed_showinfo_0 @ x] n:{i} pts_time:{t:.6f}\n" for i, t in enumerate(pts)]
        )
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.waited = False
        self._exit_code = exit_code
        self._lock = threading.Lock()
        FakeChild.registry.append(self)

    def poll(self):
        with self._lock:
            if self.returncode is not None:
                return self.returncode
            total = len(self.stdout._data)
            # Exit only once every chunk has been read and the reader saw EOF.
            if self.stdout._pos >= total and self.stdout.reads > total // self.stdout._chunk_size:
                self.returncode = self._exit_code
            return self.returncode

    def terminate(self):
        self.terminated = True
        with self._lock:
            if self.returncode is None:
                self.returncode = -15
        self.stdout._allow.set()

    def kill(self):
        self.killed = True
        with self._lock:
            if self.returncode is None:
                self.returncode = -9
        self.stdout._allow.set()

    def wait(self, timeout=None):
        self.waited = True
        if self.returncode is None:
            self.kill()
        return self.returncode


@pytest.fixture(autouse=True)
def _clean_registry():
    FakeChild.registry.clear()
    yield
    for child in FakeChild.registry:
        child.stdout._allow.set()
        try:
            child.stdout.close()
        except Exception:
            pass
        try:
            child.kill()
        except Exception:
            pass
    FakeChild.registry.clear()


@pytest.fixture()
def fake_reader_env(monkeypatch):
    """Patch FFmpegRead's external edges: fake Frame, fake child, non-exiting guard."""
    monkeypatch.setattr(ffmpeg_read, "Frame", FakeFrame)
    monkeypatch.setattr(
        ffmpeg_read, "subprocess_popen_without_terminal",
        lambda *a, **kw: FakeChild.registry[-1],
    )
    guard_calls = []

    def fake_guard(job, *, path="", exit_process=None):
        guard_calls.append(path)
        return job()

    monkeypatch.setattr(util, "guard_render_thread", fake_guard)
    monkeypatch.setattr(ffmpeg_read, "log", lambda *a, **kw: None)
    return guard_calls


def _make_reader(chunks, chunk_size, pts=(), allow=None, stamp_pts=False, quiet=True):
    FakeChild(chunks, chunk_size, pts=pts, allow=allow)
    return ffmpeg_read.FFmpegRead(
        inputFile="fake.mkv", width=2, height=2, start_time=None, end_time=None,
        borderX=0, borderY=0, hdr_mode=False, backend="pytorch", device="cuda",
        gpu_id=0, dtype="float16", color_space=None, color_primaries=None,
        color_transfer=None, color_range=None, input_pixel_format=None,
        ffmpeg_path="fake-ffmpeg", stamp_pts=stamp_pts, quiet=quiet,
    )


def test_reader_start_is_non_blocking_and_drains_a_full_pipe_during_setup(fake_reader_env):
    """start_reader_thread() returns at once; the daemon thread drains the pipe while setup runs."""
    chunks = [bytes([i]) * 12 for i in range(1, 4)]
    allow = threading.Event()
    reader = _make_reader(chunks, 12, allow=allow)
    thread = reader.start_reader_thread()
    try:
        assert thread.daemon is True
        assert thread.name == "reader"
        assert fake_reader_env == ["FFmpegRead.read_frames_into_queue"]
        # The child's stdout is gated, so the reader thread is blocked in read();
        # construction/start itself did NOT wait for the pipe to fill or drain.
        assert thread.is_alive()
        assert not allow.is_set()
        allow.set()
        seen = [reader.get() for _ in range(3)]
        assert [f.get_frame_bytes() for f in seen] == chunks
        assert reader.get() is None
    finally:
        reader.close()


def test_prefetched_frames_keep_source_order_first_bytes_and_pts(fake_reader_env):
    """Three distinct frames with PTS arrive in source order, first frame/PTS unchanged."""
    chunks = [bytes([10 + i]) * 12 for i in range(3)]
    pts = (0.041000, 0.082000, 0.123000)
    reader = _make_reader(chunks, 12, pts=pts, stamp_pts=True)
    reader.start_reader_thread()
    try:
        frames = [reader.get() for _ in range(3)]
        assert [f.get_frame_bytes() for f in frames] == chunks
        assert [f.pts for f in frames] == list(pts)
        assert reader.get() is None
        assert reader._take_pts() is None
    finally:
        reader.close()


def test_reader_close_reaps_fake_child_and_joins_thread(fake_reader_env):
    """Close is idempotent, ends the child and joins the daemon thread without a guard exit."""
    allow = threading.Event()
    reader = _make_reader([], 12, allow=allow)
    thread = reader.start_reader_thread()
    reader.close()
    reader.close()
    assert not thread.is_alive()
    child = FakeChild.registry[0]
    assert child.stdout.closed
    assert child.returncode is not None
    assert child.waited
    assert fake_reader_env == ["FFmpegRead.read_frames_into_queue"]


# -- Render.__init__ orchestration with fake I/O and fake engines -------------------------------


class FakeStatusChannel:
    def __init__(self, *a, **kw):
        self.attached = True
        self.writes = []

    def set(self, **changes):
        self.writes.append(changes)
        return True


class FakeInfo:
    totalOutputFrames = 100

    def __init__(self, **kw):
        self.kw = kw
        self.begin_called = False

    def begin_rendering(self):
        self.begin_called = True

    def get_is_paused(self):
        return False

    def stopWriting(self):
        pass

    def writeOutInformation(self):
        pass

    def remaining_seconds(self, frames):
        return 0.0


class FakeEncoder:
    def __init__(self, *a, **kw):
        self.tag = kw.get("type", "video")

    def getPresetTag(self):
        return "libx264"

    def getPreset(self):
        return "libx264"


class FakeThread:
    """Record thread construction/start without running real render/writer loops."""

    started = []

    def __init__(self, target=None, args=(), kwargs=None, name=None, daemon=None):
        self.target = target
        self.args = args
        self.kwargs = kwargs or {}
        self.name = name
        self.daemon = bool(daemon)

    def start(self):
        self.started.append(self)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


@pytest.fixture()
def fake_render_env(monkeypatch):
    """Drive `Render.__init__` with pure fakes; returns an event log and fake objects."""
    FakeThread.started.clear()
    events = []
    logs = []
    children = []

    def log(message, *a, **kw):
        logs.append(str(message))

    class ProbeInfo:
        def __init__(self, **kw):
            pass

        @property
        def is_valid_video(self):
            return True

        def get_width_x_height(self):
            return (2, 2)

        def get_pixel_format(self):
            return "yuv420p"

        def frame_count(self):
            class Count(int):
                measured = "container"
            return Count(3)

        def get_fps(self):
            return 25.0

        def get_color_space(self):
            return "bt709"

        def get_color_primaries(self):
            return "bt709"

        def get_color_transfer(self):
            return "bt709"

        def get_color_range(self):
            return "tv"

        def get_bit_depth(self):
            return 8

    class DetectBorders:
        def __init__(self, **kw):
            pass

        def getBorders(self):
            return (2, 2, 0, 0)

    monkeypatch.setattr(rv, "OpenCVInfo", ProbeInfo)
    monkeypatch.setattr(rv, "BorderDetect", DetectBorders)
    monkeypatch.setattr(rv, "EncoderSettings", FakeEncoder)
    monkeypatch.setattr(rv, "StatusChannel", FakeStatusChannel)
    monkeypatch.setattr(rv, "InformationWriteOut", FakeInfo)
    monkeypatch.setattr(rv, "log", log)
    monkeypatch.setattr(rv, "report_borders", lambda *a, **kw: events.append("borders"))
    monkeypatch.setattr(rv, "engine_code", lambda backend: 1)
    monkeypatch.setattr(rv, "process_uptime", lambda: 1.0)
    monkeypatch.setattr(rv, "Thread", FakeThread)
    monkeypatch.setattr(rv, "guard_render_thread", lambda job, **kw: job())
    monkeypatch.setattr(rv, "resolve_pipe_pixel_format", lambda *a, **kw: "yuv420p")
    monkeypatch.setattr(ffmpeg_write, "resolve_output_pixel_format", lambda *a, **kw: "yuv420p")
    monkeypatch.setattr(rv, "maybe_hot_unload_upscale", lambda *a, **kw: False)
    monkeypatch.setattr(rv, "maybe_hot_reload_upscale", lambda *a, **kw: None)
    monkeypatch.setattr(
        rv, "FrameReuseController",
        lambda *a, **kw: types.SimpleNamespace(remember_cache=lambda value: None),
    )
    monkeypatch.setenv("RVE_PACK_RING", "0")
    monkeypatch.setenv("RVE_UPLOAD_OVERLAP", "0")

    class FakeReader:
        def __init__(self, **kw):
            events.append("reader_open")
            self.kw = kw
            self.readQueue = queue.Queue(maxsize=25)
            self.closed = False
            self.child = FakeChild([b"\x01" * 12], 12)
            children.append(self.child)
            self.readProcess = self.child
            self._reader_thread = None

        def start_reader_thread(self):
            events.append("reader_thread_start")
            self._reader_thread = FakeThread(name="reader", daemon=True)
            self._reader_thread.start()
            return self._reader_thread

        def get(self):
            return self.readQueue.get()

        def close(self):
            events.append("reader_close")
            self.closed = True
            self.child.stdout.close()
            self.child.terminate()
            self.child.wait(timeout=1.0)

    class FakeWriter:
        def __init__(self, **kw):
            events.append("writer_open")
            self.kw = kw
            self.writeQueue = queue.Queue(maxsize=25)
            self._run = False

        def write_out_frames(self):
            self._run = True

        def onErroredExit(self):
            pass

    monkeypatch.setattr(rv, "FFmpegRead", FakeReader)
    monkeypatch.setattr(rv, "FFmpegWrite", FakeWriter)
    monkeypatch.setattr(ffmpeg_read, "Frame", FakeFrame)
    monkeypatch.setattr(
        ffmpeg_read, "subprocess_popen_without_terminal",
        lambda *a, **kw: FakeChild.registry[-1],
    )
    return types.SimpleNamespace(events=events, logs=logs, children=children)


def _init_render(env, monkeypatch, *, fail_setup=False, override_upscale_scale=None):
    status_writes = []

    class TrackingStatus(FakeStatusChannel):
        def set(self, **changes):
            if "phase" in changes:
                status_writes.append(changes["phase"])
            return super().set(**changes)

    monkeypatch.setattr(rv, "StatusChannel", TrackingStatus)

    def setupUpscale(self):
        env.events.append("model_setup")
        if fail_setup:
            raise RuntimeError("fake engine failure")
        self.upscaleTimes = 2
        self.modelScale = 2
        self.upscaleModel = "fake.pth"
        self.upscaleOption = types.SimpleNamespace()

    monkeypatch.setattr(rv.Render, "setupUpscale", setupUpscale)
    kwargs = dict(
        inputFile="fake.mkv", outputFile="fake-out.mkv", backend="pytorch",
        upscaleModel="fake.pth", status_state_id="fake-status",
        temporal_reuse=False, override_upscale_scale=override_upscale_scale,
    )
    return rv.Render(**kwargs), status_writes


def test_reader_is_built_and_started_before_model_setup_and_writer(fake_render_env, monkeypatch):
    env = fake_render_env
    render, status_writes = _init_render(env, monkeypatch)
    assert env.events == [
        "borders", "reader_open", "reader_thread_start", "model_setup", "writer_open",
    ]
    lines = env.logs
    probe = next(i for i, line in enumerate(lines) if line.startswith("phase: video probe "))
    reader = next(i for i, line in enumerate(lines) if line.startswith("phase: reader open "))
    model = next(i for i, line in enumerate(lines) if line.startswith("phase: model load upscale "))
    writer = next(i for i, line in enumerate(lines) if line.startswith("phase: writer/encoder init "))
    backend = next(i for i, line in enumerate(lines) if line.startswith("phase: backend init "))
    assert probe < reader < model < writer < backend
    for mark in ("phase: video probe", "phase: reader open", "phase: model load upscale",
                 "phase: writer/encoder init", "phase: backend init"):
        line = next(line for line in lines if line.startswith(mark + " "))
        assert re.search(r"\d+ ms\b", line), line
    assert status_writes == [
        PHASE_PREPARING, PHASE_BUILDING_ENGINE, PHASE_PREPARING,
    ]
    # The reader thread was started early and is the same thread recorded on the instance.
    assert render.ffmpegReadThread.name == "reader"
    assert render.ffmpegReadThread.daemon is True
    assert render.ffmpegReadThread in FakeThread.started
    # Writer stays after model setup and receives the model's upscaleTimes.
    assert render.writeBuffer.kw["upscaleTimes"] == 2
    # The first-frame startup marker is still emitted by the render loop path.
    assert render._phases.first("first-frame") is True


def test_model_error_closes_reader_kills_child_and_sets_failed_phase(fake_render_env, monkeypatch):
    env = fake_render_env
    with pytest.raises(RuntimeError, match="fake engine failure"):
        _init_render(env, monkeypatch, fail_setup=True)
    assert env.events == [
        "borders", "reader_open", "reader_thread_start", "model_setup", "reader_close",
    ]
    assert any(line.startswith("phase: failed: RuntimeError: fake engine failure") for line in env.logs)
    child = env.children[0]
    assert child.returncode is not None
    assert child.stdout.closed
    assert child.waited
    assert not hasattr(rv.Render, "writeBuffer")


def test_render_exception_reaps_early_reader_and_writes_failed_status(fake_render_env, monkeypatch):
    env = fake_render_env
    render, status_writes = _init_render(env, monkeypatch)
    # Fake the render loop failing before the first frame, as `render()` wraps it.
    def boom():
        raise ValueError("early cancel")

    monkeypatch.setattr(render, "_render_loop", boom)
    with pytest.raises(ValueError, match="early cancel"):
        render.render()
    assert "reader_close" in env.events
    assert status_writes[-1] == PHASE_FAILED
    assert any("phase: failed: ValueError: early cancel" in line for line in env.logs)
    assert env.children[0].returncode is not None


def test_writer_stays_after_model_setup_even_with_override_scale(fake_render_env, monkeypatch):
    env = fake_render_env
    render, _ = _init_render(env, monkeypatch)
    assert env.events.index("writer_open") > env.events.index("model_setup")
    assert render.writeBuffer.kw["upscaleTimes"] == 2
    assert render.informationHandler.kw["outputWidth"] == 4
    assert render.informationHandler.kw["outputHeight"] == 4

    # With an override the writer is still after model setup (narrowed W4 scope) and
    # receives the overridden scale in its args as before.
    env.events.clear()
    override, _ = _init_render(
        env, monkeypatch, override_upscale_scale=3,
    )
    assert env.events == [
        "borders", "reader_open", "reader_thread_start", "model_setup", "writer_open",
    ]
    assert override.writeBuffer.kw["upscaleTimes"] == 3
    assert override.informationHandler.kw["outputWidth"] == 6
    assert override.informationHandler.kw["outputHeight"] == 6
