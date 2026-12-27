"""The off-process planar-to-RGB24 helper (`rgb_helper` + `rgb_worker`) and its graceful fallback.

The helper targets a free-threaded Python 3.15 interpreter: PySide6 is still GIL-only, so the Qt app
cannot move to that interpreter, while `frames._planar_rgb24` - the compare source's per-frame conversion - is
the code that starved on the GIL. No free-threaded 3.15 helper interpreter is provisioned in this cycle, so the
live helper-path conversion expectation is retired; what is pinned here is the wire/stride format, the fake-Popen
startup contract, reset, and the disabled/missing helper leaving the in-process path working unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

np = pytest.importorskip("numpy")

from src.preview.transport import frames as F  # noqa: E402
from src.preview.transport import rgb_helper  # noqa: E402


class _Plane(bytes):
    def __new__(cls, data: bytes, line_size: int):
        self = super().__new__(cls, data)
        self.line_size = int(line_size)
        return self


class _Fmt:
    name = "yuv420p10le"


class _Frame:
    format = _Fmt()

    def __init__(self, width: int, height: int, *, seed: int = 0, pad_rows: int = 0):
        rng = np.random.default_rng(seed)
        y = rng.integers(64, 941, size=(height, width), dtype=np.uint16)
        cb = rng.integers(64, 961, size=(height // 2, width // 2), dtype=np.uint16)
        cr = rng.integers(64, 961, size=(height // 2, width // 2), dtype=np.uint16)
        self.width, self.height = width, height
        planes = []
        for plane in (y, cb, cr):
            raw = plane.tobytes()
            if pad_rows:
                row = raw[:2 * plane.shape[1]]
                raw = b"".join(row + b"\x00" * pad_rows for _ in range(plane.shape[0]))
            planes.append(_Plane(raw, 2 * plane.shape[1] + pad_rows))
        self.planes = planes


def test_a_padded_plane_stride_is_repacked_for_the_wire():
    """swscale-padded rows are repacked tightly: the worker reads tightly packed planes at the format's depth."""
    frame = _Frame(16, 8, pad_rows=8)
    views = rgb_helper._plane_views(frame, (2, 2, 10, 0))
    assert views is not None and len(views) == 3
    assert len(views[0]) == 16 * 8 * 2
    assert len(views[1]) == 8 * 4 * 2
    assert bytes(views[0][:4]) == frame.planes[0][:4], "the first pixel survives the repack"


def test_a_disabled_helper_leaves_the_in_process_path_working(monkeypatch):
    frame = _Frame(32, 24)
    monkeypatch.setattr(rgb_helper, "_enabled", lambda: False)
    rgb_helper.reset()
    try:
        assert rgb_helper.converted(frame, "yuv420p10le", (2, 2, 10, 0), "bt709", "tv") is None
        expected = F._planar_rgb24(frame, "yuv420p10le", (2, 2, 10, 0), "bt709", "tv")
        assert F.rgb24_buffer(frame, "bt709", "tv") == expected
    finally:
        rgb_helper.reset()


def test_reset_forgets_the_helper_and_its_windows():
    rgb_helper.reset()
    _ = rgb_helper.converted(_Frame(16, 8), "yuv420p10le", (2, 2, 10, 0), "bt709", "tv")
    had_proc = rgb_helper._STATE["proc"] is not None
    rgb_helper.reset()
    assert rgb_helper._STATE["proc"] is None
    if had_proc:
        assert rgb_helper._STATE["io"] is None and rgb_helper._STATE["out"] is None


def _fake_helper_start(monkeypatch, tmp_path):
    """Drive `_start` with a fake Popen; no real Python helper process is spawned."""
    calls = []

    class FakeProc:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            self.stdin = None
            self.stdout = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    worker = tmp_path / "rgb_worker.py"
    worker.write_text("# fake worker\n", encoding="utf-8")
    python = tmp_path / "py315t"
    python.write_text("# fake interpreter\n", encoding="utf-8")
    monkeypatch.setattr(rgb_helper, "_worker_path", lambda: str(worker))
    monkeypatch.setattr(rgb_helper, "_candidates", lambda: [str(python)])
    monkeypatch.setattr(rgb_helper, "_read_message", lambda proc, timeout: {"ready": True, "gil": True})
    monkeypatch.setattr(rgb_helper.subprocess, "Popen", FakeProc)
    return calls, python


def test_start_sanitizes_env_when_frozen(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", "/opt/rve/_internal", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rve/_internal:/usr/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    calls, python = _fake_helper_start(monkeypatch, tmp_path)
    monkeypatch.setenv("RVE_RGB_HELPER_PYTHON", str(python))
    rgb_helper.reset()
    try:
        assert rgb_helper._start() is not None
    finally:
        rgb_helper.reset()
    assert len(calls) == 1
    (_args, kwargs), = calls
    assert kwargs["env"] is not None
    assert kwargs["env"]["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in kwargs["env"]
    assert kwargs["env"]["RVE_RGB_HELPER_PYTHON"] == str(python)


def test_start_keeps_inherited_env_when_not_frozen(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rve/_internal:/usr/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    calls, _python = _fake_helper_start(monkeypatch, tmp_path)
    rgb_helper.reset()
    try:
        assert rgb_helper._start() is not None
    finally:
        rgb_helper.reset()
    assert len(calls) == 1
    (_args, kwargs), = calls
    assert kwargs["env"] is None
