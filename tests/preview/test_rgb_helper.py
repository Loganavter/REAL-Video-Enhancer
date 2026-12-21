"""The off-process planar-to-RGB24 helper (`rgb_helper` + `rgb_worker`) and its graceful fallback.

The helper is one function on a free-threaded Python 3.15 interpreter: PySide6 is still GIL-only, so the Qt app
cannot move to that interpreter, while `frames._planar_rgb24` - the compare source's per-frame conversion - is
exactly the code that starved on the GIL (18 ms idle, 381 ms behind a busy Python thread on the GIL build; 8 ms in
both cases on 3.15.2t). What is pinned here: the helper's answer is byte-identical to the in-process conversion, the
two shared-memory windows travel as the protocol says, and a disabled/missing helper leaves the in-process path
working unchanged.
"""

from __future__ import annotations

import os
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


def _helper_possible() -> bool:
    if not rgb_helper._enabled():
        return False
    return any(candidate and os.path.exists(candidate) for candidate in rgb_helper._candidates())


def test_the_helper_is_byte_identical_to_the_in_process_conversion():
    if not _helper_possible():
        pytest.skip("no free-threaded Python 3.15 helper interpreter on this host")
    frame = _Frame(64, 48)
    rgb_helper.reset()
    try:
        local = F._planar_rgb24(frame, "yuv420p10le", (2, 2, 10, 0), "bt709", "tv")
        shared = F.rgb24_buffer(frame, "bt709", "tv")
        assert rgb_helper._STATE["error"] is None, rgb_helper._STATE["error"]
        assert rgb_helper._STATE["calls"] == 1, "the helper did not answer this conversion"
        assert shared == local
    finally:
        rgb_helper.reset()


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
