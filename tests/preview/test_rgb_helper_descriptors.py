"""The helper's message wait must not depend on `select`'s FD_SETSIZE limit.

The full-suite process holds descriptors above 1024; `select.select` then fails on the helper's
own stdout pipe with "filedescriptor out of range" and the helper silently falls back in-process.
The helper must still answer when its pipe is opened past that boundary.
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

    def __init__(self, width: int = 32, height: int = 24, seed: int = 3):
        rng = np.random.default_rng(seed)
        y = rng.integers(64, 941, size=(height, width), dtype=np.uint16)
        cb = rng.integers(64, 961, size=(height // 2, width // 2), dtype=np.uint16)
        cr = rng.integers(64, 961, size=(height // 2, width // 2), dtype=np.uint16)
        self.width, self.height = width, height
        self.planes = [_Plane(plane.tobytes(), 2 * plane.shape[1]) for plane in (y, cb, cr)]


def _helper_possible() -> bool:
    if not rgb_helper._enabled():
        return False
    return any(candidate and os.path.exists(candidate) for candidate in rgb_helper._candidates())


def test_the_helper_answers_with_open_descriptors_past_select_limit():
    if not _helper_possible():
        pytest.skip("no free-threaded Python 3.15 helper interpreter on this host")
    opened = []
    rgb_helper.reset()
    try:
        # Fill the descriptor table until a freshly opened pipe is past FD_SETSIZE (1024).
        while True:
            read_fd, write_fd = os.pipe()
            opened.extend((read_fd, write_fd))
            if write_fd > 1100:
                break
        frame = _Frame()
        local = F._planar_rgb24(frame, "yuv420p10le", (2, 2, 10, 0), "bt709", "tv")
        shared = rgb_helper.converted(frame, "yuv420p10le", (2, 2, 10, 0), "bt709", "tv")
        assert rgb_helper._STATE["error"] is None, rgb_helper._STATE["error"]
        assert rgb_helper._STATE["calls"] == 1, "the helper did not answer this conversion"
        assert shared == local
    finally:
        for fd in opened:
            try:
                os.close(fd)
            except OSError:
                pass
        rgb_helper.reset()
