"""One bit-depth rule: the NAME decides it, and the app and the backend answer the same depth.

`FFMpegInfoWrapper.get_bit_depth` used to answer `10 if "p10le" in text else 8`, so `p010le` (the
name a hardware encoder writes), `yuv420p12le` and `rgb48le` read 8 while the GUI's
`source_bit_depth` said 10/12/16 for the same file - and the renderer's pipe decision, which reads
the backend answer, quantised those sources through an 8-bit pipe (measured 2026-12-09).

The rule now lives once, in `backend/rve_backend/utils/pixel_depth.py`, and `src/video_probe.py` imports it
(the backend runs with `backend/` as `src`, so the direction is app -> backend). The wrapper is a
one-line delegation to that rule; its module imports cv2, which the portable harness interpreter does
not carry, so the wiring is pinned as source text and the depth answers are asserted on the rule.
"""

from __future__ import annotations

from pathlib import Path

from backend.rve_backend.utils.pixel_depth import source_bit_depth as backend_depth
from src.media.video_probe import source_bit_depth as gui_depth

REPO = Path(__file__).resolve().parents[2]

#: The names the encoder probe actually prints, and the depth each one means.
NAMES = (
    ("yuv420p", 8),
    ("yuv420p10le", 10),
    ("p010le", 10),       # hardware P010: no `p10le` substring, the old test read it as 8
    ("yuv420p12le", 12),
    ("rgb48le", 16),
)


def test_every_format_name_answers_its_own_depth():
    for name, depth in NAMES:
        assert backend_depth(name) == depth, f"{name} carries {depth} bit"


def test_a_layout_and_a_missing_name_stay_8_bit():
    assert backend_depth("nv12") == 8, "the digits in `nv12` are a layout, not a depth"
    assert backend_depth(None) == 8, "an unreadable file is not a 10-bit file"
    assert backend_depth("") == 8


def test_the_gui_and_the_backend_use_the_same_rule_and_answer_the_same_depth():
    assert gui_depth is backend_depth, "one rule, imported - never a second copy"
    for name, depth in NAMES:
        assert gui_depth(name) == backend_depth(name) == depth, name


def test_the_probe_and_the_pipe_decision_read_that_one_answer():
    probe = (REPO / "backend" / "rve_backend" / "utils" / "video_info.py").read_text(encoding="utf-8")
    assert "return source_bit_depth(self.get_pixel_format())" in probe, (
        "get_bit_depth must answer the shared rule from the format name"
    )
    render = (REPO / "backend" / "rve_backend" / "render_video.py").read_text(encoding="utf-8")
    assert "videoInfo.get_bit_depth()" in render, (
        "the pipe decision must read the probe's answer, not re-derive the depth"
    )
