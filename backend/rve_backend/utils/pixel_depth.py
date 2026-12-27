"""The ONE rule that reads a bit depth out of a pixel-format NAME.

Why the rule lives in the backend and not in the app's `src/media/video_probe.py`: the renderer's pipe
decision runs here (`backend/rve_backend/render_video.py` keeps the pipeline at 16 bit for a 10-bit source),
and this tree is launched with `backend/` as `rve_backend`, so it cannot import the app's `src.video_probe`.
The direction is therefore app -> backend: `src/media/video_probe.py` imports `source_bit_depth` from this
module, and the backend never imports the app.

The name is the fact. `"p10le" in text` answered 8 for `p010le` (the name a hardware encoder writes),
`yuv420p12le` and `rgb48le`, so the renderer quantised those sources through an 8-bit pipe while the
GUI's `source_bit_depth` said 10/12/16 from the same file - one source, two depths (measured
2026-12-09). `nv12` stays 8-bit: the digits in its name are a layout, not a depth.
"""

from __future__ import annotations


def source_bit_depth(pixel_format) -> int:
    """The depth a pixel-format name carries: 16/12/10-bit names, else 8.

    The markers are `p16`/`16le`/`16be` (and the `rgb48` family), `p12`/`12le`/`12be`, then
    `p10`/`10le`/`10be`, so `p010le` (hardware P010) and `yuv420p10le` both answer 10, and
    `yuv420p12le` answers 12. A name with none of them is 8-bit, which is also what a missing name
    means: an unreadable file is not a 10-bit file.
    """
    text = str(pixel_format or "").strip().lower()
    if not text:
        return 8
    for depth in (16, 12, 10):
        if f"p{depth:02d}" in text or f"{depth}le" in text or f"{depth}be" in text:
            return depth
    if text.startswith("rgb48"):
        return 16
    return 8


__all__ = ["source_bit_depth"]
