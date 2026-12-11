"""The crop rectangle both halves of the compare need, in the one place they can share.

The backend prints one ``BORDERS w=.. h=.. x=.. y=..`` line per render and the front end keeps that box with the
job; the compare's decoder then crops the source picture to it so the two halves are framed alike. The parser
(`parse_borders_line`) and this geometry rule used to live in `src/ui/tabs/ProcessTab.py`. The parser stays there - it
is the page's render-log reader - but this function is pure arithmetic over a box and was imported by
`use_cases/transport.py`, which is a preview use case reaching up into the page for it.

Pure on purpose: no Qt, no imports. The box is the backend's order, the answer is a `QImage.copy` rectangle.
"""

from __future__ import annotations

__all__ = ["crop_region"]


def crop_region(box, source_width: int, source_height: int) -> tuple[int, int, int, int] | None:
    """``(x, y, w, h)`` for a QImage crop of a ``source_width``x``source_height`` frame, or ``None``.

    ``box`` is the backend's order (``w, h, x, y``); the answer is QImage's (``x, y, w, h``). A box whose
    rectangle runs off the source (a stale ``.crop.json`` from another resolution, a scaled preview) is
    refused as a whole: a partially sampled source would show a picture shifted against the render, which
    reads as a render bug rather than as a stale box.
    """
    if box is None or len(tuple(box)) != 4:
        return None
    width, height, x, y = (int(value) for value in box)
    if width <= 0 or height <= 0 or x < 0 or y < 0:
        return None
    if x + width > int(source_width) or y + height > int(source_height):
        return None
    return x, y, width, height
