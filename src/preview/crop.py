"""The crop rectangle both halves of the compare need, in the one place they can share.

The backend prints one ``BORDERS w=.. h=.. x=.. y=..`` line per render and the front end keeps that box with the
job; the compare's decoder then crops the source picture to it so the two halves are framed alike. The parser
(`parse_borders_line`) and this geometry rule used to live in `src/ui/tabs/ProcessTab.py`. The parser stays there - it
is the page's render-log reader - but this function is pure arithmetic over a box and was imported by
`use_cases/transport.py`, which is a preview use case reaching up into the page for it.

Pure on purpose: no Qt; the plane crop imports only the frame layout table. The box is the backend's
order, the answer is a `QImage.copy` rectangle.
"""

from __future__ import annotations

__all__ = ["crop_planes", "crop_region"]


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


def crop_planes(planes, strides, width: int, height: int,
                region: tuple[int, int, int, int] | None,
                pixel_format: str = "yuv420p10le"):
    """Crop planar planes to ``region`` (``x, y, w, h`` in LUMA pixels).

    Returns ``(planes, strides, width, height)`` with tight row strides in BYTES and the SAME format's
    layout: luma is exactly ``w x h``; each chroma plane is the format's chroma grid for that result,
    ``ceil(w/hsub) x ceil(h/vsub)`` (4:2:0 halves both axes, 4:2:2 halves width only, 4:4:4 keeps the
    full size). Coordinates are mapped with the format's sampling box: luma starts at ``(x, y)``,
    chroma at ``(floor(x/hsub), floor(y/vsub))``. For an odd origin the chroma grid therefore keeps
    the sample covering the first luma column/row (a half-luma-pixel siting difference, never a
    shifted or mis-sized plane); for aligned origins the crop is sample-for-sample identical to the
    QImage rectangle. Odd destination sizes stay legal: the shader's chroma phase is the same one the
    uncropped odd picture used. ``region=None`` passes the planes through unchanged (no copy).

    Pure Python (no numpy/Qt): the crop copies whole rows by slicing the caller's bytes/memoryviews,
    so the result OWNS its pixels and can outlive the decoder buffer the input viewed.
    """
    from .transport.frames import PLANAR_FORMATS, planar_depth, planar_layout, plane_sizes

    planes = tuple(planes)
    strides = tuple(int(stride) for stride in strides)
    width, height = int(width), int(height)
    if pixel_format not in PLANAR_FORMATS:
        raise ValueError(f"crop_planes handles planar formats only, got {pixel_format!r}")
    if len(planes) != 3 or len(strides) != 3:
        raise ValueError("crop_planes needs three planes and three strides (Y, U, V)")
    if region is None:
        return planes, strides, width, height
    x, y, w, h = (int(value) for value in region)
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(f"crop region {region!r} does not fit a {width}x{height} picture")
    hsub, vsub, _depth, _shift = planar_layout(pixel_format)
    sample_bytes = 2 if planar_depth(pixel_format) > 8 else 1
    _, (chroma_w, chroma_h) = plane_sizes(pixel_format, width, height)

    def _copy(src, stride: int, src_x: int, src_y: int, out_w: int, out_h: int) -> memoryview:
        view = memoryview(src)
        start = src_x * sample_bytes
        row_bytes = out_w * sample_bytes
        needed = (src_y + out_h - 1) * stride + start + row_bytes if out_h else 0
        if len(view) < needed:
            raise ValueError("plane buffer is shorter than its strides and geometry claim")
        rows = [bytes(view[row * stride + start:row * stride + start + row_bytes])
                for row in range(src_y, src_y + out_h)]
        return memoryview(b"".join(rows))

    luma = _copy(planes[0], strides[0], x, y, w, h)
    chroma_x, chroma_y = x // hsub, y // vsub
    out_chroma_w = (w + hsub - 1) // hsub
    out_chroma_h = (h + vsub - 1) // vsub
    if chroma_x + out_chroma_w > chroma_w or chroma_y + out_chroma_h > chroma_h:
        raise ValueError(f"chroma crop after floor-alignment exceeds the source's {chroma_w}x{chroma_h} plane")
    u = _copy(planes[1], strides[1], chroma_x, chroma_y, out_chroma_w, out_chroma_h)
    v = _copy(planes[2], strides[2], chroma_x, chroma_y, out_chroma_w, out_chroma_h)
    luma_stride = w * sample_bytes
    chroma_stride = out_chroma_w * sample_bytes
    return (luma, u, v), (luma_stride, chroma_stride, chroma_stride), w, h
