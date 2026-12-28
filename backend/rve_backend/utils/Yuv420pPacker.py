"""Pure-NumPy RGB24 -> packed planar yuv420p (8-bit) packer.

Standalone, torch-free counterpart of ``TorchUtils.tensor_to_yuv420p`` for
non-torch frames. The colour maths mirror the torch packer exactly::

    Y  = kr*R + kg*G + kb*B
    Cb = (B - Y) * 0.5 / (1 - kb)
    Cr = (R - Y) * 0.5 / (1 - kr)
    Yq = round(Y * 219 + 16), clamped to 16..235
    Uq = round(Cb * 224 + 128), clamped to 16..240
    Vq = round(Cr * 224 + 128), clamped to 16..240

Chroma is the 2x2 average of the per-pixel Cb/Cr planes (``avg_pool2d`` in
``tensor_to_yuv420p``), and an odd width/height is replicate-padded by one row
or column before averaging (matching torch's ``mode="replicate"`` pad), so the
chroma planes have shape ``ceil(height/2) x ceil(width/2)`` and the output is
``Y`` (``height*width`` bytes), then ``U``, then ``V``.

The torch packer computes in float16; this module computes in float32 (closer
to the exact formula) and uses round-half-to-even via ``np.rint``, matching
``torch.round``. Against the fp16 torch reference the channel delta is expected
to stay within 1 level (rounding-boundary flips only), and is exact for the
integer reference vectors where the arithmetic order allows.

No torch, Qt or PySide import at module level: the packer is importable and
unit-testable on a NumPy-only interpreter.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: Default luma coefficients (BT.709) used when ``coeffs`` is not passed.
DEFAULT_COEFFS: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)

__all__ = ["DEFAULT_COEFFS", "pack_rgb24_to_yuv420p"]


def _positive_dimension(value: Any, name: str) -> int:
    """Validate a positive integral frame dimension (bool is not a dimension)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"pack_rgb24_to_yuv420p: {name} must be a positive integer, got {value!r}"
        )
    result = int(value)
    if result <= 0:
        raise ValueError(
            f"pack_rgb24_to_yuv420p: {name} must be positive, got {result}"
        )
    return result


def _normalise_coeffs(coeffs: Any) -> tuple[float, float, float]:
    """Validate ``(kr, kg, kb)`` luma coefficients for the limited-range maths."""
    if isinstance(coeffs, (str, bytes)) or not hasattr(coeffs, "__len__"):
        raise ValueError(
            f"pack_rgb24_to_yuv420p: coeffs must be a (kr, kg, kb) triple, got {coeffs!r}"
        )
    values = tuple(coeffs)
    if len(values) != 3:
        raise ValueError(
            f"pack_rgb24_to_yuv420p: coeffs must have 3 entries (kr, kg, kb), got {values!r}"
        )
    try:
        kr, kg, kb = (float(component) for component in values)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"pack_rgb24_to_yuv420p: coeffs must be 3 numbers (kr, kg, kb), got {values!r}"
        ) from error
    if not (math.isfinite(kr) and math.isfinite(kg) and math.isfinite(kb)):
        raise ValueError(
            f"pack_rgb24_to_yuv420p: coeffs must be finite, got {(kr, kg, kb)!r}"
        )
    if not (0.0 <= kr < 1.0 and 0.0 <= kg <= 1.0 and 0.0 <= kb < 1.0):
        raise ValueError(
            f"pack_rgb24_to_yuv420p: coeffs must satisfy 0 <= kr, kb < 1 and 0 <= kg <= 1 "
            f"(their denominators 1-kr and 1-kb must be positive), got {(kr, kg, kb)!r}"
        )
    return kr, kg, kb


def _rgb_pixels(rgb: Any, width: int, height: int) -> np.ndarray:
    """Validate the RGB24 input against the declared geometry -> ``(H, W, 3)`` uint8."""
    expected = width * height * 3
    geometry = f"declared {width}x{height} RGB24 ({expected} bytes)"
    if isinstance(rgb, np.ndarray):
        if rgb.dtype != np.uint8:
            raise ValueError(
                f"pack_rgb24_to_yuv420p: {geometry} requires a uint8 array, "
                f"got dtype {rgb.dtype} and shape {tuple(rgb.shape)}"
            )
        if rgb.ndim == 3:
            if rgb.shape != (height, width, 3):
                raise ValueError(
                    f"pack_rgb24_to_yuv420p: {geometry} expects HWC shape "
                    f"({height}, {width}, 3), got shape {tuple(rgb.shape)}"
                )
            return np.ascontiguousarray(rgb)
        if rgb.ndim == 1:
            if rgb.shape[0] != expected:
                raise ValueError(
                    f"pack_rgb24_to_yuv420p: {geometry} expects a flat 1-D array of "
                    f"{expected} uint8 samples, got shape {tuple(rgb.shape)} "
                    f"({rgb.size} samples)"
                )
            if not rgb.flags["C_CONTIGUOUS"]:
                raise ValueError(
                    f"pack_rgb24_to_yuv420p: {geometry} expects a C-contiguous 1-D array, "
                    f"got a non-contiguous view with shape {tuple(rgb.shape)} strides {rgb.strides}"
                )
            return rgb.reshape(height, width, 3)
        raise ValueError(
            f"pack_rgb24_to_yuv420p: {geometry} expects an HWC uint8 array of shape "
            f"({height}, {width}, 3) or a flat 1-D array of {expected} samples, "
            f"got a {rgb.ndim}-D array of shape {tuple(rgb.shape)}"
        )
    if isinstance(rgb, (bytes, bytearray, memoryview)):
        view = memoryview(rgb)
        if view.nbytes != expected:
            raise ValueError(
                f"pack_rgb24_to_yuv420p: {geometry} expects {expected} bytes, "
                f"got {view.nbytes} bytes from {type(rgb).__name__}"
            )
        if not view.c_contiguous:
            raise ValueError(
                f"pack_rgb24_to_yuv420p: {geometry} expects a C-contiguous buffer, "
                f"got a non-contiguous {type(rgb).__name__} of {view.nbytes} bytes"
            )
        try:
            byte_view = view if view.format == "B" else view.cast("B")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"pack_rgb24_to_yuv420p: {geometry} expects a byte-addressed buffer, "
                f"got a {type(rgb).__name__} with format {view.format!r}"
            ) from error
        raw = np.frombuffer(byte_view, dtype=np.uint8)
        return raw.reshape(height, width, 3)
    raise TypeError(
        f"pack_rgb24_to_yuv420p: {geometry} expects bytes, bytearray, memoryview or a "
        f"uint8 numpy array, got {type(rgb).__name__}"
    )


def pack_rgb24_to_yuv420p(
    rgb: Any,
    width: int,
    height: int,
    *,
    coeffs: tuple[float, float, float] = DEFAULT_COEFFS,
) -> bytes:
    """Pack RGB24 pixels into packed planar 8-bit ``yuv420p`` (limited range).

    ``rgb`` is ``bytes``/``bytearray``/``memoryview``, a uint8 ``(height, width, 3)``
    array, or a C-contiguous flat uint8 array of ``width*height*3`` samples. Any
    size, shape or dtype disagreement raises a ``ValueError`` naming the declared
    geometry. ``coeffs`` is the ``(kr, kg, kb)`` luma triple (default BT.709).

    Returns immutable ``bytes`` in the ffmpeg ``yuv420p`` order: ``Y`` (``H*W``
    bytes), then ``U`` and ``V`` (``ceil(H/2)*ceil(W/2)`` bytes each).
    """
    width = _positive_dimension(width, "width")
    height = _positive_dimension(height, "height")
    kr, kg, kb = _normalise_coeffs(coeffs)
    pixels = _rgb_pixels(rgb, width, height)

    chroma_height = (height + 1) // 2
    chroma_width = (width + 1) // 2

    # Per-channel float32 planes in 0..1 (the torch packer's input domain);
    # no full-frame float copy of the interleaved array.
    scale = np.float32(1.0 / 255.0)
    r = pixels[..., 0].astype(np.float32) * scale
    g = pixels[..., 1].astype(np.float32) * scale
    b = pixels[..., 2].astype(np.float32) * scale

    y = (
        np.float32(kr) * r
        + np.float32(kg) * g
        + np.float32(kb) * b
    )
    cb = (b - y) * np.float32(0.5 / (1.0 - kb))
    cr = (r - y) * np.float32(0.5 / (1.0 - kr))

    # Odd sizes: replicate the last row/column before the 2x2 chroma average,
    # exactly like torch's functional.pad(..., mode="replicate") in the packer.
    pad_height, pad_width = height % 2, width % 2
    if pad_height or pad_width:
        padding = ((0, pad_height), (0, pad_width))
        cb = np.pad(cb, padding, mode="edge")
        cr = np.pad(cr, padding, mode="edge")

    cb = cb.reshape(chroma_height, 2, chroma_width, 2).sum(axis=(1, 3)) * np.float32(0.25)
    cr = cr.reshape(chroma_height, 2, chroma_width, 2).sum(axis=(1, 3)) * np.float32(0.25)

    # round-half-to-even (torch.round / np.rint), then limited-range clamp.
    yq = np.rint(y * np.float32(219.0) + np.float32(16.0)).clip(16.0, 235.0).astype(np.uint8)
    uq = np.rint(cb * np.float32(224.0) + np.float32(128.0)).clip(16.0, 240.0).astype(np.uint8)
    vq = np.rint(cr * np.float32(224.0) + np.float32(128.0)).clip(16.0, 240.0).astype(np.uint8)

    luma_samples = height * width
    chroma_samples = chroma_height * chroma_width
    out = np.empty(luma_samples + 2 * chroma_samples, dtype=np.uint8)
    out[:luma_samples] = yq.reshape(-1)
    out[luma_samples:luma_samples + chroma_samples] = uq.reshape(-1)
    out[luma_samples + chroma_samples:] = vq.reshape(-1)
    return out.tobytes()
