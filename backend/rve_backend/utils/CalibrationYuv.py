"""Pure-numpy packed planar YUV -> stride-2 RGB8 decoder for reuse calibration.

The payload layout and limited-range constants mirror ``tail_int8_yuv_kernel``
(BT.709, uint8 yuv420p: Y 16..235, C 16..240 scaled by 219/224 with a 128 chroma
bias) and ``tail_int8_yuv10_kernel`` (BT.709/BT.2020, uint16 yuv420p10le: Y
64..940, C 64..960 scaled by 876/896 with a 512 chroma bias, matching
``TorchUtils.tensor_to_yuv420p10``). Each input pixel produces a 2x2 Y block and
one averaged U/V sample, so ``Y`` has ``height*width`` samples and ``U``/``V``
each have ``ceil(height/2) * ceil(width/2)``. No torch or Qt import here: the
calibration path can be unit-tested on a torch-less interpreter.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# (KR, KG, KB) for non-constant luminance, as in TorchUtils._LUMA_MATRICES.
_LUMA_MATRICES = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
}


def _positive_int(value: Any, name: str) -> int:
    """Validate a positive integral dimension or stride (bool is not a dimension)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _normalise_matrix(matrix: Any) -> str:
    if not isinstance(matrix, str):
        raise ValueError(f"matrix must be a string, got {type(matrix).__name__}")
    key = matrix.strip().lower().replace(".", "").replace("-", "").replace("_", "")
    if key not in _LUMA_MATRICES:
        raise ValueError(f"unsupported matrix {matrix!r}; expected bt709 or bt2020")
    return key


def packed_yuv_to_rgb8(
    samples: Any,
    height: int,
    width: int,
    *,
    high_bitdepth: bool = False,
    matrix: str = "bt709",
    stride: int = 2,
) -> np.ndarray:
    """Decode a flat planar yuv420p / yuv420p10le payload to NCHW uint8 RGB.

    ``samples`` is a flat 1-D uint8 (``yuv420p``) or uint16 (``yuv420p10le``)
    array, or a Python sequence of integer codes: ``Y`` (``height*width``),
    ``U`` (``ch*cw``), ``V`` (``ch*cw``), where ``ch = (height + 1) // 2`` and
    ``cw = (width + 1) // 2``. The Y plane is sampled on the stride-2 grid
    ``Y[::2, ::2]``, which has the same shape as the U/V planes and matches the
    stride-2 calibration grid of ``_calibrate_gate``'s RGB path.

    ``high_bitdepth`` must match the dtype (False for uint8, True for uint16).
    ``matrix`` accepts ``bt709`` (the only option for 8-bit) or ``bt2020``
    (10-bit). Returns shape ``(1, 3, ceil(height/2), ceil(width/2))`` and never
    mutates the input.
    """
    height = _positive_int(height, "height")
    width = _positive_int(width, "width")
    stride = _positive_int(stride, "stride")
    if stride != 2:
        raise ValueError(f"unsupported stride {stride}; the calibration grid is stride 2")
    if isinstance(high_bitdepth, (bool, np.bool_)):
        ten_bit = bool(high_bitdepth)
    else:
        raise ValueError(f"high_bitdepth must be a bool, got {high_bitdepth!r}")

    key = _normalise_matrix(matrix)
    if not ten_bit and key != "bt709":
        raise ValueError(f"8-bit yuv420p only supports bt709, got {matrix!r}")

    was_ndarray = isinstance(samples, np.ndarray)
    arr = np.asarray(samples)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"samples must be a non-empty 1-D array, got shape {tuple(arr.shape)}")
    if arr.dtype == np.uint8:
        if ten_bit:
            raise ValueError("uint8 samples require high_bitdepth=False (yuv420p)")
    elif arr.dtype == np.uint16:
        if not ten_bit:
            raise ValueError("uint16 samples require high_bitdepth=True (yuv420p10le)")
    elif was_ndarray or arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"unsupported samples dtype {arr.dtype}; expected uint8 or uint16")
    else:
        # Python sequence of int codes: infer the container width from high_bitdepth.
        if arr.dtype.kind == "i" and bool((arr < 0).any()):
            raise ValueError("samples must contain non-negative codes")
        limit = 65535 if ten_bit else 255
        if int(arr.max()) > limit:
            raise ValueError(f"samples exceed the {limit} code range for this bit depth")
        arr = arr.astype(np.uint16 if ten_bit else np.uint8)

    ch = (height + 1) // 2
    cw = (width + 1) // 2
    expected = height * width + 2 * ch * cw
    if arr.size != expected:
        raise ValueError(
            f"samples length {arr.size} does not match {height}x{width} planar YUV "
            f"(expected {expected})")

    y_plane = arr[:height * width].reshape(height, width)
    u_plane = arr[height * width:height * width + ch * cw].reshape(ch, cw)
    v_plane = arr[height * width + ch * cw:].reshape(ch, cw)

    y = y_plane[::stride, ::stride].astype(np.float64)
    cb = u_plane.astype(np.float64)
    cr = v_plane.astype(np.float64)
    if ten_bit:
        y = (y - 64.0) / 876.0
        cb = (cb - 512.0) / 896.0
        cr = (cr - 512.0) / 896.0
    else:
        y = (y - 16.0) / 219.0
        cb = (cb - 128.0) / 224.0
        cr = (cr - 128.0) / 224.0

    kr, kg, kb = _LUMA_MATRICES[key]
    r = y + 2.0 * (1.0 - kr) * cr
    b = y + 2.0 * (1.0 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    rgb = np.clip(np.stack((r, g, b), axis=0), 0.0, 1.0)
    return np.rint(rgb * 255.0).astype(np.uint8)[None, ...]
