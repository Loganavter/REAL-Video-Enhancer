import os
import threading
from typing import Any, Optional
try:
    import numpy as np
except ImportError:
    pass
from .util import resize_image_np, log
_pytorch_device = None
_pytorch_dtype = None
_pytorch_stream = None
_torch_utils = None
_torch = None
_copy_stream = None      # the D2H copy stream, when RVE_PIPE=1
_pipe_enabled = os.environ.get("RVE_PIPE") == "1"
# The payload copy is `copy_(..., non_blocking=True)` into PINNED memory, i.e. asynchronous by contract. The
# writer used to read the slot with no event guard, which is the same shape as the 12.6 dB bug that got the
# pooled path disabled once. The guard is on by default; RVE_PAYLOAD_GUARD=0 is only for the A/B that asks
# whether the race is real.
_guard_enabled = os.environ.get("RVE_PAYLOAD_GUARD", "1") != "0"

def _packed_yuv420_sample_count(width: int, height: int) -> int:
    """Sample count of planar 4:2:0: Y plane plus two ceil/2 chroma planes."""
    return width * height + 2 * ((height + 1) // 2) * ((width + 1) // 2)


def _bilinear_upsample_np(plane: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear upsample matching ``torch.nn.functional.interpolate(align_corners=False)``."""
    ch, cw = plane.shape
    rows = (np.arange(height, dtype=np.float32) + 0.5) * (ch / height) - 0.5
    cols = (np.arange(width, dtype=np.float32) + 0.5) * (cw / width) - 0.5
    r0 = np.clip(np.floor(rows).astype(np.int32), 0, ch - 1)
    r1 = np.clip(r0 + 1, 0, ch - 1)
    c0 = np.clip(np.floor(cols).astype(np.int32), 0, cw - 1)
    c1 = np.clip(c0 + 1, 0, cw - 1)
    wy = (rows - np.floor(rows)).astype(np.float32)[:, None]
    wx = (cols - np.floor(cols)).astype(np.float32)[None, :]
    top = plane[r0][:, c0] * (1.0 - wx) + plane[r0][:, c1] * wx
    bottom = plane[r1][:, c0] * (1.0 - wx) + plane[r1][:, c1] * wx
    return top * (1.0 - wy) + bottom * wy


def _packed_yuv420p10_planes(data: bytes, width: int, height: int):
    """Validate and split packed planar yuv420p10le bytes into (Y, U, V) uint16 views."""
    expected = _packed_yuv420_sample_count(width, height)
    raw = np.frombuffer(data, dtype=np.uint16)
    if raw.size != expected:
        raise ValueError(
            f"yuv420p10le payload for {width}x{height}: expected {expected} uint16 samples "
            f"({expected * 2} bytes), got {raw.size} ({len(data)} bytes)"
        )
    n = width * height
    c = ((height + 1) // 2) * ((width + 1) // 2)
    return (
        raw[:n].reshape(height, width),
        raw[n:n + c].reshape((height + 1) // 2, (width + 1) // 2),
        raw[n + c:].reshape((height + 1) // 2, (width + 1) // 2),
    )


def _yuv420p10_to_rgb_np(data: bytes, width: int, height: int) -> np.ndarray:
    """Packed yuv420p10le bytes -> (H, W, 3) uint16 full-range RGB.

    The host counterpart of ``TorchUtils.yuv420p10_to_tensor`` for consumers that need
    numpy instead of a tensor (scene detection, numpy resize): BT.709 limited range,
    bilinear chroma upsampling with align_corners=False, clamped to [0, 1] and scaled
    to uint16 so ``get_np_sdr()`` converts it to uint8 exactly as for an RGB16 frame.
    """
    y, u, v = _packed_yuv420p10_planes(data, width, height)
    yy = (y.astype(np.float32) - 64.0) / 876.0
    uu = (_bilinear_upsample_np(u.astype(np.float32), height, width) - 512.0) / 896.0
    vv = (_bilinear_upsample_np(v.astype(np.float32), height, width) - 512.0) / 896.0
    kr, kb = 0.2126, 0.0722
    d = 1.0 - kr - kb
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = yy + 2.0 * (1.0 - kr) * vv
    rgb[..., 2] = yy + 2.0 * (1.0 - kb) * uu
    rgb[..., 1] = (
        yy
        - 2.0 * kr * (1.0 - kr) / d * vv
        - 2.0 * kb * (1.0 - kb) / d * uu
    )
    return (np.clip(rgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)


def pack_rgb_to_yuv420p10_np(rgb, width: int | None = None, height: int | None = None, *,
                             matrix: str = "bt709", pixel_format: str = "yuv420p10le",
                             chroma: str | None = None):
    """Torch-free RGB -> packed 10-bit limited-range yuv420p (NumPy reference).

    The exact arithmetic mirrors ``TorchUtils.tensor_to_yuv420p10``::

        Y  = kr*R + kg*G + kb*B
        Cb = (B - Y) * 0.5 / (1 - kb)
        Cr = (R - Y) * 0.5 / (1 - kr)
        Yq = round(Y * 876 + 64)    clamped 64..940
        Uq = round(Cb * 896 + 512)  clamped 64..960
        Vq = round(Cr * 896 + 512)  clamped 64..960

    RGB input may be HWC ``uint8`` (0..255), ``uint16`` (0..65535, full-range RGB
    from the planar decoder) or float (0..1). Chroma is the 2x2 average of the
    Cb/Cr planes with replicate padding for odd geometry (``RVE_YUV10_CHROMA``
    selects the same ``avg``/``left``/``mpeg2`` modes as the torch packer).
    ``p010le`` stores the 10-bit samples in the MSBs (``<< 6``) with interleaved
    UV; ``yuv420p10le`` returns planar Y, U, V as a flat 1-D uint16 array.
    """
    arr = rgb
    if isinstance(arr, (bytes, bytearray, memoryview)):
        if width is None or height is None:
            raise ValueError("pack_rgb_to_yuv420p10_np: width/height are required for raw bytes")
        view = memoryview(arr)
        if view.nbytes == width * height * 3:
            arr = np.frombuffer(view, dtype=np.uint8).reshape(height, width, 3)
        elif view.nbytes == width * height * 6:
            arr = np.frombuffer(view, dtype="<u2").reshape(height, width, 3)
        else:
            raise ValueError(
                f"pack_rgb_to_yuv420p10_np: raw bytes {view.nbytes} do not match "
                f"{width}x{height} RGB24/RGB48"
            )
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"pack_rgb_to_yuv420p10_np: expected an (H, W, 3) RGB array, got shape {arr.shape}"
        )
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if width is not None and int(width) != w:
        raise ValueError(f"pack_rgb_to_yuv420p10_np: width {width} != array width {w}")
    if height is not None and int(height) != h:
        raise ValueError(f"pack_rgb_to_yuv420p10_np: height {height} != array height {h}")
    if arr.dtype == np.uint8:
        x = arr.astype(np.float32) / np.float32(255.0)
    elif arr.dtype == np.uint16:
        x = arr.astype(np.float32) / np.float32(65535.0)
    elif arr.dtype.kind == "f":
        x = arr.astype(np.float32)
    else:
        raise ValueError(
            f"pack_rgb_to_yuv420p10_np: unsupported RGB dtype {arr.dtype}; expected uint8/uint16/float"
        )
    from .YuvMatrices import luma_coefficients, normalize_matrix

    key = normalize_matrix(matrix) or "bt709"
    kr, _kg, kb = luma_coefficients(key)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = (np.float32(kr) * r + np.float32(_kg) * g + np.float32(kb) * b).astype(np.float32)
    cb = ((b - y) * np.float32(0.5 / (1.0 - kb))).astype(np.float32)
    cr = ((r - y) * np.float32(0.5 / (1.0 - kr))).astype(np.float32)
    if h % 2 or w % 2:
        cb = np.pad(cb, ((0, h % 2), (0, w % 2)), mode="edge")
        cr = np.pad(cr, ((0, h % 2), (0, w % 2)), mode="edge")
    mode = str(os.environ.get("RVE_YUV10_CHROMA", "avg") if chroma is None else chroma).lower()
    if mode == "left":
        cb = cb[::2, ::2]
        cr = cr[::2, ::2]
    elif mode == "mpeg2":
        cb = (cb[0::2, 0::2] + cb[1::2, 0::2]) * np.float32(0.5)
        cr = (cr[0::2, 0::2] + cr[1::2, 0::2]) * np.float32(0.5)
    else:
        ch, cw = cb.shape
        cb = (cb[0::2, 0::2] + cb[0::2, 1::2] + cb[1::2, 0::2] + cb[1::2, 1::2]) * np.float32(0.25)
        cr = (cr[0::2, 0::2] + cr[0::2, 1::2] + cr[1::2, 0::2] + cr[1::2, 1::2]) * np.float32(0.25)
    yq = np.clip(np.rint(y * np.float32(876.0) + np.float32(64.0)), 64, 940).astype(np.uint16)
    uq = np.clip(np.rint(cb * np.float32(896.0) + np.float32(512.0)), 64, 960).astype(np.uint16)
    vq = np.clip(np.rint(cr * np.float32(896.0) + np.float32(512.0)), 64, 960).astype(np.uint16)
    fmt = str(pixel_format or "yuv420p10le").strip().lower()
    if fmt == "p010le":
        yq = (yq.astype(np.int32) << 6).astype(np.uint16).reshape(-1)
        uv = np.stack(((uq.astype(np.int32) << 6).astype(np.uint16),
                       (vq.astype(np.int32) << 6).astype(np.uint16)), axis=-1).reshape(-1)
        return np.concatenate((yq, uv))
    if fmt != "yuv420p10le":
        raise ValueError(
            f"pack_rgb_to_yuv420p10_np: unsupported 10-bit pixel_format {pixel_format!r}; "
            "supported: yuv420p10le, p010le"
        )
    return np.concatenate((yq.reshape(-1), uq.reshape(-1), vq.reshape(-1)))


# ---------------------------------------------------------------------------------------
# Generalized planar YUV unpacker (NumPy reference; no torch needed)
#
# W5b adds layout-preserving planar intake for 8/10-bit 4:2:0 / 4:2:2 / 4:4:4 with an
# explicit `PlanarIntake` descriptor.  The pure NumPy implementation here is the host
# reference and is also the CPU path for `_bytes_to_np()` / `resize_frame()`; the torch
# counterpart lives in `TorchUtils.yuv_planar_to_tensor`.
#
# Chroma upsampling kernels:
#
# * `"swscale"` (default for explicit intake descriptors) reproduces the kernel measured
#   on ffmpeg n9.1 / libswscale 10 for the reader-scale conversion (`scale=w=iw*sar:h=ih`):
#   4:2:0 with the default `left` siting replicates chroma horizontally (left sample) and
#   applies a 4-tap Keys cubic (B=0, C=0.6) vertically at phase 0.25 (weights 0.871875,
#   0.240625, -0.084375, -0.028125), which matches the measured ffmpeg weights
#   (~0.8685/0.2394/-0.0842/-0.0280).  4:2:2 replicates horizontally and is exact
#   vertically; 4:4:4 is exact.  `chroma_location` moves the siting: a half-sample offset
#   on an axis selects the cubic kernel there, an integer offset selects nearest /
#   replicated placement (`top/topleft` replicate down/right, `bottom/bottomleft` place
#   the sample at the bottom/right luma row).
# * `"bilinear"` is the legacy `torch.nn.functional.interpolate(..., align_corners=False)`
#   kernel (centre-sited) used by the old `yuv420p10_to_tensor` path so existing callers
#   keep bit-compatible output.
# ---------------------------------------------------------------------------------------

_PLANAR_TARGETS = {
    (8, 2, 2): "yuv420p",
    (8, 2, 1): "yuv422p",
    (8, 1, 1): "yuv444p",
    (10, 2, 2): "yuv420p10le",
    (10, 2, 1): "yuv422p10le",
    (10, 1, 1): "yuv444p10le",
}


def _positive_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return result


def _resolve_planar_contract(
    width, height, intake=None, *, pixel_format=None, depth=None, hsub=None, vsub=None,
    matrix="bt709", range_name="tv", chroma_location=None,
):
    """Validate geometry/layout and return `(width, height, depth, hsub, vsub, matrix, range, location, label)`."""
    # Imported lazily so importing Frame stays free of the intake/matrix modules (startup
    # import guard baseline); these run once per decoded frame, not per pixel.
    from .YuvMatrices import luma_coefficients
    from .yuv_intake import (
        PlanarIntake,
        normalize_chroma_location,
        pixel_format_layout,
        range_name as normalise_range_name,
    )
    width = _positive_int(width, "width")
    height = _positive_int(height, "height")
    if intake is not None:
        if not isinstance(intake, PlanarIntake):
            raise TypeError(f"intake must be a PlanarIntake, got {type(intake).__name__}")
        depth = intake.depth
        hsub = intake.hsub
        vsub = intake.vsub
        matrix = intake.matrix
        range_value = intake.range
        location = intake.chroma_location if chroma_location is None else chroma_location
        label = intake.pixel_format
    else:
        if pixel_format is not None:
            pf_depth, pf_hsub, pf_vsub = pixel_format_layout(pixel_format)
            if depth is None:
                depth = pf_depth
            if hsub is None:
                hsub = pf_hsub
            if vsub is None:
                vsub = pf_vsub
            if (int(depth), int(hsub), int(vsub)) != (pf_depth, pf_hsub, pf_vsub):
                raise ValueError(
                    f"pixel_format {pixel_format!r} implies depth={pf_depth}, "
                    f"hsub={pf_hsub}, vsub={pf_vsub}; got depth={depth}, hsub={hsub}, vsub={vsub}"
                )
        if depth is None or hsub is None or vsub is None:
            raise ValueError("planar unpacker needs pixel_format or explicit depth/hsub/vsub")
        range_value = range_name
        location = chroma_location
        label = pixel_format or _PLANAR_TARGETS.get(
            (int(depth), int(hsub), int(vsub)),
            f"yuv{hsub}x{vsub}p{depth if depth != 8 else ''}",
        )
    if isinstance(depth, (bool, np.bool_)) or depth not in (8, 10):
        raise ValueError(f"depth must be 8 or 10, got {depth!r}")
    if isinstance(hsub, (bool, np.bool_)) or hsub not in (1, 2):
        raise ValueError(f"hsub must be 1 or 2, got {hsub!r}")
    if isinstance(vsub, (bool, np.bool_)) or vsub not in (1, 2):
        raise ValueError(f"vsub must be 1 or 2, got {vsub!r}")
    coefficients = luma_coefficients(matrix)  # validates the matrix name
    range_value = normalise_range_name(range_value)
    location = normalize_chroma_location(location)
    return (
        width, height, int(depth), int(hsub), int(vsub), matrix, range_value,
        location, label, coefficients,
    )


def _raw_planar_samples(data, depth: int, expected_samples: int, label: str,
                        width: int, height: int):
    """1-D bytes / uint8 / uint16 input -> flat sample array of the right dtype."""
    bytes_per_sample = 2 if depth == 10 else 1
    expected_bytes = expected_samples * bytes_per_sample
    if isinstance(data, np.ndarray):
        arr = data
        if arr.ndim != 1:
            raise ValueError(f"{label} payload for {width}x{height}: expected a 1-D array, got shape {arr.shape}")
        if depth == 10:
            if arr.dtype == np.uint16:
                raw = arr
            elif arr.dtype == np.uint8:
                if arr.size != expected_bytes:
                    raise ValueError(
                        f"{label} payload for {width}x{height}: expected {expected_samples} uint16 samples "
                        f"({expected_bytes} bytes), got {arr.size} uint8 samples ({arr.size} bytes)"
                    )
                raw = np.frombuffer(np.ascontiguousarray(arr).tobytes(), dtype="<u2")
            else:
                raise ValueError(
                    f"{label} payload for {width}x{height}: expected uint16 (or raw uint8 bytes), "
                    f"got dtype {arr.dtype}"
                )
        else:
            if arr.dtype != np.uint8:
                raise ValueError(
                    f"{label} payload for {width}x{height}: expected uint8 samples, got dtype {arr.dtype}"
                )
            raw = arr
    elif isinstance(data, (bytes, bytearray, memoryview)):
        view = memoryview(data)
        if view.nbytes != expected_bytes:
            raise ValueError(
                f"{label} payload for {width}x{height}: expected {expected_samples} samples "
                f"({expected_bytes} bytes), got {view.nbytes} bytes"
            )
        if depth == 10:
            if view.nbytes % 2:
                raise ValueError(
                    f"{label} payload for {width}x{height}: 10-bit payload must have an even byte count, "
                    f"got {view.nbytes}"
                )
            raw = np.frombuffer(view, dtype="<u2")
        else:
            raw = np.frombuffer(view, dtype=np.uint8)
    else:
        raise TypeError(
            f"{label} payload for {width}x{height}: expected bytes, bytearray, memoryview or a 1-D "
            f"numpy array, got {type(data).__name__}"
        )
    if raw.size != expected_samples:
        raise ValueError(
            f"{label} payload for {width}x{height}: expected {expected_samples} samples "
            f"({expected_bytes} bytes), got {raw.size} samples ({raw.size * bytes_per_sample} bytes)"
        )
    return raw


def split_planar_yuv_np(
    data, width: int, height: int, intake=None, *, pixel_format=None, depth=None,
    hsub=None, vsub=None, matrix="bt709", range_name="tv", chroma_location=None,
):
    """Validate and split packed planar YUV bytes/array into ``(Y, U, V)`` plane views.

    The planes keep the payload dtype (``uint8`` for depth 8, ``uint16`` for depth 10)
    and use ceil chroma geometry: ``ceil(width / hsub) x ceil(height / vsub)``.
    """
    width, height, depth, hsub, vsub, _matrix, _range, _loc, label, _coeffs = (
        _resolve_planar_contract(
            width, height, intake, pixel_format=pixel_format, depth=depth, hsub=hsub,
            vsub=vsub, matrix=matrix, range_name=range_name, chroma_location=chroma_location,
        )
    )
    luma_samples = width * height
    chroma_width = (width + hsub - 1) // hsub
    chroma_height = (height + vsub - 1) // vsub
    chroma_samples = chroma_width * chroma_height
    expected_samples = luma_samples + 2 * chroma_samples
    raw = _raw_planar_samples(data, depth, expected_samples, label, width, height)
    y = raw[:luma_samples].reshape(height, width)
    u = raw[luma_samples:luma_samples + chroma_samples].reshape(chroma_height, chroma_width)
    v = raw[luma_samples + chroma_samples:].reshape(chroma_height, chroma_width)
    return y, u, v


def _cubic_weights_np(distance):
    """Keys cubic kernel (B=0, C=0.6), the libswscale default bicubic filter."""
    d = np.asarray(distance, dtype=np.float32)
    inside = ((8.4 * d - 14.4) * d * d + 6.0) / 6.0
    outside = (((-3.6 * d + 18.0) * d - 28.8) * d + 14.4) / 6.0
    weight = np.where(d < 1.0, inside, outside)
    return np.where(d < 2.0, weight, 0.0).astype(np.float32)


def _take_axis_np(plane, indices, axis: int):
    return np.take(plane, indices, axis=axis)


def _resample_axis_np(plane: np.ndarray, out_len: int, sub: int, offset: float,
                      kernel: str, axis: int) -> np.ndarray:
    """Resample one plane axis from ceil(luma/sub) samples to luma resolution."""
    in_len = plane.shape[axis]
    if sub == 1:
        return plane
    if kernel == "bilinear":
        coords = (np.arange(out_len, dtype=np.float32) + 0.5) * (in_len / out_len) - 0.5
        base = np.floor(coords).astype(np.int32)
        frac = (coords - base).astype(np.float32)
        lo = np.clip(base, 0, in_len - 1)
        hi = np.clip(base + 1, 0, in_len - 1)
        shape = [1] * plane.ndim
        shape[axis] = out_len
        w = frac.reshape(shape)
        return _take_axis_np(plane, lo, axis) * (1.0 - w) + _take_axis_np(plane, hi, axis) * w
    if kernel != "swscale":
        raise ValueError(f"unsupported chroma kernel {kernel!r}; supported: swscale, bilinear")
    if sub != 2:
        raise ValueError(f"swscale chroma kernel supports sub factors 1 or 2, got {sub}")
    idx = np.arange(out_len, dtype=np.int64)
    if offset == 0.0:
        src = np.clip(idx // sub, 0, in_len - 1)
        return _take_axis_np(plane, src, axis)
    if offset == 1.0:
        src = np.clip((idx - 1) // sub, 0, in_len - 1)
        return _take_axis_np(plane, src, axis)
    if offset == 0.5:
        pos = (idx.astype(np.float32) - np.float32(offset)) / np.float32(sub)
        base = np.floor(pos).astype(np.int64)
        shape = [1] * plane.ndim
        shape[axis] = out_len
        result = None
        for tap_offset in (-1, 0, 1, 2):
            tap = base + tap_offset
            weight = _cubic_weights_np(np.abs(pos - tap.astype(np.float32))).reshape(shape)
            term = _take_axis_np(plane, np.clip(tap, 0, in_len - 1), axis) * weight
            result = term if result is None else result + term
        return result
    raise ValueError(f"unsupported chroma siting offset {offset!r}")


def _upsample_chroma_np(plane: np.ndarray, width: int, height: int, hsub: int,
                        vsub: int, offset_x: float, offset_y: float,
                        kernel: str) -> np.ndarray:
    out = plane.astype(np.float32, copy=False)
    if vsub != 1:
        out = _resample_axis_np(out, height, vsub, offset_y, kernel, axis=0)
    if hsub != 1:
        out = _resample_axis_np(out, width, hsub, offset_x, kernel, axis=1)
    return out


def unpack_planar_yuv_np(
    data, width: int, height: int, intake=None, *, pixel_format=None, depth=None,
    hsub=None, vsub=None, matrix="bt709", range_name="tv", chroma_location=None,
    chroma_kernel: str = "swscale",
) -> np.ndarray:
    """Packed planar YUV (8/10-bit, 4:2:0/4:2:2/4:4:4) -> ``(H, W, 3)`` float32 RGB in [0, 1].

    Pure NumPy reference / CPU path; requires no torch.  ``intake`` is a ``PlanarIntake``
    descriptor; alternatively pass ``pixel_format`` or ``depth``/``hsub``/``vsub`` plus
    ``matrix`` / ``range_name`` / ``chroma_location``.  ``chroma_kernel`` is ``"swscale"``
    (default, ffmpeg-compatible chroma upsampling) or ``"bilinear"`` (legacy torch path).
    """
    (
        width, height, depth, hsub, vsub, matrix, range_value, location, label, coefficients,
    ) = _resolve_planar_contract(
        width, height, intake, pixel_format=pixel_format, depth=depth, hsub=hsub,
        vsub=vsub, matrix=matrix, range_name=range_name, chroma_location=chroma_location,
    )
    if chroma_kernel not in ("swscale", "bilinear"):
        raise ValueError(f"unsupported chroma kernel {chroma_kernel!r}; supported: swscale, bilinear")
    from .yuv_intake import chroma_siting

    y_raw, u_raw, v_raw = split_planar_yuv_np(
        data, width, height, intake, pixel_format=pixel_format, depth=depth, hsub=hsub,
        vsub=vsub, matrix=matrix, range_name=range_value, chroma_location=location,
    )
    offset_x, offset_y = chroma_siting(location)
    kernel = "swscale" if chroma_kernel == "swscale" else "bilinear"
    if depth == 10:
        y_raw = y_raw & np.uint16(0x3FF)
        u_raw = u_raw & np.uint16(0x3FF)
        v_raw = v_raw & np.uint16(0x3FF)
    # For the legacy bilinear kernel the coordinates are centre-sited; offsets are unused.
    u_up = _upsample_chroma_np(u_raw, width, height, hsub, vsub, offset_x, offset_y, kernel)
    v_up = _upsample_chroma_np(v_raw, width, height, hsub, vsub, offset_x, offset_y, kernel)

    if depth == 8:
        y_off, y_span, c_off, c_span = (16.0, 219.0, 128.0, 224.0) if range_value == "tv" else (0.0, 255.0, 128.0, 255.0)
    else:
        y_off, y_span, c_off, c_span = (64.0, 876.0, 512.0, 896.0) if range_value == "tv" else (0.0, 1023.0, 512.0, 1023.0)
    y = (y_raw.astype(np.float32) - np.float32(y_off)) * np.float32(1.0 / y_span)
    u = (u_up - np.float32(c_off)) * np.float32(1.0 / c_span)
    v = (v_up - np.float32(c_off)) * np.float32(1.0 / c_span)

    kr, _kg, kb = coefficients
    d = 1.0 - kr - kb
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = y + np.float32(2.0 * (1.0 - kr)) * v
    rgb[..., 2] = y + np.float32(2.0 * (1.0 - kb)) * u
    rgb[..., 1] = (
        y
        - np.float32(2.0 * kr * (1.0 - kr) / d) * v
        - np.float32(2.0 * kb * (1.0 - kb) / d) * u
    )
    np.clip(rgb, 0.0, 1.0, out=rgb)
    return rgb


def planar_yuv_to_rgb_np(
    data, width: int, height: int, intake=None, *, pixel_format=None, depth=None,
    hsub=None, vsub=None, matrix="bt709", range_name="tv", chroma_location=None,
    chroma_kernel: str = "swscale",
) -> np.ndarray:
    """Packed planar YUV -> ``(H, W, 3)`` full-range RGB (uint8 at 8-bit, uint16 at 10-bit).

    The RGB dtype matches the frame's data path so ``Frame.get_np_sdr()`` scales a 10-bit
    SDR frame by /65535 exactly as it did for the old ``_yuv420p10_to_rgb_np`` output, and
    an 8-bit planar frame yields plain uint8 RGB.
    """
    (
        width, height, depth, hsub, vsub, matrix, range_value, location, label, coefficients,
    ) = _resolve_planar_contract(
        width, height, intake, pixel_format=pixel_format, depth=depth, hsub=hsub,
        vsub=vsub, matrix=matrix, range_name=range_name, chroma_location=chroma_location,
    )
    rgb = unpack_planar_yuv_np(
        data, width, height, intake, pixel_format=pixel_format, depth=depth, hsub=hsub,
        vsub=vsub, matrix=matrix, range_name=range_value, chroma_location=location,
        chroma_kernel=chroma_kernel,
    )
    if depth == 10:
        return (np.clip(rgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _init_pytorch(device, gpu_id, dtype, width, height, hdr_mode, high_bitdepth=None):
    global _pytorch_device, _pytorch_dtype, _torch_utils, _torch, _pytorch_stream
    if _torch_utils is None:
        import torch
        from ..pytorch.torch_utils import TorchUtils
        _torch = torch
        _torch_utils = TorchUtils(
            width=width, 
            height=height, 
            device_type=device, 
            hdr_mode=hdr_mode, 
            gpu_id=gpu_id,
            high_bitdepth=high_bitdepth,
            )
        _pytorch_stream = _torch_utils.init_stream(gpu_id=gpu_id)
        _pytorch_device = _torch_utils.handle_device(device, gpu_id)
        _pytorch_dtype = _torch_utils.handle_precision(dtype)
        print("Initialized Frame PyTorch utils")


# ---------------------------------------------------------------------------------------
# Pooled pinned output payload
#
# The output path is: GPU tensor -> tensor_to_frame() (permute/scale/uint8) -> .cpu() (one
# host allocation) -> .numpy() (view) -> get_frame_bytes() -> .tobytes() (a SECOND full host
# copy) -> writeQueue -> ffmpeg.stdin.write. At 4320x7680 that second copy is 99.5 MB of
# memcpy per frame, ~10 ms of a ~41 ms output stage, and it exists only because the queue
# carries `bytes` while the conversion buffer is reused by the next frame.
#
# A pool of `n` pinned host buffers removes it: the conversion (the DMA out of the GPU)
# writes straight into a slot and the writer thread pipes that slot to ffmpeg. A slot must
# not be recycled while its payload is still on the way to the pipe, which is what the
# semaphore is for - acquire() blocks instead of handing out a buffer the writer still owns.
# The pool therefore is the backpressure point, independent of the queue's own maxsize.
#
# Host RAM cost per slot (4320x7680 = 33.2 Mpx):
#   rgb24 / yuv420p10le ....  99.5 MB  (3 bytes/pixel)
#   rgb48le (HDR) ..........  199.1 MB (6 bytes/pixel)
# The default of 4 slots pins ~400 MB (rgb24, yuv420p10le) or ~800 MB (rgb48le). Two slots
# already cover a writer that keeps up; 4-6 cover a slow encoder without stalling the render
# thread. More slots do not make it faster, they only absorb jitter.
#
# The pool lives here, not in pytorch/torch_utils.py, because this module is importable (and
# the whole mechanism testable) without torch: the allocator is injected.
# ---------------------------------------------------------------------------------------

PINNED_POOL_SLOTS = 4


def _default_pinned_allocator(numel: int, dtype):
    """One host buffer of `numel` elements, page-locked when the build can pin.

    Pinned memory is what makes GPU -> host a single DMA instead of a staging copy through
    a pageable buffer. Only an accelerator build has it; without one we fall back to plain
    host memory (still correct, just not async) rather than failing a render.
    """
    import torch  # local import: keep this module importable on a numpy-only interpreter

    try:
        return torch.empty(numel, dtype=dtype, pin_memory=True)
    except (RuntimeError, AssertionError) as error:
        log(f"Pinned host memory unavailable ({error}); using pageable output buffers.")
        return torch.empty(numel, dtype=dtype)


def _as_byte_view(buffer) -> memoryview:
    """A flat, byte-addressed writable view over a pool slot.

    `len()` is the payload size in bytes - exactly the frame size the writer needs - and
    `Popen.stdin.write` accepts it as a buffer. The view keeps the slot's storage alive.
    """
    if hasattr(buffer, "numpy"):  # torch tensor: shares (possibly pinned) storage
        try:
            buffer = buffer.numpy()
        except (RuntimeError, TypeError):
            # a dtype numpy cannot express (or a tensor that refuses .numpy()): fall back to
            # the raw bytes of the same storage rather than failing the render
            import torch

            buffer = buffer.view(torch.uint8).numpy()
    view = memoryview(buffer)
    return view if view.format == "B" and view.ndim == 1 else view.cast("B")


def _output_buffer_dtype(high_bitdepth: bool):
    """uint16/uint8 for a pooled output buffer, as a torch dtype when torch is loaded."""
    if _torch is not None:
        return _torch.uint16 if high_bitdepth else _torch.uint8
    return np.uint16 if high_bitdepth else np.uint8


class PinnedSlotPool:
    """Rotating pool of `count` equally sized host buffers with acquire/release.

    Contract: the producer acquires a slot, fills it and hands the memoryview on; the
    consumer releases the slot once the payload has been copied out (for the writer: after
    `stdin.write()` returned, i.e. the bytes are in the pipe's own buffer). While a payload
    is live its slot is out of the free list and its semaphore permit is taken, so a second
    producer blocks instead of overwriting a frame that is still being written.
    """

    def __init__(self, count: int, numel: int, dtype, allocator=None):
        self.count = int(count)
        self.numel = int(numel)
        self.dtype = dtype
        if self.count < 1:
            raise ValueError(f"a pinned pool needs at least one slot, got {count}")
        self._allocator = allocator or _default_pinned_allocator
        self._semaphore = threading.Semaphore(self.count)
        self._lock = threading.Lock()
        self._buffers: list = [None] * self.count
        self._views: list = [None] * self.count
        self._free: list = list(range(self.count))
        self._in_use: set = set()
        # Payload size in bytes is whatever the allocator hands back for `numel` elements.
        self.num_bytes: Optional[int] = None
        # Stats a bench needs to see whether the pool ever bound the render thread.
        self.acquires = 0
        self.blocked = 0
        self.max_in_use = 0
        # A statement about the POOL's shape is not a per-frame statement: the flag lives here, where there is
        # one object per geometry, and not on the Frame, which is created per frame (see `announce`).
        self._announced = False

    # -- allocation ---------------------------------------------------------------------
    def _allocate(self, slot: int) -> None:
        buffer = self._allocator(self.numel, self.dtype)
        view = _as_byte_view(buffer)
        if self.num_bytes is None:
            self.num_bytes = len(view)
        elif len(view) != self.num_bytes:
            raise RuntimeError(
                f"pool slot {slot} is {len(view)} bytes, expected {self.num_bytes} "
                f"({self.numel} x {self.dtype})"
            )
        self._buffers[slot] = buffer
        self._views[slot] = view

    @property
    def allocated(self) -> int:
        """How many slots have actually been allocated (lazy: only the used ones)."""
        return sum(1 for buffer in self._buffers if buffer is not None)

    @property
    def in_use(self) -> int:
        return len(self._in_use)

    def buffer(self, slot: int):
        """The raw slot storage (a torch tensor in the app) for filling."""
        return self._buffers[slot]

    def announce(self) -> bool:
        """True exactly once per pool - the right scope for a statement about the pool itself.

        A frame object is created per frame; the pool is created once per geometry and shared by every frame of a
        render (`TorchUtils.pinned_slots`). An "already logged" flag carried by the FRAME therefore re-announces the
        same ring on every pack: measured 2026-12-08, the user's log tab filled with the identical
        `pack: PINNED RING in use - 4 slots x 18662400 bytes per frame` line, dozens of them, every useful line
        buried. A new geometry is a new pool and does get its own line.
        """
        with self._lock:
            if self._announced:
                return False
            self._announced = True
            return True

    # -- acquire / release --------------------------------------------------------------
    def acquire(self) -> "tuple[int, memoryview]":
        """Block until a slot is free, then return `(slot_index, byte_view)`."""
        if not self._semaphore.acquire(blocking=False):
            # The writer is behind: wait for it instead of lapping it (that is the whole
            # point of the pool - overwriting a live slot is a torn frame in the output).
            self.blocked += 1
            self._semaphore.acquire()
        with self._lock:
            slot = self._free.pop()
            if self._buffers[slot] is None:
                try:
                    self._allocate(slot)
                except BaseException:
                    self._free.append(slot)
                    self._semaphore.release()
                    raise
            self._in_use.add(slot)
            self.acquires += 1
            if len(self._in_use) > self.max_in_use:
                self.max_in_use = len(self._in_use)
            return slot, self._views[slot]

    def release(self, slot: int) -> bool:
        """Return `slot` to the pool. Idempotent - a second release is refused.

        Refusing matters: a duplicate release would add a permit the pool does not own and
        the next two producers would share one slot.
        """
        with self._lock:
            if slot not in self._in_use:
                return False
            self._in_use.discard(slot)
            self._free.append(slot)
        self._semaphore.release()
        return True

    def stats(self) -> str:
        return (
            f"pinned pool: {len(self._in_use)}/{self.count} slots in use "
            f"(max {self.max_in_use}), {self.allocated} allocated, "
            f"{self.acquires} payloads, {self.blocked} waits on a slow writer, "
            f"{self.numel} elems x {self.dtype}"
        )




class Frame:
    def __init__(self, backend: str, width: int, height: int, device, gpu_id, hdr_mode, dtype,
                 high_bitdepth: bool | None = None):
        self.backend = backend
        self.width = width
        self.height = height
        self.gpu_id = gpu_id
        self.device = device
        self.hdr_mode = hdr_mode
        # 16-bit DATA path (10-bit sources) vs HDR COLOUR tagging - see FFmpegBuffers
        self.high_bitdepth = hdr_mode if high_bitdepth is None else high_bitdepth
        # set by the upscaler: emit yuv420p10le instead of RGB bytes (10-bit SDR path)
        self.yuv10_output = False
        #: Luma coefficients the 10-bit packer must use (`bt709` for SDR, `bt2020` for HDR).
        self.yuv10_matrix = "bt709"
        # 8-bit planar yuv420p pipe (RVE_YUV8): half the D2H of rgb24, no ffmpeg scale filter
        self.yuv8_output = False
        #: Luma coefficients the 8-bit packer must use (`bt709` default, `bt601`, `bt2020`).
        self.yuv8_matrix = "bt709"
        # set by the reader: the incoming bytes are packed yuv420p10le, not RGB (legacy
        # boolean contract; superseded by an explicit `yuv_input` PlanarIntake descriptor)
        self.yuv10_input = False
        #: Explicit layout-preserving planar-YUV intake descriptor (`PlanarIntake`) set by
        #: the reader for the generalized 8/10-bit 4:2:0/4:2:2/4:4:4 path. Takes precedence
        #: over the legacy `yuv10_input` flag; `None` keeps the legacy / RGB behaviour.
        self.yuv_input = None
        #: Chroma upsampling kernel for `yuv_input` frames (`swscale` matches ffmpeg).
        self.yuv_chroma_kernel = "swscale"
        #: The SOURCE frame's presentation time in seconds, when the reader can name it (`stamp_pts`). The renderer
        #: publishes THIS as the picture's media time. A counter names the frame the PIPE emitted, and the pipe may be
        #: CFR-converted (495 frames from a 493-frame container, measured 2026-11-25) - from the first gap on, the
        #: counter is no longer the source frame's number and every comparison against the source drifts by a frame.
        #: None means "the reader could not name it", which leaves the counter as the fallback.
        self.pts: float | None = None
        # "yuv420p10le" (planar, libx265) or "p010le" (NVENC wants the interleaved one)
        self.yuv10_format = "yuv420p10le"
        self.dtype = dtype
        
        self.tensor_conversions = 0
        self._tensor: Optional[Any] = None
        self._np: Optional[np.ndarray] = None
        self._bytes: Optional[bytes] = None
        # True when _bytes is an RGB image the generic 8-bit packer must turn into yuv420p;
        # False when the bytes are already encoded (torch packer, raw tail, packed YUV input);
        # None when _bytes was assigned directly (treated as RGB when yuv8_output is set).
        self._bytes_need_yuv8: Optional[bool] = None
        # Cache of the generic NumPy yuv420p payload: (source, (width, height, matrix), bytes).
        self._generic_yuv8_cache = None
        # When True, get_frame_bytes() hands out a view on a pinned pool slot instead of a
        # freshly converted `bytes` (saves one full-frame host copy, see PinnedSlotPool).
        # The renderer sets this on the frame it is about to queue for the writer.
        self.pooled_output = False
        self.pool_slots = PINNED_POOL_SLOTS
        self._pool: Optional[PinnedSlotPool] = None
        self._pool_slot: Optional[int] = None
        # True once a pooled payload was handed to the writer: it is a one-shot buffer
        self._pooled_payload_spent = False

        if backend in ("pytorch", "tensorrt"):
            _init_pytorch(device, gpu_id, dtype, width, height, hdr_mode, self.high_bitdepth)

    def __del__(self):
        # A pooled slot that was never released (an aborted render, an exception between
        # acquire and the queue) would permanently shrink the pool and eventually hang the
        # render thread on acquire(). Releasing here is the seatbelt for that.
        try:
            self.release_payload()
        except Exception:
            pass

    def _invalidate_cache(self, keep: str):
        """Clear cached representations except the one being set."""
        self._generic_yuv8_cache = None
        if keep != "tensor":
            del self._tensor
            self._tensor = None
        if keep != "np":
            del self._np
            self._np = None
        if keep != "bytes":
            # The payload is going away, so its slot may go back to the pool. Keeping the
            # two lifetimes separate would leak one slot per invalidated frame.
            self._release_pooled_slot()
            del self._bytes
            self._bytes = None
            self._bytes_need_yuv8 = None

    def set_frame_bytes(self, frame: bytes) -> "Frame":
        if not isinstance(frame, bytes):
            raise TypeError(f"Expected bytes, got {type(frame).__name__}")
        self._invalidate_cache("bytes")
        self._bytes = frame
        self._bytes_need_yuv8 = True
        return self
    
    def set_frame_tensor(self, frame: Any, copy: bool = False, sync: bool = True) -> "Frame":
        # might need to sync streams here
        if _torch is not None and not isinstance(frame, _torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(frame).__name__}")
        self._invalidate_cache("tensor")
        # No copy by default: callers hand over a freshly allocated tensor (model output)
        # and a full-HR copy costs ~4.6 ms/frame at 4x. Pass copy=True if the caller may
        # keep writing into the same buffer (e.g. preallocated/cudagraph outputs).
        self._tensor = frame.clone() if copy else frame
        if sync:
            # device-wide barrier; callers that already waited on their own stream pass
            # sync=False (a full synchronize per frame costs 2-4 ms of lost overlap)
            _torch_utils.sync_all_streams()
        return self

    def set_frame_np(self, frame: Any) -> "Frame":
        if not isinstance(frame, np.ndarray):
            raise TypeError(f"Expected np.ndarray, got {type(frame).__name__}")
        self._invalidate_cache("np")
        self._np = frame
        return self
    # --- Lazy Getters ---
    
    def get_frame_tensor(self, clear_cache:bool =False) -> Any:
        """
        Get the frame as a torch tensor in format (1, C, H, W).
        """
        
        if self._tensor is None:
            Frame.conversions = getattr(Frame, "conversions", 0) + 1
            if self._bytes is not None:
                descriptor = getattr(self, "yuv_input", None)
                if descriptor is not None:
                    self._tensor = _torch_utils.yuv_planar_to_tensor(
                        self._bytes, self.width, self.height,
                        intake=descriptor,
                        chroma_kernel=getattr(self, "yuv_chroma_kernel", "swscale"),
                        stream=_pytorch_stream, device=_pytorch_device,
                        dtype=_pytorch_dtype,
                    )
                elif getattr(self, "yuv10_input", False):
                    self._tensor = _torch_utils.yuv420p10_to_tensor(
                        self._bytes, _pytorch_stream, _pytorch_device, _pytorch_dtype,
                    )
                else:
                    self._tensor = _torch_utils.frame_to_tensor(
                        self._bytes, _pytorch_stream, _pytorch_device, _pytorch_dtype, 
                    )
            elif self._np is not None:
                self._tensor = _torch_utils.np_to_tensor(
                    self._np, _pytorch_device, _pytorch_dtype
                )
        if clear_cache:
            self._invalidate_cache("tensor")

        pref = getattr(self, "_prefetch_ready", None)
        _stats = getattr(self, "_conv_stats", None)
        if pref is not None:
            # A tensor the prefetch thread built AND cloned on its own stream, handed over with an event. The render
            # thread orders itself behind that event on the GPU and takes the clone as-is: no second clone, no read of
            # storage another thread filled, no allocator guesswork (frame-upload.txt).
            tensor, event = pref
            self._prefetch_ready = None
            Frame.prefetch_hits = getattr(Frame, "prefetch_hits", 0) + 1
            try:
                current = _torch.cuda.current_stream()
                current.wait_event(event)
                tensor.record_stream(current)
            except Exception:
                pass
            return tensor

        if _torch is not None and getattr(self._tensor, "is_cuda", False):
            # CROSS-STREAM USE, declared. With the upload prefetch this tensor is produced on one stream (the prefetch
            # thread) and cloned on another (the render thread's). Without this line the caching allocator is free to
            # hand this storage to the next allocation while the clone on the other stream is still reading it - which
            # is exactly the shape of the defect it fixes: one wrong frame in 96 on the 10-bit path, neighbours
            # identical, the bad frame's hash present nowhere (frame-upload.txt).
            try:
                self._tensor.record_stream(_torch.cuda.current_stream())
            except Exception:
                pass

        return self._tensor.clone() # this helps so the frame wont be overwritten? have to test later.

    def _is_raw_payload(self) -> bool:
        """True when the tensor IS the pipe payload rather than an RGB image.

        The int8 body's tail can write the packed payload itself: 8-bit yuv420p (`RVE_TAIL_YUV`, the row
        rve-tail-csc-yuv-2026-11-20 path) as one flat uint8 buffer of `w*h + 2*(h//2)*(w//2)` bytes, or
        10-bit yuv420p10le (`RVE_TAIL_YUV10`) as one flat uint16 buffer of the same sample count (12 bytes
        per input pixel). The pack must COPY it, not run the colour conversion. A one-dimensional uint8
        or uint16 tensor cannot be anything else here - an image is (1, 3, H, W), fp16 or 16-bit.
        """
        tensor = self._tensor
        if tensor is None or _torch is None or not isinstance(tensor, _torch.Tensor):
            return False
        if tensor.dim() != 1:
            return False
        uint16 = getattr(_torch, "uint16", None)
        return tensor.dtype == _torch.uint8 or (uint16 is not None and tensor.dtype == uint16)

    def _raw_payload_bytes(self):
        """One DMA to the host, no conversion and no per-frame host copy.

        Exactly the object `tensor_to_yuv420p` / `tensor_to_yuv420p10` returned (a flat uint8 or uint16
        array the writer pipes), minus the YCbCr arithmetic that now lives in the tail kernel.
        """
        return self._tensor.reshape(-1).cpu().numpy()

    def _wants_generic_yuv8(self) -> bool:
        """True when an RGB _bytes/_np payload must be packed to 8-bit yuv420p on the host."""
        return bool(
            getattr(self, "yuv8_output", False)
            and not getattr(self, "yuv10_output", False)
            and not getattr(self, "yuv10_input", False)
            and getattr(self, "yuv_input", None) is None
        )

    def _pack_generic_yuv8(self, source: Any) -> bytes:
        """Pack an RGB24 bytes/numpy source with the torch-free packer and the frame's matrix."""
        from .Yuv420pPacker import pack_rgb24_to_yuv420p
        from .YuvMatrices import luma_coefficients

        matrix = getattr(self, "yuv8_matrix", "bt709")
        width, height = int(self.width), int(self.height)
        key = (width, height, matrix)
        cache = self._generic_yuv8_cache
        if cache is not None and cache[0] is source and cache[1] == key:
            return cache[2]
        coefficients = luma_coefficients(matrix)
        packed = pack_rgb24_to_yuv420p(source, width, height, coeffs=coefficients)
        self._generic_yuv8_cache = (source, key, packed)
        return packed

    @staticmethod
    def _write_payload_to_dest(dest, payload: bytes) -> None:
        """Copy packed bytes into a pooled host destination (numpy / torch / writable buffer)."""
        if dest is None:
            return
        if isinstance(dest, np.ndarray):
            dest.reshape(-1)[:] = np.frombuffer(payload, dtype=np.uint8)
            return
        if hasattr(dest, "copy_"):
            import torch
            source = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            dest.reshape(-1).copy_(source)
            return
        memoryview(dest).cast("B")[:] = payload

    def get_frame_bytes(self, clear_cache: bool = False) -> Any:
        """The frame as pipe-ready bytes.

        `bytes` normally; when `pooled_output` is set on a pytorch/tensorrt frame it is a
        writable `memoryview` on a pinned pool slot (same payload, different storage) and
        the caller must return the slot with `release_payload()` once it is done with it.
        A non-torch frame marked `yuv8_output` packs its RGB `_bytes`/`_np` payload with
        `Yuv420pPacker` (matrix `yuv8_matrix`) without importing torch.
        """
        result = None
        if self._bytes is not None:
            need_yuv8 = getattr(self, "_bytes_need_yuv8", None)
            if self._wants_generic_yuv8() and need_yuv8 is not False:
                result = self._pack_generic_yuv8(self._bytes)
            else:
                result = self._bytes
        elif self._tensor is not None:
            if self._uses_pooled_output():
                # the ring owns the copy; `_convert_payload` copies when the tensor already IS the
                # pipe payload (RVE_TAIL_YUV) and converts otherwise
                self._bytes = self._fill_pooled_payload()
            elif self._is_raw_payload():
                # no ring: one DMA, no conversion - the tail already wrote these bytes
                self._bytes = self._raw_payload_bytes()
            elif getattr(self, "yuv10_output", False):
                # 10-bit SDR: pack YUV420p10 on the GPU so the pipe stays 3 bytes/px
                self._bytes = _torch_utils.tensor_to_yuv420p10(
                    self._tensor, getattr(self, "yuv10_format", "yuv420p10le"),
                    matrix=getattr(self, "yuv10_matrix", "bt709"))
            elif getattr(self, "yuv8_output", False):
                # 8-bit: pack planar yuv420p on the GPU - 1.5 bytes/px instead of rgb24's 3
                self._bytes = _torch_utils.tensor_to_yuv420p(
                    self._tensor, matrix=getattr(self, "yuv8_matrix", "bt709"))
            else:
                self._bytes = _torch_utils.tensor_to_frame(self._tensor)
            self._bytes_need_yuv8 = False
            result = self._bytes
        elif self._np is not None:
            if self._wants_generic_yuv8():
                result = self._pack_generic_yuv8(self._np)
            else:
                self._bytes = self._np_to_bytes(self._np)
                self._bytes_need_yuv8 = False
                result = self._bytes
        elif getattr(self, "_pooled_payload_spent", False):
            # Loud instead of silently re-emitting whatever frame now occupies the slot.
            # The one path that does this in the app is temporal reuse, which remembers
            # the previous frame and emits it again - see INTEGRATION: pooling and
            # temporal reuse are mutually exclusive.
            raise RuntimeError(
                "this frame's pooled payload was already written and handed back to the "
                "pool; a pooled frame cannot be emitted twice (keep pooled_output off "
                "when the frame may be re-emitted, e.g. temporal reuse)"
            )

        if clear_cache:
            self._invalidate_cache("bytes")

        return result

    # --- pooled output payload ---------------------------------------------------------
    def _uses_pooled_output(self) -> bool:
        return bool(
            getattr(self, "pooled_output", False)
            and _torch_utils is not None
            and self.backend in ("pytorch", "tensorrt")
            and self._tensor is not None
        )

    def _pooled_numel(self) -> int:
        """Element count the conversion is going to produce (from the tensor, not the
        frame header: an upscaled frame's width/height can lag the tensor it holds)."""
        if self._is_raw_payload():
            # the payload is already packed: its own length is the slot size
            return int(self._tensor.numel())
        if self._tensor is not None:
            height, width = int(self._tensor.shape[-2]), int(self._tensor.shape[-1])
        else:
            height, width = int(self.height), int(self.width)
        if getattr(self, "yuv10_output", False) or getattr(self, "yuv8_output", False):
            # packed planar YUV: Y plane + two ceil/2 chroma planes (tensor_to_yuv420p[10])
            return width * height + 2 * ((height + 1) // 2) * ((width + 1) // 2)
        return width * height * 3

    def _fill_pooled_payload(self) -> memoryview:
        """Acquire a slot and convert the tensor straight into it. Blocks if the writer lags."""
        numel = self._pooled_numel()
        # A raw payload already carries its sample width (uint8 yuv420p / uint16 yuv420p10le); following
        # its own dtype keeps the copy exact even if the frame's high_bitdepth flag and the payload
        # disagree. Image frames keep the existing bit-depth rule.
        pool_dtype = self._tensor.dtype if self._is_raw_payload() else _output_buffer_dtype(self.high_bitdepth)
        pool = _torch_utils.pinned_slots(self.pool_slots, numel, pool_dtype)
        slot, view = pool.acquire()
        if pool.announce():
            # After the acquire: `num_bytes` is known only once a slot has been allocated, and the first version
            # announced before that, so the one line it printed said `None bytes per frame`.
            import logging as _lg
            _lg.getLogger("RVE").warning(
                "pack: PINNED RING in use - %d slots x %s bytes per frame (no per-frame tobytes)",
                pool.count, pool.num_bytes)
        self._payload_event = None
        try:
            dest = pool.buffer(slot)
            convert = (self._convert_payload)
            if _pipe_enabled and _torch is not None:
                # The copy runs on its OWN stream, so the next frame's body starts while this payload is
                # still crossing the link. The event is the guard the earlier attempt lacked: the writer
                # synchronises on it before reading the slot, which is exactly what made the pooled path
                # read 12.6 dB once (a slot released before its last byte arrived).
                global _copy_stream
                if _copy_stream is None:
                    _copy_stream = _torch.cuda.Stream()
                _copy_stream.wait_stream(_torch.cuda.current_stream())
                with _torch.cuda.stream(_copy_stream):
                    convert(dest)
                    ev = _torch.cuda.Event()
                    ev.record(_copy_stream)
                self._payload_event = ev
            else:
                convert(dest)
                if _guard_enabled and _torch is not None:
                    ev = _torch.cuda.Event()
                    ev.record(_torch.cuda.current_stream())
                    self._payload_event = ev
        except BaseException:
            pool.release(slot)
            raise
        self._pool = pool
        self._pool_slot = slot
        # Single hand-off: the payload belongs to whoever writes it next (see release_payload)
        self._pooled_payload_spent = True
        # The payload now owns the conversion: drop the GPU tensor so a frame waiting in the
        # write queue does not pin VRAM (25 queued frames would be gigabytes at 8K).
        self._tensor = None
        return view

    def _release_pooled_slot(self) -> None:
        pool, slot = getattr(self, "_pool", None), getattr(self, "_pool_slot", None)
        self._pool = None
        self._pool_slot = None
        if pool is not None and slot is not None:
            pool.release(slot)
            return True
        return False

    def _convert_payload(self, dest=None):
        if self._tensor is None:
            payload = self.get_frame_bytes()
            if dest is not None and payload is not None:
                self._write_payload_to_dest(
                    dest, payload if isinstance(payload, bytes) else bytes(payload))
            return payload
        if self._is_raw_payload():
            # a copy, not a conversion: the tail kernel already produced these bytes. It stays inside
            # the same guard (the caller records `_payload_event` after this returns), which is what
            # keeps the writer from reading a slot whose DMA has not landed.
            if hasattr(dest, "copy_"):      # a torch host buffer - the production, pinned case
                dest.reshape(-1).copy_(self._tensor.reshape(-1), non_blocking=True)
            else:                            # a plain host array on a build without torch
                dest[...] = self._tensor.reshape(-1).cpu().numpy()
        elif getattr(self, "yuv10_output", False):
            _torch_utils.tensor_to_yuv420p10(self._tensor, dest=dest)
        elif getattr(self, "yuv8_output", False):
            _torch_utils.tensor_to_yuv420p(
                self._tensor, dest=dest, matrix=getattr(self, "yuv8_matrix", "bt709"))
        else:
            _torch_utils.tensor_to_frame(self._tensor, dest=dest)
        return None

    def release_payload(self) -> None:
        """Give a pooled output slot back to the pool. Idempotent; no-op when not pooled.

        The writer calls this immediately after `stdin.write()` returned. Afterwards the
        payload is stale - its slot may already hold the next frame - so the cached view is
        dropped as well: re-emitting it would write someone else's pixels.
        """
        if self._release_pooled_slot():
            self._bytes = None
            self._bytes_need_yuv8 = None
            self._generic_yuv8_cache = None

    def get_frame_np(self, clear_cache: bool = False) -> Any:
        """
        Get the frame as a numpy array in format (H, W, C).
        """
        if self._np is None:
            if self._tensor is not None:
                self._np = _torch_utils.tensor_to_np(self._tensor)
                
            elif self._bytes is not None:
                self._np = self._bytes_to_np(self._bytes)

        if clear_cache:
            self._invalidate_cache("np")
        return self._np

    # --- Conversion helpers ---
    def _is_packed_yuv_bytes(self, data: bytes) -> bool:
        """True when the byte payload is packed planar YUV, not interleaved RGB/BGR.

        The decision keys off an EXPLICIT descriptor only: an intake ``PlanarIntake``
        (``yuv_input``) or the legacy ``yuv10_input`` tag.  Payload length is never sniffed:
        an 8-bit 4:4:4 planar frame is ``3*w*h`` bytes, exactly an RGB24 frame, so a length
        heuristic would decode it as three channels of garbage.  ``Frame.clone()`` carries
        the descriptor/flag across so cloned probe frames keep decoding the same layout.
        """
        if getattr(self, "yuv_input", None) is not None:
            return True
        return bool(getattr(self, "yuv10_input", False))

    def _bytes_to_np(self, data: bytes) -> Any:
        descriptor = getattr(self, "yuv_input", None)
        if descriptor is not None:
            return planar_yuv_to_rgb_np(
                data, self.width, self.height, intake=descriptor,
                chroma_kernel=getattr(self, "yuv_chroma_kernel", "swscale"),
            )
        if self._is_packed_yuv_bytes(data):
            # Legacy 10-bit SDR read pipe: packed planar yuv420p10le, not raw RGB/BGR bytes.
            return _yuv420p10_to_rgb_np(data, self.width, self.height)
        # Assuming raw RGB/BGR bytes
        channels = 3
        
        return np.frombuffer(data, dtype=np.uint8 if not self.high_bitdepth else np.uint16).reshape(
            self.height, self.width, int(channels)
        )

    def _np_to_bytes(self, arr: Any) -> bytes:
        return arr.tobytes()

    def resize_frame(self, new_width: int, new_height: int) -> "Frame":
        
        if self._tensor is not None:
            self._tensor = _torch_utils.resize_tensor(
                self._tensor, new_width, new_height
            )
        if self._np is not None:
            self._np = resize_image_np(
                self._np, new_width, new_height
            )
        if self._bytes is not None:
            descriptor = getattr(self, "yuv_input", None)
            if descriptor is not None:
                # Resize each plane layout-preservingly with ceil target chroma geometry;
                # the explicit descriptor stays valid for get_frame_tensor()/get_frame_np().
                y, u, v = split_planar_yuv_np(
                    self._bytes, self.width, self.height, intake=descriptor,
                )
                target_cw = (new_width + descriptor.hsub - 1) // descriptor.hsub
                target_ch = (new_height + descriptor.vsub - 1) // descriptor.vsub
                ny = resize_image_np(y, new_width, new_height)
                nu = resize_image_np(u, target_cw, target_ch)
                nv = resize_image_np(v, target_cw, target_ch)
                out_dtype = np.dtype("<u2") if descriptor.depth == 10 else np.dtype(np.uint8)
                self._bytes = np.concatenate(
                    (ny.reshape(-1), nu.reshape(-1), nv.reshape(-1))
                ).astype(out_dtype, copy=False).tobytes()
                self._bytes_need_yuv8 = False
            elif self._is_packed_yuv_bytes(self._bytes):
                # Legacy path: resize in the packed domain so yuv10_input stays valid.
                y, u, v = _packed_yuv420p10_planes(self._bytes, self.width, self.height)
                ny = resize_image_np(y, new_width, new_height)
                nu = resize_image_np(u, (new_width + 1) // 2, (new_height + 1) // 2)
                nv = resize_image_np(v, (new_width + 1) // 2, (new_height + 1) // 2)
                self._bytes = np.concatenate(
                    (ny.reshape(-1), nu.reshape(-1), nv.reshape(-1))
                ).astype(np.uint16).tobytes()
                self._bytes_need_yuv8 = False
            else:
                np_frame = self._bytes_to_np(self._bytes)
                resized_np = resize_image_np(
                    np_frame, new_width, new_height
                )
                self._bytes = self._np_to_bytes(resized_np)
            self._generic_yuv8_cache = None
        self.width = new_width
        self.height = new_height
        return self
    
    def get_np_sdr(self):
        """Get the frame as a contiguous numpy array in SDR format (H, W, C) with dtype uint8.

        Cached representations disagree on scale: `tensor_to_np` yields a floating 0..1
        array (non-contiguous `(H, W, 3)` view of a `(1, 3, H, W)` tensor) for upload
        prefetch, `_yuv420p10_to_rgb_np` yields uint16 full-range RGB, and raw byte
        payloads yield uint8 or uint16. Normalize on dtype before scaling so scene
        detection (`cv2.resize`, measured 2026-12-27) always gets uint8 SDR.
        """
        np_frame = self.get_frame_np()
        if np_frame.dtype.kind == "f":
            # Tensor-backed frame: already in [0, 1], independent of high_bitdepth.
            np_frame = (np.clip(np_frame.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        elif np_frame.dtype == np.uint16:
            # 16-bit data path (HDR uint16 or 10-bit SDR decoded to uint16 RGB).
            # A uint8 array is already 0..255 even on a high_bitdepth frame (8-bit planar intake).
            np_frame = (np.clip(np_frame.astype(np.float32) / 65535.0, 0, 1) * 255).astype(np.uint8)
        elif np_frame.dtype != np.uint8:
            np_frame = (np.clip(np_frame.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        # `astype` returns C-contiguous, but the uint8 fast path can be a non-contiguous view.
        return np_frame if np_frame.flags["C_CONTIGUOUS"] else np_frame.copy()

    def get_rgb24_bytes(self) -> bytes:
        """Interleaved 8-bit RGB24 bytes for consumers that expect RGB (ncnn).

        `get_frame_bytes()` is the WRITER's payload and deliberately returns raw planar
        YUV for a reader intake descriptor (and raw RGB48 on the 16-bit fallback).
        ncnn upscale/interpolation call `process_bytes(..., 3)` on RGB24, so they must
        decode the descriptor/layout into RGB first. 8-bit planar inputs decode through
        `planar_yuv_to_rgb_np` (uint8 RGB); 10-bit/RGB48 payloads are scaled to 8-bit
        RGB24 with rounding so the CPU-only ncnn path keeps a valid picture.
        """
        packed = (
            getattr(self, "yuv_input", None) is not None
            or bool(getattr(self, "yuv10_input", False))
        )
        if not packed and self._bytes is not None:
            nbytes = len(self._bytes)
            if nbytes == self.width * self.height * 3:
                return self._bytes if isinstance(self._bytes, bytes) else bytes(self._bytes)
            if nbytes == self.width * self.height * 6:
                arr = np.frombuffer(self._bytes, dtype="<u2", count=self.width * self.height * 3)
                rgb = arr.reshape(self.height, self.width, 3)
                return np.ascontiguousarray(
                    (np.clip(rgb.astype(np.float32) / 65535.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                ).tobytes()
        rgb = self.get_frame_np()
        if rgb.dtype.kind == "f":
            rgb = (np.clip(rgb.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        elif rgb.dtype == np.uint16:
            rgb = (np.clip(rgb.astype(np.float32) / 65535.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        elif rgb.dtype != np.uint8:
            rgb = (np.clip(rgb.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return np.ascontiguousarray(rgb).tobytes()

    def pack_yuv420p10_bytes_np(self, *, matrix: str | None = None,
                                pixel_format: str | None = None) -> bytes:
        """Torch-free decode + matrix-aware 10-bit yuv420p pack for this frame.

        Used by `ensure_pipe_output_frame` when a high-bitdepth payload does not match
        the writer's pipe and `_torch_utils` is unavailable (onnx/ncnn/directml). The
        frame's planar descriptor or RGB bytes/numpy payload is decoded with the pure
        NumPy path and packed with `pack_rgb_to_yuv420p10_np` (exact limited-range math
        documented there). Returns packed bytes for `pixel_format` (yuv420p10le/p010le).
        """
        if getattr(self, "_np", None) is not None:
            rgb = self._np
        elif self._bytes is not None:
            rgb = self._bytes_to_np(self._bytes)
        else:
            rgb = self.get_frame_np()
        packed = pack_rgb_to_yuv420p10_np(
            rgb, self.width, self.height,
            matrix=matrix or getattr(self, "yuv10_matrix", "bt709"),
            pixel_format=pixel_format or getattr(self, "yuv10_format", "yuv420p10le"),
        )
        return packed.tobytes()

    
    def carry_identity_from(self, source: "Frame") -> "Frame":
        """Take `source`'s identity: this frame is the SAME picture, one stage further.

        The reader is the only code that can name a picture's presentation time (`FFmpegBuffers` sets `pts` from the
        source's own packet list, `-fps_mode passthrough` included). Everything downstream - an upscale, a reuse
        correction, a cached copy - receives that same picture and must hand it on under the same name. When it does
        not, the renderer's fallback (a pipe counter) silently becomes the export's media time: a gapped or VFR source
        exports short and the pane compares against a number nobody sent (backend audit, 2026-11-27).

        A stage that SYNTHESISES a picture (interpolation sits between two sources) must not call this - it names its
        own time or leaves `pts` None and says why.
        """
        if not isinstance(source, Frame):
            raise TypeError(f"carry_identity_from expects a Frame, got {type(source).__name__}")
        self.pts = source.pts
        return self

    def clone(self) -> "Frame":
        new_frame = Frame(
            backend=self.backend,
            width=self.width,
            height=self.height,
            device=self.device,
            gpu_id=self.gpu_id,
            hdr_mode=self.hdr_mode,
            dtype=self.dtype,
            high_bitdepth=self.high_bitdepth,
        )
        if self._tensor is not None:
            new_frame.set_frame_tensor(self._tensor.clone())
        if self._np is not None:
            new_frame.set_frame_np(self._np.copy())
        if self._bytes is not None:
            new_frame.set_frame_bytes(self._bytes)
            new_frame._bytes_need_yuv8 = getattr(self, "_bytes_need_yuv8", None)
        new_frame.yuv10_output = self.yuv10_output
        new_frame.yuv10_matrix = getattr(self, "yuv10_matrix", "bt709")
        new_frame.yuv8_output = getattr(self, "yuv8_output", False)
        new_frame.yuv8_matrix = getattr(self, "yuv8_matrix", "bt709")
        # W5b contract change: clone carries the explicit planar intake descriptor (and the
        # legacy yuv10_input tag for old callers/probe frames) so cloned frames decode the
        # exact same layout instead of relying on length sniffing.
        new_frame.yuv10_input = getattr(self, "yuv10_input", False)
        new_frame.yuv_input = getattr(self, "yuv_input", None)
        new_frame.yuv_chroma_kernel = getattr(self, "yuv_chroma_kernel", "swscale")
        new_frame.carry_identity_from(self)
        return new_frame
    
    def get_dummy_frame(self) -> "Frame":
        return Frame(
            backend=self.backend,
            width=self.width,
            height=self.height,
            device=self.device,
            gpu_id=self.gpu_id,
            hdr_mode=self.hdr_mode,
            dtype=self.dtype,
            high_bitdepth=self.high_bitdepth,
        )
