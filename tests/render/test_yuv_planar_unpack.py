"""Generalized planar YUV unpacker + Frame intake descriptor (W5b).

Pure-NumPy tests run on the torch-less worker interpreter: 8/10-bit 4:2:0 / 4:2:2 / 4:4:4,
H.273 matrices (bt709/bt2020/smpte170m/bt470bg), limited/full range, ceil chroma geometry,
explicit descriptor vs length sniffing, plane-preserving resize, clone and scene-detect
consumers.  ffmpeg-gated parity tests compare against the system ffmpeg when present and
skip with an explicit reason otherwise.  Torch-gated parity tests compare
`TorchUtils.yuv_planar_to_tensor` against `unpack_planar_yuv_np` (`chroma_kernel="swscale"`)
for bytes and 1-D tensor payloads on CPU and (when available) CUDA; each test calls
`pytest.importorskip("torch")` inside the test so collection works on a torch-less worker.

Kernel contract (documented in backend/rve_backend/utils/frame.py):
  * `swscale` (default for intake descriptors): 4:2:0 `left` siting = horizontal left
    replication + vertical 4-tap Keys cubic (B=0, C=0.6) at phase 0.25 with weights
    0.871875 / 0.240625 / -0.084375 / -0.028125 (matches ffmpeg's measured
    ~0.8685/0.2394/-0.0842/-0.0280); 4:2:2 nearest-left; 4:4:4 exact.
    Note: ffmpeg's 8-bit yuv420p -> rgb24 fast converter uses top-left replication for
    4:2:0 (measured on ffmpeg n9.1), so the 8-bit 4:2:0 parity test requests
    `chroma_location="topleft"` for the replication path and a separate test pins the
    default `left` kernel to the measured cubic weights.
  * `bilinear`: legacy `align_corners=False` bilinear used by `yuv420p10_to_tensor`.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

from backend.rve_backend.utils import frame as frame_module
from backend.rve_backend.utils.frame import (
    planar_yuv_to_rgb_np,
    split_planar_yuv_np,
    unpack_planar_yuv_np,
)
from backend.rve_backend.utils.yuv_intake import (
    PlanarIntake,
    chroma_siting,
    normalize_chroma_location,
)

FFMPEG = shutil.which("ffmpeg")
ffmpeg_gated = pytest.mark.skipif(FFMPEG is None, reason="system ffmpeg not available")

# Independent matrix coefficients (H.273 non-constant luminance).
_COEFFS = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
    "smpte170m": (0.299, 0.587, 0.114),
    "bt470bg": (0.299, 0.587, 0.114),
}

# Keys cubic (B=0, C=0.6) weights at chroma phase 0.25 (the libswscale 4:2:0 vertical kernel).
_CUBIC_W = (0.871875, 0.240625, -0.084375, -0.028125)


def _pack_planes(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    return b"".join((
        np.ascontiguousarray(y).tobytes(),
        np.ascontiguousarray(u).tobytes(),
        np.ascontiguousarray(v).tobytes(),
    ))


def _solid_planes(depth: int, width: int, height: int, hsub: int, vsub: int,
                  y_value, u_value, v_value):
    cw = (width + hsub - 1) // hsub
    ch = (height + vsub - 1) // vsub
    dtype = np.uint8 if depth == 8 else np.uint16
    return (
        np.full((height, width), y_value, dtype=dtype),
        np.full((ch, cw), u_value, dtype=dtype),
        np.full((ch, cw), v_value, dtype=dtype),
    )


def _random_planes(depth: int, width: int, height: int, hsub: int, vsub: int,
                   seed: int, limited: bool = True):
    rng = np.random.default_rng(seed)
    cw = (width + hsub - 1) // hsub
    ch = (height + vsub - 1) // vsub
    if depth == 8:
        if limited:
            return (
                rng.integers(16, 236, (height, width), dtype=np.uint8),
                rng.integers(16, 241, (ch, cw), dtype=np.uint8),
                rng.integers(16, 241, (ch, cw), dtype=np.uint8),
            )
        return (
            rng.integers(0, 256, (height, width), dtype=np.uint8),
            rng.integers(0, 256, (ch, cw), dtype=np.uint8),
            rng.integers(0, 256, (ch, cw), dtype=np.uint8),
        )
    if limited:
        return (
            rng.integers(64, 941, (height, width), dtype=np.uint16),
            rng.integers(64, 961, (ch, cw), dtype=np.uint16),
            rng.integers(64, 961, (ch, cw), dtype=np.uint16),
        )
    return (
        rng.integers(0, 1024, (height, width), dtype=np.uint16),
        rng.integers(0, 1024, (ch, cw), dtype=np.uint16),
        rng.integers(0, 1024, (ch, cw), dtype=np.uint16),
    )


def _expected_rgb(y_value: float, u_value: float, v_value: float, depth: int,
                  matrix: str, range_name: str) -> np.ndarray:
    kr, kg, kb = _COEFFS[matrix]
    d = 1.0 - kr - kb
    if depth == 8:
        y_off, y_span, c_off, c_span = (
            (16.0, 219.0, 128.0, 224.0) if range_name == "tv" else (0.0, 255.0, 128.0, 255.0)
        )
    else:
        y_off, y_span, c_off, c_span = (
            (64.0, 876.0, 512.0, 896.0) if range_name == "tv" else (0.0, 1023.0, 512.0, 1023.0)
        )
    y = (y_value - y_off) / y_span
    u = (u_value - c_off) / c_span
    v = (v_value - c_off) / c_span
    r = y + 2.0 * (1.0 - kr) * v
    b = y + 2.0 * (1.0 - kb) * u
    g = y - 2.0 * kr * (1.0 - kr) / d * v - 2.0 * kb * (1.0 - kb) / d * u
    return np.clip(np.array([r, g, b], dtype=np.float64), 0.0, 1.0)


# ---------------------------------------------------------------------------------------
# Pure NumPy decode: matrices, ranges, geometry, input forms
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("depth,hsub,vsub,pixel_format", [
    (8, 2, 2, "yuv420p"),
    (8, 2, 1, "yuv422p"),
    (8, 1, 1, "yuv444p"),
    (10, 2, 2, "yuv420p10le"),
    (10, 2, 1, "yuv422p10le"),
    (10, 1, 1, "yuv444p10le"),
])
def test_unpack_444_like_solid_levels_across_formats(depth, hsub, vsub, pixel_format):
    """Limited-range white decodes to RGB white for every layout/depth (444 exact row)."""
    width, height = 5, 3
    y_val, c_val = (235, 128) if depth == 8 else (940, 512)
    y, u, v = _solid_planes(depth, width, height, hsub, vsub, y_val, c_val, c_val)
    rgb = unpack_planar_yuv_np(
        _pack_planes(y, u, v), width, height, pixel_format=pixel_format,
        matrix="bt709", range_name="tv",
    )
    assert rgb.shape == (height, width, 3)
    assert rgb.dtype == np.float32
    np.testing.assert_allclose(rgb, 1.0, atol=2e-6)


@pytest.mark.parametrize("matrix", ["bt709", "bt2020", "smpte170m", "bt470bg"])
@pytest.mark.parametrize("range_name", ["tv", "pc"])
@pytest.mark.parametrize("depth", [8, 10])
def test_unpack_444_matches_h273_matrix_and_range(matrix, range_name, depth):
    width, height = 4, 2
    if depth == 8:
        values = (100, 170, 80) if range_name == "tv" else (100, 170, 80)
    else:
        values = (500, 650, 350) if range_name == "tv" else (500, 650, 350)
    y, u, v = _solid_planes(depth, width, height, 1, 1, *values)
    intake = PlanarIntake(
        "yuv444p" if depth == 8 else "yuv444p10le", depth, 1, 1, matrix, range_name,
    )
    rgb = unpack_planar_yuv_np(_pack_planes(y, u, v), width, height, intake=intake)
    expected = _expected_rgb(*values, depth, matrix, range_name)
    np.testing.assert_allclose(rgb, np.broadcast_to(expected, (height, width, 3)), atol=1e-5)


@pytest.mark.parametrize("depth,pixel_format,hsub,vsub", [
    (8, "yuv420p", 2, 2),
    (8, "yuv422p", 2, 1),
    (8, "yuv444p", 1, 1),
    (10, "yuv420p10le", 2, 2),
    (10, "yuv422p10le", 2, 1),
    (10, "yuv444p10le", 1, 1),
])
@pytest.mark.parametrize("width,height", [(5, 3), (8, 6), (1, 1), (7, 4), (4, 7)])
def test_plane_split_and_unpack_use_ceil_chroma_geometry(
        depth, pixel_format, hsub, vsub, width, height):
    y, u, v = _random_planes(depth, width, height, hsub, vsub, seed=width * 17 + height)
    raw = _pack_planes(y, u, v)
    split_y, split_u, split_v = split_planar_yuv_np(raw, width, height, pixel_format=pixel_format)
    assert split_y.shape == (height, width)
    assert split_u.shape == ((height + vsub - 1) // vsub, (width + hsub - 1) // hsub)
    assert split_v.shape == split_u.shape
    np.testing.assert_array_equal(split_y, y)
    np.testing.assert_array_equal(split_u, u)
    np.testing.assert_array_equal(split_v, v)
    rgb = unpack_planar_yuv_np(raw, width, height, pixel_format=pixel_format)
    assert rgb.shape == (height, width, 3)
    assert rgb.dtype == np.float32
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0 + 1e-6


def test_base_input_forms_bytes_bytearray_memoryview_numpy():
    width, height = 6, 4
    y, u, v = _random_planes(8, width, height, 2, 2, seed=5)
    raw = _pack_planes(y, u, v)
    expected = unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p")
    for data in (bytearray(raw), memoryview(raw), np.frombuffer(raw, dtype=np.uint8)):
        got = unpack_planar_yuv_np(data, width, height, pixel_format="yuv420p")
        np.testing.assert_array_equal(got, expected)

    y10, u10, v10 = _random_planes(10, width, height, 2, 2, seed=6)
    raw10 = _pack_planes(y10, u10, v10)
    expected10 = unpack_planar_yuv_np(raw10, width, height, pixel_format="yuv420p10le")
    uint16_view = np.frombuffer(raw10, dtype="<u2")
    for data in (
        bytearray(raw10),
        memoryview(raw10),
        uint16_view,
        np.frombuffer(raw10, dtype=np.uint8),
    ):
        got = unpack_planar_yuv_np(data, width, height, pixel_format="yuv420p10le")
        np.testing.assert_array_equal(got, expected10)


@pytest.mark.parametrize("depth,hsub,vsub,pixel_format", [
    (8, 2, 2, "yuv420p"),
    (8, 2, 1, "yuv422p"),
    (8, 1, 1, "yuv444p"),
    (10, 2, 2, "yuv420p10le"),
    (10, 2, 1, "yuv422p10le"),
    (10, 1, 1, "yuv444p10le"),
])
def test_malformed_payload_names_layout_and_geometry(depth, hsub, vsub, pixel_format):
    width, height = 5, 3
    cw = (width + hsub - 1) // hsub
    ch = (height + vsub - 1) // vsub
    expected_samples = width * height + 2 * cw * ch
    good = expected_samples * (2 if depth == 10 else 1)
    for bad in (b"", b"\x00" * (good - 1), b"\x00" * (good + 1), b"\x00" * (good + 3)):
        if len(bad) == good:
            continue
        with pytest.raises(ValueError, match=pixel_format) as error:
            unpack_planar_yuv_np(bad, width, height, pixel_format=pixel_format)
        assert f"{width}x{height}" in str(error.value)
        assert "expected" in str(error.value)


def test_small_planar_to_rgb_np_dtype_and_sdr_scale():
    width, height = 4, 2
    y8, u8, v8 = _solid_planes(8, width, height, 2, 2, 235, 128, 128)
    rgb8 = planar_yuv_to_rgb_np(_pack_planes(y8, u8, v8), width, height, pixel_format="yuv420p")
    assert rgb8.dtype == np.uint8 and rgb8.shape == (height, width, 3)
    assert rgb8.min() >= 254

    y10, u10, v10 = _solid_planes(10, width, height, 2, 2, 940, 512, 512)
    rgb10 = planar_yuv_to_rgb_np(_pack_planes(y10, u10, v10), width, height,
                                 pixel_format="yuv420p10le")
    assert rgb10.dtype == np.uint16 and rgb10.shape == (height, width, 3)
    assert rgb10.min() >= 65500


# ---------------------------------------------------------------------------------------
# Kernel behavior and chroma siting
# ---------------------------------------------------------------------------------------


def _render_blue(width, height, hsub, vsub, location, impulse=None):
    """Blue channel of a 10-bit limited neutral frame, optionally with one +256 U impulse."""
    y, _u, v = _solid_planes(10, width, height, hsub, vsub, 512, 512, 512)
    u = np.full(((height + vsub - 1) // vsub, (width + hsub - 1) // hsub), 512, dtype=np.uint16)
    if impulse is not None:
        chroma_row, chroma_col = impulse
        u[chroma_row, chroma_col] = 768
    pixel_format = {(2, 2): "yuv420p10le", (2, 1): "yuv422p10le", (1, 1): "yuv444p10le"}[(hsub, vsub)]
    return unpack_planar_yuv_np(
        _pack_planes(y, u, v), width, height, pixel_format=pixel_format, chroma_location=location,
    )[..., 2]


def test_swscale_420_left_is_horizontal_replication_plus_vertical_cubic():
    width = height = 16
    blue = _render_blue(width, height, 2, 2, "left", impulse=(4, 4))
    base = _render_blue(width, height, 2, 2, "left")
    delta = blue - base
    # Impulse chroma sample (4,4) is sited left horizontally and centred vertically.
    cols = np.flatnonzero(np.abs(delta).max(axis=0) > 1e-6)
    rows = np.flatnonzero(np.abs(delta).max(axis=1) > 1e-6)
    assert cols.tolist() == [8, 9], "horizontal left replication maps one chroma column to two"
    assert rows.tolist() == list(range(5, 13)), "vertical cubic spreads over 8 luma rows"
    # Horizontal pair equal; vertical symmetric weights follow the Keys cubic phase 0.25.
    assert np.allclose(delta[:, 8], delta[:, 9], atol=1e-6)
    profile = delta[5:13, 8]
    expected = np.array([_CUBIC_W[3], _CUBIC_W[2], _CUBIC_W[1], _CUBIC_W[0],
                         _CUBIC_W[0], _CUBIC_W[1], _CUBIC_W[2], _CUBIC_W[3]], dtype=np.float32)
    np.testing.assert_allclose(profile / profile.max(), expected / expected.max(), atol=1e-4)


def test_swscale_422_is_nearest_left_and_444_is_exact():
    wide = _render_blue(16, 16, 2, 1, "left", impulse=(4, 4))
    base_wide = _render_blue(16, 16, 2, 1, "left")
    delta_wide = wide - base_wide
    wide_rows = np.flatnonzero(np.abs(delta_wide).max(axis=1) > 1e-6)
    assert wide_rows.tolist() == [4], "4:2:2 keeps full vertical resolution"
    wide_cols = np.flatnonzero(np.abs(delta_wide[4]) > 1e-6)
    assert wide_cols.tolist() == [8, 9], "4:2:2 nearest-left replicates horizontally"

    exact = _render_blue(16, 16, 1, 1, "left", impulse=(4, 4))
    base_exact = _render_blue(16, 16, 1, 1, "left")
    changed = np.argwhere(np.abs(exact - base_exact) > 1e-6)
    assert changed.shape[0] == 1 and tuple(changed[0]) == (4, 4), "4:4:4 is exact"


def test_chroma_location_topleft_replicates_and_center_filters_both_axes():
    top = _render_blue(16, 16, 2, 2, "topleft", impulse=(4, 4))
    base_top = _render_blue(16, 16, 2, 2, "topleft")
    d_top = top - base_top
    assert np.flatnonzero(np.abs(d_top).max(axis=1) > 1e-6).tolist() == [8, 9]
    assert np.flatnonzero(np.abs(d_top).max(axis=0) > 1e-6).tolist() == [8, 9]

    center = _render_blue(16, 16, 2, 2, "center", impulse=(4, 4))
    base_center = _render_blue(16, 16, 2, 2, "center")
    d_center = center - base_center
    # Centre siting uses the cubic kernel on both axes: 8 rows and 8 columns.
    assert len(np.flatnonzero(np.abs(d_center).max(axis=0) > 1e-6)) == 8
    assert len(np.flatnonzero(np.abs(d_center).max(axis=1) > 1e-6)) == 8


def test_chroma_location_helpers_and_descriptor_field():
    assert normalize_chroma_location(None) is None
    assert normalize_chroma_location("") is None
    assert normalize_chroma_location("left") == "left"
    assert normalize_chroma_location("TOP-LEFT") == "topleft"
    assert normalize_chroma_location("bottom_left") == "bottomleft"
    with pytest.raises(ValueError, match="unsupported chroma location"):
        normalize_chroma_location("diagonal")
    assert chroma_siting(None) == (0.0, 0.5)
    assert chroma_siting("center") == (0.5, 0.5)
    intake = PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv", "left")
    assert intake.chroma_location == "left"
    assert PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv").chroma_location is None


def _standard_bilinear_upsample(plane, height, width):
    """align_corners=False bilinear with border-clamped indices (torch semantics)."""
    ch, cw = plane.shape
    rows = (np.arange(height, dtype=np.float32) + 0.5) * (ch / height) - 0.5
    cols = (np.arange(width, dtype=np.float32) + 0.5) * (cw / width) - 0.5
    r0 = np.clip(np.floor(rows).astype(np.int32), 0, ch - 1)
    r1 = np.clip(np.floor(rows).astype(np.int32) + 1, 0, ch - 1)
    c0 = np.clip(np.floor(cols).astype(np.int32), 0, cw - 1)
    c1 = np.clip(np.floor(cols).astype(np.int32) + 1, 0, cw - 1)
    wy = (rows - np.floor(rows)).astype(np.float32)[:, None]
    wx = (cols - np.floor(cols)).astype(np.float32)[None, :]
    top = plane[r0][:, c0] * (1.0 - wx) + plane[r0][:, c1] * wx
    bottom = plane[r1][:, c0] * (1.0 - wx) + plane[r1][:, c1] * wx
    return top * (1.0 - wy) + bottom * wy


def test_bilinear_kernel_matches_standard_align_corners_false_reference():
    width, height = 8, 6
    y, u, v = _random_planes(10, width, height, 2, 2, seed=11)
    raw = _pack_planes(y, u, v)
    legacy_ref = frame_module._yuv420p10_to_rgb_np(raw, width, height)
    new = planar_yuv_to_rgb_np(raw, width, height, pixel_format="yuv420p10le",
                               matrix="bt709", range_name="tv", chroma_kernel="bilinear")
    assert legacy_ref.dtype == new.dtype == np.uint16

    yy = (y.astype(np.float32) - 64.0) / 876.0
    uu = (_standard_bilinear_upsample(u.astype(np.float32), height, width) - 512.0) / 896.0
    vv = (_standard_bilinear_upsample(v.astype(np.float32), height, width) - 512.0) / 896.0
    kr, kb = 0.2126, 0.0722
    d = 1.0 - kr - kb
    reference = np.empty((height, width, 3), dtype=np.float32)
    reference[..., 0] = yy + 2.0 * (1.0 - kr) * vv
    reference[..., 2] = yy + 2.0 * (1.0 - kb) * uu
    reference[..., 1] = (
        yy - 2.0 * kr * (1.0 - kr) / d * vv - 2.0 * kb * (1.0 - kb) / d * uu
    )
    reference = (np.clip(reference, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    np.testing.assert_array_equal(new, reference)


def test_unpack_validation_errors():
    width, height = 4, 2
    y, u, v = _solid_planes(8, width, height, 2, 2, 128, 128, 128)
    raw = _pack_planes(y, u, v)
    with pytest.raises(ValueError, match="unsupported luma matrix"):
        unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p", matrix="ycgco")
    with pytest.raises(ValueError, match="unsupported chroma kernel"):
        unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p", chroma_kernel="lanczos")
    with pytest.raises(ValueError, match="unsupported planar pixel format"):
        unpack_planar_yuv_np(raw, width, height, pixel_format="yuv410p")
    with pytest.raises(ValueError, match="implies depth"):
        unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p10le", depth=8)
    with pytest.raises(ValueError, match="positive integer"):
        unpack_planar_yuv_np(raw, 0, height, pixel_format="yuv420p")
    with pytest.raises(TypeError, match="expected bytes"):
        unpack_planar_yuv_np(1234, width, height, pixel_format="yuv420p")
    with pytest.raises(ValueError, match="expected a 1-D array"):
        unpack_planar_yuv_np(np.frombuffer(raw, np.uint8).reshape(2, -1), width, height,
                             pixel_format="yuv420p")


# ---------------------------------------------------------------------------------------
# Frame descriptor, explicit intake vs length sniffing, resize, clone, scene detect
# ---------------------------------------------------------------------------------------


def _make_frame(width, height, payload, *, high_bitdepth=False, hdr_mode=False):
    frame = frame_module.Frame(
        backend="onnx", width=width, height=height, device="cpu", gpu_id=0,
        hdr_mode=hdr_mode, dtype="float32", high_bitdepth=high_bitdepth,
    )
    frame.set_frame_bytes(payload)
    return frame


def test_8bit_444_byte_length_equals_rgb24_but_descriptor_decides():
    """3*w*h is both RGB24 and 8-bit 4:4:4: only the explicit descriptor may pick planar."""
    width, height = 4, 3
    rgb_pixels = np.arange(width * height * 3, dtype=np.uint8).reshape(height, width, 3)
    raw = rgb_pixels.tobytes()
    assert len(raw) == width * height * 3

    plain = _make_frame(width, height, raw)
    assert plain._is_packed_yuv_bytes(raw) is False
    np.testing.assert_array_equal(plain.get_frame_np(), rgb_pixels)

    y, u, v = _solid_planes(8, width, height, 1, 1, 235, 128, 128)
    packed = _pack_planes(y, u, v)
    assert len(packed) == len(raw)
    described = _make_frame(width, height, packed)
    described.yuv_input = PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv")
    assert described._is_packed_yuv_bytes(packed) is True
    decoded = described.get_frame_np()
    assert decoded.shape == (height, width, 3)
    assert decoded.dtype == np.uint8
    assert decoded.min() >= 254
    sdr = described.get_np_sdr()
    assert sdr.dtype == np.uint8 and sdr.shape == (height, width, 3)
    assert int(sdr[0, 0, 0]) == 255


def test_10bit_length_is_never_sniffed_without_descriptor_or_legacy_flag():
    width, height = 4, 2
    y, u, v = _solid_planes(10, width, height, 2, 2, 940, 512, 512)
    raw = _pack_planes(y, u, v)
    frame = _make_frame(width, height, raw, high_bitdepth=True)
    assert frame._is_packed_yuv_bytes(raw) is False
    frame.yuv10_input = True
    assert frame._is_packed_yuv_bytes(raw) is True
    frame.yuv10_input = False
    frame.yuv_input = PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "tv")
    assert frame._is_packed_yuv_bytes(raw) is True


def test_frame_descriptor_decodes_10bit_422_to_uint16_rgb_and_sdr():
    width, height = 8, 6
    y, u, v = _solid_planes(10, width, height, 2, 1, 940, 512, 512)
    frame = _make_frame(width, height, _pack_planes(y, u, v), high_bitdepth=True)
    frame.yuv_input = PlanarIntake("yuv422p10le", 10, 2, 1, "bt709", "tv")
    arr = frame.get_frame_np()
    assert arr.shape == (height, width, 3) and arr.dtype == np.uint16
    assert arr.min() >= 65500
    sdr = frame.get_np_sdr()
    assert sdr.dtype == np.uint8 and sdr.flags["C_CONTIGUOUS"]
    assert int(sdr[0, 0, 0]) >= 253
    assert frame.get_frame_bytes() == _pack_planes(y, u, v)


def test_frame_8bit_planar_descriptor_with_high_bitdepth_flag_stays_uint8_sdr():
    """An 8-bit planar descriptor must not be /65535-scaled just because high_bitdepth is set."""
    width, height = 4, 2
    y, u, v = _solid_planes(8, width, height, 2, 2, 235, 128, 128)
    frame = _make_frame(width, height, _pack_planes(y, u, v), high_bitdepth=True)
    frame.yuv_input = PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
    arr = frame.get_frame_np()
    assert arr.dtype == np.uint8
    sdr = frame.get_np_sdr()
    assert sdr.dtype == np.uint8
    assert int(sdr[0, 0, 0]) == 255


def test_frame_get_frame_tensor_dispatches_on_descriptor(monkeypatch):
    class _FakeTensor:
        def __init__(self, tag):
            self.tag = tag

        def clone(self):
            return self

    calls = []

    class _FakeUtils:
        def yuv_planar_to_tensor(self, data, width, height, **kwargs):
            calls.append(("planar", data, width, height, kwargs))
            return _FakeTensor("planar")

        def yuv420p10_to_tensor(self, data, stream, device, dtype):
            calls.append(("legacy10", data, stream, device, dtype))
            return _FakeTensor("legacy")

        def frame_to_tensor(self, data, stream, device, dtype):
            calls.append(("rgb", data, stream, device, dtype))
            return _FakeTensor("rgb")

    monkeypatch.setattr(frame_module, "_torch_utils", _FakeUtils())
    monkeypatch.setattr(frame_module, "_torch", None)
    monkeypatch.setattr(frame_module, "_pytorch_stream", "stream-token")
    monkeypatch.setattr(frame_module, "_pytorch_device", "cpu")
    monkeypatch.setattr(frame_module, "_pytorch_dtype", "float16")

    width, height = 4, 2
    y, u, v = _solid_planes(8, width, height, 1, 1, 235, 128, 128)
    raw = _pack_planes(y, u, v)
    descriptor = PlanarIntake("yuv444p", 8, 1, 1, "bt2020", "tv", "center")
    planar = _make_frame(width, height, raw)
    planar.yuv_input = descriptor
    planar.yuv_chroma_kernel = "bilinear"
    assert planar.get_frame_tensor().tag == "planar"
    kind, data, w, h, kwargs = calls[-1]
    assert (kind, data, w, h) == ("planar", raw, width, height)
    assert kwargs["intake"] is descriptor
    assert kwargs["chroma_kernel"] == "bilinear"
    assert kwargs["stream"] == "stream-token"
    assert kwargs["device"] == "cpu" and kwargs["dtype"] == "float16"

    legacy = _make_frame(width, height, raw, high_bitdepth=True)
    legacy.yuv10_input = True
    assert legacy.get_frame_tensor().tag == "legacy"
    assert calls[-1][0] == "legacy10"

    rgb = _make_frame(width, height, b"\x00" * (width * height * 3))
    assert rgb.get_frame_tensor().tag == "rgb"
    assert calls[-1][0] == "rgb"


def _cv2_stub():
    stub = types.ModuleType("cv2")
    stub.INTER_AREA = 3
    stub.INTER_LANCZOS4 = 4
    stub.INTER_LINEAR = 1
    stub.COLOR_BGR2HSV = 40
    stub.COLOR_BGR2GRAY = 6
    stub.COLOR_YUV2RGB_I420 = 96

    def _resize(image, size, interpolation=None):
        tw, th = size
        h, w = image.shape[:2]
        if (w, h) == (tw, th):
            return image.copy()
        ys = np.linspace(0, h - 1, th).astype(np.int32)
        xs = np.linspace(0, w - 1, tw).astype(np.int32)
        return image[np.ix_(ys, xs)]

    stub.resize = _resize
    stub.split = lambda img: [img[..., i] for i in range(img.shape[-1])]
    stub.cvtColor = lambda img, code: img
    stub.Canny = lambda img, *args, **kwargs: np.zeros(img.shape, dtype=np.uint8)
    stub.dilate = lambda img, kernel: img
    return stub


@pytest.fixture()
def cv2_stub(monkeypatch):
    try:
        import cv2  # noqa: F401
    except ImportError:
        cv2 = None
    if cv2 is not None and hasattr(cv2, "resize"):
        return cv2
    stub = _cv2_stub()
    monkeypatch.setitem(sys.modules, "cv2", stub)
    for name, target in list(sys.modules.items()):
        if name.endswith(("utils.scene_detect", "utils.py_scene_detect_utils", "utils.util")):
            if not hasattr(getattr(target, "cv2", None), "resize"):
                monkeypatch.setitem(vars(target), "cv2", stub)
    return stub


@pytest.mark.parametrize("depth,hsub,vsub,pixel_format", [
    (8, 2, 2, "yuv420p"),
    (8, 2, 1, "yuv422p"),
    (8, 1, 1, "yuv444p"),
    (10, 2, 2, "yuv420p10le"),
    (10, 2, 1, "yuv422p10le"),
    (10, 1, 1, "yuv444p10le"),
])
@pytest.mark.parametrize("new_width,new_height", [(7, 5), (4, 3), (1, 1)])
def test_resize_frame_resizes_planes_layout_preservingly_with_ceil_geometry(
        cv2_stub, depth, hsub, vsub, pixel_format, new_width, new_height):
    width, height = 8, 6
    y, u, v = _random_planes(depth, width, height, hsub, vsub, seed=31)
    frame = _make_frame(width, height, _pack_planes(y, u, v), high_bitdepth=depth == 10)
    intake = PlanarIntake(pixel_format, depth, hsub, vsub, "bt709", "tv")
    frame.yuv_input = intake

    frame.resize_frame(new_width, new_height)
    assert (frame.width, frame.height) == (new_width, new_height)
    assert frame.yuv_input == intake
    ny, nu, nv = split_planar_yuv_np(frame._bytes, new_width, new_height, intake=intake)
    expected_cw = (new_width + hsub - 1) // hsub
    expected_ch = (new_height + vsub - 1) // vsub
    assert ny.shape == (new_height, new_width)
    assert nu.shape == (expected_ch, expected_cw)
    assert nv.shape == (expected_ch, expected_cw)
    expected_dtype = np.uint8 if depth == 8 else np.uint16
    assert ny.dtype == nu.dtype == nv.dtype == expected_dtype
    decoded = frame.get_frame_np()
    assert decoded.shape == (new_height, new_width, 3)


def test_clone_carries_descriptor_and_chroma_kernel(cv2_stub):
    width, height = 8, 6
    y = np.full((height, width), 56, dtype=np.uint8)
    u = np.full((height, width), 200, dtype=np.uint8)
    v = np.full((height, width), 90, dtype=np.uint8)
    frame = _make_frame(width, height, _pack_planes(y, u, v))
    intake = PlanarIntake("yuv444p", 8, 1, 1, "bt2020", "tv", "left")
    frame.yuv_input = intake
    frame.yuv_chroma_kernel = "bilinear"

    clone = frame.clone()
    assert clone.yuv_input is intake
    assert clone.yuv_chroma_kernel == "bilinear"
    assert clone.yuv10_input is False
    np.testing.assert_array_equal(clone.get_frame_np(), frame.get_frame_np())

    # The scene-detector model path `frame.clone().resize_frame(256, 256).get_frame_np()`
    # must survive planar 4:4:4 even though its 3*w*h length equals RGB24.
    clone.resize_frame(256, 256)
    arr = clone.get_frame_np()
    assert arr.shape == (256, 256, 3) and arr.dtype == np.uint8
    assert int(arr.max()) > 0


def test_scene_detect_consumers_handle_planar_descriptor_frames(cv2_stub):
    from backend.rve_backend.utils import scene_detect as sd

    width, height = 16, 12
    y_a, u, v = _solid_planes(8, width, height, 1, 1, 80, 128, 128)
    y_b, _, _ = _solid_planes(8, width, height, 1, 1, 220, 128, 128)
    intake = PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv")

    def frame_with_y(y_plane):
        frame = _make_frame(width, height, _pack_planes(y_plane, u, v))
        frame.yuv_input = intake
        return frame

    mean_detector = sd.NPMeanSCDetect(threshold=2)
    assert mean_detector.sceneDetect(frame_with_y(y_a)) is None
    assert mean_detector.sceneDetect(frame_with_y(y_b)) is True

    pyscene = sd.PySceneDetect(threshold=2)
    assert pyscene.sceneDetect(frame_with_y(y_a)) is False
    assert pyscene.sceneDetect(frame_with_y(y_b)) is True

    # NCNNSudoSceneDetect's exact frame preparation chain.
    prepared = frame_with_y(y_b).clone().resize_frame(256, 256).get_frame_np()
    assert prepared.shape == (256, 256, 3) and prepared.dtype == np.uint8


# ---------------------------------------------------------------------------------------
# ffmpeg-gated parity (system ffmpeg)
# ---------------------------------------------------------------------------------------


def _ffmpeg_convert(tmp_path, raw, width, height, pix_fmt, out_pix_fmt, matrix, range_name):
    input_path = tmp_path / "in.yuv"
    output_path = tmp_path / "out.rgb"
    input_path.write_bytes(raw)
    vf = (
        f"scale=w=iw*sar:h=ih:in_color_matrix={matrix}"
        f":in_range={range_name}:out_range=pc"
    )
    command = [
        FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt,
        "-s", f"{width}x{height}", "-i", str(input_path),
        "-vf", vf, "-pix_fmt", out_pix_fmt, "-f", "rawvideo", str(output_path),
    ]
    subprocess.run(command, check=True, timeout=60)
    dtype = np.uint8 if out_pix_fmt == "rgb24" else np.uint16
    scale = 255.0 if out_pix_fmt == "rgb24" else 65535.0
    arr = np.frombuffer(output_path.read_bytes(), dtype=np.uint16 if dtype is np.uint16 else np.uint8)
    return arr.reshape(height, width, 3).astype(np.float32) / scale


@ffmpeg_gated
def test_ffmpeg_parity_10bit_420_left_swscale(tmp_path):
    width, height = 32, 18
    y, u, v = _random_planes(10, width, height, 2, 2, seed=101)
    raw = _pack_planes(y, u, v)
    ours = unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p10le",
                                matrix="bt709", range_name="tv", chroma_location="left")
    reference = _ffmpeg_convert(tmp_path, raw, width, height, "yuv420p10le", "rgb48le",
                                "bt709", "tv")
    error = np.abs(ours - reference) * 255.0
    # Tolerance in 8-bit-equivalent levels: swscale's fixed-point path has a ~0.5 mean
    # offset and a small top-edge boundary difference on sharp vertical chroma.
    assert float(error.mean()) < 1.5, f"mean {error.mean():.3f}"
    assert float(np.percentile(error, 99)) < 6.0
    assert float(error.max()) < 12.0


@ffmpeg_gated
def test_ffmpeg_parity_8bit_420_topleft_replication_and_left_kernel_delta(tmp_path):
    width, height = 32, 18
    y, u, v = _random_planes(8, width, height, 2, 2, seed=102)
    raw = _pack_planes(y, u, v)
    reference = _ffmpeg_convert(tmp_path, raw, width, height, "yuv420p", "rgb24",
                                "bt709", "tv")
    replicated = unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p",
                                      matrix="bt709", range_name="tv",
                                      chroma_location="topleft")
    error = np.abs(replicated - reference) * 255.0
    assert float(error.mean()) < 1.5
    assert float(error.max()) < 5.0

    left = unpack_planar_yuv_np(raw, width, height, pixel_format="yuv420p",
                                matrix="bt709", range_name="tv", chroma_location="left")
    # Documented kernel delta: ffmpeg's 8-bit rgb24 fast converter replicates 4:2:0 chroma
    # vertically, while the swscale-compatible generic kernel interpolates it.
    assert float(np.abs(left - reference).mean() * 255.0) > 2.0


@ffmpeg_gated
@pytest.mark.parametrize("depth,pix_fmt,out_pix_fmt", [
    (8, "yuv422p", "rgb24"),
    (8, "yuv444p", "rgb24"),
    (10, "yuv422p10le", "rgb48le"),
    (10, "yuv444p10le", "rgb48le"),
])
def test_ffmpeg_parity_422_and_444_both_depths(tmp_path, depth, pix_fmt, out_pix_fmt):
    width, height = 32, 18
    hsub, vsub = (2, 1) if "422" in pix_fmt else (1, 1)
    y, u, v = _random_planes(depth, width, height, hsub, vsub, seed=200 + depth)
    raw = _pack_planes(y, u, v)
    intake = PlanarIntake(pix_fmt, depth, hsub, vsub, "bt709", "tv")
    ours = unpack_planar_yuv_np(raw, width, height, intake=intake)
    reference = _ffmpeg_convert(tmp_path, raw, width, height, pix_fmt, out_pix_fmt,
                                "bt709", "tv")
    error = np.abs(ours - reference) * 255.0
    assert float(error.mean()) < 1.5
    assert float(error.max()) < 5.0


@ffmpeg_gated
@pytest.mark.parametrize("depth,pix_fmt,out_pix_fmt", [
    (8, "yuv444p", "rgb24"),
    (10, "yuv444p10le", "rgb48le"),
])
@pytest.mark.parametrize("matrix", ["bt709", "bt2020", "smpte170m"])
@pytest.mark.parametrize("range_name", ["tv", "pc"])
def test_ffmpeg_parity_matrices_and_ranges_on_444(
        tmp_path, depth, pix_fmt, out_pix_fmt, matrix, range_name):
    width, height = 24, 12
    y, u, v = _random_planes(depth, width, height, 1, 1, seed=300 + depth,
                             limited=range_name == "tv")
    raw = _pack_planes(y, u, v)
    intake = PlanarIntake(pix_fmt, depth, 1, 1, matrix, range_name)
    ours = unpack_planar_yuv_np(raw, width, height, intake=intake)
    reference = _ffmpeg_convert(tmp_path, raw, width, height, pix_fmt, out_pix_fmt,
                                matrix, range_name)
    error = np.abs(ours - reference) * 255.0
    assert float(error.mean()) < 1.5
    assert float(error.max()) < 5.0


# ---------------------------------------------------------------------------------------
# Torch-gated parity: TorchUtils.yuv_planar_to_tensor vs unpack_planar_yuv_np (W5b)
# ---------------------------------------------------------------------------------------


_TORCH_PLANAR_LAYOUTS = (
    (8, 2, 2, "yuv420p"),
    (8, 2, 1, "yuv422p"),
    (8, 1, 1, "yuv444p"),
    (10, 2, 2, "yuv420p10le"),
    (10, 2, 1, "yuv422p10le"),
    (10, 1, 1, "yuv444p10le"),
)


def _torch_planar_utils(width: int, height: int, device_type: str):
    from backend.rve_backend.pytorch.torch_utils import TorchUtils

    utils = TorchUtils.__new__(TorchUtils)
    utils.width = width
    utils.height = height
    utils.device_type = device_type
    return utils


def _torch_planar_payload(torch, raw: bytes, depth: int):
    """1-D CPU tensor payload: raw uint16 samples for 10-bit, uint8 samples for 8-bit."""
    dtype = torch.uint16 if depth == 10 else torch.uint8
    return torch.frombuffer(bytearray(raw), dtype=dtype)


def _fp16_tolerance(hsub: int, vsub: int) -> float:
    """fp16 work-dtype tolerance against the float32 NumPy reference.

    The 4:2:0 vertical cubic filter in fp16 arithmetic amplifies rounding: supervisor
    measured worst fp16 deltas 0.007273 (yuv420p) and 0.006655 (yuv420p10le), while
    4:2:2 and 4:4:4 layouts stay <= 0.0009. Keep 2e-3 for those and allow 1e-2 for 4:2:0.
    """
    return 1e-2 if (hsub, vsub) == (2, 2) else 2e-3


def _assert_torch_planar_parity(
        torch, *, width, height, depth, hsub, vsub, pixel_format, matrix, range_name,
        device, dtype, tolerance):
    intake = PlanarIntake(pixel_format, depth, hsub, vsub, matrix, range_name)
    y, u, v = _random_planes(
        depth, width, height, hsub, vsub,
        seed=width * 131 + height * 17 + depth, limited=range_name == "tv",
    )
    raw = _pack_planes(y, u, v)
    reference = unpack_planar_yuv_np(
        raw, width, height, intake=intake, chroma_kernel="swscale")
    assert reference.shape == (height, width, 3) and reference.dtype == np.float32

    utils = _torch_planar_utils(width, height, "cuda" if device == "cuda" else "cpu")
    for kind, payload in (
        ("bytes", raw),
        ("tensor", _torch_planar_payload(torch, raw, depth)),
    ):
        kwargs = dict(intake=intake, chroma_kernel="swscale", device=device)
        if dtype is not None:
            kwargs["dtype"] = dtype
        out = utils.yuv_planar_to_tensor(payload, width, height, **kwargs)
        assert tuple(out.shape) == (1, 3, height, width), (kind, tuple(out.shape))
        assert out.device.type == device, (kind, out.device)
        assert out.dtype == (torch.float16 if dtype is None else dtype), (kind, out.dtype)
        got = out.detach().to(device="cpu", dtype=torch.float32).numpy()[0].transpose(1, 2, 0)
        delta = float(np.abs(got - reference).max())
        assert delta <= tolerance, (
            kind, pixel_format, matrix, range_name, f"{width}x{height}", device, dtype, delta)


@pytest.mark.parametrize("depth,hsub,vsub,pixel_format", _TORCH_PLANAR_LAYOUTS)
@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
@pytest.mark.parametrize("range_name", ["tv", "pc"])
def test_torch_planar_unpack_float32_matches_numpy_on_cpu(
        depth, hsub, vsub, pixel_format, matrix, range_name):
    torch = pytest.importorskip("torch")
    for width, height in ((8, 6), (7, 9)):
        _assert_torch_planar_parity(
            torch,
            width=width, height=height, depth=depth, hsub=hsub, vsub=vsub,
            pixel_format=pixel_format, matrix=matrix, range_name=range_name,
            device="cpu", dtype=torch.float32, tolerance=1e-4,
        )


@pytest.mark.parametrize("depth,hsub,vsub,pixel_format", _TORCH_PLANAR_LAYOUTS)
@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
@pytest.mark.parametrize("range_name", ["tv", "pc"])
def test_torch_planar_unpack_default_fp16_matches_numpy_on_cpu(
        depth, hsub, vsub, pixel_format, matrix, range_name, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("RVE_YUV_UNPACK_FP32", raising=False)
    for width, height in ((8, 6), (7, 9)):
        _assert_torch_planar_parity(
            torch,
            width=width, height=height, depth=depth, hsub=hsub, vsub=vsub,
            pixel_format=pixel_format, matrix=matrix, range_name=range_name,
            device="cpu", dtype=None, tolerance=_fp16_tolerance(hsub, vsub),
        )


@pytest.mark.parametrize("depth,hsub,vsub,pixel_format", _TORCH_PLANAR_LAYOUTS)
@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
@pytest.mark.parametrize("range_name", ["tv", "pc"])
def test_torch_planar_unpack_matches_numpy_on_cuda(
        depth, hsub, vsub, pixel_format, matrix, range_name, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this interpreter")
    monkeypatch.delenv("RVE_YUV_UNPACK_FP32", raising=False)
    for dtype, tolerance in ((torch.float32, 1e-4), (None, _fp16_tolerance(hsub, vsub))):
        _assert_torch_planar_parity(
            torch,
            width=7, height=9, depth=depth, hsub=hsub, vsub=vsub,
            pixel_format=pixel_format, matrix=matrix, range_name=range_name,
            device="cuda", dtype=dtype, tolerance=tolerance,
        )
