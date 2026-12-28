"""10-bit SDR packed-YUV frames in the interpolation / scene-detection path.

`FFmpegRead` emits packed planar `yuv420p10le` bytes for 10-bit SDR sources
(`high_bitdepth=True, hdr_mode=False`) and tags the Frame `yuv10_input=True`.
`Frame.get_frame_tensor()` converts those bytes with `yuv420p10_to_tensor`, but
the numpy/scene-detection path used `get_frame_np()` -> `_bytes_to_np()`, which
assumed 3-channel RGB and died with `ValueError: cannot reshape array of size
W*H*3 into shape (H, W, 3)` on the first interpolated frame (measured
2026-12-26, `Untitled1.mov`, 1440x1080 yuv420p10le).

These tests pin the numpy conversion against the tensor conversion's BT.709
limited-range semantics, the scene-detect consumer, the 8-bit/HDR byte paths,
and packed payload resize/clone behaviour. They run with numpy only: torch and
cv2 are stubbed when the interpreter does not carry them.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest


# The numpy reference of TorchUtils.yuv420p10_to_tensor: BT.709 limited range,
# bilinear chroma upsampling with align_corners=False, full-range RGB in [0, 1].
_KR, _KB = 0.2126, 0.0722
_D = 1.0 - _KR - _KB


def _bilinear_upsample(plane: np.ndarray, height: int, width: int) -> np.ndarray:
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


def _reference_yuv10_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    height, width = y.shape
    yy = (y.astype(np.float32) - 64.0) / 876.0
    uu = (_bilinear_upsample(u.astype(np.float32), height, width) - 512.0) / 896.0
    vv = (_bilinear_upsample(v.astype(np.float32), height, width) - 512.0) / 896.0
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = yy + 2.0 * (1.0 - _KR) * vv
    rgb[..., 2] = yy + 2.0 * (1.0 - _KB) * uu
    rgb[..., 1] = (
        yy
        - 2.0 * _KR * (1.0 - _KR) / _D * vv
        - 2.0 * _KB * (1.0 - _KB) / _D * uu
    )
    return np.clip(rgb, 0.0, 1.0)


def _packed_yuv10(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    return np.concatenate((y.reshape(-1), u.reshape(-1), v.reshape(-1))).astype(np.uint16).tobytes()


@pytest.fixture()
def frame_module():
    """Load Frame with the canonical backend logging handler installed first.

    Importing the backend utils under a second module identity installs a duplicate
    `_EndInplaceLineFilter` class on the single "RVE" logger, which breaks
    `backend/tests/unit_tests/test_progress_line.py` when this file runs first.
    """
    import backend.rve_backend.utils.util  # noqa: F401
    from backend.rve_backend.utils import frame
    return frame


def _make_frame(frame_module, width: int, height: int, payload: bytes, *,
                high_bitdepth: bool, yuv10_input: bool = False,
                hdr_mode: bool = False):
    frame = frame_module.Frame(
        backend="onnx", width=width, height=height, device="cpu", gpu_id=0,
        hdr_mode=hdr_mode, dtype="float32", high_bitdepth=high_bitdepth,
    )
    frame.yuv10_input = yuv10_input
    frame.set_frame_bytes(payload)
    return frame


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
def scene_detect_module(frame_module, monkeypatch):
    """The real SceneDetect module, with a minimal cv2 stand-in when cv2 is absent.

    Never pops modules out of ``sys.modules``: reloading ``util`` would re-run its logging
    handler installation and leak a second module object into other tests.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        cv2 = None
    # Another test module may have installed an empty `cv2` stub at collection time
    # (test_reuse_seed_shape.py); treat a cv2 without `resize` as absent.
    stub = None if cv2 is not None and hasattr(cv2, "resize") else _cv2_stub()
    if stub is not None:
        monkeypatch.setitem(sys.modules, "cv2", stub)
        # Patch every alias of the three cv2-consuming modules already imported (importlib mode can
        # hold more than one module object from the same file).
        for name, target in list(sys.modules.items()):
            if name.endswith(("utils.scene_detect", "utils.py_scene_detect_utils", "utils.util")):
                if not hasattr(getattr(target, "cv2", None), "resize"):
                    monkeypatch.setitem(vars(target), "cv2", stub)

    from backend.rve_backend.utils import scene_detect as module
    return module


def test_yuv10_input_get_frame_np_decodes_packed_planes(frame_module):
    """The exact 1440x1080 payload geometry from the 10-bit SDR read pipe must not reshape-fail."""
    width, height = 1440, 1080
    y = np.full((height, width), 940, dtype=np.uint16)
    u = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    frame = _make_frame(frame_module, width, height, _packed_yuv10(y, u, v),
                        high_bitdepth=True, yuv10_input=True)

    arr = frame.get_frame_np()
    assert arr.shape == (height, width, 3)
    assert arr.dtype == np.uint16
    expected = _reference_yuv10_rgb(y, u, v)
    np.testing.assert_allclose(arr.astype(np.float32) / 65535.0, expected, atol=2.0 / 65535.0)
    # Limited-range white (Y=940, U=V=512) -> full-range white in sdr.
    sdr = frame.get_np_sdr()
    assert sdr.dtype == np.uint8
    assert sdr.shape == (height, width, 3)
    assert int(sdr[10, 10, 0]) >= 253


def test_yuv10_input_preserves_chroma_and_luma_levels(frame_module):
    """Chroma upsampling and BT.709 coefficients match the tensor path, not raw YUV bytes."""
    width, height = 8, 6
    y = np.array([[64, 256, 512, 768, 940, 64, 256, 512]] * height, dtype=np.uint16)
    u = np.array([[640, 384, 640, 384], [384, 640, 384, 640], [512, 512, 512, 512]], dtype=np.uint16)
    v = np.array([[640, 640, 384, 384], [512, 384, 512, 640], [640, 384, 512, 512]], dtype=np.uint16)
    frame = _make_frame(frame_module, width, height, _packed_yuv10(y, u, v),
                        high_bitdepth=True, yuv10_input=True)

    arr = frame.get_frame_np()
    expected = _reference_yuv10_rgb(y, u, v)
    np.testing.assert_allclose(arr.astype(np.float32) / 65535.0, expected, atol=2.0 / 65535.0)
    assert frame.get_frame_bytes() == _packed_yuv10(y, u, v)
    # It is RGB, never the planar YUV reinterpreted as three channels.
    assert not np.array_equal(arr[..., 0], y)


def test_pyscenedetect_consumes_yuv10_input_frames(scene_detect_module, frame_module):
    """The failing stack: PySceneDetect.sceneDetect -> get_np_sdr -> get_frame_np."""
    PySceneDetect = scene_detect_module.PySceneDetect
    width, height = 16, 12
    y_dark = np.full((height, width), 128, dtype=np.uint16)
    y_bright = np.full((height, width), 900, dtype=np.uint16)
    u = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v = np.full((height // 2, width // 2), 512, dtype=np.uint16)

    detector = PySceneDetect(threshold=2)
    first = _make_frame(frame_module, width, height, _packed_yuv10(y_dark, u, v),
                        high_bitdepth=True, yuv10_input=True)
    first.pts = 0.0
    assert detector.sceneDetect(first) is False

    second = _make_frame(frame_module, width, height, _packed_yuv10(y_bright, u, v),
                         high_bitdepth=True, yuv10_input=True)
    second.pts = 1.0 / 24.0
    assert detector.sceneDetect(second) is True
    assert detector.frameNum == 2
    # Frame identity and cached payload are untouched by detection.
    assert first.pts == 0.0 and second.pts == 1.0 / 24.0


@pytest.mark.parametrize("high_bitdepth, dtype, bpp", [
    (False, np.uint8, 1),
    (True, np.uint16, 2),
])
def test_rgb_byte_paths_unchanged(frame_module, high_bitdepth, dtype, bpp):
    """8-bit RGB24 and HDR RGB48 frames keep their exact existing conversion."""
    width, height = 4, 3
    arr = np.arange(height * width * 3, dtype=np.int64).reshape(height, width, 3)
    arr = (arr % (256 if bpp == 1 else 65536)).astype(dtype)
    raw = arr.tobytes()
    frame = _make_frame(frame_module, width, height, raw, high_bitdepth=high_bitdepth)

    np.testing.assert_array_equal(frame.get_frame_np(), arr)
    assert frame.get_frame_bytes() == raw
    if high_bitdepth:
        expected_sdr = (np.clip(arr.astype(np.float32) / 65535.0, 0, 1) * 255).astype(np.uint8)
        np.testing.assert_array_equal(frame.get_np_sdr(), expected_sdr)
    else:
        np.testing.assert_array_equal(frame.get_np_sdr(), arr)


def test_yuv10_input_resize_frame_keeps_packed_payload(scene_detect_module, frame_module):
    """resize_frame on packed 10-bit bytes stays packed (never RGB bytes with yuv10_input set)."""
    from backend.rve_backend.utils.util import resize_image_np

    width, height = 8, 6
    y = np.arange(height * width, dtype=np.uint16).reshape(height, width)
    u = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v = np.full((height // 2, width // 2), 640, dtype=np.uint16)
    frame = _make_frame(frame_module, width, height, _packed_yuv10(y, u, v),
                        high_bitdepth=True, yuv10_input=True)

    frame.resize_frame(4, 3)
    assert (frame.width, frame.height) == (4, 3)
    assert frame.yuv10_input is True
    arr = frame.get_frame_np()
    assert arr.shape == (3, 4, 3)
    assert arr.dtype == np.uint16
    assert resize_image_np(y, 4, 3).shape == (3, 4)


def test_cloned_yuv10_bytes_carry_the_intake_contract(frame_module):
    """W5b contract change: Frame.clone() carries the intake descriptor/tag, not a length sniff.

    The old contract dropped ``yuv10_input`` on clone and relied on the packed payload length
    to re-identify the layout; that fails for 8-bit 4:4:4 (3 bytes/px == RGB24), so both the
    legacy tag and the explicit descriptor now survive clone().
    """
    width, height = 8, 6
    y = np.full((height, width), 940, dtype=np.uint16)
    u = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    frame = _make_frame(frame_module, width, height, _packed_yuv10(y, u, v),
                        high_bitdepth=True, yuv10_input=True)

    clone = frame.clone()
    assert clone.yuv10_input is True
    assert clone.yuv_input is None
    arr = clone.get_frame_np()
    assert arr.shape == (height, width, 3)
    assert arr.dtype == np.uint16
    np.testing.assert_allclose(arr.astype(np.float32) / 65535.0,
                               _reference_yuv10_rgb(y, u, v), atol=2.0 / 65535.0)


def test_malformed_yuv10_payload_names_the_error(frame_module):
    """A truncated packed payload fails with a named geometry error, never an opaque reshape."""
    frame = _make_frame(frame_module, 1440, 1080, b"\x00" * 1234,
                        high_bitdepth=True, yuv10_input=True)
    with pytest.raises(ValueError, match="yuv420p10le"):
        frame.get_frame_np()


def test_interpolation_loop_seam_with_yuv10_frames(scene_detect_module, frame_module):
    """The render loop's detect -> interpolate -> emit sequence over 10-bit SDR frames.

    Mirrors ``RenderVideo._render_loop`` lines 3760-3793 with a numpy-only interpolation
    double: scene detection consumes ``get_np_sdr()``, the interpolation double consumes
    the decoded RGB and yields two derived frames per source, and source PTS is carried
    by the renderer's ``_note_written_pts`` rather than mutated on the emitted frames.
    """
    SceneDetect = scene_detect_module.SceneDetect
    width, height = 16, 12
    detector = SceneDetect(
        sceneChangeMethod="pyscenedetect", sceneChangeSensitivity=3.0,
        width=width, height=height,
    )
    u = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    v = np.full((height // 2, width // 2), 512, dtype=np.uint16)
    levels = [128, 140, 900]
    emitted = []
    for index, level in enumerate(levels):
        y = np.full((height, width), level, dtype=np.uint16)
        frame = _make_frame(frame_module, width, height, _packed_yuv10(y, u, v),
                            high_bitdepth=True, yuv10_input=True)
        frame.pts = index / 24.0
        transition = detector.detect(frame)
        rgb = frame.get_np_sdr()
        assert rgb.shape == (height, width, 3) and rgb.dtype == np.uint8
        assert 0 <= int(rgb[0, 0, 0]) <= 255
        # Interpolation factor 2: two derived pictures for each source frame,
        # sharing the source's presentation time (render_video._note_written_pts).
        for _ in range(2):
            out = frame.get_dummy_frame()
            out.set_frame_np(rgb.copy())
            out.yuv10_output = frame.high_bitdepth
            emitted.append((out, frame.pts, transition))

    assert len(emitted) == 6
    assert [pts for _, pts, _ in emitted] == [0.0, 0.0, 1 / 24, 1 / 24, 2 / 24, 2 / 24]
    assert all(out.yuv10_output is True and out.high_bitdepth is True
               for out, _, _ in emitted)
    assert emitted[-1][2] is True  # the jump from 140 -> 900 is a scene cut


def _fake_prefetch_frame(frame_module, width: int, height: int, *,
                         high_bitdepth: bool, level: float):
    """Frame after `_upload_worker` called `get_frame_tensor()` on a 0..1 float tensor.

    `_torch_utils.tensor_to_np` is `tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()`,
    which for a float16 `(1, 3, H, W)` tensor yields a NON-CONTIGUOUS float16
    `(H, W, 3)` view in [0, 1]. No torch or cv2 is needed to reproduce that shape.
    """
    frame = frame_module.Frame(
        backend="onnx", width=width, height=height, device="cpu", gpu_id=0,
        hdr_mode=False, dtype="float16", high_bitdepth=high_bitdepth,
    )
    chw = np.full((3, height, width), level, dtype=np.float16)
    noncontiguous = chw.transpose(1, 2, 0)
    assert not noncontiguous.flags["C_CONTIGUOUS"]
    frame.set_frame_np(noncontiguous)
    frame.pts = 0.041666666666666664
    return frame, chw


def _assert_cv2_compatible(arr: np.ndarray):
    """cv2's Python binding rejects non-contiguous arrays (`resize.cpp:4086`)."""
    assert arr.dtype == np.uint8
    assert arr.ndim == 3 and arr.shape[2] == 3
    assert arr.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("high_bitdepth", [False, True])
def test_prefetched_float_tensor_returns_contiguous_uint8_sdr(frame_module, high_bitdepth):
    """The upload-prefetch path must satisfy get_np_sdr's uint8 SDR contract for 8- and 10-bit."""
    width, height = 8, 6
    frame, _ = _fake_prefetch_frame(frame_module, width, height,
                                    high_bitdepth=high_bitdepth, level=0.5)

    sdr = frame.get_np_sdr()
    _assert_cv2_compatible(sdr)
    np.testing.assert_array_equal(sdr, np.full((height, width, 3), 128, dtype=np.uint8))
    assert frame.pts == 0.041666666666666664


@pytest.mark.parametrize("high_bitdepth", [False, True])
def test_prefetched_float_tensor_sdr_uses_scene_detect_resize(
        scene_detect_module, frame_module, high_bitdepth):
    """PySceneDetect's cv2.resize call must not see the prefetched float16 view."""
    width, height = 8, 6
    for level, expected in [(0.0, 0), (0.5, 128), (1.0, 255)]:
        frame, _ = _fake_prefetch_frame(frame_module, width, height,
                                        high_bitdepth=high_bitdepth, level=level)
        sdr = frame.get_np_sdr()
        _assert_cv2_compatible(sdr)
        resized = scene_detect_module.cv2.resize(sdr, (640, 360))
        assert resized.dtype == np.uint8
        assert int(resized[0, 0, 0]) == expected


def test_prefetched_float_tensor_sdr_preserves_channel_order(frame_module):
    """Channel order stays (R, G, B) as on the non-prefetched bytes path."""
    width, height = 2, 2
    frame = frame_module.Frame(
        backend="onnx", width=width, height=height, device="cpu", gpu_id=0,
        hdr_mode=False, dtype="float16", high_bitdepth=False,
    )
    chw = np.array([[[0.0, 0.25], [0.5, 0.75]],
                    [[0.5, 0.75], [1.0, 0.0]],
                    [[1.0, 0.0], [0.0, 0.5]]], dtype=np.float16)
    frame.set_frame_np(chw.transpose(1, 2, 0))
    sdr = frame.get_np_sdr()
    _assert_cv2_compatible(sdr)
    np.testing.assert_array_equal(
        sdr[0], np.array([[0, 128, 255], [64, 191, 0]], dtype=np.uint8)
    )


@pytest.mark.parametrize("high_bitdepth", [False, True])
def test_tensor_cached_frame_get_np_sdr_via_tensor_to_np(
        frame_module, monkeypatch, high_bitdepth):
    """End-to-end cache path: prefetched `_tensor` -> `tensor_to_np` -> `get_np_sdr`.

    Mirrors `TorchUtils.tensor_to_np` (`squeeze(0).permute(1, 2, 0).cpu().numpy()`)
    with numpy only, leaving `get_frame_np` untouched.
    """
    width, height = 4, 3

    class _FakeTensor:
        def __init__(self, chw):
            self._chw = chw

        def squeeze(self, dim):
            assert dim == 0
            return _FakeTensor(self._chw.squeeze(dim))

        def permute(self, *dims):
            assert dims == (1, 2, 0)
            return _FakeTensor(self._chw.transpose(*dims))

        def cpu(self):
            return self

        def numpy(self):
            return self._chw

    class _FakeTorchUtils:
        @staticmethod
        def tensor_to_np(tensor):
            return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    monkeypatch.setattr(frame_module, "_torch_utils", _FakeTorchUtils)
    frame = frame_module.Frame(
        backend="onnx", width=width, height=height, device="cpu", gpu_id=0,
        hdr_mode=False, dtype="float16", high_bitdepth=high_bitdepth,
    )
    chw = np.full((1, 3, height, width), 0.75, dtype=np.float16)
    frame.set_frame_tensor(_FakeTensor(chw), sync=False)
    assert not frame.get_frame_np().flags["C_CONTIGUOUS"]

    sdr = frame.get_np_sdr()
    _assert_cv2_compatible(sdr)
    np.testing.assert_array_equal(sdr, np.full((height, width, 3), 191, dtype=np.uint8))
    assert frame.pts is None

