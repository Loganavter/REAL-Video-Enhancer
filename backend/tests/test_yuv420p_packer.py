"""Standalone RGB24 -> packed planar yuv420p packer (`utils/Yuv420pPacker.py`).

Locks the pure-NumPy packer's contract without torch:

* neutral / saturated reference triples (white, black, red, green, blue) and
  all-zero / all-max buffers against the limited-range BT.709 maths;
* BT.709 / BT.601 / BT.2020 coefficient sets;
* odd geometries (1x1, 3x3, 5x7) with replicate-padded 2x2 chroma averaging;
* input forms: bytes / bytearray / memoryview / HWC ndarray / flat ndarray,
  plus named ``ValueError`` refusals naming the declared geometry;
* a pure-Python scalar reference formula for arbitrary frames (the independent
  oracle used on a torch-less interpreter);
* torch parity against ``TorchUtils.tensor_to_yuv420p`` when torch is
  importable (skipped otherwise; the system interpreter here has no torch).

No wall-clock assertions here; the packer is pure function + vectorized numpy.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

np = pytest.importorskip("numpy")

from rve_backend.utils.Yuv420pPacker import pack_rgb24_to_yuv420p  # noqa: E402

BT709 = (0.2126, 0.7152, 0.0722)
BT601 = (0.299, 0.587, 0.114)
BT2020 = (0.2627, 0.6780, 0.0593)
MATRICES = (("bt709", BT709), ("bt601", BT601), ("bt2020", BT2020))

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)


def _scalar_reference(rgb: bytes, width: int, height: int, coeffs=BT709) -> bytes:
    """Pure-Python per-pixel reference of the limited-range 4:2:0 formula.

    Deliberately scalar and loop-based: it shares no vectorized code with the
    packer, and implements replicate padding + 2x2 chroma averaging explicitly.
    """
    kr, kg, kb = (float(c) for c in coeffs)

    def quantize(value: float, scale: float, offset: float, low: int, high: int) -> int:
        code = round(value * scale + offset)
        return max(low, min(high, code))

    luma = []
    cb_plane = []
    cr_plane = []
    for row in range(height):
        for col in range(width):
            base = (row * width + col) * 3
            r = rgb[base] / 255.0
            g = rgb[base + 1] / 255.0
            b = rgb[base + 2] / 255.0
            y = kr * r + kg * g + kb * b
            cb = (b - y) * 0.5 / (1.0 - kb)
            cr = (r - y) * 0.5 / (1.0 - kr)
            luma.append(quantize(y, 219.0, 16.0, 16, 235))
            cb_plane.append(cb)
            cr_plane.append(cr)

    chroma_height = (height + 1) // 2
    chroma_width = (width + 1) // 2

    def sample(plane, row, col):
        row = min(row, height - 1)  # replicate pad on odd edges
        col = min(col, width - 1)
        return plane[row * width + col]

    u_plane = []
    v_plane = []
    for cy in range(chroma_height):
        for cx in range(chroma_width):
            row, col = cy * 2, cx * 2
            cb = sum(
                sample(cb_plane, row + dy, col + dx)
                for dy in (0, 1)
                for dx in (0, 1)
            ) * 0.25
            cr = sum(
                sample(cr_plane, row + dy, col + dx)
                for dy in (0, 1)
                for dx in (0, 1)
            ) * 0.25
            u_plane.append(quantize(cb, 224.0, 128.0, 16, 240))
            v_plane.append(quantize(cr, 224.0, 128.0, 16, 240))

    return bytes(luma + u_plane + v_plane)


def _solid(value: tuple[int, int, int], width: int, height: int) -> bytes:
    return bytes(value) * (width * height)


def _constant_planes(payload: bytes, width: int, height: int):
    chroma_height = (height + 1) // 2
    chroma_width = (width + 1) // 2
    y_size = width * height
    c_size = chroma_height * chroma_width
    return (
        payload[:y_size],
        payload[y_size:y_size + c_size],
        payload[y_size + c_size:],
    )


class TestReferenceTriples:
    @pytest.mark.parametrize(
        "colour, expected",
        [
            (WHITE, (235, 128, 128)),
            (BLACK, (16, 128, 128)),
            (RED, (63, 102, 240)),
            (GREEN, (173, 42, 26)),
            (BLUE, (32, 240, 118)),
        ],
    )
    def test_bt709_known_triples(self, colour, expected):
        for width, height in ((2, 2), (1, 1), (3, 3)):
            payload = pack_rgb24_to_yuv420p(_solid(colour, width, height), width, height)
            y, u, v = _constant_planes(payload, width, height)
            assert (y[0], u[0], v[0]) == expected
            # a solid frame has constant planes everywhere
            assert set(y) == {expected[0]}
            assert set(u) == {expected[1]}
            assert set(v) == {expected[2]}

    def test_all_zero_and_all_max_bytes(self):
        zero = pack_rgb24_to_yuv420p(bytes(4 * 6 * 3), 4, 6)
        assert zero == bytes([16]) * (4 * 6) + bytes([128]) * (2 * 3 * 2)

        maxed = pack_rgb24_to_yuv420p(b"\xff" * (4 * 6 * 3), 4, 6)
        assert maxed == bytes([235]) * (4 * 6) + bytes([128]) * (2 * 3 * 2)

    def test_ramps_clamp_to_limited_range(self):
        width, height = 64, 4
        ramp = np.zeros((height, width, 3), dtype=np.uint8)
        ramp[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
        ramp[..., 1] = ramp[..., 0]
        ramp[..., 2] = ramp[..., 0]
        payload = pack_rgb24_to_yuv420p(ramp, width, height)
        y = np.frombuffer(payload[:width * height], dtype=np.uint8)
        assert y.min() >= 16 and y.max() <= 235
        # neutral grey stays chroma-neutral across the whole ramp
        chroma = np.frombuffer(payload[width * height:], dtype=np.uint8)
        assert np.all(chroma == 128)
        # luma is monotonic non-decreasing along the ramp
        assert np.all(np.diff(y.reshape(height, width).astype(np.int16), axis=1) >= 0)

        channel_ramp = np.stack(
            [
                np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1)),
                np.zeros((height, width), dtype=np.uint8),
                np.full((height, width), 255, dtype=np.uint8),
            ],
            axis=-1,
        )
        out = pack_rgb24_to_yuv420p(channel_ramp, width, height)
        assert out == _scalar_reference(channel_ramp.tobytes(), width, height)
        y_c = np.frombuffer(out[:width * height], dtype=np.uint8)
        u_c = np.frombuffer(out[width * height:width * height + (width // 2) * (height // 2)],
                            dtype=np.uint8)
        v_c = np.frombuffer(out[width * height + (width // 2) * (height // 2):],
                            dtype=np.uint8)
        assert 16 <= y_c.min() and y_c.max() <= 235
        assert 16 <= u_c.min() and u_c.max() <= 240
        assert 16 <= v_c.min() and v_c.max() <= 240


class TestCoefficientSets:
    @pytest.mark.parametrize("name, coeffs", MATRICES)
    def test_matches_scalar_reference(self, name, coeffs):
        rng = np.random.default_rng(20261228)
        for width, height in ((8, 6), (5, 7), (1, 1), (3, 3), (17, 9)):
            frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            got = pack_rgb24_to_yuv420p(frame, width, height, coeffs=coeffs)
            want = _scalar_reference(frame.tobytes(), width, height, coeffs=coeffs)
            assert got == want, f"{name} mismatch at {width}x{height}"

    def test_coefficients_change_the_result(self):
        green = _solid(GREEN, 2, 2)
        y709 = pack_rgb24_to_yuv420p(green, 2, 2, coeffs=BT709)[0]
        y601 = pack_rgb24_to_yuv420p(green, 2, 2, coeffs=BT601)[0]
        y2020 = pack_rgb24_to_yuv420p(green, 2, 2, coeffs=BT2020)[0]
        assert (y709, y601, y2020) == (173, 145, 164)

    def test_coefficient_validation(self):
        frame = _solid(BLACK, 2, 2)
        for bad in ((0.2126, 0.7152), (0.2126, 0.7152, 0.0722, 0.0), "709",
                    (0.2126, float("nan"), 0.0722), (-0.1, 0.7, 0.4), (0.2, 0.7, 1.0)):
            with pytest.raises(ValueError, match="coeffs"):
                pack_rgb24_to_yuv420p(frame, 2, 2, coeffs=bad)


class TestOddGeometry:
    @pytest.mark.parametrize("width, height", [(1, 1), (1, 2), (2, 1), (3, 3), (5, 7), (7, 5), (16, 9)])
    def test_geometry_and_replicate_padding(self, width, height):
        rng = np.random.default_rng(width * 100 + height)
        frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        payload = pack_rgb24_to_yuv420p(frame, width, height)
        chroma_height = (height + 1) // 2
        chroma_width = (width + 1) // 2
        assert len(payload) == width * height + 2 * chroma_width * chroma_height
        y, u, v = _constant_planes(payload, width, height)
        assert len(y) == width * height
        assert len(u) == chroma_width * chroma_height
        assert len(v) == chroma_width * chroma_height
        assert payload == _scalar_reference(frame.tobytes(), width, height)

    def test_odd_edge_replicates_last_row_and_column(self):
        # 3x3: the bottom-right 2x2 chroma block contains the last pixel replicated
        # into 3 of its 4 samples, so its chroma is not an average with zero padding.
        width = height = 3
        frame = np.zeros((3, 3, 3), dtype=np.uint8)
        frame[:2, :2] = (0, 0, 0)
        frame[2, 2] = RED
        payload = pack_rgb24_to_yuv420p(frame, 3, 3)
        _, u, v = _constant_planes(payload, 3, 3)
        # 2x2 chroma layout: block (1,1) averages 3 red samples + 1 black sample
        assert payload == _scalar_reference(frame.tobytes(), 3, 3)
        assert (u[3], v[3]) != (128, 128)


class TestInputForms:
    def _frame(self):
        rng = np.random.default_rng(7)
        return rng.integers(0, 256, size=(5, 7, 3), dtype=np.uint8)

    def test_hwc_flat_bytes_bytearray_memoryview_parity(self):
        frame = self._frame()
        width, height = 7, 5
        expected = pack_rgb24_to_yuv420p(frame, width, height)
        assert pack_rgb24_to_yuv420p(frame.tobytes(), width, height) == expected
        assert pack_rgb24_to_yuv420p(bytearray(frame.tobytes()), width, height) == expected
        assert pack_rgb24_to_yuv420p(memoryview(frame.tobytes()), width, height) == expected
        assert pack_rgb24_to_yuv420p(frame.reshape(-1), width, height) == expected
        assert pack_rgb24_to_yuv420p(np.ascontiguousarray(frame), width, height) == expected

    def test_non_uint8_memoryview_format_is_read_as_bytes(self):
        frame = self._frame()
        width, height = 7, 5
        expected = pack_rgb24_to_yuv420p(frame, width, height)
        signed_view = memoryview(frame.tobytes()).cast("b")
        assert pack_rgb24_to_yuv420p(signed_view, width, height) == expected

    def test_does_not_mutate_input(self):
        frame = self._frame()
        before = frame.copy()
        pack_rgb24_to_yuv420p(frame, 7, 5)
        assert np.array_equal(frame, before)

    @pytest.mark.parametrize("bad_width, bad_height", [(0, 4), (4, 0), (-2, 4), (4, -1),
                                                       (4.0, 4), (True, 4)])
    def test_invalid_dimensions(self, bad_width, bad_height):
        with pytest.raises(ValueError, match="must be"):
            pack_rgb24_to_yuv420p(bytes(4 * 4 * 3), bad_width, bad_height)

    def test_wrong_bytes_size_names_declared_geometry(self):
        with pytest.raises(ValueError, match=r"declared 4x3 RGB24 \(36 bytes\).*got 35 bytes"):
            pack_rgb24_to_yuv420p(bytes(35), 4, 3)
        with pytest.raises(ValueError, match=r"declared 4x3"):
            pack_rgb24_to_yuv420p(memoryview(bytes(40)), 4, 3)

    def test_wrong_array_shape_and_dtype_names_declared_geometry(self):
        with pytest.raises(ValueError, match=r"declared 4x3 RGB24.*\(3, 4, 3\).*\(2, 4, 3\)"):
            pack_rgb24_to_yuv420p(np.zeros((2, 4, 3), dtype=np.uint8), 4, 3)
        with pytest.raises(ValueError, match=r"declared 4x3 RGB24.*36 uint8.*35"):
            pack_rgb24_to_yuv420p(np.zeros(35, dtype=np.uint8), 4, 3)
        with pytest.raises(ValueError, match=r"declared 4x3.*uint8"):
            pack_rgb24_to_yuv420p(np.zeros((3, 4, 3), dtype=np.float32), 4, 3)
        with pytest.raises(ValueError, match=r"declared 4x3"):
            pack_rgb24_to_yuv420p(np.zeros((3, 4), dtype=np.uint8), 4, 3)

    def test_non_contiguous_flat_array_is_rejected(self):
        interleaved = np.zeros(4 * 3 * 3 * 2, dtype=np.uint8)
        view = interleaved[::2]
        assert not view.flags["C_CONTIGUOUS"]
        with pytest.raises(ValueError, match=r"declared 4x3.*C-contiguous"):
            pack_rgb24_to_yuv420p(view, 4, 3)

    def test_unsupported_type_is_rejected(self):
        with pytest.raises(TypeError, match="declared 1x1"):
            pack_rgb24_to_yuv420p([0, 0, 0], 1, 1)


class TestStandaloneImport:
    def test_module_imports_without_torch_or_qt(self):
        code = (
            "import sys;"
            f"sys.path.insert(0, {BACKEND_DIR!r});"
            "from rve_backend.utils.Yuv420pPacker import pack_rgb24_to_yuv420p;"
            "out = pack_rgb24_to_yuv420p(bytes(12), 2, 2);"
            "assert len(out) == 6;"
            "assert 'torch' not in sys.modules, 'torch imported';"
            "assert 'PySide6' not in sys.modules, 'PySide6 imported';"
            "print('ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=BACKEND_DIR,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "ok"


class TestTorchParity:
    """Parity against `TorchUtils.tensor_to_yuv420p` (fp16 reference).

    The system interpreter running this suite has no torch, so the test skips
    there; in a torch-capable interpreter it compares random frames for each
    matrix and reports the measured max/mean channel delta. The base
    `tensor_to_yuv420p` hardcodes BT.709, so non-709 matrices are compared only
    when the packer accepts a matrix/coeffs selector (single-matrix fallback).
    """

    @staticmethod
    def _torch_pack(frame, matrix_name, coeffs):
        import torch
        from rve_backend.pytorch.torch_utils import TorchUtils

        height, width = frame.shape[:2]
        utils = TorchUtils(width=width, height=height, device_type="cpu",
                           hdr_mode=False, high_bitdepth=False)
        tensor = torch.from_numpy(frame.copy()).float().div(255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        kwargs = {}
        if matrix_name != "bt709":
            # W1 may add a matrix selector to the torch packer; use it when present.
            import inspect
            params = inspect.signature(utils.tensor_to_yuv420p).parameters
            for candidate in ("matrix", "coeffs"):
                if candidate in params:
                    kwargs[candidate] = matrix_name if candidate == "matrix" else coeffs
                    break
            else:
                pytest.skip(
                    "TorchUtils.tensor_to_yuv420p at this base has no matrix selector; "
                    f"cannot compare {matrix_name} against the torch packer"
                )
        packed = utils.tensor_to_yuv420p(tensor, **kwargs)
        # With dest=None the packer returns a freshly allocated host ndarray; with a dest
        # buffer it returns a tensor. Accept either form here.
        if hasattr(packed, "cpu"):
            packed = packed.cpu().numpy()
        return np.asarray(packed, dtype=np.uint8).tobytes()

    @pytest.mark.parametrize("name, coeffs", MATRICES)
    def test_random_frames_match_torch(self, name, coeffs):
        pytest.importorskip("torch")
        try:
            import rve_backend.pytorch.torch_utils  # noqa: F401
        except Exception as error:  # pragma: no cover - environment dependent
            pytest.skip(f"TorchUtils unavailable: {error}")
        rng = np.random.default_rng(20261228)
        max_delta = 0
        deltas = []
        for width, height in ((8, 6), (5, 7), (1, 1), (3, 3), (17, 9), (32, 24)):
            frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            got = np.frombuffer(
                pack_rgb24_to_yuv420p(frame, width, height, coeffs=coeffs), dtype=np.uint8
            ).astype(np.int16)
            ref = np.frombuffer(
                self._torch_pack(frame, name, coeffs), dtype=np.uint8
            ).astype(np.int16)
            assert got.shape == ref.shape
            delta = np.abs(got - ref)
            deltas.append(delta)
            max_delta = max(max_delta, int(delta.max()))
        all_deltas = np.concatenate(deltas)
        print(
            f"{name}: max delta {max_delta}, mean {float(all_deltas.mean()):.4f}, "
            f"nonzero {int(np.count_nonzero(all_deltas))}/{all_deltas.size}"
        )
        assert max_delta <= 1
