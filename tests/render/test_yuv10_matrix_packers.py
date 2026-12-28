"""Matrix-aware 10-bit YUV packers (NumPy reference, fp16 TorchUtils, int8 tail helper).

The pure host tests run on a torch-less worker interpreter: `pack_rgb_to_yuv420p10_np`
solid colours for bt709/bt601/bt2020, alias equality, the documented bt709 fallback for
unknown names, and the `int8_body.yuv10_luma_coefficients` helper (loaded from the body
source so no torch/triton import is needed). The torch-gated tests skip cleanly when torch
is unavailable and are the supervisor's evidence for the fp16 packer; no timings are
asserted.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from backend.rve_backend.utils.frame import pack_rgb_to_yuv420p10_np
from backend.rve_backend.utils.YuvMatrices import luma_coefficients, normalize_matrix

ROOT = Path(__file__).resolve().parents[2]
BODY_PATH = ROOT / "backend" / "rve_backend" / "pytorch" / "compact" / "int8_body.py"

#: Matrix-independent limited-range endpoints in 10-bit codes (Y 64..940, chroma 64..960, 512 neutral).
WHITE = (940, 512, 512)
BLACK = (64, 512, 512)

#: Expected (Y, U, V) for a solid primary in each matrix's limited-range 10-bit codes.
SOLID_PRIMARIES = {
    "bt709": {
        "red": (250, 409, 960),
        "green": (691, 167, 105),
        "blue": (127, 960, 471),
        "white": WHITE,
        "black": BLACK,
    },
    "bt601": {
        "red": (326, 361, 960),
        "green": (578, 215, 137),
        "blue": (164, 960, 439),
        "white": WHITE,
        "black": BLACK,
    },
    "bt2020": {
        "red": (294, 387, 960),
        "green": (658, 189, 100),
        "blue": (116, 960, 476),
        "white": WHITE,
        "black": BLACK,
    },
}

_SOLID_RGB8 = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


def _solid_rgb8(rgb, height=2, width=2):
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[...] = rgb
    return arr


def _codes(packed, height=2, width=2):
    """First Y, U and V sample of a uniform packed yuv420p10le frame."""
    n = height * width
    c = ((width + 1) // 2) * ((height + 1) // 2)
    arr = np.asarray(packed, dtype=np.uint16)
    assert arr.size == n + 2 * c
    y = arr[:n]
    u = arr[n:n + c]
    v = arr[n + c:]
    assert np.all(y == y[0]) and np.all(u == u[0]) and np.all(v == v[0])
    return int(y[0]), int(u[0]), int(v[0])


# ---------------------------------------------------------------------------------------------
# Pure host: NumPy 10-bit packer
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
@pytest.mark.parametrize("colour", ["red", "green", "blue", "white", "black"])
def test_pack_rgb_to_yuv420p10_np_solid_colours_match_each_matrix(matrix, colour):
    got = _codes(pack_rgb_to_yuv420p10_np(_solid_rgb8(_SOLID_RGB8[colour]), 2, 2, matrix=matrix))
    assert got == SOLID_PRIMARIES[matrix][colour]


@pytest.mark.parametrize("alias,canonical", [
    ("smpte170m", "bt601"),
    ("SMPTE170M", "bt601"),
    ("bt470bg", "bt601"),
    ("bt.470bg", "bt601"),
    ("bt.601", "bt601"),
    ("bt2020nc", "bt2020"),
    ("BT.2020-NC", "bt2020"),
    ("bt2020c", "bt2020"),
    ("bt_2020_c", "bt2020"),
    ("BT.709", "bt709"),
    (" bt.709 ", "bt709"),
])
def test_pack_rgb_to_yuv420p10_np_aliases_are_byte_equal_to_the_canonical_matrix(alias, canonical):
    rgb = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    got = pack_rgb_to_yuv420p10_np(rgb, 2, 2, matrix=alias)
    expected = pack_rgb_to_yuv420p10_np(rgb, 2, 2, matrix=canonical)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("name", [
    None, "", "   ", "unknown", "unspecified", "darwin", "rgb", "smpte240m",
    "fcc", "bt470m", "ycgco", "chroma-derived-nc", "ictcp",
])
def test_pack_rgb_to_yuv420p10_np_unknown_names_fall_back_to_bt709(name):
    rgb = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [64, 128, 192]]], dtype=np.uint8)
    got = pack_rgb_to_yuv420p10_np(rgb, 2, 2, matrix=name)
    expected = pack_rgb_to_yuv420p10_np(rgb, 2, 2, matrix="bt709")
    np.testing.assert_array_equal(got, expected)


def test_pack_rgb_to_yuv420p10_np_bt601_changes_red_y_but_keeps_endpoints():
    """Sanity: bt601 red Y is clearly distinct from bt709/bt2020 while white/black are shared."""
    red = _solid_rgb8(_SOLID_RGB8["red"])
    y709 = _codes(pack_rgb_to_yuv420p10_np(red, 2, 2, matrix="bt709"))[0]
    y601 = _codes(pack_rgb_to_yuv420p10_np(red, 2, 2, matrix="bt601"))[0]
    y2020 = _codes(pack_rgb_to_yuv420p10_np(red, 2, 2, matrix="bt2020"))[0]
    assert y709 == 250 and y601 == 326 and y2020 == 294
    assert y709 < y2020 < y601
    for matrix in ("bt709", "bt601", "bt2020"):
        assert _codes(pack_rgb_to_yuv420p10_np(_solid_rgb8((255, 255, 255)), 2, 2, matrix=matrix)) == WHITE
        assert _codes(pack_rgb_to_yuv420p10_np(_solid_rgb8((0, 0, 0)), 2, 2, matrix=matrix)) == BLACK


# ---------------------------------------------------------------------------------------------
# Pure host: int8_body.yuv10_luma_coefficients helper (loaded from source, no torch/triton)
# ---------------------------------------------------------------------------------------------


def _load_body_helper():
    """Compile and load only `yuv10_luma_coefficients` from int8_body.py.

    `int8_body` imports torch and the Triton kernel module at module scope, which does not
    exist on a torch-less worker interpreter; extracting the single function keeps the test
    a genuine execution of the shipped helper body (including its lazy relative import).
    """
    source = BODY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    found = [n for n in functions if n.name == "yuv10_luma_coefficients"]
    assert len(found) == 1, "int8_body.py must define yuv10_luma_coefficients at module scope"
    module = ast.Module(body=found, type_ignores=[])
    namespace = {
        "__name__": "int8_body_yuv10_helper",
        "__package__": "backend.rve_backend.pytorch.compact",
    }
    exec(compile(ast.fix_missing_locations(module), str(BODY_PATH), "exec"), namespace)
    return namespace["yuv10_luma_coefficients"]


@pytest.mark.parametrize("name,expected", [
    ("bt709", (0.2126, 0.7152, 0.0722)),
    ("bt.709", (0.2126, 0.7152, 0.0722)),
    ("BT709", (0.2126, 0.7152, 0.0722)),
    ("bt601", (0.299, 0.587, 0.114)),
    ("smpte170m", (0.299, 0.587, 0.114)),
    ("SMPTE170M", (0.299, 0.587, 0.114)),
    ("bt470bg", (0.299, 0.587, 0.114)),
    ("bt2020", (0.2627, 0.6780, 0.0593)),
    ("bt2020nc", (0.2627, 0.6780, 0.0593)),
    ("bt2020c", (0.2627, 0.6780, 0.0593)),
    ("BT.2020-NC", (0.2627, 0.6780, 0.0593)),
])
def test_int8_body_yuv10_luma_coefficients_canonical_and_aliases(name, expected):
    helper = _load_body_helper()
    assert helper(name) == expected


@pytest.mark.parametrize("name", [
    None, "", "   ", "unknown", "unspecified", "reserved", "darwin", "rgb",
    "smpte240m", "fcc", "bt470m", "ycgco", "ictcp", 709,
])
def test_int8_body_yuv10_luma_coefficients_unknown_falls_back_to_bt709(name):
    helper = _load_body_helper()
    assert helper(name) == (0.2126, 0.7152, 0.0722)


def test_int8_body_tail_uses_the_yuvmatrices_helper_not_a_two_key_dict():
    source = BODY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert not any(isinstance(n, ast.Name) and n.id == "_YUV10_MATRICES" for n in ast.walk(tree)), (
        "int8_body must resolve the 10-bit tail matrix through YuvMatrices, not a two-key dict")
    assert "kr, kg, kb = yuv10_luma_coefficients(self.yuv10_matrix)" in source
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
        and ast.unparse(n.func.value) == "tail_int8_yuv10_kernel"
    ]
    assert len(calls) == 1
    keywords = {k.arg: ast.unparse(k.value) for k in calls[0].keywords if k.arg}
    for name in ("KR", "KG", "KB"):
        assert name in keywords, f"10-bit tail launch lost {name}"


# ---------------------------------------------------------------------------------------------
# Torch-gated: fp16 TorchUtils.tensor_to_yuv420p10 parity with the NumPy reference
# ---------------------------------------------------------------------------------------------


def _torch_utils():
    from backend.rve_backend.pytorch.torch_utils import TorchUtils

    utils = TorchUtils.__new__(TorchUtils)
    utils.sync_all_streams = lambda: None
    return utils


def _frame_from_rgb8(torch, rgb):
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255.0)
    return tensor.permute(2, 0, 1).unsqueeze(0)


def _legacy_tensor_to_yuv420p10(utils, frame, matrix="bt709"):
    """Frozen pre-change implementation of `tensor_to_yuv420p10` (two-key `_LUMA_MATRICES`)."""
    import torch as _t

    legacy_matrices = {
        "bt709": (0.2126, 0.7152, 0.0722),
        "bt2020": (0.2627, 0.6780, 0.0593),
    }
    want = _t.float32 if __import__("os").environ.get("RVE_YUV10_FP32") else _t.float16
    x = frame if frame.dtype == want else frame.to(want)
    r, g, b = x[0, 0], x[0, 1], x[0, 2]
    kr, kg, kb = legacy_matrices.get(str(matrix).lower(), legacy_matrices["bt709"])
    y = (kr * r).add_(g, alpha=kg).add_(b, alpha=kb)
    cb = b.sub(y).mul_(0.5 / (1.0 - kb))
    cr = r.sub(y).mul_(0.5 / (1.0 - kr))
    if y.shape[0] % 2 or y.shape[1] % 2:
        cb = _t.nn.functional.pad(
            cb[None, None], (0, y.shape[1] % 2, 0, y.shape[0] % 2), mode="replicate")[0, 0]
        cr = _t.nn.functional.pad(
            cr[None, None], (0, y.shape[1] % 2, 0, y.shape[0] % 2), mode="replicate")[0, 0]
    chroma = str(__import__("os").environ.get("RVE_YUV10_CHROMA", "avg")).lower()
    if chroma == "left":
        cb = cb[::2, ::2]
        cr = cr[::2, ::2]
    elif chroma == "mpeg2":
        cb = (cb[0::2, 0::2] + cb[1::2, 0::2]) * 0.5
        cr = (cr[0::2, 0::2] + cr[1::2, 0::2]) * 0.5
    else:
        cb = _t.nn.functional.avg_pool2d(cb[None, None], 2)[0, 0]
        cr = _t.nn.functional.avg_pool2d(cr[None, None], 2)[0, 0]
    h, w = y.shape
    yq = (y.mul_(876.0).add_(64.0).round_().clamp_(64, 940)).to(_t.uint16).reshape(-1)
    uq = (cb.mul_(896.0).add_(512.0).round_().clamp_(64, 960)).to(_t.uint16).reshape(-1)
    vq = (cr.mul_(896.0).add_(512.0).round_().clamp_(64, 960)).to(_t.uint16).reshape(-1)
    return _t.cat((yq, uq, vq)).cpu().numpy()


def _packed_to_np(packed):
    if hasattr(packed, "cpu"):
        packed = packed.cpu().numpy()
    return np.asarray(packed, dtype=np.uint16)


@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
def test_torch_yuv10_packer_matches_numpy_reference_on_solid_colours(matrix):
    torch = pytest.importorskip("torch")
    utils = _torch_utils()
    for colour, rgb in _SOLID_RGB8.items():
        tensor = _frame_from_rgb8(torch, _solid_rgb8(rgb, 4, 4))
        got = _packed_to_np(utils.tensor_to_yuv420p10(tensor, matrix=matrix)).astype(np.int32)
        expected = pack_rgb_to_yuv420p10_np(
            _solid_rgb8(rgb, 4, 4), 4, 4, matrix=matrix).astype(np.int32)
        assert int(np.abs(got - expected).max()) <= 1, (matrix, colour)
        # fp16 intermediates may land one code off the float32 reference on a rounding boundary.
        codes = _codes(got, 4, 4)
        for got_code, expected_code in zip(codes, SOLID_PRIMARIES[matrix][colour]):
            assert abs(got_code - expected_code) <= 1, (matrix, colour, codes)


@pytest.mark.parametrize("matrix,alias", [
    ("bt709", "bt709"),
    ("bt601", "smpte170m"),
    ("bt601", "bt470bg"),
    ("bt2020", "bt2020nc"),
    ("bt2020", "bt2020c"),
])
def test_torch_yuv10_packer_matrix_and_aliases_match_numpy_reference_on_random_frames(matrix, alias):
    torch = pytest.importorskip("torch")
    utils = _torch_utils()
    rng = np.random.default_rng(20261228)
    max_delta = 0
    for height, width in ((8, 6), (5, 7), (3, 3), (17, 9), (6, 8)):
        rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        tensor = _frame_from_rgb8(torch, rgb)
        got = _packed_to_np(utils.tensor_to_yuv420p10(tensor, matrix=alias)).astype(np.int32)
        expected = pack_rgb_to_yuv420p10_np(
            rgb, width, height, matrix=matrix).astype(np.int32)
        assert got.shape == expected.shape
        max_delta = max(max_delta, int(np.abs(got - expected).max()))
    assert max_delta <= 1, f"{matrix}/{alias}: max delta {max_delta}"


def test_torch_yuv10_packer_aliases_are_byte_equal():
    torch = pytest.importorskip("torch")
    utils = _torch_utils()
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(7, 5, 3), dtype=np.uint8)
    tensor = _frame_from_rgb8(torch, rgb)

    def packed(name):
        return _packed_to_np(utils.tensor_to_yuv420p10(tensor, matrix=name))

    np.testing.assert_array_equal(packed("bt601"), packed("smpte170m"))
    np.testing.assert_array_equal(packed("bt601"), packed("bt470bg"))
    np.testing.assert_array_equal(packed("bt2020"), packed("bt2020nc"))
    np.testing.assert_array_equal(packed("bt2020"), packed("bt2020c"))
    np.testing.assert_array_equal(packed("bt709"), packed("BT.709"))
    # All three canonical matrices must produce distinct 10-bit payloads.
    assert not np.array_equal(packed("bt709"), packed("bt601"))
    assert not np.array_equal(packed("bt709"), packed("bt2020"))
    assert not np.array_equal(packed("bt601"), packed("bt2020"))


def test_torch_yuv10_packer_bt709_bt2020_and_default_are_bit_identical_to_previous():
    torch = pytest.importorskip("torch")
    utils = _torch_utils()
    gen = torch.Generator().manual_seed(20261228)
    for h, w in ((6, 8), (5, 7)):
        frame = torch.rand((1, 3, h, w), generator=gen, dtype=torch.float32)
        for matrix in ("bt709", "bt2020"):
            old = _legacy_tensor_to_yuv420p10(utils, frame, matrix=matrix)
            new = _packed_to_np(utils.tensor_to_yuv420p10(frame, matrix=matrix))
            assert torch.equal(torch.as_tensor(new), torch.as_tensor(old)), matrix
        # The absent/default matrix stays bt709 and matches the frozen implementation.
        old_default = _legacy_tensor_to_yuv420p10(utils, frame)
        new_default = _packed_to_np(utils.tensor_to_yuv420p10(frame))
        assert torch.equal(torch.as_tensor(new_default), torch.as_tensor(old_default))
        # Unknown names fall back to the documented bt709 default.
        new_unknown = _packed_to_np(utils.tensor_to_yuv420p10(frame, matrix="darwin"))
        assert torch.equal(torch.as_tensor(new_unknown), torch.as_tensor(old_default))


def test_torch_yuv10_packer_420_layout_has_x4_y_plane():
    torch = pytest.importorskip("torch")
    utils = _torch_utils()
    rng = np.random.default_rng(11)
    for height, width in ((6, 8), (4, 4), (5, 7)):
        rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        packed = _packed_to_np(utils.tensor_to_yuv420p10(_frame_from_rgb8(torch, rgb)))
        n_y = height * width
        cw, ch = (width + 1) // 2, (height + 1) // 2
        n_c = cw * ch
        assert packed.size == n_y + 2 * n_c
        y, u, v = packed[:n_y], packed[n_y:n_y + n_c], packed[n_y + n_c:]
        assert u.size == v.size == n_c
        for plane in (y, u, v):
            if height % 2 == 0 and width % 2 == 0:
                assert int(plane.min()) >= 64 and int(plane.max()) <= 960
        if height % 2 == 0 and width % 2 == 0:
            # 4:2:0: one chroma sample per 2x2 luma block -> the Y plane is 4x each chroma plane.
            assert y.size == 4 * u.size == 4 * v.size
            assert int(y.min()) >= 64 and int(y.max()) <= 940
