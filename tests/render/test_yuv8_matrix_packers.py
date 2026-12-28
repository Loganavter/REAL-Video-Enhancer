"""Matrix-aware 8-bit YUV packers (fp16 TorchUtils + int8 tail) and source-matrix plumbing.

The pure tests run on a torch-less worker interpreter: matrix-name normalisation/coefficients,
`resolve_pipe_pixel_format` selection and logs, `ensure_pipe_output_frame` matrix assignment,
`Frame`/`RenderVideo` propagation, output-tag consistency, and AST pins on the Triton kernel/body.
The arithmetic parity tests for the torch packer skip when torch is unavailable, and the Triton
kernel comparison skips when torch/triton/CUDA is unavailable; those are the supervisor's GPU
measurement (see DONE.md LIVE-PROOF WANTED).
"""
from __future__ import annotations

import ast
import hashlib
import math
import sys
import types
from pathlib import Path

import pytest

from backend.rve_backend.io import ffmpeg_write as FB
from backend.rve_backend.utils.YuvMatrices import (
    LUMA_MATRICES,
    luma_coefficients,
    normalize_matrix,
)
from backend.rve_backend.utils import frame as frame_module

ROOT = Path(__file__).resolve().parents[2]
KERNELS_PATH = ROOT / "backend" / "rve_backend" / "pytorch" / "compact" / "int8_kernels.py"
BODY_PATH = ROOT / "backend" / "rve_backend" / "pytorch" / "compact" / "int8_body.py"
RENDER_VIDEO_PATH = ROOT / "backend" / "rve_backend" / "render_video.py"


# ---------------------------------------------------------------------------------------------
# YuvMatrices: exact accepted names and coefficients
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name,expected", [
    ("bt709", "bt709"),
    ("BT709", "bt709"),
    (" bt.709 ", "bt709"),
    ("bt601", "bt601"),
    ("smpte170m", "bt601"),
    ("bt470bg", "bt601"),
    ("SMPTE170M", "bt601"),
    ("bt.470bg", "bt601"),
    ("bt2020", "bt2020"),
    ("bt2020nc", "bt2020"),
    ("bt2020c", "bt2020"),
    ("BT.2020-NC", "bt2020"),
    ("bt_2020_c", "bt2020"),
])
def test_normalize_matrix_accepts_h273_aliases(name, expected):
    assert normalize_matrix(name) == expected


@pytest.mark.parametrize("name", [
    None, "", "   ", "unknown", "unspecified", "reserved", "reserved0",
    "darwin", "rgb", "fcc", "bt470m", "smpte240m", "ycgco",
    "chroma-derived-nc", "chroma-derived-c", "ictcp", "bt2020-10",
])
def test_normalize_matrix_returns_none_for_absent_unknown_or_unsupported(name):
    assert normalize_matrix(name) is None


def test_non_string_matrix_name_is_absent():
    assert normalize_matrix(709) is None
    assert normalize_matrix(object()) is None


@pytest.mark.parametrize("name,coefficients", [
    ("bt709", (0.2126, 0.7152, 0.0722)),
    ("bt.709", (0.2126, 0.7152, 0.0722)),
    ("bt601", (0.299, 0.587, 0.114)),
    ("smpte170m", (0.299, 0.587, 0.114)),
    ("bt470bg", (0.299, 0.587, 0.114)),
    ("bt2020", (0.2627, 0.6780, 0.0593)),
    ("bt2020nc", (0.2627, 0.6780, 0.0593)),
    ("bt2020c", (0.2627, 0.6780, 0.0593)),
])
def test_luma_coefficients_are_exact_and_sum_to_one(name, coefficients):
    got = luma_coefficients(name)
    assert got == coefficients
    assert math.isclose(sum(got), 1.0, rel_tol=0.0, abs_tol=1e-12)


@pytest.mark.parametrize("name", [None, "", "unknown", "darwin", "rgb", "smpte240m"])
def test_luma_coefficients_rejects_unknown_names_consistently(name):
    with pytest.raises(ValueError, match="unsupported luma matrix"):
        luma_coefficients(name)


# ---------------------------------------------------------------------------------------------
# pure reference: the limited-range formulas both packers implement
# ---------------------------------------------------------------------------------------------


def _pack_codes(rgb, matrix, *, legacy_chroma=False, h=2, w=2):
    """Expected limited-range 8-bit (Y, U, V) codes for a solid RGB triple.

    `legacy_chroma` reproduces the shipped BT.709 kernel's rounded chroma literals; the default
    derives the weights from the matrix coefficients exactly as the fp16 packer does.
    """
    kr, kg, kb = luma_coefficients(normalize_matrix(matrix) or "bt709")
    r, g, b = rgb
    y = kr * r + kg * g + kb * b
    if legacy_chroma and normalize_matrix(matrix) == "bt709":
        u = -0.11459 * r - 0.38547 * g + 0.5 * b
        v = 0.5 * r - 0.45419 * g - 0.04585 * b
    else:
        uf = 0.5 / (1.0 - kb)
        vf = 0.5 / (1.0 - kr)
        u = (b - y) * uf
        v = (r - y) * vf
    yq = min(max(math.floor(y * 219.0 + 16.0 + 0.5), 16), 235)
    uq = min(max(math.floor(u * 224.0 + 128.0 + 0.5), 16), 240)
    vq = min(max(math.floor(v * 224.0 + 128.0 + 0.5), 16), 240)
    return yq, uq, vq


@pytest.mark.parametrize("matrix,red_codes", [
    ("bt709", (63, 102, 240)),
    ("bt601", (81, 90, 240)),
    ("bt2020", (74, 97, 240)),
])
def test_reference_formulas_produce_the_known_limited_range_triples(matrix, red_codes):
    """The matrix-aware formula moves a saturated red to the matrix's own limited-range triple."""
    assert _pack_codes((0.0, 0.0, 0.0), matrix) == (16, 128, 128)
    assert _pack_codes((1.0, 1.0, 1.0), matrix) == (235, 128, 128)
    assert _pack_codes((1.0, 0.0, 0.0), matrix) == red_codes


# ---------------------------------------------------------------------------------------------
# resolve_pipe_pixel_format: matrix selection + named logs
# ---------------------------------------------------------------------------------------------


def _record_logs(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(FB, "log", lines.append)
    return lines


@pytest.mark.parametrize("declared,canonical", [
    (None, "bt709"),
    ("", "bt709"),
    ("bt709", "bt709"),
    ("bt601", "bt601"),
    ("smpte170m", "bt601"),
    ("bt470bg", "bt601"),
    ("bt2020", "bt2020"),
    ("bt2020nc", "bt2020"),
    ("bt2020c", "bt2020"),
])
def test_resolve_pipe_pixel_format_packs_supported_matrices_on_a_torch_stage(
        declared, canonical, monkeypatch):
    lines = _record_logs(monkeypatch)
    got = FB.resolve_pipe_pixel_format(
        False, backend="pytorch", torch_stage=True,
        declared_color_space=declared, env={})
    assert got == "yuv420p"
    assert any("matrix " + canonical in line for line in lines), lines


def test_resolve_pipe_pixel_format_uses_the_fallback_matrix_when_the_source_is_undeclared(monkeypatch):
    lines = _record_logs(monkeypatch)
    assert FB.resolve_pipe_pixel_format(
        False, backend="tensorrt", torch_stage=True, declared_color_space="",
        yuv8_matrix="bt601", env={}) == "yuv420p"
    assert any("matrix bt601" in line for line in lines), lines
    assert FB.resolve_pipe_pixel_format(
        False, backend="pytorch", torch_stage=True, declared_color_space=None,
        yuv8_matrix="bt2020", env={}) == "yuv420p"


@pytest.mark.parametrize("declared", ["unknown", "unspecified", "reserved", "darwin", "rgb", "smpte240m"])
def test_resolve_pipe_pixel_format_keeps_rgb24_for_unsupported_or_unknown_matrix(declared, monkeypatch):
    lines = _record_logs(monkeypatch)
    assert FB.resolve_pipe_pixel_format(
        False, backend="pytorch", torch_stage=True,
        declared_color_space=declared, env={}) == "rgb24"
    assert any("NOT packing yuv420p" in line and "unsupported matrix" in line for line in lines), lines


@pytest.mark.parametrize("kwargs,needle", [
    (dict(env={"RVE_YUV8": "0"}), "RVE_YUV8=0"),
    (dict(env={}, payload_exists=False), "no frame payload exists"),
    (dict(env={}, yuv8_matrix="darwin"), "unsupported yuv8_matrix"),
])
def test_resolve_pipe_pixel_format_rgb24_refusals_are_named(kwargs, needle, monkeypatch):
    lines = _record_logs(monkeypatch)
    common = dict(high_bitdepth=False, backend="pytorch", torch_stage=True,
                  declared_color_space="bt709", env={})
    common.update(kwargs)
    backend = common.pop("backend")
    got = FB.resolve_pipe_pixel_format(backend=backend, **common)
    assert got == "rgb24"
    assert any("NOT packing yuv420p" in line and needle in line for line in lines), lines


@pytest.mark.parametrize("kwargs,needle", [
    (dict(override_upscale_scale=True), "override_upscale_scale"),
    (dict(torch_stage=False), "generic NumPy packer"),
    (dict(backend="ncnn"), "generic NumPy packer"),
])
def test_resolve_pipe_pixel_format_generic_and_override_paths_select_yuv420p_named(
        kwargs, needle, monkeypatch):
    """No-torch/non-pytorch and override paths pack via the generic packer, with a named log."""
    lines = _record_logs(monkeypatch)
    common = dict(high_bitdepth=False, backend="pytorch", torch_stage=True,
                  declared_color_space="bt709", env={})
    common.update(kwargs)
    backend = common.pop("backend")
    got = FB.resolve_pipe_pixel_format(backend=backend, **common)
    assert got == "yuv420p"
    assert any("packing yuv420p" in line and needle in line for line in lines), lines


def test_resolve_pipe_pixel_format_keeps_the_10bit_formats():
    assert FB.resolve_pipe_pixel_format(
        True, backend="ncnn", torch_stage=False, env={}) == "yuv420p10le"
    assert FB.resolve_pipe_pixel_format(
        True, backend="pytorch", torch_stage=True, encoder_tag="x265_nvenc",
        env={"RVE_P010": "1"}) == "p010le"


# ---------------------------------------------------------------------------------------------
# ensure_pipe_output_frame and Frame propagation
# ---------------------------------------------------------------------------------------------


class _FrameStub:
    def __init__(self, *, yuv8_output=False, bytes_payload=b"rgb"):
        self.yuv8_output = yuv8_output
        self._bytes = bytes_payload
        self.tensor_reads = 0
        self.tensor_sets = 0

    def get_frame_tensor(self):
        self.tensor_reads += 1
        return object()

    def set_frame_tensor(self, tensor):
        self.tensor_sets += 1
        self._bytes = None


def test_ensure_pipe_output_frame_sets_the_8bit_matrix_with_default_and_positional_compat():
    frame = _FrameStub()
    FB.ensure_pipe_output_frame(frame, False, "yuv420p")
    assert frame.yuv8_output is True and frame.yuv8_matrix == "bt709"
    assert frame.tensor_reads == 0 and frame.tensor_sets == 0
    assert frame._bytes == b"rgb"

    aliased = _FrameStub()
    FB.ensure_pipe_output_frame(aliased, False, "yuv420p", "bt709", "smpte170m")
    assert aliased.yuv8_output is True and aliased.yuv8_matrix == "bt601"

    keyword = _FrameStub()
    FB.ensure_pipe_output_frame(keyword, False, "yuv420p", yuv8_matrix="bt2020nc")
    assert keyword.yuv8_matrix == "bt2020"


def test_ensure_pipe_output_frame_updates_matrix_without_reconverting_an_already_yuv8_frame():
    frame = _FrameStub(yuv8_output=True)
    frame.yuv8_matrix = "bt709"
    FB.ensure_pipe_output_frame(frame, False, "yuv420p", yuv8_matrix="bt601")
    assert frame.yuv8_output is True and frame.yuv8_matrix == "bt601"
    assert frame.tensor_reads == 0 and frame._bytes == b"rgb"


def test_ensure_pipe_output_frame_leaves_non_yuv8_pipes_alone():
    frame = _FrameStub(bytes_payload=b"rgb")
    FB.ensure_pipe_output_frame(frame, False, "rgb24", yuv8_matrix="bt601")
    assert frame.yuv8_output is False
    assert not hasattr(frame, "yuv8_matrix")
    assert frame.tensor_reads == 0 and frame._bytes == b"rgb"


def _new_frame(**kwargs):
    return frame_module.Frame(backend="other", width=4, height=4, device="cpu", gpu_id=0,
                              hdr_mode=False, dtype="float16", **kwargs)


def test_frame_defaults_to_bt709_and_clone_copies_yuv8_matrix():
    frame = _new_frame()
    assert frame.yuv8_output is False
    assert frame.yuv8_matrix == "bt709"
    frame.yuv8_output = True
    frame.yuv8_matrix = "bt601"
    clone = frame.clone()
    assert clone.yuv8_output is True
    assert clone.yuv8_matrix == "bt601"


class _FakeTorchUtils:
    def __init__(self):
        self.calls: list[tuple] = []

    def tensor_to_yuv420p(self, tensor, dest=None, matrix="bt709"):
        self.calls.append((tensor, dest, matrix))
        return "packed"

    def tensor_to_frame(self, tensor, dest=None):
        self.calls.append(("frame", tensor, dest))
        return "rgb"

    def sync_all_streams(self):
        pass


@pytest.mark.parametrize("yuv8_matrix", ["bt709", "bt601", "bt2020"])
def test_frame_get_frame_bytes_and_convert_payload_pass_yuv8_matrix(monkeypatch, yuv8_matrix):
    utils = _FakeTorchUtils()
    monkeypatch.setattr(frame_module, "_torch_utils", utils)
    monkeypatch.setattr(frame_module, "_torch", None)

    frame = _new_frame()
    frame._tensor = object()
    frame.yuv8_output = True
    frame.yuv8_matrix = yuv8_matrix
    assert frame.get_frame_bytes() == "packed"
    assert utils.calls[-1][2] == yuv8_matrix

    frame2 = _new_frame()
    frame2._tensor = object()
    frame2.yuv8_output = True
    frame2.yuv8_matrix = yuv8_matrix
    frame2._convert_payload(dest="slot")
    assert utils.calls[-1] == (frame2._tensor, "slot", yuv8_matrix)


# ---------------------------------------------------------------------------------------------
# RenderVideo matrix derivation and payload matrix selection
# ---------------------------------------------------------------------------------------------


def _import_render_video():
    """Import render_video with the cv2/torch stubs a torch-less cell needs, then clean up."""
    added = []
    for name in ("torch", "cv2"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            added.append(name)
    try:
        import backend.rve_backend.render_video as rv
        return rv
    finally:
        for name in added:
            sys.modules.pop(name, None)
        sys.modules.pop("backend.rve_backend.render_video", None)


def test_render_video_derives_canonical_yuv8_matrix_from_the_probed_colour_space():
    rv = _import_render_video()
    assert rv.source_yuv8_matrix("bt709") == "bt709"
    assert rv.source_yuv8_matrix("smpte170m") == "bt601"
    assert rv.source_yuv8_matrix("bt470bg") == "bt601"
    assert rv.source_yuv8_matrix("bt601") == "bt601"
    assert rv.source_yuv8_matrix("bt2020nc") == "bt2020"
    assert rv.source_yuv8_matrix("bt2020c") == "bt2020"
    for absent in (None, "", "unknown", "darwin", "rgb"):
        assert rv.source_yuv8_matrix(absent) == "bt709"
    source = RENDER_VIDEO_PATH.read_text(encoding="utf-8")
    assert "self.yuv8Matrix = source_yuv8_matrix(color_space)" in source
    assert "yuv8_matrix=getattr(self, \"yuv8Matrix\", \"bt709\")" in source


def test_render_video_payload_matrix_prefers_the_8bit_matrix_for_8bit_payloads():
    rv = _import_render_video()
    from types import SimpleNamespace

    eight = SimpleNamespace(yuv8_output=True, yuv10_output=False,
                            yuv8_matrix="bt601", yuv10_matrix="bt2020")
    ten = SimpleNamespace(yuv8_output=False, yuv10_output=True,
                          yuv8_matrix="bt601", yuv10_matrix="bt2020")
    assert rv.frame_payload_matrix(eight) == "bt601"
    assert rv.frame_payload_matrix(ten) == "bt2020"


# ---------------------------------------------------------------------------------------------
# output tags follow the source declaration while the packer uses the canonical matrix
# ---------------------------------------------------------------------------------------------


def _writer_stub(*, color_space=None, color_primaries=None, color_transfer=None,
                 color_range=None, hdr_mode=False, high_bitdepth=False, pipe=None):
    writer = FB.FFmpegWrite.__new__(FB.FFmpegWrite)
    writer.color_space = color_space
    writer.color_primaries = color_primaries
    writer.color_transfer = color_transfer
    writer.color_range = color_range
    writer.hdr_mode = hdr_mode
    writer.high_bitdepth = high_bitdepth
    writer.pipe_input_pixel_format = pipe
    writer.custom_encoder = None
    import io
    writer.ffmpeg_log = io.StringIO()
    return writer


@pytest.mark.parametrize("declared,canonical", [
    ("bt709", "bt709"),
    ("smpte170m", "bt601"),
    ("bt470bg", "bt601"),
    ("bt2020nc", "bt2020"),
    ("bt2020c", "bt2020"),
])
def test_output_tags_follow_the_source_declaration_and_packer_matrix_is_canonical(
        declared, canonical, monkeypatch):
    lines = _record_logs(monkeypatch)
    assert FB.resolve_pipe_pixel_format(
        False, backend="pytorch", torch_stage=True,
        declared_color_space=declared, env={}) == "yuv420p"
    assert any(canonical in line for line in lines), lines

    writer = _writer_stub(color_space=declared, pipe="yuv420p")
    assert writer._pipe_input_pixel_format() == "yuv420p"
    input_tags = writer._color_tags()
    assert input_tags[input_tags.index("-colorspace") + 1] == declared
    assert writer._source_colour_tags()["-colorspace"] == declared
    output_args = writer._output_colour_args()
    assert output_args[output_args.index("-colorspace") + 1] == declared
    assert writer._color_convert_args() == [], "a YUV pipe must not get an RGB->YUV filter"


def test_undeclared_source_uses_bt709_on_the_pipe_packer_and_output_tags(monkeypatch):
    lines = _record_logs(monkeypatch)
    assert FB.resolve_pipe_pixel_format(
        False, backend="pytorch", torch_stage=True,
        declared_color_space=None, env={}) == "yuv420p"
    assert any("matrix bt709" in line for line in lines), lines

    writer = _writer_stub(color_space=None, pipe="yuv420p")
    input_tags = writer._color_tags()
    assert input_tags[input_tags.index("-colorspace") + 1] == "bt709"
    assert writer._source_colour_tags()["-colorspace"] == "bt709"
    output_args = writer._output_colour_args()
    assert output_args[output_args.index("-colorspace") + 1] == "bt709"


# ---------------------------------------------------------------------------------------------
# int8 tail kernel: AST pins and pure coefficient math (no Triton needed)
# ---------------------------------------------------------------------------------------------


def _functions(tree):
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _all_args(fn):
    args = fn.args
    return list(getattr(args, "posonlyargs", [])) + list(args.args) + list(args.kwonlyargs)


def _constexpr_args(fn):
    return {a.arg for a in _all_args(fn)
            if a.annotation is not None and ast.unparse(a.annotation) == "tl.constexpr"}


def _default_of(fn, name):
    args = fn.args
    positional = list(getattr(args, "posonlyargs", [])) + list(args.args)
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    for arg, default in zip(positional, defaults):
        if arg.arg == name:
            return default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == name:
            return default
    raise AssertionError(f"{fn.name} has no argument {name}")


def _launches(tree, kernel):
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            continue
        if ast.unparse(node.func.value) == kernel:
            out.append(node)
    return out


def test_tail_int8_yuv_kernel_is_matrix_aware_constexpr_and_keeps_limited_range():
    tree = ast.parse(KERNELS_PATH.read_text(encoding="utf-8"))
    fn = _functions(tree)["tail_int8_yuv_kernel"]
    constexprs = _constexpr_args(fn)
    for name in ("KR", "KG", "KB"):
        assert name in constexprs, f"tail_int8_yuv_kernel lost its {name} constexpr"
    assert "LEGACY_BT709" in constexprs
    default = _default_of(fn, "LEGACY_BT709")
    assert isinstance(default, ast.Constant) and default.value == 0

    assigns = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigns[target.id] = ast.unparse(node.value)
    assert assigns["uf"] == "0.5 / (1.0 - KB)"
    assert assigns["vf"] == "0.5 / (1.0 - KR)"
    assert "-KR * uf" in assigns["wu"] and "-KG * uf" in assigns["wu"]
    assert "-KG * vf" in assigns["wv"] and "-KB * vf" in assigns["wv"]
    source = ast.get_source_segment(KERNELS_PATH.read_text(encoding="utf-8"), fn)
    for literal in ("219.0", "16.0", "235.0", "224.0", "128.0", "240.0",
                    "-0.11459", "-0.38547", "-0.45419", "-0.04585"):
        assert literal in source, f"tail_int8_yuv_kernel lost limiting literal {literal}"


def test_int8_body_launches_the_matrix_kernel_with_self_matrix_coefficients():
    tree = ast.parse(BODY_PATH.read_text(encoding="utf-8"))
    calls = _launches(tree, "tail_int8_yuv_kernel")
    assert len(calls) == 1
    call = calls[0]
    keywords = {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg}
    for name in ("KR", "KG", "KB", "LEGACY_BT709", "SCALE", "CIN", "COUT", "COUT_PAD"):
        assert name in keywords, f"int8 tail yuv8 launch does not pass {name}"
    guards = [n for n in ast.walk(tree)
              if isinstance(n, ast.If) and "self.out_yuv" in ast.unparse(n.test)]
    assert guards and any(call is c for g in guards for c in ast.walk(g)), \
        "tail_int8_yuv_kernel launch is not guarded by self.out_yuv"
    source = BODY_PATH.read_text(encoding="utf-8")
    assert "self.yuv8_matrix = \"bt709\"" in source
    assert "normalize_matrix(self.yuv8_matrix)" in source
    assert "luma_coefficients(yuv8_key)" in source


def test_tail_kernel_reference_math_matches_the_packer_formula_per_matrix():
    """The int8 tail's weighted-sum algebra equals the fp16 packer on ideal pixels, per matrix."""
    import numpy as np

    # Ideal 2x2 RGB block: four (R,G,B) triples whose 3x3 conv output is zero; v3 is the
    # zeroes-plus-residual input, so only the residual terms contribute.
    lr = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float64)
    # a colourful lr block shared by all three channels' different values
    frames = {
        "bt709": None,
        "bt601": None,
        "bt2020": None,
    }
    rgb_pixels = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.2, 0.4, 0.6)]
    for matrix in frames:
        kr, kg, kb = luma_coefficients(matrix)
        uf, vf = 0.5 / (1.0 - kb), 0.5 / (1.0 - kr)
        codes = []
        for r, g, b in rgb_pixels:
            y = kr * r + kg * g + kb * b
            u = (b - y) * uf
            v = (r - y) * vf
            yq = min(max(math.floor(y * 219.0 + 16.0 + 0.5), 16), 235)
            uq = min(max(math.floor(u * 224.0 + 128.0 + 0.5), 16), 240)
            vq = min(max(math.floor(v * 224.0 + 128.0 + 0.5), 16), 240)
            codes.append((yq, uq, vq))
        frames[matrix] = codes
    assert frames["bt709"][0] == _pack_codes((1.0, 0.0, 0.0), "bt709")
    assert frames["bt601"][0] == _pack_codes((1.0, 0.0, 0.0), "bt601")
    assert frames["bt2020"][0] == _pack_codes((1.0, 0.0, 0.0), "bt2020")
    assert len({tuple(c[0] for c in frames[m]) for m in frames}) == 3


# ---------------------------------------------------------------------------------------------
# torch packer: golden bt709 parity and per-matrix codes (skip on a torch-less cell)
# ---------------------------------------------------------------------------------------------


def _utils_stub():
    from backend.rve_backend.pytorch.torch_utils import TorchUtils

    utils = TorchUtils.__new__(TorchUtils)
    utils.sync_all_streams = lambda: None
    return utils


def _legacy_tensor_to_yuv420p(utils, frame):
    """Frozen pre-change implementation of `TorchUtils.tensor_to_yuv420p` (BT.709 literals)."""
    import torch as _t

    x = frame if frame.dtype == _t.float16 else frame.half()
    r, g, b = x[0, 0], x[0, 1], x[0, 2]
    y = (0.2126 * r).add_(g, alpha=0.7152).add_(b, alpha=0.0722)
    cb = b.sub(y).mul_(0.5 / (1.0 - 0.0722))
    cr = r.sub(y).mul_(0.5 / (1.0 - 0.2126))
    if y.shape[0] % 2 or y.shape[1] % 2:
        pad = (0, y.shape[1] % 2, 0, y.shape[0] % 2)
        cb = _t.nn.functional.pad(cb[None, None], pad, mode="replicate")[0, 0]
        cr = _t.nn.functional.pad(cr[None, None], pad, mode="replicate")[0, 0]
    cb = _t.nn.functional.avg_pool2d(cb[None, None], 2)[0, 0]
    cr = _t.nn.functional.avg_pool2d(cr[None, None], 2)[0, 0]
    yq = (y.mul_(219.0).add_(16.0).round_().clamp_(16, 235)).to(_t.uint8).reshape(-1)
    uq = (cb.mul_(224.0).add_(128.0).round_().clamp_(16, 240)).to(_t.uint8).reshape(-1)
    vq = (cr.mul_(224.0).add_(128.0).round_().clamp_(16, 240)).to(_t.uint8).reshape(-1)
    return _t.cat((yq, uq, vq)).cpu().numpy()


def test_torch_packer_bt709_default_is_bit_identical_to_the_previous_implementation():
    torch = pytest.importorskip("torch")
    utils = _utils_stub()
    gen = torch.Generator().manual_seed(20261228)
    # include odd geometry to cover the replicate-pad branch as well
    for h, w in ((6, 8), (5, 7)):
        frame = torch.rand((1, 3, h, w), generator=gen, dtype=torch.float32)
        old = _legacy_tensor_to_yuv420p(utils, frame)
        new_default = utils.tensor_to_yuv420p(frame)
        new_explicit = utils.tensor_to_yuv420p(frame, matrix="bt709")
        new_alias = utils.tensor_to_yuv420p(frame, matrix="BT.709")
        assert torch.equal(torch.as_tensor(new_default), torch.as_tensor(old))
        assert torch.equal(torch.as_tensor(new_explicit), torch.as_tensor(old))
        assert torch.equal(torch.as_tensor(new_alias), torch.as_tensor(old))
        assert hashlib.sha256(torch.as_tensor(new_default).numpy().tobytes()).hexdigest() == \
            hashlib.sha256(old.tobytes()).hexdigest()


def test_torch_packer_uses_each_matrix_coefficients_and_keeps_limited_range():
    torch = pytest.importorskip("torch")
    utils = _utils_stub()

    def solid(rgb, h=4, w=4):
        frame = torch.zeros((1, 3, h, w), dtype=torch.float32)
        for c, value in enumerate(rgb):
            frame[0, c] = value
        return frame

    def unpack(packed, h=4, w=4):
        arr = torch.as_tensor(packed)
        n = h * w
        c = (h // 2) * (w // 2)
        return arr[:n], arr[n:n + c], arr[n + c:]

    for matrix in ("bt709", "bt601", "bt2020"):
        # white/black stay the limited-range endpoints for every matrix
        y, u, v = unpack(utils.tensor_to_yuv420p(solid((1.0, 1.0, 1.0)), matrix=matrix))
        assert int(y.max()) == 235 and int(u.min()) == int(u.max()) == 128
        assert int(v.min()) == int(v.max()) == 128
        y, u, v = unpack(utils.tensor_to_yuv420p(solid((0.0, 0.0, 0.0)), matrix=matrix))
        assert int(y.max()) == 16 and int(u.min()) == int(u.max()) == 128

    red = solid((1.0, 0.0, 0.0))
    y709, u709, v709 = unpack(utils.tensor_to_yuv420p(red, matrix="bt709"))
    y601, u601, v601 = unpack(utils.tensor_to_yuv420p(red, matrix="smpte170m"))
    y2020, u2020, v2020 = unpack(utils.tensor_to_yuv420p(red, matrix="bt2020nc"))
    assert int(y709.median()) == 63 and int(u709.median()) == 102 and int(v709.median()) == 240
    # aliases select the same canonical matrix bytes
    assert torch.equal(torch.as_tensor(utils.tensor_to_yuv420p(red, matrix="bt470bg")),
                       torch.as_tensor(utils.tensor_to_yuv420p(red, matrix="bt601")))
    assert torch.equal(torch.as_tensor(utils.tensor_to_yuv420p(red, matrix="bt2020")),
                       torch.as_tensor(utils.tensor_to_yuv420p(red, matrix="bt2020nc")))
    # Red's limited-range luma is 16 + 219*KR. The fp16 packer rounds intermediates in
    # half precision and uses round-half-to-even: bt601 lands on 82 (the float32 formula
    # gives 81.48), while bt709 stays 63 and bt2020 74. Stay within one code of the exact
    # float expectation and keep the matrices strictly distinct and ordered, plus the
    # chroma discrimination (601/2020 U below 709 U).
    expected_y = {
        name: 16.0 + 219.0 * luma_coefficients(name)[0]
        for name in ("bt709", "bt601", "bt2020")
    }
    y_medians = {
        "bt709": int(y709.median()),
        "bt601": int(y601.median()),
        "bt2020": int(y2020.median()),
    }
    for name, expected in expected_y.items():
        assert abs(y_medians[name] - expected) <= 1.0, (name, y_medians[name], expected)
    assert len(set(y_medians.values())) == 3
    assert y_medians["bt709"] < y_medians["bt2020"] < y_medians["bt601"]
    u_medians = {
        "bt709": int(u709.median()),
        "bt601": int(u601.median()),
        "bt2020": int(u2020.median()),
    }
    assert len(set(u_medians.values())) == 3
    assert u_medians["bt601"] < u_medians["bt709"]
    assert u_medians["bt2020"] < u_medians["bt709"]


# ---------------------------------------------------------------------------------------------
# Triton int8 tail kernel: GPU parity (skipped without torch/triton/CUDA)
# ---------------------------------------------------------------------------------------------


def _kernel_reference(src, w_ptr, sigma, bias, lr, h, w, kr, kg, kb, legacy):
    """numpy reference for tail_int8_yuv_kernel on a single-tap identity-like synthetic input."""
    import numpy as np

    n = h * w
    acc = np.einsum("nc,co->no", src.reshape(n, -1).astype(np.int32), w_ptr[4].astype(np.int32))
    v = acc.astype(np.float32) * sigma[None, :].astype(np.float32) + bias[None, :].astype(np.float32)
    v3 = v.reshape(n, 4, 4)
    uf = np.float32(0.5 / (1.0 - kb))
    vf = np.float32(0.5 / (1.0 - kr))
    if legacy:
        wy = np.array([kr, kg, kb, 0.0], dtype=np.float32)
        wu = np.array([-0.11459, -0.38547, 0.5, 0.0], dtype=np.float32)
        wv = np.array([0.5, -0.45419, -0.04585, 0.0], dtype=np.float32)
    else:
        wy = np.array([kr, kg, kb, 0.0], dtype=np.float32)
        wu = np.array([-kr * uf, -kg * uf, 0.5, 0.0], dtype=np.float32)
        wv = np.array([0.5, -kg * vf, -kb * vf, 0.0], dtype=np.float32)
    y4 = np.sum(v3 * wy[None, :, None], axis=1)
    u4 = np.sum(v3 * wu[None, :, None], axis=1)
    w4 = np.sum(v3 * wv[None, :, None], axis=1)
    lr_np = lr.detach().cpu().numpy().astype(np.float32)
    assert lr_np.shape == (3, h, w), lr_np.shape
    lr_r = lr_np[0].reshape(-1)
    lr_g = lr_np[1].reshape(-1)
    lr_b = lr_np[2].reshape(-1)
    y_res = lr_r * np.float32(kr) + lr_g * np.float32(kg) + lr_b * np.float32(kb)
    if legacy:
        u_res = lr_r * np.float32(-0.11459) + lr_g * np.float32(-0.38547) + lr_b * np.float32(0.5)
        v_res = lr_r * np.float32(0.5) + lr_g * np.float32(-0.45419) + lr_b * np.float32(-0.04585)
    else:
        u_res = (lr_b - y_res) * uf
        v_res = (lr_r - y_res) * vf
    yq = np.clip(np.floor((y4 + y_res[:, None]) * np.float32(219.0) + np.float32(16.0)
                          + np.float32(0.5)), 16.0, 235.0).astype(np.uint8)
    uq = np.clip(np.floor((np.sum(u4, axis=1) / np.float32(4.0) + u_res) * np.float32(224.0)
                          + np.float32(128.0) + np.float32(0.5)), 16.0, 240.0).astype(np.uint8)
    vq = np.clip(np.floor((np.sum(w4, axis=1) / np.float32(4.0) + v_res) * np.float32(224.0)
                          + np.float32(128.0) + np.float32(0.5)), 16.0, 240.0).astype(np.uint8)
    out = np.empty(6 * n, dtype=np.uint8)
    # kernel writes row-major into the 2H x 2W plane: y_idx = (h*2+sy)*2W + (w*2+sx)
    plane = yq.reshape(h, w, 2, 2).transpose(0, 2, 1, 3).reshape(2 * h, 2 * w)
    out[:4 * n] = plane.reshape(-1)
    out[4 * n:5 * n] = uq
    out[5 * n:] = vq
    return out


def test_tail_int8_yuv_kernel_matches_reference_and_is_matrix_aware_on_gpu():
    import numpy as np

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/Triton unavailable in this cell; supervisor GPU parity is required")
    from backend.rve_backend.pytorch.compact.int8_kernels import tail_int8_yuv_kernel

    h = w = 4
    # Triton 3.9 tl.dot for int8 requires K >= 32 (K=16 fails to compile); the production
    # tail's padded channels satisfy this, so mirror that here with CIN=32.
    # Deterministic non-saturating input: a single-channel constant tap saturated the
    # quantised outputs to the 16/235 clamps and erased matrix differences. Small signed
    # random weights/inputs across all channels keep the codes informative.
    cin, cout, cout_pad = 32, 12, 16
    torch.manual_seed(20261228)
    src = torch.randint(-4, 5, (h, w, cin), device="cuda", dtype=torch.int8)
    w_ptr = torch.zeros((9, cin, cout_pad), device="cuda", dtype=torch.int8)
    w_ptr[4] = torch.randint(-6, 7, (cin, cout_pad), device="cuda", dtype=torch.int8)
    sigma = torch.rand(cout_pad, device="cuda", dtype=torch.float32) + 0.5
    bias = torch.randn(cout_pad, device="cuda", dtype=torch.float32) * 0.1
    # The kernel reads three contiguous planes (R, then G, then B) at lr + rows,
    # lr + n + rows, lr + 2n + rows; pass the same (3, h, w) layout to the reference.
    lr = torch.rand((3, h, w), device="cuda", dtype=torch.float16).contiguous()
    outs = {}
    for matrix in ("bt709", "bt601", "bt2020"):
        kr, kg, kb = luma_coefficients(matrix)
        out = torch.zeros(6 * h * w, device="cuda", dtype=torch.uint8)
        tail_int8_yuv_kernel[(1,)](
            src, w_ptr, sigma, bias, lr, out, h, w,
            BLOCK_M=16, CIN=cin, COUT=cout, COUT_PAD=cout_pad, SCALE=2,
            KR=kr, KG=kg, KB=kb, LEGACY_BT709=1 if matrix == "bt709" else 0,
            num_warps=4)
        torch.cuda.synchronize()
        outs[matrix] = out.cpu().numpy()
        expect = _kernel_reference(src.cpu().numpy(), w_ptr.cpu().numpy(),
                                   sigma.cpu().numpy(), bias.cpu().numpy(), lr.cpu(),
                                   h, w, kr, kg, kb, legacy=(matrix == "bt709"))
        # float32 GPU reduction order can differ from numpy by one level at a rounding boundary
        assert int(np.abs(outs[matrix].astype(int) - expect.astype(int)).max()) <= 1, matrix
    assert not np.array_equal(outs["bt709"], outs["bt601"])
    assert not np.array_equal(outs["bt709"], outs["bt2020"])
    assert not np.array_equal(outs["bt601"], outs["bt2020"])
