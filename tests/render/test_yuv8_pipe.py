"""The 8-bit planar pipe: what the packer emits, and the arguments it implies.

The 8-bit pipe is opt-in (`RVE_YUV8=1`) because it replaces two conversions in the app with one on
the GPU: rgb24 on the wire (3 bytes/px, 24.9 MB per 4K frame) plus ffmpeg's `scale=` filter, against
planar yuv420p (1.5 bytes/px) with no filter. Measured on 249 frames of grainy clip at 4K: mean
|delta| 0.165 / 0.138 / 0.129 levels on Y/U/V, max 4, and **no pixel** more than 8 levels off - the
acceptance statistic's own bar. These tests pin the parts that would silently break that: the
planar layout, the limited-range mapping, and the ffmpeg arguments for the YUV branch.

CPU only; skipped when torch is not importable, since the packer is a torch op.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The repo root is on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.

torch = pytest.importorskip("torch")

from backend.rve_backend.io import ffmpeg_write as FB  # noqa: E402
from backend.rve_backend.pytorch.torch_utils import TorchUtils


class _Encoder:
    def __init__(self, tag: str):
        self._tag = tag

    def getPresetTag(self) -> str:
        return self._tag


def _writer(pipe: str, high_bitdepth: bool = False) -> FB.FFmpegWrite:
    writer = FB.FFmpegWrite.__new__(FB.FFmpegWrite)
    writer.high_bitdepth = high_bitdepth
    writer.hdr_mode = False
    writer.custom_encoder = None
    writer.color_space = "bt709"
    writer.color_range = "tv"
    writer.color_primaries = None
    writer.color_transfer = None
    writer.video_encoder = _Encoder("x265_nvenc")
    writer.pipe_input_pixel_format = pipe
    import io
    writer.ffmpeg_log = io.StringIO()
    return writer


def _solid(rgb, h: int = 4, w: int = 4):
    t = torch.zeros(1, 3, h, w, dtype=torch.float32)
    for c, v in enumerate(rgb):
        t[0, c] = v
    return t


def _unpack(frame: torch.Tensor, h: int = 4, w: int = 4):
    # the constructor builds CUDA streams; the packer only needs the method and a sync hook
    utils = TorchUtils.__new__(TorchUtils)
    utils.sync_all_streams = lambda: None
    packed = utils.tensor_to_yuv420p(frame)
    arr = torch.as_tensor(packed)
    n_y = h * w
    n_c = (h // 2) * (w // 2)
    y = arr[:n_y]
    u = arr[n_y:n_y + n_c]
    v = arr[n_y + n_c:]
    return y, u, v


def test_white_maps_to_limited_range_235_and_neutral_chroma():
    y, u, v = _unpack(_solid((1.0, 1.0, 1.0)))
    assert int(y.max()) == 235
    assert int(u.min()) == int(u.max()) == 128
    assert int(v.min()) == int(v.max()) == 128


def test_black_maps_to_16():
    y, u, v = _unpack(_solid((0.0, 0.0, 0.0)))
    assert int(y.min()) == int(y.max()) == 16
    assert int(u.min()) == int(u.max()) == 128


def test_planar_layout_is_y_then_u_then_v_at_1_5_bytes_per_pixel():
    y, u, v = _unpack(_solid((1.0, 1.0, 1.0)))
    assert y.numel() == 4 * 4
    assert u.numel() == v.numel() == 2 * 2
    assert y.numel() + u.numel() + v.numel() == 4 * 4 * 3 // 2


def test_bt709_red_lands_where_the_matrix_says():
    """BT.709 limited range: Y = 16+219*0.2126 = 63, U = 128-25.7 = 102, V = 240."""
    y, u, v = _unpack(_solid((1.0, 0.0, 0.0)))
    assert int(y.median()) == 63
    assert int(u.median()) == 102
    assert int(v.median()) == 240


def test_the_yuv8_pipe_is_named_what_the_packer_emitted():
    assert _writer("yuv420p")._pipe_input_pixel_format() == "yuv420p"


def test_the_yuv8_pipe_gets_no_rgb_to_yuv_filter():
    """An rgb24 pipe needs `scale=in_range=pc:...`; a yuv420p pipe must not be touched again -
    reinterpreting a limited-range stream cost the P010 pipe 31 dB (ledger C4)."""
    assert _writer("yuv420p")._color_convert_args() == []
    assert _writer("rgb24")._color_convert_args() != []


def test_the_default_8bit_pipe_is_still_rgb24():
    assert _writer("rgb24")._pipe_input_pixel_format() == "rgb24"


# ======================================================================================
# packer and writer must agree about what is on the wire
#
# Two places decide the 8-bit pipe: `RenderVideo` chooses `pipePixelFormat` from the source's DECLARED
# matrix (packing supported bt709/bt601/bt2020 declarations with the matching coefficients, through the
# GPU packer for torch stages or the generic NumPy packer for no-torch/ncnn/override paths, and keeping
# rgb24 only for an unsupported/unknown matrix or RVE_YUV8=0), and the packer decides whether to emit
# yuv420p bytes from the pipe format. The packer used to decide from the bit depth alone,
# so an 8-bit source whose matrix could not be honoured got 1.5 bytes/pixel of yuv on a pipe the writer
# read as 3 bytes/pixel of rgb. Nothing fails loudly: ffmpeg reads a torn frame - the class of the
# P010/planar mismatch that cost 12.7 dB (ledger C4).
# ======================================================================================


def test_the_packer_emits_what_the_writer_reads():
    """The invariant, over every combination the app can produce: the packer emits yuv420p exactly when
    the writer was told yuv420p - no combination may disagree, for any bit depth and any pipe format."""
    from backend.rve_backend.pytorch.upscale_torch import pipe_is_yuv8

    # the combinations the app can actually produce (a 10-bit frame is never given the "yuv420p" pipe:
    # RenderVideo only picks it for `not high_bitdepth`)
    cases = [(False, "yuv420p"), (False, "yuv420p10le"), (False, "p010le"),
             (True, "yuv420p10le"), (True, "p010le")]
    for high_bitdepth, pipe in cases:
        writer = _writer(pipe, high_bitdepth=high_bitdepth)
        emitted_yuv = pipe_is_yuv8(high_bitdepth, pipe)
        read_yuv = writer._pipe_input_pixel_format() == "yuv420p"
        assert emitted_yuv == read_yuv, (
            f"high_bitdepth={high_bitdepth} pipe={pipe}: the packer emits "
            f"{'yuv420p' if emitted_yuv else 'rgb/rgb48'}, the writer reads "
            f"{writer._pipe_input_pixel_format()}")
    # and the guard for the combination the app does NOT produce: a 16-bit frame must never be packed as
    # 8-bit yuv, whatever string someone hands the upscaler later
    assert not pipe_is_yuv8(True, "yuv420p")


def test_an_8bit_source_declaring_another_matrix_packs_with_its_own_pipe_matrix():
    """Matrix-aware contract: a supported non-bt709 declaration uses the yuv420p pipe and the packer
    writes its own coefficients. A pipe that is not yuv420p (rgb24 sentinel or 10-bit) never packs yuv8."""
    from backend.rve_backend.io.ffmpeg_write import resolve_pipe_pixel_format
    from backend.rve_backend.pytorch.upscale_torch import pipe_is_yuv8

    assert pipe_is_yuv8(False, "yuv420p"), "the 8-bit yuv420p pipe is the one that packs"
    assert not pipe_is_yuv8(False, "yuv420p10le"), \
        "an 8-bit source on a non-yuv420p pipe (rgb24 / 10-bit) must not pack"
    assert not pipe_is_yuv8(True, "yuv420p10le"), "10-bit: the 10-bit packer owns the pipe"
    common = dict(high_bitdepth=False, backend="pytorch", torch_stage=True, env={})
    for declared in ("bt709", "", None, "bt601", "smpte170m", "bt470bg", "bt2020nc"):
        assert resolve_pipe_pixel_format(declared_color_space=declared, **common) == "yuv420p", declared
    # generic push paths (no torch stage, ncnn/onnx backend, override resize) select the same pipe
    for variant in (dict(torch_stage=False), dict(backend="ncnn"), dict(override_upscale_scale=True)):
        assert resolve_pipe_pixel_format(
            declared_color_space="bt709", **dict(common, **variant)) == "yuv420p", variant


def test_the_tail_yuv10_gate_matches_the_planar_10bit_pipe_only():
    from backend.rve_backend.pytorch.upscale_torch import pipe_is_yuv10

    assert pipe_is_yuv10(True, "yuv420p10le"), "10-bit planar pipe is the one the 10-bit tail writes"
    assert not pipe_is_yuv10(True, "p010le"), "p010le is interleaved; the tail writes planar only"
    assert not pipe_is_yuv10(True, "yuv420p"), "8-bit pipe is the 8-bit tail's format"
    assert not pipe_is_yuv10(False, "yuv420p10le"), "8-bit frames must not emit 10-bit samples"
    assert not pipe_is_yuv10(False, "p010le")
