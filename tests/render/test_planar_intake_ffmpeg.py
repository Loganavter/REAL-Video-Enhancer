"""Planar intake integration: FFmpegRead, RenderVideo probe path and FFmpegWrite gates (W5c).

The reader asks ffmpeg for the layout-preserving planar YUV target planned by
`plan_intake` (8/10-bit 4:2:0/4:2:2/4:4:4) instead of converting non-yuv420p to
rgb24 or HDR YUV to rgb48le.  These tests cover:

* pure command/chunk/fallback contracts (fake child process, no ffmpeg needed);
* ffmpeg-gated raw-byte parity across layouts, depths, matrices, odd dimensions,
  uyvy422 -> yuv422p layout preservation and HDR transfer-tag invariance;
* decoded RGB parity against system ffmpeg (with the documented per-depth siting
  reference: 8-bit 4:2:0 ffmpeg rgb24 replicates top-left while swscale's generic
  10-bit/4:2:2/4:4:4 path matches the left-sited kernel);
* RenderVideo probe descriptor carry / luma probe and FFmpegWrite raw-shortcut
  and full-range tag gates.

The bundled ffmpeg is absent in a cell, so the gated tests use the system ffmpeg
when present and skip with an explicit reason otherwise.
"""
from __future__ import annotations

import dataclasses
import io
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

from backend.rve_backend.io import ffmpeg_read as fr
from backend.rve_backend.io import ffmpeg_write as fw
from backend.rve_backend.utils.frame import (
    Frame,
    pack_rgb_to_yuv420p10_np,
    planar_yuv_to_rgb_np,
    unpack_planar_yuv_np,
)
from backend.rve_backend.utils.yuv_intake import (
    PlanarIntake,
    packed_yuv_bytes,
    plan_intake,
)

FFMPEG = shutil.which("ffmpeg")
ffmpeg_gated = pytest.mark.skipif(FFMPEG is None, reason="system ffmpeg not available")


class _DeadProcess:
    """A child stand-in for argument/chunk tests: no process, empty stdout."""

    def __init__(self, *args, **kwargs):
        self.stdout = io.BytesIO(b"")
        self.stderr = None
        self.returncode = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        pass

    def kill(self):
        pass


def _fake_reader(monkeypatch, **kwargs) -> fr.FFmpegRead:
    monkeypatch.setattr(fr, "subprocess_popen_without_terminal", lambda *a, **k: _DeadProcess())
    defaults = dict(
        inputFile="clip.nut", width=32, height=18, start_time=0.0, end_time=None,
        borderX=0, borderY=0, hdr_mode=False, high_bitdepth=False, backend="onnx",
        device="cpu", gpu_id=0, dtype="float32", color_space="bt709",
        color_primaries=None, color_transfer=None, color_range="tv",
        input_pixel_format="yuv420p", ffmpeg_path="ffmpeg", stamp_pts=False, quiet=True,
    )
    defaults.update(kwargs)
    return fr.FFmpegRead(**defaults)


def _filter(command: list[str]) -> str:
    return command[command.index("-vf") + 1]


def _pix_fmt_arg(command: list[str]) -> str:
    return command[command.index("-pix_fmt") + 1]


# ---------------------------------------------------------------------------------------
# Pure command / chunk / fallback contracts
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("source,expected", [
    ("yuv420p", PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")),
    ("nv12", PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")),
    ("yuv422p", PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv")),
    ("uyvy422", PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv")),
    ("yuv444p", PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv")),
    ("yuv420p10le", PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "tv")),
    ("p010le", PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "tv")),
    ("yuv422p10le", PlanarIntake("yuv422p10le", 10, 2, 1, "bt709", "tv")),
    ("p210le", PlanarIntake("yuv422p10le", 10, 2, 1, "bt709", "tv")),
    ("yuv444p10le", PlanarIntake("yuv444p10le", 10, 1, 1, "bt709", "tv")),
])
def test_reader_plans_layout_preserving_target_and_ceil_chunk(
        monkeypatch, source, expected):
    high = expected.depth == 10
    reader = _fake_reader(
        monkeypatch, width=15, height=9, input_pixel_format=source, high_bitdepth=high,
        color_space="bt709", color_range="tv")
    try:
        assert reader.intake == expected
        assert reader.inputFrameChunkSize == packed_yuv_bytes(expected, 15, 9)
        command = reader.command()
        assert _pix_fmt_arg(command) == expected.pixel_format
        vf = _filter(command)
        assert f"crop=15:9:0:0:exact=1,scale=w=iw*sar:h=ih" in vf
        assert f":in_range={expected.range}:out_range={expected.range}" in vf
        assert "in_color_matrix" not in vf, "planar intake must not convert the colour matrix"
        # Contract change (2026-12-28): the output `-s WxH` was removed. The crop+scale filter
        # graph already sets the output geometry (including odd dimensions), and on the bundled
        # ffmpeg (N-117060) an output `-s` makes swscale ignore the filter's explicit
        # `in_color_matrix` and decode with its bt601 default. Raw video on image2pipe needs no
        # output size; the pipe still delivers exact inputFrameChunkSize bytes per frame.
        assert "-s" not in command
    finally:
        reader.close()


def test_reader_plans_full_range_pc_target_and_command(monkeypatch):
    """Full-range sources plan a layout-preserving `pc` planar intake (no RGB fallback)."""
    cases = [
        ("yuvj420p", None, PlanarIntake("yuv420p", 8, 2, 2, "bt709", "pc")),
        ("yuvj422p", None, PlanarIntake("yuv422p", 8, 2, 1, "bt709", "pc")),
        ("yuvj444p", None, PlanarIntake("yuv444p", 8, 1, 1, "bt709", "pc")),
        ("yuv420p", "pc", PlanarIntake("yuv420p", 8, 2, 2, "bt709", "pc")),
        ("yuv422p", "full", PlanarIntake("yuv422p", 8, 2, 1, "bt709", "pc")),
        ("yuv444p", "jpeg", PlanarIntake("yuv444p", 8, 1, 1, "bt709", "pc")),
        ("yuv420p10le", "pc", PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "pc")),
        ("yuv422p10le", "pc", PlanarIntake("yuv422p10le", 10, 2, 1, "bt709", "pc")),
        ("yuv444p10le", "pc", PlanarIntake("yuv444p10le", 10, 1, 1, "bt709", "pc")),
    ]
    for source, color_range, expected in cases:
        high = expected.depth == 10
        reader = _fake_reader(
            monkeypatch, width=15, height=9, input_pixel_format=source,
            high_bitdepth=high, color_space="bt709", color_range=color_range)
        try:
            assert reader.intake == expected, (source, color_range)
            assert reader.inputFrameChunkSize == packed_yuv_bytes(expected, 15, 9)
            command = reader.command()
            assert _pix_fmt_arg(command) == expected.pixel_format
            vf = _filter(command)
            assert "crop=15:9:0:0:exact=1,scale=w=iw*sar:h=ih" in vf
            assert ":in_range=pc:out_range=pc" in vf
            assert "in_color_matrix" not in vf
            assert "-s" not in command
        finally:
            reader.close()

    # Explicit tv/limited on a yuvj* name still plans limited.
    reader = _fake_reader(
        monkeypatch, width=15, height=9, input_pixel_format="yuvj420p",
        high_bitdepth=False, color_space="bt709", color_range="tv")
    try:
        assert reader.intake == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
        assert ":in_range=tv:out_range=tv" in _filter(reader.command())
    finally:
        reader.close()


def test_reader_pc_planar_intake_disabled_by_env_keeps_rgb_fallback(monkeypatch):
    monkeypatch.setenv(fr.PLANAR_INTAKE_ENV, "0")
    reader = _fake_reader(
        monkeypatch, width=16, height=10, input_pixel_format="yuvj420p",
        high_bitdepth=False, color_space="bt709", color_range=None)
    try:
        assert reader.intake is None
        assert reader.inputFrameChunkSize == 16 * 10 * 3
        assert _pix_fmt_arg(reader.command()) == "rgb24"
        vf = _filter(reader.command())
        assert ":in_range=pc:out_range=pc" in vf
    finally:
        reader.close()


@pytest.mark.parametrize("source,high,expected_fmt,chunk_factor", [
    ("rgb24", False, "rgb24", 3),
    ("gray", False, "rgb24", 3),
    ("yuv420p12le", False, "rgb24", 3),
    ("yuv420p10le", False, "rgb24", 3),          # 10-bit source on the 8-bit path
    ("bgr24", True, "rgb48le", 6),
    ("yuv420p12le", True, "rgb48le", 6),
    ("gray10le", True, "rgb48le", 6),
])
def test_reader_fallback_targets_and_chunk_sizes(
        monkeypatch, source, high, expected_fmt, chunk_factor):
    reader = _fake_reader(
        monkeypatch, width=17, height=11, input_pixel_format=source,
        high_bitdepth=high, color_space="bt709", color_range="tv")
    try:
        assert reader.intake is None
        assert reader.inputFrameChunkSize == 17 * 11 * chunk_factor
        command = reader.command()
        assert _pix_fmt_arg(command) == expected_fmt
        vf = _filter(command)
        assert "crop=17:11:0:0:exact=1,scale=w=iw*sar:h=ih" in vf
        assert "in_color_matrix=bt709" in vf
        assert ":out_range=pc" in vf
        # Both planar and RGB-fallback branches omit the output size option (bundled ffmpeg trap).
        assert "-s" not in command
    finally:
        reader.close()


def test_reader_command_has_no_output_size_option_on_both_branches(monkeypatch):
    """Bundled ffmpeg (N-117060) ignores `in_color_matrix` when the output `-s` is present."""
    planar = _fake_reader(
        monkeypatch, width=15, height=9, input_pixel_format="yuv444p",
        high_bitdepth=False, color_space="bt709", color_range="tv")
    rgb8 = _fake_reader(
        monkeypatch, width=15, height=9, input_pixel_format="rgb24",
        high_bitdepth=False, color_space="bt709", color_range="tv")
    rgb16 = _fake_reader(
        monkeypatch, width=15, height=9, input_pixel_format="rgb24",
        high_bitdepth=True, color_space="bt709", color_range="tv")
    high10 = _fake_reader(
        monkeypatch, width=15, height=9, input_pixel_format="yuv444p10le",
        high_bitdepth=True, color_space="bt709", color_range="tv")
    try:
        for reader in (planar, rgb8, rgb16, high10):
            command = reader.command()
            assert "-s" not in command
            assert not any(token == "-s" or token.startswith("-s:") for token in command)
            assert f"{reader.width}x{reader.height}" not in command
        assert _pix_fmt_arg(rgb16.command()) == "rgb48le"
        assert "in_color_matrix=bt709" in _filter(rgb16.command())
        assert _pix_fmt_arg(high10.command()) == "yuv444p10le"
    finally:
        for reader in (planar, rgb8, rgb16, high10):
            reader.close()


@pytest.mark.parametrize("kwargs,source,reason", [
    (dict(input_pixel_format="yuv420p", color_space="bt2020c", color_range="tv",
          high_bitdepth=False), "yuv420p", "unsupported matrix"),
    (dict(input_pixel_format="yuv420p12le", color_space="bt709", color_range="pc",
          high_bitdepth=False), "yuv420p12le", "12-bit source"),
    (dict(input_pixel_format="rgb24", color_space="bt709", color_range="pc",
          high_bitdepth=False), "rgb24", "packed RGB"),
    (dict(input_pixel_format="yuv420p10le", color_space="fcc", color_range="tv",
          high_bitdepth=True, hdr_mode=True), "yuv420p10le", "unsupported matrix HDR"),
])
def test_reader_named_fallback_logs_and_rgb_filter(monkeypatch, kwargs, source, reason):
    lines: list[str] = []
    monkeypatch.setattr(fr, "log", lines.append)
    reader = _fake_reader(monkeypatch, quiet=False, **kwargs)
    try:
        assert reader.intake is None, reason
        expected_fmt = "rgb48le" if kwargs.get("high_bitdepth") else "rgb24"
        assert reader.inputFrameChunkSize == reader.width * reader.height * (6 if kwargs.get("high_bitdepth") else 3)
        assert any("planar intake: fallback to " + expected_fmt in line for line in lines), lines
        command = reader.command()
        assert _pix_fmt_arg(command) == expected_fmt
        vf = _filter(command)
        # Declared matrices are canonicalised for ffmpeg (bt2020c -> bt2020); untagged HDR
        # uses the bt2020 default through matrix_for_colour_space.
        if kwargs.get("color_space") == "bt709":
            assert "in_color_matrix=bt709" in vf
        if kwargs.get("color_space") == "bt2020c":
            assert "in_color_matrix=bt2020" in vf and "bt2020c" not in vf
        if source in ("yuv420p12le", "rgb24") and kwargs.get("color_range") == "pc":
            assert ":in_range=pc:out_range=pc" in vf
    finally:
        reader.close()


def test_reader_untagged_hdr_fallback_uses_bt2020_and_opt_out_is_named(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(fr, "log", lines.append)
    reader = _fake_reader(
        monkeypatch, quiet=False, input_pixel_format="rgb24", high_bitdepth=True,
        hdr_mode=True, color_space=None, color_range=None)
    try:
        assert reader.intake is None
        assert _pix_fmt_arg(reader.command()) == "rgb48le"
        vf = _filter(reader.command())
        assert "in_color_matrix=bt2020" in vf
        assert ":in_range=tv:out_range=pc" in vf
    finally:
        reader.close()

    lines.clear()
    monkeypatch.setenv(fr.PLANAR_INTAKE_ENV, "0")
    reader = _fake_reader(
        monkeypatch, quiet=False, input_pixel_format="yuv420p", high_bitdepth=False,
        color_space="bt709", color_range="tv")
    try:
        assert reader.intake is None
        assert reader.inputFrameChunkSize == 32 * 18 * 3
        assert _pix_fmt_arg(reader.command()) == "rgb24"
        assert any("disabled by RVE_PLANAR_INTAKE=0" in line for line in lines), lines
    finally:
        reader.close()


def test_reader_planar_hdr_untagged_matrix_is_bt2020(monkeypatch):
    reader = _fake_reader(
        monkeypatch, input_pixel_format="yuv420p10le", high_bitdepth=True, hdr_mode=True,
        color_space=None, color_range="tv")
    try:
        assert reader.intake == PlanarIntake("yuv420p10le", 10, 2, 2, "bt2020", "tv")
        vf = _filter(reader.command())
        assert "in_color_matrix" not in vf
        assert _pix_fmt_arg(reader.command()) == "yuv420p10le"
    finally:
        reader.close()


def test_reader_command_includes_showinfo_only_when_stamped(monkeypatch):
    stamped = _fake_reader(monkeypatch, stamp_pts=True, input_pixel_format="yuv444p",
                           high_bitdepth=False, color_space="bt709")
    plain = _fake_reader(monkeypatch, stamp_pts=False, input_pixel_format="yuv444p",
                         high_bitdepth=False, color_space="bt709")
    try:
        assert ",showinfo" in _filter(stamped.command())
        assert "showinfo" not in _filter(plain.command())
    finally:
        stamped.close()
        plain.close()


# ---------------------------------------------------------------------------------------
# RenderVideo matrix/probe helper contracts
# ---------------------------------------------------------------------------------------


def test_render_video_yuv10_matrix_uses_matrix_for_colour_space():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "backend" / "rve_backend" / "render_video.py").read_text(
        encoding="utf-8")
    assert "self.yuv10Matrix = matrix_for_colour_space(color_space, hdr_mode=bool(hdr_mode))" in source
    assert 'startswith("bt2020")' not in source.split("self.yuv10Matrix", 1)[1].split("\n", 1)[0]


def _import_render_video():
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


def test_probe_frame_luma_reads_y_plane_for_8bit_444_descriptor_and_hdr_is_safe():
    rv = _import_render_video()
    width, height = 8, 6
    y = np.full((height, width), 200, dtype=np.uint8)
    u = np.full((height, width), 128, dtype=np.uint8)
    v = np.full((height, width), 128, dtype=np.uint8)
    raw = b"".join((y.tobytes(), u.tobytes(), v.tobytes()))
    assert len(raw) == width * height * 3, "8-bit 4:4:4 equals RGB24 length"

    frame = types.SimpleNamespace(
        _bytes=raw, yuv_input=PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv"))
    src = types.SimpleNamespace(width=width, height=height, high_bitdepth=False, hdr_mode=False)
    luma = rv.Render._probe_frame_luma(object.__new__(rv.Render), frame, src)
    assert luma is not None and luma.shape == (height, width)
    # Y plane limited->full expansion, not the RGB channel mean (which would be ~152).
    np.testing.assert_allclose(luma, (200.0 - 16.0) * (255.0 / 219.0), atol=1e-3)

    hdr_src = types.SimpleNamespace(width=width, height=height, high_bitdepth=True, hdr_mode=True)
    assert rv.Render._probe_frame_luma(object.__new__(rv.Render), frame, hdr_src) is None

    # An high-bitdepth RGB48 fallback payload has no Y plane and must answer None safely.
    rgb48 = types.SimpleNamespace(_bytes=b"\0" * (width * height * 6))
    src10 = types.SimpleNamespace(width=width, height=height, high_bitdepth=True, hdr_mode=False)
    assert rv.Render._probe_frame_luma(object.__new__(rv.Render), rgb48, src10) is None


def test_decode_probe_frames_attaches_reader_intake_and_apply_restoration_carries_it(monkeypatch):
    import backend.rve_backend.io.ffmpeg_read as ffmpeg_read

    rv = _import_render_video()
    intake = PlanarIntake("yuv422p10le", 10, 2, 1, "bt2020", "tv")

    class _StubReader:
        intake = None

        def __init__(self, **kwargs):
            self.intake = intake

        def read_frame(self):
            return b"\x01" * packed_yuv_bytes(intake, 64, 64)

        def _take_pts(self):
            return 0.5

        def close(self):
            pass

    monkeypatch.setattr(ffmpeg_read, "FFmpegRead", _StubReader)
    src = types.SimpleNamespace(
        inputFile="clip.mkv", width=64, height=64, borderX=0, borderY=0,
        hdr_mode=True, high_bitdepth=True, backend="onnx", device="cpu",
        gpu_id=0, dtype="float32", color_space="bt2020nc", color_primaries="bt2020",
        color_transfer="smpte2084", color_range="tv", input_pixel_format="yuv422p10le",
        ffmpeg_path="ffmpeg", stamp_pts=True, start_time=0.0, end_time=None)
    video = types.SimpleNamespace(readBuffer=src, fps=24.0)
    frames = rv.Render._decode_probe_frames(video, 0.0, 1)
    assert frames[0].yuv_input == intake
    assert frames[0].yuv10_input is False, "only the exact legacy yuv420p10le/bt709/tv intake keeps the alias"
    assert frames[0].pts == 0.5

    # _apply_calibration_probe_restoration must carry the descriptor onto an older clone
    # stub that drops it, so the first restoration model decodes the same layout.
    class _ProbeStub:
        def __init__(self):
            self._bytes = b"payload"
            self.yuv_input = intake
            self.yuv_chroma_kernel = "swscale"
            self.yuv10_input = True

        def clone(self):
            return types.SimpleNamespace(_bytes=b"payload")

    source = _ProbeStub()
    seen = []

    def restoration(frame):
        seen.append(frame.yuv_input)
        return frame

    video2 = types.SimpleNamespace(extraRestorationModels=[restoration])
    out = rv.Render._apply_calibration_probe_restoration(video2, source)
    assert seen == [intake]
    assert out.yuv_input == intake and out.yuv10_input is True
    assert out.yuv_chroma_kernel == "swscale"


# ---------------------------------------------------------------------------------------
# FFmpegWrite raw-shortcut gate and tag consistency
# ---------------------------------------------------------------------------------------


class _FrameStub:
    def __init__(self, *, yuv_input=None, yuv10_input=False, bytes_payload=b"payload",
                 yuv8_output=False, yuv10_output=False, yuv10_matrix="bt709",
                 yuv10_format="yuv420p10le"):
        self.yuv_input = yuv_input
        self.yuv10_input = yuv10_input
        self._bytes = bytes_payload
        self._bytes_need_yuv8 = True
        self.yuv8_output = yuv8_output
        self.yuv8_matrix = "bt709"
        self.yuv10_output = yuv10_output
        self.yuv10_matrix = yuv10_matrix
        self.yuv10_format = yuv10_format
        self.tensor_reads = 0
        self.tensor_sets = 0

    def get_frame_tensor(self):
        self.tensor_reads += 1
        return object()

    def set_frame_tensor(self, tensor):
        self.tensor_sets += 1
        self._bytes = None


def test_ensure_pipe_output_frame_10bit_raw_shortcut_requires_exact_contract():
    exact = _FrameStub(yuv_input=PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "tv"),
                       bytes_payload=b"exact")
    fw.ensure_pipe_output_frame(exact, True, "yuv420p10le", "bt709")
    assert exact.yuv10_output and exact.yuv10_format == "yuv420p10le" and exact.yuv10_matrix == "bt709"
    assert exact.tensor_reads == 0 and exact._bytes == b"exact"

    for descriptor, target in [
        (PlanarIntake("yuv422p10le", 10, 2, 1, "bt709", "tv"), "yuv420p10le"),
        (PlanarIntake("yuv444p10le", 10, 1, 1, "bt709", "tv"), "yuv420p10le"),
        (PlanarIntake("yuv420p10le", 10, 2, 2, "bt2020", "tv"), "yuv420p10le"),
        (PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "pc"), "yuv420p10le"),
        (PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "tv"), "p010le"),
    ]:
        frame = _FrameStub(yuv_input=descriptor, bytes_payload=b"wrong")
        fw.ensure_pipe_output_frame(frame, True, target, "bt709")
        assert frame.tensor_reads == 1 and frame.tensor_sets == 1, descriptor
        assert frame.yuv10_output and frame.yuv10_format == target
        assert frame._bytes is None

    # exact bt2020 descriptor + bt2020 target still passes raw bytes through
    bt2020 = _FrameStub(yuv_input=PlanarIntake("yuv420p10le", 10, 2, 2, "bt2020", "tv"),
                        bytes_payload=b"raw2020")
    fw.ensure_pipe_output_frame(bt2020, True, "yuv420p10le", "bt2020nc")
    assert bt2020.tensor_reads == 0 and bt2020._bytes == b"raw2020"

    # legacy boolean contract (no descriptor): only yuv420p10le + bt709 may pass through
    legacy = _FrameStub(yuv10_input=True, bytes_payload=b"legacy")
    fw.ensure_pipe_output_frame(legacy, True, "yuv420p10le", "bt709")
    assert legacy.tensor_reads == 0 and legacy._bytes == b"legacy"
    legacy_mismatch = _FrameStub(yuv10_input=True, bytes_payload=b"legacy")
    fw.ensure_pipe_output_frame(legacy_mismatch, True, "yuv420p10le", "bt2020")
    assert legacy_mismatch.tensor_reads == 1 and legacy_mismatch._bytes is None


def test_ensure_pipe_output_frame_8bit_descriptor_gate():
    exact = _FrameStub(yuv_input=PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv"),
                       bytes_payload=b"exact8")
    fw.ensure_pipe_output_frame(exact, False, "yuv420p", yuv8_matrix="bt709")
    assert exact.yuv8_output and exact.yuv8_matrix == "bt709"
    assert exact.tensor_reads == 0 and exact._bytes == b"exact8"

    for descriptor, matrix8 in [
        (PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv"), "bt2020"),
        (PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv"), "bt709"),
        (PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv"), "bt709"),
        (PlanarIntake("yuv420p", 8, 2, 2, "bt709", "pc"), "bt709"),
    ]:
        frame = _FrameStub(yuv_input=descriptor, bytes_payload=b"wrong8")
        fw.ensure_pipe_output_frame(frame, False, "yuv420p", yuv8_matrix=matrix8)
        assert frame.tensor_reads == 1 and frame.tensor_sets == 1, (descriptor, matrix8)
        assert frame.yuv8_output and frame.yuv8_matrix == matrix8
        assert frame._bytes is None


def test_ensure_pipe_output_frame_8bit_mismatch_uses_host_numpy_fallback_without_torch():
    class _HostOnlyFrame:
        def __init__(self):
            self.yuv_input = PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv")
            self.yuv10_input = False
            self._bytes = b"old-planar"
            self._bytes_need_yuv8 = False
            self.yuv8_output = False
            self.yuv8_matrix = "bt709"

        def get_frame_tensor(self):
            raise RuntimeError("no torch utils on this backend")

        def get_frame_np(self):
            return np.full((2, 3, 3), 77, dtype=np.uint8)

        def set_frame_bytes(self, payload):
            self._bytes = payload
            self._bytes_need_yuv8 = True

    frame = _HostOnlyFrame()
    fw.ensure_pipe_output_frame(frame, False, "yuv420p", yuv8_matrix="bt709")
    assert frame.yuv_input is None and frame.yuv10_input is False
    assert frame._bytes == bytes([77]) * (2 * 3 * 3)
    assert frame.yuv8_output and frame.yuv8_matrix == "bt709"


def test_ensure_pipe_output_frame_pc_descriptor_repacks_to_limited_pipe(monkeypatch):
    """A full-range reader payload goes through decode/repack and comes out limited-range."""
    from backend.rve_backend.utils import frame as frame_module

    monkeypatch.setattr(frame_module, "_torch", None)
    monkeypatch.setattr(frame_module, "_torch_utils", None)
    width, height = 16, 10

    y10, u10, v10 = _random_planes(10, width, height, 2, 2, seed=81, limited=False)
    raw10 = _pack_planes(y10, u10, v10)
    frame10 = Frame("onnx", width, height, "cpu", 0, False, "float32", high_bitdepth=True)
    frame10.yuv_input = PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "pc")
    frame10.set_frame_bytes(raw10)
    fw.ensure_pipe_output_frame(frame10, True, "yuv420p10le", "bt709")
    payload10 = frame10.get_frame_bytes()
    assert frame10.yuv10_output and frame10.yuv10_format == "yuv420p10le"
    assert frame10.yuv_input is not None and frame10.yuv_input.range == "tv"
    assert payload10 != raw10, "full-range codes must be repacked, not raw-passed"
    samples10 = np.frombuffer(payload10, dtype="<u2")
    n10 = width * height
    assert int(samples10[:n10].min()) >= 64 and int(samples10[:n10].max()) <= 940
    assert int(samples10[n10:].min()) >= 64 and int(samples10[n10:].max()) <= 960

    y8, u8, v8 = _random_planes(8, width, height, 1, 1, seed=82, limited=False)
    raw8 = _pack_planes(y8, u8, v8)
    frame8 = Frame("onnx", width, height, "cpu", 0, False, "float32", high_bitdepth=False)
    frame8.yuv_input = PlanarIntake("yuv444p", 8, 1, 1, "bt709", "pc")
    frame8.set_frame_bytes(raw8)
    fw.ensure_pipe_output_frame(frame8, False, "yuv420p", yuv8_matrix="bt709")
    payload8 = frame8.get_frame_bytes()
    assert frame8.yuv8_output and frame8.yuv8_matrix == "bt709"
    assert frame8.yuv_input is None, "repacked bytes are RGB->limited yuv420p, not the source layout"
    assert len(payload8) == width * height + 2 * (height // 2) * (width // 2)
    out8 = np.frombuffer(payload8, dtype=np.uint8)
    assert int(out8[:width * height].min()) >= 16
    assert int(out8[:width * height].max()) <= 235
    assert int(out8[width * height:].min()) >= 16
    assert int(out8[width * height:].max()) <= 240


def _writer_stub(*, color_space="bt709", color_range="tv", pipe="yuv420p",
                 high_bitdepth=False, hdr_mode=False):
    writer = object.__new__(fw.FFmpegWrite)
    writer.high_bitdepth = high_bitdepth
    writer.hdr_mode = hdr_mode
    writer.custom_encoder = None
    writer.color_space = color_space
    writer.color_range = color_range
    writer.color_primaries = None
    writer.color_transfer = None
    writer.pipe_input_pixel_format = pipe
    writer.ffmpeg_log = io.StringIO()
    return writer


def test_writer_full_range_source_tags_follow_the_limited_packed_pipe(monkeypatch):
    notices: list[str] = []
    monkeypatch.setattr(fw, "log", notices.append)
    writer = _writer_stub(color_space="bt709", color_range="pc", pipe="yuv420p")
    tags = writer._color_tags()
    assert tags[tags.index("-color_range") + 1] == "tv"
    assert any("-color_range tv" in line and "pc" in line for line in notices), notices
    assert writer._source_colour_tags()["-color_range"] == "tv"

    # The RGB fallback pipe still carries the source's declared full range.
    rgb = _writer_stub(color_space="bt709", color_range="pc", pipe="rgb24")
    rgb_tags = rgb._color_tags()
    assert rgb_tags[rgb_tags.index("-color_range") + 1] == "pc"
    assert rgb._source_colour_tags()["-color_range"] == "pc"


def test_writer_recognises_planar_pipes_for_tags_and_skips_rgb_filter():
    for pipe in ("yuv420p", "yuv422p", "yuv444p"):
        writer = _writer_stub(pipe=pipe)
        assert writer._pipe_input_pixel_format() == pipe
        assert writer._color_convert_args() == []
        tags = writer._color_tags()
        assert tags == ["-colorspace", "bt709", "-color_range", "tv"]
    assert _writer_stub(pipe="yuv420p10le", high_bitdepth=True)._color_convert_args() == []
    assert _writer_stub(pipe="rgb24")._color_convert_args() != []


# ---------------------------------------------------------------------------------------
# ffmpeg-gated parity on real system ffmpeg
# ---------------------------------------------------------------------------------------

_COEFFS = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
    "smpte170m": (0.299, 0.587, 0.114),
    "bt470bg": (0.299, 0.587, 0.114),
}


def _random_planes(depth, width, height, hsub, vsub, seed, limited=True):
    rng = np.random.default_rng(seed)
    cw = (width + hsub - 1) // hsub
    ch = (height + vsub - 1) // vsub
    dtype = np.uint8 if depth == 8 else np.uint16
    if depth == 8:
        if limited:
            return (
                rng.integers(16, 236, (height, width), dtype=dtype),
                rng.integers(16, 241, (ch, cw), dtype=dtype),
                rng.integers(16, 241, (ch, cw), dtype=dtype),
            )
        return (
            rng.integers(0, 256, (height, width), dtype=dtype),
            rng.integers(0, 256, (ch, cw), dtype=dtype),
            rng.integers(0, 256, (ch, cw), dtype=dtype),
        )
    if limited:
        return (
            rng.integers(64, 941, (height, width), dtype=dtype),
            rng.integers(64, 961, (ch, cw), dtype=dtype),
            rng.integers(64, 961, (ch, cw), dtype=dtype),
        )
    return (
        rng.integers(0, 1024, (height, width), dtype=dtype),
        rng.integers(0, 1024, (ch, cw), dtype=dtype),
        rng.integers(0, 1024, (ch, cw), dtype=dtype),
    )


def _pack_planes(y, u, v) -> bytes:
    return b"".join((
        np.ascontiguousarray(y).tobytes(),
        np.ascontiguousarray(u).tobytes(),
        np.ascontiguousarray(v).tobytes(),
    ))


def _write_nut_clip(path, raw: bytes, width: int, height: int, pix_fmt: str):
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt,
         "-s", f"{width}x{height}", "-i", "-", "-c:v", "rawvideo",
         "-pix_fmt", pix_fmt, str(path)],
        input=raw, check=True, timeout=60,
    )
    return str(path)


def _reader_at_clip(path, width, height, pixel_format, *, depth, matrix="bt709",
                    color_space="bt709", color_range="tv", hdr_mode=False,
                    color_transfer=None, color_primaries=None):
    return fr.FFmpegRead(
        inputFile=path, width=width, height=height, start_time=0.0, end_time=None,
        borderX=0, borderY=0, hdr_mode=hdr_mode, high_bitdepth=(depth == 10 or hdr_mode),
        backend="onnx", device="cpu", gpu_id=0, dtype="float32",
        color_space=color_space, color_primaries=color_primaries,
        color_transfer=color_transfer, color_range=color_range,
        input_pixel_format=pixel_format, ffmpeg_path=FFMPEG, stamp_pts=False, quiet=True,
    )


def _ffmpeg_rgb_reference(tmp_path, raw, width, height, pix_fmt, out_pix_fmt,
                          matrix="bt709", range_name="tv"):
    input_path = tmp_path / "ref_in.yuv"
    output_path = tmp_path / "ref_out.rgb"
    input_path.write_bytes(raw)
    vf = (
        f"scale=w=iw*sar:h=ih:in_color_matrix={matrix}"
        f":in_range={range_name}:out_range=pc"
    )
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt,
         "-s", f"{width}x{height}", "-i", str(input_path), "-vf", vf,
         "-pix_fmt", out_pix_fmt, "-f", "rawvideo", str(output_path)],
        check=True, timeout=60,
    )
    if out_pix_fmt == "rgb24":
        arr = np.frombuffer(output_path.read_bytes(), dtype=np.uint8)
        return arr.reshape(height, width, 3).astype(np.float32) / 255.0
    arr = np.frombuffer(output_path.read_bytes(), dtype=np.uint16)
    return arr.reshape(height, width, 3).astype(np.float32) / 65535.0


def _read_one_frame(reader):
    reader.start_reader_thread()
    try:
        frame = reader.get()
        assert frame is not None
        assert reader.get() is None
        return frame
    finally:
        reader.close()


@ffmpeg_gated
@pytest.mark.parametrize("depth,pix_fmt,hsub,vsub", [
    (8, "yuv420p", 2, 2),
    (8, "yuv422p", 2, 1),
    (8, "yuv444p", 1, 1),
    (10, "yuv420p10le", 2, 2),
    (10, "yuv422p10le", 2, 1),
    (10, "yuv444p10le", 1, 1),
])
def test_ffmpeg_reader_parity_layouts_depths_and_decode(tmp_path, depth, pix_fmt, hsub, vsub):
    width, height = 32, 18
    y, u, v = _random_planes(depth, width, height, hsub, vsub, seed=400 + depth)
    raw = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "src.nut", raw, width, height, pix_fmt)

    reader = _reader_at_clip(clip, width, height, pix_fmt, depth=depth)
    frame = _read_one_frame(reader)
    intake = frame.yuv_input
    assert intake == PlanarIntake(pix_fmt, depth, hsub, vsub, "bt709", "tv")
    assert frame._bytes == raw, "layout/depth must pass through with no matrix or range conversion"

    decoded = frame.get_frame_np()
    assert decoded.shape == (height, width, 3)
    assert decoded.dtype == (np.uint16 if depth == 10 else np.uint8)
    expected_scale = 65535.0 if depth == 10 else 255.0
    np.testing.assert_allclose(
        decoded.astype(np.float32) / expected_scale,
        unpack_planar_yuv_np(raw, width, height, intake=intake), atol=2.0 / expected_scale)

    reference = _ffmpeg_rgb_reference(
        tmp_path, raw, width, height, pix_fmt,
        "rgb48le" if depth == 10 else "rgb24", "bt709", "tv")
    ours = decoded.astype(np.float32) / expected_scale
    error = np.abs(ours - reference) * 255.0
    if depth == 8 and pix_fmt == "yuv420p":
        # Documented per-depth reference: ffmpeg's 8-bit yuv420p -> rgb24 converter
        # replicates chroma top-left, while the descriptor's swscale-compatible kernel is
        # left-sited (horizontal replication + vertical cubic). Pin both facts.
        topleft = dataclasses.replace(intake, chroma_location="topleft")
        top_rgb = unpack_planar_yuv_np(raw, width, height, intake=topleft)
        top_error = np.abs(top_rgb - reference) * 255.0
        assert float(top_error.mean()) < 1.5
        assert float(top_error.max()) < 5.0
        assert float(error.mean()) > 2.0, "the left-sited kernel delta is expected to remain visible"
    else:
        assert float(error.mean()) < 1.5, f"{pix_fmt} mean {error.mean():.3f}"
        assert float(np.percentile(error, 99)) < 6.0
        assert float(error.max()) < (12.0 if pix_fmt == "yuv420p10le" else 5.0)


@ffmpeg_gated
@pytest.mark.parametrize("depth,pix_fmt", [(8, "yuv444p"), (10, "yuv444p10le")])
@pytest.mark.parametrize("source_space,matrix", [
    ("bt709", "bt709"),
    ("bt2020nc", "bt2020"),
    ("smpte170m", "smpte170m"),
])
def test_ffmpeg_reader_matrix_parity_on_444(tmp_path, depth, pix_fmt, source_space, matrix):
    width, height = 24, 12
    y, u, v = _random_planes(depth, width, height, 1, 1, seed=500 + depth)
    raw = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "src444.nut", raw, width, height, pix_fmt)
    reader = _reader_at_clip(
        clip, width, height, pix_fmt, depth=depth, matrix=matrix,
        color_space=source_space)
    frame = _read_one_frame(reader)
    assert frame.yuv_input == PlanarIntake(pix_fmt, depth, 1, 1, matrix, "tv")
    assert frame._bytes == raw

    decoded = frame.get_frame_np().astype(np.float32) / (65535.0 if depth == 10 else 255.0)
    reference = _ffmpeg_rgb_reference(
        tmp_path, raw, width, height, pix_fmt,
        "rgb48le" if depth == 10 else "rgb24", matrix, "tv")
    error = np.abs(decoded - reference) * 255.0
    # 8-bit 4:4:4 has no chroma resampling; matrices differ only by coefficient rounding.
    assert float(error.mean()) < 1.5, f"{matrix} mean {error.mean():.3f}"
    assert float(error.max()) < 5.0


@ffmpeg_gated
def test_ffmpeg_reader_odd_dimensions_use_ceil_chunks_and_exact_crop(tmp_path):
    width, height = 15, 9
    cases = [
        (8, "yuv420p", 2, 2),
        (8, "yuv422p", 2, 1),
        (8, "yuv444p", 1, 1),
        (10, "yuv420p10le", 2, 2),
        (10, "yuv422p10le", 2, 1),
        (10, "yuv444p10le", 1, 1),
    ]
    for depth, pix_fmt, hsub, vsub in cases:
        y, u, v = _random_planes(depth, width, height, hsub, vsub, seed=600 + depth + hsub)
        raw = _pack_planes(y, u, v)
        clip = _write_nut_clip(tmp_path / f"{pix_fmt}.nut", raw, width, height, pix_fmt)
        reader = _reader_at_clip(clip, width, height, pix_fmt, depth=depth)
        assert reader.inputFrameChunkSize == packed_yuv_bytes(reader.intake, width, height)
        frame = _read_one_frame(reader)
        assert frame.yuv_input == PlanarIntake(pix_fmt, depth, hsub, vsub, "bt709", "tv")
        assert len(frame._bytes) == len(raw) and frame._bytes == raw


@ffmpeg_gated
def test_ffmpeg_reader_hdr_transfer_tags_do_not_change_pixels(tmp_path):
    width, height = 32, 18
    y, u, v = _random_planes(10, width, height, 2, 2, seed=700)
    raw = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "hdr.nut", raw, width, height, "yuv420p10le")

    pq = _reader_at_clip(
        clip, width, height, "yuv420p10le", depth=10, matrix="bt2020",
        color_space="bt2020nc", color_transfer="smpte2084", color_primaries="bt2020",
        hdr_mode=True)
    hlg = _reader_at_clip(
        clip, width, height, "yuv420p10le", depth=10, matrix="bt2020",
        color_space="bt2020nc", color_transfer="arib-std-b67", color_primaries="bt2020",
        hdr_mode=True)
    pq_frame = _read_one_frame(pq)
    hlg_frame = _read_one_frame(hlg)

    assert pq_frame.yuv_input == hlg_frame.yuv_input == PlanarIntake(
        "yuv420p10le", 10, 2, 2, "bt2020", "tv")
    assert pq_frame._bytes == hlg_frame._bytes == raw
    command = pq.command()
    assert _pix_fmt_arg(command) == "yuv420p10le"
    vf = _filter(command)
    for forbidden in ("in_color_matrix", "colorspace=", "tonemap", "zscale", "lut"):
        assert forbidden not in vf
    assert vf == _filter(hlg.command())


@ffmpeg_gated
def test_ffmpeg_reader_uyvy422_preserves_422_layout_and_deinterleaves(tmp_path):
    width, height = 32, 18
    y, u, v = _random_planes(8, width, height, 2, 1, seed=710)
    uyvy = np.empty((height, width // 2, 4), dtype=np.uint8)
    uyvy[:, :, 0] = u
    uyvy[:, :, 1] = y[:, 0::2]
    uyvy[:, :, 2] = v
    uyvy[:, :, 3] = y[:, 1::2]
    uyvy_raw = uyvy.tobytes()
    planar_expected = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "src_uyvy.nut", uyvy_raw, width, height, "uyvy422")

    reader = _reader_at_clip(clip, width, height, "uyvy422", depth=8)
    frame = _read_one_frame(reader)
    assert frame.yuv_input == PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv")
    assert frame._bytes == planar_expected, "uyvy422 must be preserved as yuv422p, never 4:2:0"
    assert _pix_fmt_arg(reader.command()) == "yuv422p"
    decoded = frame.get_frame_np()
    assert decoded.shape == (height, width, 3)


@ffmpeg_gated
def test_ffmpeg_reader_bt2020c_rgb_fallback_canonicalizes_matrix_and_decodes(tmp_path):
    width, height = 24, 12
    y, u, v = _random_planes(8, width, height, 1, 1, seed=730, limited=True)
    raw = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "bt2020c444.nut", raw, width, height, "yuv444p")
    reader = _reader_at_clip(
        clip, width, height, "yuv444p", depth=8, matrix="bt2020",
        color_space="bt2020c", color_range="tv")
    assert reader.intake is None, "bt2020c is rejected by plan_intake"
    payload = reader.read_frame()
    reader.close()
    assert payload is not None and len(payload) == width * height * 3
    assert any(payload), "RGB fallback pipe must be non-empty"

    command = reader.command()
    assert _pix_fmt_arg(command) == "rgb24"
    vf = _filter(command)
    assert "in_color_matrix=bt2020" in vf and "bt2020c" not in vf
    reference = _ffmpeg_rgb_reference(
        tmp_path, raw, width, height, "yuv444p", "rgb24", "bt2020", "tv")
    got = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).astype(np.float32) / 255.0
    error = np.abs(got - reference) * 255.0
    assert float(error.mean()) < 1.5
    assert float(error.max()) < 5.0


@ffmpeg_gated
@pytest.mark.parametrize("source_fmt,target_fmt,depth,hsub,vsub,color_range", [
    ("yuvj420p", "yuv420p", 8, 2, 2, None),
    ("yuvj422p", "yuv422p", 8, 2, 1, None),
    ("yuvj444p", "yuv444p", 8, 1, 1, None),
    ("yuv422p", "yuv422p", 8, 2, 1, "pc"),
    ("yuv444p", "yuv444p", 8, 1, 1, "pc"),
    ("yuv420p10le", "yuv420p10le", 10, 2, 2, "pc"),
    ("yuv422p10le", "yuv422p10le", 10, 2, 1, "pc"),
    ("yuv444p10le", "yuv444p10le", 10, 1, 1, "pc"),
])
def test_ffmpeg_reader_full_range_pc_plans_planar_and_preserves_codes(
        tmp_path, source_fmt, target_fmt, depth, hsub, vsub, color_range):
    width, height = 32, 18
    y, u, v = _random_planes(depth, width, height, hsub, vsub,
                             seed=720 + depth, limited=False)
    raw = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "pc.nut", raw, width, height, source_fmt)
    reader = _reader_at_clip(
        clip, width, height, source_fmt, depth=depth,
        color_range=color_range, color_space="bt709")
    frame = _read_one_frame(reader)
    expected = PlanarIntake(target_fmt, depth, hsub, vsub, "bt709", "pc")
    assert reader.intake == expected
    assert frame.yuv_input == expected
    assert frame._bytes == raw, "full-range codes must pass through, never rescale to tv"

    command = reader.command()
    assert _pix_fmt_arg(command) == target_fmt
    vf = _filter(command)
    assert ":in_range=pc:out_range=pc" in vf
    assert "in_color_matrix" not in vf
    assert "-s" not in command

    decoded = frame.get_frame_np()
    assert decoded.shape == (height, width, 3)
    assert decoded.dtype == (np.uint16 if depth == 10 else np.uint8)
    expected_scale = 65535.0 if depth == 10 else 255.0
    np.testing.assert_allclose(
        decoded.astype(np.float32) / expected_scale,
        unpack_planar_yuv_np(raw, width, height, intake=expected),
        atol=2.0 / expected_scale)

    out_pix_fmt = "rgb48le" if depth == 10 else "rgb24"
    reference = _ffmpeg_rgb_reference(
        tmp_path, raw, width, height, source_fmt, out_pix_fmt, "bt709", "pc")
    ours = decoded.astype(np.float32) / expected_scale
    error = np.abs(ours - reference) * 255.0
    if depth == 8 and target_fmt == "yuv420p":
        topleft = dataclasses.replace(expected, chroma_location="topleft")
        top_rgb = unpack_planar_yuv_np(raw, width, height, intake=topleft)
        top_error = np.abs(top_rgb - reference) * 255.0
        assert float(top_error.mean()) < 1.5
        assert float(top_error.max()) < 5.0
        assert float(error.mean()) > 2.0, "the left-sited kernel delta is expected to remain visible"
    else:
        assert float(error.mean()) < 1.5, f"{target_fmt} mean {error.mean():.3f}"
        assert float(np.percentile(error, 99)) < 6.0
        assert float(error.max()) < (12.0 if target_fmt == "yuv420p10le" else 5.0)


@ffmpeg_gated
@pytest.mark.parametrize("high_bitdepth,out_pix_fmt,chunk_factor", [
    (False, "rgb24", 3),
    (True, "rgb48le", 6),
])
def test_ffmpeg_reader_rgb_fallback_odd_dimensions_deliver_exact_chunks(
        tmp_path, high_bitdepth, out_pix_fmt, chunk_factor):
    """The crop+scale graph alone sets odd output geometry once the output `-s` is gone."""
    width, height = 15, 9
    y, u, v = _random_planes(8, width, height, 1, 1, seed=740)
    raw = _pack_planes(y, u, v)
    clip = _write_nut_clip(tmp_path / "odd444.nut", raw, width, height, "yuv444p")
    reader = fr.FFmpegRead(
        inputFile=clip, width=width, height=height, start_time=0.0, end_time=None,
        borderX=0, borderY=0, hdr_mode=False, high_bitdepth=high_bitdepth,
        backend="onnx", device="cpu", gpu_id=0, dtype="float32",
        color_space="bt709", color_primaries=None, color_transfer=None, color_range="tv",
        input_pixel_format="rgb24", ffmpeg_path=FFMPEG, stamp_pts=False, quiet=True,
    )
    try:
        assert reader.intake is None, "rgb24 is the RGB fallback pipe"
        expected_chunk = width * height * chunk_factor
        assert reader.inputFrameChunkSize == expected_chunk
        command = reader.command()
        assert "-s" not in command
        assert _pix_fmt_arg(command) == out_pix_fmt
        assert "in_color_matrix=bt709" in _filter(command)
    finally:
        reader.close()

    # Real decode: one exact chunk and no trailing partial chunk for odd 15x9 geometry.
    reader = fr.FFmpegRead(
        inputFile=clip, width=width, height=height, start_time=0.0, end_time=None,
        borderX=0, borderY=0, hdr_mode=False, high_bitdepth=high_bitdepth,
        backend="onnx", device="cpu", gpu_id=0, dtype="float32",
        color_space="bt709", color_primaries=None, color_transfer=None, color_range="tv",
        input_pixel_format="rgb24", ffmpeg_path=FFMPEG, stamp_pts=False, quiet=True,
    )
    frame = _read_one_frame(reader)
    assert len(frame._bytes) == expected_chunk
    reference = _ffmpeg_rgb_reference(
        tmp_path, raw, width, height, "yuv444p", out_pix_fmt, "bt709", "tv")
    if out_pix_fmt == "rgb24":
        got = np.frombuffer(frame._bytes, dtype=np.uint8).reshape(height, width, 3)
        got = got.astype(np.float32) / 255.0
    else:
        got = np.frombuffer(frame._bytes, dtype="<u2").reshape(height, width, 3)
        got = got.astype(np.float32) / 65535.0
    error = np.abs(got - reference) * 255.0
    assert float(error.mean()) < 1.5
    assert float(error.max()) < 5.0


@ffmpeg_gated
def test_ffmpeg_reader_rgb_fallback_honours_declared_bt601_matrix(tmp_path):
    """Regression for the bundled-ffmpeg trap: output `-s` made the filter decode as bt601.

    A bt601 limited-range red clip (Y=81, U=90, V=240) decoded with `in_color_matrix=bt601`
    must be pure red; the same bytes decoded with `in_color_matrix=bt709` must be orange-ish
    (different green), proving the declared matrix reaches swscale.
    """
    width, height = 16, 8
    raw = bytes([81]) * (width * height) + bytes([90]) * (width * height) + bytes([240]) * (width * height)
    clip = _write_nut_clip(tmp_path / "red601.nut", raw, width, height, "yuv444p")
    results = {}
    for color_space in ("bt601", "bt709"):
        reader = fr.FFmpegRead(
            inputFile=clip, width=width, height=height, start_time=0.0, end_time=None,
            borderX=0, borderY=0, hdr_mode=False, high_bitdepth=False,
            backend="onnx", device="cpu", gpu_id=0, dtype="float32",
            color_space=color_space, color_primaries=None, color_transfer=None,
            color_range="tv", input_pixel_format="rgb24", ffmpeg_path=FFMPEG,
            stamp_pts=False, quiet=True,
        )
        try:
            assert reader.intake is None, "rgb24 forces the RGB fallback filter"
            command = reader.command()
            assert "-s" not in command
            assert f"in_color_matrix={color_space}" in _filter(command)
        finally:
            reader.close()
        reader = fr.FFmpegRead(
            inputFile=clip, width=width, height=height, start_time=0.0, end_time=None,
            borderX=0, borderY=0, hdr_mode=False, high_bitdepth=False,
            backend="onnx", device="cpu", gpu_id=0, dtype="float32",
            color_space=color_space, color_primaries=None, color_transfer=None,
            color_range="tv", input_pixel_format="rgb24", ffmpeg_path=FFMPEG,
            stamp_pts=False, quiet=True,
        )
        frame = _read_one_frame(reader)
        assert len(frame._bytes) == width * height * 3
        results[color_space] = np.frombuffer(frame._bytes, dtype=np.uint8).reshape(height, width, 3)
    red601 = results["bt601"]
    red709 = results["bt709"]
    assert int(red601[..., 0].min()) >= 245 and int(red601[..., 1].max()) <= 5
    assert int(red601[..., 2].max()) <= 5
    assert int(red709[..., 1].min()) >= 15, "declared bt709 must not decode with bt601 coefficients"
    assert float(np.abs(red601.astype(int) - red709.astype(int)).max()) >= 15


# ---------------------------------------------------------------------------------------
# Verifier regressions: ncnn consumer boundary, torch-less 10-bit pack, bt2020c fallback
# ---------------------------------------------------------------------------------------


def _load_ncnn_module(monkeypatch, dotted: str):
    """Import a real ncnn consumer module with minimal dependency stubs when absent."""
    import importlib
    import importlib.util

    if importlib.util.find_spec("ncnn") is None:
        monkeypatch.setitem(sys.modules, "ncnn", types.ModuleType("ncnn"))
    if importlib.util.find_spec("cv2") is None:
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    if importlib.util.find_spec("rife_ncnn_vulkan_python") is None:
        package = types.ModuleType("rife_ncnn_vulkan_python")
        package.wrapped = types.SimpleNamespace()
        monkeypatch.setitem(sys.modules, "rife_ncnn_vulkan_python", package)
    was_loaded = dotted in sys.modules
    module = importlib.import_module(dotted)
    if not was_loaded:
        monkeypatch.setitem(sys.modules, dotted, module)
    return module


def _planar_frame(pix_fmt, hsub, vsub, *, width=8, height=6, seed=11):
    y, u, v = _random_planes(8, width, height, hsub, vsub, seed=seed)
    raw = _pack_planes(y, u, v)
    frame = Frame("ncnn", width, height, "cpu", 0, False, "float32", high_bitdepth=False)
    frame.yuv_input = PlanarIntake(pix_fmt, 8, hsub, vsub, "bt709", "tv")
    frame.set_frame_bytes(raw)
    rgb = planar_yuv_to_rgb_np(raw, width, height, intake=frame.yuv_input)
    return frame, raw, np.ascontiguousarray(rgb).tobytes()


@pytest.mark.parametrize("pix_fmt,hsub,vsub", [("yuv420p", 2, 2), ("yuv444p", 1, 1)])
def test_ncnn_upscale_consumer_gets_rgb24_not_planar(monkeypatch, pix_fmt, hsub, vsub):
    upscale_ncnn = _load_ncnn_module(monkeypatch, "backend.rve_backend.ncnn.upscale_ncnn")
    frame, raw, expected_rgb = _planar_frame(pix_fmt, hsub, vsub)
    width, height = frame.width, frame.height
    assert frame.get_frame_bytes() == raw, "writer raw-planar contract must stay untouched"

    class _Net:
        def __init__(self):
            self.calls = []

        def process_bytes(self, payload, w, h, channels):
            self.calls.append((payload, w, h, channels))
            return bytes(3 * w * h)

    obj = object.__new__(upscale_ncnn.UpscaleNCNN)
    obj.net = _Net()
    obj.width, obj.height = width, height
    obj.backend, obj.hdr_mode = "ncnn", False
    frame.pts = 1.25
    out = obj(frame)
    payload, w, h, channels = obj.net.calls[0]
    assert (len(payload), w, h, channels) == (3 * width * height, width, height, 3)
    assert payload == expected_rgb, "ncnn received non-RGB bytes from the planar frame"
    if pix_fmt == "yuv444p":
        assert payload != raw, "yuv444p planar length equals RGB24; content must still be decoded"
    else:
        assert len(raw) != len(payload)
    assert out.pts == 1.25


@pytest.mark.parametrize("pix_fmt,hsub,vsub", [("yuv420p", 2, 2), ("yuv444p", 1, 1)])
def test_ncnn_interpolate_consumer_gets_rgb24_on_all_paths(monkeypatch, pix_fmt, hsub, vsub):
    interp_ncnn = _load_ncnn_module(monkeypatch, "backend.rve_backend.ncnn.interpolate_ncnn")
    f1, raw1, rgb1 = _planar_frame(pix_fmt, hsub, vsub, seed=21)
    f2, raw2, rgb2 = _planar_frame(pix_fmt, hsub, vsub, seed=22)
    f3, raw3, rgb3 = _planar_frame(pix_fmt, hsub, vsub, seed=23)
    f4, raw4, rgb4 = _planar_frame(pix_fmt, hsub, vsub, seed=24)
    width, height = f1.width, f1.height

    class _Render:
        def __init__(self):
            self.calls = []

        def process_bytes(self, a, b, timestep):
            self.calls.append((a, b, timestep))
            return bytes(3 * width * height)

    obj = object.__new__(interp_ncnn.InterpolateRIFENCNN)
    obj.frame0 = None
    obj.interpolateFactor = 2
    obj.max_timestep = 0.5
    obj.width, obj.height = width, height
    obj.backend, obj.hdr_mode, obj.paused = "ncnn", False, False
    obj.render = _Render()

    assert list(obj(f1)) == []
    assert obj.frame0 == rgb1 and len(obj.frame0) == 3 * width * height
    produced = list(obj(f2))
    assert len(produced) == 1
    a, b, timestep = obj.render.calls[-1]
    assert a == rgb1 and b == rgb2 and timestep == 0.5
    assert len(a) == len(b) == 3 * width * height
    if pix_fmt == "yuv444p":
        assert a != raw1 and b != raw2
    assert obj.frame0 == rgb2

    # Transition path and the following normal call must both pass RGB bytes.
    produced = list(obj(f3, transition=True))
    assert len(produced) == 1
    a, b, timestep = obj.render.calls[-1]
    assert a == rgb2 and b == rgb3 and timestep == 0.5
    assert obj.frame0 == rgb3
    list(obj(f4))
    a, b, timestep = obj.render.calls[-1]
    assert a == rgb3 and b == rgb4
    assert isinstance(a, bytes) and isinstance(b, bytes)


@pytest.mark.parametrize("pix_fmt,hsub,vsub", [
    ("yuv422p10le", 2, 1),
    ("yuv444p10le", 1, 1),
])
def test_10bit_torchless_mismatch_packs_pipe_without_torch(monkeypatch, pix_fmt, hsub, vsub):
    from backend.rve_backend.utils import frame as frame_module

    monkeypatch.setattr(frame_module, "_torch", None)
    monkeypatch.setattr(frame_module, "_torch_utils", None)
    width, height = 16, 10
    y, u, v = _random_planes(10, width, height, hsub, vsub, seed=31)
    raw = _pack_planes(y, u, v)
    frame = Frame("onnx", width, height, "cpu", 0, False, "float32", high_bitdepth=True)
    source_intake = PlanarIntake(pix_fmt, 10, hsub, vsub, "bt709", "tv")
    frame.yuv_input = source_intake
    frame.set_frame_bytes(raw)
    expected_rgb = planar_yuv_to_rgb_np(raw, width, height, intake=source_intake)

    fw.ensure_pipe_output_frame(frame, True, "yuv420p10le", "bt709")
    payload = frame.get_frame_bytes()
    assert isinstance(payload, (bytes, bytearray, memoryview))
    assert len(payload) == width * height * 3, "10-bit 4:2:0 pipe is 3 bytes/pixel"
    expected = pack_rgb_to_yuv420p10_np(
        expected_rgb, width, height, matrix="bt709", pixel_format="yuv420p10le").tobytes()
    np.testing.assert_array_equal(
        np.frombuffer(payload, dtype="<u2"), np.frombuffer(expected, dtype="<u2"))
    assert frame.yuv10_output is True and frame.yuv10_format == "yuv420p10le"
    assert frame.yuv_input is not None and frame.yuv_input.pixel_format == "yuv420p10le"
    decoded = frame.get_frame_np()
    assert decoded.shape == (height, width, 3) and decoded.dtype == np.uint16


def test_pack_rgb_to_yuv420p10_np_solid_colours_and_odd_geometry():
    width, height = 5, 3
    white = np.full((height, width, 3), 255, dtype=np.uint8)
    black = np.zeros((height, width, 3), dtype=np.uint8)
    packed_white = pack_rgb_to_yuv420p10_np(white, width, height)
    packed_black = pack_rgb_to_yuv420p10_np(black, width, height)
    n_y = width * height
    n_c = ((width + 1) // 2) * ((height + 1) // 2)
    assert packed_white.size == packed_black.size == n_y + 2 * n_c
    assert set(packed_white[:n_y].tolist()) == {940}
    assert set(packed_white[n_y:n_y + n_c].tolist()) == {512}
    assert set(packed_white[n_y + n_c:].tolist()) == {512}
    assert set(packed_black[:n_y].tolist()) == {64}
    assert set(packed_black[n_y:n_y + n_c].tolist()) == {512}
    assert set(packed_black[n_y + n_c:].tolist()) == {512}
    p010 = pack_rgb_to_yuv420p10_np(white, width, height, pixel_format="p010le")
    assert p010.size == n_y + 2 * n_c
    assert set(p010[:n_y].tolist()) == {940 << 6}


@pytest.mark.parametrize("matrix", ["bt709", "bt2020"])
def test_pack_rgb_to_yuv420p10_np_matches_torch_packer_within_one_level(matrix):
    torch = pytest.importorskip("torch")
    try:
        from backend.rve_backend.pytorch.torch_utils import TorchUtils
    except Exception as error:  # pragma: no cover - environment dependent
        pytest.skip(f"TorchUtils unavailable: {error}")
    rng = np.random.default_rng(20261228)
    max_delta = 0
    for width, height in ((8, 6), (5, 7), (3, 3), (17, 9), (32, 24)):
        rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        got = pack_rgb_to_yuv420p10_np(
            rgb, width, height, matrix=matrix, pixel_format="yuv420p10le").astype(np.int32)
        utils = TorchUtils(width=width, height=height, device_type="cpu",
                           hdr_mode=False, high_bitdepth=True)
        tensor = torch.from_numpy(rgb.copy()).float().div(255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        packed = utils.tensor_to_yuv420p10(tensor, matrix=matrix)
        arr = packed.cpu().numpy() if hasattr(packed, "cpu") else packed
        ref = np.asarray(arr, dtype=np.uint16).astype(np.int32)
        assert got.shape == ref.shape
        max_delta = max(max_delta, int(np.abs(got - ref).max()))
    assert max_delta <= 1, f"{matrix}: max delta {max_delta}"
