"""The int8 probe's two jobs are separable, and the shipped path takes only one of them.

Why this is pinned: the probe used to certify the picture before the first frame, and that verdict both
moved with the configuration it certified (the pair set is not a function of the clip alone) and was
overwritten by every forced `int8Fit` - which is what the Fast preset sets. So the certification is now
opt-in, the calibration stays mandatory, and a log line must not claim the fp16 engine runs while the
render is running the body.

These tests hold the seam, not the arithmetic: the numbers that matter are measured on renders
(`harness/docs/wsp/verified/`), because that is what a viewer sees.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# The repo root is on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.


def test_calibration_only_result_quotes_no_percentage():
    probe_mod = pytest.importorskip("backend.rve_backend.utils.Int8Probe")
    result = probe_mod.Int8ProbeResult(
        True, float("nan"), float("nan"), float("nan"), 0, 0.1, "calibration only",
        frames_used=24, certified=False)
    text = result.stats()
    assert "calibration only" in text
    assert "24 frames" in text
    # a withheld number must not reappear as "nan%" - that is how a withdrawn figure gets quoted again
    assert "nan" not in text.lower()
    assert "composition" not in text


def test_certifying_result_still_prints_the_verdict():
    probe_mod = pytest.importorskip("backend.rve_backend.utils.Int8Probe")
    result = probe_mod.Int8ProbeResult(False, 0.082, 0.266, 25, 7, 0.1, "over the bar")
    text = result.stats()
    assert "composition" in text and "fp16" in text


def test_certification_is_opt_in_in_the_probe_signature():
    probe_mod = pytest.importorskip("backend.rve_backend.utils.Int8Probe")
    assert inspect.signature(probe_mod.probe).parameters["certify"].default is True


def test_the_body_serves_only_the_whole_frame_path():
    """The upscaler's tile path is the authority: a tile upscaler or a nonzero tilesize means the body is not wired in."""
    rv = pytest.importorskip("backend.rve_backend.render_video")
    whole = SimpleNamespace(upscaleOption=SimpleNamespace(tile_upscaler=None, tilesize=0))
    assert rv.Render._int8_body_serves_this_render(whole) is True
    for tiled in (
        SimpleNamespace(upscaleOption=SimpleNamespace(tile_upscaler=object(), tilesize=0)),
        SimpleNamespace(upscaleOption=SimpleNamespace(tile_upscaler=None, tilesize=512)),
        SimpleNamespace(),
    ):
        assert rv.Render._int8_body_serves_this_render(tiled) is False


def _upscaler(arch: str, model):
    wrapper = SimpleNamespace(get_arch_name=lambda: arch, get_model=lambda: model)
    return SimpleNamespace(upscale_model_wrapper=wrapper, getScale=lambda: 2)


def test_the_int8_probe_is_skipped_for_a_forced_fp16_verdict():
    """Best preset forces fp16: the int8 body never runs, so its probe must not decode the clip."""
    rv = pytest.importorskip("backend.rve_backend.render_video")
    video = object.__new__(rv.Render)
    video.int8Fit = "fp16"
    video.upscaleOption = _upscaler("RealESRGAN Compact", SimpleNamespace(body=[]))
    reason = video._int8_probe_skip_reason()
    assert "forced fp16" in reason and "int8 body" in reason


def test_the_int8_probe_is_skipped_for_a_non_compact_model():
    """SPAN has no Compact body: the probe used to decode frames only to fail in compact_shape."""
    rv = pytest.importorskip("backend.rve_backend.render_video")
    video = object.__new__(rv.Render)
    video.int8Fit = "auto"
    video.upscaleOption = _upscaler("SPAN", SimpleNamespace(conv_1=object()))
    reason = video._int8_probe_skip_reason()
    assert "SPAN" in reason and "Compact" in reason


def test_the_int8_probe_still_runs_for_a_compact_forced_int8_render():
    rv = pytest.importorskip("backend.rve_backend.render_video")
    video = object.__new__(rv.Render)
    video.int8Fit = "int8"
    video.upscaleOption = _upscaler("RealESRGAN Compact", SimpleNamespace(body=[]))
    assert video._int8_probe_skip_reason() == ""


def test_setup_upscale_skips_the_probe_when_it_cannot_run(monkeypatch):
    """The skip is wired before any probe decode: int8Frames stays None and the option is fp16."""
    rv = pytest.importorskip("backend.rve_backend.render_video")
    from backend.rve_backend.utils import VramBudget as vb

    lines: list[str] = []
    monkeypatch.setattr(rv, "log", lambda message, *args, **kwargs: lines.append(message % args if args else message))
    monkeypatch.setattr(vb, "log_budget", lambda _label: None)

    video = object.__new__(rv.Render)
    video.backend, video.device = "pytorch", "cpu"
    video.upscaleModel = "model.pth"
    video.tileReuse = False
    video.int8Fit = "auto"
    video.int8Frames = None
    video.override_upscale_scale = None
    video.yuv10Matrix = "bt709"
    video.width, video.height = 32, 32
    video.upscaleOption = _upscaler("SPAN", SimpleNamespace(conv_1=object()))
    monkeypatch.setattr(rv.Render, "upscalePytorchObject", lambda self, _model: video.upscaleOption)

    def fail_probe(*_args, **_kwargs):
        raise AssertionError("the Compact-only probe must not run for SPAN")

    video._probe_int8_fit = fail_probe
    video.setupUpscale()

    assert video.int8Frames is None
    assert video.int8Fit == "fp16" and video.upscaleOption.int8Fit == "fp16"
    assert any("int8 probe skipped" in line and "SPAN" in line for line in lines), lines


def test_setup_upscale_runs_the_probe_for_compact_fast(monkeypatch):
    rv = pytest.importorskip("backend.rve_backend.render_video")
    from backend.rve_backend.utils import VramBudget as vb

    monkeypatch.setattr(rv, "log", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vb, "log_budget", lambda _label: None)

    video = object.__new__(rv.Render)
    video.backend, video.device = "pytorch", "cpu"
    video.upscaleModel = "model.pth"
    video.tileReuse = False
    video.int8Fit = "int8"
    video.int8Frames = None
    video.override_upscale_scale = None
    video.yuv10Matrix = "bt709"
    video.width, video.height = 32, 32
    video.upscaleOption = _upscaler("RealESRGAN Compact", SimpleNamespace(body=[]))
    monkeypatch.setattr(rv.Render, "upscalePytorchObject", lambda self, _model: video.upscaleOption)

    calls = []

    def fake_probe(certify=True):
        calls.append(certify)
        video.int8Frames = ["frame-0"]
        return "fp16"

    video._probe_int8_fit = fake_probe
    video.setupUpscale()

    assert calls == [False], "forced int8 asks for calibration only"
    assert video.int8Fit == "int8"
    assert video.upscaleOption.int8Fit == "int8"
    assert video.upscaleOption.int8Frames == ["frame-0"]


def test_read_indices_limits_ffmpeg_and_drains_before_closing(monkeypatch):
    """The old early stdout close made ffmpeg print Broken pipe; -frames:v + drain stops it cleanly."""
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import io
    import subprocess

    from backend.rve_backend.utils import Int8Probe

    w, h = 4, 3
    size = w * h * 3
    frames = [bytes([index]) * size for index in range(6)]

    class _Stdout:
        def __init__(self):
            self._buf = io.BytesIO(b"".join(frames))
            self.drained = False
            self.closed = False

        def read(self, n=-1):
            if n == -1:
                self.drained = True
            return self._buf.read(n)

        def close(self):
            self.closed = True

    class _Proc:
        def __init__(self, argv):
            self.argv = list(argv)
            self.stdout = _Stdout()
            self.waited = False

        def wait(self):
            self.waited = True

    proc = {}
    monkeypatch.setattr(Int8Probe, "FF", "ffmpeg")
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **_kwargs: proc.setdefault("p", _Proc(argv)))

    result = Int8Probe._read_indices("clip.mov", [0, 2, 4], w, h)
    running = proc["p"]
    assert set(result) == {0, 2, 4}
    assert running.argv[running.argv.index("-frames:v") + 1] == "5"
    assert running.stdout.drained and running.stdout.closed and running.waited


def test_the_first_frame_gate_is_a_gross_gate_not_the_acceptance_bar():
    """The record's own separation, pinned: valid bodies 0.00000-0.28825%, bugs 3.53-100%."""
    body_mod = pytest.importorskip("backend.rve_backend.pytorch.Int8Body")
    assert body_mod.FIRST_FRAME_SANITY > 0.1, "the gate must not borrow the acceptance bar - n=1 has no population"
    for share in (0.0, 0.00442, 0.01917, 0.28825):
        assert body_mod.Int8Body.sanity_ok(share), f"{share}% is a valid body reading"
    for share in (3.53, 29.5, 100.0):
        assert not body_mod.Int8Body.sanity_ok(share), f"{share}% is the signature of a coverage bug"


# ======================================================================================
# the probe's decode contract: planar H.273 where plan_intake has a target, rgb24 fallback
#
# Why this is pinned: the old probe hard-coded an untagged `scale=w:h -pix_fmt rgb24` read,
# so an untagged 8-bit auto-rgb24 decoded as bt601 while the render reader used bt709
# (mean 23.5 levels, 94.3% pixels > 8), and 10-bit sources were reduced to 8-bit before
# calibration. The planar pipe follows the same intake contract as the render reader.
# ======================================================================================


def _metadata(pixel_format, *, color_space="bt709", color_range="tv", chroma_location=None,
              bit_depth=None, hdr_mode=False):
    from backend.rve_backend.utils.Int8Probe import StreamMetadata
    from backend.rve_backend.utils.pixel_depth import source_bit_depth

    if bit_depth is None:
        bit_depth = source_bit_depth(pixel_format)
    return StreamMetadata(pixel_format, color_space, color_range, chroma_location, bit_depth, hdr_mode)


@pytest.mark.parametrize(
    "pixel_format, bit_depth, color_space, color_range, expected_format, hsub, vsub, expected_range",
    [
        ("yuv420p", 8, "bt709", "tv", "yuv420p", 2, 2, "tv"),
        ("yuv422p", 8, "bt709", None, "yuv422p", 2, 1, "tv"),
        ("yuv444p", 8, "bt709", None, "yuv444p", 1, 1, "tv"),
        ("yuv420p10le", 10, "bt709", "tv", "yuv420p10le", 2, 2, "tv"),
        ("yuv422p10le", 10, "bt709", None, "yuv422p10le", 2, 1, "tv"),
        ("yuv444p10le", 10, "bt709", None, "yuv444p10le", 1, 1, "tv"),
        ("yuvj420p", 8, "bt709", None, "yuv420p", 2, 2, "pc"),
        ("yuvj422p", 8, "bt709", None, "yuv422p", 2, 1, "pc"),
        ("yuvj444p", 8, "bt709", None, "yuv444p", 1, 1, "pc"),
        ("yuv420p", 8, "bt709", "pc", "yuv420p", 2, 2, "pc"),
    ],
)
def test_planar_decode_contract_targets_supported_formats(
    pixel_format, bit_depth, color_space, color_range, expected_format, hsub, vsub, expected_range,
):
    from backend.rve_backend.utils.Int8Probe import _plan_decode_contract

    meta = _metadata(
        pixel_format, color_space=color_space, color_range=color_range, bit_depth=bit_depth,
    )
    contract = _plan_decode_contract(meta, 8, 6)
    assert contract.mode == "planar"
    assert contract.pixel_format == expected_format
    assert contract.intake is not None
    assert contract.intake.pixel_format == expected_format
    assert contract.intake.depth == bit_depth
    assert (contract.intake.hsub, contract.intake.vsub) == (hsub, vsub)
    assert contract.intake.matrix == "bt709"
    assert contract.intake.range == expected_range
    assert contract.video_filter == f"scale=8:6:in_range={expected_range}:out_range={expected_range}"


@pytest.mark.parametrize(
    "pixel_format, bit_depth, hsub, vsub, width, height",
    [
        ("yuv420p", 8, 2, 2, 5, 3),
        ("yuv422p", 8, 2, 1, 5, 3),
        ("yuv444p", 8, 1, 1, 5, 3),
        ("yuv420p10le", 10, 2, 2, 5, 3),
        ("yuv422p10le", 10, 2, 1, 5, 3),
        ("yuv444p10le", 10, 1, 1, 5, 3),
    ],
)
def test_planar_contract_frame_bytes_use_exact_ceil_chroma_geometry(
    pixel_format, bit_depth, hsub, vsub, width, height,
):
    from backend.rve_backend.utils.Int8Probe import _plan_decode_contract

    contract = _plan_decode_contract(_metadata(pixel_format, bit_depth=bit_depth), width, height)
    luma = width * height
    chroma = ((width + hsub - 1) // hsub) * ((height + vsub - 1) // vsub)
    expected = (luma + 2 * chroma) * (2 if bit_depth == 10 else 1)
    assert contract.mode == "planar"
    assert contract.frame_bytes == expected


def test_planar_decode_frame_is_pure_numpy_hwc_float32_without_torch(monkeypatch):
    import numpy as np

    from backend.rve_backend.utils.Int8Probe import _decode_frame, _plan_decode_contract

    contract = _plan_decode_contract(_metadata("yuv420p10le"), 5, 3)
    raw = bytes(contract.frame_bytes)
    img = _decode_frame(raw, contract, 5, 3)
    assert isinstance(img, np.ndarray)
    assert img.shape == (3, 5, 3)
    assert img.dtype == np.float32
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0


@pytest.mark.parametrize(
    "pixel_format, bit_depth, color_space, color_range, expected_matrix, expected_range",
    [
        ("rgb24", 8, "bt709", "tv", "bt709", "tv"),
        ("bgr24", 8, "bt709", None, "bt709", "tv"),
        ("rgba", 8, None, None, "bt709", "tv"),
        ("gray", 8, "bt709", None, "bt709", "tv"),
        ("yuv420p12le", 12, "bt709", None, "bt709", "tv"),
        ("yuv420p", 8, "fcc", None, "bt709", "tv"),
        ("yuv420p", 8, "fcc", "pc", "bt709", "pc"),
        ("gray", 8, "bt2020nc", "tv", "bt2020", "tv"),
        ("gray", 8, "smpte170m", "tv", "bt601", "tv"),
        ("yuv420p", 8, "bt2020c", "tv", "bt2020", "tv"),
        ("gray", 8, None, None, "bt709", "tv"),
        ("yuvj420p", 8, "fcc", None, "bt709", "pc"),
    ],
)
def test_rgb24_fallback_carries_explicit_matrix_and_range_tags(
    pixel_format, bit_depth, color_space, color_range, expected_matrix, expected_range,
):
    from backend.rve_backend.utils.Int8Probe import _plan_decode_contract

    meta = _metadata(
        pixel_format, color_space=color_space, color_range=color_range, bit_depth=bit_depth,
    )
    contract = _plan_decode_contract(meta, 8, 6)
    assert contract.mode == "rgb24"
    assert contract.pixel_format == "rgb24"
    assert contract.intake is None
    assert contract.matrix == expected_matrix
    assert contract.in_range == expected_range
    assert contract.frame_bytes == 8 * 6 * 3
    assert contract.video_filter == (
        f"scale=8:6:in_color_matrix={expected_matrix}:in_range={expected_range}:out_range=pc"
    )


def test_planar_contract_keeps_declared_matrix_and_untagged_hdr_default():
    from backend.rve_backend.utils.Int8Probe import _plan_decode_contract

    tagged = _plan_decode_contract(_metadata("yuv420p", color_space="bt2020nc"), 8, 6)
    assert tagged.mode == "planar" and tagged.intake.matrix == "bt2020"
    sdr601 = _plan_decode_contract(_metadata("yuv420p", color_space="smpte170m"), 8, 6)
    assert sdr601.mode == "planar" and sdr601.intake.matrix == "smpte170m"
    hdr_unset = _plan_decode_contract(_metadata("yuv420p10le", color_space=None, hdr_mode=True), 8, 6)
    assert hdr_unset.mode == "planar" and hdr_unset.intake.matrix == "bt2020"


def test_rgb24_fallback_untagged_hdr_defaults_to_bt2020():
    from backend.rve_backend.utils.Int8Probe import _plan_decode_contract

    contract = _plan_decode_contract(
        _metadata("rgb24", color_space=None, color_range=None, hdr_mode=True), 8, 6,
    )
    assert contract.mode == "rgb24"
    assert contract.matrix == "bt2020"
    assert "in_color_matrix=bt2020" in contract.video_filter


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("left", "left"),
        ("LEFT", "left"),
        ("center", "center"),
        ("topleft", "topleft"),
        ("top-left", "topleft"),
        ("bottomleft", "bottomleft"),
        (None, None),
        ("unspecified", None),
        ("reserved0", None),
        ("not-a-siting", None),
    ],
)
def test_chroma_location_is_carried_into_the_planar_intake(tag, expected):
    from backend.rve_backend.utils.Int8Probe import _plan_decode_contract

    meta = _metadata("yuv420p10le", chroma_location=tag, bit_depth=10)
    contract = _plan_decode_contract(meta, 8, 6)
    assert contract.mode == "planar"
    assert contract.intake.chroma_location == expected
    assert contract.chroma_location == expected


def test_planar_opt_out_forces_exact_legacy_rgb24_contract(monkeypatch):
    from backend.rve_backend.utils import Int8Probe

    monkeypatch.setenv(Int8Probe.PLANAR_INTAKE_ENV, "0")

    def fail_probe(*_args, **_kwargs):
        raise AssertionError("RVE_INT8_PLANAR=0 must not probe metadata")

    monkeypatch.setattr(Int8Probe, "_probe_stream_metadata", fail_probe)
    contract = Int8Probe._decode_contract("clip.mkv", 4, 3)
    assert contract.mode == "rgb24-legacy"
    assert contract.pixel_format == "rgb24"
    assert contract.video_filter == "scale=4:3"
    assert contract.frame_bytes == 4 * 3 * 3
    assert contract.intake is None


def test_metadata_probe_failure_falls_back_to_legacy_rgb24(monkeypatch):
    from backend.rve_backend.utils import Int8Probe

    monkeypatch.delenv(Int8Probe.PLANAR_INTAKE_ENV, raising=False)
    monkeypatch.setattr(Int8Probe, "_probe_stream_metadata", lambda *_a, **_k: None)
    contract = Int8Probe._decode_contract("clip.mov", 4, 3)
    assert contract.mode == "rgb24-legacy"
    assert contract.pixel_format == "rgb24"
    assert contract.video_filter == "scale=4:3"
    assert contract.frame_bytes == 4 * 3 * 3


def test_stream_metadata_probe_reads_ffprobe_fields_and_swallows_failure(monkeypatch):
    from backend.rve_backend.utils import Int8Probe
    from backend.rve_backend.utils import ffprobe as ffprobe_mod

    fields = {
        "pixel_format": "yuv420p10le",
        "color_space": "bt2020nc",
        "color_range": "tv",
        "chroma_location": "left",
        "bit_depth": 10,
        "is_hdr": True,
    }

    class _Snapshot:
        pass

    class _FakeProbe:
        def __init__(self, path, *, ffmpeg_path=None):
            self.path = path
            self.ffmpeg_path = ffmpeg_path

        def snapshot(self):
            snap = _Snapshot()
            snap.fields = dict(fields)
            return snap

    monkeypatch.setattr(ffprobe_mod, "VideoProbe", _FakeProbe)
    meta = Int8Probe._probe_stream_metadata("clip.mkv", ffmpeg_path="/x/ffmpeg")
    assert meta.pixel_format == "yuv420p10le"
    assert meta.color_space == "bt2020nc"
    assert meta.color_range == "tv"
    assert meta.chroma_location == "left"
    assert meta.bit_depth == 10
    assert meta.hdr_mode is True

    class _BoomProbe:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("ffprobe missing")

    monkeypatch.setattr(ffprobe_mod, "VideoProbe", _BoomProbe)
    assert Int8Probe._probe_stream_metadata("clip.mkv") is None


class _StreamingProc:
    def __init__(self, payload, argv):
        import io

        self.argv = list(argv)
        self.stdout = io.BytesIO(payload)
        self.waited = False

    def wait(self):
        self.waited = True


def _fake_read_env(monkeypatch, contract):
    """Patch metadata/ffmpeg/tensor conversion so the three reads can run without torch."""
    import subprocess

    from backend.rve_backend.utils import Int8Probe

    monkeypatch.delenv(Int8Probe.PLANAR_INTAKE_ENV, raising=False)
    meta = _metadata("yuv420p10le", color_range="tv", chroma_location="left", bit_depth=10)
    monkeypatch.setattr(Int8Probe, "_probe_stream_metadata", lambda *_a, **_k: meta)
    monkeypatch.setattr(Int8Probe, "_frame_tensor", lambda img: img)
    captured = {"runs": [], "popens": []}
    payload = bytes(contract.frame_bytes * 5)

    def fake_run(argv, **kwargs):
        captured["runs"].append(list(argv))
        if "-vf" not in argv:
            return SimpleNamespace(stderr="  Duration: 00:00:02.00, start: 0.000000, bitrate: 1 kb/s")
        return SimpleNamespace(stdout=bytes(contract.frame_bytes * 3))

    def fake_popen(argv, **kwargs):
        captured["popens"].append(list(argv))
        proc = _StreamingProc(payload, argv)
        return proc

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return Int8Probe, captured


def test_all_three_reads_request_the_same_planar_contract(monkeypatch):
    from backend.rve_backend.utils import Int8Probe, TemporalReuse

    sample = Int8Probe._plan_decode_contract(
        _metadata("yuv420p10le", color_range="tv", chroma_location="left", bit_depth=10), 4, 2,
    )
    probe_mod, captured = _fake_read_env(monkeypatch, sample)

    pairs = probe_mod._read_pairs("clip.mkv", 1, 4, 2)
    assert len(pairs) == 1 and len(pairs[0]) == 3
    frame_args = [argv for argv in captured["runs"] if "-vf" in argv]
    assert len(frame_args) == 1
    assert frame_args[0][frame_args[0].index("-vf") + 1] == sample.video_filter
    assert frame_args[0][frame_args[0].index("-pix_fmt") + 1] == sample.pixel_format
    assert frame_args[0].index("-ss") < frame_args[0].index("-i")
    assert frame_args[0][frame_args[0].index("-frames:v") + 1] == "3"

    got = probe_mod._read_indices("clip.mkv", [0, 2, 4], 4, 2)
    assert set(got) == {0, 2, 4}
    index_argv = captured["popens"][-1]
    assert index_argv[index_argv.index("-vf") + 1] == sample.video_filter
    assert index_argv[index_argv.index("-pix_fmt") + 1] == sample.pixel_format
    assert index_argv[index_argv.index("-frames:v") + 1] == "5"

    class _FakeGate:
        def __init__(self, **_kwargs):
            self.calls = 0
            self.last_delta = 0.0

        def is_duplicate(self, _tensor):
            self.calls += 1
            if self.calls == 1:
                return False
            self.last_delta = float(self.calls)
            return True

    monkeypatch.setattr(TemporalReuse, "ReferenceFrameGate", _FakeGate)
    events = probe_mod._scan_reuse_events("clip.mkv", 4, 2, 5.0, 3, limit=8)
    assert len(events) == 4
    scan_argv = captured["popens"][-1]
    assert scan_argv[scan_argv.index("-vf") + 1] == sample.video_filter
    assert scan_argv[scan_argv.index("-pix_fmt") + 1] == sample.pixel_format


def test_opt_out_read_indices_uses_exact_legacy_rgb24_argv(monkeypatch):
    import io
    import subprocess

    from backend.rve_backend.utils import Int8Probe

    monkeypatch.setenv(Int8Probe.PLANAR_INTAKE_ENV, "0")
    monkeypatch.setattr(
        Int8Probe, "_probe_stream_metadata",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("opt-out must not probe metadata")),
    )
    monkeypatch.setattr(Int8Probe, "_frame_tensor", lambda img: img)
    payload = bytes([7]) * (4 * 3 * 3) * 5
    captured = []

    class _Proc:
        def __init__(self, argv):
            self.argv = list(argv)
            self.stdout = io.BytesIO(payload)

        def wait(self):
            return 0

    def fake_popen(argv, **kwargs):
        captured.append(list(argv))
        return _Proc(argv)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    got = Int8Probe._read_indices("clip.mov", [0, 1], 4, 3)
    assert set(got) == {0, 1}
    argv = captured[0]
    assert argv[argv.index("-vf") + 1] == "scale=4:3"
    assert argv[argv.index("-pix_fmt") + 1] == "rgb24"
    assert argv[argv.index("-frames:v") + 1] == "2"


def test_real_ffmpeg_tagged_clip_uses_planar_h273_and_matches_reference(tmp_path):
    import shutil
    import subprocess

    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not (ffmpeg and ffprobe):
        pytest.skip("system ffmpeg/ffprobe not available")

    from backend.rve_backend.utils import Int8Probe

    clip = tmp_path / "tagged444.mkv"
    made = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=0.4",
         "-pix_fmt", "yuv444p10le", "-c:v", "ffv1",
         "-color_range", "tv", "-colorspace", "bt709",
         "-color_primaries", "bt709", "-color_trc", "bt709",
         str(clip)],
        capture_output=True,
    )
    if made.returncode != 0:
        pytest.skip(f"ffmpeg could not encode the tagged fixture: {made.stderr.decode('utf-8', 'replace')[:200]}")

    previous_ff = Int8Probe.FF
    Int8Probe.FF = ffmpeg
    try:
        meta = Int8Probe._probe_stream_metadata(str(clip), ffmpeg_path=ffmpeg)
        assert meta is not None
        assert meta.pixel_format == "yuv444p10le"
        assert meta.bit_depth == 10
        assert meta.color_space == "bt709"

        contract = Int8Probe._decode_contract(str(clip), 64, 48)
        assert contract.mode == "planar"
        assert contract.pixel_format == "yuv444p10le"
        assert contract.intake.matrix == "bt709"
        assert contract.intake.range == "tv"

        raw = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(clip),
             "-frames:v", "1", "-vf", contract.video_filter,
             "-pix_fmt", contract.pixel_format, "-f", "rawvideo", "-"],
            capture_output=True,
        ).stdout
        assert len(raw) == contract.frame_bytes
        img = Int8Probe._decode_frame(raw, contract, 64, 48)

        reference = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(clip),
             "-frames:v", "1",
             "-vf", "scale=64:48:in_color_matrix=bt709:in_range=tv:out_range=pc",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True,
        ).stdout
        ref_img = np.frombuffer(reference, dtype=np.uint8).reshape(48, 64, 3).astype(np.float32) / 255.0
        diff = np.abs(img - ref_img) * 255.0
        assert float(diff.mean()) < 1.0, f"planar bt709 decode drifted {diff.mean():.3f} levels from ffmpeg"
        assert float(diff.max()) < 1.0, f"planar bt709 decode peak drift {diff.max():.3f} levels"

        tagged = tmp_path / "tagged420_left.mkv"
        made = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=0.4",
             "-pix_fmt", "yuv420p10le", "-c:v", "ffv1",
             "-color_range", "tv", "-colorspace", "bt709",
             "-color_primaries", "bt709", "-color_trc", "bt709",
             "-chroma_sample_location", "left", str(tagged)],
            capture_output=True,
        )
        if made.returncode == 0:
            left_meta = Int8Probe._probe_stream_metadata(str(tagged), ffmpeg_path=ffmpeg)
            assert left_meta is not None and left_meta.chroma_location == "left"
            left_contract = Int8Probe._decode_contract(str(tagged), 64, 48)
            assert left_contract.mode == "planar"
            assert left_contract.intake.chroma_location == "left"
    finally:
        Int8Probe.FF = previous_ff
