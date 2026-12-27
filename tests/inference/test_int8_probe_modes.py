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

# The repo root and `backend/` are on `sys.path` through `tests/conftest.py`; a test that needs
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
