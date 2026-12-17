"""Preflight mode policy: explicit fast/best and the rough auto total-time estimate.

The anchors are the measured values in harness trt-opt-levels plus the 2026-12-17 TensorRT-RTX runs.
"auto" compares build wait + frames x per-frame time; unmeasured models/durations default to fast so an
unknown build wait is never imposed on the user.
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "preflight", Path(__file__).resolve().parents[1] / "src/pytorch/preflight.py")
_preflight = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _preflight
_spec.loader.exec_module(_preflight)
normalize_mode = _preflight.normalize_mode
resolve_preflight = _preflight.resolve_preflight
format_decision = _preflight.format_decision

W, H = 854, 480
COMPACT_PARAMS = 603532
OMNISR_PARAMS = 805376
ESRGAN_PARAMS = 16700867


def test_explicit_modes_are_honoured():
    assert resolve_preflight("fast", "OmniSR", OMNISR_PARAMS, W, H, 240).resolved == "fast"
    assert resolve_preflight("best", "OmniSR", OMNISR_PARAMS, W, H, 240).resolved == "best"


def test_unknown_mode_normalizes_to_auto():
    assert normalize_mode("turbo") == "auto"
    assert normalize_mode(None) == "auto"
    assert normalize_mode("FAST") == "fast"


def test_auto_takes_fast_for_a_short_clip_when_best_build_does_not_pay_back():
    decision = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    assert decision.resolved == "fast"
    assert decision.fast_total_s is not None and decision.best_total_s is not None
    assert decision.best_total_s > decision.fast_total_s


def test_auto_takes_best_for_a_long_clip_when_the_build_pays_back():
    decision = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 864_000)
    assert decision.resolved == "best"
    assert decision.best_total_s < decision.fast_total_s


def test_auto_uses_the_measured_omnisr_break_even():
    short = resolve_preflight("auto", "OmniSR", OMNISR_PARAMS, W, H, 240)
    long = resolve_preflight("auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000)
    assert short.resolved == "fast"
    assert long.resolved == "best"


def test_auto_keeps_scunet_fast_because_rtx_is_faster_to_build_and_run():
    decision = resolve_preflight("auto", "SCUNet", 17946072, W, H, 500_000)
    assert decision.resolved == "fast"


def test_auto_avoids_unknown_build_wait():
    assert resolve_preflight("auto", "MysteryArch", 1234, W, H, 1000).resolved == "fast"
    assert resolve_preflight("auto", "OmniSR", OMNISR_PARAMS, W, H, 0).resolved == "fast"
    assert resolve_preflight("auto", "SwinIR", 11723659, W, H, 10_000).resolved == "fast"
    assert resolve_preflight("auto", "DAT", 11220231, W, H, 10_000).resolved == "fast"


def test_format_names_the_decision_and_estimates():
    text = format_decision(resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240))
    assert "auto -> fast" in text and "240 frames" in text and "fast~" in text and "best~" in text
