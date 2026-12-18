"""Preflight mode policy: explicit fast/best and the rough auto total-time estimate.

The anchors are the measured values in harness trt-opt-levels plus the 2026-12-17/18 TensorRT-RTX runs.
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


# --- cache-aware and flavor-aware policy ---------------------------------------------------------

from pytest import approx  # noqa: E402

candidate_flavors = _preflight.candidate_flavors


def test_cache_hit_bypasses_the_build_estimate(monkeypatch):
    """A compatible cached engine means build wait 0; the anchor estimate must not even run."""
    def explode(*_args, **_kwargs):
        raise AssertionError("cache hit must skip the build estimate")

    monkeypatch.setattr(_preflight, "estimate", explode)
    decision = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("rtx",),
    )
    assert decision.resolved == "fast"
    assert decision.flavor == "rtx"
    assert decision.cache_hit is True
    assert decision.build_wait_s == 0.0
    assert decision.fast_total_s is None and decision.best_total_s is None
    text = format_decision(decision)
    assert "cache hit" in text and "build wait 0.0s" in text


def test_explicit_mode_uses_its_cached_flavor_or_prefers_the_other_cached_stack():
    fast_cached = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("rtx",),
    )
    assert (fast_cached.resolved, fast_cached.flavor, fast_cached.cache_hit) == ("fast", "rtx", True)

    other_cached = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("standard",),
    )
    assert (other_cached.resolved, other_cached.flavor, other_cached.cache_hit) == ("best", "standard", True)
    assert other_cached.build_wait_s == 0.0
    assert "standard" in other_cached.reason and "rtx" in other_cached.reason


def test_cached_flavor_outside_available_stacks_is_not_used():
    decision = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard",), cached_flavors=("rtx",),
    )
    assert decision.cache_hit is False
    assert decision.flavor == "standard"
    assert decision.resolved == "best"


def test_pinned_flavor_is_never_switched_even_with_another_cached_stack(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("pinned cached flavor must skip the estimate")

    decision = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("standard",),
        pinned_flavor="standard",
    )
    assert (decision.resolved, decision.flavor, decision.cache_hit) == ("best", "standard", True)
    assert "pinned" in decision.reason

    monkeypatch.setattr(_preflight, "estimate", lambda *a, **k: (10.0, 20.0))
    uncached_pin = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("rtx",),
        pinned_flavor="standard",
    )
    assert (uncached_pin.resolved, uncached_pin.flavor) == ("best", "standard")
    assert "pinned" in uncached_pin.reason and "never switched" in uncached_pin.reason
    assert uncached_pin.cache_hit is False


def test_missing_flavor_falls_back_with_both_flavors_named():
    fast_missing = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard",), cached_flavors=(),
    )
    assert fast_missing.resolved == "best" and fast_missing.flavor == "standard"
    assert "rtx" in fast_missing.reason and "standard" in fast_missing.reason
    assert "not available" in fast_missing.reason

    best_missing = resolve_preflight(
        "best", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("rtx",), cached_flavors=(),
    )
    assert best_missing.resolved == "fast" and best_missing.flavor == "rtx"
    assert "standard" in best_missing.reason and "rtx" in best_missing.reason

    auto_short = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        available_flavors=("standard",), cached_flavors=(),
    )
    assert auto_short.resolved == "best" and auto_short.flavor == "standard"
    assert "rtx" in auto_short.reason and "falling back to standard" in auto_short.reason


def test_unknown_anchors_and_duration_keep_the_conservative_fallback_with_available_stacks():
    unknown = resolve_preflight(
        "auto", "Rife46", None, W, H, 10_000,
        available_flavors=("rtx",), cached_flavors=(),
    )
    assert unknown.resolved == "fast" and unknown.flavor == "rtx"
    assert "no measured build anchors" in unknown.reason and "conservative fallback" in unknown.reason

    no_frames = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 0,
        available_flavors=("rtx",), cached_flavors=(),
    )
    assert no_frames.resolved == "fast"
    assert "no frame count" in no_frames.reason and "conservative fallback" in no_frames.reason

    standard_only = resolve_preflight(
        "auto", "MysteryArch", 1234, W, H, 1000,
        available_flavors=("standard",), cached_flavors=(),
    )
    assert standard_only.resolved == "best" and standard_only.flavor == "standard"
    assert "conservative fallback" in standard_only.reason
    assert "rtx" in standard_only.reason and "standard" in standard_only.reason


def test_pad_dimensions_scale_the_build_and_frame_estimate():
    anchor = resolve_preflight("fast", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    padded = resolve_preflight("fast", "RealESRGAN Compact", COMPACT_PARAMS, W * 2, H * 2, 240)
    # 4x pixel count scales the 1.43 s build wait by 4; frame time stays 240 * ms.
    assert anchor.fast_total_s is not None and padded.fast_total_s is not None
    expected_delta = 1.43 * 3.0
    assert padded.fast_total_s - anchor.fast_total_s == approx(expected_delta, rel=1e-6)


def test_candidate_flavors_honours_pin_runtime_installed_and_default():
    assert candidate_flavors(runtime_flavor="standard", installed_flavors=("standard", "rtx"),
                             pinned_flavor="rtx") == ("rtx",)
    assert candidate_flavors(runtime_flavor="rtx", installed_flavors=("standard", "rtx")) == ("rtx",)
    assert candidate_flavors(installed_flavors=("standard", "rtx")) == ("standard", "rtx")
    assert candidate_flavors(installed_flavors=()) == ("standard",)
    assert candidate_flavors(runtime_flavor="nope", installed_flavors=("rtx",)) == ("rtx",)


def test_auto_cache_hit_prefers_standard_and_skips_the_estimate(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("cache hit must skip the build estimate")

    monkeypatch.setattr(_preflight, "estimate", explode)
    decision = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("rtx", "standard"),
    )
    assert (decision.resolved, decision.flavor, decision.cache_hit) == ("best", "standard", True)
    assert decision.build_wait_s == 0.0
    assert decision.fast_total_s is None and decision.best_total_s is None


def test_pinned_flavor_that_is_not_installed_is_not_a_cache_hit_and_never_switched():
    decision = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard",), cached_flavors=("rtx",),
        pinned_flavor="rtx",
    )
    assert decision.flavor == "rtx" and decision.resolved == "fast"
    assert decision.cache_hit is False
    assert "pinned" in decision.reason and "never switched" in decision.reason
    assert "rtx" in decision.reason and "not available" in decision.reason


def test_forced_mode_without_cache_or_fallback_keeps_the_requested_mode():
    fast = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (fast.resolved, fast.flavor, fast.reason, fast.cache_hit) == ("fast", "rtx", "forced", False)
    assert fast.build_wait_s is None
    assert fast.fast_total_s is not None and fast.best_total_s is not None

    best = resolve_preflight(
        "best", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (best.resolved, best.flavor, best.reason) == ("best", "standard", "forced")

    auto = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (auto.resolved, auto.flavor) == ("fast", "rtx")
    assert "standard build wait is not paid back" in auto.reason


def test_no_installed_stack_keeps_the_policy_answer_and_says_none_installed():
    auto = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=(), cached_flavors=(),
    )
    assert "no TensorRT stack is installed" in auto.reason and auto.cache_hit is False

    forced = resolve_preflight(
        "fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=(), cached_flavors=(),
    )
    assert forced.resolved == "fast" and "no TensorRT stack is installed" in forced.reason
