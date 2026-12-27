"""Preflight mode policy: explicit fast/best and the rough auto total-time estimate.

The anchors are the same-session 2026-12-21 measured values (RTX 4060 Ti, 854x480):
"auto" compares build wait + frames x per-frame time; unmeasured models/durations
default to fast so an unknown build wait is never imposed on the user.
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "preflight", Path(__file__).resolve().parents[1] / "rve_backend/pytorch/preflight.py")
_preflight = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _preflight
_spec.loader.exec_module(_preflight)
normalize_mode = _preflight.normalize_mode
resolve_preflight = _preflight.resolve_preflight
format_decision = _preflight.format_decision
generation_for_capability = _preflight.generation_for_capability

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


def test_auto_takes_best_for_compact_long_clips_with_the_measured_standard_anchor():
    # Fresh anchors: standard 9.125 ms vs RTX 10.426 ms; break-even ~22.4k frames.
    short = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 10_000)
    assert short.resolved == "fast"
    decision = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 864_000)
    assert decision.resolved == "best"
    assert decision.best_total_s is not None and decision.fast_total_s is not None
    assert decision.best_total_s < decision.fast_total_s
    assert decision.best_total_s == approx(30.295 + 864_000 * 0.009125, rel=1e-6)
    assert decision.fast_total_s == approx(1.125 + 864_000 * 0.010426, rel=1e-6)
    assert "pays back" in decision.reason


def test_auto_falls_back_fast_for_omnisr_without_a_standard_anchor():
    short = resolve_preflight("auto", "OmniSR", OMNISR_PARAMS, W, H, 240)
    long = resolve_preflight("auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000)
    assert short.resolved == "fast"
    assert long.resolved == "fast"
    assert long.fast_total_s is not None and long.best_total_s is None
    assert "no standard-build anchor" in long.reason
    explicit = resolve_preflight("best", "OmniSR", OMNISR_PARAMS, W, H, 240)
    assert explicit.resolved == "best"


def test_auto_keeps_scunet_fast_because_standard_is_slower_to_build_and_run():
    decision = resolve_preflight("auto", "SCUNet", 17946072, W, H, 500_000)
    assert decision.resolved == "fast"
    assert decision.fast_total_s is not None and decision.best_total_s is not None
    assert decision.fast_total_s < decision.best_total_s


def test_span_and_plksr_anchors_are_baked_and_used_by_estimate():
    # Same-session 2026-12-21 trt-rtx-arch-ab.jsonl anchors (48nf AniSD SPAN,
    # 1xDeH264 real PLKSR). Both are paired standard/RTX rows.
    assert _preflight._PROFILES["SPAN"] == [(2221140, 40.859, 12.931, 1.216, 13.470)]
    assert _preflight._PROFILES["PLKSR"] == [(7366595, 38.585, 595.623, 3.907, 650.228)]
    fast, best = _preflight.estimate("SPAN", 2221140, W, H, 1000)
    assert fast == approx(1.216 + 1000 * 0.013470, rel=1e-6)
    assert best == approx(40.859 + 1000 * 0.012931, rel=1e-6)
    fast, best = _preflight.estimate("PLKSR", 7366595, W, H, 1000)
    assert fast == approx(3.907 + 1000 * 0.650228, rel=1e-6)
    assert best == approx(38.585 + 1000 * 0.595623, rel=1e-6)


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
    # 4x pixel count scales the 1.125 s build wait by 4; frame time stays 240 * ms.
    assert anchor.fast_total_s is not None and padded.fast_total_s is not None
    expected_delta = 1.125 * 3.0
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
        "fast", "ESRGAN", ESRGAN_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (fast.resolved, fast.flavor, fast.reason, fast.cache_hit) == ("fast", "rtx", "forced", False)
    assert fast.build_wait_s is None
    assert fast.fast_total_s is not None and fast.best_total_s is not None

    best = resolve_preflight(
        "best", "ESRGAN", ESRGAN_PARAMS, W, H, 240,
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


# --- GPU scale factors, measured-history overrides and build budget -----------------------------

estimate = _preflight.estimate


def test_build_and_runtime_scales_flip_short_and_long_auto_decisions():
    short_base = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    assert short_base.resolved == "fast"
    # A cheaper standard build (faster GPU) makes best win even for a short clip.
    short_cheap_build = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        build_scale={"standard": 0.01},
    )
    assert short_cheap_build.resolved == "best"
    assert short_cheap_build.best_total_s < short_cheap_build.fast_total_s

    long_base = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 864_000)
    assert long_base.resolved == "best"
    # A slower standard runtime flips the long clip back to fast.
    long_slow_runtime = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 864_000,
        runtime_scale={"standard": 2.0},
    )
    assert long_slow_runtime.resolved == "fast"
    assert long_slow_runtime.fast_total_s < long_slow_runtime.best_total_s


def test_flavor_mapping_scales_apply_per_flavor_and_missing_keys_default_to_one():
    base_fast, base_best = estimate("RealESRGAN Compact", COMPACT_PARAMS, W, H, 1000)
    assert base_fast == approx(1.125 + 1000 * 0.010426, rel=1e-6)
    assert base_best == approx(30.295 + 1000 * 0.009125, rel=1e-6)

    scaled_fast, scaled_best = estimate(
        "RealESRGAN Compact", COMPACT_PARAMS, W, H, 1000,
        build_scale={"rtx": 2.0, "standard": 0.5},
        runtime_scale={"rtx": 0.5, "standard": 2.0},
    )
    assert scaled_fast == approx(1.125 * 2.0 + 1000 * 0.010426 * 0.5, rel=1e-6)
    assert scaled_best == approx(30.295 * 0.5 + 1000 * 0.009125 * 2.0, rel=1e-6)

    # Missing flavor key stays at 1.0 and only the named side moves.
    rtx_only_fast, rtx_only_best = estimate(
        "RealESRGAN Compact", COMPACT_PARAMS, W, H, 1000,
        build_scale={"rtx": 3.0},
    )
    assert rtx_only_fast == approx(1.125 * 3.0 + 1000 * 0.010426, rel=1e-6)
    assert rtx_only_best == approx(base_best, rel=1e-6)


def test_invalid_or_non_positive_scales_are_ignored():
    base_est = estimate("RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    for kwargs in (
        {"build_scale": 0, "runtime_scale": -2},
        {"build_scale": float("nan"), "runtime_scale": float("inf")},
        {"build_scale": {"rtx": 0, "standard": -1},
         "runtime_scale": {"rtx": float("nan"), "standard": 0}},
        {"build_scale": "fast", "runtime_scale": None},
        {"build_scale": {"rtx": "2", "standard": None},
         "runtime_scale": {"rtx": object(), "standard": True}},
    ):
        assert estimate("RealESRGAN Compact", COMPACT_PARAMS, W, H, 240, **kwargs) == base_est

    base = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    same = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        build_scale=-1, runtime_scale=0,
    )
    assert same == base
    assert same.build_wait_s is None


def test_measured_history_overrides_scaled_anchor_components():
    measured_fast, measured_best = estimate(
        "RealESRGAN Compact", COMPACT_PARAMS, W, H, 1000,
        build_scale={"rtx": 9.0, "standard": 9.0},
        measured_build_s={"rtx": 5.0, "standard": 50.0},
        measured_ms_per_frame={"rtx": 10.0, "standard": 5.0},
    )
    assert measured_fast == approx(5.0 + 1000 * 0.010, rel=1e-6)
    assert measured_best == approx(50.0 + 1000 * 0.005, rel=1e-6)

    # A partial override keeps the scaled anchor for the component not measured.
    partial_fast, _partial_best = estimate(
        "RealESRGAN Compact", COMPACT_PARAMS, W, H, 1000,
        runtime_scale={"rtx": 2.0},
        measured_build_s={"rtx": 4.0},
    )
    assert partial_fast == approx(4.0 + 1000 * 0.010426 * 2.0, rel=1e-6)

    short_base = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    assert short_base.resolved == "fast"
    measured_short = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        measured_build_s={"standard": 1.0},
        measured_ms_per_frame={"standard": 1.0},
    )
    assert measured_short.resolved == "best"
    assert measured_short.build_wait_s == approx(1.0)


def test_measured_history_can_decide_an_unmeasured_arch():
    assert estimate("MysteryArch", 1234, W, H, 1000) is None
    measured = (
        {"rtx": 1.0, "standard": 2.0},
        {"rtx": 100.0, "standard": 1.0},
    )
    totals = estimate(
        "MysteryArch", 1234, W, H, 1000,
        measured_build_s=measured[0], measured_ms_per_frame=measured[1],
    )
    assert totals is not None
    assert totals[0] == approx(1.0 + 1000 * 0.100, rel=1e-6)
    assert totals[1] == approx(2.0 + 1000 * 0.001, rel=1e-6)

    decision = resolve_preflight(
        "auto", "MysteryArch", 1234, W, H, 1000,
        measured_build_s=measured[0], measured_ms_per_frame=measured[1],
    )
    assert decision.resolved == "best" and decision.flavor == "standard"
    assert decision.build_wait_s == approx(2.0)
    assert "no measured build anchors" not in decision.reason


def test_measured_history_fills_a_missing_flavor_anchor():
    base = resolve_preflight("auto", "SwinIR", 11723659, W, H, 10_000)
    assert base.resolved == "fast"
    assert base.fast_total_s is not None and base.best_total_s is None

    filled = resolve_preflight(
        "auto", "SwinIR", 11723659, W, H, 10_000,
        measured_build_s={"standard": 1.0},
        measured_ms_per_frame={"standard": 1.0},
    )
    assert filled.best_total_s == approx(1.0 + 10_000 * 0.001, rel=1e-6)
    assert filled.resolved == "best"
    assert filled.build_wait_s == approx(1.0)


def test_measured_overrides_and_budget_do_not_beat_cache_hit(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("cache hit must skip the build estimate")

    monkeypatch.setattr(_preflight, "estimate", explode)
    decision = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=("rtx",),
        build_scale=5.0, runtime_scale=5.0,
        measured_build_s={"standard": 0.0, "rtx": 0.0},
        measured_ms_per_frame={"standard": 0.1, "rtx": 0.1},
        max_build_s=0.001,
    )
    assert (decision.resolved, decision.flavor, decision.cache_hit) == ("fast", "rtx", True)
    assert decision.build_wait_s == 0.0
    assert decision.fast_total_s is None and decision.best_total_s is None


def test_pin_is_never_switched_by_measured_overrides_or_budget():
    decision = resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000,
        available_flavors=("standard", "rtx"), cached_flavors=(),
        pinned_flavor="standard",
        measured_build_s={"standard": 9999.0, "rtx": 0.1},
        measured_ms_per_frame={"standard": 50.0, "rtx": 0.1},
        max_build_s=0.001,
    )
    assert (decision.resolved, decision.flavor, decision.cache_hit) == ("best", "standard", False)
    assert "pinned" in decision.reason and "never switched" in decision.reason
    assert decision.best_total_s == approx(9999.0 + 100_000 * 0.05, rel=1e-6)
    assert decision.fast_total_s == approx(0.1 + 100_000 * 0.0001, rel=1e-6)
    assert decision.build_wait_s == approx(9999.0)


def test_max_build_s_falls_back_from_auto_standard_to_fast_and_names_budget():
    base = resolve_preflight("auto", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000)
    assert base.resolved == "best"
    capped = resolve_preflight(
        "auto", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000,
        max_build_s=50,
    )
    assert capped.resolved == "fast" and capped.flavor == "rtx"
    assert "budget" in capped.reason and "50" in capped.reason
    assert "standard build wait" in capped.reason
    assert capped.fast_total_s is not None and capped.best_total_s is not None
    assert capped.best_total_s < capped.fast_total_s
    assert capped.build_wait_s == approx(9.595)

    generous = resolve_preflight(
        "auto", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000,
        max_build_s=100_000,
    )
    assert generous.resolved == "best"
    assert "standard build pays back" in generous.reason
    assert generous.build_wait_s == approx(69.258)


def test_max_build_s_compares_the_scaled_or_measured_standard_build_wait():
    scaled = resolve_preflight(
        "auto", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000,
        build_scale={"standard": 0.001}, max_build_s=10.0,
    )
    assert scaled.resolved == "best"
    assert scaled.build_wait_s == approx(69.258 * 0.001)

    measured = resolve_preflight(
        "auto", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000,
        measured_build_s={"standard": 11.0}, max_build_s=10.0,
    )
    assert measured.resolved == "fast"
    assert "budget" in measured.reason


def test_forced_modes_and_pin_ignore_max_build_s():
    fast = resolve_preflight(
        "fast", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000, max_build_s=1.0,
    )
    assert (fast.resolved, fast.flavor, fast.reason) == ("fast", "rtx", "forced")
    best = resolve_preflight(
        "best", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000, max_build_s=1.0,
    )
    assert (best.resolved, best.flavor, best.reason) == ("best", "standard", "forced")
    assert best.build_wait_s == approx(69.258)

    pinned = resolve_preflight(
        "auto", "ESRGAN", ESRGAN_PARAMS, W, H, 100_000,
        pinned_flavor="standard", max_build_s=1.0,
    )
    assert (pinned.resolved, pinned.flavor) == ("best", "standard")
    assert "pinned" in pinned.reason and "budget" not in pinned.reason


def test_invalid_measured_values_and_max_build_s_fall_back_to_default_behavior():
    base_auto = resolve_preflight("auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000)
    base_short = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    assert resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000,
        measured_build_s={"standard": float("nan"), "rtx": -1.0},
        measured_ms_per_frame={"standard": float("inf"), "rtx": "fast"},
        max_build_s=float("nan"),
    ) == base_auto
    assert resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        measured_build_s="not-a-mapping",
        measured_ms_per_frame={"rtx": True},
        max_build_s=0,
    ) == base_short
    assert resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240,
        max_build_s="300",
    ) == base_short
    assert resolve_preflight(
        "auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000,
        max_build_s=float("inf"),
    ) == base_auto


def test_default_calibration_arguments_reproduce_base_decisions():
    cases = [
        ("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240, {}),
        ("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 864_000, {}),
        ("auto", "OmniSR", OMNISR_PARAMS, W, H, 100_000, {}),
        ("auto", "SwinIR", 11723659, W, H, 10_000, {}),
        ("auto", "MysteryArch", 1234, W, H, 1000, {}),
        ("fast", "OmniSR", OMNISR_PARAMS, W, H, 240,
         {"available_flavors": ("standard", "rtx"), "cached_flavors": ()}),
        ("best", "OmniSR", OMNISR_PARAMS, W, H, 240,
         {"available_flavors": ("standard", "rtx"), "cached_flavors": ()}),
        ("auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
         {"available_flavors": ("standard", "rtx"), "cached_flavors": ("standard",)}),
        ("auto", "OmniSR", OMNISR_PARAMS, W, H, 240,
         {"pinned_flavor": "rtx", "available_flavors": ("standard", "rtx"),
          "cached_flavors": ()}),
    ]
    for mode, arch, params, width, height, frames, kwargs in cases:
        base = resolve_preflight(mode, arch, params, width, height, frames, **kwargs)
        explicit = resolve_preflight(
            mode, arch, params, width, height, frames,
            build_scale=1.0, runtime_scale=1.0, max_build_s=None,
            measured_build_s=None, measured_ms_per_frame=None,
            **kwargs,
        )
        assert explicit == base


# --- generation-aware anchors with base fallback -----------------------------------------------


def test_generation_for_capability_maps_nvidia_families():
    assert generation_for_capability("7.5") == "turing"
    assert generation_for_capability("8.0") == "ampere"
    assert generation_for_capability("8.6") == "ampere"
    assert generation_for_capability("8.9") == "ada"
    assert generation_for_capability((12, 0)) == "blackwell"
    assert generation_for_capability("9.0") is None
    assert generation_for_capability(None) is None


def test_generation_anchor_wins_and_missing_generation_falls_back_to_base(monkeypatch):
    # Base Ada table: short Compact clip chooses RTX/fast.
    base_short = resolve_preflight("auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240)
    assert base_short.resolved == "fast"

    # A generation-specific row can flip the same decision; other generations keep base.
    monkeypatch.setitem(_preflight._GENERATION_PROFILES, "blackwell", {
        "RealESRGAN Compact": [(COMPACT_PARAMS, 0.1, 0.001, 10.0, 1.0)],
    })
    blackwell_short = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240, generation="blackwell",
    )
    assert blackwell_short.resolved == "best"
    assert blackwell_short.generation == "blackwell"
    assert blackwell_short.best_total_s == approx(0.1 + 240 * 0.000001, rel=1e-6)
    assert blackwell_short.fast_total_s == approx(10.0 + 240 * 0.001, rel=1e-6)
    assert "generation blackwell" in format_decision(blackwell_short)

    turing_short = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240, generation="turing",
    )
    assert turing_short.resolved == "fast"
    assert turing_short.generation == "turing"
    assert turing_short.fast_total_s == base_short.fast_total_s

    # An unknown capability normalizes to no generation and uses the base table.
    unknown = resolve_preflight(
        "auto", "RealESRGAN Compact", COMPACT_PARAMS, W, H, 240, generation="9.0",
    )
    assert unknown.generation is None or unknown.generation not in _preflight._GENERATION_PROFILES
    assert unknown.resolved == "fast"


def test_estimate_uses_generation_anchor_components(monkeypatch):
    monkeypatch.setitem(_preflight._GENERATION_PROFILES, "ampere", {
        "OmniSR": [(OMNISR_PARAMS, 1.0, 2.0, 3.0, 4.0)],
    })
    fast, best = _preflight.estimate(
        "OmniSR", OMNISR_PARAMS, W, H, 1000, generation="ampere",
    )
    assert fast == approx(3.0 + 1000 * 0.004, rel=1e-6)
    assert best == approx(1.0 + 1000 * 0.002, rel=1e-6)


# --- same-session 2026-12-21 table additions ----------------------------------------------------


def test_dncnn_rtmosr_spanplus_anchors_are_baked_and_used_by_estimate():
    # table-2026-12-21.jsonl paired standard/RTX rows (0.000% >8, peak 1, A/A identical).
    assert _preflight._PROFILES["DnCNN"] == [(671107, 5.585, 35.498, 0.789, 36.223)]
    assert _preflight._PROFILES["Real Time MoSR"] == [(2820738, 35.262, 17.300, 1.312, 6.957)]
    assert _preflight._PROFILES["SPANPlus"] == [(2219195, 8.873, 41.149, 1.618, 21.281)]
    fast, best = _preflight.estimate("DnCNN", 671107, W, H, 1000)
    assert fast == approx(0.789 + 1000 * 0.036223, rel=1e-6)
    assert best == approx(5.585 + 1000 * 0.035498, rel=1e-6)
    fast, best = _preflight.estimate("Real Time MoSR", 2820738, W, H, 1000)
    assert fast == approx(1.312 + 1000 * 0.006957, rel=1e-6)
    assert best == approx(35.262 + 1000 * 0.017300, rel=1e-6)
    fast, best = _preflight.estimate("SPANPlus", 2219195, W, H, 1000)
    assert fast == approx(1.618 + 1000 * 0.021281, rel=1e-6)
    assert best == approx(8.873 + 1000 * 0.041149, rel=1e-6)


def test_benchmarking_snapshot_matches_profiles_and_excludes_nafnet():
    # The BENCHMARKING.md baked-map table must stay mechanically equal to the
    # flattened _PROFILES rows (same order, params and all four timings).
    doc = (Path(__file__).resolve().parents[2] / "docs/BENCHMARKING.md").read_text(encoding="utf-8")
    table_rows = []
    in_table = False
    for raw in doc.splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            in_table = False
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == "Architecture":
            in_table = True
            continue
        if in_table and not set(cells[0]) <= {"-", ":"}:
            table_rows.append(cells)

    def cell_number(cell):
        return None if cell in {"—", "-", ""} else float(cell.replace(",", ""))

    flattened = [anchor for anchors in _preflight._PROFILES.values() for anchor in anchors]
    assert len(table_rows) == len(flattened) == 13
    for cells, (params, best_build, best_ms, fast_build, fast_ms) in zip(table_rows, flattened):
        assert int(cells[1].replace(",", "")) == params, cells[0]
        actual = tuple(cell_number(c) for c in cells[2:6])
        assert actual == (best_build, best_ms, fast_build, fast_ms), cells[0]
    assert all("nafnet" not in cells[0].lower() for cells in table_rows)
    assert "NAFNet" not in _preflight._PROFILES
