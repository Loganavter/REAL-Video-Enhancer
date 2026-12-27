"""The auto level adapter's table, pinned against the measured map.

Measured on RTX 4060 Ti (harness/docs/wsp/verified/trt-opt-levels.txt): ESRGAN and
RealESRGAN Compact gain >=12% median runtime at level 5; SPAN/DRUNet/DnCNN/PLKSR/OmniSR/
RIFE 4.6 sit at ~0%; SCUNet's level-5 engine measured slower. But ESRGAN level-5 builds cost
1693 s @480p and 3778 s @720p (64nf23nb) - so the adapter is a budget decision: level 5 only
when the predicted build fits MAX_BUILD5_S at this engine's shape. These tests pin both halves.
"""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "trt_level_adapter", Path(__file__).resolve().parents[1] / "rve_backend/pytorch/trt_level_adapter.py")
_adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_adapter)
FALLBACK_LEVEL = _adapter.FALLBACK_LEVEL
MAX_BUILD5_S = _adapter.MAX_BUILD5_S
predict_build5_s = _adapter.predict_build5_s
resolve_level = _adapter.resolve_level

ESRGAN64 = 16700867
ESRGAN32 = 5022595
COMPACT_STD = 603532
COMPACT_SUC = 46236


def test_compact_builds_are_seconds_so_auto_takes_level_5_everywhere_measured():
    for params, w, h in ((COMPACT_STD, 1920, 1080), (COMPACT_STD, 1280, 720),
                         (COMPACT_SUC, 1280, 720), (COMPACT_SUC, 160, 120)):
        assert resolve_level("auto", "RealESRGAN Compact", params, w, h) == 5, (params, w, h)


def test_esrgan_gets_level_5_only_where_the_build_fits_the_budget():
    # Measured level-5 builds: 64nf23nb 1693 s @480p / 3778 s @720p / 217 s @tile;
    # 32nf12nb 904 s / 1549 s / 122 s. The budget is 300 s.
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120) == 5
    assert resolve_level("auto", "ESRGAN", ESRGAN32, 160, 120) == 5
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 1280, 720) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN32, 1280, 720) == 3


def test_prediction_scales_the_nearest_anchor_by_pixels():
    assert predict_build5_s("ESRGAN", ESRGAN64, 1280, 720) == 3777.941
    doubled = predict_build5_s("ESRGAN", ESRGAN64, 2560, 1440)
    assert doubled is not None and doubled > 3 * 3777.941
    assert predict_build5_s("SPAN", 2221140, 1280, 720) is None


def test_everything_measured_at_zero_delta_gets_the_cheap_build():
    for arch in ("SPAN", "DRUNet", "DnCNN", "SCUNet", "PLKSR", "OmniSR", "RIFE46"):
        assert resolve_level("auto", arch, 10**7, 1280, 720) == FALLBACK_LEVEL == 3, arch


def test_unmeasured_and_unknown_architectures_fall_back():
    for arch in ("NAFNet", "Real Time MoSR", "AnimeSR", "TemporalSPAN", "SomeFutureArch", None):
        assert resolve_level("auto", arch, 10**7, 1280, 720) == 3, arch


def test_an_explicit_level_passes_through_unchanged():
    assert resolve_level("5", "SPAN", COMPACT_STD, 1280, 720) == 5
    assert resolve_level("0", "ESRGAN", ESRGAN64, 160, 120) == 0
    assert resolve_level(4, "ESRGAN", ESRGAN64, 1280, 720) == 4
    assert resolve_level("3", None, None, 0, 0) == 3


def test_default_calibration_arguments_reproduce_the_measured_outputs():
    cases = (
        ("ESRGAN", ESRGAN64, 160, 120, 5),
        ("ESRGAN", ESRGAN64, 854, 480, 3),
        ("ESRGAN", ESRGAN64, 1280, 720, 3),
        ("ESRGAN", ESRGAN32, 2560, 1440, 3),
        ("RealESRGAN Compact", COMPACT_STD, 1920, 1080, 5),
        ("RealESRGAN Compact", COMPACT_SUC, 1280, 720, 5),
        ("RealESRGAN Compact", COMPACT_STD, 3840, 2160, 3),
        ("SCUNet", 10**7, 1280, 720, 3),
        ("SomeFutureArch", 10**7, 1280, 720, 3),
        (None, None, 1280, 720, 3),
    )
    for arch, params, w, h, expected in cases:
        assert resolve_level("auto", arch, params, w, h) == expected, (arch, w, h)
        assert resolve_level("auto", arch, params, w, h, build_scale=1.0,
                             build_budget_s=None, measured_build_s=None,
                             rebuilds=1) == expected, (arch, w, h)
    assert predict_build5_s("ESRGAN", ESRGAN64, 1280, 720) == 3777.941
    assert predict_build5_s("ESRGAN", ESRGAN64, 1280, 720, build_scale=1.0,
                            rebuilds=1) == 3777.941
    assert predict_build5_s("RealESRGAN Compact", COMPACT_STD, 1280, 720) == 44.422
    assert predict_build5_s("SCUNet", 10**7, 1280, 720) is None
    assert predict_build5_s("SomeFutureArch", 10**7, 1280, 720) is None


def test_scaling_multiplies_the_predicted_build():
    base = predict_build5_s("ESRGAN", ESRGAN64, 160, 120)
    assert base == 216.867
    assert predict_build5_s("ESRGAN", ESRGAN64, 160, 120, build_scale=2.5) == base * 2.5
    assert predict_build5_s("ESRGAN", ESRGAN64, 160, 120, rebuilds=3) == base * 3
    assert predict_build5_s("ESRGAN", ESRGAN64, 160, 120, build_scale=0.5,
                            rebuilds=2) == base * 0.5 * 2
    assert predict_build5_s("SPAN", 2221140, 1280, 720, build_scale=2.0,
                            rebuilds=3) is None


def test_a_slower_gpu_scale_can_push_level_5_over_budget():
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120) == 5
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120, build_scale=1.3) == 5
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120, build_scale=1.5) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480, build_scale=0.1) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_scale=5) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_scale=7) == 3


def test_a_lower_gpu_budget_can_push_level_5_to_the_fallback():
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480,
                         build_budget_s=2000) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_budget_s=44) == 3
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_budget_s=44.422) == 5


def test_measured_build_seconds_override_the_prediction_both_ways():
    # ESRGAN @854x480 is predicted over budget but an actual measured build fits.
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480,
                         measured_build_s=200) == 5
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480,
                         measured_build_s=0) == 5
    # Compact @720p is predicted within budget but an actual measured build does not fit.
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         measured_build_s=500) == 3
    # The measured value is the whole build; calibration multipliers do not re-scale it.
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480, measured_build_s=200,
                         build_scale=1e6, rebuilds=100) == 5


def test_rebuilds_multiplies_the_effective_build_cost():
    assert predict_build5_s("RealESRGAN Compact", COMPACT_STD, 1280, 720,
                            rebuilds=3) == 44.422 * 3
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         rebuilds=6) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         rebuilds=7) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120) == 5
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120, rebuilds=2) == 3
    # build_scale and rebuilds compound.
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_scale=2.0, rebuilds=3) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_scale=2.0, rebuilds=4) == 3


def test_invalid_calibration_inputs_are_ignored():
    positive_invalid = (0, -1, -0.5, float("nan"), float("inf"), float("-inf"),
                        "2", None, True)
    for bad in positive_invalid:
        assert predict_build5_s("ESRGAN", ESRGAN64, 1280, 720,
                                build_scale=bad) == 3777.941, bad
        assert predict_build5_s("ESRGAN", ESRGAN64, 1280, 720,
                                rebuilds=bad) == 3777.941, bad
        assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120,
                             build_scale=bad) == 5, bad
        assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120,
                             rebuilds=bad) == 5, bad
    non_negative_invalid = (-1, -0.5, float("nan"), float("inf"), float("-inf"),
                            "2", None, True)
    for bad in non_negative_invalid:
        assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                             build_budget_s=bad) == 5, bad
    # Invalid measured builds fall back to the anchor prediction (over budget at 854x480).
    for bad in non_negative_invalid:
        assert resolve_level("auto", "ESRGAN", ESRGAN64, 854, 480,
                             measured_build_s=bad) == 3, bad


def test_a_zero_budget_only_fits_a_zero_measured_build():
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120,
                         build_budget_s=0) == 3
    assert resolve_level("auto", "ESRGAN", ESRGAN64, 160, 120, build_budget_s=0,
                         measured_build_s=0) == 5
    assert resolve_level("auto", "RealESRGAN Compact", COMPACT_STD, 1280, 720,
                         build_budget_s=0) == 3


def test_non_allowlisted_architectures_stay_on_the_fallback_even_with_a_tiny_build():
    for arch in ("SCUNet", "SPAN", "DRUNet", "NAFNet", None, "SomeFutureArch"):
        assert resolve_level("auto", arch, 10**7, 1280, 720, measured_build_s=0.001,
                             build_budget_s=1e9) == 3, arch
    assert resolve_level("auto", "SCUNet", 10**7, 1280, 720,
                         measured_build_s=0) == 3


def test_explicit_levels_ignore_the_budget_and_calibration():
    for requested, expected in (("5", 5), (5, 5), ("4", 4), (4, 4),
                                ("0", 0), (0, 0), ("3", 3)):
        assert resolve_level(requested, "ESRGAN", ESRGAN64, 1280, 720,
                             build_scale=1e9, build_budget_s=0,
                             measured_build_s=1e9, rebuilds=1e9) == expected, requested
        assert resolve_level(requested, "SCUNet", None, 0, 0, build_budget_s=0,
                             measured_build_s=0) == expected, requested
