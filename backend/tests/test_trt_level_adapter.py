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
    "trt_level_adapter", Path(__file__).resolve().parents[1] / "src/pytorch/trt_level_adapter.py")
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
