"""The auto level adapter's table, pinned against the measured map.

Measured on RTX 4060 Ti (harness/docs/wsp/verified/trt-opt-levels.txt): ESRGAN and
RealESRGAN Compact gain >=12% median runtime at level 5; SPAN/DRUNet/DnCNN/PLKSR/OmniSR/
RIFE 4.6 sit at ~0%; SCUNet's level-5 engine measured slower. These tests pin the adapter's
side of that bargain so a table edit cannot drift from the measurements silently.
"""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "trt_level_adapter", Path(__file__).resolve().parents[1] / "src/pytorch/trt_level_adapter.py")
_adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_adapter)
FALLBACK_LEVEL = _adapter.FALLBACK_LEVEL
resolve_level = _adapter.resolve_level


def test_the_measured_winner_families_get_level_5_under_auto():
    assert resolve_level("auto", "ESRGAN") == 5
    assert resolve_level("auto", "RealESRGAN Compact") == 5


def test_everything_measured_at_zero_delta_gets_the_cheap_build():
    for arch in ("SPAN", "DRUNet", "DnCNN", "SCUNet", "PLKSR", "OmniSR", "RIFE46"):
        assert resolve_level("auto", arch) == FALLBACK_LEVEL == 3, arch


def test_unmeasured_and_unknown_architectures_fall_back():
    for arch in ("NAFNet", "Real Time MoSR", "AnimeSR", "TemporalSPAN", "SomeFutureArch", None):
        assert resolve_level("auto", arch) == 3, arch


def test_an_explicit_level_passes_through_unchanged():
    assert resolve_level("5", "SPAN") == 5
    assert resolve_level("0", "ESRGAN") == 0
    assert resolve_level(4, "ESRGAN") == 4
    assert resolve_level("3", None) == 3
