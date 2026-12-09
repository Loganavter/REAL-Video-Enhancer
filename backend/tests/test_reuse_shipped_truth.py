"""What the reuse feature actually ships: its constructor default and the pixel veto's ownership.

The audit behind this file found two places where the code told a story the runtime did not:

* **the constructor said OFF.** ``Render.__init__(temporal_reuse=False)`` carried "OFF since 2026-11-18", while the
  shipped runtime is ON - ``backend/rve-backend.py`` defaults ``--temporal_reuse`` to True and the explicit opt-out
  is ``--no_temporal_reuse``. The default and the comment now say what runs.
* **the pixel veto was dead whenever auto tuning ran.** ``_calibrate_gate`` assigned ``autoTuner.veto`` to the gate
  unconditionally, and the tuner's veto is ``None`` by design - so an explicit ``--temporal_reuse_pixel_veto N`` was
  erased on the very run that was asked to honor it. An explicit veto now survives.

The parts of the original file that covered the tile-reuse help and the status-channel counters are not here: both
features live in other slices, and neither is needed for the gate or the correction to work.

Offscreen, no GPU, no render: the Render methods are driven on ``object.__new__`` with recording doubles.
"""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = str(Path(__file__).resolve().parents[1])
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# `src.RenderVideo` imports cv2 at module scope; this interpreter carries no cv2, and the code under test never
# touches it. Stub only when absent, and remove the stubs afterwards so a later test that genuinely needs the real
# library skips instead of inheriting a fake.
_stubbed = []
for _name in ("torch", "cv2"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
        _stubbed.append(_name)

RV = pytest.importorskip("src.RenderVideo")

for _name in _stubbed:
    sys.modules.pop(_name, None)
sys.modules.pop("src.RenderVideo", None)


# --- the constructor default says what ships ----------------------------------------------------------------------

def test_the_constructor_default_is_the_shipped_one():
    """Reuse ships ON, and the CLI is what turns it off (`--no_temporal_reuse`).

    Red on the base tree: the default was False beside a comment claiming an OFF decision the CLI had reversed.
    """
    default = inspect.signature(RV.Render.__init__).parameters["temporal_reuse"].default
    assert default is True


# --- an explicit pixel veto survives the auto tuner ---------------------------------------------------------------

def _renderer_with_tuner(*, veto=None, chosen=3.0):
    video = object.__new__(RV.Render)
    gate = SimpleNamespace(threshold=5.0, pixel_veto=veto, max_chain=4)
    video.temporalReuse = gate
    video.temporalReuseStatistic = "mean_abs"
    video.temporalCorrection = object()
    video.autoTuner = SimpleNamespace(
        ready=True, chosen=chosen, chosen_chain=None, veto=None, stats=lambda: "chosen 3.0")
    video._accept_pixel = []
    return video, gate


def test_an_explicit_pixel_veto_is_not_wiped_by_the_auto_tuner():
    """Red on the base tree: `_calibrate_gate` wrote ``pixel_veto = autoTuner.veto`` (None) over the caller's 40.

    The tuner does not enable the veto by design, which is not the same as the user's explicit veto being refused.
    """
    video, gate = _renderer_with_tuner(veto=40.0)

    video._apply_auto_gate_choice()

    assert gate.threshold == 3.0, "the tuner's certified threshold still wins"
    assert gate.pixel_veto == 40.0, "the explicit --temporal_reuse_pixel_veto was erased"


def test_a_tuner_veto_that_was_actually_chosen_still_wins():
    """The other half: if the tuner ever certifies a veto of its own, that value is applied."""
    video, gate = _renderer_with_tuner(veto=40.0)
    video.autoTuner.veto = 20.0

    video._apply_auto_gate_choice()

    assert gate.pixel_veto == 20.0


def test_a_tuner_that_certs_nothing_turns_the_gate_off():
    """Quality preset "best": no reuse beats the least-bad reuse, so the gate and its helpers are dropped."""
    video, _gate = _renderer_with_tuner(chosen=None)
    video.autoTuner.ready = True

    video._apply_auto_gate_choice()

    assert video.temporalReuse is None
    assert video.autoTuner is None
    assert video.temporalCorrection is None
