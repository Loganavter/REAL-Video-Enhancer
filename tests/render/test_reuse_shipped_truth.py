"""What the reuse feature actually ships: its defaults, its CLI levers, and the counters it publishes.

The audit behind this file found three places where the code told a story the runtime did not:

* **the constructor said OFF.** ``Render.__init__(temporal_reuse=False)`` carried "OFF since 2026-11-18", while the
  shipped runtime is ON - ``backend/rve-backend.py`` defaults ``--temporal_reuse`` to True and the app passes
  ``--no_temporal_reuse`` when its box is unchecked. The default and the comment now say what runs.
* **the tile-reuse help said "default is auto".** The mode's own default is ``off``, and the app exposes no tile-reuse
  control at all (no settings key, no widget, no flag in ``build_command``): tile reuse is a command-line
  measurement lever. The help now says so.
* **the pixel veto was dead whenever auto tuning ran.** ``_calibrate_gate`` assigned ``autoTuner.veto`` to the gate
  unconditionally, and the tuner's veto is ``None`` by design - so an explicit ``--temporal_reuse_pixel_veto N`` was
  erased on the very run that was asked to honor it. An explicit veto now survives.

It also pins the publication path of the reuse counters (item 13): ``Render._write_status`` is the once-per-frame
write the pane already reads, so the gate's ``reused``/``processed`` ride on it instead of a second timer.

Offscreen, no GPU, no render: the Render methods are driven on ``object.__new__`` with recording doubles.
"""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]

# `src.render_video` imports torch at module scope and `utils.VideoInfo` imports cv2; this interpreter carries
# neither, and the code under test never touches them. Stub only when absent, and remove the stubs afterwards so a
# later test that genuinely needs the real libraries skips instead of inheriting a fake.
_stubbed = []
for _name in ("torch", "cv2"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
        _stubbed.append(_name)

RV = pytest.importorskip("src.render_video")

for _name in _stubbed:
    sys.modules.pop(_name, None)
sys.modules.pop("src.render_video", None)


class _Recorder:
    """The status channel's write side: one dict per `set`, like `StatusChannel.set`."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def set(self, **changes) -> int:
        self.calls.append(dict(changes))
        return len(self.calls)


# --- the constructor default says what ships ----------------------------------------------------------------------

def test_the_constructor_default_is_the_shipped_one():
    """Reuse ships ON, and the CLI is what turns it off (`--no_temporal_reuse`).

    Red on the base tree: the default was False beside a comment claiming an OFF decision the CLI had reversed.
    """
    default = inspect.signature(RV.Render.__init__).parameters["temporal_reuse"].default
    assert default is True


# --- the CLI help names the real default --------------------------------------------------------------------------

def _backend_help() -> str:
    """`rve-backend.py --help`, run from `backend/` so `src` is the BACKEND's package (the app has one too).

    Importing the script in this process would resolve `src.version` to the app's module, so the CLI is read the
    way a person reads it: one subprocess, help only, no render.
    """
    import subprocess

    result = subprocess.run(
        [sys.executable, "rve-backend.py", "--help"],
        cwd=_ROOT / "backend", capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_tile_reuse_help_does_not_promise_an_auto_default():
    """`--tile_reuse_mode` defaults to off, and the app never passes either flag (measured: grep in `src/` = 0).

    Red on the base tree: the `--tile_reuse` help said "the default is auto", which is the mode's opposite.
    """
    help_text = _backend_help()

    assert "default is auto" not in help_text, help_text
    assert "defaults to OFF" in help_text, "the help must name the mode's real default"
    assert "does NOT expose" in help_text, "the help must state that the app has no tile-reuse control"
    assert "off (default)" in help_text, "the mode's own help states the shipped default"


def test_the_app_builds_no_tile_reuse_flag():
    """The second half of the same fact: the app's command builder has no tile-reuse argument to send."""
    source = (_ROOT / "src" / "ui" / "render" / "render_command.py").read_text(encoding="utf-8")
    assert "tile_reuse" not in source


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


# --- the counters reach the pane through the once-per-frame status write ------------------------------------------

def test_the_status_write_publishes_the_gates_reuse_counters():
    """Item 13's publication point: the write that already runs once per frame carries the gate's counters.

    Red on the base tree: `_write_status` published frames/ETA/FPS/phase only, so the counters never left the
    backend and the running log line could not state them.
    """
    recorder = _Recorder()
    video = object.__new__(RV.Render)
    video.statusChannel = recorder
    video.temporalReuse = SimpleNamespace(reused=137, processed=493)

    video._write_status(120)

    published = recorder.calls[-1]
    assert published["frames_rendered"] == 120
    assert (published["reused"], published["processed"]) == (137, 493)


def test_a_run_with_no_gate_publishes_zeroes_rather_than_stale_counters():
    recorder = _Recorder()
    video = object.__new__(RV.Render)
    video.statusChannel = recorder
    video.temporalReuse = None

    video._write_status(5)

    published = recorder.calls[-1]
    assert (published["reused"], published["processed"]) == (0, 0)
