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


# --- W1: dual-candidate "auto" statistic selection ---------------------------------------------------------------

from src.utils.TemporalReuse import AutoGateTuner  # noqa: E402


class _GateDouble:
    """A gate that records every is_duplicate call and exposes calibration statistics."""

    def __init__(self, statistic: str, threshold: float = 5.0):
        self.statistic = statistic
        self.threshold = threshold
        self.max_chain = 4
        self.pixel_veto = None
        self.coarse_sigma = 3.0
        self.last_delta = 0.0
        self.last_shift_step = (0.0, 0.0)
        self.last_guard_rejected = False
        self.last_scene_cut = False
        self.processed = 0
        self.reused = 0
        self.depth_counts: dict[int, int] = {}
        self.vetoes = 0
        self.scene_cuts = 0
        self.registration_refusals = 0
        self.calls: list[tuple[object, bool]] = []

    def is_duplicate(self, frame_tensor, *, force_miss: bool = False) -> bool:
        self.calls.append((frame_tensor, force_miss))
        return False


class _ModelDouble:
    def __init__(self):
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        return frame


def _dual_video(*, quality_preset: str = "best", settle_at: int = 4):
    """A Render object with real tuners and recording gates, no torch and no render."""
    from src.utils.TemporalReuse import AutoGateTuner as Tuner

    video = object.__new__(RV.Render)
    video.qualityPreset = quality_preset
    best = quality_preset == "best"
    video.temporalReuseStatistic = "auto"
    video._reuse_statistic_effective = "mean_abs"
    video._auto_statistic_dual = True
    video._auto_dual_settled = False
    video._auto_selected_statistic = None
    video._auto_candidates = {}
    video._calib_settle_at = settle_at
    video._calib_shared = []
    video.temporalReuseThreshold = 5.0
    video.temporalReuseCorrection = True
    video.temporalCorrection = object()
    video._lastRenderedFrame = object()
    video._hr_rgb8 = ["shared-rgb"]
    video._hr_history = ["shared-grid"]
    video._accept_pixel = [0.01]
    video._profile = {"frames": settle_at + 2}
    video.inputFile = "in.mkv"
    video.outputFile = "out.mkv"
    video.backend = "pytorch"
    video.upscaleModel = "model"
    video.precision = "fp16"
    video.preflight = "auto"
    video.int8FitPreset = "fp16"
    video.temporalReuseWarp = True
    video.temporalReuseMaxChain = 4
    mean_gate = _GateDouble("mean_abs")
    coarse_gate = _GateDouble("coarse")
    video._calib_gates = {"mean_abs": mean_gate, "coarse": coarse_gate}
    video.temporalReuse = mean_gate
    common = dict(
        seed=5.0, budget=2.0,
        fallback="off" if best else "strictest",
        chain_policy="certified" if best else "max",
        certify_on="acceptance", auto_settle=False,
    )
    video._calib_tuners = {
        "mean_abs": Tuner(noise_floor_refuse=1.5, min_informative=None, **common),
        "coarse": Tuner(noise_floor_refuse=None, min_informative=2.0, **common),
    }
    video.autoTuner = video._calib_tuners["mean_abs"]
    return video


def test_cli_offers_auto_statistic_and_keeps_mean_abs_as_default():
    help_text = _backend_help()
    assert "{mean_abs,channel_max_share,coarse,auto}" in help_text
    assert "mean_abs (default)" in help_text
    assert "no extra model calls" in help_text


@pytest.mark.parametrize("configured,auto,expected", [
    ("auto", True, (True, "mean_abs")),
    ("auto", False, (False, "mean_abs")),
    ("mean_abs", True, (False, "mean_abs")),
    ("coarse", True, (False, "coarse")),
    ("channel_max_share", True, (False, "channel_max_share")),
])
def test_statistic_policy_resolves_auto_and_its_fallbacks(configured, auto, expected):
    assert RV._reuse_statistic_policy(configured, auto) == expected


def test_dual_calibration_uses_one_frame_tensor_one_model_call_and_switches_once():
    """Both gates see the same tensor once with force_miss; one settle and one switch before reuse."""
    video = _dual_video(settle_at=4)
    model = _ModelDouble()
    video.upscaleOption = model
    last_frame = video._lastRenderedFrame
    corrector = video.temporalCorrection
    mean_gate = video._calib_gates["mean_abs"]
    coarse_gate = video._calib_gates["coarse"]
    mean_tuner = video._calib_tuners["mean_abs"]
    coarse_tuner = video._calib_tuners["coarse"]
    settles = []
    mean_orig, coarse_orig = mean_tuner.settle, coarse_tuner.settle

    def make_settle(tuner, orig):
        def wrapped():
            settles.append(tuner)
            orig()
        return wrapped

    mean_tuner.settle = make_settle(mean_tuner, mean_orig)
    coarse_tuner.settle = make_settle(coarse_tuner, coarse_orig)
    frame_tensor = object()

    for index in range(6):
        calibrating = video.autoTuner is not None and not video.autoTuner.ready
        if not calibrating:
            break
        assert video._auto_statistic_dual
        # mirrors the render loop's calibration branch: one tensor, one is_duplicate per candidate
        mean_gate.last_delta, coarse_gate.last_delta = 1.0, 3.0
        for gate in video._calib_gates.values():
            assert gate.is_duplicate(frame_tensor, force_miss=True) is False
        frame = model(None)                    # exactly one model call per calibration frame
        video._lastRenderedFrame = frame
        video._calibrate_dual((0.1, 0.2), (0.01, 0.01), (0.01, 0.01))

    assert model.calls == 4
    assert settles == [mean_tuner, coarse_tuner], "exactly one settle of both tuners"
    assert len(mean_gate.calls) == len(coarse_gate.calls) == 4
    assert all(t is frame_tensor and miss for t, miss in mean_gate.calls)
    assert all(t is frame_tensor and miss for t, miss in coarse_gate.calls)
    assert not video._auto_statistic_dual
    assert video._auto_dual_settled
    assert video._auto_selected_statistic == "mean_abs"     # equal shares tie-break
    assert video._effective_reuse_statistic() == "mean_abs"
    assert video.temporalReuse is mean_gate
    assert video.autoTuner is mean_tuner
    # mirrors _calibrate_gate's tail: apply the choice, then release calibration buffers
    video._apply_auto_gate_choice()
    video._release_auto_calibration()
    assert video._lastRenderedFrame is frame                # kept intact across the switch
    assert video.temporalCorrection is corrector            # corrector seed untouched

    # loser gate/tuner and all shared calibration buffers are released
    assert video._calib_gates == {} and video._calib_tuners == {} and video._calib_shared == []
    for attr in ("_hr_rgb8", "_hr_history", "_accept_pixel", "_accept_emitted", "_hr_shift_steps"):
        assert not hasattr(video, attr), attr

    # applying the choice reaches the winner gate once
    video._apply_auto_gate_choice()
    assert mean_gate.threshold == mean_tuner.chosen
    assert mean_gate.max_chain == mean_tuner.chosen_chain
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "auto"
    assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
    assert report["autotuner"]["selected_statistic"] == "mean_abs"
    assert set(report["autotuner"]["candidates"]) == {"mean_abs", "coarse"}
    assert report["autotuner"]["candidates"]["coarse"]["shared_reuse_share"] == pytest.approx(1.0)


@pytest.mark.parametrize("mean_chosen,coarse_chosen,extra_coarse_reuses,winner", [
    (None, None, 0, "mean_abs"),          # neither certified -> best behavior (reuse OFF)
    (None, 4.0, 0, "coarse"),             # only coarse certified
    (4.0, None, 0, "mean_abs"),           # only mean_abs certified
    (4.0, 4.0, 0, "mean_abs"),            # both certified, tie -> mean_abs
    (4.0, 4.0, 4, "mean_abs"),            # +4 points, under the 5-point margin
    (4.0, 4.0, 5, "coarse"),              # exactly +5 points -> coarse
])
def test_selection_rule_covers_both_one_neither_certified_and_the_five_point_margin(
        mean_chosen, coarse_chosen, extra_coarse_reuses, winner):
    """Owner D1: 5 percentage points of guard-aware reuse share needed to leave mean_abs."""
    video = _dual_video()
    video._calib_tuners["mean_abs"].chosen = mean_chosen
    video._calib_tuners["coarse"].chosen = coarse_chosen
    # 100 shared frames: the extra coarse reuses are frames mean_abs would not reuse at 4.0
    video._calib_shared = [
        {"mean_abs": (3.0, True), "coarse": (3.0, True)}
        for _ in range(100 - extra_coarse_reuses)
    ] + [
        {"mean_abs": (5.0, True), "coarse": (3.0, True)}
        for _ in range(extra_coarse_reuses)
    ]
    chosen, shares = video._select_auto_statistic()
    assert chosen == winner
    if mean_chosen is not None and coarse_chosen is not None:
        assert shares["coarse"] - shares["mean_abs"] == pytest.approx(extra_coarse_reuses / 100.0)
    assert video._auto_candidates[winner]["shared_reuse_share"] == pytest.approx(shares[winner])


def test_guard_aware_exclusion_keeps_certification_honest_and_prices_the_margin():
    """Guard-rejected frames neither veto certification nor inflate the simulated reuse share."""
    # (a) mean_abs's noise floor refuses, while coarse's guards refuse 3 of 8 frames whose
    # acceptance error is large: coarse still certifies on the 5 eligible frames.
    video = _dual_video(settle_at=8)
    mean_gate = video._calib_gates["mean_abs"]
    coarse_gate = video._calib_gates["coarse"]
    for index in range(8):
        guarded = index in (2, 5, 7)
        mean_gate.last_delta = 3.0
        coarse_gate.last_delta = 3.0
        coarse_gate.last_guard_rejected = guarded
        video._calibrate_dual((0.1,), (0.01,), (50.0,) if guarded else (0.01,))
    video._apply_auto_gate_choice()
    video._release_auto_calibration()
    assert not video._auto_statistic_dual
    assert video._auto_selected_statistic == "coarse"
    assert video._calib_tuners == {}        # released after the single switch
    assert video._auto_candidates["coarse"]["guard_excluded_frames"] == 3
    assert video._auto_candidates["coarse"]["chosen_threshold"] is not None
    assert video._auto_candidates["coarse"]["shared_reuse_share"] == pytest.approx(5 / 8)
    assert video._auto_candidates["mean_abs"]["chosen_threshold"] is None

    # (b) both certify, but mean_abs only at threshold 2.0 (15 of 20 shared frames) while
    # coarse certifies at 4.0 (20 of 20): coarse's +25-point guard-aware advantage wins.
    video = _dual_video(settle_at=20)
    mean_gate = video._calib_gates["mean_abs"]
    coarse_gate = video._calib_gates["coarse"]
    for index in range(20):
        wide = index in (2, 5, 7, 11, 17)
        mean_gate.last_delta = 3.0 if wide else 1.0
        coarse_gate.last_delta = 3.0
        coarse_gate.last_guard_rejected = False
        video._calibrate_dual((0.1,), (50.0,) if wide else (0.01,), (0.01,))
    assert video._auto_selected_statistic == "coarse"
    assert video._effective_reuse_statistic() == "coarse"
    assert video.temporalReuse is coarse_gate
    assert video.autoTuner is not None
    assert video.autoTuner.selected_statistic == "coarse"
    assert video._auto_candidates["coarse"]["chosen_threshold"] == 4.0
    assert video._auto_candidates["mean_abs"]["chosen_threshold"] == 2.0
    assert video._auto_candidates["coarse"]["shared_reuse_share"] == pytest.approx(1.0)
    assert video._auto_candidates["mean_abs"]["shared_reuse_share"] == pytest.approx(15 / 20)
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic_effective"] == "coarse"
    assert report["autotuner"]["selected_statistic"] == "coarse"


def test_neither_certified_turns_reuse_off_under_best_but_fast_keeps_strictest():
    """Existing quality-preset semantics survive dual selection."""
    for preset in ("best", "fast"):
        video = _dual_video(quality_preset=preset, settle_at=4)
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        for _ in range(4):
            video._calibrate_dual((0.1,), (50.0,), (50.0,))
        video._apply_auto_gate_choice()
        assert not video._auto_statistic_dual
        if preset == "best":
            assert video.temporalReuse is None
            assert video.autoTuner is None
            assert video.temporalCorrection is None
            assert video._auto_selected_statistic == "mean_abs"
            report = video._run_report()
            assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
            assert report["autotuner"]["selected_statistic"] == "mean_abs"
            assert report["autotuner"]["chosen_threshold"] is None
            assert report["autotuner"]["candidates"]["coarse"]["chosen_threshold"] is None
        else:
            assert video.temporalReuse is not None
            assert video.temporalReuse.threshold == 2.0
            assert video.temporalReuse.max_chain == 1
            assert video.temporalCorrection is not None
            assert video._auto_selected_statistic is not None


def test_rgb_acceptance_unavailable_disables_auto_selection_and_falls_back_to_mean_abs():
    """Packed int8 payload / no _tensor: never select coarse on proxy-only evidence."""
    video = _dual_video()
    mean_tuner = video._calib_tuners["mean_abs"]
    video._disable_auto_selection("RGB acceptance samples are unavailable")
    assert video._auto_statistic_dual is False
    assert video._effective_reuse_statistic() == "mean_abs"
    assert video.temporalReuse is video._calib_gates.get("mean_abs") or video.temporalReuse.statistic == "mean_abs"
    assert video.autoTuner is mean_tuner
    assert mean_tuner.auto_settle is True, "the surviving mean_abs tuner must still settle on its own"
    assert not hasattr(video, "_hr_rgb8")
    assert video._run_report()["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"


def test_calibrate_gate_shares_artefacts_between_both_candidates():
    """Real gates + real tuners on small tensors: one _calibrate_gate feeds both candidates."""
    torch = pytest.importorskip("torch")
    from src.utils.TemporalReuse import ReferenceFrameGate

    video = _dual_video(settle_at=4)
    # _dual_video prefills placeholder buffers for the offscreen gate doubles; real
    # _calibrate_gate needs to allocate torch tensors from empty lists instead.
    for _buf in ("_hr_rgb8", "_hr_history", "_accept_pixel"):
        delattr(video, _buf)
    # The HR frame below is base.repeat(1, 1, 2, 2): 2x the 32x32 LR frame, so the
    # stride-2 HR acceptance grid (32x32) matches the LR residual at modelScale=2.
    video.modelScale = 2
    video.upscaleOption = _ModelDouble()
    gates = {
        "mean_abs": ReferenceFrameGate(statistic="mean_abs", threshold=5.0, pixel_veto=None),
        "coarse": ReferenceFrameGate(statistic="coarse", threshold=5.0, pixel_veto=None),
    }
    video._calib_gates = gates
    video.temporalReuse = gates["mean_abs"]
    video._lastRenderedFrame = object()
    corrector = video.temporalCorrection
    gate_calls = {"mean_abs": 0, "coarse": 0}
    for stat, gate in gates.items():
        original = gate.is_duplicate

        def counted(frame_tensor, *, force_miss=False, _orig=original, _stat=stat):
            assert force_miss is True
            gate_calls[_stat] += 1
            return _orig(frame_tensor, force_miss=force_miss)
        gate.is_duplicate = counted
    dual_calls = []
    orig_dual = video._calibrate_dual

    def capture_dual(deltas, accept_mean, accept_coarse):
        dual_calls.append((list(deltas), list(accept_mean), list(accept_coarse)))
        return orig_dual(deltas, accept_mean, accept_coarse)
    video._calibrate_dual = capture_dual

    class _HrFrame:
        def __init__(self, tensor):
            self._tensor = tensor

        def _is_raw_payload(self):
            return False

    base = torch.full((1, 3, 32, 32), 0.5)
    for index in range(6):
        if video.autoTuner is None or video.autoTuner.ready:
            break
        lr = base + (index / 40.0)
        frame_tensor = lr
        for gate in video._calib_gates.values():
            gate.is_duplicate(frame_tensor, force_miss=True)
        hr = _HrFrame(base.repeat(1, 1, 2, 2) + (index / 40.0))
        video._lastRenderedFrame = hr
        video._calibrate_gate(hr, frame_tensor)

    assert len(dual_calls) == 4, "one shared calibration feed per frame, settled once"
    assert all(len(deltas) >= 1 and len(mean) == len(coarse)
               for deltas, mean, coarse in dual_calls)
    # Frame 1 has no _hr_history yet, so _calibrate_dual is skipped there; the 4 shared
    # samples arrive on frames 2-5, i.e. 5 forced-miss advances of each candidate gate.
    assert sum(gate_calls.values()) == 10
    assert gate_calls == {"mean_abs": 5, "coarse": 5}
    assert video.upscaleOption.calls == 0, "calibration never invokes extra model inference"
    assert not video._auto_statistic_dual
    assert video._auto_selected_statistic is not None
    assert video.temporalCorrection is corrector
    for _buf in ("_hr_rgb8", "_hr_history", "_accept_pixel", "_accept_emitted",
                 "_hr_shift_steps", "_lr_hist", "_accept_kernels"):
        assert not hasattr(video, _buf), _buf
    assert video._calib_gates == {} and video._calib_tuners == {} and video._calib_shared == []


def test_default_mean_abs_run_reports_no_selected_statistic_or_candidates():
    video, gate = _renderer_with_tuner()
    video.upscaleModel = "model"
    video.temporalReuseCorrection = True
    video._profile = {"frames": 10}
    gate.processed = 10
    gate.reused = 0
    gate.depth_counts = {}
    gate.vetoes = 0
    gate.scene_cuts = 0
    video._reuse_statistic_effective = "mean_abs"
    video._auto_selected_statistic = None
    video._auto_candidates = {}
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "mean_abs"
    assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
    assert report["autotuner"]["selected_statistic"] is None
    assert report["autotuner"]["candidates"] == {}
