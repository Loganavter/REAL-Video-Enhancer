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

RV = pytest.importorskip("backend.rve_backend.render_video")
_REAL_PERF_COUNTER = RV._perf_counter

for _name in _stubbed:
    sys.modules.pop(_name, None)
sys.modules.pop("backend.rve_backend.render_video", None)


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
    """`rve-backend.py --help`, run from `backend/` so the script resolves its `rve_backend` package.

    The CLI is read the way a person reads it: one subprocess, help only, no render.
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
    source = (_ROOT / "src" / "render" / "render_command.py").read_text(encoding="utf-8")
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

from backend.rve_backend.utils.TemporalReuse import AutoGateTuner  # noqa: E402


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
    from backend.rve_backend.utils.TemporalReuse import AutoGateTuner as Tuner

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
    """Packed int8 payload / no _tensor: non-destructive downgrade, filter intact until settle."""
    video = _dual_stream_video()
    video._hr_rgb8 = ["shared-rgb"]
    mean_tuner = video._calib_tuners["mean_abs"]
    coverage = video._calib_coverage
    config = video._calib_sampling_config
    video._disable_auto_selection("RGB acceptance samples are unavailable")
    assert video._auto_statistic_dual is False
    assert video._effective_reuse_statistic() == "mean_abs"
    assert video.temporalReuse is video._calib_gates.get("mean_abs") or video.temporalReuse.statistic == "mean_abs"
    assert video.autoTuner is mean_tuner
    assert mean_tuner.auto_settle is True, "the surviving mean_abs tuner must still settle on its own"
    assert video._calib_coverage is coverage and video._calib_sampling_config is config
    assert video._hr_rgb8 == ["shared-rgb"] and video._calib_gates and video._calib_tuners
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "auto"
    assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
    assert report["autotuner"]["auto_mode"] == "mean_abs_fallback"
    assert report["autotuner"]["auto_fallback_reason"] == "RGB acceptance samples are unavailable"


def test_calibrate_gate_shares_artefacts_between_both_candidates():
    """Real gates + real tuners on small tensors: one _calibrate_gate feeds both candidates."""
    torch = pytest.importorskip("torch")
    from backend.rve_backend.utils.TemporalReuse import ReferenceFrameGate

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


# --- W3: streaming eligibility filter, coverage and bounded dual patience ----------------------------------------

import math  # noqa: E402

np = pytest.importorskip("numpy")
from backend.rve_backend.utils import CalibrationSampling as CS  # noqa: E402


class _FTensor(np.ndarray):
    """A numpy array with the handful of torch methods `_calibrate_gate` uses offscreen."""

    device = "cpu"

    def __new__(cls, data, dtype=None):
        return np.asarray(data, dtype=dtype).view(cls)

    def detach(self):
        return self

    def float(self):
        return np.asarray(self).astype(np.float32).view(_FTensor)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def dim(self):
        return self.ndim

    def numel(self):
        return self.size

    def element_size(self):
        return self.dtype.itemsize

    def clone(self):
        return self.copy().view(_FTensor)

    def mean(self, dim=None, keepdim=False):
        out = np.mean(np.asarray(self), axis=dim, keepdims=keepdim)
        return float(out) if dim is None else _FTensor(out)

    def clamp(self, lo, hi):
        return _FTensor(np.clip(np.asarray(self), lo, hi))

    def clamp_(self, lo, hi):
        self[...] = np.clip(np.asarray(self), lo, hi)
        return self

    def round(self):
        return _FTensor(np.round(np.asarray(self)))

    def to(self, dtype):
        if isinstance(dtype, str):
            return self.copy()
        return np.asarray(self).astype(dtype).view(_FTensor)

    def view(self, *shape):
        return _FTensor(np.reshape(np.asarray(self), shape))

    def expand(self, *shape):
        target = tuple(self.shape[i] if dim == -1 else dim for i, dim in enumerate(shape))
        return _FTensor(np.broadcast_to(np.asarray(self), target))

    def unsqueeze(self, dim):
        return _FTensor(np.expand_dims(np.asarray(self), dim))

    def abs(self):
        return _FTensor(np.abs(np.asarray(self)))

    def max(self, dim=None):
        if dim is None:
            return SimpleNamespace(item=lambda: float(np.max(np.asarray(self))))
        return SimpleNamespace(values=_FTensor(np.max(np.asarray(self), axis=dim)))


class _FScalar:
    def __init__(self, value):
        self.value = float(value)

    def item(self):
        return self.value


class _FModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.uint8 = np.uint8
        self.uint16 = np.uint16
        self.int16 = np.int16
        self.float32 = np.float32

    def from_numpy(self, array):
        return _FTensor(array)

    def arange(self, start, end=None, step=1, *, dtype=None, device=None):
        return _FTensor(np.arange(start, end, step, dtype=dtype or np.float32))

    def exp(self, x):
        return _FTensor(np.exp(np.asarray(x)))


def _fake_pool(x, k, ceil_mode=False):
    a = np.asarray(x)
    h, w = a.shape[-2], a.shape[-1]
    oh = math.ceil(h / k) if ceil_mode else h // k
    ow = math.ceil(w / k) if ceil_mode else w // k
    out = np.zeros(a.shape[:-2] + (oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            out[..., i, j] = a[..., i * k:min((i + 1) * k, h),
                               j * k:min((j + 1) * k, w)].mean()
    return _FTensor(out)


def _fake_pad(x, pad, mode="replicate"):
    left, right, top, bottom = pad
    return _FTensor(np.pad(np.asarray(x),
                           ((0, 0), (0, 0), (top, bottom), (left, right)), mode="edge"))


def _fake_conv2d(x, weight, groups=1):
    a = np.asarray(x).astype(np.float32)
    w = np.asarray(weight).astype(np.float32)
    kernel = w[0, 0, 0, :] if w.shape[-1] > 1 else w[0, 0, :, 0]
    axis = -1 if w.shape[-1] > 1 else -2
    pads = [(0, 0)] * a.ndim
    pads[axis] = (len(kernel) // 2, len(kernel) // 2)
    padded = np.pad(a, pads, mode="edge")
    out = np.zeros_like(a)
    for idx, coeff in enumerate(kernel):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(idx, idx + a.shape[axis])
        out += coeff * padded[tuple(sl)]
    return _FTensor(out)


@pytest.fixture
def fake_torch(monkeypatch):
    """Just enough torch/nn.functional for `_calibrate_gate` on numpy arrays, no GPU."""
    torch = _FModule("torch")
    functional = types.ModuleType("torch.nn.functional")
    functional.avg_pool2d = _fake_pool
    functional.pad = _fake_pad
    functional.conv2d = _fake_conv2d
    nn = types.ModuleType("torch.nn")
    nn.functional = functional
    torch.nn = nn
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setattr(RV, "torch", torch, raising=False)
    return torch


def _noir_y(index, size=64):
    """Structured dim scene (passes the eligibility filter), varying phase frame to frame."""
    y, x = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(7 + index)
    highlights = np.sin((x + index) / 3.0) * np.cos(y / 4.0) > 0.55
    frame = np.where(highlights,
                     46.0 + 8.0 * np.sin((x + index) / 2.0),
                     6.0 + 0.15 * y)
    return np.clip(frame + rng.normal(0.0, 3.0, (size, size)), 0.0, 80.0)


def _titles_y(size=64):
    frame = np.zeros((size, size))
    frame[2:5, 4:19] = 210.0
    frame[7:10, 4:19] = 210.0
    return frame


def _hr_frame(y):
    """A 2x HR frame whose stride-2 luma equals `y` in 0..1."""
    rgb = np.repeat(np.repeat(y / 255.0, 2, axis=0), 2, axis=1)
    tensor = _FTensor(np.broadcast_to(rgb[None, None, :, :], (1, 3, *rgb.shape)).copy())

    class _Frame:
        _tensor = tensor

        def _is_raw_payload(self):
            return False

    return _Frame()


def _dual_stream_video(*, quality_preset="best", settle_at=4):
    """Dual auto Render double with W3 sampling state initialized as Render.__init__ does."""
    video = _dual_video(quality_preset=quality_preset, settle_at=settle_at)
    cfg = CS.CalibrationSamplingConfig()
    video._calib_sampling_config = cfg
    video._calib_coverage = CS.CalibrationCoverage(cfg)
    video._calib_prev_luma = None
    video._calib_sampling_summary = None
    video._calib_luma_fallbacks = 0
    video.modelScale = 1
    video.upscaleOption = _ModelDouble()
    for gate in video._calib_gates.values():
        gate.max_chain = 1
    # _dual_video's placeholder buffers are strings for the gate doubles; real
    # _calibrate_gate allocates torch-backed buffers from empty lists instead.
    for buf in ("_hr_rgb8", "_hr_history", "_accept_pixel"):
        delattr(video, buf)
    return video


def _seed_buffers(video):
    """Put identifiable cross-frame calibration buffers in place to prove a rejection clears them."""
    video._hr_history = ["shared-grid"]
    video._hr_rgb8 = ["shared-rgb"]
    video._lr_hist = ["shared-lr"]
    video._hr_shift_steps = [(0.0, 0.0)]
    video._accept_pixel = [0.01]
    video._accept_emitted = [0.01]


def _assert_buffers_cleared(video):
    for attr in ("_hr_history", "_hr_rgb8", "_lr_hist", "_hr_shift_steps",
                 "_accept_pixel", "_accept_emitted"):
        assert not hasattr(video, attr), attr


def test_w3_rejected_frames_never_reach_tuners_and_reset_calibration_histories(fake_torch, capsys):
    """Dark/flat/title/fade frames are excluded from both tuners, _calib_shared and histories."""
    video = _dual_stream_video(quality_preset="fast", settle_at=4)
    mean_tuner, coarse_tuner = video._calib_tuners["mean_abs"], video._calib_tuners["coarse"]
    corrector = video.temporalCorrection
    dual_calls = []
    orig_dual = video._calibrate_dual

    def capture(deltas, accept_mean, accept_coarse, **kwargs):
        dual_calls.append((list(deltas), kwargs))
        return orig_dual(deltas, accept_mean, accept_coarse, **kwargs)

    video._calibrate_dual = capture
    sequence = [
        ("dark", np.zeros((64, 64))),
        ("flat", np.full((64, 64), 128.0)),
        ("titles", _titles_y()),
        ("eligible", _noir_y(0)),
        ("fade", np.clip(_noir_y(0) * 1.5, 0.0, 255.0)),
        ("fade_back", _noir_y(1)),
    ] + [("eligible", _noir_y(i)) for i in range(2, 8)]
    last_hr = None
    for label, y in sequence:
        if not video._auto_statistic_dual:
            break
        # Mirror the render loop's gate observation (force_miss during calibration).
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        if label != "eligible":
            _seed_buffers(video)
        before = (len(dual_calls), len(mean_tuner._all), len(coarse_tuner._all),
                  len(video._calib_shared))
        hr = _hr_frame(y)
        # On a fresh model frame the render loop sets the cached output before calibration.
        video._lastRenderedFrame = hr
        video._calibrate_gate(hr)
        last_hr = hr
        if label != "eligible":
            assert (len(dual_calls), len(mean_tuner._all), len(coarse_tuner._all),
                    len(video._calib_shared)) == before, label
            _assert_buffers_cleared(video)
        elif before[0]:
            assert len(dual_calls) == before[0] + 1
    summary = video._calib_sampling_summary
    assert summary is not None
    assert video._auto_selected_statistic in ("mean_abs", "coarse")
    assert len(dual_calls) == 4, "one settle at the normal shared window"
    assert summary["accepted"] == 6 and summary["observed"] == 11
    assert set(summary["skipped_by_reason"]) == {"dark", "flat", "titles", "fade"}
    assert summary["distinct_shots"] >= 1
    assert not summary["ready"] and not summary["fallback_allowed"] and not summary["exhausted"]
    assert not summary["fallback"]
    assert "calibration sampling summary" in capsys.readouterr().err

    assert video._auto_dual_settled
    assert video._lastRenderedFrame is last_hr
    assert video.temporalCorrection is corrector
    assert video.upscaleOption.calls == 0, "no extra model calls"
    assert not hasattr(video, "_calib_coverage") and not hasattr(video, "_calib_prev_luma")
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "auto"
    assert report["settings"]["temporal_reuse_statistic_effective"] in ("mean_abs", "coarse")
    assert report["autotuner"]["selected_statistic"] == video._auto_selected_statistic
    assert report["autotuner"]["calibration_sampling"] == summary


def test_w3_clean_eligible_content_settles_at_the_normal_shared_window(fake_torch):
    """max_observed=64 is a patience cap, not a shorter window: clean content settles at 16."""
    video = _dual_stream_video(settle_at=16)
    dual_calls = []
    orig_dual = video._calibrate_dual

    def capture(deltas, accept_mean, accept_coarse, **kwargs):
        dual_calls.append(1)
        return orig_dual(deltas, accept_mean, accept_coarse, **kwargs)

    video._calibrate_dual = capture
    for index in range(20):
        if not video._auto_statistic_dual:
            break
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        video._calibrate_gate(_hr_frame(_noir_y(index)))
    assert len(dual_calls) == 16, "16 shared samples (the first eligible frame starts history)"
    summary = video._calib_sampling_summary
    assert (summary["accepted"], summary["observed"]) == (17, 17)
    assert summary["skipped_by_reason"] == {}
    assert summary["ready"] and not summary["exhausted"] and not summary["fallback"]
    assert video._auto_selected_statistic in ("mean_abs", "coarse")


@pytest.mark.parametrize("quality_preset", ["best", "fast"])
def test_w3_zero_eligible_samples_falls_back_explicitly_at_max_observed(fake_torch, capsys,
                                                                         quality_preset):
    """All-black calibration never hangs: 64 observed frames settle the existing mean_abs fallback."""
    video = _dual_stream_video(quality_preset=quality_preset, settle_at=16)
    tuners = list(video._calib_tuners.values())
    corrector = video.temporalCorrection
    for _ in range(CS.CalibrationSamplingConfig().max_observed):
        assert video._auto_statistic_dual
        video._calibrate_gate(_hr_frame(np.zeros((64, 64))))
    err = capsys.readouterr().err
    summary = video._calib_sampling_summary
    assert summary["observed"] == 64 and summary["accepted"] == 0
    assert summary["exhausted"] and summary["fallback_allowed"] and summary["fallback"]
    assert summary["skipped_by_reason"]["dark"] == 64
    assert summary["distinct_shots"] == 0
    assert "calibration sampling summary" in err
    assert "no eligible calibration samples within max_observed" in err
    assert tuners[0].ready, "the surviving mean_abs tuner must be settled"
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert video._auto_selected_statistic == "mean_abs"
    assert video._effective_reuse_statistic() == "mean_abs"
    assert video._calib_shared == []
    _assert_buffers_cleared(video)
    assert not hasattr(video, "_calib_coverage")
    # The render loop's `calibrating` flag is False: forced calibration stops.
    assert not (video.autoTuner is not None and not video.autoTuner.ready)
    if quality_preset == "best":
        assert video.temporalReuse is None and video.autoTuner is None
        assert video.temporalCorrection is None
    else:
        assert video.temporalReuse is not None
        assert video.temporalReuse.threshold == 2.0
        assert video.temporalReuse.max_chain == 1
        assert video.temporalCorrection is corrector
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "auto"
    assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
    assert report["autotuner"]["selected_statistic"] == "mean_abs"
    assert report["autotuner"]["calibration_sampling"] == summary


def test_w3_too_few_eligible_samples_settle_both_tuners_on_available(fake_torch, capsys):
    """64 observed with only a few eligible frames settles once via the existing selection path."""
    video = _dual_stream_video(quality_preset="fast", settle_at=16)
    mean_tuner, coarse_tuner = video._calib_tuners["mean_abs"], video._calib_tuners["coarse"]
    settles = []
    for tuner in (mean_tuner, coarse_tuner):
        orig = tuner.settle

        def wrapped(orig=orig, tuner=tuner):
            settles.append(tuner)
            orig()
        tuner.settle = wrapped
    corrector = video.temporalCorrection
    for _ in range(59):
        video._calibrate_gate(_hr_frame(np.zeros((64, 64))))
    assert video._auto_statistic_dual
    for index in range(4):
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        video._calibrate_gate(_hr_frame(_noir_y(index)))
    assert video._auto_statistic_dual and len(video._calib_shared) == 2
    # The 64th observed frame is rejected and trips the patience cap.
    video._calibrate_gate(_hr_frame(np.zeros((64, 64))))
    assert settles == [mean_tuner, coarse_tuner]
    summary = video._calib_sampling_summary
    assert (summary["accepted"], summary["observed"]) == (3, 64)
    assert summary["exhausted"] and summary["fallback"] and summary["fallback_allowed"]
    assert summary["distinct_shots"] >= 1
    assert "bounded patience reached with too few eligible samples" in capsys.readouterr().err
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert video._auto_selected_statistic in ("mean_abs", "coarse")
    assert video.temporalCorrection is corrector
    assert video._calib_gates == {} and video._calib_tuners == {} and video._calib_shared == []
    _assert_buffers_cleared(video)
    report = video._run_report()
    assert report["autotuner"]["calibration_sampling"] == summary
    assert report["autotuner"]["selected_statistic"] == video._auto_selected_statistic


def test_w3_unsupported_hr_tensor_fails_open_as_eligible(fake_torch, capsys):
    """A stub/unsupported tensor cannot crash the render or stall calibration."""
    video = _dual_stream_video(settle_at=4)
    dual_calls = []
    orig_dual = video._calibrate_dual

    def capture(deltas, accept_mean, accept_coarse, **kwargs):
        dual_calls.append(1)
        return orig_dual(deltas, accept_mean, accept_coarse, **kwargs)

    video._calibrate_dual = capture
    bad = SimpleNamespace(_tensor=["not", "a", "tensor"], _is_raw_payload=lambda: False)
    video._calibrate_gate(bad)
    err = capsys.readouterr().err
    assert video._calib_luma_fallbacks == 1
    assert len(dual_calls) == 1, "treated as eligible, not rejected"
    assert err.count("treating frames as eligible") == 1
    video._calibrate_gate(bad)
    assert video._calib_luma_fallbacks == 2
    assert capsys.readouterr().err.count("treating frames as eligible") == 0, "logged once"
    assert video._calib_coverage is not None


@pytest.mark.parametrize("stat", ["mean_abs", "coarse", "channel_max_share"])
def test_w3_explicit_statistics_are_unaffected_by_the_sampling_filter(fake_torch, stat):
    """Non-auto paths never touch coverage and keep every existing report field."""
    video = object.__new__(RV.Render)
    video.upscaleModel = "model"
    video.temporalReuseStatistic = stat
    video.temporalReuseCorrection = False
    video._reuse_statistic_effective = stat
    video._auto_statistic_dual = False
    video._auto_selected_statistic = None
    video._auto_candidates = {}
    video._calib_sampling_summary = None
    video._profile = {"frames": 10}
    gate = SimpleNamespace(threshold=5.0, max_chain=4, pixel_veto=None,
                           processed=10, reused=0, depth_counts={}, vetoes=0, scene_cuts=0,
                           registration_refusals=None)
    video.temporalReuse = gate
    video.autoTuner = None
    assert video._calib_sample_frame(np.zeros((64, 64))) is None
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == stat
    assert report["settings"]["temporal_reuse_statistic_effective"] == stat
    assert report["autotuner"] is None
    assert "calibration_sampling" not in report


def test_w3_render_init_creates_shared_sampling_state_for_dual_auto():
    """The constructor's dual auto branch owns the config/coverage/previous-luma state."""
    source = inspect.getsource(RV.Render.__init__)
    assert "CalibrationSamplingConfig()" in source
    assert "CalibrationCoverage(" in source
    assert "self._calib_prev_luma = None" in source


# --- W4: bounded LR-guided pre-scan, shared HR bursts, wide LR D1 share, streaming fallback ------------------------

def _prescan_video(*, quality_preset="fast", settle_at=16):
    """Dual auto Render double with W4 pre-scan state, source info and a controller."""
    video = _dual_stream_video(quality_preset=quality_preset, settle_at=settle_at)
    video.modelScale = 2                # HR probe frames are 2x the 64x64 LR frames
    for gate in video._calib_gates.values():
        gate.max_chain = 4
    video.inputFile = __file__
    video.fps = 24.0
    video.totalOutputFrames = 1440          # 60 s
    video.temporalReuseMaxChain = 4
    video._calib_pre_scan_enabled = True
    video._calib_pre_scan = None
    video._calib_pre_scan_plan = None
    video._calib_pre_scan_tried = False
    video._calib_probe_extractor = None
    video._calib_model_seconds_per_frame = 0.23
    video._calib_lr_share_rows = []
    video._calib_rgb_acceptance_available = False
    video._calib_tuner_common_kwargs = dict(
        seed=5.0, budget=2.0,
        fallback="off" if quality_preset == "best" else "strictest",
        chain_policy="certified" if quality_preset == "best" else "max",
        certify_on="acceptance", auto_settle=False,
    )
    video._auto_candidates = {}
    video._calib_sampling_summary = None
    video._reuseController = RV.FrameReuseController(
        video.temporalReuse, video.temporalCorrection, warp=True, render=video)
    return video


class _ProbeTensor(_FTensor):
    """The W3 fake tensor with a working ``clone()`` (np.reshape needs a shape, not a type)."""

    def clone(self):
        return self.copy()


def _probe_bursts(count=4, burst_len=5, *, dark=False):
    """Injectable extractor output: consecutive LR tensors and matching 2x HR frames."""
    bursts = []
    for b in range(count):
        start = 100 + b * 300
        lr, hr = [], []
        for j in range(burst_len):
            y = np.zeros((64, 64)) if dark else _noir_y(b * 10 + j)
            lr.append(_ProbeTensor(np.broadcast_to((y / 255.0)[None, None, :, :],
                                                   (1, 3, 64, 64)).copy()))
            hr.append(_hr_frame(y))
        bursts.append({"indices": tuple(range(start, start + burst_len)), "lr": lr, "hr": hr})
    return bursts


def test_w4_pre_scan_skips_cleanly_when_no_extractor_or_budget(fake_torch, capsys):
    """No extra model calls, no coverage consumed, explicit reason and streaming still active."""
    video = _prescan_video()
    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["attempted"] is True and info["enabled"] is False
    assert info["reason"] == "probe_extractor_unavailable"
    assert info["fallback_used"] is True and info["budget_s"] == pytest.approx(6.624, abs=1e-3)
    assert info["model_seconds_per_frame"] == 0.23
    assert video._calib_pre_scan_tried is True
    assert video._auto_statistic_dual is True
    assert video._calib_coverage.observed == 0
    assert video.upscaleOption.calls == 0
    err = capsys.readouterr().err
    assert "pre-scan summary" in err and "probe_extractor_unavailable" in err
    report = video._run_report()
    assert report["autotuner"]["pre_scan"] == info
    assert "calibration_sampling" not in report["autotuner"]

    # every disable reason leaves the W3 streaming path untouched and reports why
    for setup, reason in (
        (lambda v: setattr(v, "totalOutputFrames", 240), "short_clip"),
        (lambda v: setattr(v, "_calib_model_seconds_per_frame", 5.0), "budget"),
        (lambda v: setattr(v, "_calib_model_seconds_per_frame", None), "model_time_unavailable"),
        (lambda v: setattr(v, "_calib_pre_scan_enabled", False), "disabled"),
        (lambda v: setattr(v, "inputFile", "pipe:0"), "non_seekable_source"),
    ):
        v = _prescan_video()
        setup(v)
        v._run_calibration_pre_scan()
        assert v._calib_pre_scan["reason"] == reason, reason
        assert v._calib_pre_scan["fallback_used"] is True
        assert v._auto_statistic_dual is True
        assert v._calib_coverage.observed == 0
        assert v.upscaleOption.calls == 0


def test_w4_shared_hr_bursts_certify_both_candidates_at_chain_four(fake_torch, capsys):
    """4 bursts x 5 frames: both gates see force_miss on shared LR, tuners get depth-4 samples."""
    video = _prescan_video(quality_preset="fast", settle_at=16)
    corrector = video.temporalCorrection
    video._lastRenderedFrame = None
    video._calib_probe_extractor = lambda plan: _probe_bursts(len(plan.bursts), plan.burst_frames)
    gate_calls = {"mean_abs": [], "coarse": []}
    for stat, gate in video._calib_gates.items():
        original = gate.is_duplicate

        def counted(frame_tensor, *, force_miss=False, _orig=original, _stat=stat,
                    _gate=gate):
            assert force_miss is True
            gate_calls[_stat].append(frame_tensor)
            # _GateDouble does not compute a real statistic: emulate the real gate's
            # per-frame LR deltas so both tuners and the wide LR share receive samples.
            _gate.last_delta = (1.0 if _stat == "mean_abs" else 3.0) + 0.01 * len(gate_calls[_stat])
            _gate.last_guard_rejected = False
            _gate.last_scene_cut = False
            return _orig(frame_tensor, force_miss=force_miss)
        gate.is_duplicate = counted
    dual_calls = []
    orig_dual = video._calibrate_dual

    def capture(deltas, accept_mean, accept_coarse, **kwargs):
        dual_calls.append((list(deltas), list(accept_mean), list(accept_coarse)))
        return orig_dual(deltas, accept_mean, accept_coarse, **kwargs)
    video._calibrate_dual = capture
    settles = []
    orig_finish = video._finish_auto_dual_switch

    def counted_finish(**kwargs):
        settles.append(kwargs)
        return orig_finish(**kwargs)
    video._finish_auto_dual_switch = counted_finish

    video._run_calibration_pre_scan()

    assert settles == [{"pre_scan": True}], "one settle/switch before the main loop"
    assert len(gate_calls["mean_abs"]) == len(gate_calls["coarse"]) == 20
    assert all(a is b for a, b in zip(gate_calls["mean_abs"], gate_calls["coarse"]))
    assert len(dual_calls) == 16, "4 chain-capable frames per burst x 4 bursts"
    assert max(len(d) for d, _, _ in dual_calls) == 4
    assert any(len(m) == len(c) == 4 for _, m, c in dual_calls)
    summary = video._calib_sampling_summary
    assert (summary["accepted"], summary["observed"]) == (20, 20)
    assert len(video._calib_lr_share_rows) == 20
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert video._auto_selected_statistic in ("mean_abs", "coarse")
    assert video._lastRenderedFrame is None and video.temporalCorrection is corrector
    assert video.upscaleOption.calls == 0, "pre-scan never runs extra model inference via the render loop"
    assert video._calib_gates == {} and video._calib_tuners == {}

    info = video._calib_pre_scan
    assert info["enabled"] is True and info["reason"] == "ok" and info["fallback_used"] is False
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 20
    assert info["bursts"] == 4 and info["burst_frames"] == 5
    assert set(info["candidates"]) == {"mean_abs", "coarse"}
    assert info["lr_share"]["n"] == 20 and "ci_low" in info["lr_share"]
    assert info["winner"] == video._auto_selected_statistic
    err = capsys.readouterr().err
    assert "wide LR D1 share" in err and "pre-scan summary" in err
    assert "mean_abs" in err and "coarse" in err and f"winner {info['winner']}" in err
    report = video._run_report()
    assert report["autotuner"]["pre_scan"] == info
    assert report["autotuner"]["calibration_sampling"]["accepted"] == 20
    assert report["autotuner"]["selected_statistic"] == info["winner"]
    assert set(report["autotuner"]["candidates"]) == {"mean_abs", "coarse"}


def test_w4_wide_lr_share_and_proxy_only_rgb_selection(fake_torch, capsys):
    """Confident wide LR share picks coarse; insufficient rows or proxy-only RGB stay mean_abs."""
    discordant = (9.0, True, 1.0, True)
    tied = (1.0, True, 1.0, True)
    for rows, rgb_available, expected in (
        ([discordant] * 4 + [tied] * 12, True, "coarse"),
        ([discordant] * 8, True, "mean_abs"),
        ([discordant] * 4 + [tied] * 12, False, "mean_abs"),
    ):
        video = _prescan_video(quality_preset="fast")
        video._calib_pre_scan = video._pre_scan_info()
        video._calib_lr_share_rows = rows
        video._calib_rgb_acceptance_available = rgb_available
        for tuner in video._calib_tuners.values():
            tuner.chosen = 4.0
            tuner.chosen_chain = 4
        video._finish_auto_dual_switch(pre_scan=True)
        assert video._auto_selected_statistic == expected
        share = video._calib_pre_scan["lr_share"]
        assert share["winner"] == expected
        assert share["n"] == len(rows)
        if not rgb_available:
            assert video._effective_reuse_statistic() == "mean_abs" or expected == "coarse"
    assert "pre-scan summary" in capsys.readouterr().err


def test_w4_insufficient_probe_eligibility_falls_back_to_streaming(fake_torch, capsys):
    """Dark bursts cannot certify: coverage/tuners reset and the W3 streaming path takes over."""
    video = _prescan_video(quality_preset="fast", settle_at=4)
    corrector = video.temporalCorrection
    video._calib_probe_extractor = lambda plan: _probe_bursts(
        len(plan.bursts), plan.burst_frames, dark=True)
    video._run_calibration_pre_scan()
    assert video._calib_pre_scan["enabled"] is False
    assert video._calib_pre_scan["reason"] == "too_few_eligible_probe_frames"
    assert video._calib_pre_scan["fallback_used"] is True
    assert video._auto_statistic_dual is True
    assert video._calib_coverage.observed == 0 and video._calib_shared == []
    assert "too_few_eligible_probe_frames" in capsys.readouterr().err
    assert video.temporalCorrection is corrector

    # streaming calibration still settles normally on real rendered frames
    for index in range(10):
        if not video._auto_statistic_dual:
            break
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        video._calibrate_gate(_hr_frame(_noir_y(index)))
    assert not video._auto_statistic_dual and video._auto_dual_settled
    assert video._calib_pre_scan["winner"] == video._auto_selected_statistic
    report = video._run_report()
    assert report["autotuner"]["pre_scan"]["fallback_used"] is True
    assert report["autotuner"]["calibration_sampling"]["accepted"] >= 4
    assert video.upscaleOption.calls == 0


def test_w4_pre_scan_leaves_reuse_cache_and_corrector_seed_untouched(fake_torch):
    """Probe frames never become `_lastRenderedFrame`, the corrector seed, or a live gate reference."""
    video = _prescan_video(quality_preset="best", settle_at=16)
    controller = video._reuseController
    seeds = []

    class _CorrectorDouble:
        def seed(self, *args, **kwargs):
            seeds.append(1)
            return True

        def reset(self):
            pass

    video.temporalCorrection = _CorrectorDouble()
    force_miss_flags = []
    for stat, gate in video._calib_gates.items():
        original = gate.is_duplicate

        def counted(frame_tensor, *, force_miss=False, _orig=original, _stat=stat,
                    _gate=gate):
            force_miss_flags.append(force_miss)
            _gate.last_delta = 1.0 if _stat == "mean_abs" else 3.0
            _gate.last_guard_rejected = False
            _gate.last_scene_cut = False
            return _orig(frame_tensor, force_miss=force_miss)
        gate.is_duplicate = counted
    video._calib_probe_extractor = lambda plan: _probe_bursts(
        len(plan.bursts), plan.burst_frames)
    video._run_calibration_pre_scan()

    assert len(force_miss_flags) == 40 and all(force_miss_flags)
    assert video._auto_dual_settled and video._auto_selected_statistic in ("mean_abs", "coarse")
    assert controller.cached_final is None and controller._lastRenderedFrame is None
    assert controller.emitted == 0 and controller.remembers == 0 and seeds == []
    # probe references were cleared before the switch: the first real frame renders fresh
    assert getattr(video.temporalReuse, "_ref", None) is None
    assert video.temporalReuse.processed == 0 and video.temporalReuse.reused == 0
    lr = _ProbeTensor(np.broadcast_to((_noir_y(99) / 255.0)[None, None, :, :],
                                      (1, 3, 64, 64)).copy())
    assert controller.decide(None, lr, calibrating=False) is False


def test_w4_explicit_statistics_and_cli_lever_keep_existing_contract(fake_torch):
    """Explicit paths never gain pre-scan state; the internal CLI lever is documented."""
    help_text = _backend_help()
    assert "--no_temporal_reuse_prescan" in help_text
    assert "{mean_abs,channel_max_share,coarse,auto}" in help_text
    assert "mean_abs (default)" in help_text
    for stat in ("mean_abs", "coarse", "channel_max_share"):
        video = object.__new__(RV.Render)
        video.upscaleModel = "model"
        video.temporalReuseStatistic = stat
        video.temporalReuseCorrection = False
        video._reuse_statistic_effective = stat
        video._auto_statistic_dual = False
        video._auto_selected_statistic = None
        video._auto_candidates = {}
        video._calib_sampling_summary = None
        video._profile = {"frames": 10}
        video.temporalReuse = SimpleNamespace(threshold=5.0, max_chain=4, pixel_veto=None,
                                             processed=10, reused=0, depth_counts={},
                                             vetoes=0, scene_cuts=0,
                                             registration_refusals=None)
        video.autoTuner = None
        video._run_calibration_pre_scan()
        report = video._run_report()
        assert "calibration_sampling" not in report and "pre_scan" not in report
        assert report["autotuner"] is None
        assert report["settings"]["temporal_reuse_statistic_effective"] == stat


@pytest.mark.parametrize("quality_preset", ["best", "fast"])
def test_v3_persistent_unusable_luma_reaches_bounded_fallback(fake_torch, capsys, quality_preset):
    """64 unusable HR luma observations must settle via bounded patience, never hang (V3)."""
    video = _dual_stream_video(quality_preset=quality_preset, settle_at=16)
    snapshots = []
    orig_snapshot = video._snapshot_calibration_sampling

    def capture(**kwargs):
        summary = orig_snapshot(**kwargs)
        snapshots.append(dict(summary))
        return summary
    video._snapshot_calibration_sampling = capture
    bad = SimpleNamespace(_tensor=["not", "a", "tensor"], _is_raw_payload=lambda: False)
    for _ in range(CS.CalibrationSamplingConfig().max_observed):
        calibrating = video.autoTuner is not None and not video.autoTuner.ready
        if not calibrating:
            break
        video._calibrate_gate(bad)
    assert video._calib_luma_fallbacks == 64
    assert snapshots and snapshots[-1]["observed"] == 64
    assert snapshots[-1]["luma_fallbacks"] == 64
    assert snapshots[-1]["fallback"] is True
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert not (video.autoTuner is not None and not video.autoTuner.ready)
    if quality_preset == "best":
        assert video.autoTuner is None and video.temporalReuse is None  # reuse OFF
    else:
        assert video.autoTuner is not None and video.autoTuner.ready
        assert video.temporalReuse is not None and video.temporalReuse.threshold == 2.0
    assert video._auto_selected_statistic == "mean_abs"
    err = capsys.readouterr().err
    assert "bounded patience reached with too few eligible samples" in err
    assert "treating frames as eligible" in err
    report = video._run_report()
    assert report["autotuner"]["calibration_sampling"] == snapshots[-1]




# --- hotfix: black intro patience and LR-guided pre-scan positions ------------------------------------------------

def test_w3_black_intro_patience_survives_500_dark_frames_before_content():
    """A dark/credits opening must not exhaust calibration before content (64-frame cap did)."""
    from backend.rve_backend.utils.CalibrationSampling import CalibrationCoverage, FrameQuality

    cfg = RV._calibration_stream_config()
    assert cfg.max_observed == RV._CALIB_STREAM_MAX_OBSERVED >= 600
    cov = CalibrationCoverage(cfg)
    dark = FrameQuality(eligible=False, dark=True, fade=False, flat=True, titles=False,
                        reasons=("dark", "flat"), metrics={})
    good = FrameQuality(eligible=True, dark=False, fade=False, flat=False, titles=False,
                        reasons=(), metrics={})
    for _ in range(500):
        assert cov.observe(dark) is False
    assert not cov.fallback_allowed() and not cov.exhausted()
    for _ in range(16):
        assert cov.observe(good) is True
    assert cov.ready() and not cov.fallback_allowed()


class _ProbeFrameStub:
    """LR probe frame carrying the raw yuv420p10le chunk ``_probe_frame_luma`` reads."""

    def __init__(self, y):
        codes = np.round(np.asarray(y, dtype=np.float64) / 255.0 * 1023.0).astype("<u2")
        self._bytes = codes.tobytes() + b"\0" * int(codes.size)   # 3 bytes/pixel chunk


def test_lr_guided_plan_selects_eligible_bursts_across_the_timeline():
    """Blind positions that land on dark/flat content are replaced by LR-eligible bursts."""
    from types import SimpleNamespace

    video = _prescan_video(quality_preset="fast", settle_at=16)
    video.readBuffer = SimpleNamespace(width=64, height=64, high_bitdepth=True, hdr_mode=False)
    plan, reason = video._plan_calibration_pre_scan()
    assert plan is not None and plan.enabled and reason == "ok"
    lo = int(round(0.05 * plan.total_frames))
    hi = int(round(0.95 * plan.total_frames))
    batch0 = RV._lr_scan_candidate_starts(lo, hi, RV._CALIB_PRESCAN_LR_SCAN_BATCH)
    eligible = {batch0[1], batch0[4], batch0[7], batch0[10]}
    calls = []

    def fake_decode(position_s, count):
        start = int(round(float(position_s) * video.fps))
        calls.append(start)
        if start in eligible:
            return [_ProbeFrameStub(_noir_y(start + j)) for j in range(count)]
        return [_ProbeFrameStub(np.zeros((64, 64))) for _ in range(count)]

    video._decode_probe_frames = fake_decode
    guided = video._lr_guided_probe_plan(plan)
    assert guided is not None and guided.burst_frames == plan.burst_frames
    assert calls == batch0, "first batch had four full bursts: no second batch needed"
    starts = [burst[0] for burst in guided.bursts]
    assert starts == sorted(eligible)
    assert all(burst == tuple(range(start, start + plan.burst_frames))
               for start, burst in zip(starts, guided.bursts))
    assert guided.positions_s == tuple(start / video.fps for start in starts)


def test_lr_guided_plan_scans_midpoint_batch_and_empty_result_falls_back(fake_torch, capsys):
    """A first batch without full bursts gets the midpoint batch; no eligible burst skips model calls."""
    from types import SimpleNamespace

    video = _prescan_video(quality_preset="fast", settle_at=16)
    video.readBuffer = SimpleNamespace(width=64, height=64, high_bitdepth=True, hdr_mode=False)
    plan, _ = video._plan_calibration_pre_scan()
    lo = int(round(0.05 * plan.total_frames))
    hi = int(round(0.95 * plan.total_frames))
    batch0 = RV._lr_scan_candidate_starts(lo, hi, RV._CALIB_PRESCAN_LR_SCAN_BATCH)
    batch1 = RV._lr_scan_candidate_starts(lo, hi, RV._CALIB_PRESCAN_LR_SCAN_BATCH,
                                          offset=1)
    eligible = {batch1[0], batch1[3], batch1[6], batch1[9]}
    calls = []

    def fake_decode(position_s, count):
        start = int(round(float(position_s) * video.fps))
        calls.append(start)
        if start in eligible:
            return [_ProbeFrameStub(_noir_y(start + j)) for j in range(count)]
        return [_ProbeFrameStub(np.zeros((64, 64))) for _ in range(count)]

    video._decode_probe_frames = fake_decode
    guided = video._lr_guided_probe_plan(plan)
    assert guided is not None
    assert calls == batch0 + batch1
    assert [burst[0] for burst in guided.bursts] == sorted(eligible)

    # An all-dark scan yields an empty replacement plan; the pre-scan falls back before any
    # HR model call and leaves the W3 streaming path active.
    video2 = _prescan_video(quality_preset="fast", settle_at=16)
    video2.readBuffer = SimpleNamespace(width=64, height=64, high_bitdepth=True, hdr_mode=False)
    video2._model = video2.upscaleOption

    def all_dark(position_s, count):
        return [_ProbeFrameStub(np.zeros((64, 64))) for _ in range(count)]

    video2._decode_probe_frames = all_dark
    video2._run_calibration_pre_scan()
    info = video2._calib_pre_scan
    assert info["attempted"] is True and info["enabled"] is False
    assert info["reason"] == "no_eligible_probe_frames"
    assert info["fallback_used"] is True
    assert video2.upscaleOption.calls == 0
    assert video2._auto_statistic_dual is True and video2._calib_coverage.observed == 0
    assert "no_eligible_probe_frames" in capsys.readouterr().err


def test_lr_guided_plan_feeds_selected_bursts_into_certification(fake_torch, capsys):
    """The guided plan's positions are what the HR extraction and pre-scan summary report."""
    from types import SimpleNamespace

    video = _prescan_video(quality_preset="fast", settle_at=16)
    video.readBuffer = SimpleNamespace(width=64, height=64, high_bitdepth=True, hdr_mode=False)
    plan, _ = video._plan_calibration_pre_scan()
    lo = int(round(0.05 * plan.total_frames))
    hi = int(round(0.95 * plan.total_frames))
    batch0 = RV._lr_scan_candidate_starts(lo, hi, RV._CALIB_PRESCAN_LR_SCAN_BATCH)
    eligible = set(batch0[2:6])

    def fake_decode(position_s, count):
        start = int(round(float(position_s) * video.fps))
        if start in eligible:
            return [_ProbeFrameStub(_noir_y(start + j)) for j in range(count)]
        return [_ProbeFrameStub(np.zeros((64, 64))) for _ in range(count)]

    video._decode_probe_frames = fake_decode
    video._extract_calibration_probe_bursts = (
        lambda p: _probe_bursts(len(p.bursts), p.burst_frames))
    video._collect_extra_wide_lr_rows = lambda p: [
        video._calib_lr_share_rows.append((1.0, True, 1.0, True)) for _ in range(4)]
    gate_calls = {"mean_abs": 0, "coarse": 0}
    for stat, gate in video._calib_gates.items():
        original = gate.is_duplicate

        def counted(frame_tensor, *, force_miss=False, _orig=original, _stat=stat,
                    _gate=gate):
            assert force_miss is True
            gate_calls[_stat] += 1
            _gate.last_delta = (1.0 if _stat == "mean_abs" else 3.0) + 0.01 * gate_calls[_stat]
            _gate.last_guard_rejected = False
            _gate.last_scene_cut = False
            return _orig(frame_tensor, force_miss=force_miss)

        gate.is_duplicate = counted
    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is True and info["reason"] == "ok" and info["fallback_used"] is False
    assert info["positions_s"] == [start / video.fps for start in sorted(eligible)]
    assert (video._calib_sampling_summary["accepted"],
            video._calib_sampling_summary["observed"]) == (20, 20)
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    tuner = video.autoTuner
    if tuner is not None and tuner.chosen is not None:
        assert video.temporalReuse.threshold == tuner.chosen
        assert video.temporalReuse.max_chain == tuner.chosen_chain
    assert "pre-scan summary" in capsys.readouterr().err


def test_pre_scan_model_time_uses_warm_second_call(monkeypatch, fake_torch):
    """A cold first engine call (measured 1.014 s) must not price the 4-burst plan out."""
    video = _prescan_video()
    video._calib_model_seconds_per_frame = None
    calls = []

    def upscale(_frame):
        calls.append(1)
        return object()

    video.upscaleOption = upscale
    monkeypatch.setattr(video, "_decode_probe_frames",
                        lambda position_s, count: [object() for _ in range(count)])
    clock = iter([10.0, 11.014, 20.0, 20.045])
    monkeypatch.setattr(RV, "_perf_counter", lambda: next(clock))
    assert video._measure_calibration_probe_model_seconds() == pytest.approx(0.045)
    assert len(calls) == 2


class _RestorationProbeFrame:
    """Independent decoded probe frame with raw 10-bit luma and a recording tensor getter."""

    def __init__(self, y, trace, tag="source"):
        self.y = np.asarray(y, dtype=np.float64)
        self.tag = tag
        self.trace = trace
        self.clones = 0
        codes = np.round(self.y / 255.0 * 1023.0).astype("<u2")
        self._bytes = codes.tobytes() + b"\0" * int(codes.size)
        self._tensor = _ProbeTensor(np.broadcast_to(
            (np.clip(self.y, 0.0, 255.0) / 255.0)[None, None, :, :], (1, 3, 64, 64)).copy())

    def get_frame_tensor(self):
        self.trace.append(("lr", self.tag))
        return self._tensor

    def clone(self):
        self.clones += 1
        return _RestorationProbeFrame(self.y, self.trace, self.tag)


class _RestorationDouble:
    """Recording restoration model: scales luma into a fresh probe frame."""

    def __init__(self, name, trace, factor=1.0, fail=False):
        self.name, self.trace, self.factor, self.fail = name, trace, factor, fail
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        self.trace.append(self.name)
        if self.fail:
            return None
        return _RestorationProbeFrame(
            np.clip(frame.y * self.factor, 0.0, 255.0), self.trace, self.name)


class _UpscaleChainDouble:
    """Recording upscale double carrying the engine's upscale-only shortcut fields."""

    def __init__(self, trace, *, last_model_ms=0.0):
        self.trace = trace
        self.calls = 0
        self.last_model_ms = last_model_ms

    def __call__(self, frame):
        self.calls += 1
        self.trace.append(("upscale", frame.tag))
        return _hr_frame(np.clip(frame.y, 0.0, 255.0))


def _restoration_prescan_video(monkeypatch, *, factors=(1.5, 1.25), clock=None,
                               last_model_ms=50.0, fail=False, settle_at=16):
    """Dual-auto pre-scan double with two recording restoration models and independent decodes."""
    video = _prescan_video(settle_at=settle_at)
    trace = []
    models = [_RestorationDouble(f"r{i + 1}", trace, factor=factor, fail=fail)
              for i, factor in enumerate(factors)]
    video.extraRestorationModels = models
    video.upscaleOption = _UpscaleChainDouble(trace, last_model_ms=last_model_ms)
    video._calib_model_seconds_per_frame = None
    video._profile = {"frames": 16, "model": 1280.0, "infer": 1280.0}
    video._up_in = []
    decoded = []

    def decode(position_s, count):
        start = int(round(float(position_s) * video.fps))
        decoded.append((start, count))
        return [_RestorationProbeFrame(_noir_y(start + j), trace) for j in range(count)]

    monkeypatch.setattr(video, "_decode_probe_frames", decode)
    monkeypatch.setattr(RV, "_perf_counter",
                        (lambda: next(clock)) if clock is not None else _REAL_PERF_COUNTER)
    return video, trace, decoded


def _record_prescan_lr_gates(video):
    """Record LR tensors fed to both candidate gates and emulate their per-frame deltas."""
    lr_seen = {"mean_abs": [], "coarse": []}
    for stat, gate in video._calib_gates.items():
        original = gate.is_duplicate

        def counted(frame_tensor, *, force_miss=False, _orig=original, _stat=stat, _gate=gate):
            assert force_miss is True
            lr_seen[_stat].append(frame_tensor)
            _gate.last_delta = (1.0 if _stat == "mean_abs" else 3.0) + 0.01 * len(lr_seen[_stat])
            _gate.last_guard_rejected = False
            _gate.last_scene_cut = False
            return _orig(frame_tensor, force_miss=force_miss)

        gate.is_duplicate = counted
    return lr_seen


def test_w4_pre_scan_refuses_when_restoration_models_are_active(monkeypatch, fake_torch, capsys):
    """Restoration-aware pre-scan runs the full chain and certifies on post-restoration LR."""
    clock = iter([10.0, 11.014, 20.0, 20.45])
    video, trace, decoded = _restoration_prescan_video(monkeypatch, clock=clock)
    lr_seen = _record_prescan_lr_gates(video)
    extra_sweeps = []
    video._collect_extra_wide_lr_rows = lambda *a, **kw: extra_sweeps.append(1)

    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["attempted"] is True and info["enabled"] is True
    assert info["reason"] == "ok" and info["fallback_used"] is False
    assert info["model_seconds_per_frame"] == pytest.approx(0.45)
    assert info["estimated_render_s"] == pytest.approx(648.0)
    assert info["budget_s"] == pytest.approx(12.96, abs=1e-3)
    assert info["model_measure_call"] is True and info["model_measure_frames"] == 2
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 22
    assert video._calib_pre_scan_tried is True
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert video.upscaleOption.calls == 22
    assert all(model.calls == 22 for model in video.extraRestorationModels)
    assert extra_sweeps == [] and video._up_in == []
    assert video._calib_lr_share_rows and len(video._calib_lr_share_rows) >= RV._CALIB_PRESCAN_LR_MIN_ROWS
    # Full chain timing: two warm-up/timed calls, each r1 -> r2 -> upscale.
    assert trace[:6] == ["r1", "r2", ("upscale", "r2")] * 2
    # Extraction: restoration in list order, post-restoration LR tensor, then upscale.
    assert trace[6:] == ["r1", "r2", ("lr", "r2"), ("upscale", "r2")] * 20
    assert len(lr_seen["mean_abs"]) == len(lr_seen["coarse"]) == 20
    assert all(a is b for a, b in zip(lr_seen["mean_abs"], lr_seen["coarse"]))
    raw_max = max(float(np.asarray(_noir_y(start + j)).max()) for start, _ in decoded
                  for j in range(5)) / 255.0
    assert raw_max < 0.35
    assert max(float(np.asarray(t).max()) for t in lr_seen["mean_abs"]) > raw_max + 0.2
    err = capsys.readouterr().err
    assert "pre-scan summary" in err and "reason ok" in err
    assert video._run_report()["autotuner"]["pre_scan"] == info

    # The explicit disable and source/budget reasons are unchanged with restoration active.
    for setup, reason in (
        (lambda v: setattr(v, "_calib_pre_scan_enabled", False), "disabled"),
        (lambda v: setattr(v, "totalOutputFrames", 240), "short_clip"),
        (lambda v: setattr(v, "inputFile", "pipe:0"), "non_seekable_source"),
        (lambda v: setattr(v, "_calib_model_seconds_per_frame", 5.0), "budget"),
    ):
        v, _, _ = _restoration_prescan_video(monkeypatch)
        setup(v)
        v._run_calibration_pre_scan()
        assert v._calib_pre_scan["reason"] == reason, reason
        assert v._calib_pre_scan["fallback_used"] is True
        assert v._auto_statistic_dual is True
    # Full-chain measurement failure never falls back to the upscale-only shortcut.
    v, _, _ = _restoration_prescan_video(monkeypatch, fail=True)
    v._run_calibration_pre_scan()
    assert v._calib_pre_scan["reason"] == "model_time_unavailable"
    assert v.upscaleOption.calls == 0

    # An empty restoration list (or absent attribute) keeps the existing upscale-only behaviour.
    absent = _prescan_video()
    assert not hasattr(absent, "extraRestorationModels")
    absent._calib_model_seconds_per_frame = None
    absent.upscaleOption.last_model_ms = 310.0
    assert absent._calib_pre_scan_model_seconds_per_frame() == pytest.approx(0.31)
    plan, reason = absent._plan_calibration_pre_scan()
    assert plan is not None and plan.enabled and reason == "ok"

    empty = _prescan_video()
    empty.extraRestorationModels = []
    empty._calib_model_seconds_per_frame = None
    empty.upscaleOption.last_model_ms = 310.0
    assert empty._calib_pre_scan_model_seconds_per_frame() == pytest.approx(0.31)
    plan, reason = empty._plan_calibration_pre_scan()
    assert plan is not None and plan.enabled and reason == "ok"


def test_w2_packed_yuv_payload_decodes_to_rgb_acceptance_and_keeps_dual_auto(fake_torch, capsys):
    """1-D uint8/uint16 packed payloads feed the same stride-2 RGB acceptance as 4-D RGB."""
    y = _noir_y(0)
    video = _dual_stream_video(settle_at=4)
    frame8 = _packed_hr_frame(y)
    rgb8 = video._calib_packed_rgb8(frame8._tensor, frame8)
    assert tuple(rgb8.shape) == (1, 3, 64, 64) and rgb8.dtype == np.uint8
    # Limited-range decode reverses the packing: neutral chroma recovers the 0..255 Y picture.
    assert np.abs(np.asarray(rgb8)[0, 0].astype(np.float64) - np.rint(y)).max() <= 1
    frame10 = _packed_hr_frame(y, ten_bit=True, matrix="bt2020")
    rgb10 = video._calib_packed_rgb8(frame10._tensor, frame10)
    assert np.abs(np.asarray(rgb10)[0, 0].astype(np.float64) - np.rint(y)).max() <= 1
    corrupt = _packed_hr_frame(y, corrupt=True)
    assert video._calib_packed_rgb8(corrupt._tensor, corrupt) is None
    assert video._calib_packed_rgb_fallbacks == 1
    assert "could not be decoded" in capsys.readouterr().err

    video = _dual_stream_video(settle_at=4)
    video.modelScale = 2
    video._calib_packed_rgb_fallbacks = 0
    for gate in video._calib_gates.values():
        gate.max_chain = 1
    for index in range(8):
        if not video._auto_statistic_dual:
            break
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        # Brighter than _noir_y: the packed luma proxy path carries limited-range scaling.
        video._calibrate_gate(_packed_hr_frame(np.clip(_noir_y(index) * 2.0, 0, 255)))
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert video._calib_rgb_acceptance_available is True
    assert video._auto_selected_statistic in ("mean_abs", "coarse")
    assert video._calib_packed_rgb_fallbacks == 0
    report = video._run_report()
    assert report["autotuner"]["auto_mode"] == "dual"
    assert report["autotuner"]["auto_fallback_reason"] is None
    assert report["autotuner"]["calibration_sampling"]["accepted"] >= 4
    assert not hasattr(video, "_calib_coverage")


def test_w2_proxy_only_downgrade_keeps_eligibility_filter_and_settles_once(fake_torch, capsys):
    """Corrupt/unknown payload: non-destructive downgrade, eligible-only mean settling."""
    video = _dual_stream_video(settle_at=16)
    video.modelScale = 2
    mean_tuner = video._calib_tuners["mean_abs"]
    corrupt = _packed_hr_frame(_noir_y(0), corrupt=True)
    video._calibrate_gate(corrupt)
    assert video._auto_statistic_dual is False and video._auto_dual_settled
    assert video._auto_mode == "mean_abs_fallback"
    assert video._auto_fallback_reason == "RGB acceptance samples are unavailable"
    assert video._calib_coverage is not None and video._calib_sampling_config is not None
    assert mean_tuner.auto_settle is True and not mean_tuner.ready
    assert video._calib_packed_rgb_fallbacks == 1
    assert "statistic 'auto' disabled" in capsys.readouterr().err

    # A rejected frame is excluded from the tuner and clears cross-frame buffers.
    _seed_buffers(video)
    observed = video._calib_coverage.observed
    video._calibrate_gate(_packed_hr_frame(np.zeros((64, 64)), corrupt=True))
    assert len(mean_tuner._all) == 0
    _assert_buffers_cleared(video)
    assert video._calib_coverage.observed == observed + 1
    assert video._calib_coverage.accepted == 1

    # Eligible frames settle the mean tuner once and release only after its choice is applied.
    applies = []
    orig_apply = video._apply_auto_gate_choice

    def counted_apply():
        if video.autoTuner is not None and video.autoTuner.ready:
            applies.append(1)
        return orig_apply()
    video._apply_auto_gate_choice = counted_apply
    for index in range(25):
        if getattr(video, "_calib_coverage", None) is None:
            break
        video.temporalReuse.last_delta = 1.0
        video._calibrate_gate(_hr_frame(_noir_y(index + 10)))
    assert len(applies) == 1, "applied once at settle"
    assert mean_tuner.ready and video._auto_selected_statistic == "mean_abs"
    assert video._effective_reuse_statistic() == "mean_abs"
    assert getattr(video, "_calib_coverage", None) is None
    assert not hasattr(video, "_calib_sampling_config")
    _assert_buffers_cleared(video)
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "auto"
    assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
    assert report["autotuner"]["auto_mode"] == "mean_abs_fallback"
    assert report["autotuner"]["auto_fallback_reason"] == "RGB acceptance samples are unavailable"
    assert report["autotuner"]["calibration_sampling"]["observed"] >= 2
    assert report["autotuner"]["calibration_sampling"]["skipped_by_reason"].get("dark") == 1


def test_w2_fix_repeated_no_rgb_eligible_frames_downgrade_once(fake_torch, capsys):
    """Repeated eligible corrupt/no-RGB packed frames downgrade and log only once."""
    video = _dual_stream_video(settle_at=16)
    video.modelScale = 2
    mean_tuner = video._calib_tuners["mean_abs"]
    applies = []
    orig_apply = video._apply_auto_gate_choice

    def counted_apply():
        if video.autoTuner is not None and video.autoTuner.ready:
            applies.append(1)
        return orig_apply()
    video._apply_auto_gate_choice = counted_apply

    for index in range(5):
        # Brighter than _noir_y: the packed luma proxy path carries limited-range scaling.
        y = np.clip(_noir_y(index) * 2.0, 0, 255)
        video._calibrate_gate(_packed_hr_frame(y, corrupt=True))
        assert video._auto_statistic_dual is False and video._auto_dual_settled
        assert video._auto_mode == "mean_abs_fallback"
        assert video._calib_coverage is not None and video._calib_sampling_config is not None
        assert mean_tuner.auto_settle is True and not mean_tuner.ready
        assert video._calib_packed_rgb_fallbacks == index + 1
    assert video._calib_coverage.observed == 5 and video._calib_coverage.accepted == 5

    # A later downgrade attempt (e.g. patience exhaustion naming a different reason)
    # must keep the first reason and stay silent.
    video._disable_auto_selection("later reason")
    assert video._auto_fallback_reason == "RGB acceptance samples are unavailable"
    err = capsys.readouterr().err
    assert err.count("statistic 'auto' disabled") == 1
    assert err.count("packed YUV calibration payload could not be decoded") == 1

    # Eligible RGB frames settle/apply/release once, with no further downgrade log lines.
    for index in range(25):
        if getattr(video, "_calib_coverage", None) is None:
            break
        video.temporalReuse.last_delta = 1.0
        video._calibrate_gate(_hr_frame(np.clip(_noir_y(index + 10) * 2.0, 0, 255)))
    assert len(applies) == 1, "applied once at settle"
    assert capsys.readouterr().err.count("statistic 'auto' disabled") == 0
    assert mean_tuner.ready and video._auto_selected_statistic == "mean_abs"
    assert video._effective_reuse_statistic() == "mean_abs"
    assert getattr(video, "_calib_coverage", None) is None
    assert not hasattr(video, "_calib_sampling_config")
    _assert_buffers_cleared(video)
    report = video._run_report()
    assert report["settings"]["temporal_reuse_statistic"] == "auto"
    assert report["settings"]["temporal_reuse_statistic_effective"] == "mean_abs"
    assert report["autotuner"]["auto_mode"] == "mean_abs_fallback"
    assert report["autotuner"]["auto_fallback_reason"] == "RGB acceptance samples are unavailable"
    assert report["autotuner"]["calibration_sampling"]["observed"] >= 6

    # Explicit statistic paths (no coverage/config) never enter the downgrade or emit its log.
    explicit = _dual_stream_video(settle_at=16)
    explicit.temporalReuseStatistic = "coarse"
    explicit._reuse_statistic_effective = "coarse"
    explicit._auto_statistic_dual = False
    explicit.autoTuner = None
    explicit.temporalReuse = SimpleNamespace(last_scene_cut=False, max_chain=1, coarse_sigma=3.0)
    del explicit._calib_coverage
    del explicit._calib_sampling_config
    err = capsys.readouterr().err
    explicit._calibrate_gate(_packed_hr_frame(_noir_y(0), corrupt=True))
    explicit_err = capsys.readouterr().err
    assert getattr(explicit, "_auto_mode", None) is None
    assert getattr(explicit, "_auto_fallback_reason", None) is None
    assert "statistic 'auto' disabled" not in explicit_err
    assert "packed yuv420p payload" in explicit_err


@pytest.mark.parametrize("quality_preset", ["best", "fast"])
def test_w2_downgraded_patience_exhaustion_settles_and_releases(fake_torch, capsys, quality_preset):
    """No eligible samples at max_observed in downgraded mean mode applies best/fast policy."""
    video = _dual_stream_video(quality_preset=quality_preset, settle_at=16)
    video.modelScale = 2
    tuner = video._calib_tuners["mean_abs"]
    video._calibrate_gate(_packed_hr_frame(_noir_y(0), corrupt=True))
    assert video._auto_mode == "mean_abs_fallback" and video._calib_coverage is not None
    for _ in range(CS.CalibrationSamplingConfig().max_observed - 2):
        video._calibrate_gate(_packed_hr_frame(np.zeros((64, 64)), corrupt=True))
        assert video._calib_coverage is not None
    assert not tuner.ready
    video._calibrate_gate(_packed_hr_frame(np.zeros((64, 64)), corrupt=True))
    assert tuner.ready and video._auto_dual_settled
    assert getattr(video, "_calib_coverage", None) is None
    assert not hasattr(video, "_calib_sampling_config")
    _assert_buffers_cleared(video)
    summary = video._calib_sampling_summary
    assert summary["fallback"] is True and summary["fallback_allowed"] is True
    assert summary["accepted"] == 1 and summary["observed"] == CS.CalibrationSamplingConfig().max_observed
    assert "no eligible calibration samples within max_observed" in capsys.readouterr().err
    report = video._run_report()
    assert report["autotuner"]["auto_mode"] == "mean_abs_fallback"
    assert report["autotuner"]["calibration_sampling"] == summary
    if quality_preset == "best":
        assert video.temporalReuse is None and video.autoTuner is None
    else:
        assert video.temporalReuse is not None and video.temporalReuse.threshold == 2.0
        assert video.temporalReuse.max_chain == 1


def test_w2_pre_scan_missing_coverage_reports_reason_and_model_frames(fake_torch, capsys):
    """Missing coverage never raises AttributeError; probe/model counts still name model calls."""
    video = _prescan_video()
    video._calib_probe_extractor = lambda plan: _probe_bursts(len(plan.bursts), plan.burst_frames)
    del video._calib_coverage
    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is False and info["reason"] == "coverage_unavailable"
    assert info["fallback_used"] is True
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 20
    assert video._auto_statistic_dual is True
    assert video._calib_coverage is not None and video._calib_coverage.observed == 0
    assert "coverage_unavailable" in capsys.readouterr().err
    assert video._run_report()["autotuner"]["pre_scan"] == info


def test_w2_pre_scan_downgrade_rebuilds_streaming_state_for_mean_mode(fake_torch, capsys):
    """Pre-scan downgrade reports accurate counts and rebuilds clean mean-mode streaming state."""
    video = _prescan_video(quality_preset="fast", settle_at=16)
    video._lastRenderedFrame = None
    video._calib_probe_extractor = lambda plan: [
        {"indices": burst["indices"], "lr": burst["lr"],
         "hr": [_packed_hr_frame(_noir_y(100 + j), corrupt=True)
                for j in range(len(burst["hr"]))]}
        for burst in _probe_bursts(len(plan.bursts), plan.burst_frames)]
    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is False and info["reason"] == "rgb_acceptance_unavailable"
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 20
    assert video._auto_statistic_dual is False
    assert video._auto_mode == "mean_abs_fallback"
    assert video._reuse_statistic_effective == "mean_abs"
    assert video._calib_tuners["mean_abs"].auto_settle is True
    assert video._calib_coverage is not None and video._calib_coverage.observed == 0
    assert video._calib_sampling_config is not None and video._calib_prev_luma is None
    assert video._calib_lr_share_rows == [] and not hasattr(video, "_hr_rgb8")
    assert video._lastRenderedFrame is None
    assert "rgb_acceptance_unavailable" in capsys.readouterr().err

    # Streaming calibration continues with the eligibility filter active and settles once.
    mean_tuner = video._calib_tuners["mean_abs"]
    for index in range(25):
        if getattr(video, "_calib_coverage", None) is None:
            break
        video.temporalReuse.last_delta = 1.0
        video._calibrate_gate(_hr_frame(_noir_y(index + 20)))
    assert mean_tuner.ready
    assert video._auto_dual_settled and video._calib_pre_scan["winner"] == "mean_abs"
    report = video._run_report()
    assert report["autotuner"]["auto_mode"] == "mean_abs_fallback"
    assert report["autotuner"]["pre_scan"]["fallback_used"] is True
    assert report["autotuner"]["calibration_sampling"]["accepted"] >= 16


def _packed_hr_frame(y, *, ten_bit=False, matrix="bt709", corrupt=False):
    """A 2x HR frame carrying a flat yuv420p / yuv420p10le pipe payload instead of RGB."""
    y2 = np.repeat(np.repeat(np.asarray(y, dtype=np.float64), 2, axis=0), 2, axis=1)
    h, w = y2.shape
    ch, cw = (h + 1) // 2, (w + 1) // 2
    if ten_bit:
        dtype, u_val, v_val = np.uint16, 512, 512
        y_plane = np.rint(64.0 + y2 / 255.0 * 876.0).astype(dtype)
    else:
        dtype, u_val, v_val = np.uint8, 128, 128
        y_plane = np.rint(16.0 + y2 / 255.0 * 219.0).astype(dtype)
    u_plane = np.full((ch, cw), u_val, dtype=dtype)
    v_plane = np.full((ch, cw), v_val, dtype=dtype)
    samples = np.concatenate((y_plane.ravel(), u_plane.ravel(), v_plane.ravel()))
    if corrupt:
        samples = samples[:h * w]

    class _Frame:
        _tensor = _FTensor(samples)
        height = h
        width = w
        yuv10_matrix = matrix

        def _is_raw_payload(self):
            return True

    return _Frame()


def test_w4_pre_scan_disabled_by_restoration_models_exact_reason(fake_torch):
    """A single active restoration model enables a restoration-aware plan with the same reasons."""
    video = _prescan_video()
    video.extraRestorationModels = [object()]
    plan, reason = video._plan_calibration_pre_scan()
    assert plan is not None and plan.enabled and reason == "ok"
    assert plan.model_seconds_per_frame == pytest.approx(0.23)
    assert plan.budget_s == pytest.approx(6.624, abs=1e-3)
    assert len(plan.bursts) == 4
    assert video._calib_pre_scan_plan is plan
    assert "model_measure_call" not in video._calib_pre_scan

    # Restoration active bypasses the upscale-only last_model_ms / _profile shortcut and
    # requires a full-chain measurement (which is unavailable here).
    video2 = _prescan_video()
    video2.extraRestorationModels = [object()]
    video2._calib_model_seconds_per_frame = None
    video2.upscaleOption = SimpleNamespace(last_model_ms=310.0, last_inference_ms=0.0)
    video2._profile = {"frames": 16, "model": 1280.0, "infer": 1280.0}
    assert video2._calib_pre_scan_model_seconds_per_frame() is None
    assert video2._plan_calibration_pre_scan() == (None, "model_time_unavailable")
    assert video2._calib_pre_scan["budget_s"] is None

    # Without restoration the same engine shortcut still applies unchanged.
    video2.extraRestorationModels = []
    assert video2._calib_pre_scan_model_seconds_per_frame() == pytest.approx(0.31)
    plain, reason = video2._plan_calibration_pre_scan()
    assert plain is not None and plain.enabled and reason == "ok"
    assert plain.model_seconds_per_frame == pytest.approx(0.31)


def test_w3_restoration_prescan_full_chain_timing_warm_and_timed(monkeypatch, fake_torch):
    """Warm-up + timed calls price the full restoration -> upscale chain, never upscale alone."""
    clock = iter([10.0, 11.014, 20.0, 20.45])
    video, trace, decoded = _restoration_prescan_video(monkeypatch, clock=clock)
    assert video._calib_pre_scan_model_seconds_per_frame() is None
    assert video._measure_calibration_probe_model_seconds() == pytest.approx(0.45)
    assert decoded == [(720, 1)]
    assert trace == ["r1", "r2", ("upscale", "r2")] * 2
    assert video.upscaleOption.calls == 2
    assert all(model.calls == 2 for model in video.extraRestorationModels)

    # A timed call outside the sane range falls back to the full-chain cold time, not the shortcut.
    cold_clock = iter([30.0, 31.0, 40.0, 51.0])
    monkeypatch.setattr(RV, "_perf_counter", lambda: next(cold_clock))
    trace.clear()
    assert video._measure_calibration_probe_model_seconds() == pytest.approx(1.0)
    assert trace == ["r1", "r2", ("upscale", "r2")] * 2

    # A failing full chain returns None rather than an upscale-only measurement.
    failed, _, _ = _restoration_prescan_video(monkeypatch, fail=True)
    assert failed._measure_calibration_probe_model_seconds() is None
    assert failed.upscaleOption.calls == 0


def test_w3_restoration_prescan_extraction_order_lr_domain_and_extra_sweep_skipped(
        monkeypatch, fake_torch, capsys):
    """Default extractor applies restoration before upscale, emits post-restoration LR, no wide sweep."""
    video, trace, _ = _restoration_prescan_video(monkeypatch)
    lr_seen = _record_prescan_lr_gates(video)
    extra_sweeps = []
    video._collect_extra_wide_lr_rows = lambda *a, **kw: extra_sweeps.append(1)
    guided_trace_lengths = []
    orig_guided = video._lr_guided_probe_plan

    def guided_with_probe_trace(plan):
        before = len(trace)
        result = orig_guided(plan)
        guided_trace_lengths.append(len(trace) - before)
        return result

    video._lr_guided_probe_plan = guided_with_probe_trace
    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is True and info["reason"] == "ok"
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 22
    assert guided_trace_lengths and all(delta == 0 for delta in guided_trace_lengths)
    assert extra_sweeps == []
    assert trace[:6] == ["r1", "r2", ("upscale", "r2")] * 2
    assert trace[6:] == ["r1", "r2", ("lr", "r2"), ("upscale", "r2")] * 20
    assert len(lr_seen["mean_abs"]) == len(lr_seen["coarse"]) == 20
    assert all(a is b for a, b in zip(lr_seen["mean_abs"], lr_seen["coarse"]))
    assert min(float(np.asarray(t).min()) for t in lr_seen["mean_abs"]) >= 0.0
    assert max(float(np.asarray(t).max()) for t in lr_seen["mean_abs"]) > 0.35
    assert video.upscaleOption.calls == 22
    assert all(model.calls == 22 for model in video.extraRestorationModels)
    assert info["probe_frames"] <= video._calib_pre_scan_plan.max_model_frames
    assert "reason ok" in capsys.readouterr().err


def test_w3_restoration_prescan_fallback_when_restored_probes_ineligible(
        monkeypatch, fake_torch, capsys):
    """Eligibility is judged on restored LR/HR: dark-restored probes fall back to streaming."""
    video, trace, _ = _restoration_prescan_video(monkeypatch, factors=(0.0, 1.0), settle_at=4)
    extra_sweeps = []
    video._collect_extra_wide_lr_rows = lambda *a, **kw: extra_sweeps.append(1)
    corrector = video.temporalCorrection
    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is False and info["reason"] == "too_few_eligible_probe_frames"
    assert info["fallback_used"] is True
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 22
    assert extra_sweeps == []
    assert video._auto_statistic_dual is True and video._calib_coverage.observed == 0
    assert video.temporalCorrection is corrector
    assert video.upscaleOption.calls == 22
    assert "too_few_eligible_probe_frames" in capsys.readouterr().err

    # Streaming calibration still settles normally on real rendered frames.
    for index in range(12):
        if not video._auto_statistic_dual:
            break
        video._calib_gates["mean_abs"].last_delta = 1.0
        video._calib_gates["coarse"].last_delta = 3.0
        video._calibrate_gate(_hr_frame(_noir_y(index)))
    assert not video._auto_statistic_dual and video._auto_dual_settled
    assert video._calib_pre_scan["winner"] == video._auto_selected_statistic
    assert video._run_report()["autotuner"]["pre_scan"]["fallback_used"] is True


class _TenBitSdrProbeFrame(_RestorationProbeFrame):
    """Packed yuv420p10le 10-bit SDR probe frame whose clone() mirrors Frame.clone().

    W5b contract: ``Frame.clone()`` now carries ``yuv10_input`` (and the explicit intake
    descriptor) so the clone decodes the same packed layout without length sniffing; the
    pre-scan restoration helper keeps setting the tag explicitly for older stubs.
    """

    def __init__(self, y, trace, tag="source"):
        super().__init__(y, trace, tag)
        self.high_bitdepth = True
        self.hdr_mode = False
        self.yuv10_input = True

    def clone(self):
        self.clones += 1
        clone = _TenBitSdrProbeFrame(self.y, self.trace, self.tag)
        clone._bytes = self._bytes
        clone._tensor = None
        clone.yuv10_input = self.yuv10_input
        return clone


def _ten_bit_sdr_luma(frame):
    """Mirror Frame.get_frame_tensor's packed yuv420p10le vs tensor input paths."""
    raw = getattr(frame, "_bytes", None)
    if raw is not None:
        values = np.frombuffer(raw, dtype="<u2")
        if not getattr(frame, "yuv10_input", False):
            raise RuntimeError(
                f"frame_to_tensor: expected {64 * 64 * 3} uint16 values for h*w*3, "
                f"got {len(values)} packed yuv420p10le values")
        return values[:64 * 64].reshape(64, 64).astype(np.float64) * (255.0 / 1023.0)
    return np.asarray(frame._tensor)[0, 0] * 255.0


class _TenBitSdrChainDouble:
    """Model double that fails on packed 10-bit SDR input unless yuv10_input survived clone."""

    def __init__(self, name, trace, *, factor=1.0, hr=False):
        self.name, self.trace, self.factor, self.hr, self.calls = name, trace, factor, hr, 0

    def __call__(self, frame):
        self.calls += 1
        self.trace.append((self.name, getattr(frame, "yuv10_input", False)))
        y = np.clip(_ten_bit_sdr_luma(frame) * self.factor, 0.0, 255.0)
        if self.hr:
            return _hr_frame(y)
        out = _RestorationProbeFrame(y, self.trace, self.name)
        out._bytes = None
        out.yuv10_input = False
        return out


def test_w3_restoration_prescan_carries_yuv10_input_through_probe_clone(
        monkeypatch, fake_torch, capsys):
    """10-bit SDR packed probe frames keep yuv10_input=True into the first restoration model."""
    sanity = _TenBitSdrProbeFrame(_noir_y(0), [])
    assert sanity.clone().yuv10_input is True, "stub mirrors Frame.clone() carrying yuv10_input"
    assert _ten_bit_sdr_luma(sanity.clone()).shape == (64, 64)
    # A frame that genuinely lost the tag still fails instead of reshaping packed bytes as RGB16.
    untagged = sanity.clone()
    untagged.yuv10_input = False
    with pytest.raises(RuntimeError, match="frame_to_tensor"):
        _ten_bit_sdr_luma(untagged)

    clock = iter([10.0, 11.014, 20.0, 20.45])
    video = _prescan_video()
    trace = []
    models = [_TenBitSdrChainDouble("r1", trace, factor=1.25),
              _TenBitSdrChainDouble("r2", trace, factor=1.5)]
    upscale = _TenBitSdrChainDouble("up", trace, hr=True)
    upscale.last_model_ms = 50.0
    video.extraRestorationModels = models
    video.upscaleOption = upscale
    video._calib_model_seconds_per_frame = None
    video._profile = {"frames": 16, "model": 1280.0, "infer": 1280.0}
    video.readBuffer = SimpleNamespace(width=64, height=64, high_bitdepth=True, hdr_mode=False)
    monkeypatch.setattr(RV, "_perf_counter", lambda: next(clock))
    decoded = []

    def decode(position_s, count):
        start = int(round(float(position_s) * video.fps))
        frames = [_TenBitSdrProbeFrame(_noir_y(start + j), trace) for j in range(count)]
        decoded.extend(frames)
        return frames

    monkeypatch.setattr(video, "_decode_probe_frames", decode)
    lr_seen = _record_prescan_lr_gates(video)
    extra_sweeps = []
    video._collect_extra_wide_lr_rows = lambda *a, **kw: extra_sweeps.append(1)

    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is True and info["reason"] == "ok" and info["fallback_used"] is False
    assert info["model_seconds_per_frame"] == pytest.approx(0.45)
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 22
    assert extra_sweeps == []
    assert all(model.calls == 22 for model in models) and upscale.calls == 22
    assert all(frame.yuv10_input is True for frame in decoded)
    assert sum(frame.clones for frame in decoded) == 22
    # The first model in both timing calls sees the cloned raw frame with yuv10_input=True;
    # later models upscale the tensor output (yuv10_input=False), as in the render path.
    assert trace[:6] == [("r1", True), ("r2", False), ("up", False)] * 2
    assert trace[6:] == [("r1", True), ("r2", False), ("lr", "r2"), ("up", False)] * 20
    assert len(lr_seen["mean_abs"]) == len(lr_seen["coarse"]) == 20
    assert all(a is b for a, b in zip(lr_seen["mean_abs"], lr_seen["coarse"]))
    raw_max = max(float(np.asarray(f.y).max()) for f in decoded) / 255.0
    assert max(float(np.asarray(t).max()) for t in lr_seen["mean_abs"]) > raw_max + 0.2
    assert "reason ok" in capsys.readouterr().err
    assert video._run_report()["autotuner"]["pre_scan"] == info


def test_successful_pre_scan_summary_logs_actual_model_frames(monkeypatch, fake_torch, capsys):
    """Certified pre-scan logs the same probe/model-frame counts as the report, once."""
    clock = iter([10.0, 11.014, 20.0, 20.45])
    video, _, _ = _restoration_prescan_video(monkeypatch, clock=clock)
    _record_prescan_lr_gates(video)

    video._run_calibration_pre_scan()
    info = video._calib_pre_scan
    assert info["enabled"] is True and info["reason"] == "ok"
    assert info["model_measure_frames"] == 2
    assert info["probe_frames"] == 20 and info["model_frames_used"] == 22
    assert video.upscaleOption.calls == 22

    summary_lines = [line for line in capsys.readouterr().err.splitlines()
                     if "pre-scan summary" in line]
    assert len(summary_lines) == 1
    assert "enabled True, reason ok" in summary_lines[0]
    assert "probes 20, model frames 22" in summary_lines[0]
    assert video._run_report()["autotuner"]["pre_scan"]["model_frames_used"] == 22


def test_quiet_ffmpeg_reader_suppresses_command_and_termination_stderr_logs(monkeypatch):
    """Probe readers open and SIGTERM one ffmpeg each; quiet=True must keep that out of the log."""
    import io
    import queue
    from backend.rve_backend.io import ffmpeg_read as fr

    emitted = []
    monkeypatch.setattr(fr, "log", emitted.append)
    monkeypatch.setattr(
        fr, "subprocess_popen_without_terminal",
        lambda *a, **k: SimpleNamespace(stdout=None, stderr=None))
    reader = fr.FFmpegRead(
        inputFile="clip.mkv", width=64, height=64, start_time=0, end_time=1,
        borderX=0, borderY=0, hdr_mode=False, high_bitdepth=True,
        input_pixel_format="yuv420p10le", ffmpeg_path="ffmpeg", quiet=True)
    assert emitted == []

    reader._pts_queue = queue.Queue()
    reader._stderr_tail = ["[out#0/image2pipe] Error closing file: Broken pipe",
                           "frame= 6 fps=0.0 q=-0.0 Lsize= 22781KiB",
                           "Exiting normally, received signal 15."]
    reader.readProcess = SimpleNamespace(stderr=io.BytesIO(b""))
    reader._drain_pts()
    assert emitted == []
    assert reader._pts_queue.get_nowait() is None

    loud = object.__new__(fr.FFmpegRead)
    loud._quiet = False
    loud._pts_queue = queue.Queue()
    loud._stderr_tail = ["frame= 6 fps=0.0", "Exiting normally, received signal 15."]
    loud.readProcess = SimpleNamespace(stderr=io.BytesIO(b""))
    loud._drain_pts()
    assert emitted == ["input reader stderr: frame= 6 fps=0.0",
                       "input reader stderr: Exiting normally, received signal 15."]


def test_decode_probe_frames_requests_a_quiet_reader(monkeypatch):
    """Calibration probe decodes are short-lived readers: no command or termination stderr in the log."""
    import backend.rve_backend.io.ffmpeg_read as ffmpeg_read

    captured = {}

    class _StubReader:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def read_frame(self):
            return None

        def close(self):
            pass

    monkeypatch.setattr(ffmpeg_read, "FFmpegRead", _StubReader)
    src = SimpleNamespace(
        inputFile="clip.mkv", width=64, height=64, borderX=0, borderY=0,
        hdr_mode=False, high_bitdepth=True, backend="pytorch", device="cuda",
        gpu_id=0, dtype="float16", color_space=None, color_primaries=None,
        color_transfer=None, color_range=None, input_pixel_format="yuv420p10le",
        ffmpeg_path="ffmpeg", stamp_pts=True)
    video = SimpleNamespace(readBuffer=src, fps=24.0)
    with pytest.raises(RuntimeError, match="decoded 0 of 1 probe frames"):
        RV.Render._decode_probe_frames(video, 0.0, 1)
    assert captured.get("quiet") is True


# --- first-run per-system pre-scan worker benchmark ---------------------------------------------------------------

def _fake_topology(**changes):
    topo = {
        "version": RV._CALIB_PRESCAN_BENCHMARK_VERSION,
        "platform": sys.platform, "os": "posix", "machine": "x86_64",
        "logical_cpus": 6, "affinity_cpus": 6,
        "batch": RV._CALIB_PRESCAN_LR_SCAN_BATCH,
        "batches": RV._CALIB_PRESCAN_LR_SCAN_BATCHES,
        "candidates": list(RV._CALIB_PRESCAN_WORKER_CANDIDATES),
        "default": RV._CALIB_PRESCAN_LR_SCAN_WORKERS,
    }
    topo.update(changes)
    return topo


def _stepping_clock(step=0.001):
    now = [0.0]

    def clock():
        value = now[0]
        now[0] += step
        return value
    return clock


def test_prescan_worker_benchmark_selects_fastest_and_reuses_persisted_cache(tmp_path):
    """First launch benchmarks once, persists the winner under state/, later launch is a cache hit."""
    import json
    path = tmp_path / "state" / RV._CALIB_PRESCAN_BENCHMARK_FILENAME
    topo = _fake_topology()
    calls = []
    timings = {1: 0.90, 2: 0.35, 3: 0.60, 4: 0.80}

    def probe(workers):
        calls.append(workers)
        return timings[workers]

    first = RV._resolve_prescan_worker_count(
        probe=probe, path=str(path), topology=topo, clock=_stepping_clock())
    assert first == 2
    assert calls == list(RV._CALIB_PRESCAN_WORKER_CANDIDATES)
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == RV._CALIB_PRESCAN_BENCHMARK_VERSION
    assert data["key"] == RV._prescan_worker_topology_key(topo)
    assert data["workers"] == 2 and data["topology"] == topo

    def fail_probe(_workers):
        raise AssertionError("cache hit must not re-benchmark")

    second = RV._resolve_prescan_worker_count(
        probe=fail_probe, path=str(path), topology=topo, clock=_stepping_clock())
    assert second == 2
    assert RV._read_prescan_worker_cache(str(path), topo) == 2


def test_prescan_worker_cache_invalidates_on_topology_and_config_change(tmp_path):
    """A different CPU topology, probe config, or schema version re-runs the benchmark."""
    path = str(tmp_path / "state" / RV._CALIB_PRESCAN_BENCHMARK_FILENAME)
    topo = _fake_topology()
    assert RV._write_prescan_worker_cache(2, path, topo) is True
    assert RV._read_prescan_worker_cache(path, topo) == 2
    probe_calls = []

    def probe(workers):
        probe_calls.append(workers)
        return 0.1 if workers == 4 else 1.0

    for changed in (
        _fake_topology(logical_cpus=12),
        _fake_topology(affinity_cpus=4),
        _fake_topology(platform="win32"),
        _fake_topology(batch=RV._CALIB_PRESCAN_LR_SCAN_BATCH + 1),
        _fake_topology(version=RV._CALIB_PRESCAN_BENCHMARK_VERSION + 1),
    ):
        assert RV._read_prescan_worker_cache(path, changed) is None
        assert RV._resolve_prescan_worker_count(
            probe=probe, path=path, topology=changed, clock=_stepping_clock()) == 4
        assert probe_calls
        probe_calls.clear()
        assert RV._write_prescan_worker_cache(4, path, changed) is True


@pytest.mark.parametrize("payload", [
    "{not-json",
    "[]",
    '{"version": 1}',
    '{"version": 999, "key": "k", "workers": 2}',
    '{"version": 1, "key": "wrong", "workers": 2}',
    '{"version": 1, "key": "__KEY__", "workers": true}',
    '{"version": 1, "key": "__KEY__", "workers": 99}',
    '{"version": 1, "key": "__KEY__", "workers": "2"}',
])
def test_prescan_worker_corrupt_or_unknown_cache_falls_back_to_default(tmp_path, payload):
    path = tmp_path / "state" / RV._CALIB_PRESCAN_BENCHMARK_FILENAME
    path.parent.mkdir(parents=True)
    topo = _fake_topology()
    path.write_text(payload.replace("__KEY__", RV._prescan_worker_topology_key(topo)),
                    encoding="utf-8")
    assert RV._read_prescan_worker_cache(str(path), topo) is None
    assert RV._resolve_prescan_worker_count(
        probe=lambda _w: 0.01, path=str(path), topology=topo,
        clock=_stepping_clock()) == RV._CALIB_PRESCAN_LR_SCAN_WORKERS


def test_prescan_worker_benchmark_failure_timeout_and_unsupported_hardware(monkeypatch, tmp_path):
    """No probe winner, timeout, unsupported topology or unwritable cache never raises."""
    topo = _fake_topology()
    path = str(tmp_path / "state" / RV._CALIB_PRESCAN_BENCHMARK_FILENAME)
    default = RV._CALIB_PRESCAN_LR_SCAN_WORKERS

    def broken(_workers):
        raise RuntimeError("probe failed")

    assert RV._benchmark_prescan_workers(broken, clock=_stepping_clock())[0] == default
    assert RV._resolve_prescan_worker_count(
        probe=broken, path=path, topology=topo, clock=_stepping_clock()) == default
    assert RV._resolve_prescan_worker_count(
        probe=lambda _w: None, path=path, topology=topo, clock=_stepping_clock()) == default
    assert RV._resolve_prescan_worker_count(
        probe=broken, path=path, topology=None, clock=_stepping_clock()) == default
    assert RV._read_prescan_worker_cache(path, None) is None
    monkeypatch.setattr(RV.os, "cpu_count", lambda: None)
    assert RV._prescan_worker_topology() is None
    assert RV._write_prescan_worker_cache(default, path) is False

    # Clock steps past the total budget on the first read: zero candidates run, default wins.
    seen = []

    def never(_workers):
        seen.append(_workers)
        return 0.001

    assert RV._benchmark_prescan_workers(
        never, clock=_stepping_clock(10.0))[0] == default
    assert seen == []
    assert RV._resolve_prescan_worker_count(
        probe=never, path=path, topology=topo, clock=_stepping_clock(10.0)) == default

    # Unwritable cache location still keeps the winning worker count in memory.
    blocked_dir = tmp_path / "state" / "no-file"
    blocked_dir.mkdir(parents=True)
    (blocked_dir / "cache.json").mkdir()
    assert RV._resolve_prescan_worker_count(
        probe=lambda w: 0.01 if w == 4 else 1.0, path=blocked_dir / "cache.json",
        topology=topo, clock=_stepping_clock()) == 4


def test_prescan_worker_benchmark_is_bounded_and_cheap(monkeypatch):
    """Candidate set, task count and budget are capped; the default probe never reads the source."""
    assert set(RV._CALIB_PRESCAN_WORKER_CANDIDATES) <= {1, 2, 3, 4}
    assert RV._CALIB_PRESCAN_BENCHMARK_TASKS <= 16
    assert RV._CALIB_PRESCAN_BENCHMARK_PER_CANDIDATE_S <= 1.0
    assert RV._CALIB_PRESCAN_BENCHMARK_TOTAL_BUDGET_S <= 2.0

    seen = []

    def probe(workers):
        seen.append(workers)
        return 0.01

    # Tiny clock steps: all candidates run; equal timings break toward the default (3).
    winner, timings = RV._benchmark_prescan_workers(
        probe, budget_s=1.0, clock=_stepping_clock(0.001))
    assert winner == RV._CALIB_PRESCAN_LR_SCAN_WORKERS
    assert len(seen) == len(RV._CALIB_PRESCAN_WORKER_CANDIDATES)
    assert len(timings) == len(seen)

    # Coarse clock steps: budget cuts the candidate loop short.
    seen.clear()
    RV._benchmark_prescan_workers(probe, budget_s=1.0, clock=_stepping_clock(0.4))
    assert len(seen) < len(RV._CALIB_PRESCAN_WORKER_CANDIDATES)

    # Default probe is pure numpy: no source decode, no ffmpeg, no model loads.
    monkeypatch.setattr(RV.Render, "_decode_probe_frames",
                        lambda *a, **k: pytest.fail("benchmark must not decode the source"))
    elapsed = RV._default_prescan_worker_probe(2, tasks=2)
    assert elapsed is not None and elapsed >= 0.0
    assert RV._prescan_probe_unit(3) > 0.0


def test_prescan_worker_cache_path_uses_resolved_state_dir(tmp_path):
    """The backend derives the cache file only from the frontend's resolved state path."""
    state_file = tmp_path / "state" / RV.GPU_PROFILE_FILENAME
    expected = str(tmp_path / "state" / RV._CALIB_PRESCAN_BENCHMARK_FILENAME)
    assert RV._prescan_worker_cache_path(str(state_file)) == expected
    assert RV._prescan_worker_cache_path(None) is None
    assert RV._prescan_worker_cache_path(str(tmp_path / "cwd" / RV.GPU_PROFILE_FILENAME)) is None
    assert RV._prescan_worker_cache_path(str(tmp_path / "state" / "other.json")) is None


def test_prescan_honors_resolved_worker_count_and_injected_decoder_stays_sequential(
        monkeypatch, fake_torch):
    """Resolved count reaches all parallel stages; a custom decoder never benchmarks or parallelizes."""
    rvb = RV
    video = _prescan_video()
    assert video._prescan_worker_count() == RV._CALIB_PRESCAN_LR_SCAN_WORKERS
    assert video._has_builtin_probe_decoder() is True
    assert video._can_parallel_probe_decode() is True

    pools = []
    real_executor = None

    class _RecordingPool:
        def __init__(self, max_workers=None):
            pools.append(max_workers)
            self._inner = real_executor(max_workers=max_workers)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def map(self, fn, iterable):
            return self._inner.map(fn, iterable)

    import concurrent.futures
    real_executor = concurrent.futures.ThreadPoolExecutor
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _RecordingPool)
    video._calib_prescan_workers = 2
    video._decode_probe_frames = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no decode"))
    assert video._can_parallel_probe_decode() is False

    # Injected decoder: no benchmark resolver is called, sequential path untouched.
    calls = []
    video._calib_prescan_worker_resolver = lambda: calls.append(1) or 4
    video._run_calibration_pre_scan()
    assert calls == []
    assert video._calib_pre_scan["reason"] == "probe_extractor_unavailable"
    assert pools == []

    # Built-in decoder + chosen worker count reaches the LR scan's parallel pool.
    parallel = _prescan_video()
    parallel._calib_prescan_workers = 2
    parallel.readBuffer = SimpleNamespace(width=64, height=64, high_bitdepth=True, hdr_mode=False)
    payload = np.full(64 * 64 * 2, 300, dtype="<u2").tobytes()

    def fake_decode(self, pos, count):
        return [SimpleNamespace(_bytes=payload, get_frame_tensor=lambda: None)
                for _ in range(count)]

    monkeypatch.setattr(RV.Render, "_decode_probe_frames", fake_decode)
    from backend.rve_backend.utils import CalibrationSampling
    monkeypatch.setattr(CalibrationSampling, "assess_calibration_frame",
                        lambda y, prev, config: SimpleNamespace(eligible=True))
    plan, _ = parallel._plan_calibration_pre_scan()
    guided = parallel._lr_guided_probe_plan(plan)
    assert guided is not None
    assert pools and all(value == 2 for value in pools), pools


def test_prescan_benchmark_preserves_calibration_selection_and_resolver_runs_once(
        tmp_path, fake_torch, capsys):
    """Benchmark-selected workers and a cached later launch produce identical calibration reports."""
    path = str(tmp_path / "state" / RV._CALIB_PRESCAN_BENCHMARK_FILENAME)
    topo = _fake_topology()
    probe_calls = []

    def probe(workers):
        probe_calls.append(workers)
        return 0.05 if workers == 2 else 0.5

    def run_once(resolver):
        video = _prescan_video(quality_preset="fast", settle_at=16)
        video._lastRenderedFrame = None
        video._calib_probe_extractor = lambda plan: _probe_bursts(len(plan.bursts), plan.burst_frames)
        for stat, gate in video._calib_gates.items():
            original = gate.is_duplicate

            def counted(frame_tensor, *, force_miss=False, _orig=original, _gate=gate):
                _gate.last_delta = (1.0 if stat == "mean_abs" else 3.0) + 0.01
                _gate.last_guard_rejected = False
                _gate.last_scene_cut = False
                return _orig(frame_tensor, force_miss=force_miss)
            gate.is_duplicate = counted
        video._calib_prescan_worker_resolver = resolver
        video._run_calibration_pre_scan()
        report = video._run_report()["autotuner"]
        return {"pre_scan": report["pre_scan"],
                "sampling": report["calibration_sampling"],
                "selected_statistic": report["selected_statistic"],
                "candidates": report["candidates"]}

    first = run_once(lambda: RV._resolve_prescan_worker_count(
        probe=probe, path=path, topology=topo, clock=_stepping_clock()))
    assert probe_calls == list(RV._CALIB_PRESCAN_WORKER_CANDIDATES)
    assert RV._read_prescan_worker_cache(path, topo) == 2

    def no_benchmark():
        raise AssertionError("cached launch must not re-benchmark")

    second = run_once(lambda: RV._resolve_prescan_worker_count(
        probe=no_benchmark, path=path, topology=topo, clock=_stepping_clock()))
    third = run_once(lambda: 3)
    assert first == second == third
    assert first["pre_scan"]["enabled"] is True
    assert first["pre_scan"]["reason"] == "ok"
    assert first["pre_scan"]["winner"] == first["selected_statistic"]

