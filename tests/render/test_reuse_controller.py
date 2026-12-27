"""The W3 FrameReuseController seam: one gate decision, one cached final picture, unchanged output.

This file freezes the behavior of the top-of-loop decision on the shipped upscale-only path
(``backend/rve_backend/render_video.py``) without a GPU, a model or a video file. Two layers:

* the controller itself - `decide`/`emit`/`remember`/`reset` and the `Render` attribute views on it;
* `_render_loop` driven on a stubbed pipeline (frames, gate, corrector, upscaler, writer, status and
  display channel), where the invariants are counted on the actual queued output:

  - I1: one `is_duplicate` call per source frame (`gate.processed` advances once);
  - I2: `gate.reused` equals the number of payloads actually emitted from cache;
  - I3: queued payloads, `.srcpts` names and display publications are 1:1 with the source frames;
  - I4: every emitted picture carries the source frame's pts and final-stage pipe flags;
  - I5: the corrector seed pair is (last fresh final HR, LR) and `align` uses `gate.last_shift_step`;
  - I6: during calibration no reuse is emitted and both W1 dual candidates see one force-miss;
  - I7: pooled output stays off when a gate exists;
  - I8: `_publish_display` gets the current `source_frame` and the next `.srcpts` ordinal;
  - I9: clean END flushes `_pending`, and a failure leaves the sidecar 1:1 up to that point.

The interpreter here has no torch; `torch`/`cv2` are stubbed around the import exactly as
`test_reuse_shipped_truth.py` does and removed afterwards.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
RENDER_VIDEO = _ROOT / "backend" / "rve_backend" / "render_video.py"

_stubbed = []
for _name in ("torch", "cv2"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
        _stubbed.append(_name)

RV = pytest.importorskip("backend.rve_backend.render_video")

for _name in _stubbed:
    sys.modules.pop(_name, None)
sys.modules.pop("backend.rve_backend.render_video", None)


# --- pure stand-ins --------------------------------------------------------------------------------

class _Tensor:
    def __init__(self, tag, shape=(1, 3, 8, 8)):
        self.tag = tag
        self.shape = shape


class _Frame:
    """A minimal final pipe-format Frame: bytes, tensor, pts and the flags `_reuse_frame` copies."""

    def __init__(self, pts, tag, *, tensor=None, payload=None, origin="fresh"):
        self.pts = pts
        self.tag = tag
        self._tensor = tensor
        self._payload = payload if payload is not None else f"bytes:{tag}".encode()
        self.origin = origin
        self.backend = "pytorch"
        self.width, self.height = 16, 8
        self.device, self.gpu_id = "cuda", 0
        self.hdr_mode = False
        self.dtype = "float16"
        self.high_bitdepth = False
        self.yuv10_output = True
        self.yuv10_matrix = "bt709"
        self.yuv10_format = "yuv420p10le"
        self.yuv8_output = False
        self.carry_source = None
        self.stored_tensor = None
        self.conversions = 0

    def get_frame_tensor(self, clear_cache=False):
        self.conversions += 1
        return self._tensor

    def get_frame_bytes(self):
        return self._payload

    def carry_identity_from(self, other):
        self.carry_source = other.tag

    def set_frame_tensor(self, tensor, sync=True):
        self.stored_tensor = tensor


class _PipeFrame(_Frame):
    """Stand-in for `utils.frame.Frame` constructed by `Render._reuse_frame`."""

    def __init__(self, backend, width, height, *, device=None, gpu_id=None,
                 hdr_mode=False, dtype=None, high_bitdepth=False, **kwargs):
        super().__init__(None, "emitted", origin="reuse")
        self.backend, self.width, self.height = backend, width, height
        self.device, self.gpu_id = device, gpu_id
        self.hdr_mode, self.dtype, self.high_bitdepth = hdr_mode, dtype, high_bitdepth


@pytest.fixture(autouse=True)
def _pipe_frame(monkeypatch):
    """No torch here: let `_reuse_frame` build its output picture with our recording Frame."""
    import backend.rve_backend.utils.frame as frame_mod
    monkeypatch.setattr(frame_mod, "Frame", _PipeFrame)


class _Gate:
    """A deterministic gate with the real `ReferenceFrameGate` counter/shift surface."""

    def __init__(self, verdicts, *, shift_step=(0.0, 0.0), statistic="mean_abs"):
        self.verdicts = list(verdicts)
        self.statistic = statistic
        self.threshold = 5.0
        self.max_chain = 4
        self.last_shift_step = shift_step
        self.last_delta = 1.0
        self.last_scene_cut = False
        self.last_guard_rejected = False
        self.processed = 0
        self.reused = 0
        self.resets = 0
        self.calls = []

    def is_duplicate(self, frame_tensor, *, force_miss=False):
        self.calls.append((frame_tensor.tag, force_miss))
        reuse = False if force_miss else bool(self.verdicts[self.processed % len(self.verdicts)])
        self.processed += 1
        if reuse:
            self.reused += 1
            self.last_shift_step = (1.0, 0.0)
        return reuse

    def reset(self):
        self.resets += 1
        self.last_shift_step = (0.0, 0.0)

    def progress(self):
        return f"{self.reused}/{self.processed}"


class _Corrector:
    def __init__(self, *, seed_ok=True):
        self.seed_ok = seed_ok
        self.payload_matrix = "bt709"
        self.seeds = []
        self.aligns = []
        self.corrects = []
        self.resets = 0

    def seed(self, seed_hr, lr_tensor):
        self.seeds.append((seed_hr.tag, lr_tensor.tag, self.payload_matrix))
        return self.seed_ok

    def align(self, dx, dy):
        self.aligns.append((dx, dy))
        return True

    def correct(self, lr_tensor):
        self.corrects.append(lr_tensor.tag)
        return _Tensor(f"corrected:{lr_tensor.tag}")

    def reset(self):
        self.resets += 1


class _Upscale:
    def __init__(self, *, pending=(), on_call=None):
        self.calls = []
        self.pending = list(pending)
        self.flushed = 0
        self.stream = None
        self.on_call = on_call

    def __call__(self, frame):
        self.calls.append(frame.tag)
        if self.on_call is not None:
            self.on_call(frame.tag)
        return _Frame(frame.pts, f"hr:{frame.tag}", tensor=_Tensor(f"hr:{frame.tag}"))

    def flush(self):
        self.flushed += 1
        out = list(self.pending)
        self.pending = []
        return out


class _Recorder:
    def __init__(self):
        self.calls = []

    def set(self, **changes):
        self.calls.append(dict(changes))
        return len(self.calls)

    def put(self, item):
        self.calls.append(item)


class _Info:
    totalOutputFrames = 100

    def get_is_paused(self):
        return False

    def setFramesRendered(self, n):
        pass

    def stopWriting(self):
        self.stopped = True

    def remaining_seconds(self, n):
        return 0.0

    def elapsed_seconds(self):
        return 1.0


def _bare_render(*, gate=None, corrector=None, frames=(), upscale=None, verdicts=()):
    """A `Render` object with only the attributes `_render_loop` and the controller read."""
    video = object.__new__(RV.Render)
    video.extraRestorationModels = []
    video.interpolateModel = None
    video.upscaleModel = "stub-model"
    video.temporalReuseWarp = True
    video.temporalReuseCorrection = True
    video.temporalReuseThreshold = 5.0
    video.temporalReuseMaxChain = 4
    video.temporalReuseStatistic = "mean_abs"
    video._reuse_statistic_effective = "mean_abs"
    video.autoTuner = None
    video._auto_statistic_dual = False
    video._calib_gates = {}
    video._source_has_gaps = False
    video.pooled_output = False
    video._prev_payload_event = None
    video._last_payload = None
    video._last_source_pts = None
    video._out_src_pts = []
    video._names_handle = None
    video._names_path = None
    video.srcptsPath = ""
    video.outputFile = ""
    video.stamped_frames = True
    video.fps = 24.0
    video.ceilInterpolateFactor = 1
    video.override_upscale_scale = 0
    video.displayEvery = 1
    video.displayCounter = 0
    video._displayCounter = 0
    video.displayChannel = None
    video.displayStager = None
    video.displayBox = None
    video._progress = SimpleNamespace(allow=lambda: False)
    video._phases = SimpleNamespace(first=lambda key: True)
    video.informationHandler = _Info()
    video.statusChannel = _Recorder()
    video.writeBuffer = SimpleNamespace(writeQueue=_Recorder(), outputFile="")
    video.outputs = []
    video.displays = []
    video.calibrations = []
    video.takes = list(frames)
    video._take_frame = lambda: video.takes.pop(0) if video.takes else None
    video._publish_display = lambda frame, time_s=None, source_frame=None, original_index=None: (
        video.displays.append((frame, time_s, source_frame, original_index)))
    video._note_written_pts = lambda value: video._out_src_pts.append(value)
    video._calibrate_gate = lambda frame, lr_tensor=None: video.calibrations.append(frame.tag)
    video.upscaleOption = upscale if upscale is not None else _Upscale()
    if gate is not None:
        video._reuseController = RV.FrameReuseController(gate, corrector, render=video)
    else:
        video._reuseController = None
    return video


def _sources(n, *, start_pts=0.0):
    return [_Frame(start_pts + i / 24.0, f"src{i}", tensor=_Tensor(f"lr{i}")) for i in range(n)]


def _run(video):
    return video._render_loop()


# --- the controller's own contract ----------------------------------------------------------------

def test_decide_observes_each_source_frame_once_and_downgrades_an_unemittable_reuse():
    gate = _Gate([True, True, False])
    controller = RV.FrameReuseController(gate, _Corrector())
    lr = _Tensor("lr")

    assert controller.decide(None, lr) is False, "no cached final picture yet"
    assert gate.reused == 0, "a decision that cannot emit must not be counted"
    assert [c for c, _ in gate.calls] == ["lr"]

    controller.remember_cache(_Frame(0.0, "hr0"))
    assert controller.decide(None, lr) is True
    assert gate.processed == 2 and gate.reused == 1
    assert controller.decide(None, lr) is False
    assert gate.processed == 3 and gate.reused == 1
    assert len(gate.calls) == 3


def test_decide_calibration_feeds_every_dual_gate_once_with_force_miss():
    mean_gate, coarse_gate = _Gate([True]), _Gate([True], statistic="coarse")
    controller = RV.FrameReuseController(mean_gate)
    dual = {"mean_abs": mean_gate, "coarse": coarse_gate}
    lr = _Tensor("lr")

    assert controller.decide(None, lr, calibrating=True, dual_gates=dual) is False
    assert mean_gate.calls == [("lr", True)] and coarse_gate.calls == [("lr", True)]
    assert mean_gate.reused == coarse_gate.reused == 0
    assert controller.last_decision is False


def test_remember_caches_final_frame_and_seeds_the_corrector_pair():
    video = _bare_render(gate=_Gate([False]), corrector=_Corrector())
    controller = video._reuseController
    lr = _Tensor("lr7")
    final = _Frame(0.25, "hr7", tensor=_Tensor("hr7"), payload=b"payload7")
    final.yuv10_matrix = "bt2020"

    assert controller.remember(final, lr) is True
    assert controller.cached_final is final and controller.can_emit
    assert controller.remembers == 1
    assert controller.corrector.seeds == [("hr7", "lr7", "bt2020")]
    assert video._lastRenderedFrame is final
    assert video.temporalCorrection is controller.corrector


def test_remember_returns_false_when_the_seed_pair_is_refused_but_keeps_the_cache():
    corrector = _Corrector(seed_ok=False)
    controller = RV.FrameReuseController(_Gate([False]), corrector)
    final = _Frame(0.0, "hr", tensor=_Tensor("hr"))

    assert controller.remember(final, _Tensor("lr")) is False
    assert controller.cached_final is final


def test_emit_applies_shift_and_correction_and_names_the_picture_by_source_pts():
    gate = _Gate([True], shift_step=(1.5, -0.5))
    corrector = _Corrector()
    render = _bare_render(gate=gate, corrector=corrector)
    controller = render._reuseController
    cached = _Frame(0.0, "cached", tensor=_Tensor("hr"), payload=b"cached-bytes")
    controller.remember_cache(cached)
    source = _Frame(0.75, "source", tensor=_Tensor("lr"))

    emitted = controller.emit(source, source._tensor)

    assert controller.emitted == 1
    assert corrector.aligns == [(1.5, -0.5)]
    assert corrector.corrects == ["lr"]
    assert emitted.pts == 0.75, "the cached picture stands for the SOURCE moment"
    assert emitted.carry_source == "cached"
    assert emitted.stored_tensor.tag == "corrected:lr"
    assert emitted.yuv10_output is cached.yuv10_output
    assert emitted.yuv10_matrix == cached.yuv10_matrix
    assert emitted.yuv10_format == cached.yuv10_format
    assert emitted.yuv8_output == cached.yuv8_output


def test_emit_with_no_cache_returns_none_without_counting():
    controller = RV.FrameReuseController(_Gate([True]))
    assert controller.emit(_Frame(0.0, "src"), _Tensor("lr")) is None
    assert controller.emitted == 0


def test_reset_drops_gate_history_corrector_pair_and_cache():
    gate, corrector = _Gate([True]), _Corrector()
    controller = RV.FrameReuseController(gate, corrector)
    hr = _Frame(0.0, "hr", tensor=_Tensor("hr"))
    controller.remember_cache(hr)
    controller.remember(hr, _Tensor("lr"))
    controller.last_decision = True

    controller.reset()

    assert gate.resets == 1 and corrector.resets == 1
    assert controller.cached_final is None and controller.can_emit is False
    assert controller.last_decision is False


def test_render_attributes_are_views_on_the_controller_including_w1_statistic_switch():
    gate, winner, corrector = _Gate([False]), _Gate([False], statistic="coarse"), _Corrector()
    video = _bare_render(gate=gate, corrector=corrector)
    controller = video._reuseController

    assert video.temporalReuse is gate
    assert video.temporalCorrection is corrector
    video.temporalReuse = winner                       # W1 _calibrate_dual switch
    assert controller.gate is winner
    video.temporalCorrection = None                    # W1 "reuse OFF" under best
    assert controller.corrector is None
    video._lastRenderedFrame = _Frame(0.0, "final")
    assert controller.cached_final is video._lastRenderedFrame
    assert controller.decide(None, _Tensor("lr")) is False


# --- the stubbed `_render_loop`: invariants I1-I9 -----------------------------------------------

def test_shipped_upscale_only_loop_keeps_one_decision_one_cache_and_identical_output_counts():
    n = 8
    verdicts = [False, False, True, True, False, True, False, True]
    gate, corrector = _Gate(verdicts), _Corrector()
    upscale = _Upscale()
    video = _bare_render(gate=gate, corrector=corrector, frames=_sources(n), upscale=upscale)
    controller = video._reuseController
    # A cache from a prior segment would be stale here; the real loop starts with none.
    assert controller.cached_final is None

    rendered = _run(video)

    expected_reuses = 0
    expected_fresh_tags = []
    has_cache = False
    for i, verdict in enumerate(verdicts):
        if verdict and has_cache:
            expected_reuses += 1
        else:
            expected_fresh_tags.append(f"src{i}")
        has_cache = True
    expected_fresh = len(expected_fresh_tags)
    assert rendered == n
    assert len(video.writeBuffer.writeQueue.calls) == n        # I3: one payload per source frame
    assert video._out_src_pts == [i / 24.0 for i in range(n)]
    assert len(video.statusChannel.calls) >= n
    status = [c for c in video.statusChannel.calls if "processed" in c][-1]
    assert status["processed"] == n
    assert status["reused"] == expected_reuses
    assert status["frames_rendered"] == n

    # I1: one is_duplicate per source frame, and `decide` runs before upscale
    assert gate.processed == n and len(gate.calls) == n
    assert all(not force_miss for _, force_miss in gate.calls)
    assert [tag for tag, _ in gate.calls] == [f"lr{i}" for i in range(n)]
    assert upscale.calls == expected_fresh_tags
    assert upscale.flushed == 1

    # I2: gate.reused == emitted cached pictures == controller.emitted
    assert gate.reused == expected_reuses == controller.emitted == len(corrector.corrects)
    assert sum(1 for f in video.displays if f[0].origin == "reuse") == expected_reuses

    # I4: emitted pictures carry the source frame's pts and final-stage pipe flags
    for frame, _time_s, source, _index in video.displays:
        assert frame.pts == source.pts
        assert frame.yuv10_output is True and frame.yuv10_format == "yuv420p10le"
        assert frame.yuv10_matrix == "bt709"

    # I5: seed pairs are (last fresh HR, its LR), and align uses the gate's last_shift_step
    assert len(corrector.seeds) == expected_fresh
    assert controller.cached_final is not None
    assert controller.cached_final.tag.startswith("hr:")
    assert corrector.aligns == [(1.0, 0.0)] * expected_reuses

    # I8: one display publication per source frame, paired with the current source and next .srcpts ordinal
    assert len(video.displays) == n
    for index, (frame, time_s, source, original_index) in enumerate(video.displays):
        assert source.tag == f"src{index}"
        assert original_index == index
        assert time_s == pytest.approx(index / 24.0)


def test_calibration_forces_full_renders_and_advances_both_w1_candidates():
    mean_gate, coarse_gate = _Gate([True]), _Gate([True], statistic="coarse")
    corrector = _Corrector()
    upscale = _Upscale()
    video = _bare_render(gate=mean_gate, corrector=corrector, frames=_sources(4), upscale=upscale)
    video._auto_statistic_dual = True
    video._calib_gates = {"mean_abs": mean_gate, "coarse": coarse_gate}
    video.autoTuner = SimpleNamespace(ready=False)

    rendered = _run(video)

    assert rendered == 4
    assert upscale.calls == ["src0", "src1", "src2", "src3"]
    assert video._reuseController.emitted == 0
    assert mean_gate.reused == coarse_gate.reused == 0
    assert mean_gate.calls == [("lr0", True), ("lr1", True), ("lr2", True), ("lr3", True)]
    assert coarse_gate.calls == [("lr0", True), ("lr1", True), ("lr2", True), ("lr3", True)]
    assert len(video.calibrations) == 4


def test_end_flushes_pending_upscale_output_and_keeps_pts_1_to_1():
    pending = _Frame(0.9, "pending", tensor=_Tensor("hr:pending"))
    upscale = _Upscale(pending=[pending])
    video = _bare_render(gate=_Gate([False]), corrector=_Corrector(),
                         frames=_sources(2), upscale=upscale)

    rendered = _run(video)

    assert upscale.flushed == 1
    assert rendered == 3
    assert len(video.writeBuffer.writeQueue.calls) == 3
    assert len(video._out_src_pts) == 3
    assert video.writeBuffer.writeQueue.calls[-1] == pending.get_frame_bytes()
    assert video.informationHandler.stopped is True


def test_a_failure_inside_the_model_leaves_the_sidecar_1_to_1_up_to_the_failure():
    class _FailingUpscale(_Upscale):
        def __call__(self, frame):
            self.calls.append(frame.tag)
            if frame.tag == "src1":
                raise RuntimeError("model failed")
            return _Frame(frame.pts, f"hr:{frame.tag}", tensor=_Tensor(f"hr:{frame.tag}"))

    video = _bare_render(gate=_Gate([False, False]), corrector=_Corrector(),
                         frames=_sources(3), upscale=_FailingUpscale())
    with pytest.raises(RuntimeError, match="model failed"):
        _run(video)

    assert len(video.writeBuffer.writeQueue.calls) == 1
    assert len(video._out_src_pts) == 1
    assert video._reuseController.cached_final.tag == "hr:src0"


def test_restoration_present_keeps_gate_after_restoration_and_one_decision_per_frame():
    """A gated config with extra restoration keeps the pre-W3 LR domain and stage order."""
    order = []
    gate, corrector = _Gate([False, False, True]), _Corrector()
    upscale = _Upscale(on_call=lambda tag: order.append(("upscale", tag)))
    video = _bare_render(gate=gate, corrector=corrector, frames=_sources(3), upscale=upscale)
    video.extraRestorationModels = [
        lambda frame: (order.append(("restore", frame.tag)),
                       _Frame(frame.pts, f"restored:{frame.tag}", tensor=_Tensor(f"lr:{frame.tag}")))[1]
    ]
    orig_is_duplicate = gate.is_duplicate

    def counted(tensor, *, force_miss=False):
        order.append(("gate", tensor.tag))
        return orig_is_duplicate(tensor, force_miss=force_miss)
    gate.is_duplicate = counted

    assert _run(video) == 3

    assert gate.processed == 3 and len(gate.calls) == 3
    assert order[:6] == [
        ("restore", "src0"), ("gate", "lr:src0"), ("upscale", "restored:src0"),
        ("restore", "src1"), ("gate", "lr:src1"), ("upscale", "restored:src1"),
    ]
    assert gate.reused == 1
    assert video._reuseController.emitted == 0  # the legacy tail's `_reuse_picture` emits


def test_interpolation_path_is_not_touched_by_the_controller():
    """No gate on the interpolation path: the loop keeps the full F-frame fan-out plus base picture."""
    frames = [_Frame(0.0, "src0", tensor=_Tensor("lr0"))]
    video = _bare_render(gate=None, frames=frames, upscale=_Upscale())
    video.interpolateModel = "rife"
    video.ceilInterpolateFactor = 2
    video.extraRestorationModels = []
    video.sceneDetect = SimpleNamespace(detect=lambda frame: "no-transition")
    video.interpolateOption = lambda img1, transition: [_Frame(img1.pts, "interp0", tensor=_Tensor("i0"))]

    assert _run(video) == 2

    assert len(video.writeBuffer.writeQueue.calls) == 2
    assert len(video.displays) == 1
    assert video.displays[0][2].tag == "src0"


# --- I7 & static pins ----------------------------------------------------------------------------

def test_pooled_output_stays_off_whenever_a_controller_has_a_gate():
    """The constructor's pooled-output expression still reads `temporalReuse` (now a view)."""
    source = RENDER_VIDEO.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assigns = [node for node in ast.walk(tree)
               if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Attribute) and t.attr == "pooled_output" for t in node.targets)]
    assert assigns, "the pooled_output assignment must stay in the constructor"
    assert any("temporalReuse" in ast.unparse(node) and "not getattr" in ast.unparse(node)
               for node in assigns)

    video = _bare_render(gate=_Gate([False]))
    wants_ring = True
    pooled = (wants_ring and not video.temporalReuse and video._source_has_gaps is False)
    assert pooled is False


def test_top_decision_sits_before_restoration_upscale_and_the_seed_block_stays_in_the_loop():
    """Structural pin for the W3 seam plus the frozen AST shape of the corrector seed."""
    tree = ast.parse(RENDER_VIDEO.read_text(encoding="utf-8"))
    loop = [node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_render_loop"]
    assert len(loop) == 1
    loop = loop[0]
    decide_calls = [node for node in ast.walk(loop)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "decide"]
    assert len(decide_calls) == 1
    emit_calls = [node for node in ast.walk(loop)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "emit"]
    assert len(emit_calls) == 1
    assert decide_calls[0].lineno < emit_calls[0].lineno
    restore = [node.lineno for node in ast.walk(loop)
               if isinstance(node, ast.For)
               and isinstance(node.target, ast.Name) and node.target.id == "extraRestoration"]
    assert restore and decide_calls[0].lineno < restore[0]
    seed_calls = [node for node in ast.walk(loop)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "seed"]
    assert len(seed_calls) == 1, "the frozen seed() pin stays in _render_loop"


def test_rendering_phase_and_log_wait_until_after_calibration_pre_scan(monkeypatch):
    """Probe readers/pre-scan are preparation, not rendering: the slot/log/clock switch only after they settle."""
    video = _bare_render()
    events = []

    class _Status:
        def set(self, **changes):
            events.append(("status", changes.get("phase")))
            return len(events)

    class _Info:
        totalOutputFrames = 100

        def get_is_paused(self):
            return False

        def setFramesRendered(self, frames_rendered):
            pass

        def stopWriting(self):
            pass

        def begin_rendering(self):
            events.append(("begin_rendering",))

        def remaining_seconds(self, frames_rendered):
            return -1.0

    video.statusChannel = _Status()
    video.informationHandler = _Info()
    video._auto_statistic_dual = True
    video._calib_pre_scan_tried = False

    def pre_scan():
        events.append(("pre_scan",))

    video._run_calibration_pre_scan = pre_scan
    monkeypatch.setattr(RV, "log", lambda message, *a, **k: events.append(("log", message)))

    assert video._render_loop() == 0

    marker = events.index(("pre_scan",))
    assert ("status", RV.PHASE_RENDERING) not in events[:marker + 1]
    assert ("log", "Rendering") not in events[:marker + 1]
    assert ("status", RV.PHASE_RENDERING) in events[marker + 1:]
    assert ("log", "Rendering") in events[marker + 1:]
    # The FPS/ETA clock starts only after pre-scan, right before the Rendering slot/log.
    assert events.index(("begin_rendering",)) > marker
    assert events.index(("begin_rendering",)) < events.index(("status", RV.PHASE_RENDERING))
    assert events.index(("status", RV.PHASE_RENDERING)) < events.index(("log", "Rendering"))
