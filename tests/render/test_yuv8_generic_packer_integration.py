r"""Generic 8-bit yuv420p packer integration across Frame, pipe selection and the writer.

Torch-free contract (runs on the torch-less worker interpreter with NumPy only):

* \`Frame\` packs RGB \`_bytes\`/\`_np\` through \`Yuv420pPacker.pack_rgb24_to_yuv420p\` with
  \`YuvMatrices.luma_coefficients(frame.yuv8_matrix)\`, matching the packer reference for
  bt709/bt601/bt2020 and their canonical aliases, preserving RGB for preview/np reads;
* \`ensure_pipe_output_frame\` marks bytes/numpy-only frames for a \`yuv420p\` pipe without
  forcing \`get_frame_tensor()\` (no torch import needed);
* \`resolve_pipe_pixel_format\` selects yuv420p for no-torch/non-pytorch backends and the
  override-resize path, while preserving the \`RVE_YUV8=0\`, \`RVE_PIPE\` and unsupported-matrix
  refusals with named logs;
* the packer/writer invariant holds for every combination: yuv420p is emitted iff the writer
  is told to read yuv420p.
"""
from __future__ import annotations

import io
import os
import sys
import types

import pytest

np = pytest.importorskip("numpy")

from backend.rve_backend.io import ffmpeg_write as FB  # noqa: E402
from backend.rve_backend.utils import frame as frame_module  # noqa: E402
from backend.rve_backend.utils.Yuv420pPacker import pack_rgb24_to_yuv420p  # noqa: E402
from backend.rve_backend.utils.YuvMatrices import luma_coefficients  # noqa: E402


def _frame(width: int, height: int):
    return frame_module.Frame(
        backend="onnx", width=width, height=height, device="cpu", gpu_id=0,
        hdr_mode=False, dtype="float32",
    )


def _rgb(width: int, height: int) -> bytes:
    pattern = (np.arange(height * width * 3, dtype=np.int64) * 37 + 11) % 256
    return pattern.astype(np.uint8).tobytes()


def _rgb_array(width: int, height: int):
    return np.frombuffer(_rgb(width, height), dtype=np.uint8).reshape(height, width, 3).copy()


# ---------------------------------------------------------------------------------------------
# Frame generic 8-bit packing
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("matrix", [
    "bt709", "BT.709", "bt601", "smpte170m", "bt470bg", "bt2020", "bt2020nc", "bt2020c",
])
@pytest.mark.parametrize("width,height", [(8, 6), (7, 5), (1, 1), (3, 4)])
def test_frame_bytes_generic_packing_matches_packer_reference(matrix, width, height):
    raw = _rgb(width, height)
    frame = _frame(width, height)
    frame.set_frame_bytes(raw)
    frame.yuv8_output = True
    frame.yuv8_matrix = matrix

    expected = pack_rgb24_to_yuv420p(raw, width, height, coeffs=luma_coefficients(matrix))
    got = frame.get_frame_bytes()

    assert isinstance(got, bytes)
    assert got == expected
    assert frame.get_frame_bytes() is got, "the packed payload is cached per frame"
    assert frame._bytes == raw, "RGB bytes stay readable for preview/reuse"
    np.testing.assert_array_equal(
        frame.get_frame_np(), np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3))


@pytest.mark.parametrize("matrix", ["bt709", "bt601", "bt2020"])
def test_frame_numpy_generic_packing_matches_packer_reference(matrix):
    width, height = 6, 5
    arr = _rgb_array(width, height)
    frame = _frame(width, height)
    frame.set_frame_np(arr)
    frame.yuv8_output = True
    frame.yuv8_matrix = matrix

    expected = pack_rgb24_to_yuv420p(arr, width, height, coeffs=luma_coefficients(matrix))
    got = frame.get_frame_bytes()

    assert isinstance(got, bytes) and got == expected
    assert frame._bytes is None, "numpy packing returns bytes without replacing the RGB image"
    np.testing.assert_array_equal(frame.get_frame_np(), arr)


def test_frame_generic_packing_needs_no_torch(monkeypatch):
    monkeypatch.setattr(frame_module, "_torch", None)
    monkeypatch.setattr(frame_module, "_torch_utils", None)
    width, height = 4, 3
    raw = _rgb(width, height)
    frame = _frame(width, height)
    frame.set_frame_bytes(raw)
    frame.yuv8_output = True
    frame.yuv8_matrix = "bt2020"
    assert frame.get_frame_bytes() == pack_rgb24_to_yuv420p(
        raw, width, height, coeffs=luma_coefficients("bt2020"))


@pytest.mark.parametrize("source", ["bytes", "numpy"])
def test_frame_convert_payload_packs_into_host_dest(source):
    width, height = 4, 3
    raw = _rgb(width, height)
    frame = _frame(width, height)
    if source == "bytes":
        frame.set_frame_bytes(raw)
    else:
        frame.set_frame_np(_rgb_array(width, height))
    frame.yuv8_output = True
    frame.yuv8_matrix = "bt601"
    expected = pack_rgb24_to_yuv420p(raw, width, height, coeffs=luma_coefficients("bt601"))

    dest = bytearray(len(expected))
    got = frame._convert_payload(dest)
    assert got == expected and bytes(dest) == expected

    dest_np = np.empty(len(expected), dtype=np.uint8)
    got_np = frame._convert_payload(dest_np)
    assert got_np == expected and dest_np.tobytes() == expected


def test_frame_clone_copies_yuv8_matrix_and_packs_generically():
    width, height = 5, 4
    raw = _rgb(width, height)
    frame = _frame(width, height)
    frame.set_frame_bytes(raw)
    frame.yuv8_output = True
    frame.yuv8_matrix = "smpte170m"
    expected = pack_rgb24_to_yuv420p(raw, width, height, coeffs=luma_coefficients("bt601"))

    clone = frame.clone()

    assert clone.yuv8_output is True
    assert clone.yuv8_matrix == "smpte170m"
    assert clone.get_frame_bytes() == expected


def test_frame_generic_packing_validates_geometry_and_matrix():
    frame = _frame(4, 3)
    frame.set_frame_bytes(b"\x00" * (4 * 3 * 3 - 1))
    frame.yuv8_output = True
    with pytest.raises(ValueError, match="declared 4x3 RGB24"):
        frame.get_frame_bytes()

    bad_matrix = _frame(4, 3)
    bad_matrix.set_frame_bytes(b"\x00" * (4 * 3 * 3))
    bad_matrix.yuv8_output = True
    bad_matrix.yuv8_matrix = "darwin"
    with pytest.raises(ValueError, match="unsupported luma matrix"):
        bad_matrix.get_frame_bytes()


# ---------------------------------------------------------------------------------------------
# ensure_pipe_output_frame: mark bytes/numpy-only frames without tensor boxing
# ---------------------------------------------------------------------------------------------


class _StubFrame:
    def __init__(self, *, np_payload=None, bytes_payload=None):
        self._np = np_payload
        self._bytes = bytes_payload
        self.tensor_reads = 0
        self.tensor_sets = 0

    def get_frame_tensor(self):
        self.tensor_reads += 1
        raise AssertionError("ensure_pipe_output_frame must not box a bytes/numpy-only frame")

    def set_frame_tensor(self, tensor):
        self.tensor_sets += 1


@pytest.mark.parametrize("stub", [
    _StubFrame(bytes_payload=b"rgb"),
    _StubFrame(np_payload=np.zeros((2, 2, 3), dtype=np.uint8)),
])
def test_ensure_marks_payload_frames_without_get_frame_tensor(stub, monkeypatch):
    monkeypatch.delenv("RVE_PIPE", raising=False)
    out = FB.ensure_pipe_output_frame(stub, False, "yuv420p", yuv8_matrix="smpte170m")
    assert out is stub
    assert stub.yuv8_output is True and stub.yuv8_matrix == "bt601"
    assert stub.tensor_reads == 0 and stub.tensor_sets == 0


def test_ensure_marks_real_frame_and_packer_emits_yuv420p(monkeypatch):
    monkeypatch.delenv("RVE_PIPE", raising=False)
    width, height = 4, 3
    raw = _rgb(width, height)
    frame = _frame(width, height)
    frame.set_frame_bytes(raw)
    FB.ensure_pipe_output_frame(frame, False, "yuv420p", yuv8_matrix="bt2020nc")
    assert frame.yuv8_output is True and frame.yuv8_matrix == "bt2020"
    assert frame.get_frame_bytes() == pack_rgb24_to_yuv420p(
        raw, width, height, coeffs=luma_coefficients("bt2020"))


# ---------------------------------------------------------------------------------------------
# resolve_pipe_pixel_format: matrix table over all backends and paths
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("declared,canonical", [
    (None, "bt709"), ("", "bt709"), ("bt709", "bt709"),
    ("bt601", "bt601"), ("smpte170m", "bt601"), ("bt470bg", "bt601"),
    ("bt2020", "bt2020"), ("bt2020nc", "bt2020"), ("bt2020c", "bt2020"),
])
@pytest.mark.parametrize("backend,torch_stage,override", [
    ("pytorch", True, False),
    ("pytorch", False, False),
    ("tensorrt", True, False),
    ("ncnn", False, False),
    ("ncnn", True, False),
    ("onnx", False, False),
    ("directml", True, False),
    ("pytorch", True, True),
    ("pytorch", False, True),
    ("ncnn", True, True),
])
def test_resolve_selects_yuv420p_for_every_packable_path(
        declared, canonical, backend, torch_stage, override, monkeypatch):
    lines = []
    monkeypatch.setattr(FB, "log", lines.append)
    got = FB.resolve_pipe_pixel_format(
        False, backend=backend, torch_stage=torch_stage,
        override_upscale_scale=override, declared_color_space=declared,
        encoder_tag="x265_nvenc", env={})
    assert got == "yuv420p"
    assert any("packing yuv420p" in line and f"matrix {canonical}" in line for line in lines), lines
    if override:
        assert any("override_upscale_scale" in line for line in lines), lines
    if not (backend in ("pytorch", "tensorrt") and torch_stage):
        assert any("generic NumPy packer" in line for line in lines), lines


@pytest.mark.parametrize("kwargs,needle", [
    (dict(env={"RVE_YUV8": "0"}), "RVE_YUV8=0"),
    (dict(env={}, declared_color_space="unknown"), "unsupported matrix"),
    (dict(env={}, yuv8_matrix="darwin"), "unsupported yuv8_matrix"),
    (dict(env={}, payload_exists=False), "no frame payload"),
])
def test_resolve_refusals_stay_rgb24_with_named_log(kwargs, needle, monkeypatch):
    lines = []
    monkeypatch.setattr(FB, "log", lines.append)
    common = dict(high_bitdepth=False, backend="pytorch", torch_stage=True,
                  override_upscale_scale=True, declared_color_space="bt709", env={})
    common.update(kwargs)
    got = FB.resolve_pipe_pixel_format(**common)
    assert got == "rgb24"
    assert any("NOT packing yuv420p" in line and needle in line for line in lines), lines


def test_resolve_keeps_10bit_formats_unchanged():
    assert FB.resolve_pipe_pixel_format(
        True, backend="onnx", torch_stage=False, override_upscale_scale=True, env={}) == "yuv420p10le"
    assert FB.resolve_pipe_pixel_format(
        True, backend="pytorch", torch_stage=True, encoder_tag="x265_nvenc",
        env={"RVE_P010": "1"}) == "p010le"


# ---------------------------------------------------------------------------------------------
# packer emits yuv420p iff the writer reads yuv420p
# ---------------------------------------------------------------------------------------------


def _writer_for(pipe: str, high_bitdepth: bool = False):
    writer = FB.FFmpegWrite.__new__(FB.FFmpegWrite)
    writer.high_bitdepth = high_bitdepth
    writer.pipe_input_pixel_format = pipe
    writer.ffmpeg_log = io.StringIO()
    return writer


@pytest.mark.parametrize("backend,torch_stage", [
    ("pytorch", True), ("pytorch", False), ("tensorrt", True), ("ncnn", False),
    ("ncnn", True), ("onnx", False), ("onnx", True), ("directml", True),
])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("declared", ["bt709", "bt601", "bt2020", "unknown"])
@pytest.mark.parametrize("yuv8_env", ["1", "0"])
def test_packer_emits_yuv420p_iff_writer_reads_yuv420p(
        backend, torch_stage, override, declared, yuv8_env, monkeypatch):
    monkeypatch.delenv("RVE_PIPE", raising=False)
    width, height = 4, 3
    raw = _rgb(width, height)
    pipe = FB.resolve_pipe_pixel_format(
        False, backend=backend, torch_stage=torch_stage, override_upscale_scale=override,
        declared_color_space=declared, yuv8_matrix="bt709", env={"RVE_YUV8": yuv8_env})
    writer = _writer_for(pipe)
    frame = _frame(width, height)
    frame.set_frame_bytes(raw)
    FB.ensure_pipe_output_frame(frame, False, pipe, yuv8_matrix="bt709")
    payload = frame.get_frame_bytes()
    emitted_yuv = payload == pack_rgb24_to_yuv420p(raw, width, height)
    read_yuv = writer._pipe_input_pixel_format() == "yuv420p"
    assert emitted_yuv is read_yuv, (
        f"backend={backend} torch_stage={torch_stage} override={override} declared={declared} "
        f"RVE_YUV8={yuv8_env}: pipe={pipe} emitted={len(payload)} bytes read_yuv={read_yuv}")


@pytest.mark.parametrize("forced,pipe", [
    ("rgb24", "yuv420p"), ("yuv420p", "yuv420p"), ("rgb24", "rgb24"), ("yuv420p", "rgb24"),
])
def test_rve_pipe_diagnostic_keeps_packer_and_writer_in_step(forced, pipe, monkeypatch):
    monkeypatch.setenv("RVE_PIPE", forced)
    width, height = 4, 3
    raw = _rgb(width, height)
    writer = _writer_for(pipe)
    frame = _frame(width, height)
    frame.set_frame_bytes(raw)
    FB.ensure_pipe_output_frame(frame, False, pipe, yuv8_matrix="bt709")
    payload = frame.get_frame_bytes()
    read_yuv = writer._pipe_input_pixel_format() == "yuv420p"
    assert (len(payload) == width * height + 2 * 2 * 2) is read_yuv


# ---------------------------------------------------------------------------------------------
# RenderVideo raw-bytes path wraps and marks stage payloads
# ---------------------------------------------------------------------------------------------


def _import_render_video():
    added = []
    for name in ("torch", "cv2"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            added.append(name)
    try:
        import backend.rve_backend.render_video as rv
        return rv
    finally:
        for name in added:
            sys.modules.pop(name, None)
        sys.modules.pop("backend.rve_backend.render_video", None)


@pytest.mark.parametrize("matrix,canonical", [("bt709", "bt709"), ("smpte170m", "bt601")])
def test_render_video_prepares_raw_bytes_frame_for_a_yuv_pipe(matrix, canonical, monkeypatch):
    monkeypatch.delenv("RVE_PIPE", raising=False)
    rv = _import_render_video()
    render = object.__new__(rv.Render)
    render.width, render.height = 4, 3
    render.pipePixelFormat = "yuv420p"
    render.high_bitdepth = False
    render.hdr_mode = False
    render.yuv8Matrix = matrix
    render.yuv10Matrix = "bt709"
    render.upscaleModel = None
    render.modelScale = None
    render.upscaleTimes = 1
    render.override_upscale_scale = False
    render.device = "cpu"
    render.precision = "float32"
    raw = _rgb(4, 3)

    frame = render._prepare_pipe_frame(raw, 4, 3)

    assert isinstance(frame, frame_module.Frame)
    assert frame.yuv8_output is True and frame.yuv8_matrix == canonical
    assert frame.get_frame_bytes() == pack_rgb24_to_yuv420p(
        raw, 4, 3, coeffs=luma_coefficients(canonical))
    assert raw == _rgb(4, 3), "the raw bytes payload is not mutated"


class _RecordingStatus:
    def __init__(self):
        self.calls = []

    def set(self, **changes):
        self.calls.append(dict(changes))


class _LoopInfo:
    totalOutputFrames = 1

    def get_is_paused(self):
        return False

    def setFramesRendered(self, _n):
        pass

    def stopWriting(self):
        self.stopped = True

    def remaining_seconds(self, _n):
        return 0.0

    def elapsed_seconds(self):
        return 1.0


class _LoopPhases:
    def first(self, _name):
        return False


class _Queue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def test_render_loop_queues_yuv420p_for_raw_bytes_and_ncnn_style_frames(monkeypatch):
    """A raw bytes frame and a bytes-backed Frame from a non-pytorch stage both reach the
    writer as packed yuv420p matching pipePixelFormat, never as RGB on the yuv pipe."""
    monkeypatch.delenv("RVE_PIPE", raising=False)
    from types import SimpleNamespace

    rv = _import_render_video()
    width, height = 4, 3
    raw = _rgb(width, height)
    expected = pack_rgb24_to_yuv420p(raw, width, height, coeffs=luma_coefficients("bt601"))

    def _render_with(frames, *, upscale_model=None, upscale_option=None):
        render = object.__new__(rv.Render)
        render.width, render.height = width, height
        render.pipePixelFormat = "yuv420p"
        render.high_bitdepth = False
        render.hdr_mode = False
        render.yuv8Matrix = "bt601"
        render.yuv10Matrix = "bt709"
        render.upscaleModel = upscale_model
        render.upscaleOption = upscale_option
        render.interpolateModel = None
        render.extraRestorationModels = []
        render.modelScale = None
        render.upscaleTimes = 1
        render.override_upscale_scale = False
        render.pooled_output = False
        render.displayEvery = 1
        render._displayCounter = 0
        render.displayChannel = None
        render.displayStager = None
        render.displayBox = None
        render._progress = SimpleNamespace(allow=lambda: False)
        render._phases = _LoopPhases()
        render.informationHandler = _LoopInfo()
        render.statusChannel = _RecordingStatus()
        render.writeBuffer = SimpleNamespace(writeQueue=_Queue(), outputFile="")
        render.stamped_frames = True
        render.fps = 24.0
        render.ceilInterpolateFactor = 1
        render.interpolateFactor = 1
        render.totalOutputFrames = 1
        render._out_src_pts = []
        render._names_handle = None
        render._names_path = None
        render.srcptsPath = ""
        render._last_source_pts = None
        render._last_payload = None
        render._source_has_gaps = False
        render._prev_payload_event = None
        render.temporalReuse = None
        render.temporalCorrection = None
        render.autoTuner = None
        render._auto_statistic_dual = False
        render._reuseController = None
        render._publish_display = lambda *a, **k: False
        render._note_written_pts = lambda value: render._out_src_pts.append(value)
        render._take_frame = lambda: frames.pop(0) if frames else None
        assert render._render_loop() == 1
        return render.writeBuffer.writeQueue.items

    assert _render_with([raw]) == [expected]

    class _NcnnLikeUpscaler:
        def __call__(self, frame):
            out = _frame(width, height)
            out.set_frame_bytes(raw)
            return out

    assert _render_with([_frame(width, height)], upscale_model="ncnn-style",
                        upscale_option=_NcnnLikeUpscaler()) == [expected]
