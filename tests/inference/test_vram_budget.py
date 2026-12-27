"""Offscreen proof of the VRAM headroom budget.

The desktop-freeze trial cannot be run in a cell (no GPU, no torch), so every row here
uses a fake ``torch.cuda``: the arithmetic, the one ``vram:`` line, the failure paths,
and the order in which a real ``Render.setupUpscale`` reads the budget versus building
the engine. What only a GPU render can show is listed as LIVE-PROOF WANTED in DONE.md.
"""
from __future__ import annotations

import importlib.util
import sys
import types

import pytest

# The same module object RenderVideo's local import binds (the backend package is
# `backend.rve_backend`, resolved from the repo root). Patching it must patch the functions the render calls.
from backend.rve_backend.utils import VramBudget as vb

GIB = 1024 ** 3


class FakeCuda:
    """The three torch.cuda calls this feature makes, with an event list for the cap."""

    def __init__(self, total=16 * GIB, free=14 * GIB, available=True, error=None,
                 cap_error=None):
        self.total = total
        self.free = free
        self.available = available
        self.error = error
        self.cap_error = cap_error
        self.fractions: list[float] = []

    def is_available(self):
        return self.available

    def mem_get_info(self):
        # PyTorch's real order: (free, total). The module's contract is (total, free), so a row that
        # passes proves the re-order, not the fake.
        if self.error is not None:
            raise self.error
        return self.free, self.total

    def set_per_process_memory_fraction(self, fraction):
        if self.cap_error is not None:
            raise self.cap_error
        self.fractions.append(fraction)


def fake_torch(cuda):
    module = types.ModuleType("torch")
    module.cuda = cuda
    return module


def lines_recorder(lines):
    def record(message, *args, **kwargs):
        lines.append(message)
    return record


# Import the REAL Render class with bare torch/cv2 stubs, as test_render_status_truth.py
# does: the code under test only needs the module to exist at import time. Remove the
# stubs again so a later module that genuinely needs those libraries still skips.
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


@pytest.fixture
def no_reserve_env(monkeypatch):
    monkeypatch.delenv(vb.RESERVE_ENV, raising=False)


# --- the module imports with no torch ------------------------------------------------

def test_module_imports_with_no_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    spec = importlib.util.spec_from_file_location(
        "backend.rve_backend.utils._vram_budget_no_torch", vb.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.reserve_bytes) and callable(module.log_budget)
    assert module.probe() is None  # the lazy import fails softly


# --- reserve -------------------------------------------------------------------------

@pytest.mark.parametrize("total, expected", [
    (0, vb.FLOOR_BYTES),
    (GIB, vb.FLOOR_BYTES),              # 8% = 0.08 GiB, below the floor
    (16 * GIB, vb.FLOOR_BYTES),         # 8% = 1.28 GiB, still below
    (30 * GIB, 30 * GIB * 8 // 100),    # 8% = 2.4 GiB, takes over
])
def test_reserve_default_is_the_larger_of_floor_and_eight_percent(no_reserve_env, total, expected):
    assert vb.reserve_bytes(total) == expected


@pytest.mark.parametrize("value, expected", [
    ("2", 2 * GIB),
    ("0.25", GIB // 4),
    (" 1.5 ", vb.FLOOR_BYTES),
])
def test_reserve_env_overrides_the_result(no_reserve_env, monkeypatch, value, expected):
    monkeypatch.setenv(vb.RESERVE_ENV, value)
    assert vb.reserve_bytes(16 * GIB) == expected


@pytest.mark.parametrize("value", ["", "abc", "-1", "0", "nan", "NaN", "inf", "1e999"])
def test_garbage_reserve_env_is_ignored(no_reserve_env, monkeypatch, value):
    monkeypatch.setenv(vb.RESERVE_ENV, value)
    assert vb.reserve_bytes(16 * GIB) == vb.FLOOR_BYTES


# --- probe ---------------------------------------------------------------------------

def test_probe_is_none_without_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert vb.probe() is None


def test_probe_is_none_without_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(FakeCuda(available=False)))
    assert vb.probe() is None


@pytest.mark.parametrize("failure", ["mem_get_info", "is_available"])
def test_probe_swallows_a_cuda_failure(monkeypatch, failure):
    cuda = FakeCuda()
    if failure == "mem_get_info":
        cuda.error = RuntimeError("CUDA error: out of memory")
    else:
        def unavailable():
            raise RuntimeError("no CUDA driver")
        cuda.is_available = unavailable
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda))
    assert vb.probe() is None


def test_mem_get_info_is_free_then_total(monkeypatch):
    """The real API returns ``(free, total)``; a swapped unpack prints free > total.

    PyTorch's docstring (``torch/cuda/memory.py``: "Return the global free and total GPU memory") and the measured
    tuple on the user's card agree: first = free, second = total. This row pins the re-order with numbers that cannot
    be confused for each other (3 GiB free on an 8 GiB card), so the log line and the fraction both use the total.
    """
    cuda = FakeCuda(total=8 * GIB, free=3 * GIB)
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda))
    lines = []
    monkeypatch.setattr(vb, "log", lines_recorder(lines))

    assert vb.probe() == (8 * GIB, 3 * GIB)
    vb.log_budget("order")
    assert lines == ["vram: total=8.00G free=3.00G reserve=1.50G (order)"], lines
    assert vb.torch_fraction(8 * GIB) == pytest.approx((8 * GIB - int(1.5 * GIB)) / (8 * GIB))


def test_probe_reads_total_and_free(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(FakeCuda()))
    assert vb.probe() == (16 * GIB, 14 * GIB)


# --- fraction ------------------------------------------------------------------------

@pytest.mark.parametrize("total, expected", [
    (16 * GIB, (16 * GIB - vb.FLOOR_BYTES) / (16 * GIB)),
    (30 * GIB, 0.92),                  # the 8% arm
    (GIB, vb.MIN_TORCH_FRACTION),      # clamped up from a negative remainder
    (0, vb.MIN_TORCH_FRACTION),        # no divide-by-zero
])
def test_torch_fraction_leaves_headroom_and_clamps(no_reserve_env, total, expected):
    assert vb.torch_fraction(total) == pytest.approx(expected)


# --- the one log line ----------------------------------------------------------------

def test_log_budget_is_one_line_per_call(monkeypatch, no_reserve_env):
    lines = []
    monkeypatch.setattr(vb, "log", lines_recorder(lines))
    monkeypatch.setitem(sys.modules, "torch", fake_torch(FakeCuda()))

    vb.log_budget("vram before engine")
    vb.log_budget("vram before engine")

    assert lines == ["vram: total=16.00G free=14.00G reserve=1.50G (vram before engine)"] * 2


@pytest.mark.parametrize("failure", ["no_torch", "no_cuda", "raises"])
def test_log_budget_failure_is_a_line_not_an_exception(monkeypatch, failure):
    lines = []
    monkeypatch.setattr(vb, "log", lines_recorder(lines))
    if failure == "no_torch":
        monkeypatch.delitem(sys.modules, "torch", raising=False)
    else:
        cuda = FakeCuda()
        if failure == "no_cuda":
            cuda.available = False
        elif failure == "raises":
            cuda.error = RuntimeError("mem_get_info failed")
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda))

    vb.log_budget("vram before engine")

    assert lines == ["vram: probe unavailable"]


# --- wiring: the real setupUpscale ----------------------------------------------------

def _minimal_render(**overrides):
    """A Render with only the attributes setupUpscale reads; no ffmpeg, no model."""
    video = object.__new__(RV.Render)
    fields = dict(
        backend="pytorch", device="cuda", upscaleModel="model.pt", tileReuse=False,
        int8Fit="fp16", int8Frames=None, override_upscale_scale=None,
        yuv10Matrix="bt709", width=1920, height=1080, ffmpegPath=None,
    )
    fields.update(overrides)
    for name, value in fields.items():
        setattr(video, name, value)
    video._probe_int8_fit = lambda certify=True: "fp16"
    video._probe_tile_reuse = lambda path: None
    video._probe_ffmpeg_path = lambda: "ffmpeg"
    return video


@pytest.fixture
def wired(monkeypatch):
    """Record the budget call and the engine build in ONE list, so order is visible."""
    monkeypatch.delenv("RVE_DIAG_ALLOC_MB", raising=False)
    monkeypatch.delenv("RVE_DIAG_WARM_ENGINE", raising=False)
    monkeypatch.delenv(vb.RESERVE_ENV, raising=False)
    events, lines = [], []

    def budget(label):
        events.append(("budget", label))

    def builder(self, modelPath=None):
        events.append(("build", modelPath))
        return types.SimpleNamespace(getScale=lambda: 2)

    monkeypatch.setattr(RV, "log", lines_recorder(lines))
    # setupUpscale imports the budget lazily, so patch the source module it reads.
    monkeypatch.setattr(vb, "log_budget", budget)
    monkeypatch.setattr(RV.Render, "upscalePytorchObject", builder)
    return events, lines


def _install_fake_torch(monkeypatch, cuda):
    fake = fake_torch(cuda)
    monkeypatch.setitem(sys.modules, "torch", fake)
    # RenderVideo imported torch at module scope; the cap reads THAT name, while
    # VramBudget.probe() does a lazy import and gets the fake from sys.modules.
    monkeypatch.setattr(RV, "torch", fake)
    return fake


@pytest.mark.parametrize("device", ["cuda", "auto"])
def test_setup_upscale_reads_budget_before_building_and_caps_torch(monkeypatch, wired, device):
    events, _lines = wired
    cuda = FakeCuda()
    _install_fake_torch(monkeypatch, cuda)

    _minimal_render(device=device).setupUpscale()

    assert events == [("budget", "vram before engine"), ("build", "model.pt")]
    assert cuda.fractions == [pytest.approx((16 * GIB - vb.FLOOR_BYTES) / (16 * GIB))]


@pytest.mark.parametrize("backend, device", [
    ("tensorrt", "cuda"),
    ("pytorch", "cpu"),
    ("pytorch", "mps"),
    ("pytorch", "xpu"),
])
def test_no_torch_cap_outside_pytorch_cuda(monkeypatch, wired, backend, device):
    events, _lines = wired
    cuda = FakeCuda()
    _install_fake_torch(monkeypatch, cuda)

    _minimal_render(backend=backend, device=device).setupUpscale()

    assert cuda.fractions == []
    assert events == [("budget", "vram before engine"), ("build", "model.pt")]


def test_ncnn_engine_is_not_capped(monkeypatch, wired):
    events, _lines = wired
    cuda = FakeCuda()
    _install_fake_torch(monkeypatch, cuda)
    monkeypatch.setitem(sys.modules, "backend.rve_backend.ncnn.upscale_ncnn",
                        types.SimpleNamespace(getNCNNScale=lambda modelPath: 2))
    monkeypatch.setattr(RV.Render, "upscaleNCNNObject",
                        lambda self, scale=None, modelPath=None: types.SimpleNamespace())

    _minimal_render(backend="ncnn", device="cuda").setupUpscale()

    assert cuda.fractions == []
    assert events == [("budget", "vram before engine")]


def test_auto_device_without_cuda_does_not_cap(monkeypatch, wired):
    events, _lines = wired
    cuda = FakeCuda(available=False)
    _install_fake_torch(monkeypatch, cuda)

    _minimal_render(device="auto").setupUpscale()

    assert cuda.fractions == []
    assert events == [("budget", "vram before engine"), ("build", "model.pt")]


def test_a_failing_cap_is_a_log_line_not_a_crash(monkeypatch, wired):
    events, lines = wired
    cuda = FakeCuda(cap_error=RuntimeError("allocator already initialized"))
    _install_fake_torch(monkeypatch, cuda)

    _minimal_render().setupUpscale()  # must not raise

    assert events == [("budget", "vram before engine"), ("build", "model.pt")]
    assert any("could not cap the torch allocator" in line for line in lines)
