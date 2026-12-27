"""The four additive startup phase marks in UpscalePytorch._load.

The marks are emitted in the real _load flow around wrapper construction, TensorRT
runtime import, preflight/decision and engine load. These tests execute _load against
pure fake modules (no GPU, torch or real model) and check the emitted lines, their
order and their timing format, plus the source-level attachment of each timer.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
SOURCE = BACKEND_DIR / "rve_backend" / "pytorch" / "upscale_torch.py"

W0_MARKS = ("model wrapper", "trt runtime import", "trt preflight", "engine load")
_PHASE_LINE = re.compile(r"^BACKEND: phase: ([a-z][a-z0-9 /_-]*?) (\d+) ms$")

_FAKE_PROBE = r'''
import contextlib, os, re, sys, time, types

class _Anything:
    def __call__(self, *a, **k): return _Anything()
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()
    def __enter__(self): return self
    def __exit__(self, *a): return False

class _Mod(types.ModuleType):
    def __init__(self, name, package=False):
        super().__init__(name)
        if package: self.__path__ = []
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        value = _Anything()
        setattr(self, name, value)
        return value

logs = []
def fake_log(message, *a, **k):
    logs.append(message)
    print("BACKEND: " + message, flush=True)

_torch = _Mod("torch", package=True)
_torch.float16 = "fp16"
_torch.float32 = "fp32"
_torch.inference_mode = lambda *a, **k: (lambda f: f)
_torch.cuda = _Mod("torch.cuda")
_torch.cuda.get_device_name = lambda device: "FakeGPU"
_torch.cuda.get_device_capability = lambda device: (8, 9)
_torch.export = _Mod("torch.export")
_torch.export.Dim = lambda name, **kw: name
_nn = _Mod("torch.nn", package=True)
_nn.functional = _Mod("torch.nn.functional")
_torch.nn = _nn
sys.modules.update({
    "torch": _torch, "torch.nn": _nn, "torch.nn.functional": _nn.functional,
})

_util = _Mod("rve_backend.utils.util")
_util.log = fake_log
_util.CudaChecker = lambda: types.SimpleNamespace(HAS_PYTORCH_CUDA=True)
sys.modules["rve_backend.utils.util"] = _util
_frame = _Mod("rve_backend.utils.frame")
sys.modules["rve_backend.utils.frame"] = _frame

class _TorchUtils:
    def __init__(self, **kw): pass
    def handle_device(self, device, gpu_id=0): return "cuda:0"
    def handle_precision(self, precision): return "fp16"
    @contextlib.contextmanager
    def run_stream(self, stream): yield
    def init_stream(self, gpu_id=0): return object()
    def clear_cache(self): pass
    def sync_all_streams(self): pass
_tu = _Mod("rve_backend.pytorch.torch_utils")
_tu.TorchUtils = _TorchUtils
sys.modules["rve_backend.pytorch.torch_utils"] = _tu

class _Wrapper:
    def __init__(self, **kw):
        time.sleep(0.002)
    def get_precision(self): return "fp16"
    def get_scale(self): return 2
    def get_dummy_input(self, w, h): return ("dummy", w, h)
    def get_arch_name(self): return "FakeArch"
    def get_param_count(self): return 1000
    def get_head_pad(self): return 0
    def get_model(self): return "fake-model"
    def load_model(self, model): self.loaded = model
_umw = _Mod("rve_backend.pytorch.upscale_model_wrapper")
_umw.UpscaleModelWrapper = _Wrapper
sys.modules["rve_backend.pytorch.upscale_model_wrapper"] = _umw

class _Decision:
    flavor = "rtx"
    resolved = "fast"
_preflight = _Mod("rve_backend.pytorch.preflight")
_preflight.requires_strict_fp32 = lambda arch: False
_preflight.candidate_flavors = lambda **kw: ["rtx"]
_preflight.generation_for_capability = lambda cap: 8
_preflight.format_decision = lambda d: "preflight decision: fast"
_preflight.resolve_preflight = lambda *a, **k: _Decision()
sys.modules["rve_backend.pytorch.preflight"] = _preflight

_adapter = _Mod("rve_backend.pytorch.trt_level_adapter")
_adapter.predict_build5_s = lambda *a, **k: None
_adapter.resolve_level = lambda *a, **k: 3
sys.modules["rve_backend.pytorch.trt_level_adapter"] = _adapter

_runtime_select = _Mod("rve_backend.pytorch.trt_runtime_select")
_runtime_select.current_selection_flavor = lambda p: None
_runtime_select.median_measured_build_s = lambda *a, **k: None
_runtime_select.ensure_runtime_flavor = lambda *a, **k: None
_runtime_select.profile_measured_overrides = lambda *a, **k: (None, None)
sys.modules["rve_backend.pytorch.trt_runtime_select"] = _runtime_select

_cache = _Mod("rve_backend.pytorch.trt_engine_cache")
_cache.KIND_RAW = "raw"
_cache.KIND_TORCHSCRIPT = "torchscript"
class _Identity:
    def __init__(self, **kw): self.kw = kw
    def base_name(self): return "fake-engine"
_cache.EngineIdentity = _Identity
_cache.cached_engine_flavors = lambda *a, **k: {"rtx"}
_cache.prelu_rewrite_tag = lambda flavor: "none"
_cache.update_manifest = lambda *a, **k: None
sys.modules["rve_backend.pytorch.trt_engine_cache"] = _cache

_flavor = _Mod("rve_backend.pytorch.trt_flavor")
_flavor.FLAVOR_AUTO = "auto"
_flavor.FLAVORS = ("auto", "rtx", "standard")
_flavor.available_flavors = lambda: ["rtx"]
_flavor.normalize_flavor = lambda x: x
sys.modules["rve_backend.pytorch.trt_flavor"] = _flavor

_version = types.ModuleType("rve_backend.version")
_version.__version__ = "0.0-fake"
sys.modules["rve_backend.version"] = _version

class _Handler:
    flavor = "rtx"
    build_seconds = {}
    last_build_engine = None
    last_build_s = None
    def __init__(self, **kw): pass
    def check_engine_exists(self, name, kind=None): return True
_handler = _Mod("rve_backend.pytorch.tensor_rt_handler")
_handler.trt = types.SimpleNamespace(__version__="10.0.0-fake")
_handler.torch_tensorrt = types.SimpleNamespace(__version__="4.0.0-fake")
_handler._runtime_package_name = lambda: "tensorrt_rtx"
_handler._flavor_from_package_name = lambda name: "rtx"
_handler.TorchTensorRTHandler = _Handler
def _load_or_rebuild(handler, name, rebuild, *, kind=None):
    time.sleep(0.002)
    return "fake-engine-object"
_handler.load_or_rebuild = _load_or_rebuild
sys.modules["rve_backend.pytorch.tensor_rt_handler"] = _handler

import importlib
up = importlib.import_module("rve_backend.pytorch.upscale_torch")
opt = up.UpscalePytorch(modelPath="fake.pth", backend="tensorrt", preflight="fast",
                        width=1920, height=1080)
phases = [line for line in logs if line.startswith("phase: ")]
assert len(phases) == 4, phases
import re
names = [re.match(r"(?:BACKEND: )?phase: (.+?) \d+ ms$", line).group(1) for line in phases]
assert names == ["model wrapper", "trt runtime import", "trt preflight", "engine load"], names
print("PHASE_MARKS_OK")
'''


def _run_probe() -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(BACKEND_DIR)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", _FAKE_PROBE],
        cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=120,
    )


def test_four_phase_marks_emitted_in_order_with_ms_format():
    proc = _run_probe()
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "PHASE_MARKS_OK" in proc.stdout
    lines = [
        line for line in proc.stdout.splitlines()
        if line.startswith("BACKEND: phase: ")
    ]
    parsed = [_PHASE_LINE.match(line) for line in lines]
    assert all(parsed), lines
    assert [m.group(1) for m in parsed] == list(W0_MARKS)
    assert all(int(m.group(2)) >= 0 for m in parsed)


def test_phase_timers_are_attached_to_their_code_regions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "UpscalePytorch")
    load = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name == "_load")
    # Each timer starts at a perf_counter() assignment and ends at a phase log using it.
    assignments = {}
    logs = []
    for node in ast.walk(load):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr == "perf_counter":
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments[target.id] = node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "log":
            if node.args and isinstance(node.args[0], ast.JoinedStr):
                joined = "".join(
                    part.value for part in node.args[0].values
                    if isinstance(part, ast.Constant) and isinstance(part.value, str)
                )
                if joined.startswith("phase: "):
                    logs.append((joined, node.lineno, [
                        n.id for n in ast.walk(node.args[0]) if isinstance(n, ast.Name)
                    ]))
    for name in W0_MARKS:
        matches = [(text, lineno, names) for text, lineno, names in logs
                   if text.startswith(f"phase: {name} ")]
        assert len(matches) == 1, (name, logs)
        text, lineno, names = matches[0]
        timers = [n for n in names if n in assignments]
        assert len(timers) == 1, (name, timers)
        assert assignments[timers[0]] < lineno, (name, assignments, lineno)
    # The engine-load timer starts before load_or_rebuild and its log follows it.
    engine_log = next(lineno for text, lineno, _ in logs if "phase: engine load" in text)
    load_calls = [node.lineno for node in ast.walk(load)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name)
                  and node.func.id == "load_or_rebuild"]
    assert load_calls and min(load_calls) < engine_log
