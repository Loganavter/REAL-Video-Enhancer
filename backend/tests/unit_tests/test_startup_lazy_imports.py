"""The render-job startup path stays free of eager optional-runtime imports.

Measured on the RTX 4060 Ti render worker: process start -> first frame was ~4.7-6.3 s, and
~1.1-1.25 s of it was importing `backend.rve_backend.pytorch.upscale_torch` -> `torch_utils`, whose module-level
`BackendDetect` and `CudaChecker` probed torchvision/cupy/ncnn at import time. A single-upscale
render then also unloaded and reloaded its already-loaded upscale option for no other model.

These tests pin each piece without needing torch/cupy/ncnn or a GPU:

* `CudaChecker.HAS_SYSTEM_CUDA` stays lazy and cached while `HAS_PYTORCH_CUDA` stays eager;
* `torch_utils` imports/constructs no `BackendDetect` until `backendDetect`/`_backend_detect`
  is explicitly requested; `handle_device`/`handle_precision("auto")` are torch-only;
* startup modules and spandrel architectures import with torchvision/cupy/ncnn blocked;
* the lazy torchvision helpers resolve only when their call path runs;
* `RenderVideo` unloads/reloads the upscale option only when another model must build.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
for _path in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

_FORBIDDEN = (
    "torchvision",
    "cupy",
    "ncnn",
    "rife_ncnn_vulkan_python",
    "upscale_ncnn_py",
)

# Shared subprocess prelude: a minimal fake torch (the runtime interpreter has torch; this cell
# does not) plus fake modules for the other optional spandrel imports, so the real modules under
# test execute their own import statements. A finder records/blocks the forbidden packages.
_STUB_PRELUDE = r'''
import sys, types, importlib

class _Anything:
    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]) and not isinstance(args[0], type):
            return args[0]
        return _Anything()
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getitem__(self, item): return _Anything()
    def __iter__(self): return iter(())
    def __bool__(self): return False

class _ModuleBase:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Anything()

class _FakeModule(types.ModuleType):
    def __init__(self, name, package=False):
        super().__init__(name)
        if package:
            self.__path__ = []
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _Anything()
        setattr(self, name, value)
        return value

class _FakeNN(_FakeModule):
    def __init__(self, name):
        super().__init__(name, package=True)
        self.Module = _ModuleBase
        self.Sequential = type("Sequential", (_ModuleBase,), {})
        self.Conv2d = type("Conv2d", (_ModuleBase,), {})
        self.Parameter = type("Parameter", (_ModuleBase,), {})
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (_ModuleBase,), {})
        setattr(self, name, cls)
        return cls

_torch = _FakeModule("torch", package=True)
_nn = _FakeNN("torch.nn")
_functional = _FakeModule("torch.nn.functional")
_init = _FakeModule("torch.nn.init")
_modules = _FakeModule("torch.nn.modules", package=True)
_batchnorm = _FakeModule("torch.nn.modules.batchnorm")
_nn_utils = _FakeModule("torch.nn.modules.utils")
_utils = _FakeModule("torch.utils", package=True)
_checkpoint = _FakeModule("torch.utils.checkpoint")
_autograd = _FakeModule("torch.autograd")
_torch.nn = _nn
_nn.functional = _functional
_nn.init = _init
_nn.modules = _modules
_modules.batchnorm = _batchnorm
_modules.utils = _nn_utils
_torch.utils = _utils
_utils.checkpoint = _checkpoint
_torch.autograd = _autograd
_autograd.Function = type("Function", (), {})
_torch.Tensor = type("Tensor", (), {})
_torch.__version__ = "2.0.0-fake"
_torch.device = _Anything()
_torch.dtype = _Anything()
_torch.Stream = _Anything()
_torch.inference_mode = lambda *a, **k: (lambda f: f)
_torch.no_grad = lambda *a, **k: _Anything()
_torch.jit = _FakeModule("torch.jit")
_torch.cuda = _FakeModule("torch.cuda")
_torch.cuda.is_available = lambda: False
_torch.backends = _FakeModule("torch.backends")
_torch.backends.mps = _FakeModule("torch.backends.mps")
_torch.backends.mps.is_available = lambda: False
_torch.xpu = _FakeModule("torch.xpu")
_torch.xpu.is_available = lambda: False

_stubs = {
    "torch": _torch, "torch.nn": _nn, "torch.nn.functional": _functional,
    "torch.nn.init": _init, "torch.nn.modules": _modules,
    "torch.nn.modules.batchnorm": _batchnorm, "torch.nn.modules.utils": _nn_utils,
    "torch.utils": _utils, "torch.utils.checkpoint": _checkpoint,
    "torch.autograd": _autograd, "torch.jit": _torch.jit,
    "torch.cuda": _torch.cuda, "torch.backends": _torch.backends,
    "torch.backends.mps": _torch.backends.mps, "torch.xpu": _torch.xpu,
}
_safetensors = _FakeModule("safetensors", package=True)
_safetensors_torch = _FakeModule("safetensors.torch")
_safetensors.torch = _safetensors_torch
_stubs.update({"safetensors": _safetensors, "safetensors.torch": _safetensors_torch})
_einops = _FakeModule("einops", package=True)
_einops_layers = _FakeModule("einops.layers", package=True)
_einops_layers_torch = _FakeModule("einops.layers.torch")
_einops.layers = _einops_layers
_einops_layers.torch = _einops_layers_torch
_stubs.update({"einops": _einops, "einops.layers": _einops_layers,
               "einops.layers.torch": _einops_layers_torch})
_sympy = types.ModuleType("sympy")
_sympy.false = False
_stubs["sympy"] = _sympy
sys.modules.update(_stubs)

_FORBIDDEN = (
    "torchvision", "cupy", "ncnn", "rife_ncnn_vulkan_python", "upscale_ncnn_py",
)
blocked = []

class _ForbiddenBlocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _FORBIDDEN:
            blocked.append(fullname)
            raise AssertionError(f"forbidden import: {fullname}")
        return None

def install_forbidden_blocker():
    sys.meta_path.insert(0, _ForbiddenBlocker())
    return blocked

def remove_forbidden_blocker():
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _ForbiddenBlocker)]
'''


def _run_probe(body: str) -> subprocess.CompletedProcess:
    script = _STUB_PRELUDE + "\n" + textwrap.dedent(body)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(BACKEND_DIR)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"probe failed ({proc.returncode})\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    return proc


# --- CudaChecker: eager pytorch flag, lazy cached system-CUDA flag --------------------------------

def test_cuda_checker_constructor_does_not_call_check_for_cuda(monkeypatch):
    util = pytest.importorskip("backend.rve_backend.utils.util")
    calls = {"system": 0, "pytorch": 0}

    def fake_system():
        calls["system"] += 1
        return True

    def fake_pytorch():
        calls["pytorch"] += 1
        return "pytorch-cuda-sentinel"

    monkeypatch.setattr(util.CudaChecker, "checkForCUDA", staticmethod(fake_system))
    monkeypatch.setattr(util.CudaChecker, "checkForCUDAPytorch", staticmethod(fake_pytorch))

    checker = util.CudaChecker()
    assert calls == {"system": 0, "pytorch": 1}
    assert checker.HAS_PYTORCH_CUDA == "pytorch-cuda-sentinel"

    assert checker.HAS_SYSTEM_CUDA is True
    assert checker.HAS_SYSTEM_CUDA is True
    assert calls["system"] == 1


def test_cuda_checker_caches_a_false_system_cuda_result(monkeypatch):
    util = pytest.importorskip("backend.rve_backend.utils.util")
    calls = []

    def fake_system():
        calls.append(1)
        return False

    monkeypatch.setattr(util.CudaChecker, "checkForCUDA", staticmethod(fake_system))
    monkeypatch.setattr(util.CudaChecker, "checkForCUDAPytorch", staticmethod(lambda: True))

    checker = util.CudaChecker()
    assert checker.HAS_SYSTEM_CUDA is False
    assert checker.HAS_SYSTEM_CUDA is False
    assert len(calls) == 1


def test_cuda_checker_real_static_checks_keep_their_verdicts(monkeypatch):
    util = pytest.importorskip("backend.rve_backend.utils.util")
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    torchvision = types.ModuleType("torchvision")
    cupy = types.ModuleType("cupy")
    cupy.cuda = types.SimpleNamespace(get_cuda_path=lambda: "/usr/local/cuda")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setitem(sys.modules, "cupy", cupy)

    checker = util.CudaChecker()
    assert checker.HAS_PYTORCH_CUDA is True
    assert checker.HAS_SYSTEM_CUDA is True
    assert util.CudaChecker.checkForCUDA() is True
    assert util.CudaChecker.checkForCUDAPytorch() is True

    cupy.cuda = types.SimpleNamespace(get_cuda_path=lambda: None)
    assert util.CudaChecker.checkForCUDA() is False


# --- torch_utils: lazy, cached BackendDetect -------------------------------------------------------

def test_torch_utils_import_does_not_construct_backend_detect():
    proc = _run_probe(
        """
        import importlib, sys, types
        tu = importlib.import_module("rve_backend.pytorch.torch_utils")
        assert "rve_backend.utils.backend_detect" not in sys.modules, (
            "importing torch_utils imported backend_detect eagerly"
        )
        assert "backendDetect" not in vars(tu), (
            "torch_utils constructed a module-level BackendDetect"
        )
        assert "rve_backend.utils.backend_detect" not in sys.modules

        constructed = []
        class _FakeBackendDetect:
            def __init__(self, *args, **kwargs):
                constructed.append((args, kwargs))
            def get_gpus_torch(self):
                return ["fake-gpu"]
            def get_half_precision(self):
                return True

        fake_mod = types.ModuleType("rve_backend.utils.backend_detect")
        fake_mod.BackendDetect = _FakeBackendDetect
        sys.modules["rve_backend.utils.backend_detect"] = fake_mod

        first = tu._backend_detect()
        second = tu._backend_detect()
        assert first is second
        assert len(constructed) == 1
        assert constructed[0][1] == {"probe_tensorrt": False}
        assert getattr(tu, "backendDetect") is first
        assert len(constructed) == 1

        assert tu.TorchUtils.handle_device("cpu", 0) is not None
        assert tu.TorchUtils.handle_precision("float16") is not None
        assert len(constructed) == 1
        print("TORCH_UTILS_LAZY_OK")
        """
    )
    assert "TORCH_UTILS_LAZY_OK" in proc.stdout


def test_handle_device_and_precision_auto_are_torch_only():
    proc = _run_probe(
        """
        import importlib, sys, types
        tu = importlib.import_module("rve_backend.pytorch.torch_utils")
        blocked = install_forbidden_blocker()

        class _BackendDetectBlocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in (
                    "rve_backend.utils.backend_detect", "backend.rve_backend.utils.backend_detect",
                ):
                    blocked.append(fullname)
                    raise AssertionError(f"backend_detect imported: {fullname}")
                return None

        blocker = _BackendDetectBlocker()
        sys.meta_path.insert(0, blocker)
        try:
            assert tu.TorchUtils.handle_device("cpu", 0) is not None
            assert tu.TorchUtils.handle_precision("auto") is not None
            assert tu._backend_detect_instance is None, (
                "handle_device/handle_precision constructed BackendDetect"
            )
            assert "rve_backend.utils.backend_detect" not in sys.modules
            assert "backendDetect" not in vars(tu)
            assert not blocked, f"blocked imports requested: {blocked}"
        finally:
            sys.meta_path[:] = [f for f in sys.meta_path if f is not blocker]

        constructed = []
        class _FakeBackendDetect:
            def __init__(self, *args, **kwargs):
                constructed.append((args, kwargs))

        fake_mod = types.ModuleType("rve_backend.utils.backend_detect")
        fake_mod.BackendDetect = _FakeBackendDetect
        sys.modules["rve_backend.utils.backend_detect"] = fake_mod

        first = tu._backend_detect()
        second = tu._backend_detect()
        assert first is second
        assert len(constructed) == 1
        assert constructed[0][1] == {"probe_tensorrt": False}
        assert getattr(tu, "backendDetect") is first

        sentinel = object()
        tu.backendDetect = sentinel
        assert vars(tu)["backendDetect"] is sentinel
        assert getattr(tu, "backendDetect") is sentinel
        del tu.backendDetect
        assert getattr(tu, "backendDetect") is first
        print("TORCH_ONLY_DEVICE_PRECISION_OK")
        """
    )
    assert "TORCH_ONLY_DEVICE_PRECISION_OK" in proc.stdout


def test_handle_device_and_precision_auto_mirror_torch_semantics():
    proc = _run_probe(
        """
        import importlib, sys, types

        _torch.__version__ = "2.9.0+cu128"
        _torch.cuda = _FakeModule("torch.cuda")
        _torch.cuda.is_available = lambda: True
        _torch.cuda.device_count = lambda: 2
        _props = [types.SimpleNamespace(name="FakeRTX"), types.SimpleNamespace(name="FakeRTX2")]
        _torch.cuda.get_device_properties = lambda index: _props[index]
        _torch.device = lambda *args: ("torch.device",) + args
        _torch.float16 = "FLOAT16"
        _torch.float32 = "FLOAT32"
        _torch.bfloat16 = "BFLOAT16"

        half_calls = []
        class _FakeTensor:
            def __init__(self, fail):
                self.fail = fail
            def to(self, device=None):
                half_calls.append(device)
                if self.fail:
                    raise RuntimeError("half probe boom")
                return self

        state = {"fail": False}
        _torch.tensor = lambda data, dtype=None: _FakeTensor(state["fail"])

        tu = importlib.import_module("rve_backend.pytorch.torch_utils")

        assert tu.TorchUtils.handle_device("cuda", 0) == ("torch.device", "cuda", 0)
        assert tu.TorchUtils.handle_device("cuda", 1) == ("torch.device", "cuda", 1)
        assert tu.TorchUtils.handle_device("auto", 0) == ("torch.device", "cuda", 0)
        assert tu.TorchUtils.handle_device("cpu", 0) == ("torch.device", "cpu")

        assert tu.TorchUtils.handle_precision("auto") == "FLOAT16"
        assert half_calls[-1] == "cuda"
        state["fail"] = True
        assert tu.TorchUtils.handle_precision("auto") == "FLOAT32"
        assert tu.TorchUtils.handle_precision("float16") == "FLOAT16"
        assert tu.TorchUtils.handle_precision("float32") == "FLOAT32"
        assert tu.TorchUtils.handle_precision("bfloat16") == "BFLOAT16"
        assert tu.TorchUtils.handle_precision("unknown") == "FLOAT32"

        # rocm probes half precision on "cuda"
        _torch.__version__ = "2.9.0+rocm"
        state["fail"] = False
        assert tu.TorchUtils.handle_precision("auto") == "FLOAT16"
        assert half_calls[-1] == "cuda"

        # CPU-only torch: auto picks cpu and the old BackendDetect label quirk stays ("CPU"[0])
        _torch.__version__ = "2.9.0+cpu"
        _torch.cuda.is_available = lambda: False
        assert tu.TorchUtils.handle_device("auto", 0) == ("torch.device", "cpu")
        assert tu._backend_detect_instance is None
        print("HANDLE_DEVICE_PRECISION_BEHAVIOR_OK")
        """
    )
    assert "HANDLE_DEVICE_PRECISION_BEHAVIOR_OK" in proc.stdout
    assert "Using Device: FakeRTX" in proc.stderr
    assert "Using Device: FakeRTX2" in proc.stderr
    assert "Using Device: C" in proc.stderr
    assert "half probe boom" in proc.stderr


# --- startup import probe: no torchvision/cupy/ncnn on the import path -----------------------------

def test_startup_modules_import_without_optional_gpu_packages():
    proc = _run_probe(
        """
        import importlib, sys
        blocked = install_forbidden_blocker()
        modules = (
            "rve_backend.utils.util",
            "rve_backend.pytorch.torch_utils",
            "rve_backend.pytorch.spandrel",
            "rve_backend.pytorch.upscale_torch",
        )
        for name in modules:
            importlib.import_module(name)
        assert not blocked, f"startup imports requested forbidden packages: {blocked}"
        leaked = [m for m in sys.modules if m.split(".")[0] in _FORBIDDEN]
        assert not leaked, f"forbidden modules present after import: {leaked}"
        tu = sys.modules["rve_backend.pytorch.torch_utils"]
        assert "torch" in vars(tu), "torch import changed"
        assert "backendDetect" not in vars(tu), "BackendDetect constructed on import"
        print("IMPORT_PROBE_OK")
        """
    )
    assert "IMPORT_PROBE_OK" in proc.stdout


def test_spandrel_architectures_do_not_import_torchvision_until_helpers_run():
    proc = _run_probe(
        """
        import importlib, sys, types
        blocked = install_forbidden_blocker()
        importlib.import_module("rve_backend.pytorch.spandrel")
        rf = importlib.import_module(
            "rve_backend.pytorch.spandrel.architectures.RestoreFormer"
        )
        lama = importlib.import_module(
            "rve_backend.pytorch.spandrel.architectures.LaMa.__arch.la_ma"
        )
        assert not blocked, f"spandrel import requested forbidden packages: {blocked}"
        assert "torchvision" not in sys.modules, "torchvision imported eagerly"
        remove_forbidden_blocker()

        sentinel_mode = object()
        def fake_normalize(x, mean, std):
            return ("normalize", x, mean, std)
        def fake_rotate(x, angle, mode, fill=0):
            return ("rotate", x, angle, mode, fill)

        tv = types.ModuleType("torchvision")
        tv_transforms = types.ModuleType("torchvision.transforms")
        tv_functional = types.ModuleType("torchvision.transforms.functional")
        tv_functional.normalize = fake_normalize
        tv_functional.InterpolationMode = types.SimpleNamespace(BILINEAR=sentinel_mode)
        tv_functional.rotate = fake_rotate
        tv.transforms = tv_transforms
        tv_transforms.functional = tv_functional
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.transforms"] = tv_transforms
        sys.modules["torchvision.transforms.functional"] = tv_functional

        args = ("img", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        assert rf._tv_normalize(*args) == ("normalize", *args)
        mode, rotate = lama._tv_rotate()
        assert mode.BILINEAR is sentinel_mode and rotate is fake_rotate
        assert lama._tv_rotate()[1] is fake_rotate
        print("SPANDREL_LAZY_TORCHVISION_OK")
        """
    )
    assert "SPANDREL_LAZY_TORCHVISION_OK" in proc.stdout


def test_spandrel_import_does_not_import_einops_layers_or_torch_dynamo():
    proc = _run_probe(
        """
        import importlib, sys

        requested = []
        forbidden_roots = ("torchvision", "cupy", "ncnn")
        forbidden_exact = (
            "torch._dynamo",
            "torch._inductor",
            "einops.layers",
            "einops._torch_specific",
        )

        class _LazyImportBlocker:
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname in forbidden_exact
                    or fullname.startswith(tuple(name + "." for name in forbidden_exact))
                    or fullname.split(".")[0] in forbidden_roots
                ):
                    requested.append(fullname)
                    raise AssertionError(f"eager startup import: {fullname}")
                return None

        # The shared prelude stubs einops.layers so other probes can import modules that
        # reference it; remove those entries so a top-level einops.layers import in an
        # architecture really has to go through the finder (and is caught here).
        for name in ("einops.layers.torch", "einops.layers", "einops._torch_specific"):
            sys.modules.pop(name, None)
        _einops.__dict__.pop("layers", None)
        sys.meta_path.insert(0, _LazyImportBlocker())

        for name in (
            "rve_backend.pytorch.spandrel",
            "rve_backend.pytorch.spandrel.__helpers.main_registry",
            "rve_backend.pytorch.spandrel.__helpers.loader",
            "rve_backend.pytorch.spandrel.architectures",
            "rve_backend.pytorch.spandrel.architectures.DAT",
            "rve_backend.pytorch.spandrel.architectures.RGT",
            "rve_backend.pytorch.spandrel.architectures.OmniSR",
            "rve_backend.pytorch.spandrel.architectures.SeemoRe",
        ):
            importlib.import_module(name)
        assert not requested, f"startup requested lazy einops/torch imports: {requested}"
        for name in forbidden_exact:
            assert name not in sys.modules, f"{name} present after spandrel import"
        print("SPANDREL_LAZY_EINOPS_IMPORT_OK")
        """
    )
    assert "SPANDREL_LAZY_EINOPS_IMPORT_OK" in proc.stdout


def test_lazy_einops_layers_resolve_at_construction_for_all_four_architectures():
    proc = _run_probe(
        """
        import importlib, sys, types

        # Architecture imports must work without einops.layers being available at all.
        for name in ("einops.layers.torch", "einops.layers"):
            sys.modules.pop(name, None)
        _einops.__dict__.pop("layers", None)

        dat = importlib.import_module(
            "rve_backend.pytorch.spandrel.architectures.DAT.__arch.dat"
        )
        rgt = importlib.import_module(
            "rve_backend.pytorch.spandrel.architectures.RGT.__arch.rgt"
        )
        osa = importlib.import_module(
            "rve_backend.pytorch.spandrel.architectures.OmniSR.__arch.osa"
        )
        seemore = importlib.import_module(
            "rve_backend.pytorch.spandrel.architectures.SeemoRe.__arch.seemore_arch"
        )
        assert "einops.layers" not in sys.modules, (
            "importing architecture modules requested einops.layers"
        )

        class _SentinelRearrange:
            def __init__(self, pattern, *args, **kwargs):
                self.pattern = pattern
                self.args = args
                self.kwargs = kwargs

        class _SentinelReduce:
            def __init__(self, pattern, reduction, *args, **kwargs):
                self.pattern = pattern
                self.reduction = reduction
                self.args = args
                self.kwargs = kwargs

        layers = types.ModuleType("einops.layers")
        layers.__path__ = []
        layers_torch = types.ModuleType("einops.layers.torch")
        layers_torch.Rearrange = _SentinelRearrange
        layers_torch.Reduce = _SentinelReduce
        layers.torch = layers_torch
        sys.modules["einops"].layers = layers
        sys.modules["einops.layers"] = layers
        sys.modules["einops.layers.torch"] = layers_torch

        assert dat._lazy_einops_rearrange() is _SentinelRearrange
        assert rgt._lazy_einops_rearrange() is _SentinelRearrange
        assert osa._lazy_einops_layers() == (_SentinelRearrange, _SentinelReduce)
        assert seemore._lazy_einops_rearrange() is _SentinelRearrange

        class _RecordingSequential:
            def __init__(self, *items):
                self.items = items

        # SeemoRe Router builds its Rearrange lazily and keeps the same layer order.
        seemore.nn.Sequential = _RecordingSequential
        router = seemore.Router(in_ch=8, num_experts=3)
        assert len(router.body.items) == 3
        assert type(router.body.items[0]).__name__ == "AdaptiveAvgPool2d"
        assert isinstance(router.body.items[2], seemore.nn.Linear)
        rearrange_layer = router.body.items[1]
        assert isinstance(rearrange_layer, _SentinelRearrange)
        assert rearrange_layer.pattern == "b c 1 1 -> b c"

        # OmniSR SqueezeExcitation builds Reduce then Rearrange from the lazy helper.
        osa.nn.Sequential = _RecordingSequential
        gate = osa.SqueezeExcitation(16)
        reduce_layer = gate.gate.items[0]
        rearrange_layer = gate.gate.items[5]
        assert isinstance(reduce_layer, _SentinelReduce)
        assert reduce_layer.pattern == "b c h w -> b c"
        assert reduce_layer.reduction == "mean"
        assert isinstance(rearrange_layer, _SentinelRearrange)
        assert rearrange_layer.pattern == "b c -> b c 1 1"
        assert isinstance(gate.gate.items[1], osa.nn.Linear)
        assert isinstance(gate.gate.items[4], osa.nn.Sigmoid)
        print("SPANDREL_LAZY_EINOPS_CONSTRUCT_OK")
        """
    )
    assert "SPANDREL_LAZY_EINOPS_CONSTRUCT_OK" in proc.stdout


def test_backend_detect_constructor_still_probes_its_runtime_packages():
    proc = _run_probe(
        """
        import importlib, importlib.util, sys, types

        loaded = []
        class _FakePkg(types.ModuleType):
            def __init__(self, name):
                super().__init__(name)
                self.__path__ = []
                self.__version__ = "0.0-fake"
            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return object

        class _Loader:
            def __init__(self, fullname):
                self.fullname = fullname
            def create_module(self, spec):
                return _FakePkg(self.fullname)
            def exec_module(self, module):
                pass

        class _Provider:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in (
                    "torchvision", "ncnn", "rife_ncnn_vulkan_python", "upscale_ncnn_py",
                ):
                    loaded.append(fullname)
                    return importlib.util.spec_from_loader(
                        fullname, _Loader(fullname), is_package=True
                    )
                return None

        sys.meta_path.insert(0, _Provider())
        backend_detect = importlib.import_module("rve_backend.utils.backend_detect")
        detect = backend_detect.BackendDetect(probe_tensorrt=False)
        roots = {name.split(".")[0] for name in loaded}
        assert {"torchvision", "ncnn", "rife_ncnn_vulkan_python"} <= roots, roots
        assert detect.pytorch_version == "2.0.0-fake"
        assert detect.get_ncnn() == "0.0-fake"
        print("BACKEND_DETECT_PROBE_OK")
        """
    )
    assert "BACKEND_DETECT_PROBE_OK" in proc.stdout


# --- RenderVideo: unload/reload only when another model builds -------------------------------------

_STUBBED = []
for _name in ("torch", "cv2"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
        _STUBBED.append(_name)

_RV = pytest.importorskip("backend.rve_backend.render_video")

if _STUBBED:
    for _name in _STUBBED:
        sys.modules.pop(_name, None)
    sys.modules.pop("backend.rve_backend.render_video", None)
# The backend utils handler installed by this import is the one canonical module identity now
# (`backend.rve_backend.utils.util`), so it stays installed for `test_progress_line` to pin.


class _RecordingOption:
    def __init__(self):
        self.events = []

    def hotUnload(self):
        self.events.append("unload")

    def hotReload(self):
        self.events.append("reload")


def _apply_upscale_lifecycle(extra_restoration_models, interpolate_model):
    option = _RecordingOption()
    reload_upscale = _RV.maybe_hot_unload_upscale(
        option, extra_restoration_models, interpolate_model
    )
    # ... extra restoration / interpolation models build here ...
    _RV.maybe_hot_reload_upscale(option, reload_upscale)
    return option.events


def test_single_upscale_model_skips_hot_unload_and_reload():
    assert _RV.needs_upscale_hot_reload([], None) is False
    assert _RV.needs_upscale_hot_reload(None, None) is False
    assert _apply_upscale_lifecycle([], None) == []
    assert _apply_upscale_lifecycle(None, None) == []


def test_extra_restoration_or_interpolation_keeps_unload_then_reload():
    assert _RV.needs_upscale_hot_reload(["restore.pth"], None) is True
    assert _RV.needs_upscale_hot_reload([], "rife.pth") is True
    assert _apply_upscale_lifecycle(["restore.pth"], None) == ["unload", "reload"]
    assert _apply_upscale_lifecycle([], "rife.pth") == ["unload", "reload"]
    assert _apply_upscale_lifecycle(["restore.pth"], "rife.pth") == ["unload", "reload"]
