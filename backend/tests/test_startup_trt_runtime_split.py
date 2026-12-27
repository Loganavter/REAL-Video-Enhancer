"""Cached-load TensorRT runtime split: minimal loader, fallback and deferred compile frontend.

Pure/fake/subprocess tests only: no GPU, no real torch or TensorRT package is imported.
Fake shared-library layouts live under pytest's ``tmp_path``.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
HANDLER_NAME = "backend.rve_backend.pytorch.tensor_rt_handler"
RUNTIME_NAME = "backend.rve_backend.pytorch.trt_runtime"
FLAVOR_NAME = "backend.rve_backend.pytorch.trt_flavor"

EXACT_VERSIONS = {
    "rtx": ("1.7.1.116", "2.15.0"),
    "standard": ("11.4.0.106", "2.15.0+cu132"),
}
VENDOR_LIBS = {
    "rtx": ("tensorrt_rtx_libs/libtensorrt_rtx.so.1",),
    "standard": (
        "tensorrt_libs/libnvinfer.so.11",
        "tensorrt_libs/libnvinfer_plugin.so.11",
        "tensorrt_libs/libnvonnxparser.so.11",
    ),
}
VENDOR_DIST_INFO = {
    "rtx": {
        "tensorrt_rtx-1.7.1.116.dist-info": ("tensorrt_rtx", "1.7.1.116"),
        "torch_tensorrt_rtx-2.15.0.dist-info": ("torch_tensorrt_rtx", "2.15.0"),
    },
    "standard": {
        "tensorrt-11.4.0.106.dist-info": ("tensorrt", "11.4.0.106"),
        "torch_tensorrt-2.15.0+cu132.dist-info": ("torch_tensorrt", "2.15.0+cu132"),
    },
}


def _make_vendor_root(app_root: Path, flavor: str) -> Path:
    name = "trt-rtx-2.15.0" if flavor == "rtx" else "trt-standard-2.15.0"
    root = app_root / "vendor" / name
    (root / "torch_tensorrt" / "lib").mkdir(parents=True)
    (root / "torch_tensorrt" / "lib" / "libtorchtrt.so").write_bytes(b"")
    (root / "torch_tensorrt" / "lib" / "libtorchtrt_runtime.so").write_bytes(b"")
    for rel in VENDOR_LIBS[flavor]:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    for dirname, (dist, version) in VENDOR_DIST_INFO[flavor].items():
        info = root / dirname
        info.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text(f"Name: {dist}\nVersion: {version}\n", encoding="utf-8")
    return root


def _fake_torch(torch_root: Path):
    lib_dir = torch_root / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    for name in ("libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so",
                 "libtorch.so", "libtorch_global_deps.so", "libtorch_cuda_linalg.so"):
        (lib_dir / name).write_bytes(b"")
    module_file = torch_root / "__init__.py"
    module_file.write_bytes(b"")
    torch = types.ModuleType("torch")
    torch.__file__ = str(module_file)
    torch.__version__ = "2.9.0+cu132"
    torch.Tensor = type("Tensor", (), {})
    torch.float16 = object()
    torch.float32 = object()
    torch.float = object()
    torch.dtype = object
    torch.device = lambda *a, **k: ("device", a, k)
    def _jit_load(path):
        if b"bad" in Path(path).read_bytes():
            raise RuntimeError("serialized engine is corrupt")
        return SimpleNamespace(eval=lambda: object())

    torch.jit = SimpleNamespace(load=_jit_load)
    torch.export = SimpleNamespace(
        Dim=lambda *a, **k: object(),
        export=lambda *a, **k: SimpleNamespace(),
    )
    torch.ops = SimpleNamespace(load_library=lambda path: None)
    return torch


def _binding_module(name: str, version: str):
    module = types.ModuleType(name)
    module.__version__ = version
    module.DataType = SimpleNamespace(FLOAT=0, HALF=1, INT8=2, BOOL=3)
    module.TensorIOMode = SimpleNamespace(INPUT=0, OUTPUT=1)
    module.InterpolationMode = SimpleNamespace(LINEAR=0, NEAREST=1, CUBIC=2)
    module.Logger = type("Logger", (), {"ERROR": 0, "__init__": lambda self, level: None})
    return module


@pytest.fixture
def fake_stack(tmp_path, monkeypatch):
    """Install a fake torch + fake CDLL/ops loader and a fake vendor root (both flavors)."""
    torch_root = tmp_path / "fake_torch"
    torch = _fake_torch(torch_root)
    for flavor in ("rtx", "standard"):
        _make_vendor_root(tmp_path, flavor)

    cdll_calls = []
    load_library_calls = []

    monkeypatch.setattr(importlib.import_module("ctypes"), "CDLL",
                        lambda path, mode=0: cdll_calls.append((path, mode)) or object())
    torch.ops.load_library = lambda path: load_library_calls.append(path)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, RUNTIME_NAME, raising=False)
    monkeypatch.delitem(sys.modules, HANDLER_NAME, raising=False)
    for name in ("torch_tensorrt", "tensorrt", "tensorrt_rtx",
                 "torch_tensorrt.dynamo", "torch._export.converter",
                 "torch.export.exported_program"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    runtime = importlib.import_module(RUNTIME_NAME)
    runtime.reset()
    flavor = importlib.import_module(FLAVOR_NAME)
    monkeypatch.setenv("RVE_APP_DIR", str(tmp_path))
    saved_sys_path = list(sys.path)
    yield SimpleNamespace(
        app_root=tmp_path,
        torch=torch,
        torch_root=torch_root,
        runtime=runtime,
        flavor=flavor,
        cdll_calls=cdll_calls,
        load_library_calls=load_library_calls,
    )
    runtime.reset()
    flavor.set_active_decision(None)
    sys.path[:] = saved_sys_path
    for name in ("torch_tensorrt", "tensorrt", "tensorrt_rtx", HANDLER_NAME):
        sys.modules.pop(name, None)


def _install_bindings(monkeypatch, flavor: str):
    trt_version, tt_version = EXACT_VERSIONS[flavor]
    if flavor == "rtx":
        binding = _binding_module("tensorrt_rtx", trt_version)
        monkeypatch.setitem(sys.modules, "tensorrt_rtx", binding)
        return binding, trt_version, tt_version
    binding = _binding_module("tensorrt", trt_version)
    monkeypatch.setitem(sys.modules, "tensorrt", binding)
    return binding, trt_version, tt_version


def _decision(flavor_mod, flavor: str):
    package = "tensorrt_rtx" if flavor == "rtx" else "tensorrt"
    return flavor_mod.TrtFlavorDecision(flavor, flavor, package, False, "test")


# --- minimal runtime loader ----------------------------------------------------------------------
@pytest.mark.parametrize("flavor", ("rtx", "standard"))
def test_direct_loader_preloads_and_exposes_exact_versions(fake_stack, monkeypatch, flavor):
    stack = fake_stack
    binding, trt_version, tt_version = _install_bindings(monkeypatch, flavor)
    logs = []
    monkeypatch.setattr(stack.runtime, "_log", logs.append)

    state = stack.runtime.bootstrap(
        decision=_decision(stack.flavor, flavor), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert state.direct is True and state.flavor == flavor
    assert state.tensorrt_version == trt_version
    assert state.torch_tensorrt_version == tt_version
    assert state.tensorrt.__version__ == trt_version
    assert state.torch_tensorrt.__version__ == tt_version
    assert state.torch_tensorrt._TensorRTProxyModule.package_name == (
        "tensorrt_rtx" if flavor == "rtx" else "tensorrt"
    )
    assert not hasattr(state.torch_tensorrt, "dynamo")

    root = stack.app_root / ("vendor/trt-rtx-2.15.0" if flavor == "rtx" else "vendor/trt-standard-2.15.0")
    expected_load = root / "torch_tensorrt/lib/libtorchtrt.so"
    assert stack.load_library_calls == [str(expected_load)]
    assert str(root / "torch_tensorrt/lib/libtorchtrt_runtime.so") not in stack.load_library_calls
    loaded_paths = [path for path, _mode in stack.cdll_calls]
    for lib in ("libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so",
                "libtorch.so", "libtorch_global_deps.so", "libtorch_cuda_linalg.so"):
        assert str(stack.torch_root / "lib" / lib) in loaded_paths
    for rel in VENDOR_LIBS[flavor]:
        assert str(root / rel) in loaded_paths
    import ctypes as _ctypes
    assert all(mode == _ctypes.RTLD_GLOBAL for _path, mode in stack.cdll_calls)
    assert logs == []

    # import tensorrt as trt resolves to the selected stack's bindings
    import tensorrt as trt
    if flavor == "rtx":
        assert trt is sys.modules["tensorrt"] and trt.__rve_proxy_for__ == "tensorrt_rtx"
        assert trt.__version__ == trt_version
        assert sys.modules["tensorrt_rtx"] is binding
    else:
        assert trt is binding
    assert stack.runtime.state() is state
    assert stack.runtime.bootstrap() is state  # idempotent / re-entrant


@pytest.mark.parametrize("flavor", ("rtx", "standard"))
def test_direct_loader_falls_back_to_runtime_only_lib_when_full_lib_absent(
    fake_stack, monkeypatch, flavor,
):
    stack = fake_stack
    _install_bindings(monkeypatch, flavor)
    root = stack.app_root / ("vendor/trt-rtx-2.15.0" if flavor == "rtx" else "vendor/trt-standard-2.15.0")
    (root / "torch_tensorrt/lib/libtorchtrt.so").unlink()
    state = stack.runtime.bootstrap(
        decision=_decision(stack.flavor, flavor), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert state.direct is True and state.flavor == flavor
    assert stack.load_library_calls == [
        str(root / "torch_tensorrt/lib/libtorchtrt_runtime.so")
    ]


def test_full_lib_names_follow_platform(fake_stack, monkeypatch):
    stack = fake_stack
    assert stack.runtime._full_lib_name() == "libtorchtrt.so"
    assert stack.runtime._runtime_lib_name() == "libtorchtrt_runtime.so"
    monkeypatch.setattr(stack.runtime.os, "name", "nt")
    assert stack.runtime._full_lib_name() == "torchtrt.dll"
    assert stack.runtime._runtime_lib_name() == "torchtrt_runtime.dll"


def test_build_path_frontend_import_reuses_full_lib_without_second_registration(
    fake_stack, monkeypatch,
):
    """Once the full lib is loaded, importing the real frontend must not load a second lib."""
    stack = fake_stack
    _install_bindings(monkeypatch, "rtx")
    state = stack.runtime.bootstrap(
        decision=_decision(stack.flavor, "rtx"), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert state.direct is True
    assert getattr(state.torch_tensorrt, "__rve_minimal_runtime__", False) is True
    assert not hasattr(state.torch_tensorrt, "dynamo")

    # The real torch_tensorrt package calls torch.ops.load_library(libtorchtrt.so) from its
    # own directory; dlopen on the same path is a no-op when already loaded by bootstrap.
    real_tt = types.ModuleType("torch_tensorrt")
    real_tt.__version__ = "2.15.0"
    real_tt.dynamo = SimpleNamespace(compile=lambda *a, **k: None)
    loaded_again = []
    stack.torch.ops.load_library = lambda path: loaded_again.append(path)
    finder = types.SimpleNamespace(find_spec=lambda fullname, path=None, target=None: (
        importlib.util.spec_from_loader(fullname, types.SimpleNamespace(
            create_module=lambda spec: real_tt, exec_module=lambda module: None),
            is_package=True) if fullname == "torch_tensorrt" else None))
    sys.meta_path.insert(0, finder)
    try:
        frontend = stack.runtime.require_compile_frontend()
        assert frontend is real_tt
        assert frontend.dynamo.compile is not None
    finally:
        sys.meta_path.remove(finder)
    assert loaded_again == []
    assert len(stack.load_library_calls) == 1
    assert stack.load_library_calls[0].endswith("/torch_tensorrt/lib/libtorchtrt.so")


@pytest.mark.parametrize("flavor", ("rtx", "standard"))
def test_direct_loader_respects_active_decision_and_env_pin(fake_stack, monkeypatch, flavor):
    stack = fake_stack
    _install_bindings(monkeypatch, flavor)
    decision = _decision(stack.flavor, flavor)
    stack.flavor.set_active_decision(decision)
    monkeypatch.setenv("RVE_TRT_FLAVOR", flavor)
    state = stack.runtime.bootstrap(app_root=stack.app_root, torch_module=stack.torch)
    assert state.flavor == flavor and state.decision.resolved == flavor and state.direct


def test_direct_loader_without_metadata_keeps_binding_version(fake_stack, monkeypatch):
    stack = fake_stack
    binding, trt_version, _tt_version = _install_bindings(monkeypatch, "standard")
    root = stack.app_root / "vendor/trt-standard-2.15.0"
    for info in root.glob("*.dist-info"):
        for child in info.iterdir():
            child.unlink()
        info.rmdir()
    state = stack.runtime.bootstrap(
        decision=_decision(stack.flavor, "standard"), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert state.direct and state.tensorrt_version is None
    assert state.tensorrt.__version__ == trt_version
    assert state.torch_tensorrt is not binding


# --- guarded fallback ----------------------------------------------------------------------------
@pytest.mark.parametrize("break_at", ("preload", "ops_library", "binding"))
@pytest.mark.parametrize("flavor", ("rtx", "standard"))
def test_direct_loader_failure_falls_back_to_full_import_without_switching_flavor(
    fake_stack, monkeypatch, flavor, break_at,
):
    stack = fake_stack
    trt_version, tt_version = EXACT_VERSIONS[flavor]
    fallback_trt = _binding_module("tensorrt", trt_version)
    fallback_tt = types.ModuleType("torch_tensorrt")
    fallback_tt.__version__ = tt_version
    fallback_tt._TensorRTProxyModule = SimpleNamespace(package_name=(
        "tensorrt_rtx" if flavor == "rtx" else "tensorrt"
    ))
    monkeypatch.setitem(sys.modules, "tensorrt", fallback_trt)
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fallback_tt)

    if break_at == "preload":
        monkeypatch.setattr(stack.runtime, "_preload_shared_libraries",
                            lambda *a, **k: (_ for _ in ()).throw(OSError("libc10.so missing")))
    elif break_at == "ops_library":
        monkeypatch.setattr(stack.runtime, "_load_ops_library",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Could not load this library")))
    else:
        monkeypatch.setattr(stack.runtime, "_import_binding",
                            lambda *a, **k: (_ for _ in ()).throw(ImportError("no bindings")))

    logs = []
    monkeypatch.setattr(stack.runtime, "_log", logs.append)
    state = stack.runtime.bootstrap(
        decision=_decision(stack.flavor, flavor), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert state.direct is False and state.flavor == flavor
    assert state.tensorrt is fallback_trt and state.torch_tensorrt is fallback_tt
    assert len(logs) == 1 and "minimal runtime load failed" in logs[0]
    assert flavor in logs[0]


def test_fallback_refuses_silent_flavor_switch_when_pinned(fake_stack, monkeypatch):
    stack = fake_stack
    monkeypatch.setattr(stack.runtime, "_preload_shared_libraries",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("unsupported platform")))
    wrong_tt = types.ModuleType("torch_tensorrt")
    wrong_tt._TensorRTProxyModule = SimpleNamespace(package_name="tensorrt_rtx")
    monkeypatch.setitem(sys.modules, "torch_tensorrt", wrong_tt)
    monkeypatch.setitem(sys.modules, "tensorrt", _binding_module("tensorrt", "11.4.0.106"))
    monkeypatch.setenv("RVE_TRT_FLAVOR", "standard")
    with pytest.raises(stack.flavor.FlavorUnavailableError):
        stack.runtime.bootstrap(
            decision=_decision(stack.flavor, "standard"), app_root=stack.app_root,
            torch_module=stack.torch,
        )


def test_require_compile_frontend_imports_real_package_on_build_path(fake_stack, monkeypatch):
    stack = fake_stack
    _install_bindings(monkeypatch, "standard")
    stack.runtime.bootstrap(
        decision=_decision(stack.flavor, "standard"), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert getattr(sys.modules["torch_tensorrt"], "__rve_minimal_runtime__", False) is True
    real_tt = types.ModuleType("torch_tensorrt")
    real_tt.__version__ = "2.15.0+cu132"
    real_tt.dynamo = SimpleNamespace(compile=lambda *a, **k: None)
    finder = types.SimpleNamespace(find_spec=lambda fullname, path=None, target=None: (
        importlib.util.spec_from_loader(fullname, types.SimpleNamespace(
            create_module=lambda spec: real_tt, exec_module=lambda module: None),
            is_package=True) if fullname == "torch_tensorrt" else None))
    sys.meta_path.insert(0, finder)
    try:
        assert stack.runtime.require_compile_frontend() is real_tt
    finally:
        sys.meta_path.remove(finder)


# --- subprocess import traces ---------------------------------------------------------------------
_TRACE_PRELUDE = r'''
import json, sys, types, importlib.util, tempfile, os
from pathlib import Path

requested = []
STUB_ROOTS = frozenset(("torch",))
DIRECT = os.environ.get("RVE_TEST_DIRECT", "1") == "1"
ACTION = os.environ.get("RVE_TEST_ACTION", "cached")
APP_ROOT = os.environ["RVE_TEST_APP_ROOT"]

class _Anything:
    def __call__(self, *a, **k): return _Anything()
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"): raise AttributeError(name)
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

def _make_stub(fullname):
    mod = _Mod(fullname, package=True)
    if fullname == "torch":
        mod.__version__ = "2.9.0+cu132"
        mod.__file__ = str(Path(APP_ROOT) / "fake_torch" / "__init__.py")
        mod.Tensor = type("Tensor", (), {})
        mod.float16 = object(); mod.float32 = object(); mod.float = object()
        mod.dtype = object
        mod.device = lambda *a, **k: ("device", a, k)
        mod.inference_mode = lambda *a, **k: (lambda f: f)
        mod.jit = _Mod("torch.jit")
        mod.jit.load = lambda path: types.SimpleNamespace(eval=lambda: None)
        mod.ops = _Mod("torch.ops")
        mod.ops.load_library = lambda path: None
        mod.cuda = _Mod("torch.cuda")
        mod.cuda.get_device_name = lambda d: "FakeGPU"
        mod.cuda.get_device_capability = lambda d: (8, 9)
        mod.export = _Mod("torch.export", package=True)
        mod.export.Dim = lambda *a, **k: object()
        mod.export.export = lambda *a, **k: types.SimpleNamespace()
        mod._export = _Mod("torch._export", package=True)
        mod._export.converter = _Mod("torch._export.converter")
        mod._export.converter.TS2EPConverter = type("TS2EPConverter", (), {})
        mod.export.exported_program = _Mod("torch.export.exported_program")
        mod.export.exported_program.ExportedProgram = type("ExportedProgram", (), {})
    if fullname == "rve_backend.version":
        mod.__version__ = "0.0-fake"
    if fullname == "torch_tensorrt":
        mod.__version__ = "2.15.0+cu132" if FLAVOR == "standard" else "2.15.0"
        mod._TensorRTProxyModule = types.SimpleNamespace(
            package_name="tensorrt" if FLAVOR == "standard" else "tensorrt_rtx")
        mod.dynamo = _Mod("torch_tensorrt.dynamo", package=True)
    if fullname in ("tensorrt", "tensorrt_rtx"):
        mod.__version__ = "11.4.0.106" if FLAVOR == "standard" else "1.7.1.116"
    return mod

class _StubLoader:
    def __init__(self, fullname): self.fullname = fullname
    def create_module(self, spec): return _make_stub(self.fullname)
    def exec_module(self, module): pass

class _RecordingFinder:
    def find_spec(self, fullname, path=None, target=None):
        requested.append(fullname)
        if fullname.split(".")[0] in STUB_ROOTS:
            return importlib.util.spec_from_loader(fullname, _StubLoader(fullname), is_package=True)
        if DIRECT and fullname in ("tensorrt", "tensorrt_rtx"):
            return importlib.util.spec_from_loader(fullname, _StubLoader(fullname), is_package=True)
        if not DIRECT and fullname in ("tensorrt", "tensorrt_rtx", "torch_tensorrt"):
            return importlib.util.spec_from_loader(fullname, _StubLoader(fullname), is_package=True)
        # With DIRECT=0 the runtime ops library is absent from the vendor root, so the
        # direct loader fails before any binding package is requested.
        if fullname in ("torch_tensorrt", "torch_tensorrt.dynamo") and ACTION != "cached":
            return importlib.util.spec_from_loader(fullname, _StubLoader(fullname), is_package=True)
        if fullname == "rve_backend.version":
            return importlib.util.spec_from_loader(fullname, _StubLoader(fullname), is_package=True)
        return None

sys.meta_path.insert(0, _RecordingFinder())
import ctypes
ctypes.CDLL = lambda *a, **k: object()
'''


def _run_trace(*, flavor: str, direct: bool, action: str, app_root: Path) -> dict:
    vendor = "trt-rtx-2.15.0" if flavor == "rtx" else "trt-standard-2.15.0"
    body = textwrap.dedent("""
        import importlib, json, os, sys
        from pathlib import Path
        APP_ROOT = os.environ["RVE_TEST_APP_ROOT"]
        # Fake torch lib dir and fake vendor libs in the test app root.
        torch_root = Path(APP_ROOT) / "fake_torch"
        (torch_root / "lib").mkdir(parents=True, exist_ok=True)
        for n in ("libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so",
                  "libtorch.so", "libtorch_global_deps.so", "libtorch_cuda_linalg.so"):
            (torch_root / "lib" / n).write_bytes(b"")
        (torch_root / "__init__.py").write_bytes(b"")
        root = Path(APP_ROOT) / "vendor" / VENDOR
        (root / "torch_tensorrt" / "lib").mkdir(parents=True, exist_ok=True)
        if DIRECT:
            (root / "torch_tensorrt" / "lib" / "libtorchtrt.so").write_bytes(b"")
            (root / "torch_tensorrt" / "lib" / "libtorchtrt_runtime.so").write_bytes(b"")
        for rel in VENDOR_LIBS:
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
        for dirname, (name, version) in DIST_INFO:
            info = root / dirname
            info.mkdir(parents=True, exist_ok=True)
            (info / "METADATA").write_text("Name: " + name + chr(10) + "Version: " + version + chr(10))
        os.environ["RVE_TRT_FLAVOR"] = FLAVOR
        from rve_backend.pytorch import trt_flavor
        decision = trt_flavor.TrtFlavorDecision(FLAVOR, FLAVOR,
            "tensorrt_rtx" if FLAVOR == "rtx" else "tensorrt", False, "trace")
        trt_flavor.set_active_decision(decision)
        handler = importlib.import_module("rve_backend.pytorch.tensor_rt_handler")
        if ACTION == "cached":
            assert handler.trt.__version__
        elif ACTION == "build":
            from torch._export.converter import TS2EPConverter
            from torch.export.exported_program import ExportedProgram
            from rve_backend.pytorch import trt_runtime
            # A build replaces the cached-load compatibility view with the full frontend.
            sys.modules.pop("torch_tensorrt", None)
            import torch_tensorrt.dynamo
            assert trt_runtime.require_compile_frontend() is sys.modules["torch_tensorrt"]
        elif ACTION == "save":
            from rve_backend.pytorch import trt_runtime
            sys.modules.pop("torch_tensorrt", None)
            import torch_tensorrt.dynamo
            assert trt_runtime.require_compile_frontend() is sys.modules["torch_tensorrt"]
        print("__TRACE_JSON__" + json.dumps({
            "requested": requested,
            "direct": handler._RUNTIME_STATE.direct,
            "flavor": handler._RUNTIME_STATE.flavor,
            "ops_library": handler._RUNTIME_STATE.ops_library,
            "trt_version": handler.trt.__version__,
            "tt_version": handler.torch_tensorrt.__version__,
            "package_name": handler._runtime_package_name(),
        }))
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(BACKEND)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RVE_TEST_APP_ROOT"] = str(app_root)
    env["RVE_APP_DIR"] = str(app_root)
    env["RVE_TEST_DIRECT"] = "1" if direct else "0"
    env["RVE_TEST_ACTION"] = action
    env["RVE_TRT_FLAVOR"] = flavor
    script = (
        _TRACE_PRELUDE
        + "\nVENDOR = " + repr(vendor)
        + "\nVENDOR_LIBS = " + repr(list(VENDOR_LIBS[flavor]))
        + "\nDIST_INFO = " + repr(list(VENDOR_DIST_INFO[flavor].items()))
        + "\nFLAVOR = " + repr(flavor)
        + "\nACTION = " + repr(action)
        + "\n" + body
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO), capture_output=True, text=True, env=env, timeout=120,
    )
    assert proc.returncode == 0, (
        f"trace failed ({proc.returncode})\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    marker = "__TRACE_JSON__"
    line = next(line for line in proc.stdout.splitlines() if line.startswith(marker))
    return json.loads(line[len(marker):])


@pytest.mark.parametrize("flavor", ("rtx", "standard"))
def test_cached_load_trace_has_no_full_torch_tensorrt_or_compile_frontend(flavor, tmp_path):
    trace = _run_trace(flavor=flavor, direct=True, action="cached", app_root=tmp_path)
    requested = trace["requested"]
    assert trace["direct"] is True and trace["flavor"] == flavor
    assert trace["ops_library"].endswith("/torch_tensorrt/lib/libtorchtrt.so")
    assert trace["trt_version"] == EXACT_VERSIONS[flavor][0]
    assert trace["tt_version"] == EXACT_VERSIONS[flavor][1]
    assert trace["package_name"] == ("tensorrt_rtx" if flavor == "rtx" else "tensorrt")
    for forbidden in ("torch_tensorrt", "torch_tensorrt.dynamo",
                      "torch._export.converter", "torch.export.exported_program"):
        assert forbidden not in requested, (flavor, forbidden, requested)
    assert ("tensorrt_rtx" if flavor == "rtx" else "tensorrt") in requested


@pytest.mark.parametrize("flavor", ("rtx", "standard"))
@pytest.mark.parametrize("action", ("build", "save"))
def test_build_and_save_paths_require_full_torch_tensorrt_frontend(flavor, action, tmp_path):
    trace = _run_trace(flavor=flavor, direct=True, action=action, app_root=tmp_path)
    requested = trace["requested"]
    assert "torch_tensorrt" in requested and "torch_tensorrt.dynamo" in requested
    if action == "build":
        assert "torch._export.converter" in requested
        assert "torch.export.exported_program" in requested


@pytest.mark.parametrize("flavor", ("rtx", "standard"))
def test_fallback_trace_imports_full_torch_tensorrt_when_direct_loader_unavailable(flavor, tmp_path):
    trace = _run_trace(flavor=flavor, direct=False, action="cached", app_root=tmp_path)
    assert trace["direct"] is False and trace["flavor"] == flavor
    assert "torch_tensorrt" in trace["requested"]


# --- handler cached-load behaviour ---------------------------------------------------------------
@pytest.fixture
def fake_handler_module(fake_stack, monkeypatch):
    """Import the real handler against the fake minimal runtime (both flavors)."""
    stack = fake_stack
    for name in ("torch_tensorrt", "tensorrt", "tensorrt_rtx"):
        if name in sys.modules:
            monkeypatch.delitem(sys.modules, name)
    _install_bindings(monkeypatch, "standard")
    monkeypatch.setenv("RVE_TRT_FLAVOR", "standard")
    monkeypatch.setenv("RVE_APP_DIR", str(stack.app_root))
    stack.flavor.set_active_decision(_decision(stack.flavor, "standard"))
    stack.runtime.reset()
    handler = importlib.import_module(HANDLER_NAME)
    return SimpleNamespace(stack=stack, handler=handler)


def _activate_handler_runtime(env, monkeypatch, flavor: str):
    stack, handler = env.stack, env.handler
    monkeypatch.delitem(sys.modules, "tensorrt", raising=False)
    monkeypatch.delitem(sys.modules, "tensorrt_rtx", raising=False)
    monkeypatch.delitem(sys.modules, "torch_tensorrt", raising=False)
    _install_bindings(monkeypatch, flavor)
    monkeypatch.setenv("RVE_TRT_FLAVOR", flavor)
    stack.runtime.reset()
    decision = _decision(stack.flavor, flavor)
    state = stack.runtime.bootstrap(decision=decision, app_root=stack.app_root,
                                    torch_module=stack.torch)
    assert state.direct is True and state.flavor == flavor
    monkeypatch.setattr(handler, "_RUNTIME_STATE", state)
    monkeypatch.setattr(handler, "trt", state.tensorrt)
    monkeypatch.setattr(handler, "torch_tensorrt", state.torch_tensorrt)
    return decision, state


@pytest.mark.parametrize("flavor", ("rtx", "standard"))
@pytest.mark.parametrize("kind", ("torchscript", "raw"))
def test_handler_cached_load_both_flavors_and_kinds(fake_handler_module, tmp_path, monkeypatch,
                                                    flavor, kind):
    env = fake_handler_module
    handler = env.handler
    logs = []
    monkeypatch.setattr(handler, "log", logs.append)
    decision, _state = _activate_handler_runtime(env, monkeypatch, flavor)

    obj = handler.TorchTensorRTHandler(str(tmp_path), flavor_decision=decision)
    assert obj.flavor == flavor
    assert obj.tensorrt_version == EXACT_VERSIONS[flavor][0]
    assert obj.torch_tensorrt_version == EXACT_VERSIONS[flavor][1]
    assert handler._flavor_from_package_name(handler._runtime_package_name()) == flavor
    name = "model_fp16_FakeGPU_trt-" + EXACT_VERSIONS[flavor][0] + "_engine"
    path = Path(obj.engine_path(name, kind))
    assert f"_flavor-{flavor}" in path.name and f"_kind-{kind}" in path.name

    loaded = object()
    if kind == "raw":
        raw_mod = types.ModuleType("backend.rve_backend.pytorch.RawTRTEngine")
        raw_mod.RawTRTEngine = lambda plan_path: SimpleNamespace(_ensure=lambda: loaded)
        monkeypatch.setitem(sys.modules, "backend.rve_backend.pytorch.RawTRTEngine", raw_mod)
        path.with_name(path.name + ".plan").write_bytes(b"plan")
        assert obj.check_engine_exists(name, kind)
        assert obj.load_engine(name, kind) is not None
        assert any("Loading raw TensorRT plan from" in line for line in logs)
    else:
        path.write_bytes(b"good")
        assert obj.check_engine_exists(name, kind)
        result = obj.load_engine(name, kind)
        assert result is not None
        assert any("Loading TensorRT engine from" in line for line in logs)
    assert any("TensorRT engine loaded in" in line for line in logs)
    assert handler.load_or_rebuild is not None


def test_handler_corrupt_engine_quarantine_rebuild_once(fake_handler_module, tmp_path, monkeypatch):
    env = fake_handler_module
    handler = env.handler
    logs = []
    monkeypatch.setattr(handler, "log", logs.append)
    decision, _state = _activate_handler_runtime(env, monkeypatch, "standard")
    obj = handler.TorchTensorRTHandler(str(tmp_path), flavor_decision=decision)
    name = "nafnet-strict-fp32-identity"
    path = Path(obj.engine_path(name, "torchscript"))
    path.write_bytes(b"bad old engine")
    calls = {"rebuild": 0}

    def rebuild():
        calls["rebuild"] += 1
        path.write_bytes(b"good rebuilt engine")

    loaded = handler.load_or_rebuild(obj, name, rebuild, kind="torchscript")
    assert loaded is not None and calls["rebuild"] == 1
    assert Path(str(path) + ".corrupt").read_bytes() == b"bad old engine"
    assert path.read_bytes() == b"good rebuilt engine"
    assert any("Quarantined TensorRT engine" in line for line in logs)


def test_handler_missing_engine_rebuilds_once(fake_handler_module, tmp_path, monkeypatch):
    env = fake_handler_module
    handler = env.handler
    monkeypatch.setattr(handler, "log", lambda *a, **k: None)
    decision, _state = _activate_handler_runtime(env, monkeypatch, "rtx")
    obj = handler.TorchTensorRTHandler(str(tmp_path), flavor_decision=decision)
    name = "missing-engine"
    path = Path(obj.engine_path(name, "torchscript"))

    def rebuild():
        path.write_bytes(b"good")

    assert handler.load_or_rebuild(obj, name, rebuild, kind="torchscript") is not None
    assert path.read_bytes() == b"good"


def test_handler_uses_full_import_when_direct_loader_fails(fake_handler_module, tmp_path, monkeypatch):
    env = fake_handler_module
    stack = env.stack
    monkeypatch.setattr(stack.runtime, "_preload_shared_libraries",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("libc10.so missing")))
    fallback_trt = _binding_module("tensorrt", "11.4.0.106")
    fallback_tt = types.ModuleType("torch_tensorrt")
    fallback_tt.__version__ = "2.15.0+cu132"
    fallback_tt._TensorRTProxyModule = SimpleNamespace(package_name="tensorrt")
    monkeypatch.setitem(sys.modules, "tensorrt", fallback_trt)
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fallback_tt)
    stack.runtime.reset()
    state = stack.runtime.bootstrap(
        decision=_decision(stack.flavor, "standard"), app_root=stack.app_root,
        torch_module=stack.torch,
    )
    assert state.direct is False and state.tensorrt is fallback_trt

    handler = env.handler
    monkeypatch.setattr(handler, "_RUNTIME_STATE", state)
    monkeypatch.setattr(handler, "trt", state.tensorrt)
    monkeypatch.setattr(handler, "torch_tensorrt", state.torch_tensorrt)
    obj = handler.TorchTensorRTHandler(
        str(tmp_path), flavor_decision=_decision(stack.flavor, "standard"))
    assert obj.tensorrt_version == "11.4.0.106"
    assert obj.torch_tensorrt_version == "2.15.0+cu132"
    assert env.stack.runtime.require_compile_frontend() is fallback_tt


def test_upscale_torch_phase_marks_source_unchanged():
    source = (BACKEND / "rve_backend/pytorch/upscale_torch.py").read_text(encoding="utf-8")
    for mark in ("phase: model wrapper", "phase: trt runtime import",
                 "phase: trt preflight", "phase: engine load"):
        assert mark in source
    assert "_trt_handler_module._runtime_package_name()" in source
    assert "_trt_handler_module._flavor_from_package_name" in source
