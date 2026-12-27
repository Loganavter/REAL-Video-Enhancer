"""Startup import guard: static module-scope rules plus recorded subprocess import traces.

Pure stdlib + pytest: no torch, Qt, GPU, network or model loads. Fake optional packages are
served by a recording meta-path finder inside fresh subprocesses, so a module-level `import torch`
shows up as a requested root rather than being hidden behind a preloaded `sys.modules` entry.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
BASELINE_PATH = Path(__file__).with_name("startup_import_baseline.json")
ENVIRONMENT_ID = "stub-prelude-recording-finder-v1"

# Files executed on the common render-job startup path. Module scope here must stay free of
# optional runtime packages; every heavy dependency is resolved inside a function or method.
SHARED_STARTUP_FILES = frozenset({
    "rve-backend.py",
    "rve_backend/render_video.py",
    "rve_backend/io/ffmpeg_read.py",
    "rve_backend/io/ffmpeg_write.py",
    "rve_backend/io/mpv_output.py",
    "rve_backend/io/read_buffer.py",
    "rve_backend/io/write_buffer.py",
    "rve_backend/utils/util.py",
    "rve_backend/utils/frame.py",
    "rve_backend/utils/video_info.py",
    "rve_backend/utils/LogPolicy.py",
    "rve_backend/utils/DisplayChannel.py",
    "rve_backend/utils/encoders.py",
    "rve_backend/utils/border_detect.py",
    "rve_backend/utils/FpsSeries.py",
    "rve_backend/utils/Segment.py",
    "rve_backend/utils/color_signal.py",
    "rve_backend/utils/scene_detect.py",
    "rve_backend/utils/py_scene_detect_utils.py",
    "rve_backend/pytorch/preflight.py",
    "rve_backend/pytorch/trt_engine_cache.py",
    "rve_backend/pytorch/trt_flavor.py",
    "rve_backend/pytorch/trt_runtime_select.py",
    "rve_backend/pytorch/gpu_profile.py",
})

HARD_FORBIDDEN_ROOTS = frozenset({
    "torch", "torchvision", "cupy", "ncnn", "rife_ncnn_vulkan_python",
    "upscale_ncnn_py", "torch_tensorrt", "tensorrt", "tensorrt_rtx",
    "einops", "safetensors", "onnx", "onnxruntime", "onnxconverter_common",
})

BACKEND_LOCAL_HEAVY_ROOTS = frozenset({
    "rve_backend.pytorch.upscale_torch",
    "rve_backend.pytorch.upscale_model_wrapper",
    "rve_backend.pytorch.tensor_rt_handler",
    "rve_backend.pytorch.torch_utils",
    "rve_backend.pytorch.spandrel",
    "rve_backend.utils.backend_detect",
})

# Narrow-rule files: torch is already allowed at top level here, other optional packages are not.
TORCH_ALLOWED_NARROW_FILES = frozenset({
    "rve_backend/pytorch/torch_utils.py",
    "rve_backend/utils/backend_detect.py",
})
NARROW_FORBIDDEN_ROOTS = frozenset({
    "torchvision", "cupy", "ncnn", "rife_ncnn_vulkan_python",
    "upscale_ncnn_py", "torch_tensorrt", "tensorrt", "tensorrt_rtx",
})

SHARED_MODULE_SCOPE_ALLOWED_ROOTS = frozenset({"numpy", "cv2"})

# No compile-frontend imports remain at module scope on the real tree.
KNOWN_DEFERRED_STARTUP_IMPORTS: dict[tuple[str, str], str] = {}

_DYNAMIC_IMPORT_CALLS = frozenset({"importlib.import_module", "__import__"})


def _normalize_rel_path(rel_path: str) -> str:
    text = str(rel_path).replace("\\", "/")
    marker = "/backend/"
    if marker in text:
        text = text.split(marker, 1)[1]
    if text.startswith("backend/"):
        text = text[len("backend/"):]
    return text.lstrip("/")


def _package_for(rel_path: str) -> list[str]:
    parts = _normalize_rel_path(rel_path).split("/")
    if parts[-1] == "__init__.py":
        return parts[:-1]
    return parts[:-1]


def _resolve_relative(module: str | None, level: int, rel_path: str) -> str:
    if not level:
        return module or ""
    pkg = _package_for(rel_path)
    up = level - 1
    if up > len(pkg):
        return module or ""
    base = pkg[:len(pkg) - up] if up else pkg
    parts = [p for p in base if p not in ("", "__init__.py")]
    if module:
        parts.extend(module.split("."))
    return ".".join(parts)


_COMPOUND_CONTAINERS = (
    ast.If, ast.Try, getattr(ast, "TryStar", ast.Try),
    ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While,
    ast.ClassDef, getattr(ast, "Match", type(())),
)


def _module_scope_statements(tree: ast.AST):
    """Simple statements executed at module import time, excluding function and TYPE_CHECKING bodies.

    Compound statements are traversed for their runtime-executed child statements rather than
    yielded themselves, so walking a yielded statement never descends into a method body.
    """
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, _COMPOUND_CONTAINERS):
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
                stack.extend(node.orelse)
                continue
            if isinstance(node, ast.If):
                stack.extend(node.body)
                stack.extend(node.orelse)
            elif isinstance(node, ast.Try):
                stack.extend(node.body)
                stack.extend(node.orelse)
                stack.extend(node.finalbody)
                for handler in node.handlers:
                    stack.extend(handler.body)
            elif isinstance(node, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                stack.extend(node.body)
                if getattr(node, "orelse", None):
                    stack.extend(node.orelse)
            elif isinstance(node, ast.ClassDef):
                stack.extend(node.body)
            else:
                for case in node.cases:
                    stack.extend(case.body)
        else:
            yield node


def _literal_call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts = []
        cur = func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Name) and cur.func.id == "__import__":
            return ".".join(reversed(parts))
    return None


def _dynamic_import_target(node: ast.Call) -> str | None:
    name = _literal_call_name(node)
    if name not in _DYNAMIC_IMPORT_CALLS or not node.args:
        return None
    arg = node.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _collect_module_imports(tree: ast.AST):
    """Yield `(lineno, imported_name, level)` for module-scope imports and literal dynamic calls."""
    for stmt in _module_scope_statements(tree):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                yield stmt.lineno, alias.name, 0
        elif isinstance(stmt, ast.ImportFrom):
            yield stmt.lineno, stmt.module or "", stmt.level
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                target = _dynamic_import_target(node)
                if target is not None:
                    yield node.lineno, target, 0


def _matches_root(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def find_startup_import_violations(source: str, rel_path: str) -> list[str]:
    """Return human-readable violations for eager heavy imports in `source` at `rel_path`.

    Only module-executed statements are inspected: imports inside functions/methods and inside
    `if TYPE_CHECKING:` blocks are allowed. Class bodies, try/if/with and literal
    `importlib.import_module("...")` / `__import__("...")` calls are inspected.
    """
    norm = _normalize_rel_path(rel_path)
    violations: list[str] = []
    try:
        tree = ast.parse(source, filename=norm)
    except SyntaxError as exc:
        return [f"{norm}:{exc.lineno}: syntax error: {exc.msg}"]

    for lineno, name, level in _collect_module_imports(tree):
        absolute = _resolve_relative(name, level, norm) if level else name
        label = f"{norm}:{lineno}"

        # Shared startup files: hard ban on optional runtimes and backend-local heavy modules.
        if norm in SHARED_STARTUP_FILES:
            if level and not absolute:
                continue
            roots = set(HARD_FORBIDDEN_ROOTS) | set(BACKEND_LOCAL_HEAVY_ROOTS)
            for root in sorted(roots):
                if _matches_root(absolute, root):
                    violations.append(f"{label}: module-level import of forbidden root {root!r}")
                    break
            else:
                first = absolute.split(".")[0]
                if (not level and first not in SHARED_MODULE_SCOPE_ALLOWED_ROOTS
                        and first not in sys.stdlib_module_names and first != "rve_backend"):
                    violations.append(f"{label}: module-level third-party import {absolute!r}")
            continue

        # torch_utils / backend_detect: torch is allowed, other heavy runtimes are not.
        if norm in TORCH_ALLOWED_NARROW_FILES:
            for root in sorted(NARROW_FORBIDDEN_ROOTS):
                if _matches_root(absolute, root):
                    violations.append(f"{norm}:{lineno}: module-level import of forbidden root {root!r}")
                    break
            continue

        # Spandrel architecture modules: einops.layers / einops._torch_specific at module top.
        if norm.startswith("rve_backend/pytorch/spandrel/architectures/") and norm.endswith(".py"):
            for root in ("einops.layers", "einops._torch_specific"):
                if _matches_root(absolute, root):
                    violations.append(f"{norm}:{lineno}: module-level import of forbidden root {root!r}")
                    break
            continue

        # Compile-frontend roots must only be imported inside build/export functions.
        if norm in ("rve_backend/pytorch/tensor_rt_handler.py", "rve_backend/pytorch/trt_runtime.py",
                    "rve_backend/pytorch/trt_engine_cache.py"):
            for root in ("torch._export", "torch.export"):
                if _matches_root(absolute, root):
                    violations.append(f"{norm}:{lineno}: module-level compile-frontend import {absolute!r}")
                    break
            continue

        # VSRArchs concrete models/helpers must load only with the PyTorch model path.
        if norm == "rve_backend/pytorch/upscale_model_wrapper.py":
            for root in ("rve_backend.pytorch.VSRArchs", "VSRArchs"):
                if _matches_root(absolute, root):
                    violations.append(f"{norm}:{lineno}: module-level import of forbidden root {root!r}")
                    break
            continue

    # Narrow-rule files must not construct BackendDetect or read CudaChecker().HAS_SYSTEM_CUDA
    # while the module is being imported.
    if norm in TORCH_ALLOWED_NARROW_FILES:
        for stmt in _module_scope_statements(tree):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Name) and fn.id == "BackendDetect":
                        violations.append(f"{norm}:{node.lineno}: module-level BackendDetect(...)")
                    elif isinstance(fn, ast.Attribute) and fn.attr == "HAS_SYSTEM_CUDA":
                        violations.append(f"{norm}:{node.lineno}: module-level HAS_SYSTEM_CUDA read")
                elif isinstance(node, ast.Attribute) and node.attr == "HAS_SYSTEM_CUDA":
                    if "CudaChecker" in ast.unparse(node.value):
                        violations.append(f"{norm}:{node.lineno}: module-level HAS_SYSTEM_CUDA read")
    return violations


def _is_deferred(violation: str) -> bool:
    for (rel_path, symbol), _wave in KNOWN_DEFERRED_STARTUP_IMPORTS.items():
        module = ".".join(symbol.split(".")[:-1])
        if violation.startswith(rel_path + ":") and module in violation:
            return True
    return False


def _real_tree_files() -> list[Path]:
    roots = {
        "rve_backend/pytorch/spandrel/architectures": list(
            (BACKEND_DIR / "rve_backend/pytorch/spandrel/architectures").rglob("*.py")
        ),
    }
    files = [BACKEND_DIR / p for p in SHARED_STARTUP_FILES]
    files += [BACKEND_DIR / p for p in (
        "rve_backend/pytorch/torch_utils.py",
        "rve_backend/utils/backend_detect.py",
        "rve_backend/pytorch/tensor_rt_handler.py",
        "rve_backend/pytorch/trt_runtime.py",
        "rve_backend/pytorch/trt_engine_cache.py",
        "rve_backend/pytorch/upscale_model_wrapper.py",
    ) if (BACKEND_DIR / p).exists()]
    files += roots["rve_backend/pytorch/spandrel/architectures"]
    return sorted({p for p in files if p.exists()})


# --- static AST guard: synthetic good/bad cases -----------------------------------------------

def test_base_render_video_torch_line_style_is_caught():
    source = "\n".join(["# header"] * 14 + ["import torch"])
    violations = find_startup_import_violations(source, "backend/rve_backend/render_video.py")
    assert any("rve_backend/render_video.py:15" in v and "'torch'" in v for v in violations), violations


def test_synthetic_bad_module_scope_imports():
    cases = (
        ("import torchvision\n", "rve_backend/pytorch/torch_utils.py", "torchvision"),
        ("from einops.layers.torch import Rearrange\n",
         "rve_backend/pytorch/spandrel/architectures/DAT/__arch/dat.py", "einops.layers"),
        ("import torch_tensorrt\n", "rve_backend/render_video.py", "torch_tensorrt"),
        ("try:\n    import torch\nexcept ImportError:\n    pass\n",
         "rve_backend/io/ffmpeg_read.py", "'torch'"),
        ("from .VSRArchs.AnimeSR.animesr_arch import AnimeSR\n",
         "rve_backend/pytorch/upscale_model_wrapper.py", "rve_backend.pytorch.VSRArchs"),
        ("from torch._export.converter import TS2EPConverter\n",
         "rve_backend/pytorch/tensor_rt_handler.py", "compile-frontend"),
        ("import importlib\nimportlib.import_module('rve_backend.pytorch.upscale_torch')\n",
         "rve-backend.py", "rve_backend.pytorch.upscale_torch"),
        ("__import__('ncnn')\n", "rve_backend/render_video.py", "ncnn"),
        ("class C:\n    import torch\n", "rve_backend/render_video.py", "'torch'"),
        ("if True:\n    from ..pytorch.spandrel import ModelLoader\n",
         "rve_backend/io/ffmpeg_read.py", "rve_backend.pytorch.spandrel"),
        ("backendDetect = BackendDetect(probe_tensorrt=False)\n",
         "rve_backend/pytorch/torch_utils.py", "BackendDetect(...)"),
        ("HAS_SYSTEM_CUDA = CudaChecker().HAS_SYSTEM_CUDA\n",
         "rve_backend/utils/backend_detect.py", "HAS_SYSTEM_CUDA"),
    )
    for source, rel_path, expected in cases:
        violations = find_startup_import_violations(source, rel_path)
        assert any(expected in v for v in violations), (rel_path, expected, violations)


def test_synthetic_good_imports_are_allowed():
    cases = (
        ("def build():\n    import torch\n    return torch\n", "rve_backend/render_video.py"),
        ("class C:\n    def run(self):\n        from .io.ffmpeg_read import FFmpegRead\n", "rve_backend/render_video.py"),
        ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n", "rve_backend/render_video.py"),
        ("from __future__ import annotations\n", "rve_backend/render_video.py"),
        ("try:\n    import cv2\nexcept ImportError:\n    cv2 = None\n", "rve_backend/io/ffmpeg_read.py"),
        ("from .util import log\n", "rve_backend/io/ffmpeg_read.py"),
        ("import torch\n", "rve_backend/pytorch/torch_utils.py"),
        ("from torch.nn import Module\n", "rve_backend/pytorch/upscale_model_wrapper.py"),
        ("import numpy as np\n", "rve_backend/utils/scene_detect.py"),
        ("def export():\n    from torch._export.converter import TS2EPConverter\n",
         "rve_backend/pytorch/tensor_rt_handler.py"),
    )
    for source, rel_path in cases:
        assert find_startup_import_violations(source, rel_path) == [], (rel_path, source)


def test_real_tree_static_rules_have_only_documented_deferred_entries():
    all_violations = []
    for path in _real_tree_files():
        rel = path.relative_to(BACKEND_DIR).as_posix()
        all_violations.extend(find_startup_import_violations(path.read_text(), rel))
    remaining = [v for v in all_violations if not _is_deferred(v)]
    assert remaining == [], remaining
    deferred = [v for v in all_violations if _is_deferred(v)]
    assert deferred == [], deferred


# --- subprocess recording-finder import traces -----------------------------------------------

_STUB_PRELUDE = r'''
import json, sys, types, importlib.util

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

STUB_ROOTS = frozenset((
    "torch", "torchvision", "cupy", "ncnn", "cv2", "einops", "safetensors", "sympy",
))

def _make_stub(fullname):
    if fullname == "torch.nn":
        return _FakeNN(fullname)
    mod = _FakeModule(fullname, package=True)
    if fullname == "torch":
        mod.Tensor = type("Tensor", (), {})
        mod.device = _Anything()
        mod.dtype = _Anything()
        mod.Stream = _Anything()
        mod.inference_mode = lambda *a, **k: (lambda f: f)
        mod.no_grad = lambda *a, **k: _Anything()
        mod.__version__ = "2.0.0-fake"
        mod.cuda = _FakeModule("torch.cuda")
        mod.cuda.is_available = lambda: False
        mod.backends = _FakeModule("torch.backends")
        mod.backends.mps = _FakeModule("torch.backends.mps")
        mod.backends.mps.is_available = lambda: False
        mod.xpu = _FakeModule("torch.xpu")
        mod.xpu.is_available = lambda: False
        mod.jit = _FakeModule("torch.jit")
        mod.autograd = _FakeModule("torch.autograd")
        mod.autograd.Function = type("Function", (), {})
    if fullname == "sympy":
        mod.false = False
    return mod

requested = []

class _StubLoader:
    def __init__(self, fullname): self.fullname = fullname
    def create_module(self, spec): return _make_stub(self.fullname)
    def exec_module(self, module): pass

class _RecordingFinder:
    def find_spec(self, fullname, path=None, target=None):
        requested.append(fullname)
        if fullname.split(".")[0] in STUB_ROOTS:
            return importlib.util.spec_from_loader(
                fullname, _StubLoader(fullname), is_package=True)
        return None

sys.meta_path.insert(0, _RecordingFinder())
'''


def _run_trace(paths: tuple[str, ...]) -> dict:
    body = textwrap.dedent("""
        import importlib, json, sys
        for _name in TARGETS:
            importlib.import_module(_name)
        print("__TRACE_JSON__" + json.dumps({
            "requested": requested,
            "src_modules": sorted(n for n in sys.modules if n.startswith("rve_backend.")),
        }))
    """)
    script = _STUB_PRELUDE + "\nTARGETS = " + repr(list(paths)) + "\n" + body
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(BACKEND_DIR)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"trace failed ({proc.returncode})\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    marker = "__TRACE_JSON__"
    line = next(l for l in proc.stdout.splitlines() if l.startswith(marker))
    return json.loads(line[len(marker):])


@pytest.fixture(scope="module")
def baseline():
    data = json.loads(BASELINE_PATH.read_text())
    assert data["schema_version"] == 1
    assert data["environment"] == ENVIRONMENT_ID
    return data["paths"]


def _assert_trace(path_key: str, paths: tuple[str, ...], baseline: dict,
                  required: tuple[str, ...], forbidden: tuple[str, ...]) -> dict:
    spec = baseline[path_key]
    trace = _run_trace(paths)
    requested = trace["requested"]
    roots = {name.split(".")[0] for name in requested}
    for name in required:
        assert name.split(".")[0] in roots, f"{path_key}: required root {name!r} not requested"
        assert name in requested, f"{path_key}: required module {name!r} not requested"
    for name in forbidden:
        assert name not in roots, f"{path_key}: forbidden root {name!r} requested: {requested}"
        assert not any(n == name or n.startswith(name + ".") for n in requested), (
            f"{path_key}: forbidden import under {name!r} requested: {requested}"
        )
    allowed_third_party = set(spec["allowed_third_party_roots"])
    observed_third_party = {
        r for r in roots
        if r.isidentifier() and r != "rve_backend" and not r.startswith("_")
    }
    assert observed_third_party <= allowed_third_party, (
        f"{path_key}: new third-party roots outside baseline: "
        f"{sorted(observed_third_party - allowed_third_party)}"
    )
    assert set(trace["src_modules"]) <= set(spec["baseline_src_modules"]), (
        f"{path_key}: new src modules outside baseline: "
        f"{sorted(set(trace['src_modules']) - set(spec['baseline_src_modules']))}"
    )
    assert {r.split(".")[0] for r in spec["required_roots"]} <= roots, (
        f"{path_key}: baseline required roots missing: "
        f"{sorted({r.split('.')[0] for r in spec['required_roots']} - roots)}"
    )
    assert set(spec["required_roots"]) <= set(requested), (
        f"{path_key}: baseline required modules missing: "
        f"{sorted(set(spec['required_roots']) - set(requested))}"
    )
    return trace


def test_ncnn_import_trace(baseline):
    _assert_trace(
        "ncnn_import",
        ("rve_backend.render_video", "rve_backend.io.ffmpeg_read", "rve_backend.io.ffmpeg_write", "rve_backend.utils.scene_detect"),
        baseline,
        required=("rve_backend", "numpy", "cv2"),
        forbidden=(
            "torch", "torchvision", "cupy", "ncnn", "rife_ncnn_vulkan_python",
            "upscale_ncnn_py", "torch_tensorrt", "tensorrt", "tensorrt_rtx",
            "einops", "safetensors", "rve_backend.pytorch.spandrel", "rve_backend.pytorch.upscale_torch",
            "rve_backend.pytorch.upscale_model_wrapper",
        ),
    )


def test_pytorch_model_import_trace(baseline):
    trace = _assert_trace(
        "pytorch_model_import",
        ("rve_backend.pytorch.upscale_torch",),
        baseline,
        required=("rve_backend", "torch"),
        forbidden=(
            "torch_tensorrt", "tensorrt", "tensorrt_rtx", "torchvision", "cupy",
            "ncnn", "rife_ncnn_vulkan_python", "upscale_ncnn_py", "rve_backend.pytorch.spandrel",
            "torch._dynamo", "torch._inductor",
        ),
    )
    assert not any(n.startswith("torch._dynamo") or n.startswith("torch._inductor")
                   for n in trace["requested"])


def test_spandrel_import_trace(baseline):
    trace = _assert_trace(
        "spandrel_import",
        ("rve_backend.pytorch.spandrel",),
        baseline,
        required=("rve_backend", "torch", "rve_backend.pytorch.spandrel"),
        forbidden=(
            "torchvision", "cupy", "ncnn", "torch_tensorrt", "tensorrt", "tensorrt_rtx",
            "einops.layers", "einops._torch_specific", "torch._dynamo", "torch._inductor",
        ),
    )
    # The spandrel registry imports architecture packages on startup; ratchet those against the
    # checked-in baseline so no new architecture module is added to the eager import graph.
    arch_modules = {n for n in trace["src_modules"]
                    if n.startswith("rve_backend.pytorch.spandrel.architectures.")}
    assert arch_modules <= set(baseline["spandrel_import"]["baseline_src_modules"]), (
        sorted(arch_modules - set(baseline["spandrel_import"]["baseline_src_modules"]))
    )


def test_pytorch_wrapper_import_trace(baseline):
    trace = _assert_trace(
        "pytorch_wrapper_import",
        ("rve_backend.pytorch.upscale_model_wrapper",),
        baseline,
        required=("rve_backend", "torch"),
        forbidden=("rve_backend.pytorch.VSRArchs", "torch_tensorrt", "tensorrt", "torchvision", "cupy", "ncnn"),
    )
    assert not any(n.startswith("rve_backend.pytorch.VSRArchs") for n in trace["requested"])
