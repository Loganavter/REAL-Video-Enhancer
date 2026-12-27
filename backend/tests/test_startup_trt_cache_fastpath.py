"""W3b fastpath: metadata-backed TensorRT cache-hit shell and fail-closed fallbacks.

Pure stdlib + fake torch/spandrel/TensorRT modules inside fresh subprocesses; no GPU,
no weights, no site-packages imports. Each case gets its own temporary directory and
its own interpreter process, so no global test state leaks between cases.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent


_HARNESS = r'''
import contextlib, json, os, sys, time, types
from pathlib import Path

SPEC = json.loads(os.environ["RVE_TEST_SPEC"])
os.environ.setdefault("RVE_NO_HEAD_PAD", "0")
os.environ.setdefault("RVE_MODEL_SCALE_PROBE", "1")
WORK = Path(os.environ["RVE_TEST_DIR"])
WORK.mkdir(parents=True, exist_ok=True)
STATE = {"counts": {}, "logs": [], "phase_marks": [], "errors": []}

def count(key):
    STATE["counts"][key] = STATE["counts"].get(key, 0) + 1

def fake_log(message, *a, **k):
    text = str(message)
    STATE["logs"].append(text)
    if text.startswith("phase: "):
        STATE["phase_marks"].append(text)
    print("BACKEND: " + text, flush=True)

class _Mod(types.ModuleType):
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

class _Anything:
    def __call__(self, *a, **k): return _Anything()
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()
    def __enter__(self): return self
    def __exit__(self, *a): return False

class _Tensor:
    def __init__(self, shape, dtype=None, device=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
    def numel(self):
        n = 1
        for dim in self.shape:
            n *= int(dim)
        return n
    def to(self, *a, **k):
        dtype = k.get("dtype", self.dtype)
        device = k.get("device", self.device)
        for item in a:
            if item in ("fp16", "fp32"):
                dtype = item
            else:
                device = item
        return _Tensor(self.shape, dtype, device)

class _FakeModule:
    def __init__(self, scale=2):
        self.scale = scale
        self._params = [_Tensor((8, 3, 3, 3))]
    def parameters(self):
        return iter(self._params)
    def eval(self):
        return self
    def train(self, mode=True):
        return self
    def to(self, *a, **k):
        count("model_to")
        return self
    def named_modules(self):
        return iter([])
    def __call__(self, x, *a, **k):
        count("model_forward")
        return _Tensor((x.shape[0], x.shape[1], x.shape[-2] * self.scale,
                        x.shape[-1] * self.scale), dtype=getattr(x, "dtype", None))

class _Engine:
    def __init__(self, tag="E"):
        self.tag = tag
    def eval(self):
        return self
    def __call__(self, *args, **kwargs):
        count("engine_forward")
        first = args[0] if args else None
        STATE["engine_input_dtype"] = getattr(first, "dtype", None)
        return first

_torch = _Mod("torch", package=True)
_torch.float16 = "fp16"
_torch.float32 = "fp32"
_torch.Tensor = _Tensor
_torch.inference_mode = lambda *a, **k: (lambda f: f)
_torch.no_grad = lambda *a, **k: (lambda f: f) if (a and callable(a[0])) else contextlib.nullcontext()
_torch.zeros = lambda *shape, **kw: _Tensor(shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape,
                                           kw.get("dtype"), kw.get("device"))
_torch.randn = lambda *shape, **kw: _Tensor(shape, kw.get("dtype"), kw.get("device"))
_torch.cat = lambda parts, dim=1: parts[0]
_torch.set_float32_matmul_precision = lambda *a, **k: None
_torch.set_grad_enabled = lambda *a, **k: None
_torch.cuda = _Mod("torch.cuda")
_torch.cuda.get_device_name = lambda device: "FakeGPU"
_torch.cuda.get_device_capability = lambda device: (8, 9)
_torch.cuda.empty_cache = lambda: None
_torch.cuda.synchronize = lambda: None
_torch.export = _Mod("torch.export")
_torch.export.Dim = lambda name, **kw: name
_nn = _Mod("torch.nn", package=True)
_nn.Module = _FakeModule
_nn.Conv2d = type("Conv2d", (), {})
_nn.functional = _Mod("torch.nn.functional")
_torch.nn = _nn
_torch.load = lambda *a, **k: (count("torch_load"), {})[1]

sys.modules.update({
    "torch": _torch, "torch.nn": _nn, "torch.nn.functional": _nn.functional,
})

_util = _Mod("rve_backend.utils.util")
_util.log = fake_log
_util.CudaChecker = lambda: types.SimpleNamespace(HAS_PYTORCH_CUDA=True)
sys.modules["rve_backend.utils.util"] = _util
sys.modules["rve_backend.utils.frame"] = _Mod("rve_backend.utils.frame")

class _TorchUtils:
    def __init__(self, **kw): pass
    def handle_device(self, device, gpu_id=0): return "cuda:0"
    def handle_precision(self, precision): return "fp16" if precision == "fp16" else "fp32"
    @contextlib.contextmanager
    def run_stream(self, stream): yield
    def init_stream(self, gpu_id=0): return object()
    @staticmethod
    def clear_cache(): pass
    def sync_all_streams(self): pass
_tu = _Mod("rve_backend.pytorch.torch_utils")
_tu.TorchUtils = _TorchUtils
sys.modules["rve_backend.pytorch.torch_utils"] = _tu

_version = types.ModuleType("rve_backend.version")
_version.__version__ = "2.4.1-dev16"
sys.modules["rve_backend.version"] = _version

# Real cache module (pure stdlib) and real wrapper module over the fake torch.
import importlib
cache = importlib.import_module("rve_backend.pytorch.trt_engine_cache")
wrapper_mod = importlib.import_module("rve_backend.pytorch.upscale_model_wrapper")
HEADPAD = int(SPEC.get("headpad", 8))
SCALE = int(SPEC.get("model_scale", 2))
wrapper_mod.pad_head_channels = lambda model, multiple=8: (count("pad_head_channels"), (model, HEADPAD))[1]
_UpscaleModelWrapper = wrapper_mod.UpscaleModelWrapper
_orig_probe = _UpscaleModelWrapper._UpscaleModelWrapper__probe_scale

def _counting_probe(self, size=64):
    count("scale_probe")
    return _orig_probe(self, size)
_UpscaleModelWrapper._UpscaleModelWrapper__probe_scale = _counting_probe

_Descriptor = type("ImageModelDescriptor", (), {})

class _ModelLoader:
    def load_from_file(self, path):
        count("ModelLoader.load_from_file")
        desc = _Descriptor()
        desc.scale = SCALE
        desc.architecture = types.SimpleNamespace(name="RealESRGANer")
        desc.supports_half = True
        desc.model = _FakeModule(SCALE)
        return desc
_spandrel = _Mod("rve_backend.pytorch.spandrel")
_spandrel.ModelLoader = _ModelLoader
_spandrel.UnsupportedModelError = type("UnsupportedModelError", (Exception,), {})
_spandrel.ImageModelDescriptor = _Descriptor
sys.modules["rve_backend.pytorch.spandrel"] = _spandrel

_preflight = _Mod("rve_backend.pytorch.preflight")
_preflight.requires_strict_fp32 = lambda arch: False
_preflight.candidate_flavors = lambda **kw: ["standard"]
_preflight.generation_for_capability = lambda cap: 8
_preflight.format_decision = lambda d: "preflight decision: fast"
_decision = types.SimpleNamespace(flavor="standard", resolved="fast")
_preflight.resolve_preflight = lambda *a, **k: _decision
sys.modules["rve_backend.pytorch.preflight"] = _preflight

_adapter = _Mod("rve_backend.pytorch.trt_level_adapter")
_adapter.predict_build5_s = lambda *a, **k: None
_adapter.resolve_level = lambda *a, **k: 3
sys.modules["rve_backend.pytorch.trt_level_adapter"] = _adapter

_select = _Mod("rve_backend.pytorch.trt_runtime_select")
_select.current_selection_flavor = lambda p: None
_select.median_measured_build_s = lambda *a, **k: None
_select.ensure_runtime_flavor = lambda *a, **k: None
_select.profile_measured_overrides = lambda *a, **k: (None, None)
sys.modules["rve_backend.pytorch.trt_runtime_select"] = _select

_flavor = _Mod("rve_backend.pytorch.trt_flavor")
_flavor.FLAVOR_AUTO = "auto"
_flavor.FLAVORS = ("auto", "standard", "rtx")
_flavor.available_flavors = lambda: ["standard"]
_flavor.normalize_flavor = lambda x: x
sys.modules["rve_backend.pytorch.trt_flavor"] = _flavor

class _Handler:
    def __init__(self, model_parent_path, **kw):
        self.model_parent_path = str(model_parent_path)
        self.flavor = "standard"
        self.build_seconds = {}
        self.last_build_engine = None
        self.last_build_s = None
    def engine_path(self, name, kind=None):
        return os.path.join(self.model_parent_path,
                            name + cache.engine_appendix(self.flavor, kind or "torchscript",
                                                         _version.__version__))
    def check_engine_exists(self, name, kind=None):
        return os.path.isfile(self.engine_path(name, kind))
    def build_engine(self, model, dtype, device, **kw):
        count("build_engine")
        STATE["build_model_is_none"] = model is None
        return _Engine("built")
    def save_engine(self, engine, name, **kw):
        count("save_engine")
        Path(self.engine_path(name, kw.get("kind"))).write_bytes(b"rebuilt-engine")
    def load_engine_path(self, path):
        count("load_engine_path")
        data = Path(path).read_bytes()
        if b"corrupt" in data:
            raise RuntimeError("corrupt engine")
        return _Engine("cached")

_handler = _Mod("rve_backend.pytorch.tensor_rt_handler")
_handler.trt = types.SimpleNamespace(__version__="10.15.0")
_handler.torch_tensorrt = types.SimpleNamespace(__version__="2.15.0")
_handler._runtime_package_name = lambda: "tensorrt"
_handler._flavor_from_package_name = lambda name: "standard"
_handler.TorchTensorRTHandler = _Handler
_handler.load_engine_path = _Handler.load_engine_path

def _load_or_rebuild(handler, name, rebuild, *, kind=None):
    count("load_or_rebuild")
    path = Path(handler.engine_path(name, kind))
    if not path.exists():
        rebuild()
    try:
        return handler.load_engine_path(path)
    except Exception:
        count("quarantine")
        Path(str(path) + ".corrupt").write_bytes(path.read_bytes())
        path.unlink()
        rebuild()
        return handler.load_engine_path(path)
_handler.load_or_rebuild = _load_or_rebuild
sys.modules["rve_backend.pytorch.tensor_rt_handler"] = _handler

# --- fixture setup --------------------------------------------------------------------------------
model = WORK / SPEC.get("model_name", "2x_Custom_Anime.pth")
model.write_bytes(b"fake-model-weights")
stat = model.stat()

common = dict(
    flavor="standard", tensorrt_version="10.15.0", torch_tensorrt_version="2.15.0",
    model=model.name, precision="fp16", resolution="192x108", gpu="FakeGPU",
    opt_level=3, tiling="full", headpad=HEADPAD, appendix=_version.__version__,
)
identity = cache.EngineIdentity(**common)
filename = identity.filename()
STATE["identity_filename"] = filename
STATE["identity_key"] = identity.key
engines = {filename: identity.to_dict()}
metadata = cache.build_engine_metadata(
    model, model_scale=SCALE, arch_name="RealESRGANer", param_count=1234,
    precision="fp16", headpad=HEADPAD, inference_mode="spandrel", input_channels=3,
    env=SPEC.get("record_env", {"RVE_NO_HEAD_PAD": "0", "RVE_MODEL_SCALE_PROBE": "1"}),
)
metadata_map = {filename: metadata}

mutation = SPEC.get("mutation", "hit")
if mutation == "no_manifest":
    engines, metadata_map = {}, {}
elif mutation == "v1":
    cache.write_manifest(WORK, engines)
elif mutation == "corrupt":
    (WORK / cache.MANIFEST_FILENAME).write_text("{broken", encoding="utf-8")
elif mutation == "future_version":
    document = {"version": 99, "engines": engines, "engine_metadata": metadata_map}
    (WORK / cache.MANIFEST_FILENAME).write_text(json.dumps(document), encoding="utf-8")
elif mutation == "future_schema":
    metadata_map[filename] = dict(metadata, schema_version=2)
elif mutation == "partial_fields":
    entry = dict(metadata)
    del entry["input_channels"]
    metadata_map[filename] = entry
elif mutation == "invalid_precision":
    metadata_map[filename] = dict(metadata, precision="int8")
elif mutation == "env_changed":
    metadata_map[filename] = cache.build_engine_metadata(
        model, model_scale=SCALE, arch_name="RealESRGANer", param_count=1234,
        precision="fp16", headpad=HEADPAD, inference_mode="spandrel", input_channels=3,
        env={"RVE_NO_HEAD_PAD": "1", "RVE_MODEL_SCALE_PROBE": "1"},
    )
elif mutation == "identity_mismatch":
    engines[filename] = dict(identity.to_dict(), headpad=0)
elif mutation == "missing_engine_file":
    pass  # manifest written below, engine file omitted
elif mutation == "fingerprint_check_only":
    metadata_map[filename] = dict(metadata, model_fingerprint=dict(
        metadata["model_fingerprint"],
        sha256="0" * 64,
        size=metadata["model_fingerprint"]["size"] + 4096,
    ))
elif mutation == "ambiguous":
    other = cache.EngineIdentity(**dict(common, flavor="rtx"))
    engines[other.filename()] = other.to_dict()
    metadata_map[other.filename()] = dict(metadata, model_scale=4)

if mutation in ("no_manifest", "miss"):
    engines, metadata_map = {}, {}
elif mutation not in ("v1", "corrupt", "future_version"):
    cache.write_manifest_v2(WORK, engines, metadata_map)

if mutation != "missing_engine_file" and mutation not in ("no_manifest", "v1", "miss"):
    engine_file = WORK / cache.engine_file_path(WORK, identity)
    engine_file.parent.mkdir(parents=True, exist_ok=True)
    if mutation == "corrupt_engine":
        engine_file.write_bytes(b"bad corrupt engine")
    else:
        engine_file.write_bytes(b"cached-engine")

if mutation == "sha256_tamper":
    model.write_bytes(b"fake-model-weightZ")
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns))
if SPEC.get("changed_model"):
    model.write_bytes(b"different-model-weights")

# --- execute _load ---------------------------------------------------------------------------------
up = importlib.import_module("rve_backend.pytorch.upscale_torch")
_sp_check = sys.modules.get("rve_backend.pytorch.spandrel")
STATE["spandrel_is_fake"] = _sp_check is _spandrel
STATE["descriptor_is_type"] = isinstance(getattr(_sp_check, "ImageModelDescriptor", None), type)
kwargs = dict(
    modelPath=str(model), backend="tensorrt", preflight="fast",
    width=192, height=108, trt_static_shape=True, trt_optimization_level=3,
    precision="fp16", allow_fastpath_shell=SPEC.get("allow_fastpath_shell", True),
)
if SPEC.get("int8Fit"):
    kwargs["int8_fit"] = SPEC["int8Fit"]
try:
    opt = up.UpscalePytorch(**kwargs)
    STATE["constructed"] = True
    wrapper = opt.upscale_model_wrapper
    STATE["wrapper_shell"] = bool(wrapper.is_fastpath_shell())
    STATE["scale"] = opt.getScale()
    STATE["wrapper_scale"] = wrapper.get_scale()
    STATE["wrapper_arch"] = wrapper.get_arch_name()
    STATE["wrapper_params"] = wrapper.get_param_count()
    STATE["wrapper_headpad"] = wrapper.get_head_pad()
    STATE["wrapper_precision"] = wrapper.get_precision()
    STATE["wrapper_model"] = wrapper.get_model()
    STATE["wrapper_inference_mode"] = wrapper.get_inference_mode()
    STATE["wrapper_input_channels"] = wrapper.get_input_channels()
    STATE["dummy_input_shape"] = wrapper.get_dummy_input(192, 108).shape
    # Frame-like invocation with dtype cast round-trip (no real torch tensors).
    before = STATE["counts"].get("engine_forward", 0)
    tensor = _Tensor((1, 3, 108, 192), dtype="fp32")
    out = wrapper(tensor)
    STATE["callable_ok"] = (STATE["counts"].get("engine_forward", 0) == before + 1
                            and isinstance(out, _Tensor) and out.dtype == "fp32"
                            and STATE["engine_input_dtype"] == "fp16")
    wrapper.set_precision("fp32")
    STATE["dtype_cast_ok"] = wrapper.get_precision() == "fp32"
    wrapper.set_precision("fp16")
    STATE["load_state_dict_refused"] = False
    if wrapper.is_fastpath_shell():
        try:
            wrapper.load_state_dict({})
        except RuntimeError:
            STATE["load_state_dict_refused"] = True
    if SPEC.get("hot_reload"):
        opt.hotUnload()
        STATE["after_unload"] = opt.upscale_model_wrapper is None
        opt.hotReload()
        STATE["after_reload_shell"] = bool(opt.upscale_model_wrapper.is_fastpath_shell())
except Exception as error:
    import traceback
    STATE["constructed"] = False
    STATE["error"] = f"{type(error).__name__}: {error}"
    STATE["traceback"] = traceback.format_exc()

(WORK / "state.json").write_text(json.dumps(STATE, indent=1, default=str), encoding="utf-8")
print("PROBE_OK", flush=True)
'''


def _run_case(tmp_path: Path, spec: dict, *, env_overrides: dict | None = None) -> dict:
    work = tmp_path / "case"
    work.mkdir(exist_ok=True)
    (work / "state.json").unlink(missing_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(BACKEND_DIR)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RVE_TEST_SPEC"] = json.dumps(spec)
    env["RVE_TEST_DIR"] = str(work)
    for key in ("RVE_NO_HEAD_PAD", "RVE_MODEL_SCALE_PROBE", "RVE_RAW_TRT",
                "RVE_TRT_FASTPATH", "RVE_TRT_FASTPATH_SHA256"):
        env.pop(key, None)
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", _HARNESS],
        cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "PROBE_OK" in proc.stdout, proc.stdout + "\n" + proc.stderr
    state = json.loads((work / "state.json").read_text(encoding="utf-8"))
    state["stdout"] = proc.stdout
    return state


def _assert_shell_hit(state, *, expected_loads=1, expected_phases=4):
    assert state["constructed"], state
    assert state["wrapper_shell"] is True
    assert state["counts"].get("ModelLoader.load_from_file", 0) == 0
    assert state["counts"].get("torch_load", 0) == 0
    assert state["counts"].get("pad_head_channels", 0) == 0
    assert state["counts"].get("scale_probe", 0) == 0
    assert state["counts"].get("model_forward", 0) == 0
    assert state["counts"].get("build_engine", 0) == 0
    assert state["counts"].get("save_engine", 0) == 0
    assert state["counts"].get("load_or_rebuild", 0) == expected_loads
    assert state["wrapper_model"] is None
    assert state["wrapper_scale"] == 2
    assert state["scale"] == 2
    assert state["wrapper_arch"] == "RealESRGANer"
    assert state["wrapper_params"] == 1234
    assert state["wrapper_headpad"] == 8
    assert state["wrapper_precision"] == "fp16"
    assert state["wrapper_inference_mode"] == "spandrel"
    assert state["wrapper_input_channels"] == 3
    assert state["dummy_input_shape"] == [1, 3, 108, 192]
    assert state["callable_ok"] is True
    assert state["dtype_cast_ok"] is True
    assert state["load_state_dict_refused"] is True
    assert len(state["phase_marks"]) == expected_phases


def _assert_full_fallback(state, *, expect_log):
    assert state["constructed"], state
    assert state["wrapper_shell"] is False
    assert state["counts"].get("ModelLoader.load_from_file", 0) >= 1
    assert state["counts"].get("scale_probe", 0) >= 1
    assert any(expect_log in line for line in state["logs"]), state["logs"]
    assert len(state["phase_marks"]) == 4, state["phase_marks"]
    assert state["callable_ok"] is True


def test_hit_uses_metadata_shell_skips_weights_and_probe(tmp_path):
    state = _run_case(tmp_path, {"mutation": "hit"})
    _assert_shell_hit(state)
    assert [line.rsplit(" ", 2)[0] for line in state["phase_marks"]] == [
        "phase: model wrapper", "phase: trt runtime import",
        "phase: trt preflight", "phase: engine load"]
    assert any("trt cache fastpath: metadata-backed wrapper" in line for line in state["logs"])


def test_hot_unload_and_reload_reuse_the_shell(tmp_path):
    state = _run_case(tmp_path, {"mutation": "hit", "hot_reload": True})
    _assert_shell_hit(state, expected_loads=2, expected_phases=8)
    assert state["after_unload"] is True
    assert state["after_reload_shell"] is True
    assert state["counts"].get("ModelLoader.load_from_file", 0) == 0
    assert len(state["phase_marks"]) == 8
    assert state["phase_marks"][0].startswith("phase: model wrapper ")
    assert state["phase_marks"][4].startswith("phase: model wrapper ")


@pytest.mark.parametrize("mutation,expected_reason", [
    ("no_manifest", "manifest absent"),
    ("v1", "manifest version"),
    ("corrupt", "manifest corrupt"),
    ("future_version", "manifest version"),
    ("future_schema", "future metadata schema_version"),
    ("partial_fields", "invalid engine metadata"),
    ("invalid_precision", "invalid precision"),
    ("env_changed", "env flags changed"),
    ("identity_mismatch", "engine identity mismatch"),
    ("missing_engine_file", "engine file"),
    ("fingerprint_check_only", "no verified engine metadata"),
    ("ambiguous", "ambiguous engine metadata"),
])
def test_every_rejection_class_falls_back_to_full_path(tmp_path, mutation, expected_reason):
    state = _run_case(tmp_path, {"mutation": mutation})
    _assert_full_fallback(state, expect_log=expected_reason)
    assert any("trt cache fastpath:" in line for line in state["logs"])


def test_changed_same_basename_model_never_loads_stale_engine(tmp_path):
    state = _run_case(tmp_path, {"mutation": "hit", "changed_model": True})
    _assert_full_fallback(state, expect_log="trt engine metadata for")
    assert state["counts"].get("build_engine", 0) >= 1
    assert state["counts"].get("save_engine", 0) >= 1
    assert state["counts"].get("load_or_rebuild", 0) == 1
    assert not (tmp_path / "case" / (state["identity_filename"] + ".corrupt")).exists()


def test_corrupt_cached_engine_quarantines_and_rebuilds_with_full_model(tmp_path):
    state = _run_case(tmp_path, {"mutation": "corrupt_engine"})
    assert state["constructed"]
    assert state["wrapper_shell"] is False
    assert state["counts"].get("ModelLoader.load_from_file", 0) >= 1
    assert state["counts"].get("quarantine", 0) == 1
    assert state["counts"].get("build_engine", 0) == 1
    assert state["counts"].get("save_engine", 0) == 1
    assert any("cached engine rebuild required" in line for line in state["logs"])
    manifest = json.loads((tmp_path / "case" / "trt_engine_manifest.json").read_text())
    assert manifest["version"] == 2
    assert state["identity_filename"] in manifest["engine_metadata"]
    assert manifest["engine_metadata"][state["identity_filename"]]["param_count"] == 216


def test_cold_miss_builds_engine_and_records_metadata(tmp_path):
    state = _run_case(tmp_path, {"mutation": "miss"})
    assert state["constructed"]
    assert state["wrapper_shell"] is False
    assert state["counts"].get("ModelLoader.load_from_file", 0) == 1
    assert state["counts"].get("build_engine", 0) == 1
    assert state["counts"].get("save_engine", 0) == 1
    manifest = json.loads((tmp_path / "case" / "trt_engine_manifest.json").read_text())
    assert manifest["version"] == 2
    assert state["identity_filename"] in manifest["engines"]
    assert state["identity_filename"] in manifest["engine_metadata"]


def test_default_sha256_on_hit_rejects_tampered_model_and_rebuilds(tmp_path):
    # Default env: changed bytes with untouched size+mtime_ns must never use the shell
    # or the stale engine, and must rebuild + record the new sha256.
    state = _run_case(tmp_path, {"mutation": "sha256_tamper"})
    assert state["constructed"]
    assert state["wrapper_shell"] is False
    assert state["counts"].get("ModelLoader.load_from_file", 0) == 1
    assert state["counts"].get("build_engine", 0) == 1
    assert state["counts"].get("save_engine", 0) == 1
    assert any("sha256" in line for line in state["logs"])
    manifest = json.loads((tmp_path / "case" / "trt_engine_manifest.json").read_text())
    recorded = manifest["engine_metadata"][state["identity_filename"]]["model_fingerprint"]
    assert recorded["sha256"] != "0" * 64


def test_explicit_sha256_opt_out_keeps_diagnostic_cheap_gate(tmp_path):
    state = _run_case(tmp_path, {"mutation": "sha256_tamper"},
                      env_overrides={"RVE_TRT_FASTPATH_SHA256": "0"})
    assert state["constructed"]
    assert state["wrapper_shell"] is True
    assert state["counts"].get("build_engine", 0) == 0


def test_int8_and_fast_disabled_shell_and_raw_plan_refusal(tmp_path):
    for int8_fit in ("int8", "auto"):
        state = _run_case(tmp_path, {"mutation": "hit", "int8Fit": int8_fit})
        assert state["constructed"] and state["wrapper_shell"] is False
        assert state["counts"].get("ModelLoader.load_from_file", 0) == 1
    state = _run_case(tmp_path, {"mutation": "hit"},
                      env_overrides={"RVE_RAW_TRT": "1"})
    assert state["constructed"] and state["wrapper_shell"] is False
    assert state["counts"].get("ModelLoader.load_from_file", 0) == 1
    state = _run_case(tmp_path, {"mutation": "hit"},
                      env_overrides={"RVE_TRT_FASTPATH": "0"})
    assert state["constructed"] and state["wrapper_shell"] is False


def test_render_video_quality_preset_and_int8_fit_gate_shell_allowance():
    import ast
    source = (BACKEND_DIR / "rve_backend" / "render_video.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "Render")
    fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
              and node.name == "upscalePytorchObject")
    assert "allow_fastpath_shell" in ast.unparse(fn)
    assert "resolve_int8_fit" in ast.unparse(fn)
