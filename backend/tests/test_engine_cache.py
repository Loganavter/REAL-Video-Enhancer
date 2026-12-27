"""Engine identity, flavor-aware filenames/cleanup, manifest, load fallback and compile guards.

Pure tests: the TensorRT/torch modules are fakes in ``sys.modules``; nothing imports a real
GPU stack. Files live under pytest's ``tmp_path``.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO / "backend" / "rve_backend" / "pytorch" / "trt_engine_cache.py"
RVE_VERSION = "2.4.1-dev16"


def _load_cache_module():
    spec = importlib.util.spec_from_file_location("rve_trt_engine_cache_under_test", CACHE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cache = _load_cache_module()


def _identity(**overrides):
    base = dict(
        flavor="standard",
        tensorrt_version="10.15.0",
        torch_tensorrt_version="2.15.0",
        model="2x_Custom_Anime.pth",
        precision="fp16",
        resolution="1920x1080",
        gpu="NVIDIA GeForce RTX 4060 Ti",
        opt_level=5,
        tiling="full",
        headpad=8,
        workspace=0,
        kind=cache.KIND_TORCHSCRIPT,
        appendix=RVE_VERSION,
    )
    base.update(overrides)
    return cache.EngineIdentity(**base)


# --- identity / filename -------------------------------------------------------------------------
def test_identity_key_changes_for_every_cache_relevant_field():
    base = _identity()
    variants = [
        _identity(flavor="rtx"),
        _identity(tensorrt_version="10.12.0"),
        _identity(torch_tensorrt_version="2.7.0"),
        _identity(model="4x_Remacri.pth"),
        _identity(precision="fp32"),
        _identity(resolution="1280x720"),
        _identity(dynamic_bounds="min-128x128_opt-1920x1080_max-1920x1920", resolution=""),
        _identity(opt_level=3),
        _identity(tiling="moderate"),
        _identity(headpad=0),
        _identity(prelu=cache.PRELU_REWRITE_TAG),
        _identity(workspace=1024),
        _identity(kind=cache.KIND_RAW),
        _identity(scale=2),
        _identity(ensemble=True),
        _identity(variant="encode"),
        _identity(appendix="2.4.0"),
    ]
    keys = {base.key}
    for variant in variants:
        assert variant.key not in keys, variant
        keys.add(variant.key)
    assert base.key == _identity().key


def test_engine_filename_carries_flavor_kind_versions_and_rve_appendix():
    identity = _identity(flavor="rtx", kind=cache.KIND_RAW)
    name = identity.filename()
    assert name.startswith("2x_Custom_Anime.pth_fp16_NVIDIA GeForce RTX 4060 Ti_trt-10.15.0_torch_tensorrt-2.15.0")
    assert "_trt-10.15.0" in name
    assert "_torch_tensorrt-2.15.0" in name
    assert "_opt-5" in name
    assert "_tiling-full" in name
    assert "_headpad8" in name
    assert cache.prelu_rewrite_tag("rtx") == cache.PRELU_REWRITE_TAG
    assert cache.prelu_rewrite_tag("standard") == ""
    assert cache.prelu_rewrite_tag("rtx", env={cache.PRELU_REWRITE_ENV: "1"}) == ""
    tagged = _identity(flavor="rtx", prelu=cache.PRELU_REWRITE_TAG).filename()
    assert f"_prelu-{cache.PRELU_REWRITE_TAG}" in tagged
    assert "_flavor-rtx" in name
    assert "_kind-raw" in name
    assert "_1920x1080" in name
    assert f"_{RVE_VERSION}_flavor-rtx_kind-raw.engine" in name
    appendix = cache.engine_appendix("standard", cache.KIND_TORCHSCRIPT, RVE_VERSION)
    assert appendix == f"_{RVE_VERSION}_flavor-standard_kind-torchscript.engine"


def test_parse_helpers_read_new_tokens_back():
    name = _identity(flavor="rtx", kind=cache.KIND_RAW).filename()
    assert cache.parse_engine_flavor(name) == "rtx"
    assert cache.parse_engine_kind(name) == "raw"
    assert cache.parse_engine_tensorrt_version(name) == "10.15.0"
    assert cache.parse_engine_torch_tensorrt_version(name) == "2.15.0"
    legacy = "x_fp16_NVIDIA GeForce RTX 4060 Ti_trt-10.12.0.36_torch_tensorrt-2.7.0_1920x1080.engine"
    assert cache.parse_engine_flavor(legacy) is None
    assert cache.parse_engine_kind(legacy) is None
    assert "raw" in _identity(kind=cache.KIND_RAW).filename()


def test_invalid_flavor_or_kind_rejected():
    with pytest.raises(ValueError):
        cache.engine_appendix("auto")
    with pytest.raises(ValueError):
        cache.engine_appendix("standard", "onnx")
    with pytest.raises(ValueError):
        _identity(flavor="other")
    with pytest.raises(ValueError):
        _identity(kind="plan")


# --- manifest ------------------------------------------------------------------------------------
def test_manifest_round_trips_and_ignores_corruption(tmp_path):
    first = _identity()
    second = _identity(flavor="rtx", kind=cache.KIND_RAW)
    path = cache.update_manifest(tmp_path, first)
    assert Path(path).is_file()
    cache.update_manifest(tmp_path, second)
    entries = cache.read_manifest(tmp_path)
    assert set(entries) == {first.filename(), second.filename()}
    assert entries[first.filename()]["flavor"] == "standard"
    assert entries[second.filename()]["kind"] == "raw"
    assert cache.EngineIdentity.from_dict(entries[second.filename()]) == second

    (tmp_path / cache.MANIFEST_FILENAME).write_text("{broken", encoding="utf-8")
    assert cache.read_manifest(tmp_path) == {}


# --- flavor+version scoped cleanup ---------------------------------------------------------------
def _write(directory: Path, name: str, content: bytes = b"x"):
    path = directory / name
    path.write_bytes(content)
    return path


def test_cleanup_deletes_only_stale_same_flavor_files_and_preserves_rtx(tmp_path):
    current_std = _identity().filename()
    stale_old_trt = _identity(tensorrt_version="10.12.0").filename()
    stale_old_tt = _identity(torch_tensorrt_version="2.7.0").filename()
    stale_old_rve = _identity(appendix="2.4.0").filename()
    current_rtx = _identity(flavor="rtx").filename()
    stale_rtx = _identity(flavor="rtx", tensorrt_version="10.12.0", appendix="2.4.0").filename()
    legacy = "model_fp16_NVIDIA GeForce RTX 4060 Ti_trt-10.12.0_torch_tensorrt-2.7.0_1920x1080.engine"
    raw_plan_current = _identity(kind=cache.KIND_RAW).filename() + ".plan"
    raw_plan_stale = _identity(kind=cache.KIND_RAW, tensorrt_version="10.12.0").filename() + ".plan"
    for name in (current_std, stale_old_trt, stale_old_tt, stale_old_rve, current_rtx,
                 stale_rtx, legacy, raw_plan_current, raw_plan_stale):
        _write(tmp_path, name)
    _write(tmp_path, "model.pth", b"not an engine")
    _write(tmp_path, cache.MANIFEST_FILENAME, b"{}")

    removed = cache.cleanup_stale_engines(
        tmp_path,
        flavor="standard",
        tensorrt_version="10.15.0",
        torch_tensorrt_version="2.15.0",
        rve_version=RVE_VERSION,
    )
    assert set(removed) == {stale_old_trt, stale_old_tt, stale_old_rve, legacy, raw_plan_stale}
    remaining = set(os.listdir(tmp_path))
    assert current_std in remaining
    assert raw_plan_current in remaining
    assert current_rtx in remaining, "the other flavor's current engine must survive"
    assert stale_rtx in remaining, "the other flavor's engines are untouched by standard cleanup"
    assert "model.pth" in remaining and cache.MANIFEST_FILENAME in remaining

    # Now RTX cleanup sees only RTX files: legacy untagged standard is preserved when RTX runs.
    removed_rtx = cache.cleanup_stale_engines(
        tmp_path,
        flavor="rtx",
        tensorrt_version="10.15.0",
        torch_tensorrt_version="2.15.0",
        rve_version=RVE_VERSION,
    )
    assert removed_rtx == [stale_rtx]
    remaining = set(os.listdir(tmp_path))
    assert current_std in remaining and current_rtx in remaining
    assert legacy not in remaining, "legacy untagged standard engines were stale for standard cleanup"


def test_cleanup_legacy_untagged_is_treated_as_standard(tmp_path):
    legacy = "old_fp16_NVIDIA GeForce RTX 4060 Ti_trt-10.12.0_torch_tensorrt-2.7.0.engine"
    _write(tmp_path, legacy)
    removed_rtx = cache.cleanup_stale_engines(
        tmp_path, flavor="rtx", tensorrt_version="10.15.0", rve_version=RVE_VERSION)
    assert removed_rtx == []
    assert legacy in os.listdir(tmp_path)
    removed_std = cache.cleanup_stale_engines(
        tmp_path, flavor="standard", tensorrt_version="10.15.0", rve_version=RVE_VERSION)
    assert removed_std == [legacy]


# --- handler / compile guards with fake torch stack ----------------------------------------------
@pytest.fixture(scope="module")
def runtime():
    """Install minimal fake torch/torch_tensorrt/tensorrt modules for the handler module."""
    mp = pytest.MonkeyPatch()

    torch = types.ModuleType("torch")
    torch.__version__ = "2.9.0+cu128"

    def _inference_mode(*args, **kwargs):
        if args and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    torch.inference_mode = _inference_mode
    torch.float16 = object()
    torch.float32 = object()
    torch.float = object()
    torch.bfloat16 = object()
    torch.Tensor = object
    torch.dtype = object
    torch.device = lambda *a, **k: ("device", a, k)
    torch.Stream = object
    torch.set_float32_matmul_precision = lambda *a, **k: None
    torch.set_grad_enabled = lambda *a, **k: None
    torch.xpu = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    torch.cuda = SimpleNamespace(
        is_available=lambda: False,
        get_device_name=lambda device: "NVIDIA GeForce RTX 4060 Ti",
        empty_cache=lambda: None,
        synchronize=lambda: None,
    )

    nn = types.ModuleType("torch.nn")
    nn.Module = type("Module", (), {})
    functional = types.ModuleType("torch.nn.functional")
    functional.interpolate = lambda *a, **k: None
    nn.functional = functional
    torch.nn = nn

    jit = types.ModuleType("torch.jit")

    def _jit_load(path):
        data = Path(path).read_bytes()
        if b"bad" in data:
            raise RuntimeError("serialized engine is corrupt or from an incompatible TensorRT version")
        class _LoadedModule:
            def eval(self):
                return self
        return _LoadedModule()

    jit.load = _jit_load
    torch.jit = jit

    export = types.ModuleType("torch.export")
    export.Dim = lambda *a, **k: object()
    export.export = lambda *a, **k: SimpleNamespace()
    exported_program = types.ModuleType("torch.export.exported_program")
    exported_program.ExportedProgram = type("ExportedProgram", (), {})
    export.exported_program = exported_program
    torch.export = export

    private_export = types.ModuleType("torch._export")
    converter = types.ModuleType("torch._export.converter")
    converter.TS2EPConverter = type("TS2EPConverter", (), {})
    private_export.converter = converter
    torch._export = private_export

    torchvision = types.ModuleType("torchvision")
    torchvision.__version__ = "0.24.0"

    torch_tensorrt = types.ModuleType("torch_tensorrt")
    torch_tensorrt.__version__ = "2.15.0"
    dynamo = types.ModuleType("torch_tensorrt.dynamo")
    dynamo.compile = lambda *a, **k: SimpleNamespace(_trt_engines=[object()])
    torch_tensorrt.dynamo = dynamo

    tensorrt = types.ModuleType("tensorrt")
    tensorrt.__version__ = "10.15.0"

    modules = {
        "torch": torch,
        "torch.nn": nn,
        "torch.nn.functional": functional,
        "torch.jit": jit,
        "torch.export": export,
        "torch.export.exported_program": exported_program,
        "torch._export": private_export,
        "torch._export.converter": converter,
        "torchvision": torchvision,
        "torch_tensorrt": torch_tensorrt,
        "torch_tensorrt.dynamo": dynamo,
        "tensorrt": tensorrt,
    }
    mp.delenv("RVE_TRT_FLAVOR", raising=False)
    mp.delenv("RVE_RAW_TRT", raising=False)
    for name, module in modules.items():
        mp.setitem(sys.modules, name, module)

    handler = importlib.import_module("backend.rve_backend.pytorch.tensor_rt_handler")
    yield SimpleNamespace(handler=handler, torch=torch, torch_tensorrt=torch_tensorrt,
                          tensorrt=tensorrt)
    for name in ("backend.rve_backend.pytorch.RawTRTEngine",
                 "backend.rve_backend.pytorch.tensor_rt_handler", "backend.rve_backend.pytorch.torch_utils",
                 "backend.rve_backend.utils.backend_detect", "backend.rve_backend.utils.Provenance"):
        sys.modules.pop(name, None)
    mp.undo()


def _decision(runtime, flavor="standard"):
    tf = importlib.import_module("backend.rve_backend.pytorch.trt_flavor")
    package = "tensorrt_rtx" if flavor == "rtx" else "tensorrt"
    return tf.TrtFlavorDecision(flavor, flavor, package, False, "test")


def test_handler_cleanup_is_flavor_scoped_and_appendix_has_flavor_kind(runtime, tmp_path):
    current_std = _identity().filename()
    stale_std = _identity(tensorrt_version="10.12.0").filename()
    other_rtx = _identity(flavor="rtx").filename()
    _write(tmp_path, current_std)
    _write(tmp_path, stale_std)
    _write(tmp_path, other_rtx)

    handler = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), trt_optimization_level=5,
        flavor_decision=_decision(runtime, "standard"),
    )
    assert handler.flavor == "standard"
    assert "_flavor-standard" in handler.trt_path_appendix
    assert "_kind-torchscript" in handler.trt_path_appendix
    names = set(os.listdir(tmp_path))
    assert current_std in names and other_rtx in names
    assert stale_std not in names


def test_handler_engine_paths_differ_by_flavor_and_raw_kind(runtime, tmp_path):
    standard = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), flavor_decision=_decision(runtime, "standard"))
    rtx = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), flavor_decision=_decision(runtime, "rtx"))
    base = _identity().base_name()
    assert "_flavor-standard" in standard.engine_path(base, cache.KIND_TORCHSCRIPT)
    assert "_flavor-rtx" in rtx.engine_path(base, cache.KIND_TORCHSCRIPT)
    raw_path = standard.engine_path(base, cache.KIND_RAW)
    assert "_kind-raw" in raw_path
    assert not standard.check_engine_exists(base, cache.KIND_RAW)
    _write(Path(tmp_path), os.path.basename(raw_path) + ".plan")
    assert standard.check_engine_exists(base, cache.KIND_RAW)
    assert not standard.check_engine_exists(base, cache.KIND_TORCHSCRIPT)


def test_build_engine_records_measured_build_seconds_for_the_profile(runtime, tmp_path, monkeypatch):
    handler = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), trt_optimization_level=5,
        flavor_decision=_decision(runtime, "standard"),
    )
    assert handler.last_build_s is None and handler.build_seconds == {}
    monkeypatch.setattr(runtime.handler, "nnmodule_to_dynamo", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(runtime.handler, "build_compile_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(handler, "grid_sample_decomp", lambda program: program)
    monkeypatch.setattr(runtime.handler, "log", lambda *a, **k: None)
    clock = iter([100.0, 102.5])
    monkeypatch.setattr(runtime.handler, "time", SimpleNamespace(time=lambda: next(clock)))
    engine = handler.build_engine(
        model=object(),
        dtype=runtime.torch.float16,
        device=object(),
        example_inputs=[],
        trt_engine_name="measured-engine",
        dynamic_shapes=None,
        tiling_optimization_level="none",
        kind=cache.KIND_TORCHSCRIPT,
    )
    assert engine is not None
    assert handler.last_build_engine == "measured-engine"
    assert handler.last_build_s == pytest.approx(2.5)
    assert handler.build_seconds == {"measured-engine": pytest.approx(2.5)}
    # A cache hit never enters build_engine: a fresh handler has no build time to report.
    fresh = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), trt_optimization_level=5,
        flavor_decision=_decision(runtime, "standard"),
    )
    assert fresh.last_build_s is None and fresh.build_seconds == {}


def test_build_engine_applies_prelu_rewrite_only_for_rtx(runtime, tmp_path, monkeypatch):
    from contextlib import contextmanager
    seen = []

    @contextmanager
    def fake_context(model, enabled=True):
        seen.append(enabled)
        yield 0

    monkeypatch.setitem(
        sys.modules, "backend.rve_backend.pytorch.prelu_rewrite",
        SimpleNamespace(prelu_rewrite_context=fake_context),
    )
    monkeypatch.setattr(runtime.handler, "nnmodule_to_dynamo", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(runtime.handler, "build_compile_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(runtime.handler, "log", lambda *a, **k: None)
    for flavor in ("standard", "rtx"):
        handler = runtime.handler.TorchTensorRTHandler(
            str(tmp_path), trt_optimization_level=5,
            flavor_decision=_decision(runtime, flavor),
        )
        monkeypatch.setattr(handler, "grid_sample_decomp", lambda program: program)
        handler.build_engine(
            model=object(), dtype=runtime.torch.float16, device=object(),
            example_inputs=[], trt_engine_name=f"prelu-{flavor}", dynamic_shapes=None,
            tiling_optimization_level="none", kind=cache.KIND_TORCHSCRIPT,
        )
    assert seen == [False, True]
    assert cache.prelu_rewrite_tag("standard") == ""
    assert cache.prelu_rewrite_tag("rtx") == cache.PRELU_REWRITE_TAG


def test_corrupt_engine_load_is_quarantined_and_rebuilt_once(runtime, tmp_path):
    handler = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), flavor_decision=_decision(runtime, "standard"))
    base = _identity().base_name()
    engine_path = Path(handler.engine_path(base, cache.KIND_TORCHSCRIPT))
    handler.trt_path_appendix  # flavor/kind marker present
    engine_path.write_bytes(b"bad old engine")
    calls = {"rebuild": 0}

    def rebuild():
        calls["rebuild"] += 1
        engine_path.write_bytes(b"good rebuilt engine")

    loaded = runtime.handler.load_or_rebuild(
        handler, base, rebuild, kind=cache.KIND_TORCHSCRIPT)
    assert loaded is not None
    assert calls["rebuild"] == 1
    assert engine_path.read_bytes() == b"good rebuilt engine"
    assert (Path(str(engine_path) + ".corrupt")).read_bytes() == b"bad old engine"


def test_failed_static_rebuild_raises_explicit_error(runtime, tmp_path):
    handler = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), flavor_decision=_decision(runtime, "standard"))
    base = _identity().base_name()
    engine_path = Path(handler.engine_path(base, cache.KIND_TORCHSCRIPT))
    engine_path.write_bytes(b"bad old engine")

    def rebuild_fails():
        raise RuntimeError("builder exploded")

    with pytest.raises(RuntimeError) as exc:
        runtime.handler.load_or_rebuild(
            handler, base, rebuild_fails, kind=cache.KIND_TORCHSCRIPT)
    message = str(exc.value)
    assert "could not be loaded or rebuilt" in message
    assert "standard" in message and "builder exploded" in message
    assert (Path(str(engine_path) + ".corrupt")).exists()


# --- torch_tensorrt compile kwargs capability guard ---------------------------------------------
class _DType:
    pass


def _kwargs_call(runtime, fake_module, **overrides):
    calls = {}
    kwargs = runtime.handler.build_compile_kwargs(
        fake_module,
        torch_module=runtime.torch,
        dtype=_DType(),
        device=SimpleNamespace(type="cuda"),
        trt_multi_precision_engine=False,
        debug=True,
        num_avg_timing_iters=8,
        workspace_size=0,
        min_block_size=1,
        max_aux_streams=None,
        optimization_level=5,
        log_fn=lambda message: calls.setdefault("logs", []).append(message),
        **overrides,
    )
    return kwargs, calls


def test_compile_kwargs_keep_precision_and_drop_unsupported_optional(runtime):
    class FakeModule:
        __version__ = "2.15.0"
        dynamo = SimpleNamespace(
            compile=lambda exported_program, inputs, device, enabled_precisions,
            use_explicit_typing: {},
        )
    kwargs, calls = _kwargs_call(runtime, FakeModule)
    assert "enabled_precisions" in kwargs, "precision must never be dropped silently"
    assert kwargs["enabled_precisions"] == {_DType} or len(kwargs["enabled_precisions"]) == 1
    assert kwargs["use_explicit_typing"] is False
    assert kwargs["device"] == SimpleNamespace(type="cuda")
    assert "workspace_size" not in kwargs and "debug" not in kwargs
    logs = "\n".join(calls.get("logs", []))
    for dropped in ("debug", "workspace_size", "optimization_level", "num_avg_timing_iters"):
        assert dropped in logs, f"{dropped} was dropped silently"


def test_compile_kwargs_use_compilation_settings_when_compile_has_only_settings(runtime):
    class CompilationSettings:
        __dataclass_fields__ = {
            "device": object(), "enabled_precisions": object(), "use_explicit_typing": object(),
            "optimization_level": object(), "workspace_size": object(),
        }

        def __init__(self, **values):
            self.values = dict(values)
            self.__dict__.update(values)

    module = SimpleNamespace(
        __version__="2.15.0",
        dynamo=SimpleNamespace(
            compile=lambda exported_program, inputs, settings=None: settings,
            CompilationSettings=CompilationSettings,
        ),
    )
    kwargs, calls = _kwargs_call(runtime, module)
    assert "settings" in kwargs
    settings = kwargs["settings"]
    assert hasattr(settings, "enabled_precisions")
    assert settings.use_explicit_typing is False
    assert settings.device == SimpleNamespace(type="cuda")
    assert settings.optimization_level == 5
    assert kwargs.get("enabled_precisions") is None
    logs = "\n".join(calls.get("logs", []))
    assert "debug" in logs  # unsupported optional still logged, not silent


def test_compile_kwargs_modern_215_derives_precision_from_graph(runtime):
    class CompilationSettings:
        __dataclass_fields__ = {
            "device": object(), "workspace_size": object(), "min_block_size": object(),
            "max_aux_streams": object(), "optimization_level": object(),
            "num_avg_timing_iters": object(),
        }

    module = SimpleNamespace(
        __version__="2.15.0+cu132",
        dynamo=SimpleNamespace(
            compile=lambda exported_program, inputs, device=None, workspace_size=0,
            min_block_size=1, max_aux_streams=None, optimization_level=None,
            num_avg_timing_iters=1, **kwargs: None,
            CompilationSettings=CompilationSettings,
        ),
    )
    kwargs, calls = _kwargs_call(runtime, module)
    assert "enabled_precisions" not in kwargs
    assert "use_explicit_typing" not in kwargs
    assert kwargs["device"] == SimpleNamespace(type="cuda")
    assert kwargs["optimization_level"] == 5
    logs = "\n".join(calls.get("logs", []))
    assert "enabled_precisions" in logs and "derives precision" in logs


def test_compile_kwargs_refuse_build_when_precision_cannot_be_passed(runtime):
    module = SimpleNamespace(
        __version__="9.9.9",
        dynamo=SimpleNamespace(compile=lambda exported_program, inputs: None),
    )
    with pytest.raises(RuntimeError) as exc:
        _kwargs_call(runtime, module)
    message = str(exc.value)
    assert "enabled_precisions" in message
    assert "precision" in message.lower()


# --- cache discovery helper -----------------------------------------------------------------------
def test_engine_file_path_and_has_cached_engine_for_torchscript_and_raw(tmp_path):
    torchscript = _identity(flavor="rtx", kind=cache.KIND_TORCHSCRIPT)
    raw = _identity(flavor="standard", kind=cache.KIND_RAW)
    assert cache.engine_file_path(tmp_path, torchscript) == str(tmp_path / torchscript.filename())
    assert cache.engine_file_path(tmp_path, raw) == str(tmp_path / raw.filename()) + ".plan"
    assert cache.has_cached_engine(tmp_path, torchscript) is False

    _write(tmp_path, torchscript.filename())
    assert cache.has_cached_engine(tmp_path, torchscript) is True
    assert cache.has_cached_engine(tmp_path, _identity(flavor="standard", kind=cache.KIND_TORCHSCRIPT)) is False
    assert cache.has_cached_engine(tmp_path, raw) is False
    _write(tmp_path, raw.filename() + ".plan")
    assert cache.has_cached_engine(tmp_path, raw) is True


def test_cached_engine_flavors_requires_every_identity_for_a_flavor(tmp_path):
    standard = _identity(flavor="standard")
    rtx_flow = _identity(flavor="rtx")
    rtx_encode = _identity(flavor="rtx", variant="encode")
    identities = {
        "standard": standard,
        "rtx": (rtx_flow, rtx_encode),
    }
    assert cache.cached_engine_flavors(tmp_path, identities) == ()
    _write(tmp_path, standard.filename())
    assert cache.cached_engine_flavors(tmp_path, identities) == ("standard",)
    _write(tmp_path, rtx_flow.filename())
    assert cache.cached_engine_flavors(tmp_path, identities) == ("standard",), (
        "an RTX flow engine without its encode engine is not a complete cached flavor")
    _write(tmp_path, rtx_encode.filename())
    assert cache.cached_engine_flavors(tmp_path, identities) == ("standard", "rtx")


def test_cached_engine_flavors_empty_mapping_or_absent_directory(tmp_path):
    missing = tmp_path / "nope"
    assert cache.cached_engine_flavors(missing, {"standard": _identity()}) == ()
    assert cache.cached_engine_flavors(tmp_path, {}) == ()


def test_raw_build_plan_handles_trt11_missing_legacy_flags(runtime, tmp_path, monkeypatch):
    sys.modules["tensorrt"].DataType = SimpleNamespace(
        FLOAT=object(), HALF=object(), INT8=object(), BOOL=object())
    class _Logger:
        ERROR = 0
        def __init__(self, level):
            self.level = level
    sys.modules["tensorrt"].Logger = _Logger
    runtime.torch.int8 = object()
    runtime.torch.bool = object()
    raw_mod = importlib.import_module("backend.rve_backend.pytorch.RawTRTEngine")
    onnx = tmp_path / "tiny.onnx"
    onnx.write_bytes(b"fake onnx")
    plan = tmp_path / "tiny.plan"

    def fake_trt(*, modern):
        calls = SimpleNamespace(flags=None, set_flag=[])
        net_flags = type("NetworkDefinitionCreationFlag", (), {})
        builder_flags = type("BuilderFlag", (), {})
        if not modern:
            net_flags.EXPLICIT_BATCH = 0
            builder_flags.FP16 = 1
        tiling = SimpleNamespace(NONE=0, MODERATE=1, FULL=2)
        profiling = SimpleNamespace(DETAILED=1)

        class Builder:
            def __init__(self, logger):
                pass
            def create_network(self, flags):
                calls.flags = flags
                return object()
            def create_builder_config(self):
                return SimpleNamespace(set_flag=lambda flag: calls.set_flag.append(flag))
            def build_serialized_network(self, network, config):
                return b"PLAN"

        class OnnxParser:
            def __init__(self, network, logger):
                self.num_errors = 0
            def parse(self, data):
                return True

        return SimpleNamespace(Builder=Builder, OnnxParser=OnnxParser,
                               NetworkDefinitionCreationFlag=net_flags,
                               BuilderFlag=builder_flags,
                               TilingOptimizationLevel=tiling,
                               ProfilingVerbosity=profiling), calls

    modern, modern_calls = fake_trt(modern=True)
    monkeypatch.setattr(raw_mod, "trt", modern)
    logs = []
    monkeypatch.setattr(raw_mod, "log", lambda msg, *a, **k: logs.append(str(msg)))
    raw_mod.build_plan(str(onnx), str(plan), fp16=True, tiling="full", optimization_level=5)
    assert modern_calls.flags == 0
    assert modern_calls.set_flag == []
    assert plan.read_bytes() == b"PLAN"
    assert any("no BuilderFlag.FP16" in line for line in logs), logs

    legacy, legacy_calls = fake_trt(modern=False)
    monkeypatch.setattr(raw_mod, "trt", legacy)
    raw_mod.build_plan(str(onnx), str(plan), fp16=True, tiling="full", optimization_level=5)
    assert legacy_calls.flags == 1
    assert legacy_calls.set_flag == [1]


# --- manifest v2 fastpath metadata (additive; existing assertions above are contract) --------------
def _model_file(directory: Path, name: str = "2x_Custom_Anime.pth",
                content: bytes = b"fake-model-weights") -> Path:
    path = directory / name
    path.write_bytes(content)
    return path


def _metadata(cache, model: Path, **overrides):
    fields = dict(
        model_scale=2, arch_name="RealESRGANer", param_count=1234,
        precision="fp16", headpad=8, inference_mode="spandrel", input_channels=3,
    )
    fields.update(overrides)
    return cache.build_engine_metadata(model, **fields)


def _v2_cache(cache, tmp_path: Path, model: Path, identities: dict, metadata: dict,
              *, create_engine_files: bool = True):
    cache.write_manifest_v2(tmp_path, identities, metadata)
    if create_engine_files:
        for name in identities:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake-engine")
    return cache.manifest_path(tmp_path)


def test_manifest_v2_round_trip_and_legacy_signatures_unchanged(tmp_path):
    model = _model_file(tmp_path)
    identity = _identity(headpad=8)
    meta = _metadata(cache, model)
    _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
              {identity.filename(): meta})

    document = cache.read_manifest_document(tmp_path)
    assert document["version"] == cache.MANIFEST_VERSION == 2
    assert document["engines"][identity.filename()] == identity.to_dict()
    assert document["engine_metadata"][identity.filename()] == meta
    assert cache.read_manifest(tmp_path) == {identity.filename(): identity.to_dict()}
    assert cache.read_engine_metadata(tmp_path, identity.filename()) == meta
    assert cache.read_engine_metadata(tmp_path, "missing.engine") is None

    # Legacy write_manifest/update_manifest still produce a v1 document with no metadata.
    other = _identity(flavor="rtx")
    cache.update_manifest(tmp_path, other)
    raw = json.loads((tmp_path / cache.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert set(raw) == {"version", "engines"}
    assert set(cache.read_manifest(tmp_path)) == {identity.filename(), other.filename()}
    assert cache.read_manifest_document(tmp_path) == {}


def test_manifest_v2_rejects_old_absent_corrupt_and_future_versions(tmp_path):
    model = _model_file(tmp_path)
    identity = _identity()
    meta = _metadata(cache, model)
    logs = []

    assert cache.select_fastpath_metadata(tmp_path, model, log=logs.append)[0] is None
    assert "manifest absent" in logs[-1]

    (tmp_path / cache.MANIFEST_FILENAME).write_text("{broken", encoding="utf-8")
    assert cache.read_manifest_document(tmp_path) == {}
    assert cache.select_fastpath_metadata(tmp_path, model, log=logs.append)[0] is None
    assert "manifest corrupt" in logs[-1]

    for version in (1, 3, None, "2", True):
        payload = {"version": version,
                   "engines": {identity.filename(): identity.to_dict()},
                   "engine_metadata": {identity.filename(): meta}}
        (tmp_path / cache.MANIFEST_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
        assert cache.read_manifest_document(tmp_path) == {}
        assert cache.select_fastpath_metadata(tmp_path, model, log=logs.append)[0] is None
        assert "manifest version" in logs[-1]

    for broken in ({"version": 2, "engines": {}},
                   {"version": 2, "engine_metadata": {}},
                   {"version": 2, "engines": [], "engine_metadata": {}}):
        (tmp_path / cache.MANIFEST_FILENAME).write_text(json.dumps(broken), encoding="utf-8")
        assert cache.read_manifest_document(tmp_path) == {}
        assert cache.select_fastpath_metadata(tmp_path, model, log=logs.append)[0] is None


def test_fastpath_metadata_rejects_future_or_partial_or_invalid_entry_fields(tmp_path):
    model = _model_file(tmp_path)
    identity = _identity()
    good = _metadata(cache, model)
    logs = []

    def _try(entry):
        _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
                  {identity.filename(): entry})
        result, reason = cache.select_fastpath_metadata(tmp_path, model, log=logs.append)
        assert result is None and reason, entry
        assert "trt cache fastpath:" in logs[-1]

    for field, bad in (("schema_version", 2), ("schema_version", 0), ("schema_version", "1"),
                       ("precision", "int8"), ("inference_mode", "other"),
                       ("model_scale", 0), ("headpad", -1), ("input_channels", 0),
                       ("param_count", -5), ("arch_name", 7), ("model_fingerprint", None),
                       ("env", {})):
        entry = dict(good)
        entry[field] = bad
        _try(entry)
    partial = dict(good)
    del partial["model_scale"]
    _try(partial)
    fp = dict(good["model_fingerprint"])
    fp["sha256"] = "short"
    entry = dict(good, model_fingerprint=fp)
    _try(entry)


def test_fastpath_metadata_fingerprint_and_env_mismatch(tmp_path):
    model = _model_file(tmp_path)
    identity = _identity()
    good = _metadata(cache, model)
    logs = []

    _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
              {identity.filename(): good})
    assert cache.select_fastpath_metadata(tmp_path, model, log=logs.append) == (good, "")

    # Same size, changed bytes, untouched mtime: default sha256-on-hit rejects it,
    # while an explicit opt-out (diagnostic only) falls back to the cheap gate.
    same_len = b"fake-model-weightZ"
    assert len(same_len) == len(b"fake-model-weights")
    stat = model.stat()
    model.write_bytes(same_len)
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    result, reason = cache.select_fastpath_metadata(tmp_path, model, log=logs.append)
    assert result is None and "sha256" in reason
    assert cache.select_fastpath_metadata(
        tmp_path, model, sha256_on_hit=False, log=logs.append)[0] == good
    assert cache.fastpath_sha256_on_hit() is True
    assert cache.fastpath_sha256_on_hit({cache.FASTPATH_SHA256_ENV: "0"}) is False

    # Size/mtime change fails the cheap check unconditionally.
    model.write_bytes(b"fake-model-weights-extra")
    result, reason = cache.select_fastpath_metadata(tmp_path, model, log=logs.append)
    assert result is None and reason

    # Restore exact bytes and mtime, then verify env flags are compared.
    model.write_bytes(b"fake-model-weights")
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    result, reason = cache.select_fastpath_metadata(
        tmp_path, model, env={"RVE_NO_HEAD_PAD": "1"}, log=logs.append)
    assert result is None and "env flags" in reason
    assert cache.select_fastpath_metadata(
        tmp_path, model, sha256_on_hit=True, log=logs.append) == (good, "")


def test_fastpath_metadata_requires_agreement_and_rejects_ambiguity(tmp_path):
    model = _model_file(tmp_path)
    a = _identity()
    b = _identity(flavor="rtx")
    meta = _metadata(cache, model)
    disagree = dict(meta, model_scale=4)
    _v2_cache(cache, tmp_path, model,
              {a.filename(): a.to_dict(), b.filename(): b.to_dict()},
              {a.filename(): meta, b.filename(): meta})
    assert cache.select_fastpath_metadata(tmp_path, model) == (meta, "")
    _v2_cache(cache, tmp_path, model,
              {a.filename(): a.to_dict(), b.filename(): b.to_dict()},
              {a.filename(): meta, b.filename(): disagree})
    result, reason = cache.select_fastpath_metadata(tmp_path, model)
    assert result is None and "ambiguous" in reason


def test_validate_fastpath_engine_checks_identity_filename_file_and_fingerprint(tmp_path):
    model = _model_file(tmp_path)
    identity = _identity()
    meta = _metadata(cache, model)
    _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
              {identity.filename(): meta})
    assert cache.validate_fastpath_engine(tmp_path, meta, identity, model) == (True, "")

    # Identity matches manifest entry but disagrees with metadata on headpad.
    bad_meta = dict(meta, headpad=0)
    ok, reason = cache.validate_fastpath_engine(tmp_path, bad_meta, identity, model)
    assert not ok and "disagrees" in reason

    # Manifest entry differs from the computed identity.
    engines = {identity.filename(): identity.to_dict()}
    engines[identity.filename()]["headpad"] = 0
    _v2_cache(cache, tmp_path, model, engines, {identity.filename(): meta},
              create_engine_files=False)
    ok, reason = cache.validate_fastpath_engine(tmp_path, meta, identity, model)
    assert not ok and "identity mismatch" in reason

    # Exact identity entry but missing engine file.
    (tmp_path / identity.filename()).unlink()
    _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
              {identity.filename(): meta}, create_engine_files=False)
    ok, reason = cache.validate_fastpath_engine(tmp_path, meta, identity, model)
    assert not ok and "engine file" in reason

    # Missing engine entry from engines map.
    _v2_cache(cache, tmp_path, model, {}, {identity.filename(): meta},
              create_engine_files=False)
    ok, reason = cache.validate_fastpath_engine(tmp_path, meta, identity, model)
    assert not ok and "missing from manifest" in reason

    # Changed model file fails validation; no stale engine may be loaded.
    model.write_bytes(b"different-model-bytes-here")
    _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
              {identity.filename(): meta})
    ok, reason = cache.validate_fastpath_engine(tmp_path, meta, identity, model)
    assert not ok and "fingerprint" in reason


def test_metadata_preserves_siblings_flavors_raw_and_updates_atomically(tmp_path):
    model = _model_file(tmp_path)
    std = _identity()
    rtx = _identity(flavor="rtx")
    raw = _identity(kind=cache.KIND_RAW)
    meta = _metadata(cache, model)
    rtx_meta = dict(meta, precision="fp32", headpad=0)
    _v2_cache(cache, tmp_path, model,
              {std.filename(): std.to_dict(),
               rtx.filename(): rtx.to_dict(),
               raw.filename(): raw.to_dict()},
              {std.filename(): meta, rtx.filename(): rtx_meta})
    for identity in (std, rtx, raw):
        _write(tmp_path, cache.engine_file_path(tmp_path, identity))

    updated = dict(meta, param_count=9999)
    cache.update_engine_metadata(tmp_path, raw.filename(), updated)
    document = cache.read_manifest_document(tmp_path)
    assert set(document["engines"]) == {std.filename(), rtx.filename(), raw.filename()}
    assert document["engine_metadata"][std.filename()] == meta
    assert document["engine_metadata"][rtx.filename()] == rtx_meta
    assert document["engine_metadata"][raw.filename()] == updated
    assert not (tmp_path / (cache.MANIFEST_FILENAME + ".tmp")).exists()

    # Upgrading a v1 manifest keeps every existing engine entry and adds metadata.
    v1_engines = {std.filename(): std.to_dict(), rtx.filename(): rtx.to_dict()}
    cache.write_manifest(tmp_path, v1_engines)
    cache.update_engine_metadata(tmp_path, std.filename(), meta)
    document = cache.read_manifest_document(tmp_path)
    assert document["engines"] == v1_engines
    assert document["engine_metadata"] == {std.filename(): meta}


def test_record_built_engine_preserves_siblings_and_metadata(tmp_path):
    model = _model_file(tmp_path)
    std = _identity()
    rtx = _identity(flavor="rtx")
    meta = _metadata(cache, model)
    rtx_meta = dict(meta, precision="fp32")
    _v2_cache(cache, tmp_path, model,
              {std.filename(): std.to_dict(), rtx.filename(): rtx.to_dict()},
              {std.filename(): meta, rtx.filename(): rtx_meta})
    new = _identity(flavor="rtx", kind=cache.KIND_RAW)
    cache.record_built_engine(tmp_path, new, meta)
    document = cache.read_manifest_document(tmp_path)
    assert document["version"] == 2
    assert set(document["engines"]) == {std.filename(), rtx.filename(), new.filename()}
    assert document["engine_metadata"][std.filename()] == meta
    assert document["engine_metadata"][rtx.filename()] == rtx_meta
    assert document["engine_metadata"][new.filename()] == meta


def test_engine_metadata_fingerprint_ok_rebuilds_changed_same_basename(tmp_path):
    model = _model_file(tmp_path)
    identity = _identity()
    meta = _metadata(cache, model)
    _v2_cache(cache, tmp_path, model, {identity.filename(): identity.to_dict()},
              {identity.filename(): meta})
    assert cache.engine_metadata_fingerprint_ok(tmp_path, identity.filename(), model)

    model.write_bytes(b"changed-same-basename-model")
    assert not cache.engine_metadata_fingerprint_ok(tmp_path, identity.filename(), model)

    # Changed bytes with identical size and mtime_ns: default sha256-on-hit must still
    # reject the stale engine so the full path rebuilds and records fresh metadata.
    original = tmp_path / "untouched.pth"
    original.write_bytes(b"fake-model-weights")
    stable = _metadata(cache, original)
    cache.update_engine_metadata(tmp_path, identity.filename(), stable)
    assert cache.engine_metadata_fingerprint_ok(tmp_path, identity.filename(), original)
    stat = original.stat()
    original.write_bytes(b"fake-model-weightZ")
    os.utime(original, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert not cache.engine_metadata_fingerprint_ok(tmp_path, identity.filename(), original)
    assert cache.engine_metadata_fingerprint_ok(
        tmp_path, identity.filename(), original,
        env={cache.FASTPATH_SHA256_ENV: "0"})

    # Legacy engine without metadata keeps the historical filename-only behavior.
    empty = tmp_path / "legacy"
    empty.mkdir()
    assert cache.engine_metadata_fingerprint_ok(empty, identity.filename(), model)


def test_identity_keys_and_filenames_unchanged_by_metadata_v2(tmp_path):
    identity = _identity()
    baseline_name = identity.filename()
    baseline_key = identity.key
    model = _model_file(tmp_path)
    meta = _metadata(cache, model)
    cache.update_engine_metadata(tmp_path, baseline_name, meta)
    assert identity.filename() == baseline_name
    assert identity.key == baseline_key
    assert cache.engine_file_path(tmp_path, identity) == str(tmp_path / baseline_name)

