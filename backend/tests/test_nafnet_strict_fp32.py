"""NAFNet strict-fp32 TensorRT policy: detection, routing, builder flag and cache identity.

Pure/offline tests: no GPU, no real torch/torch_tensorrt/tensorrt. Both stacks are
temporary vendor roots; the handler/raw tests install minimal fake runtime modules.
Measured 2026-12-21: NAFNet fp32 diverges on TensorRT-RTX (22.1% >8 levels off) and
standard default (13.8%) because of TF32; standard ``disable_tf32=True`` and RTX with
``NVIDIA_TF32_OVERRIDE=0`` at both build and execution match parity (0.000% >8).
"""
from __future__ import annotations

import importlib
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

preflight = importlib.import_module("backend.rve_backend.pytorch.preflight")
tf = importlib.import_module("backend.rve_backend.pytorch.trt_flavor")
select = importlib.import_module("backend.rve_backend.pytorch.trt_runtime_select")
cache = importlib.import_module("backend.rve_backend.pytorch.trt_engine_cache")

NAFNET_PARAMS = 17113347
W, H = 854, 480


@pytest.fixture(autouse=True)
def _restore_flavor():
    original_path = list(sys.path)
    tf.set_active_decision(None)
    try:
        yield
    finally:
        sys.path[:] = original_path
        tf.set_active_decision(None)


def _make_root(tmp_path: Path, *flavors: str) -> Path:
    for flavor in flavors:
        (tmp_path / "vendor" / tf.VENDOR_DIR_NAMES[flavor]).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _metadata(app_root: Path, flavor: str, *, trt: str, tt: str) -> None:
    root = Path(tf.vendor_root(flavor, app_root))
    if flavor == "standard":
        dists = (("tensorrt", trt), ("torch_tensorrt", tt))
    else:
        dists = (("tensorrt_rtx", trt), ("torch-tensorrt-rtx", tt))
    for name, version in dists:
        info = root / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8",
        )


def _identity(flavor: str, trt: str, tt: str, *, disable_tf32: bool = False):
    return cache.EngineIdentity(
        flavor=flavor,
        tensorrt_version=trt,
        torch_tensorrt_version=tt,
        model="nafnet_gopro1x.pth",
        precision="fp32",
        resolution="854x480",
        gpu="NVIDIA GeForce RTX 4060 Ti",
        opt_level=3,
        tiling="full",
        disable_tf32=disable_tf32,
        headpad=0,
        workspace=0,
        appendix="2.4.1-dev16",
    )


# --- pure detection / policy --------------------------------------------------------------------
def test_requires_strict_fp32_matches_nafnet_family_only():
    assert preflight.requires_strict_fp32("NAFNet") is True
    assert preflight.requires_strict_fp32(" nafnet ") is True
    assert preflight.requires_strict_fp32("NAFNetArch") is False
    for arch in (
        "RealESRGAN Compact", "ESRGAN", "DRUNet", "SPAN", "PLKSR", "DnCNN",
        "Real Time MoSR", "SPANPlus", "RIFE", "OmniSR", "MysteryArch", None, "",
    ):
        assert preflight.requires_strict_fp32(arch) is False, arch


def test_rtx_override_and_refusal_helpers():
    assert preflight.rtx_tf32_override_satisfied({preflight.NVIDIA_TF32_OVERRIDE_ENV: "0"})
    assert preflight.rtx_tf32_override_satisfied({preflight.NVIDIA_TF32_OVERRIDE_ENV: " 0 "})
    assert not preflight.rtx_tf32_override_satisfied({})
    assert not preflight.rtx_tf32_override_satisfied({preflight.NVIDIA_TF32_OVERRIDE_ENV: "1"})

    assert preflight.strict_fp32_rtx_refusal("NAFNet", "standard", {}) is None
    assert preflight.strict_fp32_rtx_refusal("ESRGAN", "rtx", {}) is None
    assert preflight.strict_fp32_rtx_refusal(
        "NAFNet", "rtx", {preflight.NVIDIA_TF32_OVERRIDE_ENV: "0"}) is None
    message = preflight.strict_fp32_rtx_refusal("NAFNet", "rtx", {})
    assert message is not None
    assert "NAFNet" in message and "NVIDIA_TF32_OVERRIDE=0" in message
    assert "strict-fp32" in message and "Refusing" in message


# --- preflight routing --------------------------------------------------------------------------
def test_nafnet_auto_routes_to_standard_and_ignores_an_rtx_cache():
    decision = preflight.resolve_preflight(
        "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
        available_flavors=("standard", "rtx"), cached_flavors=("rtx",),
    )
    assert (decision.resolved, decision.flavor) == ("best", "standard")
    assert decision.strict_fp32 is True
    assert decision.cache_hit is False
    assert "strict-fp32" in decision.reason and "TF32 disabled" in decision.reason
    assert "NAFNet" in decision.reason

    cached = preflight.resolve_preflight(
        "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
        available_flavors=("standard", "rtx"), cached_flavors=("standard", "rtx"),
    )
    assert (cached.resolved, cached.flavor, cached.cache_hit) == ("best", "standard", True)
    assert cached.build_wait_s == 0.0
    assert "cached standard" in cached.reason

    best = preflight.resolve_preflight(
        "best", "NAFNet", NAFNET_PARAMS, W, H, 160,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (best.resolved, best.flavor) == ("best", "standard")
    assert best.strict_fp32 is True


def test_explicit_fast_still_routes_nafnet_to_standard_but_generic_stays_rtx():
    generic = preflight.resolve_preflight(
        "fast", "ESRGAN", 16700867, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (generic.resolved, generic.flavor) == ("fast", "rtx")
    assert generic.strict_fp32 is False

    nafnet = preflight.resolve_preflight(
        "fast", "NAFNet", NAFNET_PARAMS, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (nafnet.resolved, nafnet.flavor) == ("best", "standard")
    assert nafnet.strict_fp32 is True
    assert "requested fast" in nafnet.reason

    generic_auto = preflight.resolve_preflight(
        "auto", "RealESRGAN Compact", 603532, W, H, 240,
        available_flavors=("standard", "rtx"), cached_flavors=(),
    )
    assert (generic_auto.resolved, generic_auto.flavor) == ("fast", "rtx")
    assert generic_auto.strict_fp32 is False


def test_nafnet_without_standard_fails_closed_unless_override_contract_is_set():
    with pytest.raises(preflight.StrictFp32RefusalError) as exc:
        preflight.resolve_preflight(
            "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
            available_flavors=("rtx",), cached_flavors=("rtx",), env={},
        )
    message = str(exc.value)
    assert "standard TensorRT is not available" in message
    assert "NVIDIA_TF32_OVERRIDE=0" in message and "PyTorch backend" in message

    with pytest.raises(preflight.StrictFp32RefusalError):
        preflight.resolve_preflight(
            "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
            available_flavors=(), cached_flavors=(), env={},
        )

    allowed = preflight.resolve_preflight(
        "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
        available_flavors=("rtx",), cached_flavors=("rtx",),
        env={preflight.NVIDIA_TF32_OVERRIDE_ENV: "0"},
    )
    assert (allowed.resolved, allowed.flavor) == ("fast", "rtx")
    assert allowed.strict_fp32 is True
    assert allowed.cache_hit is True
    assert "NVIDIA_TF32_OVERRIDE=0" in allowed.reason


def test_nafnet_explicit_pins_honour_standard_and_guard_rtx():
    pinned_std = preflight.resolve_preflight(
        "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
        available_flavors=("standard", "rtx"), cached_flavors=(),
        pinned_flavor="standard", env={},
    )
    assert (pinned_std.resolved, pinned_std.flavor) == ("best", "standard")
    assert pinned_std.strict_fp32 is True
    assert "pinned" in pinned_std.reason and "TF32 disabled" in pinned_std.reason

    with pytest.raises(preflight.StrictFp32RefusalError) as exc:
        preflight.resolve_preflight(
            "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
            available_flavors=("standard", "rtx"), cached_flavors=(),
            pinned_flavor="rtx", env={},
        )
    assert "RVE_TRT_FLAVOR" not in str(exc.value) or "standard TensorRT" in str(exc.value)

    pinned_rtx_safe = preflight.resolve_preflight(
        "auto", "NAFNet", NAFNET_PARAMS, W, H, 160,
        available_flavors=("standard", "rtx"), cached_flavors=(),
        pinned_flavor="rtx", env={preflight.NVIDIA_TF32_OVERRIDE_ENV: "0"},
    )
    assert (pinned_rtx_safe.resolved, pinned_rtx_safe.flavor) == ("fast", "rtx")
    assert pinned_rtx_safe.strict_fp32 is True
    assert "NVIDIA_TF32_OVERRIDE=0" in pinned_rtx_safe.reason

    # A generic architecture pin is unchanged without the override.
    generic_pin = preflight.resolve_preflight(
        "auto", "OmniSR", 805376, W, H, 160,
        available_flavors=("standard", "rtx"), cached_flavors=(),
        pinned_flavor="rtx", env={},
    )
    assert (generic_pin.resolved, generic_pin.flavor) == ("fast", "rtx")
    assert generic_pin.strict_fp32 is False


# --- runtime selection before tensorrt import ---------------------------------------------------
def _activate_auto(app: Path, cache_dir: Path, **kwargs):
    return select.ensure_runtime_flavor(
        "auto",
        arch_name=kwargs.pop("arch_name", "NAFNet"),
        params=kwargs.pop("params", NAFNET_PARAMS),
        width=W, height=H,
        frames=kwargs.pop("frames", 160),
        cache_dir=cache_dir,
        identity_factory=_identity,
        app_root=app,
        env=kwargs.pop("env", {}),
        **kwargs,
    )


def test_ensure_runtime_flavor_routes_nafnet_to_standard_before_runtime_import(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    _metadata(app, "standard", trt="11.4.0.106", tt="2.15.0+cu132")
    _metadata(app, "rtx", trt="1.7.1.116", tt="2.15.0+cu134")
    models = tmp_path / "models"
    models.mkdir()

    decision = _activate_auto(app, models)
    assert decision.resolved == "standard"
    assert "strict-fp32" in decision.reason
    assert tf.active_flavor() == "standard"
    assert sys.path[0] == tf.vendor_root("standard", app)

    # Explicit fast with both stacks would normally pick RTX; NAFNet routes standard.
    tf.set_active_decision(None)
    fast = select.ensure_runtime_flavor(
        "fast", arch_name="NAFNet", params=NAFNET_PARAMS, width=W, height=H,
        frames=160, cache_dir=models, identity_factory=_identity, app_root=app, env={},
    )
    assert fast.resolved == "standard"
    assert tf.active_flavor() == "standard"
    assert sys.path[0] == tf.vendor_root("standard", app)


def test_ensure_runtime_flavor_fails_closed_for_rtx_only_without_override(tmp_path):
    app = _make_root(tmp_path, "rtx")
    models = tmp_path / "models"
    models.mkdir()
    with pytest.raises(preflight.StrictFp32RefusalError) as exc:
        _activate_auto(app, models)
    assert "standard TensorRT is not available" in str(exc.value)
    assert "NVIDIA_TF32_OVERRIDE=0" in str(exc.value)
    assert tf.active_decision() is None

    safe = _activate_auto(app, models, env={preflight.NVIDIA_TF32_OVERRIDE_ENV: "0"})
    assert safe.resolved == "rtx"
    assert tf.active_flavor() == "rtx"
    assert sys.path[0] == tf.vendor_root("rtx", app)


def test_ensure_runtime_flavor_honours_bf52d754_generic_fallback_policy(tmp_path):
    # Generic arch keeps the historical short-clip RTX/fast selection.
    app = _make_root(tmp_path, "standard", "rtx")
    models = tmp_path / "models"
    models.mkdir()
    compact = _activate_auto(
        app, models, arch_name="RealESRGAN Compact", params=603532, frames=240,
    )
    assert compact.resolved == "rtx"
    assert tf.active_flavor() == "rtx"


def test_ensure_runtime_flavor_pin_rtx_requires_override_and_active_rtx_switches(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    models = tmp_path / "models"
    models.mkdir()
    with pytest.raises(preflight.StrictFp32RefusalError):
        _activate_auto(app, models, env={"RVE_TRT_FLAVOR": "rtx"})
    assert tf.active_decision() is None

    safe = _activate_auto(
        app, models,
        env={"RVE_TRT_FLAVOR": "rtx", preflight.NVIDIA_TF32_OVERRIDE_ENV: "0"},
    )
    assert safe.resolved == "rtx"
    assert "NVIDIA_TF32_OVERRIDE=0" in safe.reason

    # An early RTX decision (e.g. render startup for legacy fast policy) is replaced by
    # standard before the runtime is imported, instead of silently running RTX.
    tf.set_active_decision(tf.TrtFlavorDecision(
        "rtx", "rtx", "tensorrt_rtx", False, "early startup fast",))
    routed = _activate_auto(app, models)
    assert routed.resolved == "standard"
    assert "strict-fp32" in routed.reason
    assert tf.active_flavor() == "standard"
    assert sys.path[0] == tf.vendor_root("standard", app)


# --- engine identity distinguishes strict vs TF32-on --------------------------------------------
def test_engine_identity_and_cache_distinguish_disable_tf32():
    loose = _identity("standard", "11.4.0.106", "2.15.0+cu132", disable_tf32=False)
    strict = _identity("standard", "11.4.0.106", "2.15.0+cu132", disable_tf32=True)
    assert loose.key != strict.key
    assert loose.filename() != strict.filename()
    assert "_disable_tf32" in strict.filename()
    assert "_disable_tf32" not in loose.filename()
    assert cache.EngineIdentity.from_dict(strict.to_dict()) == strict

    assert strict.filename() != loose.filename()


def test_cached_strict_engine_is_not_reused_for_tf32_on_and_vice_versa(tmp_path):
    loose = _identity("standard", "11.4.0.106", "2.15.0+cu132", disable_tf32=False)
    strict = _identity("standard", "11.4.0.106", "2.15.0+cu132", disable_tf32=True)
    (tmp_path / loose.filename()).write_bytes(b"tf32-on engine")
    assert cache.cached_engine_flavors(tmp_path, {"standard": strict}) == ()
    assert cache.cached_engine_flavors(tmp_path, {"standard": loose}) == ("standard",)

    (tmp_path / strict.filename()).write_bytes(b"tf32-off engine")
    assert cache.cached_engine_flavors(tmp_path, {"standard": strict}) == ("standard",)
    assert cache.has_cached_engine(tmp_path, strict) is True
    assert cache.has_cached_engine(tmp_path, loose) is True


# --- tensorrt handler builder flag / compile kwargs / raw builder ------------------------------
@pytest.fixture(scope="module")
def runtime():
    mp = pytest.MonkeyPatch()

    for name in (
        "backend.rve_backend.pytorch.tensor_rt_handler",
        "backend.rve_backend.pytorch.RawTRTEngine",
        "backend.rve_backend.pytorch.torch_utils",
    ):
        sys.modules.pop(name, None)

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
    torch.int8 = object()
    torch.bool = object()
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
    jit.load = lambda path: SimpleNamespace(eval=lambda: None)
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
    tensorrt.__version__ = "11.4.0.106"
    tensorrt.DataType = SimpleNamespace(
        FLOAT=object(), HALF=object(), INT8=object(), BOOL=object(),
    )
    tensorrt.Logger = type("Logger", (), {"ERROR": 0, "__init__": lambda self, level: None})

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
    yield SimpleNamespace(
        handler=handler, torch=torch, torch_tensorrt=torch_tensorrt, tensorrt=tensorrt,
    )
    for name in (
        "backend.rve_backend.pytorch.RawTRTEngine",
        "backend.rve_backend.pytorch.tensor_rt_handler",
        "backend.rve_backend.pytorch.torch_utils",
        "backend.rve_backend.utils.backend_detect",
        "backend.rve_backend.utils.Provenance",
    ):
        sys.modules.pop(name, None)
    mp.undo()


def _decision(flavor="standard"):
    package = "tensorrt_rtx" if flavor == "rtx" else "tensorrt"
    return tf.TrtFlavorDecision(flavor, flavor, package, False, "test")


class _DType:
    pass


def _compile_kwargs(runtime, fake_module, *, disable_tf32=True):
    logs = []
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
        disable_tf32=disable_tf32,
        log_fn=logs.append,
    )
    return kwargs, logs


def test_build_compile_kwargs_passes_disable_tf32_on_explicit_215_api(runtime):
    class FakeModule:
        __version__ = "2.15.0"
        dynamo = SimpleNamespace(
            compile=lambda exported_program, inputs, device, enabled_precisions,
            use_explicit_typing, disable_tf32: {},
        )

    kwargs, _logs = _compile_kwargs(runtime, FakeModule)
    assert kwargs["disable_tf32"] is True

    default_kwargs, _ = _compile_kwargs(runtime, FakeModule, disable_tf32=False)
    assert "disable_tf32" not in default_kwargs


def test_build_compile_kwargs_passes_disable_tf32_via_compilation_settings(runtime):
    class CompilationSettings:
        __dataclass_fields__ = {
            "device": object(), "enabled_precisions": object(), "use_explicit_typing": object(),
            "optimization_level": object(), "workspace_size": object(),
            "disable_tf32": object(),
        }

        def __init__(self, **values):
            self.__dict__.update(values)

    module = SimpleNamespace(
        __version__="2.15.0",
        dynamo=SimpleNamespace(
            compile=lambda exported_program, inputs, settings=None: settings,
            CompilationSettings=CompilationSettings,
        ),
    )
    kwargs, _ = _compile_kwargs(runtime, module)
    assert "settings" in kwargs
    assert kwargs["settings"].disable_tf32 is True
    assert kwargs.get("disable_tf32") is None


def test_build_compile_kwargs_refuses_strict_build_when_api_cannot_disable_tf32(runtime):
    class FakeModule:
        __version__ = "9.9.9"
        dynamo = SimpleNamespace(
            compile=lambda exported_program, inputs, device=None, enabled_precisions=None,
            use_explicit_typing=False, **kwargs: None,
        )

    with pytest.raises(RuntimeError) as exc:
        _compile_kwargs(runtime, FakeModule)
    message = str(exc.value)
    assert "disable_tf32" in message and "TF32" in message
    assert "refusing" in message.lower()


@contextmanager
def _fake_prelu_context(model, enabled=True):
    yield 0


def _fake_handler(runtime, tmp_path, flavor="standard", *, strict=True):
    handler = runtime.handler.TorchTensorRTHandler(
        str(tmp_path), trt_optimization_level=5,
        flavor_decision=_decision(flavor), strict_fp32=strict,
    )
    return handler


def test_handler_strict_standard_build_engine_passes_disable_tf32_true(
        runtime, tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "backend.rve_backend.pytorch.prelu_rewrite",
        SimpleNamespace(prelu_rewrite_context=_fake_prelu_context),
    )
    monkeypatch.setattr(runtime.handler, "nnmodule_to_dynamo", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(runtime.handler, "log", lambda *a, **k: None)

    captured = []

    def fake_compile(exported_program, inputs, device=None, enabled_precisions=None,
                     use_explicit_typing=False, disable_tf32=False, optimization_level=None,
                     num_avg_timing_iters=None, min_block_size=None, workspace_size=None,
                     max_aux_streams=None, debug=False, **kwargs):
        captured.append({"disable_tf32": disable_tf32, "kwargs": kwargs})
        return SimpleNamespace(_trt_engines=[object()])

    monkeypatch.setattr(runtime.torch_tensorrt.dynamo, "compile", fake_compile)
    handler = _fake_handler(runtime, tmp_path, "standard")
    monkeypatch.setattr(handler, "grid_sample_decomp", lambda program: program)
    handler.build_engine(
        model=object(), dtype=runtime.torch.float16, device=object(),
        example_inputs=[], trt_engine_name="nafnet-strict", dynamic_shapes=None,
        tiling_optimization_level="none", kind=cache.KIND_TORCHSCRIPT,
    )
    assert captured and captured[0]["disable_tf32"] is True


def test_handler_strict_rtx_build_refuses_without_override_and_allows_with_it(
        runtime, tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "backend.rve_backend.pytorch.prelu_rewrite",
        SimpleNamespace(prelu_rewrite_context=_fake_prelu_context),
    )
    monkeypatch.setattr(runtime.handler, "nnmodule_to_dynamo", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(runtime.handler, "log", lambda *a, **k: None)
    monkeypatch.delenv(preflight.NVIDIA_TF32_OVERRIDE_ENV, raising=False)

    captured = []

    def fake_compile(exported_program, inputs, device=None, enabled_precisions=None,
                     use_explicit_typing=False, disable_tf32=False, optimization_level=None,
                     num_avg_timing_iters=None, min_block_size=None, workspace_size=None,
                     max_aux_streams=None, debug=False, **kwargs):
        captured.append({"disable_tf32": disable_tf32})
        return SimpleNamespace(_trt_engines=[object()])

    monkeypatch.setattr(runtime.torch_tensorrt.dynamo, "compile", fake_compile)
    handler = _fake_handler(runtime, tmp_path, "rtx")
    monkeypatch.setattr(handler, "grid_sample_decomp", lambda program: program)

    with pytest.raises(preflight.StrictFp32RefusalError):
        handler.build_engine(
            model=object(), dtype=runtime.torch.float16, device=object(),
            example_inputs=[], trt_engine_name="nafnet-rtx-unsafe", dynamic_shapes=None,
            tiling_optimization_level="none", kind=cache.KIND_TORCHSCRIPT,
        )
    assert captured == []

    monkeypatch.setenv(preflight.NVIDIA_TF32_OVERRIDE_ENV, "0")
    handler.build_engine(
        model=object(), dtype=runtime.torch.float16, device=object(),
        example_inputs=[], trt_engine_name="nafnet-rtx-safe", dynamic_shapes=None,
        tiling_optimization_level="none", kind=cache.KIND_TORCHSCRIPT,
    )
    assert captured == [{"disable_tf32": False}]


def test_raw_build_plan_clears_tf32_and_refuses_when_api_cannot(runtime, tmp_path, monkeypatch):
    raw_mod = importlib.import_module("backend.rve_backend.pytorch.RawTRTEngine")
    onnx = tmp_path / "tiny.onnx"
    onnx.write_bytes(b"fake onnx")
    plan = tmp_path / "tiny.plan"

    def fake_trt(*, with_tf32_flag=True, with_clear_flag=True):
        calls = SimpleNamespace(cleared=[], flags=None)

        class Builder:
            def __init__(self, logger):
                pass

            def create_network(self, flags):
                calls.flags = flags
                return object()

            def create_builder_config(self):
                config = SimpleNamespace()
                if with_clear_flag:
                    config.clear_flag = lambda flag: calls.cleared.append(flag)
                return config

            def build_serialized_network(self, network, config):
                return b"PLAN"

        class OnnxParser:
            def __init__(self, network, logger):
                self.num_errors = 0

            def parse(self, data):
                return True

        tiling = SimpleNamespace(NONE=0, MODERATE=1, FULL=2)
        builder_flags = SimpleNamespace(FP16=1)
        if with_tf32_flag:
            builder_flags.TF32 = 4
        return SimpleNamespace(
            Builder=Builder, OnnxParser=OnnxParser,
            NetworkDefinitionCreationFlag=SimpleNamespace(EXPLICIT_BATCH=0),
            BuilderFlag=builder_flags,
            TilingOptimizationLevel=tiling,
            ProfilingVerbosity=SimpleNamespace(DETAILED=1),
        ), calls

    logs = []
    monkeypatch.setattr(raw_mod, "log", lambda msg, *a, **k: logs.append(str(msg)))
    fake, calls = fake_trt()
    monkeypatch.setattr(raw_mod, "trt", fake)
    raw_mod.build_plan(
        str(onnx), str(plan), fp16=False, tiling="full", optimization_level=5,
        disable_tf32=True,
    )
    assert calls.cleared == [4]
    assert plan.read_bytes() == b"PLAN"
    assert any("strict-fp32" in line and "TF32" in line for line in logs), logs

    plan.unlink()
    fake_no_flag, _ = fake_trt(with_tf32_flag=False)
    monkeypatch.setattr(raw_mod, "trt", fake_no_flag)
    with pytest.raises(RuntimeError) as exc:
        raw_mod.build_plan(str(onnx), str(plan), fp16=False, disable_tf32=True)
    assert "TF32" in str(exc.value) and "refusing" in str(exc.value).lower()
    assert not plan.exists()

    fake_no_clear, _ = fake_trt(with_clear_flag=False)
    monkeypatch.setattr(raw_mod, "trt", fake_no_clear)
    with pytest.raises(RuntimeError):
        raw_mod.build_plan(str(onnx), str(plan), fp16=False, disable_tf32=True)


def test_upscale_torch_wires_strict_policy_into_identity_environment_and_handler():
    source = (Path(__file__).resolve().parents[2] / "backend/rve_backend/pytorch/upscale_torch.py").read_text(
        encoding="utf-8",
    )
    assert "strict_fp32 = requires_strict_fp32(arch_name)" in source
    assert "disable_tf32=strict_fp32" in source
    assert "strict_fp32=strict_fp32" in source
