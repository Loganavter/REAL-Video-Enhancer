"""
MIT License

Copyright (c) 2024 TNTwise

cPermission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import inspect
import sys
import os
from ..utils.util import suppress_stdout_stderr, warnAndLog, log
from ..version import __version__
import time
from .trt_flavor import (
    FLAVORS,
    FLAVOR_AUTO,
    FLAVOR_RTX,
    FLAVOR_STANDARD,
    FlavorUnavailableError,
    TrtFlavorDecision,
    active_decision,
    bootstrap_flavor,
    normalize_flavor,
    resolve_flavor,
    runtime_package_for,
)
from .trt_engine_cache import (
    KIND_RAW,
    KIND_TORCHSCRIPT,
    KINDS,
    EngineIdentity,
    cleanup_stale_engines,
    engine_appendix,
    prelu_rewrite_tag,
)
from .preflight import (
    StrictFp32RefusalError,
    strict_fp32_rtx_refusal,
)
from .unicode_paths import load_jit, save_torchscript


def _bootstrap_import() -> TrtFlavorDecision | None:
    """Pick one vendor root before torch_tensorrt/tensorrt are imported.

    A direct import of this module outside the backend entry point still works: when no
    vendor root is installed and the flavor is not pinned, fall through to the already
    installed stack (legacy checkouts / test doubles). An explicit pin still fails.
    """
    pin = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
    active = active_decision()
    if active is not None and pin == FLAVOR_AUTO:
        # The backend entry point already chose this process's stack from --preflight;
        # re-resolving auto here would silently replace it with standard.
        return active
    try:
        return bootstrap_flavor(preflight=FLAVOR_AUTO,
                                app_root=os.environ.get("RVE_APP_DIR") or None)
    except FlavorUnavailableError:
        if pin in FLAVORS:
            raise
        return None


with suppress_stdout_stderr():
    _IMPORT_FLAVOR_DECISION = _bootstrap_import()
    import torch
    from . import trt_runtime

    _RUNTIME_STATE = trt_runtime.bootstrap(decision=_IMPORT_FLAVOR_DECISION)

trt = _RUNTIME_STATE.tensorrt
torch_tensorrt = _RUNTIME_STATE.torch_tensorrt


def _runtime_torch_tensorrt_module():
    return torch_tensorrt


def _runtime_package_name(module=None) -> str | None:
    module = torch_tensorrt if module is None else module
    proxy = getattr(module, "_TensorRTProxyModule", None)
    package = getattr(proxy, "package_name", None) if proxy is not None else None
    if package:
        return str(package)
    return None


def _flavor_from_package_name(package: str | None) -> str | None:
    text = str(package or "").strip().lower()
    if text in ("tensorrt_rtx", "tensorrt-rtx"):
        return FLAVOR_RTX
    if text == "tensorrt":
        return FLAVOR_STANDARD
    return None


def _compile_signature_info(torch_tensorrt_module):
    """(explicit parameter names, accepts **kwargs, CompilationSettings field names)."""
    dynamo = getattr(torch_tensorrt_module, "dynamo", None)
    compile_fn = getattr(dynamo, "compile", None)
    explicit: set[str] = set()
    var_kwargs = False
    if compile_fn is not None:
        try:
            signature = inspect.signature(compile_fn)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            for name, parameter in signature.parameters.items():
                if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                    var_kwargs = True
                elif parameter.kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.POSITIONAL_ONLY,
                ):
                    explicit.add(name)
    settings_cls = getattr(dynamo, "CompilationSettings", None)
    if settings_cls is None:
        settings_cls = getattr(torch_tensorrt_module, "CompilationSettings", None)
    settings_fields: set[str] = set()
    if settings_cls is not None:
        fields = getattr(settings_cls, "__dataclass_fields__", None)
        if isinstance(fields, dict):
            settings_fields = set(fields)
        else:
            try:
                settings_fields = set(inspect.signature(settings_cls).parameters)
            except (TypeError, ValueError):
                settings_fields = set(getattr(settings_cls, "__annotations__", {}) or {})
    return explicit, var_kwargs, settings_fields, settings_cls


def _make_settings(settings_cls, values: dict):
    try:
        return settings_cls(**values)
    except TypeError:
        instance = settings_cls()
        for key, value in values.items():
            try:
                setattr(instance, key, value)
            except Exception as error:  # noqa: BLE001
                raise RuntimeError(
                    f"torch_tensorrt CompilationSettings cannot carry {key}: {error}"
                ) from error
        return instance


def build_compile_kwargs(
    torch_tensorrt_module,
    *,
    torch_module,
    dtype,
    device,
    trt_multi_precision_engine: bool = False,
    debug: bool = False,
    num_avg_timing_iters: int = 8,
    workspace_size: int = 0,
    min_block_size: int = 1,
    max_aux_streams: int | None = None,
    optimization_level: int = 5,
    disable_tf32: bool = False,
    log_fn=None,
) -> dict:
    """The compile kwargs this torch_tensorrt build actually accepts.

    Optional/deprecated kwargs are dropped only with an explicit log line per key.
    Precision is never dropped silently: if this API has neither the direct
    ``enabled_precisions``/``use_explicit_typing`` kwargs nor a ``CompilationSettings``
    that carries them, the build raises instead of silently compiling fp32.
    """
    emit = log_fn or log
    enabled_precisions = (
        {torch_module.float} if trt_multi_precision_engine else {dtype}
    )
    use_explicit_typing = bool(trt_multi_precision_engine)
    wanted: dict = {
        "device": device,
        "enabled_precisions": enabled_precisions,
        "use_explicit_typing": use_explicit_typing,
        "debug": debug,
        "num_avg_timing_iters": num_avg_timing_iters,
        "workspace_size": workspace_size,
        "min_block_size": min_block_size,
        "max_aux_streams": max_aux_streams,
        "optimization_level": optimization_level,
    }
    if disable_tf32:
        wanted["disable_tf32"] = True
    explicit, var_kwargs, settings_fields, settings_cls = _compile_signature_info(
        torch_tensorrt_module
    )
    accepts_settings = "settings" in explicit
    # Torch-TensorRT 2.15's dynamo.compile takes explicit options + **kwargs, keeps an
    # internal CompilationSettings schema without enabled_precisions/use_explicit_typing,
    # and derives the TensorRT precision from the exported program/input dtypes. Passing
    # schema-only names as kwargs is silently ignored by its **kwargs handler, so only
    # explicit parameters and a real settings argument are forwarded.
    modern_graph_precision = (
        var_kwargs
        and settings_cls is not None
        and "enabled_precisions" not in explicit
        and "enabled_precisions" not in settings_fields
        and "use_explicit_typing" not in explicit
        and "use_explicit_typing" not in settings_fields
    )

    kwargs: dict = {}
    settings_values: dict = {}
    precision_keys = {"enabled_precisions", "use_explicit_typing"}
    for key, value in wanted.items():
        if accepts_settings and key in settings_fields and key not in explicit:
            settings_values[key] = value
            continue
        if key in explicit:
            kwargs[key] = value
            continue
        if key == "disable_tf32":
            raise RuntimeError(
                f"torch_tensorrt {getattr(torch_tensorrt_module, '__version__', '?')} "
                f"does not expose disable_tf32 on dynamo.compile or CompilationSettings; "
                f"refusing a strict-fp32 engine build because TF32 would stay enabled."
            )
        if key in precision_keys:
            if modern_graph_precision:
                emit(
                    "torch_tensorrt 2.15 derives precision from the exported model/input "
                    f"dtype; omitting deprecated {key!r}"
                )
                continue
            required = key == "enabled_precisions" or bool(value)
            if required:
                raise RuntimeError(
                    f"torch_tensorrt {getattr(torch_tensorrt_module, '__version__', '?')} "
                    f"does not expose {key!r} on dynamo.compile or CompilationSettings; "
                    f"refusing to build an engine with uncertain precision "
                    f"(wanted {dtype})."
                )
            emit(f"torch_tensorrt compile does not accept {key}; omitting it")
            continue
        emit(f"torch_tensorrt compile does not accept {key}; omitting it")

    if settings_values and settings_cls is not None:
        kwargs["settings"] = _make_settings(settings_cls, settings_values)
    return kwargs

def _normalize_example_inputs(example_inputs):
    # Accept torch.Tensor or sequence of tensors; always return a tuple of args
    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,)
    # If already a list/tuple
    if len(example_inputs) == 1 and isinstance(example_inputs[0], torch.Tensor):
        return (example_inputs[0],)
    return tuple(example_inputs)

def torchscript_to_dynamo(model: torch.ScriptModule, example_inputs):
    """Converts a TorchScript module to a Dynamo program."""
    from torch._export.converter import TS2EPConverter

    sample_args = _normalize_example_inputs(example_inputs)
    traced = torch.jit.trace(model, sample_args)
    return TS2EPConverter(traced, sample_args=sample_args, sample_kwargs=None).convert()

def nnmodule_to_dynamo(
    model: torch.nn.Module, example_inputs: list[torch.Tensor], dynamic_shapes=None
):
    """Converts a nn.Module to a Dynamo program."""
    return torch.export.export(
        model, tuple(example_inputs), dynamic_shapes=dynamic_shapes
    )

"""onnx_support = True
try:
    import onnx
except ImportError:
    onnx_support = False"""


class TorchTensorRTHandler: 
    """
    Args:
        trt_workspace_size (int): The workspace size to use when compiling models using TensorRT. Defaults to 0.
        max_aux_streams (int | None): The maximum number of auxiliary streams to use when compiling models using TensorRT. Defaults to None.
        trt_optimization_level (int): The optimization level to use when compiling models using TensorRT. Defaults to 5.
        debug (bool): Whether to enable debugging when compiling models using TensorRT. Defaults to False.

        Level 5 is not a taste: the default level 3 leaves every PReLU as its own pass, which measured
        78.33 ms per frame against 47.50 at level 5 on the same ONNX and the same card
        (harness/docs/wsp/verified/fp16-engine-layers.txt). Every caller passes this value today, so this default
        is a fallback - but a fallback that silently costs a third of the frame is the wrong one.


        multi precision engines seem to not like torchscript2exportedprogram,
        or maybe its just the model not playing nice with explicit_typing,
        either way, forcing one precision helps with speed in some cases.
    """

    trt_path_appendix = (f"_{__version__}.engine") # legacy default; instances carry flavor/kind

    def __init__(
        self,
        model_parent_path: str,
        max_aux_streams: int | None = None,
        debug: bool = False,
        trt_optimization_level: int | str = 5,
        trt_workspace_size: int = 0,
        preflight: str = "auto",
        trt_flavor: str | None = None,
        flavor_decision: TrtFlavorDecision | None = None,
        app_root: str | None = None,
        env: dict | None = None,
        strict_fp32: bool = False,
    ):
        self.tensorrt_version = trt.__version__  # can just grab version from here instead of importing trt and torch trt in all related files
        self.torch_tensorrt_version = torch_tensorrt.__version__
        self.preflight = preflight
        self.flavor_decision = self._resolve_decision(
            preflight=preflight, trt_flavor=trt_flavor,
            flavor_decision=flavor_decision, app_root=app_root, env=env,
        )
        self.flavor = self.flavor_decision.resolved
        self.runtime_package = self.flavor_decision.runtime_package
        self.strict_fp32 = bool(strict_fp32)

        self.trt_workspace_size = trt_workspace_size
        self.max_aux_streams = max_aux_streams
        if isinstance(trt_optimization_level, str) and not trt_optimization_level.isdigit():
            # "auto" is resolved by the lane constructors (they know the detected architecture)
            # before any engine name is built; reaching the builder unresolved means a caller
            # path forgot - take the adapter's fallback rather than feeding TRT a string.
            from .trt_level_adapter import FALLBACK_LEVEL

            log(f"TensorRT optimization level {trt_optimization_level!r} reached the builder "
                f"unresolved; using fallback {FALLBACK_LEVEL}")
            trt_optimization_level = FALLBACK_LEVEL
        self.optimization_level = int(trt_optimization_level)
        self.debug = debug
        self.model_parent_path = model_parent_path
        self._kind_overrides: dict[str, str] = {}
        # Real in-process build timings (seconds): None on a cache-hit/load path. The lane
        # constructors pass these to the local GPU profile; they are never guesses.
        self.last_build_s: float | None = None
        self.last_build_engine: str | None = None
        self.build_seconds: dict[str, float] = {}
        self.trt_path_appendix = engine_appendix(
            self.flavor,
            KIND_RAW if self.raw_trt_enabled() else KIND_TORCHSCRIPT,
            __version__,
        )
        # Clear stale engines of THIS flavor/version only; the other stack's engines stay.
        removed = cleanup_stale_engines(
            self.model_parent_path,
            flavor=self.flavor,
            tensorrt_version=self.tensorrt_version,
            torch_tensorrt_version=self.torch_tensorrt_version,
            rve_version=__version__,
            log=log,
        )
        if removed:
            print("Cleared old TensorRT models...", file=sys.stderr)

    def _resolve_decision(self, *, preflight, trt_flavor, flavor_decision, app_root, env):
        if isinstance(flavor_decision, TrtFlavorDecision):
            decision = flavor_decision
        else:
            environ = dict(os.environ if env is None else env)
            # The user's explicit pin is checked against the imported runtime below;
            # the internally selected ``trt_flavor`` must not turn an auto run into a
            # hard pin that blocks the legacy site-packages fallback.
            user_pin = normalize_flavor(environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
            pin_env = user_pin
            if trt_flavor is not None and normalize_flavor(trt_flavor) in FLAVORS:
                selected = normalize_flavor(trt_flavor)
                if user_pin in FLAVORS and user_pin != selected:
                    raise FlavorUnavailableError(
                        f"RVE_TRT_FLAVOR={user_pin} conflicts with selected TensorRT flavor "
                        f"{selected!r}; refusing to switch a pinned flavor"
                    )
                environ["RVE_TRT_FLAVOR"] = selected
                pin_env = selected
            try:
                decision = resolve_flavor(preflight=preflight, app_root=app_root, env=environ)
            except FlavorUnavailableError:
                if user_pin in FLAVORS:
                    raise
                # No vendor roots installed but a TensorRT runtime is already importable (legacy
                # dev checkout or test double): use its package identity rather than crashing.
                actual = _flavor_from_package_name(_runtime_package_name())
                if actual is None and "torch_tensorrt" not in sys.modules:
                    raise
                actual = actual or FLAVOR_STANDARD
                decision = TrtFlavorDecision(
                    requested=actual,
                    resolved=actual,
                    runtime_package=runtime_package_for(actual),
                    fallback=False,
                    reason="Using already-imported TensorRT runtime (no vendor root resolved)",
                )
        # Never silently use a different runtime than the one the decision names.
        actual = _flavor_from_package_name(_runtime_package_name())
        if actual is not None and actual != decision.resolved:
            pin = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
            if pin in FLAVORS:
                raise FlavorUnavailableError(
                    f"TensorRT flavor {pin!r} was pinned but the imported torch_tensorrt runtime "
                    f"reports {actual!r}; check the vendor root/import order"
                )
            reason = (
                f"requested {decision.requested} TensorRT but the imported torch_tensorrt "
                f"runtime is {actual}; using {actual}"
            )
            log(f"TRT flavor fallback: {reason}")
            decision = TrtFlavorDecision(
                requested=decision.requested,
                resolved=actual,
                runtime_package=runtime_package_for(actual),
                fallback=True,
                reason=reason,
            )
        return decision

    def _note_preflight_runtime(self) -> None:
        """Say when the requested preflight side is not the runtime selected for this process."""
        requested = str(getattr(self, "preflight", "auto")).strip().lower()
        flavor = getattr(self, "flavor", None)
        already_fallback = bool(getattr(self.flavor_decision, "fallback", False))
        if requested == "fast" and flavor != FLAVOR_RTX and not already_fallback:
            log("preflight fast requests TensorRT-RTX; using standard TensorRT runtime "
                "(set RVE_TRT_FLAVOR=rtx or install the RTX stack to use it)")
        elif requested == "best" and flavor != FLAVOR_STANDARD and not already_fallback:
            log("preflight best requests standard TensorRT; using TensorRT-RTX runtime")

    def grid_sample_decomp(self, exported_program):
        from torch_tensorrt.dynamo.conversion.impl.grid import GridSamplerInterpolationMode
        GridSamplerInterpolationMode.update(
            {
                0: trt.InterpolationMode.LINEAR,
                1: trt.InterpolationMode.NEAREST,
                2: trt.InterpolationMode.CUBIC,
            }
        )
        return exported_program

    def _effective_kind(self, trt_engine_name: str, kind: str | None = None) -> str:
        override = self._kind_overrides.get(trt_engine_name)
        if override:
            return override
        if kind in KINDS:
            return str(kind)
        return KIND_RAW if self.raw_trt_enabled() else KIND_TORCHSCRIPT

    def engine_path(self, trt_engine_name: str, kind: str | None = None) -> str:
        """The filesystem path (base engine path; raw adds ``.plan``) for a name."""
        effective = self._effective_kind(trt_engine_name, kind)
        return os.path.join(
            self.model_parent_path,
            trt_engine_name + engine_appendix(self.flavor, effective, __version__),
        )

    def check_engine_exists(self, trt_engine_name: str, kind: str | None = None) -> bool:
        """Checks if a TensorRT engine exists at the specified path (never another flavor)."""
        effective = self._effective_kind(trt_engine_name, kind)
        trt_engine_path = self.engine_path(trt_engine_name, effective)
        if effective == KIND_RAW:
            return os.path.exists(trt_engine_path + ".plan")
        return os.path.exists(trt_engine_path)

    def raw_trt_enabled(self) -> bool:
        """Build with the raw TRT builder instead of torch_tensorrt (ledger E19)."""
        return os.environ.get("RVE_RAW_TRT", "0") == "1"

    def build_engine(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype,
        device: torch.device,
        example_inputs: list[torch.Tensor],
        trt_engine_name: str,
        trt_multi_precision_engine: bool = False,
        dynamic_shapes: dict | None = None,
        num_avg_timing_iters: int = 8,
        tiling_optimization_level: str = "moderate",
        kind: str | None = None,
    ):
        """
        Returns a Torch TensorRT engine built from the provided model.
        """
        start_time = time.time()
        from .torch_utils import TorchUtils

        self.last_build_s = None
        self.last_build_engine = None
        self.build_seconds.pop(trt_engine_name, None)
        self._note_preflight_runtime()
        TorchUtils.clear_cache()
        effective_kind = self._effective_kind(trt_engine_name, kind)
        strict = bool(getattr(self, "strict_fp32", False))
        disable_tf32_builder = strict and self.flavor == FLAVOR_STANDARD
        if strict and self.flavor == FLAVOR_RTX:
            refusal = strict_fp32_rtx_refusal(
                None, FLAVOR_RTX, os.environ, strict_fp32=True,
            )
            if refusal is not None:
                raise StrictFp32RefusalError(refusal)
        rewrite_prelu = bool(prelu_rewrite_tag(self.flavor))
        # The raw builder is faster on this graph (ledger E22: 11.01 s against 11.92 s on the same
        # clip, picture bit-identical). Engines are static per resolution by default (tensorrt_
        # dynamic_shapes is off), which is exactly the shape this path exports; the opt-in dynamic
        # mode is skipped, and any failure falls through to torch_tensorrt rather than costing a
        # render.
        if self.raw_trt_enabled() and dynamic_shapes is None and effective_kind == KIND_RAW:
            raw_base = self.engine_path(trt_engine_name, KIND_RAW)
            try:
                from .RawTRTEngine import RawTRTEngine, build_plan, export_onnx
                from .prelu_rewrite import prelu_rewrite_context
                onnx_path = raw_base + ".onnx"
                with prelu_rewrite_context(model, rewrite_prelu) as rewritten:
                    if rewritten:
                        log(f"TensorRT-RTX PReLU rewrite: {rewritten} nn.PReLU module(s) -> "
                            f"relu(x) + slope * min(x, 0)")
                    export_onnx(model, example_inputs, onnx_path)
                build_plan(onnx_path, raw_base + ".plan", fp16=(dtype == torch.float16),
                           tiling=tiling_optimization_level,
                           optimization_level=self.optimization_level,
                           disable_tf32=disable_tf32_builder)
                self._kind_overrides[trt_engine_name] = KIND_RAW
                build_s = time.time() - start_time
                self.last_build_s = build_s
                self.last_build_engine = trt_engine_name
                self.build_seconds[trt_engine_name] = build_s
                log(f"TensorRT engine built in {build_s:.2f} seconds "
                    f"(raw builder, flavor {self.flavor}).")
                TorchUtils.clear_cache()
                return RawTRTEngine(raw_base + ".plan")
            except Exception as error:
                log(f"raw TensorRT path failed ({error}); falling back to torch_tensorrt "
                    f"(flavor {self.flavor})")
                for stale in (raw_base + ".plan", raw_base + ".onnx"):
                    if os.path.exists(stale):
                        try:
                            os.remove(stale)
                        except OSError:
                            pass
                self._kind_overrides[trt_engine_name] = KIND_TORCHSCRIPT
                effective_kind = KIND_TORCHSCRIPT
        elif effective_kind == KIND_RAW and dynamic_shapes is not None:
            log("raw TensorRT path exports one static shape; this engine asked for dynamic "
                "(tensorrt_dynamic_shapes), so torch_tensorrt builds it")
            self._kind_overrides[trt_engine_name] = KIND_TORCHSCRIPT
            effective_kind = KIND_TORCHSCRIPT
        elif effective_kind == KIND_RAW and not self.raw_trt_enabled():
            log("raw TensorRT kind was requested but RVE_RAW_TRT is not enabled; using torch_tensorrt")
            self._kind_overrides[trt_engine_name] = KIND_TORCHSCRIPT
            effective_kind = KIND_TORCHSCRIPT
        else:
            effective_kind = KIND_TORCHSCRIPT
            self._kind_overrides.setdefault(trt_engine_name, KIND_TORCHSCRIPT)
        trt_engine_path = self.engine_path(trt_engine_name, effective_kind)
        log(f"Building TensorRT engine {os.path.basename(trt_engine_path)}. This may take a while...")
        if dtype == torch.float16:
            # Why fp16 is built even when the preset says int8: this app's int8 is a Triton BODY (the sixteen
            #64-channel body convolutions) that runs INSIDE this fp16 engine - head, tail, upsampler and the
            # residual stay here (`pytorch/compact/int8_body.py`). The line above used to read as a bug next to a
            # "Fast (int8)" setting; naming the split is cheaper than explaining it again (measured 2026-12-13).
            log("TensorRT fp16 is the CARRIER engine: head, tail, upsampler and residual run here. The int8 body "
                "replaces only the sixteen body convolutions inside it, and only on the whole-frame path - never on "
                "a tiled render. The Fast preset FORCES that body with no comparison; a per-video verdict exists "
                "only under `auto`, which the window does not send (the certification was withdrawn 2026-11-19).")
        
        torch_tensorrt = trt_runtime.require_compile_frontend()
        with suppress_stdout_stderr():
            from .prelu_rewrite import prelu_rewrite_context
            with prelu_rewrite_context(model, rewrite_prelu) as rewritten:
                if rewritten:
                    log(f"TensorRT-RTX PReLU rewrite: {rewritten} nn.PReLU module(s) -> "
                        f"relu(x) + slope * min(x, 0)")
                exported_program = nnmodule_to_dynamo(model, example_inputs, dynamic_shapes=dynamic_shapes)
            TorchUtils.clear_cache()

            exported_program = self.grid_sample_decomp(exported_program)

            compile_kwargs = build_compile_kwargs(
                torch_tensorrt,
                torch_module=torch,
                dtype=dtype,
                device=device,
                trt_multi_precision_engine=trt_multi_precision_engine,
                debug=self.debug,
                num_avg_timing_iters=num_avg_timing_iters,
                workspace_size=self.trt_workspace_size,
                min_block_size=1,
                max_aux_streams=self.max_aux_streams,
                optimization_level=self.optimization_level,
                disable_tf32=disable_tf32_builder,
                log_fn=log,
            )
            settings_arg = compile_kwargs.get("settings")
            if disable_tf32_builder:
                tf32_disabled = bool(compile_kwargs.get("disable_tf32")) or bool(
                    getattr(settings_arg, "disable_tf32", False)
                )
                if not tf32_disabled:
                    raise RuntimeError(
                        "strict-fp32 engine build requested TF32 disabled but the compile "
                        "kwargs/CompilationSettings do not carry disable_tf32=True; refusing "
                        "to build an engine with TF32 enabled for this model."
                    )
            precision_explicit = (
                "enabled_precisions" in compile_kwargs
                or (settings_arg is not None and hasattr(settings_arg, "enabled_precisions"))
            )
            if not precision_explicit and not trt_multi_precision_engine:
                input_dtypes = {
                    tensor.dtype for tensor in example_inputs
                    if isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
                }
                if input_dtypes and input_dtypes != {dtype}:
                    raise RuntimeError(
                        "torch_tensorrt 2.15 derives precision from the exported graph, "
                        f"but the example inputs are {sorted(str(d) for d in input_dtypes)} "
                        f"while {dtype} was requested; refusing to build at the wrong precision."
                    )
                log(
                    "torch_tensorrt 2.15 compiles precision from the exported "
                    f"model/input dtype ({dtype}); no deprecated enabled_precisions kwarg"
                )

            # Tiling keeps per-layer intermediates in L2 between consecutive kernels.
            # On convolution-heavy SR nets this is worth ~10% (measured on RTX 4060 Ti:
            # 57.5 ms -> 52.7 ms at 1080p for realesr-animevideov3). Some graphs do not
            # support it (the builder fails), so fall back to the plain build.
            model_trt = None
            if tiling_optimization_level and tiling_optimization_level != "none":
                try:
                    model_trt = torch_tensorrt.dynamo.compile(
                        exported_program,
                        tuple(example_inputs),
                        tiling_optimization_level=tiling_optimization_level,
                        **compile_kwargs,
                    )
                except Exception as e:
                    log(
                        f"TensorRT tiling optimization '{tiling_optimization_level}' failed "
                        f"({e}), rebuilding without it"
                    )
                    model_trt = None
            if model_trt is None:
                model_trt = torch_tensorrt.dynamo.compile(
                    exported_program,
                    tuple(example_inputs),
                    **compile_kwargs,
                )
        
        # How many TRT sub-engines the partitioner produced. One means the whole graph is in TRT;
        # more than one means something stayed in torch between them, which costs far more than the
        # ops themselves (ledger E23: the padded head measured 71% slower and this is the number that
        # says whether that is the graph or the partition).
        engines = getattr(model_trt, "_trt_engines", None)
        if engines is not None:
            log(f"TensorRT partitioning: {len(engines)} sub-engine(s)")
        build_s = time.time() - start_time
        self.last_build_s = build_s
        self.last_build_engine = trt_engine_name
        self.build_seconds[trt_engine_name] = build_s
        log(f"TensorRT engine built in {build_s:.2f} seconds.")
        TorchUtils.clear_cache()
        return model_trt

    def save_engine(self, trt_engine: torch.jit.ScriptModule, trt_engine_name: str,
                    example_inputs: list[torch.Tensor], kind: str | None = None):
        """Saves a TensorRT engine to the specified path."""
        from .torch_utils import TorchUtils

        from .RawTRTEngine import RawTRTEngine
        if isinstance(trt_engine, RawTRTEngine):
            self._kind_overrides[trt_engine_name] = KIND_RAW
            # the plan is already on disk next to the engine name; nothing to serialise
            log(f"raw TensorRT plan kept at {os.path.basename(trt_engine.plan_path)}")
            return
        self._kind_overrides[trt_engine_name] = KIND_TORCHSCRIPT
        trt_engine_path = self.engine_path(trt_engine_name, KIND_TORCHSCRIPT)
        # PyTorch's C++ path handling cannot open a non-ASCII Windows path
        # (torch.jit.save reports "Parent directory ... does not exist" for
        # C:\Users\<кириллица>\... although it exists). Save to an ASCII temp
        # file and move the finished bytes with Python's Unicode-safe APIs.
        torch_tensorrt = trt_runtime.require_compile_frontend()
        save_torchscript(
            lambda target: torch_tensorrt.save(
                trt_engine,
                target,
                output_format="torchscript",
                inputs=tuple(example_inputs),
            ),
            trt_engine_path,
        )
        TorchUtils.clear_cache()

    def quarantine_engine(self, trt_engine_name: str, kind: str | None = None) -> str | None:
        """Rename a corrupt/incompatible engine (and raw plan) aside so it is rebuilt once."""
        effective = self._effective_kind(trt_engine_name, kind)
        base = self.engine_path(trt_engine_name, effective)
        targets = [base + ".plan", base + ".onnx"] if effective == KIND_RAW else [base]
        quarantined = None
        for target in targets:
            if not os.path.exists(target):
                continue
            destination = target + ".corrupt"
            try:
                os.replace(target, destination)
                log(f"Quarantined TensorRT engine {os.path.basename(target)} -> "
                    f"{os.path.basename(destination)}")
                if quarantined is None:
                    quarantined = destination
            except OSError as error:
                log(f"Failed to quarantine {target}: {error}")
        TorchTensorRTHandler._engine_cache.pop(base, None)
        TorchTensorRTHandler._engine_cache.pop(base + ".plan", None)
        return quarantined

    # ONE LOAD PER ENGINE PER PROCESS (measured 2026-11-20): the probe loads the engine as its reference and
    # the render path loads the same file again 3 s later, so the start-up paid 0.11 s twice for a 32 MB plan.
    # The cache is keyed by absolute path and holds the module itself - a ScriptModule is stateless at inference,
    # so sharing it is safe; `_trt_engines` is the module's own partitioning list and is read-only here.
    _engine_cache: dict[str, "torch.jit.ScriptModule"] = {}

    @staticmethod
    def load_engine_path(path: str) -> torch.jit.ScriptModule:
        """Load a TorchScript engine from any path (Unicode-safe on Windows)."""
        return load_jit(path)

    def load_engine(self, trt_engine_name: str, kind: str | None = None) -> torch.jit.ScriptModule:
        """Loads a TensorRT engine from the specified path."""

        if self.strict_fp32 and self.flavor == FLAVOR_RTX:
            refusal = strict_fp32_rtx_refusal(
                None, FLAVOR_RTX, os.environ, strict_fp32=True,
            )
            if refusal is not None:
                raise StrictFp32RefusalError(refusal)
        effective = self._effective_kind(trt_engine_name, kind)
        trt_engine_path = self.engine_path(trt_engine_name, effective)
        if effective == KIND_RAW:
            plan_path = trt_engine_path + ".plan"
            if not os.path.exists(plan_path):
                raise FileNotFoundError(
                    f"raw TensorRT plan not found for flavor {self.flavor}: {plan_path}"
                )
            from .RawTRTEngine import RawTRTEngine
            _t_load = time.time()
            log(f"Loading raw TensorRT plan from {plan_path}.")
            engine = RawTRTEngine(plan_path)
            engine._ensure()  # validate now so corrupt/old-version plans trigger the rebuild path
            log(f"TensorRT engine loaded in {time.time() - _t_load:.2f} seconds "
                f"({os.path.basename(plan_path)}, raw, flavor {self.flavor}).")
            return engine
        _cached = TorchTensorRTHandler._engine_cache.get(trt_engine_path)
        if _cached is not None:
            log(f"TensorRT engine already loaded in this process: {os.path.basename(trt_engine_path)}")
            return _cached
        _t_load = time.time()
        log(f"Loading TensorRT engine from {trt_engine_path}.")
        try:
            loaded = load_jit(trt_engine_path).eval()
        except Exception as error:
            raise RuntimeError(
                f"TensorRT engine load failed for flavor {self.flavor}: {trt_engine_path}: {error}"
            ) from error
        log(f"TensorRT engine loaded in {time.time() - _t_load:.2f} seconds "
            f"({os.path.basename(trt_engine_path)}, flavor {self.flavor}).")
        TorchTensorRTHandler._engine_cache[trt_engine_path] = loaded
        engines = getattr(loaded, "_trt_engines", None)
        if engines is not None:
            log(f"TensorRT partitioning (loaded): {len(engines)} sub-engine(s)")
        return loaded


def load_or_rebuild(trt_handler, trt_engine_name: str, rebuild, *, kind: str | None = None,
                    log_fn=None):
    """Load an engine; on corrupt/incompatible/old-version failure quarantine and rebuild ONCE.

    ``rebuild`` is a zero-argument callable that builds+saves the same engine name. A second
    load failure or a rebuild failure raises an explicit error naming the engine and flavor.
    """
    emit = log_fn or log
    try:
        return trt_handler.load_engine(trt_engine_name, kind=kind)
    except Exception as load_error:
        emit(f"TensorRT engine load failed for {os.path.basename(trt_engine_name)} "
             f"(flavor {getattr(trt_handler, 'flavor', 'unknown')}): {load_error}; "
             f"quarantining and rebuilding once")
        try:
            trt_handler.quarantine_engine(trt_engine_name, kind=kind)
        except Exception as quarantine_error:  # noqa: BLE001
            emit(f"TensorRT engine quarantine failed: {quarantine_error}")
        try:
            rebuild()
            return trt_handler.load_engine(trt_engine_name, kind=kind)
        except Exception as rebuild_error:
            raise RuntimeError(
                f"TensorRT engine could not be loaded or rebuilt for "
                f"{os.path.basename(trt_engine_name)} "
                f"(flavor {getattr(trt_handler, 'flavor', 'unknown')}): {rebuild_error}"
            ) from rebuild_error
