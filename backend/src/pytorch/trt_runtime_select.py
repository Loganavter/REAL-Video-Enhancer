"""Select the TensorRT stack once, immediately before importing its runtime.

Pure stdlib: no torch / torch_tensorrt / tensorrt import lives here. The backend entry
point can resolve an explicit pin or ``fast``/``best`` at process start, but
``--preflight auto`` needs the model architecture, padded dimensions, frame count and
the model directory's engine cache to choose between the two stacks. Both stacks still
share the ``torch`` install, so the model loader can inspect all of that first and call
:func:`ensure_runtime_flavor` before any code does ``import torch_tensorrt``.

The module also owns the local GPU-profile glue: hardware fingerprint construction,
exact-configuration measurement lookup for preflight/level selection, and recording of
real render measurements back into ``gpu-profile.json``.  Every profile operation
degrades to "no measurement" (or a logged convenience failure on write) and never
raises into a render.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections.abc import Mapping
from numbers import Real
from typing import Callable, Iterable

from .gpu_profile import (
    DEFAULT_FILENAME,
    GpuProfileStore,
    HardwareFingerprint,
    MeasurementRecord,
)
from .preflight import (
    NVIDIA_TF32_OVERRIDE_ENV,
    StrictFp32RefusalError,
    candidate_flavors,
    generation_for_capability,
    normalize_generation,
    requires_strict_fp32,
    resolve_preflight,
    rtx_tf32_override_satisfied,
    strict_fp32_rtx_refusal,
)
from .trt_engine_cache import EngineIdentity, cached_engine_flavors
from .trt_flavor import (
    FLAVOR_AUTO,
    FLAVOR_RTX,
    FLAVOR_STANDARD,
    FLAVORS,
    FlavorUnavailableError,
    TrtFlavorDecision,
    activate_flavor,
    active_channel_context,
    active_decision,
    available_flavors,
    bootstrap_flavor,
    bootstrap_vendor_root,
    flavor_deferred,
    legacy_runtime_decision,
    normalize_flavor,
    runtime_package_for,
    set_active_decision,
    stack_versions,
    vendor_root,
)

IdentityForFlavor = Callable[[str, str, str], EngineIdentity | tuple[EngineIdentity, ...] | None]


def _active_app_root(app_root: str | os.PathLike | None) -> str | os.PathLike | None:
    """Resolve the app root from an activated manifest channel when omitted."""

    if app_root is not None:
        return app_root
    try:
        context = active_channel_context()
    except Exception:
        context = None
    if context and context.get("app_root"):
        return context["app_root"]
    return None


def _positive_finite(value: object) -> float | None:
    """A finite positive float, or None for anything else (bool is not a number here)."""
    if value is None or isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _coerce_int(value: object, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default


def _read_device_probe(device_probe: object = None) -> Mapping:
    """Call the device probe (default: Provenance.device()) and return its mapping.

    ``device_probe`` may be a callable returning a mapping or a mapping directly.
    Any failure yields an empty mapping, which makes fingerprint construction return
    None (no hardware identity, hence no profile matches and nothing recorded).
    """
    try:
        if device_probe is None:
            from ..utils import Provenance

            result = Provenance.device()
        elif callable(device_probe):
            result = device_probe()
        else:
            result = device_probe
    except Exception:
        return {}
    return result if isinstance(result, Mapping) else {}


def _probe_fields(probe: Mapping) -> tuple[str, str, str, str]:
    """(gpu_name, compute_capability, driver_version, cuda_version) from a probe mapping."""
    if not isinstance(probe, Mapping):
        return "", "", "", ""
    gpu = probe.get("gpu_name") or probe.get("device") or probe.get("name") or ""
    capability = (
        probe.get("compute_capability")
        or probe.get("capability")
        or probe.get("compute_cap")
        or ""
    )
    driver = probe.get("driver_version") or probe.get("driver") or ""
    cuda = probe.get("cuda_version") or probe.get("cuda") or ""
    return (str(gpu).strip(), str(capability).strip(), str(driver).strip(), str(cuda).strip())


def _version_fields(raw: object, flavor: str) -> tuple[str, str, str]:
    """(tensorrt_version, torch_tensorrt_version, cuda_version) from an injected mapping."""
    if isinstance(raw, Mapping):
        nested_raw = raw.get(flavor)
        source = nested_raw if isinstance(nested_raw, Mapping) else raw
        tensorrt = source.get("tensorrt_version") or source.get("tensorrt") or ""
        torch_tensorrt = (
            source.get("torch_tensorrt_version") or source.get("torch_tensorrt") or ""
        )
        cuda = source.get("cuda_version") or source.get("cuda") or ""
        return str(tensorrt).strip(), str(torch_tensorrt).strip(), str(cuda).strip()
    if isinstance(raw, (tuple, list)):
        tensorrt = raw[0] if len(raw) > 0 else ""
        torch_tensorrt = raw[1] if len(raw) > 1 else ""
        cuda = raw[2] if len(raw) > 2 else ""
        return str(tensorrt or "").strip(), str(torch_tensorrt or "").strip(), str(cuda or "").strip()
    return "", "", ""


def build_hardware_fingerprint(
    flavor: object,
    app_root: str | os.PathLike | None = None,
    *,
    device_probe: object = None,
    versions: object = None,
) -> HardwareFingerprint | None:
    """Build the current HardwareFingerprint for one TensorRT flavor (pure stdlib).

    The device fields come from ``device_probe`` (default ``Provenance.device()``,
    i.e. nvidia-smi name/compute_cap/driver; Provenance's ``device``/``capability``/
    ``driver`` keys are accepted as well as the fingerprint's own field names). Stack
    versions come from ``versions`` when injected (a mapping keyed directly or by
    flavor, or a tuple ``(trt, tt[, cuda])``) and otherwise from
    :func:`trt_flavor.stack_versions(flavor, app_root)`. Unknown optional fields stay
    empty strings in both selection and capture because both call this same helper.

    Returns None when no GPU name could be read: an unidentified machine must never
    match a stored measurement or write a record with an empty GPU.
    """
    try:
        probe = _read_device_probe(device_probe)
        gpu_name, capability, driver, probe_cuda = _probe_fields(probe)
        if not gpu_name:
            return None
        if callable(versions):
            try:
                versions = versions(flavor, app_root)
            except Exception:
                versions = None
        if versions is None:
            try:
                tensorrt_version, torch_tensorrt_version = stack_versions(flavor, app_root)
            except Exception:
                tensorrt_version, torch_tensorrt_version = None, None
            cuda_version = ""
        else:
            tensorrt_version, torch_tensorrt_version, cuda_version = _version_fields(
                versions, str(flavor or "").strip().lower()
            )
        flavor_name = str(flavor or "").strip().lower()
        if flavor_name not in FLAVORS:
            flavor_name = ""
        return HardwareFingerprint(
            gpu_name=gpu_name,
            compute_capability=capability,
            driver_version=driver,
            cuda_version=probe_cuda or cuda_version,
            tensorrt_version=str(tensorrt_version or ""),
            torch_tensorrt_version=str(torch_tensorrt_version or ""),
            flavor=flavor_name,
        )
    except Exception:
        return None


def load_profile_store(profile_path: str | os.PathLike | None) -> GpuProfileStore:
    """Load the local profile store; missing/corrupt/unreadable paths yield an empty store."""
    if profile_path is None:
        return GpuProfileStore()
    try:
        return GpuProfileStore.load(profile_path)
    except Exception:
        return GpuProfileStore(profile_path)


def current_selection_flavor(
    preflight: object = "auto",
    *,
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Best-known concrete TensorRT flavor for this process, or None when still ambiguous.

    Used only for profile lookups that must happen before the deferred flavor is
    selected (the level-5 budget decision). An already active decision or an explicit
    RVE_TRT_FLAVOR pin wins; an explicit fast/best preflight and a single installed
    stack resolve directly; deferred auto with two installed stacks stays None so no
    other flavor's measurements are silently borrowed.
    """
    try:
        decision = active_decision()
        if decision is not None and getattr(decision, "resolved", None) in FLAVORS:
            return str(decision.resolved)
        environ = os.environ if env is None else env
        pin = normalize_flavor(environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
        if pin in FLAVORS:
            return pin
        mode = getattr(preflight, "resolved", preflight)
        text = str(mode if mode is not None else FLAVOR_AUTO).strip().lower() or FLAVOR_AUTO
        if text == "fast":
            return FLAVOR_RTX
        if text == "best":
            return FLAVOR_STANDARD
        installed = available_flavors(_active_app_root(app_root))
        if len(installed) == 1:
            return installed[0]
    except Exception:
        pass
    return None


def profile_measured_overrides(
    profile_path: str | os.PathLike | None,
    *,
    flavors: Iterable[object],
    arch_name: str | None,
    params: int | None = None,
    width: int | None = None,
    height: int | None = None,
    precision: str = "fp16",
    opt_level: int | None = None,
    app_root: str | os.PathLike | None = None,
    device_probe: object = None,
    versions: object = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-flavor median measurements for one exact configuration.

    Filters every field exactly: matching hardware fingerprint, model architecture,
    parameter count, engine shape, precision and optimization level. Flavor is part of
    the hardware key AND the mapping key. A missing profile, unmatched hardware or an
    unknown optimization level returns two empty mappings, so callers pass nothing to
    preflight and the historical decision is reproduced byte for byte.
    """
    try:
        if profile_path is None or not arch_name or opt_level is None:
            return {}, {}
        if isinstance(opt_level, bool):
            return {}, {}
        opt_int = _coerce_int(opt_level, -1)
        if opt_int < 0:
            return {}, {}
        store = load_profile_store(profile_path)
        if not store.records():
            return {}, {}
        probe = _read_device_probe(device_probe)
        if not _probe_fields(probe)[0]:
            return {}, {}
        params_query = _coerce_int(params, 0) if params is not None else 0
        width_query = _coerce_int(width, 0) if width is not None else 0
        height_query = _coerce_int(height, 0) if height is not None else 0
        measured_build_s: dict[str, float] = {}
        measured_ms_per_frame: dict[str, float] = {}
        seen: set[str] = set()
        for raw_flavor in flavors or ():
            flavor = str(raw_flavor or "").strip().lower()
            if flavor not in FLAVORS or flavor in seen:
                continue
            seen.add(flavor)
            hardware = build_hardware_fingerprint(
                flavor, app_root, device_probe=probe, versions=versions
            )
            if hardware is None:
                continue
            filters = dict(
                hardware=hardware,
                model_arch=arch_name,
                params=params_query,
                width=width_query,
                height=height_query,
                precision=precision,
                opt_level=opt_int,
            )
            build_s = store.median_build_s(**filters)
            if build_s is not None:
                measured_build_s[flavor] = float(build_s)
            ms_per_frame = store.median_ms_per_frame(**filters)
            if ms_per_frame is not None:
                measured_ms_per_frame[flavor] = float(ms_per_frame)
        return measured_build_s, measured_ms_per_frame
    except Exception:
        return {}, {}


def median_measured_build_s(
    profile_path: str | os.PathLike | None,
    *,
    flavor: object,
    model_arch: str | None,
    params: int | None = None,
    width: int | None = None,
    height: int | None = None,
    precision: str = "fp16",
    opt_level: int | None = None,
    app_root: str | os.PathLike | None = None,
    device_probe: object = None,
    versions: object = None,
) -> float | None:
    """Median measured build seconds for one exact configuration/flavor, else None."""
    try:
        if profile_path is None or not model_arch or opt_level is None:
            return None
        if isinstance(opt_level, bool):
            return None
        opt_int = _coerce_int(opt_level, -1)
        if opt_int < 0:
            return None
        flavor_name = str(flavor or "").strip().lower()
        if flavor_name not in FLAVORS:
            return None
        store = load_profile_store(profile_path)
        if not store.records():
            return None
        hardware = build_hardware_fingerprint(
            flavor_name, app_root, device_probe=device_probe, versions=versions
        )
        if hardware is None:
            return None
        value = store.median_build_s(
            hardware=hardware,
            model_arch=model_arch,
            params=_coerce_int(params, 0) if params is not None else 0,
            width=_coerce_int(width, 0) if width is not None else 0,
            height=_coerce_int(height, 0) if height is not None else 0,
            precision=precision,
            opt_level=opt_int,
        )
        return None if value is None else float(value)
    except Exception:
        return None


def ms_per_frame_from_phases(phases: Mapping | None) -> float | None:
    """Real per-frame model timing from the render report phases, or None.

    Prefers the ``model`` phase and falls back to ``up_wall``; non-positive, missing
    or non-finite values mean "not measured" rather than a placeholder.
    """
    if not isinstance(phases, Mapping):
        return None
    for key in ("model", "up_wall"):
        value = _positive_finite(phases.get(key))
        if value is not None:
            return value
    return None


def _profile_log(log_fn: object, message: str) -> None:
    if callable(log_fn):
        try:
            log_fn(message)
            return
        except Exception:
            pass
    try:
        logging.getLogger("RVE").warning(message)
    except Exception:
        pass


def record_render_measurements(
    profile_path: str | os.PathLike | None,
    components: Iterable[Mapping | None],
    *,
    app_root: str | os.PathLike | None = None,
    device_probe: object = None,
    versions: object = None,
    timestamp: float | None = None,
    store: GpuProfileStore | None = None,
    log_fn: object = None,
) -> list[MeasurementRecord]:
    """Merge real render measurements into the local profile store; never raises.

    Each component mapping carries ``flavor``, ``model_arch``, ``params``, ``width``,
    ``height``, ``precision``, ``opt_level``, ``build_s`` and ``ms_per_frame``.
    Only positive finite measured values are recorded: a None build (cache hit) or a
    None ms (no timing) is left null, and a component with neither measured component
    is skipped entirely. Existing records in the file are preserved (load -> record ->
    save); a missing/corrupt/read-only profile is a logged convenience failure that
    returns [] and never fails the render.
    """
    try:
        items = [item for item in (components or ()) if isinstance(item, Mapping)]
        if not items:
            return []
        if store is None:
            if profile_path is None:
                return []
            profile_store: GpuProfileStore = load_profile_store(profile_path)
        else:
            profile_store = store
        probe = _read_device_probe(device_probe)
        if not _probe_fields(probe)[0]:
            return []
        recorded: list[MeasurementRecord] = []
        for component in items:
            try:
                flavor = str(component.get("flavor") or "").strip().lower()
                if flavor not in FLAVORS:
                    continue
                model_arch = str(component.get("model_arch") or "").strip()
                if not model_arch:
                    continue
                build_s = _positive_finite(component.get("build_s"))
                ms_per_frame = _positive_finite(component.get("ms_per_frame"))
                if build_s is None and ms_per_frame is None:
                    continue
                hardware = build_hardware_fingerprint(
                    flavor, app_root, device_probe=probe, versions=versions
                )
                if hardware is None:
                    continue
                precision = component.get("precision")
                record = MeasurementRecord(
                    hardware=hardware,
                    model_arch=model_arch,
                    params=_coerce_int(component.get("params"), 0),
                    width=_coerce_int(component.get("width"), 0),
                    height=_coerce_int(component.get("height"), 0),
                    precision=precision if precision is not None else "fp16",
                    opt_level=_coerce_int(component.get("opt_level"), 3),
                    build_s=build_s,
                    ms_per_frame=ms_per_frame,
                    samples=1,
                    source="measured",
                    timestamp=time.time() if timestamp is None else timestamp,
                )
                profile_store.record(record)
                recorded.append(record)
            except Exception:
                continue
        if not recorded:
            return []
        try:
            saved = profile_store.save()
        except Exception as error:
            _profile_log(
                log_fn,
                f"gpu profile: could not save {profile_path} ({error}); render unaffected",
            )
            return []
        if saved is False:
            _profile_log(
                log_fn,
                f"gpu profile: could not write {profile_path}; render unaffected",
            )
            return []
        return recorded
    except Exception as error:
        _profile_log(
            log_fn,
            f"gpu profile: measurement capture skipped ({error}); render unaffected",
        )
        return []


def ensure_runtime_flavor(
    preflight: object = "auto",
    *,
    arch_name: str | None,
    params: int | None,
    width: int | None,
    height: int | None,
    frames: int | None,
    cache_dir: str | os.PathLike | None = None,
    identity_factory: IdentityForFlavor | None = None,
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
    profile_path: str | os.PathLike | None = None,
    device_probe: object = None,
    precision: str = "fp16",
    opt_level: int | None = None,
    generation: str | None = None,
    strict_fp32: bool | None = None,
) -> TrtFlavorDecision:
    """Ensure one vendor root is active before torch_tensorrt/tensorrt are imported.

    * an explicit ``RVE_TRT_FLAVOR`` pin, ``fast``/``best`` or an already-recorded
      decision returns that decision (bootstrapping the root if needed);
    * ``auto`` with one installed stack selects it immediately;
    * ``auto`` with both stacks installed computes compatible cached engine flavors
      from the vendor roots' dist-info metadata and the capability estimate, picks the
      flavor with :func:`resolve_preflight`, and activates it once.

    When ``profile_path`` is given and holds measurements for a matching hardware
    fingerprint and exact model configuration (arch, params, shape, precision,
    ``opt_level``), their per-flavor medians override the preflight estimate components;
    without a match nothing is passed and the decision/reason is unchanged. Cache hits
    and pins still win because :func:`resolve_preflight` prefers them before estimates.
    """
    environ = os.environ if env is None else env
    effective_root = _active_app_root(app_root)
    strict = requires_strict_fp32(arch_name) if strict_fp32 is None else bool(strict_fp32)
    pin = normalize_flavor(environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
    installed_now = available_flavors(effective_root)
    runtime_imported = any(
        name in sys.modules for name in ("torch_tensorrt", "tensorrt", "tensorrt_rtx")
    )

    def _raise_rtx_refusal() -> None:
        message = strict_fp32_rtx_refusal(
            arch_name, FLAVOR_RTX, environ, strict_fp32=strict,
        )
        raise StrictFp32RefusalError(message or (
            f"strict-fp32 model {arch_name or 'unknown'}: TensorRT-RTX requires "
            f"{NVIDIA_TF32_OVERRIDE_ENV}=0 at build and execution"
        ))

    def _note_strict_rtx(decision: TrtFlavorDecision) -> TrtFlavorDecision:
        note = (
            f"strict-fp32: TensorRT-RTX allowed with {NVIDIA_TF32_OVERRIDE_ENV}=0 "
            f"at build and execution"
        )
        if note in str(decision.reason):
            return decision
        reason = f"{decision.reason}; {note}" if decision.reason else note
        updated = TrtFlavorDecision(
            requested=decision.requested,
            resolved=decision.resolved,
            runtime_package=decision.runtime_package,
            fallback=decision.fallback,
            reason=reason,
        )
        set_active_decision(updated)
        return updated

    def _strict_standard_decision(previous: TrtFlavorDecision) -> TrtFlavorDecision:
        """Replace an early RTX decision with standard TensorRT before runtime import."""
        bootstrap_vendor_root(FLAVOR_STANDARD, effective_root)
        requested = previous.requested if previous.requested in FLAVORS else FLAVOR_STANDARD
        routed = TrtFlavorDecision(
            requested=requested,
            resolved=FLAVOR_STANDARD,
            runtime_package=runtime_package_for(FLAVOR_STANDARD),
            fallback=requested != FLAVOR_STANDARD,
            reason=(
                f"strict-fp32 model {arch_name or 'unknown'}: standard TensorRT with TF32 "
                f"disabled replaces TensorRT {previous.resolved} ({previous.reason})"
            ),
        )
        set_active_decision(routed)
        return routed

    active = active_decision()
    if active is not None:
        if strict and active.resolved == FLAVOR_RTX:
            if pin == FLAVOR_RTX:
                if not rtx_tf32_override_satisfied(environ):
                    _raise_rtx_refusal()
                active = _note_strict_rtx(active)
            elif FLAVOR_STANDARD in installed_now and not runtime_imported:
                return _strict_standard_decision(active)
            elif not rtx_tf32_override_satisfied(environ):
                if FLAVOR_STANDARD not in installed_now:
                    raise StrictFp32RefusalError(
                        f"strict-fp32 model {arch_name or 'unknown'}: standard TensorRT is "
                        f"not available and TensorRT-RTX without {NVIDIA_TF32_OVERRIDE_ENV}=0 "
                        f"is TF32-divergent (measured 2026-12-21); set "
                        f"{NVIDIA_TF32_OVERRIDE_ENV}=0 at build and execution or render "
                        f"{arch_name or 'this model'} with the PyTorch backend."
                    )
                _raise_rtx_refusal()
            else:
                active = _note_strict_rtx(active)
        # A legacy site-packages decision has no vendor root to put on sys.path;
        # only bootstrap when that root actually exists.  With an activated
        # channel root this keeps the channel root at sys.path[0] and places the
        # chosen stack overlay right after it.
        if os.path.isdir(vendor_root(active.resolved, effective_root)):
            bootstrap_vendor_root(active.resolved, effective_root)
        return active

    if not flavor_deferred(preflight, app_root=effective_root, env=env):
        if strict and pin == FLAVOR_RTX and not rtx_tf32_override_satisfied(environ):
            _raise_rtx_refusal()
        if (
            strict
            and pin != FLAVOR_STANDARD
            and FLAVOR_STANDARD not in installed_now
            and FLAVOR_RTX in installed_now
            and not rtx_tf32_override_satisfied(environ)
        ):
            raise StrictFp32RefusalError(
                f"strict-fp32 model {arch_name or 'unknown'}: standard TensorRT is not "
                f"available and TensorRT-RTX without {NVIDIA_TF32_OVERRIDE_ENV}=0 is "
                f"TF32-divergent (measured 2026-12-21); set {NVIDIA_TF32_OVERRIDE_ENV}=0 "
                f"at build and execution or render {arch_name or 'this model'} with the "
                f"PyTorch backend."
            )
        try:
            decision = bootstrap_flavor(preflight=preflight, app_root=effective_root, env=env)
        except FlavorUnavailableError:
            legacy = legacy_runtime_decision(app_root=effective_root, env=env)
            if legacy is None:
                raise
            decision = legacy
            set_active_decision(decision)
        if strict and decision.resolved == FLAVOR_RTX:
            if pin == FLAVOR_RTX:
                if not rtx_tf32_override_satisfied(environ):
                    _raise_rtx_refusal()
                decision = _note_strict_rtx(decision)
            elif FLAVOR_STANDARD in installed_now and not runtime_imported:
                return _strict_standard_decision(decision)
            elif not rtx_tf32_override_satisfied(environ):
                _raise_rtx_refusal()
            else:
                decision = _note_strict_rtx(decision)
        return decision

    installed = available_flavors(effective_root)
    selectable = candidate_flavors(installed_flavors=installed, pinned_flavor=None)
    cached_flavors: tuple[str, ...] = ()
    if cache_dir is not None and identity_factory is not None:
        cached_identities: dict[str, EngineIdentity | tuple[EngineIdentity, ...]] = {}
        for flavor in selectable:
            tensorrt_version, torch_tensorrt_version = stack_versions(flavor, effective_root)
            if not tensorrt_version or not torch_tensorrt_version:
                continue
            identities = identity_factory(flavor, tensorrt_version, torch_tensorrt_version)
            if identities is not None:
                cached_identities[flavor] = identities
        cached_flavors = cached_engine_flavors(cache_dir, cached_identities)

    measured_build_s = None
    measured_ms_per_frame = None
    if profile_path is not None:
        measured_build_s, measured_ms_per_frame = profile_measured_overrides(
            profile_path,
            flavors=selectable,
            arch_name=arch_name,
            params=params,
            width=width,
            height=height,
            precision=precision,
            opt_level=opt_level,
            app_root=effective_root,
            device_probe=device_probe,
        )

    if generation is None:
        probe = _read_device_probe(device_probe)
        generation = generation_for_capability(_probe_fields(probe)[1])
    else:
        generation = normalize_generation(generation)
    decision = resolve_preflight(
        preflight,
        arch_name=arch_name,
        params=params,
        width=width,
        height=height,
        frames=frames,
        available_flavors=selectable,
        cached_flavors=cached_flavors,
        pinned_flavor=None,
        measured_build_s=measured_build_s or None,
        measured_ms_per_frame=measured_ms_per_frame or None,
        generation=generation,
        strict_fp32=strict,
        env=environ,
    )
    chosen = decision.flavor or selectable[0]
    if strict and chosen == FLAVOR_RTX:
        if pin == FLAVOR_RTX:
            if not rtx_tf32_override_satisfied(environ):
                _raise_rtx_refusal()
        elif not rtx_tf32_override_satisfied(environ):
            _raise_rtx_refusal()
    # Defensive: a pinned value is handled by the non-deferred branch above.
    requested = pin if pin in FLAVORS else chosen
    return activate_flavor(
        chosen,
        requested=requested,
        reason=decision.reason,
        app_root=effective_root,
    )


__all__ = [
    "DEFAULT_FILENAME",
    "IdentityForFlavor",
    "build_hardware_fingerprint",
    "current_selection_flavor",
    "ensure_runtime_flavor",
    "load_profile_store",
    "median_measured_build_s",
    "ms_per_frame_from_phases",
    "profile_measured_overrides",
    "record_render_measurements",
]
