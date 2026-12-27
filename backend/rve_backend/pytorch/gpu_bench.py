"""Bounded first-run GPU calibration probe (pure stdlib; no torch/Qt at import time).

Measures a small representative fp16 conv/upsample/memory workload plus a tiny
TensorRT build-cost probe on a *new* hardware + runtime fingerprint, then caches
the result in the local ``gpu-profile.json`` via :class:`gpu_profile.GpuProfileStore`.
No full model is built and no network is touched.  Every failure (no CUDA, busy
GPU, timeout, exception, bad values) degrades to a clean skip or partial-safe
result and never raises into the render path.

The whole orchestration is injectable: ``runner`` runs the microbench stages,
``timer`` yields elapsed seconds, ``torch_module`` supplies torch for the default
lazy-import real path, ``profile_store`` (or ``profile_path``) supplies the cache,
and ``device_probe``/``versions`` supply the fingerprint.  Unit tests never need a
GPU or torch.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

try:
    from . import gpu_profile
    from .gpu_profile import (
        DEFAULT_FILENAME,
        GpuProfileStore,
        HardwareFingerprint,
        MeasurementRecord,
    )
except ImportError:  # pragma: no cover - standalone plain-loader test execution
    import gpu_profile  # type: ignore[no-redef]
    from gpu_profile import (  # type: ignore[no-redef]
        DEFAULT_FILENAME,
        GpuProfileStore,
        HardwareFingerprint,
        MeasurementRecord,
    )

# Reserved synthetic configuration names inside the existing profile schema.  Using
# GpuProfileStore keeps one file, one schema version and bounded history without
# changing gpu_profile.py.
BENCH_MODEL_ARCH = "__gpu_microbench__"
BENCH_SOURCE = "gpu-bench"
STAGE_CONV = "fp16_conv"
STAGE_UPSAMPLE = "fp16_upsample"
STAGE_MEMORY = "fp16_memory"
STAGE_BUILD_COST = "trt_build_cost"
STAGE_NAMES = (STAGE_CONV, STAGE_UPSAMPLE, STAGE_MEMORY, STAGE_BUILD_COST)
DEFAULT_TIMEOUT_S = 12.0
MAX_TIMEOUT_S = 120.0
DEFAULT_VERSION = "1"

# Cache entries are keyed by hardware.key() + runtime fingerprint; these fields
# are part of the runtime identity recorded alongside the hardware fingerprint.
_RUNTIME_FIELDS = ("torch_version", "cuda_runtime_version", "benchmark_version")


@dataclass(frozen=True)
class RuntimeFingerprint:
    """Software/runtime identity that affects microbench and build timings."""

    torch_version: str = ""
    cuda_runtime_version: str = ""
    benchmark_version: str = DEFAULT_VERSION

    def __post_init__(self) -> None:
        for name in _RUNTIME_FIELDS:
            value = gpu_profile._norm_text(getattr(self, name))
            object.__setattr__(self, name, value or (DEFAULT_VERSION if name == "benchmark_version" else ""))

    def key(self) -> str:
        import json

        payload = {name: getattr(self, name).lower() for name in _RUNTIME_FIELDS}
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in _RUNTIME_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping | None) -> "RuntimeFingerprint":
        if not isinstance(data, Mapping):
            return cls()
        return cls(**{name: data.get(name, "") for name in _RUNTIME_FIELDS})


@dataclass
class GpuBenchResult:
    """Outcome of one bounded calibration attempt (always safe to inspect)."""

    status: str = "skipped"  # "cached" | "measured" | "partial" | "skipped" | "timeout" | "error"
    reason: str = ""
    hardware: HardwareFingerprint | None = None
    runtime: RuntimeFingerprint | None = None
    cache_key: str = ""
    timings_s: dict[str, float] = field(default_factory=dict)
    total_s: float | None = None
    elapsed_s: float = 0.0
    records: list[MeasurementRecord] = field(default_factory=list)
    saved: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("cached", "measured", "partial")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "hardware": self.hardware.to_dict() if self.hardware is not None else None,
            "runtime": self.runtime.to_dict() if self.runtime is not None else None,
            "cache_key": self.cache_key,
            "timings_s": dict(self.timings_s),
            "total_s": self.total_s,
            "elapsed_s": self.elapsed_s,
            "saved": bool(self.saved),
        }


class BenchTimeout(Exception):
    """Internal bounded-time signal; never escapes the public API."""


def _positive_finite(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def bounded_timeout(timeout_s: object = DEFAULT_TIMEOUT_S) -> float:
    """A usable hard timeout in seconds, clamped to ``(0, MAX_TIMEOUT_S]``."""
    value = _positive_finite(timeout_s)
    if value is None:
        return DEFAULT_TIMEOUT_S
    return min(value, MAX_TIMEOUT_S)


def _norm_flavor(flavor: object) -> str:
    try:
        from .trt_flavor import FLAVORS, FLAVOR_STANDARD
    except ImportError:  # pragma: no cover - standalone loader
        try:
            from trt_flavor import FLAVORS, FLAVOR_STANDARD  # type: ignore[no-redef]
        except ImportError:
            return "standard" if str(flavor or "").strip().lower() == "standard" else ""
    name = str(flavor or "").strip().lower()
    return name if name in FLAVORS else FLAVOR_STANDARD


def _read_device_probe(device_probe: object) -> Mapping:
    if device_probe is None:
        try:
            from ..utils import Provenance

            device_probe = Provenance.device
        except Exception:
            return {}
    try:
        result = device_probe() if callable(device_probe) else device_probe
    except Exception:
        return {}
    return result if isinstance(result, Mapping) else {}


def _gpu_available(torch_module: Any) -> tuple[bool, str]:
    """Check CUDA availability without launching long work; returns (ok, reason)."""
    try:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is None or not callable(getattr(cuda, "is_available", None)):
            return False, "no-cuda-module"
        if not cuda.is_available():
            return False, "no-cuda"
        count = getattr(cuda, "device_count", None)
        if callable(count) and int(count()) <= 0:
            return False, "no-cuda-device"
        return True, ""
    except Exception as error:
        return False, f"cuda-probe-error: {type(error).__name__}"


def _check_gpu_busy(torch_module: Any, device_probe: object) -> str:
    """Best-effort GPU-busy check; an unavailable probe means 'not busy'."""
    try:
        cuda = getattr(torch_module, "cuda", None)
        mem_get = getattr(cuda, "mem_get_info", None) if cuda is not None else None
        if callable(mem_get):
            free, total = mem_get()
            if total and free is not None and float(free) / float(total) < 0.05:
                return "gpu-busy-memory"
    except Exception:
        pass
    try:
        probe = _read_device_probe(device_probe)
        utilization = probe.get("gpu_utilization") or probe.get("utilization")
        if utilization is not None and float(utilization) >= 90.0:
            return "gpu-busy-utilization"
    except (TypeError, ValueError, KeyError, AttributeError):
        pass
    return ""


def _default_runtime_fingerprint(torch_module: Any) -> RuntimeFingerprint:
    version = str(getattr(torch_module, "__version__", "") or "")
    cuda_version = ""
    try:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None:
            fn = getattr(cuda, "version", None)
            if callable(fn):
                cuda_version = str(fn() or "")
    except Exception:
        cuda_version = ""
    return RuntimeFingerprint(torch_version=version, cuda_runtime_version=cuda_version)


def _import_torch() -> Any:
    """Lazy torch import; raises ImportError when torch is absent (clean skip)."""
    import torch  # noqa: PLC0415 - deliberately deferred

    return torch


def default_runner(torch_module: Any, device: Any = None) -> dict[str, float]:
    """Run the representative tiny fp16 conv/upsample/memory and build-cost probes.

    Never loads a model or touches the network: all tensors are small synthetic
    ones, and the build-cost probe is a tiny conv/upsample compile through torch's
    own CUDA kernels (no TensorRT engine build).  Returns a mapping of stage name
    to elapsed seconds for the stages that succeeded.
    """
    torch = torch_module if torch_module is not None else _import_torch()

    nn = torch.nn
    functional = nn.functional
    target = device if device is not None else torch.device("cuda", 0)
    dtype = torch.float16
    timings: dict[str, float] = {}

    def _timed(stage: str, iterations: int, operation: Callable[[], Any]) -> None:
        for _ in range(2):  # warmup, bounded and tiny
            operation()
        if hasattr(torch.cuda, "synchronize"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            operation()
        if hasattr(torch.cuda, "synchronize"):
            torch.cuda.synchronize()
        timings[stage] = float(time.perf_counter() - start) / iterations

    conv = nn.Conv2d(8, 16, 3, padding=1).to(device=target, dtype=dtype)
    upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    source = torch.randn(1, 8, 64, 64, device=target, dtype=dtype)
    weights = torch.randn(16, 8, 3, 3, device=target, dtype=dtype)
    refine_weights = torch.randn(16, 16, 3, 3, device=target, dtype=dtype)
    buffer = torch.randn(8, 64, 64, device=target, dtype=dtype)

    def _build_cost_graph() -> Any:
        # Tiny residual conv -> upsample -> conv + skip graph.  Both addends are
        # (1, 16, 128, 128) fp16; no full model or TensorRT engine is built.
        skip = upsample(functional.conv2d(source, weights, None, padding=1))
        refined = functional.conv2d(skip, refine_weights, None, padding=1)
        return skip + refined

    _timed(STAGE_CONV, 3, lambda: functional.conv2d(source, conv.weight, conv.bias, padding=1))
    _timed(STAGE_UPSAMPLE, 3, lambda: upsample(conv(source)))
    _timed(STAGE_MEMORY, 3, lambda: (buffer * 1.001 + 0.001).sum())
    _timed(STAGE_BUILD_COST, 1, _build_cost_graph)
    return timings


def _deadline_delegate(
    runner: Callable[..., Mapping],
    deadline: float,
    monotonic: Callable[[], float],
    timeout_s: float,
    *args: Any,
    **kwargs: Any,
) -> Mapping:
    """Guard a runner with a watchdog thread so a blocking CUDA call cannot hang forever.

    The worker thread is a daemon: if the deadline passes we return without waiting
    on it, leaving the partial result intact rather than crashing the caller.
    """
    box: dict[str, Any] = {"value": {}, "error": None}

    def _work():
        try:
            box["value"] = runner(*args, **kwargs)
        except BaseException as error:  # noqa: BLE001 - captured for the caller
            box["error"] = error

    thread = threading.Thread(target=_work, daemon=True)
    thread.start()
    remaining = max(0.0, deadline - monotonic())
    thread.join(timeout=remaining)
    if thread.is_alive():
        raise BenchTimeout(f"microbench exceeded {timeout_s:g}s")
    if box["error"] is not None:
        raise box["error"]
    value = box["value"]
    if not isinstance(value, Mapping):
        raise TypeError("runner must return a mapping")
    return value


def _cache_key(hardware: HardwareFingerprint, runtime: RuntimeFingerprint) -> str:
    import json

    return json.dumps(
        {"hardware": hardware.key(), "runtime": runtime.key()},
        sort_keys=True,
        separators=(",", ":"),
    )


def _find_cached(
    store: GpuProfileStore,
    hardware: HardwareFingerprint,
    runtime: RuntimeFingerprint,
) -> list[MeasurementRecord]:
    """Return cached microbench records for exactly this hardware + runtime."""
    key = _cache_key(hardware, runtime)
    matches = []
    for record in store.records(source=BENCH_SOURCE, model_arch=BENCH_MODEL_ARCH):
        if record.hardware.key() != hardware.key():
            continue
        meta = record.to_dict().get("precision") or ""
        # precision is the only free-form field in MeasurementRecord; encode the
        # runtime key there so existing schema/columns stay untouched.
        if meta != key:
            continue
        matches.append(record)
    return matches


def _records_from_timings(
    hardware: HardwareFingerprint,
    runtime: RuntimeFingerprint,
    timings: Mapping[str, float],
    timestamp: float,
) -> list[MeasurementRecord]:
    key = _cache_key(hardware, runtime)
    records: list[MeasurementRecord] = []
    for index, stage in enumerate(STAGE_NAMES):
        value = _positive_finite(timings.get(stage))
        if value is None:
            continue
        build_s = value if stage == STAGE_BUILD_COST else None
        ms_per_frame = value * 1000.0 if stage != STAGE_BUILD_COST else None
        records.append(
            MeasurementRecord(
                hardware=hardware,
                model_arch=BENCH_MODEL_ARCH,
                params=index,  # ordinal of STAGE_NAMES, so cached stages round-trip
                width=0,
                height=0,
                precision=key,  # stores the full hardware+runtime cache key
                opt_level=3,
                build_s=build_s,
                ms_per_frame=ms_per_frame,
                samples=1,
                source=BENCH_SOURCE,
                timestamp=timestamp,
            )
        )
    return records


def _build_fingerprint(
    flavor: str,
    app_root: str | os.PathLike | None,
    device_probe: object,
    versions: object,
) -> HardwareFingerprint | None:
    try:
        from .trt_runtime_select import build_hardware_fingerprint
    except ImportError:  # pragma: no cover - standalone loader
        try:
            from trt_runtime_select import build_hardware_fingerprint  # type: ignore[no-redef]
        except ImportError:
            return None
    return build_hardware_fingerprint(
        flavor, app_root, device_probe=device_probe, versions=versions
    )


def needs_gpu_microbench(
    profile_path: str | os.PathLike | None = None,
    *,
    flavor: object = "standard",
    app_root: str | os.PathLike | None = None,
    device_probe: object = None,
    versions: object = None,
    runtime: RuntimeFingerprint | None = None,
    torch_module: object = None,
    profile_store: GpuProfileStore | None = None,
) -> bool:
    """True when no valid calibration is cached for the current hardware + runtime."""
    cached = cached_gpu_microbench(
        profile_path,
        flavor=flavor,
        app_root=app_root,
        device_probe=device_probe,
        versions=versions,
        runtime=runtime,
        torch_module=torch_module,
        profile_store=profile_store,
    )
    return not cached.ok


def cached_gpu_microbench(
    profile_path: str | os.PathLike | None = None,
    *,
    flavor: object = "standard",
    app_root: str | os.PathLike | None = None,
    device_probe: object = None,
    versions: object = None,
    runtime: RuntimeFingerprint | None = None,
    torch_module: object = None,
    profile_store: GpuProfileStore | None = None,
) -> GpuBenchResult:
    """Read a cached calibration for this hardware + runtime without running anything."""
    hardware = _build_fingerprint(_norm_flavor(flavor), app_root, device_probe, versions)
    if hardware is None or not hardware.gpu_name:
        return GpuBenchResult(status="skipped", reason="no-hardware-fingerprint")
    torch_mod = torch_module
    if torch_mod is None:
        try:
            torch_mod = _import_torch()
        except Exception:
            torch_mod = None
    effective_runtime = runtime if isinstance(runtime, RuntimeFingerprint) else (
        _default_runtime_fingerprint(torch_mod) if torch_mod is not None else RuntimeFingerprint()
    )
    store = profile_store
    if store is None:
        if profile_path is None:
            return GpuBenchResult(status="skipped", reason="no-profile-path", hardware=hardware,
                                  runtime=effective_runtime)
        try:
            store = GpuProfileStore.load(profile_path)
        except Exception:
            store = GpuProfileStore(profile_path)
    matches = _find_cached(store, hardware, effective_runtime)
    if not matches:
        return GpuBenchResult(status="skipped", reason="cache-miss", hardware=hardware,
                              runtime=effective_runtime, cache_key=_cache_key(hardware, effective_runtime))
    timings = _timings_from_records(matches)
    total = sum(timings.values())
    return GpuBenchResult(
        status="cached",
        reason="cache-hit",
        hardware=hardware,
        runtime=effective_runtime,
        cache_key=_cache_key(hardware, effective_runtime),
        timings_s=timings,
        total_s=total,
        records=matches,
    )


def _timings_from_records(records: list[MeasurementRecord]) -> dict[str, float]:
    timings: dict[str, float] = {}
    for record in records:
        index = record.params
        if not isinstance(index, int) or not 0 <= index < len(STAGE_NAMES):
            continue
        stage = STAGE_NAMES[index]
        if stage == STAGE_BUILD_COST:
            value = record.build_s
        else:
            ms = record.ms_per_frame
            value = float(ms) / 1000.0 if ms is not None else None
        number = _positive_finite(value)
        if number is not None:
            timings[stage] = number
    return timings


def run_gpu_microbench(
    profile_path: str | os.PathLike | None = None,
    *,
    flavor: object = "standard",
    app_root: str | os.PathLike | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    device_probe: object = None,
    versions: object = None,
    runtime: RuntimeFingerprint | None = None,
    torch_module: object = None,
    runner: Callable[..., Mapping] | None = None,
    timer: Callable[[], float] | None = None,
    monotonic: Callable[[], float] | None = None,
    clock: Callable[[], float] | None = None,
    profile_store: GpuProfileStore | None = None,
    log_fn: Callable[[str], None] | None = None,
    force: bool = False,
    allow_busy: bool = False,
) -> GpuBenchResult:
    """Run one bounded first-run GPU calibration and cache it, or cleanly skip.

    Returns a :class:`GpuBenchResult` in every case; never raises.  When a valid
    cached entry exists and ``force`` is False, the cached timings are returned
    without touching CUDA.  A timeout or exception yields ``"timeout"`` /
    ``"error"`` with any stages already measured kept as a partial-safe result;
    no crash and no corrupt profile write.
    """
    # ``monotonic`` is the deadline clock; ``timer`` is the elapsed-time source used
    # when no explicit monotonic clock is injected, so either seam can drive tests.
    # An injected ``clock`` may be an object exposing monotonic()/timer()/clock()
    # or a plain callable; ``monotonic`` and ``timer`` are aliases for the same
    # elapsed/deadline clock so one deterministic fake can drive tests.
    clock_obj = clock if (clock is not None and hasattr(clock, "monotonic")) else None
    clock_fn = (
        clock_obj.clock if clock_obj is not None
        else (clock if callable(clock) else time.time)
    )
    elapsed_fn = (
        monotonic if callable(monotonic)
        else (timer if callable(timer)
              else (clock_obj.monotonic if clock_obj is not None
                    else (clock if callable(clock) else time.monotonic)))
    )
    timeout = bounded_timeout(timeout_s)
    start = elapsed_fn()
    hardware = None
    effective_runtime = runtime if isinstance(runtime, RuntimeFingerprint) else None

    def _finish(status: str, reason: str, timings: dict[str, float] | None = None,
                records: list[MeasurementRecord] | None = None, saved: bool = False,
                total: float | None = None) -> GpuBenchResult:
        clean = {k: float(v) for k, v in (timings or {}).items()
                 if _positive_finite(v) is not None}
        return GpuBenchResult(
            status=status,
            reason=reason,
            hardware=hardware,
            runtime=effective_runtime,
            cache_key=_cache_key(hardware, effective_runtime) if hardware and effective_runtime else "",
            timings_s=clean,
            total_s=total if _positive_finite(total) is not None else (sum(clean.values()) if clean else None),
            elapsed_s=max(0.0, float(elapsed_fn() - start)),
            records=records or [],
            saved=saved,
        )

    try:
        if not force:
            cached = cached_gpu_microbench(
                profile_path,
                flavor=flavor,
                app_root=app_root,
                device_probe=device_probe,
                versions=versions,
                runtime=effective_runtime,
                torch_module=torch_module,
                profile_store=profile_store,
            )
            if cached.ok:
                return _finish("cached", cached.reason, cached.timings_s, cached.records)

        hardware = _build_fingerprint(_norm_flavor(flavor), app_root, device_probe, versions)
        if hardware is None or not hardware.gpu_name:
            return _finish("skipped", "no-hardware-fingerprint")

        torch_mod = torch_module
        if torch_mod is None:
            try:
                torch_mod = _import_torch()
            except Exception:
                return _finish("skipped", "torch-unavailable")
        if effective_runtime is None:
            effective_runtime = _default_runtime_fingerprint(torch_mod)

        # Cache check with the resolved runtime fingerprint (first call may not have had one).
        if not force:
            store_for_cache = profile_store
            if store_for_cache is None and profile_path is not None:
                try:
                    store_for_cache = GpuProfileStore.load(profile_path)
                except Exception:
                    store_for_cache = GpuProfileStore(profile_path)
            if store_for_cache is not None:
                cached_records = _find_cached(store_for_cache, hardware, effective_runtime)
                if cached_records:
                    return _finish("cached", "cache-hit", _timings_from_records(cached_records), cached_records)

        cuda_ok, reason = _gpu_available(torch_mod)
        if not cuda_ok:
            return _finish("skipped", reason)
        if not allow_busy:
            busy = _check_gpu_busy(torch_mod, device_probe)
            if busy:
                return _finish("skipped", busy)

        deadline = start + timeout
        actual_runner = runner
        if actual_runner is None:
            if torch_module is not None:
                return _finish("skipped", "no-runner-for-injected-torch")
            actual_runner = default_runner

        timings: dict[str, float] = {}
        timed_out = False
        error_reason = ""
        try:
            # Both injected and default runners run under the same watchdog so a
            # blocking CUDA call cannot exceed the hard timeout.
            if elapsed_fn() >= deadline:
                raise BenchTimeout("deadline expired before benchmark")
            produced = _deadline_delegate(
                actual_runner, deadline, elapsed_fn, timeout, torch_mod
            )
            if not isinstance(produced, Mapping):
                raise TypeError("runner must return a mapping")
            for stage, value in produced.items():
                if elapsed_fn() > deadline:
                    timed_out = True
                    break
                number = _positive_finite(value)
                if str(stage) in STAGE_NAMES and number is not None:
                    timings[str(stage)] = number
        except BenchTimeout:
            timed_out = True
        except Exception as error:
            error_reason = f"runner-error: {type(error).__name__}"

        total = sum(timings.values()) if timings else None
        records: list[MeasurementRecord] = []
        saved = False
        # Only clean measurements are cached: a timeout or error result stays
        # partial/safe in the return value without poisoning future cache lookups.
        if timings and not timed_out and not error_reason:
            ts = float(clock_fn())
            records = _records_from_timings(hardware, effective_runtime, timings, ts)
            store = profile_store
            if store is None:
                if profile_path is not None:
                    try:
                        store = GpuProfileStore.load(profile_path)
                    except Exception:
                        store = GpuProfileStore(profile_path)
                else:
                    store = GpuProfileStore(DEFAULT_FILENAME)
            try:
                for record in records:
                    store.record(record)
                saved = bool(store.save())
                if not saved:
                    error_reason = "profile-save-error: save-returned-false"
            except Exception as error:
                error_reason = f"profile-save-error: {type(error).__name__}"
                saved = False

        if timed_out:
            return _finish("timeout", "bounded-timeout", timings, [], False, total)
        if error_reason:
            return _finish("error", error_reason, timings, [], False, total)
        if not timings:
            return _finish("skipped", "no-measured-stages")
        status = "partial" if len(timings) < len(STAGE_NAMES) else "measured"
        return _finish(status, "measured", timings, records, saved, total)
    except BenchTimeout:
        return _finish("timeout", "bounded-timeout")
    except Exception as error:
        try:
            if callable(log_fn):
                log_fn(f"gpu microbench skipped ({error}); render unaffected")
            else:
                logging.getLogger("RVE").warning("gpu microbench skipped (%s); render unaffected", error)
        except Exception:
            pass
        return _finish("error", f"unexpected-error: {type(error).__name__}")


__all__ = [
    "BENCH_MODEL_ARCH",
    "BENCH_SOURCE",
    "DEFAULT_TIMEOUT_S",
    "MAX_TIMEOUT_S",
    "STAGE_NAMES",
    "GpuBenchResult",
    "RuntimeFingerprint",
    "bounded_timeout",
    "cached_gpu_microbench",
    "default_runner",
    "needs_gpu_microbench",
    "run_gpu_microbench",
]
