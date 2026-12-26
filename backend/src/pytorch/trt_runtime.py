"""Minimal TensorRT runtime bootstrap for cached engines.

Cached TorchScript engines carry ``torch.classes.tensorrt.Engine`` custom ops. Those ops
are registered by the Torch-TensorRT shared library, not by the Python frontend package;
importing the full ``torch_tensorrt`` package just to load an existing engine pulls in
dynamo/export/compile machinery that a cache hit never uses.

This module owns the cached-load runtime path:

* flavor/vendor-root activation via :mod:`trt_flavor` (one stack per process);
* preloading the torch and vendor TensorRT shared libraries with ``RTLD_GLOBAL``;
* registering the full Torch-TensorRT shared library through ``torch.ops.load_library``
  so a later build-path ``import torch_tensorrt`` sees the same library already loaded
  instead of registering the runtime custom classes a second time (the runtime-only
  shared library is used when the full library is not present in the vendor root);
* exposing the minimal TensorRT bindings under ``tensorrt`` (standard) and
  ``tensorrt_rtx`` (RTX, with a ``tensorrt`` proxy so ``import tensorrt as trt`` sees
  the RTX stack);
* a ``torch_tensorrt`` compatibility view carrying the attributes cached-load callers
  and startup probes read (``__version__`` and ``_TensorRTProxyModule.package_name``).

When direct loading is not supported (platform, version, missing library, binding import
failure) a single logged reason triggers the full ``import torch_tensorrt`` / ``import
tensorrt`` fallback. The resolved stack is cached per process and re-entrant. The
compile/export frontend Python package is never imported here: build paths call
:func:`require_compile_frontend` explicitly.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import types
from dataclasses import dataclass

from .trt_flavor import (
    FLAVOR_AUTO,
    FLAVOR_RTX,
    FLAVOR_STANDARD,
    FLAVORS,
    FlavorUnavailableError,
    TrtFlavorDecision,
    active_decision,
    bootstrap_flavor,
    normalize_flavor,
    stack_versions,
    vendor_root,
)

def _full_lib_name() -> str:
    return "torchtrt.dll" if os.name == "nt" else "libtorchtrt.so"


def _runtime_lib_name() -> str:
    return (
        "torchtrt_runtime.dll" if os.name == "nt" else "libtorchtrt_runtime.so"
    )


_FULL_LIB_NAME = _full_lib_name()
_RUNTIME_LIB_NAME = _runtime_lib_name()

_TORCH_LIBS = (
    "libc10.so",
    "libc10_cuda.so",
    "libtorch_cpu.so",
    "libtorch_cuda.so",
    "libtorch.so",
    "libtorch_global_deps.so",
    "libtorch_cuda_linalg.so",
)

_VENDOR_LIBS = {
    FLAVOR_RTX: (
        ("tensorrt_rtx_libs", ("libtensorrt_rtx.so.1",)),
    ),
    FLAVOR_STANDARD: (
        ("tensorrt_libs", (
            "libnvinfer.so.11",
            "libnvinfer_plugin.so.11",
            "libnvonnxparser.so.11",
        )),
    ),
}

_BINDING_PACKAGE = {
    FLAVOR_RTX: "tensorrt_rtx",
    FLAVOR_STANDARD: "tensorrt",
}

_WINDOWS_LIB_SUFFIXES = (".dll",)


@dataclass(frozen=True)
class RuntimeState:
    """Resolved TensorRT runtime for this process."""

    flavor: str
    decision: TrtFlavorDecision | None
    tensorrt: object
    torch_tensorrt: object
    direct: bool
    reason: str
    tensorrt_version: str | None
    torch_tensorrt_version: str | None
    ops_library: str | None = None


_LOCK = threading.RLock()
_STATE: RuntimeState | None = None


def _log(message: str) -> None:
    logging.getLogger("RVE").warning(message)


def _library_name(name: str) -> str:
    if os.name == "nt" and name.endswith(".so"):
        return name[:-3] + ".dll"
    return name


def _candidate_library_paths(directory: str, name: str) -> list[str]:
    candidates = [os.path.join(directory, name)]
    if os.name == "nt":
        base = os.path.splitext(name)[0]
        candidates.extend(os.path.join(directory, base + suffix) for suffix in _WINDOWS_LIB_SUFFIXES)
    return candidates


def _preload_shared_libraries(torch_module, root: str, flavor: str) -> list[str]:
    """Load torch and vendor TensorRT shared libraries globally before the ops library."""
    loaded: list[str] = []
    torch_file = getattr(torch_module, "__file__", None) or ""
    if not torch_file:
        raise FileNotFoundError("torch package has no __file__; cannot locate torch/lib")
    torch_lib_dir = os.path.join(os.path.dirname(torch_file), "lib")

    groups: list[tuple[str, tuple[str, ...]]] = [(torch_lib_dir, _TORCH_LIBS)]
    groups.extend((os.path.join(root, subdir), names) for subdir, names in _VENDOR_LIBS[flavor])

    for directory, names in groups:
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"shared library directory missing: {directory}")
        for name in names:
            candidates = _candidate_library_paths(directory, _library_name(name))
            path = next((p for p in candidates if os.path.isfile(p)), None)
            if path is None:
                raise FileNotFoundError(f"shared library {name!r} not found under {directory}")
            # OSError (missing dependency, wrong architecture) is the expected failure mode
            # on an unsupported platform; let it propagate to the guarded fallback.
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            loaded.append(path)
    return loaded


def _load_ops_library(torch_module, root: str) -> str:
    """Load the full Torch-TensorRT library once, falling back to the runtime-only lib.

    ``libtorchtrt.so`` (``torchtrt.dll`` on Windows) registers the same custom classes
    that ``import torch_tensorrt`` registers, so loading it here makes the later build-path
    import a no-op for registration. Layouts without the full library fall back to the
    runtime-only library, which still satisfies cached engine loads.
    """
    lib_dir = os.path.join(root, "torch_tensorrt", "lib")
    full_name, runtime_name = _full_lib_name(), _runtime_lib_name()
    path = os.path.join(lib_dir, full_name)
    if not os.path.isfile(path):
        path = os.path.join(lib_dir, runtime_name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Torch-TensorRT shared library not found in {lib_dir}: "
            f"{full_name} or {runtime_name}"
        )
    ops = getattr(torch_module, "ops", None)
    load_library = getattr(ops, "load_library", None) if ops is not None else None
    if load_library is None:
        raise RuntimeError("torch.ops.load_library is unavailable")
    load_library(path)
    return path


def _make_compat_views(tensorrt_module, flavor: str,
                       trt_version: str | None, tt_version: str | None,
                       torch_module):
    """Build the lightweight ``torch_tensorrt`` view and ``tensorrt`` alias/proxy.

    The view deliberately has no ``dynamo`` attribute: build paths must call
    :func:`require_compile_frontend` to import the real package, so a cache hit never
    pulls in the compile/export frontend.
    """
    package_name = _BINDING_PACKAGE[flavor]
    proxy_info = types.SimpleNamespace(package_name=package_name)
    tt_view = types.ModuleType("torch_tensorrt")
    tt_view.__version__ = tt_version or "0.0.0"
    tt_view.__path__ = []
    tt_view._TensorRTProxyModule = proxy_info
    tt_view.tensorrt_package_name = package_name
    tt_view.__rve_minimal_runtime__ = True

    trt_alias = tensorrt_module
    if flavor == FLAVOR_RTX and getattr(tensorrt_module, "__name__", "") != "tensorrt":
        trt_alias = types.ModuleType("tensorrt")
        trt_alias.__dict__.update(vars(tensorrt_module))
        trt_alias.__version__ = getattr(tensorrt_module, "__version__", None) or trt_version
        trt_alias.__rve_proxy_for__ = "tensorrt_rtx"
    elif trt_version and not getattr(trt_alias, "__version__", None):
        trt_alias.__version__ = trt_version

    return trt_alias, tt_view, proxy_info


def _versions_from_metadata(flavor: str, app_root: str | None = None):
    """Exact stack identity strings, read from vendor dist-info without importing packages."""
    try:
        trt_version, tt_version = stack_versions(flavor, app_root)
    except (ValueError, OSError):
        return None, None
    return trt_version, tt_version


def _import_binding(package_name: str):
    import importlib

    return importlib.import_module(package_name)


def _bootstrap_direct(torch_module, flavor: str, app_root: str | None = None,
                      root: str | None = None):
    root = root or vendor_root(flavor, app_root)
    _preload_shared_libraries(torch_module, root, flavor)
    ops_library = _load_ops_library(torch_module, root)
    binding = _import_binding(_BINDING_PACKAGE[flavor])
    trt_version, tt_version = _versions_from_metadata(flavor, app_root)
    trt_alias, tt_view, proxy_info = _make_compat_views(
        binding, flavor, trt_version, tt_version, torch_module,
    )
    sys.modules["torch_tensorrt"] = tt_view
    sys.modules["tensorrt"] = trt_alias
    if flavor == FLAVOR_RTX:
        sys.modules["tensorrt_rtx"] = binding
    return trt_alias, tt_view, proxy_info, trt_version, tt_version, root, ops_library


def _bootstrap_full(flavor: str, app_root: str | None = None):
    # torch_tensorrt FIRST: on RTX it installs the `tensorrt` alias; importing tensorrt
    # first hides the RTX stack (the same bug BackendDetect had).
    import torch_tensorrt

    import tensorrt as trt

    trt_version, tt_version = _versions_from_metadata(flavor, app_root)
    trt_version = str(getattr(trt, "__version__", None) or trt_version or "") or None
    tt_version = str(getattr(torch_tensorrt, "__version__", None) or tt_version or "") or None
    return trt, torch_tensorrt, trt_version, tt_version


def _resolve_decision(decision: TrtFlavorDecision | str | None,
                      *, preflight: str, app_root: str | None,
                      env: dict | None) -> TrtFlavorDecision | None:
    if isinstance(decision, TrtFlavorDecision):
        bootstrap_flavor(decision, app_root=app_root, env=env)
        return decision
    pin = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
    active = active_decision()
    if active is not None and pin == FLAVOR_AUTO and decision is None:
        return active
    try:
        return bootstrap_flavor(decision, preflight=preflight, app_root=app_root, env=env)
    except FlavorUnavailableError:
        if pin in FLAVORS or isinstance(decision, str) and decision in FLAVORS:
            raise
        return None


def bootstrap(*, decision: TrtFlavorDecision | str | None = None,
              preflight: str = FLAVOR_AUTO,
              app_root: str | None = None,
              env: dict | None = None,
              torch_module=None) -> RuntimeState:
    """Resolve one flavor and load its minimal cached-engine runtime (idempotent).

    Repeated calls return the cached state. A direct-loader failure logs one clear reason
    and falls through to the full ``torch_tensorrt`` import path without changing flavor.
    ``decision`` is the already-resolved flavor decision when the caller picked the stack
    ahead of time (the normal backend path).
    """
    global _STATE
    with _LOCK:
        if _STATE is not None:
            return _STATE
        if app_root is None:
            app_root = os.environ.get("RVE_APP_DIR") or None
        resolved = _resolve_decision(decision, preflight=preflight,
                                     app_root=app_root, env=env)
        flavor = resolved.resolved if resolved is not None else None
        if torch_module is None:
            import torch as torch_module

        if flavor in FLAVORS:
            root = vendor_root(flavor, app_root)
            try:
                trt_alias, tt_view, _proxy, trt_version, tt_version, _root, ops_library = (
                    _bootstrap_direct(torch_module, flavor, app_root=app_root, root=root)
                )
                _STATE = RuntimeState(
                    flavor=flavor,
                    decision=resolved,
                    tensorrt=trt_alias,
                    torch_tensorrt=tt_view,
                    direct=True,
                    reason="minimal runtime loaded",
                    ops_library=ops_library,
                    tensorrt_version=trt_version,
                    torch_tensorrt_version=tt_version,
                )
                return _STATE
            except Exception as error:  # noqa: BLE001
                _log(f"TensorRT minimal runtime load failed for {flavor} ({error}); "
                     f"falling back to the full torch_tensorrt import")
        else:
            root = None

        trt, torch_tensorrt, trt_version, tt_version = _bootstrap_full(flavor or FLAVOR_STANDARD, app_root)
        proxy = getattr(torch_tensorrt, "_TensorRTProxyModule", None)
        package = getattr(proxy, "package_name", None)
        actual = None
        if package in ("tensorrt_rtx", "tensorrt-rtx"):
            actual = FLAVOR_RTX
        elif package == "tensorrt":
            actual = FLAVOR_STANDARD
        if flavor is not None and actual is not None and actual != flavor:
            pin = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
            if pin in FLAVORS:
                raise FlavorUnavailableError(
                    f"TensorRT flavor {flavor!r} was selected but the imported runtime "
                    f"reports {actual!r}; check the vendor root/import order"
                )
        _STATE = RuntimeState(
            flavor=actual or flavor or FLAVOR_STANDARD,
            decision=resolved,
            tensorrt=trt,
            torch_tensorrt=torch_tensorrt,
            direct=False,
            reason="full torch_tensorrt import",
            tensorrt_version=trt_version,
            torch_tensorrt_version=tt_version,
        )
        return _STATE


def state() -> RuntimeState | None:
    """Current cached runtime state, or None before :func:`bootstrap`."""
    return _STATE


def runtime_modules() -> tuple[object, object]:
    """``(tensorrt, torch_tensorrt_compat_or_full)`` after bootstrap."""
    current = _STATE
    if current is None:
        current = bootstrap()
    return current.tensorrt, current.torch_tensorrt


def require_compile_frontend():
    """Import and return the real ``torch_tensorrt`` package for build/compile/save paths.

    A cached-load bootstrap installs a lightweight ``torch_tensorrt`` compatibility view in
    ``sys.modules``. Builds need the actual frontend, so drop that view before importing.
    """
    with _LOCK:
        live = sys.modules.get("torch_tensorrt")
        if live is not None and getattr(live, "__rve_minimal_runtime__", False):
            sys.modules.pop("torch_tensorrt", None)
            live = None
        if live is not None:
            return live
        import torch_tensorrt

        return torch_tensorrt


def reset() -> None:
    """Test/isolation helper: clear the cached bootstrap state."""
    global _STATE
    with _LOCK:
        _STATE = None


__all__ = [
    "RuntimeState",
    "bootstrap",
    "require_compile_frontend",
    "reset",
    "runtime_modules",
    "state",
]
