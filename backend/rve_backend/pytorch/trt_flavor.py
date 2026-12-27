"""TensorRT stack selection: standard TensorRT versus TensorRT-RTX (pure stdlib).

Two vendor roots ship side by side under ``<app_root>/vendor``:

    vendor/trt-standard-2.15.0   -> TensorRT + torch-tensorrt, runtime package ``tensorrt``
    vendor/trt-rtx-2.15.0        -> TensorRT-RTX + torch-tensorrt, runtime package ``tensorrt_rtx``
                                    (RTX aliases ``tensorrt`` after ``torch_tensorrt`` is imported)

Only ONE root is put on ``sys.path`` per process, before either ``torch_tensorrt`` or
``tensorrt`` is imported: RTX's alias of ``tensorrt`` hides the standard stack (and
importing ``tensorrt`` before ``torch_tensorrt`` hides the RTX stack). A process cannot
switch stacks after import, so selection happens once at startup.

The module is deliberately free of torch / torch_tensorrt / Qt / TensorRT imports: it is
imported by the backend entry point before any of those, and exercised by pure tests.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

FLAVOR_AUTO = "auto"
FLAVOR_STANDARD = "standard"
FLAVOR_RTX = "rtx"
FLAVORS = (FLAVOR_STANDARD, FLAVOR_RTX)
ENV_VAR = "RVE_TRT_FLAVOR"
VENDOR_DIR = "vendor"
VENDOR_DIR_NAMES = {
    FLAVOR_STANDARD: "trt-standard-2.15.0",
    FLAVOR_RTX: "trt-rtx-2.15.0",
}
RUNTIME_PACKAGES = {
    FLAVOR_STANDARD: "tensorrt",
    FLAVOR_RTX: "tensorrt_rtx",
}
#: Package names whose top-level module means a stack root is populated.
_PAYLOAD_HINTS = {
    FLAVOR_STANDARD: ("tensorrt", "torch_tensorrt"),
    FLAVOR_RTX: ("tensorrt_rtx", "torch_tensorrt", "tensorrt"),
}


class FlavorUnavailableError(RuntimeError):
    """The requested TensorRT stack is not installed, or no stack is installed at all."""


@dataclass(frozen=True)
class TrtFlavorDecision:
    """Which TensorRT stack this process will use, and why."""

    requested: str
    resolved: str
    runtime_package: str
    fallback: bool = False
    reason: str = ""

    @property
    def requested_flavor(self) -> str:
        return self.requested

    @property
    def resolved_flavor(self) -> str:
        return self.resolved


def _default_app_root() -> str:
    """The repo/app root: ``<root>/backend/rve_backend/pytorch/trt_flavor.py`` -> ``<root>``."""
    here = Path(__file__).resolve()
    candidate = here.parents[3]
    if (candidate / "backend").is_dir():
        return str(candidate)
    return os.getcwd()


_CANONICAL_RUNTIME_ROOTS_NAMES = (
    "rve_backend.utils.runtime_roots",
    "backend.rve_backend.utils.runtime_roots",
)


def _is_runtime_roots_module(module: Any, target: str) -> bool:
    if module is None or not hasattr(module, "activate_stack_overlay"):
        return False
    filename = getattr(module, "__file__", None)
    if not filename:
        return False
    try:
        return os.path.realpath(filename) == target
    except (OSError, ValueError):
        return False


def _runtime_roots_alias_allowed(alias: str, backend_src: str) -> bool:
    """Only register a canonical alias when its top package can be the backend ``rve_backend``.

    In tests ``src`` may be the app package while the backend lives under
    ``backend.rve_backend``; never shadow that app namespace.  An absent top package is
    fine (the alias is then the first import).
    """

    top = alias.split(".", 1)[0]
    top_module = sys.modules.get(top)
    if top_module is None:
        return True
    paths = list(getattr(top_module, "__path__", []) or [])
    filename = getattr(top_module, "__file__", None)
    if filename:
        paths.append(filename)
    if not paths:
        return False
    backend_real = os.path.realpath(backend_src)
    for raw in paths:
        try:
            path_real = os.path.realpath(str(raw))
            common = os.path.commonpath([path_real, backend_real])
        except (OSError, ValueError):
            continue
        if common in (path_real, backend_real):
            return True
    return False


def _register_runtime_roots_aliases(module: Any, target: str) -> None:
    backend_src = os.path.dirname(os.path.dirname(target))
    for alias in _CANONICAL_RUNTIME_ROOTS_NAMES:
        if alias in sys.modules:
            continue
        if _runtime_roots_alias_allowed(alias, backend_src):
            sys.modules[alias] = module


def _runtime_roots_module() -> Any | None:
    """Locate ``backend/rve_backend/utils/runtime_roots.py`` without importing torch.

    Canonical package names (``rve_backend.utils.runtime_roots`` in the backend process,
    ``backend.rve_backend.utils.runtime_roots`` in tests) win over any path-scan match so
    a stale test fallback copy can never hide the live state.  Relative import
    works in the backend process; the plain test loader used by the suite executes
    this file standalone, so we also look by file path and finally load the file
    under a stable fallback name, registering canonical aliases to that one module
    object so all later imports share its ``_ACTIVE_*`` state.
    """

    target = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "utils", "runtime_roots.py"))
    for name in _CANONICAL_RUNTIME_ROOTS_NAMES:
        module = sys.modules.get(name)
        if _is_runtime_roots_module(module, target):
            return module
    if __package__:
        try:
            from ..utils import runtime_roots as module  # type: ignore[import-not-found]

            if _is_runtime_roots_module(module, target):
                return module
        except Exception:
            pass
    for module in list(sys.modules.values()):
        if _is_runtime_roots_module(module, target):
            _register_runtime_roots_aliases(module, target)
            return module
    try:
        existing = sys.modules.get("rve_runtime_roots_fallback")
        if _is_runtime_roots_module(existing, target):
            _register_runtime_roots_aliases(existing, target)
            return existing
        spec = importlib.util.spec_from_file_location("rve_runtime_roots_fallback", target)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _register_runtime_roots_aliases(module, target)
        return module
    except Exception:
        return None


def active_channel_context() -> dict[str, Any] | None:
    """Recorded manifest channel/stack roots from ``runtime_roots``, if active."""

    module = _runtime_roots_module()
    if module is None:
        return None
    try:
        channel_root = module.active_channel_root()
        if not channel_root:
            return None
        return {
            "app_root": module.active_app_root(),
            "channel_id": module.active_channel_id(),
            "channel_root": channel_root,
            "stack_flavor": module.active_stack_flavor(),
            "stack_root": module.active_stack_root(),
            "roots": list(module.active_roots()),
        }
    except Exception:
        return None


def _effective_app_root(app_root: str | os.PathLike | None) -> str | os.PathLike | None:
    """Explicit app_root wins; otherwise use the active channel's recorded app root."""

    if app_root is not None:
        return app_root
    context = active_channel_context()
    if context and context.get("app_root"):
        return context["app_root"]
    return None


def normalize_flavor(value: object) -> str:
    """``auto`` | ``standard`` | ``rtx`` (case-insensitive); anything else raises."""
    text = str(value if value is not None else FLAVOR_AUTO).strip().lower() or FLAVOR_AUTO
    if text == FLAVOR_AUTO or text in FLAVORS:
        return text
    raise ValueError(
        f"unknown TensorRT flavor {value!r}; use {ENV_VAR}=auto|standard|rtx"
    )


def runtime_package_for(flavor: str) -> str:
    if flavor not in RUNTIME_PACKAGES:
        raise ValueError(f"unknown TensorRT flavor {flavor!r}")
    return RUNTIME_PACKAGES[flavor]


def vendor_root(flavor: str, app_root: str | os.PathLike | None = None) -> str:
    """Absolute path of the vendor directory for ``flavor`` (not required to exist).

    When a manifest channel is active and ``app_root`` is omitted, the app root
    recorded by ``runtime_roots`` is used so channel-aware resolution and the
    stack overlay share one app tree.
    """
    if flavor not in VENDOR_DIR_NAMES:
        raise ValueError(f"hybrid/auto flavor has no vendor root: {flavor!r}")
    effective = _effective_app_root(app_root)
    root = os.path.abspath(os.fspath(effective) if effective is not None else _default_app_root())
    return os.path.abspath(os.path.join(root, VENDOR_DIR, VENDOR_DIR_NAMES[flavor]))


def _root_has_stack(root: str) -> bool:
    """A vendor root is installed when its directory exists (the launcher installs both)."""
    return os.path.isdir(root)


def available_flavors(app_root: str | os.PathLike | None = None) -> tuple[str, ...]:
    """Installed stack ids in stable order (``standard`` first)."""
    found = []
    for flavor in FLAVORS:
        if _root_has_stack(vendor_root(flavor, app_root)):
            found.append(flavor)
    return tuple(found)


def _dist_info_versions(root: str) -> dict[str, str]:
    """``{normalized-distribution-name: version}`` from a vendor root's ``*.dist-info`` dirs.

    Pure filesystem read: it lets a process know the installed TensorRT/torch-tensorrt
    versions BEFORE importing either package, which is what cache-aware ``--preflight auto``
    needs to pick one vendor root and still honour an existing engine cache.
    """
    import re

    versions: dict[str, str] = {}
    try:
        entries = list(os.scandir(root))
    except OSError:
        return versions
    for entry in entries:
        name = entry.name
        if not entry.is_dir() or not name.endswith(".dist-info"):
            continue
        dist_name, dist_version = "", ""
        try:
            with open(os.path.join(entry.path, "METADATA"), encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.startswith("Name:"):
                        dist_name = line.split(":", 1)[1].strip()
                    elif line.startswith("Version:"):
                        dist_version = line.split(":", 1)[1].strip()
                    if dist_name and dist_version:
                        break
        except OSError:
            pass
        if not dist_name or not dist_version:
            stem = name[: -len(".dist-info")]
            match = re.match(r"(.+?)-([^-]+)$", stem)
            if not match:
                continue
            dist_name, dist_version = match.group(1), match.group(2)
        key = re.sub(r"[-_.]+", "_", dist_name).lower()
        versions[key] = dist_version
    return versions


_TRT_DISTRIBUTIONS = {
    FLAVOR_STANDARD: ("tensorrt", "tensorrt_cu13", "tensorrt_cu13_bindings", "tensorrt_cu13_libs"),
    FLAVOR_RTX: ("tensorrt_rtx", "tensorrt_rtx_cu13", "tensorrt_rtx_cu13_bindings", "tensorrt_rtx_cu13_libs"),
}
_TT_DISTRIBUTIONS = {
    FLAVOR_STANDARD: ("torch_tensorrt",),
    FLAVOR_RTX: ("torch_tensorrt_rtx",),
}


def stack_versions(flavor: str, app_root: str | os.PathLike | None = None) -> tuple[str | None, str | None]:
    """(TensorRT version, torch_tensorrt version) read from a vendor root without importing it.

    Returns ``(None, None)`` when the root has no readable ``*.dist-info`` metadata (for
    example a test directory or a hand-assembled checkout).
    """
    if flavor not in FLAVORS:
        raise ValueError(f"unknown TensorRT flavor {flavor!r}")
    versions = _dist_info_versions(vendor_root(flavor, app_root))
    tensorrt = next(
        (versions[name] for name in _TRT_DISTRIBUTIONS[flavor] if name in versions), None,
    )
    tt = next(
        (versions[name] for name in _TT_DISTRIBUTIONS[flavor] if name in versions), None,
    )
    return tensorrt, tt


def flavor_deferred(
    preflight: object = "auto",
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """True when ``--preflight auto`` must wait for model/frame info before choosing a root.

    With both vendor roots installed, selecting one at process start is exactly what makes
    auto always take the standard stack: the build/run estimate needs the model arch,
    parameters, padded size, frame count and engine cache, which only exist at load time.
    An explicit pin or ``fast``/``best`` still resolves immediately; a single installed root
    is unambiguous.
    """
    environ = os.environ if env is None else env
    pin = normalize_flavor(environ.get(ENV_VAR, FLAVOR_AUTO) if environ is not None else FLAVOR_AUTO)
    if pin in FLAVORS:
        return False
    target, _why = _requested_from_preflight(preflight)
    if target is not None:
        return False
    return len(available_flavors(app_root)) > 1


def activate_flavor(
    flavor: str,
    *,
    requested: str | None = None,
    reason: str = "",
    app_root: str | os.PathLike | None = None,
) -> TrtFlavorDecision:
    """Put a concrete flavor's vendor root first and record it as the process decision."""
    if flavor not in FLAVORS:
        raise ValueError(f"activate_flavor needs a concrete flavor, got {flavor!r}")
    bootstrap_vendor_root(flavor, app_root)
    requested_flavor = requested if requested in FLAVORS else flavor
    decision = TrtFlavorDecision(
        requested=requested_flavor,
        resolved=flavor,
        runtime_package=runtime_package_for(flavor),
        fallback=requested_flavor != flavor,
        reason=reason or f"selected {flavor}",
    )
    global _ACTIVE_DECISION
    _ACTIVE_DECISION = decision
    return decision


def _requested_from_preflight(preflight: object) -> tuple[str | None, str]:
    """``fast`` -> rtx, ``best`` -> standard, ``auto`` -> no explicit flavor."""
    mode = getattr(preflight, "resolved", preflight)
    text = str(mode if mode is not None else FLAVOR_AUTO).strip().lower() or FLAVOR_AUTO
    if text == "fast":
        return FLAVOR_RTX, "preflight fast requests TensorRT-RTX"
    if text == "best":
        return FLAVOR_STANDARD, "preflight best requests standard TensorRT"
    return None, "preflight auto (no resolved policy)"


def _log_fallback(message: str) -> None:
    logging.getLogger("RVE").warning(message)


def installed_runtime_flavor() -> str | None:
    """Flavor of a TensorRT runtime importable from ``sys.path`` without a vendor root.

    Legacy checkouts install ``tensorrt`` / ``torch_tensorrt`` directly into the
    interpreter's ``site-packages`` instead of under ``<app>/vendor``. This helper
    probes package specs only (no import of torch/tensorrt at startup).
    """
    import importlib.util

    def _has(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, AttributeError):
            return False

    if not (_has("torch_tensorrt") or _has("torch_tensorrt_rtx")):
        return None
    if _has("tensorrt") and not _has("tensorrt_rtx"):
        return FLAVOR_STANDARD
    if _has("tensorrt_rtx") or _has("torch_tensorrt_rtx"):
        return FLAVOR_RTX
    if _has("tensorrt"):
        return FLAVOR_STANDARD
    return None


def legacy_runtime_decision(
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> TrtFlavorDecision | None:
    """Decision for an already-installed runtime when no vendor roots exist.

    Only used as a fallback after a vendor-root lookup fails under ``RVE_TRT_FLAVOR=auto``:
    an explicit pin still requires its vendor root, and an installed vendor root keeps the
    normal path. Returns ``None`` when there is no installed runtime to fall back to.
    """
    environ = os.environ if env is None else env
    pin = normalize_flavor(
        environ.get(ENV_VAR, FLAVOR_AUTO) if environ is not None else FLAVOR_AUTO
    )
    if pin in FLAVORS:
        return None
    if available_flavors(app_root):
        return None
    flavor = installed_runtime_flavor()
    if flavor is None:
        return None
    return TrtFlavorDecision(
        requested=flavor,
        resolved=flavor,
        runtime_package=runtime_package_for(flavor),
        fallback=False,
        reason="using already-installed TensorRT runtime (no vendor root installed)",
    )


def _install_message(requested: str, app_root: str | os.PathLike | None, extra: str = "") -> str:
    roots = "; ".join(f"{flavor}: {vendor_root(flavor, app_root)}" for flavor in FLAVORS)
    head = extra or f"TensorRT flavor {requested!r} is not available"
    return (
        f"{head}. Vendor roots checked ({roots}). Install the missing stack under "
        f"<app>/{VENDOR_DIR}/ ({VENDOR_DIR_NAMES.get(requested, 'trt-standard-2.15.0')}) "
        f"or select another stack with {ENV_VAR}=auto|standard|rtx."
    )


def resolve_flavor(
    preflight: object = "auto",
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> TrtFlavorDecision:
    """Resolve the TensorRT flavor for this process.

    ``RVE_TRT_FLAVOR`` (``auto`` default, or ``standard``/``rtx``) is a hard pin: a missing
    pinned stack raises :class:`FlavorUnavailableError`, never a silent switch. Under
    ``auto`` the resolved preflight mode maps ``fast`` -> ``rtx`` and ``best`` -> ``standard``;
    only when no resolved policy is supplied (``auto`` itself) does the choice fall back to
    what is installed, preferring ``standard``. A missing requested stack under ``auto``
    falls back once with a clear log line naming the missing and used flavors.

    Note: the backend entry point and model loaders defer ``preflight=auto`` when both
    stacks are installed (see :func:`flavor_deferred` and
    :mod:`pytorch.trt_runtime_select`) so the model/frame/cache-aware choice happens
    before the runtime import instead of defaulting here.
    """
    environ = os.environ if env is None else env
    pin_raw = environ.get(ENV_VAR, FLAVOR_AUTO) if environ is not None else FLAVOR_AUTO
    pin = normalize_flavor(pin_raw)
    available = available_flavors(app_root)

    if pin in FLAVORS:
        if pin in available:
            return TrtFlavorDecision(
                requested=pin,
                resolved=pin,
                runtime_package=runtime_package_for(pin),
                fallback=False,
                reason=f"{ENV_VAR}={pin} pinned",
            )
        raise FlavorUnavailableError(_install_message(
            pin, app_root,
            f"TensorRT flavor {pin!r} was pinned by {ENV_VAR}={pin} but is not installed at "
            f"{vendor_root(pin, app_root)}",
        ))

    target, why = _requested_from_preflight(preflight)
    if target is None:
        if not available:
            raise FlavorUnavailableError(_install_message(
                FLAVOR_STANDARD, app_root, "No TensorRT stack is installed"
            ))
        chosen = FLAVOR_STANDARD if FLAVOR_STANDARD in available else available[0]
        return TrtFlavorDecision(
            requested=chosen,
            resolved=chosen,
            runtime_package=runtime_package_for(chosen),
            fallback=False,
            reason=f"{why}: chose {chosen} conservatively",
        )

    if target in available:
        return TrtFlavorDecision(
            requested=target,
            resolved=target,
            runtime_package=runtime_package_for(target),
            fallback=False,
            reason=why,
        )
    if not available:
        raise FlavorUnavailableError(_install_message(target, app_root))

    used = FLAVOR_STANDARD if FLAVOR_STANDARD in available else available[0]
    reason = (
        f"{why}, but {target} is not installed at {vendor_root(target, app_root)}; "
        f"falling back to {used}"
    )
    decision = TrtFlavorDecision(
        requested=target,
        resolved=used,
        runtime_package=runtime_package_for(used),
        fallback=True,
        reason=reason,
    )
    _log_fallback(
        f"TRT flavor fallback: requested {target} is not available at "
        f"{vendor_root(target, app_root)}; falling back to {used} TensorRT "
        f"({vendor_root(used, app_root)}). Install {target} or set {ENV_VAR}={used}."
    )
    return decision


#: Kept alive for the life of the process: Windows closes the DLL directory when the handle is dropped.
_DLL_DIRECTORY_HANDLES: list = []
_ACTIVE_DECISION: TrtFlavorDecision | None = None
_ACTIVE_ROOT: str | None = None


def _path_key(path: str) -> str:
    try:
        return os.path.normcase(os.path.realpath(path))
    except OSError:
        return os.path.normcase(os.path.abspath(path))


def bootstrap_vendor_root(flavor: str, app_root: str | os.PathLike | None = None) -> str:
    """Put exactly one vendor root on ``sys.path`` (plus Windows DLL dir).

    With an activated manifest channel root the order is channel root first,
    selected stack overlay second: we delegate to ``runtime_roots`` so the
    channel root is never scrubbed or replaced and every other RVE vendor root
    is removed.  Without a channel the legacy behavior puts the chosen vendor
    root at ``sys.path[0]`` unchanged.
    """
    global _ACTIVE_ROOT
    if flavor not in FLAVORS:
        raise ValueError(f"bootstrap needs a concrete flavor, got {flavor!r}")
    module = _runtime_roots_module()
    if module is not None:
        try:
            channel_root = module.active_channel_root()
        except Exception:
            channel_root = None
        if channel_root:
            root = module.activate_stack_overlay(flavor, app_root)
            _ACTIVE_ROOT = root
            return root
    root = vendor_root(flavor, app_root)
    root_key = _path_key(root)
    # Drop every occurrence of the chosen root and any other RVE vendor root so the
    # process has exactly one stack selected.
    other_keys = {
        _path_key(vendor_root(other, app_root)) for other in FLAVORS if other != flavor
    }
    cleaned = []
    for entry in sys.path:
        try:
            key = _path_key(entry) if entry else _path_key(os.getcwd())
        except Exception:
            key = str(entry)
        if key == root_key or key in other_keys:
            continue
        cleaned.append(entry)
    sys.path[:] = [root] + cleaned
    if os.name == "nt" and hasattr(os, "add_dll_directory") and os.path.isdir(root):
        try:
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(root))
        except OSError:
            pass
    _ACTIVE_ROOT = root
    return root


def bootstrap_flavor(
    decision: TrtFlavorDecision | str | None = None,
    *,
    preflight: object = "auto",
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> TrtFlavorDecision:
    """Resolve (when needed), activate one vendor root, and remember the process decision."""
    if isinstance(decision, TrtFlavorDecision):
        resolved = decision
    elif isinstance(decision, str) and decision.strip().lower() in FLAVORS:
        desired = decision.strip().lower()
        merged = dict(os.environ if env is None else env)
        merged[ENV_VAR] = desired
        resolved = resolve_flavor(preflight=preflight, app_root=app_root, env=merged)
    else:
        mode = decision if isinstance(decision, str) and decision else preflight
        resolved = resolve_flavor(preflight=mode, app_root=app_root, env=env)
    bootstrap_vendor_root(resolved.resolved, app_root)
    global _ACTIVE_DECISION
    _ACTIVE_DECISION = resolved
    return resolved


def active_decision() -> TrtFlavorDecision | None:
    return _ACTIVE_DECISION


def active_flavor() -> str | None:
    if _ACTIVE_DECISION is not None:
        return _ACTIVE_DECISION.resolved
    env_pin = str(os.environ.get(ENV_VAR, FLAVOR_AUTO)).strip().lower()
    if env_pin in FLAVORS:
        return env_pin
    return None


def set_active_decision(decision: TrtFlavorDecision | None) -> None:
    """Test/import helper: record the process decision without touching ``sys.path``."""
    global _ACTIVE_DECISION
    _ACTIVE_DECISION = decision


def active_vendor_root() -> str | None:
    return _ACTIVE_ROOT


__all__ = [
    "ENV_VAR",
    "FLAVORS",
    "FLAVOR_AUTO",
    "FLAVOR_RTX",
    "FLAVOR_STANDARD",
    "RUNTIME_PACKAGES",
    "VENDOR_DIR_NAMES",
    "FlavorUnavailableError",
    "TrtFlavorDecision",
    "activate_flavor",
    "active_channel_context",
    "active_decision",
    "active_flavor",
    "active_vendor_root",
    "available_flavors",
    "bootstrap_flavor",
    "bootstrap_vendor_root",
    "flavor_deferred",
    "installed_runtime_flavor",
    "legacy_runtime_decision",
    "normalize_flavor",
    "resolve_flavor",
    "runtime_package_for",
    "set_active_decision",
    "stack_versions",
    "vendor_root",
]
