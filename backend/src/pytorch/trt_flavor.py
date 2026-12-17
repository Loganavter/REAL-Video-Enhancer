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

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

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
    """The repo/app root: ``<root>/backend/src/pytorch/trt_flavor.py`` -> ``<root>``."""
    here = Path(__file__).resolve()
    candidate = here.parents[3]
    if (candidate / "backend").is_dir():
        return str(candidate)
    return os.getcwd()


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
    """Absolute path of the vendor directory for ``flavor`` (not required to exist)."""
    if flavor not in VENDOR_DIR_NAMES:
        raise ValueError(f"hybrid/auto flavor has no vendor root: {flavor!r}")
    root = os.path.abspath(str(app_root) if app_root is not None else _default_app_root())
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
    """Put exactly one vendor root first on ``sys.path`` (plus Windows DLL dir)."""
    if flavor not in FLAVORS:
        raise ValueError(f"bootstrap needs a concrete flavor, got {flavor!r}")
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
    global _ACTIVE_ROOT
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
    "active_decision",
    "active_flavor",
    "active_vendor_root",
    "available_flavors",
    "bootstrap_flavor",
    "bootstrap_vendor_root",
    "normalize_flavor",
    "resolve_flavor",
    "runtime_package_for",
    "set_active_decision",
    "vendor_root",
]
