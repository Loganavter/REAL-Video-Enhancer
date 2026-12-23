"""Manifest-backed Python runtime root resolution and ``sys.path`` bootstrap.

This module is deliberately pure standard-library path handling: it imports no
``torch``/``torchvision``/``torch_tensorrt``/``tensorrt``, no Qt, no subprocess and
no network module, because it runs before those packages are importable from the
selected root.

Layout (matches the merged runtime manifest/manager contract)
-------------------------------------------------------------
* A channel is installed at ``<app_root>/runtimes/<channel-id>/`` with a
  ``runtime.json`` provenance marker written by ``RuntimeManager``.
* A TensorRT stack overlay is installed at the manifest's ``install_dir`` name,
  kept as ``<app_root>/vendor/trt-standard-2.15.0/`` (flavor ``standard``) and
  ``<app_root>/vendor/trt-rtx-2.15.0/`` (flavor ``rtx``).

Search order on ``sys.path``
----------------------------
When a channel (and optional stack overlay) is activated, the exact order is::

    [channel_root, stack_root?, ...remaining sys.path entries]

The channel root comes first, the selected stack overlay second; every other
RVE runtime root (``<app_root>/runtimes/*``) and every other TensorRT vendor root
(``vendor/trt-standard-*`` / ``vendor/trt-rtx-*``) is scrubbed from ``sys.path``.
The embedded interpreter's ``site-packages`` entries are left where they were,
which puts them behind both selected roots as the legacy last-fallback path.

Application root resolution follows the app's conventions: an explicit
``app_root`` argument wins, then ``RVE_APP_DIR``, then a frozen ``sys._MEIPASS``
bundle, then the repository root derived from this file's location, then the
current working directory.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

MARKER_NAME = "runtime.json"
MARKER_SCHEMA = 1

#: The two TensorRT stack flavors and their frozen manifest install directories.
STACK_VENDOR_DIR_NAMES = {
    "standard": "trt-standard-2.15.0",
    "rtx": "trt-rtx-2.15.0",
}
STACK_IDS = {
    "standard": "trt-standard",
    "rtx": "trt-rtx",
}
_FLAVOR_ALIASES = {
    "standard": "standard",
    "trt-standard": "standard",
    "rtx": "rtx",
    "trt-rtx": "rtx",
}
_VENDOR_ROOT_PREFIXES = ("trt-standard-", "trt-rtx-")

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TARGET_RE = re.compile(r"^[a-z0-9]+-[a-z0-9_]+-py\d+$")
_DIST_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ALLOWED_SOURCE_DISTRIBUTIONS = frozenset({
    "tensorrt",
    "tensorrt-cu13",
    "tensorrt-rtx",
    "tensorrt-rtx-cu13",
})
_MARKER_COMMON_KEYS = frozenset({
    "schema",
    "kind",
    "id",
    "manifest_digest",
    "lock_target",
    "lock_path",
    "lock_sha256",
    "packages",
    "installed_at",
    "source_distributions",
    "verified",
})
_MARKER_STACK_KEYS = _MARKER_COMMON_KEYS | {"requires_channel", "install_dir"}


class RuntimeRootError(ValueError):
    """Raised when a requested runtime root or its marker is invalid or missing."""


# Process-wide active root state consumed by BackendDetect / trt_flavor.
_ACTIVE_CHANNEL_ID: str | None = None
_ACTIVE_CHANNEL_ROOT: str | None = None
_ACTIVE_STACK_FLAVOR: str | None = None
_ACTIVE_STACK_ROOT: str | None = None
_ACTIVE_APP_ROOT: str | None = None
_ACTIVE_ROOTS: tuple[str, ...] = ()

# Windows closes a DLL directory when the handle is dropped; keep handles alive.
_DLL_DIRECTORY_HANDLES: list[Any] = []
_DLL_DIRECTORY_KEYS: set[str] = set()


def _path_key(path: str | os.PathLike) -> str:
    text = os.fspath(path)
    if not text:
        try:
            text = os.getcwd()
        except OSError:
            text = ""
    try:
        return os.path.normcase(os.path.realpath(text))
    except OSError:
        return os.path.normcase(os.path.abspath(text))


def _default_app_root() -> str:
    env_root = os.environ.get("RVE_APP_DIR")
    if env_root:
        return os.path.abspath(env_root)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return os.path.abspath(os.fspath(meipass))
    here = Path(__file__).resolve()
    candidate = here.parents[3]
    if (candidate / "backend").is_dir():
        return str(candidate)
    return os.path.abspath(os.getcwd())


def _resolve_app_root(app_root: str | os.PathLike | None) -> str:
    if app_root is None:
        return _default_app_root()
    try:
        raw = os.fspath(app_root)
    except TypeError as exc:
        raise RuntimeRootError(f"invalid app root: {app_root!r}") from exc
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeRootError("app root must be a non-empty path")
    if "\x00" in raw:
        raise RuntimeRootError("app root contains a NUL byte")
    return os.path.abspath(raw)


def _normalize_flavor(stack_flavor: object) -> str:
    if isinstance(stack_flavor, str):
        text = stack_flavor.strip().lower()
        if text in _FLAVOR_ALIASES:
            return _FLAVOR_ALIASES[text]
    raise RuntimeRootError(
        f"unknown TensorRT stack flavor {stack_flavor!r}; expected 'standard' or 'rtx'"
    )


def _validate_channel_id(channel_id: object) -> str:
    if not isinstance(channel_id, str) or not channel_id:
        raise RuntimeRootError(f"invalid runtime channel id: {channel_id!r}")
    if channel_id != channel_id.strip():
        raise RuntimeRootError(f"invalid runtime channel id (surrounding whitespace): {channel_id!r}")
    if "\x00" in channel_id or "\\" in channel_id:
        raise RuntimeRootError(f"invalid runtime channel id (unsafe character): {channel_id!r}")
    if os.path.isabs(channel_id) or re.match(r"^[A-Za-z]:", channel_id):
        raise RuntimeRootError(f"runtime channel id must not be an absolute path: {channel_id!r}")
    segments = channel_id.split("/")
    if len(segments) != 1 or channel_id in (".", "..") or any(part in ("", ".", "..") for part in segments):
        raise RuntimeRootError(f"runtime channel id contains path traversal: {channel_id!r}")
    if not _SLUG_RE.match(channel_id):
        raise RuntimeRootError(
            f"invalid runtime channel id {channel_id!r}; expected lowercase letters, digits, '.', '_' or '-'"
        )
    return channel_id


def _reject_duplicate_keys(pairs):
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeRootError(f"duplicate JSON key in runtime marker: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str):
    raise RuntimeRootError(f"invalid JSON constant in runtime marker: {token!r}")


def _require_str(value: object, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RuntimeRootError(f"{where}: expected string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise RuntimeRootError(f"{where}: must be a non-empty string")
    if any(ord(ch) < 32 for ch in value):
        raise RuntimeRootError(f"{where}: must not contain control characters")
    return value


def _validate_relative_marker_path(value: object, where: str) -> str:
    text = _require_str(value, where)
    if "\\" in text or "\x00" in text:
        raise RuntimeRootError(f"{where}: unsafe character in path {text!r}")
    if text.startswith("/") or text.startswith("~") or re.match(r"^[A-Za-z]:", text):
        raise RuntimeRootError(f"{where}: path must be relative: {text!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise RuntimeRootError(f"{where}: path traversal/empty segment refused: {text!r}")
    return text


def _validate_packages(value: object, marker_path: str) -> None:
    if not isinstance(value, list) or not value:
        raise RuntimeRootError(f"{marker_path}: marker packages must be a non-empty list")
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) != {"name", "version", "sha256"}:
            raise RuntimeRootError(f"{marker_path}: marker packages[{index}] has invalid fields")
        name = item.get("name")
        version = item.get("version")
        sha = item.get("sha256")
        if not isinstance(name, str) or not _DIST_NAME_RE.match(name):
            raise RuntimeRootError(f"{marker_path}: marker packages[{index}].name is invalid")
        if name in seen:
            raise RuntimeRootError(f"{marker_path}: duplicate marker package {name!r}")
        seen.add(name)
        if not isinstance(version, str) or not version.strip():
            raise RuntimeRootError(f"{marker_path}: marker packages[{index}].version is invalid")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise RuntimeRootError(f"{marker_path}: marker packages[{index}].sha256 is invalid")


def _validate_installed_at(value: object, marker_path: str) -> None:
    text = _require_str(value, f"{marker_path}: installed_at")
    candidate = text.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise RuntimeRootError(f"{marker_path}: installed_at is not ISO-8601: {text!r}") from exc


def _validate_source_distributions(value: object, marker_path: str, kind: str) -> None:
    if not isinstance(value, list):
        raise RuntimeRootError(f"{marker_path}: source_distributions must be a list")
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or item != item.strip() or not item:
            raise RuntimeRootError(f"{marker_path}: invalid source_distributions entry {item!r}")
        canonical = "-".join(
            part for part in item.lower().replace("_", "-").replace(".", "-").split("-") if part
        )
        if item != canonical or item not in _ALLOWED_SOURCE_DISTRIBUTIONS:
            raise RuntimeRootError(
                f"{marker_path}: source distribution {item!r} is invalid or outside the allowlist"
            )
        if item in seen:
            raise RuntimeRootError(f"{marker_path}: duplicate source distribution {item!r}")
        seen.add(item)
    if kind == "channel" and seen:
        raise RuntimeRootError(f"{marker_path}: channel marker must not declare source distributions")


def _read_marker(
    root: str,
    *,
    expected_kind: str,
    expected_id: str,
    expected_install_dir: str | None = None,
    expected_channel: str | None = None,
    require_marker: bool = True,
    what: str = "runtime root",
) -> dict[str, Any] | None:
    marker_path = os.path.join(root, MARKER_NAME)
    if os.path.islink(marker_path):
        raise RuntimeRootError(f"{what}: marker is a symlink: {marker_path}")
    if not os.path.lexists(marker_path):
        if require_marker:
            raise RuntimeRootError(f"{what}: marker file is missing: {marker_path}")
        return None
    if not os.path.isfile(marker_path):
        raise RuntimeRootError(f"{what}: marker is not a regular file: {marker_path}")
    root_real = os.path.realpath(root)
    marker_real = os.path.realpath(marker_path)
    try:
        inside = os.path.commonpath([root_real, marker_real]) == root_real
    except ValueError:
        inside = False
    if not inside:
        raise RuntimeRootError(f"{what}: marker escapes runtime root: {marker_path}")
    try:
        with open(marker_path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise RuntimeRootError(f"{what}: cannot read marker {marker_path}: {exc}") from exc
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except RuntimeRootError as exc:
        raise RuntimeRootError(f"{what}: invalid marker {marker_path}: {exc}") from exc
    except (ValueError, TypeError) as exc:
        raise RuntimeRootError(f"{what}: invalid marker JSON in {marker_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeRootError(f"{what}: marker must be a JSON object: {marker_path}")

    kind = data.get("kind")
    if kind != expected_kind:
        raise RuntimeRootError(
            f"{what}: marker kind {kind!r} does not match expected {expected_kind!r}: {marker_path}"
        )
    allowed = _MARKER_STACK_KEYS if expected_kind == "stack" else _MARKER_COMMON_KEYS
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise RuntimeRootError(f"{what}: marker has unknown field(s) {', '.join(unknown)}: {marker_path}")
    missing = sorted(allowed - set(data))
    if missing:
        raise RuntimeRootError(f"{what}: marker is missing required field(s) {', '.join(missing)}: {marker_path}")

    schema = data.get("schema")
    if isinstance(schema, bool) or not isinstance(schema, int) or schema != MARKER_SCHEMA:
        raise RuntimeRootError(f"{what}: unsupported marker schema {schema!r}: {marker_path}")
    entry_id = data.get("id")
    if entry_id != expected_id:
        raise RuntimeRootError(
            f"{what}: marker id {entry_id!r} does not match expected {expected_id!r}: {marker_path}"
        )

    digest = data.get("manifest_digest")
    if not isinstance(digest, str) or not _HEX64_RE.match(digest):
        raise RuntimeRootError(f"{what}: marker manifest_digest is invalid: {marker_path}")
    lock_target = data.get("lock_target")
    if not isinstance(lock_target, str) or not _TARGET_RE.match(lock_target):
        raise RuntimeRootError(f"{what}: invalid marker lock_target {lock_target!r}: {marker_path}")
    _validate_relative_marker_path(data.get("lock_path"), f"{what}: marker lock_path")
    lock_sha = data.get("lock_sha256")
    if not isinstance(lock_sha, str) or not _HEX64_RE.match(lock_sha):
        raise RuntimeRootError(f"{what}: marker lock_sha256 is invalid: {marker_path}")
    _validate_packages(data.get("packages"), marker_path)
    _validate_installed_at(data.get("installed_at"), marker_path)
    _validate_source_distributions(data.get("source_distributions"), marker_path, expected_kind)
    if data.get("verified") is not True:
        raise RuntimeRootError(f"{what}: marker verified must be true: {marker_path}")

    if expected_kind == "stack":
        requires_channel = _require_str(data.get("requires_channel"), f"{what}: marker requires_channel")
        try:
            _validate_channel_id(requires_channel)
        except RuntimeRootError as exc:
            raise RuntimeRootError(f"{what}: marker requires_channel is invalid: {exc}") from exc
        install_dir = _require_str(data.get("install_dir"), f"{what}: marker install_dir")
        if expected_install_dir is not None and install_dir != expected_install_dir:
            raise RuntimeRootError(
                f"{what}: marker install_dir {install_dir!r} does not match expected "
                f"{expected_install_dir!r}: {marker_path}"
            )
        if expected_channel is not None and requires_channel != expected_channel:
            raise RuntimeRootError(
                f"{what}: stack requires channel {requires_channel!r}, not {expected_channel!r}: {marker_path}"
            )
    return data


def _validate_plain_dir(path: str, what: str) -> None:
    if os.path.islink(path):
        raise RuntimeRootError(f"{what} is a symlink: {path}")
    if not os.path.lexists(path):
        raise RuntimeRootError(f"{what} is missing: {path}")
    if not os.path.isdir(path):
        raise RuntimeRootError(f"{what} is not a directory: {path}")


def channel_root(channel_id: str, app_root: str | os.PathLike | None = None) -> str:
    """Return the validated installed root for ``channel_id``.

    The channel id must be a single slug (absolute paths, traversal segments and
    separators are refused).  ``<app_root>/runtimes`` and
    ``<app_root>/runtimes/<channel_id>`` must be plain directories (no symlinks)
    and the root must carry a valid channel ``runtime.json`` marker.
    """

    root_app = _resolve_app_root(app_root)
    channel = _validate_channel_id(channel_id)
    runtimes_dir = os.path.join(root_app, "runtimes")
    if os.path.islink(runtimes_dir):
        raise RuntimeRootError(f"runtimes directory is a symlink: {runtimes_dir}")
    if not os.path.lexists(runtimes_dir):
        raise RuntimeRootError(f"runtime channel {channel!r}: runtimes directory is missing: {runtimes_dir}")
    if not os.path.isdir(runtimes_dir):
        raise RuntimeRootError(f"runtimes path is not a directory: {runtimes_dir}")
    root = os.path.join(runtimes_dir, channel)
    if os.path.abspath(os.path.dirname(root)) != os.path.abspath(runtimes_dir):
        raise RuntimeRootError(f"runtime channel root is not a direct child of runtimes/: {root}")
    _validate_plain_dir(root, f"runtime channel {channel!r} root")
    _read_marker(
        root,
        expected_kind="channel",
        expected_id=channel,
        what=f"runtime channel {channel!r}",
    )
    return os.path.abspath(root)


def stack_root(
    stack_flavor: str,
    app_root: str | os.PathLike | None = None,
    *,
    require_marker: bool = True,
    channel_id: str | None = None,
) -> str:
    """Return the validated vendor root for a TensorRT stack flavor.

    ``standard`` maps to ``vendor/trt-standard-2.15.0`` and ``rtx`` to
    ``vendor/trt-rtx-2.15.0`` (manifest stack ids ``trt-standard``/``trt-rtx``
    are accepted as aliases).  When a marker exists it must be a valid stack
    marker bound to the expected id/install_dir (and ``channel_id`` when given);
    with ``require_marker=False`` a marker-less legacy vendor directory is
    still accepted, which keeps the old ``vendor/`` layout working.
    """

    root_app = _resolve_app_root(app_root)
    flavor = _normalize_flavor(stack_flavor)
    vendor_dir = os.path.join(root_app, "vendor")
    if os.path.islink(vendor_dir):
        raise RuntimeRootError(f"vendor directory is a symlink: {vendor_dir}")
    if os.path.lexists(vendor_dir) and not os.path.isdir(vendor_dir):
        raise RuntimeRootError(f"vendor path is not a directory: {vendor_dir}")
    root = os.path.join(vendor_dir, STACK_VENDOR_DIR_NAMES[flavor])
    if os.path.abspath(os.path.dirname(root)) != os.path.abspath(vendor_dir):
        raise RuntimeRootError(f"stack root is not a direct child of vendor/: {root}")
    _validate_plain_dir(root, f"TensorRT {flavor} stack root")
    _read_marker(
        root,
        expected_kind="stack",
        expected_id=STACK_IDS[flavor],
        expected_install_dir=f"vendor/{STACK_VENDOR_DIR_NAMES[flavor]}",
        expected_channel=channel_id,
        require_marker=require_marker,
        what=f"TensorRT {flavor} stack",
    )
    return os.path.abspath(root)


def _is_under(path_key: str, parent: str) -> bool:
    try:
        return os.path.commonpath([_path_key(parent), path_key]) == _path_key(parent)
    except ValueError:
        return False


def _is_rve_root_path(entry: str, root_app: str, prior_roots: tuple[str, ...]) -> bool:
    key = _path_key(entry)
    if any(key == _path_key(item) for item in prior_roots):
        return True
    runtimes_dir = os.path.join(root_app, "runtimes")
    if _is_under(key, runtimes_dir):
        return True
    # Any RVE-style TensorRT vendor root, including one from another app root.
    normalized = key.replace("\\", "/")
    parent, _sep, name = normalized.rpartition("/")
    if parent.rsplit("/", 1)[-1] == "vendor" and name.startswith(_VENDOR_ROOT_PREFIXES):
        return True
    return False


def _register_dll_directory(root: str) -> None:
    if os.name != "nt":
        return
    add_dll = getattr(os, "add_dll_directory", None)
    if add_dll is None:
        return
    key = _path_key(root)
    if key in _DLL_DIRECTORY_KEYS:
        return
    if not os.path.isdir(root):
        return
    try:
        handle = add_dll(root)
    except OSError:
        return
    _DLL_DIRECTORY_KEYS.add(key)
    _DLL_DIRECTORY_HANDLES.append(handle)


def _apply_roots(selected_roots: list[str], root_app: str, prior_roots: tuple[str, ...]) -> None:
    selected_keys = {_path_key(item) for item in selected_roots}
    cleaned: list[str] = []
    for entry in list(sys.path):
        try:
            key = _path_key(entry) if entry else _path_key(os.getcwd())
        except Exception:
            key = str(entry)
        if key in selected_keys:
            continue
        if entry and _is_rve_root_path(entry, root_app, prior_roots):
            continue
        cleaned.append(entry)
    sys.path[:] = list(selected_roots) + cleaned
    for root in selected_roots:
        _register_dll_directory(root)


def _set_state(
    *,
    app_root: str | None,
    channel_id: str | None,
    channel_root_value: str | None,
    stack_flavor: str | None,
    stack_root_value: str | None,
    roots: list[str],
) -> None:
    global _ACTIVE_CHANNEL_ID, _ACTIVE_CHANNEL_ROOT, _ACTIVE_STACK_FLAVOR
    global _ACTIVE_STACK_ROOT, _ACTIVE_APP_ROOT, _ACTIVE_ROOTS
    _ACTIVE_CHANNEL_ID = channel_id
    _ACTIVE_CHANNEL_ROOT = channel_root_value
    _ACTIVE_STACK_FLAVOR = stack_flavor
    _ACTIVE_STACK_ROOT = stack_root_value
    _ACTIVE_APP_ROOT = app_root
    _ACTIVE_ROOTS = tuple(roots)


def activate_roots(
    channel_id: str | None,
    stack_flavor: str | None = None,
    app_root: str | os.PathLike | None = None,
) -> list[str]:
    """Activate manifest runtime roots on ``sys.path`` before any runtime import.

    Returns the selected roots in search order, ``[channel_root, stack_root?]``
    (or ``[stack_root]`` for a legacy stack-only activation, or ``[]`` when no
    channel is active).  Side effects:

    * the selected roots are prepended in that exact order, with every other
      RVE runtime/vendor root scrubbed from ``sys.path``;
    * Windows DLL directories are registered (guarded to ``os.name == "nt"``);
    * the active roots are recorded in the process state read by
      ``BackendDetect`` and ``trt_flavor``.

    ``channel_id=None`` preserves the legacy layout: it clears any manifest
    channel state and scrubs stale RVE roots without requiring a marker.  When
    ``channel_id`` is given the channel root and (if requested) the TensorRT
    stack overlay are validated fail-closed.
    """

    root_app = _resolve_app_root(app_root)
    prior_roots = _ACTIVE_ROOTS

    if channel_id is None:
        if stack_flavor is not None:
            flavor = _normalize_flavor(stack_flavor)
            root = stack_root(flavor, root_app, require_marker=False)
            _apply_roots([root], root_app, prior_roots)
            _set_state(
                app_root=root_app,
                channel_id=None,
                channel_root_value=None,
                stack_flavor=flavor,
                stack_root_value=root,
                roots=[root],
            )
            return [root]
        _apply_roots([], root_app, prior_roots)
        _set_state(
            app_root=None,
            channel_id=None,
            channel_root_value=None,
            stack_flavor=None,
            stack_root_value=None,
            roots=[],
        )
        return []

    channel = _validate_channel_id(channel_id)
    root = channel_root(channel, root_app)
    selected = [root]
    flavor: str | None = None
    overlay: str | None = None
    if stack_flavor is not None:
        flavor = _normalize_flavor(stack_flavor)
        overlay = stack_root(flavor, root_app, require_marker=True, channel_id=channel)
        selected.append(overlay)
    _apply_roots(selected, root_app, prior_roots)
    _set_state(
        app_root=root_app,
        channel_id=channel,
        channel_root_value=root,
        stack_flavor=flavor,
        stack_root_value=overlay,
        roots=selected,
    )
    return list(selected)


def activate_stack_overlay(
    stack_flavor: str,
    app_root: str | os.PathLike | None = None,
) -> str:
    """Place one TensorRT stack overlay after the active channel root.

    Used by the deferred ``--preflight auto`` flavor picker: the channel root
    stays at ``sys.path[0]`` and the newly chosen stack root becomes
    ``sys.path[1]`` while any previous/other stack root is removed.  A stack
    marker is validated when present; a marker-less legacy vendor directory is
    accepted so pre-manifest installs keep working.
    """

    _require_active_channel()
    flavor = _normalize_flavor(stack_flavor)
    root_app = _resolve_app_root(app_root if app_root is not None else _ACTIVE_APP_ROOT)
    if _ACTIVE_APP_ROOT is not None and _path_key(root_app) != _path_key(_ACTIVE_APP_ROOT):
        raise RuntimeRootError(
            f"active runtime channel {_ACTIVE_CHANNEL_ID!r} belongs to {_ACTIVE_APP_ROOT!r}, "
            f"not {root_app!r}"
        )
    overlay = stack_root(
        flavor,
        root_app,
        require_marker=False,
        channel_id=_ACTIVE_CHANNEL_ID,
    )
    assert _ACTIVE_CHANNEL_ROOT is not None
    selected = [_ACTIVE_CHANNEL_ROOT, overlay]
    _apply_roots(selected, root_app, _ACTIVE_ROOTS)
    _set_state(
        app_root=root_app,
        channel_id=_ACTIVE_CHANNEL_ID,
        channel_root_value=_ACTIVE_CHANNEL_ROOT,
        stack_flavor=flavor,
        stack_root_value=overlay,
        roots=selected,
    )
    return overlay


def ensure_active_roots_on_path() -> list[str]:
    """Re-apply the recorded active roots without re-validating the filesystem.

    Safe idempotent helper for ``BackendDetect`` so imports always see the
    recorded channel-then-stack order even if other code edited ``sys.path``.
    """

    if not _ACTIVE_ROOTS:
        return []
    root_app = _ACTIVE_APP_ROOT or _resolve_app_root(None)
    selected = list(_ACTIVE_ROOTS)
    _apply_roots(selected, root_app, ())
    return selected


def _require_active_channel() -> str:
    if _ACTIVE_CHANNEL_ID is None or _ACTIVE_CHANNEL_ROOT is None:
        raise RuntimeRootError("no active runtime channel; call activate_roots(channel_id) first")
    return _ACTIVE_CHANNEL_ROOT


def active_roots() -> list[str]:
    """Selected roots in search order (``[channel, stack?]``); empty when legacy."""

    return list(_ACTIVE_ROOTS)


def active_channel_id() -> str | None:
    return _ACTIVE_CHANNEL_ID


def active_channel_root() -> str | None:
    return _ACTIVE_CHANNEL_ROOT


def active_stack_flavor() -> str | None:
    return _ACTIVE_STACK_FLAVOR


def active_stack_root() -> str | None:
    return _ACTIVE_STACK_ROOT


def active_app_root() -> str | None:
    return _ACTIVE_APP_ROOT


def active_state() -> dict[str, Any]:
    """Snapshot of the recorded process runtime-root state."""

    return {
        "app_root": _ACTIVE_APP_ROOT,
        "channel_id": _ACTIVE_CHANNEL_ID,
        "channel_root": _ACTIVE_CHANNEL_ROOT,
        "stack_flavor": _ACTIVE_STACK_FLAVOR,
        "stack_root": _ACTIVE_STACK_ROOT,
        "roots": list(_ACTIVE_ROOTS),
    }


def reset_active_roots() -> None:
    """Clear recorded active state and DLL tracking (test isolation helper)."""

    _set_state(
        app_root=None,
        channel_id=None,
        channel_root_value=None,
        stack_flavor=None,
        stack_root_value=None,
        roots=[],
    )
    _DLL_DIRECTORY_HANDLES.clear()
    _DLL_DIRECTORY_KEYS.clear()


__all__ = [
    "MARKER_NAME",
    "MARKER_SCHEMA",
    "STACK_IDS",
    "STACK_VENDOR_DIR_NAMES",
    "RuntimeRootError",
    "activate_roots",
    "activate_stack_overlay",
    "active_app_root",
    "active_channel_id",
    "active_channel_root",
    "active_roots",
    "active_stack_flavor",
    "active_stack_root",
    "active_state",
    "channel_root",
    "ensure_active_roots_on_path",
    "reset_active_roots",
    "stack_root",
]
