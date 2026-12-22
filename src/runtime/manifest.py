"""Parse, validate and digest the RVE runtime manifest (schema 1).

The module is pure data handling: standard library only, no Qt, no subprocess and no
network.  Validation is deliberately fail-closed: unknown keys, wrong types, unsafe
paths, missing declared lock files, duplicate ids and a stack that requires an unknown
channel all raise :class:`ManifestError`.

Path resolution
---------------
A manifest normally lives at ``<app-root>/runtime/manifest.json`` and its lock paths
are written as ``runtime/locks/<channel-id>/<target>.txt`` relative to ``<app-root>``.
For that layout the manifest root is the directory *containing* ``runtime/``.  A
manifest placed directly in some other directory treats that directory as its root, so
temporary test trees can use either layout.  Lock paths must stay inside this root;
absolute paths, ``..``, backslashes, ``~`` and symlinks are rejected.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

SCHEMA_VERSION = 1

_PLATFORM_ALIASES = {
    "linux": "linux",
    "win32": "win32",
    "windows": "win32",
    "darwin": "darwin",
    "macos": "darwin",
}
_SUPPORTED_PLATFORMS = frozenset({"linux", "win32", "darwin"})
_ARCH_ALIASES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
_SUPPORTED_ARCHES = frozenset({"x86_64", "arm64"})

_KINDS = frozenset({"pytorch", "ncnn"})

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_PYTHON_FULL_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
_PYTHON_MM_RE = re.compile(r"^\d+\.\d+$")
_DRIVER_RE = re.compile(r"^\d+(?:\.\d+)+$")
_VENDOR_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_DIST_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PIN_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9._,-]+\])?=="
    r"[A-Za-z0-9][A-Za-z0-9._+!-]*$"
)
_TARGET_RE = re.compile(r"^([a-z0-9]+)-([a-z0-9_]+)-py(\d+)$")

_TOP_LEVEL_KEYS = frozenset({"schema", "python", "channels", "stacks", "legacy_cleanup"})
_CHANNEL_KEYS = frozenset({
    "id", "kind", "label", "provides", "when", "pins", "index_urls", "locks",
    "verified_size_bytes", "no_deps",
})
_STACK_KEYS = frozenset({
    "id", "label", "requires_channel", "install_dir", "provides", "when", "pins",
    "index_urls", "locks", "no_deps", "verified_size_bytes",
})
_WHEN_REQUIRED_KEYS = frozenset({
    "platforms", "arches", "python", "gpu_vendors", "priority",
})
_WHEN_OPTIONAL_KEYS = frozenset({"min_driver", "min_compute_capability"})
_WHEN_KEYS = _WHEN_REQUIRED_KEYS | _WHEN_OPTIONAL_KEYS


class ManifestError(Exception):
    """Raised when a runtime manifest is missing, malformed or unsafe."""


@dataclass(frozen=True)
class WhenPredicate:
    platforms: tuple[str, ...]
    arches: tuple[str, ...]
    python: str
    gpu_vendors: tuple[str, ...]
    min_driver: str | None
    min_compute_capability: tuple[int, int] | None
    priority: int


@dataclass(frozen=True)
class Channel:
    id: str
    kind: str
    label: str
    provides: tuple[str, ...]
    when: WhenPredicate
    pins: tuple[str, ...]
    index_urls: tuple[str, ...]
    locks: dict[str, str]
    verified_size_bytes: int
    no_deps: bool


@dataclass(frozen=True)
class Stack:
    id: str
    label: str
    requires_channel: str
    install_dir: str
    provides: tuple[str, ...]
    when: WhenPredicate
    pins: tuple[str, ...]
    index_urls: tuple[str, ...]
    locks: dict[str, str]
    no_deps: bool
    verified_size_bytes: int


@dataclass(frozen=True)
class RuntimeManifest:
    schema: int
    python: str
    channels: tuple[Channel, ...]
    stacks: tuple[Stack, ...]
    legacy_cleanup: tuple[str, ...]
    #: Directory against which relative lock paths are resolved.  Not manifest data, so
    #: excluded from comparison, repr and the digest.
    root_dir: str = field(default=".", compare=False, repr=False)

    def channel(self, channel_id: str) -> Channel | None:
        for item in self.channels:
            if item.id == channel_id:
                return item
        return None

    def stack(self, stack_id: str) -> Stack | None:
        for item in self.stacks:
            if item.id == stack_id:
                return item
        return None


def normalize_platform(value: object) -> str:
    """Canonical platform token (``windows`` -> ``win32``, unknown stays lowercase)."""

    text = str(value or "").strip().lower()
    return _PLATFORM_ALIASES.get(text, text)


def normalize_arch(value: object) -> str:
    """Canonical arch token (``aarch64``/``arm64`` -> ``arm64``, ``amd64`` -> ``x86_64``)."""

    text = str(value or "").strip().lower()
    return _ARCH_ALIASES.get(text, text)


def resolve_manifest_path(app_root: str | os.PathLike | None = None) -> str:
    """Return the path of ``runtime/manifest.json`` under the app/package root.

    In a frozen PyInstaller build the root is ``sys._MEIPASS``; otherwise it is the
    repository/app root two levels above ``src/runtime/manifest.py``.  Passing
    ``app_root`` makes the lookup explicitly testable without touching the filesystem.
    """

    if app_root is not None:
        root = os.fspath(app_root)
    else:
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            root = os.fspath(meipass)
        else:
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "runtime", "manifest.json")


def _error(where: str, message: str) -> ManifestError:
    return ManifestError(f"{where}: {message}")


def _reject_duplicate_keys(pairs):
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str):
    raise ManifestError(f"invalid JSON constant: {token!r}")


def _require_object(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise _error(where, f"expected object, got {type(value).__name__}")
    return value


def _require_exact_keys(obj: dict, allowed: frozenset[str], required: frozenset[str], where: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise _error(where, f"unknown field(s): {', '.join(unknown)}")
    missing = sorted(required - set(obj))
    if missing:
        raise _error(where, f"missing required field(s): {', '.join(missing)}")


def _require_str(value, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise _error(where, f"expected string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise _error(where, "must be a non-empty string")
    if value != value.strip():
        raise _error(where, "must not have leading or trailing whitespace")
    if any(ord(ch) < 32 for ch in value):
        raise _error(where, "must not contain control characters")
    return value


def _require_int(value, where: str, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _error(where, f"expected integer, got {type(value).__name__}")
    if positive and value <= 0:
        raise _error(where, "must be a positive integer")
    if nonnegative and value < 0:
        raise _error(where, "must be a non-negative integer")
    return value


def _require_bool(value, where: str) -> bool:
    if not isinstance(value, bool):
        raise _error(where, f"expected boolean, got {type(value).__name__}")
    return value


def _require_list(value, where: str) -> list:
    if not isinstance(value, list):
        raise _error(where, f"expected list, got {type(value).__name__}")
    return value


def _validate_slug(value, where: str) -> str:
    text = _require_str(value, where)
    if not _SLUG_RE.match(text):
        raise _error(where, f"invalid slug {text!r}; expected lowercase letters, digits, '.', '_' or '-'")
    return text


def _validate_pin(value, where: str) -> str:
    text = _require_str(value, where)
    if "://" in text:
        raise _error(where, "direct URLs are not allowed in pins")
    if ";" in text or " " in text or "@" in text:
        raise _error(where, f"pin must be a bare package requirement pinned with '==': {text!r}")
    if not _PIN_RE.match(text):
        raise _error(where, f"requirement must be pinned with '==' (no bare names or wildcards): {text!r}")
    return text


def _validate_pins(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    if not items:
        raise _error(where, "must contain at least one pinned requirement")
    pins: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        pin = _validate_pin(item, f"{where}[{index}]")
        if pin in seen:
            raise _error(where, f"duplicate pin: {pin!r}")
        seen.add(pin)
        pins.append(pin)
    return tuple(pins)


def _validate_index_url(value, where: str) -> str:
    text = _require_str(value, where)
    if any(ch.isspace() for ch in text):
        raise _error(where, "URL must not contain whitespace")
    if not text.lower().startswith("https://"):
        raise _error(where, f"index URL must use https://: {text!r}")
    from urllib.parse import urlsplit

    parsed = urlsplit(text)
    if parsed.scheme != "https" or not parsed.netloc:
        raise _error(where, f"invalid https URL: {text!r}")
    return text


def _validate_index_urls(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    urls: list[str] = []
    for index, item in enumerate(items):
        urls.append(_validate_index_url(item, f"{where}[{index}]"))
    return tuple(urls)


def _validate_provides(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    if not items:
        raise _error(where, "must contain at least one backend token")
    provides: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        token = _require_str(item, f"{where}[{index}]")
        if token in seen:
            raise _error(where, f"duplicate backend token: {token!r}")
        seen.add(token)
        provides.append(token)
    return tuple(provides)


def _validate_target(value, where: str) -> str:
    text = _require_str(value, where)
    match = _TARGET_RE.match(text)
    if not match:
        raise _error(where, f"invalid lock target {text!r}; expected 'platform-arch-pyNNN'")
    platform_raw, arch_raw, py_digits = match.groups()
    platform = normalize_platform(platform_raw)
    arch = normalize_arch(arch_raw)
    if platform not in _SUPPORTED_PLATFORMS:
        raise _error(where, f"unsupported platform in lock target: {platform_raw!r}")
    if arch not in _SUPPORTED_ARCHES:
        raise _error(where, f"unsupported arch in lock target: {arch_raw!r}")
    if len(py_digits) < 2 or int(py_digits) <= 0:
        raise _error(where, f"invalid Python version in lock target: {text!r}")
    return text


def _validate_relative_path(value, where: str, *, base_dir: str, required_prefix: str | None = None) -> str:
    """Validate one manifest-declared relative path and keep it inside ``base_dir``."""

    text = _require_str(value, where)
    if "\\" in text:
        raise _error(where, "backslashes are not allowed in manifest paths")
    if "\x00" in text:
        raise _error(where, "NUL bytes are not allowed in manifest paths")
    if text.startswith("/") or text.startswith("~"):
        raise _error(where, f"path must be relative: {text!r}")
    if re.match(r"^[A-Za-z]:", text):
        raise _error(where, f"drive-qualified paths are not allowed: {text!r}")
    parts = text.split("/")
    if any(part == "" for part in parts):
        raise _error(where, f"path must be normalized (no duplicate/trailing slash): {text!r}")
    if any(part in (".", "..") for part in parts):
        raise _error(where, f"path traversal segments are not allowed: {text!r}")
    if text != "/".join(parts):
        raise _error(where, f"unsafe relative path: {text!r}")
    if required_prefix is not None:
        if len(parts) < 2 or parts[0] != required_prefix:
            raise _error(where, f"path must be under {required_prefix}/: {text!r}")

    base_abs = os.path.abspath(base_dir)
    joined = os.path.join(base_abs, *parts)
    for index in range(1, len(parts) + 1):
        probe = os.path.join(base_abs, *parts[:index])
        if os.path.islink(probe):
            raise _error(where, f"symlink path component is not allowed: {text!r}")
    base_real = os.path.realpath(base_abs)
    joined_real = os.path.realpath(joined)
    try:
        inside = os.path.commonpath([base_real, joined_real]) == base_real
    except ValueError:
        inside = False
    if not inside:
        raise _error(where, f"path escapes the manifest root: {text!r}")
    return text


def _safe_join_relative(base_dir: str, relative_path: str, where: str = "path") -> str:
    """Resolve and re-validate a manifest relative path (used again by the selector)."""

    normalized = _validate_relative_path(relative_path, where, base_dir=base_dir)
    return os.path.join(os.path.abspath(base_dir), *normalized.split("/"))


def _validate_locks(value, where: str, *, base_dir: str) -> dict[str, str]:
    raw = _require_object(value, where)
    locks: dict[str, str] = {}
    for target, rel_path in raw.items():
        if not isinstance(target, str):
            raise _error(where, "lock target keys must be strings")
        _validate_target(target, f"{where} key {target!r}")
        path_where = f"{where}[{target!r}]"
        normalized = _validate_relative_path(rel_path, path_where, base_dir=base_dir)
        full = os.path.join(os.path.abspath(base_dir), *normalized.split("/"))
        if not os.path.exists(full):
            raise _error(path_where, f"declared lock file does not exist: {normalized}")
        if not os.path.isfile(full):
            raise _error(path_where, f"declared lock path is not a regular file: {normalized}")
        locks[target] = normalized
    return locks


def _validate_platforms(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    if not items:
        raise _error(where, "must contain at least one platform")
    result: list[str] = []
    for index, item in enumerate(items):
        text = _require_str(item, f"{where}[{index}]")
        lowered = text.lower()
        if text != lowered:
            raise _error(f"{where}[{index}]", "platform must be lowercase")
        canonical = normalize_platform(text)
        if canonical not in _SUPPORTED_PLATFORMS:
            raise _error(f"{where}[{index}]", f"unsupported platform: {text!r}")
        if canonical in result:
            raise _error(where, f"duplicate platform: {canonical!r}")
        result.append(canonical)
    return tuple(result)


def _validate_arches(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    if not items:
        raise _error(where, "must contain at least one arch")
    result: list[str] = []
    for index, item in enumerate(items):
        text = _require_str(item, f"{where}[{index}]")
        lowered = text.lower()
        if text != lowered:
            raise _error(f"{where}[{index}]", "arch must be lowercase")
        canonical = normalize_arch(text)
        if canonical not in _SUPPORTED_ARCHES:
            raise _error(f"{where}[{index}]", f"unsupported arch: {text!r}")
        if canonical in result:
            raise _error(where, f"duplicate arch: {canonical!r}")
        result.append(canonical)
    return tuple(result)


def _validate_vendors(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    vendors: list[str] = []
    for index, item in enumerate(items):
        text = _require_str(item, f"{where}[{index}]")
        if text != text.lower():
            raise _error(f"{where}[{index}]", "GPU vendor must be lowercase")
        if not _VENDOR_RE.match(text):
            raise _error(f"{where}[{index}]", f"invalid GPU vendor token: {text!r}")
        if text in vendors:
            raise _error(where, f"duplicate GPU vendor: {text!r}")
        vendors.append(text)
    if "cpu" in vendors and len(vendors) > 1:
        raise _error(where, "'cpu' cannot be combined with GPU vendors")
    return tuple(vendors)


def _parse_when(value, where: str) -> WhenPredicate:
    raw = _require_object(value, where)
    _require_exact_keys(raw, _WHEN_KEYS, _WHEN_REQUIRED_KEYS, where)
    platforms = _validate_platforms(raw["platforms"], f"{where}.platforms")
    arches = _validate_arches(raw["arches"], f"{where}.arches")
    python = _require_str(raw["python"], f"{where}.python")
    if not _PYTHON_MM_RE.match(python):
        raise _error(f"{where}.python", f"expected major.minor version, got {python!r}")
    vendors = _validate_vendors(raw["gpu_vendors"], f"{where}.gpu_vendors")
    priority = _require_int(raw["priority"], f"{where}.priority")

    min_driver = raw.get("min_driver")
    if min_driver is not None:
        min_driver = _require_str(min_driver, f"{where}.min_driver")
        if not _DRIVER_RE.match(min_driver):
            raise _error(f"{where}.min_driver", f"expected numeric dotted version, got {min_driver!r}")

    min_cc = raw.get("min_compute_capability")
    if min_cc is not None:
        if not isinstance(min_cc, (list, tuple)) or len(min_cc) != 2:
            raise _error(f"{where}.min_compute_capability", "expected [major, minor]")
        major = _require_int(min_cc[0], f"{where}.min_compute_capability[0]", nonnegative=True)
        minor = _require_int(min_cc[1], f"{where}.min_compute_capability[1]", nonnegative=True)
        min_cc = (major, minor)

    return WhenPredicate(
        platforms=platforms,
        arches=arches,
        python=python,
        gpu_vendors=vendors,
        min_driver=min_driver,
        min_compute_capability=min_cc,
        priority=priority,
    )


def _parse_channel(value, where: str, *, base_dir: str) -> Channel:
    raw = _require_object(value, where)
    _require_exact_keys(raw, _CHANNEL_KEYS, _CHANNEL_KEYS, where)
    channel_id = _validate_slug(raw["id"], f"{where}.id")
    kind = _require_str(raw["kind"], f"{where}.kind")
    if kind not in _KINDS:
        raise _error(f"{where}.kind", f"unsupported channel kind {kind!r}; expected one of {sorted(_KINDS)}")
    label = _require_str(raw["label"], f"{where}.label")
    provides = _validate_provides(raw["provides"], f"{where}.provides")
    when = _parse_when(raw["when"], f"{where}.when")
    pins = _validate_pins(raw["pins"], f"{where}.pins")
    index_urls = _validate_index_urls(raw["index_urls"], f"{where}.index_urls")
    locks = _validate_locks(raw["locks"], f"{where}.locks", base_dir=base_dir)
    size = _require_int(raw["verified_size_bytes"], f"{where}.verified_size_bytes", positive=True)
    no_deps = _require_bool(raw["no_deps"], f"{where}.no_deps")
    return Channel(
        id=channel_id,
        kind=kind,
        label=label,
        provides=provides,
        when=when,
        pins=pins,
        index_urls=index_urls,
        locks=locks,
        verified_size_bytes=size,
        no_deps=no_deps,
    )


def _parse_stack(value, where: str, *, base_dir: str, channel_ids: set[str]) -> Stack:
    raw = _require_object(value, where)
    _require_exact_keys(raw, _STACK_KEYS, _STACK_KEYS, where)
    stack_id = _validate_slug(raw["id"], f"{where}.id")
    label = _require_str(raw["label"], f"{where}.label")
    requires_channel = _validate_slug(raw["requires_channel"], f"{where}.requires_channel")
    if requires_channel not in channel_ids:
        raise _error(f"{where}.requires_channel", f"unknown channel id: {requires_channel!r}")
    install_dir = _validate_relative_path(
        raw["install_dir"], f"{where}.install_dir", base_dir=base_dir, required_prefix="vendor"
    )
    provides = _validate_provides(raw["provides"], f"{where}.provides")
    when = _parse_when(raw["when"], f"{where}.when")
    pins = _validate_pins(raw["pins"], f"{where}.pins")
    index_urls = _validate_index_urls(raw["index_urls"], f"{where}.index_urls")
    locks = _validate_locks(raw["locks"], f"{where}.locks", base_dir=base_dir)
    size = _require_int(raw["verified_size_bytes"], f"{where}.verified_size_bytes", positive=True)
    no_deps = _require_bool(raw["no_deps"], f"{where}.no_deps")
    return Stack(
        id=stack_id,
        label=label,
        requires_channel=requires_channel,
        install_dir=install_dir,
        provides=provides,
        when=when,
        pins=pins,
        index_urls=index_urls,
        locks=locks,
        no_deps=no_deps,
        verified_size_bytes=size,
    )


def _validate_legacy_cleanup(value, where: str) -> tuple[str, ...]:
    items = _require_list(value, where)
    names: list[str] = []
    for index, item in enumerate(items):
        text = _require_str(item, f"{where}[{index}]")
        if not _DIST_NAME_RE.match(text):
            raise _error(f"{where}[{index}]", f"invalid distribution name: {text!r}")
        names.append(text)
    return tuple(names)


def _validate_manifest_data(data, *, base_dir: str) -> RuntimeManifest:
    raw = _require_object(data, "manifest")
    _require_exact_keys(raw, _TOP_LEVEL_KEYS, _TOP_LEVEL_KEYS, "manifest")

    schema = raw["schema"]
    if isinstance(schema, bool) or not isinstance(schema, int) or schema != SCHEMA_VERSION:
        raise _error("manifest.schema", f"unsupported schema {schema!r}; expected {SCHEMA_VERSION}")

    python = _require_str(raw["python"], "manifest.python")
    if not _PYTHON_FULL_RE.match(python):
        raise _error("manifest.python", f"invalid Python version {python!r}")

    raw_channels = _require_list(raw["channels"], "manifest.channels")
    raw_stacks = _require_list(raw["stacks"], "manifest.stacks")
    legacy_cleanup = _validate_legacy_cleanup(raw["legacy_cleanup"], "manifest.legacy_cleanup")

    channels: list[Channel] = []
    channel_ids: set[str] = set()
    all_ids: set[str] = set()
    for index, item in enumerate(raw_channels):
        channel = _parse_channel(item, f"manifest.channels[{index}]", base_dir=base_dir)
        if channel.id in channel_ids:
            raise _error("manifest.channels", f"duplicate channel id: {channel.id!r}")
        if channel.id in all_ids:
            raise _error("manifest.channels", f"duplicate id across channels/stacks: {channel.id!r}")
        channel_ids.add(channel.id)
        all_ids.add(channel.id)
        channels.append(channel)

    stacks: list[Stack] = []
    stack_ids: set[str] = set()
    for index, item in enumerate(raw_stacks):
        stack = _parse_stack(
            item, f"manifest.stacks[{index}]", base_dir=base_dir, channel_ids=channel_ids
        )
        if stack.id in stack_ids:
            raise _error("manifest.stacks", f"duplicate stack id: {stack.id!r}")
        if stack.id in all_ids:
            raise _error("manifest.stacks", f"duplicate id across channels/stacks: {stack.id!r}")
        stack_ids.add(stack.id)
        all_ids.add(stack.id)
        stacks.append(stack)

    return RuntimeManifest(
        schema=SCHEMA_VERSION,
        python=python,
        channels=tuple(channels),
        stacks=tuple(stacks),
        legacy_cleanup=legacy_cleanup,
        root_dir=os.path.abspath(base_dir),
    )


def _manifest_root_for(manifest_path: str) -> str:
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    if os.path.basename(manifest_dir) == "runtime":
        return os.path.dirname(manifest_dir)
    return manifest_dir


def load_manifest(path: str | None = None) -> RuntimeManifest:
    """Load and validate a runtime manifest from ``path`` (or the packaged default)."""

    resolved = resolve_manifest_path() if path is None else os.fspath(path)
    if not isinstance(resolved, str) or not resolved:
        raise ManifestError("manifest path must be a non-empty string")
    abs_path = os.path.abspath(resolved)
    if not os.path.isfile(abs_path):
        raise ManifestError(f"manifest not found: {resolved}")
    try:
        with open(abs_path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {resolved}: {exc}") from exc
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except ManifestError:
        raise
    except (ValueError, TypeError) as exc:
        raise ManifestError(f"invalid JSON in manifest {resolved}: {exc}") from exc

    base_dir = _manifest_root_for(abs_path)
    return _validate_manifest_data(data, base_dir=base_dir)


def _when_to_dict(when: WhenPredicate) -> dict:
    return {
        "platforms": list(when.platforms),
        "arches": list(when.arches),
        "python": when.python,
        "gpu_vendors": list(when.gpu_vendors),
        "min_driver": when.min_driver,
        "min_compute_capability": (
            list(when.min_compute_capability) if when.min_compute_capability is not None else None
        ),
        "priority": when.priority,
    }


def _manifest_to_dict(manifest: RuntimeManifest) -> dict:
    return {
        "schema": manifest.schema,
        "python": manifest.python,
        "channels": [
            {
                "id": channel.id,
                "kind": channel.kind,
                "label": channel.label,
                "provides": list(channel.provides),
                "when": _when_to_dict(channel.when),
                "pins": list(channel.pins),
                "index_urls": list(channel.index_urls),
                "locks": dict(channel.locks),
                "verified_size_bytes": channel.verified_size_bytes,
                "no_deps": channel.no_deps,
            }
            for channel in manifest.channels
        ],
        "stacks": [
            {
                "id": stack.id,
                "label": stack.label,
                "requires_channel": stack.requires_channel,
                "install_dir": stack.install_dir,
                "provides": list(stack.provides),
                "when": _when_to_dict(stack.when),
                "pins": list(stack.pins),
                "index_urls": list(stack.index_urls),
                "locks": dict(stack.locks),
                "no_deps": stack.no_deps,
                "verified_size_bytes": stack.verified_size_bytes,
            }
            for stack in manifest.stacks
        ],
        "legacy_cleanup": list(manifest.legacy_cleanup),
    }


def manifest_digest(manifest: RuntimeManifest) -> str:
    """Stable SHA-256 hex digest of the manifest data (canonical JSON, sorted keys).

    The manifest's filesystem location (``root_dir``) is not data and is excluded, so
    the same manifest content copied to another directory keeps the same digest.
    """

    if not isinstance(manifest, RuntimeManifest):
        raise TypeError(f"manifest_digest expects RuntimeManifest, got {type(manifest).__name__}")
    canonical = json.dumps(
        _manifest_to_dict(manifest),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
