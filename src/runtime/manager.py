"""Transactional runtime manager for RVE manifest-backed Python runtimes.

The manager owns every Python package mutation.  Channel roots live under
``<app_root>/runtimes/<channel-id>/`` and stack overlays under the manifest's
``vendor/<stack-dir>/`` directory; every install is staged in a sibling staging
directory, verified in a subprocess with the staging root first on ``sys.path``,
marked with a ``runtime.json`` provenance record and only then swapped into place
with rollback protection for an existing root.  Removal deletes one validated root
and never runs the package remover against shared site-packages.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import json
import os
import platform as _platform
import re
import shutil
import stat
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

try:  # POSIX advisory file locking
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:  # Windows byte-range file locking
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

from .manifest import (
    Channel,
    ManifestError,
    RuntimeManifest,
    Stack,
    load_manifest,
    manifest_digest,
    normalize_arch,
    normalize_platform,
)
from .runner import (
    CommandResult,
    RuntimeEvent,
    STAGE_CANCELLED,
    STAGE_DONE,
    STAGE_FAILED,
    STAGE_PREPARING,
    STAGE_VERIFYING,
    SubprocessRunner,
    classify_failure,
    run_with_hash_retry,
)
from .verify import (
    VerifyResult,
    canonicalize_name,
    critical_modules_for_entry,
    is_within_root,
    verify_staging_root,
)

MARKER_NAME = "runtime.json"
MARKER_SCHEMA = 1
PYPI_INDEX_URL = "https://pypi.org/simple"
RUNTIME_LOCK_FILENAME = ".runtime.lock"
DEFAULT_LOCK_TIMEOUT = 30.0
_LOCK_POLL_INTERVAL = 0.05

ALLOWED_SOURCE_DISTRIBUTIONS = frozenset({
    "tensorrt",
    "tensorrt-cu13",
    "tensorrt-rtx",
    "tensorrt-rtx-cu13",
})

ERROR_KINDS = frozenset({
    "network",
    "hash_mismatch",
    "unsupported_gpu",
    "disk_space",
    "installation_error",
    "cancelled",
})

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TARGET_RE = re.compile(r"^[a-z0-9]+-[a-z0-9_]+-py\d+$")
_DIST_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_LOCK_HEADER_PREFIX = "# source-distributions:"
_LOCK_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9._,-]+\])?)==(?P<version>[^\s;]+)"
    r"\s+(?P<hashes>--hash=sha256:[0-9a-fA-F]{64}(?:\s+--hash=sha256:[0-9a-fA-F]{64})*)$"
)


class _OperationError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = _normalize_error_kind(kind)
        self.message = message


class _MarkerError(Exception):
    pass


class _PathError(Exception):
    pass


def _normalize_error_kind(kind: object) -> str:
    text = str(kind or "").strip()
    return text if text in ERROR_KINDS else "installation_error"


def _canonical_name(name: object) -> str:
    text = str(name or "").strip()
    if not text or not _DIST_NAME_RE.match(text.lower()):
        raise _OperationError("installation_error", f"invalid distribution name: {name!r}")
    return re.sub(r"[-_.]+", "-", text).lower()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# Public data model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeAction:
    """Structured result of a runtime mutation."""

    ok: bool
    error_kind: str = ""
    message: str = ""


@dataclass(frozen=True)
class LockedPackage:
    """One hashed lock requirement recorded in a runtime marker."""

    name: str
    version: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version, "sha256": self.sha256}


@dataclass(frozen=True)
class RuntimeMarker:
    """Validated ``runtime.json`` provenance marker."""

    schema: int
    kind: str
    id: str
    manifest_digest: str
    lock_target: str
    lock_path: str
    lock_sha256: str
    packages: tuple[LockedPackage, ...]
    installed_at: str
    source_distributions: tuple[str, ...]
    verified: bool = True
    requires_channel: str | None = None
    install_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema": self.schema,
            "kind": self.kind,
            "id": self.id,
            "manifest_digest": self.manifest_digest,
            "lock_target": self.lock_target,
            "lock_path": self.lock_path,
            "lock_sha256": self.lock_sha256,
            "packages": [package.to_dict() for package in self.packages],
            "installed_at": self.installed_at,
            "source_distributions": list(self.source_distributions),
            "verified": self.verified,
        }
        if self.kind == "stack":
            data["requires_channel"] = self.requires_channel
            data["install_dir"] = self.install_dir
        return data


@dataclass(frozen=True)
class InstalledChannel:
    """A structurally valid installed channel root."""

    id: str
    root: str
    marker_path: str
    marker: RuntimeMarker
    matches_manifest: bool

    @property
    def manifest_digest(self) -> str:
        return self.marker.manifest_digest

    @property
    def lock_target(self) -> str:
        return self.marker.lock_target

    @property
    def lock_path(self) -> str:
        return self.marker.lock_path

    @property
    def lock_sha256(self) -> str:
        return self.marker.lock_sha256

    @property
    def packages(self) -> tuple[LockedPackage, ...]:
        return self.marker.packages

    @property
    def installed_at(self) -> str:
        return self.marker.installed_at

    @property
    def source_distributions(self) -> tuple[str, ...]:
        return self.marker.source_distributions

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "root": self.root,
            "marker_path": self.marker_path,
            "matches_manifest": self.matches_manifest,
            "marker": self.marker.to_dict(),
        }


@dataclass(frozen=True)
class InstalledStack:
    """A structurally valid installed stack overlay root."""

    id: str
    root: str
    marker_path: str
    marker: RuntimeMarker
    matches_manifest: bool

    @property
    def manifest_digest(self) -> str:
        return self.marker.manifest_digest

    @property
    def lock_target(self) -> str:
        return self.marker.lock_target

    @property
    def lock_path(self) -> str:
        return self.marker.lock_path

    @property
    def lock_sha256(self) -> str:
        return self.marker.lock_sha256

    @property
    def packages(self) -> tuple[LockedPackage, ...]:
        return self.marker.packages

    @property
    def installed_at(self) -> str:
        return self.marker.installed_at

    @property
    def source_distributions(self) -> tuple[str, ...]:
        return self.marker.source_distributions

    @property
    def requires_channel(self) -> str:
        return self.marker.requires_channel or ""

    @property
    def install_dir(self) -> str:
        return self.marker.install_dir or ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "root": self.root,
            "marker_path": self.marker_path,
            "matches_manifest": self.matches_manifest,
            "marker": self.marker.to_dict(),
        }


@dataclass(frozen=True)
class LegacyInstall:
    """A runtime-related distribution found in the embedded interpreter site-packages."""

    name: str
    version: str
    path: str
    in_legacy_cleanup: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "path": self.path,
            "in_legacy_cleanup": self.in_legacy_cleanup,
        }


@dataclass(frozen=True)
class RuntimeStatus:
    """Complete runtime state read from markers and legacy site-packages."""

    app_root: str
    runtimes_dir: str
    vendor_dir: str
    site_packages_dir: str
    manifest_digest: str
    installed_channels: tuple[InstalledChannel, ...] = ()
    installed_stacks: tuple[InstalledStack, ...] = ()
    legacy_installs: tuple[LegacyInstall, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def channel_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.installed_channels)

    @property
    def stack_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.installed_stacks)

    def channel(self, channel_id: str) -> InstalledChannel | None:
        for item in self.installed_channels:
            if item.id == channel_id:
                return item
        return None

    def stack(self, stack_id: str) -> InstalledStack | None:
        for item in self.installed_stacks:
            if item.id == stack_id:
                return item
        return None

    def is_channel_installed(self, channel_id: str) -> bool:
        return self.channel(channel_id) is not None

    def is_stack_installed(self, stack_id: str) -> bool:
        return self.stack(stack_id) is not None

    @property
    def has_legacy_installs(self) -> bool:
        return any(item.in_legacy_cleanup for item in self.legacy_installs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_root": self.app_root,
            "runtimes_dir": self.runtimes_dir,
            "vendor_dir": self.vendor_dir,
            "site_packages_dir": self.site_packages_dir,
            "manifest_digest": self.manifest_digest,
            "installed_channels": [item.to_dict() for item in self.installed_channels],
            "installed_stacks": [item.to_dict() for item in self.installed_stacks],
            "legacy_installs": [item.to_dict() for item in self.legacy_installs],
            "problems": list(self.problems),
        }


# --------------------------------------------------------------------------------------
# Lock and path helpers
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _LockInfo:
    target: str
    path: str
    sha256: str
    packages: tuple[LockedPackage, ...]
    source_distributions: tuple[str, ...]


def _validate_relative_path(base_dir: str, relative_path: object) -> str:
    if not isinstance(relative_path, str) or not relative_path:
        raise _PathError("path must be a non-empty relative string")
    if relative_path != relative_path.strip():
        raise _PathError(f"path has surrounding whitespace: {relative_path!r}")
    if "\\" in relative_path or "\x00" in relative_path:
        raise _PathError(f"unsafe characters in path: {relative_path!r}")
    if relative_path.startswith("/") or relative_path.startswith("~"):
        raise _PathError(f"path must be relative: {relative_path!r}")
    if re.match(r"^[A-Za-z]:", relative_path):
        raise _PathError(f"drive-qualified path refused: {relative_path!r}")
    parts = relative_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise _PathError(f"path traversal/empty segment refused: {relative_path!r}")
    base_abs = os.path.abspath(base_dir)
    for index in range(1, len(parts) + 1):
        probe = os.path.join(base_abs, *parts[:index])
        if os.path.islink(probe):
            raise _PathError(f"symlink path component refused: {relative_path!r}")
    full = os.path.join(base_abs, *parts)
    base_real = os.path.realpath(base_abs)
    full_real = os.path.realpath(full)
    try:
        inside = os.path.commonpath([base_real, full_real]) == base_real
    except ValueError:
        inside = False
    if not inside:
        raise _PathError(f"path escapes its root: {relative_path!r}")
    return full


def parse_source_distributions_header(text: str, *, source: str = "<lock>") -> tuple[str, ...]:
    """Parse the mandatory ``# source-distributions:`` lock header.

    Only the four allowlisted NVIDIA TensorRT source-only distributions are accepted;
    every lock must declare the header (``none`` or canonical allowlisted names).
    """

    found: list[tuple[int, str]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith(_LOCK_HEADER_PREFIX):
            found.append((line_number, stripped))
    if not found:
        raise _OperationError(
            "installation_error", f"{source}: missing required '{_LOCK_HEADER_PREFIX}' header line"
        )
    if len(found) > 1:
        lines = ", ".join(str(number) for number, _ in found)
        raise _OperationError(
            "installation_error", f"{source}: duplicate '{_LOCK_HEADER_PREFIX}' header lines ({lines})"
        )
    line_number, line = found[0]
    value = line[len(_LOCK_HEADER_PREFIX):].strip()
    if not value:
        raise _OperationError("installation_error", f"{source}:{line_number}: empty source-distributions header")
    if value == "none":
        return ()
    declared: list[str] = []
    for token in (part.strip() for part in value.split(",")):
        if not token:
            raise _OperationError(
                "installation_error", f"{source}:{line_number}: malformed source-distributions list"
            )
        canonical = canonicalize_name(token)
        if token != canonical:
            raise _OperationError(
                "installation_error",
                f"{source}:{line_number}: source distribution name must be canonical: {token!r}",
            )
        if canonical not in ALLOWED_SOURCE_DISTRIBUTIONS:
            raise _OperationError(
                "installation_error",
                f"{source}:{line_number}: source distribution {canonical!r} is outside the allowlist",
            )
        if canonical in declared:
            raise _OperationError(
                "installation_error",
                f"{source}:{line_number}: duplicate source distribution {canonical!r}",
            )
        declared.append(canonical)
    return tuple(sorted(declared))


def parse_lock_text(text: str, *, source: str = "<lock>") -> tuple[tuple[LockedPackage, ...], tuple[str, ...]]:
    """Parse one committed lock into hashed packages and declared source distributions."""

    if not isinstance(text, str):
        raise _OperationError("installation_error", f"{source}: lock content must be text")
    sources = parse_source_distributions_header(text, source=source)
    packages: list[LockedPackage] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LOCK_REQUIREMENT_RE.match(stripped)
        if not match:
            raise _OperationError(
                "installation_error",
                f"{source}:{line_number}: malformed or unhashed lock requirement: {stripped[:120]}",
            )
        raw_name = match.group("name")
        if "[" in raw_name:
            raw_name = raw_name.split("[", 1)[0]
        try:
            name = _canonical_name(raw_name)
        except _OperationError as exc:
            raise _OperationError("installation_error", f"{source}:{line_number}: {exc.message}") from exc
        version = match.group("version")
        hashes = re.findall(r"--hash=sha256:([0-9a-fA-F]{64})", match.group("hashes"))
        if not hashes:
            raise _OperationError("installation_error", f"{source}:{line_number}: requirement has no sha256 hash")
        sha256 = hashes[0].lower()
        if name in seen:
            raise _OperationError(
                "installation_error", f"{source}:{line_number}: duplicate requirement {name!r}"
            )
        seen.add(name)
        packages.append(LockedPackage(name=name, version=version, sha256=sha256))
    if not packages:
        raise _OperationError("installation_error", f"{source}: lock has no requirements")
    packages.sort(key=lambda item: item.name)
    return tuple(packages), sources


def build_pip_install_argv(
    python_executable: str | os.PathLike,
    *,
    lock_path: str | os.PathLike,
    target_dir: str | os.PathLike,
    cache_dir: str | os.PathLike,
    index_urls: Sequence[str] = (),
    source_distributions: Sequence[str] = (),
) -> tuple[str, ...]:
    """Build the isolated, hashed, lock-driven install command line."""

    argv: list[str] = [
        os.fspath(python_executable),
        "-m",
        "pip",
        "install",
        "--isolated",
        "--no-deps",
        "--require-hashes",
        "--only-binary=:all:",
        "--disable-pip-version-check",
        "--progress-bar",
        "raw",
        "--no-warn-script-location",
        "--target",
        os.fspath(target_dir),
        "--cache-dir",
        os.fspath(cache_dir),
    ]
    # Default PyPI is always the primary index; manifest index_urls are additive
    # extras (matching the lock builder). Dedupe PyPI and repeated extras.
    primary = PYPI_INDEX_URL
    argv.extend(["--index-url", primary])

    def _index_key(url: str) -> str:
        return url.strip().rstrip("/").lower()

    seen = {_index_key(primary)}
    for raw_url in index_urls:
        url = str(raw_url)
        if not url:
            continue
        key = _index_key(url)
        if key in seen:
            continue
        seen.add(key)
        argv.extend(["--extra-index-url", url])
    declared_sources = sorted({canonicalize_name(name) for name in source_distributions})
    for name in declared_sources:
        if name not in ALLOWED_SOURCE_DISTRIBUTIONS:
            raise _OperationError(
                "installation_error", f"source distribution {name!r} is not in the allowed set"
            )
        argv.append(f"--no-binary={name}")
    if declared_sources:
        argv.append("--no-build-isolation")
    argv.extend(["-r", os.fspath(lock_path)])
    return tuple(argv)


def _lock_targets_for_host(manifest: RuntimeManifest, platform_token: str, arch_token: str) -> tuple[str, ...]:
    platform_norm = normalize_platform(platform_token)
    arch_norm = normalize_arch(arch_token)
    py_parts = str(manifest.python).split(".")
    if len(py_parts) < 2 or not py_parts[0].isdigit() or not py_parts[1].isdigit():
        return ()
    suffix = f"py{int(py_parts[0])}{int(py_parts[1])}"
    primary = f"{platform_norm}-{arch_norm}-{suffix}"
    candidates = [primary]
    if arch_norm == "x86_64":
        candidates.append(f"{platform_norm}-amd64-{suffix}")
    elif arch_norm == "arm64":
        candidates.append(f"{platform_norm}-aarch64-{suffix}")
    return tuple(candidates)


SHARED_NAMESPACE_ROOTS = frozenset({"cuda", "nvidia"})


def _legacy_module_names(dist_name: str) -> tuple[str, ...]:
    canonical = canonicalize_name(dist_name)
    mapping = {
        "torch-tensorrt": ("torch_tensorrt",),
        "torch-tensorrt-rtx": ("torch_tensorrt",),
        "tensorrt": ("tensorrt",),
        "tensorrt-cu12": ("tensorrt",),
        "tensorrt-cu13": ("tensorrt",),
        "tensorrt-cu12-libs": ("tensorrt_libs",),
        "tensorrt-cu13-libs": ("tensorrt_libs",),
        "tensorrt-cu12-bindings": ("tensorrt_bindings",),
        "tensorrt-cu13-bindings": ("tensorrt_bindings",),
        "tensorrt-rtx": ("tensorrt_rtx",),
        "tensorrt-rtx-cu13": ("tensorrt_rtx",),
        "tensorrt-rtx-cu13-libs": ("tensorrt_rtx_libs",),
        "tensorrt-rtx-cu13-bindings": ("tensorrt_rtx_bindings",),
        "torch": ("torch", "torchgen", "functorch"),
        "torchvision": ("torchvision", "torchvision.libs"),
        "triton": ("triton",),
        "cupy-cuda12x": ("cupy", "cupy_backends", "cupyx"),
        "fastrlock": ("fastrlock",),
        "safetensors": ("safetensors",),
        "einops": ("einops",),
        "sympy": ("sympy", "isympy.py"),
        "mpmath": ("mpmath",),
        "networkx": ("networkx",),
        "jinja2": ("jinja2",),
        "markupsafe": ("markupsafe",),
        "fsspec": ("fsspec",),
        "filelock": ("filelock",),
        "dllist": ("dllist",),
        "cuda-bindings": ("cuda",),
        "cuda-pathfinder": ("cuda",),
        "cuda-toolkit": ("cuda_toolkit",),
        "ncnn": ("ncnn",),
        "rife-ncnn-vulkan-python-tntwise": ("rife_ncnn_vulkan_python",),
        "upscale-ncnn-py": ("upscale_ncnn_py",),
    }
    if canonical in mapping:
        return mapping[canonical]
    if canonical.startswith("nvidia-"):
        return ("nvidia",)
    fallback = canonical.replace("-", "_")
    return (fallback,) if fallback else ()


def _is_lock_contention(exc: OSError) -> bool:
    if isinstance(exc, BlockingIOError):
        return True
    if getattr(exc, "errno", None) in {
        errno.EACCES,
        errno.EAGAIN,
        errno.EDEADLK,
        errno.EWOULDBLOCK,
    }:
        return True
    return getattr(exc, "winerror", None) in (32, 33, 36)


def _mutation_locked(method: Callable[..., RuntimeAction]) -> Callable[..., RuntimeAction]:
    """Guard a RuntimeManager mutation with the reentrant cross-process lock."""

    @functools.wraps(method)
    def wrapper(self: "RuntimeManager", *args: Any, **kwargs: Any) -> RuntimeAction:
        try:
            self._acquire_mutation_lock()
        except _OperationError as exc:
            return RuntimeAction(False, _normalize_error_kind(exc.kind), exc.message)
        try:
            return method(self, *args, **kwargs)
        finally:
            self._release_mutation_lock()

    return wrapper


class RuntimeManager:
    """Manifest-driven transactional manager for runtime channels and stacks."""

    def __init__(
        self,
        app_root: str | os.PathLike | None = None,
        *,
        manifest_path: str | os.PathLike | None = None,
        manifest: RuntimeManifest | None = None,
        python_executable: str | os.PathLike | None = None,
        runner: Callable[..., CommandResult] | object | None = None,
        cache_dir: str | os.PathLike | None = None,
        staging_dir: str | os.PathLike | None = None,
        scratch_dir: str | os.PathLike | None = None,
        site_packages_dir: str | os.PathLike | None = None,
        clock: Callable[[], Any] | None = None,
        pid: Callable[[], int] | None = None,
        verify_runner: Callable[..., VerifyResult] | None = None,
        disk_free: Callable[[str], int] | None = None,
        fs_replace: Callable[[str, str], None] | None = None,
        host_platform: str | None = None,
        host_arch: str | None = None,
        lock_target: str | None = None,
        cancel_event: threading.Event | None = None,
        log: Callable[[str], None] | None = None,
        lock_timeout: float | None = None,
        wait_hook: Callable[[], None] | None = None,
    ) -> None:
        if manifest is not None and manifest_path is not None:
            raise ValueError("pass either manifest or manifest_path, not both")
        if manifest is None:
            try:
                manifest = load_manifest(os.fspath(manifest_path) if manifest_path is not None else None)
            except ManifestError as exc:
                raise ValueError(str(exc)) from exc
        if not isinstance(manifest, RuntimeManifest):
            raise TypeError("manifest must be a RuntimeManifest")
        self.manifest = manifest
        if app_root is not None:
            self.app_root = os.path.abspath(os.fspath(app_root))
        else:
            self.app_root = os.path.abspath(manifest.root_dir or os.getcwd())
        self.manifest_path = (
            os.path.abspath(os.fspath(manifest_path))
            if manifest_path is not None
            else os.path.join(self.app_root, "runtime", "manifest.json")
        )
        self._manifest_digest = manifest_digest(manifest)
        self.runtimes_dir = os.path.join(self.app_root, "runtimes")
        self.vendor_dir = os.path.join(self.app_root, "vendor")
        self.runtime_lock_path = os.path.join(self.app_root, RUNTIME_LOCK_FILENAME)
        if lock_timeout is None:
            self.lock_timeout = DEFAULT_LOCK_TIMEOUT
        else:
            self.lock_timeout = max(0.0, float(lock_timeout))
        self._lock_local = threading.local()
        self.cache_dir = os.path.abspath(
            os.fspath(cache_dir) if cache_dir is not None else os.path.join(self.app_root, ".runtime-cache", "pip")
        )
        self.staging_dir = os.path.abspath(
            os.fspath(staging_dir) if staging_dir is not None else os.path.join(self.runtimes_dir, ".staging")
        )
        self.scratch_dir = os.path.abspath(
            os.fspath(scratch_dir) if scratch_dir is not None else os.path.join(self.app_root, ".runtime-scratch")
        )
        if python_executable is not None:
            self.python_executable = os.fspath(python_executable)
        else:
            self.python_executable = self._default_python_executable(self.app_root)
        self.site_packages_dir = (
            os.path.abspath(os.fspath(site_packages_dir))
            if site_packages_dir is not None
            else self._default_site_packages_dir(self.app_root, self.python_executable)
        )
        self._clock = clock
        self._pid = pid or os.getpid
        self._verify_runner = verify_runner
        self._disk_free = disk_free
        self._fs_replace = fs_replace or os.replace
        self._log = log
        self._host_platform = host_platform if host_platform is not None else normalize_platform(sys.platform)
        self._host_arch = host_arch if host_arch is not None else normalize_arch(_platform.machine())
        self._lock_target = lock_target
        self._runner = runner
        self._wait_hook = wait_hook
        self._cancel_event = cancel_event
        self._active_cancel: threading.Event | None = None
        self._env = SubprocessRunner.default_env()
        self._env.setdefault("PYTHONNOUSERSITE", "1")

    # -- static defaults -----------------------------------------------------------------

    @staticmethod
    def _default_python_executable(app_root: str) -> str:
        if sys.platform == "win32":
            return os.path.join(app_root, "python", "python", "python.exe")
        return os.path.join(app_root, "python", "python", "bin", "python3")

    @staticmethod
    def _default_site_packages_dir(app_root: str, python_executable: str) -> str:
        prefix = os.path.dirname(os.path.abspath(python_executable))
        if os.path.basename(prefix).lower() in ("bin", "scripts"):
            prefix = os.path.dirname(prefix)
        win_candidate = os.path.join(prefix, "Lib", "site-packages")
        if sys.platform == "win32" or os.path.isdir(win_candidate):
            return win_candidate
        lib_dir = os.path.join(prefix, "lib")
        try:
            if os.path.isdir(lib_dir):
                for name in sorted(os.listdir(lib_dir)):
                    if name.startswith("python"):
                        candidate = os.path.join(lib_dir, name, "site-packages")
                        if os.path.isdir(candidate):
                            return candidate
        except OSError:
            pass
        return os.path.join(prefix, "lib", "python3.12", "site-packages")

    # -- injected hooks ----------------------------------------------------------------

    def _now_iso(self) -> str:
        value: Any
        if self._clock is None:
            value = datetime.now(timezone.utc)
        else:
            value = self._clock()
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=timezone.utc).isoformat()
            return value.astimezone(timezone.utc).isoformat()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
        text = str(value)
        self._parse_iso_timestamp(text)
        return text

    @staticmethod
    def _parse_iso_timestamp(text: str) -> datetime:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("installed_at must be a non-empty ISO timestamp")
        candidate = text.strip()
        if candidate.endswith("Z"):
            candidate = candidate[:-1] + "+00:00"
        return datetime.fromisoformat(candidate)

    def _pid_value(self) -> int:
        value = self._pid()
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise _OperationError("installation_error", f"invalid pid hook value: {value!r}")
        return value

    def _disk_free_bytes(self, path: str) -> int | None:
        if self._disk_free is not None:
            try:
                value = self._disk_free(path)
                return int(value)
            except Exception:
                return None
        probe = path
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        try:
            return int(shutil.disk_usage(probe or self.app_root).free)
        except OSError:
            return None

    # -- cancellation --------------------------------------------------------------------

    def cancel(self) -> None:
        """Request cancellation of the currently running operation (or a future one)."""

        if self._active_cancel is not None:
            self._active_cancel.set()
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _operation_cancel_event(self) -> threading.Event:
        if self._cancel_event is not None:
            return self._cancel_event
        return threading.Event()

    # -- cross-process mutation lock ------------------------------------------------------

    def _acquire_fd_lock(self, fd: int, deadline: float) -> bool:
        use_windows = os.name == "nt"
        while True:
            try:
                if use_windows:
                    module = msvcrt
                    if module is None:
                        raise _OperationError(
                            "installation_error", "Windows file locking (msvcrt) is unavailable"
                        )
                    os.lseek(fd, 0, os.SEEK_SET)
                    module.locking(fd, module.LK_NBLCK, 1)
                else:
                    module = fcntl
                    if module is None:
                        raise _OperationError(
                            "installation_error", "POSIX file locking (fcntl) is unavailable"
                        )
                    module.flock(fd, module.LOCK_EX | module.LOCK_NB)
                return True
            except _OperationError:
                raise
            except OSError as exc:
                if not _is_lock_contention(exc):
                    raise _OperationError(
                        "installation_error",
                        f"cannot lock runtime lock file {self.runtime_lock_path}: {exc}",
                    ) from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(_LOCK_POLL_INTERVAL, remaining))

    def _unlock_fd(self, fd: int) -> None:
        try:
            if os.name == "nt":
                if msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            elif fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass

    def _acquire_mutation_lock(self) -> None:
        path = self.runtime_lock_path
        state = self._lock_local
        depth = getattr(state, "depth", 0)
        held_path = getattr(state, "path", None)
        if depth > 0:
            if held_path != path:
                raise _OperationError(
                    "installation_error",
                    f"runtime mutation lock already held for another path: {held_path}",
                )
            state.depth = depth + 1
            return
        try:
            os.makedirs(self.app_root, exist_ok=True)
        except OSError as exc:
            raise _OperationError(
                "installation_error", f"cannot create app root {self.app_root} for runtime lock: {exc}"
            ) from exc
        if os.path.islink(path):
            raise _OperationError("installation_error", f"runtime lock path is a symlink: {path}")
        if os.path.isdir(path):
            raise _OperationError("installation_error", f"runtime lock path is a directory: {path}")
        if os.path.abspath(os.path.dirname(path)) != os.path.abspath(self.app_root):
            raise _OperationError("installation_error", f"runtime lock path escapes app root: {path}")
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise _OperationError(
                "installation_error", f"cannot open runtime lock file {path}: {exc}"
            ) from exc
        try:
            try:
                mode = os.fstat(fd).st_mode
            except OSError as exc:
                raise _OperationError("installation_error", f"cannot stat runtime lock file {path}: {exc}") from exc
            if not stat.S_ISREG(mode):
                raise _OperationError(
                    "installation_error", f"runtime lock path is not a regular file: {path}"
                )
            deadline = time.monotonic() + self.lock_timeout
            if not self._acquire_fd_lock(fd, deadline):
                raise _OperationError(
                    "installation_error",
                    f"runtime busy: another RVE process holds the runtime mutation lock for "
                    f"{self.app_root} (waited {self.lock_timeout:g}s); retry after the other "
                    "install/uninstall finishes",
                )
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        state.depth = 1
        state.fd = fd
        state.path = path

    def _release_mutation_lock(self) -> None:
        state = self._lock_local
        depth = getattr(state, "depth", 0)
        if depth <= 0:
            return
        if depth > 1:
            state.depth = depth - 1
            return
        fd = getattr(state, "fd", None)
        state.depth = 0
        state.fd = None
        state.path = None
        if fd is not None:
            try:
                self._unlock_fd(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

    # -- manifest/entry lookup -----------------------------------------------------------

    @property
    def manifest_digest(self) -> str:
        return self._manifest_digest

    def _channel_entry(self, channel_id: object) -> Channel:
        if not isinstance(channel_id, str) or not channel_id:
            raise _OperationError("installation_error", f"invalid channel id: {channel_id!r}")
        channel = self.manifest.channel(channel_id)
        if channel is None:
            raise _OperationError("installation_error", f"unknown runtime channel: {channel_id!r}")
        return channel

    def _stack_entry(self, stack_id: object) -> Stack:
        if not isinstance(stack_id, str) or not stack_id:
            raise _OperationError("installation_error", f"invalid stack id: {stack_id!r}")
        stack = self.manifest.stack(stack_id)
        if stack is None:
            raise _OperationError("installation_error", f"unknown runtime stack: {stack_id!r}")
        return stack

    def _resolve_lock(self, entry: Channel | Stack) -> _LockInfo:
        if self._lock_target is not None:
            candidates: tuple[str, ...] = (self._lock_target,)
        else:
            candidates = _lock_targets_for_host(self.manifest, self._host_platform, self._host_arch)
        target = next((item for item in candidates if item in entry.locks), None)
        if target is None:
            raise _OperationError(
                "installation_error",
                f"{entry.id!r} has no lock for host target {'/'.join(candidates)!r}",
            )
        relative = entry.locks[target]
        try:
            lock_path = _validate_relative_path(self.manifest.root_dir, relative)
        except _PathError as exc:
            raise _OperationError("installation_error", f"lock path refused for {entry.id!r}: {exc}") from exc
        if os.path.islink(lock_path) or not os.path.isfile(lock_path):
            raise _OperationError("installation_error", f"lock file is missing or not regular: {relative}")
        try:
            with open(lock_path, "rb") as handle:
                raw = handle.read()
        except OSError as exc:
            raise _OperationError("installation_error", f"cannot read lock {relative}: {exc}") from exc
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _OperationError("installation_error", f"lock {relative} is not valid UTF-8") from exc
        try:
            packages, sources = parse_lock_text(text, source=relative)
        except _OperationError as exc:
            raise _OperationError(exc.kind, exc.message) from exc
        if isinstance(entry, Channel) and sources:
            raise _OperationError(
                "installation_error",
                f"channel lock {relative} declares source distributions {list(sources)!r}; "
                "channel locks must declare none and be wheel-only",
            )
        return _LockInfo(
            target=target,
            path=lock_path,
            sha256=_sha256_bytes(raw),
            packages=packages,
            source_distributions=sources,
        )

    # -- marker validation / serialization ------------------------------------------------

    def _marker_keys(self, kind: str) -> frozenset[str]:
        base = {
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
        }
        if kind == "stack":
            base |= {"requires_channel", "install_dir"}
        return frozenset(base)

    def _read_marker(
        self,
        marker_path: str,
        *,
        expected_kind: str,
        expected_id: str,
        expected_root: str,
    ) -> RuntimeMarker:
        if os.path.islink(expected_root):
            raise _MarkerError(f"runtime root is a symlink: {expected_root}")
        if not os.path.isdir(expected_root):
            raise _MarkerError(f"runtime root is not a directory: {expected_root}")
        if os.path.islink(marker_path):
            raise _MarkerError(f"marker is a symlink: {marker_path}")
        if not os.path.isfile(marker_path):
            raise _MarkerError(f"marker file is missing: {marker_path}")
        if not is_within_root(expected_root, marker_path):
            raise _MarkerError(f"marker escapes runtime root: {marker_path}")
        try:
            with open(marker_path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            raise _MarkerError(f"cannot read marker {marker_path}: {exc}") from exc
        try:
            data = json.loads(
                text,
                object_pairs_hook=_reject_json_duplicates,
                parse_constant=_reject_json_constant,
            )
        except _MarkerError:
            raise
        except (ValueError, TypeError) as exc:
            raise _MarkerError(f"invalid marker JSON in {marker_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise _MarkerError("marker must be a JSON object")

        kind = data.get("kind")
        if kind not in ("channel", "stack"):
            raise _MarkerError(f"marker kind must be 'channel' or 'stack', got {kind!r}")
        if kind != expected_kind:
            raise _MarkerError(f"marker kind {kind!r} does not match expected {expected_kind!r}")
        if kind == "stack":
            entry = self.manifest.stack(expected_id)
            if entry is None:
                raise _MarkerError(f"unknown stack id in marker: {expected_id!r}")
        else:
            entry = self.manifest.channel(expected_id)
            if entry is None:
                raise _MarkerError(f"unknown channel id in marker: {expected_id!r}")
        allowed = self._marker_keys(kind)
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise _MarkerError(f"marker has unknown field(s): {', '.join(unknown)}")
        missing = sorted(allowed - set(data))
        if missing:
            raise _MarkerError(f"marker is missing required field(s): {', '.join(missing)}")

        schema = data.get("schema")
        if isinstance(schema, bool) or not isinstance(schema, int) or schema != MARKER_SCHEMA:
            raise _MarkerError(f"unsupported marker schema: {schema!r}")
        entry_id = data.get("id")
        if not isinstance(entry_id, str) or entry_id != expected_id or not _SLUG_RE.match(entry_id):
            raise _MarkerError(f"marker id {entry_id!r} does not match expected {expected_id!r}")

        manifest_digest_value = data.get("manifest_digest")
        if not isinstance(manifest_digest_value, str) or not _HEX64_RE.match(manifest_digest_value):
            raise _MarkerError("marker manifest_digest must be a 64-char lowercase hex digest")
        lock_target = data.get("lock_target")
        if not isinstance(lock_target, str) or not _TARGET_RE.match(lock_target):
            raise _MarkerError(f"invalid marker lock_target: {lock_target!r}")
        if lock_target not in entry.locks:
            raise _MarkerError(
                f"marker lock_target {lock_target!r} is not declared for {kind} {expected_id!r}"
            )
        lock_path = data.get("lock_path")
        if not isinstance(lock_path, str) or not lock_path:
            raise _MarkerError("marker lock_path must be a non-empty relative path")
        expected_lock_path = entry.locks[lock_target]
        if lock_path != expected_lock_path:
            raise _MarkerError(
                f"marker lock_path {lock_path!r} does not match manifest lock "
                f"{expected_lock_path!r} for {kind} {expected_id!r}"
            )
        try:
            full_lock = _validate_relative_path(self.manifest.root_dir, lock_path)
        except _PathError as exc:
            raise _MarkerError(f"marker lock_path refused: {exc}") from exc
        if os.path.islink(full_lock) or not os.path.isfile(full_lock):
            raise _MarkerError(f"marker lock file is missing or not regular: {lock_path}")
        try:
            with open(full_lock, "rb") as handle:
                lock_raw = handle.read()
        except OSError as exc:
            raise _MarkerError(f"cannot read marker lock file {lock_path}: {exc}") from exc
        lock_sha = data.get("lock_sha256")
        if not isinstance(lock_sha, str) or not _HEX64_RE.match(lock_sha):
            raise _MarkerError("marker lock_sha256 must be a 64-char lowercase hex digest")
        actual_lock_sha = _sha256_bytes(lock_raw)
        if actual_lock_sha != lock_sha:
            raise _MarkerError(f"marker lock_sha256 does not match lock file {lock_path}")

        packages_raw = data.get("packages")
        if not isinstance(packages_raw, list) or not packages_raw:
            raise _MarkerError("marker packages must be a non-empty list")
        packages: list[LockedPackage] = []
        seen_names: set[str] = set()
        for index, item in enumerate(packages_raw):
            if not isinstance(item, dict):
                raise _MarkerError(f"marker packages[{index}] must be an object")
            if set(item) != {"name", "version", "sha256"}:
                raise _MarkerError(f"marker packages[{index}] has invalid fields")
            name = item.get("name")
            version = item.get("version")
            sha = item.get("sha256")
            if not isinstance(name, str) or not _DIST_NAME_RE.match(name):
                raise _MarkerError(f"marker packages[{index}].name is invalid")
            if not isinstance(version, str) or not version.strip():
                raise _MarkerError(f"marker packages[{index}].version is invalid")
            if not isinstance(sha, str) or not _HEX64_RE.match(sha):
                raise _MarkerError(f"marker packages[{index}].sha256 is invalid")
            if name in seen_names:
                raise _MarkerError(f"marker has duplicate package {name!r}")
            seen_names.add(name)
            packages.append(LockedPackage(name=name, version=version, sha256=sha))

        installed_at = data.get("installed_at")
        if not isinstance(installed_at, str):
            raise _MarkerError("marker installed_at must be an ISO timestamp string")
        try:
            self._parse_iso_timestamp(installed_at)
        except ValueError as exc:
            raise _MarkerError(f"marker installed_at is not ISO-8601: {installed_at!r}") from exc

        sources_raw = data.get("source_distributions")
        if not isinstance(sources_raw, list):
            raise _MarkerError("marker source_distributions must be a list")
        sources: list[str] = []
        for item in sources_raw:
            if not isinstance(item, str) or item != canonicalize_name(item):
                raise _MarkerError(f"marker source_distributions entry is invalid: {item!r}")
            if item not in ALLOWED_SOURCE_DISTRIBUTIONS:
                raise _MarkerError(f"marker source_distributions entry is outside allowlist: {item!r}")
            if item in sources:
                raise _MarkerError(f"marker has duplicate source distribution {item!r}")
            sources.append(item)
        if kind == "channel" and sources:
            raise _MarkerError("channel marker must not declare source distributions")
        try:
            lock_text = lock_raw.decode("utf-8")
            lock_packages, lock_sources = parse_lock_text(lock_text, source=lock_path)
        except (UnicodeDecodeError, _OperationError) as exc:
            raise _MarkerError(f"marker lock file is invalid: {exc}") from exc
        if tuple(sorted(sources)) != lock_sources:
            raise _MarkerError("marker source_distributions do not match the lock header")
        if tuple(sorted(packages, key=lambda p: p.name)) != lock_packages:
            raise _MarkerError("marker packages do not match the lock file")

        verified = data.get("verified")
        if verified is not True:
            raise _MarkerError("marker verified must be true")

        requires_channel = None
        install_dir = None
        if kind == "stack":
            requires_channel = data.get("requires_channel")
            install_dir = data.get("install_dir")
            if requires_channel != entry.requires_channel:
                raise _MarkerError("marker requires_channel does not match manifest")
            if install_dir != entry.install_dir:
                raise _MarkerError("marker install_dir does not match manifest")

        return RuntimeMarker(
            schema=MARKER_SCHEMA,
            kind=kind,
            id=entry_id,
            manifest_digest=manifest_digest_value,
            lock_target=lock_target,
            lock_path=lock_path,
            lock_sha256=lock_sha,
            packages=tuple(packages),
            installed_at=installed_at,
            source_distributions=tuple(sorted(sources)),
            verified=True,
            requires_channel=requires_channel,
            install_dir=install_dir,
        )

    def _write_marker(self, root: str, marker: RuntimeMarker) -> None:
        temp_path = os.path.join(root, f".{MARKER_NAME}.tmp")
        marker_path = os.path.join(root, MARKER_NAME)
        if os.path.islink(temp_path) or os.path.islink(marker_path):
            raise _OperationError("installation_error", f"refusing symlink marker path under {root}")
        payload = json.dumps(marker.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        try:
            with open(temp_path, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, marker_path)
        except OSError as exc:
            try:
                if os.path.exists(temp_path) and not os.path.islink(temp_path):
                    os.unlink(temp_path)
            except OSError:
                pass
            raise _OperationError("installation_error", f"cannot write runtime marker: {exc}") from exc

    # -- path helpers --------------------------------------------------------------------

    def _expected_channel_root(self, channel_id: str) -> str:
        if not _SLUG_RE.match(channel_id):
            raise _PathError(f"invalid channel id for path: {channel_id!r}")
        root = os.path.join(self.runtimes_dir, channel_id)
        if os.path.abspath(os.path.dirname(root)) != os.path.abspath(self.runtimes_dir):
            raise _PathError(f"channel root is not a direct child of runtimes/: {root}")
        return root

    def _expected_stack_root(self, entry: Stack) -> str:
        try:
            root = _validate_relative_path(self.app_root, entry.install_dir)
        except _PathError as exc:
            raise _OperationError("installation_error", f"stack install_dir refused: {exc}") from exc
        parts = entry.install_dir.split("/")
        vendor_abs = os.path.abspath(self.vendor_dir)
        root_abs = os.path.abspath(root)
        try:
            inside = os.path.commonpath([vendor_abs, root_abs]) == vendor_abs
        except ValueError:
            inside = False
        if not inside or root_abs == vendor_abs or len(parts) < 2 or parts[0] != "vendor":
            raise _OperationError("installation_error", f"stack install_dir is outside vendor/: {entry.install_dir}")
        if os.path.islink(self.vendor_dir):
            raise _OperationError("installation_error", "vendor root is a symlink; refusing stack path")
        return root

    @staticmethod
    def _safe_remove_tree_or_file(path: str, *, containment_root: str) -> None:
        if not is_within_root(containment_root, path):
            raise _OperationError("installation_error", f"refusing to remove path outside {containment_root}: {path}")
        if os.path.islink(path):
            raise _OperationError("installation_error", f"refusing to remove symlink: {path}")
        if not os.path.lexists(path):
            return
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
        except OSError as exc:
            raise _OperationError("installation_error", f"cannot remove {path}: {exc}") from exc

    def _ensure_clean_staging_dir(self, staging_path: str, staging_base: str) -> None:
        staging_abs = os.path.abspath(staging_path)
        base_abs = os.path.abspath(staging_base)
        if os.path.dirname(staging_abs) != base_abs:
            raise _OperationError("installation_error", f"staging path is not under staging base: {staging_path}")
        if os.path.islink(base_abs):
            raise _OperationError("installation_error", f"staging base is a symlink: {staging_base}")
        try:
            os.makedirs(base_abs, exist_ok=True)
        except OSError as exc:
            raise _OperationError("installation_error", f"cannot create staging base {staging_base}: {exc}") from exc
        if os.path.lexists(staging_abs):
            self._safe_remove_tree_or_file(staging_abs, containment_root=base_abs)
        try:
            os.mkdir(staging_abs)
        except OSError as exc:
            raise _OperationError("installation_error", f"cannot create staging directory {staging_abs}: {exc}") from exc
        if os.path.islink(staging_abs) or not os.path.isdir(staging_abs):
            raise _OperationError("installation_error", f"staging directory is not a plain directory: {staging_abs}")

    # -- status scan ---------------------------------------------------------------------

    def _scan_channels(self, problems: list[str]) -> list[InstalledChannel]:
        result: list[InstalledChannel] = []
        if os.path.islink(self.runtimes_dir):
            problems.append(f"runtimes directory is a symlink: {self.runtimes_dir}")
            return result
        if not os.path.isdir(self.runtimes_dir):
            return result
        try:
            entries = sorted(os.scandir(self.runtimes_dir), key=lambda item: item.name)
        except OSError as exc:
            problems.append(f"cannot scan runtimes directory: {exc}")
            return result
        known_ids = {channel.id for channel in self.manifest.channels}
        for entry in entries:
            name = entry.name
            if name == ".staging":
                continue
            path = entry.path
            if name not in known_ids:
                if os.path.lexists(os.path.join(path, MARKER_NAME)) or entry.is_dir():
                    problems.append(f"unknown runtime root in runtimes/: {name}")
                continue
            if os.path.islink(path):
                problems.append(f"symlink runtime root refused: {name}")
                continue
            if not os.path.isdir(path):
                problems.append(f"runtime root is not a directory: {name}")
                continue
            marker_path = os.path.join(path, MARKER_NAME)
            if not os.path.lexists(marker_path):
                problems.append(f"runtime root has no marker: {name}")
                continue
            try:
                marker = self._read_marker(
                    marker_path,
                    expected_kind="channel",
                    expected_id=name,
                    expected_root=path,
                )
            except _MarkerError as exc:
                problems.append(f"invalid channel marker for {name}: {exc}")
                continue
            result.append(
                InstalledChannel(
                    id=name,
                    root=path,
                    marker_path=marker_path,
                    marker=marker,
                    matches_manifest=(marker.manifest_digest == self._manifest_digest),
                )
            )
        return result

    def _scan_stacks(self, problems: list[str]) -> list[InstalledStack]:
        result: list[InstalledStack] = []
        if os.path.islink(self.vendor_dir):
            problems.append(f"vendor directory is a symlink: {self.vendor_dir}")
            return result
        known_roots: dict[str, Stack] = {}
        for stack in self.manifest.stacks:
            try:
                root = self._expected_stack_root(stack)
            except _OperationError as exc:
                problems.append(f"invalid stack path for {stack.id}: {exc.message}")
                continue
            known_roots[os.path.abspath(root)] = stack
        for stack in self.manifest.stacks:
            try:
                root = self._expected_stack_root(stack)
            except _OperationError:
                continue
            root_abs = os.path.abspath(root)
            if not os.path.lexists(root_abs):
                continue
            if os.path.islink(root_abs):
                problems.append(f"symlink stack root refused: {stack.id}")
                continue
            if not os.path.isdir(root_abs):
                problems.append(f"stack root is not a directory: {stack.id}")
                continue
            marker_path = os.path.join(root_abs, MARKER_NAME)
            if not os.path.lexists(marker_path):
                problems.append(f"stack root has no marker: {stack.id}")
                continue
            try:
                marker = self._read_marker(
                    marker_path,
                    expected_kind="stack",
                    expected_id=stack.id,
                    expected_root=root_abs,
                )
            except _MarkerError as exc:
                problems.append(f"invalid stack marker for {stack.id}: {exc}")
                continue
            result.append(
                InstalledStack(
                    id=stack.id,
                    root=root_abs,
                    marker_path=marker_path,
                    marker=marker,
                    matches_manifest=(marker.manifest_digest == self._manifest_digest),
                )
            )
        if os.path.isdir(self.vendor_dir):
            try:
                vendor_entries = sorted(os.scandir(self.vendor_dir), key=lambda item: item.name)
            except OSError as exc:
                problems.append(f"cannot scan vendor directory: {exc}")
                vendor_entries = []
            for entry in vendor_entries:
                if entry.name == ".staging":
                    continue
                if os.path.abspath(entry.path) in known_roots:
                    continue
                if os.path.lexists(os.path.join(entry.path, MARKER_NAME)):
                    problems.append(f"unknown stack overlay in vendor/: {entry.name}")
        return result

    def _legacy_interesting_names(self) -> tuple[set[str], set[str]]:
        cleanup = {canonicalize_name(name) for name in self.manifest.legacy_cleanup}
        interesting = set(cleanup)
        for channel in self.manifest.channels:
            for pin in channel.pins:
                name = _pin_distribution_name(pin)
                if name:
                    interesting.add(name)
        for stack in self.manifest.stacks:
            for pin in stack.pins:
                name = _pin_distribution_name(pin)
                if name:
                    interesting.add(name)
        return interesting, cleanup

    def _scan_legacy(self, problems: list[str]) -> list[LegacyInstall]:
        site = self.site_packages_dir
        if not site or not os.path.isdir(site):
            return []
        if os.path.islink(site):
            problems.append(f"site-packages directory is a symlink: {site}")
            return []
        interesting, cleanup = self._legacy_interesting_names()
        found: list[LegacyInstall] = []
        try:
            entries = sorted(os.scandir(site), key=lambda item: item.name)
        except OSError as exc:
            problems.append(f"cannot scan site-packages directory: {exc}")
            return found
        for entry in entries:
            name = entry.name
            if not (name.endswith(".dist-info") or name.endswith(".egg-info")):
                continue
            if os.path.islink(entry.path):
                continue
            identity = _dist_info_identity(entry.path, name)
            if identity is None:
                continue
            dist_name, version = identity
            canonical = canonicalize_name(dist_name)
            if canonical not in interesting:
                continue
            found.append(
                LegacyInstall(
                    name=canonical,
                    version=version,
                    path=entry.path,
                    in_legacy_cleanup=(canonical in cleanup),
                )
            )
        found.sort(key=lambda item: (item.name, item.path))
        return found

    def status(self) -> RuntimeStatus:
        """Read channels, stacks and legacy site-packages state without mutating anything."""

        problems: list[str] = []
        channels = self._scan_channels(problems)
        stacks = self._scan_stacks(problems)
        legacy = self._scan_legacy(problems)
        return RuntimeStatus(
            app_root=self.app_root,
            runtimes_dir=self.runtimes_dir,
            vendor_dir=self.vendor_dir,
            site_packages_dir=self.site_packages_dir,
            manifest_digest=self._manifest_digest,
            installed_channels=tuple(channels),
            installed_stacks=tuple(stacks),
            legacy_installs=tuple(legacy),
            problems=tuple(problems),
        )

    # -- runner / verification / swap ----------------------------------------------------

    def _invoke_runner(
        self,
        argv: Sequence[str],
        *,
        emit: Callable[[RuntimeEvent], None],
        cancel_event: threading.Event,
    ) -> CommandResult:
        runner = self._runner
        try:
            if runner is None:
                runner = SubprocessRunner(self.python_executable)
                result = runner.run(
                    argv,
                    env=self._env,
                    cancel_event=cancel_event,
                    on_event=emit,
                    on_tick=self._wait_hook,
                )
            elif hasattr(runner, "run") and callable(getattr(runner, "run")):
                result = runner.run(  # type: ignore[union-attr]
                    argv,
                    env=self._env,
                    cancel_event=cancel_event,
                    on_event=emit,
                )
            elif callable(runner):
                result = runner(
                    argv,
                    env=self._env,
                    cancel_event=cancel_event,
                    on_event=emit,
                )
            else:
                raise TypeError("runner must be callable or expose a run() method")
        except Exception as exc:
            return CommandResult(
                returncode=1,
                cancelled=False,
                output="",
                error_kind="installation_error",
                message=f"runner failed: {type(exc).__name__}: {exc}",
                attempts=1,
                hash_mismatch=False,
            )
        if not isinstance(result, CommandResult):
            return CommandResult(
                returncode=1,
                cancelled=False,
                output="",
                error_kind="installation_error",
                message=f"runner returned unexpected result type {type(result).__name__}",
                attempts=1,
                hash_mismatch=False,
            )
        if result.error_kind and result.error_kind not in ERROR_KINDS:
            return CommandResult(
                returncode=result.returncode,
                cancelled=result.cancelled,
                output=result.output,
                error_kind="installation_error",
                message=result.message,
                attempts=result.attempts,
                hash_mismatch=False,
            )
        return result

    def _run_verified(
        self,
        staging_root: str,
        modules: tuple[str, ...],
        extra_roots: tuple[str, ...] = (),
    ) -> VerifyResult:
        extra_tuple = tuple(os.fspath(item) for item in extra_roots)
        if self._verify_runner is not None:
            try:
                try:
                    result = self._verify_runner(
                        self.python_executable,
                        staging_root,
                        modules,
                        extra_roots=extra_tuple,
                    )
                except TypeError:
                    if extra_tuple:
                        result = self._verify_runner(
                            self.python_executable,
                            staging_root,
                            modules,
                            extra_tuple,
                        )
                    else:
                        result = self._verify_runner(self.python_executable, staging_root, modules)
            except Exception as exc:
                return VerifyResult(
                    False,
                    f"verification hook failed: {type(exc).__name__}: {exc}",
                    modules,
                    "installation_error",
                )
            if isinstance(result, VerifyResult):
                return result
            return VerifyResult(
                False,
                f"verification hook returned unexpected type {type(result).__name__}",
                modules,
                "installation_error",
            )
        return verify_staging_root(
            self.python_executable,
            staging_root,
            modules,
            extra_roots=extra_tuple,
            timeout=180.0,
            env=self._env,
            on_tick=self._wait_hook,
        )

    def _swap_into_place(self, staging_root: str, final_root: str, staging_base: str) -> None:
        if os.path.islink(final_root):
            raise _OperationError("installation_error", f"final runtime root is a symlink: {final_root}")
        if os.path.lexists(final_root) and not os.path.isdir(final_root):
            raise _OperationError("installation_error", f"final runtime root is not a directory: {final_root}")
        if not is_within_root(staging_base, staging_root):
            raise _OperationError("installation_error", f"staging root escaped staging base: {staging_root}")
        had_old = os.path.exists(final_root)
        backup = os.path.join(staging_base, f".backup-{os.path.basename(final_root)}-{uuid.uuid4().hex[:12]}")
        if had_old:
            try:
                self._fs_replace(final_root, backup)
            except OSError as exc:
                raise _OperationError(
                    "installation_error", f"cannot move old runtime root aside: {exc}"
                ) from exc
        try:
            self._fs_replace(staging_root, final_root)
        except OSError as exc:
            if had_old and os.path.exists(backup) and not os.path.lexists(final_root):
                try:
                    self._fs_replace(backup, final_root)
                except OSError:
                    pass
            raise _OperationError("installation_error", f"atomic runtime swap failed: {exc}") from exc
        if had_old and os.path.lexists(backup):
            try:
                self._safe_remove_tree_or_file(backup, containment_root=staging_base)
            except _OperationError:
                pass

    def _emit_failed(
        self,
        emit: Callable[[RuntimeEvent], None],
        kind: str,
        message: str,
        done: int = 0,
        total: int = 0,
    ) -> RuntimeAction:
        emit(RuntimeEvent(stage=STAGE_FAILED, message=message, done_bytes=done, total_bytes=total))
        return RuntimeAction(False, _normalize_error_kind(kind), message)

    def _run_entry_transaction(
        self,
        *,
        entry: Channel | Stack,
        final_root: str,
        staging_base: str,
        lock_info: _LockInfo,
        marker_factory: Callable[[], RuntimeMarker],
        on_event: Callable[[RuntimeEvent], None] | None,
        label: str,
        extra_roots: tuple[str, ...] = (),
    ) -> RuntimeAction:
        last = [0, 0]

        def emit(event: RuntimeEvent) -> None:
            last[0] = event.done_bytes
            last[1] = event.total_bytes
            if on_event is not None:
                on_event(event)

        cancel_event = self._operation_cancel_event()
        self._active_cancel = cancel_event
        staging_root: str | None = None
        try:
            if os.path.islink(final_root):
                return self._emit_failed(
                    emit, "installation_error", f"refusing symlink target root: {final_root}", last[0], last[1]
                )
            if os.path.lexists(final_root) and not os.path.isdir(final_root):
                return self._emit_failed(
                    emit,
                    "installation_error",
                    f"target root exists and is not a directory: {final_root}",
                    last[0],
                    last[1],
                )
            staging_root = os.path.join(staging_base, f"{entry.id}-{self._pid_value()}")
            emit(
                RuntimeEvent(
                    stage=STAGE_PREPARING,
                    message=f"Preparing {label} {entry.id}",
                    done_bytes=0,
                    total_bytes=0,
                )
            )
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
            except OSError as exc:
                return self._emit_failed(
                    emit, "disk_space", f"cannot create runtime cache directory: {exc}", last[0], last[1]
                )

            def prepare_staging(is_retry: bool) -> None:
                self._ensure_clean_staging_dir(staging_root, staging_base)
                if is_retry:
                    emit(
                        RuntimeEvent(
                            stage=STAGE_PREPARING,
                            message=f"Retrying {label} {entry.id} after wheel hash mismatch",
                            done_bytes=0,
                            total_bytes=0,
                        )
                    )

            first_attempt = [True]

            def run_once(_attempt: int) -> CommandResult:
                prepare_staging(not first_attempt[0])
                first_attempt[0] = False
                argv = build_pip_install_argv(
                    self.python_executable,
                    lock_path=lock_info.path,
                    target_dir=staging_root,
                    cache_dir=self.cache_dir,
                    index_urls=entry.index_urls,
                    source_distributions=lock_info.source_distributions,
                )
                return self._invoke_runner(argv, emit=emit, cancel_event=cancel_event)

            result = run_with_hash_retry(
                run_once,
                on_retry=lambda _attempt, _result: None,
            )

            if result.cancelled or cancel_event.is_set():
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                emit(RuntimeEvent(STAGE_CANCELLED, f"Cancelled {label} {entry.id}", last[0], last[1]))
                return RuntimeAction(False, "cancelled", f"installation cancelled: {entry.id}")

            if result.returncode != 0 or result.error_kind:
                if result.error_kind:
                    kind = _normalize_error_kind(result.error_kind)
                    message = result.message or f"{label} installation failed for {entry.id}"
                else:
                    kind, message = classify_failure(result.output, result.returncode)
                    kind = _normalize_error_kind(kind)
                    if result.message:
                        message = result.message
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                return self._emit_failed(emit, kind, message, last[0], last[1])

            emit(
                RuntimeEvent(
                    stage=STAGE_VERIFYING,
                    message=f"Verifying staged {label} {entry.id}",
                    done_bytes=last[0],
                    total_bytes=last[1],
                )
            )
            verify = self._run_verified(
                staging_root,
                critical_modules_for_entry(entry),
                extra_roots=extra_roots,
            )
            if not verify.ok:
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                return self._emit_failed(
                    emit,
                    verify.error_kind or "installation_error",
                    verify.message,
                    last[0],
                    last[1],
                )

            if cancel_event.is_set():
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                emit(RuntimeEvent(STAGE_CANCELLED, f"Cancelled {label} {entry.id}", last[0], last[1]))
                return RuntimeAction(False, "cancelled", f"installation cancelled: {entry.id}")

            try:
                marker = marker_factory()
                self._write_marker(staging_root, marker)
            except _OperationError as exc:
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                return self._emit_failed(emit, exc.kind, exc.message, last[0], last[1])
            except Exception as exc:
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                return self._emit_failed(
                    emit,
                    "installation_error",
                    f"cannot build runtime marker: {type(exc).__name__}: {exc}",
                    last[0],
                    last[1],
                )

            try:
                self._swap_into_place(staging_root, final_root, staging_base)
            except _OperationError as exc:
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
                return self._emit_failed(emit, exc.kind, exc.message, last[0], last[1])

            emit(
                RuntimeEvent(
                    stage=STAGE_DONE,
                    message=f"Installed {label} {entry.id}",
                    done_bytes=last[0],
                    total_bytes=last[1],
                )
            )
            return RuntimeAction(True, "", f"installed {label} {entry.id}")
        except _OperationError as exc:
            if staging_root is not None:
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
            return self._emit_failed(emit, exc.kind, exc.message, last[0], last[1])
        except Exception as exc:
            if staging_root is not None:
                try:
                    self._safe_remove_tree_or_file(staging_root, containment_root=staging_base)
                except _OperationError:
                    pass
            return self._emit_failed(
                emit,
                "installation_error",
                f"unexpected runtime installation error: {type(exc).__name__}: {exc}",
                last[0],
                last[1],
            )
        finally:
            self._active_cancel = None

    # -- install channel -----------------------------------------------------------------

    @_mutation_locked
    def install_channel(
        self,
        channel_id: str,
        on_event: Callable[[RuntimeEvent], None] | None = None,
    ) -> RuntimeAction:
        """Stage, verify, mark and atomically install one manifest channel."""

        try:
            channel = self._channel_entry(channel_id)
            lock_info = self._resolve_lock(channel)
            free = self._disk_free_bytes(self.app_root)
            if free is not None and free < channel.verified_size_bytes:
                return self._emit_failed(
                    on_event or (lambda _event: None),
                    "disk_space",
                    f"insufficient disk space for channel {channel.id!r}: "
                    f"requires {channel.verified_size_bytes} bytes, {free} bytes free",
                )
            try:
                final_root = self._expected_channel_root(channel.id)
            except _PathError as exc:
                raise _OperationError("installation_error", str(exc)) from exc
            if os.path.islink(self.runtimes_dir):
                raise _OperationError("installation_error", f"runtimes directory is a symlink: {self.runtimes_dir}")
            try:
                os.makedirs(self.runtimes_dir, exist_ok=True)
            except OSError as exc:
                raise _OperationError("installation_error", f"cannot create runtimes directory: {exc}") from exc

            def marker_factory() -> RuntimeMarker:
                return RuntimeMarker(
                    schema=MARKER_SCHEMA,
                    kind="channel",
                    id=channel.id,
                    manifest_digest=self._manifest_digest,
                    lock_target=lock_info.target,
                    lock_path=channel.locks[lock_info.target],
                    lock_sha256=lock_info.sha256,
                    packages=lock_info.packages,
                    installed_at=self._now_iso(),
                    source_distributions=lock_info.source_distributions,
                    verified=True,
                )

            return self._run_entry_transaction(
                entry=channel,
                final_root=final_root,
                staging_base=self.staging_dir,
                lock_info=lock_info,
                marker_factory=marker_factory,
                on_event=on_event,
                label="channel",
            )
        except _OperationError as exc:
            if on_event is not None:
                on_event(RuntimeEvent(STAGE_FAILED, exc.message, 0, 0))
            return RuntimeAction(False, _normalize_error_kind(exc.kind), exc.message)

    # -- install stack -------------------------------------------------------------------

    @_mutation_locked
    def install_stack(
        self,
        stack_id: str,
        on_event: Callable[[RuntimeEvent], None] | None = None,
    ) -> RuntimeAction:
        """Ensure the required channel is installed, then atomically install the stack overlay."""

        try:
            stack = self._stack_entry(stack_id)
            status = self.status()
            current = status.channel(stack.requires_channel)
            if current is None or not current.matches_manifest:
                channel_action = self.install_channel(stack.requires_channel, on_event=on_event)
                if not channel_action.ok:
                    return channel_action
            try:
                channel_root = self._expected_channel_root(stack.requires_channel)
            except _PathError as exc:
                raise _OperationError("installation_error", f"required channel root refused: {exc}") from exc
            if os.path.islink(channel_root) or not os.path.isdir(channel_root):
                raise _OperationError(
                    "installation_error",
                    f"required channel root is not a plain directory: {channel_root}",
                )
            lock_info = self._resolve_lock(stack)
            free = self._disk_free_bytes(self.app_root)
            if free is not None and free < stack.verified_size_bytes:
                return self._emit_failed(
                    on_event or (lambda _event: None),
                    "disk_space",
                    f"insufficient disk space for stack {stack.id!r}: "
                    f"requires {stack.verified_size_bytes} bytes, {free} bytes free",
                )
            final_root = self._expected_stack_root(stack)
            vendor_abs = os.path.abspath(self.vendor_dir)
            try:
                os.makedirs(vendor_abs, exist_ok=True)
            except OSError as exc:
                raise _OperationError("installation_error", f"cannot create vendor directory: {exc}") from exc
            stack_staging_base = os.path.join(vendor_abs, ".staging")

            def marker_factory() -> RuntimeMarker:
                return RuntimeMarker(
                    schema=MARKER_SCHEMA,
                    kind="stack",
                    id=stack.id,
                    manifest_digest=self._manifest_digest,
                    lock_target=lock_info.target,
                    lock_path=stack.locks[lock_info.target],
                    lock_sha256=lock_info.sha256,
                    packages=lock_info.packages,
                    installed_at=self._now_iso(),
                    source_distributions=lock_info.source_distributions,
                    verified=True,
                    requires_channel=stack.requires_channel,
                    install_dir=stack.install_dir,
                )

            return self._run_entry_transaction(
                entry=stack,
                final_root=final_root,
                staging_base=stack_staging_base,
                lock_info=lock_info,
                marker_factory=marker_factory,
                on_event=on_event,
                label="stack",
                extra_roots=(channel_root,),
            )
        except _OperationError as exc:
            if on_event is not None:
                on_event(RuntimeEvent(STAGE_FAILED, exc.message, 0, 0))
            return RuntimeAction(False, _normalize_error_kind(exc.kind), exc.message)

    # -- uninstall channel / stack -------------------------------------------------------

    @_mutation_locked
    def uninstall_channel(self, channel_id: str) -> RuntimeAction:
        """Remove one validated channel root; refuse while an installed stack requires it."""

        try:
            channel = self._channel_entry(channel_id)
            try:
                root = self._expected_channel_root(channel.id)
            except _PathError as exc:
                raise _OperationError("installation_error", str(exc)) from exc
            if os.path.islink(self.runtimes_dir):
                raise _OperationError("installation_error", f"runtimes directory is a symlink: {self.runtimes_dir}")
            if not os.path.lexists(root):
                raise _OperationError("installation_error", f"channel {channel.id!r} is not installed")
            if os.path.islink(root) or not os.path.isdir(root):
                raise _OperationError(
                    "installation_error", f"refusing unsafe runtime root for channel {channel.id!r}"
                )
            marker_path = os.path.join(root, MARKER_NAME)
            try:
                self._read_marker(
                    marker_path,
                    expected_kind="channel",
                    expected_id=channel.id,
                    expected_root=root,
                )
            except _MarkerError as exc:
                raise _OperationError(
                    "installation_error",
                    f"refusing to remove channel {channel.id!r}: invalid marker: {exc}",
                ) from exc
            status = self.status()
            dependents = sorted(
                stack.id for stack in status.installed_stacks if stack.requires_channel == channel.id
            )
            if dependents:
                raise _OperationError(
                    "installation_error",
                    f"cannot uninstall channel {channel.id!r}: installed stack(s) "
                    f"{', '.join(dependents)} require it; uninstall the stack(s) first",
                )
            runtimes_real = os.path.realpath(self.runtimes_dir)
            root_real_parent = os.path.realpath(os.path.dirname(root))
            if root_real_parent != runtimes_real or os.path.realpath(root) == runtimes_real:
                raise _OperationError(
                    "installation_error", f"refusing path that escapes runtimes/: {root}"
                )
            self._safe_remove_tree_or_file(root, containment_root=self.runtimes_dir)
            return RuntimeAction(True, "", f"uninstalled channel {channel.id}")
        except _OperationError as exc:
            return RuntimeAction(False, _normalize_error_kind(exc.kind), exc.message)

    @_mutation_locked
    def uninstall_stack(self, stack_id: str) -> RuntimeAction:
        """Remove only the validated overlay root of one stack."""

        try:
            stack = self._stack_entry(stack_id)
            root = self._expected_stack_root(stack)
            if not os.path.lexists(root):
                raise _OperationError("installation_error", f"stack {stack.id!r} is not installed")
            if os.path.islink(root) or not os.path.isdir(root):
                raise _OperationError(
                    "installation_error", f"refusing unsafe stack root for {stack.id!r}"
                )
            marker_path = os.path.join(root, MARKER_NAME)
            try:
                self._read_marker(
                    marker_path,
                    expected_kind="stack",
                    expected_id=stack.id,
                    expected_root=root,
                )
            except _MarkerError as exc:
                raise _OperationError(
                    "installation_error",
                    f"refusing to remove stack {stack.id!r}: invalid marker: {exc}",
                ) from exc
            vendor_real = os.path.realpath(self.vendor_dir)
            root_real = os.path.realpath(root)
            if root_real == vendor_real or not is_within_root(vendor_real, root_real):
                raise _OperationError("installation_error", f"refusing path that escapes vendor/: {root}")
            self._safe_remove_tree_or_file(root, containment_root=self.vendor_dir)
            return RuntimeAction(True, "", f"uninstalled stack {stack.id}")
        except _OperationError as exc:
            return RuntimeAction(False, _normalize_error_kind(exc.kind), exc.message)

    # -- explicit legacy cleanup ---------------------------------------------------------

    @_mutation_locked
    def migrate_legacy_cleanup(self, channel_id: str, *, dry_run: bool = False) -> RuntimeAction:
        """Explicit migration: remove only manifest-declared legacy site-packages entries.

        Requires a structurally valid, current-manifest channel marker to exist first.
        Never deletes packages outside ``manifest.legacy_cleanup`` (so shared packages
        such as numpy or OpenCV remain untouched).  ``dry_run=True`` is read-only for
        site-packages but still takes the runtime mutation lock so its snapshot cannot
        race an install/uninstall.
        """

        try:
            channel = self._channel_entry(channel_id)
            status = self.status()
            installed = status.channel(channel.id)
            if installed is None or not installed.matches_manifest or not installed.marker.verified:
                raise _OperationError(
                    "installation_error",
                    f"legacy cleanup requires a verified channel marker for {channel.id!r}",
                )
            cleanup = {canonicalize_name(name) for name in self.manifest.legacy_cleanup}
            if not cleanup:
                return RuntimeAction(True, "", "no legacy cleanup entries declared in manifest")
            site = self.site_packages_dir
            if os.path.islink(site):
                raise _OperationError("installation_error", f"site-packages directory is a symlink: {site}")
            if not os.path.isdir(site):
                return RuntimeAction(True, "", "legacy cleanup: site-packages directory absent")
            site_real = os.path.realpath(site)
            targets_meta: list[tuple[str, str, str]] = []
            try:
                entries = sorted(os.scandir(site), key=lambda item: item.name)
            except OSError as exc:
                raise _OperationError("installation_error", f"cannot scan site-packages: {exc}") from exc
            for entry in entries:
                name = entry.name
                if not (name.endswith(".dist-info") or name.endswith(".egg-info")):
                    continue
                if os.path.islink(entry.path):
                    raise _OperationError(
                        "installation_error", f"refusing symlinked legacy metadata: {entry.path}"
                    )
                identity = _dist_info_identity(entry.path, name)
                if identity is None:
                    continue
                dist_name, version = identity
                canonical = canonicalize_name(dist_name)
                if canonical in cleanup:
                    targets_meta.append((canonical, version, entry.path))

            planned: list[str] = []
            planned_seen: set[str] = set()
            planned_target_names: set[str] = set()
            site_abs = os.path.abspath(site)

            def add_planned(path: str) -> None:
                abs_path = os.path.abspath(path)
                if abs_path == site_real:
                    raise _OperationError("installation_error", "refusing to remove site-packages root")
                if os.path.islink(abs_path):
                    raise _OperationError("installation_error", f"refusing to remove symlink: {abs_path}")
                if not is_within_root(site_real, abs_path):
                    raise _OperationError("installation_error", f"path escapes site-packages: {abs_path}")
                if abs_path not in planned_seen and os.path.lexists(abs_path):
                    planned_seen.add(abs_path)
                    planned.append(abs_path)

            def add_pycache_sibling(path: str) -> None:
                if not path.lower().endswith(".py"):
                    return
                cache_dir = os.path.join(os.path.dirname(path), "__pycache__")
                if os.path.abspath(cache_dir) == site_abs:
                    return
                if os.path.islink(cache_dir) or not os.path.isdir(cache_dir):
                    return
                add_planned(cache_dir)

            for canonical, _version, meta_path in targets_meta:
                planned_target_names.add(canonical)
                add_planned(meta_path)
                allowed_modules = set(_legacy_module_names(canonical))
                if not allowed_modules:
                    continue
                record_file = os.path.join(meta_path, "RECORD")
                if os.path.isfile(record_file) and not os.path.islink(record_file):
                    try:
                        with open(record_file, "r", encoding="utf-8", errors="replace") as handle:
                            record_lines = handle.readlines()
                    except OSError as exc:
                        raise _OperationError(
                            "installation_error", f"cannot read RECORD for {canonical}: {exc}"
                        ) from exc
                    for line in record_lines:
                        rel = line.split(",", 1)[0].strip()
                        if not rel or rel.startswith("/") or "\\" in rel:
                            continue
                        parts = rel.split("/")
                        if any(part in ("", ".", "..") for part in parts):
                            continue
                        top = parts[0]
                        if top not in allowed_modules:
                            continue
                        if top in SHARED_NAMESPACE_ROOTS:
                            try:
                                candidate = _validate_relative_path(site, rel)
                            except _PathError:
                                continue
                            add_planned(candidate)
                            add_pycache_sibling(candidate)
                    for module_name in sorted(allowed_modules):
                        top = module_name.split(".", 1)[0]
                        if top in SHARED_NAMESPACE_ROOTS:
                            continue
                        candidate = os.path.join(site, module_name)
                        if os.path.lexists(candidate):
                            add_planned(candidate)
                else:
                    for module_name in sorted(allowed_modules):
                        top = module_name.split(".", 1)[0]
                        if top in SHARED_NAMESPACE_ROOTS:
                            continue
                        candidate = os.path.join(site, module_name)
                        if os.path.lexists(candidate):
                            add_planned(candidate)

            summary_names = ", ".join(sorted(planned_target_names))
            if dry_run:
                if not planned:
                    return RuntimeAction(True, "", "legacy cleanup dry-run: nothing to remove")
                return RuntimeAction(
                    True,
                    "",
                    f"legacy cleanup dry-run would remove {len(planned)} path(s) from "
                    f"{len(planned_target_names)} distribution(s): {summary_names}",
                )
            for path in sorted(planned, key=lambda item: item.count(os.sep), reverse=True):
                if os.path.islink(path):
                    raise _OperationError("installation_error", f"refusing to remove symlink: {path}")
                self._safe_remove_tree_or_file(path, containment_root=self.site_packages_dir)
            if not planned:
                return RuntimeAction(True, "", "legacy cleanup: no legacy distributions found")
            prune_candidates: set[str] = set()
            for path in planned:
                parent = os.path.dirname(os.path.abspath(path))
                while parent and parent != site_abs:
                    try:
                        inside = os.path.commonpath([site_abs, parent]) == site_abs
                    except ValueError:
                        inside = False
                    if not inside or parent == os.path.dirname(parent):
                        break
                    prune_candidates.add(parent)
                    parent = os.path.dirname(parent)
            for directory in sorted(
                prune_candidates, key=lambda item: item.count(os.sep), reverse=True
            ):
                if os.path.islink(directory) or not os.path.isdir(directory):
                    continue
                try:
                    os.rmdir(directory)
                except OSError:
                    pass
            return RuntimeAction(
                True,
                "",
                f"legacy cleanup removed {len(planned)} path(s) from "
                f"{len(planned_target_names)} distribution(s): {summary_names}",
            )
        except (_OperationError, _PathError) as exc:
            message = exc.message if isinstance(exc, _OperationError) else str(exc)
            return RuntimeAction(False, "installation_error", message)

    # Explicit descriptive alias for callers migrating old site-packages installs.
    def cleanup_legacy(self, channel_id: str, *, dry_run: bool = False) -> RuntimeAction:
        return self.migrate_legacy_cleanup(channel_id, dry_run=dry_run)


# --------------------------------------------------------------------------------------
# Small parsing helpers used by status/cleanup
# --------------------------------------------------------------------------------------


def _reject_json_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _MarkerError(f"duplicate JSON key in marker: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise _MarkerError(f"invalid JSON constant in marker: {token!r}")


def _pin_distribution_name(pin: str) -> str:
    text = str(pin or "").strip()
    if "==" not in text:
        return ""
    name = text.split("==", 1)[0]
    if "[" in name:
        name = name.split("[", 1)[0]
    try:
        return canonicalize_name(name)
    except Exception:
        return ""


def _dist_info_identity(path: str, dirname: str) -> tuple[str, str] | None:
    """Read ``Name``/``Version`` from METADATA/PKG-INFO, falling back to the dirname."""

    for metadata_name in ("METADATA", "PKG-INFO"):
        metadata_path = os.path.join(path, metadata_name)
        if os.path.isfile(metadata_path) and not os.path.islink(metadata_path):
            try:
                with open(metadata_path, "r", encoding="utf-8", errors="replace") as handle:
                    name = ""
                    version = ""
                    for _ in range(200):
                        line = handle.readline()
                        if not line:
                            break
                        if line.lower().startswith("name:"):
                            name = line.split(":", 1)[1].strip()
                        elif line.lower().startswith("version:"):
                            version = line.split(":", 1)[1].strip()
                        if name and version:
                            return name, version
            except OSError:
                pass
    stem = dirname
    for suffix in (".dist-info", ".egg-info"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if "-" not in stem:
        return None
    name, version = stem.rsplit("-", 1)
    if not name or not version:
        return None
    return name, version


__all__ = [
    "ALLOWED_SOURCE_DISTRIBUTIONS",
    "DEFAULT_LOCK_TIMEOUT",
    "ERROR_KINDS",
    "InstalledChannel",
    "InstalledStack",
    "LegacyInstall",
    "LockedPackage",
    "MARKER_NAME",
    "MARKER_SCHEMA",
    "PYPI_INDEX_URL",
    "RUNTIME_LOCK_FILENAME",
    "RuntimeAction",
    "RuntimeEvent",
    "RuntimeManager",
    "RuntimeMarker",
    "RuntimeStatus",
    "build_pip_install_argv",
    "parse_lock_text",
    "parse_source_distributions_header",
]
