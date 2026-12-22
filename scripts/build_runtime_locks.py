#!/usr/bin/env python3
"""Build and validate hashed runtime lock files from ``runtime/manifest.json``.

The lock files are pip requirements files with one pinned, hashed requirement per line::

    name==version --hash=sha256:<64 hex digits>

``--check`` is offline and validates the manifest plus every declared lock file:
schema loading via :mod:`src.runtime.manifest`, path/target consistency, pinned and
hashed requirement lines, manifest pin coverage, source-distribution header
consistency, and top-level module ownership collisions inside each lock (for example
two OpenCV distributions owning ``cv2``).

Source-distribution allowance (amended plan contract)
----------------------------------------------------
NVIDIA publishes the TensorRT Python frontends and their metapackages for the pinned
versions only as pure-Python sdists (no wheels exist): ``tensorrt``,
``tensorrt-cu13``, ``tensorrt-rtx`` and ``tensorrt-rtx-cu13``.  These four canonical
names are the ONLY allowed source distributions, recorded in ``SOURCE_ONLY_ALLOWLIST``
and in every lock header as::

    # source-distributions: none

or::

    # source-distributions: tensorrt, tensorrt-cu13

(sorted canonical comma-space separated names).  Any other sdist artifact is rejected
by generation (never used as a silent fallback), and ``--check`` fails closed when a
header declares a name outside the allowlist, declares a missing requirement, is
absent/duplicated/malformed, or when a lock contains an allowlisted source name the
header does not declare.  The installer adds ``--no-binary=<name>`` for each declared
name after ``--only-binary=:all:`` together with ``--no-build-isolation`` and the
channel's pinned ``setuptools``, so ``--require-hashes`` still covers every byte.
Do not add a fifth name here without an explicit plan/contract change and evidence
that no wheel exists at the pinned version.

``--generate --target <platform-arch-pyNNN>`` resolves the manifest pins for that
target into metadata under a scratch directory inside the application root, fetches
real SHA-256 digests from the package indexes, and writes the lock files
deterministically.  The manifest remains the only place where top-level pins live.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.manifest import ManifestError, load_manifest  # noqa: E402

LOCK_CHECK_MARKER = "runtime-lock-check"

_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[(?P<extras>[A-Za-z0-9._,-]+)\])?=="
    r"(?P<version>[A-Za-z0-9][A-Za-z0-9._+!-]*)$"
)
_LOCK_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[(?P<extras>[A-Za-z0-9._,-]+)\])?=="
    r"(?P<version>[A-Za-z0-9][A-Za-z0-9._+!-]*)\s+"
    r"--hash=sha256:(?P<sha256>[0-9a-f]{64})$"
)
_TARGET_RE = re.compile(r"^(?P<platform>[a-z0-9]+)-(?P<arch>[a-z0-9_]+)-py(?P<digits>\d+)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIST_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

#: NCNN wheels declare ``opencv-python`` (which overwrites the platform's headless
#: ``cv2``).  They are resolved as explicit-only leaves while the rest of the NCNN
#: channel closure comes from ``opencv-python-headless`` and the base packages.
EXPLICIT_ONLY_DISTRIBUTIONS: frozenset[str] = frozenset({
    "ncnn",
    "upscale-ncnn-py",
    "rife-ncnn-vulkan-python-tntwise",
})

#: The ONLY canonical distribution names allowed to be locked as source
#: distributions (pure-Python sdists).  NVIDIA publishes these TensorRT frontends and
#: metapackages only as sdists at the pinned versions; every other distribution must
#: be a wheel (``--only-binary=:all:`` rejects it otherwise).  Adding a name here is
#: a contract change, not a convenience.
SOURCE_ONLY_ALLOWLIST: frozenset[str] = frozenset({
    "tensorrt",
    "tensorrt-cu13",
    "tensorrt-rtx",
    "tensorrt-rtx-cu13",
})

SOURCE_DISTRIBUTIONS_PREFIX = "# source-distributions:"
SOURCE_NONE_VALUE = "none"

#: Known top-level modules for distributions whose import name differs from the
#: normalized distribution name (or which are meta/non-module packages).  Values
#: are exact module/package paths; dotted namespace entries such as ``nvidia.cudnn``
#: avoid false collisions between packages that share the ``nvidia/`` namespace.
_KNOWN_TOP_LEVEL_MODULES: dict[str, tuple[str, ...]] = {
    "opencv-python": ("cv2",),
    "opencv-python-headless": ("cv2",),
    "opencv-contrib-python": ("cv2",),
    "opencv-contrib-python-headless": ("cv2",),
    "pillow": ("PIL",),
    "pyyaml": ("yaml",),
    "scikit-image": ("skimage",),
    "scikit-learn": ("sklearn",),
    "beautifulsoup4": ("bs4",),
    "python-dateutil": ("dateutil",),
    "cupy-cuda12x": ("cupy",),
    "cupy-cuda11x": ("cupy",),
    "cupy-cuda13x": ("cupy",),
    "cuda-toolkit": (),
    "tensorrt": (),
    "tensorrt-rtx": (),
    "tensorrt-cu13": ("tensorrt",),
    "tensorrt-cu13-libs": ("tensorrt_libs",),
    "tensorrt-cu13-bindings": ("tensorrt_bindings",),
    "tensorrt-rtx-cu13": ("tensorrt_rtx",),
    "tensorrt-rtx-cu13-libs": ("tensorrt_rtx_libs",),
    "tensorrt-rtx-cu13-bindings": ("tensorrt_rtx_bindings",),
    "torch-tensorrt": ("torch_tensorrt",),
    "torch-tensorrt-rtx": ("torch_tensorrt",),
}


class LockCheckError(Exception):
    """Raised when a manifest or lock file violates the runtime lock contract."""


class LockBuildError(Exception):
    """Raised when lock generation cannot obtain real metadata or hashes."""


@dataclass(frozen=True)
class LockPackage:
    """One pinned, hashed distribution entry in a lock file.

    ``artifact_kind`` is generation metadata (not serialized on requirement lines);
    parsed lock lines default to ``"wheel"``.  Only allowlisted distributions may be
    marked ``"sdist"``.
    """

    name: str
    version: str
    sha256: str
    artifact_kind: str = "wheel"

    def __post_init__(self) -> None:
        if canonical_name(self.name) != self.name:
            raise LockCheckError(f"lock package name must be canonical (PEP 503): {self.name!r}")
        if not self.version or not _PIN_RE.match(f"{self.name}=={self.version}"):
            raise LockCheckError(f"invalid pinned version for {self.name!r}: {self.version!r}")
        if not _SHA256_RE.match(self.sha256):
            raise LockCheckError(f"invalid sha256 for {self.name}=={self.version}: {self.sha256!r}")
        if self.artifact_kind not in {"wheel", "sdist"}:
            raise LockCheckError(
                f"invalid artifact kind for {self.name}=={self.version}: {self.artifact_kind!r}"
            )


@dataclass(frozen=True)
class TargetSpec:
    """Parsed lock target ``platform-arch-pyNNN``."""

    key: str
    platform: str
    arch: str
    python_major: int
    python_minor: int

    @property
    def python_mm(self) -> str:
        return f"{self.python_major}.{self.python_minor}"

    @property
    def python_nodot(self) -> str:
        return f"{self.python_major}{self.python_minor}"

    @property
    def cp_tag(self) -> str:
        return f"cp{self.python_nodot}"


@dataclass(frozen=True)
class CheckSummary:
    entries: int
    locks: int
    packages: int
    source_distributions: int = 0


@dataclass(frozen=True)
class GenerationResult:
    targets: tuple[str, ...]
    written: tuple[str, ...]
    packages: int


def canonical_name(name: str) -> str:
    """PEP 503 canonical distribution name (lowercase, runs of ``-_.`` -> ``-``)."""

    stripped = str(name or "").strip()
    if not stripped or not _DIST_NAME_RE.match(stripped):
        raise LockCheckError(f"invalid distribution name: {name!r}")
    return re.sub(r"[-_.]+", "-", stripped).lower()


def parse_pin(pin: str) -> tuple[str, str]:
    """Parse a manifest ``name==version`` pin into ``(canonical_name, version)``."""

    if not isinstance(pin, str):
        raise LockCheckError(f"pin must be a string, got {type(pin).__name__}")
    text = pin.strip()
    if text != pin or "://" in text or any(ch.isspace() for ch in text):
        raise LockCheckError(f"invalid pin: {pin!r}")
    match = _PIN_RE.match(text)
    if not match:
        raise LockCheckError(f"pin must be exact name==version: {pin!r}")
    return canonical_name(match.group("name")), match.group("version")


def parse_requirement_line(line: str, *, source: str = "<lock>", line_number: int = 0) -> LockPackage:
    """Parse one ``name==version --hash=sha256:<hex>`` lock line."""

    text = line.strip()
    match = _LOCK_LINE_RE.match(text)
    if not match:
        where = f"{source}:{line_number}" if line_number else source
        if "==" not in text:
            raise LockCheckError(f"{where}: requirement is not pinned with '==': {line!r}")
        if "--hash=" not in text:
            raise LockCheckError(f"{where}: requirement has no --hash: {line!r}")
        raise LockCheckError(
            f"{where}: malformed requirement (expected 'name==version --hash=sha256:<64 hex>'): {line!r}"
        )
    name = canonical_name(match.group("name"))
    return LockPackage(name=name, version=match.group("version"), sha256=match.group("sha256"))


def parse_lock_text(text: str, *, source: str = "<lock>") -> list[LockPackage]:
    """Parse a committed requirements lock, rejecting unpinned, unhashed or duplicate lines."""

    if not isinstance(text, str):
        raise LockCheckError(f"{source}: lock content must be text")
    packages: list[LockPackage] = []
    seen: dict[str, int] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        package = parse_requirement_line(raw_line, source=source, line_number=line_number)
        if package.name in seen:
            raise LockCheckError(
                f"{source}:{line_number}: duplicate requirement {package.name!r} "
                f"(already on line {seen[package.name]})"
            )
        seen[package.name] = line_number
        packages.append(package)
    return packages


def render_lock(packages: Iterable[LockPackage], *, header: Sequence[str] = ()) -> str:
    """Render packages as deterministic sorted lock text."""

    ordered = sorted(packages, key=lambda pkg: pkg.name)
    names = [pkg.name for pkg in ordered]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise LockCheckError(f"duplicate lock package(s): {', '.join(duplicates)}")
    lines: list[str] = []
    for raw in header:
        comment = str(raw).strip()
        if comment.startswith("#"):
            lines.append(comment)
        else:
            lines.append(f"# {comment}" if comment else "#")
    if header:
        lines.append("")
    for pkg in ordered:
        lines.append(f"{pkg.name}=={pkg.version} --hash=sha256:{pkg.sha256}")
    return "\n".join(lines) + ("\n" if lines else "")


def format_source_distributions_header(names: Iterable[str]) -> str:
    """Return the deterministic ``# source-distributions:`` lock header line."""

    canonical: list[str] = []
    for raw in names:
        name = canonical_name(raw)
        if name not in SOURCE_ONLY_ALLOWLIST:
            raise LockCheckError(
                f"source distribution {name!r} is not in SOURCE_ONLY_ALLOWLIST "
                f"({sorted(SOURCE_ONLY_ALLOWLIST)})"
            )
        if name in canonical:
            raise LockCheckError(f"duplicate source distribution in header: {name!r}")
        canonical.append(name)
    if not canonical:
        return f"{SOURCE_DISTRIBUTIONS_PREFIX} {SOURCE_NONE_VALUE}"
    return f"{SOURCE_DISTRIBUTIONS_PREFIX} {', '.join(sorted(canonical))}"


def parse_source_distributions_header(text: str, *, source: str = "<lock>") -> tuple[str, ...]:
    """Parse the mandatory ``# source-distributions:`` header line of a lock."""

    if not isinstance(text, str):
        raise LockCheckError(f"{source}: lock content must be text")
    found: list[tuple[int, str]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith(SOURCE_DISTRIBUTIONS_PREFIX):
            found.append((line_number, stripped))
    if not found:
        raise LockCheckError(
            f"{source}: missing required '{SOURCE_DISTRIBUTIONS_PREFIX}' header line"
        )
    if len(found) > 1:
        lines = ", ".join(str(line_number) for line_number, _ in found)
        raise LockCheckError(
            f"{source}: duplicate '{SOURCE_DISTRIBUTIONS_PREFIX}' header lines ({lines})"
        )
    line_number, line = found[0]
    value = line[len(SOURCE_DISTRIBUTIONS_PREFIX):].strip()
    if not value:
        raise LockCheckError(
            f"{source}:{line_number}: empty '{SOURCE_DISTRIBUTIONS_PREFIX}' header; "
            f"use '{SOURCE_NONE_VALUE}' or canonical names"
        )
    if value == SOURCE_NONE_VALUE:
        return ()
    declared: list[str] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            raise LockCheckError(
                f"{source}:{line_number}: malformed '{SOURCE_DISTRIBUTIONS_PREFIX}' list: {line!r}"
            )
        if token == SOURCE_NONE_VALUE:
            raise LockCheckError(
                f"{source}:{line_number}: '{SOURCE_NONE_VALUE}' cannot be combined with names: {line!r}"
            )
        try:
            name = canonical_name(token)
        except LockCheckError as exc:
            raise LockCheckError(f"{source}:{line_number}: invalid source name {token!r}: {exc}") from exc
        if token != name:
            raise LockCheckError(
                f"{source}:{line_number}: source distribution name must be canonical PEP 503: {token!r}"
            )
        if name in declared:
            raise LockCheckError(
                f"{source}:{line_number}: duplicate source distribution in header: {name!r}"
            )
        declared.append(name)
    return tuple(sorted(declared))


def source_distributions_for_packages(packages: Iterable[LockPackage]) -> tuple[str, ...]:
    """Return sorted source distribution names in generated packages (allowlist only)."""

    names: set[str] = set()
    for package in packages:
        if package.artifact_kind == "wheel":
            continue
        if package.artifact_kind != "sdist":
            raise LockBuildError(
                f"invalid artifact kind for {package.name!r}: {package.artifact_kind!r}"
            )
        if package.name not in SOURCE_ONLY_ALLOWLIST:
            raise LockBuildError(
                f"source distribution {package.name!r} is not in SOURCE_ONLY_ALLOWLIST "
                f"({sorted(SOURCE_ONLY_ALLOWLIST)}); refusing sdist artifact"
            )
        names.add(package.name)
    return tuple(sorted(names))


def validate_lock_source_distributions(
    text: str, packages: Iterable[LockPackage], *, source: str = "<lock>"
) -> tuple[str, ...]:
    """Check header-declared source distributions against allowlist and lock entries."""

    declared = parse_source_distributions_header(text, source=source)
    for name in declared:
        if name not in SOURCE_ONLY_ALLOWLIST:
            raise LockCheckError(
                f"{source}: header declares source distribution {name!r} outside "
                f"SOURCE_ONLY_ALLOWLIST ({sorted(SOURCE_ONLY_ALLOWLIST)})"
            )
    package_list = list(packages)
    locked_names = {package.name for package in package_list}
    for name in declared:
        if name not in locked_names:
            raise LockCheckError(
                f"{source}: header declares source distribution {name!r} "
                f"but the lock has no such requirement"
            )
    for package in package_list:
        if package.artifact_kind == "sdist" and package.name not in SOURCE_ONLY_ALLOWLIST:
            raise LockCheckError(
                f"{source}: source distribution artifact {package.name!r} is outside "
                f"SOURCE_ONLY_ALLOWLIST"
            )
        if package.name in SOURCE_ONLY_ALLOWLIST and package.name not in declared:
            raise LockCheckError(
                f"{source}: allowlisted source requirement {package.name!r} is not "
                f"declared in the '{SOURCE_DISTRIBUTIONS_PREFIX}' header"
            )
    return declared


def default_top_level_modules(dist_name: str) -> tuple[str, ...]:
    """Top-level module paths owned by a distribution."""

    name = canonical_name(dist_name)
    known = _KNOWN_TOP_LEVEL_MODULES.get(name)
    if known is not None:
        return known
    if name.startswith("nvidia-"):
        return (f"nvidia.{name[len('nvidia-'):].replace('-', '_')}",)
    if name.startswith("cuda-"):
        return (f"cuda.{name[len('cuda-'):].replace('-', '_')}",)
    return (name.replace("-", "_"),)


def _package_modules(
    package: LockPackage | str, owners: Mapping[str, Iterable[str]] | None
) -> tuple[str, tuple[str, ...]]:
    if isinstance(package, LockPackage):
        name = package.name
    else:
        name = canonical_name(package)
    if owners is not None:
        for key in (name, package if isinstance(package, str) else package.name):
            if key in owners:
                modules = tuple(str(item) for item in owners[key] if str(item))
                return name, modules
    return name, default_top_level_modules(name)


def check_module_collisions(
    packages: Iterable[LockPackage | str],
    owners: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, str]:
    """Return ``module -> distribution`` or raise when two distributions own one module.

    ``owners`` may be supplied by tests/fixtures to override the built-in map.
    """

    claimed: dict[str, str] = {}
    for package in packages:
        name, modules = _package_modules(package, owners)
        for module in modules:
            owner = claimed.get(module)
            if owner is not None and owner != name:
                raise LockCheckError(
                    f"top-level module collision: {owner!r} and {name!r} both own {module!r}"
                )
            claimed[module] = name
    return claimed


def _expected_targets_for_when(when) -> set[str]:
    suffix = f"py{when.python.replace('.', '')}"
    return {
        f"{platform}-{arch}-{suffix}"
        for platform in when.platforms
        for arch in when.arches
    }


def _entry_for_summary(entry) -> list[str]:
    return list(entry.pins)


def check_manifest_locks(
    manifest_path: str | os.PathLike,
    *,
    owners: Mapping[str, Iterable[str]] | None = None,
) -> CheckSummary:
    """Offline structural and gate check over a manifest and its declared lock files."""

    path = os.fspath(manifest_path)
    try:
        manifest = load_manifest(path)
    except ManifestError as exc:
        raise LockCheckError(str(exc)) from exc

    entries = [("channel", channel) for channel in manifest.channels]
    entries += [("stack", stack) for stack in manifest.stacks]
    root = manifest.root_dir
    errors: list[str] = []
    locks_checked = 0
    packages_checked = 0
    source_distributions_checked = 0

    for kind, entry in entries:
        expected_targets = _expected_targets_for_when(entry.when)
        for target in sorted(expected_targets):
            if target not in entry.locks:
                errors.append(
                    f"{kind} {entry.id!r}: when predicate promises lock target {target!r} "
                    f"but locks declares {sorted(entry.locks)!r}"
                )

        pins: dict[str, str] = {}
        for pin in entry.pins:
            try:
                name, version = parse_pin(pin)
            except LockCheckError as exc:
                errors.append(f"{kind} {entry.id!r}: {exc}")
                continue
            if name in pins and pins[name] != version:
                errors.append(
                    f"{kind} {entry.id!r}: conflicting pins for {name!r}: "
                    f"{pins[name]!r} and {version!r}"
                )
            pins[name] = version

        for target, relative in sorted(entry.locks.items()):
            expected_relative = f"runtime/locks/{entry.id}/{target}.txt"
            if relative != expected_relative:
                errors.append(
                    f"{kind} {entry.id!r}: lock path for {target!r} must be "
                    f"{expected_relative!r}, got {relative!r}"
                )
            full_path = os.path.join(root, *str(relative).split("/"))
            if not os.path.isfile(full_path):
                errors.append(f"{kind} {entry.id!r}: lock file is missing: {relative}")
                continue
            try:
                text = Path(full_path).read_text(encoding="utf-8")
            except OSError as exc:
                errors.append(f"{kind} {entry.id!r}: cannot read lock {relative}: {exc}")
                continue
            try:
                packages = parse_lock_text(text, source=str(relative))
            except LockCheckError as exc:
                errors.append(str(exc))
                continue
            if not packages:
                errors.append(f"{kind} {entry.id!r}: lock file has no requirements: {relative}")
                continue
            locked = {pkg.name: pkg for pkg in packages}
            for name, version in sorted(pins.items()):
                package = locked.get(name)
                if package is None:
                    errors.append(
                        f"{kind} {entry.id!r}: manifest pin {name}=={version} is missing from {relative}"
                    )
                elif package.version != version:
                    errors.append(
                        f"{kind} {entry.id!r}: manifest pin {name}=={version} differs from "
                        f"lock {package.version} in {relative}"
                    )
            try:
                declared_sources = validate_lock_source_distributions(
                    text, packages, source=str(relative)
                )
                source_distributions_checked += len(declared_sources)
            except LockCheckError as exc:
                errors.append(f"{kind} {entry.id!r}: {exc}")
            try:
                check_module_collisions(packages, owners=owners)
            except LockCheckError as exc:
                errors.append(f"{kind} {entry.id!r} ({relative}): {exc}")
            locks_checked += 1
            packages_checked += len(packages)

    if errors:
        raise LockCheckError("\n".join(errors))
    return CheckSummary(
        entries=len(entries),
        locks=locks_checked,
        packages=packages_checked,
        source_distributions=source_distributions_checked,
    )


# --- generation --------------------------------------------------------------------------


def parse_target(target: str) -> TargetSpec:
    if not isinstance(target, str):
        raise LockBuildError(f"lock target must be a string, got {type(target).__name__}")
    match = _TARGET_RE.match(target)
    if not match:
        raise LockBuildError(f"invalid lock target {target!r}; expected 'platform-arch-pyNNN'")
    digits = match.group("digits")
    if len(digits) < 2 or int(digits) <= 0:
        raise LockBuildError(f"invalid Python version in lock target: {target!r}")
    python_major = int(digits[0])
    python_minor = int(digits[1:])
    platform = match.group("platform")
    arch = match.group("arch")
    if platform not in {"linux", "win32", "darwin"}:
        raise LockBuildError(f"unsupported platform in lock target: {target!r}")
    if arch not in {"x86_64", "arm64"}:
        raise LockBuildError(f"unsupported arch in lock target: {target!r}")
    return TargetSpec(
        key=target,
        platform=platform,
        arch=arch,
        python_major=python_major,
        python_minor=python_minor,
    )


def target_platform_tags(target: TargetSpec) -> tuple[str, ...]:
    """Ordered pip ``--platform`` tags for a lock target."""

    if target.platform == "linux" and target.arch == "x86_64":
        tags = [f"manylinux_2_{minor}_x86_64" for minor in range(28, 4, -1)]
        tags += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
        return tuple(tags)
    if target.platform == "linux" and target.arch == "arm64":
        tags = [f"manylinux_2_{minor}_aarch64" for minor in range(35, 4, -1)]
        tags += ["manylinux2014_aarch64", "linux_aarch64"]
        return tuple(tags)
    if target.platform == "win32" and target.arch == "x86_64":
        return ("win_amd64",)
    if target.platform == "win32" and target.arch == "arm64":
        return ("win_arm64",)
    if target.platform == "darwin" and target.arch == "x86_64":
        return ("macosx_11_0_x86_64", "macosx_10_9_x86_64")
    if target.platform == "darwin" and target.arch == "arm64":
        return ("macosx_11_0_arm64",)
    raise LockBuildError(f"no platform tags for target {target.key!r}")


def compose_lock_packages(
    manifest_pins: Sequence[str],
    resolved_packages: Iterable[LockPackage],
    leaf_packages: Iterable[LockPackage],
) -> list[LockPackage]:
    """Merge resolver closure and explicit-only leaves, requiring every manifest pin."""

    pins: dict[str, str] = {}
    for pin in manifest_pins:
        name, version = parse_pin(pin)
        if name in pins and pins[name] != version:
            raise LockBuildError(f"conflicting manifest pins for {name!r}")
        pins[name] = version

    merged: dict[str, LockPackage] = {}

    def add(package: LockPackage) -> None:
        if not isinstance(package, LockPackage):
            raise LockBuildError(f"expected LockPackage, got {type(package).__name__}")
        existing = merged.get(package.name)
        if existing is not None:
            if existing != package:
                raise LockBuildError(
                    f"conflicting package entries for {package.name!r}: {existing} vs {package}"
                )
            return
        merged[package.name] = package

    for package in resolved_packages:
        add(package)
    for package in leaf_packages:
        add(package)

    for name, version in sorted(pins.items()):
        package = merged.get(name)
        if package is None:
            raise LockBuildError(f"manifest pin {name}=={version} was not resolved")
        if package.version != version:
            raise LockBuildError(
                f"manifest pin {name}=={version} resolved to version {package.version}"
            )
    check_module_collisions(merged.values())
    return [merged[name] for name in sorted(merged)]


# --- direct index metadata (explicit-only leaves and stack overlays) --------------------


@dataclass(frozen=True)
class _Artifact:
    filename: str
    sha256: str
    kind: str
    dist: str
    version: str
    python_tags: tuple[str, ...] = ()
    abi_tags: tuple[str, ...] = ()
    platform_tags: tuple[str, ...] = ()


def _http_get(url: str, *, attempts: int = 3, ignore_404: bool = False) -> bytes | None:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "rve-runtime-lock-builder/1"})
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and ignore_404:
                return None
            last_error = exc
            if exc.code in (400, 401, 403, 404):
                break
        except Exception as exc:  # URLError, TimeoutError, OSError, ...
            last_error = exc
        if attempt + 1 < attempts:
            time.sleep(0.5 * (attempt + 1))
    raise LockBuildError(f"network error fetching {url}: {last_error}")


def _stream_sha256(url: str, *, attempts: int = 3) -> str:
    """Hash an artifact URL whose index metadata carried no ``sha256`` fragment."""

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "rve-runtime-lock-builder/1"})
            digest = hashlib.sha256()
            with urllib.request.urlopen(request, timeout=120) as response:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
            return digest.hexdigest()
        except Exception as exc:
            last_error = exc
        if attempt + 1 < attempts:
            time.sleep(0.5 * (attempt + 1))
    raise LockBuildError(f"network error downloading {url} to compute sha256: {last_error}")


def _parse_artifact_filename(filename: str) -> tuple[str, str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    decoded = urllib.parse.unquote(filename.strip())
    lower = decoded.lower()
    if lower.endswith(".whl"):
        parts = decoded[:-4].split("-")
        if len(parts) < 5:
            return None
        dist = parts[0]
        version = parts[1]
        tags = parts[-3:]
        return (
            dist,
            version,
            "wheel",
            tuple(tags[0].split(".")),
            tuple(tags[1].split(".")),
            tuple(tags[2].split(".")),
        )
    for extension in (".tar.gz", ".zip", ".tar.bz2", ".tgz"):
        if lower.endswith(extension):
            stem = decoded[: -len(extension)]
            if "-" not in stem:
                return None
            dist, version = stem.rsplit("-", 1)
            return dist, version, "sdist", (), (), ()
    return None


def _cp_tag_version(tag: str) -> tuple[int, int] | None:
    match = re.match(r"^cp(\d)(\d+)$", tag.lower())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _py_tag_compatible(tag: str, target: TargetSpec) -> bool:
    text = tag.lower()
    if text in {target.cp_tag, f"py{target.python_nodot}", f"py{target.python_major}"}:
        return True
    if target.python_major == 3 and text == "py3":
        return True
    return False


def _abi_tag_compatible(tag: str, target: TargetSpec, python_tags: Sequence[str]) -> bool:
    text = tag.lower()
    if text in {"none", target.cp_tag}:
        return True
    if text == "abi3":
        for py_tag in python_tags:
            parsed = _cp_tag_version(py_tag)
            if parsed is None:
                continue
            major, minor = parsed
            if major == target.python_major and minor <= target.python_minor:
                return True
    return False


def _platform_tag_compatible(tag: str, target: TargetSpec) -> bool:
    text = tag.lower()
    if text == "any":
        return True
    if target.platform == "linux":
        suffix = "x86_64" if target.arch == "x86_64" else "aarch64"
        if text == f"linux_{suffix}":
            return True
        if text in {f"manylinux1_{suffix}", f"manylinux2010_{suffix}", f"manylinux2014_{suffix}"}:
            return True
        match = re.match(rf"^manylinux_(\d+)_(\d+)_{re.escape(suffix)}$", text)
        if match:
            ceiling = (2, 28) if target.arch == "x86_64" else (2, 35)
            return (int(match.group(1)), int(match.group(2))) <= ceiling
        return False
    if target.platform == "win32":
        return text == ("win_amd64" if target.arch == "x86_64" else "win_arm64")
    if target.platform == "darwin":
        if not text.startswith("macosx_"):
            return False
        if target.arch == "x86_64":
            return text.endswith(("_x86_64", "_universal2", "_intel"))
        return text.endswith(("_arm64", "_universal2"))
    return False


def _artifact_compatible(artifact: _Artifact, target: TargetSpec) -> bool:
    if artifact.kind == "sdist":
        return artifact.dist in SOURCE_ONLY_ALLOWLIST
    py_ok = any(_py_tag_compatible(tag, target) for tag in artifact.python_tags)
    if not py_ok:
        return False
    abi_ok = any(
        _abi_tag_compatible(tag, target, artifact.python_tags) for tag in artifact.abi_tags
    )
    if not abi_ok:
        return False
    return any(_platform_tag_compatible(tag, target) for tag in artifact.platform_tags)


def _platform_glibc_version(platform_tags: Sequence[str]) -> tuple[int, int]:
    best = (-1, -1)
    for tag in platform_tags:
        text = tag.lower()
        if text.startswith("manylinux_") or text.startswith("manylinux"):
            match = re.match(r"^manylinux_(\d+)_(\d+)_", text)
            if match:
                candidate = (int(match.group(1)), int(match.group(2)))
            elif text.startswith("manylinux2014_"):
                candidate = (2, 17)
            elif text.startswith("manylinux2010_"):
                candidate = (2, 12)
            elif text.startswith("manylinux1_"):
                candidate = (2, 5)
            else:
                continue
            if candidate > best:
                best = candidate
    return best


def _artifact_sort_key(artifact: _Artifact, target: TargetSpec) -> tuple:
    if artifact.kind == "sdist":
        return (1, 0, 0, 0, 0, artifact.filename)
    plat_any = any(tag.lower() == "any" for tag in artifact.platform_tags)
    if target.cp_tag in {tag.lower() for tag in artifact.python_tags}:
        py_rank = 0
    elif any(_cp_tag_version(tag) is not None for tag in artifact.python_tags):
        py_rank = 1
    else:
        py_rank = 2
    glibc = _platform_glibc_version(artifact.platform_tags)
    return (0, 1 if plat_any else 0, py_rank, -glibc[0], -glibc[1], artifact.filename)


def _artifact_from_filename(filename: str, sha256: str) -> _Artifact | None:
    if not _SHA256_RE.match(sha256 or ""):
        return None
    parsed = _parse_artifact_filename(filename)
    if parsed is None:
        return None
    dist, version, kind, py_tags, abi_tags, platform_tags = parsed
    try:
        canonical = canonical_name(dist)
    except LockCheckError:
        return None
    return _Artifact(
        filename=urllib.parse.unquote(filename.strip()),
        sha256=sha256,
        kind=kind,
        dist=canonical,
        version=version,
        python_tags=py_tags,
        abi_tags=abi_tags,
        platform_tags=platform_tags,
    )


def artifact_from_filename(filename: str, sha256: str) -> _Artifact | None:
    """Public parser for a wheel/sdist filename plus its real SHA-256 digest."""

    return _artifact_from_filename(filename, sha256)


def select_artifact(
    candidates: Iterable[_Artifact],
    target: TargetSpec,
    *,
    name: str,
    version: str,
) -> _Artifact:
    """Select the best compatible artifact, rejecting non-allowlisted sdists.

    Wheels are always preferred over sdists.  An sdist is accepted only for a name
    in :data:`SOURCE_ONLY_ALLOWLIST`; every other sdist artifact is rejected rather
    than used as a fallback.
    """

    canonical = canonical_name(name)
    compatible: dict[tuple[str, str], _Artifact] = {}
    rejected_sdists: list[str] = []
    for artifact in candidates:
        if artifact.dist != canonical:
            continue
        if artifact.version.lower() != version.lower():
            continue
        if artifact.kind == "sdist" and artifact.dist not in SOURCE_ONLY_ALLOWLIST:
            rejected_sdists.append(artifact.filename)
            continue
        if not _artifact_compatible(artifact, target):
            continue
        compatible[(artifact.filename, artifact.sha256)] = artifact
    if not compatible:
        if rejected_sdists:
            raise LockBuildError(
                f"source distribution(s) for {canonical}=={version} rejected for {target.key}: "
                f"{sorted(rejected_sdists)!r} (not in SOURCE_ONLY_ALLOWLIST "
                f"{sorted(SOURCE_ONLY_ALLOWLIST)!r})"
            )
        raise LockBuildError(
            f"no wheel artifact for {canonical}=={version} compatible with {target.key}"
        )
    return sorted(compatible.values(), key=lambda artifact: _artifact_sort_key(artifact, target))[0]


def _hash_from_fragment(url: str) -> str | None:
    fragment = urllib.parse.urlsplit(url).fragment
    for part in fragment.split("&"):
        if part.startswith("sha256="):
            value = part[len("sha256="):].lower()
            if _SHA256_RE.match(value):
                return value
    return None


def _candidates_from_pypi_json(name: str, version: str, errors: list[str]) -> list[_Artifact]:
    url = f"https://pypi.org/pypi/{urllib.parse.quote(name)}/{urllib.parse.quote(version, safe='')}/json"
    try:
        body = _http_get(url, ignore_404=True)
    except LockBuildError as exc:
        errors.append(str(exc))
        return []
    if body is None:
        return []
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"invalid JSON from {url}: {exc}")
        return []
    artifacts: list[_Artifact] = []
    for item in data.get("urls") or []:
        if not isinstance(item, dict):
            continue
        if item.get("yanked"):
            continue
        filename = item.get("filename")
        sha256 = ((item.get("digests") or {}).get("sha256") or "").lower()
        if not isinstance(filename, str):
            continue
        artifact = _artifact_from_filename(filename, sha256)
        if artifact is not None:
            artifacts.append(artifact)
    return artifacts


def _candidates_from_simple_index(
    index_url: str, name: str, errors: list[str]
) -> list[_Artifact]:
    base = index_url.rstrip("/") + "/"
    project_url = f"{base}{urllib.parse.quote(name)}/"
    try:
        body = _http_get(project_url, ignore_404=True)
    except LockBuildError as exc:
        errors.append(str(exc))
        return []
    if body is None:
        return []
    html = body.decode("utf-8", "replace")
    artifacts: list[_Artifact] = []
    anchor_re = re.compile(
        r"<a\s+[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
        re.IGNORECASE | re.DOTALL,
    )
    for match in anchor_re.finditer(html):
        href = match.group(1).strip()
        label = re.sub(r"<[^>]+>", "", match.group(2)).strip()
        absolute = urllib.parse.urljoin(project_url, href)
        filename = label or urllib.parse.unquote(urllib.parse.urlsplit(absolute).path.rsplit("/", 1)[-1])
        sha256 = _hash_from_fragment(absolute) or ""
        artifact = _artifact_from_filename(filename, sha256)
        if artifact is not None:
            artifacts.append(artifact)
    return artifacts


def _fetch_direct_package(
    name: str, version: str, target: TargetSpec, index_urls: Sequence[str]
) -> LockPackage:
    canonical = canonical_name(name)
    errors: list[str] = []
    candidates: list[_Artifact] = []
    candidates.extend(_candidates_from_pypi_json(canonical, version, errors))
    for index_url in index_urls:
        candidates.extend(_candidates_from_simple_index(index_url, canonical, errors))

    try:
        chosen = select_artifact(candidates, target, name=canonical, version=version)
    except LockBuildError as exc:
        detail = "; ".join([*errors, str(exc)]) if errors else str(exc)
        raise LockBuildError(
            f"cannot hash {canonical}=={version} for {target.key} from indexes "
            f"{['https://pypi.org', *index_urls]!r}: {detail}"
        ) from exc
    return LockPackage(
        name=canonical,
        version=version,
        sha256=chosen.sha256,
        artifact_kind=chosen.kind,
    )


def fetch_direct_packages(
    pins: Sequence[tuple[str, str]],
    target: TargetSpec,
    index_urls: Sequence[str],
    *,
    attempts: int = 3,
) -> list[LockPackage]:
    """Fetch real SHA-256 digests for explicit-only pins from index metadata."""

    del attempts  # retry is handled inside _http_get
    packages = [
        _fetch_direct_package(name, version, target, index_urls)
        for name, version in pins
    ]
    return sorted(packages, key=lambda pkg: pkg.name)


def pip_resolve_closure(
    requirements: Sequence[str],
    target: TargetSpec,
    index_urls: Sequence[str],
    scratch_dir: Path,
) -> list[LockPackage]:
    """Resolve a full dependency closure with ``pip install --dry-run --report``.

    pip reads only PEP 658 metadata (no wheel downloads) and reports the selected
    artifact URL and real SHA-256 digest for the requested target tags.
    """

    if not requirements:
        return []
    work = Path(scratch_dir) / f"pip-{abs(hash(tuple(requirements))) % 10**10}"
    target_dir = work / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = work / "report.json"
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--dry-run",
        "--ignore-installed",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--python-version",
        target.python_mm,
        "--implementation",
        "cp",
        "--abi",
        target.cp_tag,
        "--abi",
        "abi3",
        "--abi",
        "none",
        "--report",
        str(report_path),
        "--target",
        str(target_dir),
    ]
    for tag in target_platform_tags(target):
        command += ["--platform", tag]
    for index_url in index_urls:
        command += ["--extra-index-url", str(index_url)]
    command += list(requirements)
    try:
        completed = subprocess.run(
            command,
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=900,
        )
    except OSError as exc:
        raise LockBuildError(f"cannot start pip for {target.key}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise LockBuildError(f"pip resolution timed out for {target.key}: {exc}") from exc
    if completed.returncode != 0:
        tail = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part and part.strip()
        )[-4000:]
        raise LockBuildError(
            f"pip resolution failed for {target.key} requirements "
            f"{list(requirements)!r} (exit {completed.returncode}):\n{tail}"
        )
    if not report_path.is_file():
        raise LockBuildError(f"pip did not write a report for {target.key}: {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LockBuildError(f"cannot read pip report {report_path}: {exc}") from exc

    packages: list[LockPackage] = []
    for item in report.get("install") or []:
        metadata = item.get("metadata") or {}
        download_info = item.get("download_info") or {}
        archive_info = download_info.get("archive_info") or {}
        hashes = archive_info.get("hashes") or {}
        sha256 = (hashes.get("sha256") or "").lower()
        if not sha256:
            raw_hash = str(archive_info.get("hash") or "")
            if raw_hash.startswith("sha256="):
                sha256 = raw_hash[len("sha256="):].lower()
        if not sha256:
            url = download_info.get("url")
            if isinstance(url, str) and url:
                sha256 = _stream_sha256(url)
        name = metadata.get("name")
        version = metadata.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise LockBuildError(f"pip report entry lacks name/version: {item!r}")
        try:
            packages.append(
                LockPackage(name=canonical_name(name), version=version, sha256=sha256)
            )
        except LockCheckError as exc:
            raise LockBuildError(str(exc)) from exc
    return sorted(packages, key=lambda pkg: pkg.name)


Resolver = Callable[[Sequence[str], TargetSpec, Sequence[str], Path], list[LockPackage]]
ArtifactFetcher = Callable[[Sequence[tuple[str, str]], TargetSpec, Sequence[str]], list[LockPackage]]


def _render_entry_lock(
    entry,
    kind: str,
    target_key: str,
    packages: Sequence[LockPackage],
    *,
    source_names: Sequence[str] = (),
) -> str:
    header = [
        "Generated by scripts/build_runtime_locks.py -- do not edit by hand.",
        f"entry: {entry.id} ({kind})",
        f"target: {target_key}",
        format_source_distributions_header(source_names),
    ]
    return render_lock(packages, header=header)


def _entry_is_stack(entry) -> bool:
    return hasattr(entry, "requires_channel")


def generate_entry_lock(
    entry,
    kind: str,
    target_key: str,
    *,
    resolve: Resolver,
    fetch: ArtifactFetcher,
    scratch_dir: Path,
) -> tuple[str, list[LockPackage]]:
    target = parse_target(target_key)
    parsed_pins = [parse_pin(pin) for pin in entry.pins]
    if _entry_is_stack(entry):
        closure_pins: list[tuple[str, str]] = []
        leaf_pins = parsed_pins
    else:
        leaf_names = EXPLICIT_ONLY_DISTRIBUTIONS if getattr(entry, "kind", "") == "ncnn" else frozenset()
        closure_pins = [(name, version) for name, version in parsed_pins if name not in leaf_names]
        leaf_pins = [(name, version) for name, version in parsed_pins if name in leaf_names]

    resolved: list[LockPackage] = []
    if closure_pins:
        requirements = tuple(f"{name}=={version}" for name, version in closure_pins)
        resolved = list(resolve(requirements, target, tuple(entry.index_urls), scratch_dir))
    leaf_packages: list[LockPackage] = []
    if leaf_pins:
        leaf_packages = list(fetch(tuple(leaf_pins), target, tuple(entry.index_urls)))

    packages = compose_lock_packages(entry.pins, resolved, leaf_packages)
    source_names = source_distributions_for_packages(packages)
    return (
        _render_entry_lock(entry, kind, target_key, packages, source_names=source_names),
        packages,
    )


_PLACEHOLDER_TEXT = "# Runtime lock missing; placeholder created during generation\n"


def _materialize_placeholders(manifest_path: Path) -> tuple[Path, list[Path]]:
    """Create temporary placeholders for declared lock files absent before generation.

    ``load_manifest`` fails closed on missing lock files, so generation needs the
    declared paths to exist while the manifest is loaded; placeholders are removed
    again if generation does not overwrite them.
    """

    manifest_path = manifest_path.resolve()
    manifest_dir = manifest_path.parent
    root = manifest_dir.parent if manifest_dir.name == "runtime" else manifest_dir
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LockBuildError(f"cannot read manifest {manifest_path}: {exc}") from exc
    created: list[Path] = []
    for group in ("channels", "stacks"):
        items = data.get(group)
        if not isinstance(items, list):
            continue
        for entry in items:
            if not isinstance(entry, dict):
                continue
            locks = entry.get("locks")
            if not isinstance(locks, dict):
                continue
            for relative in locks.values():
                if not isinstance(relative, str) or relative.startswith("/") or "\\" in relative:
                    continue
                parts = relative.split("/")
                if any(part in ("", ".", "..") for part in parts):
                    continue
                full = root.joinpath(*parts)
                if full.exists():
                    continue
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(_PLACEHOLDER_TEXT, encoding="utf-8")
                created.append(full)
    return root, created


def _cleanup_placeholders(created: Sequence[Path], root: Path) -> None:
    for path in created:
        try:
            if path.is_file() and path.read_text(encoding="utf-8") == _PLACEHOLDER_TEXT:
                path.unlink()
                parent = path.parent
                while parent != root and parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
        except OSError:
            pass


def generate_locks(
    manifest_path: str | os.PathLike,
    targets: Sequence[str] | None = None,
    *,
    resolve: Resolver | None = None,
    fetch: ArtifactFetcher | None = None,
    scratch_dir: str | os.PathLike | None = None,
    write: bool = True,
) -> GenerationResult:
    """Generate deterministic lock files for the requested targets (or all declared)."""

    path = os.fspath(manifest_path)
    manifest_root, placeholders = _materialize_placeholders(Path(path))
    try:
        manifest = load_manifest(path)
    except ManifestError as exc:
        _cleanup_placeholders(placeholders, manifest_root)
        raise LockBuildError(str(exc)) from exc
    resolver = resolve or pip_resolve_closure
    fetcher = fetch or fetch_direct_packages
    root = Path(manifest.root_dir)
    work_dir: Path | None = None
    try:
        entries = [("channel", channel) for channel in manifest.channels]
        entries += [("stack", stack) for stack in manifest.stacks]
        declared_targets = sorted({target for _, entry in entries for target in entry.locks})
        requested = list(targets) if targets else declared_targets
        if not requested:
            raise LockBuildError("manifest declares no lock targets to generate")
        parsed_targets = [parse_target(target) for target in requested]
        for target in parsed_targets:
            if target.key not in declared_targets:
                raise LockBuildError(
                    f"target {target.key!r} is not declared by any manifest lock mapping "
                    f"(declared: {declared_targets!r})"
                )

        owns_scratch = scratch_dir is None
        if owns_scratch:
            work_dir = Path(tempfile.mkdtemp(prefix=".runtime-locks-scratch-", dir=str(root)))
        else:
            work_dir = Path(scratch_dir)
            work_dir.mkdir(parents=True, exist_ok=True)

        written: list[str] = []
        total_packages = 0
        try:
            for target in parsed_targets:
                for kind, entry in entries:
                    if target.key not in entry.locks:
                        continue
                    text, packages = generate_entry_lock(
                        entry,
                        kind,
                        target.key,
                        resolve=resolver,
                        fetch=fetcher,
                        scratch_dir=work_dir,
                    )
                    relative = entry.locks[target.key]
                    full_path = root.joinpath(*relative.split("/"))
                    if write:
                        full_path.parent.mkdir(parents=True, exist_ok=True)
                        full_path.write_text(text, encoding="utf-8")
                    written.append(relative)
                    total_packages += len(packages)
        finally:
            if owns_scratch and work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)
        return GenerationResult(
            targets=tuple(target.key for target in parsed_targets),
            written=tuple(written),
            packages=total_packages,
        )
    finally:
        _cleanup_placeholders(placeholders, manifest_root)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="offline manifest/lock check")
    mode.add_argument(
        "--generate",
        action="store_true",
        help="resolve manifest pins and write deterministic hashed lock files",
    )
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "runtime" / "manifest.json"),
        help="path to runtime/manifest.json",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="lock target for --generate (repeatable; default: all declared targets)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.check:
            summary = check_manifest_locks(args.manifest)
            print(
                f"runtime locks OK: {summary.entries} entries, "
                f"{summary.locks} lock files, {summary.packages} hashed requirements, "
                f"{summary.source_distributions} allowed source distributions"
            )
            return 0
        result = generate_locks(
            args.manifest,
            targets=args.target or None,
            write=True,
        )
        print(
            f"generated {len(result.written)} lock files for {list(result.targets)!r} "
            f"({result.packages} hashed requirements)"
        )
        for relative in result.written:
            print(f"  {relative}")
        return 0
    except (LockCheckError, LockBuildError, ManifestError) as exc:
        print(f"runtime lock check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
