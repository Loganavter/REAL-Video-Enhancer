"""Pure runtime-channel selection from a validated manifest and a host probe.

No Qt, no subprocess, no network.  The caller supplies a :class:`HostProbe` populated
by the host/GPU probes; ``select_channel`` only compares plain data.

Backend mapping
---------------
* ``backend="pytorch"`` or ``"torch"`` (case-insensitive) selects channels with
  ``kind == "pytorch"`` whose ``provides`` contains a token ``"pytorch (<variant>)"``
  with variant ``cuda``, ``rocm``, ``xpu``, ``mps`` or ``cpu`` (or the bare token
  ``"pytorch"``).
* ``backend="ncnn"`` selects channels with ``kind == "ncnn"`` whose ``provides``
  contains ``"ncnn"``, a token starting ``"ncnn ("``, or the exact backend token.
* Any other ``backend`` value is treated as an explicit backend token and matches
  channels whose ``provides`` contains that exact string.

Selection semantics
-------------------
Backend, host platform/arch/Python-major-minor, GPU vendors, optional minimum
driver, and optional minimum compute capability are checked first.  Among matching
channels the highest ``when.priority`` wins; ties are broken by the lexicographically
smallest ``id`` (for identical priorities, sorted ascending by id).  If that chosen
channel has no lock for the probe target (``platform-arch-pyNNN``, with ``arm64`` /
``x86_64`` as canonical arch tokens; ``aarch64`` / ``amd64`` target keys are also
accepted as aliases) or the lock file is missing, selection refuses rather than
falling back to a different channel.  A disk-space shortfall refuses with
``required_bytes`` set to the chosen channel's ``verified_size_bytes``; a selection
success also reports that size as ``required_bytes``.  Any no-match refusal returns
``channel_id=None`` and ``required_bytes=0``.

GPU vendor predicate: an empty ``gpu_vendors`` list skips the vendor check; a list
containing ``"cpu"`` matches only when the probe reports no GPU vendors; otherwise at
least one predicate vendor must be present in ``probe.gpu_vendors`` (case-insensitive).
An unknown probe driver or compute capability fails a non-``None`` minimum requirement.

A hidden diagnostic override can force one manifest channel id via
``override_channel_id`` (keyword or fourth positional argument; the plan's
three-argument signature stays unchanged).  The override still validates existence,
backend/host compatibility, lock presence and disk space and refuses explicitly when
any check fails.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .manifest import (
    Channel,
    ManifestError,
    RuntimeManifest,
    _safe_join_relative,
    normalize_arch,
    normalize_platform,
)

_PYTORCH_PROVIDES_RE = re.compile(r"^pytorch(?: \((?:cuda|rocm|xpu|mps|cpu)\))?$")
_PYTHON_PROBE_RE = re.compile(r"^(\d+)\.(\d+)(?:\.\d+)?$")
_DRIVER_PROBE_RE = re.compile(r"^\d+(?:\.\d+)*$")


@dataclass(frozen=True)
class HostProbe:
    platform: str
    arch: str
    python_version: str
    gpu_vendors: frozenset[str]
    compute_capability: tuple[int, int] | None
    driver_version: str | None
    disk_free_bytes: int
    #: Display-only hardware model names (e.g. ``NVIDIA GeForce RTX 4060 Ti``). Selection ignores them.
    gpu_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class SelectionResult:
    channel_id: str | None
    reason: str
    required_bytes: int


def _python_major_minor(python_version: object) -> tuple[int, int] | None:
    if not isinstance(python_version, str):
        return None
    text = python_version.strip().lower()
    match = _PYTHON_PROBE_RE.match(text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _parse_dotted(version: object) -> tuple[int, ...] | None:
    if not isinstance(version, str):
        return None
    text = version.strip()
    if not _DRIVER_PROBE_RE.match(text):
        return None
    return tuple(int(part) for part in text.split("."))


def _dotted_ge(actual: object, minimum: str) -> bool:
    actual_parts = _parse_dotted(actual)
    minimum_parts = _parse_dotted(minimum)
    if actual_parts is None or minimum_parts is None:
        return False
    width = max(len(actual_parts), len(minimum_parts))
    padded_actual = actual_parts + (0,) * (width - len(actual_parts))
    padded_minimum = minimum_parts + (0,) * (width - len(minimum_parts))
    return padded_actual >= padded_minimum


def _backend_matches(channel: Channel, backend: str) -> bool:
    if not isinstance(backend, str) or not backend.strip():
        return False
    normalized_backend = backend.strip().lower()
    if normalized_backend in ("pytorch", "torch"):
        if channel.kind != "pytorch":
            return False
        return any(_PYTORCH_PROVIDES_RE.match(token) for token in channel.provides)
    if normalized_backend == "ncnn":
        if channel.kind != "ncnn":
            return False
        return any(
            token == "ncnn" or token.startswith("ncnn (") or token == backend
            for token in channel.provides
        )
    return backend in channel.provides


def _vendor_rejection(channel: Channel, probe: HostProbe) -> str | None:
    required = channel.when.gpu_vendors
    if not required:
        return None
    probe_vendors = {
        vendor.strip().lower()
        for vendor in probe.gpu_vendors
        if isinstance(vendor, str) and vendor.strip()
    }
    gpu_vendors = {vendor for vendor in probe_vendors if vendor != "cpu"}
    if required == ("cpu",):
        if gpu_vendors:
            return f"requires CPU-only host but GPU vendor(s) present: {', '.join(sorted(gpu_vendors))}"
        return None
    matched = sorted(set(required) & probe_vendors)
    if not matched:
        if not probe_vendors:
            return f"requires GPU vendor {'/'.join(required)} but host reports no GPU vendor"
        return (
            f"requires GPU vendor {'/'.join(required)}; host reports "
            f"{', '.join(sorted(probe_vendors))}"
        )
    return None


def _host_rejection(channel: Channel, probe: HostProbe, backend: str) -> str | None:
    if not isinstance(backend, str) or not backend.strip():
        return "invalid backend token"
    if not _backend_matches(channel, backend):
        return (
            f"backend {backend!r} is not provided by kind {channel.kind!r} "
            f"with provides={list(channel.provides)!r}"
        )

    platform = normalize_platform(probe.platform)
    if platform not in channel.when.platforms:
        return (
            f"platform {platform or '<empty>'!r} not supported "
            f"(supports {list(channel.when.platforms)!r})"
        )
    arch = normalize_arch(probe.arch)
    if arch not in channel.when.arches:
        return (
            f"arch {arch or '<empty>'!r} not supported "
            f"(supports {list(channel.when.arches)!r})"
        )

    parsed_python = _python_major_minor(probe.python_version)
    if parsed_python is None:
        return f"invalid host python_version {probe.python_version!r}"
    python_mm = f"{parsed_python[0]}.{parsed_python[1]}"
    if channel.when.python != python_mm:
        return f"Python {python_mm} does not match required {channel.when.python}"

    vendor_reason = _vendor_rejection(channel, probe)
    if vendor_reason is not None:
        return vendor_reason

    if channel.when.min_driver is not None:
        minimum = channel.when.min_driver
        if probe.driver_version is None:
            return f"driver version unknown; minimum {minimum} required"
        if _parse_dotted(probe.driver_version) is None:
            return f"invalid host driver_version {probe.driver_version!r}; minimum {minimum} required"
        if not _dotted_ge(probe.driver_version, minimum):
            return f"driver {probe.driver_version} is below minimum {minimum}"

    if channel.when.min_compute_capability is not None:
        minimum_cc = channel.when.min_compute_capability
        minimum_text = f"{minimum_cc[0]}.{minimum_cc[1]}"
        cc = probe.compute_capability
        if cc is None:
            return f"compute capability unknown; minimum {minimum_text} required"
        try:
            if (
                isinstance(cc, (tuple, list))
                and len(cc) == 2
                and not isinstance(cc[0], bool)
                and not isinstance(cc[1], bool)
            ):
                actual_cc = (int(cc[0]), int(cc[1]))
            else:
                raise ValueError
        except (TypeError, ValueError):
            return f"invalid host compute capability {cc!r}; minimum {minimum_text} required"
        if actual_cc < minimum_cc:
            return f"compute capability {actual_cc[0]}.{actual_cc[1]} is below minimum {minimum_text}"

    return None


def _lock_target_candidates(probe: HostProbe, python_mm: tuple[int, int]) -> tuple[str, ...]:
    platform = normalize_platform(probe.platform)
    arch = normalize_arch(probe.arch)
    suffix = f"py{python_mm[0]}{python_mm[1]}"
    primary = f"{platform}-{arch}-{suffix}"
    candidates = [primary]
    if arch == "arm64":
        candidates.append(f"{platform}-aarch64-{suffix}")
    elif arch == "x86_64":
        candidates.append(f"{platform}-amd64-{suffix}")
    return tuple(candidates)


def _lock_rejection(
    manifest: RuntimeManifest, channel: Channel, probe: HostProbe, python_mm: tuple[int, int]
) -> str | None:
    candidates = _lock_target_candidates(probe, python_mm)
    target = next((candidate for candidate in candidates if candidate in channel.locks), None)
    if target is None:
        return (
            f"channel {channel.id!r} has no lock for probe target {'/'.join(candidates)!r}"
        )
    rel_path = channel.locks[target]
    try:
        full_path = _safe_join_relative(
            manifest.root_dir, rel_path, f"channel {channel.id!r} lock {target!r}"
        )
    except ManifestError as exc:
        return f"lock path refused for target {target!r}: {exc}"
    if os.path.islink(full_path) or not os.path.isfile(full_path):
        return (
            f"channel {channel.id!r} lock file for target {target!r} is missing: {rel_path}"
        )
    return None


def _disk_refusal(channel: Channel, probe: HostProbe, prefix: str = "") -> SelectionResult | None:
    free = probe.disk_free_bytes
    if isinstance(free, bool) or not isinstance(free, int) or free < channel.verified_size_bytes:
        label = f"{prefix}channel {channel.id!r}"
        return SelectionResult(
            None,
            (
                f"insufficient disk space for {label}: requires {channel.verified_size_bytes} bytes, "
                f"{free} bytes free"
            ),
            channel.verified_size_bytes,
        )
    return None


def select_channel(
    manifest: RuntimeManifest,
    probe: HostProbe,
    backend: str = "pytorch",
    override_channel_id: str | None = None,
) -> SelectionResult:
    """Choose the runtime channel for ``probe`` or return a structured refusal."""

    if not isinstance(manifest, RuntimeManifest):
        raise TypeError(f"select_channel expects RuntimeManifest, got {type(manifest).__name__}")
    if not isinstance(probe, HostProbe):
        raise TypeError(f"select_channel expects HostProbe, got {type(probe).__name__}")

    if override_channel_id is not None:
        if not isinstance(override_channel_id, str) or not override_channel_id.strip():
            return SelectionResult(None, "override channel id must be a non-empty string", 0)
        channel = manifest.channel(override_channel_id)
        if channel is None:
            return SelectionResult(
                None,
                f"override channel {override_channel_id!r} is not defined in the manifest",
                0,
            )
        rejection = _host_rejection(channel, probe, backend)
        if rejection is not None:
            return SelectionResult(
                None,
                f"override channel {channel.id!r} is not compatible: {rejection}",
                0,
            )
        parsed_python = _python_major_minor(probe.python_version)
        assert parsed_python is not None
        lock_reason = _lock_rejection(manifest, channel, probe, parsed_python)
        if lock_reason is not None:
            return SelectionResult(
                None,
                f"override refused: {lock_reason}",
                0,
            )
        disk_refusal = _disk_refusal(channel, probe, prefix="override ")
        if disk_refusal is not None:
            return disk_refusal
        return SelectionResult(
            channel.id,
            f"override channel {channel.id!r} selected for backend {backend!r}",
            channel.verified_size_bytes,
        )

    if not isinstance(backend, str) or not backend.strip():
        return SelectionResult(None, f"no compatible runtime channel: invalid backend token {backend!r}", 0)

    parsed_python = _python_major_minor(probe.python_version)
    if parsed_python is None:
        return SelectionResult(
            None,
            f"no compatible runtime channel for backend {backend!r}: "
            f"invalid host python_version {probe.python_version!r}",
            0,
        )

    rejections: list[str] = []
    compatible: list[Channel] = []
    for channel in manifest.channels:
        rejection = _host_rejection(channel, probe, backend)
        if rejection is not None:
            rejections.append(f"{channel.id}: {rejection}")
        else:
            compatible.append(channel)

    if not compatible:
        detail = "; ".join(rejections) if rejections else "manifest defines no channels"
        return SelectionResult(
            None,
            f"no compatible runtime channel for backend {backend!r} on "
            f"{normalize_platform(probe.platform) or '<empty>'}/{normalize_arch(probe.arch) or '<empty>'} "
            f"Python {parsed_python[0]}.{parsed_python[1]}: {detail}",
            0,
        )

    compatible.sort(key=lambda channel: (-channel.when.priority, channel.id))
    chosen = compatible[0]

    lock_reason = _lock_rejection(manifest, chosen, probe, parsed_python)
    if lock_reason is not None:
        return SelectionResult(
            None,
            f"selected channel {chosen.id!r} refused instead of falling back: {lock_reason}",
            0,
        )

    disk_refusal = _disk_refusal(chosen, probe)
    if disk_refusal is not None:
        return disk_refusal

    return SelectionResult(
        chosen.id,
        (
            f"selected channel {chosen.id!r} for backend {backend!r} "
            f"(priority {chosen.when.priority})"
        ),
        chosen.verified_size_bytes,
    )
