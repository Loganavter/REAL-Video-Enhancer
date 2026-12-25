"""Pure TensorRT engine identity, filenames, manifest and flavor-scoped cleanup.

The engine file name is the cache key: it has to carry every input that changes the
serialized plan or its runtime (flavor, TensorRT / torch_tensorrt versions, model,
precision, GPU, optimization level, tiling, head padding, workspace, resolution or
dynamic bounds, raw-vs-torchscript kind and the existing RVE appendix). The plan/engine
itself carries none of the build flags, which is why the name is the contract.

This module has no torch / torch_tensorrt / tensorrt / Qt imports so it can be tested
and reused by the preflight cache policy without a GPU.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, fields
from typing import Callable, Iterable, Mapping

FLAVOR_STANDARD = "standard"
FLAVOR_RTX = "rtx"
FLAVORS = (FLAVOR_STANDARD, FLAVOR_RTX)
KIND_TORCHSCRIPT = "torchscript"
KIND_RAW = "raw"
KINDS = (KIND_TORCHSCRIPT, KIND_RAW)
LEGACY_FLAVOR = FLAVOR_STANDARD

#: Graph tag for the RTX-only PReLU rewrite (see prelu_rewrite.py).
PRELU_REWRITE_TAG = "min-relu"
PRELU_REWRITE_ENV = "RVE_NO_PRELU_REWRITE"

MANIFEST_FILENAME = "trt_engine_manifest.json"


def prelu_rewrite_tag(flavor: str, env: Mapping[str, str] | None = None) -> str:
    """Engine-name tag for the RTX PReLU rewrite, or "" when the rewrite is off."""
    if str(flavor or "").strip().lower() != FLAVOR_RTX:
        return ""
    environ = os.environ if env is None else env
    if environ.get(PRELU_REWRITE_ENV, "0") == "1":
        return ""
    return PRELU_REWRITE_TAG


def _validate_flavor(flavor: str) -> str:
    text = str(flavor or "").strip().lower()
    if text not in FLAVORS:
        raise ValueError(f"unknown TensorRT flavor {flavor!r}; expected standard|rtx")
    return text


def _validate_kind(kind: str) -> str:
    text = str(kind or "").strip().lower()
    if text not in KINDS:
        raise ValueError(f"unknown TensorRT engine kind {kind!r}; expected torchscript|raw")
    return text


def engine_appendix(flavor: str, kind: str = KIND_TORCHSCRIPT, rve_version: str = "") -> str:
    """The suffix appended to a base engine name: ``_<rve>_flavor-<f>_kind-<k>.engine``.

    Keeps the historical double-extension append convention (callers pass a name ending in
    ``.engine``) while adding the flavor and raw/torchscript markers.
    """
    flavor = _validate_flavor(flavor)
    kind = _validate_kind(kind)
    parts = []
    if rve_version:
        parts.append(str(rve_version).strip("_"))
    parts.append(f"flavor-{flavor}")
    parts.append(f"kind-{kind}")
    return "_" + "_".join(parts) + ".engine"


@dataclass(frozen=True)
class EngineIdentity:
    """Everything that makes two TensorRT engine caches the same (or different)."""

    flavor: str
    tensorrt_version: str
    torch_tensorrt_version: str
    model: str
    precision: str
    resolution: str = ""
    dynamic_bounds: str = ""
    gpu: str = ""
    opt_level: int | str = ""
    tiling: str = ""
    #: True when the engine was built with TF32 disabled (strict-fp32 path, e.g. NAFNet).
    disable_tf32: bool = False
    headpad: int = 0
    prelu: str = ""
    workspace: int = 0
    kind: str = KIND_TORCHSCRIPT
    scale: float | int | str | None = None
    ensemble: bool | None = None
    variant: str = ""
    #: Existing RVE appendix version token (e.g. ``2.4.1-dev16``), without extension.
    appendix: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "flavor", _validate_flavor(self.flavor))
        object.__setattr__(self, "kind", _validate_kind(self.kind))

    @property
    def rve_version(self) -> str:
        return self.appendix

    def base_name(self) -> str:
        """The name callers hand to the handler, before the flavor/kind/RVE appendix.

        Order keeps the historical parser anchors readable by ``render_log`` / the bench
        tool: ``<model>_<precision>_<gpu>_trt-<ver>_torch_tensorrt-<ver>...``.
        """
        parts = [str(self.model or "model")]
        if self.precision:
            parts.append(str(self.precision))
        if self.gpu:
            parts.append(str(self.gpu))
        if self.tensorrt_version:
            parts.append(f"trt-{self.tensorrt_version}")
        if self.torch_tensorrt_version:
            parts.append(f"torch_tensorrt-{self.torch_tensorrt_version}")
        if self.opt_level not in ("", None):
            parts.append(f"opt-{self.opt_level}")
        if self.tiling and str(self.tiling).lower() != "none":
            parts.append(f"tiling-{self.tiling}")
        if self.disable_tf32:
            parts.append("disable_tf32")
        if self.headpad:
            parts.append(f"headpad{int(self.headpad)}")
        if self.prelu:
            parts.append(f"prelu-{self.prelu}")
        if self.workspace and int(self.workspace) > 0:
            parts.append(f"workspace-{int(self.workspace)}")
        if self.scale not in (None, ""):
            parts.append(f"scale-{self.scale}")
        if self.ensemble is not None:
            parts.append(f"ensemble-{self.ensemble}")
        if self.dynamic_bounds:
            parts.append(str(self.dynamic_bounds))
        elif self.resolution:
            parts.append(str(self.resolution))
        if self.variant:
            parts.append(str(self.variant).strip("_"))
        return "_".join(parts) + ".engine"

    def filename(self) -> str:
        return self.base_name() + engine_appendix(self.flavor, self.kind, self.appendix)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "EngineIdentity":
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in dict(data).items() if key in known})

    @property
    def key(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


_FLAVOR_RE = re.compile(r"_flavor-(standard|rtx)(?=_|\.|$)")
_KIND_RE = re.compile(r"_kind-(torchscript|raw)(?=_|\.|$)")
_RAW_LEGACY_RE = re.compile(r"_raw(?=_|\.|$)")
_TRT_VERSION_RE = re.compile(r"_trt-([^_]+?)(?=_|\.engine|$)")
_TORCH_TENSORRT_VERSION_RE = re.compile(r"_torch_tensorrt-([^_]+?)(?=_|\.engine|$)")


def parse_engine_flavor(filename: str) -> str | None:
    match = _FLAVOR_RE.search(str(filename))
    return match.group(1) if match else None


def parse_engine_kind(filename: str) -> str | None:
    text = str(filename)
    match = _KIND_RE.search(text)
    if match:
        return match.group(1)
    if _RAW_LEGACY_RE.search(text):
        return KIND_RAW
    return None


def parse_engine_tensorrt_version(filename: str) -> str | None:
    match = _TRT_VERSION_RE.search(str(filename))
    return match.group(1) if match else None


def parse_engine_torch_tensorrt_version(filename: str) -> str | None:
    match = _TORCH_TENSORRT_VERSION_RE.search(str(filename))
    return match.group(1) if match else None


_RVE_TOKEN_BEFORE_FLAVOR_RE = re.compile(
    r"_([^_]+)_flavor-(?:standard|rtx)(?:_|\.|$)"
)


def _embedded_rve_version(name: str) -> str | None:
    """The RVE version token written just before ``_flavor-`` (None when absent/not a version)."""
    match = _RVE_TOKEN_BEFORE_FLAVOR_RE.search(str(name))
    if not match:
        return None
    token = match.group(1)
    return token if re.search(r"\d+\.\d+", token) else None


def _looks_like_engine_artifact(name: str) -> bool:
    lower = str(name).lower()
    if lower == MANIFEST_FILENAME.lower():
        return False
    return (
        "tensorrt" in lower
        or "_trt-" in lower
        or "_flavor-" in lower
        or "_kind-" in lower
    )


def cleanup_stale_engines(
    directory: str | os.PathLike,
    *,
    flavor: str,
    tensorrt_version: str,
    torch_tensorrt_version: str | None = None,
    rve_version: str | None = None,
    keep_names: Iterable[str] = (),
    log: Callable[[str], object] | None = None,
) -> list[str]:
    """Remove stale engines of ONE flavor, preserving the other flavor's engines.

    A file owned by the selected flavor is stale when its TensorRT version differs, its
    torch_tensorrt version differs, or it lacks the current RVE+flavor appendix token.
    Untagged legacy engines (pre-dual-stack) are treated as standard-TensorRT engines:
    removed when standard is selected, preserved when RTX is selected. Returns the
    removed basenames.
    """
    flavor = _validate_flavor(flavor)
    directory = os.fspath(directory)
    keep = {str(name) for name in keep_names}
    removed: list[str] = []
    if not os.path.isdir(directory):
        return removed
    emit = log or (lambda message: None)
    for name in sorted(os.listdir(directory)):
        if name in keep or name.lower().endswith(".corrupt"):
            continue
        if not _looks_like_engine_artifact(name):
            continue
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        owner = parse_engine_flavor(name)
        if owner is not None and owner != flavor:
            continue
        if owner is None and flavor != LEGACY_FLAVOR:
            continue
        stale = False
        if owner is None:
            # Legacy naming has no flavor/kind markers: always stale once a stack is selected,
            # but only for the standard stack.
            stale = True
        else:
            parsed_trt = parse_engine_tensorrt_version(name)
            if tensorrt_version and parsed_trt != str(tensorrt_version):
                stale = True
            parsed_tt = parse_engine_torch_tensorrt_version(name)
            if (
                torch_tensorrt_version
                and parsed_tt is not None
                and parsed_tt != str(torch_tensorrt_version)
            ):
                stale = True
            if rve_version:
                embedded = _embedded_rve_version(name)
                if embedded is not None and embedded != str(rve_version).strip("_"):
                    stale = True
        if not stale:
            continue
        try:
            os.remove(path)
            removed.append(name)
            emit(f"Removed {path}")
        except OSError as error:
            emit(f"Failed to remove {path}: {error}")
    return removed


def engine_file_path(directory: str | os.PathLike, identity: EngineIdentity) -> str:
    """On-disk path of a compatible engine (raw plans carry the extra ``.plan`` suffix)."""
    path = os.path.join(os.fspath(directory), identity.filename())
    if identity.kind == KIND_RAW:
        return path + ".plan"
    return path


def has_cached_engine(directory: str | os.PathLike, identity: EngineIdentity) -> bool:
    """True when the exact engine identity already exists in ``directory``."""
    return os.path.exists(engine_file_path(directory, identity))


def cached_engine_flavors(
    directory: str | os.PathLike,
    identities: Mapping[str, EngineIdentity | Iterable[EngineIdentity]],
) -> tuple[str, ...]:
    """Flavors whose complete set of engine identities is already cached, in stable order.

    ``identities`` maps a flavor (``standard``/``rtx``) to one identity or every identity
    that must be present for that flavor (for example a flow engine plus its encode
    engine). A flavor is reported only when all of its listed files exist.
    """
    found: list[str] = []
    for flavor in FLAVORS:
        entry = identities.get(flavor)
        if entry is None:
            continue
        if isinstance(entry, EngineIdentity):
            items = (entry,)
        else:
            items = tuple(entry)
        if items and all(has_cached_engine(directory, identity) for identity in items):
            found.append(flavor)
    return tuple(found)


def manifest_path(directory: str | os.PathLike) -> str:
    return os.path.join(os.fspath(directory), MANIFEST_FILENAME)


def read_manifest(directory: str | os.PathLike) -> dict[str, dict]:
    """``{filename: identity-dict}``; an absent/corrupt manifest is an empty mapping."""
    try:
        with open(manifest_path(directory), encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    engines = document.get("engines") if isinstance(document, dict) else None
    if not isinstance(engines, dict):
        return {}
    return {
        str(name): dict(identity)
        for name, identity in engines.items()
        if isinstance(identity, dict)
    }


def write_manifest(
    directory: str | os.PathLike,
    identities: Mapping[str, EngineIdentity | Mapping] | Iterable[EngineIdentity],
) -> str:
    """Write the directory's engine manifest atomically; returns its path."""
    entries: dict[str, dict] = {}
    if isinstance(identities, Mapping):
        for name, identity in identities.items():
            entries[str(name)] = (
                identity.to_dict() if isinstance(identity, EngineIdentity) else dict(identity)
            )
    else:
        for identity in identities:
            entries[identity.filename()] = identity.to_dict()
    path = manifest_path(directory)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temporary = f"{path}.tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "engines": entries}, handle, indent=1, sort_keys=True)
        os.replace(temporary, path)
    except OSError:
        pass
    return path


def update_manifest(directory: str | os.PathLike, identity: EngineIdentity) -> str:
    entries = read_manifest(directory)
    entries[identity.filename()] = identity.to_dict()
    return write_manifest(directory, entries)


__all__ = [
    "FLAVORS",
    "FLAVOR_RTX",
    "FLAVOR_STANDARD",
    "KINDS",
    "KIND_RAW",
    "KIND_TORCHSCRIPT",
    "MANIFEST_FILENAME",
    "EngineIdentity",
    "cached_engine_flavors",
    "cleanup_stale_engines",
    "engine_appendix",
    "engine_file_path",
    "has_cached_engine",
    "manifest_path",
    "parse_engine_flavor",
    "parse_engine_kind",
    "parse_engine_tensorrt_version",
    "parse_engine_torch_tensorrt_version",
    "read_manifest",
    "update_manifest",
    "write_manifest",
]
