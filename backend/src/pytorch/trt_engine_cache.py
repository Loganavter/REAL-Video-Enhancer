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

import hashlib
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

#: Manifest v2 adds ``engine_metadata`` alongside the unchanged ``engines`` map.
MANIFEST_VERSION = 2
METADATA_SCHEMA_VERSION = 1
#: Env flags that alter model-derived transforms (head padding, declared scale probe).
ENV_FASTPATH_KEYS = ("RVE_NO_HEAD_PAD", "RVE_MODEL_SCALE_PROBE")
#: Explicit opt-out of full sha256 verification on every cache hit (default: ON).
#: Set to ``0``/``false``/``no`` only for a deliberate diagnostic A/B; the cheap
#: size+mtime_ns gate alone cannot detect changed model bytes with untouched mtime.
FASTPATH_SHA256_ENV = "RVE_TRT_FASTPATH_SHA256"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_METADATA_KEYS = frozenset({
    "schema_version", "model_fingerprint", "model_scale", "arch_name",
    "param_count", "precision", "headpad", "inference_mode", "input_channels", "env",
})
_FINGERPRINT_KEYS = frozenset({"basename", "size", "mtime_ns", "sha256"})
_INFERENCE_MODES = frozenset({"spandrel", "animesr", "tspan"})
_PRECISIONS = frozenset({"fp16", "fp32"})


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


# --- manifest v2: pure-stdlib fastpath metadata ---------------------------------------------------
def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_document(directory: str | os.PathLike) -> dict:
    """Raw manifest JSON, or ``{}`` on absent/corrupt/non-object input."""
    try:
        with open(manifest_path(directory), encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    return document if isinstance(document, dict) else {}


def read_manifest_document(directory: str | os.PathLike) -> dict:
    """Validated v2 document ``{version, engines, engine_metadata}``, or ``{}``.

    Old v1, future versions, corrupt/absent files and documents with missing maps return
    ``{}`` so the caller fails closed to the full wrapper path without raising.
    """
    document = _read_document(directory)
    version = document.get("version")
    if not _is_int(version) or version != MANIFEST_VERSION:
        return {}
    engines = document.get("engines")
    metadata = document.get("engine_metadata")
    if not isinstance(engines, dict) or not isinstance(metadata, dict):
        return {}
    return {
        "version": MANIFEST_VERSION,
        "engines": {
            str(name): dict(entry)
            for name, entry in engines.items()
            if isinstance(entry, dict)
        },
        "engine_metadata": {
            str(name): dict(entry)
            for name, entry in metadata.items()
            if isinstance(entry, dict)
        },
    }


def read_engine_metadata(directory: str | os.PathLike, filename: str) -> dict | None:
    """One validated v2 metadata entry by engine filename, or None."""
    document = read_manifest_document(directory)
    if not document:
        return None
    return document["engine_metadata"].get(str(filename))


def _atomic_write_document(directory: str | os.PathLike, document: dict) -> str:
    path = manifest_path(directory)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temporary = f"{path}.tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=1, sort_keys=True)
        os.replace(temporary, path)
    except OSError:
        pass
    return path


def write_manifest_v2(
    directory: str | os.PathLike,
    engines: Mapping[str, Mapping],
    metadata: Mapping[str, Mapping] | None = None,
) -> str:
    """Atomically write a v2 manifest; ``engines`` and ``metadata`` are copied."""
    return _atomic_write_document(directory, {
        "version": MANIFEST_VERSION,
        "engines": {str(name): dict(entry) for name, entry in dict(engines).items()},
        "engine_metadata": {
            str(name): (dict(entry) if isinstance(entry, Mapping) else entry)
            for name, entry in dict(metadata or {}).items()
        },
    })


def update_engine_metadata(
    directory: str | os.PathLike, filename: str, metadata: Mapping
) -> str:
    """Record one engine's metadata, preserving every sibling entry and metadata/flavor.

    Reads the raw document so a v1 manifest is upgraded in place without dropping its
    engine entries, and never downgrades another flavor's or kind's metadata.
    """
    raw = _read_document(directory)
    engines = read_manifest(directory)
    siblings = raw.get("engine_metadata")
    metadata_map = {
        str(name): dict(entry)
        for name, entry in siblings.items()
        if isinstance(entry, dict)
    } if isinstance(siblings, dict) else {}
    metadata_map[str(filename)] = dict(metadata)
    return write_manifest_v2(directory, engines, metadata_map)


def record_built_engine(
    directory: str | os.PathLike, identity: EngineIdentity, metadata: Mapping | None = None,
) -> str:
    """Atomically record a freshly built engine identity and optional schema-1 metadata.

    Preserves every sibling engine entry, metadata entry and flavor/kind; never downgrades
    a v2 manifest to v1 and never writes metadata for an engine that was not built here.
    """
    raw = _read_document(directory)
    engines = read_manifest(directory)
    engines[identity.filename()] = identity.to_dict()
    siblings = raw.get("engine_metadata")
    metadata_map = {
        str(name): (dict(entry) if isinstance(entry, dict) else entry)
        for name, entry in siblings.items()
    } if isinstance(siblings, dict) else {}
    if metadata is not None:
        metadata_map[identity.filename()] = dict(metadata)
    return write_manifest_v2(directory, engines, metadata_map)


def fastpath_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The env flags that change model-derived transforms, in normalized string form."""
    environ = os.environ if env is None else env
    return {key: str(environ.get(key, "0")) for key in ENV_FASTPATH_KEYS}


def fastpath_sha256_on_hit(env: Mapping[str, str] | None = None) -> bool:
    """Whether every fastpath hit computes and checks the model's full sha256.

    Default is True: size+mtime_ns is the cheap first gate, and the full sha256 is then
    verified on every hit so changed model bytes with untouched size/mtime_ns can never
    reuse a stale engine. ``RVE_TRT_FASTPATH_SHA256=0`` (or ``false``/``no``) is an
    explicit opt-out for diagnostics only.
    """
    environ = os.environ if env is None else env
    return str(environ.get(FASTPATH_SHA256_ENV, "1")).lower() not in ("0", "false", "no")


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_fingerprint(model_path: str | os.PathLike, *, verify_sha256: bool = True) -> dict:
    """``{basename, size, mtime_ns, sha256}`` of the model file (sha256 optional)."""
    path = os.fspath(model_path)
    stat = os.stat(path)
    return {
        "basename": os.path.basename(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path) if verify_sha256 else "",
    }


def verify_model_fingerprint(
    recorded: Mapping, model_path: str | os.PathLike, *,
    sha256_on_hit: bool | None = None, env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Verify a recorded fingerprint against the current model file.

    Size+mtime_ns+basename is the cheap first check; sha256 is always required in the record
    and verified on every hit by default (unless ``sha256_on_hit`` is False or
    ``RVE_TRT_FASTPATH_SHA256=0``). Returns ``(ok, reason)`` with a concise fail-closed
    reason.
    """
    try:
        if set(recorded) != _FINGERPRINT_KEYS:
            return False, "incomplete or invalid model fingerprint"
        if not isinstance(recorded["basename"], str) or not recorded["basename"]:
            return False, "invalid model fingerprint basename"
        if not _is_int(recorded["size"]) or recorded["size"] < 0:
            return False, "invalid model fingerprint size"
        if not _is_int(recorded["mtime_ns"]) or recorded["mtime_ns"] < 0:
            return False, "invalid model fingerprint mtime_ns"
        if not isinstance(recorded["sha256"], str) or not _SHA256_HEX.match(recorded["sha256"]):
            return False, "invalid model fingerprint sha256"
        current = model_fingerprint(model_path, verify_sha256=False)
        if (recorded["basename"] != current["basename"]
                or recorded["size"] != current["size"]
                or recorded["mtime_ns"] != current["mtime_ns"]):
            return False, "model fingerprint size/mtime/basename changed"
        if sha256_on_hit is None:
            sha256_on_hit = fastpath_sha256_on_hit(env)
        if sha256_on_hit:
            actual = sha256_file(model_path)
            if actual != recorded["sha256"]:
                return False, "model fingerprint sha256 changed"
        return True, ""
    except (OSError, ValueError, TypeError) as error:
        return False, f"model fingerprint unavailable: {type(error).__name__}"


def build_engine_metadata(
    model_path: str | os.PathLike, *,
    model_scale: int, arch_name: str, param_count: int, precision: str,
    headpad: int, inference_mode: str, input_channels: int,
    env: Mapping[str, str] | None = None,
) -> dict:
    """Construct a schema-1 metadata entry from a real build's model facts."""
    entry = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "model_fingerprint": model_fingerprint(model_path),
        "model_scale": int(model_scale),
        "arch_name": str(arch_name or ""),
        "param_count": int(param_count),
        "precision": str(precision),
        "headpad": int(headpad),
        "inference_mode": str(inference_mode),
        "input_channels": int(input_channels),
        "env": fastpath_env(env),
    }
    _validate_metadata_entry(entry)
    return entry


def _validate_metadata_entry(entry) -> tuple[dict | None, str]:
    """Validate a schema-1 entry; returns ``(normalized_copy, "")`` or ``(None, reason)``."""
    if not isinstance(entry, dict):
        return None, "metadata entry is not an object"
    if set(entry) != _METADATA_KEYS:
        missing = sorted(_METADATA_KEYS - set(entry))
        extra = sorted(set(entry) - _METADATA_KEYS)
        return None, f"metadata fields invalid (missing={missing}, extra={extra})"
    version = entry["schema_version"]
    if not _is_int(version) or version < 1:
        return None, f"invalid metadata schema_version {version!r}"
    if version > METADATA_SCHEMA_VERSION:
        return None, f"future metadata schema_version {version}"
    fp = entry["model_fingerprint"]
    if not isinstance(fp, dict) or set(fp) != _FINGERPRINT_KEYS:
        return None, "incomplete model_fingerprint"
    if not isinstance(fp["basename"], str) or not fp["basename"]:
        return None, "invalid model_fingerprint basename"
    if not _is_int(fp["size"]) or fp["size"] < 0:
        return None, "invalid model_fingerprint size"
    if not _is_int(fp["mtime_ns"]) or fp["mtime_ns"] < 0:
        return None, "invalid model_fingerprint mtime_ns"
    if not isinstance(fp["sha256"], str) or not _SHA256_HEX.match(fp["sha256"]):
        return None, "invalid model_fingerprint sha256"
    for key, minimum in (("model_scale", 1), ("param_count", 0),
                         ("headpad", 0), ("input_channels", 1)):
        value = entry[key]
        if not _is_int(value) or value < minimum:
            return None, f"invalid {key} {value!r}"
    if not isinstance(entry["arch_name"], str):
        return None, "invalid arch_name"
    if entry["precision"] not in _PRECISIONS:
        return None, f"invalid precision {entry['precision']!r}"
    if entry["inference_mode"] not in _INFERENCE_MODES:
        return None, f"invalid inference_mode {entry['inference_mode']!r}"
    env = entry["env"]
    if not isinstance(env, dict) or set(env) != set(ENV_FASTPATH_KEYS):
        return None, "incomplete env flags"
    if any(not isinstance(env[key], str) for key in ENV_FASTPATH_KEYS):
        return None, "invalid env flags"
    return {
        "schema_version": METADATA_SCHEMA_VERSION,
        "model_fingerprint": dict(fp),
        "model_scale": int(entry["model_scale"]),
        "arch_name": entry["arch_name"],
        "param_count": int(entry["param_count"]),
        "precision": entry["precision"],
        "headpad": int(entry["headpad"]),
        "inference_mode": entry["inference_mode"],
        "input_channels": int(entry["input_channels"]),
        "env": {key: env[key] for key in ENV_FASTPATH_KEYS},
    }, ""


def select_fastpath_metadata(
    directory: str | os.PathLike, model_path: str | os.PathLike, *,
    env: Mapping[str, str] | None = None, sha256_on_hit: bool | None = None,
    log: Callable[[str], object] | None = None,
) -> tuple[dict | None, str]:
    """Resolve model metadata BEFORE wrapper/identity construction.

    Matches v2 ``engine_metadata`` entries by model basename + size/mtime_ns fingerprint (the
    engine filename itself depends on scale/headpad geometry, so a filename-keyed lookup is
    circular). Requires every matching entry to be valid, current, env-compatible and to
    agree on all model-derived fields. Returns ``(metadata, "")`` or ``(None, reason)``.
    """
    emit = log or (lambda message: None)
    try:
        with open(manifest_path(directory), encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        reason = "manifest absent"
        raw = None
    except (OSError, ValueError, TypeError):
        reason = "manifest corrupt"
        raw = None
    else:
        if not isinstance(raw, dict):
            reason = "manifest corrupt"
        else:
            version = raw.get("version")
            if not _is_int(version) or version != MANIFEST_VERSION:
                reason = f"manifest version {version!r} (expected {MANIFEST_VERSION})"
            elif not isinstance(raw.get("engines"), dict) or not isinstance(raw.get("engine_metadata"), dict):
                reason = "manifest missing engines or engine_metadata"
            else:
                reason = ""
    document = read_manifest_document(directory)
    if not document:
        emit(f"trt cache fastpath: {reason}; using full model load")
        return None, reason

    try:
        cheap = model_fingerprint(model_path, verify_sha256=False)
    except OSError as error:
        reason = f"model fingerprint unavailable: {error}"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return None, reason

    current_env = fastpath_env(env)
    found: list[dict] = []
    for name, entry in document["engine_metadata"].items():
        fp = entry.get("model_fingerprint") if isinstance(entry, dict) else None
        if not isinstance(fp, dict):
            continue
        if fp.get("basename") != cheap["basename"]:
            continue
        if fp.get("size") != cheap["size"] or fp.get("mtime_ns") != cheap["mtime_ns"]:
            continue
        valid, why = _validate_metadata_entry(entry)
        if valid is None:
            reason = f"invalid engine metadata for {name}: {why}"
            emit(f"trt cache fastpath: {reason}; using full model load")
            return None, reason
        ok, why = verify_model_fingerprint(
            valid["model_fingerprint"], model_path, sha256_on_hit=sha256_on_hit, env=env,
        )
        if not ok:
            reason = f"model fingerprint mismatch for {name}: {why}"
            emit(f"trt cache fastpath: {reason}; using full model load")
            return None, reason
        if valid["env"] != current_env:
            reason = f"fastpath env flags changed for {name}"
            emit(f"trt cache fastpath: {reason}; using full model load")
            return None, reason
        found.append(valid)

    if not found:
        reason = "no verified engine metadata for model"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return None, reason
    canonical = found[0]
    if any(entry != canonical for entry in found[1:]):
        reason = "ambiguous engine metadata: matching entries disagree"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return None, reason
    return canonical, ""


def validate_fastpath_engine(
    directory: str | os.PathLike, metadata: Mapping, identity: EngineIdentity,
    model_path: str | os.PathLike, *,
    env: Mapping[str, str] | None = None, sha256_on_hit: bool | None = None,
    log: Callable[[str], object] | None = None,
) -> tuple[bool, str]:
    """Validate the exact cached engine entry/file against verified metadata."""
    emit = log or (lambda message: None)
    valid, why = _validate_metadata_entry(metadata)
    if valid is None:
        reason = f"invalid metadata: {why}"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    ok, why = verify_model_fingerprint(
        valid["model_fingerprint"], model_path,
        sha256_on_hit=sha256_on_hit, env=env,
    )
    if not ok:
        reason = f"model fingerprint mismatch: {why}"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    if valid["env"] != fastpath_env(env):
        reason = "fastpath env flags changed"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    document = read_manifest_document(directory)
    filename = identity.filename()
    entry = document["engines"].get(filename) if document else None
    if entry is None:
        reason = f"engine entry {filename} missing from manifest"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    if entry != identity.to_dict():
        reason = f"engine identity mismatch for {filename}"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    if (valid["model_fingerprint"]["basename"] != identity.model
            or valid["precision"] != identity.precision
            or valid["headpad"] != identity.headpad
            or (identity.scale not in (None, "") and int(identity.scale) != valid["model_scale"])):
        reason = f"engine identity disagrees with metadata for {filename}"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    path = engine_file_path(directory, identity)
    if not os.path.isfile(path):
        reason = f"engine file {filename} missing"
        emit(f"trt cache fastpath: {reason}; using full model load")
        return False, reason
    return True, ""


def engine_metadata_fingerprint_ok(
    directory: str | os.PathLike, filename: str, model_path: str | os.PathLike, *,
    env: Mapping[str, str] | None = None, sha256_on_hit: bool | None = None,
    log: Callable[[str], object] | None = None,
) -> bool:
    """False when an existing engine's recorded metadata belongs to a different model.

    Entries without metadata (legacy/manifest v1) keep the historical filename-based
    behavior; entries with metadata fail closed to a rebuild on any mismatch.
    """
    emit = log or (lambda message: None)
    metadata = read_engine_metadata(directory, filename)
    if metadata is None:
        return True
    valid, why = _validate_metadata_entry(metadata)
    if valid is None:
        emit(f"trt engine metadata for {filename} invalid: {why}; rebuilding")
        return False
    if valid["env"] != fastpath_env(env):
        emit(f"trt engine metadata for {filename}: env flags changed; rebuilding")
        return False
    ok, why = verify_model_fingerprint(
        valid["model_fingerprint"], model_path, sha256_on_hit=sha256_on_hit, env=env,
    )
    if not ok:
        emit(f"trt engine metadata for {filename}: {why}; rebuilding")
    return ok


__all__ = [
    "FLAVORS",
    "FLAVOR_RTX",
    "FLAVOR_STANDARD",
    "KINDS",
    "KIND_RAW",
    "KIND_TORCHSCRIPT",
    "MANIFEST_FILENAME",
    "MANIFEST_VERSION",
    "METADATA_SCHEMA_VERSION",
    "ENV_FASTPATH_KEYS",
    "FASTPATH_SHA256_ENV",
    "EngineIdentity",
    "build_engine_metadata",
    "cached_engine_flavors",
    "cleanup_stale_engines",
    "engine_appendix",
    "engine_file_path",
    "engine_metadata_fingerprint_ok",
    "fastpath_env",
    "fastpath_sha256_on_hit",
    "has_cached_engine",
    "manifest_path",
    "model_fingerprint",
    "parse_engine_flavor",
    "parse_engine_kind",
    "parse_engine_tensorrt_version",
    "parse_engine_torch_tensorrt_version",
    "read_engine_metadata",
    "read_manifest",
    "read_manifest_document",
    "record_built_engine",
    "select_fastpath_metadata",
    "sha256_file",
    "update_engine_metadata",
    "update_manifest",
    "validate_fastpath_engine",
    "verify_model_fingerprint",
    "write_manifest",
    "write_manifest_v2",
]
