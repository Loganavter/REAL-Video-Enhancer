"""Offline local storage for measured GPU build/runtime profiles (pure stdlib).

A profile is a hardware fingerprint plus measurement records for one model
configuration (architecture, parameter count, shape, precision and builder
optimization level).  The store is a small JSON file with an explicit schema
version and a bounded history per configuration, so repeated benchmarks on the
same machine replace stale samples instead of growing without bound.

Nothing here imports torch/Qt, runs subprocesses or touches the network: the
module is a data container that callers populate from measurements taken
elsewhere, and every failure degrades to an empty result rather than raising.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

SCHEMA_VERSION = 1
DEFAULT_FILENAME = "gpu-profile.json"
MAX_RECORDS_PER_KEY = 32

_HARDWARE_FIELDS = (
    "gpu_name",
    "compute_capability",
    "driver_version",
    "cuda_version",
    "tensorrt_version",
    "torch_tensorrt_version",
    "flavor",
)


def _norm_text(value: object) -> str:
    """Trim and collapse internal whitespace; None becomes an empty string."""
    if value is None:
        return ""
    text = " ".join(str(value).strip().split())
    return text


def _norm_precision(value: object) -> str:
    text = _norm_text(value).lower()
    return text or "fp16"


def _coerce_int(value: object, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            return int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                return default
            if math.isfinite(number) and number.is_integer():
                return int(number)
    return default


def _coerce_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class HardwareFingerprint:
    """Identity of the GPU and software stack a measurement was taken on."""

    gpu_name: str
    compute_capability: str = ""
    driver_version: str = ""
    cuda_version: str = ""
    tensorrt_version: str = ""
    torch_tensorrt_version: str = ""
    flavor: str = ""

    def __post_init__(self) -> None:
        for name in _HARDWARE_FIELDS:
            object.__setattr__(self, name, _norm_text(getattr(self, name)))

    def key(self) -> str:
        """Stable canonical key over the non-empty fields (case/space normalised)."""
        payload = {}
        for name in _HARDWARE_FIELDS:
            value = getattr(self, name).lower()
            if value:
                payload[name] = value
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in _HARDWARE_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping) -> "HardwareFingerprint":
        if not isinstance(data, Mapping):
            raise ValueError("hardware fingerprint must be a mapping")
        return cls(**{name: data.get(name, "") for name in _HARDWARE_FIELDS})


@dataclass(frozen=True)
class MeasurementRecord:
    """One measured build time and/or per-frame runtime for a configuration."""

    hardware: HardwareFingerprint
    model_arch: str
    params: int = 0
    width: int = 0
    height: int = 0
    precision: str = "fp16"
    opt_level: int = 3
    build_s: float | None = None
    ms_per_frame: float | None = None
    samples: int = 1
    source: str = "measured"
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        hardware = self.hardware
        if isinstance(hardware, Mapping) and not isinstance(hardware, HardwareFingerprint):
            hardware = HardwareFingerprint.from_dict(hardware)
        if not isinstance(hardware, HardwareFingerprint):
            raise TypeError("hardware must be a HardwareFingerprint or mapping")
        object.__setattr__(self, "hardware", hardware)
        object.__setattr__(self, "model_arch", _norm_text(self.model_arch))
        object.__setattr__(self, "params", _coerce_int(self.params, 0))
        object.__setattr__(self, "width", _coerce_int(self.width, 0))
        object.__setattr__(self, "height", _coerce_int(self.height, 0))
        object.__setattr__(self, "precision", _norm_precision(self.precision))
        object.__setattr__(self, "opt_level", _coerce_int(self.opt_level, 3))
        object.__setattr__(self, "build_s", _coerce_float(self.build_s))
        object.__setattr__(self, "ms_per_frame", _coerce_float(self.ms_per_frame))
        samples = _coerce_int(self.samples, 1)
        object.__setattr__(self, "samples", samples if samples > 0 else 1)
        object.__setattr__(self, "source", _norm_text(self.source) or "measured")
        timestamp = _coerce_float(self.timestamp)
        object.__setattr__(self, "timestamp", timestamp if timestamp is not None else 0.0)

    def to_dict(self) -> dict:
        return {
            "hardware": self.hardware.to_dict(),
            "model_arch": self.model_arch,
            "params": self.params,
            "width": self.width,
            "height": self.height,
            "precision": self.precision,
            "opt_level": self.opt_level,
            "build_s": self.build_s,
            "ms_per_frame": self.ms_per_frame,
            "samples": self.samples,
            "source": self.source,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "MeasurementRecord":
        if not isinstance(data, Mapping):
            raise ValueError("measurement record must be a mapping")
        if "hardware" not in data:
            raise ValueError("measurement record is missing hardware")
        raw_hardware = data.get("hardware")
        if isinstance(raw_hardware, HardwareFingerprint):
            hardware = raw_hardware
        elif isinstance(raw_hardware, Mapping):
            hardware = HardwareFingerprint.from_dict(raw_hardware)
        else:
            raise ValueError("measurement record has malformed hardware")
        if not hardware.gpu_name:
            raise ValueError("measurement record hardware has no gpu_name")
        raw_arch = data.get("model_arch")
        if not isinstance(raw_arch, str) or not raw_arch.strip():
            raise ValueError("measurement record is missing model_arch")
        return cls(
            hardware=hardware,
            model_arch=raw_arch,
            params=data.get("params", 0),
            width=data.get("width", 0),
            height=data.get("height", 0),
            precision=data.get("precision", "fp16"),
            opt_level=data.get("opt_level", 3),
            build_s=data.get("build_s"),
            ms_per_frame=data.get("ms_per_frame"),
            samples=data.get("samples", 1),
            source=data.get("source", "measured"),
            timestamp=data.get("timestamp", 0.0),
        )


def parse_nvidia_smi_csv(text: str) -> dict[str, str]:
    """Parse the first GPU row from nvidia-smi's name/compute/driver/memory CSV query.

    Returns keys ``gpu_name``, ``compute_capability``, ``driver_version`` and
    ``memory_total``; empty or malformed input yields an empty dict and never
    raises.  A header row (if the caller omitted ``noheader``) is skipped.
    """
    try:
        if not isinstance(text, str) or not text.strip():
            return {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = next(csv.reader([line], skipinitialspace=True), None)
            if not row:
                continue
            fields = [field.strip() for field in row]
            if not any(fields):
                continue
            if fields[0].lower() in ("name", "gpu_name", "gpu"):
                continue
            if len(fields) != 4 or not all(fields):
                return {}
            return {
                "gpu_name": fields[0],
                "compute_capability": fields[1],
                "driver_version": fields[2],
                "memory_total": fields[3],
            }
    except Exception:
        return {}
    return {}


def _record_key(record: MeasurementRecord) -> tuple:
    return (
        record.hardware.key(),
        record.model_arch,
        record.params,
        record.width,
        record.height,
        record.precision,
        record.opt_level,
    )


class GpuProfileStore:
    """Local, offline collection of measurement records backed by one JSON file."""

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        self.path = Path(path) if path is not None else Path(DEFAULT_FILENAME)
        self._records: list[MeasurementRecord] = []

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "GpuProfileStore":
        """Read the store from disk; any missing/corrupt/incompatible file is empty."""
        store = cls(path)
        try:
            with open(store.path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
            if not isinstance(document, Mapping):
                return store
            version = document.get("version")
            if isinstance(version, bool) or not isinstance(version, int):
                return store
            if version != SCHEMA_VERSION:
                return store
            raw_records = document.get("records")
            if not isinstance(raw_records, list):
                return store
            for raw in raw_records:
                try:
                    record = MeasurementRecord.from_dict(raw)
                except Exception:
                    continue
                store.record(record)
        except Exception:
            return store
        return store

    def save(self) -> bool:
        """Atomically write the store JSON; returns False on any write failure."""
        temporary: str | None = None
        try:
            target = Path(self.path)
            parent = target.parent
            os.makedirs(parent, exist_ok=True)
            payload = {
                "version": SCHEMA_VERSION,
                "records": [record.to_dict() for record in self._records],
            }
            text = json.dumps(payload, indent=1, sort_keys=True)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{target.name or 'gpu-profile'}.",
                suffix=".tmp",
                dir=str(parent),
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, str(target))
            temporary = None
            return True
        except Exception:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            return False

    def record(self, measurement: MeasurementRecord) -> None:
        """Append a measurement, keeping only the newest cap per configuration key."""
        if not isinstance(measurement, MeasurementRecord):
            raise TypeError("measurement must be a MeasurementRecord")
        self._records.append(measurement)
        key = _record_key(measurement)
        indexes = [i for i, item in enumerate(self._records) if _record_key(item) == key]
        excess = len(indexes) - MAX_RECORDS_PER_KEY
        if excess > 0:
            for index in reversed(indexes[:excess]):
                del self._records[index]

    @staticmethod
    def _hardware_key(hardware: HardwareFingerprint | Mapping | None) -> str | None:
        if hardware is None:
            return None
        if isinstance(hardware, HardwareFingerprint):
            return hardware.key()
        if isinstance(hardware, Mapping):
            try:
                return HardwareFingerprint.from_dict(hardware).key()
            except Exception:
                return None
        return None

    def records(
        self,
        *,
        hardware: HardwareFingerprint | Mapping | None = None,
        model_arch: str | None = None,
        params: int | None = None,
        width: int | None = None,
        height: int | None = None,
        precision: str | None = None,
        opt_level: int | None = None,
        source: str | None = None,
    ) -> list[MeasurementRecord]:
        """All matching records as a fresh list; filters are exact matches."""
        if hardware is not None:
            requested_key = self._hardware_key(hardware)
            if requested_key is None:
                return []
        else:
            requested_key = None
        arch_filter = _norm_text(model_arch) if model_arch is not None else None
        precision_filter = _norm_precision(precision) if precision is not None else None
        source_filter = _norm_text(source) if source is not None else None
        matches: list[MeasurementRecord] = []
        for record in self._records:
            if requested_key is not None and record.hardware.key() != requested_key:
                continue
            if arch_filter is not None and record.model_arch != arch_filter:
                continue
            if params is not None and record.params != params:
                continue
            if width is not None and record.width != width:
                continue
            if height is not None and record.height != height:
                continue
            if precision_filter is not None and record.precision != precision_filter:
                continue
            if opt_level is not None and record.opt_level != opt_level:
                continue
            if source_filter is not None and record.source != source_filter:
                continue
            matches.append(record)
        return matches

    def _median_positive(self, attribute: str, **filters) -> float | None:
        values: list[float] = []
        for record in self.records(**filters):
            value = getattr(record, attribute)
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number) and number > 0:
                values.append(number)
        if not values:
            return None
        return float(statistics.median(values))

    def median_build_s(
        self,
        *,
        hardware: HardwareFingerprint | Mapping | None = None,
        model_arch: str | None = None,
        params: int | None = None,
        width: int | None = None,
        height: int | None = None,
        precision: str | None = None,
        opt_level: int | None = None,
        source: str | None = None,
    ) -> float | None:
        """Median finite positive ``build_s`` among matching records, else None."""
        return self._median_positive(
            "build_s",
            hardware=hardware,
            model_arch=model_arch,
            params=params,
            width=width,
            height=height,
            precision=precision,
            opt_level=opt_level,
            source=source,
        )

    def median_ms_per_frame(
        self,
        *,
        hardware: HardwareFingerprint | Mapping | None = None,
        model_arch: str | None = None,
        params: int | None = None,
        width: int | None = None,
        height: int | None = None,
        precision: str | None = None,
        opt_level: int | None = None,
        source: str | None = None,
    ) -> float | None:
        """Median finite positive ``ms_per_frame`` among matching records, else None."""
        return self._median_positive(
            "ms_per_frame",
            hardware=hardware,
            model_arch=model_arch,
            params=params,
            width=width,
            height=height,
            precision=precision,
            opt_level=opt_level,
            source=source,
        )


__all__ = [
    "DEFAULT_FILENAME",
    "MAX_RECORDS_PER_KEY",
    "SCHEMA_VERSION",
    "GpuProfileStore",
    "HardwareFingerprint",
    "MeasurementRecord",
    "parse_nvidia_smi_csv",
]
