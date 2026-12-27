"""Local GPU profile store: fingerprints, bounded history, medians and nvidia-smi parsing."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "gpu_profile", Path(__file__).resolve().parents[1] / "rve_backend/pytorch/gpu_profile.py")
_gpu = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _gpu
_spec.loader.exec_module(_gpu)

SCHEMA_VERSION = _gpu.SCHEMA_VERSION
DEFAULT_FILENAME = _gpu.DEFAULT_FILENAME
MAX_RECORDS_PER_KEY = _gpu.MAX_RECORDS_PER_KEY
HardwareFingerprint = _gpu.HardwareFingerprint
MeasurementRecord = _gpu.MeasurementRecord
GpuProfileStore = _gpu.GpuProfileStore
parse_nvidia_smi_csv = _gpu.parse_nvidia_smi_csv


def hardware(**overrides):
    values = {
        "gpu_name": "NVIDIA GeForce RTX 4060 Ti",
        "compute_capability": "8.9",
        "driver_version": "550.54.15",
        "cuda_version": "12.4",
        "tensorrt_version": "10.12.0",
        "torch_tensorrt_version": "2.6.0",
        "flavor": "standard",
    }
    values.update(overrides)
    return HardwareFingerprint(**values)


def record(**overrides):
    values = {
        "hardware": hardware(),
        "model_arch": "RealESRGAN Compact",
        "params": 603532,
        "width": 854,
        "height": 480,
        "precision": "fp16",
        "opt_level": 3,
        "build_s": 38.03,
        "ms_per_frame": 10.82,
        "samples": 3,
        "source": "measured",
        "timestamp": 100.0,
    }
    values.update(overrides)
    return MeasurementRecord(**values)


def test_constants():
    assert SCHEMA_VERSION == 1
    assert DEFAULT_FILENAME == "gpu-profile.json"
    assert MAX_RECORDS_PER_KEY == 32


# --- HardwareFingerprint -----------------------------------------------------------------------

def test_fingerprint_roundtrip_and_unknown_keys():
    hw = hardware()
    data = hw.to_dict()
    assert data == {
        "gpu_name": "NVIDIA GeForce RTX 4060 Ti",
        "compute_capability": "8.9",
        "driver_version": "550.54.15",
        "cuda_version": "12.4",
        "tensorrt_version": "10.12.0",
        "torch_tensorrt_version": "2.6.0",
        "flavor": "standard",
    }
    assert HardwareFingerprint.from_dict(data) == hw
    assert HardwareFingerprint.from_dict({**data, "unexpected": 1}) == hw
    assert HardwareFingerprint.from_dict({"gpu_name": "RTX"}) == HardwareFingerprint("RTX")


def test_fingerprint_key_changes_with_each_identity_field():
    base = hardware()
    baseline = base.key()
    assert baseline == hardware(gpu_name="NVIDIA GeForce RTX 4060 Ti").key()
    for field in (
        "gpu_name",
        "compute_capability",
        "driver_version",
        "cuda_version",
        "tensorrt_version",
        "torch_tensorrt_version",
        "flavor",
    ):
        changed = hardware(**{field: "different-value"})
        assert changed.key() != baseline, field
    # Empty fields do not contribute; adding a previously empty field does.
    minimal = HardwareFingerprint("NVIDIA GeForce RTX 4060 Ti")
    assert minimal.key() != HardwareFingerprint("NVIDIA GeForce RTX 4060 Ti", flavor="rtx").key()
    assert minimal.key() == HardwareFingerprint("  nvidia GeForce   RTX 4060 Ti  ").key()


def test_fingerprint_from_dict_rejects_non_mapping():
    with pytest.raises(ValueError):
        HardwareFingerprint.from_dict([])  # type: ignore[arg-type]


# --- MeasurementRecord -------------------------------------------------------------------------

def test_measurement_roundtrip_and_missing_optional_fields():
    rec = record()
    assert MeasurementRecord.from_dict(rec.to_dict()) == rec
    legacy = MeasurementRecord.from_dict({
        "hardware": {"gpu_name": "NVIDIA GeForce RTX 4060 Ti"},
        "model_arch": "ESRGAN",
        "unknown_key": True,
    })
    assert legacy.model_arch == "ESRGAN"
    assert legacy.params == 0 and legacy.width == 0 and legacy.height == 0
    assert legacy.precision == "fp16" and legacy.opt_level == 3
    assert legacy.build_s is None and legacy.ms_per_frame is None
    assert legacy.samples == 1 and legacy.source == "measured" and legacy.timestamp == 0.0


def test_measurement_from_dict_rejects_malformed_core_records():
    for bad in (
        "nope",
        None,
        {},
        {"model_arch": "ESRGAN"},
        {"hardware": {"gpu_name": "RTX"}},
        {"hardware": {"gpu_name": "RTX"}, "model_arch": "   "},
        {"hardware": {}, "model_arch": "ESRGAN"},
        {"hardware": "RTX", "model_arch": "ESRGAN"},
    ):
        with pytest.raises(ValueError):
            MeasurementRecord.from_dict(bad)  # type: ignore[arg-type]


def test_samples_are_normalized_to_at_least_one():
    assert record(samples=0).samples == 1
    assert record(samples=-4).samples == 1
    assert record(samples="nonsense").samples == 1
    assert record(samples=5).samples == 5


# --- parse_nvidia_smi_csv ----------------------------------------------------------------------

def test_parse_nvidia_smi_csv_valid_first_gpu_row():
    text = (
        "NVIDIA GeForce RTX 4060 Ti, 8.9, 550.54.15, 16384 MiB\n"
        "NVIDIA GeForce RTX 4070, 8.9, 550.54.15, 12288 MiB\n"
    )
    assert parse_nvidia_smi_csv(text) == {
        "gpu_name": "NVIDIA GeForce RTX 4060 Ti",
        "compute_capability": "8.9",
        "driver_version": "550.54.15",
        "memory_total": "16384 MiB",
    }


def test_parse_nvidia_smi_csv_skips_header_and_handles_quotes_and_crlf():
    text = 'name, compute_cap, driver_version, memory.total\r\n"NVIDIA A100, PCIe", 8.0, 550.1, 40960 MiB\r\n'
    parsed = parse_nvidia_smi_csv(text)
    assert parsed["gpu_name"] == "NVIDIA A100, PCIe"
    assert parsed["compute_capability"] == "8.0"
    assert parsed["driver_version"] == "550.1"
    assert parsed["memory_total"] == "40960 MiB"


@pytest.mark.parametrize("text", [
    "",
    "   \n\t\n",
    "garbage",
    "NVIDIA RTX 4060 Ti, 8.9, 550.54.15",
    "NVIDIA RTX 4060 Ti, 8.9, 550.54.15, 16384 MiB, extra",
    "NVIDIA RTX 4060 Ti, , 550.54.15, 16384 MiB",
    "name, compute_cap, driver_version, memory.total",
    None,
    '"unterminated quote, 8.9, 550.54.15, 16384 MiB',
])
def test_parse_nvidia_smi_csv_empty_or_malformed_returns_empty_dict(text):
    assert parse_nvidia_smi_csv(text) == {}


# --- GpuProfileStore persistence ---------------------------------------------------------------

def test_store_default_path_and_no_directory_created_until_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = GpuProfileStore()
    assert Path(store.path) == Path(DEFAULT_FILENAME)
    assert not (tmp_path / DEFAULT_FILENAME).exists()
    nested = GpuProfileStore(tmp_path / "a" / "b" / "gpu-profile.json")
    assert not (tmp_path / "a").exists()
    assert nested.save() is True
    assert (tmp_path / "a" / "b" / "gpu-profile.json").is_file()


def test_store_save_load_roundtrip(tmp_path):
    path = tmp_path / "nested" / "gpu-profile.json"
    store = GpuProfileStore(path)
    first = record()
    second = record(hardware=hardware(flavor="rtx"), opt_level=5, build_s=1.4, ms_per_frame=20.2)
    store.record(first)
    store.record(second)
    assert store.save() is True
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["version"] == SCHEMA_VERSION
    assert len(document["records"]) == 2
    loaded = GpuProfileStore.load(path)
    assert loaded.records() == [first, second]
    # also accepts a str path
    assert GpuProfileStore.load(str(path)).records() == [first, second]


def test_store_load_missing_corrupt_or_wrong_version_is_empty_and_never_raises(tmp_path):
    assert GpuProfileStore.load(tmp_path / "missing.json").records() == []

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert GpuProfileStore.load(corrupt).records() == []

    bad_bytes = tmp_path / "bad-bytes.json"
    bad_bytes.write_bytes(b"\xff\xfe\x00")
    assert GpuProfileStore.load(bad_bytes).records() == []

    wrong_root = tmp_path / "list.json"
    wrong_root.write_text("[]", encoding="utf-8")
    assert GpuProfileStore.load(wrong_root).records() == []

    wrong_version = tmp_path / "old-version.json"
    wrong_version.write_text(
        json.dumps({"version": SCHEMA_VERSION + 1, "records": [record().to_dict()]}),
        encoding="utf-8",
    )
    assert GpuProfileStore.load(wrong_version).records() == []

    bool_version = tmp_path / "bool-version.json"
    bool_version.write_text(
        json.dumps({"version": True, "records": [record().to_dict()]}),
        encoding="utf-8",
    )
    assert GpuProfileStore.load(bool_version).records() == []

    missing_records = tmp_path / "no-records.json"
    missing_records.write_text(json.dumps({"version": SCHEMA_VERSION}), encoding="utf-8")
    assert GpuProfileStore.load(missing_records).records() == []

    # a directory path is unreadable as a file, not an exception
    assert GpuProfileStore.load(tmp_path).records() == []


def test_store_load_skips_invalid_records_and_keeps_valid_ones(tmp_path):
    good = record()
    path = tmp_path / "gpu-profile.json"
    path.write_text(json.dumps({
        "version": SCHEMA_VERSION,
        "records": [
            good.to_dict(),
            "not a record",
            {},
            {"hardware": {"gpu_name": "RTX"}, "model_arch": ""},
            {"hardware": {}, "model_arch": "ESRGAN"},
            record(model_arch="ESRGAN", timestamp=101.0).to_dict(),
        ],
    }), encoding="utf-8")
    loaded = GpuProfileStore.load(path)
    assert [r.model_arch for r in loaded.records()] == ["RealESRGAN Compact", "ESRGAN"]


def test_store_atomic_save_failure_returns_false_without_raising(tmp_path, monkeypatch):
    path = tmp_path / "gpu-profile.json"
    store = GpuProfileStore(path)
    first = record()
    store.record(first)
    assert store.save() is True
    original = path.read_text(encoding="utf-8")

    store.record(record(timestamp=200.0))

    def boom(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(_gpu.os, "replace", boom)
    assert store.save() is False
    assert path.read_text(encoding="utf-8") == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gpu-profile.json"]


def test_store_save_failure_when_target_is_a_directory(tmp_path):
    target = tmp_path / "gpu-profile.json"
    target.mkdir()
    store = GpuProfileStore(target)
    assert store.save() is False
    # temp files are cleaned up, only the directory remains
    assert [p.name for p in tmp_path.iterdir()] == ["gpu-profile.json"]
    assert target.is_dir()


def test_store_save_failure_when_parent_cannot_be_created(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where a directory would go", encoding="utf-8")
    store = GpuProfileStore(blocker / "gpu-profile.json")
    assert store.save() is False


# --- store history cap -------------------------------------------------------------------------

def test_store_caps_records_per_configuration_key():
    store = GpuProfileStore()
    for timestamp in range(MAX_RECORDS_PER_KEY + 5):
        store.record(record(timestamp=float(timestamp)))
    kept = store.records()
    assert len(kept) == MAX_RECORDS_PER_KEY
    assert [r.timestamp for r in kept] == [float(t) for t in range(5, MAX_RECORDS_PER_KEY + 5)]

    # A different configuration key keeps its own independent history.
    other = record(model_arch="ESRGAN", timestamp=999.0)
    store.record(other)
    assert len(store.records(model_arch="ESRGAN")) == 1
    assert len(store.records(model_arch="RealESRGAN Compact")) == MAX_RECORDS_PER_KEY

    # Changing any part of the configuration key starts a separate bucket.
    for overrides in (
        {"params": 1234},
        {"width": 1280},
        {"height": 720},
        {"precision": "fp8"},
        {"opt_level": 5},
        {"hardware": hardware(driver_version="551.0")},
    ):
        store.record(record(timestamp=500.0, **overrides))
    for overrides in (
        {"params": 1234},
        {"width": 1280},
        {"height": 720},
        {"precision": "fp8"},
        {"opt_level": 5},
        {"hardware": hardware(driver_version="551.0")},
    ):
        assert len(store.records(**overrides)) == 1, overrides


def test_store_record_rejects_non_measurement():
    with pytest.raises(TypeError):
        GpuProfileStore().record({"not": "a record"})  # type: ignore[arg-type]


# --- filtering ---------------------------------------------------------------------------------

def test_store_filters_are_exact_and_return_fresh_lists():
    store = GpuProfileStore()
    hw = hardware()
    compact = record()
    rtx = record(hardware=hardware(flavor="rtx"), opt_level=5, source="rtx-harness", timestamp=2.0)
    esrgan = record(model_arch="ESRGAN", params=16700867, width=1280, height=720, timestamp=3.0)
    for item in (compact, rtx, esrgan):
        store.record(item)

    assert store.records() == [compact, rtx, esrgan]
    assert store.records(hardware=hw) == [compact, esrgan]
    assert store.records(hardware=hw.to_dict()) == [compact, esrgan]
    assert store.records(hardware={"gpu_name": "Something Else"}) == []
    assert store.records(hardware=123) == []  # type: ignore[arg-type]
    assert store.records(model_arch="ESRGAN") == [esrgan]
    assert store.records(params=603532) == [compact, rtx]
    assert store.records(width=1280) == [esrgan]
    assert store.records(height=720) == [esrgan]
    assert store.records(precision="FP16") == [compact, rtx, esrgan]
    assert store.records(opt_level=5) == [rtx]
    assert store.records(source="rtx-harness") == [rtx]
    assert store.records(hardware=hw, model_arch="ESRGAN", params=16700867) == [esrgan]

    snapshot = store.records()
    snapshot.clear()
    assert len(store.records()) == 3


# --- medians -----------------------------------------------------------------------------------

def test_medians_over_finite_positive_values_and_none_without_samples():
    store = GpuProfileStore()
    assert store.median_build_s() is None
    assert store.median_ms_per_frame() is None

    for build_s, ms in (
        (10.0, 100.0),
        (30.0, 300.0),
        (20.0, 200.0),
        (-5.0, -50.0),
        (0.0, 0.0),
        (float("nan"), float("nan")),
        (float("inf"), float("inf")),
        (float("-inf"), float("-inf")),
        (None, None),
    ):
        store.record(record(build_s=build_s, ms_per_frame=ms))

    assert store.median_build_s() == pytest.approx(20.0)
    assert store.median_ms_per_frame() == pytest.approx(200.0)


def test_medians_respect_filters_and_even_count():
    store = GpuProfileStore()
    hw = hardware()
    store.record(record(build_s=10.0, ms_per_frame=10.0))
    store.record(record(build_s=20.0, ms_per_frame=20.0))
    store.record(record(build_s=30.0, ms_per_frame=30.0))
    store.record(record(build_s=40.0, ms_per_frame=40.0))
    store.record(record(model_arch="ESRGAN", build_s=1.0, ms_per_frame=2.0))
    store.record(record(hardware=hardware(flavor="rtx"), build_s=999.0, ms_per_frame=999.0))
    store.record(record(source="unmeasured", build_s=None, ms_per_frame=None))

    assert store.median_build_s() == pytest.approx(25.0)
    assert store.median_ms_per_frame() == pytest.approx(25.0)
    assert store.median_build_s(model_arch="ESRGAN") == pytest.approx(1.0)
    assert store.median_ms_per_frame(model_arch="ESRGAN") == pytest.approx(2.0)
    assert store.median_build_s(hardware=hw, model_arch="RealESRGAN Compact",
                                precision="fp16", opt_level=3) == pytest.approx(25.0)
    assert store.median_build_s(hardware=hw.to_dict(), opt_level=3) == pytest.approx(20.0)
    assert store.median_ms_per_frame(hardware=hw, opt_level=3) == pytest.approx(20.0)
    assert store.median_build_s(
        hardware=hw.to_dict(), model_arch="RealESRGAN Compact", precision="fp16", opt_level=3
    ) == pytest.approx(25.0)
    assert store.median_ms_per_frame(
        hardware=hw, model_arch="RealESRGAN Compact", precision="FP16", opt_level=3
    ) == pytest.approx(25.0)
    assert store.median_build_s(source="unmeasured") is None
    assert store.median_ms_per_frame(source="unmeasured") is None
    assert store.median_build_s(hardware={"gpu_name": "Missing"}) is None
    assert store.median_ms_per_frame(model_arch="Unknown") is None


def test_non_finite_and_negative_values_are_kept_but_never_used():
    store = GpuProfileStore()
    bad = record(build_s=float("nan"), ms_per_frame=-1.0)
    store.record(bad)
    assert store.records() == [bad]
    assert math.isnan(store.records()[0].build_s)
    assert store.median_build_s() is None
    assert store.median_ms_per_frame() is None


def test_median_survives_roundtrip(tmp_path):
    path = tmp_path / "gpu-profile.json"
    store = GpuProfileStore(path)
    for build_s, ms in ((38.0, 10.0), (42.0, 12.0), (40.0, 11.0)):
        store.record(record(build_s=build_s, ms_per_frame=ms))
    assert store.save() is True
    loaded = GpuProfileStore.load(path)
    assert loaded.median_build_s() == pytest.approx(40.0)
    assert loaded.median_ms_per_frame() == pytest.approx(11.0)
