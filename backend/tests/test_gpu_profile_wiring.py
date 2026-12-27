"""Wave-2 wiring: local GPU profiles drive selection and capture real render timings.

Pure stdlib tests: no torch / torch_tensorrt / tensorrt / GPU is imported or launched.
Device probes and stack version metadata are injected, and the profile lives under
pytest's tmp_path.
"""
from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest

tf = importlib.import_module("backend.rve_backend.pytorch.trt_flavor")
select = importlib.import_module("backend.rve_backend.pytorch.trt_runtime_select")
cache = importlib.import_module("backend.rve_backend.pytorch.trt_engine_cache")
gpu = importlib.import_module("backend.rve_backend.pytorch.gpu_profile")
preflight = importlib.import_module("backend.rve_backend.pytorch.preflight")
level_adapter = importlib.import_module("backend.rve_backend.pytorch.trt_level_adapter")

PROBE = {
    "device": "NVIDIA GeForce RTX 4060 Ti",
    "capability": "8.9",
    "driver": "550.54.15",
}
VERSIONS = {
    "standard": {
        "tensorrt_version": "11.4.0.106",
        "torch_tensorrt_version": "2.15.0+cu132",
        "cuda_version": "12.4",
    },
    "rtx": {
        "tensorrt_version": "1.7.1.116",
        "torch_tensorrt_version": "2.15.0+cu134",
        "cuda_version": "12.4",
    },
}


@pytest.fixture(autouse=True)
def _restore_flavor():
    original_path = list(sys.path)
    tf.set_active_decision(None)
    try:
        yield
    finally:
        sys.path[:] = original_path
        tf.set_active_decision(None)


def _make_root(tmp_path: Path, *flavors: str) -> Path:
    for flavor in flavors:
        (tmp_path / "vendor" / tf.VENDOR_DIR_NAMES[flavor]).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _metadata(app_root: Path, flavor: str, *, trt: str, tt: str) -> None:
    root = Path(tf.vendor_root(flavor, app_root))
    if flavor == "standard":
        dists = (("tensorrt", trt), ("torch_tensorrt", tt))
    else:
        dists = (("tensorrt_rtx", trt), ("torch-tensorrt-rtx", tt))
    for name, version in dists:
        info = root / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )


def _app_with_both(tmp_path: Path) -> Path:
    app = _make_root(tmp_path, "standard", "rtx")
    _metadata(app, "standard", trt="11.4.0.106", tt="2.15.0+cu132")
    _metadata(app, "rtx", trt="1.7.1.116", tt="2.15.0+cu134")
    return app


def _probe():
    return dict(PROBE)


def _identity(flavor: str, trt: str, tt: str) -> cache.EngineIdentity:
    return cache.EngineIdentity(
        flavor=flavor,
        tensorrt_version=trt,
        torch_tensorrt_version=tt,
        model="m.pth",
        precision="fp16",
        resolution="854x480",
        gpu="NVIDIA GeForce RTX 4060 Ti",
        opt_level=5,
        tiling="full",
        headpad=0,
        workspace=0,
        appendix="2.4.1-dev16",
    )


def _hardware(flavor: str, app_root: Path, probe=None, versions=None):
    return select.build_hardware_fingerprint(
        flavor,
        app_root,
        device_probe=probe if probe is not None else _probe,
        versions=versions,
    )


def _profile_record(app_root: Path, flavor: str, **overrides):
    values = dict(
        hardware=_hardware(flavor, app_root),
        model_arch="RealESRGAN Compact",
        params=603532,
        width=854,
        height=480,
        precision="fp16",
        opt_level=3,
        build_s=10.0,
        ms_per_frame=10.0,
        samples=1,
        source="measured",
        timestamp=1.0,
    )
    values.update(overrides)
    return gpu.MeasurementRecord(**values)


def _write_profile(path: Path, records) -> Path:
    store = gpu.GpuProfileStore(path)
    for record in records:
        store.record(record)
    assert store.save() is True
    return path


def _activate_auto(app, cache_dir, **kwargs):
    return select.ensure_runtime_flavor(
        "auto",
        arch_name=kwargs.pop("arch_name", "RealESRGAN Compact"),
        params=kwargs.pop("params", 603532),
        width=kwargs.pop("width", 854),
        height=kwargs.pop("height", 480),
        frames=kwargs.pop("frames", 240),
        cache_dir=cache_dir,
        identity_factory=_identity,
        app_root=app,
        env=kwargs.pop("env", {}),
        **kwargs,
    )


# --- fingerprint construction --------------------------------------------------------------------

def test_fingerprint_uses_injected_probe_and_version_mapping_stably(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    hw = select.build_hardware_fingerprint(
        "standard", app, device_probe=lambda: dict(PROBE), versions=VERSIONS,
    )
    assert hw is not None
    assert hw == gpu.HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 4060 Ti",
        compute_capability="8.9",
        driver_version="550.54.15",
        cuda_version="12.4",
        tensorrt_version="11.4.0.106",
        torch_tensorrt_version="2.15.0+cu132",
        flavor="standard",
    )
    again = select.build_hardware_fingerprint(
        "standard", app,
        device_probe=lambda: {"gpu_name": " NVIDIA GeForce  RTX 4060 Ti ",
                              "compute_capability": "8.9",
                              "driver_version": "550.54.15"},
        versions=("11.4.0.106", "2.15.0+cu132", "12.4"),
    )
    assert again is not None and again.key() == hw.key()
    rtx = select.build_hardware_fingerprint(
        "rtx", app, device_probe=_probe, versions=VERSIONS,
    )
    assert rtx is not None and rtx.flavor == "rtx" and rtx.key() != hw.key()


def test_fingerprint_reads_vendor_metadata_and_returns_none_without_gpu(tmp_path):
    app = _app_with_both(tmp_path)
    hw = select.build_hardware_fingerprint("rtx", app, device_probe=_probe)
    assert hw is not None
    assert hw.tensorrt_version == "1.7.1.116"
    assert hw.torch_tensorrt_version == "2.15.0+cu134"
    assert hw.cuda_version == ""
    assert select.build_hardware_fingerprint(
        "standard", app, device_probe=lambda: {}, versions=VERSIONS,
    ) is None


# --- measured overrides --------------------------------------------------------------------------

def test_profile_overrides_match_exact_configuration_only(tmp_path):
    app = _app_with_both(tmp_path)
    profile = _write_profile(
        tmp_path / "gpu-profile.json",
        [
            _profile_record(app, "standard", build_s=10.0, ms_per_frame=12.0),
            _profile_record(app, "standard", build_s=20.0, ms_per_frame=14.0, timestamp=2.0),
        ],
    )
    overrides = select.profile_measured_overrides(
        profile,
        flavors=("standard", "rtx"),
        arch_name="RealESRGAN Compact",
        params=603532,
        width=854,
        height=480,
        precision="fp16",
        opt_level=3,
        app_root=app,
        device_probe=_probe,
    )
    assert overrides == ({"standard": pytest.approx(15.0)}, {"standard": pytest.approx(13.0)})

    mismatches = (
        dict(arch_name="ESRGAN"),
        dict(params=999),
        dict(width=1280),
        dict(height=720),
        dict(precision="fp32"),
        dict(opt_level=5),
        dict(opt_level=None),
        dict(device_probe=lambda: {**PROBE, "driver": "551.0"}),
        dict(device_probe=lambda: {**PROBE, "device": "RTX 4090"}),
    )
    for change in mismatches:
        kwargs = dict(
            flavors=("standard", "rtx"), arch_name="RealESRGAN Compact", params=603532,
            width=854, height=480, precision="fp16", opt_level=3, app_root=app,
            device_probe=_probe,
        )
        kwargs.update(change)
        assert select.profile_measured_overrides(profile, **kwargs) == ({}, {}), change


def test_ensure_runtime_flavor_uses_matching_profile_and_falls_back_identically(tmp_path):
    app = _app_with_both(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    default = _activate_auto(app, models)
    assert default.resolved == "rtx"
    tf.set_active_decision(None)

    # Standard measured far cheaper, RTX measured expensive: auto flips to standard.
    profile = _write_profile(
        tmp_path / "gpu-profile.json",
        [
            _profile_record(app, "standard", build_s=1.0, ms_per_frame=1.0),
            _profile_record(app, "rtx", build_s=500.0, ms_per_frame=1000.0),
        ],
    )
    measured = select.ensure_runtime_flavor(
        "auto",
        arch_name="RealESRGAN Compact",
        params=603532,
        width=854,
        height=480,
        frames=240,
        cache_dir=models,
        identity_factory=_identity,
        app_root=app,
        env={},
        profile_path=profile,
        device_probe=_probe,
        precision="fp16",
        opt_level=3,
    )
    assert measured.resolved == "standard"
    assert "standard build pays back" in measured.reason

    # A different opt level, shape or GPU sees no overrides and the historical decision.
    for extra in (
        dict(opt_level=5),
        dict(width=1280),
        dict(device_probe=lambda: {**PROBE, "driver": "551.0"}),
    ):
        tf.set_active_decision(None)
        kwargs = dict(
            arch_name="RealESRGAN Compact", params=603532, width=854, height=480,
            frames=240, cache_dir=models, identity_factory=_identity, app_root=app,
            env={}, profile_path=profile, device_probe=_probe, precision="fp16",
            opt_level=3,
        )
        kwargs.update(extra)
        decision = select.ensure_runtime_flavor("auto", **kwargs)
        assert decision.resolved == default.resolved, extra
        assert decision.reason == default.reason, extra


def test_cache_hit_and_pinned_flavor_still_win_over_measured_profile(tmp_path):
    app = _app_with_both(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    profile = _write_profile(
        tmp_path / "gpu-profile.json",
        [
            _profile_record(app, "standard", build_s=1.0, ms_per_frame=1.0),
            _profile_record(app, "rtx", build_s=500.0, ms_per_frame=1000.0),
        ],
    )
    cached_rtx = _identity("rtx", "1.7.1.116", "2.15.0+cu134")
    (models / cached_rtx.filename()).write_bytes(b"cached engine")
    cached = select.ensure_runtime_flavor(
        "auto",
        arch_name="RealESRGAN Compact",
        params=603532,
        width=854,
        height=480,
        frames=240,
        cache_dir=models,
        identity_factory=_identity,
        app_root=app,
        env={},
        profile_path=profile,
        device_probe=_probe,
        precision="fp16",
        opt_level=3,
    )
    assert cached.resolved == "rtx"
    assert "cached rtx" in cached.reason

    tf.set_active_decision(None)
    pinned = select.ensure_runtime_flavor(
        "auto",
        arch_name="RealESRGAN Compact",
        params=603532,
        width=854,
        height=480,
        frames=240,
        cache_dir=tmp_path / "no-cache",
        identity_factory=lambda *a: pytest.fail("pin must not inspect the cache"),
        app_root=app,
        env={"RVE_TRT_FLAVOR": "standard"},
        profile_path=profile,
        device_probe=_probe,
        precision="fp16",
        opt_level=3,
    )
    assert pinned.resolved == "standard"
    assert "pinned" in pinned.reason


def test_corrupt_profile_is_tolerated_and_preserves_defaults(tmp_path):
    app = _app_with_both(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    corrupt = tmp_path / "gpu-profile.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    decision = select.ensure_runtime_flavor(
        "auto",
        arch_name="RealESRGAN Compact",
        params=603532,
        width=854,
        height=480,
        frames=240,
        cache_dir=models,
        identity_factory=_identity,
        app_root=app,
        env={},
        profile_path=corrupt,
        device_probe=_probe,
        precision="fp16",
        opt_level=3,
    )
    assert decision.resolved == "rtx"
    assert "standard build wait is not paid back over the clip" in decision.reason


def test_measured_build_for_level5_matches_exact_config_and_drives_resolve_level(tmp_path):
    app = _app_with_both(tmp_path)
    profile = _write_profile(
        tmp_path / "gpu-profile.json",
        [
            gpu.MeasurementRecord(
                hardware=_hardware("standard", app),
                model_arch="ESRGAN",
                params=16700867,
                width=854,
                height=480,
                precision="fp16",
                opt_level=5,
                build_s=200.0,
                ms_per_frame=400.0,
                timestamp=1.0,
            )
        ],
    )
    measured = select.median_measured_build_s(
        profile,
        flavor="standard",
        model_arch="ESRGAN",
        params=16700867,
        width=854,
        height=480,
        precision="fp16",
        opt_level=5,
        app_root=app,
        device_probe=_probe,
    )
    assert measured == pytest.approx(200.0)
    # Default anchor prediction is over the 300 s budget at 854x480; the real build fits.
    assert level_adapter.resolve_level("auto", "ESRGAN", 16700867, 854, 480) == 3
    assert level_adapter.resolve_level(
        "auto", "ESRGAN", 16700867, 854, 480, measured_build_s=measured,
    ) == 5
    for change in (
        dict(flavor="rtx"),
        dict(opt_level=3),
        dict(width=1280),
        dict(precision="fp32"),
        dict(device_probe=lambda: {**PROBE, "capability": "8.6"}),
    ):
        kwargs = dict(
            flavor="standard", model_arch="ESRGAN", params=16700867, width=854,
            height=480, precision="fp16", opt_level=5, app_root=app,
            device_probe=_probe,
        )
        kwargs.update(change)
        assert select.median_measured_build_s(profile, **kwargs) is None, change


# --- recording -----------------------------------------------------------------------------------

def test_ms_per_frame_from_phases_prefers_model_then_up_wall():
    assert select.ms_per_frame_from_phases({"model": 12.5, "up_wall": 20.0}) == 12.5
    assert select.ms_per_frame_from_phases({"model": 0.0, "up_wall": 20.0}) == 20.0
    assert select.ms_per_frame_from_phases({"model": None}) is None
    assert select.ms_per_frame_from_phases({"model": float("nan"), "up_wall": -1}) is None
    assert select.ms_per_frame_from_phases(None) is None


def test_record_merges_measured_values_only_and_skips_unmeasured_components(tmp_path):
    profile = tmp_path / "gpu-profile.json"
    _write_profile(
        profile,
        [
            gpu.MeasurementRecord(
                hardware=select.build_hardware_fingerprint(
                    "standard", device_probe=_probe, versions=VERSIONS,
                ),
                model_arch="ESRGAN",
                params=16700867,
                width=854,
                height=480,
                precision="fp16",
                opt_level=3,
                build_s=10.0,
                ms_per_frame=100.0,
                timestamp=1.0,
            )
        ],
    )
    recorded = select.record_render_measurements(
        profile,
        [
            {
                "flavor": "standard", "model_arch": "RealESRGAN Compact", "params": 603532,
                "width": 854, "height": 480, "precision": "fp16", "opt_level": 5,
                "build_s": 2.5, "ms_per_frame": 12.0,
            },
            {
                # cache hit: no build, only the real runtime measurement is recorded
                "flavor": "rtx", "model_arch": "RealESRGAN Compact", "params": 603532,
                "width": 854, "height": 480, "precision": "fp16", "opt_level": 5,
                "build_s": None, "ms_per_frame": 25.0,
            },
            {
                # nothing measured at all -> skipped
                "flavor": "rtx", "model_arch": "RIFE46", "params": 0,
                "width": 640, "height": 360, "precision": "fp32", "opt_level": 3,
                "build_s": None, "ms_per_frame": None,
            },
            {
                # invalid placeholder values are not recorded as measurements
                "flavor": "standard", "model_arch": "ESRGAN", "params": 1,
                "width": 1, "height": 1, "precision": "fp16", "opt_level": 3,
                "build_s": float("nan"), "ms_per_frame": -3.0,
            },
        ],
        device_probe=_probe,
        versions=VERSIONS,
        timestamp=42.0,
    )
    assert len(recorded) == 2
    loaded = gpu.GpuProfileStore.load(profile)
    records = loaded.records()
    assert len(records) == 3, "existing record is preserved and only measured components added"
    assert records[0].build_s == pytest.approx(10.0)
    compact = loaded.records(model_arch="RealESRGAN Compact", opt_level=5)
    assert len(compact) == 2
    standard = [r for r in compact if r.hardware.flavor == "standard"][0]
    assert standard.hardware == select.build_hardware_fingerprint(
        "standard", device_probe=_probe, versions=VERSIONS,
    )
    assert standard.build_s == pytest.approx(2.5)
    assert standard.ms_per_frame == pytest.approx(12.0)
    assert standard.source == "measured" and standard.samples == 1
    assert standard.timestamp == pytest.approx(42.0)
    rtx = [r for r in compact if r.hardware.flavor == "rtx"][0]
    assert rtx.build_s is None
    assert rtx.ms_per_frame == pytest.approx(25.0)
    assert loaded.records(model_arch="RIFE46") == []


def test_record_tolerates_missing_dir_read_only_and_fake_store(tmp_path, caplog):
    nested = tmp_path / "missing-parent" / "gpu-profile.json"
    written = select.record_render_measurements(
        nested,
        [{
            "flavor": "standard", "model_arch": "ESRGAN", "params": 1,
            "width": 854, "height": 480, "precision": "fp16", "opt_level": 3,
            "build_s": 4.0, "ms_per_frame": None,
        }],
        device_probe=_probe,
        versions=VERSIONS,
        timestamp=5.0,
    )
    assert len(written) == 1 and nested.is_file()

    # A path that is a directory (write fails) is a logged convenience failure, not a raise.
    blocker = tmp_path / "not-a-file"
    blocker.mkdir()
    complete = select.record_render_measurements(
        blocker,
        [{
            "flavor": "standard", "model_arch": "ESRGAN", "params": 1,
            "width": 854, "height": 480, "precision": "fp16", "opt_level": 3,
            "build_s": 4.0, "ms_per_frame": 10.0,
        }],
        device_probe=_probe,
        versions=VERSIONS,
    )
    assert complete == []

    class _FailingStore:
        def __init__(self):
            self.recorded = []
            self.saved = 0

        def record(self, measurement):
            self.recorded.append(measurement)

        def save(self):
            self.saved += 1
            raise OSError("read-only filesystem")

    failing = _FailingStore()
    with caplog.at_level("WARNING"):
        result = select.record_render_measurements(
            tmp_path / "unused.json",
            [{
                "flavor": "rtx", "model_arch": "ESRGAN", "params": 1,
                "width": 854, "height": 480, "precision": "fp16", "opt_level": 3,
                "build_s": None, "ms_per_frame": 8.0,
            }],
            device_probe=_probe,
            versions=VERSIONS,
            store=failing,
        )
    assert result == []
    assert failing.saved == 1 and len(failing.recorded) == 1
    assert "render unaffected" in caplog.text


def test_record_with_no_device_probe_or_no_components_is_a_noop(tmp_path):
    profile = tmp_path / "gpu-profile.json"
    component = {
        "flavor": "standard", "model_arch": "ESRGAN", "params": 1,
        "width": 854, "height": 480, "precision": "fp16", "opt_level": 3,
        "build_s": 1.0, "ms_per_frame": None,
    }
    assert select.record_render_measurements(
        profile, [component], device_probe=lambda: {}, versions=VERSIONS,
    ) == []
    assert not profile.exists()
    assert select.record_render_measurements(
        profile, [], device_probe=_probe, versions=VERSIONS,
    ) == []
    assert not profile.exists()


def test_default_selection_without_profile_is_byte_identical():
    base = preflight.resolve_preflight(
        "auto", "RealESRGAN Compact", 603532, 854, 480, 240,
    )
    with_overrides = preflight.resolve_preflight(
        "auto", "RealESRGAN Compact", 603532, 854, 480, 240,
        measured_build_s=None, measured_ms_per_frame=None,
    )
    assert preflight.format_decision(base) == preflight.format_decision(with_overrides)
    assert base == with_overrides
    assert math.isclose(base.fast_total_s, base.fast_total_s)
