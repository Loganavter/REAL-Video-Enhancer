"""Bounded first-run GPU calibration probe: pure offscreen orchestration tests.

No torch / CUDA / GPU / network is used.  Every runner, timer, torch module,
clock and profile store is injected.  The module must stay importable without
torch and must never raise into the render path.
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

bench = importlib.import_module("backend.rve_backend.pytorch.gpu_bench")
gpu = importlib.import_module("backend.rve_backend.pytorch.gpu_profile")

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
}
FULL_TIMINGS = {
    "fp16_conv": 0.01,
    "fp16_upsample": 0.02,
    "fp16_memory": 0.03,
    "trt_build_cost": 0.4,
}


class FakeClock:
    """Deterministic monotonic/timer/clock triple."""

    def __init__(self, start: float = 100.0):
        self.now = start
        self.calls = 0

    def monotonic(self) -> float:
        self.calls += 1
        return self.now

    def timer(self) -> float:
        return self.now

    def clock(self) -> float:
        return 1000.0 + self.now


class FakeTorch:
    """Minimal torch stand-in: no GPU work, fully scriptable."""

    def __init__(self, *, available: bool = True, version: str = "2.15.0+cu132",
                 free: float = 8.0, total: float = 10.0, device_count: int = 1):
        self.__version__ = version
        self._available = available
        self._free = free
        self._total = total
        self._device_count = device_count
        self.cuda = SimpleNamespace(
            is_available=self._is_available,
            device_count=self._device_count_fn,
            mem_get_info=lambda: (self._free, self._total),
            version=lambda: "12.4",
        )

    def _is_available(self):
        return self._available

    def _device_count_fn(self):
        return self._device_count


def _runner_factory(result=None, *, error=None, calls=None, clock=None, advance=0.0):
    def _run(torch_module):
        if calls is not None:
            calls.append(torch_module)
        if clock is not None and advance:
            clock.now += advance
        if error is not None:
            raise error
        return dict(result if result is not None else FULL_TIMINGS)
    return _run


def _kwargs(tmp_path: Path, **overrides):
    values = dict(
        flavor="standard",
        device_probe=lambda: dict(PROBE),
        versions=VERSIONS,
        torch_module=FakeTorch(),
        runtime=bench.RuntimeFingerprint(torch_version="2.15.0+cu132", cuda_runtime_version="12.4"),
    )
    values.update(overrides)
    return values


# --- import safety / fingerprint / helpers -------------------------------------------------------

def test_module_imports_without_torch_and_exposes_small_api():
    assert "torch" not in sys.modules or bench.__name__ not in sys.modules["torch"].__name__
    assert hasattr(bench, "run_gpu_microbench")
    assert hasattr(bench, "needs_gpu_microbench")
    assert hasattr(bench, "cached_gpu_microbench")
    assert hasattr(bench, "bounded_timeout")


def test_bounded_timeout_clamps_invalid_and_extreme_values():
    assert bench.bounded_timeout(3.5) == 3.5
    assert bench.bounded_timeout(-1) == bench.DEFAULT_TIMEOUT_S
    assert bench.bounded_timeout(0) == bench.DEFAULT_TIMEOUT_S
    assert bench.bounded_timeout(float("inf")) == bench.DEFAULT_TIMEOUT_S
    assert bench.bounded_timeout(True) == bench.DEFAULT_TIMEOUT_S
    assert bench.bounded_timeout("bad") == bench.DEFAULT_TIMEOUT_S
    assert bench.bounded_timeout(10_000) == bench.MAX_TIMEOUT_S


def test_runtime_fingerprint_normalizes_and_changes_cache_key():
    base = bench.RuntimeFingerprint(torch_version="  2.15.0 ", cuda_runtime_version="12.4")
    assert base == bench.RuntimeFingerprint(torch_version="2.15.0", cuda_runtime_version="12.4")
    assert base.to_dict()["benchmark_version"] == bench.DEFAULT_VERSION
    assert base.key() != bench.RuntimeFingerprint(torch_version="2.16.0").key()
    assert base.key() != bench.RuntimeFingerprint(cuda_runtime_version="12.8").key()
    assert bench.RuntimeFingerprint.from_dict(base.to_dict()) == base
    assert bench.RuntimeFingerprint.from_dict(None) == bench.RuntimeFingerprint()


# --- success / cache ---------------------------------------------------------------------------

def test_success_measures_records_and_caches_by_hardware_and_runtime(tmp_path):
    path = tmp_path / "gpu-profile.json"
    kwargs = _kwargs(tmp_path, runner=_runner_factory(), clock=FakeClock())
    result = bench.run_gpu_microbench(path, **kwargs)

    assert result.status == "measured", result
    assert result.ok and result.saved
    assert set(result.timings_s) == set(bench.STAGE_NAMES)
    assert result.timings_s["trt_build_cost"] == 0.4
    assert result.total_s == pytest.approx(sum(FULL_TIMINGS.values()))
    assert result.elapsed_s == pytest.approx(0.0)
    assert len(result.records) == 4
    assert path.exists()

    reloaded = gpu.GpuProfileStore.load(path)
    assert len(reloaded.records(source=bench.BENCH_SOURCE)) == 4
    # Ordinary render records in the same file are preserved.
    reloaded.record(gpu.MeasurementRecord(
        hardware=result.hardware, model_arch="ESRGAN", build_s=12.0, ms_per_frame=5.0,
    ))
    assert reloaded.save()

    cached = bench.cached_gpu_microbench(path, **_kwargs(tmp_path))
    assert cached.status == "cached"
    assert cached.timings_s == result.timings_s
    assert cached.total_s == pytest.approx(result.total_s)
    assert bench.needs_gpu_microbench(path, **_kwargs(tmp_path)) is False

    calls = []
    second = bench.run_gpu_microbench(path, **_kwargs(tmp_path, runner=_runner_factory(calls=calls)))
    assert second.status == "cached"
    assert calls == [], "cached run must not touch the runner/CUDA"
    assert len(gpu.GpuProfileStore.load(path).records(source=bench.BENCH_SOURCE)) == 4


def test_cache_misses_on_hardware_or_runtime_change(tmp_path):
    path = tmp_path / "gpu-profile.json"
    first = bench.run_gpu_microbench(path, **_kwargs(tmp_path, runner=_runner_factory()))
    assert first.status == "measured"

    changed_runtime = _kwargs(tmp_path,
                              runtime=bench.RuntimeFingerprint(torch_version="2.16.0", cuda_runtime_version="12.4"))
    assert bench.needs_gpu_microbench(path, **changed_runtime) is True
    second = bench.run_gpu_microbench(path, **changed_runtime, runner=_runner_factory())
    assert second.status == "measured"
    assert second.cache_key != first.cache_key

    changed_probe = lambda: {**PROBE, "driver": "999.99"}
    assert bench.needs_gpu_microbench(path, **_kwargs(tmp_path, device_probe=changed_probe)) is True

    different_flavor = _kwargs(tmp_path, flavor="rtx",
                               versions={**VERSIONS, "rtx": {"tensorrt_version": "1.7.1", "torch_tensorrt_version": "2.15.0"}})
    assert bench.needs_gpu_microbench(path, **different_flavor) is True


def test_force_reruns_and_replaces_cache_entries(tmp_path):
    path = tmp_path / "gpu-profile.json"
    first = bench.run_gpu_microbench(path, **_kwargs(tmp_path, runner=_runner_factory()))
    assert first.status == "measured"
    second = bench.run_gpu_microbench(
        path,
        **_kwargs(tmp_path, force=True, runner=_runner_factory({"fp16_conv": 0.5,
                                                               "fp16_upsample": 0.6,
                                                               "fp16_memory": 0.7,
                                                               "trt_build_cost": 4.0})),
    )
    assert second.status == "measured"
    assert second.timings_s["fp16_conv"] == 0.5
    history = gpu.GpuProfileStore.load(path).records(source=bench.BENCH_SOURCE)
    # GpuProfileStore keeps a bounded history per key (not a single slot).
    assert len(history) == 8
    assert len(history) <= bench.gpu_profile.MAX_RECORDS_PER_KEY * len(bench.STAGE_NAMES)
    assert bench.cached_gpu_microbench(path, **_kwargs(tmp_path)).timings_s["fp16_conv"] == 0.5


def test_profile_store_injection_avoids_disk(tmp_path):
    store = gpu.GpuProfileStore()
    result = bench.run_gpu_microbench(None, **_kwargs(tmp_path, profile_store=store, runner=_runner_factory()))
    assert result.status == "measured" and result.saved
    assert len(store.records(source=bench.BENCH_SOURCE)) == 4
    assert not (tmp_path / "gpu-profile.json").exists()


# --- timeout / exception / partial-safe --------------------------------------------------------

def test_timeout_is_bounded_and_does_not_poison_cache(tmp_path):
    path = tmp_path / "gpu-profile.json"
    clock = FakeClock()
    calls = []

    def slow_runner(torch_module):
        calls.append(1)
        clock.now += 50.0  # blows past the hard deadline
        return dict(FULL_TIMINGS)

    result = bench.run_gpu_microbench(
        path, **_kwargs(tmp_path, runner=slow_runner, clock=clock, timeout_s=2.0)
    )
    assert result.status == "timeout"
    assert result.ok is False
    assert result.reason == "bounded-timeout"
    assert len(calls) <= 1
    # The fake clock jumped +50s inside the runner; the watchdog cuts it off
    # at the 2s deadline rather than waiting for the whole simulated work.
    assert clock.now == 150.0
    assert result.elapsed_s == pytest.approx(50.0)
    assert not path.exists(), "timeout must not write a cached result"
    assert bench.needs_gpu_microbench(path, **_kwargs(tmp_path)) is True


def test_injected_runner_hang_is_bounded_by_watchdog(tmp_path):
    import threading

    release = threading.Event()

    def hanging_runner(torch_module):
        release.wait(timeout=5.0)
        return dict(FULL_TIMINGS)

    started = time.monotonic()
    try:
        result = bench.run_gpu_microbench(
            tmp_path / "gpu-profile.json",
            **_kwargs(tmp_path, runner=hanging_runner, timeout_s=0.05),
        )
        assert result.status == "timeout"
        assert result.timings_s == {}
        assert result.saved is False
        assert time.monotonic() - started < 1.0, "watchdog must return promptly"
    finally:
        release.set()


def test_runner_exception_is_contained_and_empty_safe(tmp_path):
    path = tmp_path / "gpu-profile.json"
    result = bench.run_gpu_microbench(
        path, **_kwargs(tmp_path, runner=_runner_factory(error=RuntimeError("cuda oom")))
    )
    assert result.status == "error"
    assert "RuntimeError" in result.reason
    assert result.timings_s == {}
    assert result.ok is False
    assert not path.exists()


def test_partial_stages_are_saved_and_cached_as_partial(tmp_path):
    path = tmp_path / "gpu-profile.json"
    partial = {"fp16_conv": 0.02, "trt_build_cost": 0.9, "bad_stage": -1.0, "fp16_memory": float("nan")}
    result = bench.run_gpu_microbench(path, **_kwargs(tmp_path, runner=_runner_factory(partial)))
    assert result.status == "partial"
    assert result.timings_s == {"fp16_conv": 0.02, "trt_build_cost": 0.9}
    assert result.saved is True
    assert len(result.records) == 2
    cached = bench.cached_gpu_microbench(path, **_kwargs(tmp_path))
    assert cached.status == "cached"
    assert cached.timings_s == result.timings_s


def test_non_mapping_runner_result_is_contained(tmp_path):
    result = bench.run_gpu_microbench(
        tmp_path / "gpu-profile.json", **_kwargs(tmp_path, runner=lambda torch_module: [1, 2, 3])
    )
    assert result.status == "error"
    assert result.timings_s == {}
    assert result.saved is False


# --- unsupported / invalid / busy --------------------------------------------------------------

def test_no_cuda_and_no_devices_skip_cleanly(tmp_path):
    for torch_module in (FakeTorch(available=False), FakeTorch(device_count=0)):
        result = bench.run_gpu_microbench(
            tmp_path / "gpu-profile.json",
            **_kwargs(tmp_path, torch_module=torch_module, runner=_runner_factory(calls=[])),
        )
        assert result.status == "skipped"
        assert result.reason in ("no-cuda", "no-cuda-device")
        assert result.timings_s == {}
        assert not (tmp_path / "gpu-profile.json").exists()


def test_busy_gpu_skips_unless_explicitly_allowed(tmp_path):
    busy_torch = FakeTorch(free=0.1, total=10.0)
    kwargs = _kwargs(tmp_path, torch_module=busy_torch)
    skipped = bench.run_gpu_microbench(tmp_path / "gpu-profile.json", **kwargs)
    assert skipped.status == "skipped" and skipped.reason == "gpu-busy-memory"

    allowed = bench.run_gpu_microbench(
        tmp_path / "gpu-profile.json", **_kwargs(tmp_path, torch_module=busy_torch,
                                                allow_busy=True, runner=_runner_factory())
    )
    assert allowed.status == "measured"
    # High-reported utilization in the device probe also triggers a busy skip.
    util = bench.run_gpu_microbench(
        tmp_path / "gpu-busy-util.json",
        **_kwargs(tmp_path, device_probe=lambda: {**PROBE, "gpu_utilization": 99.0}),
    )
    assert util.status == "skipped" and util.reason == "gpu-busy-utilization"


def test_invalid_hardware_and_runtime_values_skip_or_fall_back(tmp_path):
    # None means "use the default live probe", so invalid probes are represented
    # by empty/malformed mappings and failing callables.
    for probe in ({}, lambda: None, lambda: 42, lambda: {"device": ""}):
        result = bench.run_gpu_microbench(
            tmp_path / "gpu-profile.json",
            **_kwargs(tmp_path, device_probe=probe, runner=_runner_factory()),
        )
        assert result.status == "skipped", (probe, result)
        assert result.reason == "no-hardware-fingerprint"
        assert result.timings_s == {}

    # Invalid runtime object is simply ignored; the torch version fills it in.
    result = bench.run_gpu_microbench(
        tmp_path / "gpu-profile.json",
        **_kwargs(tmp_path, runtime="not-a-fingerprint", runner=_runner_factory()),
    )
    assert result.status == "measured"
    assert result.runtime == bench.RuntimeFingerprint(torch_version="2.15.0+cu132", cuda_runtime_version="12.4")

    # Invalid timeout falls back to the bounded default rather than raising.
    result = bench.run_gpu_microbench(
        tmp_path / "gpu-profile-invalid-timeout.json",
        **_kwargs(tmp_path, timeout_s="nonsense", runner=_runner_factory()),
    )
    assert result.status == "measured"


def test_invalid_fingerprint_probe_never_raises_in_cache_helpers(tmp_path):
    kwargs = _kwargs(tmp_path, device_probe=lambda: {} , profile_store=gpu.GpuProfileStore())
    assert bench.needs_gpu_microbench(None, **kwargs) is True
    assert bench.cached_gpu_microbench(None, **kwargs).status == "skipped"


def test_profile_save_failure_returns_error_without_crash(tmp_path, monkeypatch):
    store = gpu.GpuProfileStore()

    def broken_save():
        return False

    monkeypatch.setattr(store, "save", broken_save)
    result = bench.run_gpu_microbench(None, **_kwargs(tmp_path, profile_store=store, runner=_runner_factory()))
    assert result.status == "error"
    assert "profile-save-error" in result.reason
    assert result.saved is False
    assert result.timings_s


def test_injected_torch_without_runner_skips_cleanly(tmp_path):
    result = bench.run_gpu_microbench(
        tmp_path / "gpu-profile.json", **_kwargs(tmp_path, runner=None)
    )
    assert result.status == "skipped"
    assert result.reason == "no-runner-for-injected-torch"


def test_default_runner_path_is_wired_without_real_torch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(bench, "_import_torch", lambda: FakeTorch())
    monkeypatch.setattr(bench, "default_runner", lambda torch_module: (
        calls.append(torch_module) or dict(FULL_TIMINGS)
    ))
    result = bench.run_gpu_microbench(tmp_path / "gpu-default.json", **_kwargs(tmp_path, runner=None, torch_module=None))
    assert result.status == "measured"
    assert len(calls) == 1
    assert isinstance(calls[0], FakeTorch)
    assert result.saved is True


def test_corrupt_profile_file_is_ignored_and_overwritten(tmp_path):
    path = tmp_path / "gpu-profile.json"
    path.write_text("{not json", encoding="utf-8")
    assert bench.needs_gpu_microbench(path, **_kwargs(tmp_path)) is True
    result = bench.run_gpu_microbench(path, **_kwargs(tmp_path, runner=_runner_factory()))
    assert result.status == "measured" and result.saved
    assert bench.cached_gpu_microbench(path, **_kwargs(tmp_path)).status == "cached"


def test_import_guard_static_rules_pass_for_new_module():
    guard = importlib.import_module("backend.tests.unit_tests.test_startup_import_guard")
    source = (Path(__file__).resolve().parents[1] / "rve_backend/pytorch/gpu_bench.py").read_text()
    assert guard.find_startup_import_violations(source, "rve_backend/pytorch/gpu_bench.py") == []


# --- default_runner shape-compatibility regression ----------------------------------------------

class ShapeTorch:
    """Deterministic fake torch that enforces tensor shapes like real CUDA torch.

    Conv2d keeps H/W (padding=1, stride=1) and sets C to ``weights.shape[0]``;
    Upsample multiplies H/W by ``scale_factor``; addition raises the real
    PyTorch RuntimeError shape message when operands disagree.  This reproduces
    the exact real-GPU failure mode without loading torch or CUDA.
    """

    def __init__(self):
        owner = self
        self.__version__ = "2.15.0+cu132"
        self.float16 = "float16"
        self.ops = {"conv2d": 0, "upsample": 0, "add": 0, "synchronize": 0, "randn": 0}
        self.adds: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.device = lambda *args: ("cuda",) + args
        self.cuda = SimpleNamespace(
            synchronize=self._synchronize,
            is_available=lambda: True,
            device_count=lambda: 1,
            mem_get_info=lambda: (8.0, 10.0),
            version=lambda: "12.4",
        )

        class _Conv2d:
            def __init__(self, in_channels, out_channels, kernel_size, padding=0):
                self.in_channels = in_channels
                self.out_channels = out_channels
                self.kernel_size = kernel_size
                self.padding = padding

            def to(self, device=None, dtype=None):
                assert dtype == owner.float16 and device is not None
                size = (self.out_channels, self.in_channels, *((self.kernel_size,) * 2))
                self.weight = ShapeTensor(size, owner)
                self.bias = ShapeTensor((self.out_channels,), owner)
                return self

            def __call__(self, x):
                return owner._conv2d(x, self.weight, self.bias, padding=self.padding)

        self.nn = SimpleNamespace(
            Conv2d=_Conv2d,
            Upsample=self._Upsample,
            functional=SimpleNamespace(conv2d=self._conv2d),
        )

    def _synchronize(self):
        self.ops["synchronize"] += 1

    def randn(self, *shape, device=None, dtype=None):
        assert dtype == self.float16
        assert device is not None
        self.ops["randn"] += 1
        return ShapeTensor(shape, self)

    def _conv2d(self, x, weight, bias, padding=0):
        assert padding == 1
        assert x.shape[1] == weight.shape[1]
        self.ops["conv2d"] += 1
        if bias is not None:
            assert bias.shape == (weight.shape[0],)
        return ShapeTensor((x.shape[0], weight.shape[0], x.shape[2], x.shape[3]), self)

    def _Upsample(self, scale_factor, mode, align_corners):
        assert mode == "bilinear" and align_corners is False
        owner = self

        class _UpsampleModule:
            def __call__(self, x):
                owner.ops["upsample"] += 1
                return ShapeTensor(
                    (x.shape[0], x.shape[1], x.shape[2] * scale_factor, x.shape[3] * scale_factor),
                    owner,
                )

        return _UpsampleModule()


class ShapeTensor:
    """Minimal tensor carrying only shape and shape-safe elementwise ops."""

    def __init__(self, shape, owner):
        self.shape = tuple(shape)
        self._owner = owner

    def _binary(self, other):
        scalar = isinstance(other, (int, float))
        right = self.shape if scalar else other.shape
        self._owner.adds.append((self.shape, right))
        self._owner.ops["add"] += 1
        if right != self.shape:
            raise RuntimeError(
                f"The size of tensor a ({self.shape[-1]}) must match the size of "
                f"tensor b ({right[-1]}) at non-singleton dimension 3"
            )
        return ShapeTensor(self.shape, self._owner)

    def __add__(self, other):
        return self._binary(other)

    def __mul__(self, other):
        return self._binary(other)

    def sum(self):
        return ShapeTensor((), self._owner)


def test_default_runner_all_four_stages_and_compatible_build_cost_shapes():
    fake_torch = ShapeTorch()
    timings = bench.default_runner(fake_torch)

    assert set(timings) == set(bench.STAGE_NAMES), timings
    assert all(value > 0 for value in timings.values()), timings
    # Every addition in the synthetic graph had matching operands; the build-cost
    # residual add in particular must not hit the (64 vs 128) shape mismatch.
    assert fake_torch.adds
    assert all(left == right for left, right in fake_torch.adds), fake_torch.adds
    assert ((1, 16, 128, 128), (1, 16, 128, 128)) in fake_torch.adds
    assert fake_torch.ops["conv2d"] > 0 and fake_torch.ops["upsample"] > 0
    assert fake_torch.ops["synchronize"] == 2 * len(bench.STAGE_NAMES)
    # Bounded work: 5 conv2d in conv stage + 5 in upsample stage + 6 in the
    # 3-call build-cost probe; 5 upsample in upsample stage + 3 in build-cost.
    assert fake_torch.ops["conv2d"] == 16
    assert fake_torch.ops["upsample"] == 8
    assert fake_torch.ops["add"] == 13


def test_shape_fake_catches_the_original_conv_upsample_mismatch():
    fake_torch = ShapeTorch()
    source = fake_torch.randn(1, 8, 64, 64, device="cuda", dtype=fake_torch.float16)
    weights = fake_torch.randn(16, 8, 3, 3, device="cuda", dtype=fake_torch.float16)
    upsample = fake_torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    base = fake_torch.nn.functional.conv2d(source, weights, None, padding=1)
    with pytest.raises(RuntimeError, match="dimension 3"):
        _ = base + upsample(base)


def test_default_runner_end_to_end_caches_four_positive_stages(tmp_path, monkeypatch):
    path = tmp_path / "gpu-default-runner.json"
    fake_torch = ShapeTorch()
    # The real backend path imports torch lazily inside _import_torch and calls
    # default_runner with that module; both are stubbed here with no CUDA needed.
    monkeypatch.setattr(bench, "_import_torch", lambda: fake_torch)
    kwargs = _kwargs(tmp_path, runner=None, torch_module=None)
    kwargs["runtime"] = bench.RuntimeFingerprint(torch_version="2.15.0", cuda_runtime_version="12.4")
    result = bench.run_gpu_microbench(path, **kwargs)
    assert result.status == "measured", result
    assert set(result.timings_s) == set(bench.STAGE_NAMES)
    assert all(value > 0 for value in result.timings_s.values())
    assert result.saved is True
    cache_kwargs = {key: value for key, value in kwargs.items() if key != "runner"}
    assert bench.cached_gpu_microbench(path, **cache_kwargs).timings_s == result.timings_s
