"""Host-predicate, backend-mapping, refusal and override tests for ``src.runtime.select``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# House namespace pattern for app modules (the suite's conftest puts backend first).
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.runtime.manifest import load_manifest  # noqa: E402
from src.runtime.select import HostProbe, SelectionResult, select_channel  # noqa: E402


def _channel(
    channel_id,
    *,
    kind="pytorch",
    provides=("pytorch (cuda)",),
    when=None,
    locks=None,
    size=1_000_000,
    pins=("torch==2.9.0+cu130",),
    index_urls=("https://download.pytorch.org/whl/cu130",),
    no_deps=False,
):
    when_data = {
        "platforms": ["linux"],
        "arches": ["x86_64"],
        "python": "3.12",
        "gpu_vendors": ["nvidia"],
        "min_driver": "550.54",
        "min_compute_capability": [8, 0],
        "priority": 10,
    }
    if when:
        when_data.update(when)
    if locks is None:
        locks = {"linux-x86_64-py312": f"runtime/locks/{channel_id}/linux-x86_64-py312.txt"}
    return {
        "id": channel_id,
        "kind": kind,
        "label": f"Channel {channel_id}",
        "provides": list(provides),
        "when": when_data,
        "pins": list(pins),
        "index_urls": list(index_urls),
        "locks": dict(locks),
        "verified_size_bytes": size,
        "no_deps": no_deps,
    }


def _stack(stack_id, requires_channel, *, when=None, size=5000):
    when_data = {
        "platforms": ["linux"],
        "arches": ["x86_64"],
        "python": "3.12",
        "gpu_vendors": ["nvidia"],
        "min_driver": "550.54",
        "min_compute_capability": [8, 0],
        "priority": 10,
    }
    if when:
        when_data.update(when)
    return {
        "id": stack_id,
        "label": f"Stack {stack_id}",
        "requires_channel": requires_channel,
        "install_dir": f"vendor/{stack_id}",
        "provides": ["tensorrt"],
        "when": when_data,
        "pins": ["torch_tensorrt==2.15.0+cu132"],
        "index_urls": ["https://pypi.nvidia.com"],
        "locks": {"linux-x86_64-py312": f"runtime/locks/{stack_id}/linux-x86_64-py312.txt"},
        "no_deps": True,
        "verified_size_bytes": size,
    }


def _write_manifest(tmp_path: Path, channels, stacks=()):
    manifest = {
        "schema": 1,
        "python": "3.12.9",
        "channels": list(channels),
        "stacks": list(stacks),
        "legacy_cleanup": [],
    }
    for entry in list(channels) + list(stacks):
        for rel in (entry.get("locks") or {}).values():
            if not isinstance(rel, str):
                continue
            if rel.startswith("/") or ".." in rel.split("/"):
                continue
            target = tmp_path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# lock\n", encoding="utf-8")
    path = tmp_path / "runtime" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return load_manifest(str(path))


def _probe(**overrides):
    data = {
        "platform": "linux",
        "arch": "x86_64",
        "python_version": "3.12.9",
        "gpu_vendors": frozenset({"nvidia"}),
        "compute_capability": (8, 6),
        "driver_version": "550.54.15",
        "disk_free_bytes": 10_000_000_000,
    }
    data.update(overrides)
    return HostProbe(**data)


# --- host matrix / Python ---------------------------------------------------------------


def test_host_matrix_platform_and_arch(tmp_path):
    combos = [
        (platform, arch)
        for platform in ("linux", "win32", "darwin")
        for arch in ("x86_64", "arm64")
    ]
    channels = []
    for platform, arch in combos:
        channel_id = f"ch-{platform}-{arch.replace('_', '')}"
        channels.append(
            _channel(
                channel_id,
                when={
                    "platforms": [platform],
                    "arches": [arch],
                    "gpu_vendors": [],
                    "min_driver": None,
                    "min_compute_capability": None,
                    "priority": 5,
                },
                locks={f"{platform}-{arch}-py312": f"runtime/locks/{channel_id}/lock.txt"},
                size=4096,
            )
        )
    manifest = _write_manifest(tmp_path, channels)

    for platform, arch in combos:
        expected = f"ch-{platform}-{arch.replace('_', '')}"
        probe = _probe(
            platform=platform,
            arch=arch,
            gpu_vendors=frozenset(),
            compute_capability=None,
            driver_version=None,
            disk_free_bytes=10000,
        )
        result = select_channel(manifest, probe)
        assert isinstance(result, SelectionResult)
        assert result.channel_id == expected
        assert result.required_bytes == 4096
        assert expected in result.reason


def test_platform_and_arch_aliases(tmp_path):
    channel = _channel(
        "pt",
        when={"platforms": ["win32"], "arches": ["arm64"]},
        locks={"win32-arm64-py312": "runtime/locks/pt/win32-arm64-py312.txt"},
    )
    manifest = _write_manifest(tmp_path, [channel])
    assert select_channel(manifest, _probe(platform="windows", arch="aarch64")).channel_id == "pt"
    assert select_channel(manifest, _probe(platform="win32", arch="arm64")).channel_id == "pt"
    assert select_channel(manifest, _probe(platform="linux", arch="arm64")).channel_id is None
    assert select_channel(manifest, _probe(platform="win32", arch="x86_64")).channel_id is None


def test_python_major_minor_matching(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt312")])
    for version in ("3.12", "3.12.0", "3.12.9", "3.12.12"):
        assert select_channel(manifest, _probe(python_version=version)).channel_id == "pt312"
    for version in ("3.11.9", "3.13.0", "3.9.18"):
        result = select_channel(manifest, _probe(python_version=version))
        assert result.channel_id is None
        assert result.required_bytes == 0
        assert "no compatible runtime channel" in result.reason
    bad = select_channel(manifest, _probe(python_version="three.twelve"))
    assert bad.channel_id is None
    assert bad.required_bytes == 0
    assert "python_version" in bad.reason


def test_python_313_channel_uses_py313_lock_target(tmp_path):
    channel = _channel(
        "pt313",
        when={"python": "3.13"},
        locks={"linux-x86_64-py313": "runtime/locks/pt313/linux-x86_64-py313.txt"},
    )
    manifest = _write_manifest(tmp_path, [channel])
    assert select_channel(manifest, _probe(python_version="3.13.1")).channel_id == "pt313"
    assert select_channel(manifest, _probe(python_version="3.12.9")).channel_id is None


def test_unknown_platform_and_arch_do_not_match(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt")])
    platform_result = select_channel(manifest, _probe(platform="freebsd"))
    assert platform_result.channel_id is None
    assert platform_result.required_bytes == 0
    assert "no compatible runtime channel" in platform_result.reason
    arch_result = select_channel(manifest, _probe(arch="arm64"))
    assert arch_result.channel_id is None
    assert arch_result.required_bytes == 0
    assert "arm64" in arch_result.reason


# --- GPU vendor / driver / compute capability -------------------------------------------


def test_vendor_filters(tmp_path):
    channels = [
        _channel("any", when={"gpu_vendors": [], "priority": 5}),
        _channel("nvidia", when={"gpu_vendors": ["nvidia"], "priority": 21}),
        _channel("amd", when={"gpu_vendors": ["amd"], "priority": 20}),
        _channel("cpu", when={"gpu_vendors": ["cpu"], "priority": 20}),
    ]
    manifest = _write_manifest(tmp_path, channels)

    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"NVIDIA"}))).channel_id == "nvidia"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"nVidia", "intel"}))).channel_id == "nvidia"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"AMD"}))).channel_id == "amd"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"nvidia", "amd"}))).channel_id == "nvidia"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"intel"}))).channel_id == "any"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset())).channel_id == "cpu"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"cpu"}))).channel_id == "cpu"


def test_empty_vendor_predicate_skips_vendor_check(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("any", when={"gpu_vendors": []})])
    assert select_channel(manifest, _probe(gpu_vendors=frozenset())).channel_id == "any"
    assert select_channel(manifest, _probe(gpu_vendors=frozenset({"intel"}))).channel_id == "any"


def test_gpu_required_channel_refuses_gpu_less_host(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt")])
    result = select_channel(manifest, _probe(gpu_vendors=frozenset()))
    assert result.channel_id is None
    assert result.required_bytes == 0
    assert "GPU vendor" in result.reason
    cpu_only = _write_manifest(
        tmp_path / "cpu",
        [_channel("cpu-only", when={"gpu_vendors": ["cpu"]})],
    )
    assert select_channel(cpu_only, _probe(gpu_vendors=frozenset())).channel_id == "cpu-only"
    refused = select_channel(cpu_only, _probe(gpu_vendors=frozenset({"nvidia"})))
    assert refused.channel_id is None
    assert "CPU-only" in refused.reason


def test_min_driver_boundary(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("drv", when={"min_driver": "550.54.15"})])
    passing = ("550.54.15", "550.54.15.0", "550.54.16", "551.0", "1000.0")
    for version in passing:
        result = select_channel(manifest, _probe(driver_version=version))
        assert result.channel_id == "drv", version
        assert result.required_bytes == 1_000_000
    failing = ("550.54.14", "550.54", "550.54.14.99", None, "unknown", "550.54.15-beta")
    for version in failing:
        result = select_channel(manifest, _probe(driver_version=version))
        assert result.channel_id is None, version
        assert result.required_bytes == 0
        assert "driver" in result.reason.lower(), version


def test_no_min_driver_allows_unknown_driver(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("drv", when={"min_driver": None})])
    assert select_channel(manifest, _probe(driver_version=None)).channel_id == "drv"
    assert select_channel(manifest, _probe(driver_version="anything")).channel_id == "drv"


def test_min_compute_capability_boundary(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("cc", when={"min_compute_capability": [8, 0]})])
    for cc in ((8, 0), (8, 6), (9, 0), (10, 0)):
        result = select_channel(manifest, _probe(compute_capability=cc))
        assert result.channel_id == "cc", cc
    for cc in ((7, 5), (7, 9), (0, 0)):
        result = select_channel(manifest, _probe(compute_capability=cc))
        assert result.channel_id is None, cc
        assert result.required_bytes == 0
        assert "compute capability" in result.reason.lower(), cc
    unknown = select_channel(manifest, _probe(compute_capability=None))
    assert unknown.channel_id is None
    assert unknown.required_bytes == 0
    assert "compute capability" in unknown.reason.lower()


def test_no_min_compute_capability_allows_unknown_cc(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("cc", when={"min_compute_capability": None})])
    assert select_channel(manifest, _probe(compute_capability=None)).channel_id == "cc"


# --- committed manifest bounds and measured sizes ----------------------------------------


def _committed_manifest():
    return load_manifest(str(Path(__file__).resolve().parents[2] / "runtime" / "manifest.json"))


def _committed_probe(**overrides):
    data = {
        "platform": "linux",
        "arch": "x86_64",
        "python_version": "3.12.9",
        "gpu_vendors": frozenset({"nvidia"}),
        "compute_capability": (7, 5),
        "driver_version": "580.0",
        "disk_free_bytes": 100_000_000_000,
    }
    data.update(overrides)
    return HostProbe(**data)


def test_committed_manifest_pytorch_bounds_refuse_below_and_unknown():
    manifest = _committed_manifest()
    channel = manifest.channel("pytorch-cuda-cu132")
    assert channel is not None
    assert channel.when.min_driver == "580.0"
    assert channel.when.min_compute_capability == (7, 5)
    assert channel.verified_size_bytes == 6_036_877_382

    for driver in ("579.99", "550.54.15", None):
        result = select_channel(manifest, _committed_probe(driver_version=driver), "pytorch")
        assert result.channel_id is None, driver
        assert result.required_bytes == 0
        assert "driver" in result.reason.lower()

    for cc in ((7, 4), (6, 1), None):
        result = select_channel(manifest, _committed_probe(compute_capability=cc), "pytorch")
        assert result.channel_id is None, cc
        assert result.required_bytes == 0
        assert "compute capability" in result.reason.lower()


def test_committed_manifest_pytorch_bounds_allow_at_and_above_threshold():
    manifest = _committed_manifest()
    for driver in ("580.0", "580.0.0", "595.45.04", "620.85.02"):
        result = select_channel(manifest, _committed_probe(driver_version=driver), "pytorch")
        assert result.channel_id == "pytorch-cuda-cu132", driver
        assert result.required_bytes == 6_036_877_382
    for cc in ((7, 5), (7, 6), (8, 6), (10, 0)):
        result = select_channel(manifest, _committed_probe(compute_capability=cc), "pytorch")
        assert result.channel_id == "pytorch-cuda-cu132", cc
        assert result.required_bytes == 6_036_877_382


def test_committed_manifest_measured_verified_sizes():
    manifest = _committed_manifest()
    assert manifest.channel("ncnn").verified_size_bytes == 371_627_419
    assert manifest.channel("pytorch-cuda-cu132").verified_size_bytes == 6_036_877_382
    assert manifest.stack("trt-standard").verified_size_bytes == 4_675_263_611
    assert manifest.stack("trt-rtx").verified_size_bytes == 261_096_703


# --- priority / tie / disk --------------------------------------------------------------


def test_priority_selects_highest(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [
            _channel("low", when={"priority": 5}),
            _channel("high", when={"priority": 20}),
            _channel("mid", when={"priority": 10}),
        ],
    )
    result = select_channel(manifest, _probe())
    assert result.channel_id == "high"
    assert "priority 20" in result.reason
    assert result.required_bytes == 1_000_000


def test_priority_tie_breaks_by_id_ascending(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [
            _channel("zeta", when={"priority": 10}),
            _channel("alpha", when={"priority": 10}),
            _channel("middle", when={"priority": 10}),
        ],
    )
    assert select_channel(manifest, _probe()).channel_id == "alpha"
    manifest_reversed = _write_manifest(
        tmp_path / "reversed",
        [
            _channel("alpha", when={"priority": 10}),
            _channel("zeta", when={"priority": 10}),
        ],
    )
    assert select_channel(manifest_reversed, _probe()).channel_id == "alpha"


def test_disk_refusal_reports_required_bytes(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt", size=5000)])
    exact = select_channel(manifest, _probe(disk_free_bytes=5000))
    assert exact.channel_id == "pt"
    assert exact.required_bytes == 5000

    short = select_channel(manifest, _probe(disk_free_bytes=4999))
    assert short.channel_id is None
    assert short.required_bytes == 5000
    assert "disk space" in short.reason.lower()
    assert "5000" in short.reason

    zero = select_channel(manifest, _probe(disk_free_bytes=0))
    assert zero.channel_id is None
    assert zero.required_bytes == 5000


# --- missing locks / no match -----------------------------------------------------------


def test_channel_without_probe_target_lock_is_refused(tmp_path):
    channel = _channel(
        "pt",
        locks={"linux-arm64-py312": "runtime/locks/pt/linux-arm64-py312.txt"},
    )
    manifest = _write_manifest(tmp_path, [channel])
    result = select_channel(manifest, _probe())
    assert result.channel_id is None
    assert result.required_bytes == 0
    assert "lock" in result.reason.lower()
    assert "linux-x86_64-py312" in result.reason


def test_channel_with_empty_locks_mapping_is_refused(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt", locks={})])
    result = select_channel(manifest, _probe())
    assert result.channel_id is None
    assert result.required_bytes == 0
    assert "lock" in result.reason.lower()


def test_lock_file_deleted_after_load_is_refused(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt")])
    lock_file = tmp_path / "runtime" / "locks" / "pt" / "linux-x86_64-py312.txt"
    assert lock_file.is_file()
    lock_file.unlink()
    result = select_channel(manifest, _probe())
    assert result.channel_id is None
    assert result.required_bytes == 0
    assert "lock" in result.reason.lower()
    assert "missing" in result.reason.lower()


def test_missing_lock_on_chosen_channel_is_refusal_not_fallback(tmp_path):
    channels = [
        _channel(
            "high",
            when={"priority": 20},
            locks={"linux-arm64-py312": "runtime/locks/high/linux-arm64-py312.txt"},
        ),
        _channel("low", when={"priority": 10}),
    ]
    manifest = _write_manifest(tmp_path, channels)
    result = select_channel(manifest, _probe())
    assert result.channel_id is None
    assert result.required_bytes == 0
    assert "high" in result.reason
    assert "lock" in result.reason.lower()
    assert "falling back" in result.reason.lower()


def test_arm64_lock_target_alias(tmp_path):
    channel = _channel(
        "pt-arm",
        when={"arches": ["arm64"]},
        locks={"linux-aarch64-py312": "runtime/locks/pt-arm/linux-aarch64-py312.txt"},
    )
    manifest = _write_manifest(tmp_path, [channel])
    assert select_channel(manifest, _probe(arch="arm64")).channel_id == "pt-arm"
    assert select_channel(manifest, _probe(arch="aarch64")).channel_id == "pt-arm"


def test_no_matching_channel_human_reason(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("win-only", when={"platforms": ["win32"]})])
    result = select_channel(manifest, _probe(platform="linux"))
    assert result.channel_id is None
    assert result.required_bytes == 0
    assert "no compatible runtime channel" in result.reason
    assert "win-only" in result.reason
    assert "platform" in result.reason

    empty = _write_manifest(tmp_path / "empty", [])
    empty_result = select_channel(empty, _probe())
    assert empty_result.channel_id is None
    assert empty_result.required_bytes == 0
    assert "manifest defines no channels" in empty_result.reason


def test_invalid_backend_token_refused(tmp_path):
    manifest = _write_manifest(tmp_path, [_channel("pt")])
    for backend in ("", "   ", None):
        result = select_channel(manifest, _probe(), backend=backend)  # type: ignore[arg-type]
        assert result.channel_id is None
        assert result.required_bytes == 0
        assert "backend" in result.reason.lower()


# --- backend mapping --------------------------------------------------------------------


def _mapping_manifest(tmp_path):
    channels = [
        _channel("pt-cuda", provides=("pytorch (cuda)",), when={"priority": 20}),
        _channel("pt-rocm", provides=("pytorch (rocm)",), when={"priority": 10}),
        _channel("pt-mps", provides=("pytorch (mps)",), when={"priority": 2}),
        _channel("pt-xpu", provides=("pytorch (xpu)",), when={"priority": 5}),
        _channel("pt-cpu", provides=("pytorch (cpu)",), when={"priority": 1}),
        _channel("ncnn-main", kind="ncnn", provides=("ncnn",), when={"priority": 99}),
        _channel("ncnn-vk", kind="ncnn", provides=("ncnn (vulkan)",), when={"priority": 50}),
    ]
    return _write_manifest(tmp_path, channels)


def test_backend_mapping_pytorch_torch_and_ncnn(tmp_path):
    manifest = _mapping_manifest(tmp_path)
    probe = _probe()

    assert select_channel(manifest, probe, "pytorch").channel_id == "pt-cuda"
    assert select_channel(manifest, probe, "torch").channel_id == "pt-cuda"
    assert select_channel(manifest, probe, "PyTorch").channel_id == "pt-cuda"
    assert select_channel(manifest, probe, "ncnn").channel_id == "ncnn-main"

    assert select_channel(manifest, probe, "pytorch (rocm)").channel_id == "pt-rocm"
    assert select_channel(manifest, probe, "pytorch (mps)").channel_id == "pt-mps"
    assert select_channel(manifest, probe, "pytorch (xpu)").channel_id == "pt-xpu"
    assert select_channel(manifest, probe, "pytorch (cpu)").channel_id == "pt-cpu"
    assert select_channel(manifest, probe, "ncnn (vulkan)").channel_id == "ncnn-vk"

    unknown = select_channel(manifest, probe, "onnx")
    assert unknown.channel_id is None
    assert unknown.required_bytes == 0
    assert "no compatible runtime channel" in unknown.reason


def test_backend_mapping_requires_matching_kind_and_token(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [
            _channel("ncnn-kind-pytorch-token", kind="ncnn", provides=("pytorch (cuda)",)),
            _channel("pytorch-kind-ncnn-token", kind="pytorch", provides=("ncnn",)),
        ],
    )
    assert select_channel(manifest, _probe(), "pytorch").channel_id is None
    assert select_channel(manifest, _probe(), "torch").channel_id is None
    assert select_channel(manifest, _probe(), "ncnn").channel_id is None


# --- hidden override --------------------------------------------------------------------


def test_override_selects_otherwise_lower_priority_channel(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [
            _channel("high", when={"priority": 20}, size=1000),
            _channel("low", when={"priority": 10}, size=2000),
        ],
    )
    probe = _probe()
    assert select_channel(manifest, probe).channel_id == "high"

    override = select_channel(manifest, probe, "pytorch", override_channel_id="low")
    assert override.channel_id == "low"
    assert override.required_bytes == 2000
    assert "override" in override.reason.lower()
    assert "low" in override.reason

    positional = select_channel(manifest, probe, "pytorch", "low")
    assert positional == override

    three_arg = select_channel(manifest, probe, "torch")
    assert three_arg.channel_id == "high"


def test_override_refuses_unknown_or_incompatible_channel(tmp_path):
    channels = [
        _channel("pt", when={"priority": 10}),
        _channel("win", when={"platforms": ["win32"], "priority": 20}),
        _channel("ncnn", kind="ncnn", provides=("ncnn",), when={"priority": 20}),
    ]
    manifest = _write_manifest(tmp_path, channels)
    probe = _probe()

    unknown = select_channel(manifest, probe, override_channel_id="ghost")
    assert unknown.channel_id is None
    assert unknown.required_bytes == 0
    assert "override" in unknown.reason.lower()
    assert "ghost" in unknown.reason

    wrong_host = select_channel(manifest, probe, override_channel_id="win")
    assert wrong_host.channel_id is None
    assert wrong_host.required_bytes == 0
    assert "override" in wrong_host.reason.lower()
    assert "not compatible" in wrong_host.reason.lower()

    wrong_backend = select_channel(manifest, probe, "pytorch", override_channel_id="ncnn")
    assert wrong_backend.channel_id is None
    assert wrong_backend.required_bytes == 0
    assert "override" in wrong_backend.reason.lower()
    assert "backend" in wrong_backend.reason.lower()

    empty = select_channel(manifest, probe, override_channel_id="")
    assert empty.channel_id is None
    assert empty.required_bytes == 0
    assert "override" in empty.reason.lower()


def test_override_checks_lock_and_disk(tmp_path):
    no_lock = _write_manifest(
        tmp_path / "nolock",
        [_channel("pt", locks={})],
    )
    refused_lock = select_channel(no_lock, _probe(), override_channel_id="pt")
    assert refused_lock.channel_id is None
    assert refused_lock.required_bytes == 0
    assert "override" in refused_lock.reason.lower()
    assert "lock" in refused_lock.reason.lower()

    sized = _write_manifest(tmp_path / "sized", [_channel("pt", size=5000)])
    refused_disk = select_channel(
        sized, _probe(disk_free_bytes=4999), override_channel_id="pt"
    )
    assert refused_disk.channel_id is None
    assert refused_disk.required_bytes == 5000
    assert "disk space" in refused_disk.reason.lower()
    assert "override" in refused_disk.reason.lower()

    accepted = select_channel(
        sized, _probe(disk_free_bytes=5000), override_channel_id="pt"
    )
    assert accepted.channel_id == "pt"
    assert accepted.required_bytes == 5000


# --- stacks are not selectable ----------------------------------------------------------


def test_selector_ignores_stacks(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [_channel("pt")],
        stacks=[_stack("trt-standard", "pt")],
    )
    assert select_channel(manifest, _probe(), "pytorch").channel_id == "pt"
    result = select_channel(manifest, _probe(), "tensorrt")
    assert result.channel_id is None
    assert result.required_bytes == 0
