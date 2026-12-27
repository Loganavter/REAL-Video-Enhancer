"""Committed runtime manifest, hashed lock files and lock-builder gate tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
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
from src.runtime.select import HostProbe, select_channel  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "runtime" / "manifest.json"
BUILDER_PATH = ROOT / "scripts" / "build_runtime_locks.py"

_builder_spec = importlib.util.spec_from_file_location("rve_build_runtime_locks", BUILDER_PATH)
builder = importlib.util.module_from_spec(_builder_spec)
sys.modules.setdefault("rve_build_runtime_locks", builder)
assert _builder_spec.loader is not None
_builder_spec.loader.exec_module(builder)

PYTORCH_ID = "pytorch-cuda-cu132"
TARGET = "linux-x86_64-py312"
HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def _when(**overrides):
    data = {
        "platforms": ["linux"],
        "arches": ["x86_64"],
        "python": "3.12",
        "gpu_vendors": ["nvidia"],
        "priority": 10,
    }
    data.update(overrides)
    return data


def _fixture_channel(channel_id="pytorch-test", **overrides):
    data = {
        "id": channel_id,
        "kind": "pytorch",
        "label": "PyTorch test channel",
        "provides": ["pytorch (cuda)"],
        "when": _when(),
        "pins": ["demo==1.0.0", "helper==0.2.0"],
        "index_urls": ["https://example.test/simple"],
        "locks": {TARGET: f"runtime/locks/{channel_id}/{TARGET}.txt"},
        "verified_size_bytes": 1000,
        "no_deps": True,
    }
    data.update(overrides)
    return data


def _fixture_stack(stack_id="demo-stack", requires_channel="pytorch-test", **overrides):
    data = {
        "id": stack_id,
        "label": "Demo stack",
        "requires_channel": requires_channel,
        "install_dir": f"vendor/{stack_id}",
        "provides": ["tensorrt"],
        "when": _when(),
        "pins": ["overlay==3.0.0"],
        "index_urls": ["https://example.test/simple"],
        "locks": {TARGET: f"runtime/locks/{stack_id}/{TARGET}.txt"},
        "no_deps": True,
        "verified_size_bytes": 500,
    }
    data.update(overrides)
    return data


def _fixture_manifest_data(channels=None, stacks=None, **overrides):
    data = {
        "schema": 1,
        "python": "3.12.9",
        "channels": [_fixture_channel()] if channels is None else list(channels),
        "stacks": [_fixture_stack()] if stacks is None else list(stacks),
        "legacy_cleanup": ["torch_tensorrt"],
    }
    data.update(overrides)
    return data


def _fixture_lock_text(requirement_lines=(), *, sources=()):
    header = [
        "# fixture lock",
        builder.format_source_distributions_header(sources),
        "",
    ]
    return "\n".join([*header, *requirement_lines]) + "\n"


def _default_lock_text(entry):
    sources = sorted({
        builder.parse_pin(pin)[0]
        for pin in entry["pins"]
        if builder.parse_pin(pin)[0] in builder.SOURCE_ONLY_ALLOWLIST
    })
    requirement_lines = []
    for pin in entry["pins"]:
        name, version = pin.split("==", 1)
        digest = hashlib.sha256(f"{name}=={version}".encode()).hexdigest()
        requirement_lines.append(f"{name}=={version} --hash=sha256:{digest}")
    return _fixture_lock_text(requirement_lines, sources=sources)


def _write_fixture(
    tmp_path: Path,
    data: dict,
    *,
    lock_texts: dict[str, str] | None = None,
    materialize_locks: bool = True,
    missing_files: set[str] | None = None,
) -> Path:
    manifest_path = tmp_path / "runtime" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    overrides = lock_texts or {}
    missing = missing_files or set()
    if materialize_locks:
        for group in ("channels", "stacks"):
            for entry in data.get(group) or []:
                for relative in (entry.get("locks") or {}).values():
                    if relative in missing:
                        continue
                    full = tmp_path.joinpath(*relative.split("/"))
                    full.parent.mkdir(parents=True, exist_ok=True)
                    full.write_text(
                        overrides.get(relative, _default_lock_text(entry)),
                        encoding="utf-8",
                    )
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return manifest_path


def _run_builder(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BUILDER_PATH), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )


# --- committed manifest and locks --------------------------------------------------------


def test_committed_manifest_loads_with_initial_channels_and_stacks():
    manifest = load_manifest(str(MANIFEST_PATH))

    assert manifest.schema == 1
    assert manifest.python == "3.12.9"
    ids = [channel.id for channel in manifest.channels]
    assert ids == [PYTORCH_ID, "ncnn"]

    pytorch = manifest.channel(PYTORCH_ID)
    assert pytorch is not None
    assert pytorch.kind == "pytorch"
    assert pytorch.provides == ("pytorch (cuda)",)
    assert "torch==2.15.0+cu132" in pytorch.pins
    assert "torchvision==0.29.1+cu132" in pytorch.pins
    assert pytorch.when.gpu_vendors == ("nvidia",)
    assert "https://download.pytorch.org/whl/cu132" in pytorch.index_urls
    assert "https://pypi.nvidia.com" in pytorch.index_urls

    ncnn = manifest.channel("ncnn")
    assert ncnn is not None
    assert ncnn.kind == "ncnn"
    assert "ncnn" in ncnn.provides
    assert "ncnn==1.0.20250916" in ncnn.pins
    assert "rife-ncnn-vulkan-python-tntwise==1.4.5" in ncnn.pins
    assert "upscale_ncnn_py==1.2.0" in ncnn.pins
    assert ncnn.when.gpu_vendors == ()

    assert [stack.id for stack in manifest.stacks] == ["trt-standard", "trt-rtx"]
    standard = manifest.stack("trt-standard")
    rtx = manifest.stack("trt-rtx")
    assert standard is not None and rtx is not None
    assert standard.install_dir == "vendor/trt-standard-2.15.0"
    assert rtx.install_dir == "vendor/trt-rtx-2.15.0"
    assert standard.requires_channel == PYTORCH_ID
    assert rtx.requires_channel == PYTORCH_ID
    assert standard.provides == ("tensorrt",)
    assert rtx.provides == ("tensorrt-rtx",)
    assert "torch_tensorrt==2.15.0+cu132" in standard.pins
    assert "tensorrt==11.4.0.106" in standard.pins
    assert "tensorrt_cu13==11.4.0.106" in standard.pins
    assert "torch-tensorrt-rtx==2.15.0" in rtx.pins
    assert "tensorrt_rtx==1.7.1.116" in rtx.pins
    assert "tensorrt_rtx_cu13==1.7.1.116" in rtx.pins

    assert "torch_tensorrt" in manifest.legacy_cleanup
    assert "tensorrt_cu13" in manifest.legacy_cleanup


def test_committed_manifest_legacy_cleanup_covers_runtime_only_and_excludes_shared():
    manifest = load_manifest(str(MANIFEST_PATH))
    cleanup = set(manifest.legacy_cleanup)

    for name in (
        "torch",
        "torchvision",
        "triton",
        "cupy-cuda12x",
        "nvidia-cublas",
        "cuda-bindings",
        "cuda-pathfinder",
        "ncnn",
        "rife-ncnn-vulkan-python-tntwise",
        "upscale_ncnn_py",
        "sympy",
        "mpmath",
        "safetensors",
        "einops",
    ):
        assert name in cleanup, name

    for shared in (
        "numpy",
        "opencv-python-headless",
        "pillow",
        "requests",
        "psutil",
        "pypresence",
        "scenedetect",
        "tqdm",
        "typing-extensions",
        "packaging",
        "testresources",
        "setuptools",
    ):
        assert shared not in cleanup, shared


def test_manifest_promises_only_targets_that_have_lock_files():
    manifest = load_manifest(str(MANIFEST_PATH))
    entries = list(manifest.channels) + list(manifest.stacks)
    for entry in entries:
        assert entry.when.platforms == ("linux",)
        assert entry.when.arches == ("x86_64",)
        assert entry.when.python == "3.12"
        assert set(entry.locks) == {TARGET}
        assert entry.locks[TARGET] == f"runtime/locks/{entry.id}/{TARGET}.txt"
        assert (ROOT / entry.locks[TARGET]).is_file()


def test_committed_locks_are_pinned_hashed_and_cover_manifest_pins():
    manifest = load_manifest(str(MANIFEST_PATH))
    entries = list(manifest.channels) + list(manifest.stacks)
    seen_packages: set[str] = set()
    total_packages = 0
    source_hashes: dict[str, str] = {}
    for entry in entries:
        relative = entry.locks[TARGET]
        text = (ROOT / relative).read_text(encoding="utf-8")
        packages = builder.parse_lock_text(text, source=relative)
        assert packages, relative
        total_packages += len(packages)
        for package in packages:
            assert re.fullmatch(r"[0-9a-f]{64}", package.sha256)
            seen_packages.add(package.name)
            if package.name in builder.SOURCE_ONLY_ALLOWLIST:
                source_hashes[package.name] = package.sha256
        locked = {package.name: package.version for package in packages}
        for pin in entry.pins:
            name, version = builder.parse_pin(pin)
            assert locked.get(name) == version, f"{relative} missing pin {pin}"

    assert total_packages == 85
    assert source_hashes == {
        "tensorrt": "5cba2c13470b578788ca4a344e53dc7a9fdfe7aba78673a8d4849e8af13b54f5",
        "tensorrt-cu13": "ae8489f9e0b9593eaa67ced3422864f5d5d597bbcb2caafb58f8afb293977271",
        "tensorrt-rtx": "6b6f691bd5c9e72da71d9a0b0b9f43862b33fba0171f159923186445a2e91642",
        "tensorrt-rtx-cu13": "13bacfc07012960211c18428589563abf0f13f520a508079f062d1cc4081b86d",
    }
    assert "torch" in seen_packages
    assert "torchvision" in seen_packages
    assert "triton" in seen_packages
    assert "cuda-toolkit" in seen_packages
    assert "numpy" in seen_packages
    assert "opencv-python-headless" in seen_packages
    assert "opencv-python" not in seen_packages
    assert "ncnn" in seen_packages
    assert "torch-tensorrt" in seen_packages
    assert "tensorrt-cu13-libs" in seen_packages
    assert "torch-tensorrt-rtx" in seen_packages
    assert "tensorrt-rtx-cu13-libs" in seen_packages


def test_committed_lock_headers_declare_expected_source_distributions():
    assert builder.SOURCE_ONLY_ALLOWLIST == frozenset({
        "tensorrt",
        "tensorrt-cu13",
        "tensorrt-rtx",
        "tensorrt-rtx-cu13",
    })
    expected = {
        PYTORCH_ID: (),
        "ncnn": (),
        "trt-standard": ("tensorrt", "tensorrt-cu13"),
        "trt-rtx": ("tensorrt-rtx", "tensorrt-rtx-cu13"),
    }
    manifest = load_manifest(str(MANIFEST_PATH))
    for entry in list(manifest.channels) + list(manifest.stacks):
        relative = entry.locks[TARGET]
        text = (ROOT / relative).read_text(encoding="utf-8")
        packages = builder.parse_lock_text(text, source=relative)
        declared = builder.parse_source_distributions_header(text, source=relative)
        assert declared == expected[entry.id]
        assert builder.format_source_distributions_header(declared) in text.splitlines()
        builder.validate_lock_source_distributions(text, packages, source=relative)
        header = [line for line in text.splitlines() if line.startswith("#")]
        assert builder.render_lock(packages, header=header) == text


def test_committed_lock_check_and_cli_pass():
    summary = builder.check_manifest_locks(MANIFEST_PATH)
    assert summary.entries == 4
    assert summary.locks == 4
    assert summary.packages == 85
    assert summary.source_distributions == 4

    result = _run_builder("--check")
    assert result.returncode == 0, result.stderr
    assert "runtime locks OK" in result.stdout
    assert "4 allowed source distributions" in result.stdout


def test_committed_locks_have_no_top_level_module_collisions():
    manifest = load_manifest(str(MANIFEST_PATH))
    for entry in list(manifest.channels) + list(manifest.stacks):
        text = (ROOT / entry.locks[TARGET]).read_text(encoding="utf-8")
        packages = builder.parse_lock_text(text, source=entry.locks[TARGET])
        claimed = builder.check_module_collisions(packages)
        if entry.id in {channel.id for channel in manifest.channels}:
            assert claimed["cv2"] == "opencv-python-headless"
        elif entry.id == "trt-standard":
            assert claimed["tensorrt"] == "tensorrt-cu13"
            assert claimed["tensorrt_libs"] == "tensorrt-cu13-libs"
            assert claimed["tensorrt_bindings"] == "tensorrt-cu13-bindings"
        else:
            assert claimed["tensorrt_rtx"] == "tensorrt-rtx-cu13"
            assert claimed["tensorrt_rtx_libs"] == "tensorrt-rtx-cu13-libs"
            assert claimed["tensorrt_rtx_bindings"] == "tensorrt-rtx-cu13-bindings"


def test_selector_selects_committed_channels_and_identifies_trt_stacks():
    manifest = load_manifest(str(MANIFEST_PATH))
    probe = HostProbe(
        platform="linux",
        arch="x86_64",
        python_version="3.12.9",
        gpu_vendors=frozenset({"nvidia"}),
        compute_capability=(8, 6),
        driver_version="580.65.06",
        disk_free_bytes=100_000_000_000,
    )

    selected = select_channel(manifest, probe, "pytorch")
    assert selected.channel_id == PYTORCH_ID
    pytorch = manifest.channel(PYTORCH_ID)
    assert pytorch is not None
    assert selected.required_bytes == pytorch.verified_size_bytes
    assert PYTORCH_ID in selected.reason

    ncnn = select_channel(manifest, probe, "ncnn")
    assert ncnn.channel_id == "ncnn"
    assert ncnn.required_bytes == manifest.channel("ncnn").verified_size_bytes

    amd_probe = HostProbe(
        platform="linux",
        arch="x86_64",
        python_version="3.12.9",
        gpu_vendors=frozenset({"amd"}),
        compute_capability=None,
        driver_version=None,
        disk_free_bytes=100_000_000_000,
    )
    assert select_channel(manifest, amd_probe, "ncnn").channel_id == "ncnn"
    assert select_channel(manifest, amd_probe, "pytorch").channel_id is None

    standard = manifest.stack("trt-standard")
    rtx = manifest.stack("trt-rtx")
    assert standard is not None and rtx is not None
    assert standard.requires_channel == selected.channel_id
    assert rtx.requires_channel == selected.channel_id
    assert standard.provides == ("tensorrt",)
    assert rtx.provides == ("tensorrt-rtx",)


# --- collision and malformed lock gates --------------------------------------------------


def test_collision_gate_rejects_two_opencv_distributions_owning_cv2():
    packages = [
        builder.LockPackage("opencv-python", "4.11.0.86", HASH_A),
        builder.LockPackage("opencv-python-headless", "4.11.0.86", HASH_B),
    ]
    with pytest.raises(builder.LockCheckError, match="cv2"):
        builder.check_module_collisions(packages)


def test_collision_gate_rejects_fixture_top_level_map_collision():
    packages = [
        builder.LockPackage("pkg-one", "1.0.0", HASH_A),
        builder.LockPackage("pkg-two", "1.0.0", HASH_B),
    ]
    with pytest.raises(builder.LockCheckError, match="shared_module"):
        builder.check_module_collisions(
            packages,
            owners={"pkg-one": ("shared_module",), "pkg-two": ("shared_module",)},
        )
    claimed = builder.check_module_collisions(
        packages,
        owners={"pkg-one": ("one_module",), "pkg-two": ("two_module",)},
    )
    assert claimed == {"one_module": "pkg-one", "two_module": "pkg-two"}


def test_collision_gate_rejects_numpy_owner_collision_via_fixture_lock(tmp_path):
    channel = _fixture_channel(pins=["numpy==2.2.2", "opencv-python==4.11.0.86", "opencv-python-headless==4.11.0.86"])
    manifest_path = _write_fixture(tmp_path, _fixture_manifest_data(channels=[channel], stacks=[]))
    with pytest.raises(builder.LockCheckError, match="collision"):
        builder.check_manifest_locks(manifest_path)


def test_parse_lock_rejects_unpinned_unhashed_and_malformed_lines():
    valid = f"numpy==2.2.2 --hash=sha256:{HASH_A}"
    packages = builder.parse_lock_text(f"# comment\n\n{valid}\n")
    assert packages == [builder.LockPackage("numpy", "2.2.2", HASH_A)]

    bad_lines = [
        "numpy",
        "numpy>=2.2.2",
        "numpy==2.2.2",
        f"numpy>=2.2.2 --hash=sha256:{HASH_A}",
        f"numpy==2.2.2 --hash=sha256:{'g' * 64}",
        f"numpy==2.2.2 --hash=sha256:{'a' * 63}",
        "numpy @ https://example.test/numpy.whl",
        f"numpy==2.2.2 --hash=md5:{HASH_A}",
    ]
    for line in bad_lines:
        with pytest.raises(builder.LockCheckError):
            builder.parse_lock_text(line + "\n")


def test_parse_lock_rejects_duplicate_requirements():
    text = (
        f"numpy==2.2.2 --hash=sha256:{HASH_A}\n"
        f"numpy==2.2.2 --hash=sha256:{HASH_B}\n"
    )
    with pytest.raises(builder.LockCheckError, match="duplicate"):
        builder.parse_lock_text(text)


def test_check_rejects_unpinned_and_unhashed_fixture_locks(tmp_path):
    manifest_data = _fixture_manifest_data()
    unpinned = _write_fixture(
        tmp_path / "unpinned",
        manifest_data,
        lock_texts={
            f"runtime/locks/pytorch-test/{TARGET}.txt": _fixture_lock_text(
                [f"demo>=1.0.0 --hash=sha256:{HASH_A}"]
            )
        },
    )
    with pytest.raises(builder.LockCheckError):
        builder.check_manifest_locks(unpinned)

    unhashed = _write_fixture(
        tmp_path / "unhashed",
        manifest_data,
        lock_texts={
            f"runtime/locks/pytorch-test/{TARGET}.txt": _fixture_lock_text(
                ["demo==1.0.0", "helper==0.2.0"]
            )
        },
    )
    with pytest.raises(builder.LockCheckError):
        builder.check_manifest_locks(unhashed)


def test_check_rejects_missing_target_and_missing_lock_file(tmp_path):
    bad_when = _fixture_manifest_data(
        channels=[_fixture_channel(when=_when(platforms=["linux", "win32"]))],
        stacks=[],
    )
    missing_target = _write_fixture(tmp_path / "missing-target", bad_when)
    with pytest.raises(builder.LockCheckError, match="win32-x86_64-py312"):
        builder.check_manifest_locks(missing_target)

    missing_lock = _write_fixture(
        tmp_path / "missing-lock",
        _fixture_manifest_data(),
        missing_files={f"runtime/locks/pytorch-test/{TARGET}.txt"},
    )
    with pytest.raises(builder.LockCheckError):
        builder.check_manifest_locks(missing_lock)


def test_check_rejects_lock_missing_manifest_pin_and_wrong_path(tmp_path):
    channel_lock = f"runtime/locks/pytorch-test/{TARGET}.txt"
    missing_pin = _write_fixture(
        tmp_path / "missing-pin",
        _fixture_manifest_data(),
        lock_texts={
            channel_lock: _fixture_lock_text([f"demo==1.0.0 --hash=sha256:{HASH_A}"]),
            f"runtime/locks/demo-stack/{TARGET}.txt": _fixture_lock_text(
                [f"overlay==3.0.0 --hash=sha256:{HASH_B}"]
            ),
        },
    )
    with pytest.raises(builder.LockCheckError, match="helper"):
        builder.check_manifest_locks(missing_pin)

    wrong_channel = _fixture_channel(
        locks={TARGET: f"runtime/locks/elsewhere/{TARGET}.txt"}
    )
    wrong_path = _write_fixture(
        tmp_path / "wrong-path",
        _fixture_manifest_data(channels=[wrong_channel], stacks=[]),
    )
    with pytest.raises(builder.LockCheckError, match="must be"):
        builder.check_manifest_locks(wrong_path)


def test_cli_check_returns_nonzero_on_synthetic_failures(tmp_path):
    domain = _fixture_manifest_data()
    bad_lock = _write_fixture(
        tmp_path / "bad",
        domain,
        lock_texts={
            f"runtime/locks/pytorch-test/{TARGET}.txt": _fixture_lock_text(["demo==1.0.0"])
        },
    )
    bad_result = _run_builder("--check", "--manifest", str(bad_lock))
    assert bad_result.returncode != 0
    assert "runtime lock check failed" in bad_result.stderr

    good = _write_fixture(tmp_path / "good", domain)
    good_result = _run_builder("--check", "--manifest", str(good))
    assert good_result.returncode == 0, good_result.stderr


# --- deterministic generation / planning -------------------------------------------------


def _synthetic_hash(requirement: str) -> str:
    return hashlib.sha256(requirement.encode("utf-8")).hexdigest()


def _fake_resolver(requirements, target, index_urls, scratch_dir):
    packages = []
    for requirement in sorted(requirements):
        name, version = requirement.split("==", 1)
        packages.append(
            builder.LockPackage(
                name=builder.canonical_name(name),
                version=version,
                sha256=_synthetic_hash(requirement),
            )
        )
    packages.append(builder.LockPackage("dep-a", "0.1.0", _synthetic_hash("dep-a==0.1.0")))
    return packages


def _fake_fetcher(pins, target, index_urls):
    return [
        builder.LockPackage(
            name=builder.canonical_name(name),
            version=version,
            sha256=_synthetic_hash(f"{name}=={version}"),
        )
        for name, version in pins
    ]


def test_compose_and_render_are_deterministic():
    pins = ["b==2.0", "a==1.0"]
    resolved = [
        builder.LockPackage("a", "1.0", HASH_A),
        builder.LockPackage("dep", "0.1", HASH_B),
        builder.LockPackage("b", "2.0", HASH_C),
    ]
    first = builder.compose_lock_packages(pins, resolved, [])
    second = builder.compose_lock_packages(pins, list(reversed(resolved)), [])
    assert first == second
    assert [pkg.name for pkg in first] == ["a", "b", "dep"]
    assert builder.render_lock(first, header=["fixed"]) == builder.render_lock(second, header=["fixed"])

    with pytest.raises(builder.LockBuildError, match="was not resolved"):
        builder.compose_lock_packages(["a==1.0", "missing==1.0"], resolved, [])
    with pytest.raises(builder.LockBuildError, match="resolved to version"):
        builder.compose_lock_packages(["a==9.0"], resolved, [])


def test_generate_locks_on_synthetic_fixture_is_deterministic(tmp_path):
    manifest_path = _write_fixture(
        tmp_path,
        _fixture_manifest_data(),
        materialize_locks=False,
    )
    scratch = tmp_path / "scratch"
    first = builder.generate_locks(
        manifest_path,
        [TARGET],
        resolve=_fake_resolver,
        fetch=_fake_fetcher,
        scratch_dir=scratch,
    )
    channel_lock = tmp_path / "runtime" / "locks" / "pytorch-test" / f"{TARGET}.txt"
    stack_lock = tmp_path / "runtime" / "locks" / "demo-stack" / f"{TARGET}.txt"
    assert channel_lock.is_file()
    assert stack_lock.is_file()
    first_channel = channel_lock.read_text(encoding="utf-8")
    first_stack = stack_lock.read_text(encoding="utf-8")
    assert first.packages == 3 + 1
    assert "dep-a==0.1.0 --hash=sha256:" in first_channel
    assert "overlay==3.0.0 --hash=sha256:" in first_stack
    assert "# source-distributions: none" in first_channel.splitlines()
    assert "# source-distributions: none" in first_stack.splitlines()

    builder.check_manifest_locks(manifest_path)
    second = builder.generate_locks(
        manifest_path,
        [TARGET],
        resolve=_fake_resolver,
        fetch=_fake_fetcher,
        scratch_dir=scratch,
    )
    assert second.written == first.written
    assert channel_lock.read_text(encoding="utf-8") == first_channel
    assert stack_lock.read_text(encoding="utf-8") == first_stack

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["channels"][0]["pins"] = ["demo==1.1.0", "helper==0.2.0"]
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    builder.generate_locks(
        manifest_path,
        [TARGET],
        resolve=_fake_resolver,
        fetch=_fake_fetcher,
        scratch_dir=scratch,
    )
    changed_channel = channel_lock.read_text(encoding="utf-8")
    assert changed_channel != first_channel
    assert "demo==1.1.0 --hash=sha256:" in changed_channel
    assert "demo==1.0.0" not in changed_channel


def test_artifact_selection_rejects_unlisted_sdist_and_accepts_allowlisted():
    target = builder.parse_target(TARGET)
    unlisted_sdist = builder.artifact_from_filename("demo_pkg-1.0.0.tar.gz", HASH_A)
    assert unlisted_sdist is not None
    assert unlisted_sdist.kind == "sdist"
    with pytest.raises(builder.LockBuildError, match="SOURCE_ONLY_ALLOWLIST"):
        builder.select_artifact([unlisted_sdist], target, name="demo-pkg", version="1.0.0")

    allowed_sdist = builder.artifact_from_filename("tensorrt-11.4.0.106.tar.gz", HASH_B)
    assert allowed_sdist is not None
    chosen = builder.select_artifact([allowed_sdist], target, name="tensorrt", version="11.4.0.106")
    assert chosen.kind == "sdist"
    assert chosen.sha256 == HASH_B

    tensorrt_wheel = builder.artifact_from_filename(
        "tensorrt-11.4.0.106-py3-none-manylinux_2_28_x86_64.whl", HASH_C
    )
    assert tensorrt_wheel is not None
    chosen_wheel = builder.select_artifact(
        [allowed_sdist, tensorrt_wheel], target, name="tensorrt", version="11.4.0.106"
    )
    assert chosen_wheel.kind == "wheel"
    assert chosen_wheel.sha256 == HASH_C

    demo_wheel = builder.artifact_from_filename("demo_pkg-1.0.0-py3-none-any.whl", HASH_A)
    assert demo_wheel is not None
    chosen_demo = builder.select_artifact(
        [unlisted_sdist, demo_wheel], target, name="demo-pkg", version="1.0.0"
    )
    assert chosen_demo.kind == "wheel"


def test_generate_records_allowlisted_sdist_and_rejects_unlisted_sdist(tmp_path):
    allowed_manifest = _fixture_manifest_data(
        stacks=[_fixture_stack(pins=["tensorrt==11.4.0.106"])]
    )
    allowed_path = _write_fixture(
        tmp_path / "allowed", allowed_manifest, materialize_locks=False
    )

    def fetch_allowed(pins, target, index_urls):
        assert list(pins) == [("tensorrt", "11.4.0.106")]
        return [
            builder.LockPackage(
                name="tensorrt",
                version="11.4.0.106",
                sha256=HASH_B,
                artifact_kind="sdist",
            )
        ]

    scratch = tmp_path / "allowed" / "scratch"
    builder.generate_locks(
        allowed_path,
        [TARGET],
        resolve=_fake_resolver,
        fetch=fetch_allowed,
        scratch_dir=scratch,
    )
    stack_lock = (
        tmp_path / "allowed" / "runtime" / "locks" / "demo-stack" / f"{TARGET}.txt"
    )
    first_text = stack_lock.read_text(encoding="utf-8")
    assert "# source-distributions: tensorrt" in first_text.splitlines()
    assert builder.parse_source_distributions_header(first_text) == ("tensorrt",)
    builder.check_manifest_locks(allowed_path)

    builder.generate_locks(
        allowed_path,
        [TARGET],
        resolve=_fake_resolver,
        fetch=fetch_allowed,
        scratch_dir=scratch,
    )
    assert stack_lock.read_text(encoding="utf-8") == first_text

    unlisted_manifest = _fixture_manifest_data(
        stacks=[_fixture_stack(pins=["unlisted==1.0.0"])]
    )
    unlisted_path = _write_fixture(
        tmp_path / "unlisted", unlisted_manifest, materialize_locks=False
    )

    def fetch_unlisted(pins, target, index_urls):
        assert list(pins) == [("unlisted", "1.0.0")]
        return [
            builder.LockPackage(
                name="unlisted",
                version="1.0.0",
                sha256=HASH_A,
                artifact_kind="sdist",
            )
        ]

    with pytest.raises(builder.LockBuildError, match="SOURCE_ONLY_ALLOWLIST"):
        builder.generate_locks(
            unlisted_path,
            [TARGET],
            resolve=_fake_resolver,
            fetch=fetch_unlisted,
            scratch_dir=tmp_path / "unlisted" / "scratch",
        )


def test_check_enforces_source_distribution_header_gates(tmp_path):
    assert builder.format_source_distributions_header([]) == "# source-distributions: none"
    assert (
        builder.format_source_distributions_header(["tensorrt-cu13", "tensorrt"])
        == "# source-distributions: tensorrt, tensorrt-cu13"
    )
    with pytest.raises(builder.LockCheckError, match="SOURCE_ONLY_ALLOWLIST"):
        builder.format_source_distributions_header(["demo-pkg"])

    manifest_data = _fixture_manifest_data(
        stacks=[_fixture_stack(pins=["tensorrt==11.4.0.106"])]
    )
    stack_rel = f"runtime/locks/demo-stack/{TARGET}.txt"
    requirement = f"tensorrt==11.4.0.106 --hash=sha256:{HASH_B}"

    valid_path = _write_fixture(
        tmp_path / "valid-header",
        manifest_data,
        lock_texts={stack_rel: _fixture_lock_text([requirement], sources=("tensorrt",))},
    )
    summary = builder.check_manifest_locks(valid_path)
    assert summary.source_distributions == 1

    outside_path = _write_fixture(
        tmp_path / "outside-allowed",
        manifest_data,
        lock_texts={
            stack_rel: "# fixture lock\n# source-distributions: demo\n\n" + requirement + "\n"
        },
    )
    with pytest.raises(builder.LockCheckError, match="outside SOURCE_ONLY_ALLOWLIST"):
        builder.check_manifest_locks(outside_path)

    missing_path = _write_fixture(
        tmp_path / "declared-missing",
        manifest_data,
        lock_texts={
            stack_rel: _fixture_lock_text(
                [requirement], sources=("tensorrt", "tensorrt-cu13")
            )
        },
    )
    with pytest.raises(builder.LockCheckError, match="no such requirement"):
        builder.check_manifest_locks(missing_path)

    undeclared_path = _write_fixture(
        tmp_path / "undeclared",
        manifest_data,
        lock_texts={stack_rel: _fixture_lock_text([requirement], sources=())},
    )
    with pytest.raises(builder.LockCheckError, match="is not declared"):
        builder.check_manifest_locks(undeclared_path)

    no_header_path = _write_fixture(
        tmp_path / "no-header",
        manifest_data,
        lock_texts={stack_rel: "# fixture lock\n\n" + requirement + "\n"},
    )
    with pytest.raises(builder.LockCheckError, match="missing required"):
        builder.check_manifest_locks(no_header_path)

    duplicate_header_path = _write_fixture(
        tmp_path / "duplicate-header",
        manifest_data,
        lock_texts={
            stack_rel: (
                "# fixture lock\n"
                "# source-distributions: none\n"
                "# source-distributions: tensorrt\n\n"
                + requirement
                + "\n"
            )
        },
    )
    with pytest.raises(builder.LockCheckError, match="duplicate"):
        builder.check_manifest_locks(duplicate_header_path)


# --- manifest-only pin invariant ---------------------------------------------------------


def test_no_new_bare_torch_or_numpy_pins_in_app_code():
    pattern = re.compile(r"\b(?:torch|numpy)\s*==\s*[0-9]")
    matches: list[str] = []
    for base in (ROOT / "src", ROOT / "backend" / "rve_backend"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            relative = path.relative_to(ROOT).as_posix()
            if "/tests/" in f"/{relative}" or path.name.startswith("test_"):
                continue
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{relative}:{line_number}:{line.strip()}")
    assert not matches, f"bare torch/numpy pins added to app code: {matches}"
    assert not [item for item in matches if item.startswith("src/runtime/")]
