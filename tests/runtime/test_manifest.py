"""Schema validation, path safety and digest tests for ``src.runtime.manifest``."""

from __future__ import annotations

import ast
import copy
import json
import os
import sys
from pathlib import Path

import pytest

# The app and backend both own a `src` namespace package; the suite's conftest puts the
# backend first. Mirror the house pattern for app modules (`test_seek_ceiling.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.runtime.manifest import (  # noqa: E402
    Channel,
    ManifestError,
    RuntimeManifest,
    Stack,
    WhenPredicate,
    load_manifest,
    manifest_digest,
    resolve_manifest_path,
)


def _when(**overrides):
    data = {
        "platforms": ["linux"],
        "arches": ["x86_64"],
        "python": "3.12",
        "gpu_vendors": ["nvidia"],
        "min_driver": "550.54",
        "min_compute_capability": [8, 0],
        "priority": 10,
    }
    data.update(overrides)
    return data


def _channel(**overrides):
    data = {
        "id": "pytorch-cuda",
        "kind": "pytorch",
        "label": "PyTorch CUDA",
        "provides": ["pytorch (cuda)"],
        "when": _when(),
        "pins": ["torch==2.9.0+cu130", "torchvision==0.24.0+cu130"],
        "index_urls": ["https://download.pytorch.org/whl/cu130"],
        "locks": {"linux-x86_64-py312": "runtime/locks/pytorch-cuda/linux-x86_64-py312.txt"},
        "verified_size_bytes": 2_500_000_000,
        "no_deps": False,
    }
    data.update(overrides)
    return data


def _stack(**overrides):
    data = {
        "id": "trt-standard",
        "label": "TensorRT standard",
        "requires_channel": "pytorch-cuda",
        "install_dir": "vendor/trt-standard-2.15.0",
        "provides": ["tensorrt"],
        "when": _when(),
        "pins": ["torch_tensorrt==2.15.0+cu132"],
        "index_urls": ["https://pypi.nvidia.com"],
        "locks": {"linux-x86_64-py312": "runtime/locks/trt-standard/linux-x86_64-py312.txt"},
        "no_deps": True,
        "verified_size_bytes": 1_000_000,
    }
    data.update(overrides)
    return data


def _manifest_data(**overrides):
    data = {
        "schema": 1,
        "python": "3.12.9",
        "channels": [_channel()],
        "stacks": [_stack()],
        "legacy_cleanup": ["torch_tensorrt", "tensorrt_cu12"],
    }
    data.update(overrides)
    return data


def _lock_paths(data):
    paths = set()
    if isinstance(data, dict):
        for key in ("channels", "stacks"):
            entries = data.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("locks"), dict):
                        for value in entry["locks"].values():
                            if isinstance(value, str):
                                paths.add(value)
    return sorted(paths)


def _materialize(tmp_path: Path, data, *, missing_files=(), manifest_name="runtime/manifest.json"):
    manifest_path = tmp_path / manifest_name
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    for rel in _lock_paths(data):
        if rel in set(missing_files):
            continue
        if not rel or rel.startswith("/") or ".." in rel.split("/"):
            continue
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# lock\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return manifest_path


def _write_and_expect_error(tmp_path: Path, data, *, missing_files=()):
    path = _materialize(tmp_path, data, missing_files=missing_files)
    with pytest.raises(ManifestError):
        load_manifest(str(path))


# --- valid load and path resolution -------------------------------------------------------


def test_valid_manifest_loads(tmp_path):
    path = _materialize(tmp_path, _manifest_data())
    manifest = load_manifest(str(path))

    assert isinstance(manifest, RuntimeManifest)
    assert manifest.schema == 1
    assert manifest.python == "3.12.9"
    assert manifest.root_dir == str(tmp_path)
    assert manifest.legacy_cleanup == ("torch_tensorrt", "tensorrt_cu12")
    assert len(manifest.channels) == 1
    assert len(manifest.stacks) == 1

    channel = manifest.channels[0]
    assert isinstance(channel, Channel)
    assert channel.id == "pytorch-cuda"
    assert channel.kind == "pytorch"
    assert channel.label == "PyTorch CUDA"
    assert channel.provides == ("pytorch (cuda)",)
    assert isinstance(channel.when, WhenPredicate)
    assert channel.when.platforms == ("linux",)
    assert channel.when.arches == ("x86_64",)
    assert channel.when.min_driver == "550.54"
    assert channel.when.min_compute_capability == (8, 0)
    assert channel.when.priority == 10
    assert channel.pins == ("torch==2.9.0+cu130", "torchvision==0.24.0+cu130")
    assert channel.index_urls == ("https://download.pytorch.org/whl/cu130",)
    assert channel.locks == {"linux-x86_64-py312": "runtime/locks/pytorch-cuda/linux-x86_64-py312.txt"}
    assert channel.verified_size_bytes == 2_500_000_000
    assert channel.no_deps is False

    stack = manifest.stacks[0]
    assert isinstance(stack, Stack)
    assert stack.id == "trt-standard"
    assert stack.requires_channel == "pytorch-cuda"
    assert stack.install_dir == "vendor/trt-standard-2.15.0"
    assert stack.no_deps is True
    assert manifest.channel("pytorch-cuda") is channel
    assert manifest.stack("trt-standard") is stack
    assert manifest.channel("missing") is None
    assert manifest.stack("missing") is None


def test_optional_when_fields_may_be_null_or_absent(tmp_path):
    when = _when()
    del when["min_driver"]
    del when["min_compute_capability"]
    channel = _channel(when=when)
    path = _materialize(tmp_path, _manifest_data(channels=[channel], stacks=[]))
    manifest = load_manifest(str(path))
    assert manifest.channels[0].when.min_driver is None
    assert manifest.channels[0].when.min_compute_capability is None


def test_empty_channels_and_stacks_are_structurally_valid(tmp_path):
    path = _materialize(tmp_path, _manifest_data(channels=[], stacks=[], legacy_cleanup=[]))
    manifest = load_manifest(str(path))
    assert manifest.channels == ()
    assert manifest.stacks == ()
    assert manifest.legacy_cleanup == ()


def test_missing_locks_mapping_entries_are_allowed_at_load(tmp_path):
    channel = _channel(locks={})
    path = _materialize(tmp_path, _manifest_data(channels=[channel], stacks=[]))
    manifest = load_manifest(str(path))
    assert manifest.channels[0].locks == {}


def test_direct_manifest_directory_acts_as_root(tmp_path):
    data = _manifest_data(
        channels=[_channel(locks={"linux-x86_64-py312": "locks/pytorch-cuda/linux-x86_64-py312.txt"})],
        stacks=[],
    )
    path = _materialize(tmp_path, data, manifest_name="manifest.json")
    manifest = load_manifest(str(path))
    assert manifest.root_dir == str(tmp_path)


def test_resolve_manifest_path_is_testable(tmp_path, monkeypatch):
    explicit = resolve_manifest_path(tmp_path)
    assert explicit == str(tmp_path / "runtime" / "manifest.json")

    repo_expectation = str(Path(__file__).resolve().parents[2] / "runtime" / "manifest.json")
    if not hasattr(sys, "_MEIPASS"):
        assert resolve_manifest_path() == repo_expectation

    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert resolve_manifest_path() == str(tmp_path / "runtime" / "manifest.json")


# --- malformed top level / JSON -----------------------------------------------------------


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.pop("schema"),
        lambda d: d.pop("python"),
        lambda d: d.pop("channels"),
        lambda d: d.pop("stacks"),
        lambda d: d.pop("legacy_cleanup"),
        lambda d: d.update({"unknown_top": 1}),
        lambda d: d.update({"schema": 2}),
        lambda d: d.update({"schema": "1"}),
        lambda d: d.update({"schema": True}),
        lambda d: d.update({"python": "3.12.x"}),
        lambda d: d.update({"python": "3"}),
        lambda d: d.update({"python": 312}),
        lambda d: d.update({"channels": "not-a-list"}),
        lambda d: d.update({"stacks": {}}),
        lambda d: d.update({"legacy_cleanup": "torch"}),
        lambda d: d.update({"legacy_cleanup": ["https://example.test/x"]}),
        lambda d: d.update({"legacy_cleanup": ["bad/name"]}),
        lambda d: d.update({"legacy_cleanup": [14]}),
    ],
)
def test_malformed_top_level_is_rejected(tmp_path, mutation):
    data = _manifest_data()
    mutation(data)
    _write_and_expect_error(tmp_path, data)


def test_non_object_top_level_is_rejected(tmp_path):
    path = tmp_path / "runtime" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(str(path))


def test_invalid_json_is_rejected(tmp_path):
    path = tmp_path / "runtime" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(str(path))


def test_missing_manifest_file_is_rejected(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(str(tmp_path / "runtime" / "manifest.json"))


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "runtime" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"schema": 1, "schema": 1}', encoding="utf-8")
    with pytest.raises(ManifestError) as excinfo:
        load_manifest(str(path))
    assert "duplicate JSON key" in str(excinfo.value)


# --- channels ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d["channels"][0].update({"unknown_field": True}),
        lambda d: d["channels"][0].pop("no_deps"),
        lambda d: d["channels"][0].update({"id": "BadSlug"}),
        lambda d: d["channels"][0].update({"id": "has space"}),
        lambda d: d["channels"][0].update({"kind": "torch"}),
        lambda d: d["channels"][0].update({"kind": "tensorrt"}),
        lambda d: d["channels"][0].update({"label": ""}),
        lambda d: d["channels"][0].update({"label": 5}),
        lambda d: d["channels"][0].update({"provides": []}),
        lambda d: d["channels"][0].update({"provides": "pytorch (cuda)"}),
        lambda d: d["channels"][0].update({"provides": [1]}),
        lambda d: d["channels"][0].update({"provides": ["pytorch (cuda)", "pytorch (cuda)"]}),
        lambda d: d["channels"][0].update({"pins": []}),
        lambda d: d["channels"][0].update({"pins": "torch==2.9.0+cu130"}),
        lambda d: d["channels"][0].update({"verified_size_bytes": 0}),
        lambda d: d["channels"][0].update({"verified_size_bytes": -5}),
        lambda d: d["channels"][0].update({"verified_size_bytes": 1.5}),
        lambda d: d["channels"][0].update({"verified_size_bytes": True}),
        lambda d: d["channels"][0].update({"no_deps": "false"}),
        lambda d: d["channels"][0].update({"no_deps": 1}),
    ],
)
def test_malformed_channel_fields_are_rejected(tmp_path, mutation):
    data = _manifest_data()
    mutation(data)
    _write_and_expect_error(tmp_path, data)


@pytest.mark.parametrize(
    "pin",
    [
        "torch",
        "torch>=2.9.0",
        "torch==2.9.*",
        "torch===2.9.0",
        "torch @ https://download.pytorch.org/whl/torch.whl",
        "https://download.pytorch.org/whl/torch-2.9.0.whl",
        "torch==2.9.0; python_version >= '3.12'",
        "torch == 2.9.0",
        "",
        7,
    ],
)
def test_unpinned_or_unsafe_pins_are_rejected(tmp_path, pin):
    data = _manifest_data()
    data["channels"][0]["pins"] = [pin]
    _write_and_expect_error(tmp_path, data)


@pytest.mark.parametrize(
    "pin",
    [
        "torch==2.9.0+cu130",
        "torchvision==0.24.0+cu130",
        "triton==3.5.1",
        "numpy==2.2.2",
        "opencv-python-headless==4.11.0.86",
        "pkg[extra]==1.2.3rc1",
    ],
)
def test_valid_pins_are_accepted(tmp_path, pin):
    data = _manifest_data(channels=[_channel(pins=[pin])], stacks=[])
    path = _materialize(tmp_path, data)
    assert load_manifest(str(path)).channels[0].pins == (pin,)


@pytest.mark.parametrize(
    "urls",
    [
        "https://download.pytorch.org/whl/cu130",
        ["http://download.pytorch.org/whl/cu130"],
        ["file:///tmp/index"],
        ["https://"],
        ["https://example.test/has space"],
        [123],
    ],
)
def test_bad_index_urls_are_rejected(tmp_path, urls):
    data = _manifest_data()
    data["channels"][0]["index_urls"] = urls
    _write_and_expect_error(tmp_path, data)


def test_empty_index_urls_are_allowed(tmp_path):
    data = _manifest_data(channels=[_channel(index_urls=[])], stacks=[])
    path = _materialize(tmp_path, data)
    assert load_manifest(str(path)).channels[0].index_urls == ()


def test_duplicate_channel_id_is_rejected(tmp_path):
    first = _channel()
    second = _channel(label="Duplicate")
    data = _manifest_data(channels=[first, second], stacks=[])
    _write_and_expect_error(tmp_path, data)


def test_duplicate_stack_id_is_rejected(tmp_path):
    first = _stack()
    second = _stack(label="Duplicate")
    data = _manifest_data(stacks=[first, second])
    _write_and_expect_error(tmp_path, data)


# --- when predicates -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "when_patch",
    [
        lambda w: w.pop("platforms"),
        lambda w: w.pop("arches"),
        lambda w: w.pop("python"),
        lambda w: w.pop("gpu_vendors"),
        lambda w: w.pop("priority"),
        lambda w: w.update({"unknown_when": 1}),
        lambda w: w.update({"platforms": []}),
        lambda w: w.update({"platforms": ["Linux"]}),
        lambda w: w.update({"platforms": ["plan9"]}),
        lambda w: w.update({"platforms": "linux"}),
        lambda w: w.update({"platforms": ["linux", "linux"]}),
        lambda w: w.update({"arches": []}),
        lambda w: w.update({"arches": ["ARM64"]}),
        lambda w: w.update({"arches": ["sparc"]}),
        lambda w: w.update({"arches": "x86_64"}),
        lambda w: w.update({"python": "3.12.9"}),
        lambda w: w.update({"python": "3"}),
        lambda w: w.update({"python": 3.12}),
        lambda w: w.update({"gpu_vendors": "nvidia"}),
        lambda w: w.update({"gpu_vendors": ["NVIDIA"]}),
        lambda w: w.update({"gpu_vendors": ["nvidia", "nvidia"]}),
        lambda w: w.update({"gpu_vendors": ["cpu", "nvidia"]}),
        lambda w: w.update({"gpu_vendors": [5]}),
        lambda w: w.update({"min_driver": ">=550"}),
        lambda w: w.update({"min_driver": "550"}),
        lambda w: w.update({"min_driver": "550.x"}),
        lambda w: w.update({"min_driver": 550}),
        lambda w: w.update({"min_compute_capability": [8]}),
        lambda w: w.update({"min_compute_capability": [8, "0"]}),
        lambda w: w.update({"min_compute_capability": [-1, 0]}),
        lambda w: w.update({"min_compute_capability": [True, 0]}),
        lambda w: w.update({"min_compute_capability": "8.0"}),
        lambda w: w.update({"min_compute_capability": [8, 0, 1]}),
        lambda w: w.update({"priority": True}),
        lambda w: w.update({"priority": 1.5}),
        lambda w: w.update({"priority": "10"}),
    ],
)
def test_malformed_when_fields_are_rejected(tmp_path, when_patch):
    data = _manifest_data()
    when_patch(data["channels"][0]["when"])
    _write_and_expect_error(tmp_path, data)


def test_platform_and_arch_aliases_are_canonicalized(tmp_path):
    when = _when(platforms=["windows"], arches=["aarch64"], gpu_vendors=["cpu"])
    data = _manifest_data(channels=[_channel(when=when)], stacks=[])
    path = _materialize(tmp_path, data)
    manifest = load_manifest(str(path))
    assert manifest.channels[0].when.platforms == ("win32",)
    assert manifest.channels[0].when.arches == ("arm64",)
    assert manifest.channels[0].when.gpu_vendors == ("cpu",)


# --- stacks --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d["stacks"][0].update({"requires_channel": "missing-channel"}),
        lambda d: d["stacks"][0].update({"unknown_field": 1}),
        lambda d: d["stacks"][0].pop("requires_channel"),
        lambda d: d["stacks"][0].update({"install_dir": "trt-standard-2.15.0"}),
        lambda d: d["stacks"][0].update({"install_dir": "vendor"}),
        lambda d: d["stacks"][0].update({"install_dir": "vendor/"}),
        lambda d: d["stacks"][0].update({"install_dir": "vendor/../outside"}),
        lambda d: d["stacks"][0].update({"install_dir": "vendor/trt/../../outside"}),
        lambda d: d["stacks"][0].update({"install_dir": "/tmp/vendor/x"}),
        lambda d: d["stacks"][0].update({"install_dir": "vendor\\trt-standard"}),
        lambda d: d["stacks"][0].update({"install_dir": "C:/vendor/trt"}),
        lambda d: d["stacks"][0].update({"install_dir": "~vendor/trt"}),
        lambda d: d["stacks"][0].update({"verified_size_bytes": 0}),
        lambda d: d["stacks"][0].update({"no_deps": False, "pins": ["torch"]}),
    ],
)
def test_malformed_stack_fields_are_rejected(tmp_path, mutation):
    data = _manifest_data()
    mutation(data)
    _write_and_expect_error(tmp_path, data)


def test_stack_with_valid_requires_channel_loads(tmp_path):
    data = _manifest_data()
    path = _materialize(tmp_path, data)
    manifest = load_manifest(str(path))
    assert manifest.stacks[0].requires_channel == manifest.channels[0].id


# --- lock paths ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lock_target,lock_path",
    [
        ("linux-x86_64-py312", "/absolute/lock.txt"),
        ("linux-x86_64-py312", "../outside.txt"),
        ("linux-x86_64-py312", "runtime/locks/../../outside.txt"),
        ("linux-x86_64-py312", "runtime/locks/../../../etc/passwd"),
        ("linux-x86_64-py312", "runtime\\locks\\x.txt"),
        ("linux-x86_64-py312", "~/.cache/lock.txt"),
        ("linux-x86_64-py312", "C:/locks/x.txt"),
        ("linux-x86_64-py312", "runtime//locks/x.txt"),
        ("linux-x86_64-py312", "./runtime/locks/x.txt"),
        ("linux-x86_64-py312", ""),
        ("linux-x86_64-py312", 5),
        ("linux-x86_64", "runtime/locks/x.txt"),
        ("linux-x86_64-py312-extra", "runtime/locks/x.txt"),
        ("plan9-x86_64-py312", "runtime/locks/x.txt"),
        ("linux-sparc-py312", "runtime/locks/x.txt"),
        ("linux-x86_64-py", "runtime/locks/x.txt"),
        (5, "runtime/locks/x.txt"),
    ],
)
def test_bad_lock_entries_are_rejected(tmp_path, lock_target, lock_path):
    data = _manifest_data()
    data["channels"][0]["locks"] = {lock_target: lock_path}
    _write_and_expect_error(tmp_path, data)


def test_locks_wrong_container_is_rejected(tmp_path):
    data = _manifest_data()
    data["channels"][0]["locks"] = ["runtime/locks/x.txt"]
    _write_and_expect_error(tmp_path, data)


def test_declared_lock_file_missing_is_rejected(tmp_path):
    data = _manifest_data()
    missing = data["channels"][0]["locks"]["linux-x86_64-py312"]
    _write_and_expect_error(tmp_path, data, missing_files=[missing])


def test_lock_file_must_not_be_directory(tmp_path):
    data = _manifest_data()
    rel = data["channels"][0]["locks"]["linux-x86_64-py312"]
    path = _materialize(tmp_path, data)
    lock_file = tmp_path / rel
    lock_file.unlink()
    lock_file.mkdir()
    with pytest.raises(ManifestError):
        load_manifest(str(path))


def test_symlink_lock_file_is_rejected(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    data = _manifest_data()
    rel = data["channels"][0]["locks"]["linux-x86_64-py312"]
    path = _materialize(tmp_path, data)
    lock_file = tmp_path / rel
    lock_file.unlink()
    try:
        os.symlink(outside, lock_file)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(ManifestError):
        load_manifest(str(path))


def test_symlink_path_component_is_rejected(tmp_path):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    data = _manifest_data()
    rel = data["channels"][0]["locks"]["linux-x86_64-py312"]
    path = _materialize(tmp_path, data)
    locks_dir = tmp_path / "runtime" / "locks"
    for child in list(locks_dir.rglob("*")):
        if child.is_file():
            child.unlink()
    for child in sorted(locks_dir.rglob("*"), reverse=True):
        if child.is_dir():
            child.rmdir()
    locks_dir.rmdir()
    try:
        os.symlink(outside_dir, locks_dir)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    target = outside_dir / Path(rel).relative_to("runtime/locks")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# lock\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(str(path))


# --- digest --------------------------------------------------------------------------------


def _reverse_keys(value):
    if isinstance(value, dict):
        return {key: _reverse_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_keys(item) for item in value]
    return value


def test_manifest_digest_is_stable_and_key_order_independent(tmp_path):
    data = _manifest_data()
    path = _materialize(tmp_path, data)
    manifest = load_manifest(str(path))
    digest = manifest_digest(manifest)
    assert isinstance(digest, str)
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)

    path.write_text(json.dumps(_reverse_keys(data), indent=7), encoding="utf-8")
    reordered = load_manifest(str(path))
    assert manifest_digest(reordered) == digest

    other_root = tmp_path / "copy"
    copy_path = _materialize(other_root, data)
    copied = load_manifest(str(copy_path))
    assert copied.root_dir != manifest.root_dir
    assert manifest_digest(copied) == digest


def test_manifest_digest_changes_with_data(tmp_path):
    data = _manifest_data()
    path = _materialize(tmp_path, data)
    digest = manifest_digest(load_manifest(str(path)))

    changed = copy.deepcopy(data)
    changed["channels"][0]["pins"][0] = "torch==2.10.0+cu130"
    path.write_text(json.dumps(changed, indent=2), encoding="utf-8")
    changed_digest = manifest_digest(load_manifest(str(path)))
    assert changed_digest != digest

    changed_again = copy.deepcopy(data)
    changed_again["channels"][0]["when"]["priority"] = 11
    path.write_text(json.dumps(changed_again, indent=2), encoding="utf-8")
    assert manifest_digest(load_manifest(str(path))) != digest


def test_manifest_digest_rejects_wrong_type():
    with pytest.raises(TypeError):
        manifest_digest({"schema": 1})


# --- module purity -------------------------------------------------------------------------


def test_runtime_sources_do_not_import_qt_subprocess_or_network():
    runtime_dir = Path(__file__).resolve().parents[2] / "src" / "runtime"
    files = sorted(runtime_dir.glob("*.py"))
    assert files, "src/runtime has no Python sources"
    forbidden = {
        "PySide6", "PyQt5", "PyQt6", "shiboken6", "requests",
        "socket", "http", "urllib.request", "aiohttp", "httpx",
    }
    # Contract change 6: the process-execution modules runner.py/verify.py may
    # import subprocess directly; every other runtime module stays subprocess-free.
    subprocess_allowed = {"runner.py", "verify.py"}
    for source_file in files:
        tree = ast.parse(source_file.read_text(encoding="utf-8"), filename=str(source_file))
        forbidden_for_file = set(forbidden)
        if source_file.name not in subprocess_allowed:
            forbidden_for_file.add("subprocess")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_for_file, f"{source_file.name}: forbidden import {alias.name}"
                    assert alias.name != "urllib.request"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                top = module.split(".")[0]
                assert top not in forbidden_for_file, f"{source_file.name}: forbidden import from {module}"
                assert not module.startswith("urllib.request")
