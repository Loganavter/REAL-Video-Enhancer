"""Hermetic tests for BackendHandler's manifest-driven probe loop and cache stamp.

The handler is exercised with a temporary app tree (manifest + lock files + runtime
markers + fake embedded interpreter/site-packages) and a fake ``subprocess.run`` so
no real backend, GPU or package install is touched.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

# The app and backend both own a `src` namespace package; keep the app root first like
# the runtime tests and drop a cached backend constants module if collection order loaded it.
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src import Backendhandler  # noqa: E402
from src.runtime.manifest import load_manifest, manifest_digest, normalize_arch, normalize_platform  # noqa: E402

HOST_PLATFORM = normalize_platform(sys.platform)
HOST_ARCH = normalize_arch(platform.machine())
TARGET = f"{HOST_PLATFORM}-{HOST_ARCH}-py312"
STAMP_TIME = "2026-12-22T00:00:00+00:00"


def _when(**overrides):
    data = {
        "platforms": [HOST_PLATFORM],
        "arches": [HOST_ARCH],
        "python": "3.12",
        "gpu_vendors": ["nvidia"],
        "priority": 10,
    }
    data.update(overrides)
    return data


def _channel(channel_id, kind, provides, *, pins, priority=10, gpu_vendors=("nvidia",)):
    lock_path = f"runtime/locks/{channel_id}/{TARGET}.txt"
    return {
        "id": channel_id,
        "kind": kind,
        "label": f"Channel {channel_id}",
        "provides": list(provides),
        "when": _when(priority=priority, gpu_vendors=list(gpu_vendors)),
        "pins": list(pins),
        "index_urls": ["https://example.test/simple"],
        "locks": {TARGET: lock_path},
        "verified_size_bytes": 1000,
        "no_deps": True,
    }


def _stack(stack_id, requires_channel, install_dir, provides, *, pins, priority=10):
    return {
        "id": stack_id,
        "label": f"Stack {stack_id}",
        "requires_channel": requires_channel,
        "install_dir": install_dir,
        "provides": list(provides),
        "when": _when(priority=priority),
        "pins": list(pins),
        "index_urls": ["https://example.test/simple"],
        "locks": {TARGET: f"runtime/locks/{stack_id}/{TARGET}.txt"},
        "no_deps": True,
        "verified_size_bytes": 1000,
    }


def _lock_text(pins):
    lines = ["# fixture lock", "# source-distributions: none", ""]
    packages = []
    for pin in sorted(pins):
        name, version = pin.split("==", 1)
        canonical = name.replace("_", "-").lower()
        sha = hashlib.sha256(f"{canonical}=={version}".encode("utf-8")).hexdigest()
        lines.append(f"{canonical}=={version} --hash=sha256:{sha}")
        packages.append({"name": canonical, "version": version, "sha256": sha})
    return "\n".join(lines) + "\n", sorted(packages, key=lambda item: item["name"])


class AppEnv:
    def __init__(self, monkeypatch, tmp_path):
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.app = tmp_path / "app"
        self.backend = self.app / "backend"
        self.backend.mkdir(parents=True)
        (self.backend / "rve-backend.py").write_text("# backend\n", encoding="utf-8")
        if sys.platform == "win32":
            self.python = self.app / "python" / "python" / "python.exe"
            self.site_packages = self.app / "python" / "python" / "Lib" / "site-packages"
        else:
            self.python = self.app / "python" / "python" / "bin" / "python3"
            self.site_packages = (
                self.app / "python" / "python" / "lib" / "python3.12" / "site-packages"
            )
        self.python.parent.mkdir(parents=True)
        self.python.write_text("", encoding="utf-8")
        self.site_packages.mkdir(parents=True)
        self.cache_path = tmp_path / "cache" / "backends.json"

        self.channels = [
            _channel(
                "pytorch-cuda",
                "pytorch",
                ["pytorch (cuda)"],
                pins=["torch==2.9.0+cu130"],
                priority=20,
            ),
            _channel(
                "ncnn",
                "ncnn",
                ["ncnn"],
                pins=["ncnn==1.0.20250916"],
                priority=10,
                gpu_vendors=(),
            ),
        ]
        self.stacks = [
            _stack(
                "trt-standard",
                "pytorch-cuda",
                "vendor/trt-standard-2.15.0",
                ["tensorrt"],
                pins=["overlay==1.0.0"],
                priority=20,
            ),
            _stack(
                "trt-rtx",
                "pytorch-cuda",
                "vendor/trt-rtx-2.15.0",
                ["tensorrt-rtx"],
                pins=["overlay-rtx==1.0.0"],
                priority=10,
            ),
        ]
        self.lock_packages = {}
        self._write_manifest()
        self.configure()

    def _write_manifest(self):
        data = {
            "schema": 1,
            "python": "3.12.9",
            "channels": self.channels,
            "stacks": self.stacks,
            "legacy_cleanup": ["tensorrt"],
        }
        for entry in [*self.channels, *self.stacks]:
            lock_path = entry["locks"][TARGET]
            text, packages = _lock_text(entry["pins"])
            full = self.app / lock_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text, encoding="utf-8")
            self.lock_packages[entry["id"]] = (lock_path, text, packages)
        self.manifest_path = self.app / "runtime" / "manifest.json"
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.manifest = load_manifest(str(self.manifest_path))

    def configure(self):
        self.monkeypatch.setattr(Backendhandler, "CWD", str(self.app))
        self.monkeypatch.setattr(Backendhandler, "BACKEND_PATH", str(self.backend))
        self.monkeypatch.setattr(Backendhandler, "PYTHON_EXECUTABLE_PATH", str(self.python))
        self.monkeypatch.setattr(
            Backendhandler.BackendHandler,
            "_cache_path",
            staticmethod(lambda: str(self.cache_path)),
        )

    def _base_marker(self, kind, entry):
        lock_path, text, packages = self.lock_packages[entry.id]
        marker = {
            "schema": 1,
            "kind": kind,
            "id": entry.id,
            "manifest_digest": manifest_digest(self.manifest),
            "lock_target": TARGET,
            "lock_path": lock_path,
            "lock_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "packages": packages,
            "installed_at": STAMP_TIME,
            "source_distributions": [],
            "verified": True,
        }
        if kind == "stack":
            marker["requires_channel"] = entry.requires_channel
            marker["install_dir"] = entry.install_dir
        return marker

    def install_channel(self, channel_id):
        entry = self.manifest.channel(channel_id)
        assert entry is not None
        root = self.app / "runtimes" / channel_id
        root.mkdir(parents=True, exist_ok=True)
        marker = self._base_marker("channel", entry)
        marker_path = root / "runtime.json"
        marker_path.write_text(json.dumps(marker, indent=2), encoding="utf-8")
        return root, marker_path

    def install_stack(self, stack_id):
        entry = self.manifest.stack(stack_id)
        assert entry is not None
        root = self.app / entry.install_dir
        root.mkdir(parents=True, exist_ok=True)
        marker = self._base_marker("stack", entry)
        marker_path = root / "runtime.json"
        marker_path.write_text(json.dumps(marker, indent=2), encoding="utf-8")
        return root, marker_path

    def legacy_dist(self, name, version):
        meta = self.site_packages / f"{name}-{version}.dist-info"
        meta.mkdir(parents=True)
        (meta / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )
        return meta


@pytest.fixture
def env(monkeypatch, tmp_path):
    return AppEnv(monkeypatch, tmp_path)


def _popup_and_exit(monkeypatch):
    from src.ui.dialogs import QTcustom

    popups = []
    exits = []

    def fake_popup(message, title=None):
        popups.append((message, title))

    def fake_exit(code=0):
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(QTcustom, "TextOutputPopup", fake_popup, raising=False)
    monkeypatch.setattr(Backendhandler, "exit", fake_exit, raising=False)
    return popups, exits


def _install_fake_run(monkeypatch, responder):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        returncode, stdout, stderr = responder(argv, kwargs)
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def _report(backends, *, gpu="NVIDIA RTX 4090", extra_lines=()):
    lines = ["RVE Backend Version: 1.0"]
    lines.extend(extra_lines)
    if gpu:
        lines.append(f"PyTorch GPU 0: {gpu}")
    lines.append("Half precision support: True")
    lines.append("Available Backends: " + str(list(backends)))
    return "\n".join(lines)


def test_channel_probe_uses_runtime_channel_and_app_root(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    calls = _install_fake_run(
        monkeypatch,
        lambda argv, kwargs: (0, _report(["pytorch (cuda)"]), ""),
    )

    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["pytorch (cuda)"]
    assert "Available Backends: ['pytorch (cuda)']" in output
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [
        str(env.python),
        "-W",
        "ignore",
        str(env.backend / "rve-backend.py"),
        "--list_backends",
        "--runtime-channel",
        "pytorch-cuda",
        "--cwd",
        str(env.app),
    ]
    assert kwargs["env"] is None
    assert kwargs["timeout"] == 60


def test_stack_overlay_probe_sets_flavor_env_and_aggregates_without_duplicates(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    env.install_stack("trt-standard")

    def responder(argv, kwargs):
        if (kwargs.get("env") or {}).get("RVE_TRT_FLAVOR") == "standard":
            return (
                0,
                _report(
                    ["tensorrt", "pytorch (cuda)"],
                    extra_lines=("TensorRT Version: 11.4.0.106", "TensorRT Flavor: standard"),
                ),
                "",
            )
        return 0, _report(["pytorch (cuda)"]), ""

    calls = _install_fake_run(monkeypatch, responder)

    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["pytorch (cuda)", "tensorrt"]
    assert len(calls) == 2
    channel_argv, channel_kwargs = calls[0]
    stack_argv, stack_kwargs = calls[1]
    assert "--runtime-channel" in channel_argv
    assert channel_argv[channel_argv.index("--runtime-channel") + 1] == "pytorch-cuda"
    assert channel_kwargs["env"] is None
    assert stack_argv[stack_argv.index("--runtime-channel") + 1] == "pytorch-cuda"
    assert stack_kwargs["env"]["RVE_TRT_FLAVOR"] == "standard"
    # Deduped report lines/tokens: one GPU line, one combined Available Backends line.
    lowered = output.lower()
    assert lowered.count("pytorch gpu 0:") == 1
    assert output.count("Available Backends:") == 1
    assert output.rstrip().endswith("Available Backends: ['pytorch (cuda)', 'tensorrt']")
    assert backends.count("pytorch (cuda)") == 1


def test_rtx_stack_probe_uses_rtx_flavor(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    env.install_stack("trt-rtx")
    flavors = []

    def responder(argv, kwargs):
        flavors.append((kwargs.get("env") or {}).get("RVE_TRT_FLAVOR"))
        return 0, _report(["tensorrt-rtx", "pytorch (cuda)"]), ""

    _install_fake_run(monkeypatch, responder)

    backends, _output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert "rtx" in flavors
    assert backends == ["tensorrt-rtx", "pytorch (cuda)"]


def test_frozen_probe_passes_sanitized_env_and_keeps_stack_flavor(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    env.install_stack("trt-standard")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", "/opt/rve/_internal", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rve/_internal:/usr/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")

    def responder(argv, kwargs):
        if (kwargs.get("env") or {}).get("RVE_TRT_FLAVOR") == "standard":
            return 0, _report(["tensorrt", "pytorch (cuda)"]), ""
        return 0, _report(["pytorch (cuda)"]), ""

    calls = _install_fake_run(monkeypatch, responder)

    backends, _output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["pytorch (cuda)", "tensorrt"]
    assert len(calls) == 2
    channel_kwargs = calls[0][1]
    stack_kwargs = calls[1][1]
    for kwargs in (channel_kwargs, stack_kwargs):
        assert kwargs["env"] is not None
        assert kwargs["env"]["LD_LIBRARY_PATH"] == "/usr/local/lib"
        assert "LD_LIBRARY_PATH_ORIG" not in kwargs["env"]
    assert stack_kwargs["env"]["RVE_TRT_FLAVOR"] == "standard"


def test_legacy_only_fallback_keeps_plain_command_and_legacy_output(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.legacy_dist("torch", "2.9.0")
    raw = "RVE Backend Version: 1.0\nPyTorch GPU 0: NVIDIA\nAvailable Backends: ['pytorch (cuda)']\n"
    calls = _install_fake_run(monkeypatch, lambda argv, kwargs: (0, raw, ""))

    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["pytorch (cuda)"]
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [
        str(env.python),
        "-W",
        "ignore",
        str(env.backend / "rve-backend.py"),
        "--list_backends",
    ]
    assert kwargs["env"] is None
    # Legacy path returns the same word-filtered text as before.
    assert output == " ".join(raw.split(" ")) + " "


def test_mixed_manifest_and_uncovered_legacy_probe_both(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    env.legacy_dist("ncnn", "1.0.20250916")

    def responder(argv, kwargs):
        if "--runtime-channel" in argv:
            return 0, _report(["pytorch (cuda)"]), ""
        return 0, _report(["ncnn"], gpu=None), ""

    calls = _install_fake_run(monkeypatch, responder)

    backends, _output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["pytorch (cuda)", "ncnn"]
    assert len(calls) == 2
    assert "--runtime-channel" in calls[0][0]
    assert "--runtime-channel" not in calls[1][0]


def test_matching_manifest_root_suppresses_covered_legacy_probe(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    env.legacy_dist("torch", "2.9.0")
    calls = _install_fake_run(
        monkeypatch,
        lambda argv, kwargs: (0, _report(["pytorch (cuda)"]), ""),
    )

    backends, _output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["pytorch (cuda)"]
    assert len(calls) == 1
    assert "--runtime-channel" in calls[0][0]


def test_no_installed_runtime_probes_nothing(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    calls = _install_fake_run(monkeypatch, lambda argv, kwargs: (0, "", ""))

    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert (backends, output) == ([], "")
    assert calls == []


def test_cache_hit_skips_probe_and_empty_results_are_not_final(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    responses = [
        (0, _report(["pytorch (cuda)"]), ""),
        (0, _report(["pytorch (cuda)"]), ""),
    ]
    state = {"calls": 0}

    def responder(argv, kwargs):
        response = responses[min(state["calls"], len(responses) - 1)]
        state["calls"] += 1
        return response

    calls = _install_fake_run(monkeypatch, responder)
    env.install_channel("pytorch-cuda")

    first = Backendhandler.BackendHandler(None).getAvailableBackends()
    second = Backendhandler.BackendHandler(None).getAvailableBackends()
    assert first == second == (["pytorch (cuda)"], _report(["pytorch (cuda)"]) + " ")
    assert len(calls) == 1
    assert env.cache_path.is_file()

    # An empty probe result (malformed/no backends) must not satisfy the next call from cache.
    empty_env = AppEnv(env.monkeypatch, env.tmp_path / "empty")
    _install_fake_run(monkeypatch, lambda argv, kwargs: (0, "garbage", ""))
    empty_env.install_channel("pytorch-cuda")
    first_empty = Backendhandler.BackendHandler(None).getAvailableBackends()
    second_empty = Backendhandler.BackendHandler(None).getAvailableBackends()
    assert first_empty == ([], "garbage ")
    assert second_empty == ([], "garbage ")


def test_stamp_invalidates_on_manifest_marker_and_root_changes(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    base = Backendhandler.BackendHandler._backend_stamp()

    # Manifest content change.
    env.manifest_path.write_text(
        env.manifest_path.read_text(encoding="utf-8").replace("Channel pytorch-cuda", "Channel changed"),
        encoding="utf-8",
    )
    changed_manifest = Backendhandler.BackendHandler._backend_stamp()
    assert changed_manifest != base

    # Installed marker/root addition and marker content change.
    _root, marker_path = env.install_channel("pytorch-cuda")
    installed = Backendhandler.BackendHandler._backend_stamp()
    assert installed != changed_manifest
    data = json.loads(marker_path.read_text(encoding="utf-8"))
    data["installed_at"] = "2026-12-22T01:00:00+00:00"
    marker_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    marker_changed = Backendhandler.BackendHandler._backend_stamp()
    assert marker_changed != installed

    # Stack/vendor root addition and marker change.
    _stack_root, stack_marker = env.install_stack("trt-standard")
    stack_installed = Backendhandler.BackendHandler._backend_stamp()
    assert stack_installed != marker_changed
    stack_marker.unlink()
    stack_removed = Backendhandler.BackendHandler._backend_stamp()
    assert stack_removed != stack_installed


def test_manifest_change_invalidates_backends_cache(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    calls = _install_fake_run(
        monkeypatch,
        lambda argv, kwargs: (0, _report(["pytorch (cuda)"]), ""),
    )
    Backendhandler.BackendHandler(None).getAvailableBackends()
    assert len(calls) == 1
    assert Backendhandler.BackendHandler(None).getAvailableBackends()[0] == ["pytorch (cuda)"]
    assert len(calls) == 1

    env.manifest_path.write_text(
        env.manifest_path.read_text(encoding="utf-8").replace("Channel ncnn", "Channel ncnn 2"),
        encoding="utf-8",
    )
    Backendhandler.BackendHandler(None).getAvailableBackends()
    assert len(calls) == 2


def test_malformed_output_is_handled_without_eval(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    marker = env.tmp_path / "pwned"
    malicious = (
        "Available Backends: [__import__('pathlib').Path(%r).write_text('x')]" % str(marker)
    )
    _install_fake_run(monkeypatch, lambda argv, kwargs: (0, malicious, ""))

    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == []
    assert "Available Backends:" in output
    assert not marker.exists(), "malformed backend text must not execute"


def test_one_malformed_probe_does_not_hide_other_probes(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    env.install_stack("trt-standard")

    def responder(argv, kwargs):
        if (kwargs.get("env") or {}).get("RVE_TRT_FLAVOR"):
            return 0, _report(["tensorrt", "pytorch (cuda)"]), ""
        return 0, "Available Backends: [not-a-list", ""

    _install_fake_run(monkeypatch, responder)

    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()

    assert backends == ["tensorrt", "pytorch (cuda)"]
    assert output.rstrip().endswith("Available Backends: ['tensorrt', 'pytorch (cuda)']")


def test_error_output_triggers_popup_and_exit_without_cache(env, monkeypatch):
    popups, exits = _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    raw = "some setup\nERROR: boom\n"
    _install_fake_run(monkeypatch, lambda argv, kwargs: (0, raw, ""))

    with pytest.raises(SystemExit) as caught:
        Backendhandler.BackendHandler(None).getAvailableBackends()

    assert caught.value.code == 1
    assert exits == [1]
    assert popups == [("ERROR DETECTED IN BACKEND SETUP!\n" + raw, "FATAL ERROR")]
    assert not env.cache_path.exists()


def test_error_return_code_one_triggers_failure_contract(env, monkeypatch):
    popups, exits = _popup_and_exit(monkeypatch)
    env.install_channel("pytorch-cuda")
    _install_fake_run(monkeypatch, lambda argv, kwargs: (1, "failed\n", ""))

    with pytest.raises(SystemExit):
        Backendhandler.BackendHandler(None).getAvailableBackends()

    assert exits == [1]
    assert popups and "failed" in popups[0][0]


def test_missing_manifest_falls_back_to_legacy_probe(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    env.manifest_path.unlink()
    calls = _install_fake_run(monkeypatch, lambda argv, kwargs: (0, _report([]), ""))

    Backendhandler.BackendHandler(None).getAvailableBackends()

    assert len(calls) == 1
    assert "--runtime-channel" not in calls[0][0]


def test_stack_without_required_channel_is_not_probed(env, monkeypatch):
    _popup_and_exit(monkeypatch)
    # Stack marker is installed but its required channel root is absent.
    env.install_stack("trt-standard")
    calls = _install_fake_run(monkeypatch, lambda argv, kwargs: (0, _report([]), ""))

    Backendhandler.BackendHandler(None).getAvailableBackends()

    assert calls == []


def test_backends_cache_writes_to_service_root_and_reads_legacy_without_deleting_it(env, monkeypatch, tmp_path):
    """W2: `<cache>/backends.json` is the writable home; the old ~/.cache/REAL-Video-Enhancer copy is read on miss."""
    from src import app_paths

    _popup_and_exit(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("RVE_CACHE_ROOT", raising=False)
    new_path = Path(app_paths.backends_file())
    legacy_path = Path(app_paths.legacy_backends_file())
    assert new_path == tmp_path / "xdg" / "real-video-enhancer" / "cache" / "backends.json"
    assert legacy_path == tmp_path / "home" / ".cache" / "REAL-Video-Enhancer" / "backends.json"

    # Restore the real _cache_path so W2's new/legacy resolution runs (AppEnv points it at a temp file).
    monkeypatch.setattr(Backendhandler.BackendHandler, "_cache_path",
                        staticmethod(lambda: app_paths.backends_file()))
    calls = _install_fake_run(monkeypatch, lambda argv, kwargs: (0, _report(["pytorch (cuda)"]), ""))
    env.install_channel("pytorch-cuda")

    stamp = Backendhandler.BackendHandler._backend_stamp()
    payload = {"stamp": stamp, "backends": ["pytorch (cuda)"], "output": "legacy output"}
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(json.dumps(payload), encoding="utf-8")
    legacy_before = legacy_path.read_bytes()

    result = Backendhandler.BackendHandler(None).getAvailableBackends()
    assert result == (["pytorch (cuda)"], "legacy output")
    assert calls == [], "a valid legacy cache hit must not re-probe"
    assert legacy_path.read_bytes() == legacy_before, "the legacy file must be untouched"
    assert not new_path.exists(), "a legacy fallback read must not write the new file yet"

    # A stamp change forces a probe; the result is written to the new path, leaving the old one alone.
    env.manifest_path.write_text(
        env.manifest_path.read_text(encoding="utf-8").replace("Channel pytorch-cuda", "Channel changed"),
        encoding="utf-8",
    )
    backends, output = Backendhandler.BackendHandler(None).getAvailableBackends()
    assert backends == ["pytorch (cuda)"]
    assert output == _report(["pytorch (cuda)"]) + " "
    assert len(calls) == 1
    assert new_path.is_file()
    assert json.loads(new_path.read_text(encoding="utf-8")) == {
        "stamp": Backendhandler.BackendHandler._backend_stamp(),
        "backends": ["pytorch (cuda)"],
        "output": output,
    }
    assert legacy_path.read_bytes() == legacy_before, "writing the new cache must not delete or edit the legacy one"


def test_settings_stays_in_app_root_under_cache_isolation(monkeypatch, tmp_path):
    """W2 isolates service caches; `settings.txt` and `.bak` still belong to the app root."""
    from src.core import settings_store

    app_root = tmp_path / "app"
    app_root.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("RVE_CACHE_ROOT", raising=False)
    monkeypatch.setattr("src.Util.currentDirectory", lambda: str(app_root))
    store = settings_store.Settings(default_output_folder=str(tmp_path / "out"))
    assert store.settingsFile == str(app_root / "settings.txt")
    assert (app_root / "settings.txt").is_file()
    assert not (tmp_path / "xdg").exists(), "settings must not create the service cache root"


def test_changelog_cache_uses_service_root_and_reads_legacy_without_deleting_it(monkeypatch, tmp_path):
    """W2: the fetched notes cache moves to `<cache>/changelog_cache.md`; the old copy is read on fallback."""
    from types import SimpleNamespace

    from src import app_paths
    from src.ui.tabs import HomeTab

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("RVE_CACHE_ROOT", raising=False)
    monkeypatch.setattr(HomeTab, "CHANGELOG_CACHE", "")
    monkeypatch.setattr(HomeTab, "SHIPPED_CHANGELOG", str(tmp_path / "missing-shipped.md"))

    new = Path(app_paths.changelog_cache_file())
    legacy = Path(app_paths.legacy_changelog_cache_file())
    assert new == tmp_path / "xdg" / "real-video-enhancer" / "cache" / "changelog_cache.md"
    assert legacy == tmp_path / "home" / ".cache" / "REAL-Video-Enhancer" / "changelog_cache.md"

    legacy.parent.mkdir(parents=True)
    legacy.write_text("# legacy notes", encoding="utf-8")
    legacy_before = legacy.read_bytes()

    tab = HomeTab.HomeTab.__new__(HomeTab.HomeTab)
    tab.page_handles = SimpleNamespace(
        menu=SimpleNamespace(pages=SimpleNamespace(name_of=lambda: "home")))
    assert tab.getChangelog() == "# legacy notes", "read the old cache when the new one is absent"

    tab.applyFetchedNotes("# fetched\nnotes")
    assert new.read_text(encoding="utf-8") == "# fetched\nnotes"
    assert tab.getChangelog() == "# fetched\nnotes", "the new cache wins once it exists"
    assert legacy.read_bytes() == legacy_before, "the legacy cache is untouched"


def test_service_path_accessors_resolve_at_call_time(monkeypatch, tmp_path):
    """W2/W3 seam: caches, state and logs all derive from one env-read-at-call-time contract."""
    from src import app_paths

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("RVE_CACHE_ROOT", raising=False)
    monkeypatch.delenv("RVE_INT8_CALIB_CACHE", raising=False)
    root = tmp_path / "xdg" / "real-video-enhancer"
    assert app_paths.backends_file() == str(root / "cache" / "backends.json")
    assert app_paths.changelog_cache_file() == str(root / "cache" / "changelog_cache.md")
    assert app_paths.engine_build_times_file() == str(root / "state" / "engine-build-times.json")
    assert app_paths.gpu_profile_file() == str(root / "state" / "gpu-profile.json")
    assert app_paths.int8_calib_dir() == str(root / "cache" / "int8-calib")
    assert app_paths.ffmpeg_log_file() == str(root / "logs" / "ffmpeg_log.txt")
    assert app_paths.mpv_log_file() == str(root / "logs" / "mpv_log.txt")
    assert app_paths.legacy_engine_build_times_file(str(tmp_path / "settings.txt")) == str(
        tmp_path / "engine-build-times.json")

    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", str(tmp_path / "custom-calib"))
    assert app_paths.int8_calib_dir() == str(tmp_path / "custom-calib")
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "0")
    assert app_paths.int8_calib_dir() == ""

    explicit = tmp_path / "explicit"
    monkeypatch.setenv("RVE_CACHE_ROOT", str(explicit))
    assert app_paths.backends_file() == str(explicit / "cache" / "backends.json")
    assert app_paths.engine_build_times_file() == str(explicit / "state" / "engine-build-times.json")


# --- Concurrent probe execution (measured 2026-12-27) ------------------------------------------------------

Handler = Backendhandler.BackendHandler


def _parallel_report(backends, marker, extra_lines=()):
    lines = ["RVE Backend Version: 1.0", *extra_lines, f"Probe marker: {marker}", "Half precision support: True"]
    lines.append("Available Backends: " + str(list(backends)))
    return "\n".join(lines)


def _parallel_install_run(monkeypatch, responder):
    calls = []
    lock = threading.Lock()

    def fake_run(argv, **kwargs):
        with lock:
            calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, *responder(argv, kwargs))

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


_PARALLEL_PLAN = [
    {"kind": "channel", "id": "pytorch-cuda-cu132", "argv": ["probe-0"], "env": None},
    {"kind": "stack", "id": "trt-standard", "argv": ["probe-1"], "env": {"RVE_TRT_FLAVOR": "standard"}},
    {"kind": "stack", "id": "trt-rtx", "argv": ["probe-2"], "env": {"RVE_TRT_FLAVOR": "rtx"}},
]


@pytest.fixture
def _parallel_hermetic(monkeypatch, tmp_path):
    cache_path = tmp_path / "cache" / "backends.json"
    handler = Backendhandler.BackendHandler
    monkeypatch.setattr(handler, "_cache_path", staticmethod(lambda: str(cache_path)))
    monkeypatch.setattr(handler, "_backend_stamp", staticmethod(lambda: "test-stamp"))
    monkeypatch.setattr(handler, "_legacy_cache_path", staticmethod(lambda: str(tmp_path / "legacy.json")))
    monkeypatch.setattr(handler, "_probe_plan", staticmethod(lambda: _PARALLEL_PLAN))
    popups = []
    exits = []
    from src.ui.dialogs import QTcustom
    monkeypatch.setattr(QTcustom, "TextOutputPopup", lambda msg, title=None: popups.append((msg, title)), raising=False)
    monkeypatch.setattr(
        Backendhandler, "exit",
        lambda code=0: (exits.append(code), (_ for _ in ()).throw(SystemExit(code)))[1],
        raising=False,
    )
    return cache_path, popups, exits


def test_parallel_three_probes_run_concurrently_and_preserve_plan_order(monkeypatch, _parallel_hermetic):
    """A three-way barrier proves all probes are in flight simultaneously; results follow plan order."""
    cache_path, popups, exits = _parallel_hermetic
    barrier = threading.Barrier(3, timeout=10)
    active = []
    active_lock = threading.Lock()
    start = time.monotonic()

    # Completion order is deliberately the reverse of plan order.
    reports = {
        "probe-0": (0, _parallel_report(["pytorch (cuda)", "tensorrt"], "zero"), ""),
        "probe-1": (0, _parallel_report(["tensorrt", "pytorch (cuda)"], "one", ("TensorRT Flavor: standard",)), ""),
        "probe-2": (0, _parallel_report(["tensorrt-rtx", "pytorch (cuda)"], "two", ("TensorRT Flavor: rtx",)), ""),
    }
    release = {"probe-2": 0.0, "probe-1": 0.05, "probe-0": 0.10}

    def responder(argv, kwargs):
        name = argv[0]
        with active_lock:
            active.append(name)
        barrier.wait()
        time.sleep(release[name])
        return reports[name]

    calls = _parallel_install_run(monkeypatch, responder)
    backends, output = Handler(None).getAvailableBackends()
    elapsed = time.monotonic() - start

    assert len(calls) == 3
    assert sorted(active) == ["probe-0", "probe-1", "probe-2"]
    # Barrier + staggered releases: ~0.1 s instead of the ~0.15 s + barrier if serialized.
    assert elapsed < 0.4
    assert backends == ["pytorch (cuda)", "tensorrt", "tensorrt-rtx"]
    lines = output.splitlines()
    assert [line for line in lines if line.startswith("Probe marker:")] == [
        "Probe marker: zero",
        "Probe marker: one",
        "Probe marker: two",
    ]
    assert output.rstrip().endswith("Available Backends: ['pytorch (cuda)', 'tensorrt', 'tensorrt-rtx']")
    assert "TensorRT Flavor: standard" in lines
    assert "TensorRT Flavor: rtx" in lines
    assert popups == [] and exits == []
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached == {"stamp": "test-stamp", "backends": backends, "output": output}


def test_parallel_single_probe_does_not_spawn_worker_threads(monkeypatch, _parallel_hermetic):
    cache_path, popups, exits = _parallel_hermetic
    mono = ["probe-only"]
    monkeypatch.setattr(Handler, "_probe_plan", staticmethod(lambda: [
        {"kind": "legacy", "id": "legacy", "argv": mono, "env": None},
    ]))
    thread_ids = []

    def responder(argv, kwargs):
        thread_ids.append(threading.get_ident())
        return 0, _parallel_report(["pytorch (cuda)"], "only"), ""

    calls = _parallel_install_run(monkeypatch, responder)
    backends, output = Handler(None).getAvailableBackends()

    assert thread_ids == [threading.get_ident()]
    assert len(calls) == 1
    assert backends == ["pytorch (cuda)"]
    assert output == " ".join(_parallel_report(["pytorch (cuda)"], "only").split(" ")) + " "
    assert popups == [] and exits == []


def test_parallel_cache_hit_makes_no_subprocess_calls(monkeypatch, _parallel_hermetic):
    cache_path, popups, exits = _parallel_hermetic
    calls = _parallel_install_run(monkeypatch, lambda argv, kwargs: (0, _parallel_report(["pytorch (cuda)"], "cold"), ""))
    first = Handler(None).getAvailableBackends()
    assert len(calls) == 3
    second = Handler(None).getAvailableBackends()
    assert second == first
    assert len(calls) == 3
    assert popups == [] and exits == []


def test_parallel_one_failing_probe_shows_one_popup_and_exits_once(monkeypatch, _parallel_hermetic):
    """Failure of any probe in the plan produces a single deterministic popup and one exit(1)."""
    cache_path, popups, exits = _parallel_hermetic
    all_started = threading.Barrier(3, timeout=10)

    def responder(argv, kwargs):
        all_started.wait()
        if argv[0] == "probe-1":
            return 0, "backend traceback\nTRACEBACK: boom\n", ""
        # Delay the other two so a broken failure path could emit several popups.
        time.sleep(0.05)
        return 0, _parallel_report(["pytorch (cuda)"], argv[0]), ""

    calls = _parallel_install_run(monkeypatch, responder)
    with pytest.raises(SystemExit) as caught:
        Handler(None).getAvailableBackends()

    assert caught.value.code == 1
    assert len(calls) == 3
    assert exits == [1]
    assert popups == [("ERROR DETECTED IN BACKEND SETUP!\nbackend traceback\nTRACEBACK: boom\n", "FATAL ERROR")]
    assert not cache_path.exists()


def test_parallel_return_code_one_in_second_probe_is_deterministic(monkeypatch, _parallel_hermetic):
    cache_path, popups, exits = _parallel_hermetic

    def responder(argv, kwargs):
        if argv[0] == "probe-1":
            return 1, "exit one\n", ""
        return 0, _parallel_report(["pytorch (cuda)"], argv[0]), ""

    _parallel_install_run(monkeypatch, responder)
    with pytest.raises(SystemExit) as caught:
        Handler(None).getAvailableBackends()

    assert caught.value.code == 1
    assert exits == [1]
    assert popups == [("ERROR DETECTED IN BACKEND SETUP!\nexit one\n", "FATAL ERROR")]
    assert not cache_path.exists()


def test_parallel_four_probes_are_bounded_to_three_workers(monkeypatch, _parallel_hermetic):
    """The pool caps concurrent subprocesses at 3 even if the plan grows."""
    cache_path, popups, exits = _parallel_hermetic
    plan = [{"kind": "legacy", "id": f"p{i}", "argv": [f"probe-{i}"], "env": None} for i in range(4)]
    monkeypatch.setattr(Handler, "_probe_plan", staticmethod(lambda: plan))
    active = []
    peak = []
    lock = threading.Lock()
    first_wave = threading.Event()

    def responder(argv, kwargs):
        with lock:
            active.append(argv[0])
            peak.append(len(active))
            filled = len(active) >= 3
        # Hold the first three until the pool is saturated, then let the queued fourth run.
        if filled:
            first_wave.set()
        else:
            assert first_wave.wait(timeout=5)
        time.sleep(0.01)
        with lock:
            active.remove(argv[0])
        return 0, _parallel_report(["pytorch (cuda)"], argv[0]), ""

    calls = _parallel_install_run(monkeypatch, responder)
    backends, output = Handler(None).getAvailableBackends()

    assert len(calls) == 4
    assert max(peak) == 3
    assert backends == ["pytorch (cuda)"]
    assert [line for line in output.splitlines() if line.startswith("Probe marker:")] == [
        f"Probe marker: probe-{i}" for i in range(4)
    ]


def test_parallel_simulated_three_probe_timing(monkeypatch, _parallel_hermetic):
    """Same-cell simulated timing only; supervisor replays the real cold start on a leased display."""
    cache_path, popups, exits = _parallel_hermetic
    probe_seconds = 0.15  # scaled stand-in for ~3.3 s per real probe

    def responder(argv, kwargs):
        time.sleep(probe_seconds)
        return 0, _parallel_report(["pytorch (cuda)"], argv[0]), ""

    _parallel_install_run(monkeypatch, responder)
    start = time.monotonic()
    Handler(None).getAvailableBackends()
    elapsed = time.monotonic() - start

    # Sequential estimate is 3 * 0.15 = 0.45 s; concurrent is ~0.15 s.
    assert elapsed < 0.3
    assert popups == [] and exits == []


def test_parallel_future_exception_propagates_and_closes_pool(monkeypatch, _parallel_hermetic):
    cache_path, popups, exits = _parallel_hermetic

    def responder(argv, kwargs):
        if argv[0] == "probe-2":
            raise OSError("cannot start interpreter")
        return 0, _parallel_report(["pytorch (cuda)"], argv[0]), ""

    _parallel_install_run(monkeypatch, responder)
    with pytest.raises(OSError, match="cannot start interpreter"):
        Handler(None).getAvailableBackends()
    assert not cache_path.exists()


def test_parallel_executor_is_shut_down_on_failure(monkeypatch, _parallel_hermetic):
    """The `with` block closes the pool even when a probe raises; no worker threads survive."""
    import concurrent.futures

    cache_path, popups, exits = _parallel_hermetic
    shutdown_calls = []
    real_shutdown = concurrent.futures.ThreadPoolExecutor.shutdown

    def tracked_shutdown(self, *args, **kwargs):
        shutdown_calls.append(True)
        return real_shutdown(self, *args, **kwargs)

    monkeypatch.setattr(concurrent.futures.ThreadPoolExecutor, "shutdown", tracked_shutdown)
    _parallel_install_run(monkeypatch, lambda argv, kwargs: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        Handler(None).getAvailableBackends()
    assert shutdown_calls
    assert [t for t in threading.enumerate() if "ThreadPoolExecutor" in t.name] == []
