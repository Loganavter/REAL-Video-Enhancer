"""DownloadDependencies TensorRT dual-stack flows with a fake command popup (no pip/network/Qt)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# App and backend are both `src` namespace packages; conftest puts backend first, so the app root goes
# first for this module (the house pattern in tests/layout/test_transport_row_plate.py).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.integrations import DownloadDeps, TrtStacks  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class FakePopup:
    calls: list[tuple[str, list, object]] = []
    return_codes: list[int] = []

    def __init__(self, command, title="Running Command", progressBarLength=None, **_kwargs):
        self.command = list(command) if isinstance(command, (list, tuple)) else command
        type(self).calls.append((title, self.command, progressBarLength))

    def get_return_code(self):
        return type(self).return_codes.pop(0) if type(self).return_codes else 0


@pytest.fixture()
def stand(monkeypatch):
    FakePopup.calls = []
    FakePopup.return_codes = []
    logs = []
    monkeypatch.setattr(DownloadDeps, "DisplayCommandOutputPopup", FakePopup)
    monkeypatch.setattr(DownloadDeps, "log", lambda *args: logs.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "linux")
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", "x86_64")
    monkeypatch.setattr(DownloadDeps, "PYTHON_VERSION", "3.12.9")
    monkeypatch.setattr(DownloadDeps, "PYTHON_EXECUTABLE_PATH", "/opt/rve/python/bin/python3")
    monkeypatch.setattr(DownloadDeps, "CWD", "/opt/rve")
    monkeypatch.setattr(DownloadDeps, "TEMP_DOWNLOAD_PATH", "/opt/rve/temp")
    monkeypatch.setattr(DownloadDeps, "IS_STEAM", False)
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(
        DownloadDeps.DownloadDependencies, "_run_pip_quiet", lambda self, command: 0
    )
    deps = DownloadDeps.DownloadDependencies()
    return deps, FakePopup, logs


def _commands(popup, title="Download Dependencies"):
    return [command for call_title, command, _ in popup.calls if call_title == title]


def test_tensorrt_install_linux_installs_shared_torch_once_then_both_stacks(stand):
    deps, popup, _ = stand

    assert deps.downloadPythonDeps("tensorrt", "2.9.0", "0.24.0", "+cu130", True) == 0

    commands = _commands(popup)
    assert len(commands) == 4, commands  # shared torch, torchvision, standard stack, rtx stack

    shared, torchvision, standard, rtx = commands
    assert shared[:4] == ["/opt/rve/python/bin/python3", "-m", "pip", "install"]
    assert "torch==2.15.0+cu132" in shared
    assert "safetensors==0.5.3" in shared and "einops==0.8.1" in shared
    for dep in TrtStacks.SHARED_TENSORRT_DEPS:
        assert dep in shared, f"torch_tensorrt needs shared {dep} when stacks install --no-deps"
    assert not any(item.startswith("torch==2.9.0") for item in shared), "tensorrt forces the shared 2.15.0 stack"
    assert shared.count("torch==2.15.0+cu132") == 1

    assert "--no-deps" in torchvision
    assert "torchvision==0.29.1+cu132" in torchvision

    assert standard == TrtStacks.install_argv("standard", "/opt/rve/python/bin/python3", "/opt/rve")
    assert rtx == TrtStacks.install_argv("rtx", "/opt/rve/python/bin/python3", "/opt/rve")
    assert standard[standard.index("--target") + 1] == os.path.join("/opt/rve", "vendor", "trt-standard-2.15.0")
    assert rtx[rtx.index("--target") + 1] == os.path.join("/opt/rve", "vendor", "trt-rtx-2.15.0")
    for argv in (standard, rtx):
        assert "--no-deps" in argv
        assert "https://pypi.nvidia.com" in argv
        assert not any(item.startswith("torch==") for item in argv)

    all_flags = [item for command in commands for item in command]
    assert all_flags.count("torch==2.15.0+cu132") == 1, "shared torch is installed once, not per stack"


def test_tensorrt_install_windows_installs_both_conditional_stacks(stand, monkeypatch):
    deps, popup, logs = stand
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")

    assert deps.downloadPythonDeps("tensorrt", "2.15.0", "0.29.1", "+cu132", True) == 0

    commands = _commands(popup)
    assert len(commands) == 4, commands  # shared torch, torchvision, standard stack, rtx stack
    shared, torchvision, standard, rtx = commands
    assert standard == TrtStacks.install_argv("standard", "/opt/rve/python/bin/python3", "/opt/rve")
    assert rtx == TrtStacks.install_argv("rtx", "/opt/rve/python/bin/python3", "/opt/rve")
    assert "--no-deps" in torchvision and "torchvision==0.29.1+cu132" in torchvision
    assert "torch==2.15.0+cu132" in shared
    # Windows torch wheels declare no Triton; the Fast (int8) preset needs the separate Windows build.
    assert "triton-windows==3.9.0.post30" in shared
    assert any("unverified" in line.lower() for line in logs)
    assert any("conditional" in line.lower() for line in logs)
    assert any("torch 2.15.0+cu132" in line for line in logs)
    assert not any("no verified wheel" in line for line in logs)


@pytest.mark.parametrize(
    ("platform", "arch", "python_version", "needle"),
    [
        ("darwin", "arm64", "3.12.9", "macOS"),
        ("linux", "aarch64", "3.12.9", "x86_64"),
        ("linux", "x86_64", "3.11.9", "CPython 3.12"),
        ("freebsd", "x86_64", "3.12.9", "no verified TensorRT wheels"),
    ],
)
def test_tensorrt_install_refuses_unsupported_systems_without_running_pip(
    stand, monkeypatch, platform, arch, python_version, needle
):
    deps, popup, logs = stand
    monkeypatch.setattr(DownloadDeps, "PLATFORM", platform)
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", arch)
    monkeypatch.setattr(DownloadDeps, "PYTHON_VERSION", python_version)

    assert deps.downloadPythonDeps("tensorrt", "2.15.0", "0.29.1", "+cu132", True) != 0
    assert _commands(popup) == []
    assert any(needle in line for line in logs)


def test_tensorrt_uninstall_removes_both_vendor_roots_and_never_shared_packages(stand, monkeypatch):
    deps, popup, _ = stand

    def fail_pip(*_args, **_kwargs):
        pytest.fail("TensorRT uninstall must not call pip uninstall on shared packages")

    monkeypatch.setattr(deps, "pip", fail_pip)
    quiet = []

    def fake_quiet(command, *, label=""):
        quiet.append((label, command))
        return 0

    monkeypatch.setattr(deps, "_run_quiet_command", fake_quiet)

    assert deps.downloadPythonDeps("tensorrt", "2.15.0", "0.29.1", "+cu132", False) == 0

    assert popup.calls == [], "TensorRT uninstall must not flash modal console windows"
    assert len(quiet) == 3, quiet
    standard = quiet[0][1]
    rtx = quiet[1][1]
    assert standard == TrtStacks.uninstall_argv("standard", "/opt/rve/python/bin/python3", "/opt/rve")
    assert rtx == TrtStacks.uninstall_argv("rtx", "/opt/rve/python/bin/python3", "/opt/rve")
    assert standard[-1] == os.path.join("/opt/rve", "vendor", "trt-standard-2.15.0")
    assert rtx[-1] == os.path.join("/opt/rve", "vendor", "trt-rtx-2.15.0")
    legacy = quiet[2][1]
    assert legacy[:6] == ["/opt/rve/python/bin/python3", "-m", "pip", "uninstall", "-q", "-y"]
    named = legacy[6:]
    assert set(TrtStacks.LEGACY_SITE_PACKAGES) <= set(named), "legacy TensorRT packages must be removed"
    for shared in ("torch", "safetensors", "einops"):
        assert shared not in named, f"legacy TensorRT removal must not name shared {shared}"


def test_torch_install_runs_torchvision_quietly(stand):
    deps, popup, _ = stand
    quiet = []
    deps._run_pip_quiet = lambda command: quiet.append(command) or 0

    assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", "+cu130", True) == 0

    commands = _commands(popup)
    assert len(commands) == 1, "only the main torch install gets a modal progress window"
    assert len(quiet) == 1 and "torchvision==0.24.0+cu130" in quiet[0]
    assert "--no-deps" in quiet[0]


def test_pip_hash_mismatch_is_retried_once_and_reported(monkeypatch):
    calls = []

    class RetryPopup:
        def __init__(self, command, title="Running Command", progressBarLength=None, **_kwargs):
            self.command = command
            self.return_code = 1 if len(calls) == 0 else 0
            self.totalCommandOutput = (
                "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE.\n"
                if self.return_code else "Successfully installed torch\n"
            )
            calls.append(self.command)

        def get_return_code(self):
            return self.return_code

        def failure_summary(self):
            return next(
                (line for line in reversed(self.totalCommandOutput.splitlines())
                 if line.startswith("ERROR:")),
                "",
            )

    monkeypatch.setattr(DownloadDeps, "DisplayCommandOutputPopup", RetryPopup)
    monkeypatch.setattr(DownloadDeps, "PYTHON_EXECUTABLE_PATH", "/nonexistent/python3")
    deps = DownloadDeps.DownloadDependencies()
    monkeypatch.setattr(deps, "_restore_pip_environment", lambda *_args: None)
    monkeypatch.setattr(deps, "_prepare_pip_environment", lambda: None)

    assert deps.pip(["torch==2.15.0+cu132"], True) == 0
    assert len(calls) == 2, "a corrupt wheel download is retried once"
    assert deps.last_error == ""

    calls.clear()

    def always_fails(command, title="Running Command", progressBarLength=None, **_kwargs):
        popup = RetryPopup(command, title, progressBarLength)
        popup.return_code = 1
        popup.totalCommandOutput = "ERROR: network broke\n"
        calls.append(command)
        return popup

    monkeypatch.setattr(DownloadDeps, "DisplayCommandOutputPopup", always_fails)
    assert deps.pip(["torch==2.15.0+cu132"], True) == 1
    assert deps.last_error == "ERROR: network broke"


def test_torch_uninstall_removes_torchvision_and_does_not_purge_the_cache(stand):
    deps, popup, _ = stand

    assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", "+cu130", False) == 0

    commands = _commands(popup, title="Removing Dependencies")
    assert len(commands) == 1, commands
    command = commands[0]
    assert command[:5] == ["/opt/rve/python/bin/python3", "-m", "pip", "uninstall", "-y"]
    for package in ("torch==2.9.0+cu130", "torchvision==0.24.0+cu130",
                    "safetensors==0.5.3", "einops==0.8.1", "cupy-cuda12x==13.3.0"):
        assert package in command, f"{package} missing from uninstall list"
    assert not any(title == "Purging Cache" for title, _, _ in popup.calls), (
        "a pip cache purge after uninstall just errors when the cache is disabled"
    )


def test_cupy_dependency_is_installed_for_cuda_torch_and_not_for_rocm_or_xpu(stand):
    deps, popup, _ = stand

    assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", "+cu130", True) == 0
    cuda_commands = _commands(popup)
    assert "cupy-cuda12x==13.3.0" in cuda_commands[0]
    assert "torch==2.9.0+cu130" in cuda_commands[0]

    FakePopup.calls = []
    FakePopup.return_codes = []
    assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", "+rocm6.4", True) == 0
    assert not any("cupy-cuda12x" in item for command in _commands(popup) for item in command)

    FakePopup.calls = []
    FakePopup.return_codes = []
    assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", "+xpu", True) == 0
    assert not any("cupy-cuda12x" in item for command in _commands(popup) for item in command)


def test_install_failure_stops_before_stack_install(stand):
    deps, popup, _ = stand
    FakePopup.return_codes = [7]  # shared torch install fails

    assert deps.downloadPythonDeps("tensorrt", "2.15.0", "0.29.1", "+cu132", True) == 7
    # The first pip command failed; only its accompanying cache purge popup follows.
    assert len(_commands(popup)) == 1
    assert not any("--target" in " ".join(command) for command in _commands(popup))


@pytest.mark.parametrize(
    ("torch_version", "expected_pin"),
    [
        ("2.6.0", "triton-windows==3.2.0.post21"),
        ("2.8.0", "triton-windows==3.4.0.post21"),
        ("2.9.0", "triton-windows==3.5.1.post24"),
        ("2.15.0", "triton-windows==3.9.0.post30"),
    ],
)
def test_windows_cuda_torch_install_adds_the_matching_triton_windows(
    stand, monkeypatch, torch_version, expected_pin
):
    deps, popup, _ = stand
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")

    assert deps.downloadPythonDeps("torch", torch_version, "0.24.0", "+cu130", True) == 0

    shared = _commands(popup)[0]
    assert "torch=={}+cu130".format(torch_version) in shared
    assert expected_pin in shared
    assert "cupy-cuda12x==13.3.0" in shared


def test_linux_cuda_torch_install_leaves_triton_to_torch_metadata(stand):
    deps, popup, _ = stand

    assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", "+cu130", True) == 0

    shared = _commands(popup)[0]
    assert "cupy-cuda12x==13.3.0" in shared
    assert not any(item.startswith("triton-windows") for item in shared), (
        "Linux torch wheels already declare their own triton pin; do not force a Windows package there")


def test_windows_non_cuda_torch_install_does_not_add_triton_windows(stand, monkeypatch):
    deps, popup, _ = stand
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")

    for backend in ("+rocm6.4", "+xpu"):
        FakePopup.calls = []
        FakePopup.return_codes = []
        assert deps.downloadPythonDeps("torch", "2.9.0", "0.24.0", backend, True) == 0
        shared = _commands(popup)[0]
        assert not any("triton-windows" in item for item in shared), backend


def test_windows_torch_install_logs_when_triton_pin_is_missing(stand, monkeypatch):
    deps, popup, logs = stand
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")

    assert deps.downloadPythonDeps("torch", "9.9.0", "0.99.0", "+cu130", True) == 0

    shared = _commands(popup)[0]
    assert not any(item.startswith("triton-windows") for item in shared)
    assert any("triton-windows" in line and "9.9.0" in line for line in logs)
