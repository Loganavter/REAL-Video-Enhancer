"""DownloadTab TensorRT/PyTorch dispatch with fake page handles and a fake downloader (no Qt/network/pip)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# App and backend are both `src` namespace packages; conftest puts backend first, so the app root goes
# first for this module (the house pattern in tests/layout/test_transport_row_plate.py).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.models.BuiltInTorchVersions import TorchVersion  # noqa: E402
from src.ui.tabs import DownloadTab as download_tab_module  # noqa: E402
from src.ui.tabs.DownloadTab import DownloadTab  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class FakeCombo:
    def __init__(self, text: str):
        self.text = text

    def currentText(self) -> str:
        return self.text


class FakeDownloadDeps:
    def __init__(self, return_code: int = 0):
        self.return_code = return_code
        self.calls: list[tuple] = []

    def downloadPythonDeps(self, dep, torch_version, torchvision_version, torch_backend, install):
        self.calls.append((dep, torch_version, torchvision_version, torch_backend, install))
        return self.return_code


@pytest.fixture()
def tab_factory(monkeypatch):
    popups: list[str] = []
    network_calls: list[str] = []
    monkeypatch.setattr(download_tab_module, "RegularQTPopup", lambda message: popups.append(str(message)))
    monkeypatch.setattr(
        download_tab_module,
        "NetworkCheckPopup",
        lambda host=None: (network_calls.append(host), True)[1],
    )
    monkeypatch.setattr(download_tab_module, "PLATFORM", "linux")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "x86_64")
    monkeypatch.setattr(download_tab_module, "PYTHON_VERSION", "3.12.9")

    def make(version="2.9.0", backend="CUDA", return_code=0):
        deps = FakeDownloadDeps(return_code)
        tab = object.__new__(DownloadTab)
        tab.torch_versions = list(TorchVersion.__subclasses__())
        tab.downloadDeps = deps
        tab.skip_info_popup = True
        tab.page_handles = SimpleNamespace(
            download=SimpleNamespace(
                pytorch_version=FakeCombo(version),
                pytorch_backend=FakeCombo(backend),
            )
        )
        return tab, deps, popups, network_calls

    return make


def test_tensorrt_install_uses_existing_button_semantics_and_forces_cu132_shared_stack(tab_factory):
    tab, deps, popups, network_calls = tab_factory(version="2.9.0", backend="CUDA")

    tab.download("tensorrt", True)

    assert deps.calls == [("tensorrt", "2.9.0", "0.24.0", "+cu132", True)]
    assert popups == []
    assert network_calls == ["https://pypi.org/"]


def test_tensorrt_uninstall_is_dispatched_even_on_macos(tab_factory, monkeypatch):
    monkeypatch.setattr(download_tab_module, "PLATFORM", "darwin")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "arm64")
    tab, deps, popups, _ = tab_factory(version="2.15.0", backend="CUDA")

    tab.download("tensorrt", False)

    assert deps.calls == [("tensorrt", "2.15.0", "0.29.1", "+cu132", False)]
    assert popups == [], "uninstall must be allowed to clean roots on an unsupported platform"


def test_tensorrt_install_on_macos_shows_explicit_refusal_and_skips_downloader(tab_factory, monkeypatch):
    monkeypatch.setattr(download_tab_module, "PLATFORM", "darwin")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "arm64")
    tab, deps, popups, network_calls = tab_factory(version="2.15.0")

    tab.download("tensorrt", True)

    assert deps.calls == []
    assert network_calls == []
    assert len(popups) == 1
    assert "macOS" in popups[0]
    assert "TensorRT is unavailable" in popups[0]


def test_tensorrt_install_on_wrong_python_shows_cp312_refusal(tab_factory, monkeypatch):
    monkeypatch.setattr(download_tab_module, "PYTHON_VERSION", "3.11.9")
    tab, deps, popups, _ = tab_factory(version="2.15.0")

    tab.download("tensorrt", True)

    assert deps.calls == []
    assert len(popups) == 1
    assert "CPython 3.12" in popups[0]


def test_tensorrt_install_on_windows_still_calls_downloader_for_available_rtx(tab_factory, monkeypatch):
    monkeypatch.setattr(download_tab_module, "PLATFORM", "win32")
    tab, deps, popups, _ = tab_factory(version="2.15.0")

    tab.download("tensorrt", True)

    assert deps.calls == [("tensorrt", "2.15.0", "0.29.1", "+cu132", True)]
    assert popups == []


def test_torch_2_15_selection_passes_cu132_and_torchvision(tab_factory):
    tab, deps, popups, _ = tab_factory(version="2.15.0", backend="CUDA")

    tab.download("torch", True)

    assert deps.calls == [("torch", "2.15.0", "0.29.1", "+cu132", True)]
    assert popups == []


def test_torch_older_selection_is_unchanged(tab_factory):
    tab, deps, _, _ = tab_factory(version="2.9.0", backend="CUDA")

    tab.download("torch", True)

    assert deps.calls == [("torch", "2.9.0", "0.24.0", "+cu130", True)]


def test_download_failure_popup_is_preserved(tab_factory):
    tab, _deps, popups, _ = tab_factory(version="2.9.0", return_code=1)

    tab.download("torch", True)

    assert popups == ["Download Failed!\nPlease check logs for more info."]


def test_download_failure_popup_surfaces_the_pip_error_line(tab_factory):
    tab, deps, popups, _ = tab_factory(version="2.9.0", return_code=1)
    deps.last_error = "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE."

    tab.download("torch", True)

    assert popups == [
        "Download Failed!\nERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE."
    ]


def test_uninstall_popup_says_uninstall_complete_and_works_without_network(tab_factory):
    tab, deps, popups, network_calls = tab_factory(version="2.9.0", backend="CUDA")
    tab.skip_info_popup = False

    tab.download("torch", False)

    assert deps.calls == [("torch", "2.9.0", "0.24.0", "+cu130", False)]
    assert popups == ["Uninstall Complete"]
    assert network_calls == [], "removing a local package needs no network check"


def test_uninstall_failure_popup_names_uninstall(tab_factory):
    tab, _deps, popups, _ = tab_factory(version="2.9.0", return_code=1)
    tab.skip_info_popup = False

    tab.download("torch", False)

    assert popups == ["Uninstall Failed!\nPlease check logs for more info."]


def test_successful_change_refreshes_live_and_has_no_restart_message(tab_factory):
    tab, _deps, popups, _ = tab_factory(version="2.9.0", backend="CUDA")
    tab.skip_info_popup = False
    refreshed = []
    tab.on_dependencies_changed = lambda: refreshed.append("live")

    tab.download("torch", True)

    assert refreshed == ["live"]
    assert popups == ["Installation Complete"]


def test_apply_backends_switches_download_and_uninstall_icons():
    class FakeButton:
        def __init__(self, visible=True):
            self.visible = visible
            self.enabled = True

        def setVisible(self, value):  # noqa: N802
            self.visible = bool(value)

        def setEnabled(self, value):  # noqa: N802
            self.enabled = bool(value)

    download = SimpleNamespace(
        pytorch_version=FakeCombo("2.9.0"),
        pytorch_backend=FakeCombo("CUDA"),
        downloadNCNNBtn=FakeButton(),
        downloadTorchBtn=FakeButton(),
        downloadTensorRTBtn=FakeButton(),
        downloadDirectMLBtn=FakeButton(),
        uninstallNCNNBtn=FakeButton(False),
        uninstallTorchBtn=FakeButton(False),
        uninstallTensorRTBtn=FakeButton(False),
        uninstallDirectMLBtn=FakeButton(False),
    )
    tab = object.__new__(DownloadTab)
    tab.page_handles = SimpleNamespace(download=download)
    tab.backends = []

    tab.apply_backends(["pytorch (cuda)"])
    assert download.downloadTorchBtn.visible is False
    assert download.uninstallTorchBtn.visible is True
    assert download.downloadNCNNBtn.visible is True
    assert download.uninstallNCNNBtn.visible is False
    assert download.downloadTensorRTBtn.visible is True
    assert download.uninstallTensorRTBtn.visible is False

    tab.apply_backends([])
    assert download.downloadTorchBtn.visible is True
    assert download.uninstallTorchBtn.visible is False
    assert download.downloadNCNNBtn.visible is True
    assert download.downloadTensorRTBtn.visible is True


def test_tensorrt_stack_status_text_names_versions_platform_limits_and_windows_condition():
    status_for = download_tab_module.tensorrt_stack_status_text

    linux = status_for("linux", "x86_64", "3.12.9")
    assert "standard TensorRT 11.4" in linux and "TensorRT-RTX 1.7.1" in linux
    assert "verified" in linux

    win = status_for("win32", "x86_64", "3.12.9")
    assert "standard TensorRT 11.4" in win and "TensorRT-RTX 1.7.1" in win
    assert "conditional" in win and "unverified" in win

    mac = status_for("darwin", "arm64", "3.12.9")
    assert "unavailable" in mac.lower() and "macOS" in mac

    arm = status_for("linux", "aarch64", "3.12.9")
    assert "unavailable" in arm.lower() and "x86_64" in arm


def test_download_tab_disables_tensorrt_and_sets_status_when_unsupported(monkeypatch):
    class FakeButton:
        def __init__(self):
            self.enabled = True
            self.tooltip = ""

        def setEnabled(self, value):  # noqa: N802 - Qt spelling
            self.enabled = bool(value)

        def setToolTip(self, value):  # noqa: N802 - Qt spelling
            self.tooltip = value

    class FakeLabel(FakeButton):
        pass

    monkeypatch.setattr(download_tab_module, "PLATFORM", "darwin")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "arm64")
    monkeypatch.setattr(download_tab_module, "PYTHON_VERSION", "3.12.9")
    tab = object.__new__(DownloadTab)
    button = FakeButton()
    label = FakeLabel()
    tab.page_handles = SimpleNamespace(
        download=SimpleNamespace(downloadTensorRTBtn=button, label_8=label)
    )
    tab._apply_tensorrt_stack_availability()
    assert button.enabled is False
    assert "unavailable" in button.tooltip.lower() and "macOS" in button.tooltip
    assert label.tooltip == button.tooltip

    monkeypatch.setattr(download_tab_module, "PLATFORM", "win32")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "x86_64")
    button = FakeButton()
    label = FakeLabel()
    tab.page_handles = SimpleNamespace(
        download=SimpleNamespace(downloadTensorRTBtn=button, label_8=label)
    )
    tab._apply_tensorrt_stack_availability()
    assert button.enabled is True
    assert "conditional" in button.tooltip and "TensorRT-RTX 1.7.1" in button.tooltip
    assert "standard TensorRT 11.4" in button.tooltip
