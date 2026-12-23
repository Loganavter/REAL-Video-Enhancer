"""DownloadTab manifest-runtime dispatch, structured progress/errors and button state (no network/pip).

W3B migrated the old runtime-dispatch cases to the RuntimeManager-backed
coordinator: the selector-to-label summary, channel/stack install-uninstall routing, structured
RuntimeEvent progress text, structured failure popups, live refresh and apply_backends visibility.
"""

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

from src.runtime.manifest import load_manifest  # noqa: E402
from src.runtime.manager import RuntimeAction  # noqa: E402
from src.runtime.runner import (  # noqa: E402
    RuntimeEvent,
    STAGE_CANCELLED,
    STAGE_DONE,
    STAGE_DOWNLOADING,
    STAGE_FAILED,
    STAGE_INSTALLING,
    STAGE_PREPARING,
    STAGE_VERIFYING,
)
from src.runtime.select import HostProbe  # noqa: E402
from src.ui.pages.download_page import (  # noqa: E402
    RuntimeSummary,
    format_download_size,
    query_driver_version,
    render_runtime_summary,
    summarize_runtime,
)
from src.ui.tabs import DownloadTab as download_tab_module  # noqa: E402
from src.ui.tabs.DownloadTab import (  # noqa: E402
    DownloadTab,
    format_runtime_event,
    runtime_failure_text,
    tensorrt_stack_status_text,
)

sys.path[:] = _ORIGINAL_SYS_PATH


def _manifest():
    return load_manifest(str(Path(_ROOT) / "runtime" / "manifest.json"))


def _probe(**overrides):
    data = {
        "platform": "linux",
        "arch": "x86_64",
        "python_version": "3.12.9",
        "gpu_vendors": frozenset({"nvidia"}),
        "compute_capability": (8, 6),
        "driver_version": "595.45.04",
        "disk_free_bytes": 20_000_000_000,
    }
    data.update(overrides)
    return HostProbe(**data)


class FakeStatus:
    def __init__(self, channels=(), stacks=(), legacy_installs=()):
        self.installed_channels = tuple(
            SimpleNamespace(id=channel_id) for channel_id in channels
        )
        self.installed_stacks = tuple(
            SimpleNamespace(id=stack_id) for stack_id in stacks
        )
        self.legacy_installs = tuple(legacy_installs)
        self._channels = set(channels)

    @property
    def has_legacy_installs(self):
        return any(
            bool(getattr(item, "in_legacy_cleanup", False))
            for item in self.legacy_installs
        )

    def is_channel_installed(self, channel_id):
        return channel_id in self._channels


class FakeManager:
    def __init__(
        self,
        manifest,
        *,
        status=None,
        action=None,
        events=(),
        cleanup_action=None,
        cleanup_exception=None,
    ):
        self.manifest = manifest
        self.status_obj = status or FakeStatus()
        self.action = action or RuntimeAction(True, "", "ok")
        self.cleanup_action = cleanup_action or RuntimeAction(True, "", "ok")
        self.cleanup_exception = cleanup_exception
        self.events = list(events)
        self.calls: list[tuple] = []
        self.cancelled = 0

    def status(self):
        return self.status_obj

    def _emit(self, on_event):
        if on_event is not None:
            for event in self.events:
                on_event(event)

    def install_channel(self, channel_id, on_event=None):
        self.calls.append(("install_channel", channel_id))
        self._emit(on_event)
        return self.action

    def uninstall_channel(self, channel_id):
        self.calls.append(("uninstall_channel", channel_id))
        return self.action

    def install_stack(self, stack_id, on_event=None):
        self.calls.append(("install_stack", stack_id))
        self._emit(on_event)
        return self.action

    def uninstall_stack(self, stack_id):
        self.calls.append(("uninstall_stack", stack_id))
        return self.action

    def migrate_legacy_cleanup(self, channel_id, *, dry_run=False):
        self.calls.append(("migrate_legacy_cleanup", channel_id))
        if self.cleanup_exception is not None:
            raise self.cleanup_exception
        return self.cleanup_action

    def cancel(self):
        self.cancelled += 1


def _legacy_target(name="torch", version="2.15.0", *, in_legacy_cleanup=True):
    return SimpleNamespace(
        name=name,
        version=version,
        path=f"/site-packages/{name}-{version}.dist-info",
        in_legacy_cleanup=in_legacy_cleanup,
    )


class FakeButton:
    def __init__(self, visible=True, enabled=True):
        self.visible = visible
        self.enabled = enabled
        self.tooltip = ""
        self.clicked = SimpleNamespace(connect=lambda *_args, **_kwargs: None)

    def setVisible(self, value):  # noqa: N802
        self.visible = bool(value)

    def setEnabled(self, value):  # noqa: N802
        self.enabled = bool(value)

    def setDisabled(self, value):  # noqa: N802
        self.enabled = not bool(value)

    def setToolTip(self, value):  # noqa: N802
        self.tooltip = value


class FakeLabel:
    def __init__(self):
        self.text = ""
        self.tooltip = ""

    def setText(self, value):  # noqa: N802
        self.text = str(value)

    def setToolTip(self, value):  # noqa: N802
        self.tooltip = value


class FakePopup:
    def __init__(self, title="", **kwargs):
        self.title = title
        self.statusLabel = FakeLabel()
        self.progressBar = SimpleNamespace(value=0, setValue=lambda v: setattr(self.progressBar, "value", int(v)))
        self.console: list[str] = []
        self.plainTextEdit = SimpleNamespace(append=self.console.append)
        self.closed = False
        self.shown = False
        self.show_calls = 0
        self.shown_states: list[tuple[str, list[str]]] = []
        self.kwargs = kwargs

    def show(self):
        self.shown = True
        self.show_calls += 1
        self.shown_states.append((self.statusLabel.text, list(self.console)))

    def close(self):
        self.closed = True


def _download_handles(status=None, backends=None):
    buttons = {
        "downloadTorchBtn": FakeButton(),
        "uninstallTorchBtn": FakeButton(visible=False),
        "downloadNCNNBtn": FakeButton(),
        "uninstallNCNNBtn": FakeButton(visible=False),
        "downloadTensorRTBtn": FakeButton(),
        "uninstallTensorRTBtn": FakeButton(visible=False),
        "downloadDirectMLBtn": FakeButton(visible=False, enabled=False),
        "uninstallDirectMLBtn": FakeButton(visible=False),
    }
    buttons["runtimeSummaryLabel"] = FakeLabel()
    return SimpleNamespace(download=SimpleNamespace(**buttons))


@pytest.fixture()
def tab_env(monkeypatch):
    popups: list[str] = []
    network_calls: list[str] = []
    logs: list[str] = []
    manifest = _manifest()
    monkeypatch.setattr(download_tab_module, "RegularQTPopup", lambda message: popups.append(str(message)))
    monkeypatch.setattr(
        download_tab_module,
        "NetworkCheckPopup",
        lambda host=None: (network_calls.append(host), True)[1],
    )
    monkeypatch.setattr(download_tab_module, "log", logs.append)
    monkeypatch.setattr(download_tab_module, "PLATFORM", "linux")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "x86_64")
    monkeypatch.setattr(download_tab_module, "PYTHON_VERSION", "3.12.9")

    def make(*, manager=None, probe=None, status=None, skip_info_popup=True, popup_factory=None):
        manager = manager or FakeManager(manifest, status=status)
        tab = object.__new__(DownloadTab)
        tab.parent = None
        tab.page_handles = _download_handles(status)
        tab.manifest = manifest
        tab.manager = manager
        tab._host_probe = probe or _probe()
        tab.backends = []
        tab.skip_info_popup = skip_info_popup
        tab.skip_progress_popup = True
        tab.progress_popup_factory = popup_factory
        tab.on_dependencies_changed = None
        tab.has_enough_space = True
        return tab, manager, popups, network_calls, logs

    return make


# -- selector-to-label summary (approved contract #4: no hardcoded torch picker prose) --------------------


def test_manifest_only_fixture_channel_is_selectable_and_rendered_without_code_changes(tab_env):
    """Phase 6: a new manifest channel appears in the selector, summary and DownloadTab install route with no code edits."""
    import dataclasses

    manifest = _manifest()
    base = manifest.channel("pytorch-cuda-cu132")
    assert base is not None
    target = next(iter(base.locks))
    fixture_channel = dataclasses.replace(
        base,
        id="pytorch-cu999",
        label="PyTorch 9.99 CUDA 99.9",
        when=dataclasses.replace(base.when, priority=99),
        verified_size_bytes=1_234_000_000,
        locks={target: base.locks[target]},
    )
    fixture_manifest = dataclasses.replace(
        manifest,
        channels=(fixture_channel, *(c for c in manifest.channels if c.id != base.id)),
    )

    summary = summarize_runtime(fixture_manifest, _probe(), FakeStatus())
    assert summary.channel_id == "pytorch-cu999"
    assert summary.channel_label == "PyTorch 9.99 CUDA 99.9"
    assert summary.required_bytes == 1_234_000_000
    text = render_runtime_summary(summary)
    assert "Selected runtime: PyTorch 9.99 CUDA 99.9" in text
    assert "Download size" not in text

    manager = FakeManager(fixture_manifest)
    tab, manager, popups, network_calls, logs = tab_env(manager=manager)
    tab.manifest = fixture_manifest
    tab._host_probe = _probe()
    tab.installRecommended()
    assert manager.calls == [("install_channel", "pytorch-cu999")]
    assert network_calls == ["https://pypi.org/"]


def test_selector_to_label_rendering_uses_manifest_label_and_size():
    manifest = _manifest()
    summary = summarize_runtime(manifest, _probe(), FakeStatus())
    assert summary.channel_id == "pytorch-cuda-cu132"
    assert summary.channel_label == "PyTorch 2.15.0 CUDA 13.2"
    assert summary.required_bytes == 6_036_877_382
    assert summary.installed is False

    text = render_runtime_summary(summary)
    assert "Detected GPU: NVIDIA (cc 8.6)" in text
    assert "Selected runtime: PyTorch 2.15.0 CUDA 13.2" in text
    assert "Download size" not in text
    assert "installed" not in text

    installed = summarize_runtime(
        manifest, _probe(), FakeStatus(channels=("pytorch-cuda-cu132",))
    )
    installed_text = render_runtime_summary(installed)
    assert "Download size" not in installed_text
    assert "(installed)" not in installed_text
    assert format_download_size(300_000_000) == "300.0 MB"


def test_selector_refusal_renders_structured_reason_and_missing_gpu_text():
    manifest = _manifest()
    summary = summarize_runtime(manifest, _probe(gpu_vendors=frozenset()), FakeStatus())
    assert summary.channel_id is None
    text = render_runtime_summary(summary)
    assert text.startswith("Detected GPU: none detected")
    assert "Selected runtime: unavailable" in text
    assert "Runtime selection refused:" in text


def test_download_page_renders_summary_and_retranslates_without_combos(qapp, tmp_path):
    from src.ui.text import i18n
    from src.ui.pages.download_page import DownloadPagePage

    language = i18n.current_language()
    i18n.configure_i18n("en")
    page = DownloadPagePage()
    root = page.build()
    try:
        assert not hasattr(page, "pytorch_version")
        assert not hasattr(page, "pytorch_backend")
        assert not hasattr(page, "label_65")
        assert not hasattr(page, "label_53")
        assert page._handles.runtimeSummaryLabel is page.runtimeSummaryLabel
        summary = summarize_runtime(_manifest(), _probe(), FakeStatus())
        page.set_runtime_summary(summary)
        text = page.runtimeSummaryLabel.text()
        assert "Detected GPU: NVIDIA" in text
        assert "Selected runtime: PyTorch 2.15.0 CUDA 13.2" in text
        assert "Download size" not in text

        i18n.configure_i18n("ru")
        page.retranslate("ru")
        ru_text = page.runtimeSummaryLabel.text()
        assert "Обнаруженный GPU" in ru_text
        assert "Выбранная среда: PyTorch 2.15.0 CUDA 13.2" in ru_text
        assert "Размер загрузки" not in ru_text
        assert page.label_8.text() == (
            "TensorRT: NVIDIA RTX 20 series and up, fastest inference, largest download"
        ) or "TensorRT" in page.label_8.text()
    finally:
        root.deleteLater()
        i18n.configure_i18n(language)


# -- RuntimeManager channel/stack dispatch ---------------------------------------------------------------


def test_install_recommended_uses_selected_manifest_channel(tab_env):
    tab, manager, popups, network_calls, _logs = tab_env()
    assert tab.installRecommended() is True
    assert manager.calls == [("install_channel", "pytorch-cuda-cu132")]
    assert network_calls == ["https://pypi.org/"]
    assert popups == []


def test_install_recommended_falls_back_to_ncnn_when_no_pytorch_channel_matches(tab_env):
    tab, manager, _popups, _network, _logs = tab_env(probe=_probe(gpu_vendors=frozenset()))
    assert tab.installRecommended() is True
    assert manager.calls == [("install_channel", "ncnn")]


def test_download_routes_buttons_to_channel_and_stack_operations(tab_env):
    tab, manager, _popups, _network, _logs = tab_env()
    assert tab.download("torch", True) is True
    assert tab.download("ncnn", True) is True
    assert tab.download("tensorrt", True) is True
    assert manager.calls == [
        ("install_channel", "pytorch-cuda-cu132"),
        ("install_channel", "ncnn"),
        ("install_stack", "trt-standard"),
        ("install_stack", "trt-rtx"),
    ]


def test_uninstall_routes_to_installed_channel_and_stack_roots(tab_env):
    status = FakeStatus(
        channels=("pytorch-cuda-cu132", "ncnn"),
        stacks=("trt-standard", "trt-rtx"),
    )
    tab, manager, popups, network_calls, _logs = tab_env(status=status, skip_info_popup=False)
    assert tab.download("torch", False) is True
    assert tab.download("ncnn", False) is True
    assert tab.download("tensorrt", False) is True
    assert manager.calls == [
        ("uninstall_channel", "pytorch-cuda-cu132"),
        ("uninstall_channel", "ncnn"),
        ("uninstall_stack", "trt-standard"),
        ("uninstall_stack", "trt-rtx"),
    ]
    assert network_calls == [], "removing local runtime roots needs no network check"
    assert popups == ["Uninstall Complete"] * 3


def test_tensorrt_install_on_macos_shows_structured_refusal_and_skips_manager(tab_env, monkeypatch):
    monkeypatch.setattr(download_tab_module, "PLATFORM", "darwin")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "arm64")
    tab, manager, popups, network_calls, _logs = tab_env(
        probe=_probe(platform="darwin", arch="arm64", gpu_vendors=frozenset())
    )
    assert tab.download("tensorrt", True) is False
    assert manager.calls == []
    assert network_calls == []
    assert len(popups) == 1
    assert popups[0].startswith("Download Failed!")
    assert "not supported" in popups[0]
    assert "darwin" in popups[0] or "arm64" in popups[0]


def test_tensorrt_install_refuses_before_network_when_no_stack_matches(tab_env, monkeypatch):
    monkeypatch.setattr(download_tab_module, "PYTHON_VERSION", "3.11.9")
    tab, manager, popups, network_calls, _logs = tab_env(
        probe=_probe(python_version="3.11.9")
    )
    assert tab.download("tensorrt", True) is False
    assert manager.calls == []
    assert network_calls == []
    assert "Python" in popups[0]


# -- explicit legacy cleanup after verified managed installs ----------------------------------------------


def test_channel_install_with_cleanup_targets_calls_migration_once(tab_env):
    status = FakeStatus(
        legacy_installs=(
            _legacy_target("torch", "2.15.0"),
            _legacy_target("numpy", "2.2.2", in_legacy_cleanup=False),
        )
    )
    tab, manager, popups, _network, logs = tab_env(status=status, skip_info_popup=False)
    assert tab.download("torch", True) is True
    assert manager.calls == [
        ("install_channel", "pytorch-cuda-cu132"),
        ("migrate_legacy_cleanup", "pytorch-cuda-cu132"),
    ]
    assert popups == ["Installation Complete"]
    assert not any("legacy cleanup failed" in line for line in logs)


def test_install_recommended_triggers_legacy_cleanup_with_selected_channel(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    tab, manager, _popups, _network, _logs = tab_env(status=status)
    assert tab.installRecommended() is True
    assert manager.calls == [
        ("install_channel", "pytorch-cuda-cu132"),
        ("migrate_legacy_cleanup", "pytorch-cuda-cu132"),
    ]


def test_channel_install_without_cleanup_targets_skips_migration(tab_env):
    status = FakeStatus(
        legacy_installs=(_legacy_target("numpy", "2.2.2", in_legacy_cleanup=False),)
    )
    tab, manager, _popups, _network, _logs = tab_env(status=status)
    assert tab.download("torch", True) is True
    assert manager.calls == [("install_channel", "pytorch-cuda-cu132")]


def test_failed_install_skips_legacy_cleanup(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    action = RuntimeAction(False, "installation_error", "install failed")
    manager = FakeManager(_manifest(), status=status, action=action)
    tab, manager, popups, _network, _logs = tab_env(manager=manager)
    assert tab.download("torch", True) is False
    assert manager.calls == [("install_channel", "pytorch-cuda-cu132")]
    assert len(popups) == 1


def test_cleanup_failure_is_logged_and_install_still_succeeds(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    cleanup_action = RuntimeAction(False, "installation_error", "cleanup refused")
    manager = FakeManager(_manifest(), status=status, cleanup_action=cleanup_action)
    tab, manager, popups, _network, logs = tab_env(manager=manager, skip_info_popup=False)
    assert tab.download("torch", True) is True
    assert manager.calls == [
        ("install_channel", "pytorch-cuda-cu132"),
        ("migrate_legacy_cleanup", "pytorch-cuda-cu132"),
    ]
    assert popups == ["Installation Complete"]
    cleanup_logs = [line for line in logs if line.startswith("legacy cleanup failed: ")]
    assert len(cleanup_logs) == 1
    assert "installation_error" in cleanup_logs[0]
    assert "cleanup refused" in cleanup_logs[0]


def test_cleanup_exception_is_logged_and_install_still_succeeds(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    manager = FakeManager(_manifest(), status=status, cleanup_exception=RuntimeError("disk gone"))
    tab, manager, popups, _network, logs = tab_env(manager=manager, skip_info_popup=False)
    assert tab.download("torch", True) is True
    assert manager.calls == [
        ("install_channel", "pytorch-cuda-cu132"),
        ("migrate_legacy_cleanup", "pytorch-cuda-cu132"),
    ]
    assert popups == ["Installation Complete"]
    assert any(
        line.startswith("legacy cleanup failed: ") and "RuntimeError: disk gone" in line
        for line in logs
    )


def test_stack_install_with_cleanup_targets_migrates_required_channel_after_stacks(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    tab, manager, _popups, _network, _logs = tab_env(status=status)
    assert tab.download("tensorrt", True) is True
    assert manager.calls == [
        ("install_stack", "trt-standard"),
        ("install_stack", "trt-rtx"),
        ("migrate_legacy_cleanup", "pytorch-cuda-cu132"),
    ]


def test_ncnn_install_migrates_ncnn_channel(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    tab, manager, _popups, _network, _logs = tab_env(status=status)
    assert tab.download("ncnn", True) is True
    assert manager.calls == [
        ("install_channel", "ncnn"),
        ("migrate_legacy_cleanup", "ncnn"),
    ]


def test_uninstall_calls_no_legacy_cleanup(tab_env):
    status = FakeStatus(
        channels=("pytorch-cuda-cu132",),
        legacy_installs=(_legacy_target(),),
    )
    tab, manager, _popups, _network, _logs = tab_env(status=status)
    assert tab.download("torch", False) is True
    assert manager.calls == [("uninstall_channel", "pytorch-cuda-cu132")]


def test_cleanup_helper_guards_missing_manager_migration_and_channel(tab_env):
    status = FakeStatus(legacy_installs=(_legacy_target(),))
    tab, manager, _popups, _network, _logs = tab_env(status=status)
    assert tab._cleanup_legacy_after_install("") is None
    assert manager.calls == []
    tab.manager = None
    assert tab._cleanup_legacy_after_install("pytorch-cuda-cu132") is None
    tab.manager = SimpleNamespace(status=lambda: status)
    assert tab._cleanup_legacy_after_install("pytorch-cuda-cu132") is None


# -- structured error popup contract (approved contract #4) -----------------------------------------------


def test_failure_popup_shows_structured_hash_error_and_never_raw_pip_lines(tab_env):
    action = RuntimeAction(
        False,
        "hash_mismatch",
        "wheel hash mismatch: pip refused a downloaded artifact whose hash did not match the lock",
    )
    tab, manager, popups, _network, logs = tab_env(
        manager=FakeManager(_manifest(), action=action)
    )
    assert tab.download("torch", True) is False
    assert len(popups) == 1
    assert popups[0].startswith("Download Failed!\nDownloaded package failed hash verification")
    assert "wheel hash mismatch" in popups[0]
    assert "Progress " not in popups[0]
    assert "THESE PACKAGES DO NOT MATCH THE HASHES" not in popups[0]
    assert all("Progress " not in line for line in logs)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("network", "Network error while downloading the runtime"),
        ("hash_mismatch", "Downloaded package failed hash verification"),
        ("unsupported_gpu", "This GPU or driver is not supported by the selected runtime"),
        ("disk_space", "Not enough free disk space for the runtime"),
        ("installation_error", "Runtime installation failed"),
        ("cancelled", "Runtime operation cancelled"),
    ],
)
def test_every_structured_error_kind_has_a_user_facing_line(kind, expected):
    text = runtime_failure_text(RuntimeAction(False, kind, ""), install=True)
    assert text == f"Download Failed!\n{expected}"


def test_uninstall_failure_popup_names_uninstall_and_structured_reason(tab_env):
    status = FakeStatus(channels=("pytorch-cuda-cu132",))
    action = RuntimeAction(False, "installation_error", "cannot uninstall channel: stack requires it")
    tab, _manager, popups, _network, _logs = tab_env(
        manager=FakeManager(_manifest(), status=status, action=action),
        status=status,
        skip_info_popup=False,
    )
    assert tab.download("torch", False) is False
    assert popups == [
        "Uninstall Failed!\nRuntime installation failed\ncannot uninstall channel: stack requires it"
    ]


def test_successful_change_refreshes_live_and_shows_completion_popup(tab_env):
    tab, _manager, popups, _network, _logs = tab_env(skip_info_popup=False)
    refreshed: list[str] = []
    tab.on_dependencies_changed = lambda: refreshed.append("live")
    assert tab.installRecommended() is True
    assert refreshed == ["live"]
    assert popups == ["Installation Complete"]


# -- structured RuntimeEvent progress popup ---------------------------------------------------------------


def test_progress_popup_shows_structured_stages_and_bytes(tab_env):
    events = [
        RuntimeEvent(STAGE_PREPARING, "Preparing channel pytorch-cuda-cu132", 0, 0),
        RuntimeEvent(STAGE_DOWNLOADING, "Downloading 250 of 1000 bytes", 250_000_000, 1_000_000_000),
        RuntimeEvent(STAGE_INSTALLING, "Installing runtime packages", 1_000_000_000, 1_000_000_000),
        RuntimeEvent(STAGE_VERIFYING, "Verifying staged channel", 1_000_000_000, 1_000_000_000),
        RuntimeEvent(STAGE_DONE, "Installed channel", 1_000_000_000, 1_000_000_000),
    ]
    popup = FakePopup()
    titles: list[str] = []
    tab, manager, _popups, _network, _logs = tab_env(
        manager=FakeManager(_manifest(), events=events),
        popup_factory=lambda title: (titles.append(title), popup)[1],
    )
    tab.skip_progress_popup = False
    assert tab.installRecommended() is True
    assert titles == ["Installing runtime"]
    assert popup.statusLabel.text == "Runtime ready"
    assert popup.progressBar.value == 100
    assert popup.console == [
        "Preparing runtime",
        "Downloading runtime packages: 25% (250.0 MB / 1.0 GB)",
        "Installing runtime packages",
        "Verifying runtime",
        "Runtime ready",
    ]
    assert popup.closed is True
    assert manager.calls == [("install_channel", "pytorch-cuda-cu132")]


def test_progress_popup_is_created_hidden_and_shown_once_after_first_event(tab_env):
    events = [
        RuntimeEvent(STAGE_PREPARING, "Preparing channel pytorch-cuda-cu132", 0, 0),
        RuntimeEvent(STAGE_DOWNLOADING, "Downloading 250 of 1000 bytes", 250_000_000, 1_000_000_000),
        RuntimeEvent(STAGE_DONE, "Installed channel", 1_000_000_000, 1_000_000_000),
    ]
    popup = FakePopup()
    tab, _manager, _popups, _network, _logs = tab_env(
        manager=FakeManager(_manifest(), events=events),
        popup_factory=lambda title: popup,
    )
    tab.skip_progress_popup = False
    created = tab._create_progress_popup("Installing runtime")
    assert created is popup
    assert popup.shown is False
    assert popup.show_calls == 0
    tab._close_progress_popup(popup)

    assert tab.installRecommended() is True
    assert popup.show_calls == 1
    assert popup.shown_states == [
        ("Preparing runtime", ["Preparing runtime"]),
    ]
    assert popup.closed is True


def test_progress_popup_without_events_is_never_shown_but_still_closed(tab_env):
    popup = FakePopup()
    tab, manager, _popups, _network, _logs = tab_env(
        manager=FakeManager(_manifest(), events=()),
        popup_factory=lambda title: popup,
    )
    tab.skip_progress_popup = False
    assert tab.installRecommended() is True
    assert popup.show_calls == 0
    assert popup.shown is False
    assert popup.console == []
    assert popup.closed is True
    assert manager.calls == [("install_channel", "pytorch-cuda-cu132")]


def test_default_runtime_manager_construction_wires_ui_event_pump(monkeypatch):
    captured: dict = {}
    constructions: list[dict] = []

    class SpyManager:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            constructions.append(kwargs)
            self.manifest = kwargs.get("manifest")

        def status(self):
            return FakeStatus()

    monkeypatch.setattr(download_tab_module, "RuntimeManager", SpyManager)
    monkeypatch.setattr(
        download_tab_module,
        "FileHandler",
        SimpleNamespace(getFreeSpace=lambda: 10**12),
    )
    monkeypatch.setattr(
        download_tab_module,
        "_load_runtime_manifest",
        lambda root=None: _manifest(),
    )
    for method_name in (
        "_apply_tensorrt_stack_availability",
        "QButtonConnect",
        "refresh_runtime_summary",
        "apply_backends",
    ):
        monkeypatch.setattr(DownloadTab, method_name, lambda self, *args, **kwargs: None)

    download = SimpleNamespace(
        low_storage_label=FakeButton(),
        downloadTorchBtn=FakeButton(),
        downloadTensorRTBtn=FakeButton(),
        downloadDirectMLBtn=FakeButton(),
        uninstallAppBtn=FakeButton(),
        ApplicationUpdateContainer=FakeButton(),
    )
    parent = SimpleNamespace(page_handles=SimpleNamespace(download=download))

    tab = DownloadTab(parent, [], skip_info_popup=True)
    assert isinstance(tab.manager, SpyManager)
    assert len(constructions) == 1
    hook = captured.get("wait_hook")
    assert callable(hook)
    assert getattr(hook, "__self__", None) is tab
    assert getattr(hook, "__name__", "") == "_pump_ui_events"
    assert callable(tab._pump_ui_events)

    injected = FakeManager(_manifest())
    tab_with_manager = DownloadTab(parent, [], runtime_manager=injected)
    assert tab_with_manager.manager is injected
    assert len(constructions) == 1, "injected runtime_manager must not construct a default manager"


def test_failed_and_cancelled_runtime_events_are_structured():
    assert format_runtime_event(RuntimeEvent(STAGE_FAILED, "internal", 1, 2)) == "Runtime operation failed"
    assert format_runtime_event(RuntimeEvent(STAGE_CANCELLED, "internal", 1, 2)) == "Runtime operation cancelled"
    assert format_runtime_event(RuntimeEvent(STAGE_PREPARING, "internal", 0, 0)) == "Preparing runtime"
    assert format_runtime_event(RuntimeEvent(STAGE_DOWNLOADING, "Downloading 5 of 10 bytes", 5, 10)) == (
        "Downloading runtime packages: 50% (5 B / 10 B)"
    )


def test_cancelled_manager_result_shows_cancelled_structured_popup(tab_env):
    action = RuntimeAction(False, "cancelled", "installation cancelled: pytorch-cuda-cu132")
    tab, _manager, popups, _network, _logs = tab_env(
        manager=FakeManager(_manifest(), action=action)
    )
    assert tab.installRecommended() is False
    assert popups == [
        "Download Failed!\nRuntime operation cancelled\ninstallation cancelled: pytorch-cuda-cu132"
    ]


# -- apply_backends / button state from RuntimeStatus and backend tokens ---------------------------------


def test_apply_backends_switches_download_and_uninstall_icons(tab_env):
    tab, manager, _popups, _network, _logs = tab_env(status=FakeStatus())
    download = tab.page_handles.download

    manager.status_obj = FakeStatus(channels=("pytorch-cuda-cu132",))
    tab.apply_backends(["pytorch (cuda)"])
    assert download.downloadTorchBtn.visible is False
    assert download.uninstallTorchBtn.visible is True
    assert download.downloadNCNNBtn.visible is True
    assert download.uninstallNCNNBtn.visible is False
    assert download.downloadTensorRTBtn.visible is True
    assert download.uninstallTensorRTBtn.visible is False
    assert "Selected runtime: PyTorch 2.15.0 CUDA 13.2" in download.runtimeSummaryLabel.text

    manager.status_obj = FakeStatus(channels=("pytorch-cuda-cu132", "ncnn"), stacks=("trt-standard",))
    tab.apply_backends(["pytorch (cuda)", "ncnn", "tensorrt"])
    assert download.downloadNCNNBtn.visible is False
    assert download.uninstallNCNNBtn.visible is True
    assert download.downloadTensorRTBtn.visible is False
    assert download.uninstallTensorRTBtn.visible is True

    manager.status_obj = FakeStatus()
    tab.apply_backends([])
    assert download.downloadTorchBtn.visible is True
    assert download.uninstallTorchBtn.visible is False
    assert download.downloadNCNNBtn.visible is True
    assert download.downloadTensorRTBtn.visible is True


def test_button_state_ignores_legacy_backend_tokens_without_managed_roots(tab_env):
    tab, _manager, _popups, _network, _logs = tab_env(status=FakeStatus())
    download = tab.page_handles.download
    tab.apply_backends(["ncnn", "tensorrt", "pytorch (cuda)"])
    assert download.downloadTorchBtn.visible is True
    assert download.downloadNCNNBtn.visible is True
    assert download.downloadTensorRTBtn.visible is True
    assert download.uninstallTorchBtn.visible is False
    assert download.uninstallNCNNBtn.visible is False
    assert download.uninstallTensorRTBtn.visible is False


@pytest.mark.parametrize(
    ("token", "download_name", "uninstall_name"),
    [
        ("pytorch (cuda)", "downloadTorchBtn", "uninstallTorchBtn"),
        ("ncnn", "downloadNCNNBtn", "uninstallNCNNBtn"),
        ("tensorrt", "downloadTensorRTBtn", "uninstallTensorRTBtn"),
    ],
)
def test_legacy_token_alone_shows_download_and_hides_uninstall(
    tab_env, token, download_name, uninstall_name
):
    tab, _manager, _popups, _network, _logs = tab_env(status=FakeStatus())
    download = tab.page_handles.download
    tab.apply_backends([token])
    assert getattr(download, download_name).visible is True
    assert getattr(download, uninstall_name).visible is False


def test_installed_flags_require_status_and_ignore_backend_tokens(tab_env):
    tab, _manager, _popups, _network, _logs = tab_env(status=None)
    expected = {"torch": False, "ncnn": False, "tensorrt": False}
    assert tab._installed_flags(["pytorch (cuda)", "ncnn", "tensorrt"], None) == expected
    assert tab._installed_flags(["pytorch (cuda)", "ncnn", "tensorrt"], FakeStatus()) == expected


def test_status_alone_shows_uninstall_even_without_backend_tokens(tab_env):
    status = FakeStatus(channels=("pytorch-cuda-cu132", "ncnn"), stacks=("trt-standard",))
    tab, _manager, _popups, _network, _logs = tab_env(status=status)
    download = tab.page_handles.download
    tab.apply_backends([])
    assert download.downloadTorchBtn.visible is False
    assert download.uninstallTorchBtn.visible is True
    assert download.downloadNCNNBtn.visible is False
    assert download.uninstallNCNNBtn.visible is True
    assert download.downloadTensorRTBtn.visible is False
    assert download.uninstallTensorRTBtn.visible is True


def test_legacy_pytorch_token_cannot_expose_uninstall_popup_path(tab_env):
    tab, manager, popups, _network, _logs = tab_env(
        status=FakeStatus(), skip_info_popup=False
    )
    download = tab.page_handles.download
    tab.apply_backends(["pytorch (cuda)"])
    assert download.downloadTorchBtn.visible is True
    assert download.uninstallTorchBtn.visible is False
    assert manager.calls == []

    assert tab.download("torch", False) is False
    assert manager.calls == []
    assert popups == [
        "Uninstall Failed!\nRuntime installation failed\nNo PyTorch runtime is installed."
    ]


# -- manifest stack availability tooltip ----------------------------------------------------------------


def test_tensorrt_stack_status_text_uses_manifest_labels_and_host_limits():
    manifest = _manifest()
    linux = tensorrt_stack_status_text("linux", "x86_64", "3.12.9", manifest=manifest)
    assert "TensorRT standard: available" in linux
    assert "TensorRT RTX: available" in linux
    assert "11.4" not in linux and "1.7.1" not in linux

    mac = tensorrt_stack_status_text("darwin", "arm64", "3.12.9", manifest=manifest)
    assert mac.startswith("TensorRT is unavailable on this system:")
    assert "darwin" in mac

    arm = tensorrt_stack_status_text("linux", "aarch64", "3.12.9", manifest=manifest)
    assert "unavailable" in arm.lower() and "arm64" in arm


def test_download_tab_builds_over_manifest_without_selector_combos(qapp, monkeypatch):
    from src.ui.pages.download_page import DownloadPagePage

    monkeypatch.setattr(download_tab_module.FileHandler, "getFreeSpace", staticmethod(lambda: 100))
    manifest = _manifest()
    page = DownloadPagePage()
    root = page.build()
    try:
        manager = FakeManager(manifest, status=FakeStatus())
        parent = SimpleNamespace(
            page_handles=SimpleNamespace(download=page._handles),
            shell=SimpleNamespace(downloadPage_page=page),
        )
        tab = DownloadTab(
            parent=parent,
            backends=[],
            runtime_manager=manager,
            manifest=manifest,
            host_probe=_probe(),
            skip_info_popup=True,
        )
        assert not hasattr(page, "pytorch_version")
        assert not hasattr(page, "pytorch_backend")
        text = page.runtimeSummaryLabel.text()
        assert "Selected runtime: PyTorch 2.15.0 CUDA 13.2" in text
        assert tab.page_handles.download.downloadTorchBtn.isHidden() is False
        assert tab.page_handles.download.uninstallTorchBtn.isHidden() is True
        assert tab.page_handles.download.downloadDirectMLBtn.isEnabled() is False
    finally:
        root.deleteLater()


def test_download_tab_disables_tensorrt_and_sets_status_when_unsupported(tab_env, monkeypatch):
    manifest = _manifest()
    monkeypatch.setattr(download_tab_module, "PLATFORM", "darwin")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "arm64")
    monkeypatch.setattr(download_tab_module, "PYTHON_VERSION", "3.12.9")
    tab, _manager, _popups, _network, _logs = tab_env(
        probe=_probe(platform="darwin", arch="arm64", gpu_vendors=frozenset())
    )
    button = FakeButton()
    label = FakeLabel()
    tab.page_handles = SimpleNamespace(
        download=SimpleNamespace(downloadTensorRTBtn=button, label_8=label, runtimeSummaryLabel=FakeLabel())
    )
    tab._apply_tensorrt_stack_availability()
    assert button.enabled is False
    assert "unavailable" in button.tooltip.lower()
    assert label.tooltip == button.tooltip

    monkeypatch.setattr(download_tab_module, "PLATFORM", "linux")
    monkeypatch.setattr(download_tab_module, "CPU_ARCH", "x86_64")
    button = FakeButton()
    label = FakeLabel()
    tab.page_handles = SimpleNamespace(
        download=SimpleNamespace(downloadTensorRTBtn=button, label_8=label, runtimeSummaryLabel=FakeLabel())
    )
    tab._host_probe = _probe()
    tab._apply_tensorrt_stack_availability()
    assert button.enabled is True
    assert "TensorRT standard: available" in button.tooltip
    assert "TensorRT RTX: available" in button.tooltip


def test_tensorrt_tooltip_uses_live_probe_for_non_nvidia_host(tab_env):
    tab, _manager, _popups, _network, _logs = tab_env(
        probe=_probe(gpu_vendors=frozenset({"amd"}))
    )
    button = FakeButton()
    label = FakeLabel()
    tab.page_handles = SimpleNamespace(
        download=SimpleNamespace(downloadTensorRTBtn=button, label_8=label, runtimeSummaryLabel=FakeLabel())
    )
    tab._apply_tensorrt_stack_availability()
    assert button.enabled is False
    assert "unavailable" in button.tooltip.lower()
    assert "nvidia" in button.tooltip.lower()
    assert label.tooltip == button.tooltip


# -- driver probe: nvidia-smi primary, NVML ctypes fallback ------------------------------------


class FakeNvmlLibrary:
    def __init__(
        self,
        *,
        init="v2",
        init_rc=0,
        version=b"620.85.02",
        version_rc=0,
        get_error=None,
        shutdown_error=None,
    ):
        self.init_calls = 0
        self.buffers: list[int] = []
        self.shutdown_calls = 0
        self._init_rc = init_rc
        self._version = version
        self._version_rc = version_rc
        self._get_error = get_error
        self._shutdown_error = shutdown_error
        if init == "v2":
            self.nvmlInit_v2 = self._init
        elif init == "v1":
            self.nvmlInit = self._init

    def _init(self):
        self.init_calls += 1
        return self._init_rc

    def nvmlSystemGetDriverVersion(self, buffer, length):
        self.buffers.append(length)
        if self._get_error is not None:
            raise self._get_error
        if self._version is not None:
            buffer.value = self._version
        return self._version_rc

    def nvmlShutdown(self):
        self.shutdown_calls += 1
        if self._shutdown_error is not None:
            raise self._shutdown_error
        return 0


def _patch_nvml(monkeypatch, library, *, loaded=None):
    import ctypes

    def fake_cdll(name):
        if loaded is not None:
            loaded.append(name)
        if isinstance(library, Exception):
            raise library
        return library

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)


def test_query_driver_version_prefers_nvidia_smi(monkeypatch):
    import ctypes
    import subprocess

    calls = []

    def fake_check_output(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return " 550.54.15 \n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: pytest.fail("NVML must not be queried when nvidia-smi succeeds"),
    )
    assert query_driver_version() == "550.54.15"
    assert calls == [
        (
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            {"text": True, "timeout": 5, "stderr": subprocess.DEVNULL},
        )
    ]


@pytest.mark.parametrize(
    ("platform", "library_name"),
    [("linux", "libnvidia-ml.so.1"), ("win32", "nvml.dll")],
)
def test_query_driver_version_falls_back_to_nvml_on_smi_failure(
    monkeypatch, platform, library_name
):
    import subprocess

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("nvidia-smi")),
    )
    library = FakeNvmlLibrary()
    loaded: list[str] = []
    _patch_nvml(monkeypatch, library, loaded=loaded)

    assert query_driver_version() == "620.85.02"
    assert loaded == [library_name]
    assert library.init_calls == 1
    assert library.buffers == [80]
    assert library.shutdown_calls == 1


def test_query_driver_version_falls_back_to_nvml_on_empty_smi_output(monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: " \n\n")
    library = FakeNvmlLibrary()
    _patch_nvml(monkeypatch, library)

    assert query_driver_version() == "620.85.02"
    assert library.init_calls == 1
    assert library.shutdown_calls == 1


def test_query_driver_version_nvml_init_failure_returns_none(monkeypatch):
    import subprocess

    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no smi"))
    )
    library = FakeNvmlLibrary(init_rc=1)
    _patch_nvml(monkeypatch, library)

    assert query_driver_version() is None
    assert library.init_calls == 1
    assert library.buffers == []
    assert library.shutdown_calls == 1


def test_query_driver_version_nvml_get_failure_returns_none_and_shuts_down(monkeypatch):
    import subprocess

    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no smi"))
    )
    library = FakeNvmlLibrary(version_rc=2)
    _patch_nvml(monkeypatch, library)

    assert query_driver_version() is None
    assert library.init_calls == 1
    assert library.shutdown_calls == 1

    raising = FakeNvmlLibrary(get_error=RuntimeError("nvml get failed"))
    _patch_nvml(monkeypatch, raising)
    assert query_driver_version() is None
    assert raising.shutdown_calls == 1


def test_query_driver_version_missing_nvml_library_returns_none(monkeypatch):
    import subprocess

    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no smi"))
    )
    _patch_nvml(monkeypatch, OSError("libnvidia-ml.so.1 not found"))

    assert query_driver_version() is None


def test_query_driver_version_nvml_init_v1_fallback_and_empty_version(monkeypatch):
    import subprocess

    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no smi"))
    )
    v1 = FakeNvmlLibrary(init="v1", version=b"595.45.04")
    _patch_nvml(monkeypatch, v1)
    assert query_driver_version() == "595.45.04"
    assert v1.init_calls == 1
    assert v1.shutdown_calls == 1

    empty = FakeNvmlLibrary(version=b"   ")
    _patch_nvml(monkeypatch, empty)
    assert query_driver_version() is None
    assert empty.init_calls == 1
    assert empty.shutdown_calls == 1

    missing_init = FakeNvmlLibrary(init="none")
    _patch_nvml(monkeypatch, missing_init)
    assert query_driver_version() is None
    assert missing_init.shutdown_calls == 1


def test_query_driver_version_nvml_shutdown_error_keeps_driver_version(monkeypatch):
    import subprocess

    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no smi"))
    )
    library = FakeNvmlLibrary(shutdown_error=RuntimeError("shutdown failed"))
    _patch_nvml(monkeypatch, library)

    assert query_driver_version() == "620.85.02"
    assert library.shutdown_calls == 1
