"""Download page coordinator over the manifest-driven ``RuntimeManager``.

The page no longer owns a PyTorch version/backend picker or pip command lists: channel and stack
selection comes from ``runtime/manifest.json`` through ``select_channel``, installs/uninstalls go
through ``RuntimeManager`` channel/stack operations, and progress is rendered from the structured
``RuntimeEvent`` stages/bytes.  Raw pip output never reaches this module's log lines or the popup:
only the structured error line (and error detail on failure) is shown.
"""

from __future__ import annotations

import os

from PySide6.QtWidgets import QApplication, QMainWindow

from ..dialogs.QTcustom import DisplayCommandOutputPopup, NetworkCheckPopup, RegularQTPopup
from ...runtime.manifest import (
    ManifestError,
    load_manifest,
    normalize_arch,
    normalize_platform,
    resolve_manifest_path,
)
from ...runtime.manager import RuntimeAction, RuntimeManager
from ...runtime.runner import (
    RuntimeEvent,
    STAGE_CANCELLED,
    STAGE_DONE,
    STAGE_DOWNLOADING,
    STAGE_FAILED,
    STAGE_INSTALLING,
    STAGE_PREPARING,
    STAGE_VERIFYING,
)
from ...runtime.select import select_channel
from ...constants import (
    CPU_ARCH,
    CWD,
    IS_FLATPAK,
    PLATFORM,
    PYTHON_EXECUTABLE_PATH,
    PYTHON_VERSION,
)
from ...Util import FileHandler, log
from ..pages.download_page import (
    RuntimeSummary,
    build_host_probe,
    format_download_size,
    render_runtime_summary,
    summarize_runtime,
)
from ..text import i18n


def _manifest_path_for_app(app_root: str | None = None) -> str:
    root = app_root or CWD
    candidate = resolve_manifest_path(root)
    if os.path.isfile(candidate):
        return candidate
    fallback = resolve_manifest_path()
    if os.path.isfile(fallback):
        return fallback
    return candidate


def _load_runtime_manifest(app_root: str | None = None):
    try:
        return load_manifest(_manifest_path_for_app(app_root))
    except (ManifestError, OSError, ValueError, TypeError) as exc:
        log(f"runtime manifest unavailable: {exc}")
        return None


def _python_major_minor(version: object) -> str:
    parts = str(version or "").strip().split(".")
    if len(parts) < 2:
        return ""
    try:
        return f"{int(parts[0])}.{int(parts[1])}"
    except ValueError:
        return ""


def _dotted_ge(actual: object, minimum: str) -> bool:
    try:
        actual_parts = tuple(int(part) for part in str(actual).strip().split("."))
        minimum_parts = tuple(int(part) for part in str(minimum).split("."))
    except (TypeError, ValueError):
        return False
    width = max(len(actual_parts), len(minimum_parts))
    return actual_parts + (0,) * (width - len(actual_parts)) >= minimum_parts + (0,) * (width - len(minimum_parts))


def _when_rejection(when, probe) -> str | None:
    platform = normalize_platform(probe.platform)
    if platform not in when.platforms:
        return i18n.trf(
            "ui.downloads.reason_platform_unsupported",
            platform=platform or "<empty>",
            supports=list(when.platforms),
        )
    arch = normalize_arch(probe.arch)
    if arch not in when.arches:
        return i18n.trf(
            "ui.downloads.reason_architecture_unsupported",
            arch=arch or "<empty>",
            supports=list(when.arches),
        )
    python_mm = _python_major_minor(probe.python_version)
    if when.python != python_mm:
        return i18n.trf(
            "ui.downloads.reason_python_version_mismatch",
            version=python_mm or "<empty>",
            required=when.python,
        )
    if when.gpu_vendors:
        probe_vendors = {
            str(vendor).strip().lower() for vendor in probe.gpu_vendors if str(vendor).strip()
        }
        gpu_vendors = {vendor for vendor in probe_vendors if vendor != "cpu"}
        if tuple(when.gpu_vendors) == ("cpu",):
            if gpu_vendors:
                return i18n.trf(
                    "ui.downloads.reason_cpu_only_host",
                    vendors=", ".join(sorted(gpu_vendors)),
                )
        elif not (set(when.gpu_vendors) & probe_vendors):
            return i18n.trf(
                "ui.downloads.reason_gpu_vendor",
                vendors="/".join(when.gpu_vendors),
            )
    if when.min_driver is not None:
        if not probe.driver_version or not _dotted_ge(probe.driver_version, when.min_driver):
            return i18n.trf(
                "ui.downloads.reason_driver_below_minimum",
                driver=probe.driver_version or "unknown",
                minimum=when.min_driver,
            )
    if when.min_compute_capability is not None:
        minimum = when.min_compute_capability
        if probe.compute_capability is None or tuple(probe.compute_capability) < tuple(minimum):
            current = (
                f"{probe.compute_capability[0]}.{probe.compute_capability[1]}"
                if probe.compute_capability is not None
                else "unknown"
            )
            return i18n.trf(
                "ui.downloads.reason_compute_capability_below_minimum",
                current=current,
                minimum=f"{minimum[0]}.{minimum[1]}",
            )
    return None


def available_stacks(manifest, probe) -> tuple[tuple[object, ...], tuple[str, ...]]:
    """Manifest stacks compatible with ``probe`` plus the refusal reasons for the rest."""
    available: list[object] = []
    reasons: list[str] = []
    for stack in manifest.stacks:
        rejection = _when_rejection(stack.when, probe)
        if rejection is None:
            available.append(stack)
        else:
            reasons.append(f"{stack.label}: {rejection}")
    return tuple(available), tuple(reasons)


def error_kind_text(error_kind: str) -> str:
    """User-facing structured reason for one RuntimeAction failure kind."""
    kind = str(error_kind or "").strip()
    if kind == "network":
        return i18n.tr("ui.downloads.error_network")
    if kind == "hash_mismatch":
        return i18n.tr("ui.downloads.error_hash_mismatch")
    if kind == "unsupported_gpu":
        return i18n.tr("ui.downloads.error_unsupported_gpu")
    if kind == "disk_space":
        return i18n.tr("ui.downloads.error_disk_space")
    if kind == "cancelled":
        return i18n.tr("ui.downloads.error_cancelled")
    return i18n.tr("ui.downloads.error_installation_failed")


def runtime_failure_text(result: RuntimeAction, *, install: bool = True, detail_limit: int = 240) -> str:
    """Failure popup text: translated heading + structured reason + optional error detail."""
    title = i18n.tr("ui.downloads.failure_download") if install else i18n.tr("ui.downloads.failure_uninstall")
    kind_line = error_kind_text(result.error_kind)
    detail = str(result.message or "").strip()
    if detail and detail != kind_line:
        if len(detail) > detail_limit:
            detail = detail[: detail_limit - 3] + "..."
        return f"{title}\n{kind_line}\n{detail}"
    return f"{title}\n{kind_line}"


def format_runtime_event(event: RuntimeEvent) -> str:
    """One structured stage line for the progress popup (no raw pip lines)."""
    stage = event.stage
    if stage == STAGE_PREPARING:
        return i18n.tr("ui.downloads.stage_preparing")
    if stage == STAGE_DOWNLOADING:
        if event.total_bytes > 0:
            percent = max(0, min(100, int(round(event.done_bytes * 100.0 / event.total_bytes))))
            return i18n.trf(
                "ui.downloads.stage_downloading_progress",
                percent=percent,
                done=format_download_size(event.done_bytes),
                total=format_download_size(event.total_bytes),
            )
        return i18n.tr("ui.downloads.stage_downloading")
    if stage == STAGE_INSTALLING:
        return i18n.tr("ui.downloads.stage_installing")
    if stage == STAGE_VERIFYING:
        return i18n.tr("ui.downloads.stage_verifying")
    if stage == STAGE_DONE:
        return i18n.tr("ui.downloads.stage_ready")
    if stage == STAGE_FAILED:
        return i18n.tr("ui.downloads.stage_failed")
    if stage == STAGE_CANCELLED:
        return i18n.tr("ui.downloads.error_cancelled")
    return str(event.message or "")


def _error_kind_for_selection(reason: str) -> str:
    lowered = str(reason or "").lower()
    if "disk space" in lowered or "disk_space" in lowered:
        return "disk_space"
    if any(
        token in lowered
        for token in (
            "gpu",
            "vendor",
            "driver",
            "compute capability",
            "platform",
            "architecture",
            "arch ",
            "python",
            "no compatible runtime channel",
        )
    ):
        return "unsupported_gpu"
    return "installation_error"


def tensorrt_stack_status_text(platform: str, arch: str, python: str, manifest=None, probe=None) -> str:
    """User-facing TensorRT stack availability built from the manifest stack labels."""
    if manifest is None:
        manifest = _load_runtime_manifest()
    if probe is None:
        probe = build_host_probe(
            platform=platform,
            arch=arch,
            python_version=python,
            gpu_vendors={"nvidia"},
            compute_capability=(8, 6),
            driver_version="999.0",
            disk_free_bytes=10**12,
        )
    if manifest is None:
        return i18n.tr("ui.downloads.trt_unavailable_manifest")
    available, reasons = available_stacks(manifest, probe)
    if not available:
        reason = "; ".join(reasons) or i18n.tr("ui.downloads.trt_no_compatible_stack")
        return i18n.trf("ui.downloads.trt_unavailable_reason", reason=reason)
    parts = [i18n.trf("ui.downloads.trt_stack_available", stack=stack.label) for stack in available]
    return i18n.trf("ui.downloads.trt_stacks_status", stacks="; ".join(parts))


class DownloadTab:
    def __init__(
        self,
        parent: QMainWindow,
        backends: list,
        skip_info_popup: bool = False,
        on_dependencies_changed=None,
        *,
        runtime_manager=None,
        manifest=None,
        host_probe=None,
        progress_popup_factory=None,
    ):
        self.parent = parent
        #: The typed page surface (`window.page_handles`); the window no longer copies page widgets onto itself.
        self.page_handles = parent.page_handles
        self.backends = list(backends or [])
        self.skip_info_popup = skip_info_popup
        self.on_dependencies_changed = on_dependencies_changed
        self.progress_popup_factory = progress_popup_factory
        self.skip_progress_popup = False
        self._host_probe = host_probe
        self._runtime_summary: RuntimeSummary | None = None

        self.manifest = manifest
        if runtime_manager is not None:
            self.manager = runtime_manager
            if self.manifest is None:
                self.manifest = getattr(runtime_manager, "manifest", None)
        else:
            if self.manifest is None:
                self.manifest = _load_runtime_manifest(CWD)
            self.manager = None
            if self.manifest is not None:
                try:
                    self.manager = RuntimeManager(
                        app_root=CWD,
                        manifest=self.manifest,
                        python_executable=PYTHON_EXECUTABLE_PATH,
                        wait_hook=self._pump_ui_events,
                    )
                except Exception as exc:  # noqa: BLE001 - an unavailable manager is shown, never a crash at startup
                    log(f"runtime manager unavailable: {exc}")

        self.has_enough_space = True
        if IS_FLATPAK:
            minimum_space_required = 7
        else:
            minimum_space_required = 15
        download = self.page_handles.download
        if hasattr(download.low_storage_label, "setVisible"):
            download.low_storage_label.setVisible(False)
        if FileHandler.getFreeSpace() < minimum_space_required:
            download.downloadTorchBtn.setEnabled(False)
            download.downloadTensorRTBtn.setEnabled(False)
            download.low_storage_label.setVisible(True)
            self.has_enough_space = False
        # disable as it is not complete
        try:
            download.downloadDirectMLBtn.setEnabled(False)
            if PLATFORM != "win32":
                download.downloadDirectMLBtn.setEnabled(False)
        except Exception as exc:  # noqa: BLE001
            print(exc)

        if PLATFORM == "darwin":
            download.downloadTensorRTBtn.setEnabled(False)

        download.ApplicationUpdateContainer.setVisible(False)
        self._apply_tensorrt_stack_availability()
        page = self._download_page()
        if page is not None:
            try:
                page._download_tab = self
            except Exception:  # noqa: BLE001 - a read-only test stand needs no hook
                pass
        self.QButtonConnect()
        self.refresh_runtime_summary()
        self.apply_backends(self.backends)

    def retranslate(self, language: str | None = None) -> None:
        """Re-state the Download page's stateful tooltips in the language now in force.

        The status tooltip on `downloadTensorRTBtn`/`label_8` is host state (which stacks answer this
        machine), not a static document: it is built from `tensorrt_stack_status_text` and must be rebuilt on
        a language switch instead of staying in the language the tab was created in. The Download page's own
        `retranslate()` calls this when it has a tab; calling it directly is harmless.
        """
        if getattr(self, "page_handles", None) is None:
            return
        try:
            self._apply_tensorrt_stack_availability()
        except Exception:  # noqa: BLE001 - a missing/synthetic page must not break the language pass
            pass

    # -- host probe / selector summary ---------------------------------------------------------

    def _backend_gpu_names(self) -> tuple[str, ...]:
        """GPU model names the backend's own device lines reported when the window probed it."""
        parent = getattr(self, "parent", None)
        output = getattr(parent, "fullOutput", None)
        if not output:
            return ()
        try:
            from ...app.startup import _gpu_names

            return tuple(_gpu_names(str(output)))
        except Exception:  # noqa: BLE001 - device-line parsing must never break the page
            return ()

    def _current_probe(self):
        probe = getattr(self, "_host_probe", None)
        if probe is None:
            probe = build_host_probe(gpu_names=self._backend_gpu_names() or None)
            self._host_probe = probe
        return probe

    def _manager_status(self):
        manager = getattr(self, "manager", None)
        if manager is None:
            return None
        try:
            return manager.status()
        except Exception as exc:  # noqa: BLE001 - status failure keeps the page usable
            log(f"runtime status failed: {type(exc).__name__}: {exc}")
            return None

    def _compute_recommended_summary(self) -> RuntimeSummary:
        manifest = getattr(self, "manifest", None)
        probe = self._current_probe()
        status = self._manager_status()
        if manifest is None:
            return RuntimeSummary(
                backend="pytorch",
                gpu_vendors=tuple(sorted(str(v) for v in probe.gpu_vendors if v)),
                compute_capability=probe.compute_capability,
                driver_version=probe.driver_version,
                channel_id=None,
                channel_label="",
                required_bytes=0,
                installed=False,
                reason=i18n.tr("ui.downloads.manifest_could_not_be_loaded"),
                gpu_names=tuple(getattr(probe, "gpu_names", ()) or ()),
            )
        override = (os.environ.get("RVE_RUNTIME_CHANNEL") or "").strip() or None
        backend = "pytorch"
        if override:
            channel = manifest.channel(override)
            if channel is not None and channel.kind == "ncnn":
                backend = "ncnn"
        summary = summarize_runtime(
            manifest,
            probe,
            status,
            backend=backend,
            override_channel_id=override,
        )
        if summary.channel_id is None and override is None and backend == "pytorch":
            fallback = summarize_runtime(manifest, probe, status, backend="ncnn")
            if fallback.channel_id is not None:
                return fallback
        return summary

    def _compute_backend_summary(self, backend: str) -> RuntimeSummary:
        manifest = getattr(self, "manifest", None)
        probe = self._current_probe()
        status = self._manager_status()
        if manifest is None:
            return RuntimeSummary(
                backend=backend,
                gpu_vendors=tuple(sorted(str(v) for v in probe.gpu_vendors if v)),
                compute_capability=probe.compute_capability,
                driver_version=probe.driver_version,
                channel_id=None,
                channel_label="",
                required_bytes=0,
                installed=False,
                reason=i18n.tr("ui.downloads.manifest_could_not_be_loaded"),
                gpu_names=tuple(getattr(probe, "gpu_names", ()) or ()),
            )
        override = (os.environ.get("RVE_RUNTIME_CHANNEL") or "").strip() or None
        if override:
            channel = manifest.channel(override)
            if channel is not None and backend == "pytorch" and channel.kind != "pytorch":
                override = None
            if channel is not None and backend == "ncnn" and channel.kind != "ncnn":
                override = None
        return summarize_runtime(
            manifest,
            probe,
            status,
            backend=backend,
            override_channel_id=override,
        )

    def _download_page(self):
        parent = getattr(self, "parent", None)
        shell = getattr(parent, "shell", None)
        page = getattr(shell, "downloadPage_page", None)
        if page is None:
            page = getattr(parent, "downloadPage_page", None)
        return page

    def refresh_runtime_summary(self) -> RuntimeSummary:
        summary = self._compute_recommended_summary()
        self._runtime_summary = summary
        page = self._download_page()
        if page is not None and hasattr(page, "set_runtime_summary"):
            page.set_runtime_summary(summary)
        else:
            label = self.page_handles.download.runtimeSummaryLabel
            if label is not None and hasattr(label, "setText"):
                label.setText(render_runtime_summary(summary))
        return summary

    # -- manifest stack availability -----------------------------------------------------------

    def _apply_tensorrt_stack_availability(self):
        """Show current-system stack availability and disable TensorRT download where unsupported."""
        download = self.page_handles.download
        button = getattr(download, "downloadTensorRTBtn", None)
        if button is None:
            return
        status = tensorrt_stack_status_text(
            PLATFORM,
            CPU_ARCH,
            PYTHON_VERSION,
            manifest=getattr(self, "manifest", None),
            probe=self._current_probe(),
        )
        if hasattr(button, "setToolTip"):
            button.setToolTip(status)
        page = self._download_page()
        label = getattr(download, "label_8", None)
        if label is None and page is not None:
            label = getattr(page, "label_8", None)
        if label is not None and hasattr(label, "setToolTip"):
            label.setToolTip(status)
        status_label = getattr(download, "tensorrtStatusLabel", None)
        if status_label is None and page is not None:
            status_label = getattr(page, "tensorrtStatusLabel", None)
        if status_label is not None and hasattr(status_label, "setText"):
            status_label.setText(status)
        manifest = getattr(self, "manifest", None)
        available = ()
        if manifest is not None:
            try:
                available, _reasons = available_stacks(manifest, self._current_probe())
            except Exception:
                available = ()
        if not available:
            if hasattr(button, "setEnabled"):
                button.setEnabled(False)

    def QButtonConnect(self):
        download = self.page_handles.download
        download.downloadNCNNBtn.clicked.connect(lambda: self.download("ncnn", True))
        download.downloadTorchBtn.clicked.connect(lambda: self.download("torch", True))
        download.downloadTensorRTBtn.clicked.connect(lambda: self.download("tensorrt", True))
        download.downloadDirectMLBtn.clicked.connect(lambda: self.download("directml", True))
        download.downloadRecommendedBtn.clicked.connect(self.installRecommended)
        download.uninstallNCNNBtn.clicked.connect(lambda: self.download("ncnn", False))
        download.uninstallTorchBtn.clicked.connect(lambda: self.download("torch", False))
        download.uninstallTensorRTBtn.clicked.connect(lambda: self.download("tensorrt", False))
        download.uninstallDirectMLBtn.clicked.connect(lambda: self.download("directml", False))
        # The custom-model import row is not this page's any more: it lives in the upscale card and is connected by the
        # General page's glue (`src/ui/tabs/ProcessTab.py::_importCustomModel`), which also refreshes the model lists.

    # -- install/uninstall button state --------------------------------------------------------

    def _installed_flags(self, backends=None, status=None) -> dict[str, bool]:
        """Uninstall affordance comes from manifest-managed RuntimeStatus only.

        ``backends`` is kept for signature compatibility with the existing
        callers and tests but is deliberately unused: legacy backend probe
        tokens (for example ``pytorch (cuda)`` from embedded site-packages)
        are not installed roots and RuntimeManager cannot uninstall them.
        """
        del backends
        flags = {"torch": False, "ncnn": False, "tensorrt": False}
        if status is None:
            return flags
        manifest = getattr(self, "manifest", None)
        for installed in getattr(status, "installed_channels", ()) or ():
            channel = manifest.channel(installed.id) if manifest is not None else None
            if channel is not None:
                kind = channel.kind
            else:
                kind = "ncnn" if "ncnn" in str(installed.id).lower() else "pytorch"
            if kind == "ncnn":
                flags["ncnn"] = True
            elif kind == "pytorch":
                flags["torch"] = True
        for installed in getattr(status, "installed_stacks", ()) or ():
            manifest_stack = manifest.stack(installed.id) if manifest is not None else None
            provides = tuple(getattr(manifest_stack, "provides", ()) or ())
            if not provides or any("tensorrt" in str(token).lower() for token in provides):
                flags["tensorrt"] = True
        return flags

    def _sync_button_visibility(self, backends=None, status=None) -> None:
        download = self.page_handles.download
        flags = self._installed_flags(backends, status)
        pairs = (
            ("torch", "downloadTorchBtn", "uninstallTorchBtn"),
            ("ncnn", "downloadNCNNBtn", "uninstallNCNNBtn"),
            ("tensorrt", "downloadTensorRTBtn", "uninstallTensorRTBtn"),
        )
        for key, download_name, uninstall_name in pairs:
            download_btn = getattr(download, download_name, None)
            uninstall_btn = getattr(download, uninstall_name, None)
            if download_btn is not None and hasattr(download_btn, "setVisible"):
                download_btn.setVisible(not flags[key])
            if uninstall_btn is not None and hasattr(uninstall_btn, "setVisible"):
                uninstall_btn.setVisible(bool(flags[key]))

    def hideUninstallButtons(self):
        download = self.page_handles.download
        for name in (
            "uninstallTorchBtn",
            "uninstallNCNNBtn",
            "uninstallTensorRTBtn",
            "uninstallDirectMLBtn",
        ):
            button = getattr(download, name, None)
            if button is not None and hasattr(button, "setVisible"):
                button.setVisible(False)

    def showUninstallButton(self, backends):
        self._sync_button_visibility(backends, self._manager_status())
        # disable as it is not complete
        try:
            download = self.page_handles.download
            download.downloadDirectMLBtn.setEnabled(False)
            if PLATFORM != "win32":
                download.downloadDirectMLBtn.setEnabled(False)
        except Exception as exc:  # noqa: BLE001
            print(exc)

    def apply_backends(self, backends):
        """Refresh the Download page icons from a fresh backend probe - install/uninstall needs no restart."""
        self.backends = list(backends or [])
        status = self._manager_status()
        self._sync_button_visibility(self.backends, status)
        self.refresh_runtime_summary()

    # -- structured progress popup -------------------------------------------------------------

    def cancel_operation(self) -> None:
        manager = getattr(self, "manager", None)
        cancel = getattr(manager, "cancel", None)
        if callable(cancel):
            try:
                cancel()
            except Exception as exc:  # noqa: BLE001
                log(f"runtime cancel failed: {exc}")

    def _create_progress_popup(self, title_key: str):
        if getattr(self, "skip_progress_popup", False):
            return None
        factory = getattr(self, "progress_popup_factory", None)
        if callable(factory):
            return factory(i18n.tr(title_key))
        try:
            popup = DisplayCommandOutputPopup(
                command="",
                title=i18n.tr(title_key),
                blocking=False,
            )
        except Exception:  # noqa: BLE001 - headless/no-Qt stand: run without a window
            return None
        push_button = getattr(popup, "pushButton", None)
        if push_button is not None:
            try:
                push_button.clicked.disconnect()
            except Exception:
                pass
            try:
                push_button.clicked.connect(self.cancel_operation)
            except Exception:
                pass
        return popup

    def _pump_ui_events(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        try:
            app.processEvents()
        except Exception:  # noqa: BLE001 - a pump failure must never abort an install
            pass

    def _update_progress_popup(self, popup, event: RuntimeEvent) -> None:
        if popup is None:
            return
        text = format_runtime_event(event)
        status_label = getattr(popup, "statusLabel", None)
        if status_label is not None and hasattr(status_label, "setText"):
            status_label.setText(text)
        bar = getattr(popup, "progressBar", None)
        if bar is not None and hasattr(bar, "setValue"):
            if event.stage == STAGE_DONE:
                bar.setValue(100)
            elif event.stage == STAGE_DOWNLOADING and event.total_bytes > 0:
                bar.setValue(
                    max(0, min(100, int(round(event.done_bytes * 100.0 / event.total_bytes))))
                )
            elif event.stage in (
                STAGE_PREPARING,
                STAGE_INSTALLING,
                STAGE_VERIFYING,
                STAGE_FAILED,
                STAGE_CANCELLED,
            ):
                bar.setValue(0)
        console = getattr(popup, "plainTextEdit", None)
        if console is not None and hasattr(console, "append"):
            last = getattr(popup, "_rve_last_stage", None)
            if event.stage != last:
                console.append(text)
                try:
                    setattr(popup, "_rve_last_stage", event.stage)
                except Exception:
                    pass
        if not getattr(popup, "_rve_shown", False):
            show = getattr(popup, "show", None)
            if callable(show):
                try:
                    setattr(popup, "_rve_shown", True)
                except Exception:
                    pass
                try:
                    show()
                except Exception:  # noqa: BLE001 - a popup failure must not abort the install
                    pass
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def _close_progress_popup(self, popup) -> None:
        if popup is None:
            return
        try:
            setattr(popup, "_rve_last_stage", None)
        except Exception:
            pass
        close = getattr(popup, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _run_install_operation(self, title_key: str, operation) -> RuntimeAction:
        popup = self._create_progress_popup(title_key)

        def on_event(event: RuntimeEvent) -> None:
            self._update_progress_popup(popup, event)

        try:
            result = operation(on_event)
        except Exception as exc:  # noqa: BLE001 - surface a structured failure instead of a traceback
            result = RuntimeAction(
                False,
                "installation_error",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._close_progress_popup(popup)
        if not isinstance(result, RuntimeAction):
            return RuntimeAction(False, "installation_error", "runtime operation returned no result")
        return result

    # -- action results and refresh -------------------------------------------------------------

    def _refresh_after_change(self) -> None:
        refresh = getattr(self, "on_dependencies_changed", None)
        if callable(refresh):
            try:
                refresh()
            except Exception as exc:  # noqa: BLE001 - a refresh failure must not undo the completed action
                log(f"dependency refresh failed: {exc}")
        try:
            self.refresh_runtime_summary()
            self._sync_button_visibility(self.backends, self._manager_status())
        except Exception as exc:  # noqa: BLE001
            log(f"download page refresh failed: {exc}")

    def _handle_action_result(self, result: RuntimeAction, *, install: bool, action_label: str) -> bool:
        if result.ok:
            self._refresh_after_change()
            if not self.skip_info_popup:
                RegularQTPopup(i18n.tr("ui.downloads.popup_installation_complete" if install else "ui.downloads.popup_uninstall_complete"))
            return True
        detail = str(result.message or "").strip()
        if detail:
            log(
                f"runtime {action_label} failed "
                f"({result.error_kind or 'installation_error'}): {detail}"
            )
        else:
            log(f"runtime {action_label} failed ({result.error_kind or 'installation_error'})")
        RegularQTPopup(runtime_failure_text(result, install=install))
        return False

    def _no_manager_result(self, install: bool) -> bool:
        result = RuntimeAction(False, "installation_error", i18n.tr("ui.downloads.manifest_could_not_be_loaded"))
        return self._handle_action_result(
            result, install=install, action_label="install" if install else "uninstall"
        )

    def _cleanup_legacy_after_install(self, channel_id):
        """Best-effort explicit legacy cleanup after a verified managed install.

        Returns the migration result (or ``None`` when no cleanup applies or the
        migration raised).  A cleanup failure is logged and never fails the
        completed install.
        """
        manager = getattr(self, "manager", None)
        if manager is None:
            return None
        migrate = getattr(manager, "migrate_legacy_cleanup", None)
        if not callable(migrate):
            return None
        channel = str(channel_id or "").strip()
        if not channel:
            return None
        status = self._manager_status()
        if status is None:
            return None
        legacy = getattr(status, "legacy_installs", ()) or ()
        if not any(bool(getattr(item, "in_legacy_cleanup", False)) for item in legacy):
            return None
        try:
            result = migrate(channel)
        except Exception as exc:  # noqa: BLE001 - cleanup failure must not undo the install
            log(f"legacy cleanup failed: {type(exc).__name__}: {exc}")
            return None
        if not getattr(result, "ok", True):
            kind = getattr(result, "error_kind", "") or "installation_error"
            message = str(getattr(result, "message", "") or "").strip()
            detail = f"{kind}: {message}" if message else kind
            log(f"legacy cleanup failed: {detail}")
        return result

    # -- installRecommended / download entry points ---------------------------------------------

    def installRecommended(self):
        if not getattr(self, "has_enough_space", True):
            return self.download("ncnn", True)
        summary = self._compute_recommended_summary()
        if summary.channel_id is None:
            result = RuntimeAction(
                False,
                _error_kind_for_selection(summary.reason),
                summary.reason,
            )
            return self._handle_action_result(result, install=True, action_label="recommended")
        backend = "ncnn" if summary.backend == "ncnn" else "pytorch"
        return self._download_channel_backend(backend, True)

    def download(self, dep, install: bool = True, pytorch_backend: str = None):
        """Install or uninstall one runtime component ("torch"/"ncnn"/"tensorrt")."""
        dep_key = str(dep or "").strip().lower()
        if dep_key == "directml":
            RegularQTPopup(i18n.tr("ui.downloads.popup_directml_unavailable"))
            return False
        if dep_key in ("torch", "pytorch"):
            return self._download_channel_backend("pytorch", install)
        if dep_key == "ncnn":
            return self._download_channel_backend("ncnn", install)
        if dep_key == "tensorrt":
            return self._download_tensorrt(install)
        RegularQTPopup(i18n.trf("ui.downloads.popup_unknown_component", component=dep_key))
        return False

    def _download_channel_backend(self, backend: str, install: bool) -> bool:
        manager = getattr(self, "manager", None)
        if manager is None:
            return self._no_manager_result(install)
        if install:
            summary = self._compute_backend_summary(backend)
            if summary.channel_id is None:
                result = RuntimeAction(
                    False,
                    _error_kind_for_selection(summary.reason),
                    summary.reason,
                )
                return self._handle_action_result(result, install=True, action_label=backend)
            if not NetworkCheckPopup("https://pypi.org/"):
                return False
            channel_id = summary.channel_id
            result = self._run_install_operation(
                "ui.downloads.popup_installing_runtime",
                lambda on_event: manager.install_channel(channel_id, on_event=on_event),
            )
            if result.ok:
                self._cleanup_legacy_after_install(channel_id)
            return self._handle_action_result(result, install=True, action_label=backend)
        status = self._manager_status()
        installed_ids = []
        manifest = getattr(self, "manifest", None)
        if status is not None:
            for installed in getattr(status, "installed_channels", ()) or ():
                channel = manifest.channel(installed.id) if manifest is not None else None
                kind = channel.kind if channel is not None else (
                    "ncnn" if "ncnn" in str(installed.id).lower() else "pytorch"
                )
                if kind == backend:
                    installed_ids.append(installed.id)
        if not installed_ids:
            message = (
                i18n.tr("ui.downloads.popup_no_ncnn_installed")
                if backend == "ncnn"
                else i18n.tr("ui.downloads.popup_no_pytorch_installed")
            )
            result = RuntimeAction(False, "installation_error", message)
            return self._handle_action_result(result, install=False, action_label=backend)
        last = RuntimeAction(True, "", "")
        for channel_id in installed_ids:
            try:
                action = manager.uninstall_channel(channel_id)
            except Exception as exc:  # noqa: BLE001
                action = RuntimeAction(False, "installation_error", f"{type(exc).__name__}: {exc}")
            if not action.ok:
                return self._handle_action_result(action, install=False, action_label=backend)
            last = action
        return self._handle_action_result(last, install=False, action_label=backend)

    def _download_tensorrt(self, install: bool) -> bool:
        manager = getattr(self, "manager", None)
        manifest = getattr(self, "manifest", None)
        if manager is None or manifest is None:
            return self._no_manager_result(install)
        if install:
            available, reasons = available_stacks(manifest, self._current_probe())
            if not available:
                reason = "; ".join(reasons) or i18n.tr("ui.downloads.trt_no_compatible_stack")
                result = RuntimeAction(False, "unsupported_gpu", reason)
                return self._handle_action_result(result, install=True, action_label="tensorrt")
            if not NetworkCheckPopup("https://pypi.org/"):
                return False

            def operation(on_event):
                last = RuntimeAction(True, "", "")
                for stack in available:
                    action = manager.install_stack(stack.id, on_event=on_event)
                    if not action.ok:
                        return action
                    last = action
                return last

            result = self._run_install_operation("ui.downloads.popup_installing_tensorrt", operation)
            if result.ok:
                required_channel = ""
                for stack in available:
                    manifest_stack = manifest.stack(stack.id)
                    required = getattr(manifest_stack, "requires_channel", "") or getattr(
                        stack, "requires_channel", ""
                    )
                    if required:
                        required_channel = required
                        break
                self._cleanup_legacy_after_install(required_channel)
            return self._handle_action_result(result, install=True, action_label="tensorrt")
        status = self._manager_status()
        installed_ids = []
        if status is not None:
            for installed in getattr(status, "installed_stacks", ()) or ():
                installed_ids.append(installed.id)
        if not installed_ids:
            result = RuntimeAction(
                False,
                "installation_error",
                i18n.tr("ui.downloads.popup_no_tensorrt_installed"),
            )
            return self._handle_action_result(result, install=False, action_label="tensorrt")
        last = RuntimeAction(True, "", "")
        for stack_id in installed_ids:
            try:
                action = manager.uninstall_stack(stack_id)
            except Exception as exc:  # noqa: BLE001
                action = RuntimeAction(False, "installation_error", f"{type(exc).__name__}: {exc}")
            if not action.ok:
                return self._handle_action_result(action, install=False, action_label="tensorrt")
            last = action
        return self._handle_action_result(last, install=False, action_label="tensorrt")
