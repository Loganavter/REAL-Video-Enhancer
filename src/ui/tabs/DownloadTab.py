import os
from PySide6.QtWidgets import QMainWindow
from ..dialogs.QTcustom import RegularQTPopup, NetworkCheckPopup, remove_combobox_item_by_text
from ...integrations.DownloadDeps import DownloadDependencies
from ...integrations import TrtStacks
from ...constants import (
    IS_FLATPAK,
    PLATFORM,
    CWD,
    USE_LOCAL_BACKEND,
    HOME_PATH,
    CPU_ARCH,
    PYTHON_VERSION,
)
from ...models.BuiltInTorchVersions import TorchVersion
from ..system.GPUDetect import GPUDetect
from ...Util import FileHandler, log


def _short_version(version: str, parts: int = 2) -> str:
    return ".".join(str(version or "").split(".")[:parts])


def tensorrt_stack_status_text(platform: str, arch: str, python: str) -> str:
    """User-facing TensorRT stack availability for one (platform, arch, python) context."""
    available = TrtStacks.available_stacks(platform, arch, python)
    if not available:
        return f"TensorRT is unavailable on this system: {TrtStacks.availability_error(platform, arch, python)}"
    parts = []
    for flavor in available:
        support = TrtStacks.support_for(flavor, platform, arch, python)
        if flavor == TrtStacks.STACK_RTX:
            label = f"TensorRT-RTX {_short_version(TrtStacks.TENSORRT_RTX_VERSION, 3)}"
        else:
            label = f"standard TensorRT {_short_version(TrtStacks.TENSORRT_VERSION)}"
        detail = support.status
        reason = support.note or support.reason
        if reason:
            detail += f" - {reason}"
        parts.append(f"{label}: {detail}")
    return "TensorRT stacks: " + "; ".join(parts)


class DownloadTab:
    def __init__(
        self,
        parent: QMainWindow,
        backends: list,
        skip_info_popup: bool = False,
        on_dependencies_changed=None,
    ):
        self.parent = parent
        #: The typed page surface (`window.page_handles`); the window no longer copies page widgets onto itself.
        self.page_handles = parent.page_handles
        self.torch_versions:list[TorchVersion] = [version for version in TorchVersion.__subclasses__()]
        self.downloadDeps = DownloadDependencies()
        self.backends = backends
        self.skip_info_popup = skip_info_popup
        self.on_dependencies_changed = on_dependencies_changed

        self.has_enough_space = True
        if IS_FLATPAK:
            minimum_space_required = 7
        else:
            minimum_space_required = 15
        self.page_handles.download.low_storage_label.setVisible(False)
        if FileHandler.getFreeSpace() < minimum_space_required:
            self.page_handles.download.downloadTorchBtn.setEnabled(False)
            self.page_handles.download.downloadTensorRTBtn.setEnabled(False)
            self.page_handles.download.low_storage_label.setVisible(True)
            self.has_enough_space = False
        # disable as it is not complete
        try:
            self.page_handles.download.downloadDirectMLBtn.setEnabled(False)
            if PLATFORM != "win32":
                self.page_handles.download.downloadDirectMLBtn.setEnabled(False)
        except Exception as e:
            print(e)


        # set this all to not visible, as scrapping the idea for now.
        if PLATFORM != "linux":
            remove_combobox_item_by_text(self.page_handles.download.pytorch_backend, "ROCm")
        else:
            if CPU_ARCH == "arm64":
                remove_combobox_item_by_text(self.page_handles.download.pytorch_backend, "XPU")
                remove_combobox_item_by_text(self.page_handles.download.pytorch_backend, "ROCm")
        if IS_FLATPAK:
            remove_combobox_item_by_text(self.page_handles.download.pytorch_backend, "XPU")
            remove_combobox_item_by_text(self.page_handles.download.pytorch_backend, "ROCm")
        if PLATFORM == "darwin":
            if CPU_ARCH == "arm64":
                self.page_handles.download.pytorch_backend.clear()
                self.page_handles.download.pytorch_backend.addItems(
                    ["MPS (Apple Silicon)"]
                )
                # force 2.9.0 as it should include support for uint16
                self.page_handles.download.pytorch_version.setEnabled(False)

                self.page_handles.download.pytorch_backend.setCurrentText("MPS (Apple Silicon)")
                self.page_handles.download.pytorch_backend.setEnabled(False)
                
                self.page_handles.download.downloadTorchBtn.setEnabled(True)
            self.page_handles.download.downloadTensorRTBtn.setEnabled(False)
        if IS_FLATPAK or USE_LOCAL_BACKEND:
            self.page_handles.download.uninstallAppBtn.setDisabled(True)
        else:
            self.page_handles.download.uninstallAppBtn.clicked.connect(self.uninstallApp)

        self.page_handles.download.ApplicationUpdateContainer.setVisible(False)
        self._apply_tensorrt_stack_availability()
        self.QButtonConnect()

    def _apply_tensorrt_stack_availability(self):
        """Show current-system stack availability and disable TensorRT download where unsupported."""
        download = self.page_handles.download
        button = getattr(download, "downloadTensorRTBtn", None)
        if button is None:
            return
        status = tensorrt_stack_status_text(PLATFORM, CPU_ARCH, PYTHON_VERSION)
        if hasattr(button, "setToolTip"):
            button.setToolTip(status)
        label = getattr(download, "label_8", None)
        if label is not None and hasattr(label, "setToolTip"):
            label.setToolTip(status)
        if not TrtStacks.available_stacks(PLATFORM, CPU_ARCH, PYTHON_VERSION):
            if hasattr(button, "setEnabled"):
                button.setEnabled(False)
    
    
    def QButtonConnect(self):
        self.page_handles.download.downloadNCNNBtn.clicked.connect(lambda: self.download("ncnn", True))
        self.page_handles.download.downloadTorchBtn.clicked.connect(
            lambda: self.download("torch", True)
        )
        self.page_handles.download.downloadTensorRTBtn.clicked.connect(
            lambda: self.download("tensorrt", True)
        )
        self.page_handles.download.downloadDirectMLBtn.clicked.connect(
            lambda: self.download("directml", True)
        )
        self.page_handles.download.downloadRecommendedBtn.clicked.connect(
            self.installRecommended
        )
        
        self.page_handles.download.uninstallNCNNBtn.clicked.connect(
            lambda: self.download("ncnn", False)
        )
        self.page_handles.download.uninstallTorchBtn.clicked.connect(
            lambda: self.download("torch", False)
        )
        self.page_handles.download.uninstallTensorRTBtn.clicked.connect(
            lambda: self.download("tensorrt", False)
        )
        self.page_handles.download.uninstallDirectMLBtn.clicked.connect(
            lambda: self.download("directml", False)
        )
        # The custom-model import row is not this page's any more: it lives in the upscale card and is connected by the
        # General page's glue (`src/ui/tabs/ProcessTab.py::_importCustomModel`), which also refreshes the model lists.
        self.page_handles.download.pytorch_version.addItems(
            [version.torch_version for version in self.torch_versions]
        )

    def uninstallApp(self):
        from src.ui.dialogs.toolkit_dialogs import confirm

        if confirm(self.parent, "Are you sure you want to uninstall?"):
            os.chdir(HOME_PATH) # fix for windows, as you cant delete a directory in use.
            FileHandler().removeFolder(CWD)
            os._exit(0)
        

        
    def hideUninstallButtons(self):
        self.page_handles.download.uninstallTorchBtn.setVisible(False)
        self.page_handles.download.uninstallNCNNBtn.setVisible(False)
        self.page_handles.download.uninstallTensorRTBtn.setVisible(False)
        self.page_handles.download.uninstallDirectMLBtn.setVisible(False)

    def showUninstallButton(self, backends):
        if "pytorch (cuda)" in backends:
            self.page_handles.download.downloadTorchBtn.setVisible(False)
            self.page_handles.download.uninstallTorchBtn.setVisible(True)
        if "pytorch (rocm)" in backends:
            self.page_handles.download.downloadTorchBtn.setVisible(False)
            self.page_handles.download.uninstallTorchBtn.setVisible(True)
        if "pytorch (xpu)" in backends:
            self.page_handles.download.downloadTorchBtn.setVisible(False)
            self.page_handles.download.uninstallTorchBtn.setVisible(True)
        if "pytorch (mps)" in backends:
            self.page_handles.download.downloadTorchBtn.setVisible(False)
            self.page_handles.download.uninstallTorchBtn.setVisible(True)
        if "ncnn" in backends:
            self.page_handles.download.downloadNCNNBtn.setVisible(False)
            self.page_handles.download.uninstallNCNNBtn.setVisible(True)
        if "tensorrt" in backends:
            self.page_handles.download.downloadTensorRTBtn.setVisible(False)
            self.page_handles.download.uninstallTensorRTBtn.setVisible(True)

        # disable as it is not complete
        try:
            self.page_handles.download.downloadDirectMLBtn.setEnabled(False)
            if PLATFORM != "win32":
                self.page_handles.download.downloadDirectMLBtn.setEnabled(False)
        except Exception as e:
            print(e)

    def apply_backends(self, backends):
        """Refresh the Download page icons from a fresh backend probe - install/uninstall needs no restart."""
        self.backends = list(backends)
        download = self.page_handles.download
        for name in ("downloadNCNNBtn", "downloadTorchBtn", "downloadTensorRTBtn"):
            button = getattr(download, name, None)
            if button is not None:
                button.setVisible(True)
        self.hideUninstallButtons()
        self.showUninstallButton(self.backends)

    def installRecommended(self):
        pytorch_backend = GPUDetect().getPyTorchFeatures()
        if pytorch_backend and self.has_enough_space:
            self.download("torch", install=True, pytorch_backend=pytorch_backend)
        elif PLATFORM == 'darwin' and CPU_ARCH == "arm64" and self.has_enough_space:
            self.download("torch", install=True, pytorch_backend="mps")
        else:
            self.download("ncnn")

    def download(self, dep, install: bool = True, pytorch_backend:str = None):
        """
        Downloads the specified dependency.
        Parameters:
        - dep (str): The name of the dependency to download.
        Returns:
        - None
        """
        pytorch_ver:TorchVersion|None = None
        current_pytorch_version = self.page_handles.download.pytorch_version.currentText().split()[0]
        current_pytorch_backend = self.page_handles.download.pytorch_backend.currentText().split()[0].lower() if not pytorch_backend else pytorch_backend
        for version in self.torch_versions:
            if version.torch_version == current_pytorch_version:
                pytorch_ver = version
                torchvision_ver = version.torchvision_version

        if not pytorch_ver:
            RegularQTPopup(
                "Please select a valid PyTorch version from the dropdown."
            )
            return
        is_tensorrt = dep.lower() == "tensorrt"
        if is_tensorrt and install:
            available = TrtStacks.available_stacks(PLATFORM, CPU_ARCH, PYTHON_VERSION)
            if not available:
                RegularQTPopup(TrtStacks.availability_error(PLATFORM, CPU_ARCH, PYTHON_VERSION))
                return
        if is_tensorrt:
            # Both TensorRT stacks share torch 2.15.0+cu132 regardless of the dropdown's older CUDA selection.
            pytorch_backend = TrtStacks.TORCH_CUDA_SUFFIX
        elif current_pytorch_backend == "cuda":
            pytorch_backend = pytorch_ver.cuda_version
        elif current_pytorch_backend == "rocm":
            pytorch_backend = pytorch_ver.rocm_version
        elif current_pytorch_backend == "xpu":
            pytorch_backend = pytorch_ver.xpu_version
        elif current_pytorch_backend == "mps":
            pytorch_backend = pytorch_ver.mps_version
        
        
        if not install or NetworkCheckPopup("https://pypi.org/"):
            return_code = self.downloadDeps.downloadPythonDeps(dep, pytorch_ver.torch_version, torchvision_ver, pytorch_backend.lower(), install)
            if return_code == 0:
                refresh = getattr(self, "on_dependencies_changed", None)
                if callable(refresh):
                    try:
                        refresh()
                    except Exception as exc:  # noqa: BLE001 - a refresh failure must not undo the completed action
                        log(f"dependency refresh failed: {exc}")
                if not self.skip_info_popup:
                    if install:
                        RegularQTPopup("Installation Complete")
                    else:
                        RegularQTPopup("Uninstall Complete")
            elif return_code != 0:
                detail = str(getattr(self.downloadDeps, "last_error", "") or "").strip()
                if detail:
                    if len(detail) > 240:
                        detail = detail[:237] + "..."
                    message = f"Download Failed!\n{detail}" if install else f"Uninstall Failed!\n{detail}"
                    RegularQTPopup(message)
                elif install:
                    RegularQTPopup("Download Failed!\nPlease check logs for more info.")
                else:
                    RegularQTPopup("Uninstall Failed!\nPlease check logs for more info.")
