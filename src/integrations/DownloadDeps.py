from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from . import TrtStacks
from ..constants import (
    PLATFORM,
    PYTHON_DIRECTORY,
    PYTHON_EXECUTABLE_PATH,
    PYTHON_VERSION,
    FFMPEG_PATH,
    FFPROBE_PATH,
    BACKEND_PATH,
    TEMP_DOWNLOAD_PATH,
    CWD,
    CPU_ARCH,
    USE_LOCAL_BACKEND,
    IS_STEAM
)
from ..version import version, backend_dev_version
from ..Util import (
    FileHandler,
    log,
    extractTarGZ,
    removeFolder,
    subprocess_popen_without_terminal
)
from ..ui.dialogs.QTcustom import (
    DownloadProgressPopup,
    DisplayCommandOutputPopup,
    RegularQTPopup,
    needs_network_else_exit,
)
import os
import shutil
import subprocess
import tarfile
import zipfile


@dataclass
class Dependency(ABC):
    updatable: bool
    download_path:str
    installed_path:str

    def __init__(self):
        FileHandler.createDirectory(os.path.dirname(self.download_path))

    @abstractmethod
    def get_download_link(self) -> str: ...
        
    @abstractmethod
    def download(self) -> None: ...

    def download_job(self):
        """``(title, link, download_path, finish)`` for the batched first-run window, or ``None``."""
        return None

    def is_installed(self) -> bool:
        """Whether this dependency's installed artifact is already present on disk."""
        return bool(self.installed_path) and os.path.exists(str(self.installed_path))

    def get_if_update_available(self) -> bool: ...
    def update_if_updates_available(self) -> None: ...

class Backend(Dependency):
    updatable: bool = True
    is_update_available: bool = False
    download_path = os.path.join(CWD, "backend.tar.gz")
    installed_path = BACKEND_PATH

    def is_installed(self) -> bool:
        return USE_LOCAL_BACKEND or os.path.isfile(os.path.join(BACKEND_PATH, "rve-backend.py"))

    def get_download_link(self) -> str:
        backend_url = f"https://github.com/TNTwise/REAL-Video-Enhancer/releases/download/RVE-{version}/backend-v{version}.tar.gz"
        return backend_url
    
    def download(self):
        if USE_LOCAL_BACKEND:
            return
        needs_network_else_exit()
        download_link = self.get_download_link()
        DownloadProgressPopup(link=download_link, downloadLocation=self.download_path, title="Downloading Backend")
        extractTarGZ(self.download_path)

    def download_job(self):
        if USE_LOCAL_BACKEND:
            return None
        needs_network_else_exit()
        path = self.download_path
        return ("Downloading Backend", self.get_download_link(), path, lambda: extractTarGZ(path))
    
    def get_if_update_available(self) -> bool:
        try:
            process = subprocess_popen_without_terminal(
                [PYTHON_EXECUTABLE_PATH, os.path.join(BACKEND_PATH, "rve-backend.py"), "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
                )
            stdout, stderr = process.communicate()
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, process.args, stdout, stderr)
            output = stdout.strip() # this extracts the version number from the output
            log(f"\nBackend Version: {output}\n")
            update_available = not output == backend_dev_version
            self.is_update_available = update_available
            return update_available
        except subprocess.CalledProcessError as e: # if the backend is not found
            log("Backend not found, downloading..." + str(e))
            self.download()
            self.is_update_available = False
            return False
    
    def update_if_updates_available(self) -> None:
        if self.is_update_available:
            needs_network_else_exit()
            FileHandler.removeFolder(BACKEND_PATH) # remove the old backend directory
            self.download()


class Python(Dependency):
    download_path = os.path.join(CWD, "python", "python.tar.gz")
    installed_path = PYTHON_DIRECTORY
    is_update_available: bool

    def is_installed(self) -> bool:
        return os.path.isfile(PYTHON_EXECUTABLE_PATH)

    def get_download_link(self) -> str:
        link = f"https://github.com/TNTwise/REAL-Video-Enhancer-models/releases/download/models/cpython-{PYTHON_VERSION}+20250317-"
       
        match PLATFORM:
            case "linux":
                link += "x86_64-unknown-linux-gnu-install_only.tar.gz" if CPU_ARCH == "x86_64" else "aarch64-unknown-linux-gnu-install_only.tar.gz"
            case "win32":
                link += "x86_64-pc-windows-msvc-install_only.tar.gz"
            case "darwin":
                link += "x86_64-apple-darwin-install_only.tar.gz" if CPU_ARCH == "x86_64" else "aarch64-apple-darwin-install_only.tar.gz"

        return link

    def download(self):
        needs_network_else_exit()
        download_link = self.get_download_link()
        FileHandler.createDirectory(os.path.dirname(self.download_path))
        DownloadProgressPopup(link = download_link, downloadLocation=self.download_path, title = f"Downloading Python {PYTHON_VERSION}")
        extractTarGZ(self.download_path)

    def download_job(self):
        needs_network_else_exit()
        path = self.download_path
        return (
            f"Downloading Python {PYTHON_VERSION}",
            self.get_download_link(),
            path,
            lambda: extractTarGZ(path),
        )
    
    def get_version(self):
        return subprocess.run([PYTHON_EXECUTABLE_PATH, "--version"], check=True, capture_output=True, text=True).stdout.strip().split(" ")[1] # this extracts the version number from the output
    
    def get_if_update_available(self) -> bool:
        try:
            output = self.get_version()
        except subprocess.CalledProcessError: # if python is not found
            self.download()
            return False
        
        is_update = not output == PYTHON_VERSION

        if is_update:
            from ..ui.dialogs.toolkit_dialogs import confirm

            if confirm(
                None,
                "The installed version of Python is older than the current version of RVE. Update?",
                title="Update Python?",
            ):
                self.is_update_available = True
                print("Updating Python")
            else:
                is_update = False
        self.is_update_available = is_update
        return self.is_update_available

    def update_if_updates_available(self) -> None:

        if self.is_update_available:
            removeFolder(PYTHON_DIRECTORY)
            self.download()

class FFMpeg(Dependency):
    download_path = os.path.join(CWD, "ffmpeg")
    installed_path = FFMPEG_PATH

    def get_download_link(self) -> str:
        link = "https://github.com/TNTwise/real-video-enhancer-models/releases/download/models/"
        match PLATFORM:
            case "linux":
                link += "ffmpeg" if CPU_ARCH == "x86_64" else "ffmpeg-linux-arm64"
            case "win32":
                link += "ffmpeg.exe" if CPU_ARCH == "x86_64" else "ffmpeg-windows-arm64.exe"
            case "darwin":
                link += "ffmpeg-macos-bin" if CPU_ARCH == "x86_64" else "ffmpeg-macos-arm"
        return link

    def download(self):
        
        needs_network_else_exit()

        download_link = self.get_download_link()
        DownloadProgressPopup(link=download_link, downloadLocation=self.download_path, title="Downloading FFMpeg")
        FileHandler.createDirectory(os.path.dirname(self.installed_path))
        FileHandler.moveFile(self.download_path, self.installed_path)
        FileHandler.makeExecutable(self.installed_path)

    def download_job(self):
        needs_network_else_exit()
        path = self.download_path

        def finish():
            FileHandler.createDirectory(os.path.dirname(self.installed_path))
            FileHandler.moveFile(self.download_path, self.installed_path)
            FileHandler.makeExecutable(self.installed_path)

        return ("Downloading FFMpeg", self.get_download_link(), path, finish)


#: The ffprobe archives per (platform, normalised architecture). Every supported RVE target is pinned here;
#: an unknown pair is a refusal, never a guessed URL.
FFPROBE_DOWNLOAD_URLS = {
    ("linux", "x86_64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
    ("linux", "arm64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz",
    ("win32", "x86_64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
    ("win32", "arm64"): "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-winarm64-gpl.zip",
    ("darwin", "x86_64"): "https://evermeet.cx/ffmpeg/ffprobe-7.1.zip",
    ("darwin", "arm64"): "https://evermeet.cx/ffmpeg/ffprobe-7.1.zip",
}

_FFPROBE_MEMBER_NAMES = frozenset({"ffprobe", "ffprobe.exe"})


def normalize_cpu_arch(arch) -> str:
    """`x86_64`/`amd64` -> `x86_64`; `arm64`/`aarch64` -> `arm64`; unknown -> `""`."""
    text = str(arch or "").strip().lower()
    if text in ("x86_64", "amd64"):
        return "x86_64"
    if text in ("arm64", "aarch64"):
        return "arm64"
    return ""


def ffprobe_download_url(platform_name: str, arch) -> str:
    """The ffprobe archive URL for one platform/architecture pair; raises ValueError when unsupported."""
    key = (str(platform_name or "").strip().lower(), normalize_cpu_arch(arch))
    url = FFPROBE_DOWNLOAD_URLS.get(key)
    if url is None:
        raise ValueError(
            f"no ffprobe download is available for platform {platform_name!r} and architecture {arch!r}"
        )
    return url


def extract_ffprobe_from_archive(archive_path: str, installed_path: str) -> str:
    """Extract ONLY the ffprobe member from a zip or tar.xz archive into `installed_path`, then remove the archive.

    The archive is detected by content (`zipfile.is_zipfile`, else `tarfile.open(..., "r:*")`), so the
    download file needs no suffix. Members are matched by basename exactly `ffprobe`/`ffprobe.exe`
    (case-insensitive); ffmpeg, ffplay and every other member are ignored. A missing ffprobe member
    raises ValueError with the archive path.
    """
    archive_path = os.fspath(archive_path)
    installed_path = os.fspath(installed_path)
    if not os.path.isfile(archive_path):
        raise FileNotFoundError(f"ffprobe archive not found: {archive_path}")
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            member = next(
                (
                    info for info in archive.infolist()
                    if not info.is_dir()
                    and os.path.basename(info.filename.replace("\\", "/")).lower() in _FFPROBE_MEMBER_NAMES
                ),
                None,
            )
            if member is None:
                raise ValueError(f"no ffprobe binary inside the archive: {archive_path}")
            with archive.open(member) as source, open(installed_path, "wb") as target:
                shutil.copyfileobj(source, target)
    else:
        with tarfile.open(archive_path, "r:*") as archive:
            member = next(
                (
                    item for item in archive.getmembers()
                    if item.isfile()
                    and os.path.basename(item.name.replace("\\", "/")).lower() in _FFPROBE_MEMBER_NAMES
                ),
                None,
            )
            if member is None:
                raise ValueError(f"no ffprobe binary inside the archive: {archive_path}")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"no ffprobe binary inside the archive: {archive_path}")
            with source, open(installed_path, "wb") as target:
                shutil.copyfileobj(source, target)
    if os.path.isfile(archive_path):
        os.remove(archive_path)
    return installed_path


class FFProbe(Dependency):
    download_path = os.path.join(CWD, "ffprobe_archive")
    installed_path = FFPROBE_PATH

    def get_download_link(self) -> str:
        return ffprobe_download_url(PLATFORM, CPU_ARCH)

    def download(self):
        download_link = self.get_download_link()
        needs_network_else_exit()
        FileHandler.createDirectory(os.path.dirname(self.installed_path))
        DownloadProgressPopup(
            link=download_link,
            downloadLocation=self.download_path,
            title="Downloading FFProbe",
        )
        extract_ffprobe_from_archive(self.download_path, self.installed_path)
        if PLATFORM != "win32":
            FileHandler.makeExecutable(self.installed_path)

    def download_job(self):
        download_link = self.get_download_link()
        needs_network_else_exit()
        path = self.download_path

        def finish():
            FileHandler.createDirectory(os.path.dirname(self.installed_path))
            extract_ffprobe_from_archive(self.download_path, self.installed_path)
            if PLATFORM != "win32":
                FileHandler.makeExecutable(self.installed_path)

        return ("Downloading FFProbe", download_link, path, finish)


class VCRedList(Dependency):
    updatable = False
    download_path = os.path.join(CWD, "bin", "VC_redist.x64.exe")
    installed_path = download_path

    def get_download_link(self) -> str:
        return "https://aka.ms/vs/17/release/vc_redist.x64.exe"

    def download_job(self):
        if PLATFORM != "win32":
            return None
        needs_network_else_exit()

        def finish():
            # Use ShellExecute to properly handle admin elevation
            import ctypes
            try:
                result = ctypes.windll.shell32.ShellExecuteW(
                    None,                          # hwnd
                    "runas",                       # operation (runas = run as admin)
                    self.download_path,            # file
                    "/install /norestart /quiet",         # parameters
                    None,                          # directory
                    1                              # show command (1 = normal window)
                )
                if result <= 32:  # Error codes are <= 32
                    log("Failed to launch VCRedist installer. Please run it manually.")
            except Exception as e:
                log(f"Error launching VCRedist installer: {str(e)}")

        return ("Downloading VCRedist", self.get_download_link(), self.download_path, finish)
    
    def download(self):
        if PLATFORM == 'win32':
            needs_network_else_exit()

            download_link = self.get_download_link()
            DownloadProgressPopup(link=download_link, downloadLocation=self.download_path, title="Downloading VCRedist")
            
            # Use ShellExecute to properly handle admin elevation
            import ctypes
            try:
                result = ctypes.windll.shell32.ShellExecuteW(
                    None,                          # hwnd
                    "runas",                       # operation (runas = run as admin)
                    self.download_path,            # file
                    "/install /norestart /quiet",         # parameters
                    None,                          # directory
                    1                              # show command (1 = normal window)
                )
                if result <= 32:  # Error codes are <= 32
                    RegularQTPopup(
                        "Failed to launch VCRedist installer. Please run it manually."
                    )
            except Exception as e:
                RegularQTPopup(
                    f"Error launching VCRedist installer: {str(e)}\nThe installer will now close."
                )


CUPY_CUDA_PACKAGE = "cupy-cuda12x==13.3.0"

#: PyTorch's Linux wheels declare their Triton dependency themselves (`triton==3.5.0` for torch 2.9.0,
#: `triton~=3.9.0` for 2.15.0), so `pip install torch` brings it on Linux. Its Windows wheels declare no
#: Triton at all: upstream Triton has no Windows wheel, and Windows builds live in the separate
#: `triton-windows` PyPI distribution. The Fast (int8) preset's body imports Triton
#: (`backend/src/pytorch/compact/int8_kernels.py`), so without this package the Windows backend fails
#: the int8 probe with "No module named 'triton'" and silently falls back to the fp16 engine.
#: One pin per PyTorch minor, matching the triton-windows compatibility table (PyTorch 2.6 -> Triton 3.2,
#: 2.8 -> 3.4, 2.9 -> 3.5, 2.15 -> 3.9).
WINDOWS_TRITON_PACKAGES = {
    "2.6": "triton-windows==3.2.0.post21",
    "2.8": "triton-windows==3.4.0.post21",
    "2.9": "triton-windows==3.5.1.post24",
    "2.15": "triton-windows==3.9.0.post30",
}


def _windows_triton_package(torch_version: Optional[str]) -> Optional[str]:
    """The `triton-windows` pin for a PyTorch version's minor line, or None when unmapped."""
    parts = str(torch_version or "").strip().split(".")
    minor = ".".join(parts[:2])
    return WINDOWS_TRITON_PACKAGES.get(minor)


def _wheel_suffix(torch_backend: Optional[str]) -> str:
    text = str(torch_backend or "").strip().lower()
    if not text:
        return ""
    return text if text[0] in "+-" else "+" + text


def _is_cuda_backend(torch_backend: Optional[str]) -> bool:
    return _wheel_suffix(torch_backend).startswith("+cu")


class DownloadDependencies:
    """
    Downloads platform specific dependencies python and ffmpeg to their respective locations and creates the directories

    """
    def __init__(self, use_torch_nightly:bool = False):
        self.use_torch_nightly = use_torch_nightly
        self.last_error = ""

    def _prepare_pip_environment(self) -> Optional[str]:
        if PLATFORM == "linux" and IS_STEAM:
            # Define the list of environment variables known to conflict with Steam/Linux Runtime
            conflict_vars = [
                'LD_LIBRARY_PATH',
                'STEAM_RUNTIME',
                'SYSTEM_LD_LIBRARY_PATH',
                'PRESSURE_VESSEL_RUNTIME',
                'PRESSURE_VESSEL_RUNTIME_BASE',
                'CUDA_PATH', # Might conflict with GPU-aware packages
            ]

            log("Cleaning up conflicting Steam environment variables...")

            for var in conflict_vars:
                if var in os.environ:
                    log(f"Unsetting {var}: {os.environ[var]}")
                    del os.environ[var] # This removes the variable for the current process
        orig_temp = os.environ.get("TMPDIR")
        os.environ["TMPDIR"] = TEMP_DOWNLOAD_PATH
        return orig_temp

    @staticmethod
    def _restore_pip_environment(orig_temp: Optional[str]) -> None:
        if orig_temp is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = str(orig_temp)

    def _run_pip_command(
        self,
        command: list,
        total_deps: int,
        *,
        title: str = "Download Dependencies",
        purge_cache: bool = True,
    ) -> int:
        log("Downloading Deps: " + str(command))
        log("Total Dependencies: " + str(total_deps))

        popup = DisplayCommandOutputPopup(
            command=command,
            title=title,
            progressBarLength=total_deps,
        )
        return_code = popup.get_return_code()
        output = getattr(popup, "totalCommandOutput", "") or ""
        if return_code != 0 and "DO NOT MATCH THE HASHES" in output:
            # pip validated the wheel against the index hash and refused it: a corrupted transfer.
            # Retry once with a fresh download; pip's cache already dropped the bad file.
            log("pip reported a wheel hash mismatch (corrupt download); retrying once")
            popup = DisplayCommandOutputPopup(
                command=command,
                title=title,
                progressBarLength=total_deps,
            )
            return_code = popup.get_return_code()
            output = getattr(popup, "totalCommandOutput", "") or output
        self.last_error = ""
        if return_code:
            summary = getattr(popup, "failure_summary", None)
            if callable(summary):
                self.last_error = summary()

        if purge_cache:
            # Housekeeping only - never a second modal window after the install window. Old code opened a
            # "Purging Cache" dialog (and in pip's no-cache environment it just printed an ERROR line).
            purge_command = [
                PYTHON_EXECUTABLE_PATH,
                "-m",
                "pip",
                "cache",
                "purge",
            ]
            try:
                subprocess.run(purge_command, capture_output=True, text=True)
            except OSError:
                pass
        return return_code

    @staticmethod
    def _run_quiet_command(command: list, *, label: str = "Running") -> int:
        """Run a non-interactive command (vendor-root removal, legacy pip cleanup, small pip step) silently.

        These used to each open a modal ``DisplayCommandOutputPopup`` - uninstalling TensorRT alone flashed
        three "Download Dependencies" windows for immediate rmtree/pip commands. Only failures reach the
        user now (the final Uninstall Failed popup points at the log).
        """
        log(f"{label}: {command}")
        try:
            result = subprocess.run(command, capture_output=True, text=True)
        except OSError as exc:
            log(f"{label} failed to start: {exc}")
            return 1
        output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
        if output:
            log(output)
        return int(result.returncode)

    def _run_pip_quiet(self, command: list) -> int:
        return self._run_quiet_command(command, label="Downloading Deps")

    def pip(
        self,
        deps: list,
        install: bool = True,
        *,
        quiet: bool = False,
        no_deps: bool = False,
    ):  # going to have to make this into a qt module pop up
        command = [
            PYTHON_EXECUTABLE_PATH,
            "-m",
            "pip",
            "install" if install else "uninstall",
        ]
        if install:
            command += [
                "--no-warn-script-location",
                "--isolated",
                "--progress-bar",
                "raw",
                "--extra-index-url",
                "https://download.pytorch.org/whl/test/", 
                "--extra-index-url",
                "https://download.pytorch.org/whl/", # search this first, needs to be last in the list 
                "--trusted-host",
                "download.pytorch.org",
            ]
            if no_deps:
                command += ["--no-deps"]
        else:
            command += ["-y"]
        command += deps
        # totalDeps = self.get_total_dependencies(deps)
        totalDeps = len(deps)
        origTemp = self._prepare_pip_environment()
        try:
            if quiet:
                return self._run_pip_quiet(command)
            return self._run_pip_command(
                command,
                totalDeps,
                title="Download Dependencies" if install else "Removing Dependencies",
                purge_cache=install,
            )
        finally:
            self._restore_pip_environment(origTemp)

    def getPlatformIndependentDeps(self):
        platformIndependentdeps = [
            "testresources==2.0.1",
            "requests==2.32.3",
            "opencv-python-headless==4.11.0.86",
            "pypresence==4.3.0",
            "scenedetect==0.6.5.2",
            "numpy==2.2.2",
            "sympy",
            "tqdm==4.67.1",
            "typing_extensions==4.16.0",
            "packaging==24.2",
            "mpmath==1.3.0",
            "pillow==11.1.0",
        ]
        return platformIndependentdeps

    def _shared_torch_deps(self, torch_version: str, torch_backend: Optional[str]) -> list:
        suffix = _wheel_suffix(torch_backend)
        deps = [
            f"torch=={torch_version}{suffix}",
            "safetensors==0.5.3",
            "einops==0.8.1",
        ]
        # The old condition checked `"cu" in backend`, but callers pass "torch"/"tensorrt" there, so it
        # was always false. The CUDA suffix lives in torch_backend.
        if _is_cuda_backend(suffix):
            deps.append(CUPY_CUDA_PACKAGE)
            if PLATFORM == "win32":
                triton = _windows_triton_package(torch_version)
                if triton:
                    deps.append(triton)
                else:
                    log(f"triton-windows: no pinned wheel for PyTorch {torch_version}; "
                        "the Fast (int8) preset needs Triton")
        return deps

    def _install_shared_torch_for_tensorrt(self) -> int:
        """Install the one shared torch 2.15.0+cu132 environment both stacks run against."""
        deps = self.getPlatformIndependentDeps()
        deps += self._shared_torch_deps(TrtStacks.TORCH_VERSION, TrtStacks.TORCH_CUDA_SUFFIX)
        deps += list(TrtStacks.SHARED_TENSORRT_DEPS)
        return_code = self.pip(deps, True)
        if return_code != 0:
            return return_code
        torchvision = f"torchvision=={TrtStacks.TORCHVISION_VERSION}{TrtStacks.TORCH_CUDA_SUFFIX}"
        return self.pip(["--no-deps", torchvision], True)

    def _tensorrt_stacks_for_install(self) -> tuple[str, ...]:
        available = TrtStacks.available_stacks(PLATFORM, CPU_ARCH, PYTHON_VERSION)
        for flavor in TrtStacks.STACK_IDS:
            support = TrtStacks.support_for(flavor, PLATFORM, CPU_ARCH, PYTHON_VERSION)
            if not support.available:
                log(TrtStacks.stack_refusal_message(flavor, PLATFORM, CPU_ARCH, PYTHON_VERSION))
            elif support.note:
                log(f"TensorRT {flavor} stack: {support.note}")
            if support.available:
                log(f"TensorRT {flavor} stack: {TrtStacks.driver_advisory(flavor)}")
        if not available:
            log(TrtStacks.availability_error(PLATFORM, CPU_ARCH, PYTHON_VERSION))
        return available

    def _download_tensorrt(self, install: bool) -> int:
        if not install:
            # Removing a stack removes ONLY its vendor root and the legacy site-packages install:
            # shared torch/safetensors/einops stay. Both stack roots are removed so neither is left orphaned.
            for flavor in TrtStacks.STACK_IDS:
                argv = TrtStacks.uninstall_argv(flavor, PYTHON_EXECUTABLE_PATH, CWD)
                orig_temp = self._prepare_pip_environment()
                try:
                    return_code = self._run_quiet_command(
                        argv, label="Removing TensorRT vendor root"
                    )
                finally:
                    self._restore_pip_environment(orig_temp)
                if return_code != 0:
                    return return_code
            # Upgraded installs kept TensorRT directly in the interpreter's site-packages; the backend
            # still finds it when no vendor root exists (log: "using already-installed TensorRT runtime
            # (no vendor root installed)"). Removing only vendor roots left TensorRT installed.
            legacy = list(TrtStacks.LEGACY_SITE_PACKAGES)
            if legacy:
                argv = [PYTHON_EXECUTABLE_PATH, "-m", "pip", "uninstall", "-q", "-y", *legacy]
                orig_temp = self._prepare_pip_environment()
                try:
                    return_code = self._run_quiet_command(
                        argv, label="Removing legacy TensorRT"
                    )
                finally:
                    self._restore_pip_environment(orig_temp)
                if return_code != 0:
                    return return_code
            return 0

        available = self._tensorrt_stacks_for_install()
        if not available:
            return 1
        return_code = self._install_shared_torch_for_tensorrt()
        if return_code != 0:
            return return_code
        for flavor in available:
            argv = TrtStacks.install_argv(flavor, PYTHON_EXECUTABLE_PATH, CWD)
            total = len(TrtStacks.get_stack(flavor).packages)
            orig_temp = self._prepare_pip_environment()
            try:
                return_code = self._run_pip_command(argv, total)
            finally:
                self._restore_pip_environment(orig_temp)
            if return_code != 0:
                return return_code
        return 0

    def downloadPythonDeps(self, backend, torch_version: Optional[str] = "2.15.0", torchvision_version: Optional[str] = "0.29.1", torch_backend: Optional[str] = "+cu132", install: bool = True):
        deps = []
        log("Downloading Python Deps for " + backend)
        log("Torch Version: " + str(torch_version))
        log("Torch Backend: " + str(torch_backend))
        log("Torchvision Version: " + str(torchvision_version))

        if install: # dont uninstall platform independent deps
            deps = self.getPlatformIndependentDeps()

        return_codes = []
        match backend:
            case "ncnn":
                ncnn_packages = [
                    "rife-ncnn-vulkan-python-tntwise==1.4.5",
                    "upscale_ncnn_py==1.2.0",
                    "ncnn==1.0.20250916",
                ]
                if install:
                    deps += ncnn_packages
                    # `upscale_ncnn_py` and `ncnn` declare `opencv-python`, which overwrites the platform's
                    # `opencv-python-headless` cv2 with a second OpenCV build (measured 2026-12-22: cv2 5.1
                    # replaced 4.11 headless). The platform-independent list already provides cv2 (headless),
                    # numpy and pillow, so resolve nothing extra here.
                    return_code = self.pip(deps, True, no_deps=True)
                else:
                    # Uninstall only the ncnn packages. `numpy==2.2.2` is a platform-independent dependency
                    # shared by every backend; removing it during ncnn uninstall broke numpy (and cv2/torch)
                    # for the whole runtime (measured 2026-12-22).
                    return_code = self.pip(ncnn_packages, False)
                return_codes.append(return_code)
            case "torch":
                deps += self._shared_torch_deps(torch_version, torch_backend)
                if not install:
                    # torchvision is installed by its own pip invocation below, not as a torch
                    # dependency; add it to the uninstall list or the package stays behind.
                    deps.append(f"torchvision=={torchvision_version}{_wheel_suffix(torch_backend)}")
                return_code = self.pip(deps, install)
                return_codes.append(return_code)

                if install:
                    deps = [
                        "--no-deps",
                        f"torchvision=={torchvision_version}{_wheel_suffix(torch_backend)}",
                    ]
                    # Small companion install: no second modal console right after the big torch one.
                    return_code = self.pip(deps, install, quiet=True)
                    return_codes.append(return_code)
            case "tensorrt":
                return self._download_tensorrt(install)

        for return_code in return_codes:
            if return_code != 0:
                return return_code
        return 0