from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..constants import (
    PLATFORM,
    PYTHON_DIRECTORY,
    PYTHON_EXECUTABLE_PATH,
    PYTHON_VERSION,
    FFMPEG_PATH,
    FFPROBE_PATH,
    BACKEND_PATH,
    CWD,
    CPU_ARCH,
    USE_LOCAL_BACKEND,
)
from ..version import version, backend_dev_version
from ..Util import (
    FileHandler,
    log,
    extractTarGZ,
    removeFolder,
    subprocess_popen_without_terminal
)
from ..runtime.runner import frozen_child_environment
from .download_jobs import DownloadJob, DownloadText, DownloadUI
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
    def download(self, ui: DownloadUI) -> None: ...

    def download_job(self) -> DownloadJob | None:
        """Pure ``DownloadJob`` for the batched first-run window, or ``None`` when not batched."""
        return None

    def is_installed(self) -> bool:
        """Whether this dependency's installed artifact is already present on disk."""
        return bool(self.installed_path) and os.path.exists(str(self.installed_path))

    def get_if_update_available(self, ui: DownloadUI) -> bool: ...
    def update_if_updates_available(self, ui: DownloadUI) -> None: ...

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
    
    def download(self, ui: DownloadUI):
        if USE_LOCAL_BACKEND:
            return
        ui.require_network()
        download_link = self.get_download_link()
        ui.progress(
            link=download_link,
            download_location=self.download_path,
            title=DownloadText("ui.downloads.deps_downloading_backend"),
        )
        extractTarGZ(self.download_path)

    def download_job(self):
        if USE_LOCAL_BACKEND:
            return None
        path = self.download_path
        return DownloadJob(
            title=DownloadText("ui.downloads.deps_downloading_backend"),
            link=self.get_download_link(),
            download_path=path,
            finish=lambda: extractTarGZ(path),
        )
    
    def get_if_update_available(self, ui: DownloadUI) -> bool:
        try:
            process = subprocess_popen_without_terminal(
                [PYTHON_EXECUTABLE_PATH, os.path.join(BACKEND_PATH, "rve-backend.py"), "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=frozen_child_environment(),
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
            self.download(ui)
            self.is_update_available = False
            return False
    
    def update_if_updates_available(self, ui: DownloadUI) -> None:
        if self.is_update_available:
            ui.require_network()
            FileHandler.removeFolder(BACKEND_PATH) # remove the old backend directory
            self.download(ui)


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

    def download(self, ui: DownloadUI):
        ui.require_network()
        download_link = self.get_download_link()
        FileHandler.createDirectory(os.path.dirname(self.download_path))
        ui.progress(
            link=download_link,
            download_location=self.download_path,
            title=DownloadText(
                "ui.downloads.deps_downloading_python",
                (("version", PYTHON_VERSION),),
            ),
        )
        extractTarGZ(self.download_path)

    def download_job(self):
        path = self.download_path
        return DownloadJob(
            title=DownloadText(
                "ui.downloads.deps_downloading_python",
                (("version", PYTHON_VERSION),),
            ),
            link=self.get_download_link(),
            download_path=path,
            finish=lambda: extractTarGZ(path),
        )
    
    def get_version(self):
        return subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "--version"],
            check=True,
            capture_output=True,
            text=True,
            env=frozen_child_environment(),
        ).stdout.strip().split(" ")[1] # this extracts the version number from the output
    
    def get_if_update_available(self, ui: DownloadUI) -> bool:
        try:
            output = self.get_version()
        except subprocess.CalledProcessError: # if python is not found
            self.download(ui)
            return False
        
        is_update = not output == PYTHON_VERSION

        if is_update:
            if ui.confirm(
                DownloadText("ui.downloads.deps_python_update_question"),
                title=DownloadText("ui.downloads.deps_python_update_title"),
            ):
                self.is_update_available = True
                print("Updating Python")
            else:
                is_update = False
        self.is_update_available = is_update
        return self.is_update_available

    def update_if_updates_available(self, ui: DownloadUI) -> None:

        if self.is_update_available:
            removeFolder(PYTHON_DIRECTORY)
            self.download(ui)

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

    def download(self, ui: DownloadUI):
        
        ui.require_network()

        download_link = self.get_download_link()
        ui.progress(
            link=download_link,
            download_location=self.download_path,
            title=DownloadText("ui.downloads.deps_downloading_ffmpeg"),
        )
        FileHandler.createDirectory(os.path.dirname(self.installed_path))
        FileHandler.moveFile(self.download_path, self.installed_path)
        FileHandler.makeExecutable(self.installed_path)

    def download_job(self):
        path = self.download_path

        def finish():
            FileHandler.createDirectory(os.path.dirname(self.installed_path))
            FileHandler.moveFile(self.download_path, self.installed_path)
            FileHandler.makeExecutable(self.installed_path)

        return DownloadJob(
            title=DownloadText("ui.downloads.deps_downloading_ffmpeg"),
            link=self.get_download_link(),
            download_path=path,
            finish=finish,
        )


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

    def download(self, ui: DownloadUI):
        download_link = self.get_download_link()
        ui.require_network()
        FileHandler.createDirectory(os.path.dirname(self.installed_path))
        ui.progress(
            link=download_link,
            download_location=self.download_path,
            title=DownloadText("ui.downloads.deps_downloading_ffprobe"),
        )
        extract_ffprobe_from_archive(self.download_path, self.installed_path)
        if PLATFORM != "win32":
            FileHandler.makeExecutable(self.installed_path)

    def download_job(self):
        download_link = self.get_download_link()
        path = self.download_path

        def finish():
            FileHandler.createDirectory(os.path.dirname(self.installed_path))
            extract_ffprobe_from_archive(self.download_path, self.installed_path)
            if PLATFORM != "win32":
                FileHandler.makeExecutable(self.installed_path)

        return DownloadJob(
            title=DownloadText("ui.downloads.deps_downloading_ffprobe"),
            link=download_link,
            download_path=path,
            finish=finish,
        )


class VCRedList(Dependency):
    updatable = False
    download_path = os.path.join(CWD, "bin", "VC_redist.x64.exe")
    installed_path = download_path

    def get_download_link(self) -> str:
        return "https://aka.ms/vs/17/release/vc_redist.x64.exe"

    def download_job(self):
        if PLATFORM != "win32":
            return None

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

        return DownloadJob(
            title=DownloadText("ui.downloads.deps_downloading_vcredist"),
            link=self.get_download_link(),
            download_path=self.download_path,
            finish=finish,
        )
    
    def download(self, ui: DownloadUI):
        if PLATFORM == 'win32':
            ui.require_network()

            download_link = self.get_download_link()
            ui.progress(
                link=download_link,
                download_location=self.download_path,
                title=DownloadText("ui.downloads.deps_downloading_vcredist"),
            )
            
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
                    ui.notify(DownloadText("ui.downloads.deps_vcredist_launch_failed"))
            except Exception as e:
                ui.notify(
                    DownloadText(
                        "ui.downloads.deps_vcredist_error",
                        (("error", str(e)),),
                    )
                )

