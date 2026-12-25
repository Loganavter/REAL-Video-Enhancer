import os
import stat
import subprocess
import shutil
import platform
import psutil
import distro
import sys

from . import app_paths
from .constants import CWD, PLATFORM, HOME_PATH, CPU_ARCH, networkCheck as _tcp_network_check


class FileHandler:
    @staticmethod
    def getFreeSpace() -> int:
        """
        Returns the available disk space in GB.
        """
        try:
            total, used, free = shutil.disk_usage(CWD)
            available_space = free / (1024**3)
            return available_space
        except Exception as e:
            log(f"An error occurred while getting available disk space: {e}")
            return 0
        
    @staticmethod
    def moveFolder(prev: str, new: str):
        """
        moves a folder from prev to new
        """
        if not os.path.exists(new):
            if not os.path.isfile(new):
                shutil.move(prev, new)
            else:
                print("WARN tried to rename a file to a file that already exists")
        else:
            print("WARN tried to rename a folder to a folder that already exists")

    @staticmethod
    def unzipFile(file, outputDirectory):
        """
        Extracts a zip file in the same directory as the zip file and deletes it after extraction.
        """
        origCWD = os.getcwd()
        dir_path = os.path.dirname(os.path.realpath(file))
        os.chdir(dir_path)
        log("Extracting: " + file)
        import zipfile

        with zipfile.ZipFile(file, "r") as f:
            f.extractall(outputDirectory)
        removeFile(file)
        os.chdir(origCWD)

    @staticmethod
    def removeFolder(folder):
        """
        Removes the folder of the current working directory
        """
        if os.path.exists(folder):
            shutil.rmtree(folder)

    @staticmethod
    def removeFile(file):
        """
        Removes the file of the current working directory
        """
        if os.path.isfile(file):
            os.remove(file)

    @staticmethod
    def copy(prev: str, new: str):
        """
        moves a folder from prev to new
        """
        if not os.path.exists(new):
            if not os.path.isfile(new):
                shutil.copytree(prev, new)
            else:
                print("WARN tried to rename a file to a file that already exists")
        else:
            print("WARN tried to rename a folder to a folder that already exists")

    @staticmethod
    def copyFile(prev: str, new: str):
        """
        moves a file from prev to a new directory (new)
        """
        if not os.path.isfile(new):
            shutil.copy(prev, new)
        else:
            print("WARN tried to rename a file to a file that already exists")

    @staticmethod
    def moveFile(prev: str, new: str):
        """
        moves a file from prev to new
        """
        if not os.path.exists(new):
            if not os.path.isfile(new):
                os.rename(prev, new)
            else:
                print("WARN tried to rename a file to a file that already exists")
        else:
            print("WARN tried to rename a folder to a folder that already exists")

    @staticmethod
    def makeExecutable(file_path):
        st = os.stat(file_path)
        os.chmod(file_path, st.st_mode | stat.S_IEXEC)

    @staticmethod
    def createDirectory(dir: str):
        if not os.path.exists(dir):
            os.mkdir(dir)

    @staticmethod
    def getDefaultOutputFolder() -> str:
        """
        Returns the default output folder based on the operating system.
        """
        videos_folder = os.path.join(f"{HOME_PATH}", "Videos")
        
        if PLATFORM == "linux":
            try:
                result = subprocess.run(
                    ["xdg-user-dir", "VIDEOS"], capture_output=True, text=True
                ).stdout.strip()
                if os.path.isdir(result):
                    videos_folder = result
            except Exception as e:
                log(f"An error occurred while getting the Videos folder on Linux: {e}")

        if PLATFORM == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                CSIDL_MYVIDEO = 0x000e
                SHGFP_TYPE_CURRENT = 0

                buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
                ctypes.windll.shell32.SHGetFolderPathW(
                    None, CSIDL_MYVIDEO, None, SHGFP_TYPE_CURRENT, buf
                )
                if os.path.isdir(buf.value):
                    videos_folder = buf.value
            except Exception as e:
                log(f"An error occurred while getting the Videos folder on Windows: {e}")

        if PLATFORM == "darwin":
            videos_folder = os.path.join(f"{HOME_PATH}", "Desktop")

        return videos_folder

class _FallbackLogPolicy:
    """The gate the app uses when the backend's policy module is not next to it.

    Kept tiny on purpose: only the level decision matters on the app side, and a missing
    backend directory must never make logging raise.
    """

    DEBUG_ENV = "RVE_LOG_DEBUG"
    LEVEL_DEBUG = "debug"
    LEVEL_INFO = "info"

    @staticmethod
    def debug_enabled() -> bool:
        return os.environ.get("RVE_LOG_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}

    @classmethod
    def level_enabled(cls, level: str) -> bool:
        return str(level or cls.LEVEL_INFO).strip().lower() != cls.LEVEL_DEBUG or cls.debug_enabled()


_LOG_POLICY = None


def log_policy():
    """The shared policy module, loaded from the backend this app launches.

    The app and the backend run as separate processes from one tree, so the policy is one
    file (``backend/src/utils/LogPolicy.py``) loaded by path rather than a second copy that
    can drift. A tree without that file falls back to the same ``RVE_LOG_DEBUG`` rule.
    """
    global _LOG_POLICY
    if _LOG_POLICY is not None:
        return _LOG_POLICY
    import importlib.util

    path = os.path.join(CWD, "backend", "src", "utils", "LogPolicy.py")
    try:
        spec = importlib.util.spec_from_file_location("rve_log_policy", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _LOG_POLICY = module
    except Exception:
        _LOG_POLICY = _FallbackLogPolicy
    return _LOG_POLICY


#: ``RVE_LOG_FILE`` moves the app's OWN log (``log.txt``) to another path. The tests and the harness need it: they run
#: from the checkout, so their `log()` lines landed in the developer's `log.txt` and in `preview-log.txt` beside it,
#: and the user's session could not be told apart from a test run (measured 2026-12-03: a seek diagnosis read a test
#: double's `/out/render.mkv` as the user's output path). The service-path contract now owns the default
#: (`<cache_root>/logs/log.txt`) and this override; see `src/app_paths.py`.
LOG_FILE_ENV = app_paths.LOG_FILE_ENV


def log_file() -> str:
    """The file `log()` appends to: `RVE_LOG_FILE` when set, else the service log path."""
    return app_paths.log_file()


def log(message: str, level: str = "info"):
    """Write one app line to the service log (or `RVE_LOG_FILE`), gated by the shared log policy.

    ``info`` (the default) is kept; ``level="debug"`` is per-frame / per-call detail and is
    written only when ``RVE_LOG_DEBUG=1``. The file is the app's own record, so the gate is
    the only change - a debug line that is enabled is written exactly as before.
    """
    if not log_policy().level_enabled(level):
        return
    try:
        # UTF-8 explicitly: on a Russian Windows the locale default is cp1251, and a
        # single character outside it (a linter arrow, a check mark) made every log
        # line raise "charmap codec can't encode characters" instead of being written.
        path = app_paths.ensure_parent(log_file())
        with open(path, "a", encoding="utf-8", errors="replace") as f:
            f.write(message + "\n")
    except Exception as e:
        print(f"An error occurred while logging: {e}", file=sys.stderr)


#: ONE session per file: the previous run's log is erased at import, including the `.prev*` generations an older
#: policy kept. Measured 2026-12-14: a session's `log.txt` sat beside `.prev`/`.prev2` from other runs, and the reader
#: had to guess which one the investigation was about. The erasure belongs INSIDE the guard: a read-only tree keeps the
#: old file rather than failing to start.
try:
    from .log_rotation import reset

    # The reset follows `RVE_LOG_FILE` too: a test run from the checkout must reset its own file, never the user's.
    initial = app_paths.ensure_parent(log_file())
    reset(initial)
    # Recreate the file even when this session writes no line: readers and the control surface expect it to exist.
    with open(initial, "w"):
        pass
except Exception:
    pass                                    # a read-only tree keeps the old behaviour rather than failing to start


def getAvailableDiskSpace() -> float:
    """
    Returns the available disk space in GB.
    """
    try:
        total, used, free = shutil.disk_usage(CWD)
        available_space = free / (1024**3)
        return available_space
    except Exception as e:
        log(f"An error occurred while getting available disk space: {e}")
        return "Unknown"


def networkCheck(hostname="https://raw.githubusercontent.com", timeout: float = 3.0) -> bool:
    """Is there a usable network right now? A TCP connect, not an HTTP HEAD.

    The old probe was ``requests.head(hostname, timeout=1)``: requests gives that budget to every socket step
    (DNS, connect, TLS, response), and a healthy pypi.org answered slower than 1 s on this host (measured
    2026-12-22: ``Read timed out. (read timeout=1)`` while a TCP connect to pypi.org:443 answered in 0.015 s),
    so the Download page refused a working install with "No Network Connection". A connect answers the question
    the caller asks ("can we reach the host") in at most ``timeout``; pip reports a real transfer error itself.
    """
    if _tcp_network_check(hostname, timeout=timeout):
        return True
    log(f"Could not connect to {hostname}.")
    log("No internet connection available.")
    return False


def getOSInfo() -> str:
    try:
        """
        Returns the exact name of the operating system along with additional information like 64-bit.
        """
        system = platform.system()
        release = platform.release()
        architecture = platform.machine()
        if system == "Linux":
            distro_name = distro.name()
            distro_version = distro.version()
            return f"{distro_name} {distro_version} {architecture}"
        return f"{system} {release} {architecture}"
    except Exception as e:
        log(f"An error occurred while getting OS information: {e}")
        return "Unknown"


def getRAMAmount() -> str:
    """
    Returns the amount of RAM in the system.
    """
    try:
        ram = psutil.virtual_memory().total
        ram_gb = ram / (1024**3)
        return f"{ram_gb:.2f} GB"
    except Exception as e:
        log(f"An error occurred while getting RAM amount: {e}")
        return "Unknown"


def removeFolder(folder):
    """
    Removes the folder of the current working directory
    """
    shutil.rmtree(folder)


def getCPUInfo() -> str:
    """
    Returns the CPU information of the system.
    """
    # return platform.processor() + " " + str(psutil.cpu_count(logical=False)) + " cores" + platform.
    try:
        if PLATFORM == "win32":
            # `wmic` was removed from Windows 11 24H2+, so the old probe raised
            # FileNotFoundError [WinError 2] on every launch. The registry value is
            # the name Task Manager shows, needs no child process and works on every
            # supported Windows build.
            try:
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ) as key:
                    name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                name = str(name).strip()
                if name:
                    return name
            except OSError:
                pass
            name = platform.processor().strip()
            if name:
                return name
            return "X86_64 CPU" if CPU_ARCH == "x86_64" else "ARM64 CPU"
        elif PLATFORM == "linux":
            # /proc/cpuinfo's `model name` IS what py-cpuinfo reports, without its probe: measured 2026-11-22, the
            # library costs 1.1 s on the startup path (it shells out to `lscpu` and parses more than the name).
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as handle:
                    for line in handle:
                        if line.lower().startswith("model name"):
                            return line.split(":", 1)[1].strip()
            except OSError:
                pass
            import cpuinfo

            return cpuinfo.get_cpu_info()["brand_raw"]
        else:
            import cpuinfo

            return cpuinfo.get_cpu_info()["brand_raw"]
    except Exception as e:
        log(f"An error occurred while getting CPU information: {e}")
        return "Unknown"


def copy(prev: str, new: str):
    """
    moves a folder from prev to new
    """
    if not os.path.exists(new):
        if not os.path.isfile(new):
            shutil.copytree(prev, new)
        else:
            print("WARN tried to rename a file to a file that already exists")
    else:
        print("WARN tried to rename a folder to a folder that already exists")


def copyFile(prev: str, new: str):
    """
    moves a file from prev to a new directory (new)
    """
    if not os.path.isfile(new):
        shutil.copy(prev, new)
    else:
        print("WARN tried to rename a file to a file that already exists")


def move(prev: str, new: str):
    """
    moves a file from prev to new
    """
    if not os.path.exists(new):
        if not os.path.isfile(new):
            os.rename(prev, new)
        else:
            print("WARN tried to rename a file to a file that already exists")
    else:
        print("WARN tried to rename a folder to a folder that already exists")


def makeExecutable(file_path):
    st = os.stat(file_path)
    os.chmod(file_path, st.st_mode | stat.S_IEXEC)


def createDirectory(dir: str):
    if not os.path.exists(dir):
        os.mkdir(dir)


def currentDirectory():
    return CWD


def removeFile(file):
    try:
        os.remove(file)
    except Exception:
        print("Failed to remove file!")


def extractTarGZ(file):
    """
    Extracts a tar gz in the same directory as the tar file and deleted it after extraction.
    """
    origCWD = os.getcwd()
    dir_path = os.path.dirname(os.path.realpath(file))
    os.chdir(dir_path)
    log("Extracting: " + file)
    import tarfile

    with tarfile.open(file, "r:gz") as f:
        f.extractall()
    removeFile(file)
    os.chdir(origCWD)


def openLink(link: str):
    """
    Opens a link in the default web browser.

    :param link: The link to open.
    :type link: str
    """
    import webbrowser

    webbrowser.open(link)


def errorAndLog(message: str):
    log("ERROR: " + message)
    raise os.error("ERROR: " + message)


def open_folder(folder):
    if PLATFORM == "win32":
        os.startfile(folder)
    elif PLATFORM == "darwin":
        subprocess.Popen(["open", folder])
    else:
        subprocess.Popen(["xdg-open", folder])


class subprocess_popen_without_terminal(subprocess.Popen):
    """
    A class that allows you to run a subprocess without opening a terminal window.
    """
    def __init__(self, *args, **kwargs):
        if PLATFORM == "win32":
                kwargs["startupinfo"] = subprocess.STARTUPINFO()
                kwargs["startupinfo"].dwFlags |= subprocess.STARTF_USESHOWWINDOW
        super().__init__(*args, **kwargs)
