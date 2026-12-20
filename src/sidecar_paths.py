"""Where render sidecars live: a service cache dir, keyed by the output's absolute path.

The run report (`<stem>-<hash>.report.json`) and the source-PTS list
(`<stem>-<hash>.srcpts`) used to be written beside the output video. They now live in one
service folder (`REPORTS_PATH`, XDG cache by default) so the folder the user ships stays clean;
a moved or renamed video simply loses the lookup - the queue list itself is not persisted
across sessions either. The hash is over the output's absolute path, so same-stem outputs in
different folders never collide. The border-detect cache (`.crop.json`) follows the report
into the same folder via `cache_location`'s preference for the report's directory.

Pure stdlib on purpose: the render command builder, the Properties reader and the preview
transport all import this without pulling Qt into modules their tests exercise headless.
"""
import hashlib
import os
import sys


def _default_reports_path() -> str:
    """The service cache root, per-OS (mirrors the sibling app's app_paths rule, without Qt).

    XDG_CACHE_HOME wins everywhere when set; otherwise the OS cache home: ~/.cache on Linux,
    ~/Library/Caches on macOS, %LOCALAPPDATA% (else ~/AppData/Local) on Windows.
    """
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return os.path.join(xdg, "real-video-enhancer", "reports")
    if sys.platform == "darwin":
        base = os.path.expanduser(os.path.join("~", "Library", "Caches"))
    elif sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser(
            os.path.join("~", "AppData", "Local"))
    else:
        base = os.path.expanduser("~/.cache")
    return os.path.join(base, "real-video-enhancer", "reports")


REPORTS_PATH = _default_reports_path()


def _sidecar_path(output_path: str, suffix: str) -> str:
    # normcase: identity on POSIX, lowercases + unifies separators on Windows, where the same
    # output spelled with a different case must still find its sidecar.
    absolute = os.path.normcase(os.path.abspath(output_path))
    stem = os.path.splitext(os.path.basename(absolute))[0] or "output"
    digest = hashlib.sha1(absolute.encode("utf-8")).hexdigest()[:8]
    return os.path.join(REPORTS_PATH, f"{stem}-{digest}{suffix}")


def report_path_for_output(output_path: str) -> str:
    """Where the run report for `output_path` lives (render writer and Properties reader agree)."""
    return _sidecar_path(output_path, ".report.json")


def srcpts_path_for_output(output_path: str) -> str:
    """Where the source-PTS sidecar for `output_path` lives (renderer writer, preview readers)."""
    return _sidecar_path(output_path, ".srcpts")
