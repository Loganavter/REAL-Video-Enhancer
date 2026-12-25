"""One service-path contract for logs, reports, cache and state.

The app used to put `log.txt`, `logs-terminal.txt`, `preview-log.txt`,
`layout-audit-*.txt` and `hang-stacks/` in the checkout/app root. They now live under one
OS cache root (`~/.cache/real-video-enhancer` on Linux, `~/Library/Caches/real-video-enhancer`
on macOS, `%LOCALAPPDATA%/real-video-enhancer` on Windows, or `XDG_CACHE_HOME` everywhere),
with `RVE_CACHE_ROOT` as the explicit override. Every function resolves its environment at
CALL time, so a test can isolate a whole session by pointing `XDG_CACHE_HOME` at a temp dir.

Pure stdlib on purpose: `src/Util.py`, the preview transport, the terminal writer and the
devtools modules all use it, and none of them may pull Qt or torch in just to find a path.
This is the only module that builds service/cache paths or reads the service env overrides.
"""

from __future__ import annotations

import hashlib
import os
import sys

APP_DIRNAME = "real-video-enhancer"

#: Env names read by this module (and nowhere else in the app).
CACHE_ROOT_ENV = "RVE_CACHE_ROOT"
LOG_FILE_ENV = "RVE_LOG_FILE"
TERMINAL_LOG_FILE_ENV = "RVE_TERMINAL_LOG_FILE"
PREVIEW_LOG_FILE_ENV = "RVE_PREVIEW_LOG_FILE"


def _env(name: str) -> str:
    """Trimmed env value, or ``""`` when unset/empty."""
    return str(os.environ.get(name) or "").strip()


def _platform_cache_root() -> str:
    """The OS cache home, with `XDG_CACHE_HOME` winning everywhere (mirrors `sidecar_paths`)."""
    xdg = _env("XDG_CACHE_HOME")
    if xdg:
        return os.path.join(xdg, APP_DIRNAME)
    if sys.platform == "darwin":
        base = os.path.expanduser(os.path.join("~", "Library", "Caches"))
    elif sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser(
            os.path.join("~", "AppData", "Local"))
    else:
        base = os.path.expanduser("~/.cache")
    return os.path.join(base, APP_DIRNAME)


def cache_root() -> str:
    """The single service root: `RVE_CACHE_ROOT`, else `XDG_CACHE_HOME`, else the OS cache home."""
    return _env(CACHE_ROOT_ENV) or _platform_cache_root()


def logs_dir() -> str:
    return os.path.join(cache_root(), "logs")


def reports_dir() -> str:
    return os.path.join(cache_root(), "reports")


def cache_dir() -> str:
    return os.path.join(cache_root(), "cache")


def state_dir() -> str:
    return os.path.join(cache_root(), "state")


def log_file() -> str:
    """App log: `RVE_LOG_FILE` when set, else `<logs_dir>/log.txt`."""
    return _env(LOG_FILE_ENV) or os.path.join(logs_dir(), "log.txt")


def terminal_log_file() -> str:
    """Backend terminal stream: `RVE_TERMINAL_LOG_FILE` when set, else `<logs_dir>/logs-terminal.txt`."""
    return _env(TERMINAL_LOG_FILE_ENV) or os.path.join(logs_dir(), "logs-terminal.txt")


def preview_log_file() -> str:
    """Preview telemetry: `RVE_PREVIEW_LOG_FILE` when set, else `<logs_dir>/preview-log.txt`."""
    return _env(PREVIEW_LOG_FILE_ENV) or os.path.join(logs_dir(), "preview-log.txt")


def layout_audit_path(stamp: str) -> str:
    return os.path.join(logs_dir(), f"layout-audit-{stamp}.txt")


def fault_stack_dir() -> str:
    """Directory holding the SIGUSR1 stack dumps, under `logs/`."""
    return os.path.join(logs_dir(), "fault-stack")


def _sidecar_name(output_path: str, suffix: str) -> str:
    """Identity of an output video's sidecar (mirrors `sidecar_paths._sidecar_path`)."""
    absolute = os.path.normcase(os.path.abspath(output_path))
    stem = os.path.splitext(os.path.basename(absolute))[0] or "output"
    digest = hashlib.sha1(absolute.encode("utf-8")).hexdigest()[:8]
    return f"{stem}-{digest}{suffix}"


def sidecar_report_path(output_path: str) -> str:
    """Reserved seam for W2: run report for `output_path` under `reports_dir()`."""
    return os.path.join(reports_dir(), _sidecar_name(output_path, ".report.json"))


def sidecar_srcpts_path(output_path: str) -> str:
    """Reserved seam for W2: source-PTS sidecar for `output_path` under `reports_dir()`."""
    return os.path.join(reports_dir(), _sidecar_name(output_path, ".srcpts"))


def ensure_parent(path: str | os.PathLike[str]) -> str:
    """Create the parent directory of a service file on demand and return the path."""
    text = os.fspath(path)
    parent = os.path.dirname(text)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return text
