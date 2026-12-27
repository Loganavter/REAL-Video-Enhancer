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

W3 backend wiring: `src/render/render_command.py` resolves the four backend service paths
here and passes them on `--gpu_profile_path`, `--ffmpeg_log_file`, `--mpv_log_file` and
`--int8_calib_cache`. The backend never imports this module and never constructs a cache root:
an empty `int8_calib_dir()` (i.e. `RVE_INT8_CALIB_CACHE=0`/`off`) is passed as `0`, and an
unset/empty `RVE_INT8_CALIB_CACHE` is resolved here to `<cache>/int8-calib` before it reaches
the backend.
"""

from __future__ import annotations

import hashlib
import os
import sys

APP_DIRNAME = "real-video-enhancer"
#: The pre-W2 cache folder, kept ONLY as a fallback read path. Nothing is migrated or deleted.
LEGACY_DIRNAME = "REAL-Video-Enhancer"

#: Env names read by this module (and nowhere else in the app).
CACHE_ROOT_ENV = "RVE_CACHE_ROOT"
LOG_FILE_ENV = "RVE_LOG_FILE"
TERMINAL_LOG_FILE_ENV = "RVE_TERMINAL_LOG_FILE"
PREVIEW_LOG_FILE_ENV = "RVE_PREVIEW_LOG_FILE"
INT8_CALIB_ENV = "RVE_INT8_CALIB_CACHE"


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
        base = os.path.expanduser(os.path.join("~", ".cache"))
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


def ffmpeg_log_file() -> str:
    """FFmpeg stderr/stdout capture (`ffmpeg_log.txt` in the old app root), under `logs/`.

    Passed to the backend on `--ffmpeg_log_file`; no explicit env override, so `RVE_CACHE_ROOT`
    (or `XDG_CACHE_HOME`) is the only switch for the default.
    """
    return os.path.join(logs_dir(), "ffmpeg_log.txt")


def mpv_log_file() -> str:
    """mpv output log (`mpv_log.txt` in the old app root), under `logs/`.

    Passed to the backend on `--mpv_log_file`; `MPVOutput` no longer writes a cwd-relative file.
    """
    return os.path.join(logs_dir(), "mpv_log.txt")


def backends_file() -> str:
    """Probed backend list cache, under `<cache>/`."""
    return os.path.join(cache_dir(), "backends.json")


def changelog_cache_file() -> str:
    """Fetched release-notes cache, under `<cache>/`."""
    return os.path.join(cache_dir(), "changelog_cache.md")


def engine_build_times_file() -> str:
    """Measured TensorRT build durations, under `<state>/` (beside `settings.txt` was the old home)."""
    return os.path.join(state_dir(), "engine-build-times.json")


def gpu_profile_file() -> str:
    """Per-GPU measured profile, under `<state>/` (passed on `--gpu_profile_path`).

    A legacy `gpu-profile.json` in the app root is read as a fallback when this file is absent,
    but never written or deleted.
    """
    return os.path.join(state_dir(), "gpu-profile.json")


def int8_calib_dir() -> str:
    """int8 calibration cache dir, or `""` when `RVE_INT8_CALIB_CACHE` disables caching (0/off).

    An explicit path wins, `"0"`/`"off"` turns the cache off, and an unset/empty value resolves to
    the service root's `<cache>/int8-calib`. The frontend passes the resolved value on
    `--int8_calib_cache` (`""` becomes `0`), so `backend/rve_backend/pytorch/compact/int8_body.py` only
    sees an explicit path or a disable token and never builds a cache root of its own.
    """
    override = _env(INT8_CALIB_ENV)
    if override.lower() in ("0", "off"):
        return ""
    return os.path.expanduser(override) if override else os.path.join(cache_dir(), "int8-calib")


def legacy_cache_dir() -> str:
    """The old `~/.cache/REAL-Video-Enhancer/` folder, for fallback reads only (never written)."""
    return os.path.join(os.path.expanduser("~"), ".cache", LEGACY_DIRNAME)


def legacy_backends_file() -> str:
    return os.path.join(legacy_cache_dir(), "backends.json")


def legacy_changelog_cache_file() -> str:
    return os.path.join(legacy_cache_dir(), "changelog_cache.md")


def legacy_app_root(settings_file: str | os.PathLike | None = None) -> str:
    """The directory holding `settings.txt` (the app root), or cwd when the settings path is unknown."""
    if settings_file:
        return os.path.dirname(os.path.abspath(os.fspath(settings_file)))
    return os.path.abspath(os.getcwd())


def legacy_engine_build_times_file(settings_file: str | os.PathLike | None = None) -> str:
    """The old `engine-build-times.json` beside `settings.txt` (fallback read only)."""
    return os.path.join(legacy_app_root(settings_file), "engine-build-times.json")


def legacy_gpu_profile_file(settings_file: str | os.PathLike | None = None) -> str:
    """The old `gpu-profile.json` in the app root (fallback read only; W3 seam)."""
    return os.path.join(legacy_app_root(settings_file), "gpu-profile.json")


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
