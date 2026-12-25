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
The folder and naming come from `app_paths` (the single service-path owner); `REPORTS_PATH`
stays as a module-level compatibility/test override.
"""
import os

try:
    from . import app_paths
except ImportError:
    import app_paths


#: Compatibility value captured at import; a monkeypatch to `REPORTS_PATH` wins, otherwise
#: `app_paths.reports_dir()` is read at CALL time (so `XDG_CACHE_HOME`/`RVE_CACHE_ROOT` stay live).
_DEFAULT_REPORTS_PATH = app_paths.reports_dir()
REPORTS_PATH = _DEFAULT_REPORTS_PATH


def _reports_dir() -> str:
    if REPORTS_PATH != _DEFAULT_REPORTS_PATH:
        return REPORTS_PATH
    return app_paths.reports_dir()


def _sidecar_path(output_path: str, suffix: str) -> str:
    return os.path.join(_reports_dir(), app_paths._sidecar_name(output_path, suffix))


def report_path_for_output(output_path: str) -> str:
    """Where the run report for `output_path` lives (render writer and Properties reader agree)."""
    return _sidecar_path(output_path, ".report.json")


def srcpts_path_for_output(output_path: str) -> str:
    """Where the source-PTS sidecar for `output_path` lives (renderer writer, preview readers)."""
    return _sidecar_path(output_path, ".srcpts")
