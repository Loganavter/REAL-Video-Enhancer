"""The preview package's own logging seam - one sink, injectable, importable on a bare interpreter.

The package used to log through the app's `src.Util.log`. That module imports `requests`, `psutil`, `cpuinfo` and
`distro`, so five preview modules (`compare`, `display_bridge`, `file_bridge`, `queue_pane`, `render_job`) could not be
imported at all on an interpreter without the app's requirements - and the app's own test doubles had to stub
`cpuinfo` before they could load the code they were testing (measured 2026-12-11, boundary wave).

What the package actually needs from the app is two answers: where a line goes, and whether a `debug` line is enabled.
Both are injected here by the page (`install`), and the defaults resolve the app's own helpers LAZILY, on the first
line, so:

* importing any preview module never imports `src.Util` (or anything that needs `cpuinfo`);
* when the page is present, a line lands in exactly the file, with exactly the policy, it landed in before;
* when it is not (a harness, a bare interpreter), the level falls back to the same `RVE_LOG_DEBUG` rule the app's own
  fallback policy uses, and the line goes to stderr instead of an app log that does not exist.

`install` is not required for the app - the lazy default is the app's helper - it is how a test or a harness takes the
lines without touching the app log.
"""

from __future__ import annotations

import os
import sys
from typing import Callable

__all__ = ["debug_enabled", "install", "level_enabled", "log"]

#: Where a line goes: `sink(message, level)`. `None` means "resolve the app's `Util.log` on first use".
_sink: Callable[[str, str], None] | None = None
#: Whether a level is written: `gate(level) -> bool`. `None` means "resolve the app's `log_policy` on first use".
_gate: Callable[[str], bool] | None = None
#: The app's `Util.log`, resolved once. `False` is the sentinel for "this interpreter has no app".
_app_sink: Callable[[str, str], None] | None | bool = None
#: The app's `log_policy()`, resolved once. `False` is the sentinel for "this interpreter has no app".
_app_policy: object = None


def install(*, sink: Callable[[str, str], None] | None = None,
            level_enabled: Callable[[str], bool] | None = None) -> None:
    """Take over the package's logging (pass `None` for a half to keep the default for it).

    The page calls this once at import (`ProcessTab`), so the previewer's lines keep going through the app's log while
    nothing in the package imports `src.Util`. Tests and the harness call it to collect lines.
    """
    global _sink, _gate
    _sink = sink
    _gate = level_enabled


def _resolve_app_sink() -> Callable[[str, str], None] | None:
    global _app_sink
    if _app_sink is None:
        try:
            from ...Util import log as app_log
        except Exception:
            _app_sink = False
        else:
            _app_sink = app_log
    return _app_sink or None


def _resolve_app_policy():
    global _app_policy
    if _app_policy is None:
        try:
            from ...Util import log_policy
        except Exception:
            _app_policy = False
        else:
            _app_policy = log_policy
    return _app_policy or None


def level_enabled(level: str) -> bool:
    """Whether the shared policy keeps a line at `level` (the app's rule, or its documented fallback)."""
    if _gate is not None:
        return bool(_gate(level))
    policy = _resolve_app_policy()
    if policy is not None:
        try:
            return bool(policy().level_enabled(level))
        except Exception:
            pass
    return str(level or "info").strip().lower() != "debug" or os.environ.get(
        "RVE_LOG_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def debug_enabled() -> bool:
    """Whether `level="debug"` detail is kept. One call so a caller cannot re-spell the rule."""
    return level_enabled("debug")


def log(message: str, level: str = "info") -> None:
    """Write one preview line where the page said lines go (`level="debug"` is gated)."""
    if not level_enabled(level):
        return
    sink = _sink or _resolve_app_sink()
    if sink is None:
        try:
            print(str(message), file=sys.stderr)
        except Exception:
            pass
        return
    try:
        sink(str(message), level)
    except Exception as exc:                      # the sink is the app's; a log line must never raise here
        try:
            print(f"preview log failed: {exc}: {message}", file=sys.stderr)
        except Exception:
            pass
