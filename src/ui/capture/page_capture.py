"""Compatibility shim: `page_capture` moved to `src/ui/devtools/page_capture.py`.

Import from the moved module; this path only re-exports its surface.
"""

from ..devtools.page_capture import (
    _SNAPSHOT_HOOKS,
    _STEPS,
    _page_stack,
    _show,
    _stabilise_state,
    _tab_host,
    _tab_hosts,
    enabled,
    install,
    is_current,
    register_snapshot_hook,
    restore_walk_state,
    stabilise,
    steps,
    walk_state,
)

__all__ = [
    "enabled",
    "install",
    "is_current",
    "register_snapshot_hook",
    "restore_walk_state",
    "stabilise",
    "steps",
    "walk_state",
]
