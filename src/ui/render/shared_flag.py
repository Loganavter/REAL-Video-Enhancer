"""Compatibility re-export of `src.ipc.shared_flag`.

The module moved out of the GUI render package in the boundary wave (2026-12-11): the preview's display transport
creates its own shared block, and a transport module that imports `src.ui.render` for a POSIX segment is a transport
module that needs the widget package to move a frame. The implementation is `src/ipc/shared_flag.py`; this path stays
for the callers that still spell the old name (`ProcessTab`'s paused flag, the shared-memory tests), and delegates
rather than copying so there is one `_CLEANUPS` list and one `_TRACKED` flag.

New code should import `src.ipc.shared_flag`.
"""

from __future__ import annotations

from ...ipc.shared_flag import (  # noqa: F401 - re-exported on purpose
    attach,
    create,
    create_many,
    register,
    release,
)
