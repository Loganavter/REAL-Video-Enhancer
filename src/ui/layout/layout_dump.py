"""Compatibility shim: `layout_dump` moved to `src/ui/devtools/layout_dump.py`.

Import from the moved module; this path only re-exports its surface.
"""

from ..devtools.layout_dump import (
    _capture_snapshot_hook,
    _count,
    _icon_of,
    _node,
    _number_of,
    _text_of,
    dump,
    enabled,
    install,
    write_page,
)

__all__ = ["dump", "enabled", "install", "write_page"]
