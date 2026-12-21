"""Gradient fade at the clipped edges of every scroll area in the window.

A scroll area cuts its content with a hard line, which reads as "the text just ends". Google's panes fade the last few
pixels instead, so the eye knows there is more (measured 2026-11-22).

The behaviour lives in the toolkit (`OverlayScrollArea.set_edge_fade_enabled`); this is the host's decision, stated once
per window like the type sizes and the wheel policy, instead of at each of the ~20 scroll-area construction sites. The
ramp colour is derived by the toolkit helper itself from the surface the content actually sits on (the area's own
token, a painted ancestor plate's `painted_surface_colour()`, a `SurfacePanel` token, then the palette Window role), so
hosts state no colour and a theme switch restates automatically.
"""

from __future__ import annotations

from sli_ui_toolkit.ui.widgets.helpers.edge_fade import apply_edge_fades as _apply_toolkit_edge_fades


def apply_edge_fades(root) -> int:
    """Enable the edge fade on every clipped-edge surface under ``root``; returns how many were enabled.

    Delegates to the toolkit's shared helper so a window walk covers both
    ``OverlayScrollArea`` (and ``SurfaceScrollArea``) and the painted
    ``ConsoleView`` with one surface-derived colour rule. Idempotent: an
    area that already has it stays as it is, so calling it again (a dialog
    built later, another window) costs nothing.
    """
    return _apply_toolkit_edge_fades(root)
