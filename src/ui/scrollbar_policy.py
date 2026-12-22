"""RVE's application-wide scrollbar policy object.

`ScrollbarPolicy` is composable: tweak fields with `dataclasses.replace()` or
start from another preset, and attach a `visible_when(context)` predicate for
host-specific logic. Per-axis overrides go through
`OverlayScrollArea.set_scrollbar_policy(policy, axis="vertical"|"horizontal")`,
per-bar overrides through `MinimalistScrollBar.set_policy(policy)`.
"""

from __future__ import annotations

from sli_ui_toolkit.widgets import FADE_DEFAULT, ScrollbarPolicy, ScrollbarTrigger

#: Browser-like policy for RVE: scroll activity and hovering/dragging the bar
#: strip show the bar; hovering the widget content itself does NOT reveal or
#: hold it, so a bar shown on scroll fades after the idle timeout while the
#: pointer stays over the content. Hovering the bar strip reveals and holds it
#: while the pointer remains there.
RVE_SCROLLBAR_POLICY = ScrollbarPolicy(
    triggers=frozenset({
        ScrollbarTrigger.SCROLL,
        ScrollbarTrigger.HOVER_BAR,
        ScrollbarTrigger.DRAG,
    }),
    holds=frozenset({
        ScrollbarTrigger.HOVER_BAR,
        ScrollbarTrigger.DRAG,
    }),
    fade_seconds=FADE_DEFAULT,
)
