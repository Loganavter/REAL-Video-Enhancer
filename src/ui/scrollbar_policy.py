"""RVE's application-wide scrollbar policy object.

`ScrollbarPolicy` is composable: tweak fields with `dataclasses.replace()` or
start from another preset, and attach a `visible_when(context)` predicate for
host-specific logic. Per-axis overrides go through
`OverlayScrollArea.set_scrollbar_policy(policy, axis="vertical"|"horizontal")`,
per-bar overrides through `MinimalistScrollBar.set_policy(policy)`.
"""

from __future__ import annotations

from sli_ui_toolkit.widgets import FADE_DEFAULT, ScrollbarPolicy, ScrollbarTrigger

#: Browser-like policy for RVE: scroll activity, hovering the widget content,
#: or hovering/dragging the bar strip reveal the bar. Hovering the content
#: shows it briefly and then lets the idle timeout fade it (content hover is
#: a trigger, not a hold); hovering the bar strip and dragging hold it while
#: active.
RVE_SCROLLBAR_POLICY = ScrollbarPolicy(
    triggers=frozenset({
        ScrollbarTrigger.SCROLL,
        ScrollbarTrigger.HOVER_WIDGET,
        ScrollbarTrigger.HOVER_BAR,
        ScrollbarTrigger.DRAG,
    }),
    holds=frozenset({
        ScrollbarTrigger.HOVER_BAR,
        ScrollbarTrigger.DRAG,
    }),
    fade_seconds=FADE_DEFAULT,
)
