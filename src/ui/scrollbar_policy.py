"""RVE's application-wide scrollbar policy object.

`ScrollbarPolicy` is composable: tweak fields with `dataclasses.replace()` or
start from another preset, and attach a `visible_when(context)` predicate for
host-specific logic. Per-axis overrides go through
`OverlayScrollArea.set_scrollbar_policy(policy, axis="vertical"|"horizontal")`,
per-bar overrides through `MinimalistScrollBar.set_policy(policy)`.
"""

from __future__ import annotations

from sli_ui_toolkit.widgets import ScrollbarPolicy

#: Browser-like default: scroll shows + idle fade; hovering the widget/bar holds
#: the bar; dragging holds it. Replace or `dataclasses.replace()` to customize.
RVE_SCROLLBAR_POLICY = ScrollbarPolicy.browser()
