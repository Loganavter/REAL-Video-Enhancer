"""Page-side helpers for the app's one navigation graph.

The shell (`src/core/app_navigation.py`) is the ONLY registrar: it builds one `ToolbarRowsSection` per current
top-level page from a callable `nav_rows()` provider and calls `decorate_navigation(section)` for nested islands.
This module has no registration code — a second `NavigationManager.register()` here would put the same controls into
two graph nodes and break the neighbour chain. What it owns is:

* the nested-island type (`YieldingAutoSection`) that declines Up/Down at its edges;
* `decorate_nested`, the one place that binds those islands to ROW WIDGETS instead of frozen numeric indices.

A tab strip is NOT a separate section: it is row zero of its page's provider, followed by the current tab body's rows
and the bottom row. Because `ToolbarRowsSection` re-reads its provider on every key press, switching tabs needs no
re-registration — the provider simply returns the new tab's rows.
"""

from __future__ import annotations

from typing import Callable, Iterable

from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.ui.managers.navigation_sections import AutoNavigationSection

Rows = Iterable[QWidget] | Callable[[], Iterable[QWidget]]
_NESTED = tuple[tuple[QWidget, QWidget], ...]
Nested = _NESTED | Callable[[], _NESTED]


class YieldingAutoSection(AutoNavigationSection):
    """An auto section whose rows are the ones the user can actually see.

    The toolkit's `_visual_rows()` uses `isHidden()`, which is False for a control inside a collapsed stage panel;
    such a row is listed but `_focus_in_row()` then rejects every member because none is `isVisible()`. That produced
    a dead Up at the deck's and the queue card's lower edge: the nested section yielded, the parent's neighbour jump
    called `focus_last()`, and it failed on the invisible last row. Filtering here keeps the walk and its entry
    points on the rows that are on screen; a stage opening later is picked up by the next rescan.
    """

    def _visual_rows(self):
        return [
            row for row in super()._visual_rows()
            if any(widget.isVisible() and widget.isEnabled() for widget in row)
        ]


def visible_rows(rows: Rows) -> list[QWidget]:
    """The provider's answer as a live, non-None, visible list in visual order."""
    value = rows() if callable(rows) else rows
    return [row for row in value if row is not None and row.isVisible()]


def bands_with_focus(page_root) -> list:
    """A page's navigable BANDS: the containers of its layout that actually hold a focusable control.

    For a page whose rows are not stated one by one (home, download): the top level of the layout is usually a single
    wrapper, and declaring that wrapper as a row gave a row with nothing in it - all eight controls of the home page
    stayed outside every row and every arrow was a dead end (measured 2026-12-04). This descends while a container has
    no focusable descendant of its own, so the rows are the bands a user would name: the links row, each document, each
    settings band.
    """
    from PySide6.QtWidgets import QWidget

    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    def holds_focus(widget) -> bool:
        return any(accepts_keyboard_focus(child) and child.isVisible() for child in widget.findChildren(QWidget))

    rows: list = []

    def walk(layout) -> None:
        if layout is None:
            return
        for index in range(layout.count()):
            item = layout.itemAt(index)
            if item is None:
                continue
            widget = item.widget()
            if widget is None:
                walk(item.layout())
                continue
            if not widget.isVisible():
                continue
            if holds_focus(widget) or accepts_keyboard_focus(widget):
                rows.append(widget)
            elif widget.layout() is not None:
                walk(widget.layout())

    walk(page_root.layout())
    return rows


def decorate_nested(section, nested: Nested, *, tag: str = "page") -> None:
    """Bind nested islands to their ROW WIDGETS on the section the shell built.

    `add_sub_section` takes an index into the live visible rows. An inner tab switch, a hidden stage or a collapsed
    queue card shifts that index between key presses, so the provider is wrapped: on every read it clears old slots
    and re-adds them at the index the current row list actually has. The sections themselves are cached per island —
    a new `AutoNavigationSection` on every keypress would reset its own state.
    """
    cache: dict[QWidget, YieldingAutoSection] = {}
    original = section._rows_provider

    def provider() -> list[QWidget]:
        declarations = nested() if callable(nested) else nested
        by_row = {row: widget for row, widget in declarations}
        rows = visible_rows(original)
        section._sub_sections.clear()
        for index, row in enumerate(rows):
            widget = by_row.get(row)
            if widget is None:
                continue
            if widget not in cache:
                # A host may declare that it CONTAINS the keyboard while it is open (`nav_contain`): the deck answers
                # true while a stage is open, so an arrow at the panel's right edge stays inside the panel instead of
                # jumping to the neighbouring tile (measured 2026-12-04: 2 leaks at that edge).
                def _contain(*_args, _owner=widget, **_kwargs) -> bool:
                    return bool(getattr(_owner, "nav_contain", lambda: False)())

                cache[widget] = YieldingAutoSection(widget, tag=f"{tag}-nested", yield_at_edges=True,
                                                    on_exit_left=_contain, on_exit_right=_contain)
            section.add_sub_section(index, cache[widget])
        return rows

    section._rows_provider = provider
    provider()  # decorate now, as the shell expects, before the first key press
