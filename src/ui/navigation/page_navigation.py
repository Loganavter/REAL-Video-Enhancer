"""Page-side helpers for the app's one navigation graph.

The shell (`src/ui/navigation/app_navigation.py`) is the ONLY registrar: it builds one `ToolbarRowsSection` per current
top-level page from a callable `nav_rows()` provider and calls `decorate_navigation(section)` for nested islands.
This module has no registration code — a second `NavigationManager.register()` here would put the same controls into
two graph nodes and break the neighbour chain. What it owns is:

* the nested-island types (`YieldingAutoSection`, and `DeckNavigationSection` for the TileDeck island) that decline
  Up/Down at their edges;
* `decorate_nested`, the one place that binds those islands to ROW WIDGETS instead of frozen numeric indices,
  including a region whose horizontal neighbour is BESIDE it (`nav_exit_left` / `nav_exit_right`);
* `claim_page_scroll_keys`, so the page's own scroll surface is a Tab stop that hands its arrows to the rows
  instead of scrolling itself into a dead end.

A tab strip is NOT a separate section: it is row zero of its page's provider, followed by the current tab body's rows
and the bottom row. Because `ToolbarRowsSection` re-reads its provider on every key press, switching tabs needs no
re-registration — the provider simply returns the new tab's rows.
"""

from __future__ import annotations


from typing import Callable, Iterable

from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.managers import AutoNavigationSection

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


class DeckNavigationSection(YieldingAutoSection):
    """The TileDeck island: an ordinary nested row walk over the deck's own ``nav_rows()``.

    Open stages are INLINE page content, not a modal/keyboard surface: no Tab confinement, no outside-close guard,
    no clamped content edges and no catch-all arrow sink. ``TileDeck.nav_rows()`` (closed grid rows, or the
    concatenated content rows of every open stage top-to-bottom) is walked by the toolkit ``AutoNavigationSection``
    with ``yield_at_edges=True``. Up/Down traverse the declared rows across card boundaries and yield at the deck's
    outer edges to the page rows above/below (ordinary ``ToolbarRowsSection`` hand-off); Right inside a row follows
    the toolkit default (row edge consumed); Home/End map to the first/last content of the deck rows.

    The visible closed rail minis are ordinary focusables outside the declared rows, routed by their real 2D
    placement instead of being a modal surface: Left at a declared row's left edge (including the open-card close
    header row) lands on the nearest visible rail mini by vertical proximity (overlap then nearest center-y), Right on
    a rail mini lands on the nearest visible declared row control across ALL open stages by the same vertical rule,
    Left on a rail mini is consumed, and Up/Down walk the rail minis top-to-bottom, declining at the ends to the page
    row above/below when the parent accepts the nested yield. Open tile/panel chrome keeps the toolkit's normal
    bootstrap; native Qt Tab/Backtab walks everything together with the page.
    """

    @property
    def extra_keys(self) -> frozenset[int]:
        # Home/End are deck keys too; the parent ToolbarRowsSection unions nested extra_keys, so the manager routes
        # them here while the focused widget is owned by the deck slot.
        from PySide6.QtCore import Qt

        return super().extra_keys | frozenset({Qt.Key.Key_Home, Qt.Key.Key_End})

    def navigate(self, key: int, widget: QWidget) -> bool:
        from PySide6.QtCore import Qt

        if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
            return self._focus_content_edge(last=key == Qt.Key.Key_End)
        deck = self._owner
        open_ids = list(deck.open_stages()) if callable(getattr(deck, "open_stages", None)) else []
        if open_ids:
            rail = self._visible_rail(deck)
            if any(widget is mini for mini in rail):
                if key == Qt.Key.Key_Left:
                    return True
                if key == Qt.Key.Key_Right:
                    target = self._nearest_content(deck, open_ids, widget)
                    if target is None:
                        return True
                    self._focus(target)
                    return True
                if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                    return self._walk_rail(deck, rail, widget, key)
            elif key == Qt.Key.Key_Left and self._at_row_left_edge(widget):
                target = self._nearest_rail(deck, rail, widget)
                if target is not None:
                    self._focus(target)
                    return True
        return super().navigate(key, widget)

    def _focus_content_edge(self, *, last: bool) -> bool:
        from sli_ui_toolkit.managers import focus_reason

        rows = self._visual_rows()
        for row in (reversed(rows) if last else rows):
            usable = [member for member in row
                      if isinstance(member, QWidget) and member.isVisible() and member.isEnabled()]
            if not usable:
                continue
            target = usable[-1] if last else usable[0]
            target.setFocus(focus_reason())
            return True
        return False

    # -- spatial rail routing (base-layer geometry, never a modal surface) ----------------------------------------

    @staticmethod
    def _visible_rail(deck) -> list[QWidget]:
        provider = getattr(deck, "_rail_tiles", None)
        if not callable(provider):
            return []
        return [tile for tile in provider()
                if isinstance(tile, QWidget) and tile.isVisible() and tile.isEnabled()]

    def _at_row_left_edge(self, widget: QWidget) -> bool:
        for row in self._visual_rows():
            members = list(row) if isinstance(row, (list, tuple)) else [row]
            for index, member in enumerate(members):
                if member is widget:
                    return index == 0
        return False

    @staticmethod
    def _deck_rect(widget: QWidget, deck):
        from PySide6.QtCore import QPoint, QRect

        try:
            top_left = widget.mapTo(deck, QPoint(0, 0))
        except (RuntimeError, TypeError):
            return None
        size = widget.size()
        if size.width() <= 0 or size.height() <= 0:
            return None
        return QRect(top_left, size)

    @staticmethod
    def _vertical_overlap(a, b) -> bool:
        return min(a.bottom(), b.bottom()) >= max(a.top(), b.top())

    def _nearest_rail(self, deck, rail: list[QWidget], widget: QWidget) -> QWidget | None:
        candidates = []
        for mini in rail:
            rect = self._deck_rect(mini, deck)
            if rect is not None:
                candidates.append((mini, rect))
        if not candidates:
            return None
        reference = self._deck_rect(widget, deck)
        if reference is None:
            return candidates[0][0]
        overlapping = [(mini, rect) for mini, rect in candidates
                       if self._vertical_overlap(reference, rect)]
        pool = overlapping or candidates
        return min(
            pool,
            key=lambda pair: (
                abs(pair[1].center().y() - reference.center().y()),
                pair[1].top(),
                pair[1].left(),
            ),
        )[0]

    @staticmethod
    def _open_content(deck, open_ids: list[str]) -> list[QWidget]:
        controls: list[QWidget] = []
        seen: set[int] = set()
        for open_id in open_ids:
            for row in deck.stage_rows(open_id) or []:
                members = list(row) if isinstance(row, (list, tuple)) else [row]
                for member in members:
                    if (isinstance(member, QWidget) and member.isVisible() and member.isEnabled()
                            and id(member) not in seen):
                        seen.add(id(member))
                        controls.append(member)
        return controls

    def _nearest_content(self, deck, open_ids: list[str], widget: QWidget) -> QWidget | None:
        controls = self._open_content(deck, open_ids)
        if not controls:
            return None
        candidates = []
        for control in controls:
            rect = self._deck_rect(control, deck)
            if rect is not None:
                candidates.append((control, rect))
        if not candidates:
            return controls[0]
        reference = self._deck_rect(widget, deck)
        if reference is None:
            return controls[0]
        overlapping = [(control, rect) for control, rect in candidates
                       if self._vertical_overlap(reference, rect)]
        pool = overlapping or candidates
        return min(
            pool,
            key=lambda pair: (
                abs(pair[1].center().y() - reference.center().y()),
                pair[1].top(),
                pair[1].left(),
            ),
        )[0]

    def _walk_rail(self, deck, rail: list[QWidget], widget: QWidget, key: int) -> bool:
        from PySide6.QtCore import Qt

        positioned = []
        for mini in rail:
            rect = self._deck_rect(mini, deck)
            positioned.append((rect.top() if rect is not None else 0,
                               rect.left() if rect is not None else 0, mini))
        positioned.sort(key=lambda item: (item[0], item[1]))
        ordered = [mini for _, _, mini in positioned]
        index = next((i for i, mini in enumerate(ordered) if mini is widget), -1)
        if index < 0:
            return False
        target_index = index - 1 if key == Qt.Key.Key_Up else index + 1
        if 0 <= target_index < len(ordered):
            self._focus(ordered[target_index])
            return True
        # Rail end: decline so the parent ToolbarRowsSection can move to the page row above/below.
        return False

    @staticmethod
    def _focus(widget: QWidget) -> bool:
        from sli_ui_toolkit.managers import focus_reason

        widget.setFocus(focus_reason())
        return True


def visible_rows(rows: Rows) -> list[QWidget]:
    """The provider's answer as a live, non-None, visible list in visual order."""
    value = rows() if callable(rows) else rows
    return [row for row in value if row is not None and row.isVisible()]


def bands_with_focus(page_root) -> list:
    """A page's navigable ROWS: the layout items that each hold ONE visual band of focusable controls.

    For a page whose rows are not stated one by one (home, download, more) the top level of the layout is usually a
    single wrapper, and declaring that wrapper as a row gave a row with nothing in it - all eight controls of the home
    page stayed outside every row and every arrow was a dead end (measured 2026-12-04). Descending only while a
    container has NO focusable descendant is not enough either: the download page's installer block is one container
    whose controls sit in two columns and a dozen bands, so it became ONE row and Left/Right walked document order from
    a button at y=67 to one at y=459 (measured 2026-12-04: five `wrong` and a `stuck` on the custom-model buttons).

    The rule is geometric, not structural: a container is a row only while its focusable leaves share ONE visual band
    (`group_visual_rows`); otherwise its layout items are visited in order and each becomes a row of its own. A leaf
    control is its own row - the section expands a row that is itself focusable as a row of one.
    """
    from PySide6.QtWidgets import QWidget

    from sli_ui_toolkit.managers import (
        accepts_keyboard_focus,
        group_visual_rows,
        is_scroll_pane,
    )

    def children_in_order(layout) -> list:
        """The layout's widgets in layout order, descending through bare sub-layouts (spacers are skipped)."""
        items = []
        if layout is None:
            return items
        for index in range(layout.count()):
            item = layout.itemAt(index)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                if widget.isVisible():
                    items.append(widget)
            elif item.layout() is not None:
                items.extend(children_in_order(item.layout()))
        return items

    def rows_of(widget) -> list:
        if widget is None or not widget.isVisible():
            return []
        leaves = [child for child in widget.findChildren(QWidget)
                  if accepts_keyboard_focus(child) and child.isVisible() and not is_scroll_pane(child)]
        if not leaves:
            return [widget] if accepts_keyboard_focus(widget) else []
        layout = widget.layout()
        if layout is None or len(group_visual_rows(leaves)) <= 1:
            return [widget]
        rows: list = []
        for child in children_in_order(layout):
            rows.extend(rows_of(child))
        return rows or [widget]

    rows: list = []
    for child in children_in_order(page_root.layout()) if page_root.layout() is not None else [page_root]:
        rows.extend(rows_of(child))
    return rows


def _island_exit(owner, attribute: str):
    """The callable an island's Left/Right edge runs when the host declares a real neighbour BESIDE it.

    A host names that neighbour with ``nav_exit_left`` / ``nav_exit_right`` (a no-argument callable returning
    ``bool``). Without one there is no callback: the toolkit default consumes the row edge (never a custom
    containment contract).
    """
    custom = getattr(owner, attribute, None)
    if callable(custom):
        def _host_exit(*_args, **_kwargs) -> bool:
            return bool(custom())

        return _host_exit
    return None


def decorate_nested(section, nested: Nested, *, tag: str = "page") -> None:
    """Bind nested islands to their ROW WIDGETS on the section the shell built.

    `add_sub_section` takes an index into the live visible rows. An inner tab switch, a hidden stage or a collapsed
    queue card shifts that index between key presses, so the provider is wrapped: on every read it clears old slots
    and re-adds them at the index the current row list actually has. The sections themselves are cached per island —
    a new `AutoNavigationSection` on every keypress would reset its own state.
    """
    from ..widgets.tile_deck.deck import TileDeck

    cache: dict[QWidget, YieldingAutoSection] = {}
    original = section._rows_provider

    def provider() -> list[QWidget]:
        declarations = nested() if callable(nested) else nested
        by_row = {row: widget for row, widget in declarations}
        rows = visible_rows(original)
        pairs = []
        for row in rows:
            widget = by_row.get(row)
            if widget is None:
                continue
            if widget not in cache:
                # A host may declare a HORIZONTAL NEIGHBOUR of the region (`nav_exit_left` / `nav_exit_right`):
                # the process page's preview column stands BESIDE the queue, so Right at the queue's right edge must
                # enter the column and Left at the column's left edge must come back. That is a row-model fact the
                # island owns (its neighbour is not the row above/below, which the parent section can only know as a
                # vertical slot), so the exits are declared on the island WIDGET and read here - never wired as a
                # second registration, which would put the same controls in two graph nodes.
                # The deck is an ordinary yielding auto section too (its open stages are inline page content); it
                # keeps the DeckNavigationSection subclass for Home/End over its declared rows.
                section_type = DeckNavigationSection if isinstance(widget, TileDeck) else YieldingAutoSection
                cache[widget] = section_type(
                    widget, tag=f"{tag}-nested", yield_at_edges=True,
                    on_exit_left=_island_exit(widget, "nav_exit_left"),
                    on_exit_right=_island_exit(widget, "nav_exit_right"),
                )
            pairs.append((row, cache[widget]))
        # BY ROW WIDGET, not by index: the provider re-reads live state and a row may appear or hide between two
        # reads, so an index binding walked the neighbouring row (measured 2026-12-04: the deck's island sat on
        # `generalUpscaleContainer` while `_walk()` had the deck one index later, and Down from the stage's close
        # button left the card for the page behind it).
        section.set_row_sub_sections(pairs)
        return rows

    section._rows_provider = provider
    provider()  # decorate now, as the shell expects, before the first key press


def claim_page_scroll_keys(section, page_root, scroller, *, tag: str = "page") -> None:
    """Make the page's scroll surface a Tab stop whose arrows enter the rows.

    ``procPageScroll`` is an ``OverlayScrollArea``: focusable for Tab, and its own key handler accepts all four arrows
    to scroll. That made it an arrow sink - the one focus stop from which no arrow moved at all (measured 2026-12-04),
    and it is not a landing target either (``is_scroll_pane`` keeps it out of every row), so a person who Tabbed onto
    it was stuck. It must HAND the arrows to the page's rows and never consume them itself.

    The section is the shell's plain ``ToolbarRowsSection``; this wraps the two protocols it already has rather than
    registering a second section (which would put the rows in two graph nodes): ``owns`` claims the page root and its
    scroller, and ``navigate`` bootstraps into the rows the same way ``AutoNavigationSection`` does for a container
    that holds the focus. Only the page's own roots are claimed; a nested pane keeps its own scroll behaviour.
    """
    from PySide6.QtCore import Qt

    from sli_ui_toolkit.managers import focus_reason

    owned = (scroller, page_root)
    base_owns = section.owns
    base_navigate = section.navigate

    def _owned(widget) -> bool:
        return any(widget is candidate for candidate in owned)

    def owns(widget) -> bool:
        return _owned(widget) or base_owns(widget)

    def navigate(key, widget) -> bool:
        if _owned(widget):
            if key == Qt.Key.Key_Up:
                return bool(section.focus_last(reason=focus_reason()))
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Right):
                return bool(section.focus_first(reason=focus_reason()))
            if key == Qt.Key.Key_Left:
                return False            # nothing is to the page's left: let the manager yield it
        return base_navigate(key, widget)

    section.owns = owns
    section.navigate = navigate
