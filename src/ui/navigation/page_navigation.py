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
    """The TileDeck island's ONE keyboard owner (the card contract, ``NAVIGATION.md`` §1/§2.4/§18).

    The tile widget no longer consumes arrows or Home/End; this nested section does. Panel controls are handed to the
    toolkit row walk (`AutoNavigationSection`) over the deck's own ``nav_rows()`` bands, so the narrow-pair tolerance
    and the grouped rows stay the single declaration. Around that walk it owns the deck-specific axes:

    * closed grid: the visual tile rows, Home/End over the first/last tile, Up/Down yield at the deck edge;
    * open stage: the open card is ONE keyboard surface (NAVIGATION §2.5). The rail column sits to the LEFT of the
      open card in the live layout, so the horizontal axis follows that geometry: content rows keep Up/Down (clamped
      at the first/last row) and Left/Right within a row; Left at a row's left edge moves to the rail cursor and
      Right at its right edge stays. The rail is a vertical axis; Right from the rail enters the open card's first
      content control, Left stays on the rail, and its Up/Down edges consume instead of reaching the page. Left from
      the open card's chrome (tile/close/panel) returns to the rail cursor and its other arrows consume. No arrow ever
      reaches a page control while a stage is open; Tab/Backtab run on the deck's own ``focusNextPrevChild`` ring,
      never through the page.
    """

    @property
    def extra_keys(self) -> frozenset[int]:
        # Home/End are deck keys too; the parent ToolbarRowsSection unions nested extra_keys, so the manager routes
        # them here while the focused tile/panel control is owned by the deck slot.
        from PySide6.QtCore import Qt

        return frozenset({Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End})

    def navigate(self, key: int, widget: QWidget) -> bool:
        from PySide6.QtCore import Qt

        deck = self._owner
        current = getattr(deck, "current", None)
        open_id = current() if callable(current) else None
        if open_id is None:
            if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
                return self._focus_visual_edge(last=key == Qt.Key.Key_End)
            return super().navigate(key, widget)

        rail = self._rail(deck)
        rows = self._open_rows(deck)

        if any(widget is mini for mini in rail):
            index = next(i for i, mini in enumerate(rail) if mini is widget)
            if key == Qt.Key.Key_Up:
                if index > 0:
                    self._focus_tile(rail[index - 1], deck)
                return True
            if key == Qt.Key.Key_Down:
                if index + 1 < len(rail):
                    self._focus_tile(rail[index + 1], deck)
                return True
            if key == Qt.Key.Key_Right:
                self._focus_open_content_edge(last=False)
                return True
            if key == Qt.Key.Key_Left:
                return True
            if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
                target = rail[0] if key == Qt.Key.Key_Home else rail[-1]
                self._focus_tile(target, deck)
                return True
            return True

        row_index, col_index, row = self._row_position(rows, widget)
        if row_index >= 0:
            if key == Qt.Key.Key_Home:
                self._focus_open_content_edge(last=False)
                return True
            if key == Qt.Key.Key_End:
                self._focus_open_content_edge(last=True)
                return True
            if key == Qt.Key.Key_Up:
                if row_index > 0:
                    super().navigate(key, widget)
                return True
            if key == Qt.Key.Key_Down:
                if row_index < len(rows) - 1:
                    super().navigate(key, widget)
                return True
            if key == Qt.Key.Key_Left:
                if col_index == 0:
                    self._focus_rail_cursor(deck, rail)
                else:
                    super().navigate(key, widget)
                return True
            if key == Qt.Key.Key_Right:
                if col_index + 1 < len(row):
                    super().navigate(key, widget)
                return True
            return True

        if self._is_open_chrome(deck, open_id, widget) or self._in_open_deck(deck, open_id, widget):
            if key == Qt.Key.Key_Left:
                self._focus_rail_cursor(deck, rail)
            # Right/Up/Down/Home/End on the open chrome stay put: the chrome is a Tab stop, not a traversal row,
            # and no chrome arrow may jump across the card or out to the page.
            return True

        # Any other descendant of the open deck is an arrow sink: consume, never reach the page behind the card.
        return True

    @staticmethod
    def _row_position(rows: list[list[QWidget]], widget: QWidget) -> tuple[int, int, list[QWidget]]:
        for row_index, row in enumerate(rows):
            for col_index, member in enumerate(row):
                if member is widget:
                    return row_index, col_index, row
        return -1, -1, []

    @staticmethod
    def _in_open_deck(deck, open_id: str, widget: QWidget) -> bool:
        tile_of = getattr(deck, "tile", None)
        tile = tile_of(open_id) if callable(tile_of) else None
        if tile is None:
            return False
        try:
            return widget is tile or widget is deck or tile.isAncestorOf(widget)
        except RuntimeError:
            return False

    def _in_open_panel_rows(self, widget: QWidget) -> bool:
        for row in self._open_rows(self._owner):
            if any(member is widget for member in row):
                return True
        return False

    @staticmethod
    def _rail(deck) -> list[QWidget]:
        provider = getattr(deck, "_rail_tiles", None)
        if not callable(provider):
            return []
        return [tile for tile in provider() if tile.isVisible() and tile.isEnabled()]

    def _is_open_chrome(self, deck, open_id: str, widget: QWidget) -> bool:
        tile_of = getattr(deck, "tile", None)
        tile = tile_of(open_id) if callable(tile_of) else None
        if tile is None:
            return False
        close = getattr(tile, "_close", None)
        panel_of = getattr(tile, "panel", None)
        panel = panel_of() if callable(panel_of) else None
        return widget is tile or widget is close or widget is panel

    @staticmethod
    def _focus(widget: QWidget) -> bool:
        from sli_ui_toolkit.managers import focus_reason

        widget.setFocus(focus_reason())
        return True

    def _focus_tile(self, tile: QWidget, deck) -> bool:
        if tile.state() == "mini":
            deck._rail_focus = tile.tile_id()
        return self._focus(tile)

    def _focus_rail_cursor(self, deck, rail: list[QWidget]) -> bool:
        if not rail:
            return False
        target = None
        cursor = getattr(deck, "_rail_focus", None)
        tile_of = getattr(deck, "tile", None)
        if callable(tile_of) and cursor is not None:
            candidate = tile_of(cursor)
            if candidate in rail:
                target = candidate
        if target is None:
            target = rail[0]
        return self._focus_tile(target, deck)

    @staticmethod
    def _open_rows(deck) -> list[list[QWidget]]:
        provider = getattr(deck, "nav_rows", None)
        if not callable(provider):
            return []
        rows: list[list[QWidget]] = []
        for row in provider() or []:
            members = list(row) if isinstance(row, (list, tuple)) else [row]
            usable = [member for member in members
                      if isinstance(member, QWidget) and member.isVisible() and member.isEnabled()]
            if usable:
                rows.append(usable)
        return rows

    def _focus_open_content_edge(self, *, last: bool) -> bool:
        rows = self._open_rows(self._owner)
        if not rows:
            return False
        row = rows[-1] if last else rows[0]
        return self._focus(row[-1] if last else row[0])

    def _focus_visual_edge(self, *, last: bool) -> bool:
        rows = self._visual_rows()
        if not rows:
            return False
        row = rows[-1] if last else rows[0]
        usable = [member for member in row
                  if isinstance(member, QWidget) and member.isVisible() and member.isEnabled()]
        if not usable:
            return False
        return self._focus(usable[-1] if last else usable[0])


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
    """The callable an island's Left/Right edge runs: the host's neighbour, else the ``nav_contain`` answer.

    ``nav_contain`` is the "an open region keeps the keyboard" contract (the deck). A host that instead has a real
    neighbour BESIDE the region names it with ``nav_exit_left`` / ``nav_exit_right``. Both are no-argument callables
    returning ``bool``; a declined exit returns ``False`` and the row section then consumes the edge as before.
    """
    custom = getattr(owner, attribute, None)
    if callable(custom):
        def _host_exit(*_args, **_kwargs) -> bool:
            return bool(custom())

        return _host_exit

    def _contain(*_args, _owner=owner, **_kwargs) -> bool:
        return bool(getattr(_owner, "nav_contain", lambda: False)())

    return _contain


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
                # A host may declare that it CONTAINS the keyboard while it is open (`nav_contain`): the deck answers
                # true while a stage is open, so an arrow at the panel's right edge stays inside the panel instead of
                # jumping to the neighbouring tile (measured 2026-12-04: 2 leaks at that edge).
                #
                # A host may also declare a HORIZONTAL NEIGHBOUR of the region (`nav_exit_left` / `nav_exit_right`):
                # the process page's preview column stands BESIDE the queue, so Right at the queue's right edge must
                # enter the column and Left at the column's left edge must come back. That is a row-model fact the
                # island owns (its neighbour is not the row above/below, which the parent section can only know as a
                # vertical slot), so the exits are declared on the island WIDGET and read here - never wired as a
                # second registration, which would put the same controls in two graph nodes.
                # The deck owns arrows/Home/End itself (its cards, rail and panel rows) through DeckNavigationSection;
                # every other island keeps the plain yielding auto section.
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
