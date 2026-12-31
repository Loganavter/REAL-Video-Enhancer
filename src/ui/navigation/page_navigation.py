"""Canonical navigation declarations for RVE pages and host widgets.

RVE declares layout data only — :class:`NavigationRegion` rows of :class:`NavigationControl` leaves with
declared capabilities/actions.  The toolkit :class:`NavigationManager` owns every navigation key, edge policy,
Tab/Backtab, activation auto-repeat and focus restore.  There are no widget ``keyPressEvent``/``eventFilter``
arrow handlers, no custom ``navigate`` callbacks, no ``extra_keys`` and no legacy section registrations here.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence, cast

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.managers import (
    ControlCapability,
    NavigationControl,
    NavigationNode,
    NavigationRegion,
    accepts_keyboard_focus,
    focus_reason,
    group_visual_rows,
    is_scroll_pane,
)

#: Authoritative rows callables: an empty region must not fall back to auto-scanning the owner.
NO_SCAN = cast(QWidget, object())

Rows = Iterable[Sequence[QWidget]]
RowSpecs = Iterable[object]


# ---------------------------------------------------------------------------
# Focus/rows helpers (pure data, no key handling)
# ---------------------------------------------------------------------------


def usable(widget: object) -> bool:
    """Whether *widget* is a live, visible, enabled keyboard focus target."""
    if not isinstance(widget, QWidget):
        return False
    try:
        return bool(
            widget.isVisible()
            and widget.isEnabled()
            and not widget.isHidden()
            and (
                accepts_keyboard_focus(widget)
                or widget.focusPolicy() == Qt.FocusPolicy.ClickFocus
            )
        )
    except RuntimeError:
        return False


def _widget_x(widget: QWidget) -> float:
    try:
        return float(widget.mapToGlobal(QPoint(0, 0)).x() + widget.width() / 2.0)
    except Exception:
        return 0.0


def _focusable_leaves(container: QWidget) -> list[QWidget]:
    if not isinstance(container, QWidget):
        return []
    try:
        if not container.isVisible() or not container.isEnabled():
            return []
    except RuntimeError:
        return []
    if usable(container):
        return [container]
    leaves = [
        child
        for child in container.findChildren(QWidget)
        if child is not container
        and usable(child)
        and not is_scroll_pane(child)
    ]
    if leaves:
        return sorted(leaves, key=_widget_x)
    return []


def read_only_scroll(pane: QWidget, command: str) -> None:
    """Scroll a read-only pane by the canonical PAGE_SCROLL command (page/home/end)."""
    bar_fn = getattr(pane, "verticalScrollBar", None)
    if not callable(bar_fn):
        return
    try:
        bar = bar_fn()
    except Exception:
        return
    if bar is None:
        return
    try:
        page_step = getattr(bar, "pageStep", None)
        if callable(page_step):
            step = max(1, int(page_step()))
        else:
            step = max(1, int(pane.height()) // 2)
        value = int(bar.value())
        if command == "home":
            target = int(bar.minimum())
        elif command == "end":
            target = int(bar.maximum())
        elif command == "page-up":
            target = value - step
        elif command == "page-down":
            target = value + step
        else:
            return
        bar.setValue(max(int(bar.minimum()), min(int(bar.maximum()), target)))
    except Exception:
        return


def read_only_scroll_control(pane: QWidget) -> NavigationControl:
    """Declare a read-only scroll pane: PageUp/PageDown/Home/End scroll; Up/Down leave the pane."""
    return NavigationControl(
        pane,
        capabilities={ControlCapability.PAGE_SCROLL},
        on_page_scroll=lambda command, pane=pane: read_only_scroll(pane, command),
    )


def page_control(widget: QWidget, *, scroll_panes: Iterable[QWidget] = ()) -> NavigationControl:
    if any(widget is pane for pane in scroll_panes):
        return read_only_scroll_control(widget)
    return NavigationControl(widget)


def _coerce(widget: object, control_factory: Callable[[QWidget], NavigationControl] | None):
    if isinstance(widget, NavigationControl):
        return widget if usable(widget.widget) else None
    if not isinstance(widget, QWidget) or not usable(widget):
        return None
    control = control_factory(widget) if control_factory is not None else NavigationControl(widget)
    return control


def _coerce_leaves(
    leaves: Sequence[QWidget],
    control_factory: Callable[[QWidget], NavigationControl] | None,
) -> list[NavigationControl]:
    controls: list[NavigationControl] = []
    for leaf in leaves:
        ctrl = _coerce(leaf, control_factory)
        if ctrl is not None:
            controls.append(ctrl)
    return controls


def row_controls(
    row_specs: RowSpecs | Callable[[], RowSpecs],
    *,
    control_factory: Callable[[QWidget], NavigationControl] | None = None,
) -> list[list[NavigationControl]]:
    """Expand declared row containers into canonical rows of usable NavigationControls.

    An explicit band (a list/tuple) is one horizontal row and never descends into its leaf widgets. A single
    container is grouped by geometry with :func:`group_visual_rows`: vertically stacked controls are separate
    Up/Down rows, and side-by-side controls at the same y stay one Left/Right row.
    """
    specs = row_specs() if callable(row_specs) else row_specs
    rows: list[list[NavigationControl]] = []
    for item in specs or ():
        if item is None:
            continue
        if isinstance(item, (list, tuple)):
            controls: list[NavigationControl] = []
            for entry in item:
                if entry is None:
                    continue
                if isinstance(entry, NavigationControl):
                    candidates = [entry] if usable(entry.widget) else []
                elif isinstance(entry, QWidget):
                    # An explicit band already names its leaf controls (e.g. the preview bar order); never
                    # descend into a leaf that hosts other widgets (the video pane hosts the whole preview).
                    candidates = _coerce_leaves([entry] if usable(entry) else [], control_factory)
                else:
                    candidates = []
                controls.extend(candidates)
            if controls:
                rows.append(controls)
            continue
        if isinstance(item, NavigationControl):
            if usable(item.widget):
                rows.append([item])
            continue
        if not isinstance(item, QWidget):
            continue
        for band in group_visual_rows(_focusable_leaves(item)):
            controls = _coerce_leaves(band, control_factory)
            if controls:
                rows.append(controls)
    return rows


def resolve_region_rows(region: NavigationRegion) -> list[list[NavigationControl]]:
    """Resolve one of our declared regions to its currently usable control rows."""
    raw = region.rows() if callable(region.rows) else region.rows
    rows: list[list[NavigationControl]] = []
    for item in raw or ():
        members = list(item) if isinstance(item, (list, tuple)) else [item]
        controls: list[NavigationControl] = []
        for member in members:
            if isinstance(member, NavigationControl) and usable(member.widget):
                controls.append(member)
            elif isinstance(member, QWidget) and usable(member):
                controls.append(NavigationControl(member))
        if controls:
            rows.append(controls)
    return rows


def first_row(rows: Sequence[Sequence[NavigationControl]]) -> list[list[NavigationControl]]:
    for row in rows:
        usable_controls = [control for control in row if usable(control.widget)]
        if usable_controls:
            return [usable_controls]
    return []


def last_row(rows: Sequence[Sequence[NavigationControl]]) -> list[list[NavigationControl]]:
    for row in reversed(rows):
        usable_controls = [control for control in row if usable(control.widget)]
        if usable_controls:
            return [usable_controls]
    return []


def controls_for_rows_provider(
    provider: Callable[[], Sequence[Sequence[NavigationControl]]],
) -> Callable[[], list[list[NavigationControl]]]:
    return lambda: [list(row) for row in provider() if row]


def container_rows_provider(
    containers: RowSpecs | Callable[[], RowSpecs],
    *,
    scroll_panes: Iterable[QWidget] = (),
) -> Callable[[], list[list[NavigationControl]]]:
    panes = tuple(scroll_panes)

    def _factory(widget: QWidget) -> NavigationControl:
        return page_control(widget, scroll_panes=panes)

    return lambda: row_controls(containers, control_factory=_factory)


def region(
    region_id: str,
    rows: RowSpecs | Callable[[], Sequence[Sequence[NavigationControl]]],
    *,
    edges: dict[str, str] | None = None,
    layout: str = "rows",
) -> NavigationRegion:
    return NavigationRegion(
        layout=layout,
        rows=rows,
        container=NO_SCAN,
        id=region_id,
        edges=edges or {},
    )


def is_proxy_region(region: NavigationRegion) -> bool:
    rid = region.id or ""
    return rid.endswith("-entry") or rid in {"rail-target", "page-all", "queue-return",
                                              "proc-scroller"}


def owning_regions(regions: Sequence[NavigationRegion]) -> list[NavigationRegion]:
    return [item for item in regions if not is_proxy_region(item)]


def owning_rows(regions: Sequence[NavigationRegion]) -> list[list[NavigationControl]]:
    rows: list[list[NavigationControl]] = []
    for item in owning_regions(regions):
        rows.extend(resolve_region_rows(item))
    return rows


def all_controls_rows(
    regions: Sequence[NavigationRegion],
    *,
    exclude_ids: Iterable[str] = (),
) -> Callable[[], list[list[NavigationControl]]]:
    """A target-only provider listing the controls of *regions* (proxy ids open the node)."""
    skip = set(exclude_ids)

    def _rows() -> list[list[NavigationControl]]:
        seen: set[int] = set()
        out: list[list[NavigationControl]] = []
        for item in regions:
            if item.id in skip or item.id is None:
                continue
            row_list: list[list[NavigationControl]] = []
            for row in resolve_region_rows(item):
                fresh = []
                for control in row:
                    if id(control.widget) in seen:
                        continue
                    seen.add(id(control.widget))
                    fresh.append(control)
                if fresh:
                    row_list.append(fresh)
            out.extend(row_list)
        return out

    return _rows


def declare_page_surface(manager, owner: QWidget, regions: Sequence[NavigationRegion]) -> NavigationNode:
    """Declare one page's canonical base surface."""
    return manager.declare_surface(owner, regions, kind="base")


def refresh_page_surface(owner: QWidget) -> None:
    """Re-declare an already-declared page surface so it sits above later toolkit widget base layers."""
    if not isinstance(owner, QWidget):
        return
    getter = getattr(owner, "navigation_regions", None)
    if not callable(getter):
        return
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    if not any(layer.owner is owner for layer in manager.layers):
        return
    manager.declare_surface(owner, getter(), kind="base")


# ---------------------------------------------------------------------------
# TileDeck canonical declaration
# ---------------------------------------------------------------------------


def _deck_control(deck, widget: QWidget, *, is_close: bool = False, is_mini: bool = False) -> NavigationControl:
    from ..widgets.tile_deck.deck import DeckTile

    on_escape = lambda: deck.navigation_escape()  # noqa: E731
    idle_kwargs = {
        "capabilities": {ControlCapability.IDLE_ARROWS},
        "idle_keys": {int(Qt.Key.Key_Home), int(Qt.Key.Key_End)},
        "on_idle_key": lambda key: deck.navigation_content_edge(last=key == int(Qt.Key.Key_End)),
    }
    if isinstance(widget, DeckTile):
        capabilities = {ControlCapability.ACTIVATION, ControlCapability.IDLE_ARROWS}
        return NavigationControl(
            widget,
            capabilities=capabilities,
            idle_keys={int(Qt.Key.Key_Home), int(Qt.Key.Key_End)},
            on_activate=lambda widget=widget: deck.navigation_activate_tile(widget),
            on_idle_key=lambda key: deck.navigation_content_edge(last=key == int(Qt.Key.Key_End)),
            on_caret=lambda _key: False,
            on_escape=on_escape,
        )
    if is_close:
        return NavigationControl(
            widget,
            capabilities={ControlCapability.ACTIVATION, ControlCapability.IDLE_ARROWS},
            idle_keys={int(Qt.Key.Key_Home), int(Qt.Key.Key_End)},
            on_activate=lambda widget=widget: widget.click(),
            on_idle_key=lambda key: deck.navigation_content_edge(last=key == int(Qt.Key.Key_End)),
            on_caret=lambda _key: False,
            on_escape=on_escape,
        )
    return NavigationControl(
        widget,
        capabilities={ControlCapability.IDLE_ARROWS},
        idle_keys={int(Qt.Key.Key_Home), int(Qt.Key.Key_End)},
        on_idle_key=lambda key: deck.navigation_content_edge(last=key == int(Qt.Key.Key_End)),
        on_caret=lambda _key: False,
        on_escape=on_escape,
    )


def _deck_content_rows(deck) -> list[list[NavigationControl]]:
    rows: list[list[NavigationControl]] = []
    for raw_row in deck.keyboard_rows():
        members = list(raw_row) if isinstance(raw_row, (list, tuple)) else [raw_row]
        controls: list[NavigationControl] = []
        for member in members:
            if not isinstance(member, QWidget) or not usable(member):
                continue
            controls.append(_deck_control(deck, member))
        if controls:
            rows.append(controls)
    return rows


def _deck_rail_rows(deck) -> list[list[NavigationControl]]:
    if not deck.open_stages():
        return []
    rows: list[list[NavigationControl]] = []
    for tile in deck._rail_tiles():
        if usable(tile):
            rows.append([_deck_control(deck, tile, is_mini=True)])
    return rows


def _deck_chrome_widgets(deck, kind: str) -> list[QWidget]:
    widgets: list[QWidget] = []
    for tile_id in deck.open_stages():
        tile = deck.tile(tile_id)
        if tile is None:
            continue
        if kind == "tile":
            widgets.append(tile)
        elif kind == "panel":
            panel = tile.panel()
            if panel is not None:
                widgets.append(panel)
        elif kind == "scroll":
            scroll = tile.scroll_area()
            if scroll is not None:
                widgets.append(scroll)
    return [widget for widget in widgets if usable(widget)]


def deck_regions(
    deck,
    *,
    deck_id: str = "deck",
    rail_id: str = "deck-rail",
    above_entry_id: str = "page-above-entry",
    below_entry_id: str = "page-below-entry",
    left_edge: str = "rail-target",
) -> list[NavigationRegion]:
    """Declare the deck, its rail column, open-card chrome and target-only entry proxies."""
    def content_rows() -> list[list[NavigationControl]]:
        return _deck_content_rows(deck)

    def rail_rows() -> list[list[NavigationControl]]:
        return _deck_rail_rows(deck)

    def chrome_rows(kind: str) -> Callable[[], list[list[NavigationControl]]]:
        def _rows() -> list[list[NavigationControl]]:
            return [[_deck_control(deck, widget)] for widget in _deck_chrome_widgets(deck, kind)]
        return _rows

    top_entry_rows = lambda: first_row(_deck_content_rows(deck))  # noqa: E731
    bottom_entry_rows = lambda: last_row(_deck_content_rows(deck))  # noqa: E731

    return [
        region(deck_id, content_rows, edges={
            "up": above_entry_id,
            "down": below_entry_id,
            "left": rail_id,
            "right": "consume",
        }),
        region(rail_id, rail_rows, edges={
            "up": above_entry_id,
            "down": below_entry_id,
            "left": "consume",
            "right": deck_id,
        }, layout="side-column"),
        region(f"{deck_id}-tile", chrome_rows("tile"), edges={
            "up": f"{deck_id}-bottom-entry",
            "down": f"{deck_id}-top-entry",
            "right": f"{deck_id}-top-entry",
            "left": "consume",
        }),
        region(f"{deck_id}-panel", chrome_rows("panel"), edges={
            "up": f"{deck_id}-bottom-entry",
            "down": f"{deck_id}-top-entry",
            "right": f"{deck_id}-top-entry",
            "left": "consume",
        }),
        region(f"{deck_id}-scroll", chrome_rows("scroll"), edges={
            "up": f"{deck_id}-bottom-entry",
            "down": f"{deck_id}-top-entry",
            "right": f"{deck_id}-top-entry",
            "left": "consume",
        }),
        region(f"{deck_id}-self", lambda: [[_deck_control(deck, deck)]] if usable(deck) else [],
               edges={
                   "up": f"{deck_id}-bottom-entry",
                   "down": f"{deck_id}-top-entry",
                   "right": f"{deck_id}-top-entry",
                   "left": "consume",
               }),
        region(f"{deck_id}-top-entry", top_entry_rows),
        region(f"{deck_id}-bottom-entry", bottom_entry_rows),
    ]


# ---------------------------------------------------------------------------
# Page band layout helper (home/download pages)
# ---------------------------------------------------------------------------


def bands_with_focus(page_root) -> list[QWidget]:
    """A page's navigable ROWS as layout containers, each holding one visual band of focusable leaves."""
    def children_in_order(layout) -> list:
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
    layout = page_root.layout() if page_root is not None else None
    for child in children_in_order(layout) if layout is not None else [page_root]:
        rows.extend(rows_of(child))
    return rows
