"""Per-page keyboard navigation: one ordered set of rows, owned while current.

The shell owns the order of the *pages* (`src/core/app_navigation.py`); this module owns the rows *inside* a page. A
page declares its regions in visual order once, in `build()`, and a `QObject` parented to the page root registers the
rows when the page (or the inner tab that owns them) becomes current and removes them when it stops being current.

Two shapes are needed:

* `bind_page_rows` — one `ToolbarRowsSection` for a whole page. Rows may be nested: a deck or a queue table occupies
  one row slot, and its nested section declines Up/Down at its edges so the arrow resumes at the neighbouring row.
* `bind_tab_strip` — a tab strip keeps its native Left/Right (so it is NOT an `AutoNavigationSection` or a
  `ToolbarRowsSection`, both of which claim those keys); it declines Up/Down so the manager's neighbour hand-off lands
  in the current tab body. The body's section follows `currentChanged`: old rows are unregistered and the new tab's
  rows registered, in a stable strip → body → footer order.

Arrival is never activation: everything here moves focus with `setFocus`; nothing calls `click()` or `setCurrent*`.
"""

from __future__ import annotations

from typing import Callable, Iterable

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QStackedWidget, QWidget

from sli_ui_toolkit.managers import NavigationManager
from sli_ui_toolkit.ui.managers.navigation_sections import (
    AutoNavigationSection,
    ToolbarRowsSection,
)

# The shell (`src/core/app_navigation.py`) registers the CURRENT TOP-LEVEL page and owns the rail. These sections are
# the page's INNER regions (tab strip → body → footer); they register directly with the one toolkit manager. Calling
# `AppNavigation.register_page` here would unregister the shell's current page section on every tab change — two
# owners fighting over the same graph. The page-side seam for the shell is the `nav_rows`/`decorate_navigation`
# declarations attached to the page widgets by the page builders.

Rows = Iterable[QWidget] | Callable[[], Iterable[QWidget]]
_NESTED = tuple[tuple[QWidget, QWidget], ...]


def _rows_of(rows: Rows) -> list[QWidget]:
    value = rows() if callable(rows) else rows
    return [row for row in value if row is not None]


def _registered_section(owner: QObject):
    """The section the manager actually holds for `owner` (never a second, look-alike object)."""
    for registered_owner, spec in NavigationManager.get_instance()._sections:
        if registered_owner is owner:
            return spec
    return None


class YieldingAutoSection(AutoNavigationSection):
    """An auto section whose rows are the ones the user can actually see.

    The toolkit's `_visual_rows()` uses `isHidden()`, which is False for a control inside a collapsed stage panel;
    such a row is still listed, but its `_focus_in_row()` then rejects every member because none is `isVisible()`.
    The result was a dead Up at the deck's lower edge: the nested section declined, the parent's neighbour jump called
    `focus_last()`, and it failed because the last listed row was invisible. Filtering the row list here keeps both the
    walk and its entry points on the rows that are on screen (a hidden stage opening later re-scans on every key).
    """

    def _visual_rows(self):
        return [
            row for row in super()._visual_rows()
            if any(widget.isVisible() and widget.isEnabled() for widget in row)
        ]


class PageRowsSection(ToolbarRowsSection):
    """A row section whose nested slots follow the LIVE rows.

    `ToolbarRowsSection.add_sub_section` takes a numeric index into the visible rows. A stage checkbox can show a
    parameter section (the deck's own panel, a General row) between two presses, shifting every later index — the
    nested island would then sit over the wrong row. Here the slot is declared by the row WIDGET and re-bound on each
    walk, so the deck and the queue table keep their own slot through layout changes.
    """

    def __init__(self, rows_provider, *, tag: str, nested: _NESTED = ()) -> None:
        super().__init__(rows_provider, tag=tag)
        self._nested_by_row = {row: section for row, section in nested}

    def _walk(self):
        self._sub_sections = {}
        rows = self._rows()
        for index, row in enumerate(rows):
            nested = self._nested_by_row.get(row)
            if nested is not None:
                self._sub_sections[index] = nested
        return [(row, self._sub_sections.get(index)) for index, row in enumerate(rows)]


def _register(owner: QObject, section, *, tag: str, rows: Rows | None = None):
    """Register one INNER region with the toolkit manager (the shell keeps its own page-level node)."""
    NavigationManager.get_instance().register(owner, section)
    return _registered_section(owner) or section


def _unregister(owner: QObject) -> None:
    NavigationManager.get_instance().unregister(owner)


def _focusable(widget: QWidget) -> list[QWidget]:
    """The tab bar's focusable buttons, in visual order (left to right)."""
    return [
        child
        for child in widget.findChildren(QWidget)
        if child.isVisible()
        and child.focusPolicy() & Qt.FocusPolicy.StrongFocus
    ]


class _TabStripSection:
    """A vertical-only section over a tab bar.

    Left/Right belong to `TopTabBar` itself (cursor movement without activation, NAVIGATION.md §18), so this section
    deliberately does not list them in `extra_keys`. Up/Down are declined: the manager hands them to the neighbouring
    section — the current tab's body below, or the region above the strip.
    """

    def __init__(self, bar: QWidget, *, tag: str = "tab-strip") -> None:
        self._bar = bar
        self._tag = tag

    def owns(self, widget: QWidget) -> bool:
        return widget is self._bar or self._bar.isAncestorOf(widget)

    def navigate(self, key: int, widget: QWidget) -> bool:
        return False

    def focus_first(self, ref_x: float | None = None, *, reason: Qt.FocusReason) -> bool:
        buttons = _focusable(self._bar)
        if not buttons:
            return False
        target = min(buttons, key=lambda w: abs(w.mapToGlobal(w.rect().center()).x() - (ref_x or 0)))
        target.setFocus(reason)
        return True

    def focus_last(self, ref_x: float | None = None, *, reason: Qt.FocusReason) -> bool:
        buttons = _focusable(self._bar)
        if not buttons:
            return False
        target = max(buttons, key=lambda w: abs(w.mapToGlobal(w.rect().center()).x() - (ref_x or 0)))
        target.setFocus(reason)
        return True

    @property
    def extra_keys(self) -> frozenset[int]:
        return frozenset()


class _Group:
    """One registered section and the widgets it needs to be rebuilt."""

    def __init__(
        self,
        owner: QObject,
        rows: Rows | None,
        *,
        tag: str,
        nested: _NESTED = (),
        section=None,
    ) -> None:
        self.owner = owner
        self.rows = rows
        self.tag = tag
        self.nested = nested
        self.section = section
        self.active = False

    def enable(self) -> None:
        if self.active:
            return
        if self.section is not None and self.rows is None:
            _register(self.owner, self.section, tag=self.tag)
        else:
            nested = tuple(
                (row, YieldingAutoSection(widget, tag=f"{self.tag}-nested", yield_at_edges=True))
                for row, widget in self.nested
            )
            _register(
                self.owner,
                PageRowsSection(lambda: _rows_of(self.rows), tag=self.tag, nested=nested),
                tag=self.tag,
            )
        self.active = True

    def disable(self) -> None:
        if not self.active:
            return
        _unregister(self.owner)
        self.active = False


class PageNavigation(QObject):
    """Own a page's sections and their current/not-current lifecycle.

    The controller is parented to the page root, so it cannot be collected when the plain page builder is discarded.
    Every ancestor stack (outer page stack and inner tab stack) is watched: a section is live only while its owner is
    visible. On a change ALL groups are unregistered and the active ones re-registered in declaration order — that
    keeps the manager's neighbour chain stable when a tab body is swapped.
    """

    def __init__(self, root: QWidget, *, parent: QObject | None = None) -> None:
        super().__init__(parent or root)
        self._root = root
        self._groups: list[_Group] = []
        self._tab_host = None
        self._body_index: dict[int, int] = {}
        self._footer_index: int | None = None
        self._watching = False
        self._signature: tuple[object, ...] | None = None

    def add_rows(self, owner: QObject, rows: Rows, *, tag: str, nested: _NESTED = ()) -> None:
        self._groups.append(_Group(owner, rows, tag=tag, nested=nested))

    def add_strip(self, bar: QWidget, *, tag: str) -> None:
        self._groups.append(_Group(bar, None, tag=tag, section=_TabStripSection(bar, tag=tag)))

    def add_tab_body(self, index: int, owner: QObject, rows: Rows, *, tag: str, nested: _NESTED = ()) -> None:
        self._body_index[index] = len(self._groups)
        self.add_rows(owner, rows, tag=tag, nested=nested)

    def add_footer(self, owner: QObject, rows: Rows, *, tag: str) -> None:
        self._footer_index = len(self._groups)
        self.add_rows(owner, rows, tag=tag)

    def watch_tab_host(self, host) -> None:
        self._tab_host = host

    def install(self) -> None:
        if self._watching:
            return
        self._watching = True
        seen: set[int] = set()
        widget: QWidget | None = self._root
        while widget is not None:
            stack = widget.parentWidget()
            if isinstance(stack, QStackedWidget) and id(stack) not in seen:
                seen.add(id(stack))
                stack.currentChanged.connect(self.refresh)
            widget = stack
        if self._tab_host is not None:
            self._tab_host.currentChanged.connect(self.refresh)
        self._root.installEventFilter(self)
        self.refresh()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self._root and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            # Qt has not finished publishing child visibility when Show arrives; decide on the next tick.
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self.refresh)
        return False

    def refresh(self, *_args) -> None:
        from shiboken6 import isValid

        # A queued refresh can land after the test harness swept a top-level widget (or a window closed on Hide):
        # touching a deleted C++ page from a timer callback raises inside the event loop, where no test can catch it.
        # A dead page has no current regions, so an empty signature is the only correct answer.
        try:
            if not isValid(self) or not isValid(self._root):
                self._signature = ()
                return
        except RuntimeError:
            self._signature = ()
            return
        if not self._root.isVisible():
            signature: tuple[object, ...] = ()
        else:
            active: list[int] = []
            if self._tab_host is not None and self._body_index:
                index = self._tab_host.currentIndex()
                active.append(0)  # the strip is always the first group
                body = self._body_index.get(index)
                if body is not None:
                    active.append(body)
                if self._footer_index is not None:
                    active.append(self._footer_index)
            else:
                active = list(range(len(self._groups)))
            signature = tuple(active)
        if signature == self._signature:
            return
        for group in self._groups:
            group.disable()
        for index in signature:
            self._groups[index].enable()
        self._signature = signature


def decorate_nested(section, rows: Iterable[QWidget], nested: _NESTED, *, tag: str = "page") -> None:
    """The page-side `decorate_navigation(section)` seam for a shell-owned row section.

    The shell calls this once per registration with its `ToolbarRowsSection`. Sub-sections address visible rows, so
    the index is resolved from the same ordered list the section will walk — a hidden stage row must not shift the
    deck into the slot above it.
    """
    visible = [row for row in rows if row is not None and row.isVisible()]
    for row, widget in nested:
        if row not in visible:
            continue
        section.add_sub_section(
            visible.index(row),
            YieldingAutoSection(widget, tag=f"{tag}-nested", yield_at_edges=True),
        )


def bind_page_rows(page_root: QWidget, rows: Rows, *, tag: str, nested: _NESTED = ()) -> PageNavigation:
    """One row section for a whole page, registered only while the page is current."""
    controller = PageNavigation(page_root)
    controller.add_rows(page_root, rows, tag=tag, nested=nested)
    controller.install()
    setattr(page_root, "_page_navigation", controller)
    return controller


def bind_tab_strip(
    page_root: QWidget,
    host,
    bodies: Iterable[tuple[int, QWidget, Rows, str, _NESTED]],
    *,
    tag: str,
    footer: tuple[QObject, Rows, str] | None = None,
) -> PageNavigation:
    """A native-Left/Right strip plus a body section following `currentChanged`, and an optional footer row."""
    controller = PageNavigation(page_root)
    bar = host.tab_bar if not callable(getattr(host, "tab_bar", None)) else host.tab_bar()
    controller.add_strip(bar, tag=f"{tag}-strip")
    for index, owner, rows, body_tag, nested in bodies:
        controller.add_tab_body(index, owner, rows, tag=body_tag, nested=nested)
    if footer is not None:
        controller.add_footer(footer[0], footer[1], tag=footer[2])
    controller.watch_tab_host(host)
    controller.install()
    setattr(page_root, "_page_navigation", controller)
    return controller
