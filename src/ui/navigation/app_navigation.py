"""The app's ONE navigation graph: rail, current page, and the hand-off between them.

BlinkTable keeps its shell sections in ``core/app_shell_navigation.py`` instead of scattering
``NavigationManager.register()`` calls across startup.  This module is that single owner for RVE.  Registration
order is the traversal order: the rail is registered first (top), the current page second (below it), and every
other page is UNREGISTERED — a hidden page must never become a Down target from the rail.

Installed from the app's main entry point (and, idempotently, from ``MainWindow.__init__`` so the live harness,
which builds the window directly rather than running ``main()``, walks the same graph).  Importing this module
never needs a ``QApplication``, and ``install(None)`` is a no-op returning ``None``.

Contract the pages wave (app-nav-pages) codes against:

* ``register_page(owner, rows, *, tag="")`` returns the ``ToolbarRowsSection`` it builds, so a page can attach
  nested sub-sections with ``section.add_sub_section(index, section)``.  ``rows`` is an ordered list of row
  *containers*; a zero-arg callable returning that list is accepted for dynamic (tab-body) rows.
* Only the shell calls it, on each ``switchTo*Page``, with rows from ``page.nav_rows()``.  A page that declares
  nothing still gets a cached section when it supplies rows itself.  An optional ``page.decorate_navigation(section)``
  hook is called once, right after the section is built, for nested sub-sections.
* ``unregister_page(owner)`` removes the section from the manager but keeps the declaration, so switching back
  restores the same section — including its nested sub-sections — instead of rebuilding it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # pragma: no cover - annotations only; importing this module needs no Qt
    from PySide6.QtWidgets import QWidget

_NAV_ATTR = "_app_navigation"
_RAIL_BUTTON_NAMES = ("homeBtn", "processBtn", "settingsBtn", "downloadBtn")
#: The page each rail button opens (`MainWindow.switchTo*Page` -> `switch_page(name)`). Left off a page returns to ITS
#: button; a page with no button ("more") has no entry and falls back to the first one.
_RAIL_BUTTON_FOR_PAGE = {"home": "homeBtn", "proc": "processBtn", "settings": "settingsBtn",
                         "download": "downloadBtn"}


def _manager():
    """The toolkit's process-wide owner, imported lazily so this module imports with no Qt."""
    from sli_ui_toolkit.managers import NavigationManager

    return NavigationManager.get_instance()


def _rail_section(buttons: list, on_exit_right: Callable[..., bool]):
    """A ``ToolbarRowsSection`` whose ROWS ARE the four rail buttons.

    The toolkit's base section looks for focusable *descendants* of a row, which is right for a toolbar row
    container but wrong for the rail: those buttons are the leaves themselves (they are painted by the toolkit
    and have no focusable children).  Wrapping them with ``as_nav_row`` would reparent them out of the rail's
    layout, so this narrow override teaches the base section that a button row's only focusable item is the
    button.  Everything else — visual y ordering, edge yielding, Left/Right, exit callables — stays the base
    implementation's.
    """
    from sli_ui_toolkit.managers import ToolbarRowsSection
    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    class _RailRowsSection(ToolbarRowsSection):
        @staticmethod
        def _focusable(row):
            return [row] if accepts_keyboard_focus(row) else []

    return _RailRowsSection(lambda: list(buttons), tag="app-rail", on_exit_right=on_exit_right)


def _page_section(provider: Callable[[], list], on_exit_left: Callable[..., bool], tag: str):
    from sli_ui_toolkit.managers import ToolbarRowsSection

    return ToolbarRowsSection(provider, tag=tag or "app-page", on_exit_left=on_exit_left)


def install(window) -> "AppNavigation | None":
    """Install the one graph for *window* and return it; ``None`` when there is no window.

    Idempotent: every entry point (the app's ``main``, the live harness, a test that builds ``MainWindow``
    directly) may call it, and the window keeps the single owner it first got.
    """
    if window is None:
        return None
    existing = getattr(window, _NAV_ATTR, None)
    if isinstance(existing, AppNavigation) and existing._window is window:
        return existing
    nav = AppNavigation(window)
    setattr(window, _NAV_ATTR, nav)
    return nav


class AppNavigation:
    """The ordered rail/page graph owned by one window."""

    def __init__(self, window) -> None:
        self._window = window
        self._manager = _manager()
        #: owner → {"section": ToolbarRowsSection, "rows": declaration}.  Kept after unregister so a switch
        #: back reuses the same section (and any sub-sections a page attached to it).
        self._pages: dict[Any, dict[str, Any]] = {}
        self._current_page = None
        handles = getattr(window, "page_handles", None)
        self._menu = getattr(handles, "menu", None)
        self._buttons = {
            name: button for name in _RAIL_BUTTON_NAMES
            if (button := getattr(self._menu, name, None)) is not None
        }
        self._rail_buttons = list(self._buttons.values())
        #: The rail button the page in view belongs to - the one Left must come back to. Set from the page's NAME on
        #: every switch (a click, a dropped file and a control-channel verb all land here) and read once at install.
        self._page_button = None
        self._rail = self._find_rail()
        self._rail_section = _rail_section(self._rail_buttons, self._on_exit_right)
        if self._rail is not None and self._rail_buttons:
            self._manager.register(self._rail, self._rail_section)
        self._remember_page_button(self._current_page_name())
        self._current_page = self._current_widget()
        # THE STARTUP PAGE IS REGISTERED TOO. Until now the first page got a section only when the user SWITCHED
        # pages, so on a fresh launch every arrow on the page did nothing while the rail worked - the owner's log shows
        # it as `[nav-debug] Down stays on Button#kofiBtn NO-MOVE` twenty times (measured 2026-12-04, and the same
        # startup state reproduced offscreen: only `app-rail` registered).
        if self._current_page is not None:
            self.register_page(self._current_page, self._rows_for(self._current_page),
                               tag=f"page-{self._current_page.objectName() or 'startup'}")

    # ------------------------------------------------------------------
    # Wiring lookup
    # ------------------------------------------------------------------

    def _find_rail(self):
        shell = getattr(self._window, "shell", None)
        rail = getattr(shell, "leftMenuSubContainer", None)
        if rail is None:
            rail = getattr(self._window, "leftMenuSubContainer", None)
        if rail is None and self._rail_buttons:
            parent = self._rail_buttons[0].parentWidget()
            while parent is not None:
                if parent.objectName() == "leftMenuSubContainer":
                    return parent
                parent = parent.parentWidget()
            return self._rail_buttons[0].parentWidget()
        return rail

    def _stack(self):
        stack = getattr(self._menu, "stackedWidget", None)
        if stack is None:
            stack = getattr(getattr(self._menu, "pages", None), "stack", None)
        return stack

    def _current_widget(self):
        stack = self._stack()
        return stack.currentWidget() if stack is not None and hasattr(stack, "currentWidget") else None

    def _current_page_name(self) -> str | None:
        """The current page's NAME (`PageSelector.name_of`), when the selector answers one."""
        pages = getattr(self._menu, "pages", None)
        name_of = getattr(pages, "name_of", None)
        if not callable(name_of):
            return None
        try:
            return str(name_of())
        except Exception:
            return None

    def _remember_page_button(self, page_name: str | None) -> None:
        """Note which rail button the page in view belongs to; an unknown page keeps the previous one."""
        if not page_name:
            return
        button = self._buttons.get(_RAIL_BUTTON_FOR_PAGE.get(page_name, ""))
        if button is not None:
            self._page_button = button

    def _show(self, name: str):
        pages = getattr(self._menu, "pages", None)
        if pages is None or not hasattr(pages, "show"):
            return None
        index = pages.show(name)
        stack = self._stack()
        return stack.widget(index) if stack is not None and hasattr(stack, "widget") else None

    def _is_on_rail(self, widget) -> bool:
        if widget is None:
            return False
        if widget in self._rail_buttons:
            return True
        try:
            return self._rail is not None and (self._rail is widget or self._rail.isAncestorOf(widget))
        except Exception:
            return False

    def _rows_for(self, page):
        """The page's rows as a LIVE provider, not a snapshot.

        `register_page` accepts a callable and re-reads it on every key press (`_provider`), which is what the pages
        need: their rows are filtered by visibility, and a row that is still hidden at the moment of the page switch
        must appear the moment it shows. Taking `list(getter())` here froze the list at switch time - the queue card's
        table dropped out of the graph when the page was reached from another page and two traps appeared that were
        absent when the page was opened first (measured 2026-12-04 by the key-press audit).
        """
        getter = getattr(page, "nav_rows", None)
        if not callable(getter):
            return []
        return getter

    @staticmethod
    def _provider(rows: Any) -> Callable[[], list] | None:
        if callable(rows):
            return rows
        if rows is None:
            return None
        items = list(rows)
        return (lambda: list(items)) if items else None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def register_page(self, owner, rows, *, tag: str = ""):
        """Register (or re-register) one page's ordered rows and return its section.

        Only the CURRENT page may stay registered: the manager's neighbor walk would otherwise offer a hidden
        page to Down/Up from the rail.  Re-registering the same owner reuses its cached section, so nested
        sub-sections survive a page switch.
        """
        if owner is None:
            return None
        cached = self._pages.get(owner)
        provider = self._provider(rows)
        if cached is not None:
            section = cached["section"]
            if provider is not None:
                section._rows_provider = provider
                cached["rows"] = rows
        else:
            if provider is None:
                return None
            section = _page_section(provider, self._on_exit_left, tag)
            self._pages[owner] = {"section": section, "rows": rows}
            decorate = getattr(owner, "decorate_navigation", None)
            if callable(decorate):
                try:
                    decorate(section)
                except TypeError:
                    decorate()

        for other in list(self._pages):
            if other is not owner:
                self._manager.unregister(other)
        # register() deduplicates by owner and does not replace an existing spec — unregister first so a
        # rebuilt declaration cannot leave the old section as the live one.
        self._manager.unregister(owner)
        self._manager.register(owner, section)
        return section

    def unregister_page(self, owner) -> None:
        """Take a page OUT of the graph.  Its declaration stays cached for the next switch back."""
        if owner is not None:
            self._manager.unregister(owner)

    def focus_page(self, page_root, *, reason=None) -> bool:
        """Focus the first row of *page_root*; ``False`` when it has no section or is hidden."""
        entry = self._pages.get(page_root)
        if entry is None:
            return False
        try:
            if not page_root.isVisible():
                return False
        except Exception:
            pass
        if reason is None:
            reason = self._manager.current_focus_reason()
        section = entry["section"]
        try:
            return bool(section.focus_first(reason=reason))
        except TypeError:
            return bool(section.focus_first())

    def focus_first(self) -> None:
        """Focus the rail's first button (the public no-arg spelling)."""
        self._focus_rail_first()

    def _focus_rail_first(self, reason=None) -> bool:
        if reason is None:
            reason = self._manager.current_focus_reason()
        return bool(self._rail_section.focus_first(reason=reason))

    def _on_exit_right(self, reason=None) -> bool:
        """Right off the rail: land on the page row NEAREST the button the user is standing on.

        It used to focus the page's FIRST row, so Right from the settings item at the bottom of the rail dropped the
        cursor on the topmost control of the page (owner, 2026-12-07: "при клике вправо всегда перемещает на самую
        верхнюю строку содержания справа"). The rail is a column and the page is a column: the nearest-row rule the
        toolkit already uses for a cross-section handoff is the one that reads as "go into the page beside me".
        """
        if reason is None:
            reason = self._manager.current_focus_reason()
        page = self._current_page or self._current_widget()
        if page is None:
            return False
        entry = self._pages.get(page)
        anchor = self._focused_rail_button() or self._page_button
        if entry is not None and anchor is not None:
            from PySide6.QtCore import QPoint
            origin = page.mapToGlobal(QPoint(0, 0))
            y = anchor.mapToGlobal(QPoint(0, anchor.height() // 2)).y()
            try:
                if entry["section"].focus_nearest(QPoint(origin.x() + 1, y), reason=reason):
                    return True
            except TypeError:      # a section without the reason keyword: the position is the whole answer
                pass
        return self.focus_page(page, reason=reason)

    def _focused_rail_button(self):
        """The rail button holding focus right now, if the graph is being walked there."""
        try:
            from PySide6.QtWidgets import QApplication

            focused = QApplication.focusWidget()
        except Exception:      # pragma: no cover - no focus system
            return None
        return focused if focused in self._rail_buttons else None

    def _on_exit_left(self, reason=None) -> bool:
        """Left off a page: back to the rail button THIS page belongs to - the one the user came in through.

        It used to focus the rail's first button (Home) whatever page was open (owner, 2026-12-07: "и аналогично в
        обратную сторону").
        """
        if reason is None:
            reason = self._manager.current_focus_reason()
        button = self._page_button
        if button is None:
            return self._focus_rail_first(reason=reason)
        try:
            from PySide6.QtWidgets import QApplication

            if not button.isVisible() or not button.isEnabled():
                return self._focus_rail_first(reason=reason)
            button.setFocus(reason)
            return QApplication.focusWidget() is button
        except Exception:      # pragma: no cover - a stand without a focus system
            return self._focus_rail_first(reason=reason)

    def switch_page(self, name: str):
        """The shell's page-switch hand-off: unregister the old page, register the new one, move focus.

        Focus moves to the new page's first row ONLY when the switch came from somewhere other than the rail
        (a dropped file, a dialog, a control channel verb).  When the user is walking the rail, focus stays on
        the rail button they just activated — that button is the cursor they are moving.
        """
        if self._menu is None:
            return None
        focused = None
        try:
            from PySide6.QtWidgets import QApplication

            focused = QApplication.focusWidget()
        except Exception:
            pass
        from_rail = self._is_on_rail(focused)

        new_page = self._show(name)
        if new_page is None:
            return None
        old_page = self._current_page
        if old_page is not None and old_page is not new_page:
            self.unregister_page(old_page)
        self._current_page = new_page
        self._remember_page_button(name)

        self.register_page(new_page, self._rows_for(new_page), tag=f"page-{name}")
        if not from_rail:
            self.focus_page(new_page)
        return new_page


__all__ = ["AppNavigation", "install"]
