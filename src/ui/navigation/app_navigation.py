"""The app's ONE canonical navigation surface: shell rail + current page regions.

`AppNavigation` declares one base :class:`NavigationNode` per visible page, composed from the page's own
``navigation_regions`` (``src/ui/navigation/page_navigation.py``) plus the shell rail side column and its
target-only proxies.  The toolkit :class:`NavigationManager` owns all key routing; this module only supplies
layout declarations and page-switch bookkeeping.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtWidgets import QWidget

from .page_navigation import (
    NavigationControl,
    NavigationRegion,
    all_controls_rows,
    is_proxy_region,
    owning_rows,
    region,
    usable,
)

_NAV_ATTR = "_app_navigation"
_RAIL_BUTTON_NAMES = ("homeBtn", "processBtn", "settingsBtn", "downloadBtn")
_RAIL_BUTTON_FOR_PAGE = {"home": "homeBtn", "proc": "processBtn", "settings": "settingsBtn",
                         "download": "downloadBtn"}
_TARGET_EXCLUDE_SUFFIXES = ("-entry", "-tile", "-panel", "-scroll", "-self")


def _manager():
    from sli_ui_toolkit.managers import NavigationManager

    return NavigationManager.get_instance()


def install(window) -> "AppNavigation | None":
    """Install the one navigation surface for *window* and return it; ``None`` when there is no window."""
    if window is None:
        return None
    existing = getattr(window, _NAV_ATTR, None)
    if isinstance(existing, AppNavigation) and existing._window is window:
        return existing
    nav = AppNavigation(window)
    setattr(window, _NAV_ATTR, nav)
    return nav


class AppNavigation:
    """The shell rail + active page canonical surface owned by one window."""

    def __init__(self, window) -> None:
        self._window = window
        self._manager = _manager()
        self._active_node = None
        self._current_page = None
        self._page_button = None
        self._surface_owner = None
        handles = getattr(window, "page_handles", None)
        self._menu = getattr(handles, "menu", None)
        self._buttons = {
            name: button for name in _RAIL_BUTTON_NAMES
            if (button := getattr(self._menu, name, None)) is not None
        }
        self._rail_buttons = list(self._buttons.values())
        self._rail = self._find_rail()
        self._remember_page_button(self._current_page_name())
        self._current_page = self._current_widget()
        if self._current_page is not None:
            self._declare_page(self._current_page)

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
        pages = getattr(self._menu, "pages", None)
        name_of = getattr(pages, "name_of", None)
        if not callable(name_of):
            return None
        try:
            return str(name_of())
        except Exception:
            return None

    def _remember_page_button(self, page_name: str | None) -> None:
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

    def _page_regions(self, page) -> list[NavigationRegion]:
        getter = getattr(page, "navigation_regions", None)
        if not callable(getter):
            return []
        return list(getter() or ())

    def _rail_rows(self):
        rows = []
        for button in self._rail_buttons:
            if usable(button):
                rows.append([NavigationControl(button)])
        return rows

    def _rail_target_rows(self):
        button = self._page_button
        if not usable(button):
            button = next((candidate for candidate in self._rail_buttons if usable(candidate)), None)
        return [[NavigationControl(button)]] if button is not None else []

    def _target_page_regions(self, page_regions: list[NavigationRegion]) -> list[NavigationRegion]:
        return [
            item for item in page_regions
            if not is_proxy_region(item)
            and not (item.id or "").endswith(_TARGET_EXCLUDE_SUFFIXES)
            and item.id != "proc-scroller"
        ]

    def _declare_page(self, page) -> Any:
        owner = page if isinstance(page, QWidget) else (
            self._window if isinstance(self._window, QWidget) else self._rail
        )
        if owner is None:
            return None
        page_regions = self._page_regions(page)
        target_regions = self._target_page_regions(page_regions)
        shell_rail = region("app-rail", self._rail_rows, layout="side-column", edges={
            "right": "page-all", "left": "consume",
        })
        rail_target = region("rail-target", self._rail_target_rows)
        page_all = region("page-all", all_controls_rows(target_regions))
        regions = [*page_regions, shell_rail, rail_target, page_all]
        self._surface_owner = owner
        self._active_node = self._manager.declare_surface(owner, regions, kind="base")
        return self._active_node

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def register_page(self, owner, rows=None, *, tag: str = ""):
        """Declare *owner* as the current page surface (kept for the shell-side switch tests)."""
        if owner is None:
            return None
        self._current_page = owner
        return self._declare_page(owner)

    def unregister_page(self, owner) -> None:
        """Leave *owner*: replace the surface with the shell rail alone (no hidden page targets)."""
        if owner is not None and owner is self._current_page:
            self._current_page = None
            if self._surface_owner is not None and isinstance(self._surface_owner, QWidget):
                shell_rail = region("app-rail", self._rail_rows, layout="side-column", edges={
                    "right": "page-all", "left": "consume",
                })
                rail_target = region("rail-target", self._rail_target_rows)
                page_all = region("page-all", lambda: [])
                self._active_node = self._manager.declare_surface(
                    self._surface_owner, [shell_rail, rail_target, page_all], kind="base"
                )

    def focus_page(self, page_root, *, reason=None) -> bool:
        """Focus the first declared row control of *page_root*; False unless it is the active page."""
        if page_root is None or page_root is not self._current_page:
            return False
        try:
            if not page_root.isVisible():
                return False
        except Exception:
            pass
        rows = owning_rows(self._page_regions(page_root))
        for row in rows:
            for control in row:
                widget = control.widget
                if not usable(widget):
                    continue
                if reason is None:
                    reason = self._manager.current_focus_reason()
                widget.setFocus(reason)
                return True
        return False

    def focus_first(self) -> None:
        self._focus_rail_first()

    def _focus_rail_first(self, reason=None) -> bool:
        if reason is None:
            reason = self._manager.current_focus_reason()
        for button in self._rail_buttons:
            if usable(button):
                button.setFocus(reason)
                return True
        return False

    def refresh_page(self):
        """Re-declare the current page's region list (dynamic row data needs no refresh)."""
        if self._current_page is not None:
            return self._declare_page(self._current_page)
        return None

    def switch_page(self, name: str):
        """The shell's page-switch hand-off: declare the new page surface and move focus unless from the rail."""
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
        self._current_page = new_page
        self._remember_page_button(name)
        self._declare_page(new_page)
        if not from_rail:
            self.focus_page(new_page)
        return new_page


__all__ = ["AppNavigation", "install"]
