"""Right-click menus in this app are IN-WINDOW surfaces, never a `Qt.Popup`.

The toolkit's `ContextMenuMixin` defaults `context_menu_surface()` to `"popup"`, and `ContextMenu` turns that into a
real top-level (`ui/popup_surface.py`: `WindowType.Popup | FramelessWindowHint | NoDropShadowWindowHint`) - bypassing
the mixin-free default, which the toolkit documents as in-window. The toolkit also warns at open time that popup mode
next to a `QRhiWidget` breaks the host window's compositing on Wayland/XWayland with NVIDIA.

This window owns a QRhiWidget (the preview pane), and one report ends with the Wayland connection dying on a
right-click in the Logs console (`The Wayland connection experienced a fatal error ... Ошибка протокола`). Every other
menu in the app - the queue's, which is the same toolkit `ContextMenu` - already passes the in-window surface, with
the reference-host investigation behind it (`inv-2026-10-06-ql-rhi-menu-first`).

`InWindowContextMenu` is the smallest correction a host can make without forking the toolkit: the subclasses keep
every other behaviour of their mixin, and only the surface they ask for changes. The proper home for this is the
mixin's default (one line, toolkit side); until that lands, the app states its own choice.
"""

from __future__ import annotations

from sli_ui_toolkit.widgets import ConsoleView, RichTextView


class InWindowContextMenu:
    """Name the in-window surface for any widget that mixes the toolkit's context menu in."""

    def context_menu_surface(self) -> str:
        return "in_window"


class InWindowConsoleView(InWindowContextMenu, ConsoleView):
    """The log console (`src/ui/pages/logs_page.py`)."""


class InWindowRichTextView(InWindowContextMenu, RichTextView):
    """The Home page's changelog and system-info panes (`src/ui/pages/home_page.py`)."""
