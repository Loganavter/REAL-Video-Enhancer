"""No widget in this app may open a right-click menu as a `Qt.Popup`.

The toolkit's `ContextMenuMixin` defaults `context_menu_surface()` to `"popup"`, and `ContextMenu` turns that into a
real top-level (`ui/popup_surface.py`: `WindowType.Popup | FramelessWindowHint | NoDropShadowWindowHint`). The toolkit
documents in-window as the default and warns, at open time, that popup mode next to a `QRhiWidget` breaks the host
window's compositing on Wayland/XWayland with NVIDIA - and this window owns a QRhiWidget (the preview pane). One
report ends with the Wayland connection dying on a right-click in the Logs console.

"Why is it a popup here and not there" was not answerable at a glance, because the answer lived in a default three
layers down (`mixin -> ContextMenu(..., surface=...) -> window flags`) and every widget inherits it the same way. So
this file asks the question of the SOURCE, not of one widget: every construction of a toolkit class that carries the
mixin must be a class that names the in-window surface (or the widget must override it). A new use of `ConsoleView`
or `RichTextView` - or of a future toolkit widget with the same mixin - fails here instead of on someone's desktop.

Two checks, both mechanical:
* the app's own source, by `ast`, for every construction of a mixin-carrying toolkit class;
* the toolkit's own objects, for the claim underneath: `surface="popup"` really is a `Qt.Popup` top-level, and the
  in-window form is not.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

SRC = Path(__file__).resolve().parents[2] / "src"


def _mixin_carrying_classes() -> set[str]:
    """Every toolkit widget class that inherits the context-menu mixin, by name.

    Read from the toolkit rather than listed here: a new widget with the same mixin joins the check without anyone
    remembering to add it.
    """
    import sli_ui_toolkit.widgets as widgets
    from sli_ui_toolkit.ui.widgets.helpers.context_menu import ContextMenuMixin

    found: set[str] = set()
    for name in dir(widgets):
        candidate = getattr(widgets, name)
        if not isinstance(candidate, type) or candidate is ContextMenuMixin:
            continue
        if not issubclass(candidate, ContextMenuMixin):
            continue
        # A subclass that already states its own surface is fine wherever it is used.
        if "context_menu_surface" in candidate.__dict__:
            continue
        found.add(name)
    assert found, "the toolkit no longer exposes the context-menu mixin through its widget package"
    return found


def _constructed_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def test_the_app_never_constructs_a_menu_carrying_widget_that_still_defaults_to_popup():
    risky = _mixin_carrying_classes()
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if not any(name in source for name in risky):
            continue
        used = _constructed_names(ast.parse(source)) & risky
        if used:
            offenders.append(f"{path.relative_to(SRC.parent)}: {sorted(used)}")
    assert offenders == [], (
        "these constructions inherit the popup surface; use the InWindow* class from "
        f"src/ui/widgets/in_window_menus.py (or override context_menu_surface): {offenders}")


@pytest.fixture()
def toolkit(qapp):
    """The toolkit's theme/scale must exist before a paint-side widget is constructed (it aborts otherwise)."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    return qapp


def test_the_override_names_the_in_window_surface(toolkit):
    from sli_ui_toolkit.widgets import ConsoleView, RichTextView

    from src.ui.widgets.in_window_menus import InWindowConsoleView, InWindowRichTextView

    for cls in (InWindowConsoleView, InWindowRichTextView):
        assert cls().context_menu_surface() == "in_window", cls.__name__
    # ... and it is a genuine subclass, so every other behaviour of the widget is the toolkit's own.
    assert issubclass(InWindowConsoleView, ConsoleView)
    assert issubclass(InWindowRichTextView, RichTextView)


def test_the_two_surfaces_really_are_two_kinds_of_window(toolkit):
    """The claim under the gate: opt-in popup is a Qt.Popup top-level, in-window is not."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    from sli_ui_toolkit.ui.widgets.composite.context_menu.menu import ContextMenu

    host = QWidget()
    host.resize(300, 200)
    host.show()
    entries = ()
    popup = ContextMenu(host, entries=entries, surface="popup")
    in_window = ContextMenu(host, entries=entries, surface="in_window")
    try:
        assert popup.windowType() & Qt.WindowType.Popup, "surface='popup' is no longer a Qt.Popup"
        assert not (in_window.windowType() & Qt.WindowType.Popup), (
            "surface='in_window' became a Qt.Popup - the app's choice would no longer mean anything")
    finally:
        popup.deleteLater()
        in_window.deleteLater()
        host.close()
