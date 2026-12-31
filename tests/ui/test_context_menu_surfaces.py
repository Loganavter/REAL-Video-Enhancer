"""No widget in this app may open a right-click menu as a `Qt.Popup`.

The toolkit's `ContextMenuMixin` now defaults `context_menu_surface()` to the canonical in-window surface
(`config.get_context_menu_surface()` defaults to `"in_window"`), so plain toolkit `ConsoleView`, `RichTextView`
and every other mixin-carrying widget open an in-window `ContextMenu` with no host-side override. Popup mode
still exists as a `Qt.Popup` top-level (`ui/popup_surface.py`), which breaks the host window's compositing on
Wayland/XWayland with NVIDIA next to this app's `QRhiWidget` preview pane.

"Why is it a popup here and not there" was once answered by a host subclass override three layers down; the
choice now lives in the toolkit default. This file asks the question of the SOURCE: no RVE code may set the
popup surface through `configure_toolkit(context_menu_surface=...)`, a `context_menu_surface()` override, or
`surface="popup"`. A new opt-in into popup mode fails here instead of on someone's desktop.

Two checks, both mechanical:
* the app's own source, by `ast`, for any popup surface declaration or mixin override;
* the toolkit's own objects, for the default: plain `ConsoleView`/`RichTextView` resolve to `"in_window"`,
  and that surface is not a `Qt.Popup` top-level.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

SRC = Path(__file__).resolve().parents[2] / "src"


def _popup_source_offenders() -> list[str]:
    """Any host source that opts into `popup` or overrides the toolkit's surface default."""
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "context_menu_surface":
                offenders.append(f"{path.relative_to(SRC.parent)}:{node.lineno}: context_menu_surface override")
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else (
                    func.attr if isinstance(func, ast.Attribute) else "")
                if name == "configure_toolkit" and any(
                    kw.arg == "context_menu_surface" for kw in node.keywords
                ):
                    offenders.append(f"{path.relative_to(SRC.parent)}:{node.lineno}: configure_toolkit(context_menu_surface=...)")
                if any(
                    kw.arg == "surface" and isinstance(kw.value, ast.Constant) and kw.value.value == "popup"
                    for kw in node.keywords
                ):
                    offenders.append(f"{path.relative_to(SRC.parent)}:{node.lineno}: surface='popup'")
    return offenders


def test_the_app_never_selects_the_popup_surface():
    assert _popup_source_offenders() == [], (
        "no RVE code may opt into the popup surface or override context_menu_surface(): "
        f"{_popup_source_offenders()}")


@pytest.fixture()
def toolkit(qapp):
    """The toolkit's theme/scale must exist before a paint-side widget is constructed (it aborts otherwise)."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    return qapp


def test_plain_toolkit_views_default_to_the_in_window_surface(toolkit):
    from sli_ui_toolkit.widgets import ConsoleView, RichTextView

    for cls in (ConsoleView, RichTextView):
        assert cls().context_menu_surface() == "in_window", cls.__name__


def test_the_in_window_surface_is_not_a_qt_popup(toolkit):
    """The claim under the gate: the default in-window menu is not a `Qt.Popup` top-level."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    from sli_ui_toolkit.widgets import ContextMenu

    host = QWidget()
    host.resize(300, 200)
    host.show()
    in_window = ContextMenu(host, entries=())
    try:
        assert not (in_window.windowType() & Qt.WindowType.Popup), (
            "the default context menu became a Qt.Popup - the app's compositor safety would no longer hold")
    finally:
        in_window.deleteLater()
        host.close()
