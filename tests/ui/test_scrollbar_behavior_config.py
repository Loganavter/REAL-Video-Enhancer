"""RVE applies a composable toolkit ScrollbarPolicy object to its scrollbars at build."""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path

from PySide6.QtGui import QColor
from sli_ui_toolkit.widgets import FADE_DEFAULT, ScrollbarPolicy, ScrollbarTrigger

# The app and the backend both own a `src` namespace package; the suite's conftest puts the backend first. The app
# root goes first for this module so `src.ui.theme.scrollbar_policy` resolves to the app's module.
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.ui.theme.scrollbar_policy import RVE_SCROLLBAR_POLICY  # noqa: E402


def test_the_rve_scrollbar_policy_reveals_on_content_hover_but_only_bar_hover_holds():
    assert isinstance(RVE_SCROLLBAR_POLICY, ScrollbarPolicy)
    assert RVE_SCROLLBAR_POLICY.triggers == frozenset({
        ScrollbarTrigger.SCROLL,
        ScrollbarTrigger.HOVER_WIDGET,
        ScrollbarTrigger.HOVER_BAR,
        ScrollbarTrigger.DRAG,
    })
    assert RVE_SCROLLBAR_POLICY.holds == frozenset({
        ScrollbarTrigger.HOVER_BAR,
        ScrollbarTrigger.DRAG,
    })
    assert ScrollbarTrigger.HOVER_WIDGET in RVE_SCROLLBAR_POLICY.triggers
    assert ScrollbarTrigger.HOVER_WIDGET not in RVE_SCROLLBAR_POLICY.holds
    assert RVE_SCROLLBAR_POLICY.fade_seconds is FADE_DEFAULT


def test_the_rve_scrollbar_policy_is_composable():
    custom = replace(
        RVE_SCROLLBAR_POLICY,
        triggers=frozenset({ScrollbarTrigger.SCROLL, ScrollbarTrigger.ALWAYS}),
        fade_seconds=0.25,
        visible_when=lambda ctx: True if ctx.overflowing else None,
    )
    assert custom.fade_seconds == 0.25
    assert ScrollbarTrigger.ALWAYS in custom.triggers
    assert custom.visible_when is not None


def test_the_shell_applies_the_policy_object_before_installing_the_scrollbar_policy(monkeypatch):
    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from PySide6.QtWidgets import QApplication, QMainWindow

    from src.ui.shell.window import MainWindowShell
    from src.ui.theme import toolkit_boot, toolkit_theme

    import sli_ui_toolkit.widgets as toolkit_widgets

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        toolkit_widgets,
        "set_scrollbar_policy",
        lambda policy: calls.append(("policy", policy)),
    )
    monkeypatch.setattr(
        toolkit_widgets,
        "install_scrollbar_policy",
        lambda: calls.append(("install", None)),
    )
    app = QApplication.instance() or QApplication([])
    toolkit_boot.ensure()
    toolkit_theme.install(app)
    window = QMainWindow()
    try:
        MainWindowShell().build(window)
    finally:
        window.deleteLater()
        app.processEvents()
    assert calls[:2] == [("policy", RVE_SCROLLBAR_POLICY), ("install", None)]

def test_rve_palette_owns_the_scrollbar_handle_tokens():
    from src.ui.theme import toolkit_theme

    for theme, idle, hover in (
        ("dark", "#3cffffff", "#5affffff"),
        ("light", "#46000000", "#64000000"),
    ):
        palette = toolkit_theme.palette(theme)
        assert palette["scrollbar.handle"].name(QColor.NameFormat.HexArgb) == idle
        assert palette["scrollbar.handle.hover"].name(QColor.NameFormat.HexArgb) == hover

