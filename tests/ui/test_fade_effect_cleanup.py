"""The window and its page stack carry no QGraphicsOpacityEffect.

An opacity effect makes Qt paint the whole stack into an offscreen surface and blit it; a page switch under it is not
invalidated, so the newly shown page stayed black until an input forced a repaint (observed 2026-11-22).
"""
from __future__ import annotations

import sys

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402


def test_the_window_and_its_page_stack_carry_no_graphics_effect():
    """The window used to get an opacity effect BEFORE show(); its first frames were an unpainted offscreen surface."""
    app = QApplication.instance() or QApplication([])
    import types

    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    # The shell build requires the toolkit theme, i18n and scale to be in force; set them up here so this test does
    # not depend on another test file having installed them first.
    from sli_ui_toolkit.managers import UiScale
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(app)

    window = QMainWindow()
    MainWindowShell().build(window)
    assert window.graphicsEffect() is None, "the window must not be painted through an opacity surface"
    assert window.page_handles.menu.stackedWidget.graphicsEffect() is None, "the page stack must paint directly"
    app.processEvents()
