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
    from src.ui.shell.window import MainWindowShell

    window = QMainWindow()
    MainWindowShell().build(window)
    assert window.graphicsEffect() is None, "the window must not be painted through an opacity surface"
    assert window.page_handles.menu.stackedWidget.graphicsEffect() is None, "the page stack must paint directly"
    app.processEvents()
