"""The control channel answers WHERE THE FOCUS IS (`focus:`), because a keyboard walk is proven by the focus moving.

A screenshot cannot answer it (a focused control paints like a hovered one), and `state:<name>` cannot either (it
reports about a widget the caller already named). The owner's acceptance for the navigation waves was literally "you
go somewhere and cannot come back", so "where am I" has to be a readable answer.

Red-before: `capture_server.focus_answer` did not exist - the module had no verb that reported the focused widget.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from src.ui.capture import capture_server


def _shown(widget: QWidget) -> QWidget:
    widget.resize(300, 120)
    widget.show()
    QApplication.processEvents()
    return widget


def test_focus_answer_names_the_widget_and_the_ancestry_that_placed_it(qapp):
    window = _shown(QWidget())
    window.setObjectName("probeWindow")
    panel = QWidget(window)
    panel.setObjectName("panel")
    panel.setGeometry(0, 0, 300, 120)
    button = QPushButton("go", panel)
    button.setObjectName("goButton")
    button.setGeometry(10, 10, 80, 24)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    button.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()

    report = capture_server.focus_answer(window)

    assert report["error"] is None
    assert report["focus"]["name"] == "goButton"
    assert report["focus"]["class"] == "QPushButton"
    assert report["focus"]["in_window"] is True
    # The chain is what a walk asserts on: "the focus is inside General" without knowing every row's name.
    assert [step["name"] for step in report["focus"]["chain"]] == ["goButton", "panel", "probeWindow"]

    window.close()


def test_focus_answer_says_so_when_nothing_holds_the_keyboard(qapp):
    window = _shown(QWidget())
    window.setObjectName("emptyWindow")
    QApplication.processEvents()

    report = capture_server.focus_answer(window)

    assert report["focus"] is None
    assert report["error"] == "no focus widget"

    window.close()
