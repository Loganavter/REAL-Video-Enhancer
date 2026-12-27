"""The queue rows' direct tooltip hook uses the toolkit bubble (same themed plate/offset/hide-on-move), not QToolTip."""

from __future__ import annotations

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.ui.widgets.atomic.tooltips import PathTooltip
from src.ui.widgets.queue_table.adapter import _show_tooltip


def test_queue_row_tooltip_uses_the_toolkit_bubble(qapp, monkeypatch):
    calls = []

    class _FakePathTooltip:
        def show_tooltip(self, pos, text, delay_ms=None):
            calls.append((QPoint(pos), text, delay_ms))

    monkeypatch.setattr(PathTooltip, "get_instance", classmethod(lambda cls: _FakePathTooltip()))
    widget = QWidget()
    try:
        _show_tooltip(widget, QPoint(120, 240), "1920x1080")
    finally:
        widget.deleteLater()
    assert calls == [(QPoint(120, 240), "1920x1080", None)]
