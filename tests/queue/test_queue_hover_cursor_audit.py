"""Regression pins for the queue-table hover/cursor audit (2026-12-29).

Three findings are pinned against the real widgets, offscreen:

* **B1 - header splitter override cursor leak.** The column band holds an app-wide `SplitH` override cursor and an
  app-level drag filter; hiding or destroying the band (or its table) mid-drag used to skip the release path and
  leave the process-wide override on the stack. Non-hit hover/drag-end moves also pinned an explicit `ArrowCursor`
  instead of letting Qt/parent resolve the cursor.
* **B6 - right click derived from the global cursor.** The row signal carried no coordinates, so the table re-derived
  the row from `QCursor.pos()` and could select/act on a row other than the one the event hit.
* **B4 - painted rows read toolkit-private hover state and lacked symmetric Enter forwarding.** The painted path
  forwarded Move/Leave but no Enter, and read `row._hovered_region` to decide whether to invalidate the canvas cell.

Offscreen only; live look/cursor feel on a real display remains `LIVE-PROOF WANTED`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - depends on interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QCursor, QGuiApplication, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from sli_ui_toolkit.widgets import ButtonState  # noqa: E402

from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_REGION_MENU,
    QUEUE_REGION_TITLE,
    QueueRowButton,
    RenderQueueTable,
)

from qt_test_helpers import settle_rounds_8 as _settle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
QUEUE_TABLE_DIR = ROOT / "src" / "ui" / "widgets" / "queue_table"


def _toolkit(qapp):
    from src.ui.theme import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def _table(qapp, *, rows: int = 4, painted: bool = False) -> RenderQueueTable:
    _toolkit(qapp)
    table = RenderQueueTable(selection_mode="extended", painted=painted)
    table.resize(900, 420)
    table.set_rows([f"D:/videos/audit_{index}.mkv" for index in range(rows)])
    table.show()
    _settle(qapp)
    return table


def _override_shape():
    cursor = QGuiApplication.overrideCursor()
    return None if cursor is None else cursor.shape()


def _cleanup_header(header, table=None) -> None:
    """Force a test's drag/filter/override/sentinels back to a clean None stack."""
    if header is not None:
        try:
            if getattr(header, "_split_override_on", False):
                header._set_split_override_cursor(False)
            if getattr(header, "_split_filter_on", False):
                header._set_split_filter(False)
        except Exception:
            pass
    if table is not None:
        try:
            table.unsetCursor()
        except Exception:
            pass
    while QGuiApplication.overrideCursor() is not None:
        QGuiApplication.restoreOverrideCursor()


def _start_split_drag(qapp, table):
    header = table.header()
    a0, _b0 = header._boundaries()
    y = max(1, header.height() // 2)
    QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=QPoint(int(a0), y))
    qapp.processEvents()
    assert header._drag == "a", "fixture failed to start a header boundary drag"
    return header, a0, y


def _push_sentinels():
    QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    QGuiApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
    assert _override_shape() == Qt.CursorShape.BusyCursor


# --- B1: header splitter drag cursor lifetime ------------------------------------------------------


def test_cancel_split_drag_restores_override_stack_exactly_and_is_idempotent(qapp):
    table = _table(qapp)
    header = table.header()
    try:
        assert QGuiApplication.overrideCursor() is None, "fixture started with an override cursor"
        _push_sentinels()
        _header, _a0, _y = _start_split_drag(qapp, table)
        assert _override_shape() == Qt.CursorShape.SplitHCursor, "the drag did not push the SplitH override"
        assert callable(getattr(header, "cancel_split_drag", None)), "the header has no public cancel_split_drag()"

        header.cancel_split_drag()
        qapp.processEvents()
        assert _override_shape() == Qt.CursorShape.BusyCursor, (
            "cancel_split_drag did not pop the override exactly once (the sentinel stack moved by more or less than one)")
        assert header._drag is None
        assert not header._split_filter_on, "cancel_split_drag left the app-wide drag filter installed"

        header.cancel_split_drag()
        assert _override_shape() == Qt.CursorShape.BusyCursor, (
            "a second cancel_split_drag call popped the host's own override cursor")
    finally:
        _cleanup_header(header, table)
        table.deleteLater()


def test_hiding_the_table_mid_drag_cancels_and_restores_cursor(qapp):
    table = _table(qapp)
    header = table.header()
    try:
        assert QGuiApplication.overrideCursor() is None
        _push_sentinels()
        _header, _a0, _y = _start_split_drag(qapp, table)
        assert _override_shape() == Qt.CursorShape.SplitHCursor

        table.hide()
        qapp.processEvents()
        assert _override_shape() == Qt.CursorShape.BusyCursor, (
            "hiding the table mid-drag left the app-wide SplitH override cursor behind")
        assert header._drag is None, "hiding the table mid-drag left the split drag live"
        assert not header._split_filter_on, "hiding the table mid-drag left the app-wide filter installed"
    finally:
        _cleanup_header(header, table)
        table.deleteLater()


def test_destroying_the_header_mid_drag_restores_cursor(qapp):
    table = _table(qapp)
    header = table.header()
    try:
        assert QGuiApplication.overrideCursor() is None
        _push_sentinels()
        _header, _a0, _y = _start_split_drag(qapp, table)
        assert _override_shape() == Qt.CursorShape.SplitHCursor

        from shiboken6 import delete as delete_qt

        delete_qt(header)
        qapp.processEvents()
        assert _override_shape() == Qt.CursorShape.BusyCursor, (
            "destroying the header mid-drag left the app-wide SplitH override cursor behind")
    finally:
        _cleanup_header(header if _alive(header) else None, table)
        table.deleteLater()


def test_destroying_the_table_mid_drag_restores_cursor(qapp):
    table = _table(qapp)
    header = table.header()
    try:
        assert QGuiApplication.overrideCursor() is None
        _push_sentinels()
        _header, _a0, _y = _start_split_drag(qapp, table)
        assert _override_shape() == Qt.CursorShape.SplitHCursor

        table.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()
        assert _override_shape() == Qt.CursorShape.BusyCursor, (
            "destroying the table mid-drag left the app-wide SplitH override cursor behind")
    finally:
        _cleanup_header(None, None)


def _alive(widget) -> bool:
    try:
        widget.objectName()
        return True
    except RuntimeError:
        return False


def test_non_hit_moves_and_drag_end_unset_the_widget_cursor(qapp):
    """A non-hit hover/drag end must not pin an explicit Arrow override over an inherited cursor."""
    table = _table(qapp)
    header = table.header()
    try:
        Cursor = Qt.CursorShape
        table.setCursor(Cursor.WaitCursor)
        y = max(1, header.height() // 2)
        a0, b0 = header._boundaries()
        non_hit_x = None
        for candidate in (1.0, 2.0, 3.0, float(header.width() - 1),
                          float(b0 + header._metrics.inset * 4 + 8)):
            if 0 <= candidate < header.width() and header._hit_boundary(candidate) is None:
                non_hit_x = candidate
                break
        assert non_hit_x is not None, "fixture could not find a non-hit x in the header"

        def move(x: float) -> None:
            local = QPointF(x, y)
            gpos = QPointF(header.mapToGlobal(QPoint(int(x), y)))
            header.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, local, gpos,
                                              Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                              Qt.KeyboardModifier.NoModifier))
            qapp.processEvents()

        move(non_hit_x)
        assert header.cursor().shape() == Cursor.WaitCursor, (
            "a non-hit hover move pinned an Arrow cursor instead of letting the parent's cursor resolve")
        move(float(a0))
        assert header.cursor().shape() == Cursor.SplitHCursor

        QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=QPoint(int(a0), y))
        qapp.processEvents()
        assert _override_shape() == Cursor.SplitHCursor
        QTest.mouseRelease(header, Qt.MouseButton.LeftButton, pos=QPoint(int(non_hit_x), y))
        qapp.processEvents()
        assert QGuiApplication.overrideCursor() is None, "normal drag end did not pop the override"
        assert header.cursor().shape() == Cursor.WaitCursor, (
            "drag end away from a boundary pinned an Arrow cursor instead of unsetting the widget cursor")
    finally:
        _cleanup_header(header, table)
        table.deleteLater()


def test_normal_drag_across_the_header_pushes_and_pops_once(qapp):
    table = _table(qapp)
    header = table.header()
    try:
        assert QGuiApplication.overrideCursor() is None
        _push_sentinels()
        a0, b0 = header._boundaries()
        header.set_column_split(0.3, 0.7)
        _settle(qapp)
        announced = []
        header.split_changed.connect(lambda a, b: announced.append((a, b)))
        y = max(1, header.height() // 2)
        start_x = int(header._boundaries()[0])
        QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=QPoint(start_x, y))
        qapp.processEvents()
        assert _override_shape() == Qt.CursorShape.SplitHCursor
        # A real button-held move across the strip keeps the drag alive and moves the split.
        local = QPointF(start_x - 40, y)
        gpos = QPointF(header.mapToGlobal(QPoint(int(start_x - 40), y)))
        header.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, local, gpos,
                                          Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                                          Qt.KeyboardModifier.NoModifier))
        qapp.processEvents()
        assert header._drag == "a"
        QTest.mouseRelease(header, Qt.MouseButton.LeftButton, pos=QPoint(int(start_x - 40), y))
        qapp.processEvents()
        assert _override_shape() == Qt.CursorShape.BusyCursor, "normal drag end did not pop exactly one override"
        assert header._drag is None and not header._split_filter_on
        assert len(announced) == 1, f"a completed drag must announce once: {announced}"
    finally:
        _cleanup_header(header, table)
        table.deleteLater()


# --- B6: right click uses the emitting row/event point, never QCursor.pos() ------------------------


def _right_click_row(qapp, table, index: int, local: QPoint) -> None:
    row = table.row_at(index)
    assert isinstance(row, QueueRowButton), f"no row widget at {index}"
    gpos = QPointF(row.mapToGlobal(local))
    for kind, buttons in ((QEvent.Type.MouseButtonPress, Qt.MouseButton.RightButton),
                          (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)):
        event = QMouseEvent(kind, QPointF(local), gpos, Qt.MouseButton.RightButton, buttons,
                            Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(row, event)
        qapp.processEvents()
    _settle(qapp)


def test_right_click_selects_the_event_row_even_when_global_cursor_is_elsewhere(qapp):
    table = _table(qapp, rows=4)
    try:
        row_b = table.row_at(1)
        row_c = table.row_at(2)
        assert row_b is not None and row_c is not None
        # Put the platform cursor on row C and right-click row B synthetically.
        QCursor.setPos(row_c.mapToGlobal(row_c.columns().title.center().toPoint()))
        qapp.processEvents()
        opened: list[QPoint] = []
        table.customContextMenuRequested.connect(opened.append)

        local = row_b.columns().title.center().toPoint()
        _right_click_row(qapp, table, 1, local)

        assert table.selectedRows() == [1], (
            f"right click on row 1 selected {table.selectedRows()} (the global cursor was on row 2)")
        assert table.currentRow() == 1
        assert len(opened) == 1, f"expected one context-menu request, got {opened}"
        expected = row_b.mapTo(table, local)
        assert opened[0] == expected, (
            f"context menu opened at {opened[0]} instead of the event point {expected}")
    finally:
        table.deleteLater()


def test_right_click_inside_a_multi_selection_keeps_the_block(qapp):
    table = _table(qapp, rows=5)
    try:
        table.select(0)
        table.select(2, modifiers=Qt.KeyboardModifier.ShiftModifier)
        _settle(qapp)
        assert table.selectedRows() == [0, 1, 2]
        row_clicked = table.row_at(1)
        row_elsewhere = table.row_at(4)
        assert row_clicked is not None and row_elsewhere is not None
        QCursor.setPos(row_elsewhere.mapToGlobal(row_elsewhere.columns().title.center().toPoint()))
        qapp.processEvents()
        opened: list[QPoint] = []
        table.customContextMenuRequested.connect(opened.append)
        local = row_clicked.columns().title.center().toPoint()
        _right_click_row(qapp, table, 1, local)
        assert table.selectedRows() == [0, 1, 2], (
            f"right click inside the block collapsed it to {table.selectedRows()}")
        assert opened and opened[0] == row_clicked.mapTo(table, local)
    finally:
        table.deleteLater()


def test_queue_table_never_reads_the_global_cursor_position():
    offenders = []
    for path in sorted(QUEUE_TABLE_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "QCursor.pos" in text or "QCursor.pos(" in text:
            offenders.append(path.name)
    assert not offenders, f"queue_table code must not derive input from QCursor.pos(): {offenders}"


# --- B4: painted path hover forwarding + no toolkit-private hover state ---------------------------


def _painted_viewport_point(table, index: int, local: QPointF) -> QPointF:
    body = table.body()
    box = body._row_viewport_rect(index)
    return QPointF(box.x() + local.x(), box.y() + local.y())


def _send_viewport_event(qapp, table, point: QPointF, kind: QEvent.Type, *,
                         button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.NoButton) -> None:
    viewport = table.body().viewport()
    gpos = QPointF(viewport.mapToGlobal(point.toPoint()))
    event = QMouseEvent(kind, point, gpos, button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(viewport, event)
    _settle(qapp)


def _hovered_menu(row) -> bool:
    return ButtonState.HOVERED in row.region_states(QUEUE_REGION_MENU)


def _hovered_plate(row) -> bool:
    from src.ui.widgets.queue_table import QUEUE_REGION_PLATE

    return ButtonState.HOVERED in row.region_states(QUEUE_REGION_PLATE)


def test_painted_hover_forwards_enter_leave_move_symmetrically(qapp, monkeypatch):
    table = _table(qapp, rows=4, painted=True)
    try:
        body = table.body()
        assert body.is_painted()
        rows = [table.row_at(index) for index in range(4)]
        assert all(row is not None for row in rows)
        by_id = {id(row): index for index, row in enumerate(rows)}
        enters: list[int] = []
        leaves: list[int] = []
        orig_enter = QueueRowButton.enterEvent
        orig_leave = QueueRowButton.leaveEvent

        def spy_enter(self, event):
            enters.append(by_id[id(self)])
            return orig_enter(self, event)

        def spy_leave(self, event):
            leaves.append(by_id[id(self)])
            return orig_leave(self, event)

        monkeypatch.setattr(QueueRowButton, "enterEvent", spy_enter)
        monkeypatch.setattr(QueueRowButton, "leaveEvent", spy_leave)

        def menu_point(index: int) -> QPointF:
            return _painted_viewport_point(table, index, rows[index].columns().menu.center())

        def title_point(index: int) -> QPointF:
            return _painted_viewport_point(table, index, rows[index].columns().title.center())

        def gap_point() -> QPointF:
            box0 = body._row_viewport_rect(0)
            box1 = body._row_viewport_rect(1)
            y = (box0.bottom() + box1.top()) / 2.0
            return QPointF(box0.x() + box0.width() / 2.0, y)

        # Row A: Enter once, hover lights its menu region.
        _send_viewport_event(qapp, table, menu_point(0), QEvent.Type.MouseMove)
        assert enters == [0], f"moving into row 0 did not send exactly one Enter: {enters}"
        assert leaves == []
        assert _hovered_menu(rows[0]) and not _hovered_menu(rows[1])

        # Move inside row A to a different region: no second Enter/Leave, hover moves within the row.
        _send_viewport_event(qapp, table, title_point(0), QEvent.Type.MouseMove)
        assert enters == [0] and leaves == []
        assert not _hovered_menu(rows[0]) and _hovered_plate(rows[0])

        # Row A -> Row B: Leave A once, Enter B once; B's menu lights and A's clears.
        _send_viewport_event(qapp, table, menu_point(1), QEvent.Type.MouseMove)
        assert leaves == [0], f"leaving row 0 did not send exactly one Leave: {leaves}"
        assert enters == [0, 1], f"entering row 1 did not send exactly one Enter: {enters}"
        assert not _hovered_menu(rows[0]) and _hovered_menu(rows[1])

        # Row B -> gap: Leave B once, no Enter.
        _send_viewport_event(qapp, table, gap_point(), QEvent.Type.MouseMove)
        assert leaves == [0, 1]
        assert enters == [0, 1]
        assert not _hovered_menu(rows[1])

        # Another move in the gap must not double-Leave.
        _send_viewport_event(qapp, table, gap_point(), QEvent.Type.MouseMove)
        assert leaves == [0, 1], f"moving inside the gap double-left a row: {leaves}"

        # Gap -> Row C -> outside: Enter C once, viewport Leave sends C one Leave.
        _send_viewport_event(qapp, table, menu_point(2), QEvent.Type.MouseMove)
        assert enters == [0, 1, 2] and leaves == [0, 1]
        assert _hovered_menu(rows[2])
        viewport = body.viewport()
        QApplication.sendEvent(viewport, QEvent(QEvent.Type.Leave))
        _settle(qapp)
        assert leaves == [0, 1, 2], f"leaving the viewport did not send exactly one Leave: {leaves}"
        assert not _hovered_menu(rows[2])
        # A repeated viewport Leave is a no-op (no double-Leave).
        QApplication.sendEvent(viewport, QEvent(QEvent.Type.Leave))
        _settle(qapp)
        assert leaves == [0, 1, 2]
    finally:
        table.deleteLater()


def test_painted_hover_invalidates_the_row_cells_it_moves_between(qapp, monkeypatch):
    table = _table(qapp, rows=4, painted=True)
    try:
        body = table.body()
        rows = [table.row_at(index) for index in range(4)]
        calls: list[int] = []
        original = body.invalidate_row

        def spy(index):
            calls.append(int(index))
            return original(index)

        monkeypatch.setattr(body, "invalidate_row", spy)

        def menu_point(index: int) -> QPointF:
            return _painted_viewport_point(table, index, rows[index].columns().menu.center())

        _send_viewport_event(qapp, table, menu_point(0), QEvent.Type.MouseMove)
        assert 0 in calls, f"hovering row 0 did not invalidate its cell: {calls}"

        calls.clear()
        _send_viewport_event(qapp, table, menu_point(1), QEvent.Type.MouseMove)
        assert 0 in calls and 1 in calls, (
            f"moving hover from row 0 to row 1 must invalidate both cells: {calls}")

        calls.clear()
        box0, box1 = body._row_viewport_rect(0), body._row_viewport_rect(1)
        gap = QPointF(box0.x() + box0.width() / 2.0, (box0.bottom() + box1.top()) / 2.0)
        _send_viewport_event(qapp, table, gap, QEvent.Type.MouseMove)
        assert 1 in calls, f"leaving row 1 into the gap did not invalidate row 1: {calls}"
    finally:
        table.deleteLater()


def test_queue_table_has_no_private_toolkit_hover_access():
    forbidden = (
        "_hovered_region",
        "_update_hover_region",
        "_light_region_from_hover_host",
        "_set_region_state",
    )
    offenders = []
    for path in sorted(QUEUE_TABLE_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.name}:{token}")
    assert not offenders, f"queue_table reaches into toolkit-private hover state: {offenders}"
