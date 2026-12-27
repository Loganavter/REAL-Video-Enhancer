"""A second plain press on the compact card's selected row CLEARS the selection (2026-12-07).

Owner, verbatim: *"нужно сделать чтобы клик по выделенной карточке queue - убирал выделение"*. The card mirrors the
model's selection (`QueueRowSource.selected()` -> `RenderQueue.selectedRows()`), so the toggle has to land where the
selection LIVES: the model's own list. What this file pins, through the real widgets and a real press/release pair:

* **single mode toggles.** Two plain presses on one row of the card leave ZERO rows selected, and BOTH answers -
  the model's `selectedRows()` and the card's - are empty;
* **the cursor moves with it.** A press that clears leaves no stale `currentRow`: the model's list announces
  `currentRowChanged(-1)`, which is what the pane reads as "no row" instead of seeking the cleared one;
* **a press on a row that is not selected still selects it** (and a press on one of SEVERAL selected rows collapses
  the selection to it, rather than clearing);
* **the "..." never toggles.** `open_menu` selects the row its menu acts on through the same `select()` call, so the
  toggle lives on the row's own regions only - a press on the kebab keeps the row selected and still asks for the menu;
* **the tab is untouched.** Its `"extended"` mode keeps plain (collapse to one), Ctrl (toggle one) and Shift (extend).

Offscreen only: the "blue plate is gone" pixel and the menu's greyed Properties row are `LIVE-PROOF WANTED` in
`DONE.md`.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.ui.render.RenderQueue import RenderQueue  # noqa: E402
from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_REGION_MENU,
    RenderQueueTable,
    queue_row_painter,
    queue_tooltip,
)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _job(name: str) -> SimpleNamespace:
    """One queued job: the fields a row states, plus the state `RenderQueue.add` stamps."""
    return SimpleNamespace(
        inputFile=name,
        outputPath="D:/out/Clip.mkv",
        videoWidth=1920,
        videoHeight=1080,
        videoFps=30,
        videoFrameCount=900,
        modelScale=2,
        interpolateTimes=2,
        upscaleModelFile="upscale.pth",
        interpolateModelFile="interp.pth",
        state=None,
    )


def _wired(qapp, rows: int = 4):
    """A real tab table (extended) + the real model + the real card (single), bound like the glue binds them.

    Exactly the stand the other queue tests build: `RenderQueue` owns the selection, the tab table IS the model's own
    list (`RenderQueue.qlistwidget`), and the card is the second host of the same widget class - bound through the
    ONE painter the glue hands both views, which is what carries `QueueRowSource`.
    """
    tab_list = RenderQueueTable(selection_mode="extended")
    tab_list.resize(880, 260)
    tab_list.show()
    queue = RenderQueue(tab_list)
    tab_list.set_row_painter(queue_row_painter(queue))
    tab_list.set_row_tooltip_provider(queue_tooltip(queue))

    card = RenderQueueTable(visible_rows=4)
    card.resize(480, 400)
    card.show()
    # The glue's ONE painter object: the same factory call feeds both hosts, so the card is a view of the SAME model.
    card.set_row_painter(queue_row_painter(queue))
    card.set_row_tooltip_provider(queue_tooltip(queue))
    _settle(qapp)

    for index in range(rows):
        queue.add(_job(f"D:/videos/clip_{index}.mkv"))
    tab_list.refresh()
    card.set_rows(list(queue.inputNameList))   # `refresh_queue_preview_rows`' own mirror call
    card.refresh()
    _settle(qapp)
    return queue, tab_list, card


def _mouse(row, local: QPoint, kind) -> QMouseEvent:
    """One real mouse event at `local` on `row`, in both coordinate spaces Qt hands a widget."""
    gpos = QPointF(row.mapToGlobal(local))
    buttons = Qt.MouseButton.LeftButton if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
    return QMouseEvent(kind, QPointF(local), gpos, Qt.MouseButton.LeftButton, buttons,
                       Qt.KeyboardModifier.NoModifier)


def _press(qapp, row, local: QPoint) -> None:
    """A press and its release at `local`, delivered like the platform delivers a plain click.

    The row's `regionClicked` is emitted on the RELEASE, so both events are required; sending them explicitly (rather
    than `QTest.mouseClick`) keeps a second press from being synthesised as a double click.
    """
    QApplication.sendEvent(row, _mouse(row, local, QEvent.Type.MouseButtonPress))
    QApplication.sendEvent(row, _mouse(row, local, QEvent.Type.MouseButtonRelease))
    _settle(qapp)


def _click_row(qapp, table, index: int) -> None:
    """A plain press on the row's own body (its title column - the row is one selectable cell)."""
    row = table.row_widget(index)
    assert row is not None, f"no row at {index}"
    _press(qapp, row, row.columns().title.center().toPoint())


# --- 1. the reported gesture: two plain presses on one card row clear the selection -----------------


def test_two_plain_presses_on_one_card_row_clear_the_model_selection(qapp):
    """The user's report: the second click on the selected card row must leave NOTHING selected.

    Both answers are asserted because they are read by different consumers - `RenderQueue.selectedRows()` drives the
    context menu's Properties/Pause/Cancel/Remove, and the card's own `selectedRows()` is what its plate paints from.
    """
    queue, tab_list, card = _wired(qapp)
    seen: list[int] = []
    tab_list.currentRowChanged.connect(seen.append)

    _click_row(qapp, card, 0)
    assert queue.selectedRows() == [0], "the first press must select the row in the model"
    assert card.selectedRows() == [0], "the card's own answer disagrees with the model"
    assert tab_list.currentRow() == 0
    assert card.row_widget(0).row_text().selected, "the model's selection did not reach the card's plate"

    _click_row(qapp, card, 0)

    assert queue.selectedRows() == [], "the second press on the selected card row did not clear the model's selection"
    assert card.selectedRows() == [], "the card's own answer still says a row is selected"
    assert tab_list.selectedRows() == [], "the model's own list kept the selection"
    assert not card.row_widget(0).row_text().selected, "the card still paints the cleared row's plate"

    # ... and nothing is left CURRENT for the pane to follow: a press that clears is not a selection of -1's row.
    assert tab_list.currentRow() == -1, "a press that clears left a stale current row"
    assert seen == [0, -1], f"the model announced {seen} instead of the move and the clear"

    # the toggle is a toggle, not a one-way clear: a third press selects the row again
    _click_row(qapp, card, 0)
    assert queue.selectedRows() == [0]
    assert card.selectedRows() == [0]
    assert tab_list.currentRow() == 0


# --- 2. a press on a row that is not selected still selects it --------------------------------------


def test_a_press_on_another_row_moves_the_selection(qapp):
    """Selection is a move first: the toggle only applies to the row that is the ONLY selected one."""
    queue, _, card = _wired(qapp)

    _click_row(qapp, card, 0)
    assert queue.selectedRows() == [0]

    _click_row(qapp, card, 2)
    assert queue.selectedRows() == [2], "a press on another row must move the selection, not clear it"
    assert card.selectedRows() == [2]
    assert not card.row_widget(0).row_text().selected
    assert card.row_widget(2).row_text().selected


def test_a_press_on_one_of_several_selected_rows_collapses_to_it(qapp):
    """Extended selection made in the tab, then a card press: the card is single mode, so it keeps that ONE row.

    This is the "already the only selected one" condition in the small: with two rows selected the press must not
    clear anything, it must leave the clicked row selected alone.
    """
    queue, tab_list, card = _wired(qapp)

    tab_list.select(0)
    tab_list.select(2, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert queue.selectedRows() == [0, 2]

    _click_row(qapp, card, 0)
    assert queue.selectedRows() == [0], "the card cleared a row it should simply have kept as the selection"
    assert card.selectedRows() == [0]
    assert tab_list.currentRow() == 0


# --- 3. the "..." never toggles: the menu's own subject stays selected -------------------------------


def test_a_press_on_the_menu_region_never_clears_the_selection(qapp):
    """`open_menu` selects the row its menu acts on through the same call - a toggle there would empty the menu.

    The row the menu is asked from must stay selected, so Properties/Remove still have a subject, and the request must
    still be emitted.
    """
    queue, tab_list, card = _wired(qapp)
    asked: list[QPoint] = []
    tab_list.customContextMenuRequested.connect(asked.append)

    _click_row(qapp, card, 0)
    assert queue.selectedRows() == [0]

    row = card.row_widget(0)
    _press(qapp, row, row.region_rect(QUEUE_REGION_MENU).center().toPoint())

    assert asked, "the '...' region stopped asking the tab's list for its context menu"
    assert queue.selectedRows() == [0], "a press on the '...' cleared the row the menu acts on"
    assert card.selectedRows() == [0]
    assert tab_list.currentRow() == 0


# --- 4. the Render Queue tab keeps its extended selection ------------------------------------------


def test_the_tab_keeps_plain_ctrl_and_shift(qapp):
    """`"extended"` is unchanged: a plain press collapses to the row, Ctrl toggles one, Shift extends the block."""
    queue, tab_list, _ = _wired(qapp)

    _click_row(qapp, tab_list, 0)
    assert queue.selectedRows() == [0]
    _click_row(qapp, tab_list, 0)
    assert queue.selectedRows() == [0], "the tab's second plain press must not clear its selection"

    tab_list.select(2, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert queue.selectedRows() == [0, 2], "Ctrl must add a row in the tab"
    tab_list.select(2, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert queue.selectedRows() == [0], "Ctrl on a selected row must take it out in the tab"

    tab_list.select(3, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert queue.selectedRows() == [2, 3], "Shift must extend from the anchor in the tab"
    assert tab_list.selection() == [2, 3]
    # a plain press is still a collapse, even from a block
    _click_row(qapp, tab_list, 1)
    assert queue.selectedRows() == [1]
    _click_row(qapp, tab_list, 1)
    assert queue.selectedRows() == [1], "the tab gained the card's toggle"


# --- 5. a right click inside a multi-selection keeps it (defect 5, 2026-12-08) -----------------------


def test_a_right_click_inside_a_shift_selection_keeps_the_selection_for_the_menu(qapp):
    """Shift-select several rows, release, right-click one of them: the menu acts on the WHOLE selection.

    `_on_row_right_clicked` used to call `select(index)` unconditionally. That is the plain-press path, so it
    collapsed the block to the clicked row before the menu opened - Pause/Cancel/Remove then acted on one row,
    although the visible selection was several (defect 5, measured 2026-12-08).

    Breaks it: the pre-fix call leaves `selectedRows()` at `[1]` instead of `[0, 1, 2]`.
    """
    from PySide6.QtGui import QCursor

    queue, tab_list, _card = _wired(qapp, rows=5)
    tab_list.select(0)
    tab_list.select(2, modifiers=Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp)
    assert queue.selectedRows() == [0, 1, 2], "the fixture did not build a shift-extended block"

    body = tab_list._body.widget()
    target = QPoint(20, tab_list.body().row_top(1) + tab_list.row_height() // 2)   # the SECOND row: inside
    QCursor.setPos(body.mapToGlobal(target))
    opened: list = []
    tab_list.customContextMenuRequested.connect(lambda point: opened.append(point))

    tab_list._on_row_right_clicked()
    _settle(qapp)

    assert opened, "the right click stopped asking for the context menu"
    assert queue.selectedRows() == [0, 1, 2], (
        f"the right click collapsed the selection the menu reads: {queue.selectedRows()}")
    assert tab_list.selectedRows() == [0, 1, 2], "the model's own list lost the block"


def test_a_right_click_outside_the_selection_still_moves_it_to_that_row(qapp):
    """The file-manager rule is unchanged: pointing at a row that is NOT selected makes it the menu's subject."""
    from PySide6.QtGui import QCursor

    queue, tab_list, _card = _wired(qapp, rows=5)
    tab_list.select(0)
    tab_list.select(1, modifiers=Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp)
    assert queue.selectedRows() == [0, 1]

    body = tab_list._body.widget()
    target = QPoint(20, tab_list.body().row_top(3) + tab_list.row_height() // 2)   # the FOURTH row: outside
    QCursor.setPos(body.mapToGlobal(target))

    tab_list._on_row_right_clicked()
    _settle(qapp)

    assert queue.selectedRows() == [3], "a right click outside the selection must select the row under the cursor"


def test_an_air_drag_draws_the_selection_band_on_the_single_mode_card(qapp):
    """The band is the widget's own mechanism in both hosts; only the click semantics differ by mode.

    Reported 2026-12-13: drag-selection did nothing on the card because the band start was gated on
    `mode != "single"`. The card is the same widget class as the tab - an air drag now draws the band and
    selects the touched range there too, while a plain row press keeps the single-mode toggle above.
    """
    from PySide6.QtCore import QRect

    queue, _tab, card = _wired(qapp, rows=4)
    _settle(qapp)
    body = card.body()
    widget = body.widget()

    started: list = []
    real_start = card._marquee.start

    def spy(point, *args, **kwargs):
        started.append(point)
        return real_start(point, *args, **kwargs)

    card._marquee.start = spy
    try:
        # Air: the cells' span at the left edge, level with the third row - a press ON a row belongs to that row.
        # Delivered like the tab's band tests: synthetic events through the table filter on the body widget.
        in_span = QPoint(1, body.row_top(2) + card.row_height() // 2)
        event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(in_span), QPointF(widget.mapToGlobal(in_span)),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        card.eventFilter(widget, event)
        assert len(started) == 1, "an air press on the card did not start the band"

        band_rect = QRect(0, body.row_top(0), 220, body.row_top(2) + card.row_height() - body.row_top(0))
        card._on_band_update(band_rect)
        # Mid-drag the card's plates follow the MODEL (the tab's local set IS the model, the card's is not),
        # so the band must sync on update too - before this, the card showed no selection until release.
        assert queue.selectedRows() == [0, 1, 2], f"mid-drag model selection is {queue.selectedRows()}"
        assert card.row_at(1).row_text().selected is True, "mid-drag card plate did not follow the band"
        card._on_band_finish(band_rect)
    finally:
        card._marquee.start = real_start

    assert card.selectedRows() == [0, 1, 2], f"the card band selected {card.selectedRows()}, not the touched range"
    assert queue.selectedRows() == [0, 1, 2], (
        f"the card band did not commit to the model selection: {queue.selectedRows()}")
    # The plates follow the model, and the sync arrives without currentRowChanged - the card must restate
    # itself at commit or its rows keep painting the pre-drag selection (measured live 2026-12-13).
    assert card.row_at(1).row_text().selected is True, "the card's rows did not restate after the band commit"
