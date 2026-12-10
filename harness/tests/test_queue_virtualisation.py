"""Only the rows in VIEW exist, and a scroll REUSES them: the table is a view of the model, not a copy of it.

Measured 2026-12-10 on a leased display: one `QueueRowButton` costs ~21 ms to build (sixteen Button children, the
profile dominated by `queue_row_columns` through `_row`'s `rect_fn`), and the old body built every row of the model -
a folder add of 300 files therefore spent ~10 s of GUI time on rows nobody was looking at, after the quadratic part of
the add had already been removed (`RenderQueue.add_many`).

What this file pins, all of it asserted as a NUMBER and by widget IDENTITY rather than described:

* 300 names hold at most a page plus one screen of overscan of row widgets - the exact count of the shipped 520x460
  table is stated, not just an upper bound;
* after a scroll the built rows are the tail's, and the SAME widget objects were rebound (id sets compared);
* `content_height()` is the MODEL's height, so the bar still reaches the 300th row;
* `currentRow()` / `selectedRows()` / `itemText()` answer by MODEL index after any scroll, and a row that comes back
  into view paints the selection and the progress it holds in the model - not the state of the row it was recycled
  from.

Offscreen only: the pixels of a rebound row and the smoothness of a real 300-file scroll are `LIVE-PROOF WANTED`.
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

from src.ui.RenderQueue import RenderQueue  # noqa: E402
from src.ui.queue_rows import (SCROLL_PAINT_HOLD_MAX_MS, VISIBLE_RANGE_OVERSCAN_SCREENS, RenderQueueTable,
                               queue_row_painter, queue_row_text)  # noqa: E402

#: Enough rows that "built everything" and "built the window" are different numbers by an order of magnitude.
NAMES = 300
#: The table box these numbers are stated for: 520 x 460 gives 430 px of row viewport over 44 px rows.
TABLE_SIZE = (520, 460)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture()
def unit_factor():
    """Pin the UI factor at 1.0: the numbers below (44 px rows, a ten-row page) are design px."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    yield scale
    scale.set_factor(before)


def _names(count: int = NAMES) -> list[str]:
    return [f"D:/videos/clip_{index:03d}.mkv" for index in range(count)]


def _table(qapp, *, rows: int | None = None, size=TABLE_SIZE) -> RenderQueueTable:
    table = RenderQueueTable(visible_rows=rows, selection_mode="extended")
    table.resize(*size)
    table.show()
    _settle(qapp)
    return table


def _job(name: str) -> SimpleNamespace:
    """One queued job: the fields a row states (the same shape `test_queue_rows_selection` uses)."""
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


def _scroll_to(table: RenderQueueTable, index: int) -> None:
    """Scroll so MODEL row `index` is the first visible one."""
    bar = table.body().verticalScrollBar()
    bar.setValue(min(int(bar.maximum()), table.body().row_top(index)))


def _bound(table: RenderQueueTable) -> dict[int, object]:
    """The model index -> widget map the body holds (the assertion surface for "what exists")."""
    return dict(table.body()._bound)


# --- 1. a 300-file queue builds a window, not a list ------------------------------------------------


def test_a_large_queue_holds_only_a_page_plus_overscan_of_rows(qapp, unit_factor):
    """300 names, 15 row widgets: one page (ten rows) plus the overscan the top of the list has room for."""
    table = _table(qapp)
    table.set_rows(_names())
    _settle(qapp)
    body = table.body()

    page = body.page_rows()
    overscan = body.overscan_rows()
    below = overscan - overscan // 2

    assert table.count() == NAMES, "the table lost rows: the MODEL's length is the list's length"
    # The numbers are DERIVED from the shipped constants: the overscan is a share of a screen, and a large queue's
    # widget count follows it (halved from a full screen on 2026-12-10: a scroll rebinds every row that enters the
    # window, so a page of overscan past the viewport cost ~5 rebinds per event instead of ~3).
    assert (page, table.row_height()) == (10, 44), (
        f"the shipped box changed shape: page={page} row={table.row_height()}")
    assert overscan == max(0, int(round(page * VISIBLE_RANGE_OVERSCAN_SCREENS))), (
        f"the overscan {overscan} is not the declared share of a {page}-row page")
    assert len(table.rows()) == page + below, (
        f"the table built {len(table.rows())} row widgets for {NAMES} names; a page + overscan is {page + below}")
    assert len(table.rows()) <= page + overscan, "more widgets than a page plus its overscan"
    assert sorted(_bound(table)) == list(range(page + below)), "the built rows are not the head of the model"

    # ... and it stays that way past the head of the list: the window is a page plus a FULL overscan in the middle.
    _scroll_to(table, 150)
    _settle(qapp)
    assert len(table.rows()) == page + overscan, (
        f"mid-list the table built {len(table.rows())} rows; the window is one page plus its overscan")
    assert len(table.rows()) < NAMES // 10, "the table is still building a large fraction of the queue"


def test_scrolling_rebinds_the_same_widgets_to_the_rows_in_view(qapp, unit_factor):
    """Two scrolls, one set of widget objects: the pool rebinds, it does not rebuild."""
    table = _table(qapp)
    table.set_rows(_names())
    _settle(qapp)

    _scroll_to(table, 150)
    _settle(qapp)
    first = {id(row) for row in table.rows()}
    first_indices = sorted(_bound(table))
    assert first_indices[0] >= 140 and first_indices[-1] <= 200, f"the window did not follow the bar: {first_indices}"

    _scroll_to(table, 200)
    _settle(qapp)
    second = {id(row) for row in table.rows()}
    second_indices = sorted(_bound(table))

    assert second_indices != first_indices, "the fixture did not actually scroll"
    assert second == first, (
        "a scroll created new row widgets instead of rebinding the pooled ones "
        f"({len(second - first)} widgets were rebuilt)")
    assert len(table.rows()) == len({id(row) for row in table.rows()}), "one widget is bound to two rows"

    # every widget states the model index it now stands for, and its geometry is that row's place in the MODEL
    height = table.row_height()
    for index, row in _bound(table).items():
        assert row.scrub_report()["index"] == index, "a rebound row still reports the index it had"
        assert row.y() == table.body().row_top(index), (
            f"row {index} is drawn at y={row.y()}, not at its model offset {table.body().row_top(index)}")

    # the tail: the last row is built, the head is not
    bar = table.body().verticalScrollBar()
    bar.setValue(int(bar.maximum()))
    _settle(qapp)
    # The tail window ends at the model's end and is contiguous. Its SIZE is one page plus the overscan above it,
    # clipped by the list's own end - and the bottom air takes a few pixels of the viewport, so the last screen holds
    # one row fewer than a mid-list page (measured 2026-12-10: 14 built rows against 15 mid-list). Stated as the
    # contract, not as a literal count: the last row is built, the window is contiguous, and it is no wider than a
    # page plus its overscan.
    tail = sorted(_bound(table))
    assert tail[-1] == NAMES - 1, "the 300th row never got a widget"
    assert tail == list(range(tail[0], NAMES)), f"the end of the list is not one contiguous window: {tail}"
    assert len(tail) <= table.body().page_rows() + table.body().overscan_rows(), (
        f"the tail window built {len(tail)} rows, more than a page plus its overscan")
    assert table.row_at(NAMES - 1) is not None, "the 300th row never got a widget"
    assert table.row_at(0) is None, "a row 300 rows away is still built"


def test_content_height_is_the_models_and_the_bar_reaches_the_last_row(qapp, unit_factor):
    """The scroll extent belongs to the MODEL: 300 rows of extent, 20 rows of widgets."""
    table = _table(qapp)
    table.set_rows(_names())
    _settle(qapp)
    body = table.body()
    viewport = body.viewport().height()

    expected = body.content_height_for(NAMES)
    assert body.content_height() == expected, (
        f"the extent is {body.content_height()} px for {NAMES} rows of {table.row_height()} px plus their air "
        f"({expected} px)")
    assert table.scroll_maximum() == body.content_height() - viewport, (
        "the bar cannot reach the end of the model")
    assert table.scroll_maximum() > 0

    body.verticalScrollBar().setValue(int(body.verticalScrollBar().maximum()))
    _settle(qapp)
    assert body.verticalScrollBar().value() == table.scroll_maximum()
    assert table.row_at(NAMES - 1) is not None, "the last row is not on screen at the end of the bar"


def test_current_row_selection_and_item_text_answer_by_model_index_after_a_scroll(qapp, unit_factor):
    """The cursor and the selection are the MODEL's, so a scroll cannot move them."""
    table = _table(qapp)
    names = _names()
    table.set_rows(names)
    _settle(qapp)

    table.select(5)
    _settle(qapp)
    assert table.currentRow() == 5 and table.selectedRows() == [5]
    assert table.itemText(5) == names[5]

    _scroll_to(table, 250)
    _settle(qapp)
    assert table.currentRow() == 5, "the scroll moved the cursor"
    assert table.selectedRows() == [5], "the scroll moved the selection"
    assert table.itemText(5) == names[5]
    assert table.row_at(5) is None, "row 5 is out of view, so it has no widget"
    assert table.itemText(NAMES - 1) == names[NAMES - 1], "itemText is not model-addressed"

    # moving the cursor back BUILDS the row it landed on, and the row paints the model's selection (not the state of
    # whatever row the widget was recycled from)
    table.setCurrentRow(299)
    _settle(qapp)
    assert table.currentRow() == 299
    assert table.row_at(299) is not None, "setCurrentRow did not bring its row into the window"
    assert table.row_at(299).row_text().selected, "the newly built row does not paint the selection"

    _scroll_to(table, 0)
    _settle(qapp)
    assert table.selectedRows() == [299], "scrolling away from the selected row cleared it"
    assert table.row_at(5) is not None and not table.row_at(5).row_text().selected, (
        "a recycled row kept another row's selection wash")


# --- 2. a recycled row states the JOB it now stands for ---------------------------------------------


def test_a_recycled_row_states_the_job_it_now_stands_for(qapp, unit_factor):
    """Status, progress and badge come from the model on rebind: the widget is a view, not storage."""
    table = _table(qapp)
    queue = RenderQueue(table)
    table.set_row_painter(queue_row_painter(queue))

    queue.add_many([_job(name) for name in _names()])
    jobs = queue.getQueue()
    rendered = jobs[-1]
    rendered.state.status = "rendering"
    rendered.state.progress = 0.5
    rendered.state.started_mono = 1.0
    table.refresh()
    _settle(qapp)

    head = table.row_at(0)
    assert head is not None
    assert head.row_text().percent == "", "a pending row must not carry a progress chip"
    head_widgets = {id(row) for row in table.rows()}

    bar = table.body().verticalScrollBar()
    bar.setValue(int(bar.maximum()))
    _settle(qapp)

    tail = table.row_at(NAMES - 1)
    assert tail is not None
    assert id(tail) in head_widgets, "the tail got a fresh widget instead of one recycled from the head"
    assert tail.row_text().percent == "50%", (
        f"the recycled row states {tail.row_text().percent!r} instead of the model's 50%")
    assert tail.row_text().key == _names()[NAMES - 1], "the recycled row stands for the wrong job"
    # the row above the last one is pending, and it must not have inherited the running job's chip
    assert table.row_at(NAMES - 2).row_text().percent == ""

    # scroll back: the head row states the head job's own (empty) progress again - nothing of the tail survives
    bar.setValue(0)
    _settle(qapp)
    back = table.row_at(0)
    assert back is not None
    assert id(back) in head_widgets, "the scroll back built a new widget"
    assert back.row_text().percent == ""
    assert back.row_text().key == _names()[0]
    assert back.scrub_report()["index"] == 0


# --- 3. the surface a host and the capture channel call is unchanged ---------------------------------


def test_the_list_surface_answers_for_the_whole_model_not_for_the_window(qapp, unit_factor):
    """`addItem`/`insertItem`/`takeItem`/`clear`/`count` keep working while only a window is built."""
    table = _table(qapp)
    table.set_rows(_names(40))
    _settle(qapp)

    table.addItem("D:/videos/extra.mkv")
    _settle(qapp)
    assert table.count() == 41 and table.itemText(40) == "D:/videos/extra.mkv"

    table.insertItem(0, "D:/videos/first.mkv")
    _settle(qapp)
    assert table.count() == 42
    assert table.itemText(0) == "D:/videos/first.mkv", "an insert did not reach the top of the model"
    assert table.row_at(0) is not None and table.row_at(0).row_text().key == "D:/videos/first.mkv"
    removed = table.takeItem(0)
    _settle(qapp)
    assert removed == "D:/videos/first.mkv" and table.count() == 41
    assert table.row_at(0) is not None and table.row_at(0).row_text().key == _names()[0]

    table.clear()
    _settle(qapp)
    assert table.count() == 0 and table.rows() == [], "a cleared queue still has rows"
    assert table.body().content_height() == 0


def test_row_text_is_the_models_own_fields(qapp, unit_factor):
    """A sanity line for the recycled path: the row's text is built from the job, never parsed from a widget."""
    job = _job("D:/videos/plain.mkv")
    text = queue_row_text(job)
    assert text.title == "plain"
    assert text.meta == "1920 × 1080px, 30 FPS"

def test_a_burst_of_scroll_events_holds_the_paint_and_releases_it_once(qapp, unit_factor):
    """A fast scroll paints ONCE when the events stop, not once per event.

    Each scroll event repainted the whole viewport (14 rows: the rows are child widgets of a model-tall content widget
    the area moves), which measured ~19.6-23 ms per event on a 300-row queue (2026-12-10). The window still follows
    every event - a hit-test or a reader must see the position the bar points at - and only the PAINT is held, with a
    ceiling so a continuous drag is still repainted.
    """
    table = _table(qapp)
    table.set_rows(_names())
    _settle(qapp)
    body = table.body()
    bar = body.verticalScrollBar()

    bar.setValue(int(bar.value()) + 30 * table.row_height())   # far enough that the WINDOW moves, not just the offset
    _settle(qapp)
    assert not body.updatesEnabled(), "the first scroll event did not hold the paint"
    assert sorted(_bound(table))[0] > 0, "the window did not follow the bar while the paint was held"

    # the release the timer performs
    body._release_scroll_paint()
    assert body.updatesEnabled(), "the held frame was never released"

    # the ceiling: a drag that keeps restarting the 16 ms hold still gets a frame within the cap - the list keeps
    # moving during the gesture instead of waiting for it to end
    bar.setValue(int(bar.value()) + 30 * table.row_height())
    _settle(qapp)
    assert not body.updatesEnabled()
    assert body._scroll_hold_cap.isActive(), "no ceiling was armed for a continuous drag"
    from PySide6.QtTest import QTest

    QTest.qWait(SCROLL_PAINT_HOLD_MAX_MS + 20)
    assert body.updatesEnabled(), "the ceiling did not release a frame during a continuous drag"
    assert not body._scroll_hold_cap.isActive()
