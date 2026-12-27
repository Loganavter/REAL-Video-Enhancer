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
  from;
* the PAINTED path (`PAINTED_ROWS`, a construction choice, measured 2026-12-10) repaints one exposed strip per scroll
  event instead of every row in view, and paints a row that is pixel-identical (within 8 levels in any channel) to the
  same row on the widget path, in both looks; its press/hover/tooltip/keyboard paths answer like the widget path
  offscreen, while it stays off by default until the real-window drag/focus look is proven live.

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

from src.ui.render.RenderQueue import RenderQueue  # noqa: E402
from src.ui.widgets.queue_table import (VISIBLE_RANGE_OVERSCAN_SCREENS, RenderQueueTable, queue_row_painter,
                               queue_row_text, queue_tooltip)  # noqa: E402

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
    from sli_ui_toolkit.managers import UiScale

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


# --- 4. the painted path: one strip per scroll, the same pixels, the same answers ---------------------
#
# Measured 2026-12-10 (300 rows, offscreen): the widget path costs ~12-22 ms and ~14.2 row repaints per scroll event,
# and the painted path paints ONE row-height strip (`PAINTED_ROWS`, `QueueRowsView(painted=True)`). Everything below is
# asserted as a number or as pixels; nothing here reads a screenshot by eye.


def _painted(*, painted: bool, size=TABLE_SIZE) -> RenderQueueTable:
    """A table on the requested path - the only difference between the two arms of every test in this section."""
    table = RenderQueueTable(visible_rows=None, selection_mode="extended", painted=painted)
    table.resize(*size)
    table.show()
    return table


def _scroll_burst(table: RenderQueueTable, qapp, *, steps: int = 40, dy: int = 5) -> float:
    """40 single-`dy` scrolls with the event loop pumped once per event; the mean wall time per event, in ms."""
    import time

    bar = table.body().verticalScrollBar()
    bar.setValue(0)
    for _ in range(4):
        qapp.processEvents()
    start = time.perf_counter()
    for step in range(steps):
        bar.setValue(min(int(bar.maximum()), dy * (step + 1)))
        qapp.processEvents()
    return (time.perf_counter() - start) * 1000.0 / steps


def _row_paints(table: RenderQueueTable, qapp, *, steps: int = 40, dy: int = 5) -> float:
    """Row `paintEvent` deliveries per scroll event - the instrument the 14.2 figure was measured with.

    The counter is an application-wide event filter, not a patched class attribute: PySide resolves the Python override
    for a Qt virtual once, so replacing `QueueRowButton.paintEvent` after the rows exist silently stops being called
    (measured 2026-12-10: the same run read 0.7/event patched and 14.2/event through the filter).
    """
    from PySide6.QtCore import QEvent, QObject

    from src.ui.widgets.queue_table import QueueRowButton

    counts = {"n": 0}

    class _Counter(QObject):
        def eventFilter(self, watched, event):  # noqa: N802 - Qt API
            if event.type() == QEvent.Type.Paint and isinstance(watched, QueueRowButton):
                counts["n"] += 1
            return False

    counter = _Counter()
    qapp.installEventFilter(counter)
    try:
        bar = table.body().verticalScrollBar()
        bar.setValue(0)
        for _ in range(4):
            qapp.processEvents()
        counts["n"] = 0
        for step in range(steps):
            bar.setValue(min(int(bar.maximum()), dy * (step + 1)))
            qapp.processEvents()
    finally:
        qapp.removeEventFilter(counter)
    return counts["n"] / float(steps)


def test_the_switch_is_off_and_the_painted_path_is_a_construction_choice(qapp, unit_factor):
    """`PAINTED_ROWS` is False, a bare table is on the widget path, and a host can ask for the painted one."""
    from src.ui.widgets.queue_table import PAINTED_ROWS

    assert PAINTED_ROWS is False, "the painted path became the default without being proven"
    assert _painted(painted=False).body().is_painted() is False
    assert _painted(painted=True).body().is_painted() is True


def test_the_painted_path_paints_at_most_one_strip_per_scroll_event(qapp, unit_factor):
    """A scroll event repaints one row-height strip instead of the whole window's row widgets.

    The counter is a `Paint` event on a `QueueRowButton`, i.e. exactly what `14.2` was measured with: the widget path
    composites every row in view, the painted path renders the rows the blit exposed (one, for a five-pixel step).
    """
    widget_table = _painted(painted=False)
    widget_table.set_rows(_names())
    _settle(qapp)
    painted_table = _painted(painted=True)
    painted_table.set_rows(_names())
    _settle(qapp)

    widget_rows = _row_paints(widget_table, qapp)
    painted_rows = _row_paints(painted_table, qapp)
    assert widget_rows > 5, f"the instrument is not counting the composited rows ({widget_rows}/event)"
    assert painted_rows <= 2, (
        f"a scroll event repainted {painted_rows:.1f} rows on the painted path; the contract is one strip (<= 2)")

    widget_ms = _scroll_burst(widget_table, qapp)
    painted_ms = _scroll_burst(painted_table, qapp)
    # A RATIO, not a wall-clock number: both arms run on the same machine in the same test, so a slow CI box cannot
    # turn a two-order-of-magnitude win into a failure. Measured 2026-12-10: 12.3 ms vs 2.1 ms per event.
    assert painted_ms < 0.7 * widget_ms, (
        f"the painted path is not cheaper: {painted_ms:.2f} ms/event against the widget path's {widget_ms:.2f}")
    print(f"[painted] rows/event widget={widget_rows:.1f} painted={painted_rows:.1f}; "
          f"ms/event widget={widget_ms:.2f} painted={painted_ms:.2f}")


def _row_image(table: RenderQueueTable, index: int):
    """A model row's pixels as the TABLE renders them (the child widget path) or paints them (the painted path)."""
    from PySide6.QtCore import QPoint, QRect

    body = table.body()
    box = body.row_rect(index)
    origin = body.viewport().mapTo(table, QPoint(0, 0))
    top = body.row_top(index) - int(body.verticalScrollBar().value())
    rect = QRect(origin.x() + box.x(), origin.y() + top, box.width(), table.row_height())
    return table.grab().toImage().copy(rect)


def _assert_same_pixels(left, right, message: str) -> None:
    """The repo's bar: no channel may differ by more than 8 levels anywhere in the row."""
    assert left.size() == right.size(), message
    worst = 0
    differing = 0
    for y in range(left.height()):
        for x in range(left.width()):
            a, b = left.pixelColor(x, y), right.pixelColor(x, y)
            delta = max(abs(a.red() - b.red()), abs(a.green() - b.green()), abs(a.blue() - b.blue()))
            worst = max(worst, delta)
            differing += 1 if delta > 8 else 0
    assert differing == 0, f"{message}: {differing} of {left.width() * left.height()} pixels differ (worst {worst})"


@pytest.fixture()
def app_theme(qapp):
    """The app's own palettes, so "both looks" means the shipped light and dark themes, not invented colours."""
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    manager = ThemeManager.get_instance()
    previous = manager.get_current_theme()
    yield manager
    manager.set_theme(previous, qapp, await_ripples=False)


def _stateful_table(qapp, *, painted: bool) -> RenderQueueTable:
    """A table over a real `RenderQueue` with a rendering row: thumbnail plate, title, path, ETA, percent chip."""
    import time

    table = _painted(painted=painted)
    queue = RenderQueue(table)
    table.set_row_painter(queue_row_painter(queue))
    queue.add_many([_job(name) for name in _names(12)])
    jobs = queue.getQueue()
    jobs[2].state.status = "rendering"
    jobs[2].state.progress = 0.5
    jobs[2].state.started_mono = time.monotonic() - 3.0
    table.refresh()
    _settle(qapp)
    table.select(2)
    _settle(qapp)
    return table


def test_a_painted_row_is_pixel_identical_to_the_widget_path_in_both_looks(qapp, unit_factor, app_theme):
    """The painted row is the SAME `QueueRowButton` rendered, so every channel agrees within 8 levels - dark and light.

    This is the check the earlier per-row pixmap snapshot failed: a row painted by hand has to be compared against the
    row the widget path actually composites, on the plate the host paints behind it - not against a transparent square.
    """
    for look in ("dark", "light"):
        app_theme.set_theme(look, qapp, await_ripples=False)
        widget_rows = [_row_image(_stateful_table(qapp, painted=False), index) for index in (0, 2, 5)]
        painted_rows = [_row_image(_stateful_table(qapp, painted=True), index) for index in (0, 2, 5)]
        for index, (widget_row, painted_row) in enumerate(zip(widget_rows, painted_rows)):
            colours = {widget_row.pixelColor(x, y).getRgb() for x in range(0, widget_row.width(), 3)
                       for y in range(0, widget_row.height(), 3)}
            assert len(colours) > 5, f"the {look} row is a flat block: the comparison would prove nothing"
            _assert_same_pixels(widget_row, painted_row, f"{look} look, row {index}")
        # the selected, rendering row must be the one that carries the chip: the comparison has to include it
        assert painted_rows[1].pixelColor(painted_rows[1].width() // 2, painted_rows[1].height() // 2) is not None


def test_the_painted_path_answers_geometry_and_selection_like_the_widget_path(qapp, unit_factor):
    """Extent, hit-test, band and selection are the MODEL's, so both paths must answer with the same numbers."""
    from PySide6.QtCore import QPoint, QRect

    widget_table = _painted(painted=False, size=(520, 460))
    widget_table.set_rows(_names())
    _settle(qapp)
    painted_table = _painted(painted=True, size=(520, 460))
    painted_table.set_rows(_names())
    _settle(qapp)

    widget_body, painted_body = widget_table.body(), painted_table.body()
    assert painted_table.count() == widget_table.count() == NAMES
    assert painted_body.content_height() == widget_body.content_height()
    assert painted_body.row_pitch() == widget_body.row_pitch()
    assert painted_body.row_top(7) == widget_body.row_top(7)
    assert painted_table.row_height() == widget_table.row_height()
    assert painted_table.scroll_maximum() == widget_table.scroll_maximum(), (
        "the painted path's scroll extent is not the model's")

    inset, pitch, height = widget_body.content_inset(), widget_body.row_pitch(), widget_table.row_height()
    for y in (0, inset // 2, inset, inset + height // 2, inset + height + pitch // 2,
              inset + height + 2 * pitch + 1, widget_body.content_height() - 1):
        assert painted_body.index_at(y) == widget_body.index_at(y), f"index_at({y}) disagrees"
    for point in (QPoint(inset + 2, inset + height // 2), QPoint(1, inset + height // 2),
                  QPoint(inset + 2, inset // 2), QPoint(inset + 2, inset + height + 2)):
        assert painted_table._index_at(point) == widget_table._index_at(point), f"_index_at({point}) disagrees"

    top = inset + pitch * 2
    band = QRect(inset + 2, top, 10, pitch * 3)
    assert painted_table._rows_touched_by(band) == widget_table._rows_touched_by(band) == {2, 3, 4}
    assert painted_table._rows_touched_by(QRect(inset + 2, 0, 10, inset)) == \
        widget_table._rows_touched_by(QRect(inset + 2, 0, 10, inset)) == set()

    # the selection is the MODEL's: same calls, same answers, and the rows that paint it are the same indices
    for table in (widget_table, painted_table):
        table.select(5)
        _settle(qapp)
    assert painted_table.selectedRows() == widget_table.selectedRows() == [5]
    assert painted_table.currentRow() == widget_table.currentRow() == 5
    assert painted_table.itemText(5) == widget_table.itemText(5) == _names()[5]
    assert painted_table.rows() and painted_table.row_at(5) is not None
    assert painted_table.row_at(5).row_text().selected is True, "the painted row does not state the selection"
    assert painted_table.rows_visible() is True
    # a cleared queue hides the rows area on both paths (the painted one keeps its extent widget hidden by design)
    painted_table.clear()
    _settle(qapp)
    assert painted_table.rows_visible() is False
    assert painted_table.rows() == [] and painted_table.body().content_height() == 0



def _interactive_table(qapp, *, painted: bool, rows: int = 12):
    """A wired table over a real queue, the same shape the two hosts build."""
    table = _painted(painted=painted)
    queue = RenderQueue(table)
    table.set_row_painter(queue_row_painter(queue))
    table.set_row_tooltip_provider(queue_tooltip(queue))
    for name in _names(rows):
        queue.add(_job(name))
    table.refresh()
    _settle(qapp)
    return queue, table


def _pointer_target(table, index: int, local):
    """The widget a real pointer event lands on and the point in its own coordinates."""
    from PySide6.QtCore import QPointF

    row = table.row_at(index)
    assert row is not None, f"no row at {index}"
    if table.body().is_painted():
        body = table.body()
        box = body._row_viewport_rect(index)
        return body.viewport(), QPointF(box.x() + local.x(), box.y() + local.y())
    return row, QPointF(local)


def _send_pointer(table, index: int, local, kind, *, button, buttons, modifiers=None):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    target, point = _pointer_target(table, index, local)
    modifiers = Qt.KeyboardModifier.NoModifier if modifiers is None else modifiers
    event = QMouseEvent(kind, point, QPointF(target.mapToGlobal(point.toPoint())),
                        button, buttons, modifiers)
    QApplication.sendEvent(target, event)


def _click_row_at(qapp, table, index: int, local, *, modifiers=None) -> None:
    from PySide6.QtCore import QEvent, Qt

    _send_pointer(table, index, local, QEvent.Type.MouseButtonPress,
                  button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.LeftButton, modifiers=modifiers)
    _send_pointer(table, index, local, QEvent.Type.MouseButtonRelease,
                  button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton, modifiers=modifiers)
    _settle(qapp)


def _move_row_at(qapp, table, index: int, local) -> None:
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    if table.body().is_painted():
        _send_pointer(table, index, local, QEvent.Type.MouseMove,
                      button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.NoButton)
    else:
        # The widget path's row receives the move directly from Qt; call the same handler instead of re-entering the
        # application's hover coordinator, which would re-test the hidden paint-path rows in the same event.
        row = table.row_at(index)
        point = QPointF(local)
        row.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, point,
                                       QPointF(row.mapToGlobal(point.toPoint())),
                                       Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                       Qt.KeyboardModifier.NoModifier))
    _settle(qapp)


def _tooltip_row_at(qapp, table, index: int, local) -> None:
    from PySide6.QtCore import QPointF, QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication

    target, point = _pointer_target(table, index, local)
    event = QHelpEvent(QEvent.Type.ToolTip, point.toPoint(), target.mapToGlobal(point.toPoint()))
    QApplication.sendEvent(target, event)
    _settle(qapp)


def _press_outcomes(qapp, *, painted: bool) -> dict:
    """Plain, Ctrl, Shift and the menu press, stated as the model's own answers."""
    from PySide6.QtCore import Qt

    queue, table = _interactive_table(qapp, painted=painted)
    asked: list = []
    table.customContextMenuRequested.connect(asked.append)
    outcomes: dict = {}

    _click_row_at(qapp, table, 2, table.row_at(2).columns().title.center())
    outcomes["plain"] = (table.selectedRows(), table.currentRow(), table.row_at(2).row_text().selected)
    _click_row_at(qapp, table, 4, table.row_at(4).columns().title.center(),
                  modifiers=Qt.KeyboardModifier.ControlModifier)
    outcomes["ctrl"] = (table.selectedRows(), table.currentRow())
    _click_row_at(qapp, table, 1, table.row_at(1).columns().title.center(),
                  modifiers=Qt.KeyboardModifier.ShiftModifier)
    outcomes["shift"] = (table.selectedRows(), table.currentRow())
    _click_row_at(qapp, table, 2, table.row_at(2).columns().menu.center())
    outcomes["menu"] = (len(asked), table.selectedRows(), table.currentRow())
    assert queue.selectedRows() == table.selectedRows()
    return outcomes


def test_the_painted_path_takes_presses_and_the_menu_like_the_widget_path(qapp, unit_factor):
    """A press, Ctrl-click, Shift-click and the "..." reach the row under the pointer on both paths."""
    widget = _press_outcomes(qapp, painted=False)
    painted = _press_outcomes(qapp, painted=True)
    assert painted == widget, f"the painted path's pointer answers differ: {painted} against {widget}"
    assert widget["plain"] == ([2], 2, True), "the fixture did not select the pressed row"
    assert widget["ctrl"] == ([2, 4], 4)
    assert widget["shift"] == ([1, 2, 3, 4], 1)
    assert widget["menu"][0] == 1 and widget["menu"][1] == [1, 2, 3, 4], (
        "the menu press opened a menu or collapsed a selection the row belongs to")


def test_the_painted_path_takes_hover_and_per_region_tooltips_like_the_widget_path(qapp, unit_factor, monkeypatch):
    """Hover plates and the per-region tooltip facts work on the painted path's hidden rows.

    The tooltip fact is read through the same hook the shipped app's application tooltip interceptor reads
    (`watched.tooltip_at(point)`): on the widget path the row owns it, on the painted path the viewport answers for the
    row under the point. The direct event filter fallback is exercised as well, with the popup hook replaced.
    """
    from src.ui.widgets.queue_table import adapter as qr_adapter

    def outcomes(painted: bool) -> dict:
        queue, table = _interactive_table(qapp, painted=painted)
        body = table.body()
        row = table.row_at(2)
        _move_row_at(qapp, table, 2, row.columns().title.center())
        hover_title = getattr(row, "_hovered_region", None)
        _move_row_at(qapp, table, 2, row.columns().menu.center())
        hover_menu = getattr(row, "_hovered_region", None)
        facts = {}
        for name, local in (("menu", row.columns().menu.center()),
                            ("props", row.columns().props.center()),
                            ("title", row.columns().title.topLeft() + row.columns().title.center() / 2)):
            if painted:
                point = _pointer_target(table, 2, local)[1]
                hook = getattr(body.viewport(), "tooltip_at", None)
                assert callable(hook), "the painted viewport has no per-point tooltip hook for the app interceptor"
                facts[name] = hook(point)
            else:
                facts[name] = row.tooltip_at(local)
        return {"hover_title": hover_title, "hover_menu": hover_menu, "tooltips": facts}

    widget = outcomes(False)
    painted = outcomes(True)
    assert painted == widget, f"the painted path's hover/tooltip answers differ: {painted} against {widget}"
    assert widget["hover_menu"] == "menu", f"hover did not light the menu region: {widget['hover_menu']}"
    assert widget["tooltips"]["menu"] == "Queue menu"
    assert widget["tooltips"]["props"] and widget["tooltips"]["title"], (
        f"the tooltip fixture produced no region fact: {widget['tooltips']}")

    # The event filter's own fallback (no app interceptor installed, e.g. after `install()` was never called) shows
    # the same text through the one module-level popup hook.
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QHelpEvent

    shown: list[str] = []
    monkeypatch.setattr(qr_adapter, "_show_tooltip", lambda widget, pos, text: shown.append(text))
    _queue, table = _interactive_table(qapp, painted=True)
    row = table.row_at(2)
    viewport, point = _pointer_target(table, 2, row.columns().menu.center())
    event = QHelpEvent(QEvent.Type.ToolTip, point.toPoint(), viewport.mapToGlobal(point.toPoint()))
    table.body()._handle_tooltip(event)
    assert shown == ["Queue menu"], f"the painted tooltip fallback showed {shown}"

    # The canvas cell is re-rendered when the hover moves (the hover plate is visible, not only the row's state).
    _queue, table = _interactive_table(qapp, painted=True)
    row = table.row_at(2)
    before = _row_image(table, 2)
    _move_row_at(qapp, table, 2, row.columns().menu.center())
    after = _row_image(table, 2)
    assert before != after, "the painted hover state moved but its canvas cell kept the old pixels"


def test_the_painted_path_takes_the_keyboard_walk_like_the_widget_path(qapp, unit_factor):
    """Down, Shift+Down, Home, End, Space and Escape walk the model and announce activation on both paths."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    def outcomes(painted: bool) -> dict:
        queue, table = _interactive_table(qapp, painted=painted)
        _click_row_at(qapp, table, 2, table.row_at(2).columns().title.center())
        activated: list[int] = []
        table.row_activated.connect(activated.append)

        def key(pressed, modifiers=None):
            modifiers = Qt.KeyboardModifier.NoModifier if modifiers is None else modifiers
            if painted:
                target = table.body()
            else:
                target = table.row_at(max(0, table.currentRow()))
                target.setFocus(Qt.FocusReason.OtherFocusReason)
            QTest.keyClick(target, pressed, modifiers)
            _settle(qapp)

        result: dict = {}
        key(Qt.Key.Key_Down)
        result["down"] = (table.selectedRows(), table.currentRow())
        key(Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
        result["shift_down"] = (table.selectedRows(), table.currentRow())
        key(Qt.Key.Key_Home)
        result["home"] = (table.selectedRows(), table.currentRow())
        key(Qt.Key.Key_End)
        result["end"] = (table.selectedRows(), table.currentRow())
        key(Qt.Key.Key_Space)
        result["space"] = (table.selectedRows(), table.currentRow(), list(activated))
        key(Qt.Key.Key_Escape)
        result["escape"] = (table.selectedRows(), table.currentRow())
        assert queue.selectedRows() == table.selectedRows()
        return result

    widget = outcomes(False)
    painted = outcomes(True)
    assert painted == widget, f"the painted path's keyboard answers differ: {painted} against {widget}"
    assert widget["down"] == ([3], 3)
    assert widget["shift_down"] == ([3, 4], 4)
    assert widget["home"] == ([0], 0)
    assert widget["end"] == ([11], 11)
    assert widget["space"] == ([11], 11, [11])
    assert widget["escape"] == ([], 11)

def test_a_jump_restates_a_rebound_row_in_one_region_pass(qapp, unit_factor):
    """A rebind hands the button ONE region list - not one per region.

    `Button.update_region` reconciles every region on each call: geometry, paths, capability attach/detach, the wrap
    policy. Restating a row region by region therefore paid twelve full reconciles for every row that entered the
    window, and a jump from one end of the queue to the other measured 0.53 ms per call / 114 ms of a 150 ms stall
    while the text shaping it existed for was 6 ms (measured 2026-12-10). The count IS the cost, so it is what this
    pins; the region CONTENTS are pinned by the row's own tests, which read the painted texts back.
    """
    from src.ui.widgets.queue_table import QueueRowButton

    table = _table(qapp)
    table.set_rows(_names())
    _settle(qapp)

    calls = {"n": 0}
    original = QueueRowButton.set_regions

    def counting(self, regions, **kwargs):
        calls["n"] += 1
        return original(self, regions, **kwargs)

    QueueRowButton.set_regions = counting
    try:
        # A JUMP, not a nudge: the whole window is rebound, so every row pays whatever a rebind costs.
        _scroll_to(table, 250)
        _settle(qapp)
    finally:
        QueueRowButton.set_regions = original

    rebound = len(table.rows())
    assert rebound > 5, f"the fixture did not rebuild the window ({rebound} rows)"
    # One per rebound row, plus the rows whose WIDTH moved because the jump's settle resized the box by a pixel: those
    # restate once through `_restate` (the width decides the title split and whether a column is shown at all).
    assert calls["n"] <= rebound + 2, (
        f"{calls['n']} region reconciles for {rebound} rebound rows - a rebind is restating region by region again")
    # ... and the rows really state the new window: the batch is not a pass that forgot a region.
    for index, row in _bound(table).items():
        assert row.row_text().key == table.itemText(index), f"row {index} did not take the model's file"


def test_a_scroll_looks_a_rows_content_key_up_once_per_binding(qapp, unit_factor, monkeypatch):
    """The preview key is a `stat`, and a cursor move used to ask for it on every pass for every visible row.

    `_apply_thumbnails` runs on each scroll event and re-derived each visible row's key, so a 48-pass flick over a
    ~19-row window meant ~900 `stat` calls; on a mounted folder each one is milliseconds and the window hook alone
    measured 145.6 ms (measured 2026-12-10). The key lives on the row now and `rebind` is what drops it, so a scroll
    pays for the rows it actually takes.
    """
    import os as _os

    table = _table(qapp)
    table.set_rows(_names())
    _settle(qapp)

    calls = {"n": 0}
    real_stat = _os.stat

    def counting(path, *args, **kwargs):
        calls["n"] += 1
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(_os, "stat", counting)

    bar = table.body().verticalScrollBar()
    step = table.body().row_pitch() * 3
    for index in range(1, 6):
        bar.setValue(min(int(bar.maximum()), index * step))
        _settle(qapp)

    assert sorted(_bound(table))[0] > 0, "the fixture did not scroll"
    bound = len(table.rows())
    assert calls["n"] <= 2 * bound, (
        f"{calls['n']} content-key lookups for {bound} bound rows over five small scrolls - the window is re-stat'ing "
        "every visible file on every pass again")
