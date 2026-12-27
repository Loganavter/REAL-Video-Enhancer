"""Two draggable column boundaries on the Render Queue table, as SHARES of the row's width.

The rows and the caption band already read one geometry (`queue_row_columns`); the two saved boundaries are added to
that one answer, never to a second renderer. What this file pins:

* **the default is not a change** - with no saved shares the geometry is byte-for-byte the pre-change arithmetic at
  three widths, and the table/header report ``(None, None)``;
* **shares move the boundaries, clamps hold** - the title keeps its floor, the properties column is dropped when it
  cannot hold a path, ``b`` is the status column's left edge (badge/menu stay right-aligned; the status column
  widens/narrows between its floor and the badge), ``a < b`` with air, and absurd shares (0.0, 1.0, a > b)
  and a hand-edited junk string never raise or leave a region outside its own row;
* **the gesture is on the header** - a synthetic drag moves a boundary live and emits ``split_changed`` exactly once,
  on release, not on each move;
* **the file is written once per gesture**, and a fresh table on the same settings restores the shares;
* **the captions do not drift** - each caption still sits over the column the rows paint after a drag.

Offscreen, real widgets. The band's look on a real window is a live-proof matter, not this file's.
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

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_CAPTION_EXPORTS,
    QUEUE_CAPTION_PROPERTIES,
    QUEUE_CAPTION_STATUS,
    QueueRowMetrics,
    RenderQueueTable,
    queue_row_columns,
)
from src.ui.settings.settings_store import (  # noqa: E402
    QUEUE_COL_SHARE_A_KEY,
    QUEUE_COL_SHARE_B_KEY,
    Settings,
    queue_col_share,
)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _toolkit(qapp):
    from src.ui.theme import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


# -- the pre-change arithmetic, copied here so "no shares is byte-identical" is a real comparison -----------------


def _legacy_columns(width: int, height: int, m: QueueRowMetrics):
    width, height = max(0, int(width)), max(0, int(height))
    empty = type(queue_row_columns(0, 0, m).title)()
    if width <= 0 or height <= 0:
        return (empty,) * 8 + (False, False)

    def clamp(rect):
        x = min(max(0.0, rect.x()), float(width))
        y = min(max(0.0, rect.y()), float(height))
        return type(rect)(x, y, max(0.0, min(rect.width(), width - x)),
                          max(0.0, min(rect.height(), height - y)))

    inset, gap, pad = m.inset, m.gap, m.pad
    thumb_y = max(0, (height - m.thumb_h) // 2)
    thumb = type(empty)(inset, thumb_y, min(m.thumb_w, width), min(m.thumb_h, height))
    right = m.status_w + m.status_gap + m.badge_w + m.badge_gap + m.menu_w
    right_x = max(0, width - inset - right)
    band = max(0, height - 2 * pad)
    status = type(empty)(right_x, pad, m.status_w, band)
    badge = type(empty)(right_x + m.status_w + m.status_gap,
                        max(0, (height - m.badge_h) // 2), m.badge_w, m.badge_h)
    menu_x = right_x + m.status_w + m.status_gap + m.badge_w + m.badge_gap
    menu = type(empty)(menu_x, pad, m.menu_w, band)
    left = inset + m.thumb_w + gap
    middle = max(0, right_x - gap - left)
    title = type(empty)(left, 0, middle, height)
    props = path_icon = path = empty
    properties = source = False
    title_w = max(m.title_min, int(round(m.title_share * middle)))
    column_w = middle - gap - title_w
    if column_w >= m.path_min:
        title = type(empty)(left, 0, max(0, title_w), height)
        column_x = left + title.width() + gap
        half = height / 2.0
        props = type(empty)(column_x, 0, column_w, half)
        properties = column_w >= m.props_min
        if not properties:
            props = empty
        glyph_h = max(1.0, min(float(m.path_icon), half - 2 * pad))
        path_icon = type(empty)(column_x, half + (half - glyph_h) / 2.0, m.path_icon, glyph_h)
        path = type(empty)(column_x + m.path_icon + m.path_gap, half,
                           max(0, column_w - m.path_icon - m.path_gap), half)
        source = True
    rects = (clamp(thumb), clamp(title), clamp(props), clamp(path_icon), clamp(path),
             clamp(status), clamp(badge), clamp(menu))
    return rects + (properties, source)


def _as_tuple(columns):
    return (columns.thumb, columns.title, columns.props, columns.path_icon, columns.path,
            columns.status, columns.badge, columns.menu, columns.properties, columns.source)


def _sane(columns, width: int, height: int, m: QueueRowMetrics) -> None:
    """No region leaves its row, and a shown properties column creates air after the title."""
    for rect in _as_tuple(columns)[:8]:
        assert rect.x() >= -0.01 and rect.y() >= -0.01
        assert rect.right() <= width + 0.01 and rect.bottom() <= height + 0.01
    if columns.properties or columns.source:
        # In the path-only band [path_min, props_min) the props LINE rect is empty (x=0) while the path shows.
        shown = columns.props if columns.properties else columns.path_icon
        assert shown.x() >= columns.title.right() + m.gap - 0.01
        assert columns.props.right() <= columns.status.x() - m.gap + 0.01


# -- fixtures -----------------------------------------------------------------------------------------


def _table(qapp, width: int = 1000, *, settings=None):
    _toolkit(qapp)
    table = RenderQueueTable(settings=settings)
    table.resize(width, 400)
    table.set_rows(["D:/videos/clip.mkv"])
    table.header().set_captions_visible(True)
    table.show()
    _settle(qapp)
    return table


def _settings(tmp_path: Path) -> Settings:
    return Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder=str(tmp_path))


# -- 1. the default is unchanged -----------------------------------------------------------------------


def test_no_shares_is_byte_identical_at_three_widths(qapp):
    m = QueueRowMetrics()
    for width in (480, 700, 1000):
        assert _as_tuple(queue_row_columns(width, 44, m)) == _legacy_columns(width, 44, m), width
    table = _table(qapp)
    assert table.column_split() == (None, None)
    assert table.header().column_split() == (None, None)
    assert _as_tuple(table.body().rows()[0].columns()) == _as_tuple(queue_row_columns(
        table.body().rows()[0].width(), 44, QueueRowMetrics.resolve()))


def test_column_split_api_without_a_mouse(qapp):
    table = _table(qapp)
    table.set_column_split(0.35, 0.78)
    assert table.column_split() == (0.35, 0.78)
    assert table.header().column_split() == (0.35, 0.78)
    row = table.body().rows()[0]
    assert row.split() == (0.35, 0.78)
    assert row.columns().title.right() < _sane_default_title_right(row)
    _sane(row.columns(), row.width(), row.height(), row._metrics)


def _sane_default_title_right(row):
    m = row._metrics
    fixed = m.status_w + m.status_gap + m.badge_w + m.badge_gap + m.menu_w
    right_x = max(0, row.width() - m.inset - fixed)
    middle = max(0, right_x - m.gap - (m.inset + m.thumb_w + m.gap))
    return m.inset + m.thumb_w + m.gap + max(m.title_min, int(round(m.title_share * middle)))


# -- 2. shares and their clamps -------------------------------------------------------------------------


def test_shares_move_both_boundaries(qapp):
    m = QueueRowMetrics()
    width = 1200
    default = queue_row_columns(width, 44, m)
    moved = queue_row_columns(width, 44, m, 0.35, 0.78)
    assert moved.title.right() < default.title.right() - 50
    assert moved.props.right() < default.props.right() - 50
    assert not moved.props.isEmpty() and not moved.title.isEmpty()
    _sane(moved, width, 44, m)


def test_status_column_left_edge_is_the_b_boundary(qapp):
    """`b` moves the status column's LEFT edge; badge and menu stay pinned.

    The status column is the flexible part of the right side: dragging `b`
    left widens it (a long state word like "Canceled" fits whole instead of
    eliding in the shipped 46px), dragging right narrows it to its floor -
    never below `status_w` - while badge/menu keep their right-aligned x.
    """
    m = QueueRowMetrics()
    width = 1200
    default = queue_row_columns(width, 44, m)
    widened = queue_row_columns(width, 44, m, 0.35, 0.70)
    assert widened.status.x() < default.status.x() - 100
    assert widened.status.width() > default.status.width() + 100
    assert widened.props.right() == pytest.approx(widened.status.x() - m.gap)
    assert widened.badge.x() == default.badge.x()
    assert widened.menu.x() == default.menu.x()
    _sane(widened, width, 44, m)

    floored = queue_row_columns(width, 44, m, 0.35, 1.0)
    assert floored.status.width() == pytest.approx(m.status_w)
    assert floored.status.x() == pytest.approx(default.status.x())
    _sane(floored, width, 44, m)


def test_dragging_b_moves_the_status_column_and_its_caption(qapp):
    table = _table(qapp)
    header = table.header()
    row = table.body().rows()[0]
    _a, b_before = header._boundaries()
    status_before = row.region_rect("status")
    badge_before = row.region_rect("badge")
    caption_before = header.caption_labels()[QUEUE_CAPTION_STATUS].x()

    _drag(qapp, header, b_before, -180, "b")
    _settle(qapp)

    status_after = row.region_rect("status")
    assert status_after.x() < status_before.x() - 100
    assert status_after.width() > status_before.width() + 100
    assert row.region_rect("badge").x() == badge_before.x()
    assert header.caption_labels()[QUEUE_CAPTION_STATUS].x() < caption_before - 100
    # No dead air: the properties column's right edge is the status air line.
    columns = row.columns()
    assert columns.props.right() == pytest.approx(columns.status.x() - row._metrics.gap)


def test_splitters_stop_a_column_minimum_short_of_each_other(qapp):
    """Neither splitter can be dragged through the other into its column.

    Measured 2026-12-13: `a` could be dragged right until it met `b`` - the
    properties column vanished under the drag (and the two grab points
    merged), and `b` could do the same from the left. Whenever the row has
    room for every floor, the span between the splitters keeps the
    properties column's visible minimum (`props_min`, the smallest width
    its LINE is painted at all - `path_min` alone left a half-vanished
    column: path showing, line and caption gone); only a row too narrow
    for the floors drops it.
    """
    m = QueueRowMetrics()
    width = 1200
    for pair in ((0.95, 1.0), (0.20, 0.25)):
        columns = queue_row_columns(width, 44, m, *pair)
        assert columns.source, f"{pair}: the properties column vanished between the splitters"
        assert columns.properties, f"{pair}: the properties LINE vanished between the splitters"
        span = columns.status.x() - m.gap - columns.title.right()
        assert span >= m.props_min - 1, f"{pair}: span between splitters is {span} < props_min {m.props_min}"
        _sane(columns, width, 44, m)
    # A row too narrow for every floor still drops the column, as shipped.
    narrow = queue_row_columns(300, 44, m, 0.5, 0.9)
    assert not narrow.properties and not narrow.source


def test_dragging_a_far_right_keeps_the_properties_column(qapp):
    table = _table(qapp)
    header = table.header()
    row = table.body().rows()[0]
    a0, _b0 = header._boundaries()
    _drag(qapp, header, a0, 500, "a")
    _settle(qapp)
    assert row.columns().source, "dragging a far right swallowed the properties column"
    assert row.columns().properties, "dragging a far right swallowed the properties line"
    a1, b1 = header._boundaries()
    assert b1 - a1 >= row._metrics.gap + row._metrics.props_min - 1

    _drag(qapp, header, b1, -600, "b")
    _settle(qapp)
    assert row.columns().source, "dragging b far left swallowed the properties column"
    assert row.columns().properties, "dragging b far left swallowed the properties line"
    a2, b2 = header._boundaries()
    assert b2 - a2 >= row._metrics.gap + row._metrics.props_min - 1


def test_splitter_drag_holds_an_app_wide_cursor_and_restores_it(qapp):
    """The drag cursor is app-wide (the band is a thin strip; its own cursor vanished mid-drag outside it).

    Measured 2026-12-13: the SplitH cursor was set only on the band widget, so it flickered away while the
    pointer was below/above the strip during a drag - and could stick after a lost release. The drag now
    holds a `QGuiApplication` override cursor and restores it exactly once at drag end.
    """
    from PySide6.QtGui import QGuiApplication

    table = _table(qapp)
    header = table.header()
    a0, _b0 = header._boundaries()
    y = max(1, header.height() // 2)
    start = QPoint(int(a0), y)
    assert QGuiApplication.overrideCursor() is None
    QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=start)
    qapp.processEvents()
    override = QGuiApplication.overrideCursor()
    assert override is not None and override.shape() == Qt.CursorShape.SplitHCursor
    QTest.mouseRelease(header, Qt.MouseButton.LeftButton, pos=start)
    qapp.processEvents()
    assert QGuiApplication.overrideCursor() is None, "the override cursor was not restored after the drag"
    assert header._drag is None


def test_a_lost_release_ends_the_drag_and_restores_the_cursor(qapp):
    """Release outside the window never arrives: the next buttonless move must finish the drag.

    Before this, `_drag`, the app filter and the SplitH cursor stayed stuck forever and plain hover moves
    kept dragging the boundary with no button held.
    """
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QGuiApplication, QMouseEvent

    table = _table(qapp)
    header = table.header()
    announced = []
    header.split_changed.connect(lambda a, b: announced.append((a, b)))
    a0, _b0 = header._boundaries()
    y = max(1, header.height() // 2)
    QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=QPoint(int(a0), y))
    qapp.processEvents()
    assert header._drag == "a" and QGuiApplication.overrideCursor() is not None

    header.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, QPointF(a0 + 30, y), QPointF(a0 + 30, y),
                                      Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                      Qt.KeyboardModifier.NoModifier))
    qapp.processEvents()
    assert header._drag is None, "the drag survived a buttonless move (lost release not recovered)"
    assert not header._split_filter_on
    assert QGuiApplication.overrideCursor() is None
    assert len(announced) == 1, f"the recovered drag must still announce exactly once: {announced}"


def test_hover_cursor_clears_on_leave_and_captions_do_not_swallow_moves(qapp):
    """Hover SplitH must not stick after the pointer leaves the band; captions must not eat hover moves.

    The caption labels sit over the columns with their edges on the splitter lines; if they took the mouse
    events, the band never learned the pointer crossed a boundary and its cursor went stale.
    """
    from PySide6.QtCore import QEvent

    table = _table(qapp)
    header = table.header()
    for label in header.caption_labels().values():
        assert label.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    a0, _b0 = header._boundaries()
    y = max(1, header.height() // 2)
    QTest.mouseMove(header, QPoint(int(a0), y))
    qapp.processEvents()
    assert header.cursor().shape() == Qt.CursorShape.SplitHCursor
    header.leaveEvent(QEvent(QEvent.Type.Leave))
    assert header.cursor().shape() == Qt.CursorShape.ArrowCursor


def test_absurd_shares_and_narrow_row_are_clamped(qapp):
    m = QueueRowMetrics()
    for width in (300, 900):
        for pair in ((0.0, 1.0), (1.0, 0.0), (0.8, 0.2), (1.0, 1.0), (-2.0, 5.0)):
            columns = queue_row_columns(width, 44, m, *pair)
            _sane(columns, width, 44, m)
            if columns.properties or columns.source:
                assert columns.title.width() >= m.title_min
    # A row too narrow for a path drops the properties column, exactly as before.
    narrow = queue_row_columns(300, 44, m, 0.5, 0.9)
    assert not narrow.properties and not narrow.source


def test_junk_share_is_reported_and_reads_as_no_share(monkeypatch):
    from src.ui.settings import settings_store

    reported = []
    monkeypatch.setattr(settings_store, "log", reported.append)
    assert queue_col_share("", QUEUE_COL_SHARE_A_KEY) is None
    assert not reported, "an empty share is quiet - it is the normal never-dragged state"
    assert queue_col_share("0.42", QUEUE_COL_SHARE_A_KEY) == 0.42
    assert queue_col_share("0,42", QUEUE_COL_SHARE_A_KEY) == 0.42
    assert queue_col_share("wat", QUEUE_COL_SHARE_A_KEY) is None
    assert queue_col_share("1.4", QUEUE_COL_SHARE_B_KEY) is None
    assert any("wat" in line for line in reported)
    assert any("1.4" in line for line in reported)
    assert not any("0.42" in line for line in reported)


def test_hand_edited_share_line_keeps_defaults_for_the_bad_one(tmp_path, qapp):
    path = tmp_path / "settings.txt"
    path.write_text(f"{QUEUE_COL_SHARE_A_KEY},junk\n{QUEUE_COL_SHARE_B_KEY},0.7\n", encoding="utf-8")
    settings = Settings(settings_file=str(path), default_output_folder=str(tmp_path))
    assert settings.settings[QUEUE_COL_SHARE_A_KEY] == ""
    assert settings.settings[QUEUE_COL_SHARE_B_KEY] == "0.7"
    table = _table(qapp, settings=settings)
    assert table.column_split() == (None, 0.7)
    _sane(table.body().rows()[0].columns(), table.body().rows()[0].width(), 44, QueueRowMetrics.resolve())


# -- 3. the drag ----------------------------------------------------------------------------------------


def _drag(qapp, header, x: float, delta: float, boundary: str) -> tuple[float, float]:
    y = max(1, header.height() // 2)
    start = QPoint(int(x), y)
    end = QPoint(int(x + delta), y)
    QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=start)
    qapp.processEvents()
    QTest.mouseMove(header, end)
    qapp.processEvents()
    QTest.mouseRelease(header, Qt.MouseButton.LeftButton, pos=end)
    qapp.processEvents()
    return boundary, header.column_split()


def test_header_drag_moves_a_boundary_and_emits_once(qapp):
    table = _table(qapp)
    header = table.header()
    rows_before = table.body().rows()
    before = rows_before[0].columns()
    a_before, b_before = header._boundaries()
    announcements = []
    table.split_changed.connect(lambda a, b: announcements.append((a, b)))

    _drag(qapp, header, a_before, -70, "a")

    assert len(announcements) == 1, announcements
    a, b = announcements[0]
    assert table.column_split() == (a, b)
    assert a < a_before / header._band_width() - 0.02
    after = table.body().rows()[0].columns()
    assert after.title.right() < before.title.right() - 30
    assert after.props.right() == before.props.right(), "drag of a must not move b"


def test_header_drag_of_b_moves_only_b(qapp):
    table = _table(qapp)
    header = table.header()
    before = table.body().rows()[0].columns()
    _a, b_before = header._boundaries()
    announcements = []
    header.split_changed.connect(lambda a, b: announcements.append((a, b)))
    _drag(qapp, header, b_before, -60, "b")
    after = table.body().rows()[0].columns()
    assert len(announcements) == 1
    assert after.props.right() < before.props.right() - 20
    assert after.title.right() == before.title.right(), "drag of b must not move a"


def test_captions_stay_over_their_columns_after_a_drag(qapp):
    table = _table(qapp)
    header = table.header()
    a_before, _b = header._boundaries()
    _drag(qapp, header, a_before, -70, "a")
    labels = header.caption_labels()
    columns = header._columns()
    shift = float(header._row_span)
    assert labels[QUEUE_CAPTION_EXPORTS].x() == int(columns.title.x() + shift)
    assert labels[QUEUE_CAPTION_PROPERTIES].x() == int(columns.props.x() + shift)
    assert labels[QUEUE_CAPTION_STATUS].x() == int(columns.status.x() + shift)
    # The row paints the SAME columns: the band and the rows cannot drift apart.
    row = table.body().rows()[0]
    assert row.columns().title.right() == columns.title.right()
    assert row.columns().props.right() == columns.props.right()


def test_captions_and_row_regions_follow_a_window_resize(qapp):
    """A resize re-places the captions AND every row region at the new width.

    Measured 2026-12-13: a layout pass can deliver the band's resize BEFORE
    the rows take their new width (at the band's resize event the row width
    still read the pre-resize value), so the band placed its captions -
    Properties and Status alike - at the old geometry and nothing corrected
    them; pooled rows resized while hidden likewise kept answering their
    creation-width region rects. The band/body-as-siblings layout below is
    the topology that reproduces it (the table's internal layout happens to
    deliver in the safe order today - the guard must not depend on that).
    """
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from src.ui.widgets.queue_table import QueueHeaderStrip

    _toolkit(qapp)
    table = RenderQueueTable()
    header = QueueHeaderStrip(metrics=table._metrics)
    table._header = header
    header.set_split_controller(table)
    window = QWidget()
    window.resize(1200, 400)
    layout = QVBoxLayout(window)
    layout.addWidget(header)
    layout.addWidget(table.body())
    window.show()
    header.set_captions_visible(True)
    table.body().set_names(["D:/videos/clip.mkv"])
    _settle(qapp)

    window.resize(900, 400)
    _settle(qapp)

    labels = header.caption_labels()
    columns = header._columns()
    shift = float(header._row_span)
    assert labels[QUEUE_CAPTION_EXPORTS].x() == int(columns.title.x() + shift)
    assert labels[QUEUE_CAPTION_PROPERTIES].x() == int(columns.props.x() + shift)
    assert labels[QUEUE_CAPTION_STATUS].x() == int(columns.status.x() + shift)

    row = table.body().rows()[0]
    live = row.columns()
    for region_id, rect in (
        ("thumb", live.thumb), ("main", live.title), ("props", live.props),
        ("path.icon", live.path_icon), ("path", live.path),
        ("status", live.status), ("badge", live.badge), ("menu", live.menu),
    ):
        got = row.region_rect(region_id)
        assert (round(got.x()), round(got.y()), round(got.width()), round(got.height())) == (
            round(rect.x()), round(rect.y()), round(rect.width()), round(rect.height())), region_id


def test_column_captions_elide_instead_of_hard_clipping(qapp):
    """The caption labels elide like the cell lines below them.

    Measured 2026-12-13: the captions were plain `Text` widgets on the
    default `body` variant, whose `elide` is False - a caption in a
    dragged-narrow column (or a longer localized word at the column's
    minimum width) was hard-clipped at the label edge with no ellipsis.
    """
    table = _table(qapp)
    header = table.header()
    table.set_language("en")
    _settle(qapp)
    labels = header.caption_labels()
    props_label = labels[QUEUE_CAPTION_PROPERTIES]
    long_caption = "Properties of the queued jobs"
    props_label.setText(long_caption)

    # ~90px properties column: shown (above the drop threshold), far below the long caption.
    table.set_column_split(0.40, 0.50)
    _settle(qapp)

    columns = header._columns()
    assert columns.props.width() > 0, "the properties column is dropped at this split - nothing to elide into"
    assert props_label.text() != long_caption
    assert props_label.text().endswith("…"), props_label.text()
    # Widening the column again restores the whole caption.
    table.set_column_split(None, None)
    _settle(qapp)
    assert props_label.text() == long_caption


def test_properties_caption_stays_over_a_path_only_column(qapp):
    """In the path-only band the caption stands over the path, not nowhere.

    Measured 2026-12-13: between `path_min` and `props_min` the props LINE
    rect is empty while the path still shows, and the caption was placed
    over the empty rect - the column kept its path but lost its name.
    """
    table = _table(qapp, width=412)
    table.set_language("en")
    _settle(qapp)
    header = table.header()
    columns = header._columns()
    assert not columns.properties and columns.source, "the fixture row is not in the path-only band"
    label = header.caption_labels()[QUEUE_CAPTION_PROPERTIES]
    shift = float(header._row_span)
    assert label.width() > 0, "the Properties caption vanished over a visible path column"
    assert label.x() == int(columns.path.x() + shift)
    # Narrow label + elide: the name is truncated with an ellipsis, not clipped bare or whole-but-overflowing.
    assert label.text().startswith("Prop") and label.text().endswith("…"), label.text()


# -- 4. persistence --------------------------------------------------------------------------------------


def test_tab_finds_the_windows_settings_at_first_show_and_the_card_does_not(tmp_path, qapp):
    from PySide6.QtWidgets import QWidget

    settings = _settings(tmp_path)
    settings.settings[QUEUE_COL_SHARE_A_KEY] = "0.41"
    settings.settings[QUEUE_COL_SHARE_B_KEY] = "0.77"
    window = QWidget()
    window.settings = settings  # what the app puts on its window before building the pages
    window.resize(1100, 500)
    window.show()
    tab = RenderQueueTable(parent=window)
    tab.resize(1000, 400)
    tab.show()
    _settle(qapp)
    assert tab.column_split() == (0.41, 0.77)

    # The video-info card is the same widget with a fixed four-row box: it keeps the design geometry.
    card = RenderQueueTable(parent=window, visible_rows=4)
    card.resize(480, 220)
    card.show()
    _settle(qapp)
    assert card.column_split() == (None, None)


def test_shares_are_written_on_release_and_restored_by_a_fresh_table(tmp_path, qapp):
    settings = _settings(tmp_path)
    table = _table(qapp, settings=settings)
    original_file = (tmp_path / "settings.txt").read_text(encoding="utf-8")

    # A programmatic move is not a gesture: it must not touch the file.
    table.set_column_split(0.4, 0.75)
    assert (tmp_path / "settings.txt").read_text(encoding="utf-8") == original_file

    header = table.header()
    a_before, _b = header._boundaries()
    _drag(qapp, header, a_before, -60, "a")
    written = (tmp_path / "settings.txt").read_text(encoding="utf-8")
    assert QUEUE_COL_SHARE_A_KEY in written and QUEUE_COL_SHARE_B_KEY in written
    a, b = table.column_split()
    assert settings.settings[QUEUE_COL_SHARE_A_KEY] == f"{a:.4f}"
    assert settings.settings[QUEUE_COL_SHARE_B_KEY] == f"{b:.4f}"

    # A fresh file read and a fresh table: both shares survive a restart.
    restored = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder=str(tmp_path))
    other = _table(qapp, settings=restored)
    assert other.column_split() == (a, b)
    assert other.body().rows()[0].columns().title.right() == table.body().rows()[0].columns().title.right()
