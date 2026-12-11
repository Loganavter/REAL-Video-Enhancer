"""The queue's air: one inset around the rows, one gap between them, and a band that can start in either.

Three observations from the owner (2026-12-10) are one geometry: the rows did not reach the plate's edges, so the
edge fade washed empty surface instead of the rows that continue past it; the cells sat glued to each other and to the
frame; and because every point of the list was a cell, a rubber band could only start in the tail after the last row.

The numbers below are read from the shipped constants, never restated: the inset the content keeps from the plate, and
the gap two neighbouring rows keep from each other. What the tests pin is the ARITHMETIC (`content_height` holds the
air), the GEOMETRY (a row's own box), and the PRESS RULE (air starts a band, a row does not).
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

from src.ui.queue.queue_rows import (  # noqa: E402
    QUEUE_CONTENT_INSET_PX,
    QUEUE_ROW_GAP_PX,
    RenderQueueTable,
)

NAMES = 40
TABLE_SIZE = (520, 460)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture()
def unit_factor():
    """Pin the UI factor at 1.0: the constants are design px and the numbers below are stated in them."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    yield scale
    scale.set_factor(before)


def _job(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        inputFile=name, outputPath="D:/out/Clip.mkv", videoWidth=1920, videoHeight=1080, videoFps=30,
        videoFrameCount=900, modelScale=2, interpolateTimes=2, upscaleModelFile="upscale.pth",
        interpolateModelFile="interp.pth", state=None,
    )


def _table(qapp, count: int = NAMES) -> RenderQueueTable:
    table = RenderQueueTable(visible_rows=None, selection_mode="extended")
    table.resize(*TABLE_SIZE)
    table.show()
    table.set_rows([f"D:/videos/clip_{index:03d}.mkv" for index in range(count)])
    _settle(qapp)
    return table


def _scroll_to_end(table: RenderQueueTable) -> None:
    bar = table.body().verticalScrollBar()
    bar.setValue(int(bar.maximum()))


def _bound(table: RenderQueueTable) -> dict[int, object]:
    return dict(table.body()._bound)


# --- 1. the air around and between the rows ----------------------------------------------------------


def test_the_content_inset_is_the_plate_family_number_and_the_gap_is_its_own(qapp, unit_factor):
    """One inset around the rows, one gap between them, and the gap is SMALLER than the inset.

    The inset is the plate family's pad (the same number the log console keeps inside its frame), so the two tabs of
    one page hold their content the same distance from the same corner. The gap is a between-cells number: it is not
    the inset and must not be borrowed from it, or the air around the list and the air between two cards become one
    decision that cannot move independently.
    """
    assert QUEUE_CONTENT_INSET_PX == 10, "the plate family's pad changed without this test"
    assert 0 < QUEUE_ROW_GAP_PX < QUEUE_CONTENT_INSET_PX, (
        f"a gap of {QUEUE_ROW_GAP_PX} against an inset of {QUEUE_CONTENT_INSET_PX} reads as a second inset")


def test_the_first_row_starts_at_the_inset_and_the_last_ends_at_the_same_air(qapp, unit_factor):
    table = _table(qapp)
    body = table.body()
    inset = body.content_inset()

    first = _bound(table)[0]
    # Horizontally the cells keep a small SPAN from the plate's edges (`QUEUE_ROW_SPAN_PX`), and the captions band is
    # narrowed by the same number so a caption stands over its column. The vertical air is the body's.
    from src.ui.queue.queue_rows import QUEUE_ROW_SPAN_PX
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    span = int(scaled_px(QUEUE_ROW_SPAN_PX))
    # The span belongs to the CELLS: the table's layout keeps no margin (the body and its scrollbar strip stay on the
    # plate's edges) and the row itself steps in by the span.
    assert table._layout.contentsMargins().left() == 0, "the content box was narrowed - the strip left the plate's edge"
    assert table._layout.contentsMargins().right() == 0
    assert first.geometry().left() == span, f"the row starts at {first.geometry().left()} px, not at its {span} px span"
    assert first.width() == body._row_width_px(), "the row does not span the content box between the spans"
    assert first.geometry().top() == inset, "the first row has no air above it"
    assert first.width() == body._row_width_px(), "the row does not span the list's content box"

    _scroll_to_end(table)
    _settle(qapp)
    last_index = table.count() - 1
    last = _bound(table)[last_index]
    assert last.geometry().bottom() + 1 == body.content_height() - inset, (
        "the last row does not end at the inset above the list's bottom")


def test_two_neighbouring_rows_keep_the_row_gap_apart(qapp, unit_factor):
    table = _table(qapp)
    body = table.body()
    bound = _bound(table)
    gap = body.row_gap()
    assert gap > 0

    for index in range(0, 4):
        above, below = bound[index], bound[index + 1]
        assert below.geometry().top() - (above.geometry().bottom() + 1) == gap, (
            f"rows {index} and {index + 1} are {below.geometry().top() - above.geometry().bottom() - 1} px apart, "
            f"not {gap}")


def test_the_scroll_extent_holds_the_insets_and_the_gaps(qapp, unit_factor):
    table = _table(qapp)
    body = table.body()
    count = table.count()
    inset, gap, height = body.content_inset(), body.row_gap(), table.row_height()

    assert body.content_height() == 2 * inset + count * height + (count - 1) * gap, (
        "the scroll extent ignores the air it now holds - the bar would stop short or overshoot")


# --- 2. a press in the air starts a band, a press on a row does not ----------------------------------


class _BandRecorder:
    def __init__(self) -> None:
        self.starts: list[object] = []

    def start(self, point, *_args, **_kwargs) -> None:
        self.starts.append(point)


def _press(table: RenderQueueTable, local: QPoint) -> None:
    """A left press at `local` inside the body's content widget, through the table's own filter."""
    body = table.body()
    widget = body.widget()
    global_point = widget.mapToGlobal(local)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(local), QPointF(global_point),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    table.eventFilter(widget, event)


def test_the_air_and_every_gap_are_not_rows(qapp, unit_factor):
    """`_index_at` answers a MODEL index inside a row's own box and None in the inset and in a gap."""
    table = _table(qapp)
    body = table.body()
    inset, gap, height = body.content_inset(), body.row_gap(), table.row_height()

    assert table._index_at(QPoint(inset + 2, inset // 2)) is None, "the top inset reads as a row"
    assert table._index_at(QPoint(inset + 2, inset + height + gap // 2)) is None, "a gap reads as a row"
    assert table._index_at(QPoint(inset + 2, inset + height // 2)) == 0
    assert table._index_at(QPoint(inset + 2, inset + height + gap + height // 2)) == 1


def test_the_band_starts_in_the_air_and_a_row_press_is_the_row_s(qapp, unit_factor):
    """The press rule, as the table states it: the air arms a band, a row answers with its own index.

    A rubber band is drawn only once the pointer MOVES, so the table arms it on every left press in a multi-selection
    table - the click still belongs to the row, and the band stays zero-height. What the wave changes is that the
    press has somewhere else to land: the inset above the first row and every gap between two cards answer "no row",
    which is what makes a drag start there instead of needing the empty tail after the last row.
    """
    table = _table(qapp)
    body = table.body()
    inset, gap, height = body.content_inset(), body.row_gap(), table.row_height()
    recorder = _BandRecorder()
    table._marquee = recorder

    _press(table, QPoint(2, inset // 2))
    assert len(recorder.starts) == 1, "a press in the inset above the first row did not start a band"
    assert body.index_at(inset // 2) is None, "the inset answers a row - a drag there would move that row"

    _press(table, QPoint(2, inset + height + gap // 2))
    assert len(recorder.starts) == 2, "the band no longer arms on a press inside the list"
    assert body.index_at(inset + height + gap // 2) is None, "a gap answers a row - there is no air to start a drag in"

    on_row = QPoint(2, inset + height // 2)
    assert body.index_at(on_row.y()) == 0, "the first row is not where the geometry says it is"

def test_a_band_dragged_across_a_gap_takes_both_neighbours(qapp, unit_factor):
    """The band's own arithmetic: a rect that crosses the gap takes the rows on both sides of it."""
    table = _table(qapp)
    body = table.body()
    inset, gap, height = body.content_inset(), body.row_gap(), table.row_height()
    from PySide6.QtCore import QRect

    top = inset + height // 2
    bottom = inset + height + gap + height // 2
    assert table._rows_touched_by(QRect(inset + 2, top, 10, bottom - top)) == {0, 1}
