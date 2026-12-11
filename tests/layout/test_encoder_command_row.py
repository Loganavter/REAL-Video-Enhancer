"""The encoder-command row is one line, so it has no vertical axis - and must not pretend it has.

The defect this file pins (measured 2026-12-04): the
Encoder Options page's command row is an `OverlayScrollArea` fixed to 50 design px, and its content layout carried the
style's default vertical padding (9 px top + bottom). The field's line height is 32 px at factor 1.0, so the content's
minimum was 32 + 18 = 50 px inside a 48 px viewport (the 50 px row minus the frame's 2 x 1 px `content_inset`): two
pixels of content below the fold. The overlay area reads its native range, saw 2 px, and kept a vertical bar AVAILABLE
for a row that can only ever hold one line - a strip that promised motion and moved the field by 2 px if the wheel was
over it.

The cure is the content fit, not a hidden axis: `encoder_options.py` states the content layout's vertical margins as 0, so the
content's minimum is the field's own line height at every factor and the axis never overflows. A bar that cannot be
available cannot be painted, so nothing has to suppress it (the toolkit has no vertical equivalent of
`set_horizontal_scrollbar_enabled`, and suppressing the overlay thumb alone would leave the 2 px scroll happening
behind an invisible bar - the same lie with the evidence removed).

What the row must KEEP is pinned here too, because "no bar" must not become "no field": the fixed row height, the
field taking the row's width, a command longer than the column still scrolling its own text to the caret, the tooltip
carrying the whole command, and the card below it (`scrollArea_7`) still scrolling vertically.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager  # noqa: E402
from sli_ui_toolkit.ui.managers.ui_scale import UiScale, scaled_px  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.pages.encoder_options import ENCODER_ROW_HEIGHT_PX, EncoderOptionsPage  # noqa: E402

#: Both looks: the bar is painted by the toolbox, but its AVAILABILITY is pure geometry, so a theme must not change the
#: verdict. Both factors: the row height and the field's line height scale while the frame inset does not.
THEMES = ("dark", "light")
FACTORS = (1.0, 2.0)

#: The page box these tests lay the row out in: wide enough for the field, short enough that the CARD under it
#: (`scrollArea_7`) really overflows - otherwise "the card still scrolls" would prove nothing.
PAGE_SIZE = (600, 400)

#: The row's horizontal design padding, stated by `encoder_options.py` through `scale_layout`. It is what places the field
#: inside the row's frame, so the field's width is the viewport's minus twice this.
ROW_H_PADDING_PX = 9

#: A command far wider than the column, of the shape the field carries in real use.
LONG_COMMAND = "-c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart " * 4


def _settle(app: QApplication, turns: int = 6) -> None:
    for _ in range(turns):
        app.processEvents()


def _wheel(widget, dy: int = -120) -> QWheelEvent:
    """One wheel notch over `widget`, delivered the way Qt delivers it: to the widget under the cursor."""
    centre = widget.rect().center()
    event = QWheelEvent(
        QPointF(centre), QPointF(widget.mapToGlobal(centre)), QPoint(0, 0), QPoint(0, dy),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
    )
    QApplication.sendEvent(widget, event)
    return event


@pytest.fixture()
def page_state(qapp):
    """Install the app's look, and hand back what to restore: the theme and the factor outlive a test."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    theme = ThemeManager.get_instance()
    scale = UiScale.get_instance()
    keep = (theme.get_current_theme(), scale.factor())

    def build(theme_name: str = "dark", factor: float = 1.0) -> EncoderOptionsPage:
        theme.set_theme(theme_name, qapp, await_ripples=False)
        scale.set_factor(factor)
        page = EncoderOptionsPage()
        page.build()
        page.encoderOptions.resize(*PAGE_SIZE)
        page.encoderOptions.show()
        _settle(qapp)
        return page

    yield build
    theme.set_theme(keep[0], qapp, await_ripples=False)
    scale.set_factor(keep[1])


def _assert_no_vertical_axis(page: EncoderOptionsPage, where: str, *, at_rest: bool) -> None:
    """The row's vertical axis is empty: no range for the native bar, no availability for the overlay one.

    `at_rest` also pins that the overlay bar is unmapped. After a synthetic hover the bar can be mapped by the
    toolkit's own poke, so what matters there is the range: `paintEvent` bails on `minimum() == maximum()`, i.e. a
    mapped bar with an empty axis paints nothing.
    """
    row = page.scrollArea_6
    content = page.scrollAreaWidgetContents_6
    native = row.verticalScrollBar()
    bar = row.custom_v_scrollbar
    report = bar.scrub_report()

    assert content.minimumSizeHint().height() <= row.viewport().height(), (
        f"{where}: the content asks for {content.minimumSizeHint().height()} px inside a "
        f"{row.viewport().height()} px viewport - that difference is what the overlay area turns into a bar")
    assert content.height() == row.viewport().height(), (
        f"{where}: the content is {content.height()} px in a {row.viewport().height()} px viewport")
    assert native.minimum() == native.maximum(), (
        f"{where}: the native vertical axis carries a {native.minimum()}..{native.maximum()} range")
    assert native.maximum() == 0, f"{where}: the row's vertical range is {native.maximum()} px, not empty"
    assert report["available"] is False, (
        f"{where}: the overlay bar is AVAILABLE for a single-line row ({report})")
    assert bar.minimum() == bar.maximum(), (
        f"{where}: the bar has a {bar.minimum()}..{bar.maximum()} track to paint")
    if at_rest:
        assert not bar.isVisible(), f"{where}: the overlay vertical bar is mapped at rest ({report})"


def _assert_row_is_still_the_rows(page: EncoderOptionsPage, factor: float, where: str) -> None:
    """What the row is for: a fixed design height and a field that takes the row's width."""
    row = page.scrollArea_6
    field = page.EncoderCommand
    row_px = scaled_px(ENCODER_ROW_HEIGHT_PX)
    assert row.minimumHeight() == row.maximumHeight() == row_px, (
        f"{where}: the row is not pinned to {row_px} px ({row.minimumHeight()}..{row.maximumHeight()})")
    assert row.height() == row_px, f"{where}: the row drew {row.height()} px, not its pinned {row_px}"
    want = row.viewport().width() - 2 * scaled_px(ROW_H_PADDING_PX)
    assert field.width() == want, (
        f"{where}: the field is {field.width()} px wide in a {row.viewport().width()} px viewport, expected {want}")


@pytest.mark.parametrize("theme_name", THEMES)
@pytest.mark.parametrize("factor", FACTORS)
def test_the_command_row_has_no_vertical_axis(page_state, theme_name, factor):
    """At rest, after a resize and after a wheel: no vertical range, no available bar, in both looks."""
    page = page_state(theme_name, factor)
    where = f"{theme_name} x{factor}"

    _assert_no_vertical_axis(page, f"{where} at rest", at_rest=True)
    _assert_row_is_still_the_rows(page, factor, f"{where} at rest")

    page.encoderOptions.resize(760, 520)
    _settle(QApplication.instance())
    _assert_no_vertical_axis(page, f"{where} after a resize", at_rest=True)
    _assert_row_is_still_the_rows(page, factor, f"{where} after a resize")

    _wheel(page.EncoderCommand)
    _settle(QApplication.instance())
    _assert_no_vertical_axis(page, f"{where} after a wheel over the field", at_rest=True)
    assert page.scrollArea_6.verticalScrollBar().value() == 0

    # The owner's screenshot: the strip was reached by the pointer and poked itself back. It must have nothing to
    # paint even then - the axis is empty, so `paintEvent` returns before drawing a thumb.
    page.scrollArea_6.custom_v_scrollbar.setHoverActive(True)
    _settle(QApplication.instance())
    _assert_no_vertical_axis(page, f"{where} with the pointer on the strip", at_rest=False)
    page.scrollArea_6.custom_v_scrollbar.setHoverActive(False)


@pytest.mark.parametrize("theme_name", THEMES)
def test_a_long_command_scrolls_inside_the_field(page_state, theme_name):
    """The field is the scroller for its own text: the caret at the end is inside, and the row does not widen."""
    page = page_state(theme_name, 1.0)
    row = page.scrollArea_6
    field = page.EncoderCommand
    width_before = field.width()

    # The whole command is in the tooltip, because the field shows only the part that fits.
    field.setText(LONG_COMMAND)
    _settle(QApplication.instance())
    assert LONG_COMMAND in field.toolTip(), "the tooltip no longer carries the whole command"
    assert field.text() == LONG_COMMAND
    assert field.width() == width_before, "the field widened to its text instead of staying in its row"
    assert row.horizontalScrollBar().maximum() == 0, "the row grew a horizontal scroller around a field that scrolls itself"

    field.setCursorPosition(0)
    _settle(QApplication.instance())
    start = field.inputMethodQuery(Qt.InputMethodQuery.ImCursorRectangle)
    field.setFocus()
    field.setCursorPosition(len(LONG_COMMAND))
    _settle(QApplication.instance())
    end = field.inputMethodQuery(Qt.InputMethodQuery.ImCursorRectangle)

    assert field.fontMetrics().horizontalAdvance(LONG_COMMAND) > field.width() * 2, (
        "the command must be much wider than the field, or this test proves nothing")
    assert field.cursorPosition() == len(LONG_COMMAND)
    assert start.x() < field.width() // 4, f"the caret at position 0 sits at x={start.x()}, not at the text start"
    assert 0 <= end.right() <= field.width(), (
        f"the caret at the end sits at x={end.x()} in a {field.width()} px field: the view did not follow it")
    assert end.x() > field.width() // 2, (
        f"the caret at the end sits at x={end.x()}: the field did not scroll its text to the caret")

    # A wheel over a long command may be the field's own horizontal pan; it must not reach the row's empty axis.
    _wheel(field)
    _settle(QApplication.instance())
    assert row.verticalScrollBar().value() == 0
    _assert_no_vertical_axis(page, f"{theme_name}: long command", at_rest=True)


@pytest.mark.parametrize("theme_name", THEMES)
def test_the_card_below_the_row_still_scrolls(page_state, theme_name):
    """`scrollArea_7` is the page's scroller, not the defect: it still overflows and the wheel still moves it."""
    page = page_state(theme_name, 1.0)
    card = page.scrollArea_7
    content = card.widget()
    bar = card.verticalScrollBar()

    assert content is not None and content.height() > card.viewport().height(), (
        f"the card's content is {content.height()} px in a {card.viewport().height()} px viewport: nothing to scroll")
    assert bar.maximum() > 0, "the card has no vertical range at all"
    assert page.scrollArea_6.isAncestorOf(page.EncoderCommand), "the row must live inside the card's content"

    wheel = _wheel(card.viewport())
    assert wheel.isAccepted(), "the card must claim the wheel, or the page under it scrolls instead"
    for _ in range(50):
        QTest.qWait(20)
        if bar.value() > 0:
            break
    assert bar.value() > 0, "the wheel over the card did not move it"
