"""The General page's Encoder fact row: a plain caption and a horizontally scrollable value.

Two decisions are pinned here, both from the owner's review of the F5 fix:

* the caption painted in the cell is the catalogue name ALONE - `Encoder`, never `Encoder (encoder_command)`.
  WHICH of the two encoder facts the cell reports is carried by the cell's tooltip, so a long source name cannot
  deform the facts grid;
* the command the settings hold is the cell's value, and it can be far wider than the column. It therefore scrolls
  in its OWN horizontal `OverlayScrollArea`, with NO reserved bar strip: a long command adds horizontal range
  instead of widening the card, and the row's height is the same whether the command fits or not.

Runs offscreen only. A real-window look at the overlay thumb is `LIVE-PROOF WANTED` in `DONE.md`.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {"brand_raw": "unknown"}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from sli_ui_toolkit.widgets import OverlayScrollArea  # noqa: E402

from src.ui import i18n  # noqa: E402
from src.ui.pages.general_settings import GeneralSettingsPage  # noqa: E402

#: A loaded clip in the app's own shape, keyed by the catalogue names the page lists.
VALUES: dict[str, tuple[str, str]] = {
    "FPS:": ("24.0", "48.0"),
    "Resolution:": ("1440x1080", "2880x2160"),
    "Frame Count:": ("493", "986"),
    "Encoder:": ("hevc", "libx264"),
    "Container:": ("mkv", "mkv"),
    "Color Space:": ("bt709", "bt709"),
    "Pixel Format:": ("yuv420p10le", "yuv420p10le"),
    "Is HDR:": ("False", "False"),
    "Bit Depth:": ("10 bit", "10 bit"),
}

#: A command that fits even at 2.0, one that fits at 1.0, and one far wider than the column (the scroller's case).
FIT_COMMAND = "x"
SHORT_COMMAND = "-c:v libx264"
LONG_COMMAND = ("-c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart " * 4).strip()


@pytest.fixture(autouse=True)
def _scale(qapp):
    """Pin the UI factor at 1.0 for every test; a scale test raises and then restores it."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    yield scale
    scale.set_factor(before)


@pytest.fixture(params=(1.0, 2.0))
def scale_factor(request, _scale):
    """Both shapes: the row height and the value's line height scale, the frame inset does not."""
    _scale.set_factor(request.param)
    return request.param


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _page(qapp) -> GeneralSettingsPage:
    """A real General Settings page, with a clip loaded so the facts card is on screen."""
    from src.ui import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    page.set_video_info(VALUES)
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _encoder_scroll(page: GeneralSettingsPage) -> OverlayScrollArea:
    """The horizontal scroller that really wraps the encoder value, not a lookalike elsewhere on the page."""
    scroll = page.encoderFactScroll
    assert isinstance(scroll, OverlayScrollArea), "the encoder value is not in the toolkit's overlay scroll area"
    assert scroll.isAncestorOf(page.infoFactValues["Encoder:"]), "the scroller does not wrap the encoder value"
    return scroll


def test_the_caption_is_plain_encoder_with_a_user_command(language, qapp):
    """The owner's caption wins: no `(encoder_command)` suffix, in any state of the source."""
    page = _page(qapp)
    assert page.infoFactLabels["Encoder:"].text() == "Encoder"

    for command in (SHORT_COMMAND, LONG_COMMAND):
        page.set_encoder_command(command)
        _settle(qapp)
        caption = page.infoFactLabels["Encoder:"].text()
        assert caption == "Encoder", f"the caption picked up a source suffix: {caption!r}"
        assert "(" not in caption and "encoder_command" not in caption
        # The tool tip, not the caption, is where the source is named.
        assert page.infoFactValues["Encoder:"].toolTip().startswith("encoder_command:")


def test_the_value_is_the_command_the_settings_hold(language, qapp):
    """The field reports the user's command while they own it, and the generated row once it is cleared."""
    page = _page(qapp)
    assert page.infoFactValues["Encoder:"].text() == "libx264", "the generated row is the fact before a user edit"

    page.set_encoder_command(LONG_COMMAND)
    _settle(qapp)
    assert page.infoFactValues["Encoder:"].text() == LONG_COMMAND
    assert page.encoder_source() == ("encoder_command", LONG_COMMAND)
    assert LONG_COMMAND in page.video_info_text(), "the probe's text disagrees with the pane"

    page.set_encoder_command("")
    _settle(qapp)
    assert page.infoFactValues["Encoder:"].text() == "libx264"
    assert page.encoder_source() == ("encoder", "libx264")


def test_a_language_switch_keeps_the_plain_caption_and_the_command(language, qapp):
    """Retranslation rebuilds the catalogue name only; the command and the caption's shape stay put."""
    page = _page(qapp)
    page.set_encoder_command(LONG_COMMAND)
    language.emit_language_changed("ru")
    _settle(qapp)
    assert page.infoFactLabels["Encoder:"].text() == "Кодировщик"
    assert page.infoFactValues["Encoder:"].text() == LONG_COMMAND

    language.emit_language_changed("en")
    _settle(qapp)
    assert page.infoFactLabels["Encoder:"].text() == "Encoder"
    assert page.infoFactValues["Encoder:"].text() == LONG_COMMAND


def test_the_encoder_overflows_into_a_horizontal_overlay_scroller(scale_factor, language, qapp):
    """A long command adds H range and an overlay bar; a short one fits. The row never changes height."""
    page = _page(qapp)
    scroll = _encoder_scroll(page)
    native = scroll.horizontalScrollBar()
    cell = scroll.parentWidget()  # the fact cell that holds the caption and the value
    # The bar is an OVERLAY one: no strip is reserved for it, and the native bar is off.
    assert scroll.reserve_scrollbar_space() is False
    assert scroll.custom_h_scrollbar.objectName() == "overlayHScrollBar"
    assert native.maximum() >= 0

    page.set_encoder_command(FIT_COMMAND)
    _settle(qapp)
    fit_range, fit_scroll_h, fit_cell_h = native.maximum(), scroll.height(), cell.height()
    assert fit_range == 0, f"a command that fits still carries {fit_range} px of horizontal range"

    page.set_encoder_command(LONG_COMMAND)
    _settle(qapp)
    assert native.maximum() > fit_range, "a command wider than the column added no horizontal range to scroll"
    assert native.pageStep() > 0
    assert scroll.custom_h_scrollbar.scrub_report()["available"] is True
    # The whole point: the bar floats over the value, so neither the scroller nor the row grew.
    assert scroll.height() == fit_scroll_h, (
        f"the scroller grew from {fit_scroll_h} to {scroll.height()} px for a long command")
    assert cell.height() == fit_cell_h, (
        f"the fact row grew from {fit_cell_h} to {cell.height()} px for a long command")
    assert native.maximum() >= 0
    # ...and the row is the height of EVERY OTHER fact row. Pinning only "long == fit" let this through once:
    # the scroller's own `minimumSizeHint` reserved a bar's thickness (68 px against a 16 px line, measured
    # 2026-12-09), so the Encoder/Container row stood twice as tall as the four below it while the test stayed
    # green. A fact row that is taller than its neighbours is the defect the owner saw.
    sibling = page.infoFactValues["Color Space:"].parentWidget()
    assert cell.height() == sibling.height(), (
        f"the Encoder row is {cell.height()} px against a sibling fact row's {sibling.height()} px")
    # ...and the command has the cell's width, not a leftover sliver. A spacer before the scroller left it 35 px of
    # a 438 px cell (measured 2026-12-09): the command was invisible and the bar had nothing to drag, which is the
    # "no scroll appeared" the owner saw. The caption is ~52 px, so the value must own most of what is left.
    viewport_w = scroll.viewport().width()
    caption_w = page.infoFactLabels["Encoder:"].width()
    # The bar, not a percentage: the value must own the width the caption leaves. 55 "%%" is the floor the two
    # scales share (81 % at 1.0, 61 % at 2.0 where the caption doubles and the card does not); the defect was 8 %.
    assert viewport_w >= 0.55 * cell.width() and viewport_w > 2 * caption_w, (
        f"the scroller shows {viewport_w} px of a {cell.width()} px cell (caption {caption_w} px)")
    # The bar itself keeps the toolkit's default: hidden until the person scrolls or hovers (`auto_hide_seconds`),
    # which is how every other scroll area in the app behaves. What must hold is that the range is there to drag.
    assert scroll.custom_h_scrollbar.scrub_report()["available"] is True, (
        "the overlay bar reports no range although the command overflows")
