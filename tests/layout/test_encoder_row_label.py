"""The General page's Encoder fact row: a plain caption, a PAIR as the value, and the command in the tooltip.

Measured 2026-12-09: the cell painted the user's command, which elided mid-flag in a narrow column, and its tooltip
prefixed the command with the settings key it came from. The row now states the same kind of fact the Container row
does - `<source codec> -> <encoder>` - and the command is readable in full in the tooltip:

* the caption is the catalogue name ALONE - `Encoder`, never `Encoder (encoder_command)`;
* the value is the PAIR; a long command never lands in the cell, so the cell cannot overflow at any width;
* the tooltip is the command itself, with no key prefix.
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

from src.ui.text import i18n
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
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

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
        # The tooltip carries the command, and nothing names the settings row it came from.
        assert page.infoFactValues["Encoder:"].toolTip() == command


def test_the_value_is_the_pair_and_the_tooltip_is_the_command(language, qapp):
    """The cell states the pair; the command the settings hold is the tooltip, in full."""
    page = _page(qapp)
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264", (
        "the row states source -> encoder, as the Container row states mov -> mkv")

    page.set_encoder_command(LONG_COMMAND)
    _settle(qapp)
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264", (
        "a user command must not land in the cell - that is what elided mid-flag")
    assert page.infoFactValues["Encoder:"].toolTip() == LONG_COMMAND
    assert page.encoder_source() == ("encoder_command", LONG_COMMAND)
    assert LONG_COMMAND in page.video_info_text(), "the probe's text still reports the command the run will use"

    page.set_encoder_command("")
    _settle(qapp)
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264"
    assert page.encoder_source() == ("encoder", "libx264")


def test_a_language_switch_keeps_the_plain_caption_and_the_command(language, qapp):
    """Retranslation rebuilds the catalogue name only; the command and the caption's shape stay put."""
    page = _page(qapp)
    page.set_encoder_command(LONG_COMMAND)
    language.emit_language_changed("ru")
    _settle(qapp)
    assert page.infoFactLabels["Encoder:"].text() == "Кодировщик"
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264"
    assert page.infoFactValues["Encoder:"].toolTip() == LONG_COMMAND

    language.emit_language_changed("en")
    _settle(qapp)
    assert page.infoFactLabels["Encoder:"].text() == "Encoder"
    assert page.infoFactValues["Encoder:"].text() == "hevc \u2192 libx264"
    assert page.infoFactValues["Encoder:"].toolTip() == LONG_COMMAND


def test_the_encoder_row_never_needs_a_horizontal_scroller(scale_factor, language, qapp):
    """The cell states a SHORT pair, so no command width can make the row overflow.

    Archived design: the cell held the user's command and scrolled it horizontally. That is exactly the defect the pair
    removes - a flag elided mid-word in a narrow column (measured 2026-12-09). The scroller still exists (the cell is a
    generic fact cell), so the pin is that a long command adds NO range to it at either scale.
    """
    page = _page(qapp)
    scroll = _encoder_scroll(page)
    native = scroll.horizontalScrollBar()
    assert scroll.reserve_scrollbar_space() is False
    assert scroll.custom_h_scrollbar.objectName() == "overlayHScrollBar"

    for command in (FIT_COMMAND, LONG_COMMAND):
        page.set_encoder_command(command)
        _settle(qapp)
        assert native.maximum() == 0, (
            f"a {len(command)}-char command added {native.maximum()} px of horizontal range - the command is in the "
            f"cell again instead of the tooltip")
        assert page.infoFactValues["Encoder:"].toolTip() == command, (
            "the full command must stay readable in the tooltip")