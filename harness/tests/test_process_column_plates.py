"""The Process page's two column plates: the left rail's, and the one under everything right of it.

Measured 2026-12-09. The rail's container used to wear `surface.page`, the page's own colour (and the window backdrop's),
so the plate was invisible and the four nav buttons read as lying on the page. The right half of the page used to wear
two separate cards - the preview column's plate and the launch block's - which sat apart and read as two surfaces.

Both are now COLUMN plates resolved through `ThemeManager` tokens:
* the rail's (`leftMenuSubContainer`) is `NAV_RAIL_PLATE_TOKEN`, a recessed track surface between the page and the
  button plate, with its original 30 px radius;
* the page's one plate (`processPlate`) is `COLUMN_PLATE_TOKEN`, the SAME token the rail wears, a single surface
  under the settings column, the preview
  column and the launch block, inset by `COLUMN_PLATE_MARGIN_PX` - smaller than a card's page margin - while every
  control keeps its own geometry (the preview and the launch block only stop painting plates of their own).

Everything is offscreen and builds the real `MainWindowShell`; the compiled resource blob is stubbed because a test
tree has no build step for it.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtWidgets import QMainWindow  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:
        __import__(_name)
    except ModuleNotFoundError:
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.ui.layout_policy import BODY_INSET_PX  # noqa: E402
from src.ui.layout_policy import COLUMN_PLATE_TOKEN  # noqa: E402
from src.ui.pages.proc_page import (  # noqa: E402
    COLUMN_PLATE_MARGIN_PX,
    COLUMN_PLATE_RADIUS_PX,
    CONTENT_PLATE_RADIUS_PX,
    CONTENT_PLATE_TOKEN,
)
from src.ui.shell.window import NAV_RAIL_PLATE_TOKEN  # noqa: E402

#: The size every other layout gate measures the shell at (`test_page_fit_box.py`, `test_tab_plates.py`).
WINDOW_SIZE = (1163, 900)


@pytest.fixture()
def shell(qapp):
    from src.ui import i18n, toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale
    from src.ui.shell.window import MainWindowShell

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    main = MainWindowShell()
    main.build(window)
    window.resize(*WINDOW_SIZE)
    window.show()
    for _ in range(15):
        qapp.processEvents()
    yield main, window
    window.close()


def _rect_in(widget, base) -> QRect:
    """`widget`'s rect expressed in `base`'s coordinate space."""
    top_left = widget.mapTo(base, QPoint(0, 0))
    return QRect(top_left, widget.size())


# --------------------------------------------------------------------------------------------------------------------
# Plate 1: the rail
# --------------------------------------------------------------------------------------------------------------------


def test_the_rail_wears_a_visible_rounded_plate_behind_all_four_buttons(shell):
    """The rail's container is a `SurfacePanel` with a real token and its 30 px radius - the four buttons on it."""
    main, window = shell
    rail = main.leftMenuSubContainer
    assert rail.background_token() == NAV_RAIL_PLATE_TOKEN, (
        f"the rail plate wears {rail.background_token()!r}, not the column token {NAV_RAIL_PLATE_TOKEN!r}")
    assert rail.background_token() is not None, "the rail plate must name a background token"
    assert rail.radius() > 0, "a column plate with a 0 radius is a square band"
    assert rail.radius() == 30, "the rail's designed corner radius is 30"

    # The plate is UNDER the four buttons: each one's rect lies inside it, in the rail's own space.
    for button in (main.homeBtn, main.processBtn, main.settingsBtn, main.downloadBtn):
        assert rail.rect().contains(_rect_in(button, rail)), (
            f"{button.objectName()} falls outside the rail's plate")


def test_the_rail_token_is_between_the_page_and_the_button_in_both_themes():
    """The plate is visible in both looks: a palette token, never `surface.page`, and not the button's own fill."""
    from src.ui import toolkit_theme

    for theme in ("dark", "light"):
        palette = toolkit_theme.palette(theme)
        assert NAV_RAIL_PLATE_TOKEN in palette, f"{theme}: the rail token is not in the palette"
        rail = palette[NAV_RAIL_PLATE_TOKEN].name()
        page = palette["surface.page"].name()
        button = palette["button.dialog.default.background"].name()
        assert rail.lower() != page.lower(), (
            f"{theme}: the rail plate paints the page colour ({page}), so it cannot read as a column")
        assert rail.lower() != button.lower(), (
            f"{theme}: the rail plate paints the button fill ({button}), so the buttons lose their own plate")


# --------------------------------------------------------------------------------------------------------------------
# Plate 2: everything right of the rail
# --------------------------------------------------------------------------------------------------------------------


def test_the_right_plate_covers_the_settings_column_the_preview_and_the_launch_block(shell):
    """ONE plate under everything right of the rail: both columns and the launch block sit inside its rect."""
    main, window = shell
    page = main.procPage_page
    body = page.pageScrollBody
    plate = page.processPlate
    plate_rect = plate.geometry()

    for name, widget in (("settings column", page.processContainer),
                         ("preview pane", page.processInfoContainer),
                         ("preview surface", page.previewSubContainer),
                         ("launch block", page.widget_13)):
        rect = _rect_in(widget, body)
        assert plate_rect.contains(rect), (
            f"the column plate {plate_rect} does not cover the {name} at {rect}")


def test_the_right_plate_margin_is_the_smaller_column_margin(shell):
    """The plate's inset is `COLUMN_PLATE_MARGIN_PX`, smaller than a card's page margin, and it is one surface."""
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    main, window = shell
    page = main.procPage_page
    plate = page.processPlate
    body = page.pageScrollBody
    margin = scaled_px(COLUMN_PLATE_MARGIN_PX)
    rect = plate.geometry()

    # The cards sit one page margin inside the body (`BODY_INSET_PX` is the two-sided figure); the column plate is
    # deliberately SMALLER than that. This is the "slightly smaller edge margins" the plate exists for.
    assert margin < BODY_INSET_PX // 2, (
        f"the column plate margin ({margin}) is not smaller than a card's page margin ({BODY_INSET_PX // 2})")
    assert (rect.left(), rect.top()) == (margin, margin), (
        f"the plate's top-left inset is {rect.left()},{rect.top()}, not {margin},{margin}")
    assert (body.width() - rect.right() - 1, body.height() - rect.bottom() - 1) == (margin, margin), (
        f"the plate's bottom-right inset is not {margin}: plate {rect} in body {body.rect()}")

    # The preview shows the page plate through; the settings column has ONE rounded content plate of its own.
    assert plate.background_token() == COLUMN_PLATE_TOKEN
    assert plate.radius() == scaled_px(COLUMN_PLATE_RADIUS_PX) > 0
    for name, widget in (("preview pane", page.processInfoContainer),
                         ("preview surface", page.previewSubContainer)):
        assert widget.background_token() is None, (
            f"the {name} still paints its own plate - the column plate and the preview would read as two surfaces")
    content = page.bottomMenuSubContainer
    assert content.background_token() == CONTENT_PLATE_TOKEN, (
        "the column's content plate is switched off for now, so the column plate is the column's only surface")
    assert content.radius() == scaled_px(CONTENT_PLATE_RADIUS_PX) > 0, (
        "the radius stays so the plate can be switched back on with one line")
    for name, widget in (("the tab content", page.widget_2),
                         ("the inference controls' block", page.widget_13)):
        assert widget.background_token() is None, (
            f"{name} must sit ON the content plate, not paint a second surface")


def test_the_tab_strip_keeps_air_above_it(shell):
    """The four tab chips are the column's first row, and their rounded plates need a gap above them.

    The host hardcodes its top margin to 0, so without the page's own inset the first row of chips sits against the
    column edge and its top corners are cut (owner, 2026-12-09: "у кнопок табов сверху нужен отступ").
    """
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    from src.ui.pages.proc_page import TAB_STRIP_TOP_INSET_PX

    main, _window = shell
    host = main.procPage_page.processSettingsContainer
    margins = host.layout().contentsMargins()
    assert margins.top() == scaled_px(TAB_STRIP_TOP_INSET_PX) > 0, (
        f"the tab strip's top margin is {margins.top()}, so the chips still touch the column's edge")
    bar = host.tab_bar
    assert bar.geometry().top() >= margins.top(), (
        f"the bar starts at {bar.geometry().top()}, inside the {margins.top()} px the layout reserved above it")


def test_the_rail_sits_one_step_below_the_column(shell):
    """The rail and the area right of it are both column grounds, and the original places them one step apart.

    Measured against RVE 2.4.2's own stylesheet: `#leftMenuSubContainer` is the page (#16191d) and
    `#bottomMenuSubContainer` is the second accent (#2c313c). A rail wearing the column's token made the rail read as
    the workspace; a rail wearing the page colour disappears. So: rail < column in the dark look, equal in the paper one.
    """
    from src.ui import toolkit_theme

    main, _window = shell
    rail_token = main.leftMenuSubContainer.background_token()
    column_token = main.procPage_page.processPlate.background_token()
    assert rail_token == "surface.rail", f"the rail wears {rail_token!r}"
    assert column_token == COLUMN_PLATE_TOKEN, f"the column wears {column_token!r}"

    for theme in ("dark", "light"):
        palette = toolkit_theme.palette(theme)
        rail = palette[rail_token].name().lower()
        column = palette[column_token].name().lower()
        page = palette["surface.page"].name().lower()
        button = palette["button.dialog.default.background"].name().lower()
        for name, value in (("rail", rail), ("column", column)):
            assert value != page, f"{theme}: the {name} plate is the page, so it disappears"
        # The RAIL must not be the button fill - the four nav buttons stand on it. The column MAY be: the original's
        # `#bottomMenuSubContainer` is #2c313c, the same as `QPushButton`, and its controls are told apart by strokes;
        # the chips that stand on it wear their own resting plate instead (see `TAB_RESTING_PLATE_TOKEN`).
        assert rail != button, f"{theme}: the rail plate is the button fill, so the nav buttons lose their plate"
        if theme == "dark":
            assert rail != column, "the rail must not read as the workspace"
            assert palette[rail_token].lightness() < palette[column_token].lightness(), (
                "in the dark look the rail sits BELOW the column, as in the original")
