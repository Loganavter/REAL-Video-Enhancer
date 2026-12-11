"""The Process page's surfaces after the one-plate change: the rail, the shell's plate and the cards.

Measured 2026-12-09. The rail's container used to wear `surface.page`, the page's own colour (and the window
backdrop's), so the plate was invisible and the four nav buttons read as lying on the page. The Process page
used to borrow `dialog.background` for its root and carry a second, inset `processPlate` inside it; both are
gone. The shell now owns ONE rounded `surface.page` plate under the stack, and the Process page paints
nothing like the other three. What survives on the page is the preview card (`dialog.background`, rounded)
and the launch block's layout - both cards ON the shared plate, not plates of their own.

Both are now COLUMN plates resolved through `ThemeManager` tokens:
* the rail's (`leftMenuSubContainer`) is `NAV_RAIL_PLATE_TOKEN`, a recessed track surface between the page and the
  button plate, with its original 30 px radius;
* the shared page plate (`main.page_plate`) is `PAGE_PLATE_TOKEN`, rounded, inset from the stack by
  `PAGE_PLATE_MARGIN_PX`, with the window body showing through its corners.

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

from src.ui.pages.proc_page import (  # noqa: E402
    CONTENT_PLATE_RADIUS_PX,
    CONTENT_PLATE_TOKEN,
)
from src.ui.shell.window import NAV_RAIL_PLATE_TOKEN, PAGE_PLATE_TOKEN  # noqa: E402

#: The size every other layout gate measures the shell at (`test_page_fit_box.py`, `test_tab_plates.py`).
WINDOW_SIZE = (1163, 900)


@pytest.fixture()
def shell(qapp):
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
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
    # Derived from the ONE constant the shell states, not a second copy of the number: the two plates were tuned
    # against each other (2026-12-10) and a pin here turned every tuning pass into a red test.
    from src.ui.shell.window import NAV_RAIL_RADIUS_PX
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    assert rail.radius() == scaled_px(NAV_RAIL_RADIUS_PX), (
        f"the rail's corner ({rail.radius()}) does not follow NAV_RAIL_RADIUS_PX")

    # The plate is UNDER the four buttons: each one's rect lies inside it, in the rail's own space.
    for button in (main.homeBtn, main.processBtn, main.settingsBtn, main.downloadBtn):
        assert rail.rect().contains(_rect_in(button, rail)), (
            f"{button.objectName()} falls outside the rail's plate")


def test_the_rail_token_is_the_page_dark_and_a_recess_in_the_paper_look():
    """The rail's plate follows the original in the dark look and keeps the paper recess in the light one.

    Archived design: the rail plate had to differ from the page and from the button fill in BOTH looks. The owner's
    2.4.x screenshot says otherwise for the dark look - `#leftMenuSubContainer` is #16191d, the page itself - so the
    rule is now stated per look instead of for both.
    """
    from src.ui.theme import toolkit_theme

    for theme in ("dark", "light"):
        palette = toolkit_theme.palette(theme)
        assert NAV_RAIL_PLATE_TOKEN in palette, f"{theme}: the rail token is not in the palette"
        rail = palette[NAV_RAIL_PLATE_TOKEN].name().lower()
        page = palette["surface.page"].name().lower()
        button = palette["button.dialog.default.background"].name().lower()
        assert rail != button, (
            f"{theme}: the rail plate paints the button fill ({button}), so the four buttons lose their plate")
        if theme == "dark":
            assert rail == page, "the dark rail is the page colour, as in the original"
        else:
            assert rail != page, f"{theme}: the rail plate paints the page colour ({page})"


# --------------------------------------------------------------------------------------------------------------------
# Plate 2: the shell's page plate, seen through the Process page
# --------------------------------------------------------------------------------------------------------------------


def test_the_page_plate_covers_the_settings_column_the_preview_and_the_launch_block(shell):
    """ONE shell plate under everything right of the rail: both columns and the launch block sit inside its rect."""
    main, window = shell
    page = main.procPage_page
    # Express both rects in the stack's space: the plate is its child, and every column is a descendant of a page.
    plate_rect = main.page_plate.geometry()

    for name, widget in (("settings column", page.processContainer),
                         ("preview pane", page.processInfoContainer),
                         ("preview surface", page.previewSubContainer),
                         ("launch block", page.widget_13)):
        rect = _rect_in(widget, main.stackedWidget)
        assert plate_rect.contains(rect), (
            f"the page plate {plate_rect} does not cover the {name} at {rect}")


def test_the_process_page_paints_nothing_and_keeps_its_preview_card(shell):
    """No `processPlate` any more: the page root is transparent and the preview card stays a rounded card on it."""
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    main, window = shell
    page = main.procPage_page
    assert main.procPage.background_token() is None, "the Process page must paint nothing like the other three"
    assert page.pageScrollBody.background_token() is None, "the page body sits on the shell's plate"
    assert main.page_plate.background_token() == PAGE_PLATE_TOKEN, "the shell plate is the page's one ground"

    # The preview COLUMN is its own card (rounded corners on the previewer); everything inside stays transparent.
    assert page.processInfoContainer.background_token() == "dialog.background", (
        "the preview column must wear the family's card token (the original's #previewSubContainer)")
    assert page.processInfoContainer.radius() == scaled_px(10) > 0, "the preview card is rounded"
    assert page.previewSubContainer.background_token() is None, (
        "the picture pane sits ON the preview card and must not paint a second surface")
    content = page.bottomMenuSubContainer
    assert content.background_token() == CONTENT_PLATE_TOKEN, "the column's content plate is switched off"
    assert content.radius() == scaled_px(CONTENT_PLATE_RADIUS_PX) > 0, (
        "the radius stays so the plate can be switched back on with one line")
    assert page.widget_2.background_token() is None, "the tab content sits on the page plate, not a plate of its own"
    assert page.widget_13.background_token() is None, "the inference controls sit on the page plate"


def test_the_tab_strip_keeps_air_above_it(shell):
    """The four tab chips are the column's first row, and their rounded plates need a gap above them.

    The host hardcodes its top margin to 0, so without the page's own inset the first row of chips sits against the
    column edge and its top corners are cut.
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


def test_the_rail_and_page_plate_are_the_page_in_the_dark_look(shell):
    """The dark look follows the owner's 2.4.x screenshots: the rail and the page plate are the PAGE colour."""
    from src.ui.theme import toolkit_theme

    main, _window = shell
    rail_token = main.leftMenuSubContainer.background_token()
    plate_token = main.page_plate.background_token()
    assert (rail_token, plate_token) == (NAV_RAIL_PLATE_TOKEN, PAGE_PLATE_TOKEN), (
        f"the rail wears {rail_token!r} and the page plate {plate_token!r}")

    dark = toolkit_theme.palette("dark")
    page = dark["surface.page"].name().lower()
    assert dark[rail_token].name().lower() == page, "the rail plate is not the page in the dark look"
    assert dark[plate_token].name().lower() == page, "the page plate is not the page in the dark look"

    light = toolkit_theme.palette("light")
    assert light[rail_token].name().lower() != light["surface.page"].name().lower(), (
        "the paper look keeps a visible recess for the rail")
    assert light[plate_token].name().lower() == light["surface.page"].name().lower(), (
        "the page plate is the page in the paper look too - it is the shared ground")
