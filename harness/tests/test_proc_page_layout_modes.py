"""The process page applies the layout policy on the REAL shell: side while both panes fit, stack when they cannot.

The 15 cells are the research cell's measured sweep (5 factors x the app's minimum/design/widest windows). Every
expectation here is a number from that sweep, not a tolerance:

* page horizontal scroll is **0 in every cell** (it was 353 px at 2.0 in the design window before the policy);
* each pane keeps at least **320 px** of width (the preview's usability floor; 338 at 2.0 is its own hint);
* in `side` the column never goes under its own content floor (500 / 575 / 650 at 1.0 / 1.75 / 2.0), so the General
  tab's own inner horizontal scroll stays 0;
* in `stack` both panes take the body's full content width (viewport - 18 px of body margins) and the preview sits
  above the column.

The 1.0 identity is pinned separately: 500 px column, 541 px preview, a 1065x872 body, no page scroll of either axis,
the 367 px strip and its four tabs. That is the page the owner ships at 1.0, and this wave must not move it.

Everything is offscreen and builds the real `MainWindowShell`; the compiled resource blob is stubbed because a test
tree has no build step for it.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtWidgets import QMainWindow  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.layout_policy import BODY_INSET_PX, PANE_FLOOR_PX, SIDE, STACK  # noqa: E402

#: The window the sweep measures (the research cell's 900 px viewport; the design default is 700, too short to judge
#: the vertical end of the column).
WINDOW_HEIGHT = 900

#: The three widths: the app's minimum, the design default and the widest supported panel.
WINDOWS = (1050, 1163, 1366)

#: `(factor, window) -> (mode, expected column)`. The side columns are the policy's answer; the stack column is the
#: body's full content width, stated through the viewport in the test so the arithmetic is visible.
EXPECTED = {
    (1.0, 1050): (SIDE, 500),
    (1.0, 1163): (SIDE, 500),
    (1.0, 1366): (SIDE, 500),
    (1.25, 1050): (SIDE, 589),
    (1.25, 1163): (SIDE, 625),
    (1.25, 1366): (SIDE, 625),
    (1.5, 1050): (SIDE, 568),
    (1.5, 1163): (SIDE, 681),
    (1.5, 1366): (SIDE, 750),
    (1.75, 1050): (STACK, 877),
    (1.75, 1163): (SIDE, 660),
    (1.75, 1366): (SIDE, 863),
    (2.0, 1050): (STACK, 860),
    (2.0, 1163): (STACK, 973),
    (2.0, 1366): (SIDE, 808),
}

#: The column's content floor per factor: the General tab starts scrolling inside itself below this.
COLUMN_FLOORS = {1.0: 500, 1.25: 500, 1.5: 500, 1.75: 575, 2.0: 650}


@pytest.fixture()
def process_state():
    """Leave the process-wide factor and language where they were: the singleton outlives a test."""
    from src.ui import i18n

    scale = _scale()
    factor_before = scale.factor()
    language_before = i18n.current_language()
    yield scale
    scale.set_factor(factor_before)
    i18n.configure_i18n(language_before)


def _scale():
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    return UiScale.get_instance()


def _shell(qapp, factor: float, width: int, height: int = WINDOW_HEIGHT):
    """The real window at `factor`, `width` and `height`, shown and settled; the page has applied its policy by then."""
    from src.ui import i18n, toolkit_boot, toolkit_theme
    from src.ui.shell.window import MainWindowShell

    _scale().set_factor(factor)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(width, height)
    window.show()
    _settle(qapp)
    # A show can land its own geometry first; state the measured box once more and let the page's resize hook run.
    window.resize(width, height)
    _settle(qapp)
    return shell, window


#: The window's minimum height in DESIGN px (`window_minimum_size()`): the shortest the owner can make the window.
WINDOW_MIN_HEIGHT = 700


def test_the_side_split_can_be_a_share_of_the_body(qapp, process_state):
    """(2026-12-09) a split saved in PIXELS jumps when the body's width changes; a SHARE does not.

    The owner's log: a drag saved at 794 px on a 2425 px body read as 619 px while the body was still 945 px (clamped
    by the preview's floor), so the column jumped 175 px the moment the window restored to its saved geometry. A share
    of the extent asks for the same FRACTION at any body width, and the floors stay the only clamp.
    """
    shell, win = _shell(qapp, 1.0, 1366)
    try:
        page = shell.procPage_page

        class _Store:
            """The two things the split code reads/writes: the values and the writer (`writeSetting`)."""

            def __init__(self):
                self.settings: dict[str, str] = {}
                self.written: dict[str, str] = {}

            def writeSetting(self, key, value):
                self.written[key] = value
                self.settings[key] = value

        settings = _Store()
        page._settings = settings
        extent = page.pageScroll.viewport().width() - int(round(BODY_INSET_PX))
        gap = page._split.handleWidth()
        settings.settings["preview_split_side"] = ""
        settings.settings["preview_split_side_share"] = "0.60"

        applied = page._apply_split_sizes(SIDE, 500)
        expected = int(round(extent * 0.60))
        ceiling = extent - gap - PANE_FLOOR_PX
        assert applied == max(page._column_floor_px(), min(expected, ceiling)), (
            f"the share 0.60 of a {extent} px body asked for {expected}, the page applied {applied}")

        # The SAME share at a narrower body asks for the same fraction; a pixel value of `applied` would not move.
        win.resize(1163, WINDOW_HEIGHT)
        _settle(qapp)
        page._pending_split.clear()
        settings.settings["preview_split_side"] = ""
        settings.settings["preview_split_side_share"] = "0.60"
        extent_small = page.pageScroll.viewport().width() - int(round(BODY_INSET_PX))
        applied_small = page._apply_split_sizes(SIDE, 500)
        expected_small = int(round(extent_small * 0.60))
        ceiling_small = extent_small - gap - PANE_FLOOR_PX
        assert applied_small == max(page._column_floor_px(), min(expected_small, ceiling_small)), (
            f"the share must follow the body: {extent_small} px asked for {expected_small}, got {applied_small}")
        assert extent_small < extent, "the narrower window must actually be narrower, or this proves nothing"
        assert applied_small != applied or expected_small == applied, (
            "the column must follow the body, not keep the previous physical width")

        # A legacy value (pixels, the shipped key) migrates ONCE to the share of the body it was measured on.
        page._pending_split.clear()
        settings.written.clear()
        settings.settings["preview_split_side_share"] = ""
        settings.settings["preview_split_side"] = str(applied_small)
        page._apply_split_sizes(SIDE, 500)
        _settle(qapp)
        # The write is DEBOUNCED (one write per drag), so the decision is read from the pending value the flush will
        # carry; `settings.written` is checked first because a quick timer may already have flushed it.
        migrated = (settings.written.get("preview_split_side_share")
                    or page._pending_split.get("preview_split_side_share")
                    or settings.settings.get("preview_split_side_share", ""))
        assert migrated, "a legacy pixel split must be rewritten as a share"
        assert abs(float(migrated) - applied_small / float(extent_small)) < 0.01, (
            f"the migration must be the share of THIS body: wrote {migrated} for "
            f"{applied_small} of {extent_small}")
    finally:
        win.close()


def test_no_scroll_area_takes_its_strip_from_the_content(qapp, process_state):
    """The width of the tab's content must not depend on whether a bar is up (2026-12-09).

    The owner's two screenshots put the General tab's content edge 16 px apart with a stage card closed and open - 8
    logical px at the 2x capture, exactly `STOCK_SCROLLBAR_WIDTH`. The tab's own scroll area reserved the bar's strip
    only while its rows overflowed, and opening a card is what makes them overflow. Both areas are overlays now, so
    their viewport keeps the full width in EVERY state; a reserved strip would be a permanent gutter instead, which
    the page does not pay for.
    """
    shell, win = _shell(qapp, 1.0, 1366)
    try:
        from PySide6.QtWidgets import QWidget

        areas = [win.findChild(QWidget, "scrollArea_4"), win.findChild(QWidget, "procPageScroll")]
        assert all(area is not None for area in areas), "both scroll areas must exist in the real shell"
        for area in areas:
            inset = 0 if area.objectName() == "procPageScroll" else 1
            assert area.viewport().width() == area.width() - 2 * inset, (
                f"{area.objectName()} reserves {area.width() - area.viewport().width() - 2 * inset} px for its bar: "
                "the tab's content would change width when the bar appears")
            assert area.reserve_scrollbar_space() is False, (
                f"{area.objectName()} must float its bar, not take a strip from the content")
    finally:
        win.close()


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_the_bottom_strip_stays_visible_at_the_minimum_window_height(qapp, process_state, factor):
    """(2026-11-24) the render row and the status line must never slide under the window's bottom edge.

    The column's vertical policy is `Preferred` in `side` and `Minimum` in `stack`. With `Minimum` everywhere,
    `qSmartMinSize` took the column's size hint (685 px) as its floor: at the 700 px window the page body needed 703 px
    in a 672 px viewport, the page scrolled 31 px on its own, and the bottom strip (render row and progress detail
    line) was cut by the window edge. Measured: before the mode-dependent policy, 1.0/700 gave `scroll_max=31` with
    the row's bottom at 675 in a 672 px viewport.
    """
    shell, win = _shell(qapp, factor, 1163, WINDOW_MIN_HEIGHT)
    try:
        page = shell.procPage_page
        assert page.layout_mode == SIDE, "the design window at 1.0/1.5 is side by side"
        assert page.pageScroll.verticalScrollBar().maximum() == 0, (
            "the process page scrolls at its own minimum height - the bottom strip would be pushed under the edge")
        viewport = _viewport(page)
        for widget, name in ((page.renderRow, "render row"),):
            bottom = widget.mapTo(viewport, widget.rect().bottomLeft()).y()
            assert bottom <= viewport.height(), f"the {name} ends at {bottom} in a {viewport.height()} px viewport"
    finally:
        win.close()


def _settle(qapp, turns: int = 10) -> None:
    for _ in range(turns):
        qapp.processEvents()


def _viewport(page):
    return page.pageScroll.viewport()


@pytest.mark.parametrize("factor,window", sorted(EXPECTED))
def test_every_measured_cell_has_no_page_scroll_and_both_panes_usable(qapp, process_state, factor, window):
    """The 15-cell sweep: the policy's mode, the column, zero page horizontal scroll, panes >= 320, no inner scroll."""
    expected_mode, expected_column = EXPECTED[(factor, window)]
    shell, win = _shell(qapp, factor, window)
    try:
        page = shell.procPage_page
        area = page.pageScroll
        viewport = _viewport(page).width()

        assert page.layout_mode == expected_mode, (
            f"at factor {factor} in a {window} px window (viewport {viewport}) the page is {page.layout_mode!r}, "
            f"not {expected_mode!r}")
        if expected_mode == STACK:
            from sli_ui_toolkit.ui.managers.ui_scale import scaled_px as _scaled_px

            expected_column = viewport - _scaled_px(BODY_INSET_PX)
            assert page.policy_column == expected_column
            assert page.processContainer.width() == expected_column, (
                "a stacked column takes the body's whole content width")
            assert page.processInfoContainer.width() == expected_column, (
                "a stacked preview takes the same width as the column")
        else:
            assert page.policy_column == expected_column
            # One pixel of slack: a QSplitter distributes integer extents between the two panes and can hand one of
            # them the remainder (measured 2026-12-04: 567 where the policy states 568). More than that is a real
            # disagreement between the policy's number and the page.
            assert abs(page.processContainer.width() - expected_column) <= 1, (
                f"the side column is {page.processContainer.width()} px, not the policy's {expected_column}")
            from src.ui.layout_policy import column_floor_for_factor as _floor

            assert page.processContainer.width() >= _floor(factor), (
                f"a side column below its {_floor(factor)} px content floor would make General scroll inside")
            assert page.processInfoContainer.isVisible()

        assert area.horizontalScrollBar().maximum() == 0, (
            f"the page scrolls horizontally by {area.horizontalScrollBar().maximum()} px at factor {factor}, "
            f"window {window}: the policy's whole purpose is that it never needs to")
        assert area.widget().width() <= viewport

        for name, pane in (("column", page.processContainer), ("preview", page.processInfoContainer)):
            assert pane.width() >= PANE_FLOOR_PX, (
                f"the {name} is {pane.width()} px at factor {factor}, window {window}; the floor is {PANE_FLOOR_PX}")
        assert page.generalSettings_page.scrollArea_4.horizontalScrollBar().maximum() == 0, (
            "the General tab scrolls inside itself: the column went under its content floor")
        from src.ui.devtools.layout_audit import audit

        start_clips = [line for line in audit(win) if "startRenderButton" in line]
        assert not start_clips, (
            "the Start button still hangs below its row at this factor:\n" + "\n".join(start_clips))
    finally:
        win.close()


def test_one_point_zero_is_unchanged_at_the_design_window(qapp, process_state):
    """The identity gate: the shipped 1.0 page - 500 / 541, a 1065x872 body, no scroll, a 367 px strip, four tabs."""
    shell, win = _shell(qapp, 1.0, 1163)
    try:
        page = shell.procPage_page
        area = page.pageScroll
        assert page.layout_mode == SIDE
        assert page.processContainer.width() == 500
        assert page.processInfoContainer.width() == 541, (
            "the preview at 1.0 is the remainder of the 1065 px body: 1065 - 18 (margins) - 6 (gap) - 500 = 541")
        assert (area.widget().width(), area.widget().height()) == (1065, 872), (
            f"the 1.0 body is {area.widget().width()}x{area.widget().height()}, not the shipped 1065x872")
        assert area.horizontalScrollBar().maximum() == 0
        assert area.verticalScrollBar().maximum() == 0, (
            "at 1.0 in a 900 px window the page body fits; a vertical range here would move the page")
        assert page._tab_strip.strip_fit().needed == 367
        assert page._tab_strip.strip_fit().fits
        assert page.processSettingsContainer.count() == 4
    finally:
        win.close()


def test_a_live_factor_change_reapplies_the_policy_without_a_restart(qapp, process_state):
    """`scale:<factor>` on a running window: 500 side -> 681 side -> the whole stacked body, at the design width.

    The numbers come from the same sweep table as every other cell (`EXPECTED`): the gutters scale with the factor, so
    the column that yields to the preview is a few px narrower than the pre-scale 693 (measured 2026-12-04).
    """
    shell, win = _shell(qapp, 1.0, 1163)
    try:
        page = shell.procPage_page
        assert (page.layout_mode, page.processContainer.width()) == (SIDE, 500)

        process_state.set_factor(1.5)
        _settle(qapp)
        assert page.layout_mode == SIDE, "at 1.5 the 750 px column still fits beside the 320 px preview"
        assert abs(page.processContainer.width() - EXPECTED[(1.5, 1163)][1]) <= 1, (
            f"at 1.5 the column yields to {EXPECTED[(1.5, 1163)][1]} px (the sweep's number), "
            f"not {page.processContainer.width()}")

        process_state.set_factor(2.0)
        _settle(qapp)
        assert page.layout_mode == STACK
        # The body inset scales with the interface factor, so a stacked column takes the viewport minus the SCALED
        # inset (the same arithmetic the sweep test states) - 973 at 2.0 in a 1163 px window.
        assert page.processContainer.width() == EXPECTED[(2.0, 1163)][1]
        assert page.pageScroll.horizontalScrollBar().maximum() == 0
    finally:
        win.close()


def test_a_window_drag_reapplies_the_policy_without_a_factor_change(qapp, process_state):
    """2.0 stacks at 1163 and fits side by side at 1366; only the window width moved."""
    shell, win = _shell(qapp, 2.0, 1163)
    try:
        page = shell.procPage_page
        assert page.layout_mode == STACK

        win.resize(1366, WINDOW_HEIGHT)
        _settle(qapp)
        assert page.layout_mode == SIDE, "at 1366 the capped column still covers its 650 px content floor"
        assert abs(page.processContainer.width() - EXPECTED[(2.0, 1366)][1]) <= 1, (
            f"at 2.0 in a 1366 px window the column is {EXPECTED[(2.0, 1366)][1]} px "
            f"(the sweep's number), not {page.processContainer.width()}")
        assert page.pageScroll.horizontalScrollBar().maximum() == 0

        win.resize(1163, WINDOW_HEIGHT)
        _settle(qapp)
        assert page.layout_mode == STACK
        assert page.pageScroll.horizontalScrollBar().maximum() == 0
    finally:
        win.close()
