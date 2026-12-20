"""The process page's layout policy, pinned in the 15 cells the research cell measured.

The measured table lives here, not in prose: 5 factors x 3 window widths. The viewports are the real page's
(`pageScroll.viewport().width()` on the offscreen shell at the 1050/1163/1366 px windows, height 900, measured
2026-12-20); the pane floors are `max(320, pane.minimumSizeHint().width())` - the wider default face (Fira Mono Medium,
2026-12-20) raised the preview's own hint above the 320 floor at 1.5 (372), 1.75 (432) and 2.0 (492), so the table reads
320/320/372/432/492; the column floors are the General tab's content floor (`column_floor_for_factor`: 500 at 1.0-1.5,
569 at 1.75, 650 at 2.0 - 325 design px scaled).

Expected columns, measured from the policy the user chose:

* 1.0 - side at the design 500 everywhere;
* 1.25 - 579 at 1050 (the desired 625 + a 320 preview does not fit), 625 at 1163/1366;
* 1.5 - 500 at 1050, 613 at 1163 (the preview's 372 px hint is the floor, so the column yields to 613), 750 at 1366;
* 1.75 - stack at 1050 (857 full width) and 1163 (970: the preview's 432 px floor leaves 528, under the 569 floor),
  side at 1366 (731);
* 2.0 - stack at 1050 (834), 1163 (947) and 1366 (1150: the preview's 492 px floor leaves the capped column 646, 4 px
  under the 650 content floor).

A change to any cell is a product decision, not a tolerance: edit this table only with a measurement.
"""

from __future__ import annotations

import pytest

from src.ui.layout.layout_policy import (
    BODY_INSET_PX,
    COLUMN_DESIGN_PX,
    PANE_FLOOR_PX,
    PANE_GAP_PX,
    SIDE,
    STACK,
    column_content_floor,
    column_floor_for_factor,
    layout_decision,
    scaled_design_px,
)

#: The 3 window widths the research swept (the app's minimum, the design default and the widest supported panel).
WINDOW_WIDTHS = (1050, 1163, 1366)

#: The page viewport each (factor, window) produces on the real shell, measured offscreen. The window's chrome
#: (rail + page insets) grows with the factor while the window does not, which is why this is a table rather than a
#: subtraction of one constant.
VIEWPORTS = {
    1.0: {1050: 948, 1163: 1061, 1366: 1264},
    1.25: {1050: 929, 1163: 1042, 1366: 1245},
    1.5: {1050: 908, 1163: 1021, 1366: 1224},
    1.75: {1050: 889, 1163: 1002, 1366: 1205},
    2.0: {1050: 870, 1163: 983, 1366: 1186},
}

#: The preview pane's floor per factor: its own minimum hint, never below the 320 px usability floor.
PANE_FLOORS = {1.0: 320, 1.25: 320, 1.5: 372, 1.75: 432, 2.0: 492}

#: The column's content floor per factor - the POLICY's own function, not a second table. The hand table said 575 at
#: 1.75 while the page resolves 569 (`column_floor_for_factor`), so this file decided a different cell than the page it
#: pins (measured 2026-12-04: 891 vs 877 at the 1.75/1050 edge).
COLUMN_FLOORS = {factor: column_floor_for_factor(factor) for factor in (1.0, 1.25, 1.5, 1.75, 2.0)}

#: `(factor, window) -> (mode, column_px)`. One row per measured cell, 15 in total. THE SAME MODE TABLE the live-page
#: sweep pins (`test_proc_page_layout_modes.EXPECTED`): measured 2026-12-20 with the wider default face - the frame
#: and the gap resolve by the factor, and the preview's own minimum hint (372/432/492) is the pane floor above 1.25.
EXPECTED = {
    (1.0, 1050): (SIDE, 500),
    (1.0, 1163): (SIDE, 500),
    (1.0, 1366): (SIDE, 500),
    (1.25, 1050): (SIDE, 579),
    (1.25, 1163): (SIDE, 625),
    (1.25, 1366): (SIDE, 625),
    (1.5, 1050): (SIDE, 500),
    (1.5, 1163): (SIDE, 613),
    (1.5, 1366): (SIDE, 750),
    (1.75, 1050): (STACK, 857),
    (1.75, 1163): (STACK, 970),
    (1.75, 1366): (SIDE, 731),
    (2.0, 1050): (STACK, 834),
    (2.0, 1163): (STACK, 947),
    (2.0, 1366): (STACK, 1150),
}


def _decide(factor: float, window: int) -> tuple[str, int]:
    return layout_decision(factor, VIEWPORTS[factor][window], PANE_FLOORS[factor], COLUMN_FLOORS[factor])


def test_the_table_covers_five_factors_by_three_windows():
    """The sweep is the evidence: a missing cell is a decision nobody measured."""
    assert len(EXPECTED) == 15
    assert {factor for factor, _window in EXPECTED} == set(VIEWPORTS) == set(PANE_FLOORS) == set(COLUMN_FLOORS)
    assert {window for _factor, window in EXPECTED} == set(WINDOW_WIDTHS)


@pytest.mark.parametrize("factor,window", sorted(EXPECTED))
def test_every_measured_cell_decides_as_measured(factor, window):
    """The policy's answer cell by cell, including the two cells the user's brief names by hand."""
    mode, column = _decide(factor, window)
    assert (mode, column) == EXPECTED[(factor, window)], (
        f"at factor {factor} in a {window} px window (viewport {VIEWPORTS[factor][window]}) the policy answered "
        f"{(mode, column)}; measured {(EXPECTED[(factor, window)])}")


def test_one_point_zero_is_side_by_side_at_the_design_column_everywhere():
    """The identity half of the user's decision: 1.0 must not move."""
    assert scaled_design_px(COLUMN_DESIGN_PX, 1.0) == 500
    for window in WINDOW_WIDTHS:
        assert _decide(1.0, window) == (SIDE, 500)


def test_two_point_zero_in_the_design_window_stacks_and_gives_both_panes_the_full_width():
    """The headline: 1163 at 2.0 is a stacked page, not a 353 px horizontal scroll."""
    assert _decide(2.0, 1163) == (STACK, VIEWPORTS[2.0][1163] - scaled_design_px(BODY_INSET_PX, 2.0))
    # The side-by-side alternative would have kept 443: far under the General tab's 650 content floor. The frame and
    # the gap are scaled (36 + 12 = 48 at 2.0), and the preview's 492 px own hint leaves 443 at this viewport.
    capped = VIEWPORTS[2.0][1163] - scaled_design_px(BODY_INSET_PX, 2.0) - scaled_design_px(PANE_GAP_PX, 2.0) - PANE_FLOORS[2.0]
    assert capped == 443 < COLUMN_FLOORS[2.0]


def test_one_point_seven_five_at_the_minimum_window_is_the_first_stack():
    """The cascade's edge cell: the capped column is under the 569 content floor, so it cannot yield that far."""
    mode, column = _decide(1.75, 1050)
    assert (mode, column) == (STACK, VIEWPORTS[1.75][1050] - scaled_design_px(BODY_INSET_PX, 1.75))
    capped = VIEWPORTS[1.75][1050] - scaled_design_px(BODY_INSET_PX, 1.75) - scaled_design_px(PANE_GAP_PX, 1.75) - PANE_FLOORS[1.75]
    assert capped < COLUMN_FLOORS[1.75]


def test_two_point_zero_at_the_widest_window_stacks_and_sides_again_once_wide_enough():
    """Stacking is a last resort, not a permanent 2.0 mode: the 1366 window stacks, a 4 px wider viewport sides.

    The preview pane's 492 px minimum hint (the wider default face) leaves the capped column 646 px at the 1186 px
    viewport of the 1366 px window, 4 px under its 650 px content floor; 1190 px of viewport sides at exactly 650.
    """
    mode, column = _decide(2.0, 1366)
    assert (mode, column) == (STACK, 1150)
    capped = (VIEWPORTS[2.0][1366] - scaled_design_px(BODY_INSET_PX, 2.0)
              - scaled_design_px(PANE_GAP_PX, 2.0) - PANE_FLOORS[2.0])
    assert capped == 646 < COLUMN_FLOORS[2.0]
    assert layout_decision(2.0, 1190, PANE_FLOORS[2.0], COLUMN_FLOORS[2.0]) == (SIDE, 650)
    assert layout_decision(2.0, 1189, PANE_FLOORS[2.0], COLUMN_FLOORS[2.0]) == (
        STACK, 1189 - scaled_design_px(BODY_INSET_PX, 2.0))


def test_the_capped_column_must_cover_its_content_floor_exactly():
    """The boundary is a floor, not a fudge: 650 fits, 649 stacks.

    1190 is the first viewport that still pays the scaled frame (36) and gap (12) out of the 650 + 492.
    """
    boundary = 650 + 492 + scaled_design_px(BODY_INSET_PX, 2.0) + scaled_design_px(PANE_GAP_PX, 2.0)
    assert layout_decision(2.0, boundary, 492, 650) == (SIDE, 650)
    assert layout_decision(2.0, boundary - 1, 492, 650) == (STACK, boundary - 1 - scaled_design_px(BODY_INSET_PX, 2.0))


def test_the_desired_column_still_yields_to_the_preview_floor_before_stacking():
    """At 1.0's desired 500 the first branch needs 500+320+24 = 844 px of viewport; below that it caps, not stacks."""
    assert layout_decision(1.0, 844, 320, 500) == (SIDE, 500)
    assert layout_decision(1.0, 843, 320, 500) == (STACK, 843 - BODY_INSET_PX), (
        "843 - 24 - 320 = 499 is under the 500 floor, so this is already a stack; 844 is the last side cell")
    # A wider pane floor makes the same window yield sooner - the preview's floor is what the column yields to.
    assert layout_decision(1.0, 900, 400, 450) == (SIDE, 476)


def test_the_design_column_is_scaled_at_the_factor_in_force():
    """The policy resolves 500 through the factor, like the toolkit does (half to even)."""
    assert [scaled_design_px(COLUMN_DESIGN_PX, factor) for factor in (1.0, 1.25, 1.5, 1.75, 2.0)] == [
        500, 625, 750, 875, 1000]


def test_the_column_content_floor_is_the_general_tabs_measured_width_plus_its_insets():
    """618 px of General content at 2.0 plus 32 is the 650 the stack decision turns on."""
    assert column_content_floor(618) == 650
    assert column_content_floor(545) == 577
    # Before the first layout the measurement can read 0; the design floor is the answer, never 32.
    assert column_content_floor(0) == 500


def test_the_page_uses_a_width_independent_floor_per_factor():
    """The page's floor is the 325 design px content scaled, not the live hint (which reflows with the column).

    650 at 2.0 is the measured 618 + 32; 569 at 1.75 is the smooth form of the research's ~575 (both decide the same
    cells). The values never move when the column does - that is what keeps a resize from flipping the mode.
    """
    assert [column_floor_for_factor(factor) for factor in (1.0, 1.25, 1.5, 1.75, 2.0)] == [
        500, 500, 500, 569, 650]
