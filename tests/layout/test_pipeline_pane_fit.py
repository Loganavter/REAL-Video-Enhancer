"""The video-info pane fits the column with a REAL pipeline in it - at every factor.

The gap this closes (found by `rve-split-research`, 2026-11-28): `test_general_tab_fit` opened the upscale section but
never fed the pane a `PipelineFacts`, so it measured the EMPTY pane (382 px) and passed, while a real plan - five stage
labels plus a model name - made the ribbon grid's hint the column's minimum (measured 744 px at 1.0 ru inside a 470 px
viewport: 296 px clipped). The cause was two size policies without `ShrinkFlag` (`widget_26`'s `Minimum` and
`videoInfoPane`'s `MinimumExpanding`): `qSmartMinSize` takes the SIZE HINT as the minimum, so the pane voted on the
column's width and lost the vote by being cut at the splitter.

The invariant pinned here is the same one the page has for its fields: **the settings content is never wider than the
viewport it is shown in**, with the longest labels (ru), a long model name and a long output path - at 1.0, 1.25, 1.5
and 2.0.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QMainWindow  # noqa: E402
from sli_ui_toolkit.ui.widgets.text.plain import wrapped_line_count  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

WINDOW = (1163, 900)

#: The longest model name the app ships with, so the ribbon's value column is realistic.
MODEL = "2x-Custom-Anime(1).pth"

#: A long auto-generated output path: the other thing a real session carries.
OUTPUT = "/workspace/clip_1440_20s_2x_general_model(1).pth_24.0fps_2880x2160_(12).mkv"


from qt_test_helpers import settle_turns_10 as _settle


def _shell(qapp, factor: float):
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.pages.general_settings import PipelineFacts, PipelineStage
    from src.ui.shell.window import MainWindowShell
    from sli_ui_toolkit.managers import UiScale

    i18n.configure_i18n("ru")           # the longest labels
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    UiScale.get_instance().set_factor(factor)
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(*WINDOW)
    window.show()
    _settle(qapp)

    page = shell.procPage_page
    page.generalSettings_page.generalUpscaleContainer.setVisible(True)
    page.generalSettings_page.outputFileText.setText(OUTPUT)
    page.generalSettings_page.set_pipeline(PipelineFacts(
        stages=(
            PipelineStage("Interpolate", True, "", 2),
            PipelineStage("Decompress"),
            PipelineStage("Denoise", True),
            PipelineStage("Deblur"),
            PipelineStage("Upscale", True, MODEL, 2),
        ),
        backend="tensorrt", preset="Fast", reuse=True, by_cel=True,
    ))
    _settle(qapp)
    return shell, window, page


@pytest.fixture()
def factor_state():
    from sli_ui_toolkit.managers import UiScale

    from src.ui.text import i18n

    scale = UiScale.get_instance()
    before_factor, before_language = scale.factor(), i18n.current_language()
    try:
        yield scale
    finally:
        scale.set_factor(before_factor)
        i18n.configure_i18n(before_language)


@pytest.mark.parametrize("factor", [1.0, 1.25, 1.5, 2.0])
def test_the_pane_fits_the_column_with_a_real_plan(qapp, factor_state, factor):
    """A filled plan must not widen the column; the pane takes the width it is given and its content fits."""
    shell, window, page = _shell(qapp, factor)
    try:
        general = page.generalSettings_page
        viewport = general.scrollArea_4.viewport().width()
        content = general.scrollArea_4.widget().width()
        assert content <= viewport, (
            f"at {factor} the settings content is {content} px in a {viewport} px viewport - the plan would be cut "
            f"at the column's edge ({content - viewport} px)")
    finally:
        window.close()


def test_a_narrow_splitter_reflows_the_actual_card_not_the_page_scrollbar(qapp, factor_state):
    """At a narrow splitter the pipeline CARD stacks, and every stage name on it stays whole.

    This is the case the scrollbar/empty-pane gates missed. The old pinned-size gesture (`13fb148a`) held the tab host
    at its press width while the boundary moved: the card's effective width was the column's narrow one but its
    geometry (and the ribbon host's) stayed at the 500 px design box, so a filter on the host's Resize alone could not
    see the change and the ribbon kept five elided cells. The user removed the freeze (2026-12-01): the strips now
    follow the pane on every pixel, so the host, the card and the ribbon reflow during the drag itself. The gate
    measures the actual card (`infoPipelineCard`) and its ribbon cells at the narrow splitter, both while the handle
    is held and after it is released.

    Red before the original fix: even once released a 3-column row gives "Decompress" 85 px for an 86 px name, so it is
    painted "Decompre…". Red again if the fixed-width freeze returns: the card stays at 456 / four columns mid-drag.

    The column count is measured against the floor that charges every cell its OWN chevron (82 + 12 = 94 px, see
    `INFO_STAGE_MIN_PX`): this 350 px column leaves a 306 px card (the tab's area floats its bar since 2026-12-09, so
    the card keeps the 8 px the strip used to take), i.e. 282 px of usable row, which holds three cells - the old
    separate-chevron model held four there, one chevron earlier. The gate's contract is unchanged: whatever the
    count, the names are whole and the arrangement follows the card's own width.
    """
    from PySide6.QtWidgets import QSizePolicy

    from sli_ui_toolkit.managers import scaled_px
    from src.ui.text import i18n
    from src.ui.pages.general_settings import (INFO_RIBBON_BAND_ROWS, INFO_RIBBON_BUTTON_GAP_PX,
                                               INFO_RIBBON_TEXT_ROW, INFO_STAGE_MIN_PX, INFO_STAGE_ORDER,
                                               ribbon_columns_for)

    shell, window, page = _shell(qapp, 1.0)
    try:
        # The user's screenshot is the English caption set (the Russian one is longer than the 82 px floor).
        i18n.emit_language_changed("en")
        _settle(qapp)
        general = page.generalSettings_page
        splitter = page.preview_splitter
        assert splitter is not None
        # 456, not 448: the tab's scroll area floats its bar (2026-12-09), so the card keeps the 8 px the strip used
        # to take and its width no longer depends on whether the rows overflow.
        assert general.infoPipelineCard.width() == 456
        assert general._ribbon_columns == 4       # shipped host: ~424 usable, 4+1 with whole names

        # The policy's 500 px floor is the General tab's content floor; this gate deliberately drives the splitter to
        # 320 px (the narrow card the user screenshotted), which a live drag can reach with a wider content floor.
        page.processContainer.setMinimumSize(0, 0)
        policy = page.processContainer.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        page.processContainer.setSizePolicy(policy)

        column = 350        # a ~298 px card after the column's insets - the user's narrow-ribbon screenshot
        page._begin_split_drag()
        splitter.setSizes([column, splitter.width() - column - splitter.handleWidth()])
        _settle(qapp)
        page._on_split_moved(column, 0)
        _settle(qapp)
        # LIVE: nothing states the width and nothing pins the strip, so the pane's own size reaches the host, the card
        # and the ribbon during the drag - not only once the handle is released.
        assert page.processSettingsContainer.width() == column
        card_during = general.infoPipelineCard.width()
        assert card_during < 448, f"the card kept the press width mid-drag: {card_during} px"
        assert page.bottomMenuSubContainer.width() == column

        # The decision's per-stage cost is the text floor (no chevron column any more: the node dots live on the
        # continuous track); the available width is what is left after the strip padding, anchors and gaps.
        cell_px = INFO_STAGE_MIN_PX
        # The card's OWN width, not the column's: the column's insets are ~52 px, and the decision reads the card.
        available_during = general._ribbon_available_px(card_during)
        expected = ribbon_columns_for(available_during, cell_px, scaled_px(INFO_RIBBON_BUTTON_GAP_PX),
                                      len(INFO_STAGE_ORDER))
        assert expected == 3, f"the policy answers {expected} columns for {available_during} px of ribbon width"
        assert general._ribbon_columns == expected, (
            f"the card is {card_during} px wide but the ribbon still lays out {general._ribbon_columns} stages per row")
        assert general.infoStages["Deblur"]["button"].parentWidget() is general.infoRibbonHost
        layout = general.infoRibbonLayout
        # The cell IS the band now (its rail, its gap and its rows are one widget), so the second band is one band
        # lower - there is no separate rail row above it any more.
        second_band_row = INFO_RIBBON_TEXT_ROW + INFO_RIBBON_BAND_ROWS
        assert layout.indexOf(general.infoStages["Deblur"]["button"]) >= 0
        assert layout.getItemPosition(layout.indexOf(general.infoStages["Deblur"]["button"]))[0] == second_band_row

        page._end_split_drag()
        _settle(qapp)
        card_px = general.infoPipelineCard.width()
        assert card_px == card_during, (
            f"the release moved the card from its live width {card_during} to {card_px} - the final geometry must be "
            "the one the drag already showed")
        assert card_px < 448, f"the card kept the press width after the release: {card_px}"
        assert general._ribbon_columns == ribbon_columns_for(
            general._ribbon_available_px(card_px), cell_px, scaled_px(INFO_RIBBON_BUTTON_GAP_PX),
            len(INFO_STAGE_ORDER)), (
            f"the {card_px} px card kept the {general._ribbon_columns}-stage row")
        assert general._ribbon_columns == expected, "the release lost the reflow"
        for key, _share in INFO_STAGE_ORDER:
            button = general.infoStages[key]["button"]
            row = general.infoStageRows[key][0]
            from PySide6.QtGui import QFontMetrics

            from sli_ui_toolkit.managers import ui_font

            needed = QFontMetrics(ui_font(pixel_size=row.size, family=row.family)).horizontalAdvance(row.text or "")
            # The chevron is a region INSIDE the cell, so the caption's room is the rows region, not the whole cell.
            room = button.region_rect("main").width()
            assert needed <= room, (
                f"{key}'s caption needs {needed} px, its card cell gives it {room} px")
            assert row.wrap is True and row.wrap_anywhere is True, f"{key}'s name row does not wrap"
            assert row.reserve_lines == 2, f"{key}'s name row does not reserve two lines"
            assert row.elide is False, f"{key}'s name row still elides"
            assert "\u2026" not in (row.text or ""), f"{key}'s name row carries an ellipsis"
            assert wrapped_line_count(
                ui_font(pixel_size=row.size, bold=(row.weight == "bold"), family=row.family),
                row.text or "", max(1, int(room)),
                wrap_anywhere=row.wrap_anywhere, reserve_lines=row.reserve_lines,
            ) <= row.reserve_lines, f"{key}'s name row needs more than two lines"
    finally:
        window.close()


def test_the_pane_does_not_vote_on_the_columns_width(qapp, factor_state):
    """The property behind the fix, measured: with a full plan the pane still has a SMALL minimum width.

    The two policies without `ShrinkFlag` made `qSmartMinSize` take the ribbon grid's hint (744 px at 1.0 ru) as the
    pane's - and therefore the column's - minimum. A pane that takes the width it is given reports a small minimum even
    when its cards carry long labels.
    """
    shell, window, page = _shell(qapp, 1.0)
    try:
        general = page.generalSettings_page
        pane = general.videoInfoPane
        host = pane.parentWidget()
        viewport = general.scrollArea_4.viewport().width()
        assert pane.minimumSizeHint().width() <= viewport, (
            f"the pane demands {pane.minimumSizeHint().width()} px of a {viewport} px viewport - its plan's text is "
            f"voting on the column")
        assert host.minimumSizeHint().width() <= viewport, (
            f"the host demands {host.minimumSizeHint().width()} px of a {viewport} px viewport")
    finally:
        window.close()


def test_the_run_card_stays_with_the_transport_when_no_clip_is_loaded(qapp, factor_state):
    """The merged card is the transport's PLATE, so it survives the state that hides the facts (2026-12-02).

    Play/kill are the only way to start a render, and `infoFilled` hides with no clip loaded (`_render_video_info`'s
    early return, unchanged). A card built inside that pane would take the controls off screen exactly when the user
    needs them, so the card lives where the transport always was: `widget_13`, the column's bottom, outside the tab host
    - where it also survives a switch to another settings tab. Nothing about the card is hidden here: it paints its idle
    row from the same writer as a live run (`_render_run_status`), and the bar the control channel reads is its bar.
    """
    from src.ui.text import i18n

    shell, window, page = _shell(qapp, 1.0)
    try:
        i18n.emit_language_changed("en")       # the fixture ships the longest (ru) labels
        _settle(qapp)
        general = page.generalSettings_page
        card = page.widget_13

        assert general._video_values is None, "this gate is about the no-clip state"
        # where the card is: the column's plate, never the clip-dependent pane
        assert page.bottomMenuSubContainer.isAncestorOf(card), (
            "the run card is not in the column - the transport would live somewhere else than its plate")
        assert not general.infoFilled.isAncestorOf(card), (
            "the run card is inside infoFilled - it would vanish with the clip, taking play/kill with it")
        assert card.parentWidget() is page.bottomMenuSubContainer
        assert page.renderRow is card

        # both states of the pane: the facts go, the card and its controls stay
        assert not general.infoFilled.isVisible(), "no clip -> the facts card must be gone"
        assert card.isVisible(), "no clip -> the run card must stay (it carries the transport)"
        assert general.infoProgress.isVisible(), "no clip -> the one bar must stay"
        for name in ("startRenderButton", "killRenderButton"):
            assert getattr(page, name).isVisible(), f"{name} is not reachable with no clip loaded"

        # the idle row, painted by the card's one writer
        assert general.infoFrameLine.text() == "frame 0 / \u2014"
        assert general.infoRemainingLine.text() == "0% · \u2014 left"
        assert general.infoFps.text() == "\u2014"
        assert general.infoStatus.text() == "Idle"
        assert general.infoElapsed.text() == "0:00:00 elapsed"
        assert (general.infoProgress.minimum(), general.infoProgress.maximum()) == (0, 1)
        assert general.infoProgress.value() == 0
        # ONE bar: the handle the control surface samples IS the card's
        assert page.progressBar is general.infoProgress

        # and on another settings tab: the transport is not the General tab's
        page.processSettingsContainer.setCurrentIndex(1)
        _settle(qapp)
        assert page.startRenderButton.isVisible() and page.killRenderButton.isVisible(), (
            "switching settings tabs hid the transport - it belongs to the page, not to the General tab")
    finally:
        window.close()


@pytest.mark.parametrize("factor,card_width", [
    (1.0, 372), (1.0, 460), (1.25, 460), (1.25, 580), (1.5, 560), (1.5, 692),
])
def test_long_russian_captions_grow_the_shared_cell_height_in_the_real_shell(
        qapp, factor_state, factor, card_width):
    """Inside the full shell, a 3+ line caption grows all five cells without widening the column or clipping rows.

    The verifier's red case: at 1.0 / 372 px the Russian Deblur name needs 3 natural lines while the fixed 90 px
    cell reserved only 2, so its value row painted past the cell bottom.
    """
    from sli_ui_toolkit.managers import scaled_px, ui_font
    from sli_ui_toolkit.ui.widgets.buttons.content import RowsContent
    from src.ui.pages.general_settings import (
        INFO_STAGE_ORDER,
        INFO_TRACK_GAP_PX,
        stage_track_height_px,
        stage_underline_band_height_px,
    )

    shell, window, page = _shell(qapp, factor)
    try:
        general = page.generalSettings_page
        general.videoInfoPane.setFixedWidth(card_width)
        _settle(qapp)
        assert general.scrollArea_4.widget().width() <= general.scrollArea_4.viewport().width(), (
            f"at factor {factor} the taller ribbon widened the settings content")

        heights = [general.infoStages[key]["button"].height() for key, _ in INFO_STAGE_ORDER]
        assert len(set(heights)) == 1, f"the five cells do not share one height: {heights}"
        natural_lines = {}
        for key, _ in INFO_STAGE_ORDER:
            spec = general.infoStageRows[key][0]
            main = general.infoStages[key]["button"].region_rect("main").toAlignedRect()
            natural_lines[key] = wrapped_line_count(
                ui_font(pixel_size=spec.size, family=spec.family), spec.text or "", main.width(),
                wrap_anywhere=spec.wrap_anywhere, reserve_lines=0,
            )
        shared_reserve = max(2, max(natural_lines.values()))
        value_ys = []
        for key, _ in INFO_STAGE_ORDER:
            button = general.infoStages[key]["button"]
            spec = general.infoStageRows[key][0]
            assert spec.wrap and spec.wrap_anywhere and not spec.elide
            assert spec.reserve_lines >= 2 and spec.reserve_lines == shared_reserve
            assert "\u2026" not in (spec.text or "")
            assert len(general.infoStageRows[key]) == 2, f"{key}'s cell carries a third/sub row again"
            assert general.infoStageRows[key][1].elide
            main = button.region_rect("main").toAlignedRect()
            needed = RowsContent(rows=general.infoStageRows[key], compact=True).measure_height(main.width())
            assert button.height() >= (stage_track_height_px() + max(0, scaled_px(INFO_TRACK_GAP_PX))
                                       + needed + stage_underline_band_height_px()), (
                f"{key}'s rows need {needed} px at {main.width()} px, the cell gives {main.height()} px")
            rowlist = list(RowsContent(rows=general.infoStageRows[key], compact=True)._row_layout(main, main.height()))
            for _row, y, h in rowlist:
                assert y >= main.y() and y + h <= main.y() + main.height(), (
                    f"{key}'s rows paint outside the main region at factor {factor} / {card_width} px")
            assert rowlist[1][1] + rowlist[1][2] <= button.height()
            value_ys.append(rowlist[1][1])
        assert len(set(value_ys)) == 1, f"the value rows are not aligned: {value_ys}"
    finally:
        window.close()
