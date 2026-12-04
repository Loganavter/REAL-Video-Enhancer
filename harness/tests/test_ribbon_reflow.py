"""The pipeline ribbon reflows into rows when the column narrows, instead of eliding five stages into slivers.

Owner report, 2026-11-28 (with a screenshot of the ribbon cut at the plate's edge): *"а нельзя эту вкладку сделать
более динамичной? Ну чтобы как минимум этапы складывались друг над другом, когда по ширине ужимают"*. The ribbon was
ONE `QGridLayout` row - five stage columns with the design's 13/13/9/9/14 shares and four 12 px chevron columns - so a
narrow column gave every stage a sliver and "Upscale" / `2x-Futsuu-Anime...` were cut at the card's edge.

The contracts pinned here, and why each is a behaviour rather than a shape:

* **the shipped column is still one row of five, whole.** At the shipped 485 px card nothing moves: five stages, one
  band, every name painted in full (not elided). A reflow that fires one step too early is a regression of the look the
  owner already approved.
* **a narrow column takes another row.** At 380 px the five stages become 3+2 (`INFO_STAGE_MIN_PX` per stage), every
  stage is still painted, and the ribbon's HEIGHT grows by the second band - the numbers below, not "looks wrapped".
* **one stage is ONE widget, and the whole cell hovers.** The rail, the three rows and the chevron are REGIONS of the
  stage's Button (owner, 2026-12-02: *"в кнопку надо было всю раскладку внести, включая горизонтальную линию и
  стрелки"*), so a band is one grid row and the pointer lights the cell - the gap under the rail and the chevron column
  included - not just the three rows the old ghost plate covered. The cell itself wears `bare` (no variant fill in any
  state), so the plate under the pointer is the PAGE's, stated on Enter and cleared on Leave (owner, 2026-12-04:
  *"нужно у этих 5ти кнопко вернуть ховер"*; `test_ribbon_stage_actions.py` owns that contract). Asserted on the
  button's own painted pixels (`QWidget.grab()` renders offscreen through the painter pipeline; only the QRhi preview
  does not).
* **every cell carries its own chevron.** The chevron stopped being a separator BETWEEN two cells and became a
  per-cell glyph (owner + supervisor steer, 2026-12-02): all five stages have one, the last stage of a 4+1 row
  included, and so does a stage alone on a band. Every cell therefore spends `INFO_ARROW_COLUMN_PX` of its own width on
  it, which is why the reflow floor charges 94 px per stage rather than the old 82 plus a shared 12 (`INFO_STAGE_MIN_PX`).
* **shrinking and restoring leaves no residue.** Back at the shipped width it is one row again with the same
  arrangement a fresh build has: no orphan chevron, no stale cell, no dead height left behind by the band that went.
* **a splitter drag is not a per-pixel rebuild.** The rebuild counter moves once per column boundary crossed, not once
  per pixel, and the final arrangement is exactly what a fresh build at that width produces.
* **a language switch repaints TEXT.** The stage order and the number of bands are unchanged, the values stay
  byte-identical - and the grid is not rebuilt (the counter does not move).

The minimum per stage is stated once (`INFO_STAGE_MIN_PX = 82`, measured against the RIBBON HOST and its own
margins - ~428 px usable on the shipped window, where five whole names would need 422 px plus rounding): the host gives five stages 410 px after
four 12 px chevrons, i.e. 82 px each - so the shipped window can never reflow, and the narrow-column case is measured
against the same number (`test_the_column_arithmetic_reflows_at_the_stated_minimum`).

Red-before: on the pre-change tree the ribbon was a single fixed row (`rowCount() == 7`, five stage columns, no
reflow path at all), so every reflow assertion here fails there - the narrow case stays one row (the height does not
move), the second band's rows do not exist, and `_ribbon_rebuilds` / `_reflow_ribbon` do not exist. The idle and
narrow cases were verified by reverting `_reflow_ribbon`/`_rebuild_ribbon` to the one-row placement and watching these
tests fail (`SELF-REVIEW` in `DONE.md`).

Runs offscreen only. What needs a window: the LOOK of a 3+2 band (the chevron between the two stages of a short last
row, the gutter between bands) and the splitter drag on a live instance - both are `LIVE-PROOF WANTED` in `DONE.md`.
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

_ROOT = str(Path(__file__).resolve().parents[2])
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.ui import i18n  # noqa: E402
from src.ui.pages.general_settings import (  # noqa: E402
    INFO_ARROW_COLUMN_PX,
    INFO_RIBBON_BAND_ROWS,
    INFO_RIBBON_TEXT_ROW,
    INFO_ROW_GAP_PX,
    INFO_STAGE_MIN_PX,
    INFO_STAGE_ORDER,
    INFO_STAGE_TOOLTIP_MODEL_CHARS,
    GeneralSettingsPage,
    PipelineFacts,
    PipelineStage,
    ribbon_columns_for,
    ribbon_row_spans,
)
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px  # noqa: E402

#: The owner's own pipeline: a 2x interpolation, a denoiser and a 2x upscale model - the screenshot's ribbon.
CONFIGURED = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "rife-v4.26", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Futsuu-Anime(1).pth", 2, 2),
    ),
    backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    slomo=True, ensemble=True, dynamic_flow=False,
)

#: A card wide enough for five stages in one band: one row of five costs 5 x (82 + 12) = 470 px of usable width, i.e. a
#: 494 px card (the old separate-chevron grid held five from 482). The app's shipped 448 px host is 4+1 either way, and
#: `test_pipeline_pane_fit` pins that one; this fixture is the five-wide arrangement the reflow must keep whole.
SHIPPED_PX = 500
#: The narrowed column the owner drags the splitter to: three stages on the first band, two on the second.
NARROW_PX = 380

#: Every stage is ONE widget: the rail, the rows and the chevron are its regions, not grid children.
PARTS = ("button",)
#: The three rows inside a stage Button, in paint order.
NAME_ROW, VALUE_ROW, SUB_ROW = 0, 1, 2
#: The three parts of the cell, in the order `_stage_regions` builds them.
MAIN_REGION, RAIL_REGION, CHEVRON_REGION = "main", "rail", "chevron"


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp) -> GeneralSettingsPage:
    from src.ui import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    page.set_pipeline(CONFIGURED)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _settle(qapp, rounds: int = 12) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _at(page, qapp, width: int) -> None:
    """Put the ribbon's card at ``width`` - the pane is the ribbon's column, so this is the splitter's own input.

    The pane is pinned rather than the page root: the General tab's other rows have their own minimum width (measured:
    the scroll content refuses to go below ~504 px at 1.0), so a narrow pane is what a narrow COLUMN gives the card,
    whether the column narrowed because a splitter was dragged or because the factor rose.
    """
    page.videoInfoPane.setFixedWidth(width)
    _settle(qapp)


def _release(page, qapp) -> None:
    """Let the layout size the pane again (the page's own column width)."""
    page.videoInfoPane.setMinimumWidth(0)
    page.videoInfoPane.setMaximumWidth(16777215)
    _settle(qapp)


def _text(page, key: str, row: int) -> str:
    """The string a stage's button row was given - the painted statement, not a widget's display copy."""
    return page.infoStageRows[key][row].text


def _row_width(page, key: str, row: int) -> int:
    """The pixel width that row's text needs at the live font and factor."""
    from PySide6.QtGui import QFontMetrics

    from sli_ui_toolkit.ui.managers.ui_font import ui_font

    spec = page.infoStageRows[key][row]
    metrics = QFontMetrics(ui_font(pixel_size=spec.size, bold=(spec.weight == "bold"), family=spec.family))
    return metrics.horizontalAdvance(spec.text or "")


def _cell(page, key: str, part: str = "button") -> tuple[int, int, int, int]:
    """`(row, column, row_span, column_span)` of one painted part in the ribbon's grid."""
    layout = page.infoRibbonLayout
    index = layout.indexOf(page.infoStages[key][part])
    assert index >= 0, f"{key}'s {part} is not in the grid at all"
    return layout.getItemPosition(index)


def _text_width(page, key: str) -> float:
    """The width a stage's rows actually paint in: its cell minus the chevron column (a row end has none).

    The chevron is a region INSIDE the cell now, so the caption's room is the `main` region's own rect - the identity
    the old test made by hand (`button.width()`), stated by the widget that paints it.
    """
    return page.infoStages[key]["button"].region_rect(MAIN_REGION).width()


def _chevron_width(page, key: str) -> float:
    """The chevron column's width: `INFO_ARROW_COLUMN_PX` scaled, or 0 for the LAST stage of a row (it has none)."""
    return page.infoStages[key]["button"].region_rect(CHEVRON_REGION).width()


def _every_cell_has_its_own_chevron(page) -> bool:
    """True when every stage's chevron column is the design 12 px - a row end is not a special case any more."""
    return all(_chevron_width(page, key) == scaled_px(INFO_ARROW_COLUMN_PX) for key, _share in INFO_STAGE_ORDER)


def _bands(page) -> list[list[str]]:
    """The stages grouped by the grid row their NAME sits on, in stage order - the ribbon's rows as painted."""
    by_row: dict[int, list[str]] = {}
    for key, _share in INFO_STAGE_ORDER:
        by_row.setdefault(_cell(page, key)[0], []).append(key)
    return [by_row[row] for row in sorted(by_row)]


def _arrangement(page) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    """Where every painted part sits - the whole arrangement, for comparing two builds."""
    return {(key, part): _cell(page, key, part) for key, _share in INFO_STAGE_ORDER for part in PARTS}


def _hover(page, key: str, point) -> str | None:
    """Put the pointer at ``point`` in the stage's cell, through the entry a real mouse move takes, and say where it is.

    `QTest.mouseMove` does not reach a widget on the offscreen platform (measured: the event is swallowed before
    `mouseMoveEvent`, so nothing lights). The toolkit's own `mouseMoveEvent`/`enterEvent` both funnel into
    `_update_hover_region(position)`, which is where the region under the pointer is picked and the hover group is
    mirrored - so that is the one call made here, with the position a move inside the cell would carry.
    """
    from PySide6.QtCore import QPointF

    button = page.infoStages[key]["button"]
    button._update_hover_region(QPointF(point))
    return button._hovered_region


def _pixels(page, key: str) -> dict[str, tuple[int, int, int]]:
    """The cell's own painted colour at four places: rail, the gap under it, the rows and the chevron column.

    `QWidget.grab()` renders the toolkit's painter pipeline into a pixmap on the offscreen platform (the QRhi preview
    is the thing that goes black, not this), so the hover proof is read off the paint the user would see.
    """
    button = page.infoStages[key]["button"]
    image = button.grab().toImage()
    rail = button.region_rect(RAIL_REGION)
    main = button.region_rect(MAIN_REGION)
    chevron = button.region_rect(CHEVRON_REGION)

    def at(x: float, y: float) -> tuple[int, int, int]:
        colour = image.pixelColor(int(x), int(y))
        return (colour.red(), colour.green(), colour.blue())

    return {
        "rail": at(rail.center().x(), rail.center().y()),
        "gap": at(main.center().x(), rail.bottom() + scaled_px(INFO_ROW_GAP_PX) / 2),
        "rows": at(main.center().x(), main.center().y()),
        "chevron": at(chevron.center().x(), chevron.center().y()),
    }


# --- 1. the shipped column: one row of five, every name whole -------------------------------------


def test_the_shipped_column_keeps_one_row_of_five_with_every_name_whole(language, qapp):
    """At 485 px the ribbon must not move: one band of five, and no name elided.

    Red before: the pre-change tree placed five stage columns on ONE fixed row of 7 grid rows; there was no
    arrangement to ask, so `_cell`/`_bands` did not exist and the grid's own row count was 7 (a test that could not
    even run). This asserts the shipped look, which a reflow that fires one step early would break.
    """
    page = _page(qapp)
    _at(page, qapp, SHIPPED_PX)
    layout = page.infoRibbonLayout

    assert _bands(page) == [["Interpolate", "Decompress", "Denoise", "Deblur", "Upscale"]], "not one row of five"
    # 2 grid rows for one band: the stage's Button (the whole cell) and the gutter under it.
    assert layout.rowCount() == INFO_RIBBON_BAND_ROWS, f"one band occupies {INFO_RIBBON_BAND_ROWS} grid rows"
    assert page._ribbon_columns == len(INFO_STAGE_ORDER)

    for index, (key, _share) in enumerate(INFO_STAGE_ORDER):
        row, column, row_span, column_span = _cell(page, key)
        assert (row, column, row_span) == (INFO_RIBBON_TEXT_ROW, index, 1), (
            f"{key} is not in its own column on the one band")
        assert column_span == 1, f"{key} spans {column_span} slots - the shipped row gives one per stage"
        needed = _row_width(page, key, NAME_ROW)
        assert needed <= _text_width(page, key), (
            f"{key}'s caption needs {needed} px and its cell gives it {_text_width(page, key)} px")
        assert page.infoStageRows[key][NAME_ROW].elide, f"{key}'s name row cannot elide"

    # The chevron is the cell's own right column and EVERY cell has one - including the last stage of the row.
    assert _every_cell_has_its_own_chevron(page), "a stage lost its chevron: every cell carries its own"
    # The cell is the rail, the gap and the rows now - one widget, so its height is the whole band.
    assert page.infoStages["Upscale"]["button"].height() == page._stage_cell_height()


# --- 2. a narrow column: 3+2, every stage painted, the ribbon taller --------------------------------


def test_a_narrow_column_stacks_the_stages_and_grows_the_ribbon(language, qapp):
    """At 380 px the ribbon becomes 3+2 and its height grows by the second band - numbers, not "looks wrapped".

    Red before: the one-row ribbon stayed one row at any width (the five columns just got narrower), so the number of
    bands was 1, the second band's rows did not exist and the height did not move.
    """
    page = _page(qapp)
    _at(page, qapp, SHIPPED_PX)
    shipped_height = page.infoRibbonLayout.geometry().height()
    pane_shipped = page.videoInfoPane.sizeHint().height()

    _at(page, qapp, NARROW_PX)

    assert _bands(page) == [["Interpolate", "Decompress", "Denoise"], ["Deblur", "Upscale"]], "not 3+2"
    assert page._ribbon_columns == 3
    # The second band is its own cell one band lower: the whole stage (rail and rows) moves together now.
    assert _cell(page, "Deblur")[0] == INFO_RIBBON_TEXT_ROW + INFO_RIBBON_BAND_ROWS
    assert _cell(page, "Upscale")[0] == INFO_RIBBON_TEXT_ROW + INFO_RIBBON_BAND_ROWS

    # Both bands start flush at column 0 and end on the ribbon's right edge (no dead space, no sliver at the left).
    assert _cell(page, "Interpolate")[1] == 0 and _cell(page, "Deblur")[1] == 0
    last_band_end = _cell(page, "Upscale")[1] + _cell(page, "Upscale")[3] - 1
    assert last_band_end == 3 - 1, f"the last band ends at column {last_band_end}, not on the ribbon's edge"

    # Every stage is still painted, with a caption that fits the rows region it was given at this width.
    for key, _share in INFO_STAGE_ORDER:
        button = page.infoStages[key]["button"]
        assert not button.isHidden(), f"{key} was dropped instead of stacked"
        needed = _row_width(page, key, NAME_ROW)
        assert needed <= _text_width(page, key), (
            f"{key}'s caption needs {needed} px and its narrowed cell gives it {_text_width(page, key)} px")

    # Every cell keeps its own chevron on both bands - the row ends of the 3+2 included.
    assert _every_cell_has_its_own_chevron(page)

    # The height is the extra band, not a repainted row: the second band's cell and the gutter between the bands.
    narrow_height = page.infoRibbonLayout.geometry().height()
    button_height = page.infoStages["Interpolate"]["button"].height()
    expected_growth = button_height + INFO_ROW_GAP_PX
    assert narrow_height - shipped_height >= expected_growth, (
        f"the ribbon grew {narrow_height - shipped_height} px for a second band; its Button alone is "
        f"{button_height} px and the gutter {INFO_ROW_GAP_PX}")
    assert page.videoInfoPane.sizeHint().height() > pane_shipped, "the card did not grow with its bands"


# --- 3. shrink then restore: one row again, no residue --------------------------------------------


def test_shrinking_then_restoring_returns_to_one_row_without_residue(language, qapp):
    """Back at the shipped width the ribbon is the one row a fresh build makes - no orphan chevron, no stale cell.

    Red before: there was nothing to restore to (a reflow did not exist), and the assertion is against a SECOND page
    built at the shipped width, so a reflow that leaves the extra band's chevron hidden-but-in-the-grid or a leftover
    grid cell fails here.
    """
    page = _page(qapp)
    _at(page, qapp, SHIPPED_PX)
    _at(page, qapp, NARROW_PX)
    assert len(_bands(page)) == 2, "the narrow step did not stack, so the restore proves nothing"
    _at(page, qapp, SHIPPED_PX)

    fresh = _page(qapp)
    _at(fresh, qapp, SHIPPED_PX)

    assert len(_bands(page)) == 1 and _bands(page)[0] == [key for key, _share in INFO_STAGE_ORDER]
    assert _arrangement(page) == _arrangement(fresh), "the restored ribbon is not the arrangement a fresh build makes"
    assert _every_cell_has_its_own_chevron(page)
    # 5 stages x 1 widget: nothing else is in the grid (no residue from the second band, no orphan chevron widget).
    assert page.infoRibbonLayout.count() == len(INFO_STAGE_ORDER) * len(PARTS)
    assert page.infoRibbonLayout.geometry().height() == fresh.infoRibbonLayout.geometry().height(), (
        "the second band's rows still measure: the restored ribbon is taller than a fresh one-row build")


# --- 4. a drag: one rebuild per column boundary, not one per pixel ---------------------------------


def test_a_splitter_drag_rebuilds_once_per_column_boundary(language, qapp):
    """Drag the splitter from 700 px to 380 px: two column boundaries, two rebuilds, and the same end state.

    Red before: there was no rebuild path to count and no reflow, so the ribbon stayed at five per row however narrow
    the column got - the end state differs from a fresh build at 380 px (which is what fails on the old tree).
    """
    page = _page(qapp)
    _at(page, qapp, 700)
    assert page._ribbon_columns == 5
    before = page._ribbon_rebuilds

    steps = 0
    for width in range(700, NARROW_PX - 1, -4):
        page.videoInfoPane.setFixedWidth(width)
        qapp.processEvents()
        steps += 1
    _settle(qapp)

    crossed = 2   # 5 stages/row -> 4 -> 3 over this drag; the counter must not track the 80 width steps
    assert page._ribbon_rebuilds - before == crossed, (
        f"{page._ribbon_rebuilds - before} rebuilds for {steps} width steps - the drag paid per pixel")
    assert len(_bands(page)) == 2

    # The end state is what a fresh page built at that width makes, not a running total of the drag.
    fresh = _page(qapp)
    _at(fresh, qapp, page.videoInfoPane.width())
    assert _arrangement(page) == _arrangement(fresh)
    assert _every_cell_has_its_own_chevron(page)


# --- 4b. the pinned-size drag: the CARD narrows while the host keeps its box ------------------------


def test_a_card_resize_reflows_even_when_the_ribbon_host_width_is_pinned(language, qapp):
    """A card that narrows under a pinned host must still stack - the host's Resize is not the only trigger.

    Red before: `_RibbonReflowFilter` watched `infoRibbonHost` alone, so pinning that host's width and narrowing the
    card left the cached `(columns, minimum)` untouched: the ribbon kept five cells in a row that the card could no
    longer show, and the four names were elided into slivers. The pinned-size splitter gesture (`13fb148a`) produces
    exactly this state - the host is fixed at the press, the column's contents are narrowed/clipped for the gesture.
    """
    page = _page(qapp)
    _at(page, qapp, SHIPPED_PX)
    assert page._ribbon_columns == len(INFO_STAGE_ORDER)

    # The gesture's pin: the host keeps its box while the card below it is narrowed.
    host = page.infoRibbonHost
    pinned_width = host.width()
    host.setFixedWidth(pinned_width)
    _at(page, qapp, NARROW_PX)

    assert host.width() == pinned_width, "the host was not pinned - the test would prove the old trigger"
    assert page.infoPipelineCard.width() == NARROW_PX
    assert page.videoInfoPane.width() == NARROW_PX
    assert _bands(page) == [["Interpolate", "Decompress", "Denoise"], ["Deblur", "Upscale"]], (
        "the card narrowed but the ribbon still uses the pinned host's width")
    assert page._ribbon_columns == 3
    for key, _share in INFO_STAGE_ORDER:
        button = page.infoStages[key]["button"]
        assert not button.isHidden()
        needed = _row_width(page, key, NAME_ROW)
        assert needed <= _text_width(page, key), (
            f"{key} is squeezed: {needed} > {_text_width(page, key)}")
        assert page.infoStageRows[key][NAME_ROW].elide, f"{key}'s name row cannot elide"


# --- 4c. the actual card at a narrow splitter: three rows' worth of names, none elided -------------


def test_the_narrow_card_keeps_every_name_whole(language, qapp):
    """At the tightest cards each arrangement allows, no caption elides - and the shares are what keep it so.

    One row of three costs 3 x (82 + 12) = 282 px of usable width (a 306 px card) now that every cell pays for its own
    chevron; the shipped 4+1 at 448 px has ~97 px cells, but a 306 px card gives a 3-column row ~76 px per slot before
    the shares - and "Decompress" needs 86 px. Equal slot weights are what squeeze it into "Decompre…": a reflowed row
    has to keep the design's per-stage shares so the longest name always gets its width. One pixel under the 3-column
    floor the ribbon takes a band, and there the 2-column row is wide enough for the same names.
    """
    for card in (306, 300):
        page = _page(qapp)
        _at(page, qapp, card)
        expected = 3 if card >= 306 else 2
        assert page._ribbon_columns == expected, (
            f"a {card} px card lays out {page._ribbon_columns} stages per row, not {expected}")
        for key, _share in INFO_STAGE_ORDER:
            needed = _row_width(page, key, NAME_ROW)
            assert needed <= _text_width(page, key), (
                f"{key}'s caption needs {needed} px and its {card} px card gave it {_text_width(page, key)} px")
            assert page.infoStageRows[key][NAME_ROW].elide, f"{key}'s name row cannot elide"
    page = _page(qapp)
    _at(page, qapp, 300)
    assert _bands(page) == [["Interpolate", "Decompress"], ["Denoise", "Deblur"], ["Upscale"]], (
        "under the 3-column floor the ribbon must stack, not elide")


# --- 5. a language switch repaints the text, not the grid ------------------------------------------


def test_a_language_switch_keeps_the_stage_order_and_the_bands(language, qapp):
    """Switch to Russian at a narrow column: same stages, same bands, same cells - only the words turn.

    Red before: the row structure did not exist (one row at every width, so `_bands` could only answer one row), and
    the ru paint of a narrow column kept five slivers instead of the stack.
    """
    page = _page(qapp)
    _at(page, qapp, NARROW_PX)
    bands_before = _bands(page)
    arrangement_before = _arrangement(page)
    chevrons_before = _every_cell_has_its_own_chevron(page)
    rebuilds_before = page._ribbon_rebuilds
    values_before = {key: _text(page, key, VALUE_ROW) for key, _share in INFO_STAGE_ORDER}

    language.emit_language_changed("ru")
    _settle(qapp)

    assert _bands(page) == bands_before, "the language switch changed which stages share a row"
    assert _arrangement(page) == arrangement_before, "the language switch moved a stage in the grid"
    assert _every_cell_has_its_own_chevron(page) and chevrons_before
    assert page._ribbon_rebuilds == rebuilds_before, "the language switch rebuilt the grid instead of the text"
    assert [key for key, _share in INFO_STAGE_ORDER] == list(page.infoStages), "the stage order moved"
    assert _text(page, "Interpolate", NAME_ROW) == "Интерполяция"
    assert _text(page, "Upscale", NAME_ROW) == "Увеличение"
    # A parameter is DATA: the switch must not touch a model name or a multiplier (`off` is a catalogue word, so the
    # disabled stages are compared by their state only).
    for key in ("Interpolate", "Denoise", "Upscale"):
        assert _text(page, key, VALUE_ROW) == values_before[key], f"{key}'s parameter was rewritten"
    assert _text(page, "Upscale", SUB_ROW) == "масштаб ×2"

    language.emit_language_changed("en")
    _settle(qapp)
    assert _bands(page) == bands_before and _arrangement(page) == arrangement_before
    assert _every_cell_has_its_own_chevron(page)
    assert page._ribbon_rebuilds == rebuilds_before
    assert _text(page, "Interpolate", NAME_ROW) == "Interpolate"


# --- 5b. the cell is ONE control, and its hover is the page's wash on the pointed-at cell --------------------------


def test_a_hover_plates_the_cell_under_the_pointer_only(language, qapp):
    """ONE cell, ONE control: the pointer lands on its region, and the PAGE washes that cell - no neighbour.

    The history is the reason the assertions read the way they do (three owner decisions in three weeks):

    * the first cut put four widgets in a cell and lit only the three rows, so the rail and the chevron read as two
      pieces of furniture next to a button;
    * the second cut made the cell ONE `Button` whose regions are the rail, the rows and the chevron, and had the ghost
      variant wash a plate over all three - but a ghost hover on the shared parent washed ALL FIVE cells at once
      (owner, 2026-12-02: *"вот тут 5 кнопок - нужно прозрачный сделать ховер"*);
    * the cell therefore wears RVE's `bare` variant (`toolkit_theme.BARE_VARIANT`, `test_bare_variant.py`), which paints
      no fill in ANY state - and the owner's correction of 2026-12-04 (*"нужно у этих 5ти кнопко вернуть ховер"*) is
      that the pointer must still SEE a plate, just on the one cell it is on.

    So the plate is the PAGE's now (`_RibbonStageHoverFilter` -> `main`'s `override_bg_color`, see
    `test_ribbon_stage_actions.py`), and this test pins the two halves that belong to the ribbon itself: the toolkit's
    hover state still lands on the region under the pointer and lights the group (a hover that stopped reaching the cell
    would pass for the wrong reason), while `bare` alone moves no pixel. Then a real Enter paints the whole pointed-at
    cell - rows, the gap under the rail and the chevron column - and leaves the four neighbours exactly as they were.
    """
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtWidgets import QApplication

    page = _page(qapp)
    _at(page, qapp, SHIPPED_PX)
    button = page.infoStages["Interpolate"]["button"]
    rail = button.region_rect(RAIL_REGION)
    main = button.region_rect(MAIN_REGION)
    chevron = button.region_rect(CHEVRON_REGION)

    rest = _pixels(page, "Interpolate")
    neighbours = {key: _pixels(page, key) for key, _share in INFO_STAGE_ORDER if key != "Interpolate"}
    assert rest["gap"] == rest["rows"] == rest["chevron"], (
        f"the cell is plated at rest: gap {rest['gap']}, rows {rest['rows']}, chevron {rest['chevron']}")

    # The toolkit's own hover still lands on its region and lights the group - and `bare` moves no pixel by itself.
    for part, point in (("rail", rail.center()), ("main", main.center()), ("chevron", chevron.center())):
        assert _hover(page, "Interpolate", point) == part, f"the pointer on the {part} did not land on its region"
        _settle(qapp)
        assert _pixels(page, "Interpolate") == rest, (
            f"the `bare` variant painted a plate from its own hover state (the {part})")
        states = {region: button.region_states(region) for region in (RAIL_REGION, MAIN_REGION, CHEVRON_REGION)}
        for region, held in states.items():
            assert any(state.name == "HOVERED" for state in held), (
                f"a hover on the {part} left the {region} region unlit: {sorted(s.name for s in held)}")

    # THE PLATE IS THE PAGE'S: a real Enter on the cell paints the whole cell, and only this one.
    point = QPointF(main.center())
    QApplication.sendEvent(button, QEnterEvent(point, point, point))
    _settle(qapp)
    lit = _pixels(page, "Interpolate")
    assert lit["rows"] == lit["gap"] == lit["chevron"] != rest["rows"], (
        f"the pointed-at cell was not washed as one plate: rest {rest['rows']} -> rows {lit['rows']}, "
        f"gap {lit['gap']}, chevron {lit['chevron']}")
    assert lit["rail"] == rest["rail"], "the rail's own on/off line was repainted as a plate"
    for key, was in neighbours.items():
        assert _pixels(page, key) == was, f"{key} was washed by a pointer that is on Interpolate"

    # Leaving restores the card surface exactly - a left cell never keeps the plate.
    QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
    _settle(qapp)
    assert _pixels(page, "Interpolate") == rest, "the pointer left the cell and the plate stayed behind"

    # Every stage is built the same way: the three regions, in the one group, with the chevron's glyph on its own row.
    for key, _share in INFO_STAGE_ORDER:
        widget = page.infoStages[key]["button"]
        assert [region.id for region in widget.regions()] == [MAIN_REGION, RAIL_REGION, CHEVRON_REGION]


def test_the_column_arithmetic_reflows_at_the_stated_minimum():
    """The decision is pure arithmetic, and its floor is the text minimum plus the chevron every cell now owns."""
    arrow = INFO_ARROW_COLUMN_PX
    stages = len(INFO_STAGE_ORDER)
    # The cell's own cost: 82 px of TEXT plus its 12 px chevron. The old geometry charged 82 per stage and 12 per
    # separation (the row end had none), which is exactly one chevron less per row than the cell-owned model.
    cell = INFO_STAGE_MIN_PX + arrow
    assert cell == 94

    # The five-wide fixture: five cells at the floor fit one row, and one pixel less does not.
    shipped_inner = SHIPPED_PX - 2 * 12
    assert shipped_inner >= stages * cell
    assert ribbon_columns_for(shipped_inner, cell, 0, stages) == 5
    assert ribbon_columns_for(stages * cell, cell, 0, stages) == 5
    assert ribbon_columns_for(stages * cell - 1, cell, 0, stages) == 4

    # The narrowed column: 3 per row (3+2), then 2 under the 3-column floor.
    narrow_inner = NARROW_PX - 2 * 12
    assert ribbon_columns_for(narrow_inner, cell, 0, stages) == 3
    assert ribbon_columns_for(3 * cell, cell, 0, stages) == 3
    assert ribbon_columns_for(3 * cell - 1, cell, 0, stages) == 2

    # The floor the old grid used (82 + 12 per separation) and the one every cell now pays are one chevron apart per
    # row: five stages need 470 px of usable width (a 494 px card) where they needed 458 (482), and the app's shipped
    # 424 px host answers 4+1 under both - the shipped look does not move, only the boundary does.
    old_five = stages * INFO_STAGE_MIN_PX + (stages - 1) * arrow
    assert old_five == 458 and stages * cell == 470
    assert ribbon_columns_for(old_five, INFO_STAGE_MIN_PX, arrow, stages) == 5
    assert ribbon_columns_for(old_five, cell, 0, stages) == 4
    assert ribbon_columns_for(424, cell, 0, stages) == 4

    # No width resolved yet (the first layout pass) or no room at all: the shipped one-row design, never zero.
    assert ribbon_columns_for(0, cell, 0, stages) == stages
    assert ribbon_columns_for(1, cell, 0, stages) == 1

    # Spans fill a row exactly: the first stage at column 0, the last ending on the ribbon's right edge. One stage is
    # one COLUMN now (the chevron lives inside the cell), so a span is a plain run of slots.
    for count in range(1, stages + 1):
        spans = ribbon_row_spans(count, count)
        assert spans[0][0] == 0
        assert spans[-1][1] == count - 1
        assert all(span[1] >= span[0] for span in spans)
    # A short last band lets its tail stage take the leftover slots (nothing sits flush-left with dead space right).
    assert ribbon_row_spans(2, 3) == ((0, 0), (1, 2))
    assert ribbon_row_spans(1, 5) == ((0, 4),)


# --- 7. the footer facts and per-stage hover (supervisor steer, owner 2026-12-01) ------------------


def test_the_card_has_no_footer(language, qapp):
    """The Backend line under the ribbon repeated the Backend control two rows above it (owner, 2026-12-02)."""
    page = _page(qapp)
    assert not hasattr(page, "infoFooterValues"), "the footer is gone, not merely empty"
    assert page.infoPipelineCard.isAncestorOf(page.infoFactsCard)
    # The controls themselves are untouched.
    assert page.qualityPresetComboBox.objectName() == "qualityPresetComboBox"
    assert page.qualityPresetComboBox.count() == 2
    assert page.celReuse.objectName() == "celReuse"


def test_a_hover_states_only_what_the_cell_cannot(language, qapp):
    """Three rules the owner set on 2026-12-02, one per kind of stage.

    * a stage whose only parameter is the model it paints gets NO hover - repeating the cell teaches the reader to
      stop opening hovers;
    * the shared render settings are not stage facts, and two of them are not even global (the Best/Fast body attaches
      to the upscale object only; the reuse gate is never created while interpolation runs);
    * Interpolate's model and its three switches live on two tabs and are painted nowhere in the ribbon.
    """
    page = _page(qapp)
    for key, _share in INFO_STAGE_ORDER:
        button = page.infoStages[key]["button"]
        tip = button.toolTip()
        assert "<" not in tip and ">" not in tip, "the hover text is plain text, not raw markup"

    # Off stages say nothing at all: `off` is painted in the cell, and the accent rail is off.
    for key in ("Decompress", "Deblur"):
        assert page.infoStages[key]["button"].toolTip() == "", f"{key} is off and has nothing to add"

    # Restoration stages carry a model and nothing else - the cell already paints it.
    assert page.infoStages["Denoise"]["button"].toolTip() == "", "Denoise has no fact beyond its model"

    interp = page.infoStages["Interpolate"]["button"].toolTip().splitlines()
    assert interp[0] == i18n.translate("Interpolate", "en")
    assert interp[1:] == [
        f"{i18n.translate('Model', 'en')}: rife-v4.26",
        f"{i18n.translate('SloMo mode', 'en')}: {i18n.translate('on', 'en')}",
        f"{i18n.translate('Ensemble', 'en')}: {i18n.translate('on', 'en')}",
        f"{i18n.translate('Dynamic scaled flow', 'en')}: {i18n.translate('off', 'en')}",
    ]

    upscale = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert upscale[0] == i18n.translate("Upscale", "en")
    assert upscale[1] == f"{i18n.translate('Model', 'en')}: 2\u00d7 {i18n.translate('native', 'en')}"
    # requested == native, so the cell's `scale x2` is not repeated
    assert not any(line.startswith(f"{i18n.translate('Scale', 'en')}:") for line in upscale)
    assert (f"{i18n.translate('Quality Preset', 'en')}: {i18n.translate('Fast', 'en')} \u00b7 "
            f"{i18n.translate('int8 body', 'en')}") in upscale
    assert f"{i18n.translate('Reuse', 'en')}: {i18n.translate('by cel', 'en')}" in upscale
    # The stage-shared settings never reach a stage that does not read them.
    joined = "\n".join(upscale)
    assert i18n.translate("Backend", "en") not in joined
    assert interp and i18n.translate("Reuse", "en") not in "\n".join(interp)


def test_an_upscale_scale_row_appears_only_when_it_departs_from_native(language, qapp):
    """A 4x model asked for x2: the cell reads `scale x2`, which is the ONE case where saying it again adds a fact."""
    page = _page(qapp)
    page.set_pipeline(PipelineFacts(
        stages=(PipelineStage("Upscale", True, "4xNomos8k_span_otf_medium", 2, 4),),
        backend="tensorrt", preset="best", reuse=False))
    _settle(qapp)
    lines = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert f"{i18n.translate('Scale', 'en')}: \u00d72" in lines
    assert f"{i18n.translate('Model', 'en')}: 4\u00d7 {i18n.translate('native', 'en')}" in lines
    assert f"{i18n.translate('Reuse', 'en')}: {i18n.translate('off', 'en')}" in lines


def test_a_long_model_name_is_capped_in_the_hover_text(language, qapp):
    """A wall of text in a tooltip is worse than the elided caption it explains."""
    model = "a-very-long-model-filename-that-goes-on-and-on-" * 2 + ".pth"
    page = _page(qapp)
    page.set_pipeline(PipelineFacts(stages=(PipelineStage("Interpolate", True, model, 2),), backend="tensorrt"))
    _settle(qapp)
    tip = page.infoStages["Interpolate"]["button"].toolTip()
    assert model not in tip
    assert "\u2026" in tip
    model_line = tip.splitlines()[1]
    assert model_line.startswith(f"{i18n.translate('Model', 'en')}: ")
    painted = model_line.split(": ", 1)[1]
    assert len(painted) <= INFO_STAGE_TOOLTIP_MODEL_CHARS, "the MODEL is capped, the label is not"
    assert painted == model[:INFO_STAGE_TOOLTIP_MODEL_CHARS - 1] + "\u2026"
    # The cell paints the multiplier only - the model is a hover fact, so the caption never carries the long name.
    assert _text(page, "Interpolate", VALUE_ROW) == "\u00d72"
    assert model not in _text(page, "Interpolate", VALUE_ROW)


def test_stage_hover_follows_the_language_switch(language, qapp):
    """The hover text is catalogue-backed: a switch re-states the words, never the model or the numbers."""
    page = _page(qapp)
    before = {key: page.infoStages[key]["button"].toolTip() for key, _share in INFO_STAGE_ORDER}
    assert before["Deblur"] == "", "an off stage has no hover to translate"

    language.emit_language_changed("ru")
    _settle(qapp)
    after = {key: page.infoStages[key]["button"].toolTip() for key, _share in INFO_STAGE_ORDER}
    assert after != before
    upscale = after["Upscale"].splitlines()
    assert upscale[0] == i18n.translate("Upscale", "ru")
    assert f"{i18n.translate('Model', 'ru')}: 2\u00d7 {i18n.translate('native', 'ru')}" in upscale
    assert (f"{i18n.translate('Quality Preset', 'ru')}: {i18n.translate('Fast', 'ru')} \u00b7 "
            f"{i18n.translate('int8 body', 'ru')}") in upscale
    assert f"{i18n.translate('Reuse', 'ru')}: {i18n.translate('by cel', 'ru')}" in upscale
    assert "rife-v4.26" in after["Interpolate"], "a language switch must not rewrite a model filename"

    language.emit_language_changed("en")
    _settle(qapp)
    assert {key: page.infoStages[key]["button"].toolTip() for key, _share in INFO_STAGE_ORDER} == before


# --- 8. the off stage's muted rows follow the palette ---------------------------------------------


def test_the_off_stage_rows_resolve_their_colour_from_the_live_theme(language, qapp):
    """An off stage's name/value are muted by a QColor, so `theme_changed` must re-resolve it, not cache it.

    A `Text(color_token=...)` follows the palette by itself; a `ButtonRow.color` is a QColor taken once. This is the
    half of the old `setColorToken(None if enabled else "muted")` rule the toolkit cannot carry, so it is pinned here:
    the paint pass is the theme listener, and the next theme switch restates the row colours.
    """
    from PySide6.QtGui import QColor

    from sli_ui_toolkit.theme import ThemeManager

    theme = ThemeManager.get_instance()
    before = theme.try_get_color("label.text.muted")
    page = _page(qapp)
    try:
        muted_before = page.infoStageRows["Deblur"][0].color
        assert muted_before is not None, "an off stage's name is not muted"
        assert page.infoStageRows["Interpolate"][0].color is None, "an enabled stage's name is muted"
        assert page.infoStageRows["Interpolate"][2].color is not None, "the sub column is always muted"

        theme.set_color("label.text.muted", QColor("#123456"))
        _settle(qapp)
        after = page.infoStageRows["Deblur"][0].color
        assert after is not None and after.name() == "#123456", (
            f"the off stage kept {after.name() if after else None} across a theme switch")
        assert page.infoStageRows["Deblur"][1].color.name() == "#123456", "the value row did not follow"
    finally:
        if before is not None:
            theme.set_color("label.text.muted", before)
        _settle(qapp)


def test_the_rail_states_the_live_theme_colour(language, qapp):
    """The on/off line is an exact region colour now, so `theme_changed` must re-resolve it like the rows.

    A `Text(color_token=...)` followed the palette by itself; a region's `override_bg_color` is a QColor taken once, so
    the paint pass restates it - and this pins that it does, on both sides of the statement: the accent for a stage that
    runs, the hairline token for one that does not.
    """
    from PySide6.QtGui import QColor

    from sli_ui_toolkit.theme import ThemeManager

    theme = ThemeManager.get_instance()
    accent_before = theme.try_get_color("accent")
    separator_before = theme.try_get_color("separator.color")
    page = _page(qapp)

    def rail(key: str):
        return page.infoStages[key]["button"].region(RAIL_REGION).override_bg_color

    try:
        assert rail("Interpolate") == accent_before, "an enabled stage's rail is not the accent"
        assert rail("Deblur") == separator_before, "an off stage's rail is not the hairline token"
        theme.set_color("accent", QColor("#00ff00"))
        theme.set_color("separator.color", QColor("#0000ff"))
        _settle(qapp)
        assert rail("Interpolate").name() == "#00ff00", "the rail kept a stale accent across a theme switch"
        assert rail("Deblur").name() == "#0000ff", "the off rail kept a stale colour across a theme switch"
    finally:
        if accent_before is not None:
            theme.set_color("accent", accent_before)
        if separator_before is not None:
            theme.set_color("separator.color", separator_before)
        _settle(qapp)
