"""The pipeline ribbon reflows into rows when the column narrows, instead of eliding five stages into slivers.

The ribbon is a frame-chain strip: ONE `QGridLayout` row of five stage Buttons with no frame anchors or count.
Each stage cell is ONE widget carrying TWO regions (`main` = two text rows and hover plate, `accent` = centred
ring/dot + active underline); there is no connecting line and no chevron column
and the cell costs only its text floor (`INFO_STAGE_MIN_PX = 82`), not 82 + a chevron column.

The contracts pinned here, and why each is a behaviour rather than a shape:

* **the shipped column is still one row of five, whole.** At the shipped width nothing moves: five stages, one band,
  every name painted in full. A reflow that fires one step too early is a regression of the look already approved.
* **a narrow column takes another row.** Once the strip padding, anchors and gaps leave too little width for the
  column count, the stages stack (4+1, 3+2, ...) and the ribbon's HEIGHT grows by the band - the numbers below, not
  "looks wrapped". The anchors stay visible beside both bands.
* **one stage is ONE widget, and the whole cell hovers.** The two rows and the track are REGIONS of the stage's
  Button, so a band is one grid row and the pointer lights the cell - the track band included, not just the rows.
  The cell wears `bare` (no variant fill in any state), so the plate under the pointer is the PAGE's, stated on Enter
  and cleared on Leave (2026-12-04). Asserted on the button's own painted pixels (`QWidget.grab()` renders offscreen
  through the painter pipeline; only the QRhi preview does not).
* **dots replace the chevrons.** Every cell has the same two regions (`main`, `accent`): the accent draws the centred
  stage ring/dot (filled accent + underline when on, hollow neutral ring when off). There is no connecting line and
  no chevron column.
* **shrinking and restoring leaves no residue.** Back at the shipped width it is one row again with the same
  arrangement a fresh build has: no stale cell, no dead height left behind by the band that went.
* **a splitter drag is not a per-pixel rebuild.** The rebuild counter moves once per column boundary crossed, not once
  per pixel, and the final arrangement is exactly what a fresh build at that width produces.
* **a language switch repaints TEXT.** The stage order and the number of bands are unchanged, the values stay
  byte-identical - and the grid is not rebuilt (the counter does not move).

The minimum per stage is stated once (`INFO_STAGE_MIN_PX = 82`); the decision is pure arithmetic over
`_ribbon_available_px` (card minus strip padding) and is pinned by
`test_the_column_arithmetic_reflows_at_the_stated_minimum`.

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

from src.ui.text import i18n
from src.ui.pages.general_settings import (  # noqa: E402
    _STAGE_LABEL_KEYS,
    INFO_RIBBON_BAND_ROWS,
    INFO_RIBBON_BUTTON_GAP_PX,
    INFO_RIBBON_STRIP_PAD_PX,
    INFO_RIBBON_TEXT_ROW,
    INFO_ROW_GAP_PX,
    INFO_STAGE_MIN_PX,
    INFO_STAGE_NAME_RESERVE_LINES,
    INFO_STAGE_ORDER,
    INFO_STAGE_TRACK_TOKEN,
    INFO_STAGE_TOOLTIP_MODEL_CHARS,
    INFO_TRACK_HEIGHT_PX,
    INFO_TRACK_UNDERLINE_BOTTOM_PAD_PX,
    INFO_TRACK_UNDERLINE_GAP_PX,
    INFO_TRACK_UNDERLINE_PX,
    GeneralSettingsPage,
    PipelineFacts,
    PipelineStage,
    ribbon_columns_for,
    ribbon_row_spans,
    stage_accent_path,
    stage_underline_band_height_px,
    stage_underline_rect,
)
from PySide6.QtCore import QPointF, QRectF  # noqa: E402
from sli_ui_toolkit.managers import scaled_px  # noqa: E402
from sli_ui_toolkit.ui.widgets.buttons.content import RowsContent  # noqa: E402
from sli_ui_toolkit.ui.widgets.text.plain import wrapped_line_count  # noqa: E402

#: The user's own pipeline: a 2x interpolation, a denoiser and a 2x upscale model - the screenshot's ribbon.
CONFIGURED = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "rife-v4.26", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Custom-Anime(1).pth", 2, 2),
    ),
    backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    slomo=True, ensemble=True, dynamic_flow=False,
)

#: A card wide enough for five stages in one band: one row of five costs 5 x (82 + 12) = 470 px of usable width, i.e. a
#: 494 px card (the old separate-chevron grid held five from 482). The app's shipped 448 px host is 4+1 either way, and
#: `test_pipeline_pane_fit` pins that one; this fixture is the five-wide arrangement the reflow must keep whole.
SHIPPED_PX = 560
#: The narrowed column the user drags the splitter to: three stages on the first band, two on the second.
NARROW_PX = 320

#: Every stage is ONE widget: the rows and the track are its regions, not grid children.
PARTS = ("button",)
#: The two rows inside a stage Button, in paint order.
NAME_ROW, VALUE_ROW = 0, 1
ROW_COUNT = 2
#: The three parts of the cell, in the order `_stage_regions` builds them.
MAIN_REGION, ACCENT_REGION = "main", "accent"


#: Legacy English source strings -> the semantic JSON-pack keys that now back the ribbon/tooltip text.
#: The test asserts against the real catalogue through these keys, never against the old source strings
#: (`i18n.translate` returns an unknown key unchanged, so a legacy source key would assert vacuously).
_PACK_KEYS = {
    "Status": "ui.process.general_settings.label_status",
    "Model": "ui.process.general_settings.label_model",
    "SloMo mode": "ui.process.general_settings.label_slomo_mode_tooltip",
    "Ensemble": "ui.process.general_settings.label_ensemble",
    "Dynamic scaled flow": "ui.process.general_settings.label_dynamic_scaled_flow",
    "Native scale": "ui.process.general_settings.label_native_scale",
    "Scale": "ui.process.general_settings.label_scale",
    "Quality Preset": "ui.process.general_settings.label_quality_preset",
    "Reuse": "ui.process.general_settings.label_reuse",
    "Backend": "ui.process.general_settings.label_backend",
    "Fast": "ui.process.general_settings.label_fast",
    "int8 body": "ui.process.general_settings.value_int8_body",
    "on": "ui.process.general_settings.value_on",
    "off": "ui.process.general_settings.value_off",
    "by cel": "ui.process.general_settings.value_by_cel",
}


def _pack_tr(source_or_key: str, lang: str) -> str:
    """Resolve a stage identifier or legacy label to its JSON pack text in ``lang``."""
    key = _STAGE_LABEL_KEYS.get(source_or_key) or _PACK_KEYS.get(source_or_key)
    assert key is not None, f"no semantic JSON-pack key for {source_or_key!r}"
    value = i18n.translate(key, lang)
    assert value != key, f"missing {lang} pack value for {key}"
    return value


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp) -> GeneralSettingsPage:
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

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


from qt_test_helpers import settle_rounds_12 as _settle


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

    from sli_ui_toolkit.managers import ui_font

    spec = page.infoStageRows[key][row]
    metrics = QFontMetrics(ui_font(pixel_size=spec.size, bold=(spec.weight == "bold"), family=spec.family))
    return metrics.horizontalAdvance(spec.text or "")


def _row_font(spec):
    from sli_ui_toolkit.managers import ui_font

    return ui_font(pixel_size=spec.size, bold=(spec.weight == "bold"), family=spec.family)


def _name_lines(page, key: str, *, reserve: bool = True) -> int:
    """Lines the name row needs in the cell's `main` region (with its reserved lines, or natural lines)."""
    spec = page.infoStageRows[key][NAME_ROW]
    return wrapped_line_count(
        _row_font(spec),
        spec.text or "",
        max(1, int(_text_width(page, key))),
        wrap_anywhere=spec.wrap_anywhere,
        reserve_lines=spec.reserve_lines if reserve else 0,
    )


def _name_capacity(page, key: str) -> int:
    """Name line boxes the cell's actual `main` height can hold, measured with the toolkit's own arithmetic.

    `RowsContent.measure_height` is the only height formula used here: find the smallest reserved name-line count
    whose measured height covers the cell's real `main` rect, so a caption's natural line count can be compared
    against what the cell actually reserves (two OR more lines) without duplicating the toolkit's formula.
    """
    from dataclasses import replace

    main = page.infoStages[key]["button"].region_rect(MAIN_REGION).toAlignedRect()
    rows = page.infoStageRows[key]
    for lines in range(INFO_STAGE_NAME_RESERVE_LINES, 16):
        # Empty text isolates the reserved capacity from the caption's own natural wrap count.
        probe = [replace(rows[NAME_ROW], text="", reserve_lines=lines), *rows[1:]]
        if RowsContent(rows=probe, compact=True).measure_height(main.width()) >= main.height():
            return lines
    return 16


def _natural_name_lines(page) -> dict[str, int]:
    """Natural line count of every stage's name at its real `main` width (no reservation floor)."""
    return {
        key: wrapped_line_count(
            _row_font(page.infoStageRows[key][NAME_ROW]),
            page.infoStageRows[key][NAME_ROW].text or "",
            max(1, int(_text_width(page, key))),
            wrap_anywhere=page.infoStageRows[key][NAME_ROW].wrap_anywhere,
            reserve_lines=0,
        )
        for key, _share in INFO_STAGE_ORDER
    }


def _assert_name_wrap_contract(page, key: str) -> None:
    """The approved name-row contract: wrap anywhere, share a >=2-line reservation, never elide or clip.

    Two lines is the MINIMUM reservation. When any stage needs three or more natural lines at its real width, ALL
    five name rows reserve that shared maximum so the value rows stay aligned and nothing clips.
    """
    spec = page.infoStageRows[key][NAME_ROW]
    expected_reserve = max(INFO_STAGE_NAME_RESERVE_LINES, max(_natural_name_lines(page).values()))
    assert spec.wrap is True and spec.wrap_anywhere is True, f"{key}'s name row does not wrap"
    assert spec.reserve_lines >= INFO_STAGE_NAME_RESERVE_LINES, f"{key}'s name row reserves fewer than two lines"
    assert spec.reserve_lines == expected_reserve, (
        f"{key}'s name row reserves {spec.reserve_lines}, the shared maximum is {expected_reserve}")
    assert spec.elide is False, f"{key}'s name row still elides"
    assert "\u2026" not in (spec.text or ""), f"{key}'s name row carries an ellipsis"
    capacity = _name_capacity(page, key)
    assert _name_lines(page, key) <= capacity, (
        f"{key}'s name row needs {_name_lines(page, key)} lines but its cell reserves {capacity}")


def _value_row_y(page, key: str) -> int:
    """The y the toolkit's own row layout gives the value row inside this cell's `main` region."""
    main = page.infoStages[key]["button"].region_rect(MAIN_REGION).toAlignedRect()
    rows = list(RowsContent(rows=page.infoStageRows[key], compact=True)._row_layout(main, main.height()))
    assert rows[VALUE_ROW][0] is page.infoStageRows[key][VALUE_ROW]
    return rows[VALUE_ROW][1]


def _cell(page, key: str, part: str = "button") -> tuple[int, int, int, int]:
    """`(row, column, row_span, column_span)` of one painted part in the ribbon's grid."""
    layout = page.infoRibbonLayout
    index = layout.indexOf(page.infoStages[key][part])
    assert index >= 0, f"{key}'s {part} is not in the grid at all"
    return layout.getItemPosition(index)


def _text_width(page, key: str) -> float:
    """The width a stage's rows actually paint in: the `main` region's own rect (the cell minus the track band)."""
    return page.infoStages[key]["button"].region_rect(MAIN_REGION).width()


def _dot_point(page, key: str):
    """The node dot's centre in the stage cell's own coordinates (centred on the button's track segment)."""
    band = scaled_px(INFO_TRACK_HEIGHT_PX)
    return (page.infoStages[key]["button"].width() / 2.0, band / 2.0)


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
    """The cell's own painted colour at two places: the track's node dot and the rows' plate centre.

    `QWidget.grab()` renders the toolkit's painter pipeline into a pixmap on the offscreen platform (the QRhi preview
    is the thing that goes black, not this), so the hover proof is read off the paint the user would see.
    """
    button = page.infoStages[key]["button"]
    image = button.grab().toImage()
    main = button.region_rect(MAIN_REGION)
    dot_x, dot_y = _dot_point(page, key)

    def at(x: float, y: float) -> tuple[int, int, int]:
        colour = image.pixelColor(int(x), int(y))
        return (colour.red(), colour.green(), colour.blue())

    return {
        "rail": at(dot_x, dot_y),
        "rows": at(main.right() - 4, main.center().y()),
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
        _assert_name_wrap_contract(page, key)

    # Dots replace the per-cell chevron: every cell carries the rows and the accent region (ring/dot + underline);
    # no connecting line, no frame anchors/count/pictograms, host starts at the strip's padding.
    for key, _share in INFO_STAGE_ORDER:
        button = page.infoStages[key]["button"]
        assert [region.id for region in button.regions()] == [MAIN_REGION, ACCENT_REGION]
        assert button.region(ACCENT_REGION).path_fn is not None
    assert not hasattr(page, "infoRibbonInAnchor") and not hasattr(page, "infoRibbonFrameCount")
    assert not hasattr(page, "infoRibbonOutAnchor")
    assert page.infoRibbonHost.x() == page.infoRibbonStripLayout.contentsMargins().left(), (
        "the stage host starts after the strip padding, with no frame-anchor gutter on the left")
    assert not hasattr(page, "_ribbonTrackLines"), "no connecting track line behind the buttons"
    # Adjacent stage buttons are separated by the design gap (not packed flush against each other).
    gap = scaled_px(INFO_RIBBON_BUTTON_GAP_PX)
    assert page.infoRibbonLayout.horizontalSpacing() == gap
    buttons = [page.infoStages[key]["button"] for key, _share in INFO_STAGE_ORDER]
    for left, right in zip(buttons, buttons[1:]):
        assert right.x() - (left.x() + left.width()) == gap, (
            f"{left.objectName()} and {right.objectName()} sit {right.x() - (left.x() + left.width())} px apart")
    # The cell is the track band, its gap and the rows now - one widget, so its height is the whole band.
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

    # No frame anchors and no connecting line remain; only the per-button dots.
    assert not hasattr(page, "infoRibbonInAnchor") and not hasattr(page, "infoRibbonOutAnchor")
    assert not hasattr(page, "_ribbonTrackLines")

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
    # 5 stages x 1 widget: nothing else is in the grid (no residue from the second band, no orphan track widget).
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
        _assert_name_wrap_contract(page, key)


# --- 4c. the actual card at a narrow splitter: three rows' worth of names, none elided -------------


def test_the_narrow_card_keeps_every_name_whole(language, qapp):
    """At the tightest cards each arrangement allows, no caption elides - and the shares are what keep it so.

    One row of three costs 3 x (82 + 12) = 282 px of usable width (a 306 px card) now that every cell pays for its own
    chevron; the shipped 4+1 at 448 px has ~97 px cells, but a 306 px card gives a 3-column row ~76 px per slot before
    the shares - and "Decompress" needs 86 px. Equal slot weights are what squeeze it into "Decompre…": a reflowed row
    has to keep the design's per-stage shares so the longest name always gets its width. One pixel under the 3-column
    floor the ribbon takes a band, and there the 2-column row is wide enough for the same names.
    """
    for card in (350, 270):
        page = _page(qapp)
        _at(page, qapp, card)
        available = page._ribbon_available_px(page._ribbon_width_px())
        expected = ribbon_columns_for(available, scaled_px(INFO_STAGE_MIN_PX),
                                          scaled_px(INFO_RIBBON_BUTTON_GAP_PX), len(INFO_STAGE_ORDER))
        assert expected == (3 if card >= 350 else 2), (
            f"the fixture cards must land on 3 and 2 stages per row, got {expected} at {card} px")
        assert page._ribbon_columns == expected, (
            f"a {card} px card lays out {page._ribbon_columns} stages per row, not {expected}")
        for key, _share in INFO_STAGE_ORDER:
            needed = _row_width(page, key, NAME_ROW)
            assert needed <= _text_width(page, key), (
                f"{key}'s caption needs {needed} px and its {card} px card gave it {_text_width(page, key)} px")
            _assert_name_wrap_contract(page, key)
    page = _page(qapp)
    _at(page, qapp, 270)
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
    rebuilds_before = page._ribbon_rebuilds
    values_before = {key: _text(page, key, VALUE_ROW) for key, _share in INFO_STAGE_ORDER}

    language.emit_language_changed("ru")
    _settle(qapp)

    assert _bands(page) == bands_before, "the language switch changed which stages share a row"
    assert _arrangement(page) == arrangement_before, "the language switch moved a stage in the grid"
    assert page._ribbon_rebuilds == rebuilds_before, "the language switch rebuilt the grid instead of the text"
    assert [key for key, _share in INFO_STAGE_ORDER] == list(page.infoStages), "the stage order moved"
    assert _text(page, "Interpolate", NAME_ROW) == "Интерполяция"
    assert _text(page, "Upscale", NAME_ROW) == "Увеличение"
    # A parameter is DATA: the switch must not touch a model name or a multiplier (`off` is a catalogue word, so the
    # disabled stages are compared by their state only).
    for key in ("Interpolate", "Denoise", "Upscale"):
        assert _text(page, key, VALUE_ROW) == values_before[key], f"{key}'s parameter was rewritten"
    assert len(page.infoStageRows["Upscale"]) == ROW_COUNT, "the cell carries a third/sub row again"
    assert all("масштаб" not in (_text(page, "Upscale", row)) for row in range(ROW_COUNT)), (
        "the scale text is painted in the cell instead of staying in its hover")

    language.emit_language_changed("en")
    _settle(qapp)
    assert _bands(page) == bands_before and _arrangement(page) == arrangement_before
    assert page._ribbon_rebuilds == rebuilds_before
    assert _text(page, "Interpolate", NAME_ROW) == "Interpolate"


# --- 5b. the cell is ONE control, and its hover is the page's wash on the pointed-at cell --------------------------


def test_a_hover_plates_the_cell_under_the_pointer_only(language, qapp):
    """ONE cell, ONE control: the pointer lands on its region, and the PAGE washes that cell - no neighbour.

    The history is the reason the assertions read the way they do (three user decisions in three weeks):

    * the first cut put four widgets in a cell and lit only the three rows, so the rail and the chevron read as two
      pieces of furniture next to a button;
    * the second cut made the cell ONE `Button` whose regions are the rail, the rows and the chevron, and had the ghost
      variant wash a plate over all three - but a ghost hover on the shared parent washed ALL FIVE cells at once
      ((2026-12-02) );
    * the cell therefore wears RVE's `bare` variant (`toolkit_theme.BARE_VARIANT`, `test_bare_variant.py`), which paints
      no fill in ANY state - and the user's correction of 2026-12-04 (*"нужно у этих 5ти кнопко вернуть ховер"*) is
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
    main = button.region_rect(MAIN_REGION)
    dot_x, dot_y = _dot_point(page, "Interpolate")
    from PySide6.QtCore import QPointF as _QP
    dot_point = _QP(dot_x, dot_y)

    rest = _pixels(page, "Interpolate")
    neighbours = {key: _pixels(page, key) for key, _share in INFO_STAGE_ORDER if key != "Interpolate"}
    assert rest["rows"] != rest["rail"], "the track dot and the plate must be distinguishable at rest"

    # The toolkit's own hover still lands on its region and lights the group - and `bare` moves no pixel by itself.
    for part, point in (("accent", dot_point), ("main", QPointF(main.right() - 6, main.center().y()))):
        assert _hover(page, "Interpolate", point) == part, f"the pointer on the {part} did not land on its region"
        _settle(qapp)
        assert _pixels(page, "Interpolate") == rest, (
            f"the `bare` variant painted a plate from its own hover state (the {part})")
        states = {region: button.region_states(region) for region in (MAIN_REGION, ACCENT_REGION)}
        for region, held in states.items():
            assert any(state.name == "HOVERED" for state in held), (
                f"a hover on the {part} left the {region} region unlit: {sorted(s.name for s in held)}")

    # THE PLATE IS THE PAGE'S: a real Enter on the cell paints the whole cell, and only this one.
    point = QPointF(main.right() - 6, main.center().y())
    QApplication.sendEvent(button, QEnterEvent(point, point, point))
    _settle(qapp)
    lit = _pixels(page, "Interpolate")
    assert lit["rows"] != rest["rows"], (
        f"the pointed-at cell was not washed as one plate: rest {rest['rows']} -> rows {lit['rows']}")
    assert lit["rail"] == rest["rail"], "the track's own colour was repainted as a plate"
    for key, was in neighbours.items():
        assert _pixels(page, key) == was, f"{key} was washed by a pointer that is on Interpolate"

    # Leaving restores the plate exactly - a left cell never keeps the plate.
    QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
    _settle(qapp)
    assert _pixels(page, "Interpolate") == rest, "the pointer left the cell and the plate stayed behind"

    # Every stage is built the same way: the two regions, in the one hover group.
    for key, _share in INFO_STAGE_ORDER:
        widget = page.infoStages[key]["button"]
        assert [region.id for region in widget.regions()] == [MAIN_REGION, ACCENT_REGION]


def test_the_column_arithmetic_reflows_at_the_stated_minimum():
    """The decision is pure arithmetic: 82 px of text per stage, minus the strip padding, the count anchor and gap."""
    stages = len(INFO_STAGE_ORDER)
    cell = INFO_STAGE_MIN_PX
    assert cell == 82

    # The overhead is only the strip's own horizontal padding (8 px each side); there are no frame anchors/labels.
    overhead = 2 * INFO_RIBBON_STRIP_PAD_PX
    assert overhead == 16

    gap = INFO_RIBBON_BUTTON_GAP_PX
    assert gap == 8
    five_cost = stages * cell + (stages - 1) * gap
    three_cost = 3 * cell + 2 * gap

    # The five-wide fixture: five cells at the floor plus the four button gaps fit one row, and one pixel less does not.
    shipped_inner = SHIPPED_PX - overhead
    assert shipped_inner >= five_cost
    assert ribbon_columns_for(shipped_inner, cell, gap, stages) == 5
    assert ribbon_columns_for(five_cost, cell, gap, stages) == 5
    assert ribbon_columns_for(five_cost - 1, cell, gap, stages) == 4

    # The narrowed column: 3 per row (3+2), then 2 under the 3-column floor.
    narrow_inner = NARROW_PX - overhead
    assert ribbon_columns_for(narrow_inner, cell, gap, stages) == 3
    assert ribbon_columns_for(three_cost, cell, gap, stages) == 3
    assert ribbon_columns_for(three_cost - 1, cell, gap, stages) == 2

    # No width resolved yet (the first layout pass) or no room at all: the shipped one-row design, never zero.
    assert ribbon_columns_for(0, cell, gap, stages) == stages
    assert ribbon_columns_for(1, cell, gap, stages) == 1

    # Spans fill a row exactly: the first stage at column 0, the last ending on the ribbon's right edge.
    for count in range(1, stages + 1):
        spans = ribbon_row_spans(count, count)
        assert spans[0][0] == 0
        assert spans[-1][1] == count - 1
        assert all(span[1] >= span[0] for span in spans)
    # A short last band lets its tail stage take the leftover slots (nothing sits flush-left with dead space right).
    assert ribbon_row_spans(2, 3) == ((0, 0), (1, 2))
    assert ribbon_row_spans(1, 5) == ((0, 4),)


# --- 7. the footer facts and per-stage hover (supervisor steer, user 2026-12-01) ------------------


def test_the_card_has_no_footer(language, qapp):
    """The Backend line under the ribbon repeated the Backend control two rows above it (2026-12-02)."""
    page = _page(qapp)
    assert not hasattr(page, "infoFooterValues"), "the footer is gone, not merely empty"
    assert page.infoPipelineCard.isAncestorOf(page.infoFactsCard)
    # The controls themselves are untouched.
    assert page.qualityPresetComboBox.objectName() == "qualityPresetComboBox"
    assert page.qualityPresetComboBox.count() == 2
    assert page.reuseMode.objectName() == "reuseMode"
    assert [page.reuseMode.itemData(i) for i in range(page.reuseMode.count())] == [
        "off", "mean_abs", "coarse", "auto"]


def test_a_hover_states_only_what_the_cell_cannot(language, qapp):
    """Every stage button has a plain-text translated hover (measured 2026-12-27).

    * off stages state `Status: <off>`; enabled model-only stages state `Model: <model>` (capped), or
      `Status: <on>` when no model is present;
    * the shared render settings are not stage facts, and two of them are not even global (the Best/Fast body attaches
      to the upscale object only; the reuse gate is never created while interpolation runs);
    * Interpolate's model and its three switches live on two tabs and are painted nowhere in the ribbon.
    """
    page = _page(qapp)
    for key, _share in INFO_STAGE_ORDER:
        button = page.infoStages[key]["button"]
        tip = button.toolTip()
        assert tip.strip(), f"{key} must always have a non-empty tooltip"
        assert "<" not in tip and ">" not in tip, "the hover text is plain text, not raw markup"
        assert tip.splitlines()[0] == _pack_tr(key, "en"), f"{key}'s hover must start with its translated name"
        assert not any(not line.strip() or ":" not in line for line in tip.splitlines()[1:]), (
            f"{key}'s hover has a blank or unlabelled fact row: {tip!r}")

    # Off stages state their status, not silence.
    for key in ("Decompress", "Deblur"):
        assert page.infoStages[key]["button"].toolTip().splitlines() == [
            _pack_tr(key, "en"),
            f"{_pack_tr('Status', 'en')}: {_pack_tr('off', 'en')}",
        ], f"{key} is off and must state Status: off"

    # Restoration stages carry their capped model.
    assert page.infoStages["Denoise"]["button"].toolTip().splitlines() == [
        _pack_tr("Denoise", "en"),
        f"{_pack_tr('Model', 'en')}: drunet_color.pth",
    ]

    interp = page.infoStages["Interpolate"]["button"].toolTip().splitlines()
    assert interp[0] == _pack_tr("Interpolate", "en")
    assert interp[1:] == [
        f"{_pack_tr('Model', 'en')}: rife-v4.26",
        f"{_pack_tr('SloMo mode', 'en')}: {_pack_tr('on', 'en')}",
        f"{_pack_tr('Ensemble', 'en')}: {_pack_tr('on', 'en')}",
        f"{_pack_tr('Dynamic scaled flow', 'en')}: {_pack_tr('off', 'en')}",
    ]

    upscale = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert upscale[0] == _pack_tr("Upscale", "en")
    assert upscale[1] == f"{_pack_tr('Model', 'en')}: 2x-Custom-Anime(1).pth"
    assert upscale[2] == f"{_pack_tr('Native scale', 'en')}: \u00d72"
    # requested == native, so the cell's `scale x2` is not repeated
    assert not any(line.startswith(f"{_pack_tr('Scale', 'en')}:") for line in upscale)
    assert (f"{_pack_tr('Quality Preset', 'en')}: {_pack_tr('Fast', 'en')} \u00b7 "
            f"{_pack_tr('int8 body', 'en')}") in upscale
    assert f"{_pack_tr('Reuse', 'en')}: {_pack_tr('by cel', 'en')}" in upscale
    # The stage-shared settings never reach a stage that does not read them.
    joined = "\n".join(upscale)
    assert _pack_tr("Backend", "en") not in joined
    assert interp and _pack_tr("Reuse", "en") not in "\n".join(interp)


def test_an_upscale_scale_row_appears_only_when_it_departs_from_native(language, qapp):
    """A known 4x model asked for x2 states Scale: x2 alongside Native scale: x4 (the cell paints only the model).

    The other case is the unknown-native custom model, pinned by
    `test_upscale_hover_states_the_selected_model_with_or_without_a_native_scale` and the custom-model hover tests.
    """
    page = _page(qapp)
    page.set_pipeline(PipelineFacts(
        stages=(PipelineStage("Upscale", True, "4xNomos8k_span_otf_medium", 2, 4),),
        backend="tensorrt", preset="best", reuse=False))
    _settle(qapp)
    lines = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert f"{_pack_tr('Scale', 'en')}: \u00d72" in lines
    assert f"{_pack_tr('Model', 'en')}: 4xNomos8k_span_otf_medium" in lines
    assert f"{_pack_tr('Native scale', 'en')}: \u00d74" in lines
    assert f"{_pack_tr('Reuse', 'en')}: {_pack_tr('off', 'en')}" in lines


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
    assert model_line.startswith(f"{_pack_tr('Model', 'en')}: ")
    painted = model_line.split(": ", 1)[1]
    assert len(painted) <= INFO_STAGE_TOOLTIP_MODEL_CHARS, "the MODEL is capped, the label is not"
    assert painted == model[:INFO_STAGE_TOOLTIP_MODEL_CHARS - 1] + "\u2026"
    # The cell paints the multiplier only - the model is a hover fact, so the caption never carries the long name.
    assert _text(page, "Interpolate", VALUE_ROW) == "\u00d72"
    assert model not in _text(page, "Interpolate", VALUE_ROW)


@pytest.mark.parametrize("lang", ("en", "ru"))
def test_upscale_hover_states_the_selected_model_with_or_without_a_native_scale(language, qapp, lang):
    """The Upscale tooltip names the selected model (capped), and states the native factor under its own label."""
    model = "a-very-long-upscale-model-filename-that-goes-on-and-on-" * 2 + ".pth"
    page = _page(qapp)
    language.emit_language_changed(lang)
    # A custom model with no native factor: the model row is present, no Native scale row, and the requested Scale
    # row carries the factor that the cell no longer paints.
    page.set_pipeline(PipelineFacts(stages=(PipelineStage("Upscale", True, model, 2, None),), backend="tensorrt"))
    _settle(qapp)
    lines = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert lines[0] == _pack_tr("Upscale", lang)
    assert lines[1] == f"{_pack_tr('Model', lang)}: {GeneralSettingsPage._capped(model)}"
    assert model not in "\n".join(lines)
    assert not any(line.startswith(f"{_pack_tr('Native scale', lang)}: ") for line in lines[1:])
    assert f"{_pack_tr('Scale', lang)}: \u00d72" in lines[1:]
    # With a native factor: the model row stays, the native factor gets its own labelled row.
    page.set_pipeline(PipelineFacts(stages=(PipelineStage("Upscale", True, model, 2, 2),), backend="tensorrt"))
    _settle(qapp)
    lines = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert lines[1] == f"{_pack_tr('Model', lang)}: {GeneralSettingsPage._capped(model)}"
    assert f"{_pack_tr('Native scale', lang)}: \u00d72" in lines[1:]
    assert not any(line.startswith(f"{_pack_tr('Scale', lang)}: ") for line in lines[1:])
    # No model at all: the Model row and Native scale are omitted, the requested Scale row and the other facts stay.
    page.set_pipeline(PipelineFacts(stages=(PipelineStage("Upscale", True, "", 2, None),), backend="tensorrt"))
    _settle(qapp)
    lines = page.infoStages["Upscale"]["button"].toolTip().splitlines()
    assert lines[0] == _pack_tr("Upscale", lang)
    assert not any(line.startswith(f"{_pack_tr('Model', lang)}: ") for line in lines[1:])
    assert f"{_pack_tr('Scale', lang)}: \u00d72" in lines[1:]
    assert any(line.startswith(f"{_pack_tr('Reuse', lang)}: ") for line in lines[1:])


def test_stage_hover_follows_the_language_switch(language, qapp):
    """The hover text is catalogue-backed: a switch re-states the words, never the model or the numbers."""
    page = _page(qapp)
    before = {key: page.infoStages[key]["button"].toolTip() for key, _share in INFO_STAGE_ORDER}
    assert before["Deblur"].splitlines() == [
        _pack_tr("Deblur", "en"),
        f"{_pack_tr('Status', 'en')}: {_pack_tr('off', 'en')}",
    ], "an off stage states Status: off in English"

    language.emit_language_changed("ru")
    _settle(qapp)
    after = {key: page.infoStages[key]["button"].toolTip() for key, _share in INFO_STAGE_ORDER}
    assert after != before
    for key, _share in INFO_STAGE_ORDER:
        assert after[key].strip() and after[key] != before[key], f"{key}'s hover did not follow the language switch"
        assert after[key].splitlines()[0] == _pack_tr(key, "ru"), f"{key}'s Russian stage name is missing"
    assert after["Deblur"].splitlines() == [
        _pack_tr("Deblur", "ru"),
        f"{_pack_tr('Status', 'ru')}: {_pack_tr('off', 'ru')}",
    ], "an off stage states Status: выкл in Russian"
    assert f"{_pack_tr('Model', 'ru')}: drunet_color.pth" in after["Denoise"]
    upscale = after["Upscale"].splitlines()
    assert upscale[0] == _pack_tr("Upscale", "ru")
    assert f"{_pack_tr('Model', 'ru')}: 2x-Custom-Anime(1).pth" in upscale
    assert f"{_pack_tr('Native scale', 'ru')}: \u00d72" in upscale
    assert (f"{_pack_tr('Quality Preset', 'ru')}: {_pack_tr('Fast', 'ru')} \u00b7 "
            f"{_pack_tr('int8 body', 'ru')}") in upscale
    assert f"{_pack_tr('Reuse', 'ru')}: {_pack_tr('by cel', 'ru')}" in upscale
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
        assert len(page.infoStageRows["Interpolate"]) == ROW_COUNT, "the cell carries a third/sub row again"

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
    """The accent region carries the stage's fixed accent when on, the neutral track token when off; the off ring
    follows a theme switch, while the track token stays distinct from the hover wash.
    """
    from PySide6.QtGui import QColor

    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.pages.general_settings import INFO_STAGE_TILE_IDS, STAGE_ACCENTS

    theme = ThemeManager.get_instance()
    track_before = theme.try_get_color(INFO_STAGE_TRACK_TOKEN)
    hover_token = theme.try_get_color("list_item.background.hover")
    page = _page(qapp)

    def accent(key: str):
        return page.infoStages[key]["button"].region(ACCENT_REGION).override_bg_color

    try:
        assert track_before is not None and hover_token is not None
        assert track_before.name() != hover_token.name(), (
            "the track token collapsed onto the hover wash")
        assert accent("Interpolate") == QColor(STAGE_ACCENTS[INFO_STAGE_TILE_IDS["Interpolate"]]), (
            "an enabled stage's accent region is not its stage accent")
        assert accent("Deblur") == track_before, "an off stage's ring is not the track token"
        theme.set_color(INFO_STAGE_TRACK_TOKEN, QColor("#0000ff"))
        _settle(qapp)
        assert accent("Interpolate") == QColor(STAGE_ACCENTS[INFO_STAGE_TILE_IDS["Interpolate"]]), (
            "the enabled accent changed its stage accent across a theme switch")
        assert accent("Deblur").name() == "#0000ff", "the off ring kept a stale colour across a theme switch"
    finally:
        if track_before is not None:
            theme.set_color(INFO_STAGE_TRACK_TOKEN, track_before)
        _settle(qapp)


# --- 9. Russian captions wrap; the two-line caption slot keeps every cell aligned -------------------


@pytest.mark.parametrize("width", [667, 448, 350, 270])
def test_russian_captions_wrap_into_two_reserved_lines_at_every_card_width(language, qapp, width):
    """Every Russian stage caption wraps instead of eliding, and all five cells keep one height and value baseline.

    The caption slot is always two line boxes tall (`INFO_STAGE_NAME_RESERVE_LINES`), so a caption that fits on one
    line leaves its second line blank while `Шумоподавление` and `Устранение размытия` use it when their cell is
    narrower than the full word. Because `_stage_rows_height` reserves the same boxes for every cell, the value rows
    paint at the same y whether a name wraps or not.
    """
    from PySide6.QtGui import QFontMetrics

    from sli_ui_toolkit.managers import ui_font
    from src.ui.pages.general_settings import (
        INFO_STAGE_FONT_PX,
        INFO_STAGE_NAME_RESERVE_LINES,
        INFO_TRACK_GAP_PX,
        MONO_ROLE,
        stage_track_height_px,
        stage_underline_band_height_px,
    )

    page = _page(qapp)
    language.emit_language_changed("ru")
    _settle(qapp)
    page.set_pipeline(PipelineFacts(
        stages=(
            PipelineStage("Interpolate", True, "", 2),
            PipelineStage("Decompress", True),
            PipelineStage("Denoise", True),
            PipelineStage("Deblur", True),
            PipelineStage("Upscale", True, "2x_ModernSpanimationV1.pth", 2),
        ),
        backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    ))
    _at(page, qapp, width)

    cell_height = page._stage_cell_height()
    rows_height = page._stage_rows_height()
    name_line = QFontMetrics(ui_font(pixel_size=INFO_STAGE_FONT_PX)).lineSpacing()
    mono_line = QFontMetrics(ui_font(pixel_size=INFO_STAGE_FONT_PX, family=MONO_ROLE)).lineSpacing()
    assert rows_height == INFO_STAGE_NAME_RESERVE_LINES * name_line + mono_line + RowsContent.row_gap
    assert cell_height == (stage_track_height_px() + max(0, scaled_px(INFO_TRACK_GAP_PX))
                           + rows_height + stage_underline_band_height_px())

    value_ys = []
    wrapped_long = []
    for key, _share in INFO_STAGE_ORDER:
        spec = page.infoStageRows[key][NAME_ROW]
        assert spec.text == _pack_tr(key, "ru"), f"{key}'s name row is not the Russian catalogue text"
        _assert_name_wrap_contract(page, key)
        assert _name_lines(page, key) <= INFO_STAGE_NAME_RESERVE_LINES
        assert _name_lines(page, key, reserve=False) <= INFO_STAGE_NAME_RESERVE_LINES

        button = page.infoStages[key]["button"]
        assert button.height() == cell_height, f"{key}'s cell does not use the one reserved height"
        assert button.region_rect(MAIN_REGION).height() == rows_height
        value_ys.append(_value_row_y(page, key))

        if key in ("Denoise", "Deblur"):
            font = _row_font(spec)
            full_width = QFontMetrics(font).horizontalAdvance(spec.text)
            room = int(_text_width(page, key))
            natural = wrapped_line_count(font, spec.text, room, wrap_anywhere=True)
            # Check the reserved row layout agrees with the natural wrap count whenever the cell is narrower.
            if room < full_width:
                assert natural == 2, (
                    f"{key}'s {spec.text} is wider than its cell ({full_width} > {room}) but did not wrap to 2 lines")
                assert RowsContent(rows=[spec], compact=True).measure_height(room) == 2 * name_line
                wrapped_long.append(key)
            else:
                assert natural == 1

    assert len(set(value_ys)) == 1, f"the value rows are not aligned across the five cells: {value_ys}"
    # At the shipped 448 px card, both long Russian captions actually use the second line.
    if width == 448:
        assert set(wrapped_long) == {"Denoise", "Deblur"}, (
            f"the long Russian captions did not both wrap at 448 px: {wrapped_long}")


def test_english_captions_use_one_line_of_the_same_reserved_height(language, qapp):
    """Short English names still need one natural line, yet every cell reserves the same two-line slot."""
    page = _page(qapp)
    _at(page, qapp, SHIPPED_PX)
    english_height = page._stage_cell_height()
    english_ys = []
    for key, _share in INFO_STAGE_ORDER:
        spec = page.infoStageRows[key][NAME_ROW]
        assert spec.text == _pack_tr(key, "en")
        _assert_name_wrap_contract(page, key)
        assert _name_lines(page, key, reserve=False) == 1, f"{key}'s English name needs more than one natural line"
        assert page.infoStages[key]["button"].height() == english_height
        english_ys.append(_value_row_y(page, key))
    assert len(set(english_ys)) == 1, f"the value rows are not aligned in English: {english_ys}"

    language.emit_language_changed("ru")
    _settle(qapp)
    russian_natural = _natural_name_lines(page)
    if max(russian_natural.values()) <= INFO_STAGE_NAME_RESERVE_LINES:
        assert page._stage_cell_height() == english_height, "the Russian captions changed the shared cell height"
        for key, _share in INFO_STAGE_ORDER:
            assert page.infoStages[key]["button"].height() == english_height
            assert _value_row_y(page, key) == english_ys[0], f"{key}'s value row moved on the language switch"
    else:
        # Narrower host metrics (measured on Windows at 560 px: a Russian caption needs 3 natural lines) grow the
        # shared reservation for all five cells. The contract is unchanged - one shared reserve, no clipping, all
        # value rows aligned - and the height follows that shared reserve rather than the Linux 2-line metric.
        _assert_caption_fit(page, qapp)
        shared_reserve = max(INFO_STAGE_NAME_RESERVE_LINES, max(russian_natural.values()))
        assert page._stage_cell_height() == _reserved_layout_height(page, shared_reserve)
        assert page._stage_cell_height() > english_height, (
            "a >2-line Russian caption kept the two-line English height")


# --- 10. dynamic caption capacity: >2 natural lines get the height they need ------------------------


@pytest.fixture()
def scale_state(qapp):
    """Restore the toolkit's UiScale factor after a parametrized factor case."""
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    try:
        yield scale
    finally:
        scale.set_factor(before)


def _caption_page(qapp, factor: float, width: int, language: str = "ru") -> GeneralSettingsPage:
    """A Russian (or English) page settled at ``factor`` with its ribbon card at ``width``."""
    from sli_ui_toolkit.managers import UiScale

    page = _page(qapp)
    UiScale.get_instance().set_factor(factor)
    _settle(qapp)
    i18n.emit_language_changed(language)
    _settle(qapp)
    _at(page, qapp, width)
    return page


def _reserved_layout_height(page, reserve_lines: int) -> int:
    """The cell height when every name reserves ``reserve_lines`` line boxes, from the toolkit's arithmetic."""
    from PySide6.QtGui import QFontMetrics

    from sli_ui_toolkit.managers import ui_font
    from src.ui.pages.general_settings import (
        INFO_STAGE_FONT_PX,
        INFO_TRACK_GAP_PX,
        MONO_ROLE,
        stage_track_height_px,
        stage_underline_band_height_px,
    )

    name_line = QFontMetrics(ui_font(pixel_size=INFO_STAGE_FONT_PX)).lineSpacing()
    mono_line = QFontMetrics(ui_font(pixel_size=INFO_STAGE_FONT_PX, family=MONO_ROLE)).lineSpacing()
    rows_height = reserve_lines * name_line + mono_line + RowsContent.row_gap
    return (stage_track_height_px() + max(0, scaled_px(INFO_TRACK_GAP_PX))
            + rows_height + stage_underline_band_height_px())


def _two_line_baseline(page) -> int:
    """The cell height when every name fits the two reserved line boxes, from the toolkit's own arithmetic."""
    from src.ui.pages.general_settings import INFO_STAGE_NAME_RESERVE_LINES

    return _reserved_layout_height(page, INFO_STAGE_NAME_RESERVE_LINES)


def _assert_caption_fit(page, qapp, *, expect_three_line: bool = False) -> list[int]:
    """The full caption-fit contract at the page's current width, factor and language.

    Returns the natural line count of each stage's name, so a caller can tell whether this case actually exercised
    a >2-line caption.

    Every name row reserves the SAME shared maximum (at least two lines), so `RowsContent._row_layout` gives all
    five stages the same name height and therefore one value baseline - no clipping and no misalignment.
    """
    from src.ui.pages.general_settings import (
        INFO_TRACK_GAP_PX,
        stage_track_height_px,
        stage_underline_band_height_px,
    )

    height = page._stage_cell_height()
    value_ys = []
    natural_lines = []
    for key, _share in INFO_STAGE_ORDER:
        _assert_name_wrap_contract(page, key)
        spec, value_spec = page.infoStageRows[key]
        assert len(page.infoStageRows[key]) == ROW_COUNT, f"{key}'s cell carries a third/sub row again"
        assert value_spec.elide is True, f"{key}'s value row must stay single-line"
        main = page.infoStages[key]["button"].region_rect(MAIN_REGION).toAlignedRect()
        natural = wrapped_line_count(
            _row_font(spec), spec.text or "", main.width(),
            wrap_anywhere=spec.wrap_anywhere, reserve_lines=0,
        )
        natural_lines.append(natural)
        assert natural <= _name_capacity(page, key), (
            f"{key}'s name needs {natural} lines at {main.width()} px, its cell holds "
            f"{_name_capacity(page, key)}")
        rowlist = list(RowsContent(rows=page.infoStageRows[key], compact=True)._row_layout(main, main.height()))
        assert [row for row, _y, _h in rowlist] == page.infoStageRows[key]
        for row, y, h in rowlist:
            assert y >= main.y() and y + h <= main.y() + main.height(), (
                f"{key}'s {row.text!r} paints outside its main rect: {y}..{y + h} vs {main.y()}.."
                f"{main.y() + main.height()}")
            assert y + h <= page.infoStages[key]["button"].height(), (
                f"{key}'s {row.text!r} paints below its button")
        assert page.infoStages[key]["button"].height() == height, f"{key}'s button height differs"
        assert main.height() == (height - stage_track_height_px() - max(0, scaled_px(INFO_TRACK_GAP_PX))
                                 - stage_underline_band_height_px())
        value_ys.append((natural, rowlist[VALUE_ROW][1]))

    if expect_three_line:
        assert max(natural_lines) >= 3, "this case did not reach a 3-line caption"
        assert height > _two_line_baseline(page), (
            f"the shared cell height {height} did not grow past the 2-line baseline {_two_line_baseline(page)}")
    assert len({y for _n, y in value_ys}) == 1, (
        f"the value rows are not aligned across the five cells: {value_ys}")
    # The reflow's column decision is unchanged by the height work.
    from src.ui.pages.general_settings import ribbon_columns_for
    assert page._ribbon_columns == ribbon_columns_for(
        page._ribbon_available_px(), scaled_px(INFO_STAGE_MIN_PX),
        scaled_px(INFO_RIBBON_BUTTON_GAP_PX), len(INFO_STAGE_ORDER))
    return natural_lines


_CAPTION_WIDTHS = (220, 270, 320, 350, 372, 392, 412, 420, 448, 460, 480, 500, 516, 560, 667, 700)


@pytest.mark.parametrize("factor", [1.0, 1.25, 1.5])
@pytest.mark.parametrize("width", _CAPTION_WIDTHS)
def test_captions_fit_their_real_cell_height_at_every_width_and_factor(
        language, qapp, scale_state, factor, width):
    """A Russian caption that needs 3 natural lines grows ALL five cells; nothing clips at any width or factor.

    Red before: `_stage_rows_height` measured one stage's rows at a fabricated 10_000 px width, so every cell was
    pinned to the two reserved line boxes and a 3-line "Устранение размытия" painted its value row past the
    button's bottom (value y=76 vs 58 at factor 1.0).
    """
    page = _caption_page(qapp, factor, width)
    _assert_caption_fit(page, qapp, expect_three_line=False)


@pytest.mark.parametrize("factor,width", [
    (1.0, 372), (1.0, 392), (1.0, 412), (1.0, 460), (1.0, 480), (1.0, 500), (1.0, 516),
    (1.25, 460), (1.25, 480), (1.25, 500),
    (1.5, 560), (1.5, 692), (1.5, 700),
])
def test_three_line_caption_bands_grow_the_shared_cell_height(
        language, qapp, scale_state, factor, width):
    """At the bands where Deblur's Russian caption needs 3+ lines, the shared height exceeds the 2-line baseline."""
    page = _caption_page(qapp, factor, width)
    natural = _assert_caption_fit(page, qapp, expect_three_line=True)
    assert [key for key, _ in INFO_STAGE_ORDER][natural.index(max(natural))] == "Deblur"


def test_a_same_column_resize_updates_the_height_without_rebuilding_the_grid(language, qapp, scale_state):
    """A width change inside one column count re-measures the shared height; the grid is not rebuilt per pixel.

    Red before: `_reflow_ribbon` returned as soon as `(columns, minimum, gap)` matched, so narrowing within one
    column band kept the 2-line height while Deblur's caption needed 3 lines, and widening back left the taller
    height behind.
    """
    page = _caption_page(qapp, 1.0, 700)
    assert page._stage_cell_height() == _two_line_baseline(page)
    _at(page, qapp, 372)
    assert max(_natural_name_lines(page).values()) >= 3, "the narrow starting width did not reach a 3-line caption"
    columns = page._ribbon_columns
    rebuilds = page._ribbon_rebuilds

    # Find the widest width in this SAME column band where the captions fit two lines.
    two_line_width = None
    for width in range(372, 701):
        _at(page, qapp, width)
        if page._ribbon_columns != columns:
            break
        assert page._ribbon_rebuilds == rebuilds, "a same-column resize rebuilt the grid"
        _assert_caption_fit(page, qapp)
        if max(_natural_name_lines(page).values()) <= 2:
            two_line_width = width
            break
    assert two_line_width is not None, "no 2-line width found in the same column band"
    assert page._stage_cell_height() == _two_line_baseline(page)

    # Per-pixel narrowing back into the 3-line band: height grows without a grid rebuild, then shrinks on return.
    saw_three_line = False
    for width in range(two_line_width, 371, -1):
        _at(page, qapp, width)
        assert page._ribbon_columns == columns, "the column count moved - this is no longer a same-column resize"
        assert page._ribbon_rebuilds == rebuilds, "a per-pixel resize rebuilt the grid"
        _assert_caption_fit(page, qapp)
        if max(_natural_name_lines(page).values()) >= 3:
            saw_three_line = True
            assert page._stage_cell_height() > _two_line_baseline(page)
        else:
            assert page._stage_cell_height() == _two_line_baseline(page)
    assert saw_three_line, "the same-column sweep did not reach a 3-line caption"

    _at(page, qapp, two_line_width)
    assert page._ribbon_rebuilds == rebuilds
    assert page._stage_cell_height() == _two_line_baseline(page)
    _assert_caption_fit(page, qapp)


def test_language_factor_and_pipeline_changes_remeasure_the_shared_height(language, qapp, scale_state):
    """Every input that can change a caption's wrap (language, factor, pipeline) restates the cell height."""
    page = _caption_page(qapp, 1.0, 372, language="en")
    assert page._stage_cell_height() == _two_line_baseline(page)
    _assert_caption_fit(page, qapp)

    language.emit_language_changed("ru")
    _settle(qapp)
    assert page._stage_cell_height() > _two_line_baseline(page), "the Russian switch kept the English height"
    _assert_caption_fit(page, qapp, expect_three_line=True)

    # A scale change re-resolves fonts and design numbers; the caption must still fit its real cell.
    from sli_ui_toolkit.managers import UiScale
    UiScale.get_instance().set_factor(1.25)
    _settle(qapp)
    _at(page, qapp, 460)
    _assert_caption_fit(page, qapp, expect_three_line=True)

    # set_pipeline restates the rows from facts: no clipping, one shared height.
    page.set_pipeline(None)
    _settle(qapp)
    _assert_caption_fit(page, qapp)
    page.set_pipeline(CONFIGURED)
    _settle(qapp)
    _assert_caption_fit(page, qapp)

    language.emit_language_changed("en")
    _settle(qapp)
    assert page._stage_cell_height() == _two_line_baseline(page), "switching back to English kept the taller height"
    _assert_caption_fit(page, qapp)


# --- 11. every stage has a hover, and the underline has breathing room (measured 2026-12-27) ---------


@pytest.mark.parametrize("lang", ("en", "ru"))
def test_every_stage_button_has_a_translated_tooltip_in_mixed_and_all_off_plans(language, qapp, lang):
    """All five buttons state their name and at least one `Label: value` row in every plan and language."""
    page = _page(qapp)
    for plan in (CONFIGURED,
                 PipelineFacts(stages=tuple(PipelineStage(key, False) for key, _ in INFO_STAGE_ORDER))):
        page.set_pipeline(plan)
        language.emit_language_changed(lang)
        _settle(qapp)
        for key, _share in INFO_STAGE_ORDER:
            tip = page.infoStages[key]["button"].toolTip()
            lines = tip.splitlines()
            assert tip.strip(), f"{key} has no tooltip in {lang}"
            assert lines[0] == _pack_tr(key, lang), f"{key}'s first line is not its translated name in {lang}"
            assert lines[1:], f"{key} has no fact row in {lang}"
            assert all(line.strip() and ": " in line for line in lines[1:]), (
                f"{key} has a blank or unlabelled fact row: {tip!r}")
            assert "<" not in tip and ">" not in tip, "the hover text must be plain text"
            stage = next((s for s in plan.stages if s.key == key), PipelineStage(key))
            if not stage.enabled:
                assert lines[1] == f"{_pack_tr('Status', lang)}: {_pack_tr('off', lang)}"
            elif key in ("Decompress", "Denoise", "Deblur"):
                expected = (f"{_pack_tr('Model', lang)}: {GeneralSettingsPage._capped(stage.model)}"
                            if stage.model else
                            f"{_pack_tr('Status', lang)}: {_pack_tr('on', lang)}")
                assert lines[1:2] == [expected]
            elif key == "Interpolate":
                assert lines[1] == f"{_pack_tr('Model', lang)}: {GeneralSettingsPage._capped(stage.model)}"
            elif key == "Upscale":
                if stage.model:
                    assert lines[1] == f"{_pack_tr('Model', lang)}: {GeneralSettingsPage._capped(stage.model)}"
                else:
                    assert not any(line.startswith(f"{_pack_tr('Model', lang)}: ") for line in lines[1:])
                expected_native = f"{_pack_tr('Native scale', lang)}: \u00d7{stage.native}"
                assert (expected_native in lines[1:]) == (stage.native is not None)
                assert (f"{_pack_tr('Scale', lang)}: \u00d7{stage.factor}" in lines[1:]) == (
                    stage.factor is not None and (stage.native is None or stage.factor != stage.native))
                expected_reuse = ("by cel" if plan.reuse and plan.by_cel else "on" if plan.reuse else "off")
                assert lines[-1] == f"{_pack_tr('Reuse', lang)}: {_pack_tr(expected_reuse, lang)}"


def test_the_active_underline_has_a_gap_above_it_and_padding_below(language, qapp, scale_state):
    """The underline sits in a reserved band below the rows, not flush with the text or the cell bottom."""
    from sli_ui_toolkit.managers import UiScale

    for factor in (1.0, 1.25, 1.5):
        UiScale.get_instance().set_factor(factor)
        page = _caption_page(qapp, factor, SHIPPED_PX, language="ru")
        gap = max(0, scaled_px(INFO_TRACK_UNDERLINE_GAP_PX))
        bar_h = max(1, scaled_px(INFO_TRACK_UNDERLINE_PX))
        bottom_pad = max(0, scaled_px(INFO_TRACK_UNDERLINE_BOTTOM_PAD_PX))
        assert stage_underline_band_height_px() == gap + bar_h + bottom_pad
        for key, _share in INFO_STAGE_ORDER:
            button = page.infoStages[key]["button"]
            main = button.region_rect(MAIN_REGION)
            underline = stage_underline_rect(QRectF(0, 0, button.width(), button.height()))
            # Rows end above the underline, the gap separates them, and the bar clears the cell bottom.
            assert button.height() - main.bottom() == gap + bar_h + bottom_pad
            assert underline.top() - main.bottom() == gap
            assert underline.height() == bar_h
            assert button.height() - underline.bottom() == bottom_pad
            path = stage_accent_path(True)(QRectF(0, 0, button.width(), button.height()))
            assert path.contains(QPointF(underline.center().x(), underline.center().y())), (
                "the active path must carry the underline at its reserved position")
            assert path.boundingRect().bottom() <= button.height() - bottom_pad + 0.01
            assert path.boundingRect().top() < main.top(), "the track dot must stay above the rows"
            # The rows still fit inside main, above the reserved band.
            rowlist = list(RowsContent(rows=page.infoStageRows[key], compact=True)
                           ._row_layout(main.toAlignedRect(), main.toAlignedRect().height()))
            assert rowlist and all(y + h <= main.bottom() + 0.01 for _r, y, h in rowlist)



# --- 12. two rows only: the scale line lives in the hover, and the value row has no bottom band --


def test_cells_have_only_name_and_value_rows_with_the_value_centered(language, qapp):
    """Each stage cell carries the name row and the value/model row only, filling the text area evenly.

    The third `sub` row (scale text) is gone from the painted cell: the cell height is the two-row measurement (no
    reserved band under the value row), all five value rows share one baseline, and the requested scale stays in the
    Upscale hover tooltip where `_stage_tooltip` already states Native scale / Scale.
    """
    page = _page(qapp)
    page.set_pipeline(PipelineFacts(
        stages=(
            PipelineStage("Interpolate", True, "", 2),
            PipelineStage("Decompress", False),
            PipelineStage("Denoise", True, "drunet_color.pth"),
            PipelineStage("Deblur", False),
            PipelineStage("Upscale", True, "2x-Custom-Anime(1).pth", 2, 4),
        ),
        backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    ))
    _settle(qapp)

    value_rows = []
    for key, _share in INFO_STAGE_ORDER:
        rows = page.infoStageRows[key]
        assert len(rows) == ROW_COUNT, f"{key}'s cell still carries a third/sub row: {[r.text for r in rows]}"
        button = page.infoStages[key]["button"]
        main = button.region_rect(MAIN_REGION).toAlignedRect()
        measure = RowsContent(rows=rows, compact=True).measure_height(main.width())
        rowlist = list(RowsContent(rows=rows, compact=True)._row_layout(main, main.height()))
        assert [row for row, _y, _h in rowlist] == rows
        # The two-row block fills the cell's text area exactly: no leftover band under the value row, and no
        # taller box that pins it to the top.
        assert main.height() == measure, (
            f"{key}'s text area is {main.height()} px for a {measure} px two-row block")
        top_gap = rowlist[NAME_ROW][1] - main.top()
        value_y, value_h = rowlist[VALUE_ROW][1], rowlist[VALUE_ROW][2]
        bottom_gap = (main.bottom() + 1) - (value_y + value_h)
        assert top_gap == bottom_gap == 0, (
            f"{key}'s value row leaves a {top_gap} px top / {bottom_gap} px bottom band in its text area")
        assert rows[VALUE_ROW].text not in ("scale ×2", "scale ×4", "масштаб ×2"), (
            f"{key}'s value row still paints the scale sub line")
        value_rows.append((value_y, value_h))

    assert len(set(value_rows)) == 1, f"the five value rows are not aligned: {value_rows}"
    upscale_tip = page.infoStages["Upscale"]["button"].toolTip()
    assert f"{_pack_tr('Native scale', 'en')}: ×4" in upscale_tip
    assert f"{_pack_tr('Scale', 'en')}: ×2" in upscale_tip
