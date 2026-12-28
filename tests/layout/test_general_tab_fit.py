"""The General tab fits its column: no field is clipped at the column's edge, and a page return does not widen it.

User report, 2026-11-24: with a clip loaded and upscaling enabled, going to Settings and back to Inference broke the
middle of the layout - the path field, the model combos and the queue button were cut at the column's edge.

Two independent causes, both measured on this tree:

* **the row cap fed on its own output** (`src/ui/layout/combo_policy.py`). A `Maximum` combo is clamped into its row's
  minimum hint, and the cap was computed from that row's width: enabling upscale makes the vertical scrollbar appear,
  the viewport drops 478 -> 470, the row keeps its 438 px from the pre-scrollbar pass (content 478 against a 470
  viewport), and each return from Settings re-laid the row at a wider transient that the cap took as a new floor
  (438 -> 446, content 478 -> 486). Measured with the real window: `contentMin` 478 -> 486 after one return;
* **`outputFileText` carried the Designer's `MinimumExpanding`** - a policy without `ShrinkFlag`, so `qSmartMinSize`
  takes `sizeHint` (the field's TEXT width) as the row's MINIMUM. A normal output path (464 px of text) made the
  content 486 px wide. The input field next door is `Expanding` and never did this.

The pin is the invariant rather than a number per widget: **the scroll content's minimum width never exceeds the
viewport it is shown in**, before and after a page return, with the upscale section open and a long path in the field.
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

#: The page the user ships at 1.0: a 500 px column in the design window.
WINDOW = (1163, 900)

#: A path as long as the app's own auto-generated one - the string that used to set the pane's minimum width.
LONG_OUTPUT_PATH = "/workspace/clip_1440_20s_2x_general_model(1).pth_24.0fps_2880x2160_(6).mkv"

#: A long Russian catalogue-style upscale model name: longer than the 20-character reservation.
LONG_MODEL = "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"

#: The stack the nav pages live in, in `PAGE_NAMES` order (`src/ui/pages/handles.py`).
PAGES = ("home", "more", "proc", "settings", "download")


@pytest.fixture()
def shell(qapp):
    """The real shell at 1.0 in the design window, on the process page, with the General tab's upscale section OPEN.

    The section is opened directly: in the app it is `updateVideoGUIGetails` that shows it once a clip has an upscale
    model, and that path needs a probed video (ffmpeg/torch) that this suite deliberately does not load. What the
    geometry sees is the same widget state.
    """
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    factor_before, language_before = scale.factor(), i18n.current_language()
    scale.set_factor(1.0)
    i18n.configure_i18n("ru")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)

    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(*WINDOW)
    window.show()
    _settle(qapp)
    window.resize(*WINDOW)
    _settle(qapp)

    page = shell.procPage_page
    _show_page(window, "proc")
    page.generalSettings_page.generalUpscaleContainer.setVisible(True)
    _settle(qapp)
    try:
        yield shell, window, page
    finally:
        window.close()
        scale.set_factor(factor_before)
        i18n.configure_i18n(language_before)


def _settle(qapp, turns: int = 12) -> None:
    for _ in range(turns):
        qapp.processEvents()


def _show_page(window, name: str) -> None:
    from PySide6.QtWidgets import QStackedWidget

    stack = window.findChild(QStackedWidget, "stackedWidget")
    assert stack is not None, "the nav page stack is missing"
    stack.setCurrentIndex(PAGES.index(name))


def _content(page, window):
    """`(viewport width, content)` of the General tab's own scroll surface."""
    from PySide6.QtWidgets import QWidget

    viewport = page.generalSettings_page.scrollArea_4.viewport()
    content = window.findChild(QWidget, "scrollAreaWidgetContents_4")
    assert content is not None, "the General tab's scroll content is missing"
    return viewport.width(), content


def test_the_general_tab_never_asks_for_more_width_than_its_pane(shell, qapp):
    """Upscale open + a long output path: the content must fit the viewport, and a page return must not widen it."""
    window, page = shell[1], shell[2]
    page.generalSettings_page.outputFileText.setText(LONG_OUTPUT_PATH)
    _settle(qapp)

    viewport, content = _content(page, window)
    assert content.minimumSizeHint().width() <= viewport, (
        f"the General tab asks for {content.minimumSizeHint().width()} px inside a {viewport} px viewport - every "
        "field is clipped at the column's edge")
    assert content.width() <= viewport

    first = content.minimumSizeHint().width()
    for visit in (1, 2):
        _show_page(window, "settings")
        _settle(qapp)
        _show_page(window, "proc")
        _settle(qapp)
        viewport, content = _content(page, window)
        assert content.minimumSizeHint().width() == first, (
            f"return #{visit} grew the General tab's demand {first} -> {content.minimumSizeHint().width()} px "
            "(the row cap fed on its own output)")
        assert content.width() <= viewport


def test_the_cap_follows_the_pane_not_the_row_it_sizes(shell, qapp):
    """A row laid out wider than its pane must not hand the combo that width: the row is the cap's own output.

    The page-level test above needs the app's own video path to reproduce the wider transient; this stand states the
    mechanism directly. A row stretched 60 px past its viewport (what the pre-scrollbar pass did in the live window)
    must still cap the combo at what the PANE can give it.
    """
    from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

    from sli_ui_toolkit.widgets import ComboBox, Text
    from src.ui.layout.combo_policy import cap_combo_to_row

    pane = QScrollArea()
    pane.setWidgetResizable(True)
    content = QWidget()
    column = QVBoxLayout(content)
    column.setContentsMargins(11, 11, 11, 11)
    row = QWidget()
    row_layout = QHBoxLayout(row)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.setSpacing(6)
    label = Text(parent=row)
    label.setText("Upscale model")
    combo = ComboBox(row)
    combo.addItem("2x-CustomAnime_Compressed_Lite_v1.0_2024-01-31.pth")
    row_layout.addWidget(label)
    row_layout.addWidget(combo)
    column.addWidget(row)
    pane.setWidget(content)
    pane.resize(300, 300)
    pane.show()
    cap_combo_to_row(combo)
    _settle(qapp)

    viewport = pane.viewport().width()
    content.setMinimumWidth(viewport + 60)
    _settle(qapp)

    pane_room = viewport - 22 - label.sizeHint().width() - row_layout.spacing() * 1
    assert combo.minimumWidth() <= pane_room
    assert combo.maximumWidth() <= pane_room, (
        f"the cap is {combo.maximumWidth()} px for a {viewport} px pane: the row's width fed the cap its own output")
    pane.close()


def test_a_hidden_row_cap_change_does_not_force_its_geometry(qapp):
    """A hidden row's combo cap may move, but its geometry must stay put until the row is laid out again.

    PR #176's flattened Advanced settings page hides `tileSizeContainer`; a page switch recomputed its combo cap
    while hidden, and synchronous layout activation assigned the hidden placeholder row's width to the combo. The
    combo then moved one event-loop turn later and broke the page-fit and scale-cycle geometry pins.
    """
    from PySide6.QtWidgets import QHBoxLayout, QWidget

    from sli_ui_toolkit.widgets import ComboBox, Text
    from src.ui.layout.combo_policy import cap_combo_to_row

    row = QWidget()
    row_layout = QHBoxLayout(row)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.setSpacing(6)
    label = Text(parent=row)
    label.setText("Model")
    combo = ComboBox(row)
    combo.addItem("x")
    row_layout.addWidget(label)
    row_layout.addWidget(combo)
    row.resize(400, 40)
    row.show()
    _settle(qapp)
    cap_combo_to_row(combo)
    _settle(qapp)
    before_geometry = combo.geometry().getRect()
    before_cap = combo.maximumWidth()

    row.hide()
    _settle(qapp)
    assert not row.isVisible()
    combo.addItem("Nomos8k (realistic high-quality source, very long model name)")
    combo.setCurrentIndex(1)
    assert combo.maximumWidth() != before_cap, "the hidden row's cap did not recompute"
    assert combo.geometry().getRect() == before_geometry, (
        "a hidden row's cap change forced its combo geometry synchronously; the next layout pass will move it")
    assert combo.width() == before_geometry[2]

    row.show()
    _settle(qapp)
    assert combo.width() == combo.maximumWidth()
    row.close()


def test_the_upscale_combo_cap_does_not_grow_across_page_returns(shell, qapp):
    """The cap is a function of the PANE, not of the row's width, so a return cannot ratchet it upward."""
    window, page = shell[1], shell[2]
    combo = page.generalSettings_page.upscaleModelComboBox
    _settle(qapp)
    first = combo.maximumWidth()
    for _ in range(2):
        _show_page(window, "settings")
        _settle(qapp)
        _show_page(window, "proc")
        _settle(qapp)
    assert combo.maximumWidth() == first, (
        f"the upscale combo's cap moved {first} -> {combo.maximumWidth()} px across a page return")
    viewport, _ = _content(page, window)
    label = page.generalSettings_page.label_7
    assert first <= viewport, "a cap wider than the pane it lives in is not a cap"
    assert label.width() + combo.maximumWidth() <= viewport, (
        "the capped row still does not fit the pane's viewport")


@pytest.mark.parametrize(
    ("tile_id", "label_name", "combo_name"),
    (
        ("interpolate", "label_14", "interpolateModelComboBox"),
        ("decompress", "label_87", "decompressModelComboBox"),
        ("denoise", "label_83", "denoiseModelComboBox"),
        ("deblur", "label_79", "deblurModelComboBox"),
        ("upscale", "label_7", "upscaleModelComboBox"),
    ),
)
def test_stage_model_label_yields_to_its_combo(shell, qapp, tile_id, label_name, combo_name):
    """The card's model label elides so the combo keeps its content width; it never squeezes the field.

    The label is `Ignored` horizontally and its floor is the first three letters plus the ellipsis; the combo's row
    cap counts that floor, not the full label hint. The full translated label stays in the tooltip.
    """
    _shell, _window, page = shell
    general = page.generalSettings_page
    label = getattr(general, label_name)
    combo = getattr(general, combo_name)
    combo.addItems(["DRUNET (medium)", "NAFNet (fast)"])
    combo.setCurrentIndex(0)
    general.pipelineDeck.open(tile_id)
    _settle(qapp)

    original = label.get_original_text()
    assert original.startswith("Модель"), f"{tile_id}: unexpected label text {original!r}"
    assert label.toolTip() == original, "the elided label must keep its full text in the tooltip"
    assert label.width() >= label.minimumWidth()
    sample = original[:3] + "…" if len(original) > 3 else original
    assert label.minimumWidth() == label.elided_width_for(sample), (
        f"{tile_id}: the label floor is not the toolkit's exact elided width for {sample!r}")
    label.resize(label.minimumWidth(), label.height())
    qapp.processEvents()
    assert label.text() == sample, (
        f"{tile_id}: at its minimum width the label shows {label.text()!r}, not {sample!r}")
    assert label.width() < label.sizeHint().width(), (
        f"{tile_id}: the label kept its full {label.sizeHint().width()} px hint and squeezed the combo")
    assert label._display_text != original and label._display_text.endswith("…"), (
        f"{tile_id}: the squeezed label did not elide ({label._display_text!r})")
    assert combo.width() == combo.sizeHint().width(), (
        f"{tile_id}: the combo lost its {combo.sizeHint().width()} px content width to the label "
        f"(got {combo.width()} px)")
    assert combo.width() <= combo.maximumWidth()


def test_stage_model_combo_reserves_at_most_twenty_characters(shell, qapp):
    """A long model filename is capped at the 20-character reservation; the field elides and keeps the tooltip."""
    from PySide6.QtGui import QFontMetrics
    from sli_ui_toolkit.managers import paint_font, scaled_px
    from sli_ui_toolkit.widgets import measure_text_width

    _shell, _window, page = shell
    general = page.generalSettings_page
    combo = general.upscaleModelComboBox
    long_model = "2x_ModernSpanimationV1.pth"
    combo.addItems([long_model, "4x_Nomos2.pth"])
    combo.setCurrentIndex(0)
    general.pipelineDeck.open("upscale")
    _settle(qapp)

    fm = QFontMetrics(paint_font(combo))
    expected = (
        measure_text_width(fm, long_model[:20])
        + scaled_px(combo.TEXT_HORIZONTAL_PADDING)
        + scaled_px(combo.ARROW_AREA)
    )
    full = (
        measure_text_width(fm, long_model)
        + scaled_px(combo.TEXT_HORIZONTAL_PADDING)
        + scaled_px(combo.ARROW_AREA)
    )
    assert full > expected
    assert combo.sizeHint().width() == expected, (
        f"the combo hint is {combo.sizeHint().width()} px, not the 20-character cap ({expected} px)")
    assert combo.width() == min(expected, combo.maximumWidth()), (
        f"the combo reserved {combo.width()} px for a {expected} px cap and {combo.maximumWidth()} px row room")
    assert combo.width() < full
    assert combo.toolTip() == long_model, "the elided long model must keep its full name in the tooltip"


def test_the_queue_button_is_as_wide_as_its_own_text(shell, qapp):
    """(2026-11-28) the label rendered "Add to Render Que…".

    The button was built with a literal `size=(200, 35)` while its content (icon + text + paddings) is what decides how
    wide it must be; at a raised factor the English label no longer fit and elided. `size=(0, 35)` is the toolkit's
    "width from content, height fixed". The property pinned here is the one that matters: at 1.0 and at 1.25 the button
    is at least as wide as its own content hint, in the longer (English) label.
    """
    from PySide6.QtGui import QFontMetrics
    from sli_ui_toolkit.managers import UiScale

    _shell, window, page = shell
    button = page.generalSettings_page.addToRenderQueueButton
    scale = UiScale.get_instance()
    factor_before = scale.factor()
    try:
        for factor in (1.0, 1.25):
            scale.set_factor(factor)
            window.resize(window.width(), window.height())
            _settle(qapp)
            needed = button.minimumSizeHint().width()
            assert button.width() >= needed, (
                f"at {factor} the queue button is {button.width()} px for a {needed} px content - the label would elide")
            assert needed > 0
    finally:
        scale.set_factor(factor_before)
        _settle(qapp)



def _opening_page(qapp):
    """A standalone General page at 900x1200 in ru with long model items added BEFORE the page is shown.

    This ordering reproduces the opening-snapshot stale cap: the hidden/placeholder row lays the combo out at its
    initial narrow cap before the stage card attaches, so a grab taken before the row re-lays out paints the field
    squeezed to an ellipsis. The full-shell fixture leaves the panel already settled and cannot show this.
    """
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    language_before = i18n.current_language()
    scale.set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("ru")
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    combo = page.upscaleModelComboBox
    combo.addItems([LONG_MODEL, "4x_Nomos2.pth"])
    combo.setCurrentIndex(0)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root
    page._test_language = language_before
    page._test_factor = factor_before
    return page


def test_opening_snapshot_carries_the_settled_model_combo_width(qapp):
    """The first composited opening frame of the Upscale card must carry the settled model combo width.

    The deck snapshots the open stage body once (`DeckTile._grab_body`) and composites that picture until the morph
    settles. The row width cap moves `maximumWidth`; while that write only posted a LayoutRequest, a grab taken in the
    same turn painted the combo at the width of the hidden/small layout pass (37 px, a lone ellipsis) and the stage
    showed that stale picture for the whole opening animation. The opening frame must carry the settled row geometry
    and paint the same field text/pixels as the settled panel.
    """
    from PySide6.QtCore import QPoint
    from sli_ui_toolkit.managers import scaled_px, UiScale
    from sli_ui_toolkit.ui.managers.ui_font import paint_font
    from sli_ui_toolkit.ui.widgets.text.elide import elide_to_width

    page = _opening_page(qapp)
    combo = page.upscaleModelComboBox
    label = page.label_7
    try:
        deck = page.pipelineDeck
        tile = deck.tile("upscale")
        grabs: list[dict] = []
        original_grab = tile._grab_body

        def record_grab():
            field = combo.field_row_rect()
            text_width = max(
                0,
                field.width() - scaled_px(combo.TEXT_HORIZONTAL_PADDING) - scaled_px(combo.ARROW_AREA),
            )
            shown, elided = elide_to_width(combo.currentText(), paint_font(combo), text_width)
            pixmap = original_grab()
            grabs.append({
                "cache_key": pixmap.cacheKey(),
                "scroll_size": tile.scroll_area().size().toTuple(),
                "combo_width": combo.width(),
                "combo_geometry": combo.geometry().getRect(),
                "label_width": label.width(),
                "shown": shown,
                "elided": elided,
            })
            return pixmap

        tile._grab_body = record_grab
        try:
            deck.open("upscale")
            frame = tile._snapshot_frame
            assert frame is not None and not frame.isNull(), "the opening flight captured no panel snapshot"
            scroll = tile.scroll_area()
            assert frame.deviceIndependentSize().toSize() == scroll.size(), (
                "the captured opening frame is not the stage body it will be composited into")

            settled_width = combo.width()
            settled_label_width = label.width()
            assert settled_width == min(combo.maximumWidth(), combo.sizeHint().width()), (
                f"the settled combo is {settled_width} px for a {combo.maximumWidth()} px cap and "
                f"{combo.sizeHint().width()} px content hint")

            record = next(g for g in grabs if g["cache_key"] == frame.cacheKey())
            assert record["scroll_size"] == frame.deviceIndependentSize().toSize().toTuple()
            assert record["combo_width"] == settled_width, (
                f"the opening snapshot grabbed the model combo at {record['combo_width']} px "
                f"({record['combo_geometry']}) while the settled field is {settled_width} px: the model text is "
                "squeezed to an ellipsis during the animation")
            assert record["label_width"] == settled_label_width, (
                f"the model caption width at grab time was {record['label_width']} px, not its settled "
                f"{settled_label_width} px")
            assert settled_label_width >= label.minimumWidth(), (
                f"the model caption settled at {settled_label_width} px below its {label.minimumWidth()} px floor")

            field = combo.field_row_rect()
            text_width = max(
                0,
                field.width() - scaled_px(combo.TEXT_HORIZONTAL_PADDING) - scaled_px(combo.ARROW_AREA),
            )
            settled_shown, _ = elide_to_width(combo.currentText(), paint_font(combo), text_width)
            assert record["shown"] == settled_shown, (
                f"the opening snapshot painted {record['shown']!r} instead of the settled {settled_shown!r}")
            assert record["shown"] not in ("", "…"), "the model field painted only an ellipsis in the opening frame"

            _settle(qapp)
            live = original_grab()
            panel = tile.panel()
            at = combo.mapTo(panel, QPoint(0, 0))
            first_image = frame.toImage().convertToFormat(frame.toImage().Format.Format_RGB32)
            live_image = live.toImage().convertToFormat(live.toImage().Format.Format_RGB32)
            field_diff = [
                (x, y)
                for y in range(at.y(), min(at.y() + combo.height(), first_image.height(), live_image.height()))
                for x in range(at.x(), min(at.x() + combo.width(), first_image.width(), live_image.width()))
                if first_image.pixel(x, y) != live_image.pixel(x, y)
            ]
            assert not field_diff, (
                f"the opening snapshot's model field differs from the settled paint in {len(field_diff)} pixels "
                f"(first {field_diff[:8]}): the combo was snapshotted before its row cap reached the field")
        finally:
            tile._grab_body = original_grab
    finally:
        page._test_root.close()
        from src.ui.text import i18n
        i18n.configure_i18n(page._test_language)
        UiScale.get_instance().set_factor(page._test_factor)
        _settle(qapp)
