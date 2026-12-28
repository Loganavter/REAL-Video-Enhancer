"""The stage-card model combo is laid out before the deck snapshots the opening frame.

The opening flight composites one grab of the panel (`DeckTile._grab_body`) and reuses it until the morph settles. A
row width cap that only writes `maximumWidth` leaves the combo at the width of the previous (hidden/small) layout
pass until Qt delivers the posted LayoutRequest, so a grab taken in that turn paints the field with the stale tiny
width: the selected model collapses to an ellipsis for the whole animation and only fills at settle.

This build is the shipped one: Russian catalogue-style long model name, the real General page and the real toolkit
deck, offscreen. The first composited opening frame must match the settled panel paint and the model row must carry
the same combo/label geometry at grab time as at settle.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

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

from PySide6.QtGui import QImage  # noqa: E402

from qt_test_helpers import settle_rounds_12 as _settle  # noqa: E402

LONG_MODEL = "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"


def _page(qapp):
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    before = i18n.current_language()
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
    page._test_language = before
    return page


def test_opening_snapshot_carries_the_settled_model_combo_width(qapp):
    """The first composited frame of the Upscale card must not show a stale ellipsis in the model field."""
    from sli_ui_toolkit.managers import scaled_px
    from sli_ui_toolkit.ui.managers.ui_font import paint_font
    from sli_ui_toolkit.ui.widgets.text.elide import elide_to_width

    page = _page(qapp)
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

            # The live panel after the open pass is the settled rendering of the same body.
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
            assert record["label_width"] == settled_label_width == label.minimumWidth(), (
                f"the model caption width at grab time was {record['label_width']} px, not its settled "
                f"{settled_label_width} px floor")
            field = combo.field_row_rect()
            text_width = max(
                0,
                field.width() - scaled_px(combo.TEXT_HORIZONTAL_PADDING) - scaled_px(combo.ARROW_AREA),
            )
            settled_shown, _ = elide_to_width(combo.currentText(), paint_font(combo), text_width)
            assert record["shown"] == settled_shown, (
                f"the opening snapshot painted {record['shown']!r} instead of the settled {settled_shown!r}")
            assert record["shown"] not in ("", "…"), "the model field painted only an ellipsis in the opening frame"

            live = original_grab()
            first_image = frame.toImage().convertToFormat(QImage.Format.Format_RGB32)
            live_image = live.toImage().convertToFormat(QImage.Format.Format_RGB32)
            assert first_image == live_image, (
                "the first composited opening frame differs from the settled panel paint: the model combo was "
                "snapshotted before its row cap reached the field")
        finally:
            tile._grab_body = original_grab
    finally:
        page._test_root.close()
        from src.ui.text import i18n
        i18n.configure_i18n(page._test_language)
        _settle(qapp)
