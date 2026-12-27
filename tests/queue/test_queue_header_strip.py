"""The queue's column band: ONE `QueueHeaderStrip`, its three names on the rows' own columns, and the card's pin.

The user (2026-12-02, screenshot of the Render Queue tab): *"Также в обычном табе очереди почему-то нет названия
колонок."* and, of the compact card, *"сделать закругления у окна и отступ сверху"*.

What this file pins, and why it is written against the WIDGET and not against a list of strings:

* **the tab's band is not missing.** Measured on the built page (one queued row, offscreen): `header()` was visible,
  28 px tall, `captions_visible()` True, the three labels already placed on the rows' columns - and every text was
  `""`, because `QueueHeaderStrip`'s only text writer is `set_language(...)` and the tab's page had no `retranslate`
  body to call it. A 28 px strip of nothing is what "there are no column names" looks like, so the assertion is on the
  caption's TEXT and on its GEOMETRY together - either half alone would have passed on the broken tree;
* **one column decision, not two.** Each caption's x is the x `queue_row_columns(width, height, metrics)` gives that
  column for the row above it - the same function the row is built from, so a caption cannot drift off its column;
* **the card's band keeps its pin.** The "all" action is a child of the band, at its right edge, and no caption may run
  under it;
* **an empty table hides the band** (a bare table: the caption strip over an empty four-row hole is what the card's
  empty sentence replaces). A table that CARRIES an action keeps the band, because the pin lives on it - that is the
  card's stated exception, and it is asserted here so the two rules cannot collapse into one.

Runs offscreen. The band's look at 1.5/2.0, and its colours on a real window, are `LIVE-PROOF WANTED` in `DONE.md`.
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

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QPoint  # noqa: E402

from src.ui.text import i18n
from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_CAPTION_EXPORTS,
    QUEUE_CAPTION_PROPERTIES,
    QUEUE_CAPTION_STATUS,
    QueueHeaderStrip,
    QueueRowMetrics,
    RenderQueueTable,
    queue_row_columns,
    queue_row_painter,
    queue_tooltip,
)

CAPTIONS = (QUEUE_CAPTION_EXPORTS, QUEUE_CAPTION_PROPERTIES, QUEUE_CAPTION_STATUS)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _job(name: str = "D:/videos/Clip.mkv"):
    """One queued job with every field a row and its caption band read."""
    return types.SimpleNamespace(
        inputFile=name,
        outputPath="D:/out/Clip.mkv",
        videoWidth=1920,
        videoHeight=1080,
        videoFps=30,
        videoFrameCount=900,
        modelScale=2,
        interpolateTimes=2,
        upscaleModelFile="upscale.pth",
        interpolateModelFile="interp.pth",
        state=None,
    )


def _toolkit(qapp):
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")


def _tab_table(qapp):
    """The REAL Render Queue page's table, shown, wired to a real queue with `count` jobs."""
    from src.ui.render.RenderQueue import RenderQueue
    from src.ui.pages.render_queue_tab import RenderQueueTabPage

    _toolkit(qapp)
    page = RenderQueueTabPage()
    root = page.build()
    root.resize(900, 420)
    root.show()
    _settle(qapp)
    page._test_root = root
    table = page.renderQueueListWidget
    queue = RenderQueue(table)
    table.set_row_painter(queue_row_painter(queue))
    table.set_row_tooltip_provider(queue_tooltip(queue))
    return page, table, queue


def _card_page(qapp):
    """The REAL General Settings page - the card is the other host of the same table."""
    from src.ui.pages.general_settings import GeneralSettingsPage

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    root.resize(900, 1400)
    root.show()
    _settle(qapp)
    page._test_root = root
    return page


def _fill_card(page, qapp, count: int = 3):
    """Mirror `count` jobs into the card through the glue's own two calls (painter, then names)."""
    from src.ui.render.RenderQueue import RenderQueue
    from src.ui.widgets.queue_table import queue_row_painter as painter_for

    table = page.infoQueueRows
    queue = RenderQueue(table)
    table.set_row_painter(painter_for(queue))
    for index in range(count):
        queue.add(_job(f"D:/videos/card_{index}.mkv"))
    page.set_queue_preview_names([f"D:/videos/card_{index}.mkv" for index in range(count)])
    _settle(qapp)
    return queue


# --- 1. the tab's band is VISIBLE and says the three names -----------------------------------------


def test_the_tab_band_states_the_three_captions_on_the_rows_columns(qapp):
    """One queued row: a visible band whose three names sit at the x each column has in the row.

    Red before 2026-12-02: the band was visible at the right height with the labels placed correctly and every text
    empty (the page never handed the table a language), so the second assertion is the one that fails on that tree.
    """
    _page, table, queue = _tab_table(qapp)
    queue.add(_job())
    table.refresh()
    _settle(qapp)

    band = table.header()
    assert isinstance(band, QueueHeaderStrip), "the table lost its own band"
    assert band.isVisible(), "the tab's column band is not shown"
    assert band.captions_visible(), "a table with a row states its columns"
    assert band.height() > 0, "the band is shown at a zero height"

    labels = band.caption_labels()
    assert set(labels) == set(CAPTIONS)
    for key in CAPTIONS:
        text = labels[key].text()
        assert text.strip(), f"the {key} caption is empty - the page never handed the table its language"
        assert text == i18n.translate(key, i18n.current_language()), (
            f"the {key} caption is {text!r}, the catalogue says "
            f"{i18n.translate(key, i18n.current_language())!r}")
        assert labels[key].isVisible(), f"the {key} caption is hidden while the band is on"

    row = table.row_at(0)
    assert row is not None
    metrics = QueueRowMetrics.resolve()
    # the SAME answer the row is built from: one column decision, two widgets reading it
    columns = queue_row_columns(row.width(), row.height(), metrics)
    # The ROWS step in by the cells' span and the band keeps the plate's width, so every caption is the column's x plus
    # that span - the same number the rows' own geometry carries (`QueueRowsView.span`).
    span = table.body().span()
    assert labels[QUEUE_CAPTION_EXPORTS].x() == int(columns.title.x()) + span
    assert labels[QUEUE_CAPTION_PROPERTIES].x() == int(columns.props.x()) + span
    assert labels[QUEUE_CAPTION_STATUS].x() == int(columns.status.x()) + span
    for key in CAPTIONS:
        assert labels[key].width() > 0, f"the {key} caption has no width to write in"

    # the band is ABOVE the rows, not beside them
    band_bottom = band.mapTo(table, QPoint(0, band.height())).y()
    row_top = row.mapTo(table, QPoint(0, 0)).y()
    assert band_bottom <= row_top, f"the band ends at {band_bottom} px, the first row starts at {row_top} px"


def test_the_tab_and_the_card_share_the_one_band_class(qapp):
    """No second captions implementation: both hosts' band IS a `QueueHeaderStrip`, and it is the table's own part."""
    _tab_page, tab_table, _queue = _tab_table(qapp)
    card_page = _card_page(qapp)

    tab_band = tab_table.header()
    card_band = card_page.infoQueueRows.header()
    assert type(tab_band) is type(card_band) is QueueHeaderStrip
    assert tab_band is not card_band, "a test that shares one band instance proves nothing"
    # and the page's own name for the card's band is that same widget, not a copy beside it
    assert card_page.infoQueueStrip is card_band
    assert card_page.infoQueuePin.parentWidget() is card_band


# --- 2. the card's band keeps its "all" pin at the right edge --------------------------------------


def test_the_card_band_keeps_its_all_pin_at_the_right_edge(qapp):
    """The pin is the band's child, it ends at the band's inset, and no caption runs under it."""
    page = _card_page(qapp)
    _fill_card(page, qapp, count=3)

    band = page.infoQueueStrip
    pin = page.infoQueuePin
    metrics = QueueRowMetrics.resolve()

    assert band.captions_visible(), "the card's band hid its names while the card has rows"
    assert pin.parentWidget() is band, "the pin left the band"
    assert pin.isVisible(), "the pin is not shown on a card with a queue"
    # the band places the pin on the ROW's own MENU column - the rows are narrowed by the scrollbar's strip, so the
    # band asks the rows for their width instead of using its own (measured 2026-12-09: a band-width answer put the pin
    # ten pixels right of the "..." it sits above). `QRect.right()` is inclusive, hence the -1.
    rows = band._row_width_source() if callable(getattr(band, "_row_width_source", None)) else band.width()
    row_width = int(rows or band.width())
    menu = queue_row_columns(row_width, band.height(), metrics).menu
    span = int(getattr(band, "_row_span", 0))
    assert pin.geometry().right() == int(menu.right()) + span - 1, (
        f"the pin ends at {pin.geometry().right()} px, the row's menu column ends at {int(menu.right()) + span} px")
    assert pin.y() >= 0 and pin.geometry().bottom() <= band.height(), "the pin hangs outside the band"

    columns = queue_row_columns(row_width, band.height(), metrics)
    assert pin.x() > int(columns.status.right()) + span, (
        "the pin bites into the last caption's column")
    for key, label in band.caption_labels().items():
        assert label.text().strip(), f"the card's {key} caption is empty"
        # the label's RECT is its whole column (the status one runs to the badge's right edge by design); what must
        # not run under the pin is the caption's TEXT, which is what a reader sees
        words_end = label.x() + label.fontMetrics().horizontalAdvance(label.text())
        assert words_end <= pin.x(), f"the {key} caption's words run under the pin"


# --- 3. an empty table hides the band; an action keeps it ------------------------------------------


def test_an_empty_table_hides_the_band(qapp):
    """A bare table (no action) shows no caption strip until it has a row, and hides it again when emptied."""
    _toolkit(qapp)
    table = RenderQueueTable()
    try:
        table.resize(600, 200)
        table.show()
        _settle(qapp)

        assert table.header() is not None
        assert not table.captions_visible(), "an empty table headed columns it does not have"
        assert table.header().isHidden(), "the band is on screen over an empty table"
        assert not table.rows_visible()

        table.setItems(["D:/videos/one.mkv"])
        _settle(qapp)
        assert table.header().isHidden() is False, "a table with a row still hides its captions"
        assert table.captions_visible()

        table.clear()
        _settle(qapp)
        assert table.header().isHidden(), "the band outlived the rows it heads"
        assert not table.captions_visible()
    finally:
        table.deleteLater()


def test_an_empty_card_hides_the_captions_and_keeps_the_band_for_its_pin(qapp):
    """The card's empty state: no caption strip and no four-row hole - the pin's band stays, the sentence replaces it."""
    page = _card_page(qapp)
    page.set_queue_preview_names([])
    _settle(qapp)

    assert page.infoQueueEmpty.isVisible(), "the empty sentence did not replace the row hole"
    assert not page.infoQueueRows.rows_visible()
    assert not page.infoQueueRows.captions_visible(), "an empty table heads columns it does not have"
    # the pin lives on the band, so the band itself stays - that is the card's stated exception to rule 3
    assert not page.infoQueueStrip.isHidden()
    assert page.infoQueuePin.isVisible()
