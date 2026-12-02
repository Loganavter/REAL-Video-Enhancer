"""The Render Queue tab builds the SAME table widget as the video-info card - one renderer, not two.

The owner (2026-12-02, screenshot of the Render Queue tab): *"ты на вкладке render queue оставил прошлый дизайн. То
есть то что в process tab это не то же самое, что в render queue tab? Это что за выполнение двойной работы? Нужно
исправлять и выделять это в отдельный виджет в аппе с апи каким-никаким"*.

The tab used to paint `TextListWidget` rows through a painter while the card drew one toolkit `Button` per row. Both
hosts build `RenderQueueTable` now. What this file pins:

* **one class, two hosts.** `type(tab.renderQueueListWidget) is type(page.infoQueueRows) is RenderQueueTable`, at the
  same row height - a table that went back to a painted list, or a second table class, fails here;
* **a row states the job.** Title, resolution/frame rate, the pipeline and its container, the status column - from the
  queue's own fields, not from a string that happens to be on screen;
* **one plate per row.** Selection and the common hover are ONE full-row region behind the content - not one capsule per
  column (the owner's "а нахер оно всё выделяется когда контекстное меню открыто?") - and the way out of a selection is
  the list's own `clearSelection()`, reached by a press below the rows;
* **selecting a row reaches the MODEL.** `queue.selectedRows()` answers for a click on the tab's row (that is what the
  context menu's Properties/Pause/Cancel/Remove read), and extended mode takes Ctrl and Shift;
* **`refresh()`/`update()` restate a live row** without rebuilding it (progress is a model change, not a row edit);
* **the old list's call surface still works** - `count`, `selectedRows`, `setSelectedRows`, `currentRowChanged`,
  `customContextMenuRequested` - because the model, the capture channel and `ProcessTab` are written against it.

Runs offscreen: the thumbnail, the badge and the elision at the card's 480 px are `LIVE-PROOF WANTED` in `DONE.md`.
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

ROOT = str(Path(__file__).resolve().parents[2])

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402

from src.ui import i18n  # noqa: E402
from src.ui.RenderQueue import RenderQueue  # noqa: E402
from src.ui.queue_rows import (  # noqa: E402
    QUEUE_REGION_MENU,
    QueueRowButton,
    QueueRowMetrics,
    QueueRowSource,
    RenderQueueTable,
    queue_row_painter,
    queue_tooltip,
)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _job(name: str = "D:/videos/Clip.mkv"):
    """One queued job with every field a row states: name, resolution, rate, pipeline, container."""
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
    from src.ui import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")


def _tab_page(qapp):
    """The REAL Render Queue page, built and shown - what the app places inside the inner tab host."""
    from src.ui.pages.render_queue_tab import RenderQueueTabPage

    _toolkit(qapp)
    page = RenderQueueTabPage()
    root = page.build()
    root.resize(900, 420)
    root.show()
    _settle(qapp)
    page._test_root = root
    return page


def _card_widget(qapp):
    """The card's table from a real General Settings page - the other host of the same class."""
    from src.ui.pages.general_settings import GeneralSettingsPage

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root
    return page


def _wired_tab(qapp):
    """The real page AND the glue's one wiring step: `installQueueRows` hands the table its painter + tooltip.

    That is the production path (`QueueRowPainter.source` carries the queue), and it is what makes a row state the
    job's own fields. A table built without it has only the names, which is why this helper exists.
    """
    tab_page = _tab_page(qapp)
    table = tab_page.renderQueueListWidget
    queue = RenderQueue(table)
    table.set_row_painter(queue_row_painter(queue))
    table.set_row_tooltip_provider(queue_tooltip(queue))
    return tab_page, table, queue


# --- 1. one class, both hosts ---------------------------------------------------------------------


def test_the_tab_and_the_card_build_the_same_table_class(qapp):
    """`renderQueueListWidget` IS a `RenderQueueTable`, and the card's rows are the very same class."""
    tab_page = _tab_page(qapp)
    card_page = _card_widget(qapp)

    tab_table = tab_page.renderQueueListWidget
    card_table = card_page.infoQueueRows

    assert isinstance(tab_table, RenderQueueTable)
    assert isinstance(card_table, RenderQueueTable)
    assert type(tab_table) is type(card_table), "the tab and the card are two renderers again"
    # one layout path: the same geometry answer at both hosts, because it is one class reading one metrics object
    assert tab_table.row_height() == card_table.row_height() == QueueRowMetrics.resolve().height
    # the hosts differ in ONE stated decision, not in the renderer: rows picked like files in the tab, one in the card
    assert tab_table.selectionMode() == "extended"
    assert card_table.selectionMode() == "single"
    # the band belongs to the widget in both hosts (the card puts its pin on it)
    assert tab_table.header() is not None and card_table.header() is not None
    assert card_page.infoQueuePin.parentWidget() is card_page.infoQueueStrip is card_table.header()


def test_the_page_handles_name_the_same_widget(qapp):
    """The typed handle the glue reads (`page_handles.queue`) is the tab's table, not a list beside it."""
    tab_page = _tab_page(qapp)
    assert tab_page._handles.renderQueueListWidget is tab_page.renderQueueListWidget
    assert isinstance(tab_page._handles.renderQueueListWidget, RenderQueueTable)


@pytest.fixture()
def unit_factor():
    """Pin the UI factor at 1.0 for a test that states design widths (the shipped row is 44 px at 1.0)."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    yield scale
    scale.set_factor(before)


def test_the_tab_row_is_wide_and_keeps_every_column(qapp, unit_factor):
    """The tab is NOT the 480 px card: the same table at ~880 px keeps the title, the pipeline and the path."""
    tab_page, table, queue = _wired_tab(qapp)
    for index in range(2):
        queue.add(_job(f"D:/videos/wide_{index}.mkv"))
    table.refresh()
    _settle(qapp)

    table.resize(880, 220)
    _settle(qapp)
    row = table.row_at(0)
    metrics = QueueRowMetrics.resolve()
    assert table.row_height() == metrics.height == 44, "one row height, resolved once, for both hosts"
    assert row.width() > 700, f"the tab's row is {row.width()} px - the wide case must be the real one"
    columns = row.columns()
    assert columns.properties and columns.source, (
        "at the tab's full width the properties line and the path are not a narrow-case concession")
    assert columns.title.width() > columns.props.width() >= metrics.props_min
    assert columns.thumb.width() == metrics.thumb_w
    assert columns.menu.right() == row.width() - metrics.inset, "the fixed block still ends at the row's inset"


def test_the_painter_is_a_model_handle_not_a_renderer(qapp):
    """`set_row_painter` must not paint: a painter whose call raises leaves the rows stating the job anyway.

    This is the guard against keeping a second renderer under the new widget's name. The table takes the painter's
    `.source` and binds it; the only thing it ever does with the object itself is hand it back from `row_painter()`.
    """
    tab_page = _tab_page(qapp)
    table = tab_page.renderQueueListWidget
    queue = RenderQueue(table)

    class _Painter:
        def __init__(self, source):
            self.source = source

        def __call__(self, *args, **kwargs):  # pragma: no cover - reaching this IS the failure
            raise AssertionError("the table painted with the handed-over painter")

    painter = _Painter(QueueRowSource(queue))
    table.set_row_painter(painter)
    queue.add(_job("D:/videos/no_painter.mkv"))
    table.refresh()
    _settle(qapp)

    assert table.row_painter() is painter, "the same painter object must be visible to both hosts"
    row = table.row_at(0)
    assert row is not None
    assert row.row_text().title == "no_painter", "the row states the model's job without a painter call"
    assert row.row_text().meta == "1920 × 1080px, 30 FPS"

    # a painter that carries no source unbinds the model and KEEPS the rows (it must not wipe the names)
    table.set_row_painter(object())
    _settle(qapp)
    assert table.count() == 1, "a sourceless painter cleared the table"
    assert table.row_at(0) is not None


# --- 2. a row states the job ----------------------------------------------------------------------


def test_a_tab_row_states_title_resolution_properties_and_status(qapp):
    """One queued job: the row's text comes from the model's fields, not from a painted line."""
    tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job())
    table.refresh()
    _settle(qapp)

    assert table.count() == 1
    row = table.row_at(0)
    assert isinstance(row, QueueRowButton), "the tab's rows are Buttons again, not painted text rows"
    text = row.row_text()
    assert text.title == "Clip"
    assert text.meta == "1920 × 1080px, 30 FPS"
    assert text.props == "Interpolate 2x, Upscale 2x, MKV"
    assert text.status_top == "\u2014", "a pending row has nothing to estimate yet"
    assert text.percent == ""
    # the row is a Button with its parts as REGIONS - the same anatomy the card's rows have
    assert QUEUE_REGION_MENU in row.region_rects()


def test_a_live_row_restates_progress_without_rebuilding(qapp):
    """A model change (progress) reaches the tab's row through `update()`/`refresh()` - the old painted path."""
    tab_page, table, queue = _wired_tab(qapp)
    job = _job()
    queue.add(job)
    table.refresh()
    _settle(qapp)

    row_before = table.row_at(0)
    job.state.status = "rendering"
    job.state.progress = 0.5
    job.state.started_mono = job.state.started_mono or __import__("time").monotonic()
    table.update()          # the app's "repaint the queue" call: `ProcessTab.refreshQueueRows`, `job:` in capture
    _settle(qapp)

    assert table.row_at(0) is row_before, "a progress tick rebuilt the rows instead of restating them"
    assert row_before.row_text().percent == "50%"


# --- 3. selection reaches the model ---------------------------------------------------------------


def test_selecting_a_tab_row_reaches_the_model(qapp):
    """A click on the tab's row, and `select()`, both land in `RenderQueue.selectedRows()`."""
    from PySide6.QtTest import QTest

    tab_page, table, queue = _wired_tab(qapp)
    for index in range(3):
        queue.add(_job(f"D:/videos/clip_{index}.mkv"))
    table.refresh()
    _settle(qapp)

    assert table.count() == 3
    seen: list[int] = []
    table.currentRowChanged.connect(seen.append)

    row = table.row_at(2)
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.columns().title.center().toPoint())
    _settle(qapp)
    assert queue.selectedRows() == [2], "a press on the tab's row did not reach the model"
    assert seen and seen[-1] == 2, "the model's own announcement (`currentRowChanged`) did not fire"

    table.select(0)
    _settle(qapp)
    assert queue.selectedRows() == [0]
    assert table.currentRow() == 0

    # the capture channel's verb path: `select:renderQueueListWidget@0,2`
    table.setSelectedRows([0, 2])
    _settle(qapp)
    assert queue.selectedRows() == [0, 2]


def test_extended_mode_takes_ctrl_and_shift(qapp):
    """The tab is a file-manager selection: Ctrl toggles, Shift extends - and the model answers the same set."""
    tab_page, table, queue = _wired_tab(qapp)
    for index in range(4):
        queue.add(_job(f"D:/videos/multi_{index}.mkv"))
    table.refresh()
    _settle(qapp)

    table.select(0)
    table.select(2, modifiers=Qt.KeyboardModifier.ControlModifier)
    _settle(qapp)
    assert queue.selectedRows() == [0, 2], "Ctrl+click must add a row, not replace the selection"

    table.select(3, modifiers=Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp)
    assert queue.selectedRows() == [2, 3], "Shift+click extends from the last click (the anchor), like the old list"
    assert table.selection() == [2, 3]


# --- 4. the old list's surface is still the control surface ---------------------------------------


def test_the_context_menu_signal_survives_the_widget_change(qapp):
    """`installQueueMenu` and the card's "..." both reach the menu through the old signal."""
    from PySide6.QtTest import QTest

    tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job("D:/videos/menu.mkv"))
    table.refresh()
    _settle(qapp)

    seen: list = []
    table.customContextMenuRequested.connect(lambda point: seen.append(("qt", point)))
    table.context_menu_requested.connect(lambda point: seen.append(("api", point)))

    row = table.row_at(0)
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.columns().menu.center().toPoint())
    _settle(qapp)

    assert {kind for kind, _point in seen} == {"qt", "api"}, (
        "the row's '...' must emit both the old list's signal and the table API's")
    assert queue.selectedRows() == [0], "the menu must open for the row it was asked from"


def test_set_rows_keeps_the_rows_when_the_names_do_not_move(qapp):
    """The glue mirrors names on every pass: an unchanged list is a no-op (the rows and their scroll survive)."""
    card_page = _card_widget(qapp)
    table = card_page.infoQueueRows
    queue = RenderQueue(RenderQueueTable())
    job = _job("D:/videos/one.mkv")
    queue.add(job)
    table.bind(QueueRowSource(queue))
    table.set_rows([job.inputFile])
    _settle(qapp)

    # the card's row is built from the source's job (its own title), not from a placeholder namespace
    row_before = table.row_at(0)
    assert row_before is not None
    assert row_before.row_text().title == "one"
    table.set_rows([job.inputFile])
    _settle(qapp)
    assert table.row_at(0) is row_before, "an unchanged mirror rebuilt the card's rows"


def test_a_click_on_the_current_row_is_not_a_new_selection(qapp):
    """A press on the row that is already current must NOT re-emit `currentRowChanged`.

    The pane follows that signal by seeking its decoder, so a re-emit on every click advanced the picture a frame or
    two on any left click, the "..." included (measured live 2026-12-02). Selection is a MOVE, not a press.
    """
    from src.ui.queue_rows import RenderQueueTable

    table = RenderQueueTable()
    try:
        table.setItems(["a.mp4", "b.mp4"])
        seen: list[int] = []
        table.currentRowChanged.connect(seen.append)

        table.select(0)
        assert seen == [0], "the first selection is a move"
        table.select(0)
        assert seen == [0], f"a press on the current row re-emitted the selection: {seen}"
        table.select(1)
        assert seen == [0, 1], "moving to another row is still a selection"
    finally:
        table.deleteLater()


# --- 9. the row's ONE plate: selection, the common hover, and what clears it ---------------------


def _layers(states, variant_name, tm, **kwargs):
    from sli_ui_toolkit.ui.widgets.buttons.layers.background import (
        BgResolveParams,
        resolve_button_background,
    )
    from sli_ui_toolkit.ui.widgets.buttons.variants import get_variant

    return resolve_button_background(
        BgResolveParams(states=frozenset(states), variant=get_variant(variant_name), **kwargs), tm
    )


def _one_row(qapp):
    """The production wiring with one queued job: the tab's table, the model and the row widget."""
    tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job())
    table.refresh()
    _settle(qapp)
    row = table.row_at(0)
    assert row is not None, "the row was not built"
    return table, queue, row


def _region_layers(row, region, tm, states=frozenset()):
    """The background layers ONE region resolves, from the live colours the row carries right now.

    This is the toolkit's own resolver (`resolve_button_background`), fed the two fallbacks the paint pipeline applies
    (`DrawContext.effective_override_bg` / `effective_hover_color`: the region's own value, else the button's). It is the
    seam the old fragmentation lived in, so a test that reads it sees what a paint pass would.
    """
    override = region.override_bg_color
    if override is None:
        override = getattr(row, "_override_bg_color", None)
    hover = region.hover_color
    if hover is None:
        hover = getattr(row, "_hover_color", None)
    layers, _border = _layers(states, region.variant or row._variant, tm,
                              override_bg=override, hover_color=hover)
    return layers


def _plate_of(row):
    from src.ui.queue_rows import QUEUE_REGION_PLATE

    return next(region for region in row.regions() if region.id == QUEUE_REGION_PLATE)


def _edge_run(row):
    """The row's bottom edge as painted, from inside the rounded corners - ONE colour when the cell is one plate.

    Read off `grab()`, which renders the toolkit's pipeline on the offscreen platform (the QRhi preview is the thing
    that goes black, not this). `y = height - 2` is below the thumbnail (36 px tall, centred), the badge (18 px) and
    every text baseline, so the only thing that can paint there is a row-wide background. Per-region plates leave the
    column GAPS at their natural colour, which splits this run.
    """
    from src.ui.queue_rows import QUEUE_ROW_RADIUS_PX

    image = row.grab().toImage()
    y = row.height() - 2
    run = []
    for x in range(QUEUE_ROW_RADIUS_PX + 2, row.width() - QUEUE_ROW_RADIUS_PX - 2):
        colour = image.pixelColor(x, y)
        run.append((colour.red(), colour.green(), colour.blue(), colour.alpha()))
    return run


def test_a_hover_anywhere_in_the_row_lights_the_same_one_plate(qapp):
    """One common hover: the title and the status light the SAME full-row rect, not a plate each.

    Owner, 2026-12-02: *"Лучше чтобы вся ячейка уж тогда имела общий ховер."* The row's regions share one `group`, so
    the toolkit mirrors HOVERED across all of them and the one plate (the only region with a `hover_color`) is what
    paints. Red before: every region was ungrouped and carried its own hover, so two positions resolved two rects and
    the bottom edge of the row was split by the column gaps.
    """
    from PySide6.QtCore import QPointF
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.buttons.state import ButtonState

    from src.ui.queue_rows import QUEUE_REGION_PLATE, QUEUE_REGION_STATUS, QUEUE_REGION_TITLE, QueueRowColors

    table, _queue, row = _one_row(qapp)
    hover = QColor("#4a4a4a")
    table.set_colors(QueueRowColors(selected=QColor("#2f5f8f"), hover=hover))
    _settle(qapp)
    tm = ThemeManager.get_instance()
    plate = _plate_of(row)
    assert plate.hover_color is not None, "the row's plate lost the common hover"

    painted = []
    for region_id in (QUEUE_REGION_TITLE, QUEUE_REGION_STATUS):
        row._update_hover_region(QPointF(row.region_rect(region_id).center()))
        _settle(qapp)
        assert row._hovered_region == region_id, "the pointer was not over the region the test aimed at"
        assert ButtonState.HOVERED in row.region_states(QUEUE_REGION_PLATE), (
            "a pointer on the " + region_id + " region did not light the row's plate")
        assert _region_layers(row, plate, tm, frozenset({ButtonState.HOVERED})) == [hover]
        painted.append(_edge_run(row))

    assert len(set(painted[0])) == 1, f"the hovered row's bottom edge is split: {sorted(set(painted[0]))[:4]}"
    assert painted[0][0] == (hover.red(), hover.green(), hover.blue(), 255)
    assert painted[0] == painted[1], "the title and the status painted two different hover rects"


def test_the_sub_controls_carry_no_hover_plate_and_still_do_their_jobs(qapp, monkeypatch):
    """The "..." and the folder glyph are presses INSIDE the cell, not cells of their own.

    They keep their jobs (queue menu / reveal the file) and lose the per-region `hover_color` they had: the pointer
    lights the row's one plate, and neither sub-control paints a background of its own under it. Red before: both
    carried `hover_color=colors.hover`, so hovering them painted a small rounded plate on top of the row.
    """
    from PySide6.QtCore import QPointF
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.buttons.state import ButtonState

    from src.ui import queue_rows
    from src.ui.queue_rows import (
        QUEUE_REGION_MENU,
        QUEUE_REGION_PATH_ICON,
        QUEUE_REGION_PLATE,
        QueueRowColors,
    )

    table, _queue, row = _one_row(qapp)
    table.set_colors(QueueRowColors(selected=QColor("#2f5f8f"), hover=QColor("#4a4a4a")))
    _settle(qapp)
    tm = ThemeManager.get_instance()
    by_id = {region.id: region for region in row.regions()}

    for region_id in (QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON):
        region = by_id[region_id]
        assert region.hover_color is None, f"{region_id} kept a hover plate of its own"
        row._update_hover_region(QPointF(row.region_rect(region_id).center()))
        _settle(qapp)
        assert ButtonState.HOVERED in row.region_states(QUEUE_REGION_PLATE), (
            f"hovering {region_id} did not light the row's common plate")
        assert _region_layers(row, region, tm, frozenset({ButtonState.HOVERED})) == [], (
            f"{region_id} still paints a plate on hover")

    asked: list[tuple] = []
    monkeypatch.setattr(queue_rows.QueueRowSource, "open_menu",
                        lambda self, index, anchor, point=None: asked.append((index, anchor)))
    opened: list[int] = []
    monkeypatch.setattr(queue_rows.QueueRowSource, "open_folder",
                        lambda self, index: opened.append(index) or True)

    row._on_region(QUEUE_REGION_MENU)
    assert asked and asked[0][0] == row._index, "the \"...\" region stopped asking for the queue's menu"
    assert asked[0][1] is row, "the menu was anchored somewhere other than the row that was pressed"
    row._on_region(QUEUE_REGION_PATH_ICON)
    assert opened == [row._index], "the folder glyph stopped revealing the row's folder"


def test_an_idle_row_paints_no_plate_at_all(qapp):
    """Unselected and unhovered, the row is the card's own surface: no plate, no hover wash, no tint.

    The plate exists in the row's region list, but with no selection override and no HOVERED it resolves to nothing -
    the same rule the `bare` variant states for the row itself. Red before: with a selected row the button-level
    override made this row paint, and an idle row with a `hover_color` per region was one pointer move from it.
    """
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.queue_rows import QueueRowColors

    table, _queue, row = _one_row(qapp)
    chosen, hover = QColor("#2f5f8f"), QColor("#4a4a4a")
    table.set_colors(QueueRowColors(selected=chosen, hover=hover))
    _settle(qapp)
    assert not row.row_text().selected and row._hovered_region is None
    tm = ThemeManager.get_instance()

    plate = _plate_of(row)
    assert plate.override_bg_color is None, "an unselected row's plate still carries a selection colour"
    assert _region_layers(row, plate, tm) == []
    for region in row.regions():
        layers = _region_layers(row, region, tm)
        assert chosen not in layers and hover not in layers, f"{region.id} paints the row's plate at rest"

    run = _edge_run(row)
    assert len(set(run)) == 1, f"an idle row's bottom edge is not one surface: {sorted(set(run))[:4]}"
    assert run[0] not in ((chosen.red(), chosen.green(), chosen.blue(), 255),
                          (hover.red(), hover.green(), hover.blue(), 255)), "an idle row painted a plate"


def test_the_folder_glyph_reveals_the_videos_folder(qapp, tmp_path, monkeypatch):
    """A press on the folder glyph opens the DIRECTORY of the queued file - the row's second sub-control.

    Owner, 2026-12-02: *"кнопку папки (её надо будет настроить чтобы по клику отправляло в папку с видео)"*. The opener
    is the app's own `Util.open_folder` behind `queue_rows._reveal_folder`, and a directory that is gone is a no-op: a
    queue points at files on disks that get unmounted.
    """
    from src.ui import queue_rows

    video = tmp_path / "native1440_20s.mkv"
    video.write_bytes(b"")
    tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job(str(video)))
    table.refresh()
    _settle(qapp)

    opened: list[str] = []
    monkeypatch.setattr(queue_rows, "_reveal_folder", opened.append)

    table.row_at(0)._on_region(queue_rows.QUEUE_REGION_PATH_ICON)
    assert opened == [str(tmp_path)], f"the folder glyph opened {opened} instead of the video's folder"

    queue.add(_job(str(tmp_path / "removed" / "clip.mkv")))
    table.refresh()
    _settle(qapp)
    table.row_at(1)._on_region(queue_rows.QUEUE_REGION_PATH_ICON)
    assert opened == [str(tmp_path)], "a missing directory still opened something"


def test_the_other_regions_still_select_and_open_the_menu(qapp, monkeypatch):
    """The two sub-controls did not swallow the row's own jobs: a press on the body selects, "..." asks the menu."""
    from src.ui import queue_rows

    tab_page, table, queue = _wired_tab(qapp)
    for index in range(2):
        queue.add(_job(f"D:/videos/clip_{index}.mkv"))
    table.refresh()
    _settle(qapp)
    row = table.row_at(1)

    asked: list[tuple] = []
    monkeypatch.setattr(queue_rows.QueueRowSource, "open_menu",
                        lambda self, index, anchor, point=None: asked.append((index, anchor)))

    row._on_region(queue_rows.QUEUE_REGION_TITLE)
    _settle(qapp)
    assert queue.selectedRows() == [1], "a press on the row's body stopped reaching the model"

    row._on_region(queue_rows.QUEUE_REGION_MENU)
    assert asked and asked[0][0] == 1, "the \"...\" region stopped asking for the queue's menu"


def test_a_selected_row_paints_exactly_one_plate_the_size_of_the_row(qapp):
    """Selection is ONE rect: the row's full box, in the exact colour - not one capsule per region.

    Owner, 2026-12-02, with the context menu open: *"а нахер оно всё выделяется когда контекстное меню открыто?"* The
    row stated its selection with `set_override_bg_color`, and a BUTTON-level override is inherited by EVERY region
    (`DrawContext.effective_override_bg`), so the thumb, title, props, path, status, badge and "..." each painted a
    rounded capsule and the gaps between them read as "everything is highlighted".

    Red before: `row._override_bg_color` is set and every region resolves `[chosen]`; the bottom edge is split by the
    column gaps. Now the plate is the only region carrying it, and the edge is one unbroken run.
    """
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.queue_rows import QUEUE_REGION_PLATE, QueueRowColors

    tab_page, table, queue = _wired_tab(qapp)
    chosen = QColor("#2f5f8f")
    table.set_colors(QueueRowColors(selected=chosen, hover=QColor("#4a4a4a")))
    queue.add(_job())
    table.refresh()
    table.select(0)
    _settle(qapp)
    row = table.row_at(0)
    assert row is not None and row.row_text().selected, "the row did not take the selection"

    tm = ThemeManager.get_instance()
    assert getattr(row, "_override_bg_color", None) is None, (
        "the ROW still carries a button-level override - every region inherits it")
    painting = {region.id: _region_layers(row, region, tm) for region in row.regions()}
    with_colour = {region_id for region_id, layers in painting.items() if chosen in layers}
    assert with_colour == {QUEUE_REGION_PLATE}, f"the selection colour is painted by {sorted(with_colour)}"
    assert painting[QUEUE_REGION_PLATE] == [chosen], (
        f"the selected plate is not pixel-exact: {painting[QUEUE_REGION_PLATE]}")

    plate = _plate_of(row)
    rect = row.region_rect(QUEUE_REGION_PLATE)
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (0.0, 0.0, float(row.width()),
                                                                 float(row.height())), (
        f"the plate is {rect}, not the row's whole box")
    assert plate.z_index < min(other.z_index for other in row.regions()
                               if other.id != QUEUE_REGION_PLATE), "the plate does not paint BEHIND the content"
    assert tuple(plate.corner_radii or ()) == (6, 6, 6, 6), "the plate lost the row's corner radius"

    run = _edge_run(row)
    assert len(set(run)) == 1, f"the selected row's bottom edge is split into plates: {sorted(set(run))[:4]}"
    assert run[0] == (chosen.red(), chosen.green(), chosen.blue(), 255)


def test_a_press_between_the_columns_selects_the_row(qapp):
    """A press in a GAP between the regions lands on the plate, and the plate is the row's select gesture.

    The row is one cell: the 8 px gaps between the title, the properties column and the status are the plate's, not
    dead space. Red before: an ungrouped, plate-less row answered no region there (`_region_at` -> None), so the press
    was swallowed and the model never heard it.
    """
    from PySide6.QtCore import QPointF
    from PySide6.QtTest import QTest

    from src.ui.queue_rows import QUEUE_REGION_PLATE

    tab_page, table, queue = _wired_tab(qapp)
    for index in range(2):
        queue.add(_job(f"D:/videos/gap_{index}.mkv"))
    table.refresh()
    _settle(qapp)

    row = table.row_at(1)
    columns = row.columns()
    gap = QPointF(columns.status.x() - 1, row.height() - 2)   # between the middle column and the status block
    assert row._region_at(gap) == QUEUE_REGION_PLATE, "the gap between two columns is not the row's plate"

    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=gap.toPoint())
    _settle(qapp)
    assert queue.selectedRows() == [1], "a press in the row's gap did not select the row in the model"
    assert table.row_at(1).row_text().selected

    row._on_region(QUEUE_REGION_PLATE)  # the same gesture as the region's own signal, stated in the row's terms
    assert queue.selectedRows() == [1], "the plate region stopped selecting its row"


def test_a_press_below_the_rows_clears_the_selection(qapp):
    """The selection is the MODEL's fact; the way out of it is the list's own `clearSelection()`.

    Owner, 2026-12-02: *"также есть проблема что это голубое выделение не пропадает никогда."* A selected row stays
    selected after the context menu closes (that is the model, not paint), so the question is what MOVES it: a press on
    the empty area below the rows does, exactly like the list this table replaced. Red before: the press fell through
    the event filter and the plate stayed.
    """
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    from src.ui.queue_rows import QUEUE_REGION_PLATE

    tab_page, table, queue = _wired_tab(qapp)
    for index in range(2):
        queue.add(_job(f"D:/videos/clear_{index}.mkv"))
    table.refresh()
    _settle(qapp)
    table.select(0)
    _settle(qapp)
    assert queue.selectedRows() == [0] and table.row_at(0).row_text().selected

    body = table.body().widget()
    assert body.height() >= table.rows_height() + 5, "the body has no empty area below the rows to press on"
    QTest.mouseClick(body, Qt.MouseButton.LeftButton, pos=QPoint(10, table.rows_height() + 5))
    _settle(qapp)

    assert queue.selectedRows() == [], "a press below the rows did not clear the model's selection"
    assert not table.row_at(0).row_text().selected, "the row still paints its selected plate"
    assert _plate_of(table.row_at(0)).override_bg_color is None, "the plate kept the selection colour"
    assert _edge_run(table.row_at(0))[0] != (47, 95, 143, 255), "the cleared plate is still painted"


def test_remove_and_clear_leave_no_plate_behind(qapp):
    """The two destructive queue actions drop their rows, so no plate of a gone row survives.

    `removeSelected()` rebuilds the visible rows from the model and `clear()` empties the list - the selection goes
    with the rows (this is the model's own bookkeeping, not a paint leftover).
    """
    from src.ui.queue_rows import QueueRowColors

    tab_page, table, queue = _wired_tab(qapp)
    table.set_colors(QueueRowColors(selected=QColor("#2f5f8f"), hover=QColor("#4a4a4a")))
    for index in range(2):
        queue.add(_job(f"D:/videos/gone_{index}.mkv"))
    table.refresh()
    _settle(qapp)
    table.select(0)
    _settle(qapp)
    assert queue.selectedRows() == [0]

    queue.removeSelected()
    _settle(qapp)
    assert queue.selectedRows() == [], "a removed row kept the model's selection"
    assert table.count() == 1
    assert [row.row_text().selected for row in table.rows()] == [False]
    assert [_plate_of(row).override_bg_color for row in table.rows()] == [None]

    queue.clear()
    _settle(qapp)
    assert queue.selectedRows() == []
    assert table.count() == 0 and table.rows() == [], "a cleared queue still has rows to paint a plate on"


def test_the_menu_opens_from_the_pressed_region_not_the_rows_centre(qapp):
    """A press on the "..." must emit the signal AT that region, so the menu opens to its right.

    Owner, 2026-12-02, third report: "нужно таки разобраться почему контесктное меню не хочет открываться вправо поверх
    превью". Measured live: a press on the "..." at global (572,136) emitted (356,135) - the ROW's centre - and the menu
    landed at (358,137), inside the 500 px column. The toolkit placed it correctly; the anchor was wrong. The region's
    centre is right of the row's centre and, mapped through the list, puts the menu's left edge at/after the press.
    """
    from src.ui.queue_rows import QUEUE_REGION_MENU, QUEUE_REGION_TITLE

    _tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job())
    table.refresh()
    _settle(qapp)
    row = table.row_at(0)
    assert row is not None
    seen: list = []
    table.customContextMenuRequested.connect(lambda point: seen.append(point))

    row._on_region(QUEUE_REGION_MENU)
    _settle(qapp)
    assert seen, "the menu region emitted nothing"
    menu_point = seen[-1]
    menu_rect = row.region_rect(QUEUE_REGION_MENU)
    row_centre = row.rect().center()
    assert menu_point.x() > row_centre.x(), (
        f"the menu anchored at {menu_point.x()}: that is the row's centre, not the pressed region "
        f"({menu_rect.center().x()})"
    )
    assert abs(menu_point.x() - menu_rect.center().x()) <= 2, (
        f"the menu anchored at {menu_point.x()} instead of the region's own x ({menu_rect.center().x()})"
    )
    # ... and a press elsewhere still selects: the anchor change did not move the row's other jobs.
    row._on_region(QUEUE_REGION_TITLE)
    _settle(qapp)
    assert queue.selectedRows() == [0]
