"""The Render Queue tab builds the SAME table widget as the video-info card - one renderer, not two.

The user (2026-12-02, screenshot of the Render Queue tab): *"ты на вкладке render queue оставил прошлый дизайн. То
есть то что в process tab это не то же самое, что в render queue tab? Это что за выполнение двойной работы? Нужно
исправлять и выделять это в отдельный виджет в аппе с апи каким-никаким"*.

The tab used to paint `TextListWidget` rows through a painter while the card drew one toolkit `Button` per row. Both
hosts build `RenderQueueTable` now. What this file pins:

* **one class, two hosts.** `type(tab.renderQueueListWidget) is type(page.infoQueueRows) is RenderQueueTable`, at the
  same row height - a table that went back to a painted list, or a second table class, fails here;
* **a row states the job.** Title, resolution/frame rate, the pipeline and its container, the status column - from the
  queue's own fields, not from a string that happens to be on screen;
* **one plate per row.** Selection is ONE full-row region behind the content - not one capsule per column (the
  user's "а нахер оно всё выделяется когда контекстное меню открыто?") - and the way out of a selection is the
  list's own `clearSelection()`, reached by a press below the rows. The POINTER paints nothing on the cell: the row's
  only hover plates are the folder glyph and the "...", each on its own region (2026-12-02, reversing the
  previous wave's common row hover);
* **selecting a row reaches the MODEL.** `queue.selectedRows()` answers for a click on the tab's row (that is what the
  context menu's Properties/Pause/Cancel/Remove read), and extended mode takes Ctrl and Shift;
* **`refresh()`/`update()` restate a live row** without rebuilding it (progress is a model change, not a row edit);
* **the old list's call surface still works** - `count`, `selectedRows`, `setSelectedRows`, `currentRowChanged`,
  `customContextMenuRequested` - because the model, the capture channel and `ProcessTab` are written against it.

Runs offscreen: the thumbnail, the badge and the elision at the card's 480 px are `LIVE-PROOF WANTED` in `DONE.md`.
"""

from __future__ import annotations

import sys
import time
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

from src.ui.text import i18n
from src.ui.render.RenderQueue import RenderQueue  # noqa: E402
from src.ui.widgets.queue_table import (  # noqa: E402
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
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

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
    from sli_ui_toolkit.managers import UiScale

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
    assert text.props == "● Interpolate 2x (interp.pth)  ● Upscale 2x (upscale.pth) · MKV", (
        "every stage that will run names its model FILE - not the upscaler alone")
    assert text.props_short == "● Interpolate 2x  ● Upscale 2x · MKV", (
        "the short form the row falls back to when the names do not fit")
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


def test_a_cancelled_row_states_itself_and_has_no_chip(qapp):
    """A cancelled job keeps its row (2026-12-03) and says so: the status column reads "Cancelled", the
    percentage chip is gone - a stopped bar is not a measurement of anything current."""
    tab_page, table, queue = _wired_tab(qapp)
    job = _job()
    queue.add(job)                 # `add` attaches the job's JobState
    job.state.status = "cancelled"
    job.state.progress = 0.42
    table.refresh()
    _settle(qapp)

    text = table.row_at(0).row_text()
    assert text.status_top == "Cancelled"
    assert text.percent == "", "a cancelled row must not carry a progress chip"


def test_shift_extends_ctrl_toggles_and_a_wobble_is_not_a_band(qapp):
    """(2026-12-09) the user's report: shift "sometimes extends, sometimes collapses", and several rows could be
    selected with no modifier at all.

    Three behaviours, each its own failure: a plain press collapses to one row and becomes the anchor; a Shift press
    extends from that anchor; a Ctrl press toggles one row. The press's MODIFIERS travel from the row to the model's
    list, which is what makes the same gesture work on the compact card (a mirrored table).
    """
    from PySide6.QtCore import Qt

    page = _tab_page(qapp)
    table = page.renderQueueListWidget
    _wired = table.set_rows([f"D:/videos/c{i}.mkv" for i in range(5)])
    _settle(qapp)

    table.select(1)
    assert table.selectedRows() == [1], "a plain press must collapse to one row"
    table.select(3, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert table.selectedRows() == [1, 2, 3], "shift must extend from the row the plain press landed on"

    table.select(0)
    table.select(2, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert table.selectedRows() == [0, 1, 2], "the anchor is the LAST plain press, not the first"

    table.select(4, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert table.selectedRows() == [0, 1, 2, 4], "ctrl adds the row without dropping the rest"
    table.select(4, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert table.selectedRows() == [0, 1, 2], "ctrl on a selected row takes it out"


def test_a_right_click_opens_the_menu_for_the_row_under_the_cursor(qapp):
    """The menu's Pause/Cancel/Remove act on the SELECTION, so a right click must select its own row first.

    (2026-12-03) the pause/cancel rows looked missing from the queue's menu. They were there and DISABLED - a
    right click on an unselected row left `selectedRows()` empty (and aimed every action at somebody else's row). The
    card's `open_menu` always selected first; this pins the tab's half of that rule.
    """
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QCursor

    tab_page, table, queue = _wired_tab(qapp)
    for index in range(3):
        queue.add(_job(f"D:/videos/clip_{index}.mkv"))
    table.refresh()
    _settle(qapp)
    table.select(2)
    _settle(qapp)
    assert queue.selectedRows() == [2]

    body = table._body.widget()
    target = QPoint(20, table.body().row_top(1) + table.row_height() // 2)   # the SECOND row
    QCursor.setPos(body.mapToGlobal(target))
    opened: list = []
    table.customContextMenuRequested.connect(lambda point: opened.append(point))

    table._on_row_right_clicked()
    _settle(qapp)

    assert queue.selectedRows() == [1], "the right-clicked row is the one the menu acts on"
    assert opened, "no menu request was emitted"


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
    # Contract change (2026-12-22): opening the "..." menu does NOT select the row; the menu is addressed to the row
    # that asked through `_last_queue_menu_row` while the model's selection and current row stay untouched.
    assert queue.selectedRows() == [], "the '...' must not select the row it opened the menu for"
    assert table.currentRow() == -1
    assert table._last_queue_menu_row == 0, "the host still knows which row's menu this is"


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
    from src.ui.widgets.queue_table import RenderQueueTable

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
    from sli_ui_toolkit.widgets import get_variant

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
    from src.ui.widgets.queue_table import QUEUE_REGION_PLATE

    return next(region for region in row.regions() if region.id == QUEUE_REGION_PLATE)


def _edge_run(row):
    """The row's bottom edge as painted, from inside the rounded corners - ONE colour when the cell is one plate.

    Read off `grab()`, which renders the toolkit's pipeline on the offscreen platform (the QRhi preview is the thing
    that goes black, not this). `y = height - 2` is below the thumbnail (36 px tall, centred), the badge (18 px) and
    every text baseline, so the only thing that can paint there is a row-wide background. Per-region plates leave the
    column GAPS at their natural colour, which splits this run.
    """
    from src.ui.widgets.queue_table import QUEUE_ROW_RADIUS_PX

    image = row.grab().toImage()
    y = row.height() - 2
    run = []
    for x in range(QUEUE_ROW_RADIUS_PX + 2, row.width() - QUEUE_ROW_RADIUS_PX - 2):
        colour = image.pixelColor(x, y)
        run.append((colour.red(), colour.green(), colour.blue(), colour.alpha()))
    return run


def test_a_press_on_the_row_starts_no_wash(qapp):
    """The row's own regions refuse the press ripple (2026-12-03).

    The toolkit draws a ripple over the region GROUP's united rect, so a press anywhere on the row washed the WHOLE
    row - the percentage chip's plate included - and on fast clicks the chip's backdrop read as a flicker. The row
    selects on the press; the wash only repainted its contents. The two sub-controls keep theirs: they are not in the
    row's group and carry a ripple of their own.

    A row is built directly here (not through a wired tab): this is the ROW's own declaration, and one more page of
    widgets in this file is one more chance for the offscreen platform to die mid-run.
    """
    from src.ui.widgets.queue_table import (
        QUEUE_REGION_MENU,
        QUEUE_REGION_PATH_ICON,
        QUEUE_REGION_PLATE,
        QUEUE_ROW_GROUP,
        QueueRowButton,
        QueueRowColors,
        QueueRowMetrics,
        QueueRowText,
    )

    row = QueueRowButton(None, index=0, metrics=QueueRowMetrics(),
                         text=QueueRowText(title="a job"), colors=QueueRowColors(), source=None)
    group = [region for region in row.regions() if region.group == QUEUE_ROW_GROUP]
    assert group, "the row lost its region group"
    washing = [region.id for region in group if getattr(region, "ripple", True)]
    assert washing == [], f"row regions still wash the cell on a press: {washing}"
    assert QUEUE_REGION_PLATE in [region.id for region in group]

    # The two sub-controls are their own groups, so their press feedback is untouched.
    for region_id in (QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON):
        region = row._region_by_id(region_id)
        assert region is not None and region.group is None, region_id
        assert getattr(region, "ripple", True) is True, f"{region_id} lost its own press feedback"


def test_a_hover_anywhere_in_the_row_paints_nothing(qapp):
    """The pointer over the CELL paints no plate - the row's hover was reversed on 2026-12-02.

(2026-12-02) The regions still share one
    `group`, so the toolkit mirrors HOVERED across the cell (that is why moving title -> status is not a flicker), but
    `QUEUE_REGION_PLATE` carries no `hover_color` and no other content region does either. Red before: the plate
    resolved `[hover]` and the bottom edge of the hovered row was the hover wash.
    """
    from PySide6.QtCore import QPointF
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import ButtonState

    from src.ui.widgets.queue_table import (
        QUEUE_REGION_MENU,
        QUEUE_REGION_PATH_ICON,
        QUEUE_REGION_PLATE,
        QUEUE_REGION_STATUS,
        QUEUE_REGION_THUMB,
        QUEUE_REGION_TITLE,
        QueueRowColors,
    )

    table, _queue, row = _one_row(qapp)
    hover = QColor("#4a4a4a")
    table.set_colors(QueueRowColors(selected=QColor("#2f5f8f"), hover=hover))
    _settle(qapp)
    tm = ThemeManager.get_instance()
    plate = _plate_of(row)
    assert plate.hover_color is None, "the row's plate carries a hover colour again"

    painted = []
    for region_id in (QUEUE_REGION_TITLE, QUEUE_REGION_STATUS):
        row._update_hover_region(QPointF(row.region_rect(region_id).center()))
        _settle(qapp)
        assert row._hovered_region == region_id, "the pointer was not over the region the test aimed at"
        assert ButtonState.HOVERED in row.region_states(QUEUE_REGION_PLATE), (
            "the group mirror stopped working: the pointer must still reach the plate's state")
        assert _region_layers(row, plate, tm, frozenset({ButtonState.HOVERED})) == [], (
            "the plate paints a background under the pointer")
        for region in row.regions():
            # the thumbnail paints its own image at rest; the two sub-controls own the row's only hover plates and
            # are in their own groups, so a pointer here must not even mark them hovered.
            if region.id in (QUEUE_REGION_THUMB, QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON):
                continue
            assert region.hover_color is None, f"{region.id} carries a hover colour"
            assert hover not in _region_layers(row, region, tm, frozenset({ButtonState.HOVERED})), (
                f"{region.id} paints the hover colour")
        for sub_control in (QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON):
            assert ButtonState.HOVERED not in row.region_states(sub_control), (
                f"a pointer on {region_id} also lit {sub_control}")
        painted.append(_edge_run(row))

    assert len(set(painted[0])) == 1, f"the hovered row's bottom edge is split: {sorted(set(painted[0]))[:4]}"
    assert painted[0][0] != (hover.red(), hover.green(), hover.blue(), 255), "the hovered row painted a hover plate"
    assert painted[0] == painted[1], "the title and the status painted two different hover rects"


def test_each_region_states_its_own_fact_in_its_tooltip(qapp, monkeypatch):
    """One row, five facts: the name, the resolution, the path, the folder glyph's job and the "..."'s job.

    (2026-12-02). The cell used to answer the job's state line for every point of itself (`queue_tooltip`). Red
    before: every region's tooltip was that one line, so the path showed a status.
    """
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QHelpEvent

    from src.ui.widgets.queue_table import adapter as queue_adapter
    from src.ui.widgets.queue_table import QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON, QUEUE_REGION_TITLE
    from src.ui.widgets.queue_table.text import _tooltip_path

    _table, _queue, row = _one_row(qapp)
    _settle(qapp)
    text = row.row_text()
    title_rect = row.region_rect(QUEUE_REGION_TITLE)

    title_point = QPointF(title_rect.center().x(), 2)
    # the title block's second line starts where the name row's share of the band ends
    meta_point = QPointF(title_rect.center().x(), title_rect.height() - 2)

    assert row.tooltip_at(title_point) == "Clip.mkv", "the name region states something other than the file's name"
    assert row.tooltip_at(meta_point) == "1920 × 1080px, 30 FPS", (
        f"the resolution region states {row.tooltip_at(meta_point)!r}")
    assert row.tooltip_at(row.region_rect("path").center()) == "D:/videos/Clip.mkv", (
        "the path region does not state the full path")
    assert row.tooltip_at(row.region_rect(QUEUE_REGION_PATH_ICON).center()) == "Open the folder"
    assert row.tooltip_at(row.region_rect(QUEUE_REGION_MENU).center()) == "Queue menu"

    facts = [row.tooltip_at(title_point), row.tooltip_at(meta_point),
             row.tooltip_at(row.region_rect("path").center()),
             row.tooltip_at(row.region_rect(QUEUE_REGION_PATH_ICON).center()),
             row.tooltip_at(row.region_rect(QUEUE_REGION_MENU).center())]
    assert len(set(facts)) == len(facts), f"two regions state the same fact: {facts}"
    assert text.tooltip and text.tooltip not in facts, "a region still answers the row's status line"
    # ... while the row keeps its OWN line for the cell's bare areas (the whole-cell tooltip is not dropped)
    assert row.toolTip() == text.tooltip

    # the event path: a ToolTip event at the glyph is shown through the one module-level hook
    shown: list[tuple] = []
    monkeypatch.setattr(queue_adapter, "_show_tooltip", lambda widget, pos, tip: shown.append((widget, tip)))
    icon_point = row.region_rect(QUEUE_REGION_PATH_ICON).center().toPoint()
    event = QHelpEvent(QEvent.Type.ToolTip, icon_point, row.mapToGlobal(icon_point))
    assert row.event(event) is True, "the row did not consume its own tooltip event"
    assert shown and shown[-1][0] is row and shown[-1][1] == "Open the folder", f"the glyph showed {shown}"

    # a path is trimmed only when it is genuinely huge, and with the row's own elision rule
    long_path = "D:/" + "a_very_long_folder_name/" * 40 + "clip.mkv"
    trimmed = _tooltip_path(long_path)
    assert trimmed != long_path and trimmed.endswith("\u2026"), "a huge path was not trimmed"
    assert _tooltip_path("D:/videos/Clip.mkv") == "D:/videos/Clip.mkv"



    """The "..." and the folder glyph own one hover plate each - and nothing else in the row paints on hover.

(2026-12-02) Both keep their jobs (queue menu /
    reveal the file) and each is its OWN region group, so a pointer on the title never lights them and a pointer on
    one never lights the other. Red before: both carried no `hover_color` at all (the common row plate covered them).
    """
    from PySide6.QtCore import QPointF
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import ButtonState

    from src.ui.widgets import queue_table
    from src.ui.widgets.queue_table import (
        QUEUE_REGION_MENU,
        QUEUE_REGION_PATH_ICON,
        QUEUE_REGION_PLATE,
        QUEUE_REGION_TITLE,
        QueueRowColors,
    )

    table, _queue, row = _one_row(qapp)
    chosen, hover = QColor("#2f5f8f"), QColor("#4a4a4a")
    table.set_colors(QueueRowColors(selected=chosen, hover=hover))
    _settle(qapp)
    tm = ThemeManager.get_instance()
    by_id = {region.id: region for region in row.regions()}

    for region_id in (QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON):
        region = by_id[region_id]
        assert region.hover_color == hover, f"{region_id} lost its own hover plate"
        row._update_hover_region(QPointF(row.region_rect(region_id).center()))
        _settle(qapp)
        assert row._hovered_region == region_id, "the pointer was not over the sub-control the test aimed at"
        assert ButtonState.HOVERED in row.region_states(region_id), f"{region_id} is not hovered"
        assert _region_layers(row, region, tm, frozenset({ButtonState.HOVERED})) == [hover], (
            f"{region_id} does not paint its hover plate")
        assert ButtonState.HOVERED not in row.region_states(QUEUE_REGION_PLATE), (
            f"hovering {region_id} also lit the row's cell")
        other = QUEUE_REGION_PATH_ICON if region_id == QUEUE_REGION_MENU else QUEUE_REGION_MENU
        assert ButtonState.HOVERED not in row.region_states(other), (
            f"hovering {region_id} also lit {other}")

    # ... and the cell does not light them: a pointer on the title leaves both sub-controls at rest.
    row._update_hover_region(QPointF(row.region_rect(QUEUE_REGION_TITLE).center()))
    _settle(qapp)
    for region_id in (QUEUE_REGION_MENU, QUEUE_REGION_PATH_ICON):
        assert ButtonState.HOVERED not in row.region_states(region_id), (
            f"a pointer on the title lit {region_id}")

    asked: list[tuple] = []
    monkeypatch.setattr(queue_table.QueueRowSource, "open_menu",
                        lambda self, index, anchor, point=None: asked.append((index, anchor)))
    opened: list[int] = []
    monkeypatch.setattr(queue_table.QueueRowSource, "open_folder",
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

    from src.ui.widgets.queue_table import QueueRowColors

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

(2026-12-02) The opener
    is the app's own `Util.open_folder` behind `adapter._reveal_folder`, and a directory that is gone is a no-op: a
    queue points at files on disks that get unmounted.
    """
    from src.ui.widgets import queue_table
    from src.ui.widgets.queue_table import adapter as queue_adapter

    video = tmp_path / "clip1440_20s.mkv"
    video.write_bytes(b"")
    tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job(str(video)))
    table.refresh()
    _settle(qapp)

    opened: list[str] = []
    monkeypatch.setattr(queue_adapter, "_reveal_folder", opened.append)

    table.row_at(0)._on_region(queue_table.QUEUE_REGION_PATH_ICON)
    assert opened == [str(tmp_path)], f"the folder glyph opened {opened} instead of the video's folder"

    queue.add(_job(str(tmp_path / "removed" / "clip.mkv")))
    table.refresh()
    _settle(qapp)
    table.row_at(1)._on_region(queue_table.QUEUE_REGION_PATH_ICON)
    assert opened == [str(tmp_path)], "a missing directory still opened something"


def test_the_other_regions_still_select_and_open_the_menu(qapp, monkeypatch):
    """The two sub-controls did not swallow the row's own jobs: a press on the body selects, "..." asks the menu."""
    from src.ui.widgets import queue_table

    tab_page, table, queue = _wired_tab(qapp)
    for index in range(2):
        queue.add(_job(f"D:/videos/clip_{index}.mkv"))
    table.refresh()
    _settle(qapp)
    row = table.row_at(1)

    asked: list[tuple] = []
    monkeypatch.setattr(queue_table.QueueRowSource, "open_menu",
                        lambda self, index, anchor, point=None: asked.append((index, anchor)))

    row._on_region(queue_table.QUEUE_REGION_TITLE)
    _settle(qapp)
    assert queue.selectedRows() == [1], "a press on the row's body stopped reaching the model"

    row._on_region(queue_table.QUEUE_REGION_MENU)
    assert asked and asked[0][0] == 1, "the \"...\" region stopped asking for the queue's menu"


def test_a_selected_row_paints_exactly_one_plate_the_size_of_the_row(qapp):
    """Selection is ONE rect: the row's full box, in the exact colour - not one capsule per region.

    (2026-12-02) with the context menu open: *"а нахер оно всё выделяется когда контекстное меню открыто?"* The
    row stated its selection with `set_override_bg_color`, and a BUTTON-level override is inherited by EVERY region
    (`DrawContext.effective_override_bg`), so the thumb, title, props, path, status, badge and "..." each painted a
    rounded capsule and the gaps between them read as "everything is highlighted".

    Red before: `row._override_bg_color` is set and every region resolves `[chosen]`; the bottom edge is split by the
    column gaps. Now the plate is the only region carrying it, and the edge is one unbroken run.
    """
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.widgets.queue_table import QUEUE_REGION_PLATE, QueueRowColors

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

    from src.ui.widgets.queue_table import QUEUE_REGION_PLATE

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

(2026-12-02) A selected row stays
    selected after the context menu closes (that is the model, not paint), so the question is what MOVES it: a press on
    the empty area below the rows does, exactly like the list this table replaced. Red before: the press fell through
    the event filter and the plate stayed.
    """
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    from src.ui.widgets.queue_table import QUEUE_REGION_PLATE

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
    from src.ui.widgets.queue_table import QueueRowColors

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

    (2026-12-02) third report: "нужно таки разобраться почему контесктное меню не хочет открываться вправо поверх
    превью". Measured live: a press on the "..." at global (572,136) emitted (356,135) - the ROW's centre - and the menu
    landed at (358,137), inside the 500 px column. The toolkit placed it correctly; the anchor was wrong. The region's
    centre is right of the row's centre and, mapped through the list, puts the menu's left edge at/after the press.
    """
    from src.ui.widgets.queue_table import QUEUE_REGION_MENU, QUEUE_REGION_TITLE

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
    # The signal is in the TABLE's coordinates and the region rect is the ROW's: the row is inset inside the table's
    # frame (the frame's air), so the region's centre is mapped through the row rather than assumed to share an origin.
    region_x = row.mapTo(table, menu_rect.center().toPoint()).x()
    row_centre = row.mapTo(table, row.rect().center()).x()
    assert menu_point.x() > row_centre, (
        f"the menu anchored at {menu_point.x()}: that is the row's centre, not the pressed region ({region_x})"
    )
    assert abs(menu_point.x() - region_x) <= 2, (
        f"the menu anchored at {menu_point.x()} instead of the region's own x ({region_x})"
    )
    # ... and a press elsewhere still selects: the anchor change did not move the row's other jobs.
    row._on_region(QUEUE_REGION_TITLE)
    _settle(qapp)
    assert queue.selectedRows() == [0]


# --- 10. the percentage badge's plate: a chip of its own, from the FIRST restate ------------------


def _badge_region(row):
    from src.ui.widgets.queue_table import QUEUE_REGION_BADGE

    return next(region for region in row.regions() if region.id == QUEUE_REGION_BADGE)


def _running_job(name: str, percent: float = 0.4):
    """A job whose state ALREADY states `percent` before any row is built for it (the user's 40 % case)."""
    from src.ui.render.RenderQueue import JobState

    job = _job(name)
    job.state = JobState(status="rendering", progress=percent, started_mono=time.monotonic() - 10.0)
    return job


def _painted_chip(row):
    """The pixel the badge's plate paints at its own top edge (above the text, inside the rounded square)."""
    rect = row.region_rect(_badge_region(row).id)
    image = row.grab().toImage()
    colour = image.pixelColor(int(rect.center().x()), int(rect.y()) + 2)
    return (colour.red(), colour.green(), colour.blue())


def test_a_job_already_at_40_percent_shows_the_badge_plate_on_its_first_row(qapp):
    """(2026-12-02) 

    A row is built for a job that is ALREADY at 40 %: the chip must be there with the text, with no selection and no
    percent change to wait for. Red before the fix in two ways at once: the region's effective override resolved to
    the same token the SELECTION plate uses, so the chip was indistinguishable from the row (and vanished under the
    selection plate), and a restate that did not move the percent string could leave the override unstated.
    """
    from sli_ui_toolkit.theme import ThemeManager

    _tab_page, table, queue = _wired_tab(qapp)
    queue.add(_running_job("D:/videos/already_running.mkv", 0.4))
    table.refresh()
    _settle(qapp)
    row = table.row_at(0)
    assert row is not None, "the table built no row for its one-job queue"
    assert row.row_text().percent == "40%"
    assert row.row_text().selected is False, "the chip must not need a selection"

    badge = _badge_region(row)
    chip = table._colors.badge_bg
    assert chip is not None, "the host resolved no badge colour at all"
    assert badge.override_bg_color == chip, "the badge region carries no plate colour"
    assert [button_row.text for button_row in row.region_rows(badge.id)] == ["40%"], (
        "the badge states no percentage beside its plate")
    # the paint pass reads `DrawContext.effective_override_bg` (the region's, else the button's): the chip is the
    # colour it will actually paint, not just a field nobody reads.
    assert _region_layers(row, badge, ThemeManager.get_instance()) == [chip]
    painted = _painted_chip(row)
    assert painted == (chip.red(), chip.green(), chip.blue()), (
        f"the badge rect paints {painted}, not its plate {chip.name()}")


def test_a_percent_that_arrives_later_puts_the_chip_on_and_a_still_percent_keeps_it(qapp):
    """0 % -> 40 % is a plate; a refresh at the same 40 % must not take it away again.

    The row is built while the job is pending (no percent, no chip). The percent then arrives through the same
    `refresh()` the render pass calls - and the restate that follows it (the model's own `update()`, a selection, a
    resize) must leave the chip alone, because a percent that did not move is still a percent.
    """
    _tab_page, table, queue = _wired_tab(qapp)
    job = _job("D:/videos/later.mkv")
    queue.add(job)
    table.refresh()
    _settle(qapp)
    row = table.row_at(0)
    assert row.row_text().percent == ""
    assert _badge_region(row).override_bg_color is None, "a pending row painted a plate with no percent to plate"

    job.state.status = "rendering"
    job.state.progress = 0.4
    job.state.started_mono = time.monotonic() - 10.0
    table.refresh()
    _settle(qapp)
    chip = table._colors.badge_bg
    assert row.row_text().percent == "40%"
    assert _badge_region(row).override_bg_color == chip, "the arriving percent did not bring its plate"
    assert _painted_chip(row) == (chip.red(), chip.green(), chip.blue())

    # the same number again, through the app's own repaint call (`ProcessTab.refreshQueueRows` -> `update()`):
    # the restate must not drop the plate
    table.update()
    _settle(qapp)
    assert _badge_region(row).override_bg_color == chip, "a restate at an unchanged percent dropped the plate"
    assert [button_row.text for button_row in row.region_rows(_badge_region(row).id)] == ["40%"]

    # ... and neither does a selection, which restates the row without touching the percent
    table.select(0)
    _settle(qapp)
    assert row.row_text().percent == "40%"
    assert _badge_region(row).override_bg_color == chip, "selecting the row dropped the badge's own plate"


def test_the_tab_and_the_card_resolve_a_chip_clear_of_their_own_surface(qapp):
    """Each host's chip (and selection plate) steps clear of ITS ground; the hosts need not agree with each other.

    The grounds differ - the tab's `dialog.background`, the card's `surface.list`, which in the dark look IS
    the shipped selection colour - so the card climbs one rung higher for both plates. The chip never resolves
    its host's SELECTION colour (the old borrowing made it invisible on the card), and the card's selected
    plate must differ from the card's ground (measured 2026-12-13: it used to equal it exactly).
    """
    from PySide6.QtGui import QColor
    from sli_ui_toolkit.theme import ThemeManager

    tab_page = _tab_page(qapp)
    card_page = _card_widget(qapp)
    tab_table = tab_page.renderQueueListWidget
    card_table = card_page.infoQueueRows

    tab_chip = tab_table._colors.badge_bg
    card_chip = card_table._colors.badge_bg
    assert tab_chip is not None and card_chip is not None, "a host resolves no badge colour"
    assert tab_chip != tab_table._colors.selected, "the tab chip IS its selection colour - it disappears when selected"
    assert card_chip != card_table._colors.selected, "the card chip IS its selection colour - it disappears when selected"

    manager = ThemeManager.get_instance()
    tab_ground = QColor(manager.get_color("dialog.background"))
    card_ground = QColor(manager.get_color("surface.list"))
    assert tab_table._colors.selected != tab_ground, "the tab's selected plate IS its ground - selection invisible there"
    assert card_table._colors.selected != card_ground, "the card's selected plate IS its plate - selection invisible there"
    if card_ground.lightness() < 128:  # the dark look, where the two grounds differ by exactly the selected rung
        assert card_table._colors.selected != tab_table._colors.selected, (
            "both hosts paint the same selected plate although their grounds differ by a rung - "
            "the card's plate must step clear of its own ground, not the tab's")
    for chip, ground in ((tab_chip, tab_ground), (card_chip, card_ground)):
        assert abs(chip.lightness() - ground.lightness()) >= 4, (
            f"the chip is {chip.name()} on ground {ground.name()}: not a plate, a smudge")


# --- 11. the frame: one rounded plate, the rows inside it, and a band that stays in the list -------


def test_the_tables_plate_is_the_content_plates_rounded_one_and_the_body_paints_none(qapp):
    """The table owns the plate (rounded like the log's console frame); the body is transparent, the card keeps its own.

    2026-12-02 (a tall crop of the tab's table): the frame is square. It was the BODY's - a `SurfaceScrollArea`
    stylesheet fill, which a `QAbstractScrollArea` cannot paint any other way, and a stylesheet fill cannot be rounded.
    The table paints it now, at `CONTENT_PLATE_RADIUS_PX` scaled like every plate, and hands the body
    `surface_token=None` so one plate shows instead of two. The card already passed `surface_token=None` (its
    `SurfacePanel` is the plate) - that decision must not become a second plate inside the first.
    """
    from sli_ui_toolkit.managers import scaled_px

    from src.ui.layout.layout_metrics import CONTENT_PLATE_RADIUS_PX

    tab_table = _tab_page(qapp).renderQueueListWidget
    card_table = _card_widget(qapp).infoQueueRows

    assert tab_table.paints_plate() is True, "the tab's table paints no frame at all"
    assert tab_table.body()._surface_token is None, "the body still paints its own square plate"
    # 2026-12-10: the corner is the CONTENT PLATE's number, not the row card's - the queue's plate read 6 against
    # the log console's 10 and the two tabs' plates disagreed by eye. The rows keep their own card radius; the
    # plate's corners sit outside the row inset, so nesting is unaffected.
    assert tab_table.plate_radius() == max(0, int(scaled_px(CONTENT_PLATE_RADIUS_PX))), (
        "the table's radius is not the content plate's number")
    assert tab_table.plate_radius() > 0, "a zero radius is the square plate this fixes"

    assert card_table.paints_plate() is False, "the card's table added a second plate inside the card's"
    assert card_table.body()._surface_token is None


def test_the_frame_is_painted_rounded_not_square(qapp):
    """A pixel proof: the plate's own corners are cut, its middle is filled - a square plate fills both.

    `surface.list` is used as the token because it is NOT the palette's Window colour, so a corner left unpainted by
    the rounded path reads as the difference instead of blending into the same dark.
    """
    from PySide6.QtGui import QColor
    from sli_ui_toolkit.theme import ThemeManager

    from src.ui.widgets.queue_table import RenderQueueTable

    _toolkit(qapp)
    table = RenderQueueTable(surface_token="surface.list")
    table.resize(240, 120)
    table.show()
    _settle(qapp)
    try:
        plate = QColor(ThemeManager.get_instance().get_color("surface.list"))
        image = table.grab().toImage()
        corner = image.pixelColor(0, 0)
        middle = image.pixelColor(table.width() // 2, table.height() - 2)
        assert (middle.red(), middle.green(), middle.blue()) == (plate.red(), plate.green(), plate.blue()), (
            f"the plate does not fill the table: {middle.name()} vs {plate.name()}")
        assert (corner.red(), corner.green(), corner.blue()) != (plate.red(), plate.green(), plate.blue()), (
            "the plate's corner is square")
    finally:
        table.deleteLater()


def test_the_rows_sit_inside_the_frame_and_the_band_shares_the_inset(qapp):
    """The row box is narrowed by the frame's air on BOTH sides, and the band is narrowed with it.

    2026-12-02 (the same crop): the thumbnail starts at the frame's edge and the "..." ends at it. The air is
    `metrics.inset` (the row's own), applied by the table's layout, so the band above the rows is narrowed by the same
    amount and both still compute `queue_row_columns()` from the width they are given - the caption stays on the column
    it names (that is `test_queue_header_strip`'s assertion, which now runs over an inset band).
    """
    from PySide6.QtCore import QPoint

    from src.ui.widgets.queue_table import QueueRowMetrics

    _tab_page, table, queue = _wired_tab(qapp)
    queue.add(_job())
    table.refresh()
    table.resize(880, 220)
    _settle(qapp)
    metrics = QueueRowMetrics.resolve()
    row = table.row_at(0)
    assert row is not None

    # The row IS the plate's width - no side air (reported 2026-12-10: two margins read as content that never reaches
    # the plate). It ends at the VIEWPORT's edge: the body holds the scrollbar's strip in every state, so the last
    # few pixels of the plate belong to the bar rather than to the row. The captions band spans the same box, which is
    # what keeps a caption over its column.
    from sli_ui_toolkit.managers import scaled_px

    from src.ui.widgets.queue_table import QUEUE_ROW_SPAN_PX

    span = int(scaled_px(QUEUE_ROW_SPAN_PX))
    strip = table.body().scrollbar_width()
    assert row.mapTo(table, QPoint(0, 0)).x() == span, (
        f"the row starts at {row.mapTo(table, QPoint(0, 0)).x()} px, not at its {span} px span")
    assert row.mapTo(table, QPoint(row.width(), 0)).x() == table.width() - span - strip, (
        "the row ends one span and one strip short of the frame")
    band = table.header()
    # The band keeps the plate's width (the strip stays on its edge) and SHIFTS its captions by the span instead.
    assert band.width() == table.width(), "the band lost the plate's width"
    assert band._row_span == span, "the band does not know the cells' span"


def test_the_selection_band_never_paints_outside_the_lists_viewport(qapp):
    """A drag that leaves the viewport is CLIPPED to it - and still selects every row it passed.

    (2026-12-02). The band widget's rect used to be the drag's own rect in
    viewport coordinates, so a drag off the list asked it to cover the page around the list. The band's GEOMETRY is the
    drag intersected with the viewport now; the hit-test still uses the raw drag rect, which is why the last row is
    still selected.
    """
    from PySide6.QtCore import QRect

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(3):
        queue.add(_job(f"D:/videos/band_{index}.mkv"))
    table.refresh()
    table.resize(880, 200)
    _settle(qapp)
    viewport = QRect(table.body().viewport().rect())
    assert not viewport.isEmpty(), "the body has no viewport to clip against"

    # a drag that starts inside the list and ends far outside it (down and to the right)
    drag = QRect(10, 4, 4000, 4000)
    table._on_band_update(drag)
    _settle(qapp)
    band = table._band.band_rect()
    assert not band.isEmpty(), "the band vanished inside the viewport"
    assert viewport.contains(band), f"the band {band} paints outside the viewport {viewport}"
    assert viewport.contains(table._band.geometry()), (
        f"the band widget {table._band.geometry()} paints outside the viewport {viewport}")

    # the SELECTION is not clipped: every row the drag passed is selected
    assert table.selection() == [0, 1, 2], f"the clipped band lost rows: {table.selection()}"

    table._on_band_finish(drag)
    _settle(qapp)
    assert table._band.band_rect().isEmpty(), "the band stayed painted after the drag ended"


# --- 2. the next video's row never paints the previous job's 100 % (defect 2, 2026-12-08) -----------

def test_the_next_rows_first_paint_is_zero_not_the_finished_jobs_hundred(qapp):
    """The row widget itself: a fresh rendering row states 0 %, never the previous job's finished share.

    The model refuses the stale `1.0` write (see `test_the_next_task_does_not_inherit_...`); this pins the PAINT -
    the percentage chip and the status line the user reads on the row that just became current.

    Breaks it: on the pre-fix model the stale write landed, so this row's `percent` read `100%`.
    """
    _tab_page_, table, queue = _wired_tab(qapp)
    first, second = _job("D:/videos/first.mkv"), _job("D:/videos/second.mkv")
    queue.add(first)
    queue.add(second)
    table.refresh()
    _settle(qapp)

    queue.mark_rendering(first)
    queue.update_progress(first, 0.5)
    queue.mark_finished(first, ok=True)
    assert queue.take_next_pending() is second

    # the GUI tick still carries the previous job's finished frame count on its first pass
    queue.update_progress(second, 1.0)
    table.refresh()
    _settle(qapp)

    text = table.row_at(1).row_text()
    assert text.percent == "0%", f"the second row painted the first job's number: {text.percent!r}"
    assert text.status_bottom != "100%", text.status_bottom


def test_the_selected_row_carries_white_text_on_the_highlight():
    """A selected row's plate is its OWN surface, and the pair has to read.

    Two widgets used to share `list_item.background.focused` (the row and the fps chip) - a change for one repainted the
    other - so the row's plate is `queue.row.selected` now (2026-12-09). Whatever the plate, the row's ink is the theme's
    own text colour and the pair must clear the text bar: white on light grey is what the user kept seeing.
    """
    from src.ui.theme import toolkit_theme

    def _lum(colour):
        def channel(value):
            c = value / 255.0
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        return 0.2126 * channel(colour.red()) + 0.7152 * channel(colour.green()) + 0.0722 * channel(colour.blue())

    for theme, expected in (("dark", "#2c313c"), ("light", "#e8e3d8")):
        palette = toolkit_theme.palette(theme)
        plate = palette["queue.row.selected"]
        value = plate.name().lower()
        assert value == expected, f"{theme}: the selected row paints {value}, not the expected {expected}"
        # The tab's plate must clear the tab's ground (dialog.background). The card's ground IS this colour in
        # the dark look, so the card resolver steps above it per host - pinned in the chip test below.
        assert value != palette["dialog.background"].name().lower(), (
            f"{theme}: the selected plate IS the dialog.background surface - tab selection would be invisible")
        assert "card.chip.background" in palette and "queue.row.selected" in palette
        ink = palette["dialog.text"]
        lighter, darker = max(_lum(ink), _lum(plate)), min(_lum(ink), _lum(plate))
        ratio = (lighter + 0.05) / (darker + 0.05)
        assert ratio >= 4.5, f"{theme}: the selected row reads {ratio:.2f}:1 - white on white"

def test_a_press_on_a_cell_never_starts_a_band(qapp):
    """The band only starts in the AIR: a press on a row belongs to that row.

    (reported 2026-12-10) Dragging from a cell painted a selection band over its neighbours - a press that lands on a
    row must take the row and nothing else. The air is the cells' span, the gap between two cards, the inset above the
    first one and the empty tail.
    """
    from PySide6.QtCore import QEvent, QPoint, QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import Qt

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(6):
        queue.add(_job(f"D:/videos/press_{index}.mkv"))
    table.refresh()
    table.resize(880, 300)
    _settle(qapp)

    body = table.body()
    widget = body.widget()
    started: list = []
    real_start = table._marquee.start

    def spy(point, *args, **kwargs):
        started.append(point)
        return real_start(point, *args, **kwargs)

    table._marquee.start = spy
    try:
        # on the first row
        on_row = QPoint(body.span() + 4, body.row_top(0) + table.row_height() // 2)
        event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(on_row), QPointF(widget.mapToGlobal(on_row)),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        table.eventFilter(widget, event)
        assert not started, f"a press on a cell started the band at {started}"

        # in the cells' span (the air to the left of every card)
        in_span = QPoint(1, body.row_top(2) + table.row_height() // 2)
        event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(in_span), QPointF(widget.mapToGlobal(in_span)),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        table.eventFilter(widget, event)
        assert len(started) == 1, "a press in the cells' span did not start the band"
    finally:
        table._marquee.start = real_start


def test_a_band_takes_only_the_rows_it_covers(qapp):
    """No fallback to the ends: a band above the list selects nothing, a band over rows 2-3 selects exactly those.

    (reported 2026-12-10) A drag that began in the air selected "all the cells in one direction", because an end of the
    band outside a card fell back to the first or the last row.
    """
    from PySide6.QtCore import QRect

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(10):
        queue.add(_job(f"D:/videos/cover_{index}.mkv"))
    table.refresh()
    table.resize(880, 400)
    _settle(qapp)

    body = table.body()
    above = QRect(4, 0, 10, max(1, body.content_inset() - 2))
    assert table._rows_touched_by(above) == set(), "a band in the air above the first card selected rows"

    top_of_2 = body.row_top(2)
    middle_of_3 = body.row_top(3) + table.row_height() // 2
    band = QRect(4, top_of_2 + 2, 10, middle_of_3 - top_of_2)
    assert table._rows_touched_by(band) == {2, 3}, table._rows_touched_by(band)


# --- 8. the air takes the selection off, and a card can be dragged to a new place -------------------


def _press_events(kind, widget, local, *, buttons=None, button=Qt.MouseButton.LeftButton):
    """One synthetic mouse event whose GLOBAL point is the widget's own mapping of `local`.

    The table reads the press in CONTENT space (`_content_pos` maps the global through the body's content widget), so
    an event must carry a truthful global position - a synthetic one with `local == global` lands nowhere.
    """
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    global_point = widget.mapToGlobal(local)
    if buttons is None:
        buttons = Qt.MouseButton.LeftButton if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
    return QMouseEvent(kind, QPointF(local), QPointF(global_point), button, buttons, Qt.KeyboardModifier.NoModifier)


def _send_mouse(widget, kind, local, *, buttons=None):
    from PySide6.QtWidgets import QApplication

    QApplication.sendEvent(widget, _press_events(kind, widget, local, buttons=buttons))


def test_a_press_in_the_gap_between_two_cards_takes_the_selection_off(qapp):
    """The WHOLE air is "click nothing": a press between two cards clears the plate, not only the empty tail.

    (reported 2026-12-10) Only the area below the last row cleared the selection, so a click in the gap between two
    cards or in the cells' span left the selected row highlighted - the list answered a click on nothing with nothing.
    """
    from PySide6.QtCore import QEvent, QPoint

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(5):
        queue.add(_job(f"D:/videos/gap_{index}.mkv"))
    table.refresh()
    table.resize(880, 300)
    _settle(qapp)

    table.select(1)
    _settle(qapp)
    assert table.selectedRows() == [1], table.selectedRows()

    body = table.body()
    content = body.widget()
    gap_y = body.row_top(1) - max(1, body.row_gap() // 2)
    _send_mouse(content, QEvent.Type.MouseButtonPress, QPoint(body.span() + 40, gap_y))
    _settle(qapp)

    assert table.selectedRows() == [], f"a click between two cards left {table.selectedRows()} selected"
    assert queue.selectedRows() == [], "the model still holds a selection the list cleared"


def test_a_drag_from_a_card_carries_a_ghost_and_a_landing_line(qapp):
    """A drag states what travels (a plate under the cursor) and where it lands (a line in the gap).

    The ghost is DRAWN - `queue_drag_ghost_pixmap` - because a snapshot of a toolkit row renders transparent (measured
    2026-12-10). The line lives in the body's viewport, like the marquee band, so it floats above the cards.
    """
    from PySide6.QtCore import QEvent, QPoint

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(6):
        queue.add(_job(f"D:/videos/drag_{index}.mkv"))
    table.refresh()
    table.resize(880, 340)
    _settle(qapp)

    body = table.body()
    content = body.widget()
    row = table.row_at(0)
    start = QPoint(body.span() + 30, body.row_top(0) + table.row_height() // 2)
    _send_mouse(row, QEvent.Type.MouseButtonPress, row.mapFrom(content, start))
    _settle(qapp)

    # past the platform's drag distance, onto the second half of row 2 -> the block lands in front of row 3
    target = QPoint(body.span() + 30, body.row_top(2) + table.row_height() - 2)
    _send_mouse(row, QEvent.Type.MouseMove, row.mapFrom(content, target),
                buttons=Qt.MouseButton.LeftButton)
    _settle(qapp)

    assert table._dragging, "the pointer left the click distance and the drag did not start"
    assert table._ghost is not None and table._ghost.isVisible(), "a drag carries no ghost"
    assert not table._ghost._pixmap.isNull(), "the ghost is empty"
    assert table._drop_line.isVisible(), "the landing has no line"
    assert table._drag_landing == 3, table._drag_landing
    line = table._drop_line.geometry()
    gap_center = body.row_top(3) - max(1, body.row_gap() // 2)
    assert abs(line.center().y() - gap_center) <= 2, (line, gap_center)


def test_a_drop_lands_the_block_where_the_line_stood(qapp):
    """Release commits the move through the MODEL's order - the view never reorders its own names."""
    from PySide6.QtCore import QEvent, QPoint

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(5):
        queue.add(_job(f"D:/videos/drop_{index}.mkv"))
    table.refresh()
    table.resize(880, 340)
    _settle(qapp)
    before = [row.inputFile for row in queue.getQueue()]

    body = table.body()
    content = body.widget()
    row = table.row_at(0)
    start = QPoint(body.span() + 30, body.row_top(0) + table.row_height() // 2)
    _send_mouse(row, QEvent.Type.MouseButtonPress, row.mapFrom(content, start))
    target = QPoint(body.span() + 30, body.row_top(3) + table.row_height() - 2)
    _send_mouse(row, QEvent.Type.MouseMove, row.mapFrom(content, target), buttons=Qt.MouseButton.LeftButton)
    _settle(qapp)
    assert table._drag_landing == 4, table._drag_landing

    _send_mouse(row, QEvent.Type.MouseButtonRelease, row.mapFrom(content, target))
    _settle(qapp)

    after = [row.inputFile for row in queue.getQueue()]
    assert after == [before[1], before[2], before[3], before[0], before[4]], after
    assert table.selectedRows() == [3], f"the dropped row is not the one selected: {table.selectedRows()}"
    assert not table._drop_line.isVisible(), "the landing line stayed after the drop"
    assert table._ghost is None, "the ghost stayed after the drop"


def test_a_drag_inside_a_multi_selection_carries_the_whole_block(qapp):
    """Pressing a row that is part of the selection drags ALL of it - the press does not collapse the block."""
    from PySide6.QtCore import QEvent, QPoint

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(5):
        queue.add(_job(f"D:/videos/block_{index}.mkv"))
    table.refresh()
    table.resize(880, 340)
    _settle(qapp)
    table.setSelectedRows([0, 1])
    _settle(qapp)
    before = [row.inputFile for row in queue.getQueue()]

    body = table.body()
    content = body.widget()
    row = table.row_at(0)
    start = QPoint(body.span() + 30, body.row_top(0) + table.row_height() // 2)
    _send_mouse(row, QEvent.Type.MouseButtonPress, row.mapFrom(content, start))
    target = QPoint(body.span() + 30, body.row_top(4) + table.row_height() - 2)
    _send_mouse(row, QEvent.Type.MouseMove, row.mapFrom(content, target), buttons=Qt.MouseButton.LeftButton)
    _settle(qapp)
    assert table._drag_travel == {0, 1}, table._drag_travel

    _send_mouse(row, QEvent.Type.MouseButtonRelease, row.mapFrom(content, target))
    _settle(qapp)

    after = [row.inputFile for row in queue.getQueue()]
    assert after == [before[2], before[3], before[4], before[0], before[1]], after
    assert table.selectedRows() == [3, 4], table.selectedRows()


def test_rows_can_be_reordered_while_a_pass_runs(qapp):
    """No render lock: the consumer holds the current row object and re-scans by status at
    each take, so dragging a pending row to the top mid-run is seen by the next take."""
    from PySide6.QtCore import QEvent, QPoint

    _tab_page, table, queue = _wired_tab(qapp)
    for index in range(4):
        queue.add(_job(f"D:/videos/locked_{index}.mkv"))
    table.refresh()
    table.resize(880, 300)
    _settle(qapp)
    assert queue.take_next_pending().inputFile.endswith("locked_0.mkv")  # a pass is running it

    body = table.body()
    content = body.widget()
    row = table.row_at(3)
    start = QPoint(body.span() + 30, body.row_top(3) + table.row_height() // 2)
    _send_mouse(row, QEvent.Type.MouseButtonPress, row.mapFrom(content, start))
    target = QPoint(body.span() + 30, body.row_top(0) + 2)
    _send_mouse(row, QEvent.Type.MouseMove, row.mapFrom(content, target), buttons=Qt.MouseButton.LeftButton)
    _settle(qapp)

    assert table._dragging, "a rendering queue refused a drag"
    _send_mouse(row, QEvent.Type.MouseButtonRelease, row.mapFrom(content, target))
    _settle(qapp)
    assert [row.inputFile for row in queue.getQueue()] == [
        "D:/videos/locked_3.mkv", "D:/videos/locked_0.mkv",
        "D:/videos/locked_1.mkv", "D:/videos/locked_2.mkv"]
    assert queue.take_next_pending().inputFile.endswith("locked_3.mkv"), (
        "the reordered row did not become the next take")
