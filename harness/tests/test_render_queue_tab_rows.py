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
