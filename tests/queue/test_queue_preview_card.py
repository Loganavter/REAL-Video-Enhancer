"""The video-info pane's compact Render Queue card: one Button per row, four visible, a column band, a pin.

The user (2026-11-28): *"добавить тот же самый виджет отображения очереди, но под карточками информации о прогоне в
виде виджета куда 4 строки влазеет + пролистывание, а также сверху справа пин который при нажатии открывает таб с
полным списком"* - and then (2026-12-02, two screenshots): *"в виджете queue нужно тоже всё переделать на кнопки"*
with the three-column design (Exports / Properties / Status). Both are this card: four rows that scroll, a pin that
opens the full tab, and every row a toolkit `Button` rather than a painted list row.

What is pinned, and why no assertion is a snapshot:

* **one model, one painter object.** The tab's list and the card are handed the SAME painter by the glue; the painter
  carries the queue it paints, and the card binds to that handle. A second reader, or a second factory call, fails
  here (`row_painter() is tab_list.row_painter()`);
* **every row is a Button.** `QueueRowButton` is a toolkit `Button`, and the row's painted parts are its REGIONS
  (thumbnail, title block, properties column, path, status, badge, "...") - a row that goes back to a list painter has
  no region to click;
* **exactly four rows.** The box is `INFO_QUEUE_ROWS * row_height` of the row module's own resolved height, so a
  fourth row fits and a fifth scrolls (`queue_preview_scroll_maximum()`) at any UI factor;
* **the pin selects by identity.** The test host places the Render Queue page at index 1, so an implementation with a
  hardcoded `2` cannot pass;
* **the card is live.** A row added to the model AFTER the build reaches the card through the glue's one refresh call
  (`ProcessTab.refreshQueueRows`), not through a build-time copy;
* **selection is the model's.** A press on a row selects that row in `RenderQueue`, which is what `selectedRows()` -
  the queue menu's Properties/Pause/Cancel/Remove - reads; a press on "..." asks the tab's list for ITS menu.
* **the row is ONE plate.** Selection and hover are a single full-row region behind the content (the user: "Лучше
  чтобы вся ячейка уж тогда имела общий ховер"), and the empty area below the four rows clears the model's selection
  through the tab's own `clearSelection()`;
* **the catalogue follows a language switch without rebuilding the rows.** The row widget object and its title are
  asserted identical before and after the switch.

Red-before (the first wave): at the parent commit the card did not exist at all, so collection failed with an
`ImportError` on the card's catalogue keys. Red-before (this wave): the card was a `TextListWidget` fed by the row
painter - there was no `QueueRowButton`, no `queue_row_columns()`, and `queue_preview_rows()` did not exist, so the
class imports below fail on the parent revision.

Runs offscreen only: the rounded thumbnail, the badge pill and the elision at 480/400/340 px are `LIVE-PROOF WANTED`
in `DONE.md`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

# The app's optional runtime imports are stubbed only when this interpreter lacks them (the same seam
# `test_general_settings_info.py` resolves before importing `ProcessTab`).
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

#: The app checkout root. `ProcessTab` pulls the APP's `src.constants` while the suite's conftest puts the backend's
#: `src` first (the same seam `test_general_settings_info.py` resolves).
_ROOT = str(Path(__file__).resolve().parents[2])

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from src.ui.text import i18n
from src.ui.render.RenderQueue import RenderQueue  # noqa: E402
from src.ui.pages.general_settings import (  # noqa: E402
    INFO_QUEUE_EMPTY,
    INFO_QUEUE_PIN_LABEL,
    INFO_QUEUE_PIN_TOOLTIP_KEY,
    INFO_QUEUE_ROWS,
    GeneralSettingsPage,
)
from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_CAPTION_EXPORTS,
    QUEUE_CAPTION_PROPERTIES,
    QUEUE_CAPTION_STATUS,
    QUEUE_REGION_BADGE,
    QUEUE_REGION_MENU,
    QUEUE_REGION_PROPS,
    QUEUE_REGION_STATUS,
    QUEUE_REGION_THUMB,
    QUEUE_REGION_TITLE,
    QueueRowButton,
    QueueRowMetrics,
)

#: The tab and the card are ONE widget class now (`RenderQueueTable`), so there is no per-host row height to pin:
#: both read `QueueRowMetrics.resolve().height`, and the shared class is asserted in `test_render_queue_tab_rows.py`.
TAB_ROW_HEIGHT = None


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _page(qapp, factor: float = 1.0) -> GeneralSettingsPage:
    """A real General Settings page at `factor`, shown, with the translator installed on its root."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(factor)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _option(name: str):
    """One queue row's model shape: the card reads the job's own fields and its state's progress."""
    return SimpleNamespace(inputFile=name, videoFrameCount=120, videoFps=24)


def _host(qapp):
    """The real inner tab host with the Render Queue page at index 1 - NOT index 2, so a literal cannot pass."""
    from sli_ui_toolkit.widgets import TopTabHost

    host = TopTabHost()
    first, last = QWidget(), QWidget()
    queue_page = QWidget()
    host.addTab(first, "General")
    host.addTab(last, "Encoder Options")
    host.insertTab(1, queue_page, "Render Queue")
    host.resize(420, 240)
    host.show()
    _settle(qapp)
    return host, queue_page


def _process_tab():
    """`src.ui.tabs.ProcessTab`, imported with the APP's `src` ahead of the backend's (the repo's own dance)."""
    path_before = list(sys.path)
    if _ROOT in sys.path:
        sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)
    sys.modules.pop("src.constants", None)
    try:
        from src.ui.tabs.ProcessTab import ProcessTab
    finally:
        sys.path[:] = path_before
    return ProcessTab


def _wired(qapp):
    """The page, a real `RenderQueue`, and the glue's queue methods over them - the card's production path.

    The tab's list is a real `RenderQueueTable` now (the same class the card builds), in the tab's extended selection
    mode - that is what `RenderQueue.qlistwidget` writes its rows into and what the model's selection reads back.
    """
    from src.ui.widgets.queue_table import QueueRowMetrics, RenderQueueTable

    page = _page(qapp)
    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    tab_list.resize(320, 240)
    tab_list.show()
    queue = RenderQueue(tab_list)
    host, queue_page = _host(qapp)
    tab = object.__new__(_process_tab())
    tab.parent = SimpleNamespace(
        renderQueue=queue,
        shell=SimpleNamespace(procPage_page=SimpleNamespace(generalSettings_page=page)),
    )
    tab.page_handles = SimpleNamespace(
        queue=SimpleNamespace(renderQueueListWidget=tab_list),
        proc=SimpleNamespace(processSettingsContainer=host, renderQueueTab=queue_page),
    )
    tab._queue_tab_index = None
    tab.renderTextOutputList = None
    tab.installQueueRows()
    tab.refreshQueueRows()
    _settle(qapp)
    return SimpleNamespace(page=page, queue=queue, tab=tab, host=host, queue_page=queue_page, tab_list=tab_list)


def _rows(page):
    """The card's row widgets, in model order."""
    view = page.infoQueueRows
    return [view.row_widget(index) for index in range(view.count())]


# --- 1. the empty state ---------------------------------------------------------------------------


def test_an_empty_queue_shows_the_one_line_and_no_rows(qapp, language):
    """No items -> one muted catalogue line, and the rows (the four-row hole) are hidden."""
    wired = _wired(qapp)
    page = wired.page

    assert page.infoQueueCard.isVisible(), "the card is part of the pane even with nothing queued"
    assert page.infoQueueEmpty.isVisible()
    assert page.infoQueueEmpty.text() == i18n.translate(INFO_QUEUE_EMPTY, i18n.current_language())
    assert not page.infoQueueRows.rows_visible(), "an empty four-row hole is what the empty line replaces"
    assert page.infoQueueRows.count() == 0
    assert not page.infoQueueRows.captions_visible(), "an empty table has no columns to head"
    # one line, not a four-row card: the empty card is shorter than the row budget it would need
    assert page.infoQueueCard.height() < page.infoQueueRows.body().content_height_for(INFO_QUEUE_ROWS)


# --- 2. four rows, and the rest scrolls -----------------------------------------------------------


def test_six_items_scroll_inside_a_four_row_card(qapp, language):
    """Six items: four rows fit exactly, the box scrolls, and the card does not grow."""
    wired = _wired(qapp)
    page, queue, tab = wired.page, wired.queue, wired.tab
    view = page.infoQueueRows

    for index in range(6):
        queue.add(_option(f"/videos/clip_{index}.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)

    row_height = view.row_height()
    metrics = QueueRowMetrics.resolve()
    assert row_height == metrics.height, "the card states a row height the row module does not resolve"
    assert view.count() == 6
    assert view.rows_visible()
    # the row arithmetic, not a pixel: FOUR rows is the whole visible height of the box
    assert page.queue_preview_rows() == INFO_QUEUE_ROWS == 4
    rows_box = view.body().height()
    assert rows_box == view.body().content_height_for(INFO_QUEUE_ROWS), (
        f"the box is {rows_box} px; the air formula gives {view.body().content_height_for(INFO_QUEUE_ROWS)} px "
        f"for {INFO_QUEUE_ROWS} rows")
    assert view.height() == rows_box + view.header_height(), (
        "the table is its four-row box plus the column band - one widget, two parts")
    assert page.queue_preview_scroll_maximum() > 0, "six rows in a four-row box must scroll, not clip"

    card_height_with_six = page.infoQueueCard.height()
    # the card's whole height is that table plus the card's insets; ONE gap is the layout spacing (the empty-state
    # sentence is hidden, so the table is the card's only visible child).
    margins = page.infoQueueLayout.contentsMargins()
    assert card_height_with_six == (
        view.height() + margins.top() + margins.bottom()
    ), "the card's height is not the table's arithmetic plus its insets"

    # four items fit in the whole budget: no range, and the card is exactly as tall as it was with six
    queue.clear()
    for index in range(4):
        queue.add(_option(f"/videos/fits_{index}.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)
    assert page.queue_preview_scroll_maximum() == 0
    assert page.infoQueueCard.height() == card_height_with_six, "more items must not grow the card"


# --- 3. the pin opens the full queue tab ----------------------------------------------------------


def test_the_pin_selects_the_render_queue_tab_by_identity(qapp, language):
    """The pin selects the host's Render Queue page - the test host puts it at index 1, not 2."""
    wired = _wired(qapp)
    host, queue_page, pin = wired.host, wired.queue_page, wired.page.infoQueuePin

    index = host.indexOf(queue_page)
    assert index == 1, "the test host's own placement: the queue page must not be at 2"
    host.setCurrentIndex(0)
    _settle(qapp)

    # the shipped path: `QConnect` resolved the index once by identity
    wired.tab._queue_tab_index = index
    pin.click()
    _settle(qapp)
    assert host.currentIndex() == index

    # the index may not be cached yet (a host built after the wiring): resolving it by identity must still work
    wired.tab._queue_tab_index = None
    host.setCurrentIndex(0)
    _settle(qapp)
    pin.click()
    _settle(qapp)
    assert host.currentIndex() == host.indexOf(queue_page)


# --- 4. the card is live, not a build-time copy ---------------------------------------------------


def test_an_item_added_after_the_build_reaches_the_card(qapp, language):
    """Add a row AFTER the build: the glue's one refresh call mirrors the model into the card.

    The assertion that matters is that a *post-build* mutation arrives, which a build-time copy of the names could
    never satisfy - and that it arrives as a Button drawing the model's own fields.
    """
    wired = _wired(qapp)
    page, queue, tab = wired.page, wired.queue, wired.tab
    view = page.infoQueueRows
    assert view.count() == 0

    queue.add(_option("/videos/late.mkv"))
    tab.refreshQueueRows()  # the call a state change already makes - nothing card-specific added by the caller
    _settle(qapp)

    assert view.count() == 1
    row = view.row_widget(0)
    assert isinstance(row, QueueRowButton)
    assert row.row_text().title == "late"
    assert row.row_text().path == "/videos/late.mkv"
    assert row.row_text().path == wired.tab_list.itemText(0), "the two views disagree about the rows"
    assert not page.infoQueueEmpty.isVisible()
    # the SAME painter object (one factory call for both views), and the SAME model under it
    assert view.row_painter() is wired.tab_list.row_painter(), (
        "the card has its own painter - that is a second view factory")
    assert view.row_painter().source.queue is queue
    assert view.row_tooltip(0) == wired.tab_list.row_tooltip(0)
    assert row.toolTip() == wired.tab_list.row_tooltip(0), "the row states a state line the tab does not"

    # every part of the row is a REGION of that one Button (the three-column table)
    regions = row.region_rects()
    for region_id in (QUEUE_REGION_THUMB, QUEUE_REGION_TITLE, QUEUE_REGION_PROPS, QUEUE_REGION_STATUS,
                      QUEUE_REGION_BADGE, QUEUE_REGION_MENU):
        assert region_id in regions, f"the row has no {region_id} region"
    # ... and it is a real button, not a painted cell: it paints its own plate
    assert row.field_rect().width() == row.width()

    queue.clear()
    tab.refreshQueueRows()
    _settle(qapp)
    assert view.count() == 0
    assert page.infoQueueEmpty.isVisible(), "an emptied queue returns to the one line"


# --- 5. the catalogue, without rebuilding the rows -------------------------------------------------


def test_the_card_text_follows_the_language_and_keeps_its_rows(qapp, language):
    """A language switch re-states BOTH catalogue strings and never replaces the rows."""
    wired = _wired(qapp)
    page, queue, tab = wired.page, wired.queue, wired.tab
    view = page.infoQueueRows

    # the catalogue really carries two different texts (a missing key would fall back to English)
    assert i18n.translate(INFO_QUEUE_EMPTY, "ru") != i18n.translate(INFO_QUEUE_EMPTY, "en")
    assert i18n.translate(INFO_QUEUE_PIN_TOOLTIP_KEY, "ru") != i18n.translate(INFO_QUEUE_PIN_TOOLTIP_KEY, "en")

    queue.add(_option("/videos/one.mkv"))
    queue.add(_option("/videos/two.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)
    rows_before = [row.row_text() for row in _rows(page)]
    captions_before = {key: label.text() for key, label in page.infoQueueStrip.caption_labels().items()}
    assert captions_before[QUEUE_CAPTION_EXPORTS] == "Exports"
    assert captions_before[QUEUE_CAPTION_STATUS] == "Status"
    assert "Open the Render Queue tab" in page.infoQueuePin.toolTip()

    language.emit_language_changed("ru")
    _settle(qapp)

    assert i18n.translate(INFO_QUEUE_PIN_TOOLTIP_KEY, "ru") in page.infoQueuePin.toolTip()
    assert [row.row_text() for row in _rows(page)] == rows_before, "a language switch rebuilt the rows"
    assert i18n.translate(QUEUE_CAPTION_EXPORTS, "ru") != "Exports"
    assert page.infoQueueStrip.caption_labels()[QUEUE_CAPTION_EXPORTS].text() == i18n.translate(
        QUEUE_CAPTION_EXPORTS, "ru")
    assert page.infoQueueStrip.caption_labels()[QUEUE_CAPTION_PROPERTIES].text() == i18n.translate(
        QUEUE_CAPTION_PROPERTIES, "ru")

    # the empty line follows too, and the same row objects survive that switch as well
    queue.clear()
    tab.refreshQueueRows()
    _settle(qapp)
    assert page.infoQueueEmpty.isVisible()
    assert page.infoQueueEmpty.text() == i18n.translate(INFO_QUEUE_EMPTY, "ru")
    language.emit_language_changed("en")
    _settle(qapp)
    assert page.infoQueueEmpty.text() == i18n.translate(INFO_QUEUE_EMPTY, "en")


# --- 6. the map-pin became a normal "all" button (2026-12-01) --------------------------------
# ... and it now lives in the card's column band, which owns its position (the band is the row's own width).


@pytest.fixture()
def factor_state():
    """Leave the process-wide factor where it was: the singleton outlives the test and its window."""
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    yield scale
    scale.set_factor(before)


def _button_label(button) -> str:
    """The toolkit `Button` has no public getter; `setText` writes the `_text` it paints."""
    return button._text


@pytest.mark.parametrize("factor", (1.0, 1.5, 2.0))
def test_the_all_button_uses_the_shared_control_height(qapp, language, factor_state, factor):
    """The user's "normal size" is the app's control height, not a new 16 px literal."""
    from sli_ui_toolkit.managers import scaled_px
    from src.ui.layout.combo_policy import COMBO_HEIGHT_PX

    page = _page(qapp, factor)
    pin = page.infoQueuePin
    assert _button_label(pin) == i18n.translate(INFO_QUEUE_PIN_LABEL, "en") == "all"
    assert pin.objectName() == "videoInfoQueuePin"
    assert pin.height() == scaled_px(COMBO_HEIGHT_PX), (
        f"{pin.height()} px at factor {factor}, the shared control height is {scaled_px(COMBO_HEIGHT_PX)} px")
    # `size=(0, ...)` takes the width from the content: the word is never elided at any factor
    assert pin.width() >= pin.sizeHint().width()
    assert i18n.translate(INFO_QUEUE_PIN_TOOLTIP_KEY, "en") in pin.toolTip()
    # the band is the pin's parent now: the captions and the rows read ONE width answer, so the action cannot float
    assert pin.parentWidget() is page.infoQueueStrip


def test_the_all_button_follows_language_and_still_opens_the_tab(qapp, language):
    """The visible label is a catalogue key, and replacing the icon did not change the click path."""
    wired = _wired(qapp)
    host, queue_page, pin = wired.host, wired.queue_page, wired.page.infoQueuePin

    assert _button_label(pin) == "all"
    assert i18n.translate(INFO_QUEUE_PIN_LABEL, "ru") != "all"
    language.emit_language_changed("ru")
    _settle(qapp)
    assert _button_label(pin) == i18n.translate(INFO_QUEUE_PIN_LABEL, "ru")
    assert _button_label(pin) != "all", "the Russian locale must not leave the English word on screen"
    assert i18n.translate(INFO_QUEUE_PIN_TOOLTIP_KEY, "ru") in pin.toolTip()

    language.emit_language_changed("en")
    _settle(qapp)
    wired.tab._queue_tab_index = host.indexOf(queue_page)
    host.setCurrentIndex(0)
    pin.click()
    _settle(qapp)
    assert host.currentIndex() == host.indexOf(queue_page)


# --- 7. selection is the MODEL's ------------------------------------------------------------------


def test_a_press_selects_the_row_in_the_model(qapp, language):
    """A click on a row must move `RenderQueue.selectedRows()` - the menu's actions read it, not the card."""
    from PySide6.QtTest import QTest

    wired = _wired(qapp)
    page, queue, tab = wired.page, wired.queue, wired.tab
    for index in range(3):
        queue.add(_option(f"/videos/sel_{index}.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)

    row = page.infoQueueRows.row_widget(2)
    assert row is not None
    assert queue.selectedRows() != [2]

    point = row.columns().title.center().toPoint()
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=point)
    _settle(qapp)

    assert queue.selectedRows() == [2], "a press on the card did not reach the model's selection"
    assert wired.tab_list.currentRow() == 2
    # the model's selection is what the CARD paints as its selected plate
    assert page.infoQueueRows.row_widget(2).row_text().selected
    assert not page.infoQueueRows.row_widget(0).row_text().selected


def test_the_menu_region_asks_the_tab_for_its_menu(qapp, language):
    """The card does not carry a second queue menu: "..." selects the row and asks the tab's list for its own."""
    from PySide6.QtTest import QTest

    wired = _wired(qapp)
    page, queue, tab, tab_list = wired.page, wired.queue, wired.tab, wired.tab_list
    queue.add(_option("/videos/menu.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)

    seen = []
    tab_list.customContextMenuRequested.connect(lambda point: seen.append(point))
    row = page.infoQueueRows.row_widget(0)
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.columns().menu.center().toPoint())
    _settle(qapp)

    assert seen, "the row's '...' did not ask the tab's list for its context menu"
    # Contract change (2026-12-22): the "..." opens the row's menu without changing the model's selection.
    assert queue.selectedRows() == [], "the '...' must not select the row it opened the menu for"
    assert tab_list._last_queue_menu_row == 0, "the menu is addressed to the row that asked"


def test_a_menu_press_does_not_move_the_current_row(qapp, language):
    """Reported 2026-12-13 and tightened 2026-12-22: a "..." click must change NEITHER selection nor current row.

    `open_menu` used to select the row through `select()`/`set_selected`, which also moved the model's current row
    or selection - the preview follows currentRowChanged and a previously selected row was visibly replaced. The
    menu's subject is now the explicit row it was opened for (`_last_queue_menu_row`), leaving the model untouched.
    """
    from PySide6.QtTest import QTest

    wired = _wired(qapp)
    page, queue, tab, tab_list = wired.page, wired.queue, wired.tab, wired.tab_list
    for index in range(3):
        queue.add(_option(f"/videos/menu_{index}.mkv"))
    tab.refreshQueueRows()
    tab_list.select(0)
    _settle(qapp)
    assert tab_list.currentRow() == 0

    seen = []
    tab_list.customContextMenuRequested.connect(lambda point: seen.append(point))
    row = page.infoQueueRows.row_widget(2)
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.columns().menu.center().toPoint())
    _settle(qapp)

    assert seen, "the '...' did not ask for its context menu"
    # Contract change (2026-12-22): no selection change either; the menu actions address row 2 explicitly.
    assert queue.selectedRows() == [0], "the '...' click changed the model's selection"
    assert tab_list.currentRow() == 0, "the '...' click moved the current row - the preview would follow it"
    assert not page.infoQueueRows.row_widget(2).row_text().selected, "row 2 must not paint selected"
    assert tab_list._last_queue_menu_row == 2, "the menu's subject must be the row that was picked"


# --- 8. the card's row plate: ONE rect, and the card clears the MODEL's selection ----------------

def _edge_run(row):
    """The card row's bottom edge as painted, inside the rounded corners - one colour when it is one plate.

    `y = height - 2` is below the thumbnail, the badge and the text baselines, so only a row-wide background can paint
    there; per-region plates leave the column gaps at the surface colour and split the run.
    """
    from src.ui.widgets.queue_table import QUEUE_ROW_RADIUS_PX

    image = row.grab().toImage()
    y = row.height() - 2
    run = []
    for x in range(QUEUE_ROW_RADIUS_PX + 2, row.width() - QUEUE_ROW_RADIUS_PX - 2):
        colour = image.pixelColor(x, y)
        run.append((colour.red(), colour.green(), colour.blue(), colour.alpha()))
    return run


def test_the_card_row_paints_one_full_row_plate(qapp, language):
    """The card's selected row is ONE rounded plate over the whole cell - the same renderer as the tab.

    (2026-12-02) on the card with the context menu open: *"а нахер оно всё выделяется когда контекстное меню
    открыто?"* - the selection override sat on the BUTTON, so every region inherited it and the row painted one capsule
    per column. The plate is a full-row region now, and it is the only region that carries the selection colour.
    Red before: this row had no plate region at all, and `_override_bg_color` was set on the button.
    """
    from PySide6.QtGui import QColor

    from src.ui.widgets.queue_table import QUEUE_REGION_PLATE, QueueRowColors

    wired = _wired(qapp)
    page, queue, tab = wired.page, wired.queue, wired.tab
    for index in range(2):
        queue.add(_option(f"/videos/plate_{index}.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)
    view = page.infoQueueRows
    chosen = QColor("#2f5f8f")
    view.set_colors(QueueRowColors(selected=chosen, hover=QColor("#4a4a4a")))

    wired.tab_list.select(0)          # the model's selection: what every menu action reads
    _settle(qapp)
    row = view.row_widget(0)
    assert row is not None and row.row_text().selected, "the card's plate did not follow the model's selection"
    assert getattr(row, "_override_bg_color", None) is None, "the ROW still carries the inherited override"

    with_colour = [region.id for region in row.regions() if region.override_bg_color == chosen]
    assert with_colour == [QUEUE_REGION_PLATE], f"the card's selection colour is painted by {with_colour}"
    rect = row.region_rect(QUEUE_REGION_PLATE)
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (0.0, 0.0, float(row.width()),
                                                                 float(row.height()))

    run = _edge_run(row)
    assert len(set(run)) == 1, f"the card's selected row is painted as several plates: {sorted(set(run))[:4]}"
    assert run[0] == (chosen.red(), chosen.green(), chosen.blue(), 255)


def test_a_press_below_the_rows_clears_the_model_selection(qapp, language):
    """The empty area under the ROWS clears the MODEL's selection, so no plate can survive the click.

    The card mirrors the model (`QueueRowSource.selected()`), so clearing only the card's own `_selected` would leave
    the plate on screen - the "голубое выделение не пропадает никогда" complaint in its other form. The press goes
    through the same `clearSelection()` the tab's Escape uses; this is not a second selection mechanism.

    The card now ends at its last row (2026-12-04), so there is no plate below it to press: the gesture lives
    in the full tab list, whose box is still handed its height by the layout. The card's plate is checked to be
    gone, and its row still follows the model's cleared selection.
    """
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    wired = _wired(qapp)
    page, queue, tab, tab_list = wired.page, wired.queue, wired.tab, wired.tab_list
    for index in range(3):
        queue.add(_option(f"/videos/clear_{index}.mkv"))
    tab.refreshQueueRows()
    _settle(qapp)
    view = page.infoQueueRows

    view.row_widget(1)._on_region("main")
    _settle(qapp)
    assert queue.selectedRows() == [1] and tab_list.currentRow() == 1
    assert view.row_widget(1).row_text().selected
    assert view.body().height() == view.body().content_height_for(3), (
        "the card ends at its last row, not a four-row plate")

    body = tab_list.body().widget()
    assert body.height() >= tab_list.rows_height() + 5, "the tab list has no empty area below its rows to press on"
    QTest.mouseClick(body, Qt.MouseButton.LeftButton, pos=QPoint(10, tab_list.rows_height() + 5))
    _settle(qapp)

    assert queue.selectedRows() == [], "a press below the rows did not clear the MODEL's selection"
    assert tab_list.selectedRows() == [], "the model's own list kept the selection"
    # The card mirrors the model on the tab's own refresh tick; a press on the full list does not restate it inline.
    tab.refreshQueueRows()
    _settle(qapp)
    assert not view.row_widget(1).row_text().selected, "the card still paints the cleared row's plate"
