"""The queue's kebab closes its own menu instead of spawning another one (2026-12-04).

(2026-12-04) with the open row menu in the screenshot: *"клик по троеточию почему-то не умеет закрывать
собственное контекстное меню, а сразу спавнит новое"*.

The menu is an in-window toolkit surface (`popup_at`, not `exec`), and the toolkit's flyout manager dismisses it on
the PRESS that lands outside it - including the press on the row's own "...". The row's click (and therefore the
menu request) is dispatched on the RELEASE, so the old handler found no visible menu and built a fresh one: the press
dismissed and the release reopened, forever.

These rows drive the REAL widgets and a REAL press/release pair (`QApplication.sendEvent` with real mouse events), so
the fix is pinned at the gesture that broke: the press is what closes the menu and the same gesture's request is
consumed. The menu's entries and the actions they trigger are untouched.

Offscreen only: the toolkit's flyout placement is windowless-ready, and the pixels/stacking order are the
supervisor's live proof (`LIVE-PROOF WANTED` in `DONE.md`).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

#: The app and the backend both live in a `src` namespace package: the suite's conftest puts the backend first, so the
#: app root goes first for this module (the same preamble as `test_run_card_lifecycle.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
try:  # ProcessTab's optional presence import is absent in this interpreter
    import pypresence  # noqa: F401
except ModuleNotFoundError:
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, Signal  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from src.ui.tabs.ProcessTab import queue_menu_entries  # noqa: E402
from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_REGION_MENU,
    QueueRowMetrics,
    RenderQueueTable,
)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


class _Pin(QObject):
    """The card's pin: `installQueueRows` wires its click to the queue tab."""

    clicked = Signal()


class _QueueDouble:
    """The model the menu reads: one selected row, never locked, both files named."""

    def __init__(self, jobs, table=None) -> None:
        self._jobs = list(jobs)
        self.selection = [0]
        #: The model's own list: the real `RenderQueue` names it `qlistwidget`, and the row source resolves it.
        self.qlistwidget = table

    def getQueue(self):
        return list(self._jobs)

    def selectedRows(self):
        return list(self.selection)

    def is_locked(self):
        return False


def _tab(tab_list, card, jobs):
    queue = _QueueDouble(jobs, tab_list)
    page = SimpleNamespace(infoQueueList=card, infoQueuePin=_Pin())
    tab = SimpleNamespace(
        parent=SimpleNamespace(
            renderQueue=queue,
            shell=SimpleNamespace(procPage_page=SimpleNamespace(generalSettings_page=page)),
        ),
        page_handles=SimpleNamespace(queue=SimpleNamespace(renderQueueListWidget=tab_list)),
    )
    tab._general_settings_page = lambda: page
    tab._sync_queue_preview = lambda: None
    tab._show_render_queue_tab = lambda: None
    return tab, queue


@pytest.fixture()
def menu_tab(qapp):
    """One real tab table with one real row, wired to the real `installQueueMenu`."""
    from src.ui.tabs.ProcessTab import ProcessTab

    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    card = RenderQueueTable(metrics=QueueRowMetrics.resolve(), visible_rows=4)
    tab_list.resize(420, 240)
    tab_list.show()
    card.show()
    _settle(qapp)
    job = SimpleNamespace(inputFile="/videos/menu.mkv", videoFrameCount=120, videoFps=24,
                          videoWidth=1920, videoHeight=1080)
    tab, queue = _tab(tab_list, card, [job])
    ProcessTab.installQueueRows(tab)
    tab_list.set_rows([job.inputFile])
    ProcessTab.installQueueMenu(tab)
    _settle(qapp)
    return tab, queue, tab_list


def _kebab(table, row_index: int = 0) -> tuple[QWidget, QPoint]:
    """The row widget and the centre of its "..." region, in the row's own coordinates."""
    row = table.row_widget(row_index)
    assert row is not None, f"no row at {row_index}"
    return row, row.region_rect(QUEUE_REGION_MENU).center().toPoint()


def _mouse(row: QWidget, local: QPoint, kind) -> QMouseEvent:
    """One real mouse event at `local` on `row`, in both coordinate spaces Qt hands a widget."""
    gpos = QPointF(row.mapToGlobal(local))
    buttons = Qt.MouseButton.LeftButton if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
    return QMouseEvent(kind, QPointF(local), gpos, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)


def _click(qapp, row: QWidget, local: QPoint) -> None:
    """A press and its release, delivered like the platform delivers a click."""
    QApplication.sendEvent(row, _mouse(row, local, QEvent.Type.MouseButtonPress))
    QApplication.sendEvent(row, _mouse(row, local, QEvent.Type.MouseButtonRelease))
    _settle(qapp)


def _click_with_toolkit_dismiss(qapp, row: QWidget, local: QPoint, menu) -> None:
    """The same click, with the toolkit's outside-press dismissal stated explicitly.

    On a real screen the toolkit hides the flyout on the press that lands outside it (its manager's `_dismiss_passive`
    path) before the row's release runs. Offscreen a synthetic press can land inside the clamped in-window surface's
    hit rect - the menu's own shadow margin - so that dismissal is performed here between the press and the release,
    which is the order the user's screenshot shows: press dismisses, release must not re-open.
    """
    QApplication.sendEvent(row, _mouse(row, local, QEvent.Type.MouseButtonPress))
    _settle(qapp)
    if menu is not None and menu.isVisible():
        menu.hide()
    _settle(qapp)
    QApplication.sendEvent(row, _mouse(row, local, QEvent.Type.MouseButtonRelease))
    _settle(qapp)


def test_a_press_on_the_kebab_with_the_menu_closed_opens_it(qapp, menu_tab):
    """The plain case must keep working: the kebab opens its own menu."""
    tab, _, table = menu_tab
    row, point = _kebab(table)
    _click(qapp, row, point)

    opened = getattr(tab, "_queue_menu", None)
    assert opened is not None, "the kebab's click must build a menu"
    assert opened.isVisible(), "and it must be on screen"


def test_the_kebab_closes_its_own_menu_and_leaves_it_closed(qapp, menu_tab):
    """The reported failure: with the menu up, the same kebab closes it and nothing re-opens.

    This is the exact sequence the user reproduced: open, then press the same "..." again. The toolkit dismisses the
    menu on the press; the handler must not treat the release as a fresh request.
    """
    tab, _, table = menu_tab
    row, point = _kebab(table)

    _click(qapp, row, point)
    first = getattr(tab, "_queue_menu", None)
    assert first is not None and first.isVisible(), "the first click opens the menu"

    # THE USER'S EXACT GESTURE: press dismisses (the toolkit's outside-press rule), release must not re-open.
    _click_with_toolkit_dismiss(qapp, row, point, first)
    assert not first.isVisible(), "the second click on the same kebab must close the menu it opened"
    assert getattr(tab, "_queue_menu", None) is first, (
        "the dismissal must not build a replacement menu")
    assert getattr(tab, "_queue_menu_toggle_press", False) is False, (
        "the one-gesture marker must be consumed by the request it belonged to")


def test_a_press_delivered_twice_still_closes_the_menu(qapp, menu_tab):
    """ONE physical press can arrive at this filter TWICE - the row view forwards the press it received to the row.

    Measured live 2026-12-07 with the open menu on screen: both deliveries carried the same event timestamp, and the
    second one arrived with the menu already hidden, so it looked like a fresh gesture - it cleared the one-gesture
    marker and the release rebuilt the menu the press had just closed. Same timestamp means same gesture.
    """
    tab, _, table = menu_tab
    row, point = _kebab(table)
    _click(qapp, row, point)                       # open
    first = getattr(tab, "_queue_menu", None)
    assert first is not None and first.isVisible(), "the first click opens the menu"

    press = _mouse(row, point, QEvent.Type.MouseButtonPress)
    press.setTimestamp(500)
    QApplication.sendEvent(row, press)
    QApplication.sendEvent(row, press)             # the forwarded copy: the same physical press
    _settle(qapp)
    if first.isVisible():
        first.hide()
    _settle(qapp)
    release = _mouse(row, point, QEvent.Type.MouseButtonRelease)
    release.setTimestamp(500)
    QApplication.sendEvent(row, release)
    _settle(qapp)

    assert not first.isVisible(), "the release of the closing gesture must not reopen the menu"
    assert getattr(tab, "_queue_menu", None) is first, "the duplicate press must not build a replacement menu"


def test_a_press_on_the_cards_kebab_closes_the_menu_it_opened(qapp, menu_tab):
    """(2026-12-07) the COMPACT CARD's "..." could not close its menu (the tab's already could).

    The context-menu signal is emitted on the MODEL's list for both hosts (`QueueRowSource.list_widget()`), so "the row
    that opened it" resolved by index named the TAB's row while the press was on the CARD's - the press guard looked
    for the press inside a rect the user never touched and never armed the toggle. The row that ASKED now travels with
    the request (the sibling app keys its context menu by source widget for the same reason).
    """
    tab, _, _ = menu_tab
    card = tab._general_settings_page().infoQueueList
    card.resize(420, 200)                     # the fixture shows the card but never sizes it: its rows need a box
    card.move(500, 260)                       # and it must NOT overlap the tab's rows: the failure this test pins is
                                              # "the opener was resolved to the OTHER table's row at the same index"

    card.set_rows(["/videos/menu.mkv"])
    _settle(qapp)

    row, point = _kebab(card)
    _click(qapp, row, point)
    first = getattr(tab, "_queue_menu", None)
    assert first is not None and first.isVisible(), "the card's kebab opens its menu"

    _click_with_toolkit_dismiss(qapp, row, point, first)
    assert not first.isVisible(), "the second press on the CARD's kebab closes the menu it opened"
    assert getattr(tab, "_queue_menu", None) is first, "and it is not rebuilt by the same gesture"


def test_the_kebab_opens_again_once_the_menu_is_closed(qapp, menu_tab):
    """A gesture that closed the menu may not swallow the NEXT, deliberate open."""
    tab, _, table = menu_tab
    row, point = _kebab(table)

    _click(qapp, row, point)
    first = getattr(tab, "_queue_menu", None)
    _click(qapp, row, point)                 # closes
    assert not first.isVisible()

    _click(qapp, row, point)                 # a third, ordinary click
    reopened = getattr(tab, "_queue_menu", None)
    assert reopened is not None and reopened is not first, "a closed menu's kebab must build a new one"
    assert reopened.isVisible(), "and the fresh menu must be visible"


def test_a_press_elsewhere_still_dismisses_the_menu(qapp, menu_tab):
    """The toolkit's outside-press dismissal is untouched: a click off the kebab closes the menu."""
    tab, _, table = menu_tab
    row, point = _kebab(table)
    _click(qapp, row, point)
    opened = getattr(tab, "_queue_menu", None)
    assert opened is not None and opened.isVisible()

    outside = QWidget()
    outside.resize(120, 80)
    outside.show()
    _settle(qapp)
    QApplication.sendEvent(outside, QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(10, 10), QPointF(outside.mapToGlobal(QPoint(10, 10))),
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    _settle(qapp)

    assert not opened.isVisible(), "a press away from the kebab still dismisses the menu"
    outside.close()


def test_the_menu_still_states_the_same_actions(qapp, menu_tab):
    """The dismissal path changes nothing about the menu's content."""
    tab, queue, table = menu_tab
    row, point = _kebab(table)
    _click(qapp, row, point)
    opened = getattr(tab, "_queue_menu", None)
    assert opened is not None and opened.isVisible()

    wanted = [entry.action_id for entry in queue_menu_entries(queue) if getattr(entry, "action_id", None)]
    # "queue.clear" left the menu on 2026-12-09 (owner: one click empties the queue, no undo).
    assert wanted == ["queue.properties", "queue.pause", "queue.cancel", "queue.requeue",
                      "queue.remove", "queue.up", "queue.down"]
    shown = [getattr(entry, "action_id", None) for entry in opened._rows if getattr(entry, "_spec", None)]
    assert shown == wanted, f"the menu must show the queue's rows unchanged, got {shown}"
    for action_id in wanted:
        assert opened.row_for_action(action_id) is not None, f"{action_id} has no row to press"


def test_clicking_the_kebab_on_an_unselected_row_leaves_selection_and_current_alone(qapp):
    """Reported 2026-12-22: LMB on "..." selected that slot instead of only opening its menu.

    With row 0 selected and current, pressing row 2's "..." must open row 2's menu while selection/current stay [0]/0,
    and an action from that menu must act on row 2 (here: remove removes row 2, not the selected row 0).
    """
    from PySide6.QtWidgets import QWidget
    from src.ui.render.RenderQueue import RenderQueue
    from src.ui.widgets.queue_table import RenderQueueTable, QueueRowMetrics
    from src.ui.tabs.ProcessTab import ProcessTab

    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    card = RenderQueueTable(metrics=QueueRowMetrics.resolve(), visible_rows=4)
    tab_list.resize(420, 240)
    tab_list.show()
    card.show()
    queue = RenderQueue(tab_list)
    page = SimpleNamespace(infoQueueList=card, infoQueuePin=_Pin(),
                           refresh_queue_preview_rows=lambda: None,
                           set_queue_preview_names=lambda names: None)
    tab = SimpleNamespace(
        parent=SimpleNamespace(renderQueue=queue,
                               shell=SimpleNamespace(procPage_page=SimpleNamespace(generalSettingsPage=page))),
        page_handles=SimpleNamespace(queue=SimpleNamespace(renderQueueListWidget=tab_list)),
        _general_settings_page=lambda: page,
        _sync_queue_preview=lambda: None,
        _show_render_queue_tab=lambda: None,
        _refresh_pane_after_queue_change=lambda: None,
        refreshQueueRows=lambda: None,
    )
    ProcessTab.installQueueRows(tab)
    jobs = [SimpleNamespace(inputFile=f"/videos/m{i}.mkv", outputPath=f"/out/m{i}.mkv",
                            videoFrameCount=120, videoFps=24, videoWidth=1920, videoHeight=1080,
                            state=None) for i in range(3)]
    for job in jobs:
        queue.add(job)
    ProcessTab.installQueueMenu(tab)
    _settle(qapp)
    tab_list.select(0)
    _settle(qapp)
    assert queue.selectedRows() == [0] and tab_list.currentRow() == 0

    row = tab_list.row_widget(2)
    assert row is not None
    _click(qapp, row, row.region_rect(QUEUE_REGION_MENU).center().toPoint())
    opened = getattr(tab, "_queue_menu", None)
    assert opened is not None and opened.isVisible(), "the kebab did not open its menu"
    assert queue.selectedRows() == [0], f"the '...' changed the selection: {queue.selectedRows()}"
    assert tab_list.currentRow() == 0, "the '...' moved the current row"
    assert tab_list._last_queue_menu_row == 2

    remove = opened.row_for_action("queue.remove")
    assert remove is not None
    remove.click()
    _settle(qapp)
    remaining = [job.inputFile for job in queue.getQueue()]
    assert remaining == ["/videos/m0.mkv", "/videos/m1.mkv"], (
        f"the menu action addressed the wrong row: {remaining}")
