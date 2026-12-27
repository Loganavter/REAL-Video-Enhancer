"""The Exports card sizes to its ROWS, and the glue gives each row a real decoded frame.

(2026-12-04) with one queued file the card still stood as tall as four rows - a one-row list on a
large empty plate. The row box and the card's own fixed height must be ``min(items, visible_rows)`` rows:
grown by the items, capped by the host, never padded out to the cap. The second report is that no row
ever got a thumbnail: ``set_thumb_provider`` existed but nothing in the app called it, so every row
painted the film-glyph plate. The glue wires ONE provider into both `RenderQueueTable` hosts; the provider
asks the existing one-shot still route for the frame at ``duration / 2``, capped to the row's 64x36 box.

Everything here runs offscreen. The provider is patched with a recorder, so no ffmpeg is spawned and the
thread the decode is asked from can be asserted: the cache runs it on a pool thread, never on the GUI
thread. The real pixels and the card's height on screen are LIVE-PROOF WANTED.
"""

from __future__ import annotations

import sys
import threading
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
try:  # ProcessTab's optional presence import is absent in this interpreter
    import pypresence  # noqa: F401
except ModuleNotFoundError:
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

from PySide6.QtCore import QObject, QThread, Signal  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from src.ui.render.RenderQueue import RenderQueue  # noqa: E402
from src.ui.widgets.queue_table import (  # noqa: E402
    QUEUE_THUMB_H_PX,
    QUEUE_THUMB_W_PX,
    QueueRowMetrics,
    RenderQueueTable,
)
from src.preview.transport import fast_seek  # noqa: E402


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _paths(count: int) -> list[str]:
    return [f"/videos/clip_{index}.mkv" for index in range(count)]


# --- 1. the card grows with its items and stops at the host's cap ------------------------------------


@pytest.mark.parametrize("count, cap, wanted_rows, scrolls", [
    (1, 4, 1, False),
    (2, 4, 2, False),
    (5, 4, 4, True),
])
def test_the_row_box_is_content_height_capped_by_visible_rows(qapp, count, cap, wanted_rows, scrolls):
    """One item -> one row tall; two -> two; five with a four-row cap -> four and a scrollbar."""
    view = RenderQueueTable(visible_rows=cap)
    view.resize(480, 400)
    view.show()
    _settle(qapp)

    view.set_rows(_paths(count))
    _settle(qapp)

    row_height = view.row_height()
    assert view.count() == count
    assert view.body().height() == view.body().content_height_for(wanted_rows), (
        f"{count} items at a {cap}-row cap: body is {view.body().height()} px, "
        f"the air formula gives {view.body().content_height_for(wanted_rows)} px for {wanted_rows} rows")
    assert view.height() == view.body().height() + view.header_height(), (
        "the card is its row box plus the column band, not a fixed four-row budget")
    assert (view.scroll_maximum() > 0) is scrolls, "the scrollbar belongs to the overflow, not to the empty rows"


def test_the_card_grows_and_stops_at_the_cap(qapp):
    """Adding rows grows the box one row at a time until the cap, then only the scroll range moves."""
    view = RenderQueueTable(visible_rows=4)
    view.resize(480, 400)
    view.show()
    _settle(qapp)

    view.set_rows(_paths(1))
    _settle(qapp)
    one = view.height()
    view.set_rows(_paths(2))
    _settle(qapp)
    assert view.height() == one + view.row_height() + view.body().row_gap()
    two = view.height()
    view.set_rows(_paths(5))
    _settle(qapp)
    assert view.height() == two + 2 * (view.row_height() + view.body().row_gap()), (
        "past the cap the card stops at four rows")
    capped = view.height()
    view.set_rows(_paths(6))
    _settle(qapp)
    assert view.height() == capped, "a sixth row scrolls; it does not grow the card"


# --- 2. the cache's contract: one ask per path, a None answer stays a plate -------------------------


def test_one_path_is_asked_once_and_a_miss_is_cached(qapp):
    """A None answer leaves the film-glyph plate and is not re-requested on the next refresh."""
    calls: list[str] = []
    done = threading.Event()

    def provider(path):
        calls.append(str(path))
        done.set()
        return None

    view = RenderQueueTable(visible_rows=4)
    view.show()
    view.set_thumb_provider(provider)
    view.set_rows(_paths(1))
    assert done.wait(3), "the provider was never called for the unknown path"
    view.thumbnail_cache().frame(_paths(1)[0])  # a second look must not ask again
    for _ in range(8):
        qapp.processEvents()
    from PySide6.QtCore import QThreadPool

    assert QThreadPool.globalInstance().waitForDone(3000)
    _settle(qapp)

    assert calls == _paths(1), "one path with no cached answer is decoded once"
    assert view.thumbnail_cache().cached(_paths(1)[0])
    assert view.row_widget(0).thumbnail_frame() is None, "a miss keeps the film-glyph plate"

    view.refresh()
    view.set_rows(_paths(1))
    _settle(qapp)
    assert calls == _paths(1), "a cached None answer must never be re-requested"


def test_a_decoded_frame_reaches_the_row(qapp):
    """When the provider answers with a QImage the row paints it instead of the plate."""
    image = QImage(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX, QImage.Format.Format_RGB888)
    image.fill(0x3060A0)
    done = threading.Event()

    def provider(path):
        done.set()
        return image

    view = RenderQueueTable(visible_rows=4)
    view.show()
    view.set_thumb_provider(provider)
    view.set_rows(_paths(1))
    assert done.wait(3)
    from PySide6.QtCore import QThreadPool

    assert QThreadPool.globalInstance().waitForDone(3000)
    _settle(qapp)
    assert view.row_widget(0).thumbnail_frame() is image


# --- 3. the glue wires the provider into BOTH hosts, off the GUI thread -----------------------------


class _Pin(QObject):
    clicked = Signal()


class _QueueDouble:
    def __init__(self, jobs, table):
        self._jobs = list(jobs)
        self.qlistwidget = table

    def getQueue(self):
        return list(self._jobs)

    def selectedRows(self):
        return []

    def is_locked(self):
        return False


def _fake_tab(qapp, tab_list, card, jobs):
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


def _process_tab():
    """`src.ui.tabs.ProcessTab`, imported with the APP's `src` ahead of the backend's."""
    import os
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    before = list(sys.path)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    sys.modules.pop("src.constants", None)
    try:
        from src.ui.tabs.ProcessTab import ProcessTab
    finally:
        sys.path[:] = before
    return ProcessTab


def test_install_queue_rows_hands_one_middle_frame_provider_to_both_views(qapp, monkeypatch):
    """The app's glue calls set_thumb_provider; the decode asks for duration/2 at 64x36, off the GUI thread."""
    image = QImage(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX, QImage.Format.Format_RGB888)
    image.fill(0x3060A0)
    recorded: list[tuple] = []
    done = threading.Event()
    gui_thread = QThread.currentThread()

    def fake_decode(path, seconds, box, *, video_size=None, **kwargs):
        recorded.append((str(path), float(seconds), tuple(box), video_size,
                         QThread.currentThread(), threading.current_thread()))
        done.set()
        return image

    monkeypatch.setattr(fast_seek, "decode_once", fake_decode)

    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    card = RenderQueueTable(metrics=QueueRowMetrics.resolve(), visible_rows=4)
    tab_list.resize(420, 240)
    tab_list.show()
    card.show()
    _settle(qapp)

    job = SimpleNamespace(inputFile="/videos/middle.mkv", videoFrameCount=120, videoFps=24,
                          videoWidth=1920, videoHeight=1080)
    tab, queue = _fake_tab(qapp, tab_list, card, [job])
    ProcessTab = _process_tab()
    ProcessTab.installQueueRows(tab)
    _settle(qapp)

    provider = tab_list.thumb_provider()
    assert provider is not None, "the glue never handed a thumbnail provider to the tab"
    assert card.thumb_provider() is provider, "the two hosts must share ONE provider"
    assert done.wait(3), "no decode was asked for the queued file"
    from PySide6.QtCore import QThreadPool

    assert QThreadPool.globalInstance().waitForDone(3000)
    _settle(qapp)

    assert recorded, "decode_once was never called"
    path, seconds, box, video_size, qt_thread, py_thread = recorded[0]
    assert path == job.inputFile
    assert seconds == 2.5, "120 frames at 24 fps: the frame at duration / 2 is 2.5 s"
    assert box == (QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX)
    assert video_size == (1920, 1080)
    assert qt_thread is not gui_thread, "the decode ran on the GUI thread"
    assert py_thread is not threading.main_thread(), "the decode ran on the GUI thread"
    assert tab_list.row_widget(0).thumbnail_frame() is image
    assert card.row_widget(0).thumbnail_frame() is image


def test_a_queue_that_changes_under_the_pool_thread_answers_a_plate(qapp, monkeypatch):
    """The provider runs OFF the GUI thread, so it walks a snapshot and never the live model.

    User's queue is edited while a thumbnail decode is queued: a provider that iterated the live list could raise
    `RuntimeError: list changed size during iteration` on the pool thread and the row would keep its film plate with
    no clue why. A plate is acceptable; an exception on a decoder thread is not.
    """
    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    card = RenderQueueTable(metrics=QueueRowMetrics.resolve(), visible_rows=4)
    job = SimpleNamespace(inputFile="/videos/changing.mkv", videoFrameCount=120, videoFps=24,
                          videoWidth=1920, videoHeight=1080)
    tab, queue = _fake_tab(qapp, tab_list, card, [job])
    ProcessTab = _process_tab()
    ProcessTab.installQueueRows(tab)
    provider = tab_list.thumb_provider()
    assert provider is not None

    class _ReplacedMidWalk:
        """What the model looks like from another thread while its rows are being replaced."""

        def __iter__(self):
            raise RuntimeError("list changed size during iteration")

        def __len__(self):
            return 1

    queue.getQueue = lambda: _ReplacedMidWalk()
    assert provider(job.inputFile) is None, "a model replaced mid-walk must answer a plate, not raise"


def test_a_second_press_on_the_same_rows_menu_closes_it(qapp):
    """(2026-12-04) pressing the row's "..." again did not close its context menu.

    The menu is an in-window surface (`popup_at`, not `exec`), so the press reaches the button while the menu is up.
    The host tracks WHICH row's menu is open: the same row's second press closes it instead of building another.
    """
    from PySide6.QtCore import QPoint

    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    card = RenderQueueTable(metrics=QueueRowMetrics.resolve(), visible_rows=4)
    tab_list.resize(420, 240)
    tab_list.show()
    card.show()
    _settle(qapp)
    job = SimpleNamespace(inputFile="/videos/menu.mkv", videoFrameCount=120, videoFps=24,
                          videoWidth=1920, videoHeight=1080)
    tab, _queue = _fake_tab(qapp, tab_list, card, [job])
    ProcessTab = _process_tab()
    ProcessTab.installQueueMenu(tab)

    tab_list._last_queue_menu_row = 0
    tab_list.customContextMenuRequested.emit(QPoint(4, 4))
    _settle(qapp)
    first = getattr(tab, "_queue_menu", None)
    assert first is not None, "the first press must open the menu"
    assert first.isVisible(), "the first press opens it"

    tab_list.customContextMenuRequested.emit(QPoint(4, 4))
    _settle(qapp)
    assert getattr(tab, "_queue_menu", None) is first, "a second press must not build a second menu"
    assert not first.isVisible(), "the same row's second press closes the menu it opened"

    # A press on ANOTHER row still opens a menu (the toggle is per row, not a global "any press closes").
    tab_list._last_queue_menu_row = 0 if len(_queue.getQueue()) < 2 else 1
    tab_list.customContextMenuRequested.emit(QPoint(4, 4))
    _settle(qapp)
    reopened = getattr(tab, "_queue_menu", None)
    assert reopened is not None and reopened.isVisible(), "another row's press must still open its own menu"


def test_the_compact_card_opens_the_same_queue_menu(qapp):
    """(2026-12-04) the mini queue card "cannot even be clicked" - its "..." and right-click emitted into
    nothing because only the tab's table was connected. One handler, both hosts."""
    from PySide6.QtCore import QPoint

    tab_list = RenderQueueTable(metrics=QueueRowMetrics.resolve(), selection_mode="extended")
    card = RenderQueueTable(metrics=QueueRowMetrics.resolve(), visible_rows=4)
    tab_list.resize(420, 240)
    tab_list.show()
    card.show()
    _settle(qapp)
    job = SimpleNamespace(inputFile="/videos/card-menu.mkv", videoFrameCount=120, videoFps=24,
                          videoWidth=1920, videoHeight=1080)
    tab, _queue = _fake_tab(qapp, tab_list, card, [job])
    ProcessTab = _process_tab()
    ProcessTab.installQueueMenu(tab)

    card._last_queue_menu_row = 0
    card.customContextMenuRequested.emit(QPoint(4, 4))
    _settle(qapp)
    opened = getattr(tab, "_queue_menu", None)
    assert opened is not None and opened.isVisible(), "the compact card's '...' must open the queue menu"

    card.customContextMenuRequested.emit(QPoint(4, 4))
    _settle(qapp)
    assert not opened.isVisible(), "and a second press on the same row closes it, exactly like the tab's"
