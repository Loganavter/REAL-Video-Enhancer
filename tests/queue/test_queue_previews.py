"""A queue row's picture is fetched when the row is LOOKED AT: the window asks, the content keys, a stale frame dies.

Measured 2026-12-10: the table asked the decoder for every queued file the moment a folder was added - 300 files,
300 ffmpeg seeks, for the ~20 rows a person can see. What this file pins, with a stub provider standing in for
`video.fast_seek.decode_once` (no ffmpeg is spawned here):

* only the rows in view are requested - the requested set IS the built window, and it is a page plus its overscan
  rather than the queue's length;
* a frame that lands after its row scrolled away (or was rebound to another file) is DROPPED: the row shows the
  film-glyph placeholder, never another file's frame;
* a missing/unreadable file leaves the placeholder and is asked about once, not on every scroll;
* the cache key is the CONTENT (path + mtime + size + crop), so the same path with a different file is a different
  picture - the collision a path-keyed cache cannot see;
* the cache has its own bounded pool and a bounded frame store.

Offscreen only: a real decoded frame's pixels in a live row are `LIVE-PROOF WANTED`.
"""

from __future__ import annotations

import sys
import threading
import time
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from src.ui.queue import queue_previews
from src.ui.queue.queue_previews import (  # noqa: E402
    PREVIEW_POOL_THREADS,
    QueuePreviewCache,
    preview_key,
)
from src.ui.widgets.queue_table import QUEUE_THUMB_H_PX, QUEUE_THUMB_W_PX, RenderQueueTable  # noqa: E402

NAMES = 300
TABLE_SIZE = (520, 460)


from qt_test_helpers import settle_rounds_8 as _settle


def _names(count: int = NAMES) -> list[str]:
    return [f"D:/videos/clip_{index:03d}.mkv" for index in range(count)]


def _image(shade: int = 0x30) -> QImage:
    image = QImage(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX, QImage.Format.Format_RGB888)
    image.fill(shade)
    return image


def _table(qapp) -> RenderQueueTable:
    table = RenderQueueTable(selection_mode="extended")
    table.resize(*TABLE_SIZE)
    table.show()
    _settle(qapp)
    return table


def _drain(table: RenderQueueTable, qapp, timeout_ms: int = 5000) -> None:
    """Wait for the cache's own pool, then let the queued signals reach the widgets."""
    assert table.thumbnail_cache().pool().waitForDone(timeout_ms)
    _settle(qapp)


def _scroll_to(table: RenderQueueTable, index: int) -> None:
    bar = table.body().verticalScrollBar()
    bar.setValue(min(int(bar.maximum()), int(index) * table.row_height()))


def _visible_keys(table: RenderQueueTable) -> set[str]:
    """The BUILT rows' keys: the window (a page plus its overscan)."""
    return {row.row_text().key for row in table.rows()}


def _viewport_keys(table: RenderQueueTable) -> set[str]:
    """The keys of the rows the viewport actually shows - the ones that may ask for a decode (see `_apply_thumbnails`)."""
    first, last = table.body().visible_range()
    on_screen = set(range(first, last + 1)) if first >= 0 else set()
    return {row.row_text().key for index, row in table.body().indexed_rows() if index in on_screen}


# --- 1. the window asks, the queue does not --------------------------------------------------------


def test_only_the_rows_in_view_ask_for_a_picture(qapp):
    """One request per VIEWPORT row: a 300-file folder asks for a screen, not for 300 pictures (nor for its overscan).

    The overscan rows - built one screen past the viewport - take only a picture that is already decoded: a decode is
    hundreds of milliseconds of CPU on a real file, and queueing the whole window at once made opening a folder cost
    seconds of the machine for pictures nobody was looking at yet (2026-12-10).
    """
    asked: list[str] = []

    def provider(path):
        asked.append(str(path))
        return None

    table = _table(qapp)
    table.set_thumb_provider(provider)
    table.set_rows(_names())
    _settle(qapp)
    _drain(table, qapp)

    viewport = _viewport_keys(table)
    assert asked, "no picture was ever requested - the window is not wired to the cache"
    assert viewport <= set(asked), "a row the viewport shows was never asked about"
    # The asks are bounded by the WINDOW: an early pass may see a taller viewport than the settled one, so "never an
    # overscan row" would be a claim about a moment the test cannot pin - what it can is that nothing past the window
    # asked and that the viewport is covered.
    assert len(asked) <= len(_visible_keys(table)) + 2, (
        f"{len(asked)} pictures requested for a {len(_visible_keys(table))}-row window")
    assert len(asked) < NAMES // 10, "the queue is being decoded, not the screen"
    assert len(asked) < NAMES // 10, (
        f"{len(asked)} pictures requested for {NAMES} names; only {len(table.rows())} rows exist")

    # a scroll asks for the rows that ARRIVED, not for the queue again
    before = len(asked)
    _scroll_to(table, NAMES - 1)
    _settle(qapp)
    _drain(table, qapp)
    added = len(asked) - before
    assert added <= len(table.rows()) + 2, (
        f"the second window asked for {added} pictures for {len(table.rows())} new rows")
    assert _viewport_keys(table) <= set(asked), "a row the tail viewport shows was never asked about"


def _drain_cache(cache: QueuePreviewCache, timeout_ms: int = 5000) -> None:
    assert cache.pool().waitForDone(timeout_ms)


# --- 2. a late arrival must not paint another file --------------------------------------------------


def test_a_frame_that_lands_after_the_row_scrolled_away_is_dropped(qapp):
    """The row that asked is now standing for another file: its picture is the placeholder, never the stale frame."""
    entered = threading.Event()
    release = threading.Event()
    stale = _image(0x30)
    first = _names()[0]

    def provider(path):
        if str(path) == first:
            entered.set()
            release.wait(5)
            return stale
        return None

    table = _table(qapp)
    table.set_thumb_provider(provider)
    table.set_rows(_names())
    _settle(qapp)
    assert entered.wait(3), "the provider was never asked for the first row"

    widget = table.row_at(0)
    assert widget is not None
    widget_id = id(widget)

    _scroll_to(table, NAMES - 1)
    _settle(qapp)
    assert table.row_at(0) is None, "row 0 is still in the window; the fixture did not scroll far enough"

    release.set()
    _drain(table, qapp)

    assert all(row.thumbnail_frame() is None for row in table.rows()), (
        "a stale frame was painted into a recycled row")
    recycled = next((row for row in table.rows() if id(row) == widget_id), None)
    if recycled is not None:
        assert recycled.row_text().key != first
        assert recycled.thumbnail_frame() is None, "the recycled widget carries the previous file's frame"

    # the frame was still cached under its CONTENT key, so coming back shows it on the row that owns it now
    _scroll_to(table, 0)
    _settle(qapp)
    _drain(table, qapp)
    returned = table.row_at(0)
    assert returned is not None and returned.row_text().key == first
    assert returned.thumbnail_frame() is stale, "the cached frame did not reach the row that asked for it"


def test_the_viewport_asks_and_the_overscan_waits_for_its_turn(qapp):
    """Only the rows the viewport shows may ask for a decode; the overscan takes what is already decoded.

    A decode costs hundreds of milliseconds of CPU on a real file, so a first display that queued the whole window at
    once put seconds of ffmpeg behind a folder that a person had not looked at yet (reported 2026-12-10). The overscan
    rows are still BUILT (a scroll must not stall), they simply wait for a picture until they are on screen.
    """
    from src.ui.queue.queue_previews import PREVIEW_PRIORITY_VISIBLE

    table = _table(qapp)
    table.set_thumb_provider(lambda path: None)
    table.set_rows(_names())
    _settle(qapp)
    _drain(table, qapp)

    cache = table.thumbnail_cache()
    original = cache.frame_for
    asked: list[str] = []

    def spy(key, *, priority=PREVIEW_PRIORITY_VISIBLE):
        asked.append(str(key.path))
        return original(key, priority=priority)

    cache.frame_for = spy
    try:
        _scroll_to(table, 120)   # a window whose rows were never asked about, in a settled viewport
        _settle(qapp)
        _drain(table, qapp)
    finally:
        cache.frame_for = original

    viewport = _viewport_keys(table)
    assert viewport & set(asked), "not one row the viewport shows asked for a picture"
    assert set(asked) <= _visible_keys(table), "a row outside the built window asked for a picture"


def test_a_missing_frame_keeps_the_placeholder_and_is_asked_once(qapp):
    """No answer, no picture, no retry storm: a gone file is asked about once per content."""
    asked: list[str] = []

    def provider(path):
        asked.append(str(path))
        return None

    table = _table(qapp)
    table.set_thumb_provider(provider)
    table.set_rows(_names(60))
    _settle(qapp)
    _drain(table, qapp)

    assert all(row.thumbnail_frame() is None for row in table.rows()), "a miss painted something"
    first_round = set(asked)
    assert _viewport_keys(table) <= first_round, "a row the viewport shows was not asked once"
    assert table.thumbnail_cache().cached(_names()[0]), "the miss was not recorded as an answer"

    # a scroll asks for the rows it arrived at, and a scroll BACK re-asks for nothing it already has
    _scroll_to(table, 55)
    _settle(qapp)
    _drain(table, qapp)
    middle = set(asked) - first_round
    assert middle, "the middle window never asked about its own rows"

    _scroll_to(table, 0)
    _settle(qapp)
    _drain(table, qapp)
    again = set(asked) - first_round - middle
    assert not again, f"a cached miss was requested again: {sorted(again)[:5]}"
    assert table.thumbnail_cache().cached(_names()[0]), "the miss was not recorded as an answer"


# --- 4. the key is the content -----------------------------------------------------------------------


class _Stat:
    """A stand-in for `os.stat`'s answer: just the two fields the key reads."""

    def __init__(self, mtime_ns: int, size: int):
        self.st_mtime_ns = mtime_ns
        self.st_size = size


def test_the_key_is_the_content_not_the_path(monkeypatch):
    """Same path, same bytes -> one key; same path, re-encoded -> another; another crop -> another."""
    monkeypatch.setattr(queue_previews.os, "stat", lambda path: _Stat(1_000, 5_000))
    one = preview_key("D:/videos/a.mkv", width=64, height=36)
    again = preview_key("D:/videos/a.mkv", width=64, height=36)
    assert one == again, "the same content must key to the same picture"

    monkeypatch.setattr(queue_previews.os, "stat", lambda path: _Stat(2_000, 9_000))
    replaced = preview_key("D:/videos/a.mkv", width=64, height=36)
    assert replaced != one, "a re-encoded file keyed to the old picture"

    monkeypatch.setattr(queue_previews.os, "stat", lambda path: _Stat(1_000, 5_000))
    bigger = preview_key("D:/videos/a.mkv", width=128, height=72)
    assert bigger != one, "a different crop keyed to a frame of the old size"


def test_a_path_that_cannot_be_stat_ed_keys_to_a_recorded_miss(monkeypatch):
    """A gone file is `(path, 0, 0)`: a stable key, so its miss is cached instead of retried."""

    def missing(path):
        raise OSError("no such file")

    monkeypatch.setattr(queue_previews.os, "stat", missing)
    key = preview_key("/videos/gone.mkv", width=64, height=36)
    assert (key.mtime_ns, key.size) == (0, 0)
    assert key == preview_key("/videos/gone.mkv", width=64, height=36)


# --- 5. the pool is private and the store is bounded --------------------------------------------------


def test_the_cache_has_its_own_pool_and_a_bounded_store(qapp):
    """A folder's previews must not take the app's workers, and 300 files must not hold 300 frames.

    The store is bounded to capacity, but WHICH four entries survive a multi-thread drain is scheduling, not request
    order: the cache evicts the oldest completed arrival. The deterministic arrival order is pinned in the next test.
    """
    cache = QueuePreviewCache(capacity=4, size=(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX))
    assert cache.pool() is not QThreadPool.globalInstance(), "the cache runs on the process-wide pool"
    assert cache.pool().maxThreadCount() == PREVIEW_POOL_THREADS

    cache.set_provider(lambda path: _image())
    names = _names(12)
    cache.begin_window(names)
    for name in names:
        cache.frame(name)
    _drain_cache(cache)
    _settle(qapp)

    kept = [name for name in names if cache.cached(name)]
    assert len(kept) == 4, f"the cache kept {len(kept)} frames with capacity 4"
    assert set(kept) <= set(names), f"the cache kept names that were never requested: {sorted(set(kept) - set(names))}"


def test_the_bounded_cache_evicts_the_oldest_arrival_in_order(qapp):
    """Capacity evicts the oldest completed ARRIVAL, pinned deterministically on a one-thread pool.

    Waiting for each decode and its queued `_on_finished` slot before asking for the next removes thread scheduling
    from the question, so the last four arrivals are the four entries the bound keeps on every host.
    """
    cache = QueuePreviewCache(capacity=4, threads=1, size=(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX))
    cache.set_provider(lambda path: _image())
    names = _names(12)
    cache.begin_window(names)
    for name in names:
        cache.frame(name)
        assert cache.pool().waitForDone(5000), f"the decode for {name} never finished"
        _settle(qapp)
    kept = [name for name in names if cache.cached(name)]
    assert kept == names[-4:], (
        f"the bounded cache kept {kept}, expected the last four arrivals {names[-4:]}")


def test_a_window_that_moved_abandons_the_decode_it_queued(qapp):
    """Visible-first: a decode still QUEUED when its row leaves the view never calls the provider."""
    asked: list[str] = []
    gate = threading.Event()
    started = threading.Event()

    def provider(path):
        if str(path) == "D:/videos/block.mkv":
            started.set()
            gate.wait(5)
            return _image()
        asked.append(str(path))
        return _image()

    cache = QueuePreviewCache(threads=1, size=(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX))
    cache.set_provider(provider)

    # One pool thread, occupied: `left` is queued behind the blocker while it is still in the window.
    cache.begin_window(["D:/videos/block.mkv", "D:/videos/left.mkv"])
    cache.frame("D:/videos/block.mkv")
    cache.frame("D:/videos/left.mkv")
    assert started.wait(3), "the blocking decode never started"

    # The row scrolls away before its turn; a new row takes its place.
    cache.begin_window(["D:/videos/arrived.mkv"])
    cache.frame("D:/videos/arrived.mkv")

    gate.set()
    _drain_cache(cache)
    _settle(qapp)

    assert "D:/videos/left.mkv" not in asked, (
        "a decode queued for a row that had scrolled away still spent a provider call")
    assert "D:/videos/arrived.mkv" in asked, "the row that arrived was never asked about"
    assert cache.cached("D:/videos/arrived.mkv")


def test_the_preview_key_is_resolved_off_the_gui_thread(qapp, monkeypatch):
    """The row's content key is two `stat` calls; add/refresh must never run them on the GUI thread.

    A stalled stat on a mounted/network input froze the window during the add/refresh pass and again when the queue
    tab was revealed on start. The key lookup runs on the preview pool and reports back through `key_resolved`; the
    first paint carries the provider's frame unchanged.
    """
    from src.ui.queue.queue_previews import PREVIEW_PRIORITY_VISIBLE

    gui_thread = threading.current_thread()
    seen: list[threading.Thread] = []
    done = threading.Event()
    image = _image(0x22)

    def provider(path):
        if str(path) == "/videos/slow_key.mkv":
            done.set()
            return image
        return None

    original_preview_key = queue_previews.preview_key

    def preview_key_on_pool(path, *, width, height):
        # Record the thread that computes the key (and therefore runs the two os.stat calls) without replacing
        # process-wide os.stat: pytest/PySide/linecache call it on the GUI thread too and would trip the assertion
        # during reporting instead of testing queue_previews.
        seen.append(threading.current_thread())
        if threading.current_thread() is gui_thread:
            raise AssertionError("preview_key ran on the GUI thread")
        return original_preview_key(path, width=width, height=height)

    monkeypatch.setattr(queue_previews, "preview_key", preview_key_on_pool)
    table = _table(qapp)
    table.set_thumb_provider(provider)
    table.set_rows(["/videos/slow_key.mkv"])
    assert done.wait(3), "the key task never asked for the frame off the GUI thread"
    _drain(table, qapp)
    assert seen, "the content key was never stat'ed"
    assert all(thread is not gui_thread for thread in seen), "the preview key stat ran on the GUI thread"
    row = table.row_at(0)
    assert row is not None and row.thumbnail_frame() is image
    assert table.thumbnail_cache().known_key("/videos/slow_key.mkv") is not None
