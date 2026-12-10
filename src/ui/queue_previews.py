"""The queue rows' pictures: a frame is fetched when a row is LOOKED AT, never for the whole folder.

`RenderQueueTable` shows a 64x36 crop of the queued file in every row. The row is a view, so the picture is not part
of it: this module owns which frame belongs to which row, and its two decisions are the reason it exists.

* **the key is the CONTENT, not the path.** `PreviewKey` is `(path, mtime_ns, size, width, height)`. A path alone is
  the collision this shape avoids: a file re-encoded in place keeps its name and changes its picture, and a cache
  keyed by the name would hand the new row the old file's frame - and, because rows are recycled, could hand it to a
  DIFFERENT row. A file that cannot be stat'ed gets the `(path, 0, 0, ...)` key, whose answer is cached like any
  other: a gone file is asked about once, not on every scroll.
* **the request is for a WINDOW, not for a queue.** `begin_window(paths)` declares what is on screen. A decode that
  was queued for a row which has since left the window is dropped before it spends an ffmpeg call, and a frame that
  lands for a row nobody shows is still cached (it is content-keyed, so it can only ever be right) but never
  painted. The pool is this object's own, so a folder's previews cannot starve the rest of the app's work, and the
  caller may hand the same cache to both hosts of the queue.

The DECODER is injected, never imported: `provider(path) -> QImage | None`. In the app that provider is the closure
`ProcessTab.installQueueRows` builds over `RenderQueue.getQueue()` and `video.fast_seek.decode_once` (the existing
one-shot still route, ffmpeg's own seek, capped to the row's box) - one decoder for the whole app, not a second one
here. A widget module that imported ffmpeg at import time would drag it into every widget test.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from . import queue_trace

#: How many decoded frames are kept. A screen of rows is ~20; the rest is scroll-back headroom. Bounded on purpose:
#: a 300-file folder must not hold 300 decoded frames in memory.
PREVIEW_CACHE_CAPACITY = 48
#: How many decodes run at once. Two fills a screen quickly without turning a folder add into a fan-out that competes
#: with the render pass for CPU and for ffmpeg processes.
PREVIEW_POOL_THREADS = 2
#: Priority bands on this cache's own pool (Qt: a HIGHER number is started first). `request(..., priority=...)`.
PREVIEW_PRIORITY_VISIBLE = 10
PREVIEW_PRIORITY_BACKGROUND = 0


@dataclass(frozen=True)
class PreviewKey:
    """One picture of one file at one crop size: the cache's identity for a frame.

    `mtime_ns` and `size` are what make two different pictures of the same PATH two different keys; `width`/`height`
    are the crop the caller asked for, so a row that grows (a UI scale change) does not read the old tiny frame.
    """

    path: str
    mtime_ns: int
    size: int
    width: int
    height: int


def preview_key(path: Any, *, width: int, height: int) -> PreviewKey:
    """The content key for `path` at a `width`x`height` crop. A path that cannot be stat'ed keys as `(path, 0, 0)`."""
    name = str(path or "")
    width = max(1, int(width))
    height = max(1, int(height))
    if not name:
        return PreviewKey("", 0, 0, width, height)
    try:
        info = os.stat(name)
    except OSError:
        return PreviewKey(name, 0, 0, width, height)
    mtime_ns = getattr(info, "st_mtime_ns", None)
    if mtime_ns is None:  # pragma: no cover - an os that only states the float
        mtime_ns = int(float(getattr(info, "st_mtime", 0.0)) * 1_000_000_000)
    return PreviewKey(name, int(mtime_ns), int(getattr(info, "st_size", 0)), width, height)


class _PreviewSignals(QObject):
    """The worker's hop back to the GUI thread: one signal, carrying the KEY it was asked about."""

    finished = Signal(object, object)


class _PreviewTask(QRunnable):
    """One provider call on the cache's pool, abandoned when its row is no longer on screen."""

    def __init__(self, key: PreviewKey, provider: Callable[[str], Any], cache: "QueuePreviewCache",
                 generation: int):
        super().__init__()
        self._key = key
        self._provider = provider
        self._cache = cache
        self._generation = int(generation)
        self.setAutoDelete(True)

    def run(self) -> None:
        cache = self._cache
        if not cache.wants(self._key, self._generation):
            cache.abandoned(self._key, self._generation)
            return
        try:
            frame = self._provider(self._key.path)
        except Exception:  # pragma: no cover - a provider double that raises is a miss, not a broken queue
            frame = None
        cache.deliver(self._key, frame, self._generation)


class QueuePreviewCache(QObject):
    """Frames for the queue rows: content-keyed, bounded, decoded on this object's own pool.

    The table calls `frame(path)` for the rows it has BOUND (the ones in view), so a folder of 300 files asks for the
    pictures of the ~20 rows a person can see. `begin_window(paths)` says which rows are current; a decode queued for a
    window that has since moved is dropped before it runs (`wants`), which is what keeps a scroll from paying for
    pictures nobody will look at.
    """

    #: `(path, frame)` - the path spelling, kept because a row addresses its file by path.
    frame_ready = Signal(str, object)
    #: `(PreviewKey, frame)` - the KEY spelling. A row must compare it with `key(path)` before painting, so a late
    #: arrival for a recycled row (or for a file replaced on disk) is dropped instead of painted over another file.
    key_ready = Signal(object, object)

    def __init__(self, capacity: int = PREVIEW_CACHE_CAPACITY, *, threads: int = PREVIEW_POOL_THREADS,
                 size: tuple[int, int] = (64, 36), parent: QObject | None = None):
        super().__init__(parent)
        self._provider: Callable[[str], Any] | None = None
        self._capacity = max(1, int(capacity))
        self._size = (max(1, int(size[0])), max(1, int(size[1])))
        self._frames: "OrderedDict[PreviewKey, Any]" = OrderedDict()
        self._pending: set[PreviewKey] = set()
        self._window: set[PreviewKey] = set()
        self._generation = 0
        self._signals = _PreviewSignals()
        # Emitted from a pool thread; the receiver lives on the GUI thread, so Qt queues the call there and no widget
        # is ever touched by the decoder.
        self._signals.finished.connect(self._on_finished)
        # The cache's OWN pool, never the process-wide one: a folder's previews must not take the app's workers.
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, int(threads)))

    # -- wiring -------------------------------------------------------------------------------------

    def set_provider(self, provider: Callable[[str], Any] | None) -> None:
        """Hand the cache the app's decoder (or None to stop decoding: the rows keep their placeholder)."""
        self._provider = provider

    def provider(self) -> Callable[[str], Any] | None:
        return self._provider

    def pool(self) -> QThreadPool:
        """The dedicated pool (a probe/test waits on it; hosts never need it)."""
        return self._pool

    def size(self) -> tuple[int, int]:
        """The crop this cache asks for - part of every key, so a scale change cannot read the old frame."""
        return self._size

    # -- the keys -----------------------------------------------------------------------------------

    def key(self, path: Any) -> PreviewKey:
        """The content key `path` has RIGHT NOW (a file replaced on disk gets a different key)."""
        return preview_key(path, width=self._size[0], height=self._size[1])

    def cached(self, path: Any) -> bool:
        """Whether this path's CURRENT content has an answer already (a frame, or a recorded miss)."""
        return self.key(path) in self._frames

    # -- the window ---------------------------------------------------------------------------------

    def begin_window(self, paths: Iterable[Any], *, priority: int = PREVIEW_PRIORITY_VISIBLE) -> None:
        """Declare the rows on screen: decodes queued for anything else are abandoned before they run.

        A new window also bumps the generation, so a task queued for the previous window and not yet started answers
        `wants() == False` and returns without calling the provider - the visible-first part of the contract (see the
        module docstring). Keys that are still wanted are not re-queued.

        An in-flight key is NOT forgotten here: a row that scrolls out and back while its decode is queued would
        otherwise be asked for twice, and the task's own completion (a frame or an abandon) is what clears it.
        """
        keys = {self.key(path) for path in paths if str(path or "")}
        self._window = keys
        self._generation += 1

    def begin_window_keys(self, keys: Iterable[Any], *, priority: int = PREVIEW_PRIORITY_VISIBLE) -> None:
        """`begin_window` for a caller that has the KEYS already.

        The window is built from keys by whoever just looked each row up once; re-deriving them from paths here would
        stat every visible file a second time for the same answer (measured 2026-12-10: a 24-row window asked 232
        content keys per scroll event, most of them repeats).
        """
        self._window = {key for key in keys if key is not None}
        self._generation += 1

    def frame_for(self, key: Any, *, priority: int = PREVIEW_PRIORITY_VISIBLE) -> Any:
        """The cached frame for an already-computed key; asks the provider once when this content is unknown."""
        if key is None or self._provider is None:
            return None
        if key in self._frames:
            self._frames.move_to_end(key)
            return self._frames[key]
        self.request_key(key, priority=priority)
        return None

    def cached_frame_for(self, key: Any) -> Any:
        """The frame for a key WITHOUT asking the provider: `None` means "not decoded yet", and nothing is queued.

        The window asks for the viewport's rows first; the overscan rows one screen away may wait until they are looked
        at (or until a later pass finds them on screen). Opening a folder used to queue a decode for every row in the
        window at once, and on a real 1080p/4K file a decode is hundreds of milliseconds of CPU - twenty of them on two
        threads is seconds of the machine, which reads as "the tab takes 3-4 s to appear" (reported 2026-12-10).
        """
        if key is None:
            return None
        if key in self._frames:
            self._frames.move_to_end(key)
            return self._frames[key]
        return None

    def request_key(self, key: Any, *, priority: int = PREVIEW_PRIORITY_VISIBLE) -> None:
        """Start one decode for an already-computed key (no lookup, no stat)."""
        if key is None or self._provider is None:
            return
        if key in self._frames or key in self._pending:
            return
        self._pending.add(key)
        queue_trace.count("decodes")
        self._pool.start(_PreviewTask(key, self._provider, self, self._generation), int(priority))

    def wants(self, key: PreviewKey, generation: int) -> bool:
        """Whether a queued decode is still worth running (its own window is current, or it is in the new one)."""
        if key in self._frames:
            return False
        return int(generation) == self._generation or key in self._window

    def window(self) -> set[PreviewKey]:
        """The keys of the rows the last `begin_window` declared (a test reads this)."""
        return set(self._window)

    # -- the frames ---------------------------------------------------------------------------------

    def frame(self, path: Any, *, priority: int = PREVIEW_PRIORITY_VISIBLE) -> Any:
        """The cached frame for `path`; asks the provider ONCE (asynchronously) when this content is unknown."""
        name = str(path or "")
        if not name or self._provider is None:
            return None
        return self.frame_for(self.key(name), priority=priority)

    def request(self, path: Any, *, priority: int = PREVIEW_PRIORITY_VISIBLE) -> None:
        """Start one decode for `path`'s CURRENT content, if there is a provider, no answer and nothing in flight."""
        name = str(path or "")
        if not name or self._provider is None:
            return
        self.request_key(self.key(name), priority=priority)

    def forget(self, path: Any) -> None:
        """Drop this path's cached answer (its next look asks again)."""
        key = self.key(path)
        self._frames.pop(key, None)

    def clear(self) -> None:
        """Drop every cached frame and every in-flight marker (a queue cleared, a provider replaced)."""
        self._frames.clear()
        self._pending.clear()
        self._generation += 1

    # -- the pool thread's side ---------------------------------------------------------------------

    def deliver(self, key: PreviewKey, frame: Any, generation: int) -> None:
        """Hand a decoded frame to the GUI thread (never touches a widget from here)."""
        self._signals.finished.emit(key, frame)

    def abandoned(self, key: PreviewKey, generation: int) -> None:
        """A queued decode was dropped: say so on the GUI thread, so the key can be asked about again later."""
        self._signals.finished.emit(key, _ABANDONED)

    def _on_finished(self, key: Any, frame: Any) -> None:
        if not isinstance(key, PreviewKey):  # pragma: no cover - the signal is typed by construction
            return
        self._pending.discard(key)
        if frame is _ABANDONED:
            # A decode whose row left the window before it started: free, and the trace says so.
            queue_trace.count("dropped")
            return
        self._frames[key] = frame
        queue_trace.count("landed")
        self._frames.move_to_end(key)
        while len(self._frames) > self._capacity:
            self._frames.popitem(last=False)
        self.frame_ready.emit(key.path, frame)
        self.key_ready.emit(key, frame)


class _Abandoned:
    """The sentinel a dropped decode delivers: `None` is a real answer (this file has no frame)."""

    def __repr__(self) -> str:  # pragma: no cover - a debug spelling
        return "<abandoned>"


_ABANDONED = _Abandoned()

#: The cache's old name: `RenderQueueTable.thumbnail_cache()` predates it, and both spellings are one object.
QueueThumbnailCache = QueuePreviewCache
