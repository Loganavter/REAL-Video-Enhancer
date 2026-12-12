"""`QueueView` - the GUI half of the render queue store: rows, selection and the page's repaint.

`RenderQueue` keeps the data and answers questions about it; it never writes a widget. Every
mutation ends in the ONE hook this object implements, ``apply(names, selection, current)``:

* a GUI-side mutation (``add``, ``add_many``, ``remove``, ``move``, ``clear``, ``requeue``) calls it
  on the GUI thread and the names/selection are written immediately, so a synchronous caller (the
  add button, a test) sees the rows it asked for;
* a render-thread status write (``take_next_pending``, ``mark_*``, ``update_progress``) calls the
  same hook from the worker. The hook does not touch a widget there: it keeps the LATEST payload
  and emits one signal, and Qt delivers the slot on this object's thread (the GUI thread) when the
  event loop turns. Coalescing is a feature - a 100 ms tick that wrote five statuses repaints once.

Why a Qt signal rather than a bare queued callable: emitting is thread-safe, Qt owns the queue, and
the connection is dropped with the widget. A plain callable would run on the render thread, and a
``QTimer.singleShot`` would need every caller to know which thread it stands on.

The slot writes the rows with ``ListView`` and then asks the page's ``refreshQueueRows`` (the call
that already exists), so the compact card, the preview mirror and the row repaint happen on the
same path they always did.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QThread, Signal

from .list_view import ListView


class QueueView(QObject):
    """Apply the store's rows/selection on the GUI thread, then ask the page to repaint."""

    #: A render-thread payload is waiting; Qt queues this slot onto this object's thread.
    sync_requested = Signal()

    def __init__(self, table, *, refresh=None, names=None, parent=None) -> None:
        super().__init__(parent)
        self._list = ListView(table)
        self._refresh = refresh
        #: A callable that reads the store's CURRENT names (``RenderQueue.get_names``). A queued payload may be older
        #: than a GUI add that landed while the slot waited, so the slot applies the latest names, never a stale
        #: snapshot - a stale rebuild would drop a row from the table until the next full write.
        self._names = names
        #: The newest render-thread payload. One slot run applies it; an older one is already stale.
        self._pending = None
        self._pending_select = None
        self._pending_lock = threading.Lock()
        self.sync_requested.connect(self._apply_pending)

    # -- the store's protocol ------------------------------------------------------------------------

    def list_widget(self):
        """The model's own list surface (the row source binds it, the card mirrors its selection)."""
        return self._list.list_widget()

    def selected_rows(self) -> list[int]:
        return self._list.selected_rows()

    def apply(self, names, selection=None, current=None) -> None:
        """The ONE sync hook: apply the rows where it is legal, queue them where it is not."""
        if self._on_gui_thread():
            self._apply(list(names), selection, current)
            return
        with self._pending_lock:
            self._pending = (list(names), selection, current)
        self.sync_requested.emit()
    def select(self, index: int) -> int | None:
        """Move the current row on the GUI thread; from a worker, queue the move for the next turn."""
        if self._on_gui_thread():
            moved = self._list.select(int(index))
            self._refresh_page()
            return moved
        with self._pending_lock:
            self._pending_select = int(index)
        self.sync_requested.emit()
        return None

    def set_refresh(self, refresh) -> None:
        """Point the hook at the page's one refresh call (``ProcessTab.refreshQueueRows``)."""
        self._refresh = refresh

    # -- the queued path -----------------------------------------------------------------------------

    def _on_gui_thread(self) -> bool:
        try:
            return QThread.currentThread() is self.thread()
        except Exception:            # pragma: no cover - a destroyed C++ object cannot own a write
            return False

    def _apply_pending(self) -> None:
        with self._pending_lock:
            payload = self._pending
            select = self._pending_select
            self._pending = None
            self._pending_select = None
        if payload is not None:
            names, selection, current = payload
            provider = self._names
            if callable(provider):
                try:
                    names = provider()
                except Exception:        # pragma: no cover - a store torn down with a payload in flight
                    pass
            self._apply(names, selection, current)
        elif select is not None:
            self._list.select(select)
            self._refresh_page()

    def _apply(self, names, selection, current) -> None:
        self._list.apply(names, selection, current)
        self._refresh_page()

    def _refresh_page(self) -> None:
        refresh = self._refresh
        if not callable(refresh):
            return
        try:
            refresh()
        except Exception:            # pragma: no cover - a page torn down while a payload was queued
            pass
