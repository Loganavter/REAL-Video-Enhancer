"""The one GUI-thread check shared by the queue's views and the preview cache.

A render-thread write reaches the queue store from a worker, and a view's hook must queue the write instead of
touching widgets there. The store's `QueueView`, the queue table's `QueueRowsView` and the preview cache all ask
the same question of their `QObject`: is the calling thread the object's own thread? A destroyed C++ object cannot
own a widget write either, so it answers `False`.
"""

from __future__ import annotations

from PySide6.QtCore import QThread


def on_gui_thread(owner) -> bool:
    """Whether the calling thread is `owner`'s thread; False when the C++ object is already gone."""
    try:
        return QThread.currentThread() is owner.thread()
    except Exception:  # pragma: no cover - a destroyed C++ object cannot own a widget write
        return False
