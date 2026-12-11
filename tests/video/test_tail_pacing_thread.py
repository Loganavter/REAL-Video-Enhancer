"""The live tail's PACING runs in the reader's thread, not on the GUI thread.

Measured symptom (2026-12-03): `LiveTailThread.run` connected the reader's `frame_ready` to
`self._present` with an AutoConnection. The receiver (`self`) was constructed on the GUI thread, so
the slot was QUEUED to the GUI even though the signal is emitted in the loop thread. `_present` then
calls `_sleep(min(ahead, MAX_PRESENT_WAIT_S))` - up to 0.5 s - so a backlog frame froze the window
during a preview render. The class docstring already says the loop and its pacing live in the tail
thread; this test pins that claim: `_present` must execute in the `LiveTailThread` itself, while
`LiveTailThread.frame_ready` (emitted from `_present`) keeps its normal queued delivery to the GUI.

Offscreen, no decoder: the reader is a fake QObject that emits one frame synchronously from `open`
(which the loop calls in its own thread), and the tail under test records `QThread.currentThread()`
inside `_present`.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QObject, QThread, Signal  # noqa: E402

from src.preview.transport.tail import LiveTailThread  # noqa: E402


class _FakeReader(QObject):
    """The `TailReader` surface the loop drives, with one frame emitted inside its own thread."""

    frame_ready = Signal(object)
    error = Signal(str)
    seek_unavailable = Signal(str)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self._edge_pts = None

    def open(self, path: str) -> bool:
        # `open` is called from `run()`, i.e. in the loop thread: emitting here is synchronous in that
        # thread, exactly how a real reader's poll hands a decoded frame to `_present`.
        self.frame_ready.emit(SimpleNamespace(pts=0.0))
        return True

    def poll(self, max_frames: int | None = None) -> int:
        return 0

    def close(self) -> None:
        pass

    @property
    def published_frames(self) -> int:
        return 0

    def _interval(self) -> float:
        return 0.033


class _RecordingTail(LiveTailThread):
    """A tail that records WHICH thread actually executes the pacing slot."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.presented_in: QThread | None = None

    def _present(self, frame) -> None:
        self.presented_in = QThread.currentThread()
        super()._present(frame)


def test_pacing_runs_in_the_reader_thread_not_the_gui(qapp, monkeypatch):
    """`_present` is a direct hop from the reader, never a queued call onto the GUI thread.

    Red before the fix: AutoConnection queues the slot to the GUI thread (the receiver was built
    there), so `presented_in is gui_thread` and the assertion below fails. Green after: the hop is
    explicit, `_present` runs in the loop thread, and the recorded thread is the tail itself.
    """
    monkeypatch.setattr("src.preview.transport.tail.TailReader", _FakeReader)
    gui_thread = QCoreApplication.instance().thread()
    tail = _RecordingTail("/fake/clip.mkv", paused=False)
    try:
        tail.start()
        deadline = time.monotonic() + 5.0
        while tail.presented_in is None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert tail.presented_in is not None, "the reader emitted one frame; _present must have run"
        assert tail.presented_in is not gui_thread, (
            "the pacing hop must NOT run on the GUI thread: a 0.5 s sleep there freezes the window "
            "during a preview render"
        )
        assert tail.presented_in is tail, (
            "_present must execute in the reader/loop thread (the LiveTailThread itself), not the GUI"
        )
    finally:
        tail.stop_and_wait()
