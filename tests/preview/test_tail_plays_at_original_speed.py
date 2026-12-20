"""The live preview plays at the FILE's own rate - and at the produced edge it freezes and STOPS.

Reported 2026-12-08: with a preview render running, pressing Play let the picture follow the newest written frames -
it played slower than realtime, chasing the render. That was the tail's live-edge rule (`LIVE_EDGE_S`): within 0.25 s
of the produced edge the picture took the writer's pace, "no pacing, no drops". The decision is the opposite:
playback is only ever at the original speed, and when the render has nothing more the picture holds its last frame and
the transport goes to paused (a slow render shows a few frames, freezes, and waits for Play - it does not play in slow
motion).

Two facts pinned here, both with a scripted reader and the real loop thread:

* frames whose timestamps are 0.2 s apart are PRESENTED ~0.2 s apart (1x), not at the poll rate;
* when the file stops producing, the tail pauses itself inside `EDGE_IDLE_S` and says so once (`reached_edge`), and a
  later Play continues from the held picture.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QObject, Signal  # noqa: E402

from src.preview.transport.tail import LiveTailThread  # noqa: E402


class _ScriptedReader(QObject):
    """A reader that hands out a fixed list of frames, then nothing - the job of a slow render."""

    frame_ready = Signal(object)
    error = Signal(str)
    seek_unavailable = Signal(str)

    script: list[float] = []

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self._pending = list(type(self).script)
        self._edge_pts = self._pending[-1] if self._pending else None
        self._published = 0

    def open(self, path: str) -> bool:
        return True

    def poll(self, max_frames: int | None = None) -> int:
        if not self._pending:
            return 0
        pts = self._pending.pop(0)
        self._published += 1
        self.frame_ready.emit(SimpleNamespace(pts=pts))
        return 1

    def seek(self, seconds: float, attempt_past_edge: bool = False) -> None:
        self._pending = [pts for pts in type(self).script if pts >= float(seconds)]

    def close(self) -> None:
        pass

    @property
    def published_frames(self) -> int:
        return self._published

    def _interval(self) -> float:
        return 0.2


class _RecordingTail(LiveTailThread):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.presented: list[tuple[float, float]] = []

    def _present(self, frame) -> None:
        # AFTER the pacing: `_present` sleeps until the frame's moment and only then emits it, so the time that
        # matters is the one after the call returns (recording before it measured the sleep's start, i.e. 233 ms for
        # 0.4 s of content while the emission was already 1x).
        super()._present(frame)
        self.presented.append((float(getattr(frame, "pts", 0.0) or 0.0), time.monotonic()))


def _run(qapp, tail, until, timeout: float = 6.0) -> None:
    deadline = time.monotonic() + timeout
    while not until() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


def test_frames_are_presented_at_the_files_own_rate(qapp, monkeypatch):
    _ScriptedReader.script = [0.0, 0.2, 0.4]
    monkeypatch.setattr("src.preview.transport.tail.TailReader", _ScriptedReader)
    tail = _RecordingTail("/fake/growing.mkv", paused=False)
    try:
        tail.start()
        _run(qapp, tail, lambda: len(tail.presented) >= 3)
        assert len(tail.presented) >= 3, f"only {len(tail.presented)} frames were shown"
        span = tail.presented[2][1] - tail.presented[0][1]
        assert span >= 0.30, (
            f"0.4 s of content was shown in {span * 1000:.0f} ms: the picture is chasing the writer instead of "
            f"playing at the file's rate")
    finally:
        tail.stop_and_wait()


def test_a_starved_render_freezes_the_picture_and_stops(qapp, monkeypatch):
    _ScriptedReader.script = [0.0, 0.2]
    monkeypatch.setattr("src.preview.transport.tail.TailReader", _ScriptedReader)
    tail = _RecordingTail("/fake/growing.mkv", paused=False)
    stopped: list[int] = []
    tail.reached_edge.connect(lambda: stopped.append(1))
    try:
        tail.start()
        _run(qapp, tail, lambda: bool(stopped), timeout=5.0)
        assert stopped, "the tail kept polling a file with nothing new instead of stopping"
        assert tail.paused is True
        assert len(tail.presented) >= 2, "the last picture must stay on screen, it was not presented"
        _run(qapp, tail, lambda: bool(stopped) and tail.paused, timeout=2.0)
        assert stopped == [1], "the stop must be announced once, not once per poll"
    finally:
        tail.stop_and_wait()


def test_play_again_reads_on_from_the_held_picture(qapp, monkeypatch):
    _ScriptedReader.script = [0.0, 0.2]
    monkeypatch.setattr("src.preview.transport.tail.TailReader", _ScriptedReader)
    tail = _RecordingTail("/fake/growing.mkv", paused=False)
    stopped: list[int] = []
    tail.reached_edge.connect(lambda: stopped.append(1))
    try:
        tail.start()
        _run(qapp, tail, lambda: bool(stopped), timeout=5.0)
        assert tail.paused is True
        presented_before = len(tail.presented)
        _ScriptedReader.script = [0.4, 0.6]          # the render wrote more while the pane was held
        tail._reader._pending = [0.4, 0.6]           # the reader under test is the one the loop owns
        tail.set_paused(False)
        _run(qapp, tail, lambda: len(tail.presented) > presented_before, timeout=5.0)
        assert len(tail.presented) > presented_before, "a second Play did not resume the picture"
    finally:
        tail.stop_and_wait()
