"""A tail created while the pane stands at T starts AT T, not at the file's beginning.

The report (2026-12-09): a preview played to 9.635 s, Pause, Play - and the tail's first line read
`tail paused=0 opened=1 frames=0 anchor=- edge=0.0` while the picture decoded the file from 0.0 and the
caption still named 9.635 s.

The path, read off the code (not guessed):

* a pause does NOT rebuild the tail - `use_cases/transport.on_preview_pause_toggled` seeks the tail it has
  (`_resume_tail_at_the_pane`) and then calls `set_paused(False)`; the job-end handover does not either (it stops
  the tail and hands the pane to the finished file's decoder: `render_job.end_painters` + `use_cases/job`);
* a tail IS built on play by the no-owner branch of `on_preview_pause_toggled` (`_start_live_tail` ->
  `_ensure_live_tail`) and by `TailBridge.ensure`, and BOTH hand their start position to the reader before its
  first open: `ensure` seeks at "the page's held position" and then calls `start`, and the transport seeks again
  through `_resume_tail_at_the_pane`;
* the loop's first iteration consumed that ask against a reader with no path yet, `TailReader.seek` answered
  `0.0` and dropped it, and the reader then opened the file and decoded it from its first frame. Measured with
  the fake demuxer here: an ask for 5.0 before `start` published 0.0, 0.1, ... 4.9 - fifty frames of the file's
  beginning - while the same ask issued after the first open jumped straight to the target.

So `TailReader.begin_at` remembers a position asked for before the file could be opened, and the open applies it
in the file's own timeline (CONTENT time converted with the container's origin). The pause press's own rule is
untouched: a press on an OPEN file still goes through `seek`, and a held pane still publishes exactly its target.

Files live under the clone's `scratch/` - this cell may not write outside its workdir.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

# `harness/tests/conftest.py` puts `backend/` on `sys.path`, and `backend/rve_backend/constants.py` then shadows the app's
# own - the same preamble `test_file_bridge.py` needs, for the same import (`src.Util`).
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

pytest.importorskip("PySide6")

from src.preview.file_bridge import TailBridge  # noqa: E402
from src.preview.sink import TAIL  # noqa: E402
from src.preview.transport import tail as tail_module  # noqa: E402
from src.preview.transport.tail import LiveTailThread  # noqa: E402

# The fake demuxer and its file format are the tail suite's own: one definition, so a change to the file layout
# cannot leave two test files disagreeing about what a "frame" is. `_Host` is the four-accessor page double the
# bridge suite drives `TailBridge.ensure` with; this file drives the same construction over a real loop.
from test_file_bridge import _Host  # noqa: E402
from test_video_tail import FPS, FRAME_BYTES, _FakeContainer, _FakeStream  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

#: How far a published picture may be from the asked moment: one frame of the fake file, plus rounding.
ONE_FRAME = 1.0 / FPS + 1e-6

SCRATCH = os.path.join(_ROOT, "scratch")


@pytest.fixture(autouse=True)
def _qt_app(qapp):
    """Signals need an application object; the session fixture hands out the one QApplication."""
    return qapp


@pytest.fixture
def scratch_dir():
    """A directory inside the clone: this cell may not write outside its workdir."""
    import shutil
    import tempfile

    os.makedirs(SCRATCH, exist_ok=True)
    path = tempfile.mkdtemp(prefix="tail-resume-", dir=SCRATCH)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _written(path: str, count: int, start: int = 0) -> str:
    with open(path, "ab") as handle:
        for index in range(start, start + count):
            handle.write(bytes([(index + 1) % 256]) * FRAME_BYTES)
    return path


def _spawn(path: str, *, paused: bool, containers: list | None = None) -> LiveTailThread:
    """A tail over the fake demuxer, exactly as `TailBridge.ensure` builds the real one."""
    def factory(target: str) -> _FakeContainer:
        container = _FakeContainer(target)
        if containers is not None:
            containers.append(container)
        return container

    return LiveTailThread(path, interval_ms=20, max_frames_per_poll=4, paused=paused,
                          container_factory=factory)


def _wait_for(qapp, predicate, seconds: float = 5.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _pts(frames) -> list[float]:
    return [round(float(frame.pts), 3) for frame in frames]


def test_a_position_asked_for_before_the_first_open_is_the_first_picture(qapp, scratch_dir):
    """The pin: a tail created at T presents T first - the file's beginning is never on its surface.

    Before the fix this asked for 5.0 and published fifty frames from 0.0: the ask was consumed by the loop's
    first iteration against a reader that had no path, `seek`'s `path is None` early return answered 0.0, and the
    open that followed started at the file's own zero.
    """
    path = _written(os.path.join(scratch_dir, "growing.mkv"), 100)     # 0.0 .. 9.9 s
    containers: list[_FakeContainer] = []
    tail = _spawn(path, paused=False, containers=containers)
    frames = []
    tail.frame_ready.connect(frames.append)
    tail.seek(5.0)                                                     # the resume's ask, before `start`
    tail.start()
    try:
        assert _wait_for(qapp, lambda: bool(frames)), "the tail publishes its first picture"
        first = _pts(frames)[0]
        assert abs(first - 5.0) <= ONE_FRAME, (
            f"the tail starts AT the asked moment, not at the file's beginning (first frame {first})")
        assert min(_pts(frames)) > 4.5, f"nothing before the ask is played (got {_pts(frames)[:5]})"
        assert containers and containers[0].seeks, "the fresh container was positioned before it was read"
        offset, backward = containers[0].seeks[0]
        assert backward is True and abs(offset / 1_000_000 - 5.0) <= ONE_FRAME, \
            f"the ask reaches the demuxer as a backward seek at the target (got {offset} us)"
    finally:
        tail.stop_and_wait()


def test_a_held_tail_created_at_the_pane_shows_that_one_frame_and_holds(qapp, scratch_dir):
    """A resume may also start HELD (the bridge builds at the transport's own state): one frame, the target.

    The pause press's rule ("a held pane seeks ONE frame") is what this keeps: the position asked for at
    creation is not a licence to publish a per-poll burst past it.
    """
    path = _written(os.path.join(scratch_dir, "held.mkv"), 100)
    tail = _spawn(path, paused=True)
    frames = []
    tail.frame_ready.connect(frames.append)
    tail.seek(5.0)
    tail.start()
    try:
        assert _wait_for(qapp, lambda: bool(frames)), "a held tail still reads until it has its frame"
        time.sleep(0.4)                        # several polls' worth: a held pane must not advance
        qapp.processEvents()
        assert _pts(frames) == [5.0], f"exactly the asked frame, once (got {_pts(frames)})"
        assert abs(tail.produced_seconds - 5.0) <= ONE_FRAME, "its edge is the asked moment, not the file's end"
    finally:
        tail.stop_and_wait()


def test_the_ask_is_converted_from_the_panes_clock_with_the_files_own_origin(qapp, scratch_dir, monkeypatch):
    """The file's timeline starts at the writer's `make_zero` shift; the pane's clock does not.

    A tail asked for 5.0 s of CONTENT must land on the file's 5.083 s frame and name it 5.0 - the shift the reader
    subtracts from every published name (measured 2026-11-25: 0.083 s at 23.976 fps). Applying the ask before the
    open would have used an origin of 0 and put the first picture two frames early.
    """
    monkeypatch.setattr(_FakeStream, "start_time", 83, raising=False)
    monkeypatch.setattr(_FakeStream, "time_base", 1 / 1000, raising=False)
    monkeypatch.setattr(_FakeContainer, "origin", 0.083, raising=False)
    path = _written(os.path.join(scratch_dir, "shifted.mkv"), 100)
    containers: list[_FakeContainer] = []
    tail = _spawn(path, paused=False, containers=containers)
    frames = []
    tail.frame_ready.connect(frames.append)
    tail.seek(5.0)
    tail.start()
    try:
        assert _wait_for(qapp, lambda: bool(frames)), "the tail publishes its first picture"
        assert _pts(frames)[0] == pytest.approx(5.0, abs=ONE_FRAME), \
            f"the picture is named in CONTENT time (got {_pts(frames)[0]})"
        offset, _backward = containers[0].seeks[0]
        assert offset / 1_000_000 == pytest.approx(5.083, abs=ONE_FRAME), \
            f"the container is asked for the FILE's own timestamp (got {offset / 1_000_000:.3f} s)"
    finally:
        tail.stop_and_wait()


def test_the_later_of_two_asks_before_the_open_wins(qapp, scratch_dir):
    """The shipped resume asks twice: `TailBridge.ensure` seeks the page's position, then the transport's
    `_resume_tail_at_the_pane` seeks it again. The last ask is the position the picture starts on."""
    path = _written(os.path.join(scratch_dir, "twice.mkv"), 100)
    tail = _spawn(path, paused=False)
    frames = []
    tail.frame_ready.connect(frames.append)
    tail.seek(5.0)
    tail.seek(7.0)
    tail.start()
    try:
        assert _wait_for(qapp, lambda: bool(frames)), "the tail publishes its first picture"
        assert abs(_pts(frames)[0] - 7.0) <= ONE_FRAME, \
            f"the newest ask is the start (got {_pts(frames)[0]})"
    finally:
        tail.stop_and_wait()


def test_a_zero_ask_before_the_open_still_starts_at_the_files_beginning(qapp, scratch_dir):
    """Asking for 0.0 is "no position": the tail reads the file's first frame, exactly as before."""
    path = _written(os.path.join(scratch_dir, "zero.mkv"), 20)
    tail = _spawn(path, paused=False)
    frames = []
    tail.frame_ready.connect(frames.append)
    tail.seek(0.0)
    tail.start()
    try:
        assert _wait_for(qapp, lambda: bool(frames)), "the tail publishes its first picture"
        assert _pts(frames)[0] == 0.0, f"the file's own first frame (got {_pts(frames)[:3]})"
    finally:
        tail.stop_and_wait()


class _TailOverTheFakeDemuxer(LiveTailThread):
    """`LiveTailThread` as `TailBridge.ensure` builds it, with the fake demuxer and the QImage path.

    The bridge constructs the loop itself (`file_bridge.py::TailBridge.ensure`), so the only seam that keeps this
    test offscreen and free of PyAV is the class it imports.
    """

    def __init__(self, path, **kwargs) -> None:
        kwargs.pop("pixel_format", None)
        super().__init__(path, pixel_format="rgb24", container_factory=_FakeContainer, **kwargs)


def test_play_from_frame_zero_starts_at_zero_when_the_pane_holds_that_picture(qapp, scratch_dir, monkeypatch):
    """Play on a pane showing frame 0 plays FROM 0 - it must not throw the viewer into the render's tail.

    The 2026-12-19 session: Play at pane 0.000 while the render head was 9.591 s started the tail at 9.635 s
    (`resuming at the pane's position 9.633s (pane 0.000s, render head 9.633s ...)`). Frame 0 is a real position when
    `_pane_moment_known` is set (poster/first picture painted) - the same distinction the queue hand-back uses.
    """
    monkeypatch.setattr(tail_module, "LiveTailThread", _TailOverTheFakeDemuxer)
    path = _written(os.path.join(scratch_dir, "play-from-known-zero.mkv"), 100)   # 10 s
    host = _Host()
    host._preview_paused = False
    host._preview_playhead = 0.0
    host._pane_moment_known = True                  # the poster/first picture stands on frame 0
    host.produced_fraction = lambda: 0.5            # render head = 5.0 s
    host._clip_duration = lambda: 10.0
    bridge = TailBridge(host)
    host.tail = bridge
    host._live_tail_path = path

    bridge.start(path)
    bridge.ensure()
    tail = bridge._field("_live_tail")
    assert tail is not None
    try:
        assert _wait_for(qapp, lambda: bool(host.commits)), "the tail's first picture reaches the pane"
        shown = [round(float(entry[1]), 3) for entry in host.commits]
        assert shown[0] == pytest.approx(0.0, abs=ONE_FRAME), f"first picture is frame 0, got {shown[:4]}"
        assert max(shown[:3]) < 1.0, f"the tail jumped to the render head: {shown[:4]}"
        assert tail.requested_target is None, "no seek at all: the tail opens at the file's first frame"
    finally:
        tail.stop_and_wait()


def test_play_from_frame_zero_reads_the_panes_own_shown_time(qapp, scratch_dir, monkeypatch):
    """A poster/first frame at 0.000 is a real moment even when `_pane_moment_known` was never written.

    The poster commits straight to the pane (`_commit_result` -> `set_result`), so `shown_time()` is 0.0 while the
    page flag can still be False. The 15:00 session therefore still logged `resuming at ... 7.256s (pane 0.000s)`.
    """
    monkeypatch.setattr(tail_module, "LiveTailThread", _TailOverTheFakeDemuxer)
    path = _written(os.path.join(scratch_dir, "play-from-pane-shown.mkv"), 100)    # 10 s
    host = _Host()
    host._preview_paused = False
    host._preview_playhead = 0.0
    # NOTE: no `_pane_moment_known` on the host - only the pane itself names its picture.
    host.pane_obj.has_frame = lambda: True
    host.pane_obj.shown_time = lambda: 0.0
    host.produced_fraction = lambda: 0.5            # render head = 5.0 s
    host._clip_duration = lambda: 10.0
    bridge = TailBridge(host)
    host.tail = bridge
    host._live_tail_path = path

    bridge.start(path)
    bridge.ensure()
    tail = bridge._field("_live_tail")
    assert tail is not None
    try:
        assert _wait_for(qapp, lambda: bool(host.commits)), "the tail's first picture reaches the pane"
        shown = [round(float(entry[1]), 3) for entry in host.commits]
        assert shown[0] == pytest.approx(0.0, abs=ONE_FRAME), f"first picture is frame 0, got {shown[:4]}"
        assert max(shown[:3]) < 1.0, f"the tail jumped to the render head: {shown[:4]}"
        assert tail.requested_target is None, "no seek at all: the tail opens at the file's first frame"
    finally:
        tail.stop_and_wait()


def test_play_from_frame_zero_with_no_known_moment_falls_back_to_the_render_head(qapp, scratch_dir, monkeypatch):
    """Only a pane with NO moment yet (`_pane_moment_known` false) starts at the render head before the first open.

    Keeps the 2026-12-19 fix for the true-unknown case: starting the loop at 0 and seeking to the head afterwards
    read opening frames first and stalled on the seek.
    """
    monkeypatch.setattr(tail_module, "LiveTailThread", _TailOverTheFakeDemuxer)
    path = _written(os.path.join(scratch_dir, "play-from-zero.mkv"), 100)     # 10 s
    host = _Host()
    host._preview_paused = False                    # Play already cleared the hold
    host._preview_playhead = 0.0                    # the pane never left frame 0
    host.produced_fraction = lambda: 0.5            # render head = 5.0 s
    host._clip_duration = lambda: 10.0
    bridge = TailBridge(host)
    host.tail = bridge
    host._live_tail_path = path

    bridge.start(path)
    bridge.ensure()
    tail = bridge._field("_live_tail")
    assert tail is not None
    try:
        assert _wait_for(qapp, lambda: bool(host.commits)), "the tail's first picture reaches the pane"
        shown = [round(float(entry[1]), 3) for entry in host.commits]
        assert abs(shown[0] - 5.0) <= ONE_FRAME, f"first picture is the render head 5.0, got {shown[:4]}"
        assert min(shown) > 4.5, f"the file's opening frames were played first: {shown[:6]}"
        assert tail.requested_target == pytest.approx(5.0), "the start was handed to the tail before it opened"
    finally:
        tail.stop_and_wait()


def test_the_playhead_readout_follows_the_tail_first_picture(qapp, scratch_dir, monkeypatch):
    """The bridge's own resume: the first picture after Play is the pane's moment, and the caption IS that number.

    `TailBridge.ensure` builds the loop and seeks it at the page's held position before `start` (2026-11-25: "play
    starts from the seeker's position"), and every frame the loop delivers names the playhead
    (`_FileFollower._on_frame`). This drives the shipped construction - the page stands at 9.635 s, the file holds
    the whole clip - so the readout and the first picture are one number, not two.
    """
    monkeypatch.setattr(tail_module, "LiveTailThread", _TailOverTheFakeDemuxer)
    path = _written(os.path.join(scratch_dir, "finished-ish.mkv"), 100)     # 10 s, all written
    host = _Host()
    host._preview_paused = False                    # the transport is playing: this is the resume
    host._preview_playhead = 9.635                  # the pane's own moment
    host.produced_fraction = lambda: 1.0            # the render's head is the clip's end: nothing to clamp to
    host._clip_duration = lambda: 10.0
    bridge = TailBridge(host)
    host.tail = bridge
    host._live_tail_path = path

    bridge.start(path)
    bridge.ensure()
    tail = bridge._field("_live_tail")
    assert tail is not None, "the GUI tick builds the tail"
    try:
        assert _wait_for(qapp, lambda: bool(host.commits)), "the tail's first picture reaches the pane"
        shown = host.commits[0][1]                  # (source, pts, planes): the picture's own moment
        assert host.commits[0][0] == TAIL
        assert abs(shown - 9.635) <= ONE_FRAME, f"the first picture is the pane's moment (got {shown})"
        assert shown > 9.0, "the file's beginning is not what a resume shows"
        assert host._preview_playhead == pytest.approx(shown), \
            "the caption follows the first picture: one number, not two"
        assert host.pane_obj.progress, "the pane's strip is told the same moment"
        assert host.pane_obj.progress[-1]["playhead"] == pytest.approx(shown)
    finally:
        tail.stop_and_wait()
