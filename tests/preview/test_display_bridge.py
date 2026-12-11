"""`DisplayBridge` owns the display block: the byte, the admission gates and the one commit path.

Offscreen, no GPU and no shared memory: the three rows drive the bridge with a small host that implements the five
accessors the page exposes (`pane`, `commit`, `policy_source`, `paused`, `pane_visible`). What is pinned is the seam
phase 5b-2 moved out of `ProcessTab`: a wanted byte, the held/loan gates and the release on close. The unchanged
`test_display_wiring.py` pins the page still calls the bridge correctly; this file pins the bridge itself.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - the branch depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from PySide6.QtGui import QImage  # noqa: E402

from src.ui.preview.display_bridge import DisplayBridge  # noqa: E402
from src.ui.preview.sink import FEED  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _Reader:
    """The block as the bridge reads it: one wanted byte, one release."""

    attached = True

    def __init__(self) -> None:
        self.wants: list[bool] = []
        self.released = False

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))

    def release(self) -> None:
        self.released = True


class _Feed:
    """The chain over the block: it forwards the byte and names one picture."""

    attached = True

    def __init__(self, reader, *, answer=None, moment=1.888) -> None:
        self.reader = reader
        self.image = lambda: _PICTURE
        self.answer = answer
        self.moment = moment
        self.detached = False

    def set_wanted(self, wanted: bool) -> None:
        self.reader.set_wanted(wanted)

    def shown(self):
        return ("seq", 196)

    def shown_time(self):
        return self.moment

    def shown_seek(self):
        return self.answer

    def detach(self) -> None:
        self.detached = True


class _Host:
    """The five accessors, with the host's commit calls recorded so the gate is judged by its effect."""

    def __init__(self, *, paused: bool = False) -> None:
        self._paused = paused
        self.commits: list[tuple] = []

    def pane(self):
        return None

    def policy_source(self):
        return types.SimpleNamespace(accepts=lambda source: True)

    def paused(self) -> bool:
        return self._paused

    def pane_visible(self) -> bool:
        return True

    def commit(self, source, moment, image) -> None:
        self.commits.append((source, moment, image))


_PICTURE = QImage(2, 2, QImage.Format.Format_RGB888)


def _bridge(*, paused: bool = False, answer=None, moment=1.888):
    host = _Host(paused=paused)
    bridge = DisplayBridge(host)
    reader = _Reader()
    feed = _Feed(reader, answer=answer, moment=moment)
    bridge._display = reader
    bridge._feed = feed
    return bridge, host, reader, feed


def test_wanted_byte_and_present_commit_through_the_host():
    """(a) The byte is written through the chain; an unheld picture reaches the host's one painter."""
    bridge, host, reader, _feed = _bridge()

    bridge.set_wanted(True)
    assert reader.wants[-1] is True
    bridge.set_wanted(False)
    assert reader.wants[-1] is False

    assert bridge.present() is True
    assert host.commits == [(FEED, 1.888, _PICTURE)], "the bridge commits through the host, never to a pane itself"
    assert bridge.installed() is True
    assert bridge.shown() == ("seq", 196)


def test_a_held_bridge_refuses_a_streaming_frame_and_admits_the_loans_answer():
    """(b) The gate is judged on the host's commits: a streaming frame is not the frame a hold asked for."""
    bridge, host, reader, feed = _bridge(paused=True, answer=None)
    bridge._seek_generation = 7
    bridge._display_seek_pending = True

    # The renderer keeps publishing after the ask: a picture with no answer generation closes nothing.
    assert bridge.present() is False
    assert host.commits == [], "a streaming frame must not take the held plate"
    assert bridge._refused_stream is True
    assert bridge._display_seek_pending is True

    # One publication later: the answer names the generation the loan asked for.
    feed.answer = 7
    assert bridge.present() is True
    assert host.commits == [(FEED, 1.888, _PICTURE)]
    assert bridge._display_loan_paid is True
    assert bridge._display_seek_pending is False
    assert reader.wants[-1] is False, "the hold resumes after its one frame"


def test_close_releases_the_reader_and_a_later_present_is_a_no_op():
    """(c) No block outlives its pass: the reader is released and nothing can commit afterwards."""
    bridge, host, reader, _feed = _bridge()
    bridge._feed = None                      # a reader-only tab: the bridge itself owns the block
    bridge.close()

    assert reader.released is True
    assert bridge._display is None and bridge._feed is None
    assert bridge.installed() is False

    # The feed cannot emit after the block is released, so the next `present()` carries no picture.
    assert bridge.present() is None
    assert host.commits == [], "a closed bridge has no block to poll and cannot paint"
