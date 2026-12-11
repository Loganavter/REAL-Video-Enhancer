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

from src.preview.display_bridge import DisplayBridge  # noqa: E402
from src.preview.sink import FEED  # noqa: E402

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


def test_an_answer_to_a_newer_ask_is_not_this_asks_answer():
    """A9: an answer is the generation the pane asked for, exactly - a NEWER answer belongs to another ask.

    Red before: `picture_answers_seek` answered `answer >= wanted`, so the bridge admitted generation 8 for ask 7
    while the engine's rule refused it. The two spellings of one question are the defect this wave removes.
    """
    bridge, host, _reader, _feed = _bridge(paused=True, answer=8)
    bridge._seek_generation = 7
    bridge._display_seek_pending = True

    assert bridge.present() is False, "a picture answering a newer ask is not this ask's answer"
    assert host.commits == []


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


def _loan_bridge(written, *, clock, current_frame=5):
    """A bridge whose one-frame loan has gone out and whose renderer has produced (`currentFrame > 0`)."""
    host = types.SimpleNamespace(currentFrame=current_frame, _press=None, _seek_pressed_at=None)
    bridge = DisplayBridge(host, clock=clock)
    bridge._display_seek_pending = True
    bridge._display_loan_fraction = 0.0
    bridge._display_loan_at = 0.0
    bridge._display_loan_paid = False
    bridge._display_loan_asks = 0
    return bridge


def test_the_start_loan_keeps_asking_until_the_renderer_can_answer_it(monkeypatch):
    """D3 (`producer-surface.md` §D): the repair is bounded at three asks, and the pane stays empty after them.

    A render whose block attaches late (the recorded engine build alone is 62 s, `engine-build-times.json`) finds the
    first write already spent as its attach-time baseline; three re-asks one second apart stop before it can act, the
    loan stays pending, and the held pane refuses every picture until a person presses - which is exactly "the preview
    is empty and pressing does nothing". The repair keeps asking while the loan is unpaid, backing off so it can never
    supersede its own answer.
    """
    import src.preview.display_bridge as display_bridge

    written: list[tuple] = []
    monkeypatch.setattr(display_bridge.seek_use_case, "request_display_seek",
                        lambda tab, fraction, *, hold: written.append((float(fraction), bool(hold))) or True)
    clock = [0.0]
    bridge = _loan_bridge(written, clock=lambda: clock[0])

    for _ in range(20):
        clock[0] += 1.1
        bridge._renew_start_loan()

    assert len(written) >= 4, f"the loan stopped asking before the renderer could answer: {len(written)} writes"
    assert bridge._field("_display_loan_paid") is False
    assert bridge._field("_display_seek_pending") is True, "the held pane still has its ask outstanding"
    assert bridge._field("_display_loan_asks") == len(written)

    # ... and it backs off rather than polling the renderer: after the fourth ask the next one is seconds away.
    before = len(written)
    clock[0] += 1.1
    bridge._renew_start_loan()
    assert len(written) == before, "the renewal must not become a one-second poll"

    # An answered loan stops the renewal: a picture that names the ask closes it.
    bridge._display_loan_paid = True
    clock[0] += 100.0
    bridge._renew_start_loan()
    assert len(written) == before
