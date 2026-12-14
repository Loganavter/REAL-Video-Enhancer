"""Phase 6a: the frame seam - the funnel carries the declaration, the sink obeys one frame verdict.

Before this wave the page's funnel built a `FrameRef` with no origin and no instance id, so the sink fell back to
`_ORIGIN_BY_SOURCE` and judged every page-funneled picture by its source name - an INPUT frame was fenced by the
RESULT generation. The funnel is now a CARRIER of what the producer declared, and `sink.present` asks
`arbiter.decide_frame` once and follows its `winner`/`code`. These tests prove the wiring with a spy rather than
assuming it, then pin the three cases the rule exists for: a stale INPUT is admitted by identity, a stale RESULT is
refused by the epoch fence, and an undeclared origin takes the conservative RESULT fence and says so in its line.

Offscreen: real `FrameRef` and real `PreviewSink`, no window, no decoder, no app construction.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.preview import arbiter  # noqa: E402
from src.preview.frame import FrameRef  # noqa: E402
from src.preview.sink import FEED, FILE, QUEUE, PreviewSink  # noqa: E402
from src.preview.transport import telemetry  # noqa: E402

pytest.importorskip("PySide6")

_FRAME_FACTS = {"painter", "tab_changed", "instance_matches", "origin", "epoch_matches",
                "queue_empty", "panning", "moment_behind", "answers_seek", "source"}


def _page(sink, commits, *, generation=201):
    """The minimal field bag the module-level funnels are driven with (the behaviour oracle's shape)."""
    return types.SimpleNamespace(
        _result_generation=generation,
        _preview_sink=lambda: sink,
        _commit_result=lambda moment, image, gen: commits.append(("commit", moment, gen)),
        _commit_result_planes=lambda *a, **k: commits.append(("planes",)),
        _queue_pane_owns=False, _queue_pane_decoder=None, _queue_pane_path=None,
        renderProcess=None,
        _preview_playback_path="/out/clip.mkv",
        currentRenderOptions=types.SimpleNamespace(outputPath="/out/clip.mkv"),
    )


# -- the wiring: a spy on decide_frame controls the sink's action -----------------------------------------


def test_the_sink_follows_the_arbiter_verdict_not_a_second_decision(monkeypatch):
    """A monkeypatched refusal stops the paint; an admission paints - and the fact bundle is the named ten."""
    seen: list[dict] = []
    outcome = ["refuse"]

    def fake_decide_frame(facts):
        seen.append(dict(facts))
        if outcome[0] == "refuse":
            return arbiter.Verdict(None, "stale-result", facts, (), "frame.stale-result")
        return arbiter.Verdict(QUEUE, "admit", facts, (), "frame.admit")

    monkeypatch.setattr(arbiter, "decide_frame", fake_decide_frame)
    painted: list = []
    sink = PreviewSink(active_source=lambda: QUEUE, current_serial=lambda: 1,
                       commit=lambda moment, image, gen: painted.append((moment, gen)))
    frame = FrameRef(QUEUE, 1, pts=1.0, origin="INPUT", instance_id=7)

    assert sink.present(QUEUE, frame=frame, commit=lambda: painted.append("commit")) is False
    assert painted == [], "a refused verdict painted"
    assert sink.current_source() is None and sink.dropped(QUEUE) == 1
    assert len(seen) == 1 and set(seen[0]) == _FRAME_FACTS, f"the fact bundle is not the ten named facts: {seen}"

    outcome[0] = "admit"
    assert sink.present(QUEUE, frame=frame, commit=lambda: painted.append("commit")) is True
    assert painted == ["commit"], "an admitted verdict did not paint"
    assert sink.current_source() == QUEUE and len(seen) == 2


# -- the funnel keeps the declaration ----------------------------------------------------------------------


def test_a_successor_instance_paints_over_the_held_picture_and_a_superseded_one_does_not():
    """A decoder reopened for the same item is a NEWER instance, not a foreign one.

    The held picture carries the instance of the decoder it replaced (the queue reopens its decoder on a Fit<->zoom
    box change, and a row change builds a new one). Instance ids are monotonic, so the successor must paint; the
    superseded decoder's queued frame must still be refused after the successor has painted.
    """
    commits: list = []
    sink = PreviewSink(active_source=lambda: QUEUE, current_serial=lambda: 1,
                       commit=lambda moment, image, gen: commits.append((moment, gen)))
    old = FrameRef(QUEUE, 1, pts=0.0, origin="INPUT", instance_id=11)
    successor = FrameRef(QUEUE, 2, pts=0.0, origin="INPUT", instance_id=12)
    late_old = FrameRef(QUEUE, 3, pts=0.0, origin="INPUT", instance_id=11)

    assert sink.present(QUEUE, frame=old, commit=lambda: commits.append("old")) is True
    assert sink.present(QUEUE, frame=successor, commit=lambda: commits.append("new")) is True, (
        "the replacement decoder's frame is not foreign to the picture the old decoder left on the pane")
    assert sink.present(QUEUE, frame=late_old, commit=lambda: commits.append("late")) is False, (
        "a superseded decoder's queued frame painted over its successor")
    assert commits == ["old", "new"]


def test_an_input_through_the_funnel_is_admitted_with_a_stale_serial():
    """A real `FrameRef` from `_pane_result` carries INPUT/7, and the stale serial is written, not fenced."""
    from src.ui.tabs.ProcessTab import _pane_result

    painted: list = []
    commits: list[tuple] = []
    real = PreviewSink(active_source=lambda: QUEUE, current_serial=lambda: 201,
                       commit=lambda moment, image, gen: commits.append((moment, gen)))

    class _RecordingSink:
        def present(self, source, *, frame, commit):
            painted.append((source, frame))
            return real.present(source, frame=frame, commit=commit)

    page = _page(_RecordingSink(), commits)
    # serial 3 is stale against the page's 201: an INPUT's epoch is a RECORD (the current one), never a fence.
    _pane_result(page, object(), 1.5, "image", source=QUEUE, origin="INPUT", instance_id=7, epoch=3)

    source, frame = painted[0]
    assert isinstance(frame, FrameRef), "the funnel did not build a real FrameRef"
    assert source == QUEUE and (frame.origin, frame.instance_id, frame.serial) == ("INPUT", 7, 3)
    # The funnel commits with the stamp it was given (its existing contract); what phase 6a proves is that the
    # picture was ADMITTED despite serial 3 being stale against the page's 201 - a RESULT fence would have refused.
    assert len(commits) == 1 and commits[0][0] == "commit" and commits[0][1] == 1.5, commits
    assert real.current_source() == QUEUE and real.dropped(QUEUE) == 0


def test_the_planes_funnel_copies_the_declaration_too():
    """Both funnels are carriers; the YUV route must not be the one that drops origin/instance."""
    from src.ui.tabs.ProcessTab import _pane_result_planes

    painted: list = []
    real = PreviewSink(active_source=lambda: QUEUE, current_serial=lambda: 201,
                       commit=lambda moment, image, gen: None)

    class _RecordingSink:
        def present(self, source, *, frame, commit):
            painted.append(frame)
            return real.present(source, frame=frame, commit=commit)

    page = _page(_RecordingSink(), [])
    _pane_result_planes(page, object(), None, None, 4, 4, source=QUEUE, index=3, pts=2.0,
                        origin="INPUT", instance_id=7, epoch=3)

    assert painted and (painted[0].origin, painted[0].instance_id) == ("INPUT", 7)
    assert real.current_source() == QUEUE


# -- the three proven cases -------------------------------------------------------------------------------


def test_a_stale_result_is_refused_by_the_epoch_fence(monkeypatch):
    """A RESULT with a stale serial is refused; the verdict's recorded code is `epoch` (the serial line)."""
    seen: list[tuple] = []
    sink = PreviewSink(active_source=lambda: FILE, current_serial=lambda: 5,
                       commit=lambda moment, image, gen: None)
    original = sink._refuse

    def spy(source, verdict, picture=None, *, origin=None):
        seen.append((source, verdict.code, origin))
        return original(source, verdict, picture, origin=origin)

    monkeypatch.setattr(sink, "_refuse", spy)
    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    painted: list = []
    try:
        frame = FrameRef(FILE, 4, pts=1.0, origin="RESULT", instance_id=7)
        assert sink.present(FILE, frame=frame, commit=lambda: painted.append("paint")) is False
    finally:
        telemetry.set_writer(None)
    assert painted == [], "a stale RESULT reached the pane"
    assert seen == [(FILE, "epoch", "RESULT")], f"the verdict code was not recorded: {seen}"
    assert sink.dropped(FILE) == 1 and sink.current_source() is None
    assert any("why=serial" in line and "origin=RESULT" in line for line in lines), lines


def test_an_undeclared_origin_takes_the_result_fence_and_the_line_says_so():
    """No declaration means the conservative RESULT fence, and the refusal line names `origin=-`."""
    serial = [5]
    sink = PreviewSink(active_source=lambda: FEED, current_serial=lambda: serial[0],
                       commit=lambda moment, image, gen: None)
    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    painted: list = []
    try:
        # No declared origin: the sink falls to _ORIGIN_BY_SOURCE[FEED] = RESULT, so serial 4 is stale against 5.
        assert sink.present(FEED, frame=FrameRef(FEED, 4, pts=1.0),
                            commit=lambda: painted.append("paint")) is False
    finally:
        telemetry.set_writer(None)
    assert painted == [] and sink.dropped(FEED) == 1 and sink.current_source() is None
    decisions = [line for line in lines if "source decision" in line]
    assert len(decisions) == 1, f"one epoch decision per change, not per frame: {decisions}"
    assert "why=serial" in decisions[0] and "serial=4" in decisions[0] and "pane_serial=5" in decisions[0]
    assert "origin=-" in decisions[0], f"the line did not say the origin was undeclared: {decisions}"


def test_a_declared_result_with_a_current_serial_is_admitted():
    """The RESULT fence is a fence, not a blanket ban: the current epoch and instance paint."""
    painted: list = []
    sink = PreviewSink(active_source=lambda: FILE, current_serial=lambda: 5,
                       commit=lambda moment, image, gen: None)
    frame = FrameRef(FILE, 5, pts=1.0, origin="RESULT", instance_id=7)
    assert sink.present(FILE, frame=frame, commit=lambda: painted.append("paint")) is True
    assert painted == ["paint"] and sink.current_source() == FILE and sink.dropped(FILE) == 0
