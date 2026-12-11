"""The pane's sink: one presenter, one policy, and the fallback that makes "empty" impossible by accident.

The owner's question (2026-12-02) is the requirement: the pane is one system - "show a picture on the screen" - so a
producer may hand a picture over, but only the sink decides whether it paints. These rows pin the three behaviours the
five-painter design could not give:

1. a source the policy did not name is REFUSED (the sixth painter cannot exist);
2. an accepted picture becomes the current one, and a refusal never empties the pane;
3. the poster fallback decodes frame 0 locally when nothing painted, once per path, and stops the moment a real source
   paints.

Offscreen: the poster provider is a stub, so no ffmpeg and no window.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

try:  # pragma: no cover - the branch depends on the interpreter
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from PySide6.QtGui import QImage  # noqa: E402

from src.preview.frame import FrameRef  # noqa: E402
from src.preview.sink import FEED, FILE, POSTER, QUEUE, TAIL, PreviewSink  # noqa: E402


def _image(colour: str = "#a03060") -> QImage:
    image = QImage(4, 4, QImage.Format.Format_RGB888)
    image.fill(colour)
    return image


def _sink(active, *, poster=None, serial=None):
    """A sink over the policy list; ``serial`` is the mutable [page epoch] the frame passport is checked against."""
    painted: list[tuple] = []
    posters: list[int] = []

    def commit(moment, image, generation):
        painted.append(("commit", moment, generation))

    sink = PreviewSink(
        active_source=lambda: active[0],
        current_serial=(lambda: serial[0]) if serial is not None else None,
        commit=commit,
        poster_commit=lambda image, generation: posters.append(int(generation)),
        poster_provider=poster,
    )
    return sink, painted, posters


def test_a_source_the_policy_did_not_name_is_refused():
    """The sixth-painter guard: existing is not permission."""
    active = [FEED]
    sink, painted, _ = _sink(active)
    calls: list[str] = []

    assert sink.present(FEED, frame=FrameRef(FEED, 0, pts=1.0),
                        commit=lambda: calls.append("feed")) is True
    assert sink.present(TAIL, frame=FrameRef(TAIL, 0, pts=2.0),
                        commit=lambda: calls.append("tail")) is False
    assert calls == ["feed"], f"a non-active source painted: {calls}"
    assert sink.dropped(TAIL) == 1
    assert sink.current_source() == FEED


def test_nobody_may_present_while_the_policy_names_none():
    active = [None]
    sink, _, _ = _sink(active)
    calls: list[str] = []
    assert sink.present(QUEUE, frame=FrameRef(QUEUE, 0, pts=0.0),
                        commit=lambda: calls.append("queue")) is False
    assert calls == []
    assert sink.current_source() is None


def test_an_explicit_clear_is_the_only_emptying():
    active = [FEED]
    sink, _, _ = _sink(active)
    sink.present(FEED, frame=FrameRef(FEED, 0, pts=1.0), commit=lambda: None)
    sink.clear()
    assert sink.current_source() is None


def test_the_poster_fills_an_empty_pane_once_and_only_while_empty():
    """The invalid case that made the pane empty: no source painted - the sink shows frame 0 locally."""
    calls: list[str] = []
    posters: list[int] = []
    queued: list[object] = []
    sink = PreviewSink(
        active_source=lambda: FEED,
        commit=lambda moment, image, generation: calls.append("commit"),
        poster_commit=lambda image, generation: posters.append(int(generation)),
        poster_provider=lambda path: _image(),
        # No Qt thread outlives this test: the app's runner is the global pool, the test's is this list.
        decode_runner=queued.append,
    )

    # Inside the patience window nothing is decoded: a fast source must not flash a poster.
    sink.ensure_poster("/in/clip.mkv", generation=3)
    assert posters == [] and queued == []

    # Past it, one decode is requested; its answer arrives on the GUI thread through the queued signal.
    sink._poster_at -= sink.POSTER_AFTER_S + 0.1
    sink.ensure_poster("/in/clip.mkv", generation=3)
    assert sink._poster_pending is True and len(queued) == 1
    queued.pop(0).run()              # the worker, synchronously: ready -> _on_poster (same thread)
    assert posters == [3], f"the poster never reached the pane: {posters}"
    assert sink.current_source() == POSTER

    # A second route (another tick) must not re-decode or re-present.
    sink.ensure_poster("/in/clip.mkv", generation=3)
    assert posters == [3]


def test_an_explicit_clear_beats_a_decode_already_in_flight():
    """The empty field must stay empty: a poster decoded while the pane was cleared may not paint it back."""
    posters: list[int] = []
    sink = PreviewSink(
        active_source=lambda: FEED,
        commit=lambda moment, image, generation: None,
        poster_commit=lambda image, generation: posters.append(int(generation)),
        poster_provider=lambda path: _image(),
        decode_runner=lambda runnable: None,
    )
    sink.clear()
    sink._on_poster(_image())          # the worker's answer, after the clear
    assert posters == [] and sink.current_source() is None

    # The page asks for the fallback again (a new render): the decode is allowed and paints.
    sink._poster_frame = _image()
    sink._poster_path = "/in/clip.mkv"
    sink._poster_epoch = 5           # the cached frame's own epoch (the sink records it when it requests a decode)
    sink.ensure_poster("/in/clip.mkv", generation=5)
    assert posters == [5]


def test_the_sink_logs_a_refusal_once_per_source_and_the_poster_states():
    """Permanent logging: a refused source and every poster step reach the pane's file, without a per-frame flood."""
    from src.preview.transport import telemetry

    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    try:
        sink, _, _ = _sink([FEED])
        sink.present(TAIL, frame=FrameRef(TAIL, 0, pts=1.0), commit=lambda: None)
        sink.present(TAIL, frame=FrameRef(TAIL, 0, pts=2.0), commit=lambda: None)
        sinks = [line for line in lines if "sink drop" in line]
        assert len(sinks) == 1, f"a refusal was logged per frame: {sinks}"
        assert "source=tail" in sinks[0] and "active=feed" in sinks[0]

        posters = []
        sink2 = PreviewSink(
            active_source=lambda: FEED,
            commit=lambda moment, image, generation: None,
            poster_commit=lambda image, generation: posters.append(generation),
            poster_provider=lambda path: _image(),
            decode_runner=lambda runnable: runnable.run(),
        )
        sink2.ensure_poster("/in/clip.mkv", generation=2)      # starts the window for this path
        sink2._poster_at -= sink2.POSTER_AFTER_S + 0.1
        sink2.ensure_poster("/in/clip.mkv", generation=2)
    finally:
        telemetry.set_writer(None)
    poster_lines = [line for line in lines if "sink poster" in line]
    assert any("state=request" in line for line in poster_lines)
    assert any("state=painted" in line for line in poster_lines), poster_lines


def test_a_painted_source_stops_the_poster():
    """A real picture means the fallback was not needed: the provider is never called."""
    asked: list[str] = []
    sink = PreviewSink(
        active_source=lambda: FEED,
        commit=lambda moment, image, generation: None,
        poster_commit=lambda image, generation: None,
        poster_provider=lambda path: asked.append(path) or _image(),
    )
    sink.present(FEED, frame=FrameRef(FEED, 0, pts=0.5), commit=lambda: None)
    sink.ensure_poster("/in/clip.mkv")
    assert asked == [], "the poster was decoded although a source had painted"


def test_a_failed_poster_is_attempted_once_per_path():
    """Regression (2026-12-03): an EMPTY answer left `_poster_at` untouched, so every 33 ms tick re-dispatched.

    A path the provider cannot decode must be tried once and logged once; a DIFFERENT path has not been tried and gets
    its own single attempt. The injected runner is synchronous: no Qt pool thread may outlive this sink.
    """
    from src.preview.transport import telemetry

    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    queued: list[object] = []
    sink = PreviewSink(
        active_source=lambda: FEED,
        commit=lambda moment, image, generation: None,
        poster_commit=lambda image, generation: None,
        poster_provider=lambda path: None,             # the decode failed
        decode_runner=queued.append,
    )
    try:
        sink.ensure_poster("/in/broken.mkv")            # starts the window for this path
        sink._poster_at -= sink.POSTER_AFTER_S + 0.1
        for _ in range(5):
            sink.ensure_poster("/in/broken.mkv")
        assert len(queued) == 1, f"more than one decode before the first answer: {len(queued)}"
        queued.pop(0).run()                            # empty answer, on this same thread
        empty = [line for line in lines if "sink poster state=empty" in line]
        assert len(empty) == 1, f"an empty answer was logged more than once: {empty}"

        for _ in range(5):
            sink.ensure_poster("/in/broken.mkv")
        assert queued == [], "a path that could not be decoded was retried on the next GUI tick"
        assert sink.current_source() is None and sink.dropped(FEED) == 0, "a failed poster changed the pane"

        # A new path has its own one attempt; the time window starts at its first call.
        sink.ensure_poster("/in/other.mkv")
        assert queued == []
        sink._poster_at -= sink.POSTER_AFTER_S + 0.1
        sink.ensure_poster("/in/other.mkv")
        assert len(queued) == 1, "a path that has not been tried must get its own decode"
        assert sink.current_source() is None
    finally:
        telemetry.set_writer(None)


# --- the frame's passport: acceptance is decided by the number the picture brings ---------------------


def test_a_stale_serial_is_refused_without_touching_the_held_picture():
    """Red-before: reverting the serial gate (accept everything) makes the second commit happen here."""
    serial = [1]
    sink, painted, _ = _sink([FEED], serial=serial)

    assert sink.present(FEED, frame=FrameRef(FEED, 1, pts=1.0)) is True
    assert sink.present(FEED, frame=FrameRef(FEED, 0, pts=2.0)) is False
    assert painted == [("commit", 1.0, 1)], f"a stale frame committed or changed the held picture: {painted}"
    assert sink.current_source() == FEED
    assert sink.dropped(FEED) == 1


def test_the_current_serial_commits_with_the_frames_moment_and_generation():
    """The passport's pts is the pane's moment and its serial is the pane's generation, as before."""
    serial = [3]
    sink, painted, _ = _sink([FEED], serial=serial)
    frame = FrameRef(FEED, 3, seq=7, pts=2.5, index=11, path_key="/in/clip.mkv")

    assert sink.present(FEED, frame=frame) is True
    assert painted == [("commit", 2.5, 3)], painted
    assert sink.current_source() == FEED
    assert sink.dropped(FEED) == 0


def test_a_clear_keeps_a_pre_clear_serial_from_repainting():
    """After the explicit empty, a picture minted in the old epoch cannot put itself back on the pane."""
    serial = [4]
    sink, painted, _ = _sink([FEED], serial=serial)
    assert sink.present(FEED, frame=FrameRef(FEED, 4, pts=1.0)) is True

    sink.clear()
    assert sink.current_source() is None
    serial[0] = 5                                # the next job/seek minted a new epoch
    assert sink.present(FEED, frame=FrameRef(FEED, 4, pts=1.0)) is False
    assert painted == [("commit", 1.0, 4)], "a pre-clear frame repainted"
    assert sink.current_source() is None, "a refused frame became the current source"

    # A clear is not a permanent ban: a frame minted in the NEW epoch paints again.
    assert sink.present(FEED, frame=FrameRef(FEED, 5, pts=2.0)) is True
    assert painted == [("commit", 1.0, 4), ("commit", 2.0, 5)]


def test_a_serial_refusal_is_logged_once_per_change():
    """One `source decision why=serial` line per (frame serial, pane serial), never 24 lines a second."""
    from src.preview.transport import telemetry

    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    try:
        serial = [7]
        sink, _, _ = _sink([FEED], serial=serial)
        for _ in range(4):
            assert sink.present(FEED, frame=FrameRef(FEED, 6, pts=0.0), commit=lambda: None) is False
        decisions = [line for line in lines if "source decision" in line]
        assert len(decisions) == 1, f"a serial refusal was logged per frame: {decisions}"
        assert ("why=serial" in decisions[0] and "serial=6" in decisions[0]
                and "pane_serial=7" in decisions[0]), decisions

        serial[0] = 8                            # a changed pane epoch is a new decision
        sink.present(FEED, frame=FrameRef(FEED, 6, pts=0.0), commit=lambda: None)
        decisions = [line for line in lines if "source decision" in line]
        assert len(decisions) == 2, decisions
    finally:
        telemetry.set_writer(None)


def test_the_two_result_helpers_mint_the_picture_passport():
    """The only two `present` call sites build the passport from what the route already knows."""
    from src.ui.tabs.ProcessTab import _pane_result, _pane_result_planes

    seen: list[tuple] = []

    class _Sink:
        def present(self, source, *, frame, commit):
            seen.append((source, frame))
            commit()

    page = types.SimpleNamespace(
        _result_generation=4,
        _preview_sink=lambda: _Sink(),
        _commit_result=lambda moment, image, generation: seen.append(("commit", moment, generation)),
        _commit_result_planes=lambda *args, **kwargs: seen.append(("planes",)),
        _queue_pane_owns=False, _queue_pane_decoder=None, _queue_pane_path=None,
        renderProcess=None,
        _preview_playback_path="/out/clip.mkv",
        currentRenderOptions=types.SimpleNamespace(outputPath="/out/clip.mkv"),
    )
    _pane_result(page, object(), 1.5, "image", source=FILE, index=9, seq=8)
    source, ref = seen[0]
    assert (source, ref.source, ref.serial, ref.seq, ref.pts, ref.index) == (FILE, FILE, 4, 8, 1.5, 9)
    assert ref.path_key == os.path.realpath("/out/clip.mkv"), "the passport carries a raw path"
    assert seen[1] == ("commit", 1.5, 4)

    page._queue_pane_decoder_path = "/items/dir/../clip.mkv"
    page._queue_pane_path = "/items/clip.mkv"
    _pane_result_planes(page, object(), None, None, 4, 4, source=QUEUE, index=3, pts=2.0)
    source, ref = seen[2]
    assert (source, ref.source, ref.serial, ref.seq, ref.pts, ref.index) == (QUEUE, QUEUE, 4, 3, 2.0, 3)
    assert ref.path_key == os.path.realpath("/items/dir/../clip.mkv")
    assert seen[3] == ("planes",)



def test_a_pan_refusal_is_named_by_the_sink_with_one_counter():
    """The gesture stand-down is a named reason of the ONE comparison, not a second logger in the page.

    Red before: the sink took a page `refusal_reason` callable beside the owner's name, so the gesture had two
    spellings (`_active_picture_source` returned `None` AND the page named the reason). Now the snapshot carries
    `panning` and `preview.decision.may_paint` answers `why=panning`; the sink only counts and logs it. Repeated frames
    still write one line per (source, active, why) change.
    """
    from src.preview import decision
    from src.preview.transport import telemetry

    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    try:
        panning = [True]

        def decide(picture, *, name_only=False):
            return decision.may_paint(picture, decision.PaneState(
                painter=FEED, permitted=not panning[0], queue_empty=False, panning=panning[0],
                epoch=int(picture.epoch), moment=None, half_frame=0.0, paused=False, seek_pending=False,
                seek_generation=None, names_seek=False, pair_required=False))

        sink = PreviewSink(
            active_source=lambda: FEED,          # the NAME survives the gesture; the comparison refuses it
            commit=lambda moment, image, generation: None,
            decide=decide,
        )
        assert sink.accepts(FEED) is False
        assert sink.present(FEED, frame=FrameRef(FEED, 0, pts=1.0)) is False
        assert sink.present(FEED, frame=FrameRef(FEED, 0, pts=2.0)) is False
        drops = [line for line in lines if "sink drop" in line]
        assert len(drops) == 1, f"one line per reason change, not per frame: {drops}"
        assert "why=panning" in drops[0] and "source=feed" in drops[0], drops
        assert sink.dropped(FEED) == 3, "one counter, counting the bridge's gate and both presentations"
        assert not [line for line in lines if "feed dropped" in line], "no host-side second logger"

        panning[0] = False
        assert sink.accepts(FEED) is True
        assert sink.present(FEED, frame=FrameRef(FEED, 0, pts=3.0)) is True
    finally:
        telemetry.set_writer(None)
