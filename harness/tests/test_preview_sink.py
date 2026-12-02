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

from src.ui.preview.sink import FEED, POSTER, QUEUE, TAIL, PreviewSink  # noqa: E402


def _image(colour: str = "#a03060") -> QImage:
    image = QImage(4, 4, QImage.Format.Format_RGB888)
    image.fill(colour)
    return image


def _sink(active, *, poster=None):
    painted: list[tuple] = []
    posters: list[int] = []

    def commit(moment, image, generation):
        painted.append(("commit", moment, generation))

    sink = PreviewSink(
        active_source=lambda: active[0],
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

    assert sink.present(FEED, moment=1.0, commit=lambda: calls.append("feed")) is True
    assert sink.present(TAIL, moment=2.0, commit=lambda: calls.append("tail")) is False
    assert calls == ["feed"], f"a non-active source painted: {calls}"
    assert sink.dropped(TAIL) == 1
    assert sink.current_source() == FEED


def test_nobody_may_present_while_the_policy_names_none():
    active = [None]
    sink, _, _ = _sink(active)
    calls: list[str] = []
    assert sink.present(QUEUE, moment=0.0, commit=lambda: calls.append("queue")) is False
    assert calls == []
    assert sink.current_source() is None


def test_an_explicit_clear_is_the_only_emptying():
    active = [FEED]
    sink, _, _ = _sink(active)
    sink.present(FEED, moment=1.0, commit=lambda: None)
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
    sink.ensure_poster("/in/clip.mkv", generation=5)
    assert posters == [5]


def test_the_sink_logs_a_refusal_once_per_source_and_the_poster_states():
    """Permanent logging: a refused source and every poster step reach the pane's file, without a per-frame flood."""
    from src.ui.video import telemetry

    lines: list[str] = []
    telemetry.set_writer(lambda line, which: lines.append(line))
    try:
        sink, _, _ = _sink([FEED])
        sink.present(TAIL, moment=1.0, commit=lambda: None)
        sink.present(TAIL, moment=2.0, commit=lambda: None)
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
    sink.present(FEED, moment=0.5, commit=lambda: None)
    sink.ensure_poster("/in/clip.mkv")
    assert asked == [], "the poster was decoded although a source had painted"


def test_a_failed_poster_is_attempted_once_per_path():
    """Regression (2026-12-03): an EMPTY answer left `_poster_at` untouched, so every 33 ms tick re-dispatched.

    A path the provider cannot decode must be tried once and logged once; a DIFFERENT path has not been tried and gets
    its own single attempt. The injected runner is synchronous: no Qt pool thread may outlive this sink.
    """
    from src.ui.video import telemetry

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

