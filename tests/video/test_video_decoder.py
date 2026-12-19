"""The file decoder's two halves that can be checked without PyAV: it imports, and it fails loudly.

The real decode loop (open/play/seek/request_frame) cannot run on this repository's interpreter -
PyAV is not installed and the plan ships it with the player, not with the test toolchain - so those
tests are `importorskip`ed rather than faked into a green. What is *not* optional is that the module
stays importable without PyAV (the surface must be able to show the live stream on a machine whose
decoder is missing) and that asking it for a file hands back an `error` signal instead of raising
into the GUI thread.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from src.preview.transport.decode import VideoDecoder


def _pyav_installed() -> bool:
    try:
        import av  # noqa: F401
    except ImportError:
        return False
    return True


def test_the_module_imports_without_pyav():
    # The import at the top of this file is the assertion: `decode.py` must not import `av` at module
    # scope, or every interpreter without the wheel would fail to import the preview package.
    assert VideoDecoder.frame_ready is not None


def test_a_name_whose_millisecond_rounding_goes_up_still_finds_its_own_frame():
    """The compare's one-frame desync, as arithmetic (measured 2026-11-25).

    Containers store PTS in whole milliseconds; the pane names a frame by an exact rational. On the user's clip frame
    77 is named `77/23.976024 = 3.21154s` and stored as `3.212s`, so a plain `pts <= name` published frame 76 (3.170s)
    while the render's own `-ss` path (ceil) returned 3.212s - one frame earlier, on half of all presses. The slack is
    the exact inverse of that rounding, not a fudge: half a millisecond.
    """
    from src.preview.transport.decode import frame_belongs_to

    assert frame_belongs_to(3.212, 3.21154) is True, "the frame whose PTS rounded UP to 3.212 is the one named"
    assert frame_belongs_to(3.170, 3.21154) is True, "and so is the frame before it - the walk still lands on 3.212"
    assert frame_belongs_to(3.253, 3.21154) is False, "the next frame is the following tick, not this seek's result"
    assert frame_belongs_to(float("nan"), 3.2) is False, "an unusable PTS never matches"


def test_a_one_off_request_picks_the_same_frame_the_render_returns():
    """The compare and the render must agree on WHICH frame a between-frames time names.

    The render's seek is `-ss` (ceil); the compare's one-off request must use the same rule, or the original sits one
    frame behind the upscale forever. Measured on the user's clip (2026-11-25): ask 8.105s, frames at 8.091 and 8.133;
    the result was the 8.133 frame while the compare showed 8.091.
    """
    from src.preview.transport.decode import frame_at_or_after, frame_belongs_to

    ask = 8.105
    assert frame_at_or_after(8.091, ask) is False, "the frame the ask lands inside is not the one `-ss` returns"
    assert frame_at_or_after(8.133, ask) is True, "the first frame at or after it is"
    assert frame_belongs_to(8.091, ask) is True and frame_belongs_to(8.133, ask) is False, \
        "playback keeps the other rule: it starts inside the frame the position falls in"
    # Both rules agree when the ask already IS a frame boundary, which is the case once the pane names pictures by
    # their own media time.
    assert frame_at_or_after(8.133, 8.133) is True and frame_belongs_to(8.133, 8.133) is True


def test_open_without_pyav_reports_an_error_and_returns_false(qapp):
    if _pyav_installed():
        pytest.skip("PyAV is installed here; the no-decoder path is covered where it is missing")

    decoder = VideoDecoder()
    errors: list[str] = []
    decoder.error.connect(errors.append)

    assert decoder.open("/definitely/not/a/video.mp4") is False
    assert len(errors) == 1 and "PyAV is not installed" in errors[0]
    assert decoder.is_playing() is False


def test_transport_calls_before_open_are_reported_not_raised(qapp):
    decoder = VideoDecoder()
    errors: list[str] = []
    decoder.error.connect(errors.append)

    decoder.play()
    decoder.seek(1.0)
    decoder.request_frame(1.0)
    decoder.pause()
    decoder.close()

    assert len(errors) == 3, "play/seek/request_frame each say what is wrong"
    assert all("before open()" in message for message in errors)


def test_an_unknown_pixel_format_is_refused_at_construction(qapp):
    with pytest.raises(ValueError):
        VideoDecoder(pixel_format="nv12")


def test_a_name_a_few_milliseconds_off_its_frame_still_picks_that_frame():
    """The pane names a picture with the backend's FITTED grid time; a plain ceil can then jump one frame ahead.

    Measured 2026-11-25: the seek at 8.105 returned the frame whose own PTS is 8.133 and named it 8.136 (the fit is
    exact to ~0.1 ms per frame but drifts a few ms over eight seconds). The compare asked 8.136 and a plain ceil picked
    the NEXT frame at 8.175 - 0.9 of a frame. Half a frame of tolerance is the inverse of "a name is a frame's time".
    """
    from src.preview.transport.decode import frame_at_or_after

    interval = 1.0 / 23.976
    name = 8.136
    assert frame_at_or_after(8.133, name, tolerance=0.5 * interval) is True, "the frame the picture came from"
    assert frame_at_or_after(8.133, name) is False, "a plain ceil is what jumped to the next frame"
    # The walk stops at the FIRST qualifying frame, so a later one qualifying too is harmless - the point is that the
    # picture's own frame is reached BEFORE the next one.
    frames = [8.091, 8.133, 8.175]
    first = next(pts for pts in frames if frame_at_or_after(pts, name, tolerance=0.5 * interval))
    assert first == 8.133, f"the walk would publish {first}, not the frame the picture came from"


def test_an_exact_name_never_accepts_the_frame_before_it():
    """A name that IS a frame's own PTS must have NO slack: a half-frame tolerance picks the previous frame.

    Precedent, from the research: mpv tolerates 3-5 ms and only on the past side (`common/common.h`,
    `player/video.c`); Telegram Desktop decodes forward until `at >= position` with no tolerance
    (`media_video_frames.cpp`); LosslessCut's time-equality with a 0.3 s drift allowance is the counter-example that
    proves time equality is not frame equality. Our streaming names are real source PTS now, so the slack belongs only
    to the fitted name of a seek answer.
    """
    from src.preview.transport.decode import frame_at_or_after

    interval = 1.0 / 23.976
    name = 12.554208                                   # a frame's own pts
    previous = name - interval                          # 12.5125
    assert frame_at_or_after(name, name, tolerance=0.0) is True
    assert frame_at_or_after(previous, name, tolerance=0.0) is False, "the frame before an exact name is not the answer"
    # A full interval back is outside even a half-interval slack, so the slack was NOT the cause of a one-frame-behind
    # report - the difference has to be measured from the two indices, not argued (that is why the publish and the
    # compare both print their frame now).
    assert frame_at_or_after(previous, name, tolerance=0.5 * interval) is False
    # What the slack DOES buy: a fitted name a few milliseconds below its frame still finds that frame.
    assert frame_at_or_after(name, name + 0.008, tolerance=0.5 * interval) is True


def _decoder_with(frames, *, position=1.0, fps=24.0, origin=0.0):
    """A decoder whose stream is a list of fake frames: the routing rules, without PyAV or a file."""
    decoder = VideoDecoder()
    decoder._interval = 1.0 / fps
    decoder._origin = origin
    decoder._decode_pts = position
    decoder._at_eof = False
    decoder._held = None
    remaining = list(frames)

    def take():
        return remaining.pop(0) if remaining else None

    def take_decoded():
        # The rewind walk compares TIMESTAMPS first and packs only what it publishes (2026-12-13): a double that only
        # stubs `_take` would leave the walk with no stream, so it stubs the raw half too, and `_pack_item` names the
        # fake picture the walk would have converted.
        if not remaining:
            return None
        frame = remaining.pop(0)
        return frame, frame.pts, 0

    decoder._take = take
    decoder._take_decoded = take_decoded
    decoder._pack_item = lambda item: item[0]
    published = []
    decoder.frame_ready.connect(published.append)
    return decoder, published


def test_a_forward_compare_step_decodes_in_sequence_instead_of_rewinding():
    """The measured difference: 40.6 ms per frame decoded forward against 176 ms per keyframe rewind (1440p source).

    `request_frame(..., seek=False)` is the compare's forward step, and it must reach `_step_and_publish`; a request
    without the flag keeps the old rewind. A wrong-way jump is handled inside `_step_and_publish` (it rewinds), so the
    routing itself only has to keep the cheap path cheap.
    """
    decoder = VideoDecoder()
    decoder._container = object()          # `_pump` refuses to route anything without one
    calls = []
    decoder._seek_and_publish = lambda target, **kw: calls.append(("seek", round(target, 3)))
    decoder._step_and_publish = lambda target, **kw: calls.append(("step", round(target, 3)))
    decoder._start_time = 0.0

    decoder._request = (2.0, True, False, False)
    decoder._pump()
    assert calls == [("step", 2.0)], "a forward compare step must not pay a keyframe rewind"

    calls.clear()
    decoder._request = (2.0, True, True, False)
    decoder._pump()
    assert calls == [("seek", 2.0)], "an ordinary request keeps the rewind (a press, a scrub)"


class _Frame:
    """A `FrameRef` stand-in: the step only reads `pts` and re-emits the frame."""

    def __init__(self, pts: float) -> None:
        self.pts = pts


def test_a_forward_step_publishes_the_first_frame_at_or_after_an_exact_target():
    """A SPAN ask (the compare's fill) streams every walked frame: the register needs the intermediates.

    A POINT ask (`span=False`: the single-mode LMB flash, a paused cover ask) is the other shape and is pinned by
    `test_a_point_step_packs_and_publishes_only_the_frame_it_names` below.
    """
    decoder, published = _decoder_with([_Frame(1.0), _Frame(1.0417), _Frame(1.0833), _Frame(1.125)],
                                       position=1.0)
    rewinds = []
    decoder._seek_and_publish = lambda target, **kw: rewinds.append(target)

    decoder._step_and_publish(1.09, exact=True, span=True)

    published_pts = [round(frame.pts, 3) for frame in published]
    assert published_pts[-1] == 1.125, (
        "an exact compare request names the frame at or AFTER its timestamp - the render's own ceil rule")
    assert published_pts == sorted(published_pts), "a forward walk is published in order, never reordered"
    assert len(published_pts) > 1, (
        "the walk's INTERMEDIATE frames are published too: swallowing them left a hole in the compare's register at "
        "every moment the walk passed (measured 2026-11-27: `compare gap wanted=16.475` never delivered)")
    assert rewinds == [], "forward motion is decoded in sequence, never rewound"


def test_a_point_step_packs_and_publishes_only_the_frame_it_names():
    """Measured 2026-12-19: the single-mode LMB press at 40.123 s walked 12 frames and packed all of them.

    `step target=40.123 landed=40.123 walked=12 exact=0 walk_ms=877.4 decode_ms=6.6 pack_ms=867.3` - 72 ms of RGB24
    conversion per walked frame for a point ask that publishes ONE picture. The walk must compare timestamps without
    converting pixels, like the rewind walk does, and pack only the frame it hands over.
    """
    step = 1.0 / 24.0
    frames = [_Frame(1.0 + i * step) for i in range(12)]
    decoder, published = _decoder_with(frames, position=1.0)
    decoder._interval = step
    packed = []
    original_pack = decoder._pack_item

    def counting_pack(item):
        packed.append(item)
        return original_pack(item)

    decoder._pack_item = counting_pack
    rewinds = []
    decoder._seek_and_publish = lambda target, **kw: rewinds.append(target)

    decoder._step_and_publish(1.0 + 11 * step + 0.001, exact=False, span=False)

    assert rewinds == [], "a close-forward point ask stays on the forward path"
    assert len(published) == 1, f"a point ask publishes ONE picture, got {[f.pts for f in published]}"
    assert published[0].pts == pytest.approx(1.0 + 11 * step, abs=1e-6), "the first frame at or after the target"
    assert len(packed) == 1, (
        f"a point ask packed {len(packed)} of {len(frames)} walked frames: intermediates were converted for nothing")


def test_a_forward_seek_packs_only_the_picture_it_publishes_and_the_held_one():
    """The forward half of the rewind's 2026-12-13 fix: a close-forward seek walks timestamp-only, packs two frames."""
    step = 1.0 / 24.0
    frames = [_Frame(1.0 + i * step) for i in range(12)]
    decoder, published = _decoder_with(frames, position=1.0)
    decoder._interval = step
    packed = []
    original_pack = decoder._pack_item

    def counting_pack(item):
        packed.append(item)
        return original_pack(item)

    decoder._pack_item = counting_pack
    decoder._seek_and_publish = lambda target, **kw: None

    decoder._step_and_publish(1.0 + 5 * step + 0.001, announce=True)

    assert len(published) == 1, f"a seek publishes ONE picture, got {[f.pts for f in published]}"
    assert published[0].pts == pytest.approx(1.0 + 5 * step, abs=1e-6), "the last frame at or before the target"
    assert len(packed) == 2, (
        f"the seek packed {len(packed)} frames for a 6-frame walk: expected the published one and the held next one")
    assert decoder._held is not None and decoder._held.pts == pytest.approx(1.0 + 6 * step, abs=1e-6)


def test_a_far_forward_gap_seeks_instead_of_walking_every_frame():
    """A cold start must pay a keyframe seek, not decode from wherever the reader happens to stand.

    The render's first result arrives at ~3.5 s while the source decoder has just been opened at 0: a forward walk from
    0 costs ~84 frames, and the pane painted its first result ALONE because the source could not arrive inside the pair
    valve (`half=lone:result` at 3.337 / 3.504 / 4.087, measured 2026-11-27). Both branches hand over the same frame;
    the rewind is the cheaper one as soon as the gap is longer than the compare's own lead.
    """
    step = 1.0 / 24.0
    decoder, published = _decoder_with([], position=0.0)
    rewinds = []
    decoder._seek_and_publish = lambda target, **kw: rewinds.append(round(target, 3))

    decoder._step_and_publish(3.5, exact=False, tail_s=0.5)          # a cold start, 84 frames ahead
    assert rewinds == [3.5], "a jump of seconds forward is answered by the keyframe rewind"

    rewinds.clear()
    decoder._step_and_publish(0.5, exact=False, tail_s=0.5)          # the compare's own lead
    assert rewinds == [], "a lead-sized ask stays on the cheap forward path"


def test_a_rewind_to_the_lead_edge_still_publishes_the_frames_before_it():
    """The compare asks a LEAD past the moment on screen; a rewind to that target must not swallow that moment.

    Measured 2026-11-27: the fill asks `playhead + lead`, the read position was behind, the request took the keyframe
    rewind, and the walk from the keyframe to `target` was published only from `target - one frame`. The pane's own
    frame (one lead before the target) was decoded and thrown away, so `held` stayed at 1-3 while the playhead ran two
    seconds ahead and every paint logged `compare gap why=tolerance nearest_moment=0.0`.

    The bound is the caller's `tail_s` (its lead), never the GOP: publishing a whole GOP would hand the caller hundreds
    of pictures in one tick, which is why the old bound existed in the first place.
    """
    step = 1.0 / 24.0
    frames = [_Frame(0.5 + i * step) for i in range(12)]      # a 0.5 s walk from the keyframe
    decoder, published = _decoder_with(frames, position=0.0)
    decoder._rewind = lambda target: None                     # the walk is already in `_take`
    decoder._interval = step

    decoder._seek_and_publish(0.5 + 11 * step, announce=False, exact=False, tail_s=4 * step)

    pts = [round(f.pts - 0.5, 4) for f in published]
    assert pts, "the rewind published nothing"
    assert all(p >= 4 * step - 1e-6 for p in pts), (
        f"the rewind must publish back to the caller's lead (4 frames), got {pts}")
    assert min(pts) < 9 * step, "and it must reach BACK past the target's own frame - the moment on screen is there"


def test_a_target_behind_the_read_position_falls_back_to_the_rewind():
    """A scrub back, or a press on an earlier frame: the cheap path has no answer there, and must not pretend."""
    decoder, published = _decoder_with([_Frame(5.0)], position=5.0)
    rewinds = []
    decoder._seek_and_publish = lambda target, **kw: rewinds.append(target)

    decoder._step_and_publish(1.0, exact=True)

    assert rewinds == [1.0], "a wrong-way jump keeps the keyframe rewind"
    assert published == [], "and it publishes nothing itself"


def test_a_step_that_finds_a_dead_stream_records_eof_so_the_next_ask_rewinds():
    """The compare's forward step walks a stream it has already read past; a dead iterator must not stay dead.

    Measured 2026-11-26, split during inference: `asks=9 arrivals=0 pool=0` for the rest of the session - every step
    re-walked an exhausted iterator, nothing was ever published again, and the source half froze while the result played.
    """
    decoder, published = _decoder_with([], position=5.0)      # the iterator has nothing left
    rewinds = []
    decoder._seek_and_publish = lambda target, **kw: rewinds.append(target)

    decoder._step_and_publish(5.5, exact=False)

    assert decoder._at_eof is True, "an exhausted walk is the end of the stream, and must be recorded"
    assert published == []

    # The next ask therefore takes the rewind branch and reopens the stream instead of walking a dead generator.
    decoder._container = object()
    decoder._request = (5.5, False, False, False)
    decoder._pump()
    assert rewinds == [5.5], "the ask after a dead walk rewinds"


def test_a_seek_a_little_ahead_steps_forward_and_publishes_one_picture():
    """A strip DRAG sends a press per movement, and each press must not pay a keyframe walk (2026-12-03).

    Measured on a 2880x2160 HEVC output: a seek from 18.065 s costs a 59-frame keyframe walk, while a seek that is
    0.4 s AHEAD decodes ~10 frames. `seek()` therefore routes a close-forward target through the forward step - but a
    SEEK's rounding is the playback one (the LAST frame at or before the target), and it publishes exactly ONE picture:
    the streaming branch below belongs to the compare, which wants the intermediates.
    """
    decoder, published = _decoder_with([_Frame(1.0), _Frame(1.0417), _Frame(1.0833), _Frame(1.125)],
                                       position=1.0)
    rewinds = []
    decoder._seek_and_publish = lambda target, **kw: rewinds.append(round(target, 3))

    decoder._step_and_publish(1.09, announce=True)

    assert [round(frame.pts, 3) for frame in published] == [1.083], (
        "a seek publishes the last frame at or before its target, and nothing else")
    assert rewinds == [], "a close-forward seek must not rewind"


def test_a_seek_routes_forward_only_when_the_target_is_close_ahead():
    """The routing itself: close ahead -> the forward step; backwards or far -> the keyframe rewind."""
    decoder = VideoDecoder()
    decoder._container = object()
    decoder._packed = 1
    decoder._decode_pts = 18.065
    decoder._origin = 0.0
    decoder._interval = 1.0 / 24.0
    decoder._at_eof = False
    decoder._playing = False
    # `_kick` only queues the pump; the ROUTE is what this row reads, in the field the pump consumes.
    decoder._kick = lambda: None

    decoder.seek(18.5)                       # +0.4 s, inside the cheap window
    assert decoder._pending_step == 18.5 and decoder._pending_seek is None, (
        f"a close-forward seek must take the forward step (step={decoder._pending_step})")

    decoder.seek(5.0)                        # backwards: the walk has no cheap answer
    assert decoder._pending_seek == 5.0, "a backwards seek must rewind"

    decoder._pending_seek = None
    decoder.seek(24.0)                       # far ahead: the rewind is cheaper than 140 frames
    assert decoder._pending_step == 18.5 and decoder._pending_seek == 24.0, (
        "a far-forward seek keeps the keyframe rewind")
