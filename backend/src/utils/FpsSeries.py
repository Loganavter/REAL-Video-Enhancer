"""The run's speed over time, as the Properties window's chart reads it.

Why a series and not the per-phase averages: `phases_ms_per_frame` is one number per stage, averaged over the whole
run. Averaging is exactly what erases the thing a curve is for - a model swap mid-run, a stall while the writer
drains, a section where the pipeline fell apart - and the owner asked for the shape of the run instead of its mean
(2026-11-28: "а в чем великий смысл тут у колонки Phases? Показали бы уж лучше какой-нибудь график обработки").

What is stored
--------------
The render loop appends one ``(frame, seconds)`` point every ``sample_stride()`` output frames
(``RenderVideo._sample_fps``, through ``next_sample_frame`` below) plus one at the end. This module turns that sparse
record into the report's ``fps_series``: ``frames`` / ``seconds`` / ``fps`` as three equal-length lists, starting at
``(0, 0.0, 0.0)``.

One counter, one axis
---------------------
``frame`` is ``profile["frames"]``: the render loop increments it exactly once per output frame it DELIVERS, and it is
the same number the report publishes as ``run.frames`` and divides every ``phases_ms_per_frame`` entry by.

It used to be the loop's ``frames_rendered``, which is a different quantity: that one advances by
``ceilInterpolateFactor`` per delivered frame and again for every CFR hold copy the VFR fix inserts, so it counts PIPE
SLOTS, not frames. Measured on the owner's 2026-12-02 run: 493 frames processed, a series ending at frame 628
(1.274x) over the same 22.17 s clock - every window rate inflated by that ratio, and a batch of held copies read as a
135 fps burst in a pipeline that delivers 22. The two counters cannot share one axis, and the frames the model
produced are ``profile["frames"]``. ``next_sample_frame`` therefore takes the profile and nothing else: a caller has
no way to hand it a foreign counter.

A window may never be shorter than the stride
---------------------------------------------
With ``fps_stride`` = s the sampler stores one point per s delivered frames, so a window carries at least s frames -
except the forced final point, which lands wherever the reader drained. A point closer than the stride is not a rate
over s frames: it means the sampler was reached from a second path (two points for one frame, or a point on a frame
between boundaries), so it is a duplicate of a frame that already has a window and not a second measurement. Those
windows are COALESCED here - the shorter point is dropped and its frames are covered by the window that follows, and
a tail remainder is absorbed into the last full window so the curve still ends on the run's final frame. A run that
spans less than one stride has no window at all (``None``), because a rate over a window it never completed would be
arithmetic, not a measurement.

The stride is decided ONCE, at profile creation (``sample_stride(total output frames)``), and never moves: a stride
that changed mid-run would make "the same window" mean a different number of frames at the start and the end of the
curve (it used to double once the list filled ``MAX_POINTS``; the report-time thinning below bounds the chart
instead).

No smoothing
------------
A genuine burst survives: a stretch of gate-reused frames really can deliver 100+ fps for a moment, and the chart must
show it. What is refused is a frame count that cannot exist (a sub-stride window, a frame number the run never
produced), never a speed that is inconveniently high.

``fps`` is a WINDOW rate - ``delta_frames / delta_seconds`` between consecutive stored points - not the run's
global average. That is the point: if the last minute of the run fell to 3 fps, the window says 3, while the
average says 20.

Bounded at report time: for a run of N output frames the loop samples every ``N // 240`` frames, so a correct
estimate stores about 240 points regardless of length; ``MAX_POINTS`` (256) is the hard ceiling for the chart, and the
thinning here keeps the start, evenly spaced middles and the final point if a run outlived its own frame estimate
(over-sampling costs memory while the run is live, never resolution on the chart). One tuple per
sampled frame costs one list append and one ``perf_counter()`` read per sample, so the loop's own cost is
unchanged in any way a user can see (the profile timings around it are milliseconds; this is microseconds per
240 frames).

Pure by design: no torch, no clock, no rendering - the backend's test interpreter has none of them, so this is the
one part of the series the unit tests can construct out of a synthetic profile.
"""

from __future__ import annotations

import math

#: The most points the window's chart may be handed. 240 sampled frames + the synthetic start + the final point
#: stays under it, and the thinning below is the hard guarantee for a run whose frame estimate was too low.
MAX_POINTS = 256

#: How many samples a whole run is divided into before the endpoints are added.
TARGET_POINTS = 240


def sample_stride(total_frames) -> int:
    """Every how many OUTPUT frames the render loop stores one speed sample.

    At least one: a short run samples every frame (and is under ``TARGET_POINTS`` anyway), a long one samples
    every ``total // 240``. A missing/unusable estimate reads as 1, which is the safe side: the report-time
    thinning still bounds the series, and the stride is never changed afterwards - a window always means the same
    number of frames from the first point to the last.
    """
    try:
        total = int(total_frames or 0)
    except (TypeError, ValueError):
        total = 0
    return max(1, total // TARGET_POINTS)


def next_sample_frame(profile, *, final: bool = False) -> int | None:
    """The frame number a new ``(frame, seconds)`` point may be stored under, or None if this call must not store one.

    The number is the profile's own delivered-frame counter (``profile["frames"]``) - the ONE counter the report uses
    for ``run.frames`` and the phase averages. There is deliberately no frame argument: the 2026-12-02 series was
    built from the loop's ``frames_rendered`` (pipe slots: ``ceilInterpolateFactor`` per delivered frame plus one per
    CFR hold), which counted 628 frames in a 493-frame run and inflated every rate by 1.27x. A caller cannot pass a
    second counter in, so the only thing a second sampling path can do is ask for the frame it already named, which
    this refuses.

    Refuses (None):
      * no profile, no ``fps_samples`` list, or a zero/absent frame count (nothing was delivered yet);
      * a frame the last stored point already names - two points on one frame have a zero-width window, and the
        second is a second sampler path, not a measurement;
      * a window narrower than ``fps_stride`` unless ``final`` - including the OPENING window: the first point is
        stored on the first stride boundary, not on the first frame the loop happens to deliver. The final point is
        forced in because the run's end is where a curve is most informative, and a tail remainder is left to
        ``fps_series``, which coalesces it rather than drawing a window shorter than the stride.

    The stride itself is fixed for the whole run (``sample_stride`` at profile creation) and is NOT widened here when
    the list grows: a moving axis is exactly what made a window mean something different at the end of the run than
    at the start. A run that outlived its frame estimate simply stores more points - one tuple per stride, a few MB
    in the worst case - and ``fps_series`` thins them to ``MAX_POINTS`` for the chart.
    """
    if not isinstance(profile, dict):
        return None
    samples = profile.get("fps_samples")
    if not isinstance(samples, list):
        return None
    try:
        frame = int(profile.get("frames") or 0)
    except (TypeError, ValueError):
        return None
    if frame <= 0:
        return None
    try:
        stride = max(1, int(profile.get("fps_stride") or 1))
    except (TypeError, ValueError):
        stride = 1
    if not samples:
        if frame < stride and not final:
            return None
        return frame
    try:
        last_frame = int(samples[-1][0])
    except (TypeError, ValueError, IndexError):
        return None
    if frame <= last_frame:
        return None
    if frame - last_frame < stride and not final:
        return None
    return frame


def _coalesce_short_windows(points: list, stride: int) -> list | None:
    """``points`` with every window narrower than ``stride`` folded into the window after it, or None.

    A window of fewer than ``stride`` frames means the sampler was reached twice for one frame, or its stride moved
    mid-run: either way its ``delta_frames`` is not the s frames a window is supposed to measure, so the point is
    dropped and its span is covered by the next window (``delta_frames`` grows, ``delta_seconds`` grows with it, and
    no frame is counted twice). The final point is the one point never dropped - the curve has to end where the run
    ended - so a tail remainder is absorbed by removing the point BEFORE it, which lengthens the last window instead.

    None when the whole run is shorter than one stride: there is no window to draw, and a rate over a window that
    never completed would be arithmetic rather than a measurement.
    """
    if stride <= 1 or len(points) < 2:
        return points
    kept = [points[0]]
    for point in points[1:-1]:
        if point[0] - kept[-1][0] >= stride:
            kept.append(point)
    last = points[-1]
    if len(kept) > 1 and last[0] - kept[-1][0] < stride:
        kept.pop()
    if last[0] - kept[-1][0] < stride:
        return None
    kept.append(last)
    return kept


def _thin(points: list, limit: int) -> list:
    """``points`` reduced to at most ``limit``, keeping the first, evenly spaced middles and the LAST point.

    The last point is what says where the run ended up; a plain slice would drop it whenever the count is not a
    multiple of the step, and a curve that stops 3 % short of the end hides the part where the encode drained.
    """
    if len(points) <= limit:
        return points
    step = max(1, math.ceil((len(points) - 1) / float(limit - 1)))
    kept = points[0:len(points) - 1:step]
    kept.append(points[-1])
    return kept


def fps_series(profile) -> dict | None:
    """The report's ``fps_series`` from the render loop's ``_profile`` dict, or None when there is nothing to draw.

    ``profile["fps_samples"]`` is the list ``next_sample_frame`` (via ``RenderVideo._sample_fps``) appends to:
    ``(frame, seconds)`` pairs keyed on ``profile["frames"]``, the run's delivered-frame counter. Two rules keep the
    curve honest before any rate is computed:

    * a point may not name a frame the run never produced (``frame > profile["frames"]``) - a series that does is
      built from a foreign counter, which is exactly the 628-in-a-493-frame-run bug; those points are dropped, since
      the axis cannot be repaired after the fact, only bounded;
    * a window narrower than ``profile["fps_stride"]`` is coalesced (see ``_coalesce_short_windows``).

    Non-monotonic input is dropped rather than trusted - frames must not go backwards and neither may the clock,
    because either one produces a negative window and a rate that is arithmetic, not a measurement.

    None (not an empty series) for an empty run: the Properties window then prints the reason row, and no chart is
    built from a curve with no points in it.
    """
    if not isinstance(profile, dict):
        return None
    raw = profile.get("fps_samples")
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    try:
        stride = max(1, int(profile.get("fps_stride") or 1))
    except (TypeError, ValueError):
        stride = 1
    try:
        run_frames = int(profile.get("frames") or 0)
    except (TypeError, ValueError):
        run_frames = 0

    points: list[tuple[int, float]] = [(0, 0.0)]
    for sample in raw:
        try:
            frame = int(sample[0])
            seconds = float(sample[1])
        except (TypeError, ValueError, IndexError):
            continue
        if frame <= points[-1][0] or seconds <= points[-1][1]:
            continue
        if run_frames and frame > run_frames:
            # A frame number past the run's own count is not a slower or faster window, it is the wrong axis.
            continue
        points.append((frame, seconds))
    if len(points) < 2:  # only the synthetic origin: no window, nothing to draw
        return None

    points = _coalesce_short_windows(points, stride)
    if not points or len(points) < 2:  # the run never completed one stride: no window exists
        return None
    points = _thin(points, MAX_POINTS)

    frames = [point[0] for point in points]
    seconds = [round(point[1], 3) for point in points]
    rates = [0.0]
    for index in range(1, len(points)):
        delta_frames = frames[index] - frames[index - 1]
        delta_seconds = seconds[index] - seconds[index - 1]
        # The start point has no rate, and a zero-length window has no rate either (a clock that did not move is
        # not an infinite speed): both stay 0.0, which the chart draws at the floor.
        # Nothing is smoothed here: a window that really did deliver 100+ fps keeps its number, because a gate that
        # reused several frames in a row IS that fast and the chart is supposed to show the run's shape.
        rates.append(round(delta_frames / delta_seconds, 3) if delta_seconds > 0 else 0.0)
    return {"frames": frames, "seconds": seconds, "fps": rates}
