"""The report's speed curve must plot the frames the run PRODUCED, not the pipe slots it wrote.

(2026-12-02) reading the Properties chart of his own 2880x2160 Drunet 2x run: "не может блять модель выдать ни
50, ни тем более 135фпс ни в один момент времени - данные это очевидная ложь". His report agrees with him: `run.frames`
is 493, while `fps_series` ended at frame 628 over 22.17 s - 1.274x the run. The old series was keyed on the render
loop's `frames_rendered`, the WRITER'S SLOT counter: it advances by `ceilInterpolateFactor` per delivered frame and
again for every CFR hold copy the VFR fix inserts. So every window rate was inflated by that ratio, and a batch of
held copies - which cost nothing and render nothing - read as a 135 fps burst.

What this file pins, on pure functions only (no torch, no Qt, no render, no clock - the backend's test interpreter has
none of them):

* the sampler's frame number IS the profile's delivered-frame counter, and no caller can hand it another one;
* a second call for a frame already stored is refused (no two points on one frame, no zero-width window);
* a window shorter than the stride is coalesced, with the rule stated, and the curve still ends on the last frame;
* a genuine burst still reads as a burst - nothing here smooths a high rate away, because a run of gate reuses really
  is that fast. What is refused is a frame count that cannot exist.
"""

from __future__ import annotations

import inspect

import pytest

from backend.rve_backend.utils.FpsSeries import MAX_POINTS, fps_series, next_sample_frame, sample_stride

#: The user's measured run: 493 frames of pipeline output in 22.17 s of wall clock (~22.2 fps per delivered frame),
#: while the old slot counter ended at 628.
RUN_FRAMES = 493
RUN_SECONDS = 22.17
SLOT_COUNTER = 628


def _delivered(slots: int) -> int:
    """The delivered-frame index for a slot index, at the 493/628 ratio the old series was inflated by."""
    return int(round(slots * RUN_FRAMES / SLOT_COUNTER))


def _loop_profile(frames: int = RUN_FRAMES, *, stride: int | None = None,
                  seconds_per_frame: float = RUN_SECONDS / RUN_FRAMES) -> dict:
    """A profile shaped exactly like the FIXED loop's: one sample per `stride` DELIVERED frames, plus the final one.

    `frames` is incremented once per delivered frame and the sampler is called right after it, which is why the
    points land on ``stride, 2*stride, ...`` and then on the run's last frame whether or not it is on a boundary.
    """
    stride = sample_stride(frames) if stride is None else stride
    profile = {"frames": 0, "fps_samples": [], "fps_origin": 0.0, "fps_stride": stride}
    for delivered in range(1, frames + 1):
        profile["frames"] = delivered
        frame = next_sample_frame(profile)
        if frame is not None:
            profile["fps_samples"].append((frame, delivered * seconds_per_frame))
    frame = next_sample_frame(profile, final=True)
    if frame is not None:
        profile["fps_samples"].append((frame, frames * seconds_per_frame))
    return profile


def _slot_profile(frames: int = RUN_FRAMES, *, stride: int = 2,
                  seconds_per_frame: float = RUN_SECONDS / RUN_FRAMES) -> dict:
    """Today's bug, reproduced: samples keyed on the slot counter (628) while the run counts 493 frames.

    This is what the old `_sample_fps(frames_rendered)` produced - stride 2 slots, so ~314 points ending at 628,
    with the reported clock shared. The report-time rules must not let that axis stand.
    """
    profile = {"frames": frames, "fps_samples": [], "fps_origin": 0.0, "fps_stride": stride}
    for slot in range(stride, SLOT_COUNTER + 1, stride):
        profile["fps_samples"].append((slot, _delivered(slot) * seconds_per_frame))
    return profile


# --- the counter --------------------------------------------------------------------------------------


def test_the_series_ends_on_the_run_frame_count_and_its_mean_is_the_run_mean():
    profile = _loop_profile()
    series = fps_series(profile)

    assert series is not None
    assert series["frames"][-1] == RUN_FRAMES, (
        f"the curve ends at frame {series['frames'][-1]} but the run produced {RUN_FRAMES}: the x axis is a "
        f"different counter than run.frames"
    )
    assert series["frames"][0] == 0
    assert all(b > a for a, b in zip(series["frames"], series["frames"][1:]))

    windows = [rate for rate in series["fps"][1:] if rate > 0]
    mean_window = sum(windows) / len(windows)
    assert mean_window == pytest.approx(series["frames"][-1] / series["seconds"][-1], rel=0.01)
    assert mean_window == pytest.approx(RUN_FRAMES / RUN_SECONDS, rel=0.01), (
        "the curve's mean must be the run's own mean: 493 frames in 22.17 s is 22.2 fps, not the 28.3 the slot "
        "counter read"
    )


def test_a_slot_counter_cannot_extend_the_axis_past_the_run():
    series = fps_series(_slot_profile())

    assert series is not None, "the curve is still drawn - the honest part of it"
    assert max(series["frames"]) <= RUN_FRAMES, (
        f"the series names frame {max(series['frames'])} in a {RUN_FRAMES}-frame run: a frame number the run never "
        f"produced cannot be a window rate"
    )
    assert all(b > a for a, b in zip(series["frames"], series["frames"][1:]))


def test_no_caller_can_feed_the_sampler_a_foreign_counter():
    params = list(inspect.signature(next_sample_frame).parameters)
    assert params == ["profile", "final"], (
        "the 628-in-a-493-frame-run bug was a caller-supplied counter: the gate must read the profile's own "
        "`frames` and accept no other number, so a second path can only ask for a duplicate"
    )

    profile = {"frames": 7, "fps_samples": [], "fps_origin": 0.0, "fps_stride": 1}
    with pytest.raises(TypeError):
        next_sample_frame(profile, 628)  # type: ignore[call-arg]


# --- duplicate points ---------------------------------------------------------------------------------


def test_a_second_call_for_the_same_frame_is_refused():
    profile = {"frames": 0, "fps_samples": [], "fps_origin": 0.0, "fps_stride": 1}
    profile["frames"] = 4
    first = next_sample_frame(profile)
    assert first == 4
    profile["fps_samples"].append((first, 0.5))

    assert next_sample_frame(profile) is None, "the same frame twice is a second path, not a window"
    assert next_sample_frame(profile, final=True) is None, (
        "the run's forced final point may not overwrite/duplicate a frame already stored"
    )
    assert [frame for frame, _ in profile["fps_samples"]] == [4]


def test_duplicate_points_never_become_a_zero_width_window():
    profile = {"frames": 40, "fps_origin": 0.0, "fps_stride": 1,
               "fps_samples": [(0, 0.0), (10, 0.4), (10, 0.4), (10, 0.5), (20, 0.8), (30, 1.2), (40, 1.6)]}
    series = fps_series(profile)

    assert series is not None
    assert len(set(series["frames"])) == len(series["frames"]), "two points on one frame draw a vertical spike"
    assert all(rate > 0 for rate in series["fps"][1:])


# --- the minimum window -------------------------------------------------------------------------------


def test_a_window_shorter_than_the_stride_is_coalesced_not_drawn():
    # stride 4: 0, 4, 8 are proper windows; 9 is one frame after 8 (a second sampler path); 14 closes the series.
    profile = {"frames": 20, "fps_origin": 0.0, "fps_stride": 4,
               "fps_samples": [(4, 0.20), (8, 0.40), (9, 0.45), (14, 0.70), (20, 1.00)]}
    series = fps_series(profile)

    assert series is not None
    deltas = [b - a for a, b in zip(series["frames"], series["frames"][1:])]
    assert all(delta >= 4 for delta in deltas), (
        f"windows {deltas} contain one below the stride: a 1-frame window means the sampler was reached twice, "
        f"and a rate over it is not a measurement"
    )
    assert 9 not in series["frames"], "the short window's point is dropped, not averaged in"
    assert series["frames"][-1] == 20, "coalescing must not cost the run's last frame"


def test_a_tail_remainder_is_absorbed_so_the_curve_still_ends_on_the_run():
    # stride 4, run of 483: the final point is 3 frames after 480 - shorter than one stride.
    profile = {"frames": 483, "fps_origin": 0.0, "fps_stride": 4,
               "fps_samples": [(480, 20.0), (483, 20.1)]}
    series = fps_series(profile)

    assert series is not None
    assert series["frames"] == [0, 483], (
        "the 3-frame remainder is absorbed into the last full window instead of drawn as a sub-stride window"
    )
    assert series["fps"][1] == pytest.approx(483 / 20.1, abs=0.5)


def test_a_run_shorter_than_one_stride_has_no_curve():
    assert fps_series({"frames": 3, "fps_origin": 0.0, "fps_stride": 4,
                       "fps_samples": [(1, 0.05), (2, 0.10), (3, 0.15)]}) is None, (
        "no window ever spanned a stride, so no rate exists to draw"
    )


def test_the_sampler_refuses_a_sub_stride_window_but_the_final_point_is_forced():
    profile = {"frames": 0, "fps_samples": [], "fps_origin": 0.0, "fps_stride": 3}
    seen = []
    for delivered in range(1, 10):
        profile["frames"] = delivered
        frame = next_sample_frame(profile)
        if frame is not None:
            seen.append(frame)
            profile["fps_samples"].append((frame, delivered * 0.05))
    assert seen == [3, 6, 9], (
        "a stride of 3 stores every third delivered frame - including the FIRST window, which is a stride and not "
        "the one frame the loop happened to deliver first"
    )
    assert next_sample_frame(profile, final=True) is None
    profile["frames"] = 10
    assert next_sample_frame(profile, final=True) == 10, "the run's end is never on a stride boundary"


# --- what must NOT change: a burst --------------------------------------------------------------------


def test_a_genuine_burst_still_reads_as_a_burst():
    # A stretch of gate reuses: 8 delivered frames in 50 ms is 160 fps, and that is what the pipeline did.
    profile = {"frames": 200, "fps_origin": 0.0, "fps_stride": 2,
               "fps_samples": [(2, 0.09), (4, 0.18), (12, 0.23), (14, 0.32), (200, 8.0)]}
    series = fps_series(profile)

    assert series is not None
    burst = series["fps"][series["frames"].index(12)]
    assert burst == pytest.approx(8 / 0.05, rel=0.01), (
        f"the burst window read {burst} fps: a fast stretch is real and must not be smoothed to the run's mean"
    )
    assert max(series["fps"]) == pytest.approx(burst, rel=0.001)


def test_the_loop_stores_one_point_per_stride_and_the_report_bounds_the_chart():
    # A run that outlived a too-low frame estimate (stride 1): the loop keeps one tuple per frame, the report
    # thins it. The stride must NOT move - a moving axis is what made the same window mean different things.
    profile = _loop_profile(frames=24_000, stride=1)
    assert len(profile["fps_samples"]) > MAX_POINTS, "the loop samples every frame here; bounding is the report's job"
    assert profile["fps_stride"] == 1
    series = fps_series(profile)
    assert series is not None and len(series["frames"]) <= MAX_POINTS
    assert series["frames"][-1] == 24_000, "thinning keeps the run's last frame"
