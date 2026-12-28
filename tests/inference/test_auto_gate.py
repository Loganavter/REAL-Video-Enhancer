"""Tests for AutoGateTuner: the threshold is chosen from measured (LR, HR) pairs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The repo root is on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.

from backend.rve_backend.utils import TemporalReuse
from backend.rve_backend.utils.TemporalReuse import AutoGateTuner  # noqa: E402


def _feed(tuner, pairs, settle=True):
    for pair in pairs:
        tuner.add(*pair)
    if settle:
        # these fixtures feed fewer frames than the calibration window (the tuner observes 64 and
        # keeps the 16 most marginal); settle() is what a clip shorter than the window does
        tuner.settle()


def test_busy_content_falls_back_to_the_strictest_candidate():
    """If nothing qualifies under the error budget, reuse as little as the range allows.

    Keeping the configured seed here was the old behaviour, and it is what let a grainy film
    run at 5.0/255: the tuner had just proven that no threshold in its range holds the error
    inside the budget, and then used one anyway. That produced frames at 34.7 dB against the
    ungated render (measured on the film clip, chain 4).
    """
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=1.0)
    _feed(t, [(1.0, 200.0) for _ in range(10)])       # calm frames, absurd HR error
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen == min(t.candidates)


def test_chain_depth_is_what_the_tuner_has_to_score():
    """A single-step delta understates a reuse: the gate can serve a 4-frame-old reference.

    This is the rule the film clip needed - at threshold 5.0 with chain 4 its worst frames
    were 34.7 dB against the ungated render while every one-step delta looked calm.
    """
    np = pytest.importorskip("numpy")
    calm = np.zeros((4, 4))
    drifted = np.full((4, 4), 3.0)

    # the gate's reference is the frame `depth` steps back, not "any of the last `depth`"
    assert TemporalReuse.worst_chain_delta(calm, [calm, drifted], 1) == pytest.approx(3.0)
    # a shallow chain never sees the old drift at all
    assert TemporalReuse.worst_chain_delta(calm, [calm, calm], 1) == pytest.approx(0.0)
    assert TemporalReuse.worst_chain_delta(calm, [calm, calm, drifted], 3) == pytest.approx(3.0)
    assert TemporalReuse.worst_chain_delta(calm, [], 4) == float("inf")


def test_clean_content_takes_the_widest_threshold_that_fits():
    """If even the widest candidate keeps the HR error inside the budget, reuse as much as
    possible: the threshold is a cap on error, not a fixed quality setting."""
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=1.0)
    _feed(t, [(0.2 + 0.01 * i, 0.3) for i in range(10)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    # the widest candidate the clamp allows: 12 and 4 measured the same only while the tile
    # artifact dominated; with the tile path off it is 0.517% against 0.045%
    assert t.chosen == t.clamp[1] == 4.0


def test_below_the_floor_limit_grain_costs_chain_depth_not_the_threshold():
    """The threshold stays at the top of its clamp; what grain takes away is the chain depth.

    Measured on the clean anime clip: floor 0.77 -> threshold 4.0 with chain 4 certified. The same
    clip with synthetic grain 4 (floor 1.84) is refused outright by the floor limit, and the grain
    sweep's defect was 0.105% against the 0.1% bar - i.e. below the limit there is no threshold
    that separates "the grain changed" from "something moved", which is why the candidate range is
    clamped to 2..4 and the depth is what the tuner has to give up.
    """
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=2.0, chain_budget=2.0)
    # floor ~0.9 (calmest third is under the 1.5 limit), and four frames of motion sit between
    # a reference and its reuse, so only depth 1 stays inside the chain budget
    _feed(t, [(0.9, (0.4, 0.8, 9.0, 12.0)) for _ in range(10)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen == t.clamp[1] == 4.0
    # depth 2 (0.8) is inside the 2.0 chain budget, depth 3 (9.0) is not - so chain 2, not 4
    assert t.chosen_chain == 2


def test_no_auto_veto():
    """The full-res veto is never enabled automatically (it kills grainy film)."""
    t = AutoGateTuner(seed=5.0, min_pairs=4)
    _feed(t, [(0.1, 0.2)] * 6)
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.veto is None


def test_waits_for_enough_pairs():
    t = AutoGateTuner(seed=5.0, min_pairs=8)
    _feed(t, [(1.0, 0.5)] * 7, settle=False)
    assert not t.ready
    _feed(t, [(1.0, 0.5)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready


def test_stats_are_readable():
    t = AutoGateTuner(seed=5.0, min_pairs=4)
    _feed(t, [(1.0, 0.2)] * 4)
    text = t.stats()
    assert "threshold" in text and "veto" in text


def test_clamped_to_the_configured_range():
    # the adversarial selection keeps the largest LR deltas, whose median trips the noise floor;
    # this test is about the clamp, so the floor guard is out of the way
    t = AutoGateTuner(seed=5.0, min_pairs=4, budget=100.0, clamp=(2.0, 6.0), noise_floor_refuse=1e9)   # a huge limit disables the guard; 0.0 would refuse everything
    _feed(t, [(float(v), 0.0) for v in range(1, 9)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen <= 6.0


def test_best_preset_refuses_to_reuse_when_nothing_is_certified():
    """`fallback="off"` is the quality-first answer: no reuse beats the least-bad reuse."""
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=1.0, fallback="off")
    _feed(t, [(60.0 + i, 200.0) for i in range(10)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready                 # calibration is over
    assert t.chosen is None        # ...and the verdict is "do not reuse"
    assert "reuse is OFF" in t.stats()


def test_fast_preset_still_reuses_the_strictest_threshold():
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=1.0, fallback="strictest")
    _feed(t, [(1.0, 200.0) for _ in range(10)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen == min(t.candidates)


def test_an_unknown_fallback_is_refused():
    with pytest.raises(ValueError):
        AutoGateTuner(fallback="maybe")


def test_chain_depth_is_certified_separately_from_the_threshold():
    """A clip whose 4-frame drift is too large can still be certified two frames deep.

    This is the anime case: the one-step error is ~1.6 levels and the four-step error ~9.3,
    so the useful answer is "reuse, but never from a reference more than N frames old",
    not "throw the gate away" and not "reuse four frames deep and live with it".
    """
    t = AutoGateTuner(min_pairs=6, budget=2.0, chain_budget=12.0)
    for index in range(6):
        # depth 1 and 2 calm, depth 3 and 4 drift past even the chain budget
        t.add(1.0, (1.5, 1.8, 16.0, 20.0))
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen_chain == 2
    assert t.chosen == t.clamp[1]


def test_the_clamp_still_bounds_the_choice():
    """The clamp is a bound, not a fix: thresholds 12 and 4 measured the same on the clip
    (0.288% against 0.287% of pixels above 8 levels), so it is here to keep the number inside a
    physically meaningful range, and the test only pins that it does."""
    t = AutoGateTuner(min_pairs=4, budget=50.0, clamp=(2.0, 4.0))
    for _ in range(4):
        t.add(1.0, 0.5)
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen == 4.0


def test_a_scalar_delta_is_treated_as_depth_one():
    t = AutoGateTuner(min_pairs=4, budget=2.0)
    for _ in range(4):
        t.add(1.0, 1.2)
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen_chain == 1
    assert t.chosen is not None


def test_no_depth_certifies_means_no_reuse_under_best():
    t = AutoGateTuner(min_pairs=4, budget=2.0, chain_budget=12.0, fallback="off")
    for _ in range(4):
        t.add(1.0, (20.0, 20.0, 20.0, 20.0))     # over the budget at every depth
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen is None


def test_a_grainy_source_refuses_at_any_threshold():
    """Above the measured noise floor, reuse is refused rather than tuned.

    Three real Blu-rays measured at the current settings: noise floor 0.95 -> 0.005% of pixels
    above 8 levels, 1.32 -> 0.097%, 2.27 -> 0.470% (i.e. five times the acceptance bar, and the
    same at threshold 4 and at threshold 2). So the floor is the signal, not the threshold.
    """
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=2.0, fallback="off",
                      noise_floor_refuse=2.0)
    _feed(t, [(3.0 + 0.1 * i, 0.5) for i in range(10)])   # calm frames sit above the floor
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen is None
    assert "above the" in t.stats()


def test_the_floor_limit_sits_where_the_bar_is_crossed():
    """1.84 was allowed at 0.105% by the first limit of 2.0; the bar is 0.1%.

    Four measured points (worst-frame share of pixels above 8 levels against the noise floor):
    0.95 -> 0.005%, 1.32 -> 0.097%, 1.84 -> 0.105%, 2.27 -> 0.470%. So a source at 1.84 must be
    refused, and one at 1.32 must not be.
    """
    refused = AutoGateTuner(seed=5.0, min_pairs=8, budget=2.0)
    _feed(refused, [(1.84, 0.4) for _ in range(10)])
    assert refused.ready
    assert refused.chosen is None, "1.84 measured 0.105% - past the 0.1% bar"

    allowed = AutoGateTuner(seed=5.0, min_pairs=8, budget=2.0)
    _feed(allowed, [(1.32, 0.4) for _ in range(10)])
    assert allowed.ready
    assert allowed.chosen is not None, "1.32 measured 0.097% - inside the bar"


def test_a_clean_source_is_not_refused_by_the_floor():
    t = AutoGateTuner(seed=5.0, min_pairs=8, budget=2.0, noise_floor_refuse=2.0)
    _feed(t, [(0.2 + 0.01 * i, 0.4) for i in range(10)])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen is not None


def test_a_depth_is_only_scored_where_the_gate_could_actually_reach_it():
    """A one-frame flash must not be scored as a depth-2 reuse - the gate cannot build one.

    To serve a reference two frames old the gate has to have reused the frame in between, so a
    frame whose predecessor failed the threshold never costs a depth-2 error. Measured on grainy
    Man ep01 before this rule existed: calm frames read 0.2 at depth 1 and 16-35 at depths 2-4
    because each sat next to a flash, the p90 of those unreachable reuses exceeded every chain
    budget up to 30 levels, and the chain was pinned to 1 on every title with that structure - while
    forcing chain 4 by hand measured the same defect as chain 1 (0.005%) at 1.7x the speed.
    """
    t = AutoGateTuner(seed=5.0, min_pairs=6, budget=2.0, chain_budget=1.0)
    _feed(t, [
        (0.5, (0.2,)),                    # calm
        (0.6, (0.2, 0.3)),                # calm after calm: depth 2 reachable, small
        (30.0, (30.0, 30.1)),             # flash
        (0.5, (0.2, 30.3)),               # calm after flash: depth 2 is NOT reachable
        (0.6, (0.2, 0.3)),                # calm after calm: reachable again
        (0.5, (0.2, 0.3)),
        (0.6, (0.2, 0.3)),
        (0.5, (0.2, 0.3)),
    ])
    t.settle()          # idempotent; the window is not filled by these fixtures
    assert t.ready
    assert t.chosen_chain == 2, "the 30.3 pair is unreachable and must not veto depth 2"

    # and the rule must not simply ignore depth-2 errors: a genuinely stale frame still vetoes
    stale = AutoGateTuner(seed=5.0, min_pairs=6, budget=2.0, chain_budget=1.0)
    _feed(stale, [(0.5, (0.2, 0.2)), (0.6, (0.2, 9.0)), (0.5, (0.2, 9.0)),
                  (0.6, (0.2, 9.0)), (0.5, (0.2, 9.0)), (0.6, (0.2, 9.0)),
                  (0.5, (0.2, 9.0)), (0.6, (0.2, 9.0))])
    assert stale.ready
    assert stale.chosen_chain == 1


def test_the_tuner_certifies_on_the_acceptance_statistic_when_it_has_one():
    """The bar the pictures are judged by, not a proxy of it.

    The tuner spent three rounds certifying a block-mean proxy (2 levels at depth 1, 12 deeper) while
    acceptance is "under 0.1% of pixels more than 8 levels off in any RGB channel, worst frame".
    Those are different instruments, and every false "price of quality" in the ledger came from
    certifying one and measuring the other. When the caller supplies the acceptance shares - the app
    computes them on the same forced-render calibration frames - they decide, and the proxy is only
    logged.
    """
    # proxy says depth 2 is hopeless (30 levels against a 1.0 chain budget); the picture says 0.02%
    # against a 0.1% bar. The picture wins.
    picture_fine = AutoGateTuner(seed=5.0, min_pairs=6, budget=2.0, chain_budget=1.0,
                                 accept_bar=0.1, certify_on="acceptance")
    _feed(picture_fine, [(0.5, (0.2, 30.0), (0.004, 0.02)),
                         (0.6, (0.2, 30.0), (0.004, 0.02)),
                         (0.5, (0.2, 30.0), (0.004, 0.02)),
                         (0.6, (0.2, 30.0), (0.004, 0.02)),
                         (0.5, (0.2, 30.0), (0.004, 0.02)),
                         (0.6, (0.2, 30.0), (0.004, 0.02))])
    assert picture_fine.ready
    assert picture_fine.chosen_chain == 2, "0.02% is under the 0.1% bar whatever the proxy says"

    # and the converse: a calm proxy with 0.5% of pixels over the bar must not certify depth 2
    picture_bad = AutoGateTuner(seed=5.0, min_pairs=6, budget=2.0, chain_budget=12.0,
                                accept_bar=0.1, certify_on="acceptance")
    _feed(picture_bad, [(0.5, (0.2, 0.3), (0.004, 0.5)),
                        (0.6, (0.2, 0.3), (0.004, 0.5)),
                        (0.5, (0.2, 0.3), (0.004, 0.5)),
                        (0.6, (0.2, 0.3), (0.004, 0.5)),
                        (0.5, (0.2, 0.3), (0.004, 0.5)),
                        (0.6, (0.2, 0.3), (0.004, 0.5))])
    assert picture_bad.ready
    assert picture_bad.chosen_chain == 1, "0.5% is over the bar however calm the proxy looks"


def test_calibration_skips_frames_that_no_candidate_could_distinguish():
    """A black opening used to decide the threshold for a 25-minute episode.

    Measured on 078 test clip: the first 16 frames are black, the tuner reported a noise floor of 0.01 and
    "would reuse 100% of the calibration frames", chose 4, and the run then reused 42.6% of a film whose material
    is 33-57% at thresholds 4-8. A frame whose delta is below the narrowest candidate is reused by every
    candidate, so it cannot tell them apart - and it must not fill the window either.
    """
    # noise_floor_refuse=None mirrors the coarse wiring: the guard's premise is the grain the low-pass
    # removes, so what this test exercises is the skipping, not the floor
    tuner = AutoGateTuner(min_informative=2.0, min_pairs=4, calibration_window=4, patience=64,
                          noise_floor_refuse=None)
    # sixteen trivially identical frames, as a black opening produces
    for _ in range(16):
        tuner.add(0.01, (0.0, 0.0), (0.0, 0.0))
    assert not tuner.ready, "a black opening must not settle the calibration"
    # then real content
    for delta in (3.0, 3.5, 4.0, 4.5):
        tuner.add(delta, (0.05, 0.2), (0.0, 0.02))
    assert tuner.ready
    assert tuner.chosen is not None
    assert "informative of" in tuner.stats()


def test_calibration_keeps_the_old_sample_when_nothing_is_informative():
    """Bounded patience: an unsettled tuner disables reuse for the whole render, which is worse."""
    tuner = AutoGateTuner(min_informative=2.0, min_pairs=4, calibration_window=4, patience=8)
    for _ in range(8):
        tuner.add(0.0, (0.0,), (0.0,))
    assert not tuner.ready, "lr_delta == 0 carries no comparison at all"
    for _ in range(8):
        tuner.add(0.05, (0.0,), (0.0,))       # identical frames, but a real comparison
    assert tuner.ready, "patience must settle the tuner"
    assert isinstance(tuner.chosen, (float, type(None)))    # a verdict either way, never silence
    assert "informative of" in tuner.stats()


def test_without_min_informative_the_window_is_unchanged():
    """The shipped `mean_abs` path keeps the population its noise-floor guard was calibrated on."""
    tuner = AutoGateTuner(min_pairs=4, calibration_window=4)
    for _ in range(4):
        tuner.add(0.01, (0.0,), (0.0,))
    assert tuner.ready, "no filtering means the window fills on any frames, as before"


# --- guard-aware samples and dual-candidate settle (W1) ------------------------------------------------------------

def test_guard_rejected_samples_are_excluded_from_certification_floor_and_would_reuse():
    """A sample the gate's guards would refuse cannot certify a threshold or move the noise floor."""
    common = dict(min_pairs=4, calibration_window=8, patience=64, fallback="off",
                  certify_on="acceptance", accept_bar=0.1, noise_floor_refuse=1.5)
    guarded = AutoGateTuner(**common)
    unguarded = AutoGateTuner(**common)
    for index in range(8):
        # three frames have a large measured acceptance error, but the guards would have
        # refused to reuse them, so they must never reach the tuner's population
        bad = index in (2, 5, 7)
        accept = (50.0,) if bad else (0.01,)
        guarded.add(1.0, (0.2,), accept, reuse_allowed=not bad)
        unguarded.add(1.0, (0.2,), accept)
    guarded.settle()
    unguarded.settle()
    assert guarded.ready and unguarded.ready
    assert guarded.chosen is not None, "guard-rejected frames must not veto a safe threshold"
    assert unguarded.chosen is None, "the same frames unfiltered refuse to certify"
    assert guarded._guard_excluded == 3
    assert guarded.reuse_share() == pytest.approx(1.0)
    assert unguarded.candidate_summary()["guard_excluded_frames"] == 0
    summary = guarded.candidate_summary()
    assert summary["eligible_frames"] == 5
    assert summary["guard_excluded_frames"] == 3
    assert summary["chosen_threshold"] == guarded.chosen
    assert "would reuse" in summary["stats"]


def test_guard_rejected_calm_frames_do_not_lower_the_noise_floor():
    """Excluded samples are absent from `_all`, so they cannot game the noise-floor guard."""
    tuner = AutoGateTuner(min_pairs=4, calibration_window=8, patience=64,
                          noise_floor_refuse=1.5)
    for _ in range(4):
        tuner.add(0.01, (0.0,), reuse_allowed=False)   # calm, but guard-rejected
    for _ in range(4):
        tuner.add(3.0, (0.1,), (0.01,))
    tuner.settle()
    assert tuner.ready
    assert tuner.chosen is None, "eligible frames sit at floor 3.0 > 1.5"
    assert "above the" in tuner.stats()


def test_auto_settle_false_defers_settlement_to_the_driver():
    """A dual tuner records samples but waits for one shared driver call to settle."""
    tuner = AutoGateTuner(min_pairs=4, calibration_window=4, auto_settle=False)
    for _ in range(12):
        tuner.add(1.0, (0.1,), (0.01,))
    assert not tuner.ready, "auto_settle=False must not settle on its own counts"
    tuner.settle()
    assert tuner.ready and tuner.chosen is not None


def test_settle_on_an_empty_eligible_pool_uses_the_configured_fallback():
    """Every sample guard-rejected (or none added): settle safely to off/strictest, never hang."""
    off = AutoGateTuner(fallback="off", auto_settle=False, min_pairs=4)
    off.settle()
    assert off.ready
    assert off.chosen is None and off.chosen_chain is None
    assert "reuse is OFF" in off.stats()

    strictest = AutoGateTuner(fallback="strictest", auto_settle=False, min_pairs=4)
    for _ in range(6):
        strictest.add(1.0, (0.1,), (0.01,), reuse_allowed=False)
    strictest.settle()
    assert strictest.ready
    assert strictest.chosen == min(strictest.candidates)
    assert strictest.chosen_chain == 1
    assert "threshold" in strictest.stats()


# --- pure calibration sampling core (W1) ------------------------------------------------------------------------

import math  # noqa: E402


def _calibration_sampling():
    """Import the pure numpy-only core where numpy is available (existing tests skip without it)."""
    pytest.importorskip("numpy")
    import numpy as np
    from backend.rve_backend.utils import CalibrationSampling as cs
    return np, cs


def _dark_detailed_scene(np, size: int = 64):
    """A dim anime/noir-like frame: mostly near-black with structured highlights."""
    y, x = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(7)
    highlights = np.sin(x / 3.0) * np.cos(y / 4.0) > 0.55
    frame = np.where(highlights, 46.0 + 8.0 * np.sin(x / 2.0), 6.0 + 0.15 * y)
    frame += rng.normal(0.0, 3.0, (size, size))
    return np.clip(frame, 0.0, 80.0)


def test_sampling_config_defaults_are_frozen():
    _, cs = _calibration_sampling()
    cfg = cs.CalibrationSamplingConfig()
    assert (cfg.black_p95_max, cfg.black_pixel_max, cfg.black_frac_max) == (25.0, 16.0, 0.85)
    assert (cfg.fade_ratio_min, cfg.flat_std_max, cfg.active_block) == (0.65, 12.0, 16)
    assert (cfg.active_block_std_min, cfg.active_block_frac_min) == (6.0, 0.15)
    assert (cfg.title_black_max, cfg.title_dark_frac_min) == (20.0, 0.75)
    assert (cfg.title_active_frac_max, cfg.title_bright_gap_min) == (0.15, 40.0)
    assert (cfg.min_samples, cfg.max_observed) == (16, 64)
    with pytest.raises(Exception):
        cfg.black_p95_max = 1.0


def test_black_frame_is_rejected_and_shapes_are_validated():
    np, cs = _calibration_sampling()
    black = np.zeros((64, 64))
    # singleton batch/channel dims squeeze to the same frame
    for shaped in (black, black[None, ...], black[:, :, None], black[None, None, ...]):
        q = cs.assess_calibration_frame(shaped)
        assert not q.eligible
        assert q.reasons == ("dark", "flat")
        assert q.metrics["p95"] == 0.0
        assert q.metrics["black_frac"] == 1.0
        assert q.metrics["fade_ratio"] == 0.0
    # 3-channel RGB, 1-D and mismatched previous frames are refused clearly
    with pytest.raises(ValueError, match="2-D luma"):
        cs.assess_calibration_frame(np.zeros((64, 64, 3)))
    with pytest.raises(ValueError, match="2-D luma"):
        cs.assess_calibration_frame(np.zeros((64,)))
    with pytest.raises(ValueError, match="does not match"):
        cs.assess_calibration_frame(black, np.zeros((32, 32)))


def test_fade_is_rejected_only_with_a_previous_frame():
    np, cs = _calibration_sampling()
    y, x = np.mgrid[0:64, 0:64]
    rng = np.random.default_rng(3)
    base = 50.0 + 0.2 * x + 0.15 * y + 12.0 * np.sin(x / 5.0) * np.cos(y / 6.0)
    base = np.clip(base + rng.normal(0.0, 10.0, (64, 64)), 10.0, 140.0)
    faded = np.clip(base * 1.5, 0.0, 255.0)
    alone = cs.assess_calibration_frame(faded)
    assert alone.eligible and not alone.fade
    paired = cs.assess_calibration_frame(faded, base)
    assert not paired.eligible
    assert paired.reasons == ("fade",)
    assert paired.metrics["fade_ratio"] >= 0.99
    # identical frames have ratio 0 even when previous_luma is supplied
    identical = cs.assess_calibration_frame(base, base)
    assert identical.eligible and not identical.fade
    assert identical.metrics["fade_ratio"] == 0.0


def test_flat_static_card_is_rejected():
    np, cs = _calibration_sampling()
    q = cs.assess_calibration_frame(np.full((64, 64), 128.0))
    assert not q.eligible
    assert q.reasons == ("flat",)
    assert q.metrics["std"] == 0.0
    assert q.metrics["active_block_fraction"] == 0.0
    assert not q.dark and not q.titles


def test_moving_titles_on_black_are_rejected():
    np, cs = _calibration_sampling()
    first = np.zeros((64, 64))
    first[2:5, 4:19] = 210.0
    first[7:10, 4:19] = 210.0
    moved = np.zeros((64, 64))
    moved[2:5, 10:25] = 210.0
    moved[7:10, 10:25] = 210.0
    for frame in (first, moved):
        q = cs.assess_calibration_frame(frame)
        assert not q.eligible
        assert q.titles and "titles" in q.reasons
        assert q.metrics["title_dark_frac"] > 0.75
        assert q.metrics["active_block_fraction"] < 0.15
        assert q.metrics["p99"] - q.metrics["p75"] >= 40.0
        assert q.metrics["title_bright_gap"] == q.metrics["p99"] - q.metrics["p75"]
    # a moving title is not mistaken for a fade on its own
    assert not cs.assess_calibration_frame(moved, first).fade


def test_dark_detailed_noir_content_passes():
    np, cs = _calibration_sampling()
    frame = _dark_detailed_scene(np)
    q = cs.assess_calibration_frame(frame)
    assert q.eligible and q.reasons == ()
    assert q.metrics["p95"] >= cs.CalibrationSamplingConfig().black_p95_max
    assert q.metrics["std"] >= cs.CalibrationSamplingConfig().flat_std_max
    assert q.metrics["active_block_fraction"] >= cs.CalibrationSamplingConfig().active_block_frac_min
    assert q.metrics["title_dark_frac"] > 0.75       # dark but structured: not titles
    assert not q.dark and not q.flat and not q.titles


def test_letterbox_and_pillarbox_content_passes():
    np, cs = _calibration_sampling()
    rng = np.random.default_rng(11)
    # letterbox: black bars top and bottom
    letterbox = np.zeros((128, 128))
    cy, cx = np.mgrid[0:72, 0:128]
    letterbox[28:100, :] = np.clip(
        70.0 + 25.0 * np.sin(cx / 6.0) * np.cos(cy / 8.0) + rng.normal(0.0, 6.0, (72, 128)),
        20.0, 180.0)
    # pillarbox: black bars left and right
    pillar = np.zeros((128, 128))
    cy2, cx2 = np.mgrid[0:128, 0:72]
    pillar[:, 28:100] = np.clip(
        70.0 + 25.0 * np.sin(cx2 / 6.0) * np.cos(cy2 / 8.0) + rng.normal(0.0, 6.0, (128, 72)),
        20.0, 180.0)
    for frame in (letterbox, pillar):
        q = cs.assess_calibration_frame(frame)
        assert q.eligible and q.reasons == ()
        assert q.metrics["black_frac"] > 0.35


def test_grainy_scan_like_pattern_passes():
    np, cs = _calibration_sampling()
    rng = np.random.default_rng(19)
    y, _ = np.mgrid[0:64, 0:64]
    grain = np.clip(65.0 + rng.normal(0.0, 18.0, (64, 64)) + 6.0 * np.sin(y / 2.0), 5.0, 200.0)
    q = cs.assess_calibration_frame(grain)
    assert q.eligible and q.reasons == ()
    assert q.metrics["std"] > 12.0
    assert q.metrics["active_block_fraction"] > 0.5


def test_coverage_ready_exhausted_fallback_and_distinct_shots():
    np, cs = _calibration_sampling()
    cfg = cs.CalibrationSamplingConfig(min_samples=3, max_observed=6)
    cov = cs.CalibrationCoverage(cfg)
    good = cs.CalibrationSamplingConfig()
    ok = cs.assess_calibration_frame(_dark_detailed_scene(np))
    dark = cs.assess_calibration_frame(np.zeros((64, 64)))
    flat = cs.assess_calibration_frame(np.full((64, 64), 128.0))

    # a rejected prefix does not consume a shot; the first admission opens one
    assert cov.observe(dark) is False
    assert cov.distinct_shots == 0
    assert cov.observe(ok) is True
    assert (cov.accepted, cov.observed, cov.distinct_shots) == (1, 2, 1)
    assert not cov.ready() and not cov.fallback_allowed() and not cov.exhausted()

    # a rejected gap followed by another admission is a second shot
    assert cov.observe(flat) is False
    assert cov.observe(ok) is True
    assert cov.distinct_shots == 2
    # an explicit scene cut opens a new segment even without a rejected gap
    assert cov.observe(ok, scene_cut=True) is True
    assert cov.distinct_shots == 3
    assert cov.ready() and cov.observed == 5
    summary = cov.summary()
    assert summary["accepted"] == 3 and summary["observed"] == 5
    assert summary["distinct_shots"] == 3
    assert summary["reason_counts"] == {"dark": 1, "flat": 2}
    assert summary["last_metrics"] == ok.metrics
    assert summary["last_quality"] == ok

    # fallback patience is reached with ready() already True -> not exhausted
    cov.observe(flat)
    assert cov.fallback_allowed() and not cov.exhausted()
    assert cov.summary()["reason_counts"]["flat"] == 3

    # default bounds and the exhausted (patience reached, never ready) path
    default = cs.CalibrationCoverage()
    for _ in range(63):
        default.observe(dark)
    assert default.observed == 63 and not default.ready() and not default.fallback_allowed()
    default.observe(dark)
    assert default.exhausted() and default.fallback_allowed() and not default.ready()
    assert default.summary()["reason_counts"]["dark"] == 64
    assert default.summary()["distinct_shots"] == 0


def test_paired_share_summary_empty_single_ties_and_none_thresholds():
    _, cs = _calibration_sampling()
    empty = cs.paired_share_summary([], 4.0, 4.0)
    assert empty == {
        "n": 0, "share_mean_abs": 0.0, "share_coarse": 0.0, "delta": 0.0,
        "discordant_coarse_only": 0, "discordant_mean_only": 0,
        "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "recommend_coarse": False,
    }
    # None thresholds: neither statistic can reuse, regardless of lr_delta
    none_thresholds = cs.paired_share_summary([(0.0, True, 0.0, True)] * 5, None, None)
    assert none_thresholds["n"] == 5
    assert (none_thresholds["share_mean_abs"], none_thresholds["share_coarse"],
            none_thresholds["delta"], none_thresholds["se"]) == (0.0, 0.0, 0.0, 0.0)
    assert none_thresholds["discordant_coarse_only"] == 0
    assert none_thresholds["discordant_mean_only"] == 0
    assert not none_thresholds["recommend_coarse"]
    # one row: sample variance (n-1) is 0, CI collapses onto the point estimate
    single_tie = cs.paired_share_summary([(1.0, True, 1.0, True)], 4.0, 4.0)
    assert single_tie["n"] == 1
    assert (single_tie["share_mean_abs"], single_tie["share_coarse"]) == (1.0, 1.0)
    assert (single_tie["delta"], single_tie["se"], single_tie["ci_low"],
            single_tie["ci_high"]) == (0.0, 0.0, 0.0, 0.0)
    single_mean_only = cs.paired_share_summary([(3.0, True, 3.0, True)], 4.0, 2.0)
    assert (single_mean_only["delta"], single_mean_only["discordant_mean_only"],
            single_mean_only["se"]) == (-1.0, 1, 0.0)
    assert (single_mean_only["ci_low"], single_mean_only["ci_high"]) == (-1.0, -1.0)
    single_coarse = cs.paired_share_summary([(9.0, True, 1.0, True)], 4.0, 4.0)
    assert (single_coarse["delta"], single_coarse["discordant_coarse_only"],
            single_coarse["se"]) == (1.0, 1, 0.0)
    assert (single_coarse["ci_low"], single_coarse["ci_high"]) == (1.0, 1.0)
    # allowed=False never counts as reuse
    blocked = cs.paired_share_summary([(0.0, False, 0.0, False)], 4.0, 4.0)
    assert (blocked["share_mean_abs"], blocked["share_coarse"], blocked["delta"]) == (0.0, 0.0, 0.0)


def test_paired_share_summary_discordance_ci_and_d1_boundary():
    _, cs = _calibration_sampling()
    # d_i = [0, 1, 1, 1, -1]: delta = 0.4, sample var = (0.16 + 3*0.36 + 1.96)/4 = 0.8,
    # se = sqrt(0.8/5) = 0.4, CI = 0.4 +/- 1.96*0.4 = (-0.384, 1.184)
    rows = [
        (1.0, True, 1.0, True),      # both reuse (d = 0)
        (9.0, True, 1.0, True),      # coarse only (d = +1)
        (9.0, True, 1.0, True),      # coarse only (d = +1)
        (9.0, True, 1.0, True),      # coarse only (d = +1)
        (1.0, True, 9.0, True),      # mean_abs only (d = -1)
    ]
    s = cs.paired_share_summary(rows, 4.0, 4.0)
    assert s["n"] == 5
    assert s["share_mean_abs"] == 2 / 5 and s["share_coarse"] == 4 / 5
    assert s["delta"] == 2 / 5
    assert (s["discordant_coarse_only"], s["discordant_mean_only"]) == (3, 1)
    assert s["se"] == pytest.approx(0.4)
    assert (s["ci_low"], s["ci_high"]) == pytest.approx((-0.384, 1.184))
    assert s["ci_low"] == pytest.approx(s["delta"] - 1.96 * s["se"])
    assert s["ci_high"] == pytest.approx(s["delta"] + 1.96 * s["se"])

    # exact hand-computed four-row case: d = [1, 1, 1, -1]
    four = cs.paired_share_summary([
        (9.0, True, 1.0, True), (9.0, True, 1.0, True),
        (9.0, True, 1.0, True), (1.0, True, 9.0, True),
    ], 4.0, 4.0)
    assert four["delta"] == 0.5
    assert four["se"] == pytest.approx(0.5)
    assert four["ci_low"] == pytest.approx(-0.48)
    assert four["ci_high"] == pytest.approx(1.48)
    assert four["recommend_coarse"]

    # all-discordant in the negative direction rejects coarse
    mean_only = cs.paired_share_summary([(1.0, True, 9.0, True)] * 4, 4.0, 4.0)
    assert (mean_only["delta"], mean_only["se"], mean_only["discordant_mean_only"]) == (-1.0, 0.0, 4)
    assert not mean_only["recommend_coarse"]

    # D1 5pp boundary: 1/20 = 0.05 recommends coarse; 1/21 < 0.05 does not.
    # For n=20, var(d) = (20/19)*0.05*0.95 = 0.05, so se = sqrt(0.05/20) = 0.05 exactly.
    boundary = [(9.0, True, 1.0, True)] + [(1.0, True, 1.0, True)] * 19
    won = cs.paired_share_summary(boundary, 4.0, 4.0)
    assert won["delta"] == pytest.approx(0.05)
    assert won["se"] == pytest.approx(0.05)
    assert (won["ci_low"], won["ci_high"]) == pytest.approx((-0.048, 0.148))
    assert won["recommend_coarse"]
    lost = cs.paired_share_summary(boundary + [(1.0, True, 1.0, True)], 4.0, 4.0)
    assert lost["delta"] < 0.05 and not lost["recommend_coarse"]


# --- W3: streaming eligibility filter wired into the calibration driver -------------------------------------------

def _streaming_video():
    """A bare Render object with W3 sampling state, no torch and no render."""
    import types
    from types import SimpleNamespace

    np, cs = _calibration_sampling()
    stubbed = []
    for name in ("torch", "cv2"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            stubbed.append(name)
    try:
        rv = pytest.importorskip("backend.rve_backend.render_video")
        video = object.__new__(rv.Render)
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
        sys.modules.pop("backend.rve_backend.render_video", None)
    cfg = cs.CalibrationSamplingConfig()
    video._auto_statistic_dual = True
    video._calib_sampling_config = cfg
    video._calib_coverage = cs.CalibrationCoverage(cfg)
    video._calib_prev_luma = None
    video._calib_luma_fallbacks = 0
    video.temporalReuse = SimpleNamespace(last_scene_cut=False)
    return np, cs, video


def test_calibration_luma_to_numpy_scales_unit_range_and_rejects_garbage():
    np, _, video = _streaming_video()
    frame = np.linspace(0.0, 1.0, 64 * 64).reshape(1, 1, 64, 64)
    y = video._calib_luma_to_numpy(frame)
    assert y.shape == (64, 64)
    assert y.min() == pytest.approx(0.0) and y.max() == pytest.approx(255.0)
    # 8-bit luma is kept as-is; fake tensors with detach/float/cpu/numpy work too
    eight_bit = np.full((64, 64), 128.0)

    class _FakeTensor:
        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return eight_bit

    assert video._calib_luma_to_numpy(_FakeTensor()).tolist() == eight_bit.tolist()
    with pytest.raises(ValueError):
        video._calib_luma_to_numpy(np.zeros((1, 3, 64, 64)))
    with pytest.raises(ValueError):
        video._calib_luma_to_numpy(np.full((64, 64), np.nan))
    with pytest.raises(ValueError):
        video._calib_luma_to_numpy(["not", "a", "tensor"])


def test_streaming_filter_feeds_only_eligible_frames_to_tuner_and_updates_fade_reference():
    np, cs, video = _streaming_video()
    clean = _dark_detailed_scene(np)
    dark = np.zeros((64, 64))
    flat = np.full((64, 64), 128.0)
    titles = np.zeros((64, 64))
    titles[2:5, 4:19] = 210.0
    titles[7:10, 4:19] = 210.0
    fade = np.clip(clean * 1.5, 0.0, 255.0)
    tuner = AutoGateTuner(seed=5.0, min_pairs=4, auto_settle=False)
    admitted = []
    for label, frame in (("dark", dark), ("flat", flat), ("titles", titles),
                         ("clean", clean), ("fade", fade)):
        ok = video._calib_sample_frame(frame)
        assert ok is (label == "clean"), label
        if ok:
            admitted.append(frame)
            tuner.add(3.0, (0.2,))
    cov = video._calib_coverage
    assert (cov.accepted, cov.observed, cov.distinct_shots) == (1, 5, 1)
    reasons = cov.summary()["reason_counts"]
    assert set(reasons) == {"dark", "flat", "titles", "fade"}
    assert sum(reasons.values()) >= 4
    assert len(tuner._all) == cov.accepted == 1, "rejected frames never reach the tuner"
    # previous_y advances on rejected frames too: the fade is measured against `clean`, not `titles`
    assert np.array_equal(video._calib_prev_luma, fade)
    assert video._calib_sampling_config.max_observed == 64


# --- W4: bounded pre-scan planning, wide LR D1 share, V3 luma patience -------------------------------------------

def _prescan_video():
    """A bare Render object with W3/W4 sampling state, no torch and no render."""
    from types import SimpleNamespace

    _, _, video = _streaming_video()
    video.inputFile = __file__
    video.fps = 24.0
    video.totalOutputFrames = 1440          # 60 s of source
    video.temporalReuseMaxChain = 4
    video._calib_pre_scan_enabled = True
    video._calib_pre_scan = None
    video._calib_pre_scan_plan = None
    video._calib_pre_scan_tried = False
    video._calib_probe_extractor = None
    video._calib_model_seconds_per_frame = 0.23
    video._calib_lr_share_rows = []
    video._calib_rgb_acceptance_available = True
    video._calib_tuners = {
        "mean_abs": SimpleNamespace(chosen=4.0, chosen_chain=4),
        "coarse": SimpleNamespace(chosen=4.0, chosen_chain=4),
    }
    video._auto_candidates = {}
    video._calib_shared = []
    video._calib_sampling_summary = None
    video.upscaleOption = None
    video._profile = None
    return video


def test_w4_pre_scan_plan_respects_measured_budget_and_chain_depth():
    video = _prescan_video()
    plan, reason = video._plan_calibration_pre_scan()
    assert reason == "ok" and plan.enabled
    assert plan.burst_frames == 5            # max(5, max_chain 4 + 1)
    assert len(plan.bursts) == 4             # 24 model-frame cap; 2% of 331.2 s = 6.624 s
    assert plan.budget_s == pytest.approx(6.624, abs=1e-3)
    assert plan.model_seconds_per_frame == 0.23
    assert all(len(burst) == 5 for burst in plan.bursts)
    assert 0 <= min(plan.positions_s) and max(plan.positions_s) <= 60.0
    # deeper max_chain lengthens the burst so depth >= max_chain is certifiable
    video.temporalReuseMaxChain = 6
    deep_plan, reason = video._plan_calibration_pre_scan()
    assert reason == "ok" and deep_plan.burst_frames == 7
    assert all(len(burst) == 7 for burst in deep_plan.bursts)
    # measured engine time is used when no explicit override is set
    video._calib_model_seconds_per_frame = None
    from types import SimpleNamespace
    video.upscaleOption = SimpleNamespace(last_model_ms=310.0, last_inference_ms=0.0)
    assert video._calib_pre_scan_model_seconds_per_frame() == pytest.approx(0.31)
    measured_plan, reason = video._plan_calibration_pre_scan()
    assert reason == "ok" and measured_plan.model_seconds_per_frame == pytest.approx(0.31)


@pytest.mark.parametrize("setup,expected_reason", [
    (lambda v: setattr(v, "totalOutputFrames", 240), "short_clip"),
    (lambda v: setattr(v, "_calib_model_seconds_per_frame", 5.0), "budget"),
    (lambda v: setattr(v, "_calib_model_seconds_per_frame", None), "model_time_unavailable"),
    (lambda v: setattr(v, "_calib_pre_scan_enabled", False), "disabled"),
    (lambda v: setattr(v, "inputFile", "pipe:0"), "non_seekable_source"),
])
def test_w4_pre_scan_plan_disables_with_explicit_reason(setup, expected_reason):
    video = _prescan_video()
    setup(video)
    plan, reason = video._plan_calibration_pre_scan()
    assert reason == expected_reason
    assert plan is None
    assert video._pre_scan_info()["attempted"] is True


def test_w4_wide_lr_share_selects_coarse_only_when_confident():
    video = _prescan_video()
    discordant = (9.0, True, 1.0, True)
    tied = (1.0, True, 1.0, True)
    shared = [discordant] * 4 + [tied] * 12      # n=16, delta=0.25, ci_low~0.031 > 0

    video._calib_lr_share_rows = shared
    winner = video._apply_prescan_lr_share("mean_abs")
    share = video._pre_scan_info()["lr_share"]
    assert winner == "coarse"
    assert share["n"] == 16 and share["delta"] == pytest.approx(0.25)
    assert share["ci_low"] > 0 and share["ci_high"] > 0.05
    assert share["recommend_coarse"] is True and share["confident"] is True

    # tie / under the 5pp margin -> mean_abs
    video._calib_lr_share_rows = [tied] * 16
    assert video._apply_prescan_lr_share("coarse") == "mean_abs"
    assert video._pre_scan_info()["lr_share"]["delta"] == 0.0

    # insufficient rows -> mean_abs even with full discordance
    video._calib_lr_share_rows = [discordant] * 8
    assert video._apply_prescan_lr_share("coarse") == "mean_abs"
    assert video._pre_scan_info()["lr_share"]["confident"] is False

    # CI crossing zero (1 discordant of 16) -> uncertain -> mean_abs
    video._calib_lr_share_rows = [discordant] + [tied] * 15
    assert video._apply_prescan_lr_share("coarse") == "mean_abs"
    assert video._pre_scan_info()["lr_share"]["ci_low"] < 0

    # proxy-only / unavailable RGB acceptance never upgrades to coarse
    video._calib_rgb_acceptance_available = False
    video._calib_lr_share_rows = shared
    assert video._apply_prescan_lr_share("coarse") == "coarse"
    assert video._pre_scan_info()["lr_share"]["confident"] is False


def test_w4_extract_probe_bursts_fails_open_through_the_injectable_seam():
    video = _prescan_video()
    plan, _ = video._plan_calibration_pre_scan()
    assert video._extract_calibration_probe_bursts(plan) is None
    assert video._pre_scan_info()["reason"] == "not_attempted"   # caller sets the fallback reason

    def broken(plan):
        raise RuntimeError("seek failed")

    video._calib_probe_extractor = broken
    assert video._extract_calibration_probe_bursts(plan) is None
    # malformed bursts are rejected without touching calibration state
    video._calib_probe_extractor = lambda p: [{"indices": (1, 3), "lr": [1, 2], "hr": [1, 2]}]
    assert video._validate_calibration_probe_bursts(
        video._calib_probe_extractor(plan), plan) is None


def test_v3_persistent_unusable_luma_counts_observations_and_never_hangs():
    """Unusable luma fails open on eligibility but still spends bounded patience (V3 fix)."""
    _, _, video = _streaming_video()
    config = video._calib_sampling_config
    for _ in range(config.max_observed):
        assert video._calib_sample_frame(None) is None
    cov = video._calib_coverage
    assert cov.observed == config.max_observed
    assert cov.accepted == config.max_observed          # fail open
    assert cov.fallback_allowed() and not cov.exhausted()
    assert video._calib_prev_luma is None



def test_calibration_luma_clips_normalized_model_output_overshoot():
    """Real model output is 0..1 but fp16 can overshoot/dip; it must still land on 0..255."""
    np, _, video = _streaming_video()
    frame = np.linspace(-0.04, 1.06, 64 * 64).reshape(1, 1, 64, 64)
    y = video._calib_luma_to_numpy(frame)
    assert y.shape == (64, 64)
    assert y.min() == pytest.approx(0.0) and y.max() == pytest.approx(255.0)
    # an already-8-bit luma frame is untouched
    assert video._calib_luma_to_numpy(np.full((64, 64), 128.0)).tolist() == \
        np.full((64, 64), 128.0).tolist()


# --- W1: pure-numpy packed planar YUV -> stride-2 RGB8 decoder --------------------------------


def _w1_pack_solid_yuv(rgb, height, width, *, ten_bit=False, matrix="bt709"):
    """Forward limited-range planar packing for a solid colour (mirrors the int8 tail kernels)."""
    np = pytest.importorskip("numpy")
    luma = {
        "bt709": (0.2126, 0.7152, 0.0722),
        "bt601": (0.299, 0.587, 0.114),
        "bt2020": (0.2627, 0.6780, 0.0593),
    }
    r, g, b = (float(v) for v in rgb)
    kr, kg, kb = luma[matrix.lower()]
    y = kr * r + kg * g + kb * b
    cb = (b - y) * 0.5 / (1.0 - kb)
    cr = (r - y) * 0.5 / (1.0 - kr)
    if ten_bit:
        yq = int(np.floor(y * 876.0 + 64.0 + 0.5))
        uq = int(np.floor(cb * 896.0 + 512.0 + 0.5))
        vq = int(np.floor(cr * 896.0 + 512.0 + 0.5))
        yq, ymax = min(max(yq, 64), 940), 960
        uq = min(max(uq, 64), ymax)
        vq = min(max(vq, 64), ymax)
        dtype = np.uint16
    else:
        yq = int(np.floor(y * 219.0 + 16.0 + 0.5))
        uq = int(np.floor(cb * 224.0 + 128.0 + 0.5))
        vq = int(np.floor(cr * 224.0 + 128.0 + 0.5))
        yq = min(max(yq, 16), 235)
        uq = min(max(uq, 16), 240)
        vq = min(max(vq, 16), 240)
        dtype = np.uint8
    ch, cw = (height + 1) // 2, (width + 1) // 2
    return np.concatenate((
        np.full(height * width, yq, dtype),
        np.full(ch * cw, uq, dtype),
        np.full(ch * cw, vq, dtype),
    ))


@pytest.mark.parametrize("rgb", [
    (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.5, 0.5),
    (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    (0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0),
])
@pytest.mark.parametrize("ten_bit,matrix", [
    (False, "bt709"), (False, "bt601"), (False, "bt2020"),
    (True, "bt709"), (True, "bt601"), (True, "bt2020"),
])
def test_w1_packed_yuv_known_limited_range_colours_roundtrip(rgb, ten_bit, matrix):
    """Known limited-range YUV codes decode back to their RGB colour within +/-1 level."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    height, width = 4, 6
    payload = _w1_pack_solid_yuv(rgb, height, width, ten_bit=ten_bit, matrix=matrix)
    out = packed_yuv_to_rgb8(payload, height, width,
                             high_bitdepth=ten_bit, matrix=matrix)
    assert out.shape == (1, 3, height // 2, width // 2)
    assert out.dtype == np.uint8
    expected = np.array(rgb, dtype=np.float64) * 255.0
    assert np.abs(out.astype(np.float64) - expected[:, None, None]).max() <= 1.0


def test_w1_packed_yuv_uint8_uint16_and_sequence_paths_agree():
    """10-bit and 8-bit paths both work, and a Python int sequence matches a numpy array."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    rgb = (0.8, 0.35, 0.15)
    height, width = 4, 4
    eight = _w1_pack_solid_yuv(rgb, height, width)
    ten = _w1_pack_solid_yuv(rgb, height, width, ten_bit=True)
    out8 = packed_yuv_to_rgb8(eight, height, width)
    out10 = packed_yuv_to_rgb8(ten, height, width, high_bitdepth=True)
    assert np.abs(out8.astype(np.int16) - out10.astype(np.int16)).max() <= 2
    assert np.array_equal(out8, packed_yuv_to_rgb8(eight.tolist(), height, width))
    assert np.array_equal(out10, packed_yuv_to_rgb8(
        ten.tolist(), height, width, high_bitdepth=True))


def test_w1_packed_yuv_bt709_vs_bt2020_differ_on_saturated_colour():
    """Decoding a BT.2020 payload with the BT.709 matrix shifts a saturated red's green."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    height, width = 4, 4
    payload = _w1_pack_solid_yuv((1.0, 0.0, 0.0), height, width,
                                 ten_bit=True, matrix="bt2020")
    correct = packed_yuv_to_rgb8(payload, height, width,
                                 high_bitdepth=True, matrix="bt.2020")
    wrong = packed_yuv_to_rgb8(payload, height, width,
                               high_bitdepth=True, matrix="bt709")
    assert np.abs(correct.astype(np.int16) - np.array([255, 0, 0])[:, None, None]).max() <= 1
    assert int(np.abs(wrong[0, 1] - correct[0, 1]).max()) >= 5


@pytest.mark.parametrize("ten_bit", [False, True])
@pytest.mark.parametrize("canonical,alias", [
    ("bt709", "BT.709"),
    ("bt601", "smpte170m"),
    ("bt601", "bt470bg"),
    ("bt601", "BT.601"),
    ("bt2020", "bt2020nc"),
    ("bt2020", "bt2020c"),
    ("bt2020", "BT.2020-NC"),
])
def test_w1_packed_yuv_matrix_aliases_decode_identically_to_canonical(ten_bit, canonical, alias):
    """Every supported H.273 spelling resolves to the same coefficients for 8- and 10-bit."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    height, width = 4, 6
    payload = _w1_pack_solid_yuv((1.0, 0.0, 0.0), height, width,
                                 ten_bit=ten_bit, matrix=canonical)
    canonical_out = packed_yuv_to_rgb8(payload, height, width,
                                       high_bitdepth=ten_bit, matrix=canonical)
    alias_out = packed_yuv_to_rgb8(payload, height, width,
                                   high_bitdepth=ten_bit, matrix=alias)
    assert np.array_equal(alias_out, canonical_out)


@pytest.mark.parametrize("ten_bit", [False, True])
def test_w1_packed_yuv_bt601_bt2020_bt709_are_distinct_on_saturated_colour(ten_bit):
    """The three matrices are genuinely distinct in both bit depths (a stale table would collapse them)."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    height, width = 4, 4
    payload = _w1_pack_solid_yuv((1.0, 0.0, 0.0), height, width,
                                 ten_bit=ten_bit, matrix="bt601")
    dec601 = packed_yuv_to_rgb8(payload, height, width, high_bitdepth=ten_bit, matrix="bt601")
    dec709 = packed_yuv_to_rgb8(payload, height, width, high_bitdepth=ten_bit, matrix="bt709")
    dec2020 = packed_yuv_to_rgb8(payload, height, width, high_bitdepth=ten_bit, matrix="bt2020")
    green601 = int(dec601[0, 1, 0, 0])
    assert abs(green601 - int(dec709[0, 1, 0, 0])) >= 3
    assert abs(green601 - int(dec2020[0, 1, 0, 0])) >= 3


@pytest.mark.parametrize("height,width", [(5, 7), (1, 1), (3, 3), (7, 5)])
def test_w1_packed_yuv_odd_geometry_grid_shape_and_stride_two_sampling(height, width):
    """Odd sizes use ceil(h/2) x ceil(w/2) and Y is sampled at even rows/columns."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    ch, cw = (height + 1) // 2, (width + 1) // 2
    y = np.arange(height * width, dtype=np.uint8) % 192 + 32
    u = np.full(ch * cw, 128, dtype=np.uint8)
    v = np.full(ch * cw, 128, dtype=np.uint8)
    payload = np.concatenate((y, u, v))
    out = packed_yuv_to_rgb8(payload, height, width)
    assert out.shape == (1, 3, ch, cw)
    assert out.dtype == np.uint8
    # Neutral chroma: all three channels equal the expanded Y at the even grid points.
    expected_y = np.rint(np.clip((y.reshape(height, width)[::2, ::2].astype(np.float64) - 16.0)
                                 / 219.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    assert np.array_equal(out[0, 0], expected_y)
    assert np.array_equal(out[0, 1], expected_y)
    assert np.array_equal(out[0, 2], expected_y)


@pytest.mark.parametrize("kwargs,length,dtype_name", [
    ({"height": 0, "width": 4}, 12, "uint8"),
    ({"height": 4, "width": -1}, 10, "uint8"),
    ({"height": 4, "width": 4, "stride": 0}, 24, "uint8"),
    ({"height": 4, "width": 4, "stride": -2}, 24, "uint8"),
    ({"height": 4, "width": 4, "stride": 1}, 24, "uint8"),
    ({"height": 4, "width": 4, "stride": 3}, 24, "uint8"),
    ({"height": 4, "width": 4}, 23, "uint8"),
    ({"height": 4, "width": 4, "high_bitdepth": True}, 24, "uint8"),
    ({"height": 4, "width": 4, "high_bitdepth": False}, 24, "uint16"),
    ({"height": 4, "width": 4, "high_bitdepth": "yes"}, 24, "uint8"),
    ({"height": 4, "width": 4, "matrix": "darwin"}, 24, "uint8"),
    ({"height": 4, "width": 4, "matrix": "smpte240m"}, 24, "uint8"),
    ({"height": 4, "width": 4, "matrix": "rgb"}, 24, "uint8"),
    ({"height": 4, "width": 4, "matrix": "unknown"}, 24, "uint8"),
    ({"height": 4, "width": 4, "matrix": None}, 24, "uint8"),
    ({"height": 4, "width": 4, "matrix": 709}, 24, "uint8"),
    ({"height": 4, "width": 4, "high_bitdepth": True, "matrix": "ictcp"}, 24, "uint16"),
    ({"height": 4, "width": 4, "high_bitdepth": True, "matrix": "unspecified"}, 24, "uint16"),
])
def test_w1_packed_yuv_rejects_malformed_inputs(kwargs, length, dtype_name):
    """Bad dimensions, stride, length, bit depth and matrix all raise ValueError."""
    pytest.importorskip("numpy")
    import numpy as np
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    payload = np.zeros(length, dtype=dtype_name)
    with pytest.raises(ValueError):
        packed_yuv_to_rgb8(payload, **kwargs)


def test_w1_packed_yuv_rejects_bad_dtype_and_shape():
    """Float, bool, 2-D, empty and out-of-range sequences are rejected."""
    pytest.importorskip("numpy")
    import numpy as np
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    for bad in (
        np.zeros(24, dtype=np.float32),
        np.zeros(24, dtype=np.bool_),
        np.zeros((24, 1), dtype=np.uint8),
        np.zeros(0, dtype=np.uint8),
        [300] * 24,
        [-1] * 24,
        [1.5] * 24,
    ):
        with pytest.raises(ValueError):
            packed_yuv_to_rgb8(bad, 4, 4)


def test_w1_packed_yuv_does_not_mutate_input():
    """Decoding only reads the payload."""
    np = pytest.importorskip("numpy")
    from backend.rve_backend.utils.CalibrationYuv import packed_yuv_to_rgb8

    payload = _w1_pack_solid_yuv((0.7, 0.2, 0.4), 4, 6, ten_bit=True)
    snapshot = payload.copy()
    packed_yuv_to_rgb8(payload, 4, 6, high_bitdepth=True)
    assert np.array_equal(payload, snapshot)


# --- first-run pre-scan worker benchmark: cache identity and tie-breaking ------------------------------------------

def _prescan_module():
    """Load the pure benchmark helpers without requiring torch/cv2 in this interpreter."""
    import types
    stubbed = []
    for name in ("torch", "cv2"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            stubbed.append(name)
    try:
        import backend.rve_backend.render_video as rvb
        return rvb
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)


def test_prescan_worker_cache_identity_tracks_topology_and_config(tmp_path):
    """The cache key follows CPU/platform/config and the resolved state dir; same input is stable."""
    rvb = _prescan_module()
    state_file = tmp_path / "state" / rvb.GPU_PROFILE_FILENAME
    path = rvb._prescan_worker_cache_path(str(state_file))
    assert path == str(tmp_path / "state" / rvb._CALIB_PRESCAN_BENCHMARK_FILENAME)
    topo = {"version": rvb._CALIB_PRESCAN_BENCHMARK_VERSION,
            "platform": "linux", "os": "posix", "machine": "x86_64",
            "logical_cpus": 8, "affinity_cpus": 8,
            "batch": rvb._CALIB_PRESCAN_LR_SCAN_BATCH,
            "batches": rvb._CALIB_PRESCAN_LR_SCAN_BATCHES,
            "candidates": list(rvb._CALIB_PRESCAN_WORKER_CANDIDATES),
            "default": rvb._CALIB_PRESCAN_LR_SCAN_WORKERS}
    assert rvb._prescan_worker_topology_key(topo) == rvb._prescan_worker_topology_key(dict(topo))
    assert rvb._write_prescan_worker_cache(4, path, topo) is True
    assert rvb._read_prescan_worker_cache(path, topo) == 4
    assert rvb._read_prescan_worker_cache(path, {**topo, "logical_cpus": 4}) is None
    assert rvb._read_prescan_worker_cache(path, {**topo, "batch": topo["batch"] + 1}) is None
    assert rvb._resolve_prescan_worker_count(
        probe=lambda _w: 4, topology=topo, state_path=str(state_file)) == 4


def test_prescan_worker_benchmark_ties_prefer_the_default_worker_count():
    """Equal probe timings keep the shipped default (3), not the smallest candidate."""
    rvb = _prescan_module()
    now = [0.0]

    def clock():
        value = now[0]
        now[0] += 0.001
        return value

    winner, timings = rvb._benchmark_prescan_workers(
        lambda workers: 0.25, clock=clock)
    assert len(timings) == len(rvb._CALIB_PRESCAN_WORKER_CANDIDATES)
    assert winner == rvb._CALIB_PRESCAN_LR_SCAN_WORKERS
    winner2, _ = rvb._benchmark_prescan_workers(
        lambda workers: {1: 0.9, 2: 0.39, 3: 0.40, 4: 0.8}[workers], clock=clock)
    assert winner2 == 2
