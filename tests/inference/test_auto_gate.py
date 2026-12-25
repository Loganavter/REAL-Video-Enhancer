"""Tests for AutoGateTuner: the threshold is chosen from measured (LR, HR) pairs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The repo root and `backend/` are on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.src.*` does not build its own path any more.

from src.utils import TemporalReuse
from src.utils.TemporalReuse import AutoGateTuner  # noqa: E402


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
