"""Tests for ``backend/src/utils/TemporalReuse.py`` - the reference-frame gate.

Three layers, because the cell that has to verify this ships without torch (the bundled
interpreter lives outside the worker jail):

* **decision** - no torch, no numpy: ``scaled_block``, ``block_grid``, ``luma_weights`` and
  ``decide_reference`` (chain limit semantics, scene cut, "no reference yet");
* **numpy** - the real state machine (``ReferenceFrameGate.observe``: last-kept-frame
  reference, chain counter, scene cut, pixel veto, counters) driven with numpy block grids
  and luma computed the way the torch path computes them (integral-image block means with
  ``ceil`` semantics, matching ``F.avg_pool2d(..., ceil_mode=True)``). This is where the
  reuse rates, the "max over block means" property and the threshold calibration are
  measured;
* **torch** - the real class end to end (``luma``/``blocks``/``is_duplicate``): the pooling
  is cross-checked against the numpy reference implementation above, fp16 input, device
  locality and the 1080p cost. Skipped when torch is not installed
  (``pytest.importorskip``).

Levels are 8-bit luma levels (0..255) throughout, the unit the thresholds use; frames are
``(H, W, 3)`` in [0, 1] like the renderer hands them over.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from src.utils import TemporalReuse as TR  # noqa: E402

BLOCK = 32                      # the block side the statistic is defined at 1080p
LEVEL = 1.0 / 255.0             # one 8-bit luma level, in [0, 1] frame units


# --------------------------------------------------------------------------------------
# numpy reference implementation of the statistic (test-side framing)
# --------------------------------------------------------------------------------------
def np_luma(frame):
    """3-tap weighted luma in [0, 1] - mirrors ``ReferenceFrameGate.luma``."""
    np = pytest.importorskip("numpy")
    weights = np.array(TR.luma_weights((1, 2, 1)), dtype=np.float64)
    return np.asarray(frame, dtype=np.float64) @ weights


def np_blocks(frame, block: int = BLOCK):
    """``(H, W, 3)`` in [0, 1] -> ``(1, 1, ceil(H/b), ceil(W/b))`` in 8-bit levels.

    Integral-image block means with ``ceil`` clipping: the tail block averages only the
    pixels that exist, exactly like ``F.avg_pool2d(x, block, ceil_mode=True)``.
    """
    np = pytest.importorskip("numpy")
    luma = np_luma(frame)
    height, width = luma.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral[1:, 1:] = luma.cumsum(axis=0).cumsum(axis=1)
    y0 = np.arange(0, height, block)
    y1 = np.minimum(y0 + block, height)
    x0 = np.arange(0, width, block)
    x1 = np.minimum(x0 + block, width)
    total = (integral[np.ix_(y1, x1)] - integral[np.ix_(y0, x1)]
             - integral[np.ix_(y1, x0)] + integral[np.ix_(y0, x0)])
    count = np.outer(y1 - y0, x1 - x0)
    return (total / count * 255.0)[None, None]


def np_luma_batch(frame):
    """``(1, 1, H, W)`` luma in [0, 1] - the array ``observe(luma=...)`` expects."""
    np = pytest.importorskip("numpy")
    return np_luma(frame)[None, None]


def feed(gate, frame, block: int = BLOCK):
    """One ``is_duplicate`` step, numpy-side: the same two inputs the class feeds itself."""
    return gate.observe(np_blocks(frame, block), np_luma_batch(frame))


def np_frame(value: float, height: int = 128, width: int = 128):
    """Flat cel at ``value`` (0..1) as an ``(H, W, 3)`` frame."""
    np = pytest.importorskip("numpy")
    return np.full((height, width, 3), float(value), dtype=np.float64)


def np_cel(seed: int, height: int = 128, width: int = 128, grain: float = 0.0):
    """A deterministic "drawn cel": low-frequency content plus optional per-pixel grain."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    base = 0.25 + 0.5 * (0.6 * ys + 0.4 * xs) + 0.05 * np.sin(6.0 * xs + seed)
    frame = np.stack([base, base, base], axis=-1)
    if grain:
        frame = frame + grain * LEVEL * rng.integers(-1, 2, size=frame.shape)
    return np.clip(frame, 0.0, 1.0)


def strict_gate(**kwargs):
    """A gate pinned to the 32 px block the statistic is defined at (small test frames)."""
    kwargs.setdefault("block", BLOCK)
    kwargs.setdefault("pixel_veto", None)
    return TR.ReferenceFrameGate(**kwargs)


# --------------------------------------------------------------------------------------
# decision layer (pure python)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("height,block", [
    (1080, 32),      # the calibration reference
    (2160, 64),      # 4K: the block doubles
    (720, 21),
    (480, 14),
    (8, 2),          # floor: never smaller than 2 px
    (1, 2),
])
def test_scaled_block_tracks_the_frame_height(height, block):
    assert TR.scaled_block(height) == block


@pytest.mark.parametrize("height,width,block,expected", [
    (1080, 1440, 32, (34, 45)),   # the production case: 1080 = 33*32 + 24, 1440 = 45*32
    (64, 96, 32, (2, 3)),
    (32, 32, 32, (1, 1)),
    (37, 53, 32, (2, 2)),         # both axes partial, smaller than 2 blocks
    (1, 1, 32, (1, 1)),
])
def test_block_grid_rounds_up(height, width, block, expected):
    assert TR.block_grid(height, width, block) == expected


def test_block_grid_rejects_degenerate_input():
    with pytest.raises(ValueError):
        TR.block_grid(0, 10, 32)
    with pytest.raises(ValueError):
        TR.block_grid(10, 10, 0)


def test_luma_weights_are_normalized():
    assert TR.luma_weights((1, 2, 1)) == pytest.approx((0.25, 0.5, 0.25))
    assert TR.luma_weights((0.299, 0.587, 0.114)) == pytest.approx(
        (0.299, 0.587, 0.114), abs=1e-12)
    assert sum(TR.luma_weights((3, 5, 2))) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        TR.luma_weights((0, 0, 0))


@pytest.mark.parametrize("delta,chain,max_chain,cut,expected", [
    (0.0, 0, 0, False, True),      # identical frame, unbounded chain
    (4.9, 500, 0, False, True),    # max_chain=0 never caps the chain
    (4.9, 0, 4, False, True),
    (4.9, 3, 4, False, True),
    (4.9, 4, 4, False, False),     # chain reached the cap -> must render
    (5.1, 0, 0, False, False),     # moved more than the threshold
    (0.0, 0, 0, True, False),      # scene cut always forces a render
    (float("inf"), 0, 0, False, False),   # no reference yet
])
def test_decide_reference(delta, chain, max_chain, cut, expected):
    assert TR.decide_reference(delta, chain, 5.0, max_chain, cut) is expected


# --------------------------------------------------------------------------------------
# numpy layer: the state machine
# --------------------------------------------------------------------------------------
def test_defaults_match_the_anime_scripter_calibration():
    gate = TR.ReferenceFrameGate()
    assert gate.block is None                       # None = scaled per frame
    assert gate.block_for(1080) == 32
    assert gate.block_for(2160) == 64
    assert (gate.threshold, gate.max_chain, gate.pixel_veto) == (5.0, 4, 40.0)
    assert gate.luma_taps == (1.0, 2.0, 1.0)
    assert gate.scene_threshold == 32.0


def test_constructor_validates():
    with pytest.raises(ValueError):
        TR.ReferenceFrameGate(block=0)
    with pytest.raises(ValueError):
        TR.ReferenceFrameGate(max_chain=-1)
    with pytest.raises(ValueError):
        TR.ReferenceFrameGate(pixel_veto=-1.0)
    TR.ReferenceFrameGate(pixel_veto=None)          # veto off is legal


def test_first_frame_is_never_a_duplicate():
    gate = strict_gate()
    assert gate.can_reuse is False
    assert feed(gate, np_frame(0.5)) is False
    assert gate.can_reuse is True
    assert (gate.processed, gate.reused, gate.chain) == (1, 0, 0)


def test_held_cel_reuses_against_the_reference_unbounded():
    """30 frames: one cel change, then 29 identical ones -> 29 reuses with max_chain=0."""
    gate = strict_gate(max_chain=0)
    cel = np_cel(seed=1)
    decisions = [feed(gate, cel) for _ in range(30)]

    assert decisions[0] is False
    assert all(decisions[1:])
    assert gate.reused == 29
    assert gate.processed == 30
    assert gate.reused / gate.processed == pytest.approx(29 / 30)


def test_held_cel_chain_cap_limits_each_run_to_two():
    """Same 30 frames with max_chain=2: at most 2 consecutive reuses, 20 reuses in total."""
    gate = strict_gate(max_chain=2)
    cel = np_cel(seed=2)
    decisions = [feed(gate, cel) for _ in range(30)]

    assert decisions[0] is False
    assert gate.reused == 20
    longest = current = 0
    for flag in decisions:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    assert longest == 2


def test_reference_is_the_last_kept_frame_not_the_previous_one():
    """A 0.1-level-per-frame drift stays reusable against the kept frame for 3 frames.

    Compared with the *previous* frame every step would be 0.1 levels and stay a duplicate
    forever; against the kept frame the delta grows until the threshold is reached and the
    reference is refreshed. That is the property which lets a held cel be reused
    indefinitely while a fade is still caught.
    """
    gate = strict_gate(max_chain=0, threshold=0.35)
    deltas = []
    decisions = []
    reference = None                            # the test tracks what was kept, too
    for index in range(10):
        frame = np_frame(0.4 + index * 0.1 * LEVEL)
        blocks = np_blocks(frame)
        deltas.append(float("inf") if reference is None
                      else float(abs(blocks - reference).max()))
        reuse = feed(gate, frame)
        decisions.append(reuse)
        if not reuse:
            reference = blocks

    assert decisions == [False, True, True, True, False, True, True, True, False, True]
    assert deltas[0] == float("inf")            # nothing to compare against yet
    assert deltas[1:] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4, 0.1],
                                       abs=0.002)
    assert gate.reused == 7


def test_one_level_fade_is_capped_by_the_chain_at_the_default_threshold():
    """1 level/frame at the steered defaults (threshold 5, max_chain 4).

    The two limits answer different questions: the block statistic alone lets the fade drift
    until it exceeds 5.0 levels, the chain cap stops it at 4. With ``max_chain=0`` the fade is
    re-rendered only once it has drifted past the threshold - which is why the production
    default carries a chain cap. (The exact boundary is float-sensitive: a level is 1/255 of
    a frame unit, so a 5-level delta lands a few ULP either side of 5.0.)
    """
    levels = [100.0 + index for index in range(30)]
    frames = [np_frame(level * LEVEL) for level in levels]

    def run(gate):
        kept_level = 0.0
        worst_drift = 0.0
        decisions = []
        for level, frame in zip(levels, frames):
            reuse = feed(gate, frame)
            decisions.append(reuse)
            if reuse:
                worst_drift = max(worst_drift, level - kept_level)
            else:
                kept_level = level
        return worst_drift, decisions

    capped_drift, decisions = run(strict_gate(max_chain=4))      # threshold 5.0, the default
    assert decisions.count(True) == 24                           # 29 candidates, 4 of every 5
    assert capped_drift <= 4.0                                   # bounded by max_chain
    longest = current = 0
    for flag in decisions:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    assert longest == 4                                          # the chain, not the threshold

    unbounded_drift, unbounded = run(strict_gate(max_chain=0))
    print(f"\n1 level/frame fade: chain-capped drift {capped_drift:.0f} levels, "
          f"threshold-only drift {unbounded_drift:.0f} levels")
    assert unbounded.count(True) == 24                           # the threshold, not the chain
    assert unbounded_drift >= 4.0                                # reaches the chain's bound...
    assert unbounded_drift <= 6.0                                # ...and is stopped by 5.0


def test_block_statistic_catches_motion_a_global_mean_hides():
    """One changed 32 px block in a 512x512 frame: 40 levels locally, ~0.16 globally."""
    gate = strict_gate()
    base = np_frame(0.5, height=512, width=512)
    assert feed(gate, base) is False

    changed = base.copy()
    changed[64:96, 160:192] += 40.0 * LEVEL     # exactly one 32x32 block
    assert np_blocks(changed).shape == np_blocks(base).shape

    global_before = float(np_luma(base).mean() * 255.0)
    global_after = float(np_luma(changed).mean() * 255.0)
    assert abs(global_after - global_before) < 0.35            # a global mean would skip it
    assert float(abs(np_blocks(changed) - np_blocks(base)).max()) == pytest.approx(
        40.0, abs=0.05)                                        # the block max does not

    assert feed(gate, changed) is False
    assert gate.reused == 0


def test_moved_rectangle_is_caught_by_the_block_statistic():
    """A 40x40 px rectangle moving across a 1080p-sized cel (the steered acceptance case)."""
    np = pytest.importorskip("numpy")
    gate = TR.ReferenceFrameGate()                     # defaults: 32 px blocks at 1080p
    base = np_cel(seed=21, height=1080, width=960)

    before = base.copy()
    before[400:440, 200:240] += 40.0 * LEVEL
    after = base.copy()
    after[400:440, 600:640] += 40.0 * LEVEL

    assert feed(gate, before, block=gate.block_for(1080)) is False
    delta = float(abs(np_blocks(after, block=32) - np_blocks(before, block=32)).max())
    assert delta > gate.threshold                      # caught by the block mean alone
    assert feed(gate, after, block=gate.block_for(1080)) is False
    assert gate.reused == 0
    assert gate.vetoes == 0                            # the block statistic did the work


def test_pixel_veto_rescues_a_mouth_flap():
    """A 6x6 px flapping patch: 2 levels for the block mean, 60 for the pixel veto.

    This is the case the block mean dilutes - a mouth flap, a blink, a small effect - and the
    reason TheAnimeScripter re-checks would-be drops with a full-resolution max.
    """
    np = pytest.importorskip("numpy")
    mouth_open = np_frame(0.5, height=256, width=256)
    mouth_closed = mouth_open.copy()
    mouth_closed[100:106, 100:106] += 60.0 * LEVEL     # 36 px inside one 32 px block

    delta = float(abs(np_blocks(mouth_closed) - np_blocks(mouth_open)).max())
    assert delta <= TR.REFERENCE_THRESHOLD             # the block mean alone would skip it
    assert delta == pytest.approx(60.0 * 36.0 / 1024.0, abs=0.05)   # 36 px in a 32x32 block

    vetoed = strict_gate(pixel_veto=40.0)
    assert feed(vetoed, mouth_open) is False
    assert feed(vetoed, mouth_closed) is False         # rescued by the veto
    assert vetoed.vetoes == 1
    assert vetoed.reused == 0

    blind = strict_gate(pixel_veto=None)               # veto off: the flap is swallowed
    assert feed(blind, mouth_open) is False
    assert feed(blind, mouth_closed) is True
    assert blind.vetoes == 0


def test_full_frame_change_is_caught():
    gate = strict_gate()
    assert feed(gate, np_frame(0.5)) is False
    assert feed(gate, np_frame(0.5 + 6 * LEVEL)) is False       # +6 levels
    assert gate.reused == 0


def test_dither_and_grain_do_not_trip_the_statistic():
    """The statistic is the max over BLOCK means: +-2 levels of per-pixel grain averages out.

    This is the reason for pooling instead of taking a per-pixel max: encoded video never
    has bit-identical frames, and a per-pixel statistic would call every frame different.
    """
    gate = strict_gate(max_chain=0, threshold=0.35, pixel_veto=None)
    cel = np_cel(seed=3)
    noisy = np_cel(seed=3, grain=2.0)           # same drawing, different dither pattern

    assert float(abs(np_blocks(noisy) - np_blocks(cel)).max()) < 0.35
    assert feed(gate, cel) is False
    assert feed(gate, noisy) is True


def test_scene_cut_resets_even_when_the_block_delta_is_small():
    """A 40-level global jump: 40 < threshold 100, but the cut rule (32 levels) fires."""
    gate = strict_gate(threshold=100.0, max_chain=0)
    assert feed(gate, np_frame(20 * LEVEL)) is False
    assert feed(gate, np_frame(30 * LEVEL)) is True            # 10 levels: no cut
    assert gate.chain == 1
    assert gate.scene_cuts == 0

    assert feed(gate, np_frame(70 * LEVEL)) is False           # +40 -> cut
    assert gate.scene_cuts == 1
    assert gate.chain == 0
    assert gate.reused == 1


def test_reset_forgets_the_reference_and_keeps_counters():
    gate = strict_gate()
    cel = np_cel(seed=4)
    feed(gate, cel)
    assert feed(gate, cel) is True
    gate.reset()

    assert gate.can_reuse is False
    assert gate.chain == 0
    assert gate.resets == 1
    assert gate.reused == 1
    assert feed(gate, cel) is False


def test_resolution_change_is_treated_as_a_cut():
    gate = strict_gate()
    assert feed(gate, np_frame(0.5, height=64, width=64)) is False
    assert feed(gate, np_frame(0.5, height=96, width=96)) is False
    assert gate.scene_cuts == 1


@pytest.mark.parametrize("height,width", [(37, 53), (75, 101), (63, 64), (1080, 1440)])
def test_odd_sizes(height, width):
    """Odd frames work, and a change confined to the partial tail block is still caught."""
    gate = strict_gate()
    base = np_frame(0.5, height=height, width=width)
    assert feed(gate, base) is False
    assert feed(gate, base) is True

    blocks = np_blocks(base)
    assert blocks.shape == (1, 1, *TR.block_grid(height, width, BLOCK))

    changed = base.copy()
    changed[-BLOCK:, -BLOCK:, :] += 60.0 * LEVEL    # the last (partial) block, all of it
    assert feed(gate, changed) is False


def test_skip_rate_on_a_synthetic_anime_sequence():
    """3 cels, each held for 10 frames: one change followed by 9 holds.

    30 frames total, 3 renders, 27 reuses => 90% reuse with max_chain=0. The default gate
    (max_chain=4) copies 4 of the 9 holds per cel (R R R R M R R R R M) => 8 per cel, 24
    overall (80%): the cap costs a fifth of the reuse but bounds both the freeze and any
    drift the reference can accumulate.
    """
    unbounded = strict_gate(max_chain=0)
    capped = strict_gate(max_chain=4)                    # the steered default
    reuses = capped_reuses = 0
    for cel_index in range(3):
        cel = np_cel(seed=100 + cel_index)
        for _hold in range(10):
            reuses += bool(feed(unbounded, cel))
            capped_reuses += bool(feed(capped, cel))

    assert reuses == 27
    assert reuses / 30 == pytest.approx(0.9)
    assert capped_reuses == 24
    assert capped_reuses / 30 == pytest.approx(0.8)


def test_threshold_calibration_keeps_more_of_a_noisy_cel_at_5_than_at_0_35():
    """Reuse rate on three synthetic sequences at the steered threshold vs the old one.

    Both gates carry the production pixel veto and ``max_chain=0``, so only the threshold
    differs. The numbers are printed for DONE.md: the supervisor compares them against the
    60-80% keepage measured on real anime.
    """
    def rate(threshold, frames):
        """Fresh gate per sequence: a reference left over from the previous one would hide
        exactly the difference being measured."""
        gate = strict_gate(threshold=threshold, max_chain=0, pixel_veto=40.0)
        return sum(bool(feed(gate, frame)) for frame in frames) / (len(frames) - 1)

    np = pytest.importorskip("numpy")
    base = np_cel(seed=31)
    rng = np.random.default_rng(99)
    noisy_cel = [np.clip(base + 5.0 * LEVEL * rng.integers(-1, 2, size=base.shape), 0.0, 1.0)
                 for _ in range(20)]                                  # one cel, grain +-5
    fade = [np_frame((100.0 + index) * LEVEL) for index in range(20)]

    # line-art-like texture, panned 2 px per frame: block means are nearly shift invariant,
    # the per-pixel max is not - this is what the pixel veto is for.
    ys = np.linspace(0.0, 1.0, 128)[:, None]
    xs = np.linspace(0.0, 1.0, 128)[None, :]
    ink = 0.35 + 0.4 * ((np.sin(38.0 * xs) * np.cos(34.0 * ys)) > 0.2)
    ink = np.stack([ink, ink, ink], axis=-1)
    pan = [np.roll(ink, shift=2 * index, axis=1) for index in range(20)]

    # the price of a looser threshold: a 5x5 px, 20-level patch (a mouth line) sitting in the
    # cel. It is a real change (0.49 block-mean levels, under the 40-level pixel veto), so at
    # 5.0 it is dropped - this is the shape of TheAnimeScripter's 2.0-2.2% dropped changes.
    flap = []
    for index in range(20):
        frame = base.copy()
        if index % 2:
            frame[40:45, 40:45] += 20.0 * LEVEL   # 25 px inside one 32 px block
        flap.append(frame)

    rates = {
        "held cel, grain +-5": (rate(0.35, noisy_cel), rate(5.0, noisy_cel)),
        "held cel + 5x5 20L flap": (rate(0.35, flap), rate(5.0, flap)),
        "1 level/frame fade": (rate(0.35, fade), rate(5.0, fade)),
        "2 px/frame pan": (rate(0.35, pan), rate(5.0, pan)),
    }
    print("\nreuse rate at threshold 0.35 vs 5.0 (max_chain=0, pixel veto 40):")
    for name, (strict, loose) in rates.items():
        print(f"  {name:24s} {strict * 100:5.1f}% -> {loose * 100:5.1f}%")

    for strict, loose in rates.values():
        assert loose >= strict                # never stricter at the looser threshold
    assert rates["held cel, grain +-5"][1] == pytest.approx(1.0)   # 5.0 keeps the whole cel
    assert rates["2 px/frame pan"][1] == pytest.approx(0.0)        # the veto keeps the pan out
    assert rates["held cel + 5x5 20L flap"][0] < 0.10             # 0.35 catches the flap
    assert rates["held cel + 5x5 20L flap"][1] == pytest.approx(1.0)   # 5.0 drops it


# --------------------------------------------------------------------------------------
# torch layer: the real class (skipped where torch is not installed)
# --------------------------------------------------------------------------------------
def _torch():
    return pytest.importorskip("torch")


@pytest.mark.parametrize("height,width", [(64, 96), (75, 101), (32, 32), (1080, 1440)])
def test_torch_blocks_match_the_numpy_reference(height, width):
    torch = _torch()
    np = pytest.importorskip("numpy")
    frame = np_cel(seed=11, height=height, width=width)

    tensor = torch.from_numpy(frame.transpose(2, 0, 1)[None].astype(np.float32))
    gate = strict_gate(block=BLOCK)
    blocks = gate.blocks(tensor)

    assert tuple(blocks.shape) == (1, 1, *TR.block_grid(height, width, BLOCK))
    assert blocks.device == tensor.device      # no hidden .cpu() in the pooling
    np.testing.assert_allclose(blocks.cpu().numpy(), np_blocks(frame), atol=1e-3)


def test_torch_luma_is_weighted_and_full_resolution():
    torch = _torch()
    np = pytest.importorskip("numpy")
    frame = np_cel(seed=14, height=48, width=64)
    frame[..., 0] = np.clip(frame[..., 0] + 0.10, 0.0, 1.0)   # channels differ, weights matter
    frame[..., 2] = np.clip(frame[..., 2] - 0.07, 0.0, 1.0)
    tensor = torch.from_numpy(frame.transpose(2, 0, 1)[None].astype(np.float32))

    luma = TR.ReferenceFrameGate().luma(tensor)
    assert tuple(luma.shape) == (1, 1, 48, 64)
    assert luma.dtype == torch.float32
    np.testing.assert_allclose(luma.cpu().numpy()[0, 0], np_luma(frame), atol=1e-5)


def test_torch_held_cel_counts_match_the_numpy_layer():
    torch = _torch()
    np = pytest.importorskip("numpy")
    frame = np_cel(seed=12, height=128, width=128)
    tensor = torch.from_numpy(frame.transpose(2, 0, 1)[None].astype(np.float32))

    gate = TR.ReferenceFrameGate(block=BLOCK, max_chain=0, pixel_veto=None)
    assert [gate.is_duplicate(tensor) for _ in range(30)].count(True) == 29

    capped = TR.ReferenceFrameGate(block=BLOCK, max_chain=2, pixel_veto=None)
    assert [capped.is_duplicate(tensor) for _ in range(30)].count(True) == 20


def test_torch_pixel_veto_rescues_a_blink_with_defaults():
    """End to end with the production defaults: 6x6 px patch, 60 levels, 4K-height blocks."""
    torch = _torch()
    np = pytest.importorskip("numpy")
    frame = np_frame(0.5, height=256, width=256)
    tensor = torch.from_numpy(frame.transpose(2, 0, 1)[None].astype(np.float32))
    moved = tensor.clone()
    moved[:, :, 100:106, 100:106] += 60.0 / 255.0

    gate = TR.ReferenceFrameGate(block=BLOCK)          # threshold 5.0, veto 40.0
    assert gate.is_duplicate(tensor) is False
    assert gate.is_duplicate(tensor) is True           # identical frame
    assert gate.is_duplicate(moved) is False           # vetoed despite the small block mean
    assert gate.vetoes == 1


def test_torch_fp16_input_is_decided_like_fp32():
    torch = _torch()
    np = pytest.importorskip("numpy")
    frame = np_cel(seed=13, height=96, width=128)
    base = torch.from_numpy(frame.transpose(2, 0, 1)[None].astype(np.float32))
    half = base.half()

    halves = strict_gate(block=BLOCK)
    singles = strict_gate(block=BLOCK)
    assert halves.blocks(half).dtype == torch.float32   # pooled in fp32, not fp16
    assert halves.is_duplicate(half) is False
    assert singles.is_duplicate(base) is False
    assert halves.is_duplicate(half) is True
    assert singles.is_duplicate(base) is True

    moved = base.clone()
    moved[:, :, 32:64, 32:64] += 40.0 / 255.0
    assert halves.is_duplicate(moved.half()) is False
    assert singles.is_duplicate(moved) is False


def test_torch_delta_matches_the_numpy_statistic():
    """``delta`` is the worst block mean of the frame against the kept reference."""
    torch = _torch()
    np = pytest.importorskip("numpy")
    base = np_frame(0.5, height=512, width=512)
    changed = base.copy()
    changed[64:96, 160:192] += 40.0 * LEVEL

    def to_tensor(frame):
        return torch.from_numpy(frame.transpose(2, 0, 1)[None].astype(np.float32))

    gate = strict_gate(block=BLOCK)
    assert gate.delta(to_tensor(changed)) == float("inf")      # no reference yet
    gate.is_duplicate(to_tensor(base))
    assert gate.delta(to_tensor(changed)) == pytest.approx(40.0, abs=0.01)
    assert gate.delta(to_tensor(base)) == pytest.approx(0.0, abs=1e-6)

    resized = np_frame(0.5, height=256, width=256)
    assert gate.delta(to_tensor(resized)) == float("inf")      # shape changed


def test_torch_rejects_wrong_shape():
    torch = _torch()
    gate = TR.ReferenceFrameGate()
    with pytest.raises(ValueError):
        gate.blocks(torch.zeros(3, 64, 64))
    with pytest.raises(ValueError):
        gate.blocks(torch.zeros(2, 3, 64, 64))
    with pytest.raises(ValueError):
        gate.blocks(torch.zeros(1, 4, 64, 64))      # 4 channels, 3 luma taps


def test_torch_1080p_cost():
    """The budget is ~1 ms per frame at 1080p on the GPU that renders it.

    Measured here on the CPU of the verification cell (no CUDA in the jail) as an upper
    bound: the cheap path is one memory-bound pooling pass and the pixel veto is one more
    pass, so the same work on a GPU is roughly an order of magnitude cheaper. The numbers
    are printed for the record either way.
    """
    torch = _torch()
    frame = torch.rand(1, 3, 1080, 1440)

    def measure(gate, calls: int = 10) -> float:
        for _ in range(3):
            gate.is_duplicate(frame)                # warm up + allocate
        samples = []
        for _ in range(calls):
            start = time.perf_counter()
            gate.is_duplicate(frame)
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2]

    cheap = measure(TR.ReferenceFrameGate(pixel_veto=None))   # 32 px blocks only
    vetoed = measure(TR.ReferenceFrameGate())                 # + full-res max delta
    print(f"\n1080p reference gate (CPU): block-only {cheap:.3f} ms, "
          f"with pixel veto {vetoed:.3f} ms")
    assert cheap < 10.0
    assert vetoed < 10.0


def test_a_scene_cut_is_reported_so_callers_can_reset_their_histories():
    """The gate drops its reference at a cut; callers keeping their own history must know.

    The auto tuner keeps the last `max_chain` output grids to score depth-2/3/4 reuses. Without a
    reset at the cut it scores reusing across a shot change - something the gate never does - and
    one busy opening is enough to pin the chain to 1 for the whole title (measured on three real
    Blu-rays; grainy clip reads 0.2 at depth 1 and 16-35 at depths 2-4 on calm frames).
    """
    torch = _torch()
    gate = TR.ReferenceFrameGate(threshold=4.0, max_chain=4)
    dark = torch.zeros(1, 3, 1080, 1920)
    bright = torch.ones(1, 3, 1080, 1920)
    gate.is_duplicate(dark)
    assert gate.last_scene_cut is False           # no reference yet, nothing to cut from
    gate.is_duplicate(dark)
    assert gate.last_scene_cut is False
    gate.is_duplicate(bright)                     # full-range jump: a cut
    assert gate.last_scene_cut is True
    gate.is_duplicate(bright)
    assert gate.last_scene_cut is False           # the new reference is now stable


def test_force_miss_records_the_guard_flag_without_moving_counters():
    """Calibration advances both candidate gates with force_miss=True.

    The reference must become the current frame, the chain and shift step reset, and
    ``last_guard_rejected`` must still report what the guards would have decided - while
    processed/reused and both rejection counters stay untouched.
    """
    np = pytest.importorskip("numpy")
    gate = TR.ReferenceFrameGate(statistic="mean_abs", threshold=4.0, pixel_veto=None,
                                 max_residual_share=1.5)
    first = np_cel(1)
    changed = np_cel(1) + 0.05
    feed(gate, first)
    assert (gate.processed, gate.reused, gate.residual_rejections) == (1, 0, 0)

    zero = np.zeros_like(np_blocks(first))
    rejected = gate.observe(np_blocks(changed), np_luma_batch(changed), decision=zero,
                            residual_share=42.0, force_miss=True)
    assert rejected is False
    assert gate.last_guard_rejected is True
    assert gate.last_delta == pytest.approx(0.0)
    assert gate.chain == 0
    assert gate.last_shift_step == (0.0, 0.0)
    assert (gate.processed, gate.reused, gate.residual_rejections) == (1, 0, 0)
    assert np.allclose(gate._ref, np_blocks(changed)), "reference must be the current frame"

    allowed = gate.observe(np_blocks(changed), np_luma_batch(changed), decision=zero,
                           residual_share=0.0, force_miss=True)
    assert allowed is False
    assert gate.last_guard_rejected is False
    assert (gate.processed, gate.reused, gate.residual_rejections) == (1, 0, 0)

    # a normal call still counts a guard rejection and exposes the same flag
    feed(gate, first)
    normal = gate.observe(np_blocks(changed), np_luma_batch(changed), decision=zero,
                          residual_share=42.0)
    assert normal is False
    assert gate.last_guard_rejected is True
    assert gate.residual_rejections == 1


# --------------------------------------------------------------------------------------
# torch layer: the coarse statistic (decide on the drawing, not on the scan's registration)
# --------------------------------------------------------------------------------------
def _line_art(torch, height=270, width=360, seed=0):
    """A deterministic line-art frame: strokes on a mid field, i.e. the content a worst-block rule must see."""
    generator = torch.Generator().manual_seed(seed)
    frame = torch.full((1, 3, height, width), 0.66)
    for _ in range(40):
        y = int(torch.randint(4, height - 6, (1,), generator=generator).item())
        x = int(torch.randint(4, width - 8, (1,), generator=generator).item())
        frame[:, :, y:y + 2, x:x + max(3, width // 40)] = 0.10
    return frame


def _shift_torch(torch, frame, dx, dy):
    """Content moved by exactly (dx, dy) pixels, replicate borders - what a scan's wobble does."""
    height, width = int(frame.shape[-2]), int(frame.shape[-1])
    ys = torch.arange(height, dtype=torch.float32) - float(dy)
    xs = torch.arange(width, dtype=torch.float32) - float(dx)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack(((grid_x / (width - 1)) * 2 - 1, (grid_y / (height - 1)) * 2 - 1), dim=-1)[None]
    return torch.nn.functional.grid_sample(frame, grid, mode="bilinear", padding_mode="border",
                                           align_corners=True)


def test_coarse_warp_moves_content_in_the_direction_it_is_given():
    """The sign of the geometry, pinned on a single bright dot.

    Both warps in this feature are one ``grid_sample`` call, and ``grid_sample`` reads the INPUT at the grid's
    coordinates - so an offset of +d moves the CONTENT by -d. The first version got this backwards in the
    statistic and in the emission, and the measurement that caught it was exactly this: a dot moved by +3 and
    then read where it is.
    """
    torch = _torch()
    frame = torch.zeros(1, 1, 32, 48)
    frame[0, 0, 10, 20] = 1.0
    gate = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    for dx, dy in ((3.0, 5.0), (-4.0, 0.0), (0.0, -2.0)):
        moved = gate._shift_tensor(frame, dx, dy)
        y, x = divmod(int(moved.flatten().argmax()), 48)
        assert (x, y) == (20 + int(dx), 10 + int(dy)), f"content moved by ({dx},{dy}) landed at ({x},{y})"


def test_coarse_corrector_align_moves_the_base_by_the_shift():
    torch = _torch()
    from src.utils.TemporalCorrection import ReferenceFrameCorrector
    lr = torch.zeros(1, 1, 32, 48)
    lr[0, 0, 10, 20] = 1.0
    corrector = ReferenceFrameCorrector()
    corrector.seed(lr, lr)
    assert corrector.align(3.0, 5.0) is True
    y, x = divmod(int(corrector._lr.flatten().argmax()), 48)
    assert (x, y) == (23, 15)
    assert corrector.aligned == 1


def test_coarse_registration_reads_a_known_shift_with_the_right_sign():
    """A synthetic shift must come back with its sign and within a fraction of a pixel of itself."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    gate = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    reference = gate._lowpass(torch.nn.functional.avg_pool2d(gate.luma(frame), 2),
                              gate.coarse_sigma / 2.0)
    for truth in ((2.0, 3.0), (-2.0, -3.0)):
        moved = _shift_torch(torch, frame, *truth)
        current = gate._lowpass(torch.nn.functional.avg_pool2d(gate.luma(moved), 2),
                                gate.coarse_sigma / 2.0)
        dx, dy, response, trusted = gate._register(reference, current)
        assert trusted and response > 0.2
        # the estimator is biased low on a broad peak (measured 0.37 px read as 0.21); the sign is not
        assert dx == pytest.approx(truth[0], abs=0.6), f"{truth} read as ({dx:.2f},{dy:.2f})"
        assert dy == pytest.approx(truth[1], abs=0.6), f"{truth} read as ({dx:.2f},{dy:.2f})"


def test_coarse_statistic_accepts_a_sub_pixel_wobble_the_pixel_statistic_refuses():
    """The whole point, on one frame pair: 0.4 px of scan wobble is not a changed cel."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    moved = _shift_torch(torch, frame, 0.4, -0.25)

    pixel_gate = TR.ReferenceFrameGate(statistic="mean_abs", threshold=4.0, pixel_veto=None)
    pixel_gate.is_duplicate(frame)
    pixel_reuse = pixel_gate.is_duplicate(moved)
    pixel_delta = pixel_gate.last_delta

    coarse_gate = TR.ReferenceFrameGate(statistic="coarse", threshold=4.0, pixel_veto=None)
    coarse_gate.is_duplicate(frame)
    coarse_reuse = coarse_gate.is_duplicate(moved)
    coarse_delta = coarse_gate.last_delta

    print(f"\n0.4 px wobble: pixel statistic {pixel_delta:.2f} (reuse {pixel_reuse}), "
          f"coarse {coarse_delta:.2f} (reuse {coarse_reuse})")
    assert not pixel_reuse and pixel_delta > 4.0
    assert coarse_reuse and coarse_delta <= 4.0
    assert coarse_delta < pixel_delta / 2


def test_coarse_statistic_still_catches_a_change_that_matters():
    """A statistic that accepts everything is not a statistic: a 12-level area change must be a miss."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    changed = frame.clone()
    changed[:, :, 60:140, 80:200] = (changed[:, :, 60:140, 80:200] + 12.0 / 255.0).clamp(0, 1)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=4.0, pixel_veto=None)
    gate.is_duplicate(frame)
    assert gate.is_duplicate(changed) is False
    assert gate.last_delta >= 10.0


def test_coarse_identity_reads_exactly_zero_and_registers_no_shift():
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=0.001, pixel_veto=None)
    gate.is_duplicate(frame)
    assert gate.is_duplicate(frame) is True
    assert gate.last_delta == pytest.approx(0.0, abs=1e-9)
    assert gate.last_shift == (pytest.approx(0.0, abs=1e-6), pytest.approx(0.0, abs=1e-6))


def test_coarse_registration_is_refused_on_a_flat_frame_instead_of_inventing_half_the_picture():
    """A uniform frame has no correlation peak; the estimator answered with half the picture (120 px)."""
    torch = _torch()
    flat = torch.full((1, 3, 216, 288), 0.5)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=4.0, pixel_veto=None)
    gate.is_duplicate(flat)
    assert gate.is_duplicate(flat) is True
    assert gate.registration_refusals >= 1
    assert gate.last_shift == (0.0, 0.0)
    assert gate.last_shift_step == (0.0, 0.0)


def test_coarse_shift_step_is_the_increment_for_the_emitter():
    """A reuse must move the picture by the increment against the previous frame, not against the reference."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=12.0, max_chain=4, pixel_veto=None,
                                 max_reuse_shift=None, max_residual_share=None)
    gate.is_duplicate(frame)                               # miss: the reference
    gate.is_duplicate(_shift_torch(torch, frame, 1.0, 0.0))
    first = gate.last_shift_step
    gate.is_duplicate(_shift_torch(torch, frame, 2.0, 0.0))
    second = gate.last_shift_step
    assert first[0] == pytest.approx(1.0, abs=0.6)
    # the second step is one more pixel on top of the first, so the increment is ~1 not ~2
    assert second[0] == pytest.approx(1.0, abs=0.7)
    assert gate.last_shift[0] == pytest.approx(2.0, abs=0.7)


def test_coarse_gate_refuses_a_translation_beyond_the_wobble_envelope():
    """A pan is content motion, not scan wobble: coarse delta must not force reuse through it.

    Measured on clip_d (2026-12-25): a 4.66 px pan read a coarse delta of 2.87, under the 5.0
    threshold, and the reused frame still carried 2.3% of HR pixels over 8 levels after alignment
    and correction. The gate now rejects a shift over ``max_reuse_shift`` LR pixels so the frame
    is rendered fresh.
    """
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=12.0, max_chain=4, pixel_veto=None)
    gate.is_duplicate(frame)
    moved = _shift_torch(torch, frame, 4.0, -2.0)
    assert gate.is_duplicate(moved) is False
    assert gate.last_delta < gate.threshold          # the coarse statistic alone would have accepted it
    assert gate.shift_rejections == 1
    assert gate.last_shift_step == (0.0, 0.0)
    assert gate.chain == 0

    uncapped = TR.ReferenceFrameGate(statistic="coarse", threshold=12.0, max_chain=4,
                                     pixel_veto=None, max_reuse_shift=None, max_residual_share=None)
    uncapped.is_duplicate(frame)
    assert uncapped.is_duplicate(moved) is True
    assert uncapped.shift_rejections == 0


def test_coarse_gate_refuses_a_large_residual_after_alignment():
    """A 12-level shift over the whole frame is below a 20-level coarse threshold yet above the 1.5% residual cap."""
    torch = _torch()
    frame = torch.full((1, 3, 216, 288), 0.5)
    changed = frame + 12.0 / 255.0
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=20.0, max_chain=4, pixel_veto=None)
    gate.is_duplicate(frame)
    assert gate.is_duplicate(changed) is False
    assert gate.residual_rejections == 1
    assert gate.last_delta <= 20.0
    assert gate.last_residual_share > 99.0

    uncapped = TR.ReferenceFrameGate(statistic="coarse", threshold=20.0, max_chain=4,
                                     pixel_veto=None, max_residual_share=None)
    uncapped.is_duplicate(frame)
    assert uncapped.is_duplicate(changed) is True
    assert uncapped.residual_rejections == 0


def test_progress_reports_the_share_while_the_render_runs():
    """A cancelled render printed nothing: the share has to be visible mid-run, not only in the summary."""
    gate = TR.ReferenceFrameGate(statistic="mean_abs", threshold=4.0, pixel_veto=None)
    assert "0.0% of 0 frames" in gate.progress()
    gate.processed, gate.reused = 1000, 426
    gate.depth_counts = {1: 250, 2: 100, 3: 76}
    gate.scene_cuts, gate.threshold = 3, 4.0
    line = gate.progress()
    assert line.startswith("42.6% of 1000 frames (426 reused)")
    assert "depth up to 3" in line and "3 scene cuts" in line and "threshold 4/255" in line


def test_force_miss_on_the_coarse_gate_keeps_both_guard_flags_and_the_live_reference():
    """is_duplicate(..., force_miss=True) computes shift/residual guards but keeps a miss."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=12.0, max_chain=4, pixel_veto=None)
    assert gate.is_duplicate(frame, force_miss=True) is False
    assert gate.processed == 0 and gate.reused == 0

    # a pan beyond max_reuse_shift trips the shift guard without moving any counter
    panned = _shift_torch(torch, frame, 4.0, -2.0)
    assert gate.is_duplicate(panned, force_miss=True) is False
    assert gate.last_guard_rejected is True
    assert gate.shift_rejections == 0
    assert gate.chain == 0
    assert gate.last_shift_step == (0.0, 0.0)
    assert gate._ref_blur is not None
    assert gate._prev_rgb is not None and torch.equal(gate._prev_rgb, panned)

    # a flat 12-level change trips the residual guard under force_miss too
    flat = torch.full((1, 3, 216, 288), 0.5)
    bright = flat + 12.0 / 255.0
    assert gate.is_duplicate(flat, force_miss=True) is False
    assert gate.is_duplicate(bright, force_miss=True) is False
    assert gate.last_guard_rejected is True
    assert gate.residual_rejections == 0
    assert (gate.processed, gate.reused) == (0, 0)
    assert torch.equal(gate._ref_blur, gate._lowpass(torch.nn.functional.avg_pool2d(gate.luma(bright), 2),
                                                      gate.coarse_sigma / 2.0))


# --------------------------------------------------------------------------------------
# W4/E1 hygiene: one decision max, cached registration indices, borrowed _prev_rgb
# --------------------------------------------------------------------------------------
def test_decision_max_cache_returns_the_same_value_and_clears_on_observe():
    """The cached max is keyed by object identity and cleared at the end of an observe step."""
    np = pytest.importorskip("numpy")
    gate = TR.ReferenceFrameGate(statistic="mean_abs", pixel_veto=None)
    grid = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    assert gate._decision_max(grid) == 4.0
    assert gate._decision_max_for is grid
    assert gate._decision_max(grid) == 4.0
    other = grid.copy()
    assert gate._decision_max(other) == 4.0
    assert gate._decision_max_for is other
    gate.observe(np.zeros_like(grid), decision=grid)
    assert gate._decision_max_for is None
    assert gate._decision_max_value is None


def test_coarse_decision_max_is_reduced_only_once_per_competing_field(monkeypatch):
    """coarse_decision + residual precheck + observe must not repeat the decision.max() reduction."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    gate = TR.ReferenceFrameGate(statistic="coarse", threshold=12.0, max_chain=4, pixel_veto=None)
    gate.is_duplicate(frame)                        # establish the reference and _prev_rgb
    moved = _shift_torch(torch, frame, 0.3, 0.2)

    orig_max = torch.Tensor.max
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(tuple(self.shape))
        return orig_max(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "max", counted)
    reused = gate.is_duplicate(moved)
    assert len(calls) == 2, f"expected only warped.max() and plain.max(), got {calls}"
    assert gate._decision_max_for is None            # cleared by observe, no cross-frame stale value
    assert reused in (True, False)
    assert gate.last_delta <= gate.threshold


def test_coarse_register_index_cache_is_bit_exact_and_reused():
    """Cached wrapped row/col index tables match the legacy per-frame torch.tensor() indices."""
    torch = _torch()
    F = torch.nn.functional
    gate = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    frame = _line_art(torch, 216, 288)
    ref = gate._lowpass(F.avg_pool2d(gate.luma(frame), 2), gate.coarse_sigma / 2.0)
    shifted = _shift_torch(torch, frame, 0.7, -0.4)
    cur = gate._lowpass(F.avg_pool2d(gate.luma(shifted), 2), gate.coarse_sigma / 2.0)

    # Legacy per-frame row/col construction, applied to the correlation peak of the same pair.
    window = gate._hann(ref.shape[-2], ref.shape[-1], ref.device, ref.dtype)
    spectrum = torch.fft.rfft2(ref * window) * torch.conj(torch.fft.rfft2(cur * window))
    spectrum = spectrum / (spectrum.abs() + 1e-8)
    corr = torch.fft.irfft2(spectrum, s=(ref.shape[-2], ref.shape[-1]))
    iy, ix = divmod(int(corr.flatten().argmax()), ref.shape[-1])
    rows = torch.tensor([(iy - 1) % ref.shape[-2], iy, (iy + 1) % ref.shape[-2]], device=corr.device)
    cols = torch.tensor([(ix - 1) % ref.shape[-1], ix, (ix + 1) % ref.shape[-1]], device=corr.device)
    expected_patch = corr[0, 0][rows][:, cols].float()

    rows_all, cols_all = gate._register_indices(ref.shape[-2], ref.shape[-1], corr.device)
    assert torch.equal(corr[0, 0][rows_all[iy]][:, cols_all[ix]].float(), expected_patch)
    cached = gate._register_indices(ref.shape[-2], ref.shape[-1], corr.device)
    assert cached[0] is rows_all and cached[1] is cols_all
    assert cached is gate._register_indices_cache[(ref.shape[-2], ref.shape[-1], str(corr.device))]
    assert len(gate._register_indices_cache) == 1
    # All wrapped peaks (top/bottom/left/right edges included), not just the observed one.
    h, w = ref.shape[-2], ref.shape[-1]
    for y in (0, h - 1, h // 2):
        for x in (0, w - 1, w // 2):
            legacy_r = torch.tensor([(y - 1) % h, y, (y + 1) % h], device=corr.device)
            legacy_c = torch.tensor([(x - 1) % w, x, (x + 1) % w], device=corr.device)
            assert torch.equal(rows_all[y], legacy_r)
            assert torch.equal(cols_all[x], legacy_c)
    # Full _register parity when the same index values are supplied freshly built each call.
    ys_all = torch.arange(h, device=corr.device)
    xs_all = torch.arange(w, device=corr.device)
    legacy_rows = torch.stack(((ys_all - 1) % h, ys_all, (ys_all + 1) % h), dim=1)
    legacy_cols = torch.stack(((xs_all - 1) % w, xs_all, (xs_all + 1) % w), dim=1)
    cached_result = gate._register(ref, cur)
    orig_indices = gate._register_indices
    gate._register_indices = lambda _h, _w, _device: (legacy_rows, legacy_cols)
    try:
        assert cached_result == gate._register(ref, cur)
    finally:
        gate._register_indices = orig_indices


def test_coarse_register_skips_divisor_one_pooling(monkeypatch):
    """avg_pool2d(..., 1) is the identity; _register must not launch it."""
    torch = _torch()
    gate = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    frame = _line_art(torch, 216, 288)
    ref = gate._lowpass(torch.nn.functional.avg_pool2d(gate.luma(frame), 2), gate.coarse_sigma / 2.0)
    cur = gate._lowpass(torch.nn.functional.avg_pool2d(gate.luma(frame), 2), gate.coarse_sigma / 2.0)

    orig_pool = torch.nn.functional.avg_pool2d
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[1] if len(args) > 1 else kwargs.get("kernel_size"))
        return orig_pool(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "avg_pool2d", counted)
    result = gate._register(ref, cur)
    assert calls == [], f"divisor=1 registration must not call avg_pool2d, got {calls}"
    assert TR.COARSE_REGISTER_DIVISOR == 1
    # Same answer as the legacy path that pooled with divisor=1 first.
    legacy = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    orig_pool_ref = orig_pool(ref, TR.COARSE_REGISTER_DIVISOR)
    orig_pool_cur = orig_pool(cur, TR.COARSE_REGISTER_DIVISOR)
    assert result == legacy._register(orig_pool_ref, orig_pool_cur)


def test_coarse_prev_rgb_borrows_the_frame_tensor_without_changing_results():
    """No _prev_rgb clone on coarse frames, and identical decisions/residuals to the cloned path."""
    torch = _torch()
    frame = _line_art(torch, 216, 288)
    borrowed = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    copied = TR.ReferenceFrameGate(statistic="coarse", pixel_veto=None)
    assert borrowed.is_duplicate(frame) is False
    assert copied.is_duplicate(frame) is False
    assert torch.equal(borrowed._prev_rgb, frame)
    assert borrowed._prev_rgb.data_ptr() == frame.data_ptr()
    copied._prev_rgb = copied._prev_rgb.clone()     # the pre-hygiene behaviour

    for dx, dy in ((0.35, 0.0), (0.4, -0.25), (2.5, 0.0)):
        moved = _shift_torch(torch, frame, dx, dy)
        b, c = borrowed.is_duplicate(moved), copied.is_duplicate(moved)
        assert b == c
        assert borrowed.last_delta == copied.last_delta
        assert borrowed.last_residual_share == copied.last_residual_share
        assert borrowed.last_guard_rejected == copied.last_guard_rejected
        assert borrowed.shift_rejections == copied.shift_rejections
        assert borrowed.residual_rejections == copied.residual_rejections


# --------------------------------------------------------------------------------------
# W2: pure calibration probe planner (backend/src/utils/CalibrationProbes.py)
# --------------------------------------------------------------------------------------
import dataclasses  # noqa: E402

from src.utils import CalibrationProbes as CP  # noqa: E402


def test_probe_plan_is_frozen_with_the_frozen_seam_fields():
    fields = tuple(f.name for f in dataclasses.fields(CP.ProbePlan))
    assert fields == (
        "enabled", "reason", "duration_s", "fps", "total_frames", "burst_frames",
        "bursts", "positions_s", "max_model_frames", "budget_s",
        "model_seconds_per_frame",
    )
    plan = CP.plan_calibration_probes(60.0, 30.0, 1800)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.enabled = False


def test_plan_for_1080p_60s_is_enabled_with_four_chain4_bursts():
    plan = CP.plan_calibration_probes(60.0, 60.0, 3600)
    assert plan.enabled is True
    assert plan.reason == "ok"
    assert (plan.duration_s, plan.fps, plan.total_frames) == (60.0, 60.0, 3600)
    assert plan.burst_frames == 5
    assert plan.max_model_frames == 24
    assert plan.budget_s is None
    assert plan.model_seconds_per_frame is None
    assert len(plan.bursts) == 24 // 5 == 4
    assert len(plan.positions_s) == len(plan.bursts)
    assert all(len(burst) == 5 for burst in plan.bursts)
    assert all(burst == tuple(range(burst[0], burst[0] + 5)) for burst in plan.bursts)
    assert all(0 <= index < 3600 for burst in plan.bursts for index in burst)
    # Half-step spacing over [0.05*60, 0.95*60] = [3.0, 57.0]: step 13.5.
    assert plan.positions_s == pytest.approx((9.75, 23.25, 36.75, 50.25))
    assert tuple(burst[0] for burst in plan.bursts) == (585, 1395, 2205, 3015)
    assert plan.positions_s == tuple(burst[0] / 60.0 for burst in plan.bursts)
    steps = [b - a for a, b in zip(plan.positions_s, plan.positions_s[1:])]
    assert steps == pytest.approx([13.5, 13.5, 13.5])
    assert all(3.0 <= pos <= 57.0 for pos in plan.positions_s)


def test_burst_frames_five_yields_five_consecutive_frames_and_longer_bursts_work():
    plan = CP.plan_calibration_probes(60.0, 24.0, 1440, burst_frames=5)
    assert plan.enabled is True
    assert all(len(burst) == 5 and burst == tuple(range(burst[0], burst[0] + 5))
               for burst in plan.bursts)
    longer = CP.plan_calibration_probes(60.0, 24.0, 1440, burst_frames=8,
                                        max_model_frames=24)
    assert len(longer.bursts) == 3
    assert all(len(burst) == 8 and burst == tuple(range(burst[0], burst[0] + 8))
               for burst in longer.bursts)


def test_short_clip_is_disabled():
    plan = CP.plan_calibration_probes(12.0, 24.0, 288)
    assert plan.enabled is False
    assert plan.reason == "short_clip"
    assert plan.bursts == ()
    assert plan.positions_s == ()
    assert (plan.duration_s, plan.fps, plan.total_frames) == (12.0, 24.0, 288)
    assert CP.plan_calibration_probes(20.0, 24.0, 480, min_duration_s=20.0).enabled is True


def test_too_few_frames_is_disabled():
    plan = CP.plan_calibration_probes(60.0, 24.0, 4)
    assert plan.enabled is False
    assert plan.reason == "too_few_frames"
    assert plan.bursts == ()
    assert plan.positions_s == ()
    assert plan.total_frames == 4
    assert CP.plan_calibration_probes(60.0, 24.0, 5).enabled is True


def test_max_model_frames_below_burst_is_disabled():
    plan = CP.plan_calibration_probes(60.0, 24.0, 1440, max_model_frames=4, burst_frames=5)
    assert plan.enabled is False
    assert plan.reason == "no_bursts"
    assert plan.bursts == () and plan.positions_s == ()
    assert plan.max_model_frames == 4
    assert CP.plan_calibration_probes(60.0, 24.0, 1440, max_model_frames=0).reason == "no_bursts"


def test_budget_cap_allows_one_burst_and_zero_disables():
    one = CP.plan_calibration_probes(60.0, 24.0, 1440, budget_s=2.0,
                                     model_seconds_per_frame=0.25)
    assert one.enabled is True and one.reason == "ok"
    assert len(one.bursts) == 1 and len(one.bursts[0]) == 5
    assert one.budget_s == 2.0 and one.model_seconds_per_frame == 0.25
    # Single burst sits at the midpoint of [3.0, 57.0] = 30.0 s -> frame 720.
    assert tuple(one.bursts[0]) == tuple(range(720, 725))
    assert one.positions_s == pytest.approx((30.0,))

    zero = CP.plan_calibration_probes(60.0, 24.0, 1440, budget_s=1.0,
                                      model_seconds_per_frame=0.25)
    assert zero.enabled is False and zero.reason == "budget"
    assert zero.bursts == () and zero.positions_s == ()
    assert (zero.budget_s, zero.model_seconds_per_frame) == (1.0, 0.25)

    # A cost input alone does not cap the burst count.
    assert len(CP.plan_calibration_probes(60.0, 24.0, 1440, budget_s=0.0).bursts) == 4
    assert len(CP.plan_calibration_probes(60.0, 24.0, 1440,
                                          model_seconds_per_frame=100.0).bursts) == 4


def test_disable_check_order_is_stable():
    # short_clip -> too_few_frames -> no_bursts -> budget
    p = CP.plan_calibration_probes(5.0, 24.0, 2, max_model_frames=0,
                                   budget_s=0.0, model_seconds_per_frame=0.25)
    assert p.reason == "short_clip"
    p = CP.plan_calibration_probes(60.0, 24.0, 2, max_model_frames=0,
                                   budget_s=0.0, model_seconds_per_frame=0.25)
    assert p.reason == "too_few_frames"
    p = CP.plan_calibration_probes(60.0, 24.0, 1440, max_model_frames=4,
                                   budget_s=0.0, model_seconds_per_frame=0.25)
    assert p.reason == "no_bursts"


def test_positions_clamp_near_end_and_content_hi():
    # Last burst would start past the last legal frame (frame_count - burst_frames = 1495).
    plan = CP.plan_calibration_probes(60.0, 30.0, 1500, max_model_frames=24,
                                      burst_frames=5)
    assert plan.enabled is True and len(plan.bursts) == 4
    assert plan.bursts[-1] == tuple(range(1495, 1500))
    assert plan.positions_s[-1] == pytest.approx(1495 / 30.0)
    assert all(0 <= b[0] <= 1495 and b[-1] <= 1499 for b in plan.bursts)
    assert plan.positions_s == tuple(b[0] / 30.0 for b in plan.bursts)

    # content_hi near 1.0 still clamps every burst inside the frame array.
    hi = CP.plan_calibration_probes(60.0, 30.0, 100, content_lo=0.90, content_hi=0.99,
                                    max_model_frames=20, burst_frames=5)
    assert hi.enabled is True and len(hi.bursts) == 4
    assert all(b == tuple(range(95, 100)) for b in hi.bursts)
    assert hi.positions_s == pytest.approx((95 / 30.0,) * 4)


@pytest.mark.parametrize("override", [
    {"duration_s": 0.0},
    {"duration_s": -1.0},
    {"duration_s": float("nan")},
    {"duration_s": float("inf")},
    {"fps": 0.0},
    {"fps": -24.0},
    {"fps": float("nan")},
    {"fps": float("inf")},
    {"frame_count": 0},
    {"frame_count": -10},
    {"frame_count": 10.5},
    {"frame_count": float("nan")},
    {"min_duration_s": -1.0},
    {"min_duration_s": float("inf")},
    {"max_model_frames": -1},
    {"burst_frames": 1},
    {"burst_frames": 0},
    {"burst_frames": -5},
    {"content_lo": -0.01},
    {"content_hi": 1.01},
    {"content_lo": 0.5, "content_hi": 0.5},
    {"content_lo": 0.6, "content_hi": 0.4},
    {"content_lo": float("nan")},
    {"content_hi": float("inf")},
    {"budget_s": -0.1},
    {"budget_s": float("nan")},
    {"model_seconds_per_frame": 0.0},
    {"model_seconds_per_frame": -0.25},
    {"model_seconds_per_frame": float("nan")},
    {"model_seconds_per_frame": float("inf")},
])
def test_invalid_probe_inputs_raise_value_error(override):
    args = {"duration_s": 60.0, "fps": 24.0, "frame_count": 1440}
    args.update(override)
    with pytest.raises(ValueError):
        CP.plan_calibration_probes(**args)


def test_repeated_probe_calls_are_identical():
    kwargs = {"duration_s": 60.0, "fps": 24.0, "frame_count": 1440,
              "budget_s": 2.0, "model_seconds_per_frame": 0.25}
    first = CP.plan_calibration_probes(**kwargs)
    assert [CP.plan_calibration_probes(**kwargs) for _ in range(5)] == [first] * 5
    assert CP.plan_calibration_probes(**kwargs) == CP.plan_calibration_probes(**kwargs)


def test_positions_s_and_bursts_stay_consistent_across_configs():
    configs = [
        {"duration_s": 60.0, "fps": 60.0, "frame_count": 3600},
        {"duration_s": 30.0, "fps": 23.976, "frame_count": 719},
        {"duration_s": 120.0, "fps": 30.0, "frame_count": 3600, "max_model_frames": 25,
         "burst_frames": 6, "content_lo": 0.1, "content_hi": 0.9},
        {"duration_s": 60.0, "fps": 30.0, "frame_count": 1500, "burst_frames": 5},
        {"duration_s": 60.0, "fps": 30.0, "frame_count": 100, "content_lo": 0.9,
         "content_hi": 0.99},
        {"duration_s": 60.0, "fps": 24.0, "frame_count": 1440, "budget_s": 2.0,
         "model_seconds_per_frame": 0.25},
        {"duration_s": 12.0, "fps": 24.0, "frame_count": 288},
    ]
    for kwargs in configs:
        plan = CP.plan_calibration_probes(**kwargs)
        assert len(plan.positions_s) == len(plan.bursts)
        assert plan.positions_s == tuple(burst[0] / plan.fps for burst in plan.bursts)
        for burst in plan.bursts:
            assert len(burst) == plan.burst_frames
            assert burst == tuple(range(burst[0], burst[0] + plan.burst_frames))
            assert 0 <= burst[0] and burst[-1] < plan.total_frames
            assert burst[0] <= plan.total_frames - plan.burst_frames
            assert 0.0 <= burst[0] / plan.fps <= plan.duration_s
