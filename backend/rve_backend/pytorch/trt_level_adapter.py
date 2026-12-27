"""Automatic TensorRT builder optimization level selection from the measured map.

The map (harness/docs/wsp/verified/trt-opt-levels.txt, records TL001-TL144, RTX 4060 Ti /
TensorRT 10.12 / fp16, levels 3 vs 5, same-session interleaved rounds) says:

- ESRGAN (both measured configs) and RealESRGAN Compact gain +12%..+47% median runtime at
  level 5 - worth the wider search WHEN the build is affordable. It often is not: ESRGAN
  64nf23nb level-5 builds measured 1693 s @854x480 and 3778 s @1280x720 (tile 160x120: 217 s);
  the 32nf12nb config 904 s / 1549 s / 122 s. Compact builds measured <=101 s at every shape.
- SPAN (both configs), DRUNet, DnCNN, PLKSR, OmniSR and RIFE 4.6 gain ~0% (DRUNet @1920x1080:
  +0.0% for a 206 s -> 2161 s build). SCUNet @854x480 measured 83% SLOWER at level 5.
- Level 4 measured once outside the map sessions (ESRGAN 64nf23nb @854x480: build 1019 s,
  427 ms/call - against level 3's 198 s / 525 ms and level 5's 1693 s / 417 ms in-session):
  most of level 5's gain at 60% of its build cost, still over the budget at frame shapes, so
  the adapter does not use it yet; revisit if the budget rises.
- DAT and SwinIR do not build through the shipped path at all (wrapper/export failures), so no
  level applies to them today.

So "auto" is a budget decision, not a name check: a winner-family architecture gets level 5
only when the level-5 build predicted from the measured anchors (same architecture, nearest
parameter-count bucket, nearest shape scaled by pixels) fits the budget below; otherwise the
cheap build at 3. Everything else - including architectures the map did not reach (NAFNet,
RTMoSR, the other RIFE classes; the fallback follows the measured restorations' ~0% pattern) -
gets 3. Resolution happens in the lane constructors (UpscaleTorch / InterpolateRifeTorch)
BEFORE the engine cache name is built from the resolved integer, so cached engines stay keyed
by the level that actually built them. The handler still guards an unresolved "auto"
defensively.

The measured RTX 4060 Ti seconds stay the prior. Callers on a different GPU can calibrate
the same decision without touching the map: `build_scale` scales the prediction (e.g. a
slower GPU's factor), `rebuilds` multiplies the number of builds paid, `build_budget_s`
replaces MAX_BUILD5_S, and `measured_build_s` overrides the anchor prediction outright when
an actual build time is known. Invalid (non-finite, non-positive, wrong-type) calibration
inputs fall back to their defaults, so omitted arguments reproduce the measured-table
outputs exactly.
"""

import math
import numbers

LEVEL5_ARCHITECTURES = frozenset({"ESRGAN", "RealESRGAN Compact"})
FALLBACK_LEVEL = 3
# Policy, not a measurement: five minutes of first-build waiting is the tolerable price for the
# level-5 runtime gain; above it the cheap build wins even where level 5 is faster per frame.
MAX_BUILD5_S = 300

# Measured level-5 build seconds (map records): arch -> [(params, pixels, build5_s), ...].
_BUILD5_ANCHORS: dict[str, list[tuple[int, int, float]]] = {
    "ESRGAN": [
        (16700867, 854 * 480, 1693.214),
        (16700867, 1280 * 720, 3777.941),
        (16700867, 160 * 120, 216.867),
        (5022595, 854 * 480, 903.896),
        (5022595, 1280 * 720, 1549.465),
        (5022595, 160 * 120, 122.097),
    ],
    "RealESRGAN Compact": [
        (603532, 854 * 480, 46.404),
        (603532, 1280 * 720, 44.422),
        (603532, 160 * 120, 21.204),
        (603532, 1920 * 1080, 101.439),
        (46236, 854 * 480, 27.956),
        (46236, 1280 * 720, 39.844),
        (46236, 160 * 120, 12.008),
    ],
}


def _valid_multiplier(value) -> float:
    """A usable positive finite multiplier, else 1.0 (bool is not a number here)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return 1.0
    try:
        magnitude = float(value)
    except (OverflowError, ValueError, TypeError):
        return 1.0
    if not math.isfinite(magnitude) or magnitude <= 0.0:
        return 1.0
    return magnitude


def _valid_seconds(value) -> float | None:
    """A usable non-negative finite seconds value, else None (not provided)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        seconds = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(seconds) or seconds < 0.0:
        return None
    return seconds


def predict_build5_s(arch_name: str | None, params: int | None, width: int, height: int, *,
                     build_scale: float = 1.0, rebuilds: float = 1) -> float | None:
    """Predicted level-5 build seconds from the nearest measured anchor, scaled by pixels.

    The anchor group is the measured parameter count nearest (log distance) to the query's;
    within it, the anchor whose shape is nearest in log-pixels. The result is multiplied by
    `build_scale` and `rebuilds` when they are positive finite numbers, else each counts as
    1.0. None when the architecture has no measured anchors or no shape was given - the
    caller treats None as over budget.
    """
    anchors = _BUILD5_ANCHORS.get(arch_name or "")
    if not anchors or not width or not height:
        return None

    buckets = sorted({p for p, _, _ in anchors})
    if params:
        bucket = min(buckets, key=lambda p: abs(math.log(p) - math.log(params)))
    else:
        bucket = buckets[-1]
    group = [(px, s) for (p, px, s) in anchors if p == bucket]
    target = width * height
    anchor_px, anchor_s = min(group, key=lambda a: abs(math.log(a[0]) - math.log(target)))
    predicted = anchor_s * target / anchor_px
    return predicted * _valid_multiplier(build_scale) * _valid_multiplier(rebuilds)


def resolve_level(requested, arch_name: str | None = None, params: int | None = None,
                  width: int = 0, height: int = 0, *,
                  build_scale: float = 1.0,
                  build_budget_s: float | None = None,
                  measured_build_s: float | None = None,
                  rebuilds: float = 1) -> int:
    """The concrete builder level for one engine build.

    `requested` is the setting value: "auto", or an explicit "0".."5" (a number is returned
    unchanged). Under "auto", a measured winner-family architecture gets 5 only when its
    effective level-5 build fits the budget; everything else - measured-at-zero
    architectures, unmeasured ones, unknowns - takes the fallback.

    The effective build is `measured_build_s` when it is a non-negative finite number,
    otherwise the anchor prediction multiplied by the valid `build_scale` and `rebuilds`.
    The budget is `build_budget_s` when it is a non-negative finite number, otherwise
    MAX_BUILD5_S. Omitted or invalid inputs reproduce the measured-table defaults.
    """
    if requested == "auto" or requested is None:
        if arch_name in LEVEL5_ARCHITECTURES:
            effective = _valid_seconds(measured_build_s)
            if effective is None:
                effective = predict_build5_s(arch_name, params, width, height,
                                             build_scale=build_scale, rebuilds=rebuilds)
            budget = _valid_seconds(build_budget_s)
            if budget is None:
                budget = float(MAX_BUILD5_S)
            if effective is not None and effective <= budget:
                return 5
        return FALLBACK_LEVEL
    return int(requested)
