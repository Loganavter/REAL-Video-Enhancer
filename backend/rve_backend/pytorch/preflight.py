"""Preflight engine-build mode: TensorRT-RTX fast build vs standard TensorRT best runtime.

Measured same-session rerun (2026-12-21, RTX 4060 Ti, 854x480, torch_tensorrt
2.15.0, standard TensorRT 11.4.0.106 vs TensorRT-RTX 1.7.1.116, tiling-full;
opt-5 for RealESRGAN Compact, opt-3 for the other rows; fp16 for
Compact/ESRGAN/SCUNet/OmniSR/SPAN/Real Time MoSR/SPANPlus, fp32 for
DRUNet/SwinIR/DAT/PLKSR/DnCNN; standard intentionally skipped for
OmniSR/SwinIR/DAT):

    model                 standard TRT build   RTX build   standard ms   RTX ms
    RealESRGAN Compact    30.295 s              1.125 s      9.125        10.426
    ESRGAN 64nf23nb       69.258 s              9.595 s      601.835      684.915
    OmniSR 64nf5nr        skipped               9.070 s      -            328.932
    SCUNet                489.049 s             15.764 s    135.215      132.622
    DRUNet                25.762 s              1.477 s     105.573      106.250
    SPAN 2x_AniSD 215K    40.859 s              1.216 s      12.931       13.470
    PLKSR DeH264 real     38.585 s              3.907 s      595.623      650.228
    DnCNN                  5.585 s               0.789 s      35.498       36.223
    Real Time MoSR         35.262 s              1.312 s      17.300       6.957
    SPANPlus               8.873 s               1.618 s      41.149       21.281
    SwinIR-M              skipped               20.148 s    -            2865.339
    SwinIR-S              skipped               13.199 s    -            631.486
    DAT                   skipped               39.820 s    -            5723.798

NAFNet (`nafnet_gopro1x.pth`, 17113347 params) was measured in the same session
but is deliberately NOT baked: standard-vs-RTX picture parity failed (worst
22.285% of pixels more than 8 levels off, peak 148/255, 4/16 854x480 frames
over the bar; PyTorch fp32 also disagrees with both arms on those frames),
tracked as `rve-trt-rtx-nafnet-parity-2026-12-21`.  NAFNet is instead handled by
the strict-fp32 policy (`STRICT_FP32_ARCHITECTURES`): it routes to standard
TensorRT with `disable_tf32=True` (measured 0.000% >8, peak 1) or refuses /
requires `NVIDIA_TF32_OVERRIDE=0` at both build and execution for RTX, never
silently using the TF32-on RTX path.  Other unknown/unmeasured architectures
still take the conservative RTX/fast fallback.

"fast" is the RTX builder (seconds to build, much faster to build on every
measured row); the per-frame winner differs per paired row (standard is
slightly faster for Compact, ESRGAN, DRUNet, SPAN, PLKSR and DnCNN; RTX is
ahead for SCUNet, Real Time MoSR and SPANPlus), and "auto" picks by the rough
total (build wait + frames x ms/frame).
"best" is the full TensorRT builder (minutes to hours to build, cheaper per
frame on the rows where standard wins per frame).
"auto" is a rough total-time estimate for the clip: build wait + frames x per-frame time.
If the model or its standard-TensorRT build/runtime is unmeasured, "auto" picks "fast",
because an unknown wait is the worst thing to make the user sit through; OmniSR,
SwinIR and DAT have no standard anchor (standard skipped) so auto falls back to fast.

Cache-aware policy: the caller can state which TensorRT flavors are available in this
process and which flavors already have a compatible cached engine. A cache hit is decided
before any build estimate: there is no build wait for that flavor, so it is preferred over
building the other stack (unless RVE_TRT_FLAVOR pins a flavor, which is never switched).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Iterable

MODES = ("auto", "fast", "best")

#: Architectures whose fp32 graph is TF32-sensitive: TensorRT-RTX rounds fp32
#: convolutions through TF32 and diverges from standard TensorRT / PyTorch parity
#: (NAFNet 2026-12-21: 13.8% standard default / 22.1% RTX >8 levels off, while
#: standard ``disable_tf32=True`` and RTX with ``NVIDIA_TF32_OVERRIDE=0`` at both
#: build and execution matched at 0.000% >8, peak <=6). They are routed to standard
#: TensorRT with TF32 explicitly disabled instead of the RTX/fast fallback.
STRICT_FP32_ARCHITECTURES = frozenset({"nafnet"})
NVIDIA_TF32_OVERRIDE_ENV = "NVIDIA_TF32_OVERRIDE"

FLAVORS = ("standard", "rtx")
FLAVOR_STANDARD = "standard"
FLAVOR_RTX = "rtx"
MODE_TO_FLAVOR = {"fast": FLAVOR_RTX, "best": FLAVOR_STANDARD}
FLAVOR_TO_MODE = {FLAVOR_RTX: "fast", FLAVOR_STANDARD: "best"}

#: All anchors are stated at one shape and scaled by pixel count (rough linear estimate).
_ANCHOR_PX = 854 * 480

#: arch -> list of (params, best_build_s, best_ms, fast_build_s, fast_ms) at 854x480.
#: None for best_* means the standard build was never measured (or never finished).
_PROFILES: dict[str, list[tuple[int, float | None, float | None, float | None, float | None]]] = {
    "RealESRGAN Compact": [
        # Same-session rerun 2026-12-21 (RTX 4060 Ti, 854x480, fp16, opt-5, tiling-full;
        # standard TRT 11.4.0.106 vs TRT-RTX 1.7.1.116 with the PReLU rewrite).
        (603532, 30.295, 9.125, 1.125, 10.426),
    ],
    "ESRGAN": [
        (16700867, 69.258, 601.835, 9.595, 684.915),
    ],
    "OmniSR": [
        # Standard build intentionally skipped; auto falls back to fast.
        (805376, None, None, 9.070, 328.932),
    ],
    "SCUNet": [
        (17946072, 489.049, 135.215, 15.764, 132.622),
    ],
    "DRUNet": [
        (32640960, 25.762, 105.573, 1.477, 106.250),
    ],
    "SPAN": [
        # 2x_AniSD_G6i1_SPAN_215K (48nf), fp16, opt-3, tiling-full, 854x480;
        # same-session 2026-12-21 trt-rtx-arch-ab.jsonl records R001/R003
        # (builds), R005/R006 (ms), R008/R009 (parity 0.000% >8, peak 2),
        # R010 (A/A identical). Other SPAN variants (Modern2, DeH264 52nf,
        # Nomos8k) were measured separately and differ; they are documented in
        # investigation §1b / BENCHMARKING.md and are not separate rows here to
        # avoid same-parameter anchor collisions.
        (2221140, 40.859, 12.931, 1.216, 13.470),
    ],
    "PLKSR": [
        # 1xDeH264_realplksr, fp32, opt-3, tiling-full, 854x480; same-session
        # 2026-12-21 trt-rtx-arch-ab.jsonl records R011/R013 (builds),
        # R015/R016 (ms), R018/R019 (parity 0.000% >8, peak 2), R020 (A/A
        # identical).
        (7366595, 38.585, 595.623, 3.907, 650.228),
    ],
    "DnCNN": [
        # dncnn_color_blind.pth, fp32, opt-3, tiling-full, 854x480, headpad 5;
        # same-session 2026-12-21 table-2026-12-21.jsonl records R033/R035
        # (builds), R037/R038 (ms), R040/R041 (parity 0.000% >8, peak 1), R042
        # (A/A identical).
        (671107, 5.585, 35.498, 0.789, 36.223),
    ],
    "Real Time MoSR": [
        # 1xDeH264_RTMoSR.pth, fp16, opt-3, tiling-full, 854x480, headpad 0
        # (RepConv skip); same-session 2026-12-21 table-2026-12-21.jsonl records
        # R043/R045 (builds), R047/R048 (ms), R050/R051 (parity 0.000% >8,
        # peak 1), R052 (A/A identical).
        (2820738, 35.262, 17.300, 1.312, 6.957),
    ],
    "SPANPlus": [
        # 2x_ModernSpanimationV3.pth, fp16, opt-3, tiling-full, 854x480,
        # headpad 0 (Conv3XC skip); same-session 2026-12-21
        # table-2026-12-21.jsonl records R053/R055 (builds), R057/R058 (ms),
        # R060/R061 (parity 0.000% >8, peak 1), R062 (A/A identical).
        (2219195, 8.873, 41.149, 1.618, 21.281),
    ],
    "SwinIR": [
        # Standard builds intentionally skipped; auto falls back to fast.
        (11723659, None, None, 20.148, 2865.339),
        (932328, None, None, 13.199, 631.486),
    ],
    "DAT": [
        # Standard build intentionally skipped; auto falls back to fast.
        (11220231, None, None, 39.820, 5723.798),
    ],
}

#: Optional generation-specific anchor overrides.  The base ``_PROFILES`` table
#: was measured on Ada (RTX 4060 Ti, CC 8.9); a generation with no entry for
#: this architecture falls back to that table.  Add a generation table when a
#: full same-session matrix for that NVIDIA generation has been measured.
_GENERATION_PROFILES: dict[str, dict[str, list[tuple[int, float | None, float | None, float | None, float | None]]]] = {
    "turing": {},
    "ampere": {},
    "ada": {},
    "blackwell": {},
}


def normalize_mode(value: str | None) -> str:
    """A stored/requested mode as one of MODES; unknown values mean "auto"."""
    text = str(value or "").strip().lower()
    return text if text in MODES else "auto"


def normalize_flavor(value: object) -> str | None:
    """``standard``/``rtx`` or None for auto/unknown (policy input, never raises)."""
    text = str(value or "").strip().lower()
    return text if text in FLAVORS else None


class StrictFp32RefusalError(RuntimeError):
    """A strict-fp32 model would run on a stack without TF32 disabled.

    Raised instead of silently running NAFNet fp32 on TensorRT-RTX (TF32 on) or
    building a standard engine whose compiler cannot accept ``disable_tf32``.
    """


def requires_strict_fp32(arch_name: str | None) -> bool:
    """True for architectures that must run with TF32 disabled (e.g. NAFNet).

    Pure and case-insensitive; generic architectures (Compact, ESRGAN, DRUNet,
    SPAN, PLKSR, DnCNN, ...) keep their historical policy unchanged.
    """
    return str(arch_name or "").strip().lower() in STRICT_FP32_ARCHITECTURES


def rtx_tf32_override_satisfied(env: Mapping[str, str] | None = None) -> bool:
    """True when ``NVIDIA_TF32_OVERRIDE=0`` is set for this process.

    TensorRT-RTX ignores torch_tensorrt's ``disable_tf32`` flag (measured on
    RTX 1.7.1 and 1.8.2); the measured safe RTX contract requires the override at
    BOTH engine build and execution, which a process-level env value read before
    the runtime starts satisfies. A mismatch at only one side diverges, so the
    policy refuses RTX when this is absent rather than trying to set it late.
    """
    environ = os.environ if env is None else env
    try:
        return str(environ.get(NVIDIA_TF32_OVERRIDE_ENV, "")).strip() == "0"
    except AttributeError:
        return False


def strict_fp32_rtx_refusal(arch_name: str | None, flavor: object = FLAVOR_RTX,
                            env: Mapping[str, str] | None = None,
                            *, strict_fp32: bool | None = None) -> str | None:
    """Reason string when a strict-fp32 model would run unsafely on ``flavor``.

    Returns None when the flavor is safe for the model: standard TensorRT with
    ``disable_tf32=True`` for any model, or RTX for a strict model only when the
    measured ``NVIDIA_TF32_OVERRIDE=0`` build+execution contract is present.
    """
    if normalize_flavor(flavor) != FLAVOR_RTX:
        return None
    strict = requires_strict_fp32(arch_name) if strict_fp32 is None else bool(strict_fp32)
    if not strict:
        return None
    arch = str(arch_name or "strict-fp32 model").strip() or "strict-fp32 model"
    if rtx_tf32_override_satisfied(env):
        return None
    return (
        f"{arch} fp32 is strict-fp32 (TF32-sensitive): TensorRT-RTX diverges from "
        f"standard TensorRT/PyTorch parity unless {NVIDIA_TF32_OVERRIDE_ENV}=0 is set "
        f"for BOTH engine build and execution (measured 2026-12-21: 22.1% of pixels "
        f">8 levels off without it, 0.000% >8 peak <=6 with it). Refusing to run "
        f"{arch} on TensorRT-RTX; use standard TensorRT or set "
        f"{NVIDIA_TF32_OVERRIDE_ENV}=0 before launching."
    )


def _capability_pair(value: object) -> tuple[int, int] | None:
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        try:
            return int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return None
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return None
    parts = text.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except (TypeError, ValueError):
        return None
    return major, minor


def generation_for_capability(capability: object) -> str | None:
    """Map an NVIDIA compute capability (``"8.9"`` or ``(8, 9)``) to a generation.

    Unknown capabilities return ``None``; callers then use the base profile table.
    """
    pair = _capability_pair(capability)
    if pair is None:
        return None
    major, minor = pair
    if major == 7 and minor >= 5:
        return "turing"
    if major == 8:
        return "ada" if minor >= 9 else "ampere"
    if major in (10, 12):
        return "blackwell"
    return None


def normalize_generation(value: object) -> str | None:
    """A generation name (or a capability string/tuple) or None for auto/unknown."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in _GENERATION_PROFILES:
        return text
    by_cap = generation_for_capability(value)
    return by_cap if by_cap is not None else text


def _normalize_flavors(values: Iterable[object] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    found: list[str] = []
    for value in values:
        flavor = normalize_flavor(value)
        if flavor is not None and flavor not in found:
            found.append(flavor)
    return tuple(found)


def candidate_flavors(
    runtime_flavor: object | None = None,
    installed_flavors: Iterable[object] | None = None,
    pinned_flavor: object | None = None,
) -> tuple[str, ...]:
    """The flavors this process may select for a cache lookup.

    A hard ``RVE_TRT_FLAVOR`` pin wins; otherwise an already-imported runtime stack is
    the only stack that can run in this process; without one, the installed vendor roots
    are the candidates (``standard`` first); a legacy checkout with no roots falls back to
    ``standard`` (the handler still performs its own runtime check).
    """
    pin = normalize_flavor(pinned_flavor)
    if pin is not None:
        return (pin,)
    runtime = normalize_flavor(runtime_flavor)
    if runtime is not None:
        return (runtime,)
    installed = _normalize_flavors(installed_flavors) or ()
    if installed:
        return installed
    return (FLAVOR_STANDARD,)


@dataclass(frozen=True)
class PreflightDecision:
    requested: str
    resolved: str
    reason: str
    arch: str | None = None
    frames: int | None = None
    fast_total_s: float | None = None
    best_total_s: float | None = None
    #: Concrete stack the resolved mode maps to (``fast`` -> rtx, ``best`` -> standard).
    flavor: str | None = None
    #: True when a compatible engine was already cached for the chosen flavor; the estimate was skipped.
    cache_hit: bool = False
    #: 0.0 on a cache hit (nothing to build); None when no build-wait split was computed.
    build_wait_s: float | None = None
    #: Flavors the policy was told are selectable in this process (None = caller did not say).
    available_flavors: tuple[str, ...] | None = None
    #: Normalized NVIDIA generation used for anchor lookup, if known.
    generation: str | None = None
    #: True when the strict-fp32 routing/guard applies to this model (e.g. NAFNet).
    strict_fp32: bool = False


def _anchor(arch_name: str | None, params: int | None, generation: str | None = None):
    gen = normalize_generation(generation)
    anchors = None
    if gen is not None:
        gen_table = _GENERATION_PROFILES.get(gen)
        if gen_table:
            anchors = gen_table.get(arch_name or "")
    if not anchors:
        anchors = _PROFILES.get(arch_name or "")
    if not anchors:
        return None
    if params:
        return min(anchors, key=lambda a: abs(a[0] - int(params)))
    return anchors[-1]


def _scale(width: int | None, height: int | None) -> float:
    try:
        if width and height and int(width) > 0 and int(height) > 0:
            return (int(width) * int(height)) / float(_ANCHOR_PX)
    except (TypeError, ValueError):
        pass
    return 1.0


def _positive_finite(value: object) -> float | None:
    """A finite positive number, or None for non-finite/non-positive/wrong-type input."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _scale_for(value: object, flavor: str) -> float:
    raw = value.get(flavor) if isinstance(value, Mapping) else value
    number = _positive_finite(raw)
    return 1.0 if number is None else number


def _measured_for(mapping: object, flavor: str) -> float | None:
    if not isinstance(mapping, Mapping) or flavor not in mapping:
        return None
    raw = mapping.get(flavor)
    if isinstance(raw, bool) or not isinstance(raw, Real):
        return None
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0.0:
        return None
    return number


def _normalized_measured(mapping: object) -> dict[str, float] | None:
    if not isinstance(mapping, Mapping):
        return None
    normalized: dict[str, float] = {}
    for flavor in FLAVORS:
        value = _measured_for(mapping, flavor)
        if value is not None:
            normalized[flavor] = value
    return normalized or None


def _flavor_components(
    arch_name: str | None,
    params: int | None,
    width: int | None,
    height: int | None,
    frames: int,
    flavor: str,
    *,
    build_scale: object = 1.0,
    runtime_scale: object = 1.0,
    measured_build_s: object = None,
    measured_ms_per_frame: object = None,
    generation: str | None = None,
) -> tuple[float | None, float | None]:
    """(build_wait_s, total_s) for one flavor, after scales and measured overrides."""
    anchor = _anchor(arch_name, params, generation)
    anchor_build = anchor_ms = None
    if anchor is not None:
        _p, best_build, best_ms, fast_build, fast_ms = anchor
        if flavor == FLAVOR_RTX:
            anchor_build, anchor_ms = fast_build, fast_ms
        else:
            anchor_build, anchor_ms = best_build, best_ms

    factor = _scale(width, height)
    measured_build = _measured_for(measured_build_s, flavor)
    measured_ms = _measured_for(measured_ms_per_frame, flavor)

    if measured_build is not None:
        build_s = measured_build
    elif anchor_build is not None:
        build_s = anchor_build * factor * _scale_for(build_scale, flavor)
    else:
        build_s = None

    if measured_ms is not None:
        ms = measured_ms
    elif anchor_ms is not None:
        ms = anchor_ms * _scale_for(runtime_scale, flavor)
    else:
        ms = None

    if build_s is None or ms is None or frames <= 0:
        return build_s, None
    return build_s, build_s + frames * (ms / 1000.0)


def estimate(
    arch_name: str | None,
    params: int | None,
    width: int | None,
    height: int | None,
    frames: int | None,
    *,
    build_scale: float | Mapping[str, float] = 1.0,
    runtime_scale: float | Mapping[str, float] = 1.0,
    measured_build_s: Mapping[str, float] | None = None,
    measured_ms_per_frame: Mapping[str, float] | None = None,
    generation: str | None = None,
):
    """(fast_total_s, best_total_s) for `frames`, or None when the anchor lacks a side.

    ``build_scale``/``runtime_scale`` multiply the RTX (fast) and standard (best)
    reference build/runtime anchors; a mapping keys them by ``standard``/``rtx`` and a
    missing/invalid/non-positive entry means 1.0. Optional measured-history mappings
    (flavor -> seconds / milliseconds per frame) override the scaled anchor component
    and can supply a total for an unmeasured anchor when both components are known.
    """
    if not frames or int(frames) <= 0:
        return None
    n = int(frames)
    anchor = _anchor(arch_name, params, generation)
    _fast_wait, fast_total = _flavor_components(
        arch_name, params, width, height, n, FLAVOR_RTX,
        build_scale=build_scale, runtime_scale=runtime_scale,
        measured_build_s=measured_build_s, measured_ms_per_frame=measured_ms_per_frame,
        generation=generation,
    )
    _best_wait, best_total = _flavor_components(
        arch_name, params, width, height, n, FLAVOR_STANDARD,
        build_scale=build_scale, runtime_scale=runtime_scale,
        measured_build_s=measured_build_s, measured_ms_per_frame=measured_ms_per_frame,
        generation=generation,
    )
    if anchor is None and fast_total is None and best_total is None:
        return None
    return fast_total, best_total


def resolve_preflight(
    mode: str | None,
    arch_name: str | None = None,
    params: int | None = None,
    width: int | None = None,
    height: int | None = None,
    frames: int | None = None,
    *,
    available_flavors: Iterable[object] | None = None,
    cached_flavors: Iterable[object] | None = None,
    pinned_flavor: object | None = None,
    build_scale: float | Mapping[str, float] = 1.0,
    runtime_scale: float | Mapping[str, float] = 1.0,
    max_build_s: float | None = None,
    measured_build_s: Mapping[str, float] | None = None,
    measured_ms_per_frame: Mapping[str, float] | None = None,
    generation: str | None = None,
    strict_fp32: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> PreflightDecision:
    """Resolve the requested preflight mode to the concrete "fast" or "best" builder.

    Optional keyword inputs make the decision cache- and stack-aware while keeping the
    historical positional contract intact:

    * ``pinned_flavor`` (``RVE_TRT_FLAVOR=standard|rtx``) is a hard pin and is never switched;
    * ``cached_flavors`` names flavors with a compatible cached engine - a cache hit has
      build_wait 0 and wins before any estimate is computed;
    * ``available_flavors`` restricts the selectable stacks; a missing requested flavor
      falls back once with a reason naming the missing and used flavors;
    * ``build_scale``/``runtime_scale`` calibrate the RTX (fast) and standard (best) build
      and runtime anchors from another GPU (float or mapping keyed by flavor, default 1.0);
    * ``measured_build_s``/``measured_ms_per_frame`` mappings override the scaled anchor
      components (flavor -> seconds / ms per frame) and can give an unmeasured anchor a
      total when both components are known;
    * ``max_build_s`` caps auto's selected standard build wait; above it auto falls back
      to fast with a reason naming the budget. Forced modes, pins and cache hits are not
      subject to the budget.
    """
    requested = normalize_mode(mode)
    avail = _normalize_flavors(available_flavors)
    cached = _normalize_flavors(cached_flavors) or ()
    pin = normalize_flavor(pinned_flavor)
    measured_build = _normalized_measured(measured_build_s)
    measured_ms = _normalized_measured(measured_ms_per_frame)
    budget = _positive_finite(max_build_s)
    gen = normalize_generation(generation)
    strict = requires_strict_fp32(arch_name) if strict_fp32 is None else bool(strict_fp32)
    environ = os.environ if env is None else env
    calibrated = (
        any(_scale_for(build_scale, f) != 1.0 for f in FLAVORS)
        or any(_scale_for(runtime_scale, f) != 1.0 for f in FLAVORS)
        or measured_build is not None
        or measured_ms is not None
        or budget is not None
    )

    def estimate_totals():
        return estimate(
            arch_name, params, width, height, frames,
            build_scale=build_scale,
            runtime_scale=runtime_scale,
            measured_build_s=measured_build,
            measured_ms_per_frame=measured_ms,
            generation=gen,
        )

    def build_wait_for(flavor: str) -> float | None:
        if not calibrated or not frames:
            return None
        try:
            n = int(frames)
        except (TypeError, ValueError):
            return None
        if n <= 0:
            return None
        wait, _total = _flavor_components(
            arch_name, params, width, height, n, flavor,
            build_scale=build_scale, runtime_scale=runtime_scale,
            measured_build_s=measured_build, measured_ms_per_frame=measured_ms,
            generation=gen,
        )
        return wait

    def decision_for(resolved: str, reason: str, fast_total=None, best_total=None, *,
                     cache_hit: bool = False, flavor: str | None = None) -> PreflightDecision:
        concrete = flavor or pin or MODE_TO_FLAVOR[resolved]
        if cache_hit:
            wait = 0.0
        elif calibrated:
            wait = build_wait_for(concrete)
        else:
            wait = None
        return PreflightDecision(
            requested,
            resolved,
            reason,
            arch_name,
            frames,
            fast_total,
            best_total,
            flavor=concrete,
            cache_hit=cache_hit,
            build_wait_s=wait,
            available_flavors=avail,
            generation=gen,
            strict_fp32=strict,
        )

    def choose_cached(preferred: str | None) -> str | None:
        usable = [f for f in cached if avail is None or f in avail]
        if not usable:
            return None
        if preferred in usable:
            return preferred
        if FLAVOR_STANDARD in usable:
            return FLAVOR_STANDARD
        return usable[0]

    strict_note = ""
    if strict:
        if pin == FLAVOR_RTX:
            strict_note = (
                f"; strict-fp32: TensorRT-RTX allowed only with "
                f"{NVIDIA_TF32_OVERRIDE_ENV}=0 at build and execution"
            )
        elif pin == FLAVOR_STANDARD:
            strict_note = "; strict-fp32: standard TensorRT with TF32 disabled"

    if pin is not None:
        if strict and pin == FLAVOR_RTX:
            refusal = strict_fp32_rtx_refusal(arch_name, pin, environ, strict_fp32=strict)
            if refusal is not None:
                raise StrictFp32RefusalError(refusal)
        mode_for_pin = FLAVOR_TO_MODE[pin]
        pin_missing = avail is not None and pin not in avail
        if pin_missing:
            # The pinned stack is not installed: a leftover engine file for it cannot run, so do
            # not report a cache hit; the pin is still never switched.
            fast_total, best_total = estimate_totals() or (None, None)
            return decision_for(
                mode_for_pin,
                f"RVE_TRT_FLAVOR={pin} pinned (pinned flavor is never switched); "
                f"{pin} TensorRT is not available{strict_note}",
                fast_total, best_total, flavor=pin,
            )
        if pin in cached:
            return decision_for(
                mode_for_pin,
                f"RVE_TRT_FLAVOR={pin} pinned; compatible cached {pin} engine found "
                f"(cache hit, no build wait){strict_note}",
                cache_hit=True, flavor=pin,
            )
        fast_total, best_total = estimate_totals() or (None, None)
        return decision_for(
            mode_for_pin,
            f"RVE_TRT_FLAVOR={pin} pinned (pinned flavor is never switched){strict_note}",
            fast_total, best_total, flavor=pin,
        )

    if strict:
        # Strict-fp32 models preempt the normal fast/RTX policy and the RTX cache: a cached
        # RTX engine built with TF32 on is not compatible with this strict path (its identity
        # carries the flag too). Standard TensorRT with disable_tf32=True is the measured
        # parity-preserving stack; RTX is allowed only under the process TF32 override.
        arch = arch_name or "unknown"
        standard_usable = avail is None or FLAVOR_STANDARD in avail
        if not standard_usable:
            if avail is not None and FLAVOR_RTX in avail and rtx_tf32_override_satisfied(environ):
                hit = choose_cached(FLAVOR_RTX)
                fast_total, best_total = estimate_totals() or (None, None)
                reason = (
                    f"strict-fp32 model {arch}: standard TensorRT is not available; "
                    f"TensorRT-RTX allowed with {NVIDIA_TF32_OVERRIDE_ENV}=0 at build and "
                    f"execution (measured parity-safe contract)"
                )
                if hit is not None:
                    return decision_for(
                        "fast",
                        f"{reason}; compatible cached {hit} engine found (cache hit, no build wait)",
                        cache_hit=True, flavor=FLAVOR_RTX,
                    )
                return decision_for("fast", reason, fast_total, best_total, flavor=FLAVOR_RTX)
            available_text = ", ".join(avail or ()) or "none"
            raise StrictFp32RefusalError(
                f"strict-fp32 model {arch}: standard TensorRT is not available "
                f"(available flavors: {available_text}); TensorRT-RTX without "
                f"{NVIDIA_TF32_OVERRIDE_ENV}=0 is TF32-divergent (measured 2026-12-21). "
                f"Install standard TensorRT, set {NVIDIA_TF32_OVERRIDE_ENV}=0 at build and "
                f"execution, or render {arch} with the PyTorch backend."
            )
        strict_prefix = (
            f"strict-fp32 model {arch}: routed to standard TensorRT with TF32 disabled "
            f"(requested {requested})"
        )
        if FLAVOR_STANDARD in cached:
            return decision_for(
                "best",
                f"{strict_prefix}; compatible cached standard engine found "
                f"(cache hit, no build wait)",
                cache_hit=True, flavor=FLAVOR_STANDARD,
            )
        fast_total, best_total = estimate_totals() or (None, None)
        return decision_for(
            "best", strict_prefix, fast_total, best_total, flavor=FLAVOR_STANDARD,
        )

    if requested in ("fast", "best"):
        target = MODE_TO_FLAVOR[requested]
        hit = choose_cached(target)
        if hit is not None:
            resolved = FLAVOR_TO_MODE[hit]
            reason = f"cached {hit} TensorRT engine found (cache hit, no build wait)"
            if hit != target:
                reason = (
                    f"cached {hit} TensorRT engine found (cache hit, no build wait); "
                    f"requested {target} has no cached engine"
                )
            return decision_for(resolved, reason, cache_hit=True, flavor=hit)
        fast_total, best_total = estimate_totals() or (None, None)
        if avail is not None and not avail:
            return decision_for(
                requested, "forced; no TensorRT stack is installed", fast_total, best_total,
            )
        if avail is not None and target not in avail:
            used = FLAVOR_STANDARD if FLAVOR_STANDARD in avail else avail[0]
            resolved = FLAVOR_TO_MODE[used]
            return decision_for(
                resolved,
                f"{requested} requests {target} TensorRT, but {target} is not available; "
                f"falling back to {used}",
                fast_total, best_total, flavor=used,
            )
        return decision_for(requested, "forced", fast_total, best_total)

    # auto: a compatible cached engine is detected BEFORE any build estimate.
    arch = arch_name or "unknown"
    hit = choose_cached(None)
    if hit is not None:
        resolved = FLAVOR_TO_MODE[hit]
        return decision_for(
            resolved,
            f"cached {hit} TensorRT engine found (cache hit, no build wait)",
            cache_hit=True, flavor=hit,
        )

    fast_total = best_total = None
    if not frames or int(frames) <= 0:
        base_resolved = "fast"
        base_reason = (
            f"no frame count for {arch}; conservative fallback (avoiding an unknown build wait)"
        )
    else:
        totals = estimate_totals()
        if totals is None:
            base_resolved = "fast"
            base_reason = (
                f"no measured build anchors for {arch}; conservative fallback "
                f"(avoiding an unknown build wait)"
            )
        else:
            fast_total, best_total = totals
            if fast_total is None:
                base_resolved = "best"
                base_reason = f"no fast-build anchor for {arch}; using best"
            elif best_total is None:
                base_resolved = "fast"
                base_reason = f"no standard-build anchor for {arch}; using fast"
            elif best_total < fast_total:
                base_resolved = "best"
                base_reason = "standard build pays back over the clip"
            else:
                base_resolved = "fast"
                base_reason = "standard build wait is not paid back over the clip"

        if budget is not None and base_resolved == "best":
            standard_wait = build_wait_for(FLAVOR_STANDARD)
            if standard_wait is not None and standard_wait > budget:
                base_resolved = "fast"
                base_reason = (
                    f"standard build wait {standard_wait:.2f}s exceeds max_build_s budget "
                    f"{budget:g}s; falling back to fast"
                )

    desired = MODE_TO_FLAVOR[base_resolved]
    if avail is not None and not avail:
        return decision_for(
            base_resolved, f"{base_reason}; no TensorRT stack is installed", fast_total, best_total,
        )
    if avail is not None and desired not in avail:
        used = FLAVOR_STANDARD if FLAVOR_STANDARD in avail else avail[0]
        resolved = FLAVOR_TO_MODE[used]
        return decision_for(
            resolved,
            f"{base_reason}; {desired} TensorRT is not available, falling back to {used}",
            fast_total, best_total, flavor=used,
        )
    return decision_for(base_resolved, base_reason, fast_total, best_total)


def format_decision(decision: PreflightDecision) -> str:
    """Human log line: the resolved mode and, when known, the rough total-time arithmetic."""
    parts = [f"preflight: {decision.requested} -> {decision.resolved} ({decision.reason})"]
    if decision.flavor:
        parts.append(f"flavor {decision.flavor}")
    if decision.arch:
        parts.append(decision.arch)
    if decision.generation:
        parts.append(f"generation {decision.generation}")
    if decision.frames:
        parts.append(f"{decision.frames} frames")
    if decision.cache_hit:
        parts.append("cache hit; build wait 0.0s")
    else:
        if decision.fast_total_s is not None:
            parts.append(f"fast~{decision.fast_total_s:.1f}s")
        if decision.best_total_s is not None:
            parts.append(f"best~{decision.best_total_s:.1f}s")
    return " | ".join(parts)
