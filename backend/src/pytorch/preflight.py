"""Preflight engine-build mode: TensorRT-RTX fast build vs standard TensorRT best runtime.

The measured trade on RTX 4060 Ti (harness trt-opt-levels + 2026-12-18 remeasure):

    model                 standard TRT build   RTX build   standard ms   RTX ms
    RealESRGAN Compact    38.03 s               1.43 s      10.82         20.17
    ESRGAN 64nf23nb       1693.2 s              14.3 s      416.70        660.33
    OmniSR 64nf5nr        2636.9 s              14.6 s      278.10        327.04
    SCUNet                1022.3 s              23.9 s      175.86        123.63
    DRUNet                ~983 s (720p)          2.0 s      62.2          79.7
    SwinIR-M              unknown               30.9 s      unknown       1772.6
    DAT                   unknown               68.0 s      unknown       3606.1

"fast" is the RTX builder (seconds to build, usually a little slower per frame);
"best" is the full TensorRT builder (minutes to hours to build, usually faster per frame).
"auto" is a rough total-time estimate for the clip: build wait + frames x per-frame time.
If the model or its standard-TensorRT build/runtime is unmeasured, "auto" picks "fast",
because an unknown wait is the worst thing to make the user sit through.

Cache-aware policy: the caller can state which TensorRT flavors are available in this
process and which flavors already have a compatible cached engine. A cache hit is decided
before any build estimate: there is no build wait for that flavor, so it is preferred over
building the other stack (unless RVE_TRT_FLAVOR pins a flavor, which is never switched).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

MODES = ("auto", "fast", "best")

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
        (603532, 38.03, 10.82, 1.43, 20.17),
    ],
    "ESRGAN": [
        (16700867, 1693.214, 416.70, 14.32, 660.33),
    ],
    "OmniSR": [
        (805376, 2636.874, 278.10, 14.64, 327.04),
    ],
    "SCUNet": [
        (17946072, 1022.306, 175.86, 23.90, 123.63),
    ],
    "DRUNet": [
        # 720p anchors divided by 2.248 (pixels relative to 854x480) to state one shape.
        (32640960, 437.0, 27.66, 0.91, 35.42),
    ],
    "SwinIR": [
        (11723659, None, None, 30.90, 1772.62),
        (932328, None, None, 20.08, 339.64),
    ],
    "DAT": [
        (11220231, None, None, 67.99, 3606.14),
    ],
}


def normalize_mode(value: str | None) -> str:
    """A stored/requested mode as one of MODES; unknown values mean "auto"."""
    text = str(value or "").strip().lower()
    return text if text in MODES else "auto"


def normalize_flavor(value: object) -> str | None:
    """``standard``/``rtx`` or None for auto/unknown (policy input, never raises)."""
    text = str(value or "").strip().lower()
    return text if text in FLAVORS else None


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


def _anchor(arch_name: str | None, params: int | None):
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


def estimate(arch_name: str | None, params: int | None, width: int | None, height: int | None,
             frames: int | None):
    """(fast_total_s, best_total_s) for `frames`, or None when the anchor lacks a side."""
    anchor = _anchor(arch_name, params)
    if anchor is None or not frames or int(frames) <= 0:
        return None
    _params, best_build, best_ms, fast_build, fast_ms = anchor
    factor = _scale(width, height)
    n = int(frames)
    fast_total = (fast_build * factor + n * (fast_ms / 1000.0)) if fast_build is not None and fast_ms is not None else None
    best_total = (best_build * factor + n * (best_ms / 1000.0)) if best_build is not None and best_ms is not None else None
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
) -> PreflightDecision:
    """Resolve the requested preflight mode to the concrete "fast" or "best" builder.

    Optional keyword inputs make the decision cache- and stack-aware while keeping the
    historical positional contract intact:

    * ``pinned_flavor`` (``RVE_TRT_FLAVOR=standard|rtx``) is a hard pin and is never switched;
    * ``cached_flavors`` names flavors with a compatible cached engine - a cache hit has
      build_wait 0 and wins before any estimate is computed;
    * ``available_flavors`` restricts the selectable stacks; a missing requested flavor
      falls back once with a reason naming the missing and used flavors.
    """
    requested = normalize_mode(mode)
    avail = _normalize_flavors(available_flavors)
    cached = _normalize_flavors(cached_flavors) or ()
    pin = normalize_flavor(pinned_flavor)

    def decision_for(resolved: str, reason: str, fast_total=None, best_total=None, *,
                     cache_hit: bool = False, flavor: str | None = None) -> PreflightDecision:
        concrete = flavor or pin or MODE_TO_FLAVOR[resolved]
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
            build_wait_s=0.0 if cache_hit else None,
            available_flavors=avail,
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

    if pin is not None:
        mode_for_pin = FLAVOR_TO_MODE[pin]
        pin_missing = avail is not None and pin not in avail
        if pin_missing:
            # The pinned stack is not installed: a leftover engine file for it cannot run, so do
            # not report a cache hit; the pin is still never switched.
            fast_total, best_total = estimate(arch_name, params, width, height, frames) or (None, None)
            return decision_for(
                mode_for_pin,
                f"RVE_TRT_FLAVOR={pin} pinned (pinned flavor is never switched); "
                f"{pin} TensorRT is not available",
                fast_total, best_total, flavor=pin,
            )
        if pin in cached:
            return decision_for(
                mode_for_pin,
                f"RVE_TRT_FLAVOR={pin} pinned; compatible cached {pin} engine found "
                f"(cache hit, no build wait)",
                cache_hit=True, flavor=pin,
            )
        fast_total, best_total = estimate(arch_name, params, width, height, frames) or (None, None)
        return decision_for(
            mode_for_pin,
            f"RVE_TRT_FLAVOR={pin} pinned (pinned flavor is never switched)",
            fast_total, best_total, flavor=pin,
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
        fast_total, best_total = estimate(arch_name, params, width, height, frames) or (None, None)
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
        totals = estimate(arch_name, params, width, height, frames)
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
