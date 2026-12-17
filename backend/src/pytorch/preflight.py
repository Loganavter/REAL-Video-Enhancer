"""Preflight engine-build mode: TensorRT-RTX fast build vs standard TensorRT best runtime.

The measured trade on RTX 4060 Ti (harness trt-opt-levels + 2026-12-17 RTX runs):

    model                 standard TRT build   RTX build   standard ms   RTX ms
    RealESRGAN Compact    73.5 s                1.35 s      9.45          18.99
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
"""

from __future__ import annotations

from dataclasses import dataclass

MODES = ("auto", "fast", "best")

#: All anchors are stated at one shape and scaled by pixel count (rough linear estimate).
_ANCHOR_PX = 854 * 480

#: arch -> list of (params, best_build_s, best_ms, fast_build_s, fast_ms) at 854x480.
#: None for best_* means the standard build was never measured (or never finished).
_PROFILES: dict[str, list[tuple[int, float | None, float | None, float | None, float | None]]] = {
    "RealESRGAN Compact": [
        (603532, 73.49, 9.45, 1.35, 18.99),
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


@dataclass(frozen=True)
class PreflightDecision:
    requested: str
    resolved: str
    reason: str
    arch: str | None = None
    frames: int | None = None
    fast_total_s: float | None = None
    best_total_s: float | None = None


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
) -> PreflightDecision:
    """Resolve the requested preflight mode to the concrete "fast" or "best" builder."""
    requested = normalize_mode(mode)
    if requested in ("fast", "best"):
        fast_total, best_total = estimate(arch_name, params, width, height, frames) or (None, None)
        return PreflightDecision(requested, requested, "forced", arch_name, frames, fast_total, best_total)

    arch = arch_name or "unknown"
    if not frames or int(frames) <= 0:
        return PreflightDecision(requested, "fast", f"no frame count for {arch}; avoiding an unknown build wait",
                                 arch_name, frames)
    totals = estimate(arch_name, params, width, height, frames)
    if totals is None:
        return PreflightDecision(requested, "fast", f"no measured build anchors for {arch}; avoiding an unknown build wait",
                                 arch_name, frames)
    fast_total, best_total = totals
    if fast_total is None:
        return PreflightDecision(requested, "best", f"no fast-build anchor for {arch}; using best", arch_name, frames)
    if best_total is None:
        return PreflightDecision(requested, "fast", f"no standard-build anchor for {arch}; using fast",
                                 arch_name, frames, fast_total, best_total)
    if best_total < fast_total:
        return PreflightDecision(requested, "best", "standard build pays back over the clip", arch_name, frames,
                                 fast_total, best_total)
    return PreflightDecision(requested, "fast", "standard build wait is not paid back over the clip", arch_name,
                             frames, fast_total, best_total)


def format_decision(decision: PreflightDecision) -> str:
    """Human log line: the resolved mode and, when known, the rough total-time arithmetic."""
    parts = [f"preflight: {decision.requested} -> {decision.resolved} ({decision.reason})"]
    if decision.arch:
        parts.append(decision.arch)
    if decision.frames:
        parts.append(f"{decision.frames} frames")
    if decision.fast_total_s is not None:
        parts.append(f"fast~{decision.fast_total_s:.1f}s")
    if decision.best_total_s is not None:
        parts.append(f"best~{decision.best_total_s:.1f}s")
    return " | ".join(parts)
