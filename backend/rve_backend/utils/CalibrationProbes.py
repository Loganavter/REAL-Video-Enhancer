"""Deterministic planner for calibration probe bursts (W2 of the reuse calibration sampling plan).

The integration wave decodes and renders the frames; this module only decides *where* the
shared high-resolution calibration bursts go and how many the frame budget allows. It is
pure Python (no torch, numpy, ffmpeg, subprocess, randomness or filesystem access) so the
plan can be audited in a torch-less cell and replayed bit-identically by the renderer.

A burst is a run of consecutive 0-based frame indices. ``burst_frames=5`` is the chain-4
certification length: five consecutive frames let both candidate gates exercise chain
depths 1..4 on the same shared HR outputs. Callers may ask for a longer burst; the planner
only requires ``burst_frames >= 2``.

Validation and disable rules
----------------------------

Invalid numeric inputs raise ``ValueError`` (they are caller/programmer errors, not video
properties): non-finite or non-positive ``duration_s``/``fps``/``frame_count``, non-integer
``frame_count``/``max_model_frames``/``burst_frames``, non-finite or negative
``min_duration_s``/``budget_s``, negative ``max_model_frames``, ``burst_frames < 2``, content
bounds outside ``0 <= content_lo < content_hi <= 1``, and non-finite or non-positive
``model_seconds_per_frame``.

Valid inputs that admit no probe return a disabled :class:`ProbePlan` with empty ``bursts``
and ``positions_s`` and one stable reason, checked in this exact order:

1. ``short_clip`` - ``duration_s < min_duration_s``;
2. ``too_few_frames`` - ``frame_count < burst_frames``;
3. ``no_bursts`` - ``max_model_frames // burst_frames < 1``;
4. ``budget`` - both ``model_seconds_per_frame`` and ``budget_s`` were supplied and
   ``floor(budget_s / (burst_frames * model_seconds_per_frame)) == 0``.

Otherwise ``reason == "ok"`` and ``burst_count = max_model_frames // burst_frames``, capped
by the budget quotient when both cost inputs are given.

Placement
---------

Burst starts are evenly spaced across ``[content_lo * duration_s, content_hi * duration_s]``
using half-step offsets ``lo_s + (i + 0.5) * span / burst_count``, so the first and last
start stay inside the content window (no probe lands on the leading/trailing black edge).
Each timestamp is converted with ``round(position_s * fps)`` (Python round-half-to-even,
deterministic) and clamped to ``[0, frame_count - burst_frames]``. ``positions_s`` records
the *actual* clamped start frame as ``start_frame / fps``, so ``positions_s[i]`` is exactly
the timestamp of ``bursts[i][0]`` and ``len(positions_s) == len(bursts)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ProbePlan:
    """Immutable calibration probe plan; ``bursts``/``positions_s`` are empty when disabled."""

    enabled: bool
    reason: str
    duration_s: float
    fps: float
    total_frames: int
    burst_frames: int
    bursts: tuple[tuple[int, ...], ...]
    positions_s: tuple[float, ...]
    max_model_frames: int
    budget_s: Optional[float]
    model_seconds_per_frame: Optional[float]


def _finite_float(name: str, value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _finite_int(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    number = _finite_float(name, value)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(number)


def _optional_nonneg_float(name: str, value: object) -> Optional[float]:
    if value is None:
        return None
    number = _finite_float(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _disabled(
    reason: str,
    duration_s: float,
    fps: float,
    frame_count: int,
    burst_frames: int,
    max_model_frames: int,
    budget_s: Optional[float],
    model_seconds_per_frame: Optional[float],
) -> ProbePlan:
    return ProbePlan(
        enabled=False,
        reason=reason,
        duration_s=duration_s,
        fps=fps,
        total_frames=frame_count,
        burst_frames=burst_frames,
        bursts=(),
        positions_s=(),
        max_model_frames=max_model_frames,
        budget_s=budget_s,
        model_seconds_per_frame=model_seconds_per_frame,
    )


def plan_calibration_probes(
    duration_s: float,
    fps: float,
    frame_count: int,
    *,
    min_duration_s: float = 20.0,
    max_model_frames: int = 24,
    burst_frames: int = 5,
    content_lo: float = 0.05,
    content_hi: float = 0.95,
    model_seconds_per_frame: Optional[float] = None,
    budget_s: Optional[float] = None,
) -> ProbePlan:
    """Plan deterministic, chain-capable HR calibration bursts.

    Raises ``ValueError`` for invalid numeric inputs; otherwise returns a frozen
    :class:`ProbePlan` whose disable reason follows the documented check order.
    """
    duration_s = _finite_float("duration_s", duration_s)
    fps = _finite_float("fps", fps)
    frame_count = _finite_int("frame_count", frame_count)
    min_duration_s = _finite_float("min_duration_s", min_duration_s)
    max_model_frames = _finite_int("max_model_frames", max_model_frames)
    burst_frames = _finite_int("burst_frames", burst_frames)
    content_lo = _finite_float("content_lo", content_lo)
    content_hi = _finite_float("content_hi", content_hi)
    budget_s = _optional_nonneg_float("budget_s", budget_s)
    model_seconds_per_frame = (None if model_seconds_per_frame is None
                               else _finite_float("model_seconds_per_frame", model_seconds_per_frame))

    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s!r}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps!r}")
    if frame_count <= 0:
        raise ValueError(f"frame_count must be > 0, got {frame_count!r}")
    if min_duration_s < 0.0:
        raise ValueError(f"min_duration_s must be >= 0, got {min_duration_s!r}")
    if max_model_frames < 0:
        raise ValueError(f"max_model_frames must be >= 0, got {max_model_frames!r}")
    if burst_frames < 2:
        raise ValueError(f"burst_frames must be >= 2, got {burst_frames!r}")
    if not (0.0 <= content_lo < content_hi <= 1.0):
        raise ValueError(
            f"content bounds must satisfy 0 <= content_lo < content_hi <= 1, "
            f"got ({content_lo!r}, {content_hi!r})")
    if model_seconds_per_frame is not None and model_seconds_per_frame <= 0.0:
        raise ValueError(
            f"model_seconds_per_frame must be > 0 when supplied, got {model_seconds_per_frame!r}")

    def disabled(reason: str) -> ProbePlan:
        return _disabled(reason, duration_s, fps, frame_count, burst_frames,
                         max_model_frames, budget_s, model_seconds_per_frame)

    # Disable check order: short_clip -> too_few_frames -> no_bursts -> budget.
    if duration_s < min_duration_s:
        return disabled("short_clip")
    if frame_count < burst_frames:
        return disabled("too_few_frames")
    burst_count = max_model_frames // burst_frames
    if burst_count < 1:
        return disabled("no_bursts")
    if budget_s is not None and model_seconds_per_frame is not None:
        burst_count = min(burst_count,
                          math.floor(budget_s / (burst_frames * model_seconds_per_frame)))
        if burst_count < 1:
            return disabled("budget")

    lo_s = content_lo * duration_s
    hi_s = content_hi * duration_s
    step = (hi_s - lo_s) / burst_count
    max_start = frame_count - burst_frames
    bursts: list[tuple[int, ...]] = []
    positions_s: list[float] = []
    for i in range(burst_count):
        position_s = lo_s + (i + 0.5) * step
        start_frame = min(max_start, max(0, int(round(position_s * fps))))
        bursts.append(tuple(range(start_frame, start_frame + burst_frames)))
        positions_s.append(start_frame / fps)

    return ProbePlan(
        enabled=True,
        reason="ok",
        duration_s=duration_s,
        fps=fps,
        total_frames=frame_count,
        burst_frames=burst_frames,
        bursts=tuple(bursts),
        positions_s=tuple(positions_s),
        max_model_frames=max_model_frames,
        budget_s=budget_s,
        model_seconds_per_frame=model_seconds_per_frame,
    )
