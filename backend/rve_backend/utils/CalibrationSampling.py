"""Pure content-eligibility, coverage and paired D1 share helpers for reuse calibration.

This module has no torch import and makes no GPU calls: it works on 2-D float luma
arrays in 8-bit Y units (0..255) so the eligibility filter can sit in the LR frame
path and be unit-tested on a torch-less interpreter. Integration (W3/W4) supplies
luma with the same decode/crop/range as the render's ``frame_tensor``.

Rejection reasons are stable ``("dark", "fade", "flat", "titles")`` strings so logs
and reports can count them without parsing prose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

# Alias for the fade denominator: identical frames give ratio 0, never a fade.
_FADE_EPS = 1e-9
_Z95 = 1.96


@dataclass(frozen=True)
class CalibrationSamplingConfig:
    """All eligibility and coverage thresholds in one frozen record (Y in 0..255)."""

    black_p95_max: float = 25.0
    black_pixel_max: float = 16.0
    black_frac_max: float = 0.85
    fade_ratio_min: float = 0.65
    flat_std_max: float = 12.0
    active_block: int = 16
    active_block_std_min: float = 6.0
    active_block_frac_min: float = 0.15
    title_black_max: float = 20.0
    title_dark_frac_min: float = 0.75
    title_active_frac_max: float = 0.15
    title_bright_gap_min: float = 40.0
    min_samples: int = 16
    max_observed: int = 64


@dataclass(frozen=True)
class FrameQuality:
    """Eligibility verdict and the measured Y statistics behind it."""

    eligible: bool
    dark: bool
    fade: bool
    flat: bool
    titles: bool
    reasons: Tuple[str, ...]
    metrics: Dict[str, float]


def _as_luma(array: Any) -> np.ndarray:
    """Coerce a 2-D or singleton-batch/channel luma array to a 2-D float64 Y frame.

    Singleton leading/trailing dims are squeezed, so ``(H, W)``, ``(1, H, W)``,
    ``(H, W, 1)`` and ``(1, 1, H, W)`` all mean the same frame. Anything that does
    not squeeze to 2-D (e.g. an ``(H, W, 3)`` RGB tensor) is rejected clearly:
    callers must supply luma, not RGB.
    """
    try:
        arr = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"luma must be a numeric array, got {type(array).__name__}") from exc
    squeezed = np.squeeze(arr)
    if squeezed.ndim != 2:
        raise ValueError(
            f"expected a 2-D luma frame (singleton batch/channel dims allowed), "
            f"got shape {tuple(arr.shape)}")
    if squeezed.size == 0 or squeezed.shape[0] == 0 or squeezed.shape[1] == 0:
        raise ValueError(f"empty luma frame {tuple(squeezed.shape)}")
    if not np.isfinite(squeezed).all():
        raise ValueError("luma contains NaN or infinite values")
    return squeezed


def assess_calibration_frame(
    luma: Any,
    previous_luma: Any = None,
    config: Optional[CalibrationSamplingConfig] = None,
) -> FrameQuality:
    """Classify one Y (0..255) frame for calibration eligibility.

    ``metrics`` holds the measured floats: ``mean``, ``p75``, ``p95``, ``p99``,
    ``black_frac`` (fraction of pixels < ``black_pixel_max``), ``title_dark_frac``
    (fraction < ``title_black_max``), ``std`` (population standard deviation,
    ddof=0), ``active_block_fraction`` (fraction of non-overlapping
    ``active_block`` x ``active_block`` blocks whose std > ``active_block_std_min``;
    the remainder outside the cropped block grid is ignored), ``fade_ratio``
    (0.0 when ``previous_luma`` is None) and ``title_bright_gap`` (``p99 - p75``).

    Rejection rules (Y in 0..255):

    * ``dark`` = ``p95 < black_p95_max`` or ``black_frac > black_frac_max``;
    * ``fade`` = only when ``previous_luma`` is supplied with the same shape and
      ``abs(mean(delta)) / (mean(abs(delta)) + eps) >= fade_ratio_min``;
    * ``flat`` = ``std < flat_std_max`` or ``active_block_fraction < active_block_frac_min``;
    * ``titles`` = ``title_dark_frac > title_dark_frac_min`` and
      ``active_block_fraction < title_active_frac_max`` and
      ``title_bright_gap >= title_bright_gap_min``.

    Detailed dark content, letterbox/pillarbox framing and grainy imagery are meant
    to pass: the dark rule only fires on a near-black or overwhelmingly black frame,
    and the active-block rule only needs a modest fraction of structured 16x16 blocks.
    """
    cfg = config if config is not None else CalibrationSamplingConfig()
    frame = _as_luma(luma)
    if cfg.active_block <= 0:
        raise ValueError(f"active_block must be positive, got {cfg.active_block}")

    p75, p95, p99 = (float(v) for v in np.percentile(frame, (75.0, 95.0, 99.0)))
    black_frac = float(np.mean(frame < cfg.black_pixel_max))
    title_dark_frac = float(np.mean(frame < cfg.title_black_max))
    std = float(np.std(frame))
    mean = float(np.mean(frame))

    block = int(cfg.active_block)
    bh = frame.shape[0] // block
    bw = frame.shape[1] // block
    if bh > 0 and bw > 0:
        cropped = frame[:bh * block, :bw * block].reshape(bh, block, bw, block)
        block_stds = np.std(cropped, axis=(1, 3))
        active_block_fraction = float(np.mean(block_stds > cfg.active_block_std_min))
    else:
        active_block_fraction = 0.0

    fade_ratio = 0.0
    if previous_luma is not None:
        prev = _as_luma(previous_luma)
        if prev.shape != frame.shape:
            raise ValueError(
                f"previous_luma shape {tuple(prev.shape)} does not match "
                f"luma shape {tuple(frame.shape)}")
        delta = frame - prev
        fade_ratio = float(
            abs(float(np.mean(delta))) / (float(np.mean(np.abs(delta))) + _FADE_EPS))

    title_bright_gap = p99 - p75
    dark = p95 < cfg.black_p95_max or black_frac > cfg.black_frac_max
    fade = previous_luma is not None and fade_ratio >= cfg.fade_ratio_min
    flat = std < cfg.flat_std_max or active_block_fraction < cfg.active_block_frac_min
    titles = (title_dark_frac > cfg.title_dark_frac_min
              and active_block_fraction < cfg.title_active_frac_max
              and title_bright_gap >= cfg.title_bright_gap_min)

    reasons = tuple(name for name, reject in (
        ("dark", dark), ("fade", fade), ("flat", flat), ("titles", titles)) if reject)
    metrics = {
        "mean": mean,
        "p75": p75,
        "p95": p95,
        "p99": p99,
        "black_frac": black_frac,
        "title_dark_frac": title_dark_frac,
        "std": std,
        "active_block_fraction": active_block_fraction,
        "fade_ratio": fade_ratio,
        "title_bright_gap": title_bright_gap,
    }
    return FrameQuality(
        eligible=not reasons,
        dark=dark,
        fade=fade,
        flat=flat,
        titles=titles,
        reasons=reasons,
        metrics=metrics,
    )


class CalibrationCoverage:
    """Bounded accounting of observed/admitted calibration frames and distinct shots.

    ``distinct_shots`` counts shot segments that contributed at least one admitted
    frame. It increments when the caller reports ``scene_cut=True`` (a new segment),
    or on the first admitted frame when no segment is open - the start of the stream
    or the first admission after a gap of rejected frames. Consecutive admitted frames
    within one segment stay in that segment; rejected frames before the first
    admission do not create a segment of their own.
    """

    def __init__(self, config: Optional[CalibrationSamplingConfig] = None):
        self.config = config if config is not None else CalibrationSamplingConfig()
        self._observed = 0
        self._accepted = 0
        self._distinct_shots = 0
        self._reason_counts: Dict[str, int] = {}
        self._last_quality: Optional[FrameQuality] = None
        self._shot_open = False
        self._rejected_gap = False

    def observe(self, quality: FrameQuality, *, scene_cut: bool = False) -> bool:
        """Record one observed calibration frame; True when admitted to the eligible population."""
        self._observed += 1
        self._last_quality = quality
        if quality.eligible:
            self._accepted += 1
        for reason in quality.reasons:
            self._reason_counts[reason] = self._reason_counts.get(reason, 0) + 1

        if scene_cut:
            self._distinct_shots += 1
            self._shot_open = True
            self._rejected_gap = False
        elif quality.eligible:
            if not self._shot_open or self._rejected_gap:
                self._distinct_shots += 1
            self._shot_open = True
            self._rejected_gap = False
        elif self._shot_open:
            self._rejected_gap = True
        return quality.eligible

    @property
    def accepted(self) -> int:
        return self._accepted

    @property
    def observed(self) -> int:
        return self._observed

    @property
    def distinct_shots(self) -> int:
        return self._distinct_shots

    def ready(self) -> bool:
        """Enough eligible frames for a calibration decision."""
        return self._accepted >= self.config.min_samples

    def fallback_allowed(self) -> bool:
        """Bounded patience reached: may fall back to the remaining candidates."""
        return self._observed >= self.config.max_observed

    def exhausted(self) -> bool:
        """Patience exhausted without reaching ``min_samples`` eligible frames."""
        return self._observed >= self.config.max_observed and not self.ready()

    def summary(self) -> Dict[str, Any]:
        """Machine-readable snapshot for calibration logs and reports.

        Keys: ``accepted``, ``observed``, ``distinct_shots``, ``reason_counts``
        (and its alias ``reasons``), ``ready``, ``fallback_allowed``,
        ``exhausted``, ``last_metrics`` (float dict of the last observed frame,
        empty when none) and ``last_quality`` (the last :class:`FrameQuality` or
        ``None``).
        """
        reasons = dict(self._reason_counts)
        metrics = dict(self._last_quality.metrics) if self._last_quality is not None else {}
        return {
            "accepted": self._accepted,
            "observed": self._observed,
            "distinct_shots": self._distinct_shots,
            "reason_counts": reasons,
            "reasons": reasons,
            "ready": self.ready(),
            "fallback_allowed": self.fallback_allowed(),
            "exhausted": self.exhausted(),
            "last_metrics": metrics,
            "last_quality": self._last_quality,
        }


def paired_share_summary(
    rows: Sequence[Tuple[float, bool, float, bool]],
    chosen_mean: Optional[float],
    chosen_coarse: Optional[float],
    *,
    margin: float = 0.05,
) -> Dict[str, Any]:
    """Paired D1 reuse-share comparison on a shared candidate-valid LR population.

    Each row is ``(lr_delta_mean, allowed_mean, lr_delta_coarse, allowed_coarse)``.
    A row reuses under a statistic iff ``allowed`` is True, the chosen threshold is
    not ``None``, and ``lr_delta <= chosen``. Per-row ``d_i`` is coarse reuse minus
    ``mean_abs`` reuse, so ``d_i in {-1, 0, 1}`` and
    ``delta = share_coarse - share_mean_abs = mean(d_i)``.

    ``se = sqrt(var(d_i) / n)`` uses the **sample variance** (denominator ``n - 1``,
    0 when ``n <= 1``); the reported 95% normal-approximation interval is
    ``delta +/- 1.96 * se``. ``recommend_coarse`` is ``n > 0 and delta >= margin``
    (D1's 5 percentage-point boundary; the CI is reported, not substituted for the
    decision).
    """
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "share_mean_abs": 0.0,
            "share_coarse": 0.0,
            "delta": 0.0,
            "discordant_coarse_only": 0,
            "discordant_mean_only": 0,
            "se": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "recommend_coarse": False,
        }
    diffs: list[int] = []
    mean_reuses = 0
    coarse_reuses = 0
    for lr_mean, allowed_mean, lr_coarse, allowed_coarse in rows:
        reuse_mean = (bool(allowed_mean) and chosen_mean is not None
                      and float(lr_mean) <= float(chosen_mean))
        reuse_coarse = (bool(allowed_coarse) and chosen_coarse is not None
                        and float(lr_coarse) <= float(chosen_coarse))
        mean_reuses += int(reuse_mean)
        coarse_reuses += int(reuse_coarse)
        diffs.append(int(reuse_coarse) - int(reuse_mean))
    share_mean_abs = mean_reuses / n
    share_coarse = coarse_reuses / n
    delta = sum(diffs) / n
    discordant_coarse_only = sum(1 for d in diffs if d == 1)
    discordant_mean_only = sum(1 for d in diffs if d == -1)
    if n > 1:
        var = sum((d - delta) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    return {
        "n": n,
        "share_mean_abs": share_mean_abs,
        "share_coarse": share_coarse,
        "delta": delta,
        "discordant_coarse_only": discordant_coarse_only,
        "discordant_mean_only": discordant_mean_only,
        "se": se,
        "ci_low": delta - _Z95 * se,
        "ci_high": delta + _Z95 * se,
        "recommend_coarse": bool(delta >= margin),
    }
