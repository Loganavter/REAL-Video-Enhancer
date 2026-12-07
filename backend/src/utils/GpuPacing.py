"""Give the desktop a slice of the GPU time back, one frame at a time.

Owner, 2026-12-07: "Проверяй всё" after the VRAM budget proved the card was never tight (peak 1.9 GiB of 16, ~13 GiB
free). There is no per-process GPU quota on Windows or Linux, so the only portable way to cap a CONTINUOUS inference
load is to leave a gap between frames: after a frame, sleep a percentage of the time that frame's own PROCESSING
took (after the read, the part that keeps the GPU busy). The desktop's compositor then gets scheduled between
kernels instead of starving for the whole render. A read-bound render (the reader is the slow half) already idles
the GPU and is therefore slowed less than the nominal share - measured 2026-12-07 on a 160x120 clip: 7.74 -> 8.30
ms/frame at 20 % (+7.2 %), because the read wait dominated the frame.

What this does and does not do:

* it caps the AVERAGE duty cycle (a 5 % yield makes the render ~5 % slower, i.e. the card idles 5 % of the wall time);
* it does NOT shorten a single long kernel - a tile that takes 200 ms still blocks the compositor for 200 ms. Tiling
  is the lever for that, and it is a separate decision;
* the picture is untouched: the yield happens after a frame has been written, never inside the model;
* `--benchmark` runs are never paced, so a speed measurement cannot be paced by accident.

The percentage comes from ``RVE_GPU_YIELD_PERCENT`` (0-50; 0 = off). The APP ships it at 5 % (the Advanced tab's
default); a standalone `rve-backend.py` run stays unpaced unless the env is set, so a CLI benchmark is never paced
by accident.
"""
from __future__ import annotations

import os
import time

#: The env var a host sets to turn the yield on, in percent of each frame's own time.
YIELD_ENV = "RVE_GPU_YIELD_PERCENT"
#: Off unless asked: a 5 % slower render is a product decision, not a default.
DEFAULT_PERCENT = 0.0
#: A yield above half the frame time would make the render slower than the desktop is worth.
MAX_PERCENT = 50.0


def yield_percent() -> float:
    """The configured yield, clamped to ``0..MAX_PERCENT``; garbage and negatives are 0 (off)."""
    raw = os.environ.get(YIELD_ENV, "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_PERCENT
    if not (value > 0.0):          # also catches NaN
        return DEFAULT_PERCENT
    return min(MAX_PERCENT, value)


def yield_seconds(elapsed_seconds: float, percent: float) -> float:
    """Sleep after a frame whose PROCESSING took *elapsed_seconds*: ``elapsed * percent / 100``."""
    try:
        elapsed = float(elapsed_seconds)
        share = float(percent)
    except (TypeError, ValueError):
        return 0.0
    if not (elapsed > 0.0) or not (share > 0.0):
        return 0.0
    return elapsed * min(share, MAX_PERCENT) / 100.0


def pace(elapsed_seconds: float) -> float:
    """Sleep the configured share of *elapsed_seconds* and return the slept seconds (0 when off).

    Called between frames only: never while the reader is paused (the loop already sleeps there) and never inside a
    model call, so no timestamp, frame or picture can move because of it.
    """
    share = yield_seconds(elapsed_seconds, yield_percent())
    if share > 0.0:
        time.sleep(share)
    return share
