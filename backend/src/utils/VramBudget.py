"""A VRAM headroom budget for the render backend (trial, owner 2026-12-07).

The desktop freezes while the backend infers. Neither Windows nor Linux gives one
process a VRAM quota, so this follows the mechanism other projects actually use:
leave the desktop headroom and bound OUR OWN allocator. ComfyUI unloads models
down to ``0.8 GiB + --reserve-vram`` (default 400 MiB, 600 MiB on Windows);
chaiNNer caps PyTorch at ~75-80% of the heap and its NCNN path at 80% of the
Vulkan heap. Neither caps compute - memory headroom only.

This module does not cap compute, change a picture, add a CLI flag or tile
anything. The one ``vram:`` line it logs per render is the measurement that
decides whether VRAM was the problem in the first place.

torch is imported LAZILY: the module imports in a plain interpreter with no
torch and no GPU, so the arithmetic and the log line can be proved offscreen.
"""
from __future__ import annotations

import math
import os

from .Util import log

GIB = 1024 ** 3
#: Keep at least this much for the desktop (ComfyUI's floor is smaller; the owner's
#: trial starts here so the line itself says what was reserved).
FLOOR_BYTES = int(1.5 * GIB)
#: Fraction of total VRAM that is reserved when no override is given (chaiNNer's
#: 75-80% cap leaves 20-25%; 8% is the smaller, measured-side trial value).
RESERVE_PERCENT = 8
#: Env override, in GiB. A positive, finite float; anything else is ignored.
RESERVE_ENV = "RVE_VRAM_RESERVE_GB"
#: Never starve the allocator, even on a tiny card or a very large override.
MIN_TORCH_FRACTION = 0.20


def reserve_bytes(total: int) -> int:
    """Bytes kept free for the desktop: ``max(1.5 GiB, 8% of total)``.

    ``RVE_VRAM_RESERVE_GB`` replaces the whole result when it is a positive,
    finite float (in GiB); garbage, zero, negative, NaN and inf are ignored so a
    stray env value cannot turn the reserve into nonsense. The caller's ``total``
    is bytes; ``0``/negative just yields the floor.
    """
    override = os.environ.get(RESERVE_ENV)
    if override is not None:
        try:
            gib = float(override)
        except (TypeError, ValueError):
            gib = 0.0
        if math.isfinite(gib) and gib > 0.0:
            return max(1, int(gib * GIB))
    return max(FLOOR_BYTES, int(total) * RESERVE_PERCENT // 100)


def probe() -> tuple[int, int] | None:
    """``(total, free)`` bytes from ``torch.cuda.mem_get_info()``, or ``None``.

    ``None`` covers every "there is no usable CUDA VRAM to budget": CPU/MPS/XPU
    runs, CUDA built but unavailable, ROCm/container failures, and any raise from
    either call. This never raises and never logs - it is a one-line probe, not a
    place for a backend failure to start.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        # ``mem_get_info`` returns ``(free, total)`` - PyTorch's own docstring says "free and total"
        # (``torch/cuda/memory.py``), and the measured tuple on the owner's card is (14536 MiB free,
        # 15992 MiB total) matching ``get_device_properties().total_memory``. The tuple is re-ordered
        # here so this module's contract stays ``(total, free)``.
        free, total = torch.cuda.mem_get_info()
        return int(total), int(free)
    except Exception:
        return None


def torch_fraction(total: int) -> float:
    """Maximum fraction of ``total`` VRAM the torch caching allocator may use.

    ``max(0.20, (total - reserve) / total)``: leave :func:`reserve_bytes` for the
    desktop, but never let a very large reserve starve torch below 20%. A
    non-positive ``total`` (no probe result should reach here) gets the floor.
    """
    total = int(total)
    if total <= 0:
        return MIN_TORCH_FRACTION
    return max(MIN_TORCH_FRACTION, (total - reserve_bytes(total)) / total)


def log_budget(label: str) -> None:
    """Write the one per-render ``vram:`` line through the backend's ``log``.

    ``label`` says where in the render the reading was taken (the caller passes
    ``"vram before engine"``). The numbers are GiB to two decimals, so a live
    render's tail can be read against the desktop's own free VRAM. No exception
    escapes: a failed probe is itself a line, not a crash.
    """
    info = probe()
    if info is None:
        log("vram: probe unavailable")
        return
    total, free = info
    log(f"vram: total={total / GIB:.2f}G free={free / GIB:.2f}G "
        f"reserve={reserve_bytes(total) / GIB:.2f}G ({label})")
