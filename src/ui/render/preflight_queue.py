"""Queue-aware frame count for the automatic preflight choice.

An engine is built once and reused by later queue rows with the same model, backend, resolution and tiling settings.
The preflight break-even compares the build wait against frames x per-frame time, so a batch of short clips that
shares one engine should be judged by their total frame count rather than one clip alone.
"""

from __future__ import annotations


def _frames(options) -> int:
    try:
        return max(0, int(getattr(options, "videoFrameCount", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _identity(options):
    """The facts that give two rows the same engine cache entry (or the same build)."""
    if not (getattr(options, "upscaleModelFile", None) or getattr(options, "denoiseModelFile", None)
            or getattr(options, "deblurModelFile", None) or getattr(options, "decompressModelFile", None)):
        return None
    backend = str(getattr(options, "backend", "") or "").lower()
    if backend.startswith("pytorch"):
        backend = "pytorch"
    return (
        backend,
        getattr(options, "upscaleModelFile", None),
        getattr(options, "upscaleModelArch", None),
        getattr(options, "denoiseModelFile", None),
        getattr(options, "deblurModelFile", None),
        getattr(options, "decompressModelFile", None),
        int(getattr(options, "videoWidth", 0) or 0),
        int(getattr(options, "videoHeight", 0) or 0),
        bool(getattr(options, "tilingEnabled", False)),
        str(getattr(options, "tilesize", "") or ""),
        getattr(options, "overrideUpscaleScale", None),
    )


def shared_engine_pending_frames(current, rows) -> int:
    """Frames elsewhere in the queue with the same engine, added to the current clip's frame count.

    The pass runs one row at a time; summing the whole batch (earlier done rows, the current render and later pending
    rows) keeps every job of a same-engine batch making the same automatic choice even after earlier rows finish.
    Cancelled/failed rows did not contribute rendered output and are excluded. Different resolution/model/tiling is a
    different engine and does not count.
    """
    identity = _identity(current)
    if identity is None:
        return 0
    total = 0
    for row in rows or ():
        if row is current:
            continue
        state = getattr(row, "state", None)
        status = str(getattr(state, "status", "pending") or "pending")
        if status not in ("pending", "rendering", "done"):
            continue
        if _identity(row) != identity:
            continue
        total += _frames(row)
    return total
