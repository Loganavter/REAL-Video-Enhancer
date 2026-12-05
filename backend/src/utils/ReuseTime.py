"""The time a gate-REUSED picture carries: the source frame's own, never the cached picture's.

Why this is a module and not a line inside `RenderVideo`. A reused picture is the cache's last rendered frame - it
carries the pts of the frame it was RENDERED from. Emitting that number as the output frame's name made the render's
CFR filler read every reuse as a hole (`missing = round(delta*fps) - 1`) and write a held duplicate for it: measured
2026-12-03 on a 493-frame CFR source with temporal reuse on - 630 output frames (142 reuses, 137 extra) and a
`.srcpts` sidecar that stepped BACKWARD 107 times. The container of that output ran to 26.276 s while its content
ended at 20.395 s, so the queue pane's scrub past the real content had no frame to answer with and the press never
settled (owner: *"сик вообще не работает"*).

The rule is one sentence and pure, so it lives here where the portable interpreter can test it without torch.
"""

from __future__ import annotations

__all__ = ["stamp_reuse"]


def stamp_reuse(source_frame, emitted):
    """Give `emitted` the SOURCE frame's pts; `None` (no cache, no picture) stays `None`.

    `source_frame` is the frame the gate judged - the moment this output frame stands for. A frame without a pts is
    left alone: an anonymous picture is the honest state for a stream that names none.
    """
    if emitted is None:
        return None
    pts = getattr(source_frame, "pts", None)
    if pts is not None:
        emitted.pts = pts
    return emitted
