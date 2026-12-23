"""One decoder frame delivered on the GUI thread, from the transport layer that produces it.

`ProcessTab` is a plain object, not a `QObject`, so a signal connected straight to one of its methods runs IN THE
EMITTING THREAD. With the compare's source decoder on its own `QThread` that meant `set_original` -> `update()` from a
worker thread: Qt's "Cannot make QOpenGLContext current in a different thread" and a dead window (measured
2026-11-26, the first run after the decoder was moved off the GUI thread). The relay LIVES in the GUI thread, so the
connection to it is queued and the callback runs where widgets may be touched.

It lived in `src/ui/tabs/ProcessTab.py` until the boundary wave (2026-12-11): a controller that needs the hop cannot
import the page module to get it. The relay knows nothing about the page - one callback, two slots - so it belongs to
the transport half of the preview package, beside the decoder whose thread it exists for.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Slot

__all__ = ["FrameRelay"]


class FrameRelay(QObject):
    """Deliver one decoder frame on the GUI thread."""

    def __init__(self, callback, *, report_event: str = "decode") -> None:
        super().__init__()
        self._callback = callback
        self._report_event = str(report_event)

    @Slot(str)
    def report(self, text: str) -> None:
        """One decoder trace line, delivered on the GUI thread (the decoder emits it from its own thread)."""
        try:
            from . import telemetry

            if telemetry.level() >= 2:
                telemetry.event(self._report_event, what=str(text))
        except Exception:
            pass

    @Slot(object)
    def deliver(self, frame) -> None:
        # The decoder's frame crossing into the GUI thread, BEFORE any crop or offer: the last place that can tell
        # "the decoder skipped this moment" from "the offer path dropped it". Both look identical in the register
        # (2026-11-27: `compare gap wanted=15.641` with no offer of 15.641 at all).
        try:
            from . import telemetry

            if telemetry.level() >= 2:
                telemetry.event("source delivered", pts=round(float(getattr(frame, "pts", 0.0) or 0.0), 3))
        except Exception:
            pass
        self._callback(frame)
