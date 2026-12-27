"""Compatibility shim for `src.preview.timeline`.
The implementation moved to `src.preview.widgets.timeline` in W4 P1; this module re-exports its full
historical surface (public and private names) so existing imports and callers keep working.
Module-global monkeypatches must target the implementation module `src.preview.widgets.timeline`.
"""

from __future__ import annotations

from .widgets.timeline import (  # noqa: F401 - compatibility re-export surface
    math,
    time,
    replace,
    QEvent,
    QRectF,
    Qt,
    Signal,
    QBrush,
    QColor,
    QGuiApplication,
    QPainter,
    QPen,
    translatable_callback,
    ThemeManager,
    Slider,
    i18n,
    _telemetry,
    PreviewCommand,
    PreviewState,
    can_run,
    output_missing,
    TRACK_STEPS,
    MARKER_WIDTH,
    MARKER_ALPHA,
    SCRUBBER_DESCRIPTION,
    SCRUBBER_DESCRIPTION_KEY,
    RECENT_SCRUB_ACTIONS,
    SNAP_BACK_WINDOW_S,
    ASK_HOLD_WINDOW_S,
    DRAG_LOST_TICKS,
    TIMELINE_TOKENS,
    PRODUCED_ALPHA,
    format_content_time,
    output_unfinished,
    CLOCK_FIELDS,
    _clock_only_change,
    position_unprocessed,
    not_ready,
    _token,
    _log,
    _key_name,
    frame_step_for_event,
    FrameStepGuard,
    PreviewTimeline,
)
