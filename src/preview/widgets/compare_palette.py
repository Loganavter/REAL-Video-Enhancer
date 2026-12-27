"""The compare boundary's palette: the toolkit's own tokens, resolved at paint time.

The transport bar owns the strip and the time display; the video pane keeps only the compare boundary (the ``sbs``
seam and the ``split`` divider). Its colours still resolve through ``ThemeManager`` rather than from literal RGBA
tuples, so a theme switch recolours the boundary together with the rest of the UI.

``STRIP_TOKENS`` names every colour role the compare boundary paints and ``strip_colours()`` resolves each one through
``ThemeManager`` at paint time. This module has no widget or page imports: it is the palette vocabulary shared by the
preview pane's HUD pass.
"""

from __future__ import annotations

from PySide6.QtGui import QColor

from sli_ui_toolkit.theme import ThemeManager

#: Every colour the compare boundary paints, by role. Nothing here is a literal RGBA.
STRIP_TOKENS = {
    # the groove the renderer has not reached yet - the slider's own unfilled track
    "track": "slider.track.unfilled",
    # the produced band - the toolkit's progress fill (the render head is the fill's own edge)
    "produced": "toast.progress.fill",
    # the playhead handle - the slider's thumb, outer fill (its accent inner square is the "produced" token)
    "playhead": "slider.thumb.outer",
    # the handle's outline/halo and the playhead line's backdrop - the slider groove's background token
    "playhead_outline": "slider.track.background",
    # the hover marker - the thumb colour, dimmed at paint time
    "hover": "slider.thumb.outer",
    # the blocked marker (past the produced edge) - Qt's `BrightText` is the palette's red in both themes
    "blocked": "BrightText",
    # the compare modes' divider - a separator, not part of the strip's bands. BRIGHT on purpose: the split rule and
    # its grip are the one control in a compare mode, and the theme's `separator.color` is dark - a dark rule on a dark
    # picture would be an invisible splitter (measured 2026-11-26). The 1 px `divider_outline` behind it keeps it
    # readable over a bright picture.
    "divider": "accent",
    # the divider's 1 px backdrop (and the split grip's edge): the groove's dark token, the same trick the playhead
    # uses so a bright rule stays readable over a bright picture
    "divider_outline": "slider.track.background",
}


def strip_colours() -> dict[str, QColor]:
    """Resolve every boundary colour from the active theme, by role (see ``STRIP_TOKENS``)."""
    theme = ThemeManager.get_instance()
    return {name: QColor(theme.get_color(token)) for name, token in STRIP_TOKENS.items()}


def rgba(colour: QColor, alpha: float | None = None) -> tuple[float, float, float, float]:
    """A theme colour as the HUD's straight-alpha floats; `alpha` (0..1) dims a marker without a new literal."""
    value = QColor(colour)
    if alpha is not None:
        value.setAlphaF(max(0.0, min(1.0, float(alpha))))
    return (value.redF(), value.greenF(), value.blueF(), value.alphaF())


__all__ = ["STRIP_TOKENS", "rgba", "strip_colours"]
