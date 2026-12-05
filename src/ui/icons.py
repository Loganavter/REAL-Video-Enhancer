"""One themed-vector icon resolver for the whole app.

The app's SVG set (`icons/*.svg`, 289 files) is drawn for the DARK theme: every glyph strokes white. A single flat
directory is fine - BlinkTable does the same and lets the toolkit's `IconService` pick `dark/` or `light/` when a set
ships both - but a white glyph on the light theme's plates is literally invisible on a beige rail, on a white capsule, on
a white field.

What matters, and what this module owns, is that an icon is resolved the SAME way everywhere:

* **vector, per request**: a `QIcon` built from one rasterized pixmap answers every size with that pixmap (measured:
  `pixmap(48)` -> 24x24), so at 1.5/2.0 scale the glyph is drawn small and blurry inside its control - the owner's
  "иконки не влазят в размеры контролов". The engine below asks the SVG renderer for the size the painter wants.
* **theme ink**: the glyph is recoloured with the theme's text token, so one file serves both themes.

Two private copies of this engine existed (`src/ui/shell/window.py::_themed_icon` for the rail,
`src/ui/preview/controls.py::_TintedGlyphEngine` for the preview toolbar); this is the one they both delegate to, so a
third control cannot invent a third resolution.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPixmap


class GlyphEngine(QIconEngine):
    """An SVG-backed `QIcon` painted in ONE ink colour, rendered at whatever size is asked for."""

    def __init__(self, source: str | QByteArray, colour: QColor) -> None:
        super().__init__()
        self._source = source
        self._colour = QColor(colour)

    def clone(self) -> "GlyphEngine":  # noqa: D401 - Qt requires the English name
        return GlyphEngine(self._source, self._colour)

    def _renderer(self):
        from PySide6.QtSvg import QSvgRenderer

        if isinstance(self._source, QByteArray):
            return QSvgRenderer(self._source)
        return QSvgRenderer(str(self._source))

    def pixmap(self, size: QSize, mode, state) -> QPixmap:  # noqa: N802 - Qt API
        renderer = self._renderer()
        pixmap = QPixmap(size)
        pixmap.fill(Qt.GlobalColor.transparent)
        if not renderer.isValid():
            return QPixmap()
        painter = QPainter(pixmap)
        try:
            renderer.render(painter)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(pixmap.rect(), self._colour)
        finally:
            painter.end()
        return pixmap


def themed_icon(source: str | QByteArray, ink: QColor | None = None) -> QIcon:
    """The app's `source` glyph in the theme's text ink, as a vector icon.

    `ink` defaults to `dialog.text`; a caller that sits on a different plate (an accent capsule, a matte) passes its own.
    """
    if ink is None:
        from sli_ui_toolkit.theme import ThemeManager

        ink = ThemeManager.get_instance().try_get_color("dialog.text")
    if ink is None:
        return QIcon(str(source)) if not isinstance(source, QByteArray) else QIcon()
    return QIcon(GlyphEngine(source, QColor(ink)))


class TintedEngine(QIconEngine):
    """An existing `QIcon` re-painted in ONE ink, rendered per request.

    Some call sites carry a `QIcon` (the preview's `ActionSpec.icon`) rather than a path. Wrapping it keeps the vector
    path intact when the source is itself a `GlyphEngine`: the source renders at the requested size and only the colour
    is replaced.
    """

    def __init__(self, source: QIcon, colour: QColor) -> None:
        super().__init__()
        self._source = QIcon(source)
        self._colour = QColor(colour)

    def clone(self) -> "TintedEngine":  # noqa: D401 - Qt requires the English name
        return TintedEngine(self._source, self._colour)

    def pixmap(self, size: QSize, mode, state) -> QPixmap:  # noqa: N802 - Qt API
        pixmap = self._source.pixmap(size, mode, state)
        if pixmap.isNull():
            return pixmap
        tinted = pixmap.copy()
        painter = QPainter(tinted)
        try:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(tinted.rect(), self._colour)
        finally:
            painter.end()
        return tinted


def tinted(icon: QIcon, ink: QColor) -> QIcon:
    """`icon` painted in `ink`, as a vector icon. A null source stays null."""
    if icon is None or icon.isNull():
        return icon
    return QIcon(TintedEngine(icon, QColor(ink)))
