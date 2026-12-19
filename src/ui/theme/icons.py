"""One themed-vector icon resolver for the whole app.

The app's SVG set (`icons/*.svg`, 289 files) is drawn for the DARK theme: every glyph strokes white. A single flat
directory is fine - BlinkTable does the same and lets the toolkit's `IconService` pick `dark/` or `light/` when a set
ships both - but a white glyph on the light theme's plates is literally invisible on a beige rail, on a white capsule, on
a white field.

What matters, and what this module owns, is that an icon is resolved the SAME way everywhere:

* **vector, per request**: a `QIcon` built from one rasterized pixmap answers every size with that pixmap (measured:
  `pixmap(48)` -> 24x24), so at 1.5/2.0 scale the glyph is drawn small and blurry inside its control - the user's
  "иконки не влазят в размеры контролов". The engine below asks the SVG renderer for the size the painter wants.
* **theme ink**: the glyph is recoloured with the theme's text token, so one file serves both themes.

Two private copies of this engine existed (`src/ui/shell/window.py::_themed_icon` for the rail,
`src/preview/controls.py::_TintedGlyphEngine` for the preview toolbar); this is the one they both delegate to, so a
third control cannot invent a third resolution.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPixmap

#: The glyph's stroke weight, in the set's own 24-unit viewBox.
#:
#: Every file in `icons/` shipped with `stroke-width="2"`; the original 2.4.x set is the same feathers at `1`, which is
#: why our glyphs read bolder at every control size (user, 2026-12-09: "почему у нас все иконки жирнее"). Qt's SVG
#: renderer has no knob for it, so the engine rewrites the attribute on the way in - one place, every icon.
#: `None` keeps whatever the file says.
ICON_STROKE_WIDTH: float | None = 1.0

#: Smallest physical stroke, in DEVICE pixels, the SVG renderer should draw. The 24-unit viewBox at a 20 px icon box
#: (the preview zoom glyphs) turns a 1.0-unit stroke into 0.83 px at Windows 100% scaling; Qt's SVG rasterizer then
#: anti-aliases it into pale grey (measured: max alpha 210/255, only 20-23 pixels >= 160 alpha) while the neighbours
#: in the same capsule are crisp text. On Wayland at 125-200% the same 20 logical px rasterize at 25-40 physical px,
#: so the original 1.0 stroke already stays visible there. The optical rule below keeps the user-approved light 1.0
#: stroke on high-DPI screens and raises it ONLY when the physical raster is too small to show it (capped at the
#: shipped Feather 2.0, never bolder).
ICON_MIN_PHYSICAL_STROKE_PX = 1.3
_ICON_VIEWBOX_UNITS = 24.0

_STROKE = re.compile(r'stroke-width="[0-9.]+"')


def stroke_width_for_size(rendered_px: float | None) -> float | None:
    """Design-unit stroke for an icon rasterized at *rendered_px* physical pixels; `None` keeps the file's own."""
    base = ICON_STROKE_WIDTH
    if base is None:
        return None
    try:
        px = float(rendered_px) if rendered_px is not None else 0.0
    except (TypeError, ValueError):
        px = 0.0
    if px <= 0.0:
        return float(base)
    optical = ICON_MIN_PHYSICAL_STROKE_PX * _ICON_VIEWBOX_UNITS / px
    return max(float(base), min(2.0, optical))


def _with_stroke_weight(source: str | QByteArray, *, rendered_px: float | None = None) -> QByteArray:
    """`source` as SVG bytes, with every `stroke-width` set to :func:`stroke_width_for_size`.

    A path is read through `QFile` so resource paths (`:/icons/...`) and disk paths behave the same; an unreadable
    source answers an EMPTY array, which the caller's `QSvgRenderer` rejects - the same "no icon" the stub resource blob
    produces in the suite.
    """
    if isinstance(source, QByteArray):
        data = bytes(source)
    else:
        from PySide6.QtCore import QFile, QIODevice

        handle = QFile(str(source))
        if not handle.open(QIODevice.OpenModeFlag.ReadOnly):
            return QByteArray()
        data = bytes(handle.readAll())
        handle.close()
    if not data:
        return QByteArray()
    stroke = stroke_width_for_size(rendered_px)
    if stroke is None:
        return QByteArray(data)
    text = _STROKE.sub(f'stroke-width="{stroke:.3f}"', data.decode("utf-8", "replace"))
    return QByteArray(text.encode("utf-8"))


class GlyphEngine(QIconEngine):
    """An SVG-backed `QIcon` painted in ONE ink colour, rendered at whatever size is asked for."""

    def __init__(self, source: str | QByteArray, colour: QColor) -> None:
        super().__init__()
        self._source = source
        self._colour = QColor(colour)

    def clone(self) -> "GlyphEngine":  # noqa: D401 - Qt requires the English name
        return GlyphEngine(self._source, self._colour)

    def _renderer(self, size: QSize | None = None):
        from PySide6.QtSvg import QSvgRenderer

        rendered_px = None if size is None else min(size.width(), size.height())
        return QSvgRenderer(_with_stroke_weight(self._source, rendered_px=rendered_px))

    def pixmap(self, size: QSize, mode, state) -> QPixmap:  # noqa: N802 - Qt API
        renderer = self._renderer(size)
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


#: `(source, ink)` -> the icon. A QIcon per PAIR, not per call: the toolkit caches a control's pixmap by
#: `QIcon.cacheKey()`, and a fresh engine on every call changes that key on every paint (the trap the toolkit's own
#: `icons.lazy_icon` docstring names). This cache is what makes a *lazy* handle safe: `themed_lazy` resolves per paint,
#: and each theme keeps one stable icon per glyph. Bounded by the app's icon set times the numbers of inks in use.
_ICON_CACHE: dict[tuple[str, str], QIcon] = {}

#: `(source cacheKey, ink)` -> the tinted icon, for the same stability reason as `_ICON_CACHE`.
_TINT_CACHE: dict[tuple[int, str], QIcon] = {}


def _source_key(source: str | QByteArray) -> str:
    return bytes(source).decode("utf-8", "replace") if isinstance(source, QByteArray) else str(source)


def themed_icon(source: str | QByteArray, ink: QColor | None = None) -> QIcon:
    """The app's `source` glyph in the theme's text ink, as a vector icon.

    `ink` defaults to `dialog.text`; a caller that sits on a different plate (an accent capsule, a matte) passes its own.
    The result is CACHED per `(source, ink)`, so repeated calls return the same `QIcon` (and the same `cacheKey`) - that
    stability is what lets `themed_lazy` hand the toolkit a paint-time handle without busting its pixmap cache.
    """
    if ink is None:
        from sli_ui_toolkit.theme import ThemeManager

        ink = ThemeManager.get_instance().try_get_color("dialog.text")
    if ink is None:
        return QIcon(str(source)) if not isinstance(source, QByteArray) else QIcon()
    colour = QColor(ink)
    key = (_source_key(source), colour.name(QColor.NameFormat.HexArgb))
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    # A source that does not resolve must come back as a NULL icon, not as an engine that paints nothing: `QIcon(engine)`
    # is non-null by construction, so a missing resource would silently turn "no icon" into "an icon of some size" and
    # move every geometry pin that depends on the control's size hint (measured: 19 layout rows went red when the
    # preview bar's `QIcon(":/icons/...")` stopped being null under the suite's `resources_rc` stub).
    try:
        from PySide6.QtSvg import QSvgRenderer

        probe = QSvgRenderer(_with_stroke_weight(source))
        if not probe.isValid():
            blank = QIcon(str(source)) if not isinstance(source, QByteArray) else QIcon()
            _ICON_CACHE[key] = blank     # cached too: `ThemedIconHandle.__bool__` asks this on every size hint
            return blank
    except Exception:
        blank = QIcon(str(source)) if not isinstance(source, QByteArray) else QIcon()
        _ICON_CACHE[key] = blank
        return blank
    icon = QIcon(GlyphEngine(source, colour))
    _ICON_CACHE[key] = icon
    return icon


class IconHandle:
    """A paint-time icon handle: any provider, plus the truthiness a size hint needs.

    A class rather than a bare lambda because of `__bool__`: the toolkit's `Button.sizeHint` asks
    `if self._icon_unchecked` to choose between an icon-only control and the 36x36 floor, and a callable is always
    truthy. A provider whose icon does not resolve (the suite stubs `resources_rc`) must therefore measure like the
    null `QIcon` it stands for - measured 2026-12-05: a bare handle widened three geometry pins by exactly one icon box
    (19 px at 1.0). `provider` must return a stable (cached) `QIcon` per theme; `themed_icon` and `tinted` both do.
    """

    __slots__ = ("_provider",)

    def __init__(self, provider) -> None:
        self._provider = provider

    def __call__(self) -> QIcon:
        return self._provider()

    def __bool__(self) -> bool:
        return not self._provider().isNull()

    def __repr__(self) -> str:
        return f"IconHandle({self._provider!r})"


def themed_lazy(source: str | QByteArray, ink: QColor | None = None) -> IconHandle:
    """`themed_icon` as a paint-time handle the toolkit resolves itself.

    This is the sanctioned shape (the toolkit's `resolve_icon` resolves a zero-arg callable at paint time): a toolkit
    `Button` repaints on `theme_changed`, the content layer resolves the handle on every paint, and the glyph therefore
    changes ink with no `theme_changed` handler of its own. `ink=None` reads the token at resolve time, which is what
    makes that work; passing an ink pins it (a glyph painted on the picture matte, not on a themed plate). `themed_icon`
    caches the result per `(source, ink)`, so the provider returns a STABLE `QIcon` per theme (the toolkit's pixmap
    cache keys on `cacheKey`).
    """
    return IconHandle(lambda: themed_icon(source, ink))


class TintedEngine(QIconEngine):
    """An existing `QIcon` re-painted in ONE ink, rendered per request.

    Some call sites carry a `QIcon` (the preview's `ActionSpec.icon`) rather than a path. Wrapping it keeps the vector
    path intact when the source is itself a `GlyphEngine`: the source renders at the requested size and only the colour
    is replaced.

    **The scale must come from the PAINTER, not from the application.** The 3-arg `QIcon.pixmap(size, mode, state)`
    applies `QGuiApplication.devicePixelRatio()`, which on a fractionally-scaled host differs from the window's ratio
    (measured on KDE/Wayland: application 2.0, window 1.25). Delegating to it made the source come back at 2x and the
    outer `QIcon` re-tag that pixmap with the painter's 1.0, so a 16 px glyph was drawn 32 px from the control's
    top-left corner and clipped bottom-right (user, 2026-12-05: "в 2 раза больше и смещены вправо-вниз"; the rail and
    every `themed_icon` caller were fine because they never went through this engine).
    """

    def __init__(self, source: QIcon, colour: QColor) -> None:
        super().__init__()
        self._source = QIcon(source)
        self._colour = QColor(colour)

    def clone(self) -> "TintedEngine":  # noqa: D401 - Qt requires the English name
        return TintedEngine(self._source, self._colour)

    def pixmap(self, size: QSize, mode, state) -> QPixmap:  # noqa: N802 - Qt API
        return self._render(size, mode, state, 1.0)

    def scaledPixmap(self, size: QSize, mode, state, scale: float) -> QPixmap:  # noqa: N802 - Qt API
        return self._render(size, mode, state, float(scale))

    def _render(self, size: QSize, mode, state, scale: float) -> QPixmap:
        """The source at ``size`` LOGICAL px on a painter of ``scale``, tinted, tagged with that same scale."""
        # The 4-arg overload passes `scale` down to the SOURCE's engine (`GlyphEngine` renders exactly size*scale px);
        # the 3-arg one would silently multiply by the application ratio instead.
        pixmap = self._source.pixmap(size, scale, mode, state)
        if pixmap.isNull():
            return pixmap
        tinted = pixmap.copy()
        painter = QPainter(tinted)
        try:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(tinted.rect(), self._colour)
        finally:
            painter.end()
        tinted.setDevicePixelRatio(scale)
        return tinted


def tinted(icon: QIcon, ink: QColor) -> QIcon:
    """`icon` painted in `ink`, as a vector icon. A null source stays null.

    Cached per `(source.cacheKey(), ink)` for the same reason `themed_icon` is: a `lazy_icon` provider must return a
    STABLE `QIcon` per theme, or the toolkit's pixmap cache misses on every paint. `source` may itself be a cached
    `themed_icon`, whose cacheKey is stable.
    """
    if icon is None or icon.isNull():
        return icon
    colour = QColor(ink)
    key = (int(icon.cacheKey()), colour.name(QColor.NameFormat.HexArgb))
    cached = _TINT_CACHE.get(key)
    if cached is not None:
        return cached
    result = QIcon(TintedEngine(icon, colour))
    _TINT_CACHE[key] = result
    return result
