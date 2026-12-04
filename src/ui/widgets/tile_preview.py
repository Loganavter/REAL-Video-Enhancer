"""Five tile previews playing the mockup's own rendered animation.

Page contract (the wiring lane owns this, this module never creates a timer):

* The page creates a single ``QTimer`` at ~30 fps (``setTimerType(Qt.PreciseTimer)``), starts it in
  ``showEvent`` and stops it in ``hideEvent``. This widget has no timer and never reads the wall clock.
* On every tick the page computes ``dt`` once and calls ``advance(dt)`` on every tile, so all five see
  the same phase. ``update()`` self-coalesces; no tile repaints on its own.
* The page calls ``set_running(bool)`` to say whether the deck is animating. With ``running=False``,
  ``advance`` is a no-op and consecutive renders are byte-identical.
* Reduced motion is the page's decision: it calls ``set_still(True)``. That jumps to the one still
  moment (``STILL_PHASE`` seconds) and holds it forever, byte-identically.

The picture is no longer drawn here: it is the mockup's own canvas animation, rendered to
``assets/tiles/<file>.webp`` (240x160, 15 fps). A ``QMovie`` decodes those frames with ``CacheNone`` and
is paused immediately after ``start()``, so it keeps no timer of its own; ``advance`` steps it with
``jumpToNextFrame()`` (sequential stepping wraps by itself - ``jumpToFrame()`` is unsupported by the
WebP plugin on this machine). A missing asset paints only the neutral plate, never an exception.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QMovie, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

#: The five effects accepted by :class:`TilePreview`.
TILE_EFFECTS = ("interpolation", "compression", "denoise", "deblur", "upscale")

#: The asset filenames are the mockup's short stage names, not the effect names above.
_ASSET_FILES = {
    "interpolation": "interp.webp",
    "compression": "decomp.webp",
    "denoise": "denoise.webp",
    "deblur": "deblur.webp",
    "upscale": "upscale.webp",
}
FRAME_RATE = 15
#: Seconds per still moment, and the frame it lands on (t = 1.3 s -> frame 20).
STILL_PHASE = 1.3
STILL_FRAME = round(STILL_PHASE * FRAME_RATE)
#: A stalled page clock must not decode a whole loop in one callback.
MAX_CATCHUP_FRAMES = 3

# Kept as plain ints, not a module-level QColor: the ui-gates `theme-read-at-build` rule forbids a
# colour literal evaluated at import, and the QColor is built in __init__ when a tile is actually made.
_DEFAULT_ACCENT_RGB = (88, 214, 194)
_PLATE_RGB = (0x16, 0x19, 0x22)  # #161922
_MIN_WIDTH, _MIN_HEIGHT = 80, 60


def _assets_dir() -> Path:
    """Asset directory next to the source tree, or inside a frozen one-file build."""
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        return Path(frozen) / "assets" / "tiles"
    return Path(__file__).resolve().parents[3] / "assets" / "tiles"


class TilePreview(QWidget):
    """A small animated preview of one effect. No timer, no wall-clock reads, no unseeded randomness."""

    def __init__(self, effect: str, parent=None):
        super().__init__(parent)
        if effect not in TILE_EFFECTS:
            raise ValueError(f"unknown tile effect {effect!r}; expected one of {TILE_EFFECTS}")
        self._effect = effect
        self._phase = 0.0
        self._accum = 0.0
        self._running = True
        self._still = False
        self._accent = QColor(*_DEFAULT_ACCENT_RGB)
        self._plate = QColor(*_PLATE_RGB)
        self._movie: QMovie | None = None
        self._frame_pixmap = QPixmap()
        path = _assets_dir() / _ASSET_FILES[effect]
        try:
            if path.is_file():
                movie = QMovie(str(path))
                movie.setCacheMode(QMovie.CacheNone)
                # start() decodes frame 0; pausing immediately removes the movie's own timer while
                # leaving currentPixmap()/jumpToNextFrame() usable. QMovie(path) (not a QFile device)
                # is required: with the device constructor jumpToNextFrame() fails on the last frame.
                movie.start()
                movie.setPaused(True)
                first_frame = movie.currentPixmap()
                if movie.isValid() and not first_frame.isNull():
                    self._movie = movie
                    self._frame_pixmap = first_frame
        except (OSError, RuntimeError, TypeError):
            self._movie = None
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setMinimumSize(_MIN_WIDTH, _MIN_HEIGHT)

    # ---- page-facing interface ---------------------------------------------------------------

    @property
    def effect(self) -> str:
        return self._effect

    def set_running(self, running: bool) -> None:
        """Mark the need to repaint; the page's clock decides when ``advance`` is actually called."""
        self._running = bool(running)
        self.update()

    def advance(self, seconds: float) -> None:
        """Advance this tile by the page's ``dt``. No-op when paused, still or hidden."""
        if self._still or not self._running or self._movie is None or not self.isVisible():
            return
        step = float(seconds)
        if step <= 0.0 or not math.isfinite(step):
            return
        self._phase += step
        self._accum += step
        frames = min(int(self._accum * FRAME_RATE), MAX_CATCHUP_FRAMES)
        if frames <= 0:
            return
        # Drop the remainder of a long stall: never carry a backlog of decoded frames.
        self._accum = max(0.0, self._accum - frames / FRAME_RATE)
        stepped = 0
        for _ in range(frames):
            if not self._movie.jumpToNextFrame():
                break
            stepped += 1
        if stepped:
            self._frame_pixmap = self._movie.currentPixmap()
            self.update()

    def set_still(self, still: bool) -> None:
        """Pin to the mockup's still moment (reduced motion) or resume from that frame."""
        still = bool(still)
        if still and not self._still and self._movie is not None:
            self._phase = STILL_PHASE
            self._accum = 0.0
            # jumpToFrame() returns False on this plugin; rewind by restarting the movie, then step.
            self._movie.stop()
            self._movie.start()
            self._movie.setPaused(True)
            for _ in range(STILL_FRAME):
                if not self._movie.jumpToNextFrame():
                    break
            self._frame_pixmap = self._movie.currentPixmap()
        self._still = still
        self.update()

    def set_accent(self, colour: QColor) -> None:
        """Keep the page's accent state. The picture itself uses the mockup's own palette."""
        self._accent = QColor(colour)
        self.update()

    # ---- Qt events --------------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        rect = QRectF(self.rect())
        painter.fillRect(rect, self._plate)
        frame = self._frame_pixmap
        if not frame.isNull() and rect.width() > 0 and rect.height() > 0:
            radius = float(scaled_px(16))
            path = QPainterPath()
            path.addRoundedRect(rect, radius, radius)
            painter.setClipPath(path)
            # Cover crop: scale by expanding, then show the centred part that fits the widget.
            ratio = max(rect.width() / frame.width(), rect.height() / frame.height())
            src_w, src_h = rect.width() / ratio, rect.height() / ratio
            source = QRectF(
                (frame.width() - src_w) / 2.0, (frame.height() - src_h) / 2.0, src_w, src_h
            )
            painter.drawPixmap(rect, frame, source)
        painter.end()
