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


def _contained_rect(frame_w: int, frame_h: int, rect: QRectF) -> QRectF:
    """Where to draw the WHOLE frame so it fits inside ``rect`` with one uniform scale.

    The old cover crop expanded the 240x160 loop to fill the slot's height and cut ~31 px off each side, so the
    mockup's right-hand "original" plate never reached the painted face (owner, 2026-12-05). Contain keeps the full
    width: whatever band is left by the fit is the plate the caller already painted under the rounded clip, so the
    letterbox reads as the card itself, not as a black bar. Callers must fill ``rect`` with the plate before drawing.
    """
    if frame_w <= 0 or frame_h <= 0 or rect.width() <= 0 or rect.height() <= 0:
        return QRectF(rect)
    scale = min(rect.width() / frame_w, rect.height() / frame_h)
    w, h = frame_w * scale, frame_h * scale
    return QRectF(
        rect.x() + (rect.width() - w) / 2.0,
        rect.y() + (rect.height() - h) / 2.0,
        w, h,
    )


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
        #: Player state: the card plays only while the pointer is over it and rests on the FIRST frame otherwise.
        self._hovered = False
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
                if movie.isValid():
                    # The FIRST frame can still be in flight here (measured live 2026-12-04: four of the five
                    # larger files answered a null `currentPixmap()` at this instant and the old `isNull()` gate
                    # dropped those movies for good - four blank tiles, one working). Keep the movie; the plate is
                    # painted until a frame lands, and `jumpToFrame(0)` makes the first one arrive now.
                    self._movie = movie
                    movie.jumpToFrame(0)
                    self._frame_pixmap = movie.currentPixmap()
        except (OSError, RuntimeError, TypeError):
            self._movie = None
        # NOT opaque: the picture is a ROUNDED plate, and an opaque widget paints its whole RECT first - the
        # square corners then cover the parent's rounded slot and read as "the picture has square corners"
        # (owner, 2026-12-04, third report of it; the same idiom as BlinkTable's `_rounded_top_pixmap`, where the
        # rounded alpha lives in the pixmap and the square plate is never painted over it). A non-opaque child lets
        # the parent's plate show through the corners.
        self.setAttribute(Qt.WA_OpaquePaintEvent, False)
        # Translucent so Qt does not erase the widget with the palette Window brush before `paintEvent`: that erase
        # is what painted the square corners even after the plate's own fill was clipped.
        self.setAttribute(Qt.WA_TranslucentBackground, True)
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
        if self._still or not self._hovered or not self._running or self._movie is None or not self.isVisible():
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
            frame = self._movie.currentPixmap()
            if not frame.isNull():
                self._frame_pixmap = frame
            self.update()

    def set_hovered(self, hovered: bool) -> None:
        """Play only while the pointer is over the card; rest on the FIRST frame otherwise.

        Owner, 2026-12-04: five tiles animating at once is noise - the artwork should start when the reader points at
        the card, and from the beginning. Entering rewinds to frame 0, leaving rewinds back to it, so a resting card is
        always the same picture. Reduced motion outranks this: a still tile never plays.
        """
        hovered = bool(hovered)
        if hovered == self._hovered:
            return
        self._hovered = hovered
        if self._movie is not None and not self._still:
            self._rewind_to_first_frame()
        self.update()

    def _rewind_to_first_frame(self) -> None:
        """Frame 0, decoded: `jumpToFrame()` is unsupported by the WebP plugin, so restart the movie and pause it."""
        if self._movie is None:
            return
        self._movie.stop()
        self._movie.start()
        self._movie.setPaused(True)
        self._phase = 0.0
        self._accum = 0.0
        frame = self._movie.currentPixmap()
        if not frame.isNull():
            self._frame_pixmap = frame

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
        if not still and not self._hovered:
            self._rewind_to_first_frame()
        self.update()

    def set_accent(self, colour: QColor) -> None:
        """Keep the page's accent state. The picture itself uses the mockup's own palette."""
        self._accent = QColor(colour)
        self.update()

    def scrub_report(self) -> dict:
        """What the picture is doing, for the control channel's `state:` verb.

        A custom-painted control answers through `scrub_report` (the channel's own extension point), and this
        preview has no cheap way for a probe to tell "the plate is up because the movie is gone" from "the movie is
        fine and this frame is dark": four tiles of five looked blank on the live window (2026-12-04) and a state
        read could not say why. `movie` is whether a movie is held at all, `frame` the current frame number, and
        `frame_null` whether the pixmap is still the plate.
        """
        movie = self._movie
        return {
            "effect": self._effect,
            "movie": movie is not None,
            "valid": bool(movie is not None and movie.isValid()),
            "frame": int(movie.currentFrameNumber()) if movie is not None else -1,
            "frames": int(movie.frameCount()) if movie is not None else 0,
            "frame_null": bool(self._frame_pixmap.isNull()),
            "still": self._still,
            "running": self._running,
            "hovered": self._hovered,
        }

    # ---- Qt events --------------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        rect = QRectF(self.rect())
        if self._frame_pixmap.isNull() and self._movie is not None:
            # The first frame may have been in flight when the tile was built; take it as soon as it exists
            # instead of leaving the plate up forever.
            self._frame_pixmap = self._movie.currentPixmap()
        frame = self._frame_pixmap
        radius = float(scaled_px(16))
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        # The PLATE is rounded too: filling the whole rect first paints the square corners the tile then shows.
        painter.setClipPath(path)
        painter.fillRect(rect, self._plate)
        if not frame.isNull() and rect.width() > 0 and rect.height() > 0:
            # Contain, never cover: fit the whole loop inside the slot, centred. The right-hand "original"
            # plate of the mockup composition must stay visible in a near-square face (174x156) and in the
            # 128x80 header; a cover crop cut ~31 px off each side and hid it. One scaled draw, same cost.
            painter.drawPixmap(
                _contained_rect(frame.width(), frame.height(), rect),
                frame,
                QRectF(0.0, 0.0, float(frame.width()), float(frame.height())),
            )
        painter.end()
