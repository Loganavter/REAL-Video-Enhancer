"""Five procedural tile previews driven by ONE page-owned clock.

Page contract (the wiring lane owns this, this module never creates a timer):

* The page creates a single ``QTimer`` at ~30 fps (``setTimerType(Qt.PreciseTimer)``), starts it in
  ``showEvent`` and stops it in ``hideEvent``. Qt already skips painting hidden/clipped widgets, so there
  is no per-tile "skip hidden" bookkeeping, but the one timer must still be stopped on hide.
* On every tick the page computes ``dt`` once and calls ``tile.advance(dt)`` on every tile, so all five see
  the same phase. ``update()`` self-coalesces; no tile repaints on its own.
* The page calls ``set_running(bool)`` to say whether the deck is animating. With ``running=False``,
  ``advance`` is a no-op and consecutive renders are byte-identical.
* Reduced motion is the page's decision: it calls ``set_still(True)`` (from
  ``QGuiApplication.styleHints().accessibility().motionPreference()`` where available, otherwise
  ``QStyle.SH_Widget_Animation_Duration``/``SH_Widget_Animate``). In still mode every tile paints the one
  fixed phase :data:`STILL_PHASE` forever.

Painting rules: everything is painted in ``paintEvent`` under ``WA_OpaquePaintEvent``; the static
background (and, where relevant, the static scene pair) is cached in a ``QPixmap`` built in
``resizeEvent``; the pixel-grid variants come from a SMALL ``QImage`` upscaled with nearest-neighbour,
never from hundreds of ``fillRect`` calls; noise uses a seeded ``random.Random`` so a capture is
reproducible. Only the background cache carries a device pixel ratio - all painting is in logical px.
"""
from __future__ import annotations

import math
import random

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    qRgb,
)
from PySide6.QtWidgets import QWidget

#: The five effects accepted by :class:`TilePreview`.
TILE_EFFECTS = ("interpolation", "compression", "denoise", "deblur", "upscale")

#: Seconds per loop, and the single frame still mode pins itself to.
LOOP_SECONDS = 4.0
STILL_PHASE = 1.25

_MARGIN = 10
# Kept as plain ints, not a module-level QColor: the ui-gates `theme-read-at-build` rule forbids a
# colour literal evaluated at import, and the QColor is built in __init__ when a tile is actually made.
_DEFAULT_ACCENT_RGB = (88, 214, 194)
_MIN_WIDTH, _MIN_HEIGHT = 80, 60


class TilePreview(QWidget):
    """A small animated preview of one effect. No timer, no wall-clock reads, no unseeded randomness."""

    def __init__(self, effect: str, parent=None):
        super().__init__(parent)
        if effect not in TILE_EFFECTS:
            raise ValueError(f"unknown tile effect {effect!r}; expected one of {TILE_EFFECTS}")
        self._effect = effect
        self._phase = 0.0
        self._running = True
        self._still = False
        self._accent = QColor(*_DEFAULT_ACCENT_RGB)
        self._bg: QPixmap | None = None
        self._scene_small: QImage | None = None
        self._scene_rgb: list[tuple[int, int, int]] = []
        self._noise_small: QImage | None = None
        self._noise_rgb: list[tuple[int, int, int]] = []
        self._clean_pm: QPixmap | None = None
        self._blocky_pm: QPixmap | None = None
        self._blur_pm: QPixmap | None = None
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
        """Advance this tile by the page's ``dt``. No-op when paused or in still mode."""
        if self._still or not self._running:
            return
        step = float(seconds)
        if step <= 0.0 or not math.isfinite(step):
            return
        self._phase = (self._phase + step) % LOOP_SECONDS
        self.update()

    def set_still(self, still: bool) -> None:
        """Pin to one frame (reduced motion) or resume from that frame."""
        self._still = bool(still)
        if self._still:
            self._phase = STILL_PHASE
        self.update()

    def set_accent(self, colour: QColor) -> None:
        self._accent = QColor(colour)
        self.update()

    # ---- Qt events --------------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rebuild_cache()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        if self._bg is not None:
            painter.drawPixmap(self.rect(), self._bg)
        content = self.rect().adjusted(_MARGIN, _MARGIN, -_MARGIN, -_MARGIN)
        if not content.isEmpty():
            if self._effect == "interpolation":
                self._paint_interpolation(painter, content)
            elif self._effect == "compression":
                self._paint_wipe(painter, content, self._blocky_pm, "8x8")
            elif self._effect == "denoise":
                self._paint_wipe(painter, content, self._noisy_pixmap(content), "noise")
            elif self._effect == "deblur":
                self._paint_wipe(painter, content, self._blur_pm, "blur")
            else:
                self._paint_upscale(painter, content)
        painter.end()

    # ---- cached, static pieces ---------------------------------------------------------------

    def _rebuild_cache(self) -> None:
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        ratio = self.devicePixelRatioF() or 1.0
        pixmap = QPixmap(max(1, int(w * ratio)), max(1, int(h * ratio)))
        pixmap.setDevicePixelRatio(ratio)
        painter = QPainter(pixmap)
        painter.scale(ratio, ratio)
        gradient = QLinearGradient(0, 0, 0, h)
        gradient.setColorAt(0.0, QColor("#182234"))
        gradient.setColorAt(1.0, QColor("#0a0f18"))
        painter.fillRect(0, 0, w, h, gradient)
        painter.setPen(QColor(255, 255, 255, 18))
        painter.drawRect(0, 0, w - 1, h - 1)
        painter.end()
        self._bg = pixmap

        if self._effect in ("compression", "denoise", "deblur"):
            content = self.rect().adjusted(_MARGIN, _MARGIN, -_MARGIN, -_MARGIN)
            if content.isEmpty():
                return
            self._scene_small, self._scene_rgb = self._build_scene(content.width(), content.height())
            if self._effect == "denoise":
                # Noise is rebuilt every frame: use a coarser source than the 8x8 quantized variant so
                # the per-frame loop never becomes the dominant cost of the deck.
                self._noise_small, self._noise_rgb = self._build_scene(
                    content.width(), content.height(), divisor=16
                )
            self._clean_pm = QPixmap.fromImage(
                self._scene_small.scaled(content.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            )
            self._blocky_pm = QPixmap.fromImage(
                self._scene_small.scaled(content.size(), Qt.IgnoreAspectRatio, Qt.FastTransformation)
            )
            self._blur_pm = self._build_blur(self._clean_pm, content.size())

    @staticmethod
    def _build_scene(width: int, height: int, divisor: int = 8) -> tuple[QImage, list[tuple[int, int, int]]]:
        """A tiny sky/sun/hills scene; quantized, noisy and blurred variants all derive from it.

        The flat RGB list is kept alongside the image so per-frame noise can write bytes directly into
        a new QImage instead of doing a ``QColor`` construction and ``setPixel`` call per pixel.
        """
        sw, sh = max(6, width // divisor), max(5, height // divisor)
        image = QImage(sw, sh, QImage.Format_ARGB32)
        source_rgb: list[tuple[int, int, int]] = []
        sun_x, sun_y, sun_r = sw * 0.72, sh * 0.30, max(1.0, sh * 0.17)
        for y in range(sh):
            t = y / max(1, sh - 1)
            for x in range(sw):
                r, g, b = int(37 + 28 * t), int(54 + 44 * t), int(78 + 46 * t)
                if (x - sun_x) ** 2 + (y - sun_y) ** 2 < sun_r * sun_r:
                    r, g, b = 240, 196, 106
                u = x / max(1, sw - 1)
                hill_a = sh * 0.72 - sh * 0.20 * math.sin(u * 3.0)
                hill_b = sh * 0.86 - sh * 0.14 * math.cos(u * 4.0 + 1.0)
                if y > hill_a:
                    r, g, b = 28, 45, 62
                if y > hill_b:
                    r, g, b = 46, 70, 88
                image.setPixel(x, y, qRgb(r, g, b))
                source_rgb.append((r, g, b))
        return image, source_rgb

    @staticmethod
    def _build_blur(clean: QPixmap, size) -> QPixmap:
        """Motion blur = n shifted copies of the clean scene, composited once at cache time."""
        pixmap = QPixmap(size)
        pixmap.fill(QColor("#0a0f18"))
        painter = QPainter(pixmap)
        copies = 7
        painter.setOpacity(1.0 / copies)
        for index in range(copies):
            painter.drawPixmap(-index * 3, 0, clean)
        painter.end()
        return pixmap

    def _noisy_pixmap(self, content: QRect) -> QPixmap | None:
        """Per-frame seeded noise on the small image, then one nearest-neighbour upscale."""
        source = self._noise_small if self._noise_small is not None else self._scene_small
        if source is None:
            return None
        rgb = self._noise_rgb if self._noise_small is not None else self._scene_rgb
        rng = random.Random(int(self._phase * 30.0) % 1000003)
        sw, sh = source.width(), source.height()
        image = QImage(sw, sh, QImage.Format_ARGB32)
        deltas = rng.randbytes(sw * sh)  # one C-level call instead of one randint per pixel
        bits = image.bits()  # writable memoryview in BGRA order on this little-endian host
        for index, (red, green, blue) in enumerate(rgb):
            delta = deltas[index] % 93 - 46
            offset = index * 4
            bits[offset] = min(255, max(0, blue + delta))
            bits[offset + 1] = min(255, max(0, green + delta))
            bits[offset + 2] = min(255, max(0, red + delta))
            bits[offset + 3] = 255
        return QPixmap.fromImage(
            image.scaled(content.size(), Qt.IgnoreAspectRatio, Qt.FastTransformation)
        )

    # ---- per-frame painters ------------------------------------------------------------------

    def _paint_interpolation(self, painter: QPainter, rect: QRect) -> None:
        tick_height = 14
        lanes = QRect(rect.left(), rect.top(), rect.width(), rect.height() - tick_height - 4)
        if lanes.height() < 12:
            return
        divider_y = lanes.top() + lanes.height() // 2
        top = QRect(lanes.left(), lanes.top(), lanes.width(), divider_y - lanes.top() - 2)
        bottom = QRect(lanes.left(), divider_y + 2, lanes.width(), lanes.bottom() - divider_y - 1)
        progress = (self._phase % LOOP_SECONDS) / LOOP_SECONDS
        span = max(1.0, lanes.width() - 30.0)
        radius = 6.0

        painter.setPen(QColor(255, 255, 255, 30))
        painter.drawLine(top.left() + 6, top.center().y(), top.right() - 6, top.center().y())
        painter.drawLine(bottom.left() + 6, bottom.center().y(), bottom.right() - 6, bottom.center().y())

        # 8 fps lane: stepped ball, three ghost trails.
        total_frames = int(8 * LOOP_SECONDS)
        frame = int(progress * total_frames) % total_frames
        def step_x(index: int) -> float:
            return top.left() + 15 + span * index / (total_frames - 1)
        painter.setPen(Qt.NoPen)
        for index in (3, 2, 1):
            ghost = frame - index
            if ghost >= 0:
                colour = QColor(self._accent)
                colour.setAlpha(42 + (3 - index) * 22)
                painter.setBrush(colour)
                x, y = step_x(ghost), top.center().y()
                painter.drawEllipse(QRectF(x - radius, y - radius, radius * 2, radius * 2))
        painter.setBrush(self._accent)
        x, y = step_x(frame), top.center().y()
        painter.drawEllipse(QRectF(x - radius, y - radius, radius * 2, radius * 2))

        # 60 fps lane: continuous ball, ten tight ghosts.
        smooth_x = bottom.left() + 15 + progress * span
        smooth_y = bottom.center().y()
        ghost_step = span / 36.0
        painter.setPen(Qt.NoPen)
        for index in range(10, 0, -1):
            gx = smooth_x - index * ghost_step
            if gx < bottom.left():
                continue
            colour = QColor(self._accent)
            colour.setAlpha(18 + (10 - index) * 7)
            painter.setBrush(colour)
            painter.drawEllipse(QRectF(gx - radius, smooth_y - radius, radius * 2, radius * 2))
        painter.setBrush(self._accent)
        painter.drawEllipse(
            QRectF(smooth_x - radius, smooth_y - radius, radius * 2, radius * 2)
        )

        painter.setPen(QColor(255, 255, 255, 55))
        painter.drawLine(lanes.left(), divider_y, lanes.right(), divider_y)

        # Tick row: the current tick is the bright one.
        ticks = 24
        active = int(progress * ticks) % ticks
        tick_width = lanes.width() / ticks
        tick_top = rect.bottom() - tick_height
        for index in range(ticks):
            tx = int(lanes.left() + index * tick_width)
            height = 8 if index % 4 else 12
            pen = QPen(self._accent, 2) if index == active else QPen(QColor(255, 255, 255, 46), 2)
            painter.setPen(pen)
            painter.drawLine(tx, tick_top + tick_height - height, tx, tick_top + tick_height)

    def _paint_wipe(self, painter: QPainter, content: QRect, variant, label: str) -> None:
        if self._clean_pm is None or variant is None:
            return
        fraction = 0.5 + 0.32 * math.sin(self._phase * 2.0 * math.pi / LOOP_SECONDS)
        divider_x = content.left() + int(content.width() * fraction)
        divider_x = max(content.left(), min(content.right(), divider_x))

        painter.save()
        painter.setClipRect(QRect(content.left(), content.top(), divider_x - content.left(), content.height()))
        painter.drawPixmap(content, self._clean_pm)
        painter.restore()

        painter.save()
        painter.setClipRect(QRect(divider_x, content.top(), content.right() - divider_x + 1, content.height()))
        painter.drawPixmap(content, variant)
        painter.restore()

        painter.setPen(QPen(QColor(255, 255, 255, 205), 2))
        painter.drawLine(divider_x, content.top(), divider_x, content.bottom())
        middle_y = content.center().y()
        painter.setBrush(self._accent)
        painter.setPen(QPen(QColor(255, 255, 255, 225), 1))
        painter.drawEllipse(QRect(divider_x - 6, middle_y - 6, 12, 12))

        # THE LABELS ARE FOR A LARGE PREVIEW ONLY. The reference draws them when the canvas is >= 90 px tall
        # (`view.large`); a tile FACE is 38 px, where "before"/"8x8" is unreadable clutter over the picture - the
        # live capture of 2026-12-04 showed exactly that on the three wipe tiles. Small previews keep the divider and
        # the knob, which are the readable part of the gesture.
        if content.height() >= 90:
            painter.setPen(QColor(255, 255, 255, 150))
            painter.drawText(
                QRect(content.left() + 4, content.top() + 3, max(1, divider_x - content.left() - 8), 16),
                Qt.AlignLeft | Qt.AlignTop,
                "before",
            )
            painter.drawText(
                QRect(divider_x + 4, content.top() + 3, max(1, content.right() - divider_x - 8), 16),
                Qt.AlignLeft | Qt.AlignTop,
                label,
            )

    def _paint_upscale(self, painter: QPainter, content: QRect) -> None:
        progress = (self._phase % LOOP_SECONDS) / LOOP_SECONDS
        levels = 4
        level = min(levels - 1, int(progress * levels))
        width = max(12, int(content.width() * (0.38 + 0.14 * level)))
        height = max(12, int(content.height() * (0.38 + 0.14 * level)))
        frame = QRect(content.center().x() - width // 2, content.center().y() - height // 2, width, height)

        # Source resolution grows in steps: 4, 8, 16, 32 px across.
        sw = 4 * (2 ** level)
        sh = max(3, int(sw * height / width))
        image = QImage(sw, sh, QImage.Format_ARGB32)
        for y in range(sh):
            for x in range(sw):
                band = (x * 5 + y * 3 + level) % 11
                if band == 0:
                    image.setPixel(x, y, self._accent.rgb())
                elif band < 4:
                    image.setPixel(x, y, qRgb(38, 60, 82))
                else:
                    image.setPixel(x, y, qRgb(24, 38, 54))
        painter.drawImage(frame, image.scaled(frame.size(), Qt.IgnoreAspectRatio, Qt.FastTransformation))

        # Dashed border and corner brackets.
        painter.setBrush(Qt.NoBrush)
        pen = QPen(self._accent, 2, Qt.DashLine)
        painter.setPen(pen)
        painter.drawRect(frame.adjusted(1, 1, -1, -1))

        bracket = 10
        painter.setPen(QPen(QColor(255, 255, 255, 220), 3))
        corners = (
            (frame.topLeft(), 1, 1),
            (frame.topRight(), -1, 1),
            (frame.bottomLeft(), 1, -1),
            (frame.bottomRight(), -1, -1),
        )
        for point, dx, dy in corners:
            x, y = point.x(), point.y()
            painter.drawLine(x, y, x + dx * bracket, y)
            painter.drawLine(x, y, x, y + dy * bracket)

        # A continuous scan line so even a sub-step phase change is visible in a capture.
        scan_x = frame.left() + int(progress * frame.width())
        painter.setPen(QPen(QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 150), 2))
        painter.drawLine(scan_x, frame.top(), scan_x, frame.bottom())
