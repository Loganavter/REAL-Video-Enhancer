"""In-window drag ghost pixmap/widget and viewport drop line for queue row reordering."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget

from .colors import QueueRowColors
from .metrics import QueueRowMetrics

# =====================================================================================================================
# the row drag: the plate that follows the cursor, and the line that states where the block lands
# =====================================================================================================================


def _queue_drag_ghost_pixmap(text: str, count: int, metrics: "QueueRowMetrics", colors: "QueueRowColors"):
    """The plate a drag carries: the file's name, or the COUNT of a travelling block.

    Drawn, never captured. A snapshot of a toolkit Button row is not usable here (measured 2026-12-10: the pipeline's
    static-region capture renders every sampled pixel transparent, and a warm cache painted 195 dark pixels where the
    live row had 122), and what a drag has to say is which file is moving - or, when the whole selection travels, how
    many rows are in the hand. The look is the gallery's count badge: a rounded slot with an accent bar down its left
    edge, so the ghost reads as a row being carried rather than as a tooltip.
    """
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
    from sli_ui_toolkit.managers import ui_font

    pad = max(4, int(round(metrics.inset)))
    accent_strip = max(2, int(round(metrics.inset / 2)))
    height = max(20, int(metrics.height))
    font = ui_font(pixel_size=int(metrics.title_font))
    label = str(int(count)) if int(count) > 1 else str(text or "")
    metrics_px = QFontMetrics(font)
    if int(count) > 1:
        width = max(height + 2 * pad, int(round(metrics.badge_w * 1.6)))
    else:
        width = max(int(round(metrics.thumb_w * 2.2)),
                    min(int(round(metrics.thumb_w * 5.5)), metrics_px.horizontalAdvance(label) + 3 * pad + accent_strip))

    pixmap = QPixmap(int(width), int(height))
    pixmap.fill(Qt.GlobalColor.transparent)
    plate = colors.hover if isinstance(colors.hover, QColor) else None
    if plate is None:
        plate = colors.menu_bg if isinstance(colors.menu_bg, QColor) else QColor(60, 66, 76)
    plate = QColor(plate)
    plate.setAlpha(246)
    accent = QColor(colors.accent) if isinstance(colors.accent, QColor) else QColor()
    # A theme's `accent` can be the same tone as the plate it sits on (measured 2026-12-10: the light theme answers
    # 255,255,255 for `accent`), and a strip nobody can see is not an accent - fall back to the gallery's brand blue.
    if not accent.isValid() or abs(accent.lightness() - plate.lightness()) < 60:
        accent = QColor("#0078D4")
    ink = QColor(colors.label) if isinstance(colors.label, QColor) else QColor(230, 232, 236)

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        body = QRectF(1.0, 1.0, width - 2.0, height - 2.0)
        radius = min(float(pad) + 2.0, height / 2.0)
        shape = QPainterPath()
        shape.addRoundedRect(body, radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(plate)
        painter.drawPath(shape)
        # The accent edge is the gallery's count-slot look: it names the side a row arrives from.
        painter.save()
        painter.setClipPath(shape)
        painter.setBrush(accent)
        painter.drawRect(QRectF(0.0, 0.0, float(accent_strip), height))
        painter.restore()
        edge = QColor(accent)
        edge.setAlpha(150)
        painter.setPen(QPen(edge, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(shape)
        painter.setFont(font)
        painter.setPen(ink)
        text_rect = body.adjusted(accent_strip + pad, 0, -pad, 0)
        if metrics_px.horizontalAdvance(label) > text_rect.width():
            label = metrics_px.elidedText(label, Qt.TextElideMode.ElideMiddle, int(text_rect.width()))
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), label)
    finally:
        painter.end()
    return pixmap


class _QueueDragGhost(QWidget):
    """The plate a drag carries: an IN-WINDOW child that never takes the mouse.

    The shape is the app's own gallery ghost (`ui/widgets/drag_ghost_widget.py`): a translucent child of the window,
    `WA_TransparentForMouseEvents`, moved to the cursor on every event and raised above its siblings. A `Qt.Popup` (or
    any other top-level) buys nothing here - the drag never leaves the window - and this machine has already paid for a
    popup fighting the compositor (see the precedent on `Qt.Popup` parented to the main window).
    """

    def __init__(self, host: QWidget):
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._pixmap = None
        self.hide()

    def set_pixmap(self, pixmap) -> None:
        self._pixmap = pixmap
        if pixmap is not None and not pixmap.isNull():
            self.setFixedSize(pixmap.size())
        self.update()

    def place(self, global_pos: QPoint) -> None:
        """Hold the plate at the cursor's LEFT-CENTRE, so the row it covers stays readable beside it."""
        host = self.parentWidget()
        if host is None or self._pixmap is None or self._pixmap.isNull():
            return
        from sli_ui_toolkit.managers import scaled_px

        local = host.mapFromGlobal(QPoint(global_pos))
        self.move(local.x() + max(1, int(scaled_px(6))), local.y() - self.height() // 2)
        self.show()
        self.raise_()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._pixmap is None or self._pixmap.isNull():
            return
        from PySide6.QtGui import QPainter

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self.rect(), self._pixmap)
        finally:
            painter.end()


class _QueueDropLine(QWidget):
    """The line that states WHERE a dragged block will land.

    Parented to the scroll viewport, exactly like the marquee band, because it has to float ABOVE the cards (a card
    paints its own opaque plate) while staying inside the visible area. Its geometry is VIEWPORT space: the table
    converts the content-space gap on every move, so a scroll can never leave a stale line behind.
    """

    def __init__(self, viewport: QWidget, accent: QColor | None = None):
        super().__init__(viewport)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self._accent = QColor(accent) if isinstance(accent, QColor) else QColor("#0078D4")
        self.hide()

    def set_accent(self, accent) -> None:
        if isinstance(accent, QColor) and accent.isValid():
            self._accent = QColor(accent)
            self.update()

    def set_line(self, rect: QRect) -> None:
        """Show the line at a viewport-space rect (an empty rect hides it)."""
        if rect.isEmpty() or not rect.isValid():
            self.hide()
            return
        self.setGeometry(rect)
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter, QPainterPath

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._accent)
            radius = max(1.0, self.height() / 2.0)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), radius, radius)
            painter.drawPath(path)
        finally:
            painter.end()
