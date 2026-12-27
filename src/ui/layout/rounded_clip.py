"""Rounded clipping helper for containers whose opaque children would square the plate's corners.

Leaf module: Qt only, no widget/page imports.
"""

from __future__ import annotations

from PySide6.QtCore import QObject


class RoundedClip(QObject):
    """Mask a container to its own rounded rect, so an opaque child cannot square the plate's corners.

    A `QWidget::setMask` is a region, not an antialiased path, so the notch is one pixel of aliasing at 1.0 - visible
    only when a child actually reaches the corner, which is exactly the case here: the picture surface paints its matte
    edge to edge. The mask is re-applied on resize, which is the only time the path changes.
    """

    def __init__(self, widget, radius: int) -> None:
        super().__init__(widget)
        self._widget = widget
        self._radius = max(0, int(radius))
        widget.installEventFilter(self)
        self._apply()

    def _apply(self) -> None:
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainterPath, QRegion

        if self._widget.width() <= 0 or self._widget.height() <= 0:
            return
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self._widget.width(), self._widget.height()),
                            self._radius, self._radius)
        self._widget.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        from PySide6.QtCore import QEvent

        if watched is self._widget and event.type() == QEvent.Type.Resize:
            self._apply()
        return False


#: Backwards-compatible private spelling for existing call sites/tests.
_RoundedClip = RoundedClip

__all__ = ["RoundedClip", "_RoundedClip"]
