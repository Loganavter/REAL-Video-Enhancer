"""The run-report speed chart: a painted fps-over-time curve with a pointer crosshair.

``FpsChart`` is a plain ``QWidget`` with a ``paintEvent`` - no chart dependency and no ``QChart``, which would be a
second graphics stack in an app that paints everything with the toolkit. The chart replaces the old per-phase average
row: it shows where a run slowed down, which an average cannot.

This module owns the chart's model (``FpsSeries``), its design-pixel geometry and theme tokens, its paint helpers and
the widget itself. The Properties dialog keeps the report-reading and document-building code and imports these names
from here; there is no dialog, page, tab or preview dependency in this file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from sli_ui_toolkit.theme import ThemeManager
from sli_ui_toolkit.managers import scaled_px

from ..text import i18n
from ..theme.weak_signals import connect_weak_slot

#: Semantic JSON-pack key for the chart's fps unit (resolved through the i18n facade).
FPS_KEY = "ui.queue.properties.fps"


@dataclass(frozen=True)
class FpsSeries:
    """The run's speed over time, ready to paint: seconds on the x axis, windowed fps on the y axis.

    Produced by the backend (`backend/rve_backend/utils/FpsSeries.py`) and read through the Properties dialog's
    `_report_fps_series`; the lists are equal-length and monotonic, starting at ``(0, 0.0, 0.0)``. ``fps[0]`` is the
    synthetic start's placeholder - a rate needs a window - and every later point is
    ``delta_frames / delta_seconds``.
    """

    frames: tuple[int, ...]
    seconds: tuple[float, ...]
    fps: tuple[float, ...]

    @property
    def duration(self) -> float:
        return self.seconds[-1] if self.seconds else 0.0


#: The chart's box in DESIGN px: 128 px shows a stall or a ramp at a glance without pushing the document out of the
#: window. Resolved through `scaled_px()` where the widget is built, like every other metric in this tree.
FPS_CHART_HEIGHT_PX = 128
#: The narrowest the chart may get: below this the y labels and the curve collide.
FPS_CHART_MIN_WIDTH_PX = 320
#: Plot insets in DESIGN px: room for the y tick labels on the left, the `m:ss` ticks below, and a little air.
FPS_CHART_LEFT_PX = 40
FPS_CHART_RIGHT_PX = 10
FPS_CHART_TOP_PX = 18
FPS_CHART_BOTTOM_PX = 18
#: The tick labels' size and the curve's stroke, in DESIGN px.
FPS_CHART_LABEL_PX = 12
FPS_CHART_LINE_PX = 2
#: The crosshair: marker radius, the gap between the pointer and the readout, and the readout's inner padding.
FPS_CHART_CURSOR_RADIUS_PX = 3
FPS_CHART_CURSOR_OFFSET_PX = 8
FPS_CHART_CURSOR_PAD_PX = 4
#: The CEILING BAND, in DESIGN px: a sample above the axis top is drawn this far BELOW the box's top border, so the
#: overflow is visible ("off scale") without overpainting the border and without being cut flat by the widget's clip.
#: The band only exists when the series HAS such samples; a series inside its axis paints exactly as before.
FPS_CHART_PEAK_INSET_PX = 4
#: The dot on each clamped sample: it names the samples whose peak is above the axis, so a plateau on the ceiling
#: reads as "these points left the scale", not as a genuine flat run at the top rate.
FPS_CHART_CLIPPED_MARKER_PX = 2

#: The y axis' TOP, as a percentile of the measured windows. NOT the maximum: the series is a WINDOW rate
#: (``delta_frames / delta_seconds``), so one short window can sit far above the run's cadence. On a 60-frame
#: 160x120 clip the stride is 1, i.e. every window is a single frame - one cheap (gate-skipped) frame or a sub-frame
#: delta reads as ``1 / 0.0074 s`` ~= 135 fps against a ~16 fps body, and taking the maximum flattened the whole curve
#: under that one point. The 95th percentile shows the run; the true maximum is still readable through the crosshair,
#: which reports each sample's OWN rate even when its point is held at the ceiling. Above the axis the curve used to
#: run into the top edge and be cut flat by it; it now stops on a marked ceiling band under the border (measured
#: 2026-12-02).
FPS_CHART_TOP_PERCENTILE = 95

#: What the chart paints, by role: the curve is the theme's accent, the axes and labels are muted (a chart is a fact,
#: not a control, so it must not compete with the buttons). Read at PAINT time, never at import.
FPS_CHART_TOKENS = {
    "line": "accent",
    "axis": "separator.color",
    "label": "label.text.muted",
    "surface": "dialog.background",
}
_FPS_CHART_FALLBACKS = {"line": "#0078d4", "axis": "#b0b0b0", "label": "#7f7f7f", "surface": "#ffffff"}


def _chart_token(role: str) -> QColor:
    """One chart colour from the active theme. The fallback keeps the window readable where no theme is loaded."""
    try:
        return QColor(ThemeManager.get_instance().get_color(FPS_CHART_TOKENS[role]))
    except Exception:   # no theme manager on this interpreter: a neutral colour beats a crashed Properties window
        return QColor(_FPS_CHART_FALLBACKS[role])


def _fps_label(value: float) -> str:
    """A y tick: whole numbers above 10, one decimal below, so a 3 fps stall does not read as `3`."""
    value = max(0.0, float(value))
    return f"{value:.0f}" if value >= 10.0 else f"{value:.1f}"


def _clock_label(seconds: float) -> str:
    """An x tick as ``m:ss`` - language-neutral, and the unit the report's seconds are already in."""
    total = max(0, int(round(float(seconds))))
    minutes, rest = divmod(total, 60)
    return f"{minutes}:{rest:02d}"


def _percentile(values, percentile: float) -> float:
    """Nearest-rank percentile: the smallest value at or above ``percentile`` percent of the sample."""
    ordered = sorted(values)
    rank = max(1, math.ceil(float(percentile) / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


@dataclass(frozen=True)
class ChartCursor:
    """What the crosshair would paint at one pointer position.

    The chart keeps the last one and paints it; a test reads this instead of pixels (the same "what it would
    paint" model the document uses). ``marker`` is the sample's point CLAMPED into the plot - a spike above the
    robust top is drawn on the ceiling band, never on the border - while ``fps`` is the sample's own, unclipped
    rate: the marker may stop at the ceiling, the readout never lies about the number.
    """

    index: int
    seconds: float
    fps: float
    text: str
    rule_x: float
    marker: QPointF
    readout: QRectF


class FpsChart(QWidget):
    """The run's processing rate over time: one accent polyline, muted axes, y in fps and x as ``m:ss``.

    A ``QWidget`` + ``paintEvent`` on purpose - no chart dependency and no ``QChart``, which would be a second
    graphics stack in an app that paints everything with the toolkit. The widget replaces the per-phase AVERAGE row:
    it shows where the run slowed down, which an average cannot.

    The pointer drives a CROSSHAIR, not a tooltip: a vertical rule at the nearest sample, a dot on the curve and a
    small time/fps readout beside the pointer. The readout flips to the other side and is clamped inside the plot
    near an edge, and it disappears when the pointer leaves. Keyboard access is deliberately absent: the chart is a
    read-only picture of the report and holds no focus; the same numbers are rows in the document below it.

    Colours are read at paint time and the widget repaints on ``theme_changed``, so the accent follows a light/dark
    switch without rebuilding the window.
    """

    def __init__(self, series: FpsSeries, parent=None) -> None:
        super().__init__(parent)
        self._series = series
        self._cursor: ChartCursor | None = None
        self.setFixedHeight(scaled_px(FPS_CHART_HEIGHT_PX))
        self.setMinimumWidth(scaled_px(FPS_CHART_MIN_WIDTH_PX))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        connect_weak_slot(ThemeManager.get_instance().theme_changed, self, "_on_theme_changed")

    def series(self) -> FpsSeries:
        """What this chart draws (the model's own copy, so a test can compare the two)."""
        return self._series


    def cursor(self) -> ChartCursor | None:
        """The crosshair the next paint would draw, or None when the pointer is outside the chart."""
        return self._cursor

    def axis_range(self) -> tuple[float, float]:
        """The painted y range: the measured floor and the robust (95th-percentile) top."""
        values = [value for value in self._series.fps[1:] if math.isfinite(value)]
        if not values:
            return 0.0, 1.0
        low = min(values)
        high = _percentile(values, FPS_CHART_TOP_PERCENTILE)
        if not math.isfinite(high) or high <= low:
            high = low + 1.0
        return low, high

    def plot_box(self) -> QRectF:
        """The drawing box inside the axes, in widget coordinates."""
        left = float(scaled_px(FPS_CHART_LEFT_PX))
        right = float(max(left + 2.0, self.width() - scaled_px(FPS_CHART_RIGHT_PX)))
        top = float(scaled_px(FPS_CHART_TOP_PX))
        bottom = float(max(top + 2.0, self.height() - scaled_px(FPS_CHART_BOTTOM_PX)))
        return QRectF(left, top, right - left, bottom - top)

    def ceiling_y(self) -> float:
        """The y the axis TOP value is drawn at: the box's top border, or the ceiling band when the series overflows.

        A series whose samples all sit at or under the percentile top keeps the plain range and paints exactly as it
        did before. Once some sample is ABOVE that top, the top value moves down into the band (``inset`` px, at
        least half the stroke plus a pixel) so the overflow has somewhere to go: the peaks stop there, the border
        above them stays unpainted, and the curve visibly leaves the scale instead of being cut flat by it.
        """
        box = self.plot_box()
        if not self.off_scale_indices():
            return box.top()
        inset = max(
            float(scaled_px(FPS_CHART_PEAK_INSET_PX)),
            float(scaled_px(FPS_CHART_LINE_PX)) / 2.0 + 1.0,
        )
        return box.top() + min(inset, box.height() / 2.0)

    def off_scale_indices(self) -> tuple[int, ...]:
        """The measured samples whose rate is ABOVE the axis top - the ones held at the ceiling and marked."""
        _low, high = self.axis_range()
        return tuple(
            index
            for index in range(1, len(self._series.fps))
            if math.isfinite(self._series.fps[index]) and self._series.fps[index] > high
        )

    def curve_point(self, index: int) -> QPointF:
        """One measured sample's painted vertex - THE mapping ``paintEvent`` draws with, not a copy of it.

        x is the sample's time across the plot; y is the linear rate map, then held INSIDE the plot: a rate above
        the axis top stops on the ceiling band (and ``off_scale_indices()`` marks it), a rate under the floor sits on
        the bottom edge, and a non-finite rate is drawn as the floor. No vertex is ever outside the box.
        """
        return self._curve_point(index, *self._curve_geometry())

    def curve_points(self) -> tuple[QPointF, ...]:
        """Every vertex the polyline is built from, in order: the left-edge entry, then samples ``1..n-1``.

        Sample 0 is the synthetic start (no window yet), so the curve enters at the left edge at the first window's
        rate - exactly the path the old painter drew - and the rest are the measured samples.
        """
        if len(self._series.seconds) < 2:
            return ()
        geometry = self._curve_geometry()
        entry = QPointF(self.plot_box().left(), self._curve_point(1, *geometry).y())
        return (entry,) + tuple(
            self._curve_point(index, *geometry) for index in range(1, len(self._series.seconds))
        )

    def _curve_geometry(self) -> tuple[QRectF, float, float, float, float]:
        """The range/box the whole curve shares, resolved ONCE per paint (a per-point ``axis_range()`` sorts)."""
        return self.plot_box(), *self.axis_range(), self._time_span(), self.ceiling_y()

    def _curve_point(self, index: int, box: QRectF, low: float, high: float, span: float,
                     value_top: float) -> QPointF:
        rate = float(self._series.fps[index])
        if not math.isfinite(rate):
            rate = low
        y = box.bottom() - (box.bottom() - value_top) * ((rate - low) / (high - low))
        return QPointF(
            box.left() + box.width() * (self._series.seconds[index] / span),
            min(max(y, value_top), box.bottom()),
        )

    def sample_x(self, index: int) -> float:
        """Where sample ``index`` sits on the x axis (seconds -> plot width)."""
        box = self.plot_box()
        return box.left() + box.width() * (self._series.seconds[index] / self._time_span())

    def _time_span(self) -> float:
        last = self._series.seconds[-1] if self._series.seconds else 0.0
        return last if last > 0.0 else 1.0

    def _label_font(self):
        font = self.font()
        font.setPixelSize(max(1, scaled_px(FPS_CHART_LABEL_PX)))
        return font

    def _on_theme_changed(self) -> None:
        self.update()

    # -- the crosshair --------------------------------------------------------------------------------------------
    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        self._cursor = self._cursor_at(event.position())
        self.update()
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        if self._cursor is not None:
            self._cursor = None
            self.update()
        super().leaveEvent(event)

    def _cursor_at(self, position: QPointF) -> ChartCursor | None:
        """The crosshair for one pointer position: nearest sample, readout flipped/clamped into the plot."""
        series = self._series
        if len(series.seconds) < 2:
            return None
        box = self.plot_box()
        # Sample 0 is the synthetic start (no window yet), so the crosshair only addresses measured samples.
        nearest = min(
            range(1, len(series.seconds)),
            key=lambda index: abs(self.sample_x(index) - position.x()),
        )
        seconds = series.seconds[nearest]
        fps = series.fps[nearest]
        rule_x = self.sample_x(nearest)
        # The dot sits ON the painted curve: for a peak above the axis that is the ceiling band, while `text` below
        # states the sample's own rate - the marker may be clamped, the readout never is.
        marker_y = self.curve_point(nearest).y()
        text = f"{_clock_label(seconds)} · {_fps_label(fps)} {i18n.tr(FPS_KEY)}"

        metrics = QFontMetricsF(self._label_font())
        pad = float(scaled_px(FPS_CHART_CURSOR_PAD_PX))
        width = float(metrics.horizontalAdvance(text)) + 2.0 * pad
        height = float(metrics.height()) + 2.0 * pad
        offset = float(scaled_px(FPS_CHART_CURSOR_OFFSET_PX))
        # Beside the pointer by default, flipped to the other side when that would leave the plot, then clamped so
        # an edge pointer still shows the whole readout.
        x = position.x() + offset
        if x + width > box.right():
            x = position.x() - width - offset
        y = position.y() - height - offset
        if y < box.top():
            y = position.y() + offset
        x = min(max(x, box.left()), max(box.left(), box.right() - width))
        y = min(max(y, box.top()), max(box.top(), box.bottom() - height))
        return ChartCursor(
            index=nearest,
            seconds=seconds,
            fps=fps,
            text=text,
            rule_x=rule_x,
            marker=QPointF(rule_x, marker_y),
            readout=QRectF(x, y, width, height),
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        series = self._series
        if len(series.seconds) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        box = self.plot_box()
        left, top, right, bottom = box.left(), box.top(), box.right(), box.bottom()
        low, high = self.axis_range()

        axis = _chart_token("axis")
        painter.setPen(QPen(axis, 1))
        painter.drawLine(QPointF(left, top), QPointF(left, bottom))
        painter.drawLine(QPointF(left, bottom), QPointF(right, bottom))

        font = self._label_font()
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text_height = float(metrics.height())
        painter.setPen(QPen(_chart_token("label"), 1))
        y_label_width = left - scaled_px(4)
        painter.drawText(QRectF(0.0, top - text_height / 2.0, y_label_width, text_height),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         f"{_fps_label(high)} {i18n.tr(FPS_KEY)}")
        painter.drawText(QRectF(0.0, bottom - text_height / 2.0, y_label_width, text_height),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         _fps_label(low))
        x_label_top = bottom + scaled_px(2)
        painter.drawText(QRectF(left, x_label_top, float(scaled_px(80)), text_height),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop), _clock_label(0.0))
        end_label = _clock_label(series.seconds[-1])
        end_width = float(metrics.horizontalAdvance(end_label)) + 2.0
        painter.drawText(QRectF(right - end_width, x_label_top, end_width, text_height),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop), end_label)

        # The polyline is built from `curve_points()` - the same mapping a test reads - so no vertex can sit outside
        # the box or on its top border: samples above the axis top are held on the ceiling band and marked. It is
        # drawn as ONE continuous subpath with real joins: building per-segment subpaths prevented joins, restarted
        # caps/dash phases, and dashing every span that touched an above-top sample tore steep/multi-jump curves
        # into disconnected dashes instead of one readable line.
        points = self.curve_points()
        off_scale = set(self.off_scale_indices())
        plot_rect = QRectF(left, top, right - left, bottom - top)
        painter.setClipRect(plot_rect)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        line_pen = QPen(_chart_token("line"), max(1.0, float(scaled_px(FPS_CHART_LINE_PX))),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(line_pen)
        painter.drawPath(_curve_path(points))

        radius = float(scaled_px(FPS_CHART_CLIPPED_MARKER_PX))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_chart_token("line"))
        for index in sorted(off_scale):
            painter.drawEllipse(points[index], radius, radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        cursor = self._cursor
        if cursor is not None:
            _paint_crosshair(painter, cursor, plot_rect)


def _curve_path(points) -> QPainterPath:
    """The whole curve as ONE continuous subpath, so every vertex gets a real join and no span restarts a cap."""
    path = QPainterPath(points[0])
    for point in points[1:]:
        path.lineTo(point)
    return path


def _paint_crosshair(painter: QPainter, cursor: ChartCursor, plot_rect: QRectF) -> None:
    """The vertical rule, the dot and the readout. Everything is clamped to the plot by the cursor's geometry."""
    painter.setPen(QPen(_chart_token("axis"), 1, Qt.PenStyle.DashLine))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawLine(QPointF(cursor.rule_x, plot_rect.top()), QPointF(cursor.rule_x, plot_rect.bottom()))

    radius = float(scaled_px(FPS_CHART_CURSOR_RADIUS_PX))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_chart_token("line"))
    painter.drawEllipse(cursor.marker, radius, radius)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    painter.setBrush(_chart_token("surface"))
    painter.setPen(QPen(_chart_token("axis"), 1))
    painter.drawRoundedRect(cursor.readout, 3.0, 3.0)
    painter.setPen(QPen(_chart_token("line"), 1))
    painter.drawText(cursor.readout, int(Qt.AlignmentFlag.AlignCenter), cursor.text)
