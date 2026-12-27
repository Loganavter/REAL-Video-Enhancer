"""The Properties window's speed chart: a crosshair instead of a tooltip, and a y axis that ignores a lone spike.

(2026-12-02) looking at the RVE tab: *"тут нужно тултип убрать и вместо него сделать нормальное отображение
курсора на графе как во всех графах по индустриальному дизайну. И ещё что это за 135фпс? Откуда эти цифры бреда
берутся?"* The curve is ``delta_frames / delta_seconds`` between sparse samples, so one short window - the first
sample after the synthetic start, a sub-frame delta, or the final drain - can read far above the run's cadence. On a
160x120 clip at ~16 fps, a 7 ms frame is 135 fps, and the old axis took the maximum: the whole body flattened under
one point.

Pinned here, offscreen, on the REAL ``FpsChart`` and the REAL dialog:

(a) the axis TOP is the 95th percentile of the measured windows, not the maximum: a 135-fps spike in a 16-fps body
    does not become the top label, while the crosshair over that sample still reports 135;
(b) a pointer x maps to the NEAREST sample, and the readout names that sample's time and rate;
(c) the readout is clamped inside the plot at both edges - it does not hang off the chart;
(d) leaving the widget clears the crosshair, so the next paint draws none;
(e) the widget carries NO tooltip, and the per-phase averages it used to hide there are document content (the first
    RVE section, directly under the chart, also present in Copy all);
(f) a sample ABOVE that axis top ((2026-12-02) the
    curve ran into the top edge and was cut flat there) is held on a marked ceiling band under the border: no
    vertex leaves the box and none paints over the top border, the above-top samples are still dotted, and the
    crosshair over a clamped peak still reports the sample's own rate. The curve is now ONE continuous solid
    stroke with real joins: per-segment paths and dashes on every span touching an above-top sample tore a
    multi-jump series (many rapid peaks/valleys with off-scale samples) into dozens of disconnected fragments.
    A series with nothing above its top paints on the same linear map as before - the fix adds a band, it does
    not rescale a normal curve.

Each test drives the widget's own mouse handler and reads the ``ChartCursor`` the next paint would use; the curve's
vertices come from ``curve_points()``, the same mapping ``paintEvent`` draws with. Nothing here needs a window or a GPU.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The app and the backend both live in a `src` namespace package; the suite's conftest puts the backend first. The
# app's `src.constants` must come from the app root (same pattern as `test_queue_properties.py`).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when the interpreter does not have them.
try:  # pragma: no cover - the branch taken depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence
if "resources_rc" not in sys.modules:  # a test tree has no compiled resource blob
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QFontMetricsF, QMouseEvent  # noqa: E402

from src.sidecar_paths import report_path_for_output  # noqa: E402
from src.ui.render.RenderQueue import JobState  # noqa: E402
from src.ui.dialogs import queue_properties as properties_module  # noqa: E402

# Leave the suite's path order as it was (the app modules are imported and bound now).
sys.path[:] = _ORIGINAL_SYS_PATH


@pytest.fixture(autouse=True)
def _reports_dir(tmp_path, monkeypatch):
    """Run reports live in the service reports folder: point it at this test's tmp tree."""
    from src import sidecar_paths

    monkeypatch.setattr(sidecar_paths, "REPORTS_PATH", str(tmp_path / "reports"))


@pytest.fixture(autouse=True)
def _application(qapp):
    """The suite's one ``QApplication`` plus the app palette the chart reads at paint time."""
    from src.ui.theme import toolkit_theme

    toolkit_theme.install(qapp)
    return qapp


ADDED_WALL = 1_766_000_000.0
STARTED_WALL = 1_766_000_010.0
FINISHED_WALL = 1_766_000_022.5

#: The body rate of the synthetic run, and the single outlier the old axis chased.
BODY_FPS = 16.0
SPIKE_FPS = 135.0
SPIKE_INDEX = 30
SAMPLE_COUNT = 61

PHASES = {"gate": 0.4, "infer": 41.6, "up_wall": 18.4}


def _series(spike_index: int = SPIKE_INDEX) -> properties_module.FpsSeries:
    """A flat 16-fps run with ONE 135-fps window - the shape the user saw on the 160x120 clip."""
    seconds = tuple(round(index * 0.0625, 3) for index in range(SAMPLE_COUNT))
    fps = [0.0] + [BODY_FPS] * (SAMPLE_COUNT - 1)
    fps[spike_index] = SPIKE_FPS
    return properties_module.FpsSeries(
        frames=tuple(range(SAMPLE_COUNT)),
        seconds=seconds,
        fps=tuple(fps),
    )


#: The overflow fixture: a 20-fps body whose last four windows run far above the run's 95th percentile.
OVERFLOW_BODY_FPS = 20.0
OVERFLOW_PEAK_FPS = (88.0, 97.0, 106.0, 115.0)
OVERFLOW_PEAK_INDICES = (30, 38, 46, 54)


def _overflow_series() -> properties_module.FpsSeries:
    """A body with four peaks ABOVE its percentile top - the user's crop, in numbers.

    60 measured windows: 56 at the body rate and four at 88..115 fps. The nearest-rank 95th percentile of that mix is
    88, so the 97/106/115 windows sit off the scale - exactly the shape whose tops ran into the plot's upper edge.
    """
    seconds = tuple(round(index * 0.1, 2) for index in range(SAMPLE_COUNT))
    fps = [0.0] + [OVERFLOW_BODY_FPS] * (SAMPLE_COUNT - 1)
    for index, rate in zip(OVERFLOW_PEAK_INDICES, OVERFLOW_PEAK_FPS):
        fps[index] = rate
    return properties_module.FpsSeries(
        frames=tuple(range(SAMPLE_COUNT)),
        seconds=seconds,
        fps=tuple(fps),
    )


def _calm_series() -> properties_module.FpsSeries:
    """A two-level run with NOTHING above its own percentile top: 30 windows at 24 fps, 10 at 12."""
    seconds = tuple(round(index * 0.1, 2) for index in range(41))
    fps = [0.0] + [24.0] * 30 + [12.0] * 10
    return properties_module.FpsSeries(
        frames=tuple(range(41)),
        seconds=seconds,
        fps=tuple(fps),
    )


#: The broken-line fixture: a rapid multi-jump run (240 windows). High peaks every ninth sample climb past
#: the 95th-percentile top, deep valleys every fifth sample fall to 8-11 fps, and the rest zigzags between.
MULTI_JUMP_COUNT = 240


def _multi_jump_series() -> properties_module.FpsSeries:
    """Many rapid peaks and valleys, several above the robust axis top - the shape the user saw break up."""
    seconds = tuple(round(index * 0.05, 3) for index in range(MULTI_JUMP_COUNT))
    fps = [0.0]
    for index in range(1, MULTI_JUMP_COUNT):
        if index % 9 == 0:
            rate = 40.0 + (index % 7) * 5.0
        elif index % 5 == 0:
            rate = 8.0 + (index % 4)
        else:
            rate = 18.0 + ((index * 7) % 11)
        fps.append(rate)
    return properties_module.FpsSeries(
        frames=tuple(range(MULTI_JUMP_COUNT)),
        seconds=seconds,
        fps=tuple(fps),
    )


def _multi_jump_chart() -> properties_module.FpsChart:
    chart = properties_module.FpsChart(_multi_jump_series())
    chart.resize(900, chart.height())
    return chart


def _chart(series: properties_module.FpsSeries | None = None) -> properties_module.FpsChart:
    chart = properties_module.FpsChart(series if series is not None else _series())
    chart.resize(520, chart.height())
    return chart


def _move(chart, x: float, y: float | None = None) -> None:
    """Drive the widget's own handler with a real ``QMouseEvent`` - no QTest, no window."""
    if y is None:
        y = chart.plot_box().center().y()
    local = QPointF(float(x), float(y))
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        local,
        local,
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    chart.mouseMoveEvent(event)


# --- (0) the top tick label has breathing room above the plot -------------------------------------------------


@pytest.mark.parametrize("factor", [1.0, 1.25, 1.5])
def test_the_top_tick_label_has_breathing_room_above_the_widget_top(factor):
    """The top y tick is centered on the box's top, so TOP must clear half the real label height plus air.

    With TOP=10 design px the label rect started ~1.8 px below the widget's top edge at scale 1.0 and its glyphs
    nearly touched it; the top of the chart read cramped. The label rect's top, measured with the chart's own font,
    must now sit at least `scaled_px(6)` below the widget top at every scale.
    """
    from sli_ui_toolkit.managers import UiScale, scaled_px

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(factor)
    try:
        chart = _chart()
        metrics = QFontMetricsF(chart._label_font())
        label_top = chart.plot_box().top() - metrics.height() / 2.0
        assert label_top >= scaled_px(6), (
            f"at factor {factor} the top tick label rect starts {label_top:.2f} px below the widget top; "
            f"it needs at least {scaled_px(6):.2f} px of breathing room"
        )
    finally:
        scale.set_factor(before)


def test_the_extra_top_room_does_not_shrink_the_plotted_box():
    """TOP and HEIGHT grew together by 8 design px: the curve still gets its 92 design px of height."""
    from sli_ui_toolkit.managers import UiScale, scaled_px

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    try:
        assert (
            properties_module.FPS_CHART_HEIGHT_PX
            - properties_module.FPS_CHART_TOP_PX
            - properties_module.FPS_CHART_BOTTOM_PX
        ) == 92
        chart = _chart()
        assert chart.height() == scaled_px(properties_module.FPS_CHART_HEIGHT_PX)
        assert chart.plot_box().top() == pytest.approx(scaled_px(properties_module.FPS_CHART_TOP_PX))
        assert chart.plot_box().height() == pytest.approx(
            scaled_px(
                properties_module.FPS_CHART_HEIGHT_PX
                - properties_module.FPS_CHART_TOP_PX
                - properties_module.FPS_CHART_BOTTOM_PX
            )
        )
    finally:
        scale.set_factor(before)


# --- (a) the axis top is robust, the spike stays readable through the cursor -----------------------------------


def test_a_single_spike_does_not_set_the_top_but_the_crosshair_reads_it():
    chart = _chart()
    _low, high = chart.axis_range()

    assert properties_module._fps_label(high) != "135", (
        "the top label must not be the single 135-fps window: that is the axis chasing one point"
    )
    assert high < SPIKE_FPS

    _move(chart, chart.sample_x(SPIKE_INDEX), chart.plot_box().center().y())
    cursor = chart.cursor()
    assert cursor is not None
    assert cursor.index == SPIKE_INDEX
    assert cursor.fps == SPIKE_FPS, "the crosshair must still report the spike's own rate, unclipped"
    assert "135" in cursor.text
    assert cursor.marker.y() == pytest.approx(chart.ceiling_y()), (
        "a point above the robust top is held on the ceiling band, not outside the plot"
    )
    assert cursor.marker.y() > chart.plot_box().top(), "the clamped peak stops UNDER the border, not on it"


# --- (b) pointer x -> nearest sample, readout names its time and rate ------------------------------------------


def test_the_cursor_maps_a_pointer_to_the_nearest_sample_and_names_its_time_and_fps():
    chart = _chart()
    index = 12
    left = chart.sample_x(index)
    neighbour = chart.sample_x(index + 1)
    _move(chart, left + (neighbour - left) * 0.2)

    cursor = chart.cursor()
    assert cursor is not None
    assert cursor.index == index, "a point in the first fifth of the gap belongs to the left sample"
    assert cursor.seconds == pytest.approx(chart.series().seconds[index])
    assert cursor.fps == pytest.approx(chart.series().fps[index])
    assert properties_module._clock_label(chart.series().seconds[index]) in cursor.text
    assert properties_module._fps_label(chart.series().fps[index]) in cursor.text
    assert cursor.text.endswith("fps")


# --- (c) the readout stays inside the plot at both edges -------------------------------------------------------


@pytest.mark.parametrize("edge", ["left", "right"])
def test_the_readout_is_clamped_inside_the_plot_at_the_edges(edge):
    chart = _chart()
    box = chart.plot_box()
    pointer_x = box.left() if edge == "left" else box.right()
    _move(chart, pointer_x, box.center().y())

    cursor = chart.cursor()
    assert cursor is not None
    readout = cursor.readout
    assert readout.left() >= box.left() - 0.01
    assert readout.right() <= box.right() + 0.01
    assert readout.top() >= box.top() - 0.01
    assert readout.bottom() <= box.bottom() + 0.01


# --- (d) leaving the widget clears the crosshair ---------------------------------------------------------------


def test_leaving_the_widget_clears_the_crosshair():
    chart = _chart()
    _move(chart, chart.plot_box().center().x())
    assert chart.cursor() is not None

    chart.leaveEvent(QEvent(QEvent.Type.Leave))

    assert chart.cursor() is None, "the next paint must draw no crosshair"
    image = chart.grab().toImage()
    assert not image.isNull(), "the cleared paint still renders a valid chart"


# --- (f) samples above the axis top stay inside the plot -------------------------------------------------------


def test_every_painted_vertex_of_an_over_the_top_series_lies_inside_the_plot_box():
    """The user's clip: four peaks above the robust top. Every vertex must stay in the box.

    This is the geometric statement the crop violated: the old painter mapped each sample straight through
    ``y_at(rate)``, so a 115-fps window in an 88-fps axis painted far above the box and was cut flat by the widget's
    edge. Vertices are read from ``curve_points()`` - the very mapping ``paintEvent`` draws with.
    """
    chart = _chart(_overflow_series())
    series = chart.series()
    box = chart.plot_box()
    points = chart.curve_points()
    off_scale = chart.off_scale_indices()

    assert off_scale, "the fixture must really overflow the axis, or this test proves nothing"
    assert len(points) == len(series.seconds), "the left-edge entry plus one vertex per measured sample"
    for point in points:
        assert box.left() - 0.01 <= point.x() <= box.right() + 0.01, f"x outside the plot: {point}"
        assert box.top() - 0.01 <= point.y() <= box.bottom() + 0.01, f"y outside the plot: {point}"

    ceiling = chart.ceiling_y()
    assert box.top() < ceiling < box.bottom(), "the overflow band is inside the box, under the border"
    assert min(point.y() for point in points) == pytest.approx(ceiling), (
        "the highest painted point is the ceiling itself - nothing climbs above it"
    )
    _low, high = chart.axis_range()
    for index in off_scale:
        assert series.fps[index] > high
        assert points[index].y() == pytest.approx(ceiling), "a clamped peak is drawn AT the ceiling, never above"


def test_the_crosshair_over_a_clamped_peak_reports_its_real_rate():
    """The clamp is a PAINT decision: the readout must still name the sample's own 115 fps, not the 88-fps ceiling."""
    chart = _chart(_overflow_series())
    series = chart.series()
    _low, high = chart.axis_range()
    peak = max(chart.off_scale_indices(), key=lambda index: series.fps[index])
    assert series.fps[peak] > high

    _move(chart, chart.sample_x(peak))
    cursor = chart.cursor()
    assert cursor is not None, "the pointer is inside the chart"
    assert cursor.index == peak
    assert cursor.fps == pytest.approx(series.fps[peak]), (
        "the readout must report the sample's own rate, not the rate its clamped point is drawn at"
    )
    assert properties_module._fps_label(series.fps[peak]) in cursor.text
    assert properties_module._fps_label(high) not in cursor.text, "the axis top is not this sample's rate"
    assert cursor.marker.y() == pytest.approx(chart.ceiling_y())
    assert cursor.marker.y() > chart.plot_box().top(), "the dot sits under the border, on the painted curve"


def test_a_series_inside_its_axis_paints_on_the_same_linear_map_as_before():
    """No overflow, no band, no moved point: 24 fps at the top stays 24 fps at the top, exactly as it painted."""
    series = _calm_series()
    chart = _chart(series)
    box = chart.plot_box()
    low, high = chart.axis_range()

    assert chart.off_scale_indices() == ()
    assert chart.ceiling_y() == pytest.approx(box.top()), "nothing to hold means the axis top is the box top"
    for index in range(1, len(series.seconds)):
        expected = box.bottom() - box.height() * ((series.fps[index] - low) / (high - low))
        assert chart.curve_point(index).y() == pytest.approx(expected, abs=1e-9), (
            f"sample {index} moved although nothing in this series is above the axis top"
        )
    entry = chart.curve_points()[0]
    assert entry.x() == pytest.approx(box.left()), "the curve still enters at the left edge"
    assert entry.y() == pytest.approx(chart.curve_point(1).y())

    image = chart.grab().toImage()
    assert not image.isNull()
    accent = properties_module._chart_token("line")
    drawn = sum(
        1
        for y in range(image.height())
        for x in range(image.width())
        if _near(image.pixelColor(x, y), accent)
    )
    assert drawn >= 50, f"the unchanged curve still paints ({drawn} accent pixels)"


def _near(pixel, target, tolerance: int = 40) -> bool:
    """Whether a grabbed pixel is the line's colour (the same tolerance the report-chart test uses)."""
    return (
        abs(pixel.red() - target.red()) <= tolerance
        and abs(pixel.green() - target.green()) <= tolerance
        and abs(pixel.blue() - target.blue()) <= tolerance
    )


def _accent_pixels_in_plot(chart) -> tuple[set[tuple[int, int]], float, float]:
    """The grabbed accent pixels inside the plot box, plus image-to-widget x/y scale factors."""
    image = chart.grab().toImage()
    assert not image.isNull(), "an offscreen grab still renders the chart"
    accent = properties_module._chart_token("line")
    box = chart.plot_box()
    scale_x = image.width() / float(chart.width())
    scale_y = image.height() / float(chart.height())
    x0 = max(0, int(math.floor(box.left() * scale_x)))
    x1 = min(image.width() - 1, int(math.ceil(box.right() * scale_x)))
    y0 = max(0, int(math.floor(box.top() * scale_y)))
    y1 = min(image.height() - 1, int(math.ceil(box.bottom() * scale_y)))
    painted = {
        (x, y)
        for y in range(y0, y1 + 1)
        for x in range(x0, x1 + 1)
        if _near(image.pixelColor(x, y), accent)
    }
    return painted, scale_x, scale_y


def _component_count(pixels: set[tuple[int, int]]) -> int:
    """Number of 8-connected groups of painted pixels."""
    unseen = set(pixels)
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbour = (x + dx, y + dy)
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        stack.append(neighbour)
    return components


def test_a_multi_jump_series_paints_as_one_connected_curve():
    """Painted pixels, not just vertices: many rapid jumps with off-scale peaks must read as one line.

    The per-segment/dashed painter split the curve into dozens of disconnected accent fragments whenever a
    steep span touched an above-top sample. A multi-jump series must paint as ONE 8-connected stroke across the
    plot while still clamping and marking its off-scale peaks.
    """
    chart = _multi_jump_chart()
    assert chart.off_scale_indices(), "the fixture must include samples above the robust axis top"
    pixels, scale_x, _scale_y = _accent_pixels_in_plot(chart)
    assert pixels, "the multi-jump curve must paint accent pixels"
    components = _component_count(pixels)
    assert components == 1, (
        f"the painted curve broke into {components} disconnected pieces; "
        "a multi-jump series must read as one continuous line"
    )
    box = chart.plot_box()
    columns = [x for x, _y in pixels]
    assert min(columns) <= box.left() * scale_x + 2, "the curve must reach the plot's left edge"
    assert max(columns) >= box.right() * scale_x - 2, "the curve must reach the plot's right edge"


def test_every_span_of_a_multi_jump_curve_is_painted_without_dash_gaps():
    """Walk the painted centerline across every span, steep jumps included: no dash gaps remain."""
    chart = _multi_jump_chart()
    pixels, scale_x, scale_y = _accent_pixels_in_plot(chart)
    points = chart.curve_points()
    assert len(points) > 2
    missing: list[tuple[int, float, int, int]] = []
    for position in range(1, len(points)):
        start, end = points[position - 1], points[position]
        length = math.hypot((end.x() - start.x()) * scale_x, (end.y() - start.y()) * scale_y)
        steps = max(2, int(math.ceil(length * 2.0)))
        for step in range(steps + 1):
            t = step / steps
            px = int(round((start.x() + (end.x() - start.x()) * t) * scale_x))
            py = int(round((start.y() + (end.y() - start.y()) * t) * scale_y))
            if not any(
                (px + dx, py + dy) in pixels
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            ):
                missing.append((position, t, px, py))
    assert not missing, (
        f"{len(missing)} centerline pixels are unpainted (first {missing[:5]}): "
        "steep and multi-jump spans must be solid and continuous, not dashed or gapped"
    )


def test_the_curve_does_not_paint_over_the_plots_top_border():
    """A pixel proof at the box's top edge - the crop's flat cut was the curve painting AT and past it.

    The chart draws no top border of its own, so the border is the box's top row: nothing in the line's colour may
    appear there or on the row under it. The clamped peak must still be PAINTED on the band, or "nothing drawn"
    would pass this check for the wrong reason.
    """
    chart = _chart(_overflow_series())
    box = chart.plot_box()
    ceiling = chart.ceiling_y()
    image = chart.grab().toImage()
    assert not image.isNull(), "an offscreen grab still renders the chart"
    accent = properties_module._chart_token("line")
    ratio = image.width() / float(chart.width())

    def painted(x: float, y: float) -> bool:
        column, row = int(round(x * ratio)), int(round(y * ratio))
        if not (0 <= column < image.width() and 0 <= row < image.height()):
            return False
        return _near(image.pixelColor(column, row), accent)

    top_row = int(math.floor(box.top()))
    columns = range(int(math.ceil(box.left())) + 1, int(math.floor(box.right())))
    on_border = [(x, y) for y in (top_row, top_row + 1) for x in columns if painted(x, y)]
    assert not on_border, (
        f"{len(on_border)} curve pixels sit on the plot's top border (y={top_row}/{top_row + 1}, first "
        f"{on_border[:4]}): that is the cut-off curve the user reported"
    )

    peak = max(chart.off_scale_indices(), key=lambda index: chart.series().fps[index])
    peak_x = chart.curve_point(peak).x()
    band = int(math.floor(ceiling))
    assert any(
        painted(x, y)
        for y in range(band, band + 3)
        for x in range(int(peak_x) - 3, int(peak_x) + 4)
    ), "the clamped peak must be visible on the band - dropping it would also look 'not cut off', and be a lie"


# --- (e) no tooltip; the phase averages are document content ----------------------------------------------------


def _job(path: Path, *, output: Path):
    return types.SimpleNamespace(
        inputFile=str(path),
        outputPath=str(output),
        modelScale=4,
        interpolateTimes=2,
        encoderCommand="-c:v libx264 -crf 18",
        upscaleModelFile="/models/realesrgan-x4plus.pth",
        upscaleModelArch="realesrgan",
        interpolateModelFile=None,
        deblurModelFile=None,
        denoiseModelFile=None,
        decompressModelFile=None,
        sceneChangeModelFile=None,
        overrideUpscaleScale=None,
        ensemble=False,
        dyanmicScaleOpticalFlow=True,
        sloMoMode=False,
        benchmarkMode=False,
        tilingEnabled=True,
        tilesize="256",
        backend="tensorrt",
        hdrMode=False,
        startTime=None,
        endTime=None,
        videoFrameCount=240,
        state=JobState(
            status="done",
            progress=1.0,
            added_mono=100.0,
            added_wall=ADDED_WALL,
            started_mono=110.0,
            started_wall=STARTED_WALL,
            finished_mono=122.5,
            finished_wall=FINISHED_WALL,
            source_seconds=10.0,
        ),
    )


def _probe(_path: str):
    return properties_module.ProbeResult(fields={}, reasons={}, source="fake probe")


def _dialog(tmp_path: Path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"x" * 10)
    output = tmp_path / "clip_2x.mp4"
    output.write_bytes(b"y" * 1536)
    series = _series()
    _report = Path(report_path_for_output(str(output)))
    _report.parent.mkdir(parents=True, exist_ok=True)
    _report.write_text(
        json.dumps({
            "run": {"output": str(output), "frames": 240},
            "settings": {"quality_preset": "best"},
            "phases_ms_per_frame": dict(PHASES),
            "fps_series": {
                "frames": list(series.frames),
                "seconds": list(series.seconds),
                "fps": list(series.fps),
            },
        }),
        encoding="utf-8",
    )
    return properties_module.QueuePropertiesDialog(_job(source, output=output), probe=_probe, blocking=False)


def test_the_chart_has_no_tooltip_and_the_phase_averages_are_document_content(tmp_path):
    dialog = _dialog(tmp_path)
    try:
        chart = dialog.chart
        assert chart is not None
        assert not chart.toolTip(), "the chart must not hide the report's numbers in a tooltip any more"

        rve = dialog.properties.tab("RVE")
        assert rve.sections[0].title == "Per-phase cost (ms/frame)", (
            "the phase averages are the chart's caption: the document's first section, directly under it"
        )
        text = dialog.plain_text()
        for key, value in PHASES.items():
            assert f"{key}: {value:g} ms/frame" in text, f"Copy all must carry {key}={value}"
        assert "State: Finished" in text
    finally:
        dialog.close()


def test_the_document_states_the_rate_the_series_reports_and_its_own_frame_count():
    """The chart's caption: what the curve IS, in numbers a reader can check against the run.

    (2026-12-02) the axis read 135 fps on a run whose own report says 493 frames over 22.17 s (22.2 fps), and
    asked where such a number comes from. The curve is a WINDOW rate and - until the sampler counter is fixed - the
    series can count more frames than the run produced (628 vs 493 in his report). The document must print the series'
    own numbers and name the discrepancy, so a peak reads as a window, not as the model's throughput.
    """
    from src.ui.dialogs.queue_properties import _speed_caption_section

    report = {
        "run": {"frames": 493},
        "fps_series": {
            "frames": [0, 180, 187, 628],
            "seconds": [0.0, 6.775, 6.89, 22.17],
            "fps": [0.0, 43.5, 135.135, 117.6],
        },
    }
    section = _speed_caption_section(report)
    assert section is not None, "a report with a series must state its own numbers"
    text = " | ".join(f"{row.label}: {row.value}" for row in section.rows)
    assert "628 frames / 22.17 s" in text, text
    assert "window rate" in text, text
    assert "the run reports 493 frames, the series 628" in text, (
        f"the discrepancy is the whole point - it must be printed: {text}"
    )

    # A report without a series has nothing to state (the chart is not built either).
    assert _speed_caption_section({"run": {"frames": 493}}) is None
