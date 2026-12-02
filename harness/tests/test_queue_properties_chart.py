"""The Properties window's speed chart: a crosshair instead of a tooltip, and a y axis that ignores a lone spike.

Owner, 2026-12-02, looking at the RVE tab: *"тут нужно тултип убрать и вместо него сделать нормальное отображение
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
    RVE section, directly under the chart, also present in Copy all).

Each test drives the widget's own mouse handler and reads the ``ChartCursor`` the next paint would use; nothing here
needs a window or a GPU.
"""

from __future__ import annotations

import json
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
from PySide6.QtGui import QMouseEvent  # noqa: E402

from src.ui.RenderQueue import JobState  # noqa: E402
from src.ui.dialogs import queue_properties as properties_module  # noqa: E402

# Leave the suite's path order as it was (the app modules are imported and bound now).
sys.path[:] = _ORIGINAL_SYS_PATH


@pytest.fixture(autouse=True)
def _application(qapp):
    """The suite's one ``QApplication`` plus the app palette the chart reads at paint time."""
    from src.ui import toolkit_theme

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
    """A flat 16-fps run with ONE 135-fps window - the shape the owner saw on the 160x120 clip."""
    seconds = tuple(round(index * 0.0625, 3) for index in range(SAMPLE_COUNT))
    fps = [0.0] + [BODY_FPS] * (SAMPLE_COUNT - 1)
    fps[spike_index] = SPIKE_FPS
    return properties_module.FpsSeries(
        frames=tuple(range(SAMPLE_COUNT)),
        seconds=seconds,
        fps=tuple(fps),
    )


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
    assert cursor.marker.y() == pytest.approx(chart.plot_box().top()), (
        "a point above the robust top is drawn on the top edge, not outside the plot"
    )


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
    (tmp_path / "clip_2x.report.json").write_text(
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

    Owner, 2026-12-02: the axis read 135 fps on a run whose own report says 493 frames over 22.17 s (22.2 fps), and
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
