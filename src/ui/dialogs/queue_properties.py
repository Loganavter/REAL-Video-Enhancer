"""The Render Queue's **Properties…** window: what the selected queue item's file actually is, and what RVE will do
with it.

(measured 2026-11-24) The window has **two tabs** (Video / RVE), and
the RVE tab carries the queue's own record - position, timestamps, models, coefficients and the run report's numbers.

Structure taken from the sibling app's `ImagePropertiesDialog` (``_reference/`` in that checkout): one painted document per
tab with a heading per group and a real table per group, the file's own name as the title, a **Copy all** action, and -
the rule that matters - **a value the probe could not measure renders as an em dash, never as a plausible default**.
Its plugin machinery is deliberately not ported: RVE has no plugin system and one window does not need one.

What is measured, and by which probe
------------------------------------
One read-only probe at open time: the shared backend ``VideoProbe`` (``backend/src/utils/ffprobe.py``) runs one
``ffprobe -show_format -show_streams`` JSON read and answers the container, the video stream (codec, frame size, pixel
format, chroma layout, bit depth, frame rate, frame count, duration, colour metadata) and the audio and subtitle
streams. When the container declares no ``nb_frames`` the probe's one-read precedence asks the whole-file packet count
for the exact frame count and names the reading that answered it (``nb_frames``/``packets``/``duration_x_fps``). The
window's caption names ffprobe and its version (``probe: ffprobe 7.0``); when no probe answered, the caption reads
``probe: no probe answered`` and every row is an em dash with the probe's reason.

Anything the probe did not answer is a bare em dash, never a plausible default ("assume tv" is not a measurement). The
probe has a hard timeout, so a dead network input cannot hang the window forever; there is no background thread
because the window is a one-shot read of a local file.

The RVE tab is not probed: it is the queue item's own record (``RenderOptions`` + ``JobState``) and, when one exists
in the service reports folder, the run report. The report is the only honest source for "what this run
cost" and "which settings it actually used" - the live settings can differ from what a past run used, so without a
report those rows are em dashes, not the live values. The tab's **Result** section names the run's outcome (Finished /
Failed / Rendering / Not yet started) and, for a failure, the reason the queue recorded: a finished item is the one a
user opens this window to inspect, and the timestamps alone never said whether the run succeeded. The Files section
reads the output's size from disk the same way it reads the input's, so a run that has not written its output yet
shows an em dash rather than ``0 B``.

The report's speed is a CURVE, not an average (measured 2026-11-28). The tab paints ``report["fps_series"]`` - the backend's sparse
``(frame, seconds)`` samples turned into window rates - in a small ``QWidget`` above the document (``FpsChart``). The
curve carries a crosshair - a vertical rule at the nearest sample, a dot on the line and a time/fps readout that
follows the pointer - instead of a tooltip, and the per-phase averages that used to be a row are the document's first
section, directly under the chart. The y top is the windows' 95th percentile (one 135-fps window must not flatten a
16-fps run), so a sample can sit ABOVE the axis: it is held on a thin marked ceiling band under the top border and
marked with a dot, while the curve itself is painted as ONE continuous solid polyline with real joins - the curve
visibly leaves the scale instead of running into the edge and being cut flat there, and the crosshair still reports
that sample's own rate. A report written before that series existed shows one
"Processing speed" row, exactly like every other unmeasured fact here.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from .toolkit_dialogs import TOOLKIT_AVAILABLE, ToolkitDialog, _action_row, _tk_button
from ...sidecar_paths import report_path_for_output
from ..text import i18n
from ..layout.layout_metrics import scale_layout
from backend.src.utils.ffprobe import (
    MEASURED_DURATION_X_FPS,
    MEASURED_PACKETS,
    VideoProbe,
)

if TOOLKIT_AVAILABLE:  # pragma: no branch - the toolkit is what the window is made of
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.managers import scaled_px
    from sli_ui_toolkit.widgets import (
        HeadingBlock,
        InlineKind,
        InlineSpan,
        ParagraphBlock,
        TableBlock,
    )
    from sli_ui_toolkit.widgets import OverlayScrollArea, Text, TopTabHost

#: A measurement that did not happen. One character, shared by the model, the document and the tests.
EM_DASH = "—"

#: Semantic JSON-pack keys for the `format_*` helpers (resolved through the i18n facade).
_KEY_TEXT_YES = "ui.queue.properties.yes"
_KEY_TEXT_NO = "ui.queue.properties.no"
_KEY_FPS = "ui.queue.properties.fps"
_KEY_NO_PROBE_FIELD = "ui.queue.properties.no_probe_field"

#: Every field the Video group reports, in display order. A field the probe did not answer is an em dash.
VIDEO_FIELDS = (
    "codec",
    "width",
    "height",
    "pixel_format",
    "chroma_subsampling",
    "bit_depth",
    "fps",
    "frames",
    "duration",
    "color_space",
    "color_primaries",
    "color_transfer",
    "color_range",
)

#: Why a field is empty when the probe itself has nothing more specific to say. The window paints a bare em dash, so
#: these strings are the model's record of what was looked at, not what might be assumed.
DEFAULT_REASONS = {
    "container": "ui.queue.properties.reason_container",
    "codec": "ui.queue.properties.reason_codec",
    "resolution": "ui.queue.properties.reason_resolution",
    "pixel_format": "ui.queue.properties.reason_pixel_format",
    "chroma_subsampling": "ui.queue.properties.reason_chroma_subsampling",
    "bit_depth": "ui.queue.properties.reason_bit_depth",
    "fps": "ui.queue.properties.reason_fps",
    "frames": "ui.queue.properties.reason_frames",
    "duration": "ui.queue.properties.reason_duration",
    "color_space": "ui.queue.properties.reason_color_space",
    "color_primaries": "ui.queue.properties.reason_color_primaries",
    "color_transfer": "ui.queue.properties.reason_color_transfer",
    "color_range": "ui.queue.properties.reason_color_range",
}


# --------------------------------------------------------------------------------------------------------------------
# The model: tabs of sections of labelled rows, and what a row with no value says instead
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PropertyRow:
    """One labelled line. ``value`` empty means "the probe could not answer", and ``reason`` says why."""

    label: str
    value: str = ""
    reason: str = ""

    @property
    def display_value(self) -> str:
        return self.value or EM_DASH


@dataclass(frozen=True)
class PropertySection:
    title: str
    rows: tuple[PropertyRow, ...]


@dataclass(frozen=True)
class PropertiesTab:
    """One tab's document: a title for the tab strip and its grouped rows.

    ``fps_series`` (RVE only) is the run's speed curve, painted as a chart above the document - it replaces the
    per-phase average row that used to sit in the report. Those averages are a normal property section of their
    own (the document's first one, directly under the chart), so they stay readable and Copy all keeps them.
    """

    title: str
    sections: tuple[PropertySection, ...]
    fps_series: "FpsSeries | None" = None


@dataclass(frozen=True)
class QueueProperties:
    """Everything the window shows: the file's name, which row it describes, which probe answered, and the tabs."""

    name: str
    subtitle: str
    tabs: tuple[PropertiesTab, ...]
    probe_caption: str = ""

    def tab(self, title: str) -> PropertiesTab:
        return next(tab for tab in self.tabs if tab.title == title)

    def as_plain_text(self) -> str:
        """The document as text - the Copy all payload, both tabs."""
        lines = [self.name, "", self.subtitle]
        if self.probe_caption:
            lines.append(self.probe_caption)
        for tab in self.tabs:
            lines.extend(["", f"== {tab.title} =="])
            for section in tab.sections:
                lines.extend(["", section.title])
                for row in section.rows:
                    lines.append(f"{row.label}: {row.display_value}")
        return "\n".join(lines)


@dataclass(frozen=True)
class FpsSeries:
    """The run's speed over time, ready to paint: seconds on the x axis, windowed fps on the y axis.

    Produced by the backend (`backend/src/utils/FpsSeries.py`) and read here through `_report_fps_series`; the
    lists are equal-length and monotonic, starting at ``(0, 0.0, 0.0)``. ``fps[0]`` is the synthetic start's
    placeholder - a rate needs a window - and every later point is ``delta_frames / delta_seconds``.
    """

    frames: tuple[int, ...]
    seconds: tuple[float, ...]
    fps: tuple[float, ...]

    @property
    def duration(self) -> float:
        return self.seconds[-1] if self.seconds else 0.0


@dataclass(frozen=True)
class ProbeResult:
    """What a probe measured, and why each field it could not measure is empty.

    ``fields`` holds the measured values by :data:`VIDEO_FIELDS` key; ``reasons`` holds the missing ones' reasons;
    ``audio``/``text`` are one dict per audio/subtitle stream (keyed by :data:`AUDIO_FIELDS`/:data:`TEXT_FIELDS`);
    ``error`` is set when every probe failed; ``source`` names the probe that answered, version included, for the
    caption and for the reader of a report.
    """

    fields: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)
    error: str = ""
    source: str = ""
    audio: tuple = ()
    text: tuple = ()


# --------------------------------------------------------------------------------------------------------------------
# Formatting. One place per value shape, so the window and the Copy all text never disagree.
# --------------------------------------------------------------------------------------------------------------------
def format_bytes(size: int) -> str:
    """``1536`` -> ``1.5 KB``. Binary units, one decimal above a kilobyte."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{int(size)} B"  # pragma: no cover - the loop always returns


def format_duration(seconds: float) -> str:
    """``10.01`` -> ``00:00:10.010``: hours, minutes, seconds and milliseconds, never a rounded minute count."""
    total_ms = int(round(float(seconds) * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def format_fps(fps: float) -> str:
    return f"{float(fps):g} {i18n.tr(_KEY_FPS)}"


def format_frame_count(frames, measured: str = "") -> str:
    """``495 (nb_frames)``: the count and the reading that answered it.

    The number alone cannot say whether it is the container's declaration, a demux count or `duration x fps`, and for
    one file those were three different numbers (493/495, measured 2026-11-25). A probe that reports no reading keeps
    the bare count, so an older backend still answers the row.
    """
    if not frames:
        return ""
    count = str(int(frames))
    return f"{count} ({measured})" if measured else count


def format_resolution(width: int, height: int) -> str:
    return f"{int(width)} x {int(height)}"


def format_bit_depth(depth: int) -> str:
    return f"{int(depth)} bit"


def format_hz(rate: int) -> str:
    return f"{int(rate)} Hz"


def format_bit_rate(bits_per_second) -> str:
    """A stream's bit rate in a unit a human reads (ffprobe reports bits/s)."""
    try:
        rate = float(bits_per_second)
    except (TypeError, ValueError):
        return str(bits_per_second)
    if rate >= 1_000_000:
        return f"{rate / 1_000_000:.1f} Mb/s"
    if rate >= 1000:
        return f"{rate / 1000:.0f} kb/s"
    return f"{rate:.0f} b/s"


def format_ms_per_frame(milliseconds: float) -> str:
    return f"{float(milliseconds):g} ms/frame"


def format_pixels(value) -> str:
    """A tile size, in pixels when it is a number (the entry stores it as text)."""
    text = str(value).strip()
    try:
        int(text)
    except ValueError:
        return text
    return f"{text} px"


def format_scale(value) -> str:
    return f"×{int(value)}"


def format_boolean(value, tr=None) -> str:
    """Booleans read Yes/No; a value that is not a boolean is not one of them."""
    tr = tr or i18n.tr
    return tr(_KEY_TEXT_YES) if bool(value) else tr(_KEY_TEXT_NO)


def format_wall_clock(timestamp) -> str:
    """A wall-clock timestamp as a human reads it; empty when there is no timestamp to read."""
    if timestamp is None:
        return ""
    try:
        from datetime import datetime

        return datetime.fromtimestamp(float(timestamp)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


# --------------------------------------------------------------------------------------------------------------------
# The probe: one shared ffprobe snapshot, the caption names ffprobe and its version
# --------------------------------------------------------------------------------------------------------------------
def _probe_result(fields: dict, reasons: dict, error: str, source: str, audio=(), text=()) -> ProbeResult:
    """Normalize a probe's answer: empty values are not measurements, and every gap carries a reason."""
    fields = dict(fields or {})
    reasons = dict(reasons or {})
    for key in VIDEO_FIELDS + ("container",):
        value = fields.get(key)
        if value in (None, "", 0, 0.0):
            fields.pop(key, None)
            reason = reasons.get(key) or error or DEFAULT_REASONS.get(key, _KEY_NO_PROBE_FIELD)
            reasons[key] = i18n.tr(reason)
    return ProbeResult(
        fields=fields,
        reasons=reasons,
        error=error,
        source=source,
        audio=tuple(stream for stream in (audio or ()) if stream),
        text=tuple(stream for stream in (text or ()) if stream),
    )


def _ffprobe_version_label(raw: str) -> str:
    """``ffprobe version 7.0 Copyright ...`` -> ``7.0``; an empty/unreadable first line -> ``""``."""
    lines = str(raw or "").strip().splitlines()
    line = lines[0].strip() if lines else ""
    if not line:
        return ""
    match = re.search(r"\bffprobe\s+version\s+(\S+)", line, re.IGNORECASE)
    if match:
        return match.group(1)
    if line.lower().startswith("ffprobe"):
        parts = line.split()
        return parts[2] if len(parts) >= 3 else ""
    return line.split()[0]


def _resolve_probe_paths(ffprobe_path: str | None, ffmpeg_path: str | None) -> tuple:
    """Fill unset probe paths from the app's bundled runtime constants; explicit arguments win.

    A source checkout has no ``bin/ffprobe``/``bin/ffmpeg``; the shared ``VideoProbe`` resolver then falls
    through to the sibling of ``ffmpeg_path`` and finally to ``PATH``, so the dev path keeps working.
    """
    if ffprobe_path is None or ffmpeg_path is None:
        try:
            from ...constants import FFMPEG_PATH, FFPROBE_PATH
        except ImportError:
            FFPROBE_PATH = FFMPEG_PATH = None
        if ffprobe_path is None:
            ffprobe_path = FFPROBE_PATH
        if ffmpeg_path is None:
            ffmpeg_path = FFMPEG_PATH
    return ffprobe_path, ffmpeg_path


def probe_video_file(
    path: str,
    *,
    ffprobe_path: str | None = None,
    ffmpeg_path: str | None = None,
    probe=None,
) -> ProbeResult:
    """Everything the shared ffprobe probe can measure about ``path`` right now, plus the reason for every gap.

    The window calls this with no arguments and the harness injects ``probe`` (an object with ``snapshot()``,
    ``packet_count()`` and ``probe_version``), so the composition is pinned without a media binary. Unset paths
    resolve from the app's bundled runtime constants; a missing ffprobe or an unreadable file is fail-open:
    every row is an em dash with the probe's reason and the caption reads ``no probe answered``.
    """
    if probe is None:
        ffprobe_path, ffmpeg_path = _resolve_probe_paths(ffprobe_path, ffmpeg_path)
        video_probe = VideoProbe(str(path), ffprobe_path=ffprobe_path, ffmpeg_path=ffmpeg_path)
    else:
        video_probe = probe
    snapshot = video_probe.snapshot()
    if snapshot is None:
        reason = getattr(video_probe, "reason", "") or i18n.tr("ui.queue.properties.ffprobe_unavailable")
        return _probe_result({}, {}, str(reason), "")

    fields = dict(snapshot.fields or {})
    if not getattr(snapshot, "video_stream", None) or not fields.get("pixel_format"):
        fields.pop("bit_depth", None)

    # One-read precedence: a declared `nb_frames` answers the frame count; only a `duration x fps` estimate asks
    # the whole-file packet count, and a usable count replaces the estimate while naming the reading that answered.
    if fields.get("frame_count_measured") == MEASURED_DURATION_X_FPS:
        packets = video_probe.packet_count()
        try:
            packet_total = int(packets) if packets is not None else 0
        except (TypeError, ValueError):
            packet_total = 0
        if packet_total > 1:
            fields["frames"] = packet_total
            fields["frame_count_measured"] = MEASURED_PACKETS

    raw_version = getattr(snapshot, "probe_version", "") or getattr(video_probe, "probe_version", "") or ""
    version = _ffprobe_version_label(raw_version)
    source = f"ffprobe {version}".strip()
    return _probe_result(fields, {}, "", source, snapshot.audio, snapshot.text)


# --------------------------------------------------------------------------------------------------------------------
# The run report: what a finished run actually cost, in the service reports folder
# --------------------------------------------------------------------------------------------------------------------
def run_report_path(job) -> str:
    """Where `render_command` writes the report: the service reports folder, keyed by output path."""
    output = str(getattr(job, "outputPath", "") or "")
    return report_path_for_output(output) if output else ""


def read_run_report(job) -> tuple:
    """``(document, path, reason)``: the run report for this job's output, or ``(None, path, why)``."""
    path = run_report_path(job)
    if not path:
        return None, "", i18n.tr("ui.queue.properties.run_report_no_output_path")
    if not os.path.isfile(path):
        return None, path, i18n.trf("ui.queue.properties.run_report_missing", path=path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError) as error:
        return None, path, i18n.trf("ui.queue.properties.run_report_unreadable", error=error)
    if not isinstance(document, dict):
        return None, path, i18n.tr("ui.queue.properties.run_report_not_object")
    return document, path, ""


def _report_settings(report) -> dict:
    settings = (report or {}).get("settings")
    return settings if isinstance(settings, dict) else {}


def _report_phases(report) -> dict:
    phases = (report or {}).get("phases_ms_per_frame")
    return phases if isinstance(phases, dict) else {}


def _report_fps_series(report) -> "FpsSeries | None":
    """The report's speed curve, or None when it recorded none (every report written before the curve existed).

    Validated here rather than trusted: a report is a file on disk a user can edit or a half-written run can leave,
    and a chart built from mismatched lists or a NaN would paint garbage or divide by zero. A series needs at least
    two points - a curve of one point has no window and no line.
    """
    series = (report or {}).get("fps_series")
    if not isinstance(series, dict):
        return None
    frames, seconds, rates = series.get("frames"), series.get("seconds"), series.get("fps")
    if not all(isinstance(values, (list, tuple)) for values in (frames, seconds, rates)):
        return None
    count = min(len(frames), len(seconds), len(rates))
    if count < 2:
        return None
    try:
        parsed = FpsSeries(
            frames=tuple(int(frames[index]) for index in range(count)),
            seconds=tuple(float(seconds[index]) for index in range(count)),
            fps=tuple(float(rates[index]) for index in range(count)),
        )
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in parsed.seconds + parsed.fps):
        return None
    if any(later <= earlier for earlier, later in zip(parsed.seconds, parsed.seconds[1:])):
        return None
    return parsed


def _report_frames(report):
    run = (report or {}).get("run")
    if isinstance(run, dict):
        return run.get("frames")
    return None


# --------------------------------------------------------------------------------------------------------------------
# The window's model: the probe's tab and RVE's tab
# --------------------------------------------------------------------------------------------------------------------
def _display_name(path: str) -> str:
    name = os.path.basename(str(path).rstrip("/"))
    return name or str(path)


def _reason(probe: ProbeResult, key: str) -> str:
    """Why ``key`` is empty: the probe's own words, else the window's default for that field.

    A row always renders a bare em dash; the reason stays on the model as the record of what was looked at.
    """
    reason = probe.reasons.get(key) or DEFAULT_REASONS.get(key, _KEY_NO_PROBE_FIELD)
    return i18n.tr(reason)


def _missing_reason(probe: ProbeResult, *keys: str) -> str:
    """The first reason any of ``keys`` carries, else the first default: a pair of fields can share one row."""
    for key in keys:
        if probe.reasons.get(key):
            return i18n.tr(probe.reasons[key])
    for key in keys:
        if DEFAULT_REASONS.get(key):
            return i18n.tr(DEFAULT_REASONS[key])
    return i18n.tr(_KEY_NO_PROBE_FIELD)


def _container_section(probe: ProbeResult) -> PropertySection:
    container = probe.fields.get("container", "")
    row = PropertyRow(i18n.tr("ui.queue.properties.label_container"), container,
                      "" if container else _reason(probe, "container"))
    return PropertySection(i18n.tr("ui.queue.properties.label_file"), (row,))


def _video_section(probe: ProbeResult) -> PropertySection:
    fields = probe.fields
    rows: list[PropertyRow] = []

    def add(label: str, value: str, *keys: str) -> None:
        rows.append(PropertyRow(i18n.tr(label), value, "" if value else _missing_reason(probe, *keys)))

    add("ui.queue.properties.label_codec", fields.get("codec", ""), "codec")
    width, height = fields.get("width"), fields.get("height")
    resolution = format_resolution(width, height) if width and height else ""
    add("ui.queue.properties.label_resolution", resolution, "resolution", "width", "height")
    add("ui.queue.properties.label_pixel_format", fields.get("pixel_format", ""), "pixel_format")
    add("ui.queue.properties.label_chroma_subsampling", fields.get("chroma_subsampling", ""), "chroma_subsampling")
    depth = fields.get("bit_depth")
    add("ui.queue.properties.label_bit_depth", format_bit_depth(depth) if depth else "", "bit_depth")
    fps = fields.get("fps")
    add("ui.queue.properties.label_frame_rate", format_fps(fps) if fps else "", "fps")
    frames = fields.get("frames")
    add("ui.queue.properties.label_frames", format_frame_count(frames, fields.get("frame_count_measured")), "frames")
    duration = fields.get("duration")
    add("ui.queue.properties.label_duration", format_duration(duration) if duration else "", "duration")
    add("ui.queue.properties.label_color_space", fields.get("color_space", ""), "color_space")
    add("ui.queue.properties.label_color_primaries", fields.get("color_primaries", ""), "color_primaries")
    add("ui.queue.properties.label_transfer", fields.get("color_transfer", ""), "color_transfer")
    add("ui.queue.properties.label_color_range", fields.get("color_range", ""), "color_range")
    return PropertySection(i18n.tr("ui.queue.properties.label_video"), tuple(rows))


#: One semantic label key per audio-stream field, in display order.
_AUDIO_LABELS = {
    "codec": "ui.queue.properties.label_codec",
    "channels": "ui.queue.properties.label_channels",
    "sample_rate": "ui.queue.properties.label_sample_rate",
    "bit_depth": "ui.queue.properties.label_bit_depth",
    "language": "ui.queue.properties.label_language",
    "duration": "ui.queue.properties.label_duration",
    "bit_rate": "ui.queue.properties.label_bit_rate",
}

#: One semantic label key per subtitle-stream field, in display order.
_TEXT_LABELS = {
    "codec": "ui.queue.properties.label_codec",
    "language": "ui.queue.properties.label_language",
    "duration": "ui.queue.properties.label_duration",
    "bit_rate": "ui.queue.properties.label_bit_rate",
}

#: The stream field contract, in display order: the probe dicts use exactly these keys.
AUDIO_FIELDS = tuple(_AUDIO_LABELS)
TEXT_FIELDS = tuple(_TEXT_LABELS)


def _stream_value(key: str, value) -> str:
    if key == "sample_rate":
        return format_hz(value)
    if key == "bit_depth":
        return format_bit_depth(value)
    if key == "duration":
        return format_duration(value)
    if key == "bit_rate":
        return format_bit_rate(value)
    return str(value)


def _stream_section(title: str, stream: dict, labels: dict) -> PropertySection:
    rows: list[PropertyRow] = []
    for key, label in labels.items():
        shown = i18n.tr(label)
        value = stream.get(key)
        if value in (None, "", 0, 0.0):
            reason = i18n.trf("ui.queue.properties.stream_missing_field", field=shown.lower())
            rows.append(PropertyRow(shown, reason=reason))
        else:
            rows.append(PropertyRow(shown, _stream_value(key, value)))
    return PropertySection(title, tuple(rows))


def _audio_sections(probe: ProbeResult) -> tuple:
    if not probe.audio:
        row = PropertyRow(i18n.tr("ui.queue.properties.label_streams"),
                          reason=i18n.tr("ui.queue.properties.no_audio_stream"))
        return (PropertySection(i18n.tr("ui.queue.properties.section_audio"), (row,)),)
    return tuple(
        _stream_section(i18n.trf("ui.queue.properties.audio_stream_title", index=index),
                        stream, _AUDIO_LABELS)
        for index, stream in enumerate(probe.audio, start=1)
    )


def _text_sections(probe: ProbeResult) -> tuple:
    if not probe.text:
        row = PropertyRow(i18n.tr("ui.queue.properties.label_streams"),
                          reason=i18n.tr("ui.queue.properties.no_subtitle_stream"))
        return (PropertySection(i18n.tr("ui.queue.properties.section_subtitles"), (row,)),)
    return tuple(
        _stream_section(i18n.trf("ui.queue.properties.subtitle_stream_title", index=index),
                        stream, _TEXT_LABELS)
        for index, stream in enumerate(probe.text, start=1)
    )


def _probe_sections(probe: ProbeResult) -> tuple:
    """The Video tab: the probe's output, grouped by file, video and every audio/subtitle stream."""
    return (_container_section(probe), _video_section(probe)) + _audio_sections(probe) + _text_sections(probe)


#: The model stages a queue item can carry, in the order the render applies them.
_MODEL_STAGES = (
    ("upscaleModelFile", "ui.queue.properties.label_upscale_model"),
    ("interpolateModelFile", "ui.queue.properties.label_interpolation_model"),
    ("deblurModelFile", "ui.queue.properties.label_deblur_model"),
    ("denoiseModelFile", "ui.queue.properties.label_denoise_model"),
    ("decompressModelFile", "ui.queue.properties.label_decompress_model"),
    ("sceneChangeModelFile", "ui.queue.properties.label_scene_change_model"),
)


def _models_section(job) -> PropertySection:
    """One row per model this job carries, by file NAME; a model it does not carry is omitted."""
    rows: list[PropertyRow] = []
    for attribute, label in _MODEL_STAGES:
        value = getattr(job, attribute, None)
        if value:
            rows.append(PropertyRow(i18n.tr(label),
                                    os.path.basename(str(value).rstrip("/")) or str(value)))
            if attribute == "upscaleModelFile":
                arch = getattr(job, "upscaleModelArch", None)
                if arch:
                    rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_upscale_model_arch"), str(arch)))
    if not rows:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_models"),
                                reason=i18n.tr("ui.queue.properties.no_model_file")))
    return PropertySection(i18n.tr("ui.queue.properties.label_models"), tuple(rows))


def _coefficients_section(job) -> PropertySection:
    """The entry's own coefficients. A setting the entry does not carry is omitted, not defaulted."""
    rows: list[PropertyRow] = []

    scale = getattr(job, "modelScale", None)
    if scale:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_scale"), format_scale(scale)))
    override = getattr(job, "overrideUpscaleScale", None)
    if override and (not scale or int(override) != int(scale)):
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_override_upscale_scale"), format_scale(override)))
    times = getattr(job, "interpolateTimes", None)
    if times:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_interpolate_times"), format_scale(times)))

    for attribute, label in (
        ("ensemble", "ui.queue.properties.label_ensemble"),
        # The source spells it `dyanmicScaleOpticalFlow`; the row spells it for a human.
        ("dyanmicScaleOpticalFlow", "ui.queue.properties.label_dynamic_scale_optical_flow"),
        ("sloMoMode", "ui.queue.properties.label_slow_motion_mode"),
        ("benchmarkMode", "ui.queue.properties.label_benchmark_mode"),
        ("tilingEnabled", "ui.queue.properties.label_tiling"),
        ("hdrMode", "ui.queue.properties.label_hdr_mode"),
    ):
        value = getattr(job, attribute, None)
        if value is not None:
            rows.append(PropertyRow(i18n.tr(label), format_boolean(value, tr=i18n.tr)))

    tilesize = getattr(job, "tilesize", None)
    if tilesize not in (None, ""):
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_tile_size"), format_pixels(tilesize)))
    backend = getattr(job, "backend", None)
    if backend:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_backend"), str(backend)))

    start = getattr(job, "startTime", None)
    if start is not None:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_segment_start"), format_duration(start)))
    end = getattr(job, "endTime", None)
    if end is not None:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_segment_end"), format_duration(end)))

    encoder = getattr(job, "encoderCommand", None)
    if encoder:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_encoder"), str(encoder).strip()))
    if not rows:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_coefficients"),
                                reason=i18n.tr("ui.queue.properties.no_render_coefficient")))
    return PropertySection(i18n.tr("ui.queue.properties.label_coefficients"), tuple(rows))


def _queue_section(row: int, row_count: int) -> PropertySection:
    position = i18n.trf("ui.queue.properties.position_of_total", current=int(row) + 1, total=int(row_count))
    return PropertySection(i18n.tr("ui.queue.properties.label_queue"),
                           (PropertyRow(i18n.tr("ui.queue.properties.label_position"), position),))


#: The words the window uses for a job's state. They are the queue's own statuses in a human's words, and the hover
#: line (`src/render_jobs.state_text`) says the same states on the row itself.
_STATE_LABELS = {
    "pending": "ui.queue.properties.state_not_yet_started",
    "rendering": "ui.queue.properties.state_rendering",
    "done": "ui.queue.properties.state_finished",
    "failed": "ui.queue.properties.state_failed",
}


def _result_section(job) -> PropertySection:
    """How this item's run ended: its completion state, and the failure's own reason when there is one.

    A finished item is the one a user opens the window to inspect, so the state is a row of its own - the timestamps
    section says WHEN the run ended, never WHETHER it succeeded. A failed item carries the reason the queue recorded
    (`JobState.error`, the same sentence the row's hover line appends); an item that never ran says so.
    """
    state = getattr(job, "state", None)
    rows: list[PropertyRow] = []
    if state is None:
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_state"),
            reason=i18n.tr("ui.queue.properties.no_job_state")
        ))
        return PropertySection(i18n.tr("ui.queue.properties.label_result"), tuple(rows))

    status = str(getattr(state, "status", "") or "")
    label = _STATE_LABELS.get(status)
    if label is None:
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_state"),
            reason=i18n.trf("ui.queue.properties.unknown_state",
                            state=status or i18n.tr("ui.queue.properties.empty_state"))
        ))
    else:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_state"), i18n.tr(label)))

    if status == "failed":
        error = str(getattr(state, "error", "") or "").strip()
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_failure"), error,
            "" if error else i18n.tr("ui.queue.properties.no_failure_reason")
        ))
    return PropertySection(i18n.tr("ui.queue.properties.label_result"), tuple(rows))


def _timestamps_section(job, report) -> PropertySection:
    """When the item entered the queue and what its run took. An item that never ran reads em dashes, not zeros."""
    state = getattr(job, "state", None)
    rows: list[PropertyRow] = []

    def add_wall(label: str, timestamp, reason: str) -> None:
        value = format_wall_clock(timestamp)
        rows.append(PropertyRow(i18n.tr(label), value, "" if value else i18n.tr(reason)))

    add_wall("ui.queue.properties.label_added", getattr(state, "added_wall", None),
             "ui.queue.properties.no_added_timestamp")
    add_wall("ui.queue.properties.label_started", getattr(state, "started_wall", None),
             "ui.queue.properties.not_started_rendering")
    add_wall("ui.queue.properties.label_finished", getattr(state, "finished_wall", None),
             "ui.queue.properties.not_finished_rendering")

    started = getattr(state, "started_mono", None)
    finished = getattr(state, "finished_mono", None)
    if started is not None and finished is not None:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_render_duration"),
                                format_duration(state.duration())))
    elif started is not None:
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_render_duration"),
            i18n.trf("ui.queue.properties.duration_so_far", duration=format_duration(state.duration()))))
    else:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_render_duration"),
                                reason=i18n.tr("ui.queue.properties.not_started_rendering")))

    frames = _report_frames(report)
    if frames in (None, "", 0):
        frame_count = getattr(job, "videoFrameCount", None)
        frames = frame_count if finished is not None and frame_count else None
    if frames in (None, "", 0):
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_frames_rendered"),
            reason=i18n.tr(
                "ui.queue.properties.report_no_frame_count"
                if report is not None
                else "ui.queue.properties.no_report_frame_count_unfinished"
            ),
        ))
    else:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_frames_rendered"), str(int(frames))))

    phases = _report_phases(report)
    cost = phases.get("frame")
    if cost in (None, "", 0):
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_per_frame_cost"),
            reason=i18n.tr(
                "ui.queue.properties.report_no_per_frame_total"
                if report is not None
                else "ui.queue.properties.no_report_per_frame_total"
            ),
        ))
    else:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_per_frame_cost"), format_ms_per_frame(cost)))

    report_path = run_report_path(job)
    if report is not None and report_path:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_run_report"), report_path))
    return PropertySection(i18n.tr("ui.queue.properties.label_timestamps"), tuple(rows))


def _files_section(job) -> PropertySection:
    """The input's path and size, and where the render writes. The size is read now, not copied from the job."""
    path = str(getattr(job, "inputFile", "") or "")
    rows: list[PropertyRow] = [PropertyRow(
        i18n.tr("ui.queue.properties.label_input_path"), path,
        "" if path else i18n.tr("ui.queue.properties.no_input_file"))]
    if not path:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_input_size"),
                                reason=i18n.tr("ui.queue.properties.no_input_path_for_size")))
    else:
        try:
            stat = os.stat(path)
        except OSError as error:
            rows.append(PropertyRow(
                i18n.tr("ui.queue.properties.label_input_size"),
                reason=i18n.trf("ui.queue.properties.input_file_unreadable",
                                path=path, error=error.strerror or error)))
        else:
            rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_input_size"), format_bytes(stat.st_size)))
    output = getattr(job, "outputPath", None)
    rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_output_path"), str(output),
                            "" if output else i18n.tr("ui.queue.properties.no_output_path")))
    if not output:
        rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_output_size"),
                                reason=i18n.tr("ui.queue.properties.no_output_path_for_size")))
    else:
        # Read the size now, like the input's: a finished run's output is on disk, and a run that has not written it is
        # not "0 B" - it is unmeasured, with the reason saying so.
        try:
            stat = os.stat(str(output))
        except OSError as error:
            reason = (
                i18n.trf("ui.queue.properties.output_file_missing", path=output)
                if error.errno == errno.ENOENT
                else i18n.trf("ui.queue.properties.output_file_unreadable",
                              path=output, error=error.strerror or error)
            )
            rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_output_size"), reason=reason))
        else:
            rows.append(PropertyRow(i18n.tr("ui.queue.properties.label_output_size"), format_bytes(stat.st_size)))
    return PropertySection(i18n.tr("ui.queue.properties.label_files"), tuple(rows))


#: The run-report rows, in display order: (row label, key under the report's `settings`, how to render it).
_REPORT_ROWS = (
    ("ui.queue.properties.label_temporal_reuse_threshold", "temporal_reuse_threshold_effective", str),
    ("ui.queue.properties.label_max_chain", "temporal_reuse_max_chain", str),
    ("ui.queue.properties.label_statistic", "temporal_reuse_statistic", str),
    ("ui.queue.properties.label_quality_preset", "quality_preset", str),
    ("ui.queue.properties.label_int8_fit", "int8_fit", str),
)


def _phase_cost_section(report) -> PropertySection | None:
    """The per-phase averages as ordinary rows - the chart's caption, directly under the curve.

    These numbers used to live only in the chart's tooltip; a tooltip is not document content (it cannot be
    selected, copied, read by a screen reader or found by Copy all), so the user asked for it to go and the
    numbers stayed as rows. One row per phase, in the report's own order, with the report's own unit.
    """
    phases = _report_phases(report)
    rows = tuple(
        PropertyRow(str(key), format_ms_per_frame(value))
        for key, value in phases.items()
        if isinstance(value, (int, float))
    )
    return PropertySection(i18n.tr("ui.queue.properties.label_per_phase_cost"), rows) if rows else None


def _speed_caption_section(report) -> PropertySection | None:
    """What the chart's curve IS, in numbers the reader can check - the rate the series reports, and its own frames.

    The curve is a WINDOW rate (frames/seconds between two samples), so it is not the run's throughput; and until the
    sampler's frame counter is made to agree with the run's (row rve-fps-series-counter), the series can carry more
    frames than the run produced. Printing both numbers here is what keeps the chart honest: the user's own run read
    "135 fps" on an axis while its report said 493 frames over 22.17 s (22.2 fps) - and the series' own last frame was
    628. A reader who sees "628 frames / 22.17 s = 28.3 fps (window rate)" can tell that the peak is a window, not the
    model's speed.
    """
    series = _report_fps_series(report)
    if series is None or len(series.seconds) < 2:
        return None
    frames = int(series.frames[-1])
    seconds = float(series.seconds[-1])
    if seconds <= 0.0:
        return None
    rate = frames / seconds
    rows = (
        PropertyRow(i18n.tr("ui.queue.properties.label_processing_speed"),
                    i18n.trf("ui.queue.properties.speed_window_rate",
                             frames=frames, seconds=f"{seconds:.2f}", rate=f"{rate:.1f}")),
        PropertyRow(i18n.tr("ui.queue.properties.label_note"),
                    i18n.tr("ui.queue.properties.speed_note")),
    )
    run_frames = (report or {}).get("run", {}).get("frames") if isinstance(report, dict) else None
    try:
        run_frames = int(run_frames) if run_frames is not None else None
    except (TypeError, ValueError):
        run_frames = None
    if run_frames is not None and run_frames > 0 and run_frames != frames:
        rows = rows + (PropertyRow(
            i18n.tr("ui.queue.properties.label_discrepancy"),
            i18n.trf("ui.queue.properties.speed_discrepancy",
                     run_frames=run_frames, frames=frames)),
        )
    return PropertySection(i18n.tr("ui.queue.properties.label_processing_speed"), rows)


def _report_section(report, report_path: str, reason: str) -> PropertySection:
    """What the run report says a finished run used and cost - labelled with the report's own file name.

    The per-phase averages are NOT a row here: they are the chart's caption section (``_phase_cost_section``),
    and a report that has no curve says why in one row instead (the same idiom as every other missing fact).
    """
    title = (i18n.trf("ui.queue.properties.from_run_report_named", report=os.path.basename(report_path))
             if report is not None else i18n.tr("ui.queue.properties.from_run_report"))
    rows: list[PropertyRow] = []
    for label, key, render in _REPORT_ROWS:
        shown = i18n.tr(label)
        value = (_report_settings(report).get(key) if report is not None else None)
        if value in (None, ""):
            field_name = i18n.tr(label).lower()
            missing_reason = i18n.trf("ui.queue.properties.report_missing_field", field=field_name)
            rows.append(PropertyRow(shown, reason=reason or missing_reason))
        else:
            rows.append(PropertyRow(shown, render(value)))
    if _report_fps_series(report) is None:
        rows.append(PropertyRow(
            i18n.tr("ui.queue.properties.label_processing_speed"),
            reason=reason or i18n.tr("ui.queue.properties.report_no_speed_series"),
        ))
    return PropertySection(title, tuple(rows))


def _rve_sections(job, row: int, row_count: int, report, report_path: str, report_reason: str) -> tuple:
    """The RVE tab: the queue's own record - position, outcome, timestamps, files, models, coefficients, the report.

    The phase-cost caption comes FIRST: the chart is painted above the document, so its numbers sit directly under
    the curve instead of at the bottom of a scrolling page.
    """
    return tuple(section for section in (
        _phase_cost_section(report),
        _speed_caption_section(report),
        _queue_section(row, row_count),
        _result_section(job),
        _timestamps_section(job, report),
        _files_section(job),
        _models_section(job),
        _coefficients_section(job),
        _report_section(report, report_path, report_reason),
    ) if section is not None)


def build_queue_properties(
    job,
    *,
    row: int = 0,
    row_count: int = 1,
    selected_count: int = 1,
    probe=None,
) -> QueueProperties:
    """The window's content for one queue item: the probe's tab and RVE's own tab.

    ``row``/``row_count`` are the item's place in the queue, ``selected_count`` how many rows were selected when the
    menu was asked: the window always describes the FIRST selected row, so it says which one that is and how many
    others the selection held. The probe and the run report are read once, here, before the window exists.
    """
    path = str(getattr(job, "inputFile", "") or "")
    result = (probe or probe_video_file)(path)
    if not isinstance(result, ProbeResult):  # a probe that answers a plain dict is a probe; do not crash the window
        result = ProbeResult(fields=dict(result or {}))
    report, report_path, report_reason = read_run_report(job)

    subtitle = i18n.trf("ui.queue.properties.subtitle_row_of",
                        row=int(row) + 1, rows=int(row_count))
    if int(selected_count) > 1:
        subtitle += i18n.trf("ui.queue.properties.subtitle_selected",
                             selected=int(selected_count), row=int(row) + 1)

    series = _report_fps_series(report)

    return QueueProperties(
        name=_display_name(path) if path else i18n.tr("ui.queue.properties.no_file"),
        subtitle=subtitle,
        probe_caption=i18n.trf("ui.queue.properties.probe_caption",
                               source=result.source or i18n.tr("ui.queue.properties.no_probe_answered")),
        tabs=(
            PropertiesTab(i18n.tr("ui.queue.properties.label_video"), _probe_sections(result)),
            # RVE is the product's acronym on the tab strip, not translatable prose.
            PropertiesTab("RVE", _rve_sections(job, row, row_count, report, report_path, report_reason),  # i18n-ok: product acronym
                          fps_series=series),
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# Rendering: typed document blocks, the way the sibling app's properties page renders (`HeadingBlock` + `TableBlock`)
# --------------------------------------------------------------------------------------------------------------------
def build_property_blocks(properties: QueueProperties, tab: PropertiesTab) -> tuple:
    """One tab's document: the file's name, which row this is, which probe answered, then a heading and table per group."""
    if not TOOLKIT_AVAILABLE:  # pragma: no cover - the dialog cannot exist without the toolkit
        raise RuntimeError("the properties document needs sli-ui-toolkit")
    blocks: list = [
        HeadingBlock(level=2, text=properties.name),
        ParagraphBlock(spans=(InlineSpan(InlineKind.ITALIC, properties.subtitle),)),
    ]
    if properties.probe_caption:
        blocks.append(ParagraphBlock(spans=(InlineSpan(InlineKind.ITALIC, properties.probe_caption),)))
    for section in tab.sections:
        blocks.append(HeadingBlock(level=3, text=section.title))
        blocks.append(TableBlock(rows=tuple(_row_cells(row) for row in section.rows)))
    return tuple(blocks)


def _row_cells(row: PropertyRow):
    """``(label, value)`` cells for one row. A missing value is the bare em dash and nothing else."""
    return (
        (InlineSpan(InlineKind.BOLD, row.label),),
        (InlineSpan(InlineKind.TEXT, row.display_value),),
    )


# --------------------------------------------------------------------------------------------------------------------
# The run's speed, painted
# --------------------------------------------------------------------------------------------------------------------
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
#: (``delta_frames / delta_seconds``), so one short window can sit far above the run's cadence. On the user's
#: 60-frame 160x120 clip the stride is 1, i.e. every window is a single frame - one cheap (gate-skipped) frame or a
#: sub-frame delta reads as ``1 / 0.0074 s`` ~= 135 fps against a ~16 fps body, and taking the maximum flattened the
#: whole curve under that one point. The 95th percentile shows the run; the true maximum is still readable through
#: the crosshair, which reports each sample's OWN rate even when its point is held at the ceiling (owner,
#: 2026-12-02: *"а что за прикол что у нас график сверху обрезан?"* - above the axis the curve used to run into the
#: top edge and be cut flat by it; it now stops on a marked ceiling band under the border).
FPS_CHART_TOP_PERCENTILE = 95

#: What the chart paints, by role: the curve is the theme's accent, the axes and labels are muted (a chart is a
#: fact, not a control, so it must not compete with the buttons). Read at PAINT time, never at import.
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
        ThemeManager.get_instance().theme_changed.connect(self._on_theme_changed)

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
        text = f"{_clock_label(seconds)} · {_fps_label(fps)} {i18n.tr(_KEY_FPS)}"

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
                         f"{_fps_label(high)} {i18n.tr(_KEY_FPS)}")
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


class QueuePropertiesDialog(ToolkitDialog):
    """The Properties window: toolkit dialog chrome, two toolkit tabs, Copy all and Close.

    `blocking` defaults to True (the app's path: the menu row opens the window modally); the harness passes False and
    reads the model and both documents without an event loop.
    """

    def __init__(
        self,
        job,
        *,
        row: int = 0,
        row_count: int = 1,
        selected_count: int = 1,
        parent=None,
        probe=None,
        blocking: bool = True,
    ) -> None:
        # The probe runs before the window exists: a failure to measure is a row with a reason, not a half-built
        # window, and the dialog's own construction must not be able to change what was measured.
        self.properties = build_queue_properties(
            job, row=row, row_count=row_count, selected_count=selected_count, probe=probe
        )
        self.job = job
        super().__init__(parent=parent, title=i18n.tr("ui.queue.properties.dialog_title"),
                         min_width=700, min_height=560, modal=True)

        # The toolkit's folder-tab host, never a stock QTabWidget: the app's tabs are painted by the toolkit, and a
        # QTabWidget here would be the one stock strip in a window that is otherwise the toolkit's.
        # The MAIN WINDOW's strip, not the toolkit default (measured 2026-11-24): `tab_style()` + `TabButtonFactory` are the one look the process and settings pages already share, and
        # a dialog with the stock folder tabs would be the third strip look in one app - the exact drift
        # `src/ui/widgets/tab_strip.py` exists to prevent.
        from ..widgets.tab_strip import TabButtonFactory
        from ..widgets.tab_strip import TAB_HEIGHT, tab_style

        self.tabs = TopTabHost(
            self,
            tab_height=TAB_HEIGHT,
            pane_radius=0,
            pane_inset=(0, 0, 0, 0),
            chrome_inset=0,
            pane_fill_token=None,
            tab_factory=TabButtonFactory(),
            tab_style=tab_style(),
        )
        self.documents: dict = {}
        self.charts: dict = {}
        self.chart = None
        for tab in self.properties.tabs:
            page = QWidget(self.tabs)
            layout = QVBoxLayout(page)
            scale_layout(layout, margins=(0, 0, 0, 0))
            scale_layout(layout, spacing=0)
            if tab.fps_series is not None:
                # Above the document, not inside it: the document is ONE painted `Text` (selection spans every
                # table), and the row this replaces sat at the bottom of a scrolling page - possibly off-screen.
                # The chart is the first thing the RVE tab shows; its phase averages are the first document
                # section, so they read as a caption under the curve (never a tooltip - see FpsChart).
                chart = FpsChart(tab.fps_series, page)
                layout.addWidget(chart)
                self.charts[tab.title] = chart
                self.chart = chart
            scroll = OverlayScrollArea(page, reserve_scrollbar_space=False, corner_radius=0)
            # The window-wide `apply_edge_fades` walk only covers the main window; this dialog is a separate
            # top-level, so it enables the toolkit's standard fade on its own scrolling documents (content
            # continuing past an edge fades out instead of ending at a hard cut; colour is derived from the
            # painted surface the document sits on).
            from sli_ui_toolkit.ui.widgets.helpers.edge_fade import enable_edge_fade

            enable_edge_fade(scroll)
            # `Text(mode="rich")` is the toolkit's painted document: one surface that owns selection across all
            # the tables, which is why the rows are blocks and not one widget per line.
            document = Text(mode="rich", parent=scroll)
            document.set_panel_fill(True)
            document.set_blocks(build_property_blocks(self.properties, tab))
            scroll.setWidget(document)
            layout.addWidget(scroll)
            self.tabs.addTab(page, tab.title)
            self.documents[tab.title] = document
        self.document = self.documents[self.properties.tabs[0].title]
        self.root_layout.addWidget(self.tabs, 1)

        actions = _action_row()
        self.copy_button = _tk_button(i18n.tr("ui.queue.properties.button_copy_all"), self)
        self.copy_button.clicked.connect(self.copy_all)
        self.close_button = _tk_button(i18n.tr("ui.queue.properties.button_close"), self)
        self.close_button.clicked.connect(self.accept)
        actions.addWidget(self.copy_button)
        actions.addWidget(self.close_button)
        self.root_layout.addLayout(actions)

        if blocking:
            self.exec()

    def plain_text(self) -> str:
        """The document as text, both tabs (Copy all's payload, and what a test can read without a screen)."""
        return self.properties.as_plain_text()

    def copy_all(self) -> None:
        from PySide6.QtGui import QGuiApplication

        QGuiApplication.clipboard().setText(self.plain_text())
