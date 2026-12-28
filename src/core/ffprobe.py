"""One stdlib-only app-side ffprobe probe for metadata, frame counts and PTS gaps.

Every ffprobe invocation, JSON decode, stream selection, rational frame-rate parse, colour
normalisation, frame-count precedence, packet count and PTS-gap sort lives here for the frontend
(`src/ui/dialogs/queue_properties.py` and other app callers). The frozen backend cannot import the
app tree, so it keeps its own twin at `backend/rve_backend/utils/ffprobe.py` (with its compatibility
facades `MediaCount.py` and `video_info.py`); the two copies are pinned to agree by
`tests/gate/test_source_facts_agreement.py`, and neither imports the other.

The module is Qt-free and has no third-party dependency. Failures are fail-open: a missing
binary, a malformed JSON document or an unreadable input answers None / defaults / a reason,
never an exception into the UI or the render loop.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import NamedTuple

try:  # Normal package import (`src.core.ffprobe`).
    from .pixel_depth import source_bit_depth
    from .color_signal import is_hdr_signal
except ImportError:  # Loaded standalone by a test via spec_from_file_location.
    import importlib.util as _importlib_util
    import sys as _sys

    def _load_sibling(module_name: str):
        """Load a sibling utility module when this file has no package context."""
        full_name = f"_rve_core_utils_{module_name}"
        cached = _sys.modules.get(full_name)
        if cached is not None:
            return cached
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{module_name}.py")
        spec = _importlib_util.spec_from_file_location(full_name, path)
        module = _importlib_util.module_from_spec(spec)
        _sys.modules[full_name] = module
        spec.loader.exec_module(module)
        return module

    source_bit_depth = _load_sibling("pixel_depth").source_bit_depth
    is_hdr_signal = _load_sibling("color_signal").is_hdr_signal


FFPROBE_TIMEOUT_S = 120.0

#: Which reading answered a source fact, recorded ON the value. The names ARE the readings, so a
#: property row or a log line reads `495 (nb_frames)` and nobody has to remember what a word like
#: "exact" was meant to cover.
MEASURED_NB_FRAMES = "nb_frames"        # the container's own declaration: a HEADER fact
MEASURED_PACKETS = "packets"            # a demux pass, no decode: the pictures the reader sees
MEASURED_DURATION_X_FPS = "duration_x_fps"  # CFR SLOTS from Duration and rate: an estimate
MEASURED_CONTAINER = "container"        # the container's own `Duration` fact
MEASURED_FRAMES_OVER_FPS = "frames_over_fps"  # a length derived from a count and a rate
MEASURED_SEGMENT = "segment"            # the length of the bounded read this instance performs

_FRAME = re.compile(r"frame=\s*(\d+)")
_PTS = re.compile(r"^(-?\d+(?:\.\d+)?)$")

FFMPEG_COLORSPACES = (
    "rgb",
    "bt709",
    "unknown",
    "reserved",
    "fcc",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "ycgco",
    "bt2020nc",
    "bt2020c",
    "smpte2085",
    "chroma-derived-nc",
    "chroma-derived-c",
    "ictcp",
)

FFMPEG_COLOR_PRIMARIES = (
    "reserved0",
    "bt709",
    "unknown",
    "reserved",
    "bt470m",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "film",
    "bt2020",
    "smpte428",
    "smpte431",
    "smpte432",
    "jedec-p22",
)

FFMPEG_COLOR_TRC = (
    "reserved0",
    "bt709",
    "unknown",
    "reserved",
    "bt470m",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "linear",
    "log100",
    "log316",
    "iec61966-2-4",
    "bt1361e",
    "iec61966-2-1",
    "bt2020-10",
    "bt2020-12",
    "smpte2084",
    "smpte428",
    "arib-std-b67",
)

#: ffmpeg prints these placeholders exactly like a real tag; they must answer None, never a value.
_UNSET_COLOUR_WORDS = frozenset({"unknown", "unspecified", "reserved", "reserved0", ""})
#: swscale / the encoders take the pair `tv` or `pc`; ffprobe may print any of these aliases.
_RANGE_ALIASES = {"tv": "tv", "limited": "tv", "pc": "pc", "full": "pc", "jpeg": "pc"}


class SourceFact(NamedTuple):
    """One fact about a source file, and WHICH reading answered it (`measured`)."""

    value: int | float
    measured: str

    def __int__(self) -> int:
        return int(self.value or 0)

    def __float__(self) -> float:
        return float(self.value or 0.0)


@dataclass(frozen=True)
class VideoProbeSnapshot:
    """The canonical facts one ffprobe JSON read answered."""

    fields: dict
    audio: tuple
    text: tuple
    video_stream: dict | None
    format: dict
    probe_version: str


# --------------------------------------------------------------------------------------------------------------------
# Binary resolution and subprocess plumbing
# --------------------------------------------------------------------------------------------------------------------

def _executable_path(candidate) -> str | None:
    """Return `candidate` as an executable path when it is one, else None."""
    if candidate is None:
        return None
    text = os.fspath(candidate)
    if not text:
        return None
    if os.sep in text or (os.altsep and os.altsep in text):
        if os.path.isfile(text) and os.access(text, os.X_OK):
            return text
        return None
    found = shutil.which(text)
    return found


def _sibling_ffprobe(ffmpeg_path) -> str | None:
    """`.../ffmpeg` -> `.../ffprobe` (and `ffmpeg.exe` -> `ffprobe.exe`)."""
    if not ffmpeg_path:
        return None
    text = os.fspath(ffmpeg_path)
    directory, base = os.path.split(text)
    if "ffmpeg" not in base.lower():
        return None
    sibling = re.sub("ffmpeg", "ffprobe", base, count=1, flags=re.IGNORECASE)
    return os.path.join(directory, sibling) if directory else sibling


def _sibling_ffmpeg(ffprobe_path) -> str | None:
    """`.../ffprobe` -> `.../ffmpeg` (and `ffprobe.exe` -> `ffmpeg.exe`)."""
    if not ffprobe_path:
        return None
    text = os.fspath(ffprobe_path)
    directory, base = os.path.split(text)
    if "ffprobe" not in base.lower():
        return None
    sibling = re.sub("ffprobe", "ffmpeg", base, count=1, flags=re.IGNORECASE)
    return os.path.join(directory, sibling) if directory else sibling


def resolve_ffprobe(ffprobe_path=None, *, ffmpeg_path=None) -> str | None:
    """Resolve ffprobe: explicit argument, then sibling of ffmpeg_path, then PATH."""
    for candidate in (ffprobe_path, _sibling_ffprobe(ffmpeg_path)):
        resolved = _executable_path(candidate)
        if resolved:
            return resolved
    return shutil.which("ffprobe")


def _resolve_ffmpeg(ffmpeg_path=None, ffprobe_path=None) -> str | None:
    """Resolve the ffmpeg used by the rare ffmpeg-only fallbacks (segment packet count / framecrc)."""
    for candidate in (ffmpeg_path, _sibling_ffmpeg(ffprobe_path)):
        resolved = _executable_path(candidate)
        if resolved:
            return resolved
    return shutil.which("ffmpeg")


def _run_command(command: list[str], timeout: float) -> tuple[int, str, str] | None:
    """Run one command with stdin closed; return `(returncode, stdout, stderr)` or None on failure."""
    try:
        process = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except Exception:
        return None
    stdout = process.stdout.decode("utf-8", "replace") if isinstance(process.stdout, bytes) else (process.stdout or "")
    stderr = process.stderr.decode("utf-8", "replace") if isinstance(process.stderr, bytes) else (process.stderr or "")
    return process.returncode, stdout, stderr


def ffprobe_version(ffprobe_path: str | None = None) -> str:
    """The ffprobe `-version` first line, or "" when the binary cannot be run."""
    probe = resolve_ffprobe(ffprobe_path) if ffprobe_path is not None else shutil.which("ffprobe")
    if not probe:
        return ""
    result = _run_command([probe, "-version"], 10.0)
    if result is None:
        return ""
    _rc, out, _err = result
    for line in out.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


# --------------------------------------------------------------------------------------------------------------------
# Pure normalisers (no subprocess)
# --------------------------------------------------------------------------------------------------------------------

def parse_rate_rational(value) -> tuple[int, int] | None:
    """`(numerator, denominator)` from an ffprobe rational rate (`24000/1001`), positive only."""
    if value is None:
        return None
    text = str(value).strip()
    if "/" not in text:
        return None
    numerator_text, _, denominator_text = text.partition("/")
    try:
        numerator, denominator = int(numerator_text), int(denominator_text)
    except (TypeError, ValueError):
        return None
    if numerator <= 0 or denominator <= 0:
        return None
    return numerator, denominator


def parse_stream_rate(stream) -> tuple[tuple[int, int] | None, float]:
    """One stream's frame rate in BOTH forms: `((num, den), float)`.

    `r_frame_rate` is the container's rational rate; when it is missing or invalid, the float
    fallback comes from `avg_frame_rate`.
    """
    if not isinstance(stream, dict):
        return None, 0.0
    for key in ("r_frame_rate", "avg_frame_rate"):
        pair = parse_rate_rational(stream.get(key))
        if pair is not None:
            return pair, pair[0] / pair[1]
    for key in ("avg_frame_rate", "r_frame_rate"):
        rate = _safe_float(stream.get(key))
        if rate > 0.0:
            return None, rate
    return None, 0.0


def chroma_subsampling_from_pix_fmt(pixel_format) -> str | None:
    """The chroma layout named by a pixel format, or None when the format does not determine it."""
    name = str(pixel_format or "").strip().lower()
    if not name:
        return None
    if name.startswith(("gray", "mono", "ya8", "ya16")):
        return "4:0:0"
    if (
        "444" in name
        or name.startswith(("gbr", "rgb", "bgr", "0rgb", "0bgr", "ayuv"))
        or name in ("nv24", "nv42", "p410le", "p410be", "p416le", "p416be")
    ):
        return "4:4:4"
    if (
        "422" in name
        or name.startswith(("uyvy", "yuyv", "yvyu", "y210", "y212"))
        or name in ("nv16", "nv61", "p210le", "p210be", "p216le", "p216be", "y210le", "y212le")
    ):
        return "4:2:2"
    if "420" in name or name.startswith(("nv12", "nv21", "p010", "p012", "p016")):
        return "4:2:0"
    return None


def normalize_chroma_location(value) -> str | None:
    """The chroma siting tag as a lowercase token, or None when unset/placeholder/empty."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _UNSET_COLOUR_WORDS:
        return None
    return text


def _normalize_colour_tag(value, catalogue=FFMPEG_COLORSPACES) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _UNSET_COLOUR_WORDS or text not in catalogue:
        return None
    return text


def normalize_color_range(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _UNSET_COLOUR_WORDS:
        return None
    return _RANGE_ALIASES.get(text)


def _safe_float(value) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number or number in (float("inf"), float("-inf")):
        return 0.0
    return number


def _safe_int(value) -> int:
    return int(_safe_float(value))


def _int_or_none(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float_or_none(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _stream_language(stream: dict):
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for key, value in tags.items():
            if isinstance(key, str) and key.lower() == "language":
                return value
    return stream.get("language")


def _is_attached_pic(stream: dict) -> bool:
    if _safe_int(stream.get("attached_pic")) > 0:
        return True
    disposition = stream.get("disposition")
    if isinstance(disposition, dict) and _safe_int(disposition.get("attached_pic")) > 0:
        return True
    return False


def _select_video_stream(streams: list[dict]) -> dict | None:
    """First real video stream: skip attached_pic/cover art, prefer positive width/height."""
    videos = [
        stream for stream in streams
        if isinstance(stream, dict)
        and str(stream.get("codec_type", "")).lower() == "video"
        and not _is_attached_pic(stream)
    ]
    for stream in videos:
        if _safe_int(stream.get("width")) > 0 and _safe_int(stream.get("height")) > 0:
            return stream
    return videos[0] if videos else None


def _declared_from_stream(stream) -> int | None:
    if not isinstance(stream, dict):
        return None
    raw = stream.get("nb_frames")
    if raw is None:
        return None
    text = str(raw).strip().rstrip(",")
    if not text.isdigit():
        return None
    value = int(text)
    return value if value > 1 else None


def _duration_from(format_doc: dict, video_stream: dict | None) -> tuple[float, str | None]:
    container = _safe_float(format_doc.get("duration")) if isinstance(format_doc, dict) else 0.0
    if container > 0.0:
        return container, MEASURED_CONTAINER
    stream_duration = _safe_float(video_stream.get("duration")) if isinstance(video_stream, dict) else 0.0
    if stream_duration > 0.0:
        return stream_duration, "stream"
    return 0.0, None


def _bitrate_kbps(format_doc: dict, video_stream: dict | None) -> int:
    """Video bitrate in kbps (the unit `print_video_info` and the batch record print)."""
    for source in (video_stream, format_doc):
        if not isinstance(source, dict):
            continue
        raw = source.get("bit_rate")
        if raw is None:
            continue
        try:
            bps = int(float(raw))
        except (TypeError, ValueError):
            continue
        if bps > 0:
            return bps // 1000
    return 0


def _audio_entry(stream: dict) -> dict:
    return {
        "codec": stream.get("codec_name"),
        "channels": _int_or_none(stream.get("channels")),
        "sample_rate": _int_or_none(stream.get("sample_rate")),
        "bit_depth": _int_or_none(stream.get("bits_per_sample") if stream.get("bits_per_sample") not in (None, "", 0)
                                   else stream.get("bits_per_raw_sample")),
        "language": _stream_language(stream),
        "duration": _float_or_none(stream.get("duration")),
        "bit_rate": _int_or_none(stream.get("bit_rate")),
    }


def _text_entry(stream: dict) -> dict:
    return {
        "codec": stream.get("codec_name"),
        "language": _stream_language(stream),
        "duration": _float_or_none(stream.get("duration")),
        "bit_rate": _int_or_none(stream.get("bit_rate")),
    }


# --------------------------------------------------------------------------------------------------------------------
# Exact rational arithmetic and frame-count precedence
# --------------------------------------------------------------------------------------------------------------------

def rate_pair(fps_rational) -> tuple[int, int] | None:
    """`(numerator, denominator)` when the rate can answer arithmetic, else None."""
    try:
        numerator, denominator = fps_rational
        numerator, denominator = int(numerator), int(denominator)
    except (TypeError, ValueError):
        return None
    if numerator <= 0 or denominator <= 0:
        return None
    return numerator, denominator


def slots_from_duration(duration, fps, fps_rational=None) -> int:
    """CFR slots: `duration x rate`, with the RATIONAL rate when the probe carries one."""
    try:
        seconds = float(duration or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds <= 0.0:
        return 0
    pair = rate_pair(fps_rational)
    if pair is not None:
        return int(seconds * pair[0] / pair[1])
    try:
        rate = float(fps or 0.0)
    except (TypeError, ValueError):
        rate = 0.0
    return int(seconds * rate)


def seconds_from_frames(frames, fps, fps_rational=None) -> float:
    """`frames / rate`, with the RATIONAL rate when the probe carries one."""
    try:
        count = float(frames or 0)
    except (TypeError, ValueError):
        count = 0.0
    pair = rate_pair(fps_rational)
    if pair is not None:
        return count * pair[1] / pair[0]
    try:
        rate = float(fps or 0.0)
    except (TypeError, ValueError):
        rate = 0.0
    return count / rate if rate > 0.0 else 0.0


def source_duration(container_seconds, frames, fps, fps_rational=None) -> SourceFact:
    """THE length of one file: the container's own `Duration` when it states one, else frames / fps."""
    try:
        seconds = float(container_seconds or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds > 0.0:
        return SourceFact(seconds, MEASURED_CONTAINER)
    return SourceFact(seconds_from_frames(frames, fps, fps_rational), MEASURED_FRAMES_OVER_FPS)


def frame_count_reading(
    *,
    start_time=None,
    end_time=None,
    fps=0.0,
    fps_rational=None,
    duration=0.0,
    declared_reader=None,
    packet_reader=None,
) -> SourceFact:
    """THE frame count in the plan's order: declaration, else packets, else duration x fps.

    A bounded read (`start_time`/`end_time`) is answered by the estimate on purpose: the
    declaration is the WHOLE file's count and the demux pass would include the keyframe
    pre-roll, so neither is the segment's own length.
    """
    estimate = slots_from_duration(duration, fps, fps_rational)
    if not (start_time or end_time):
        declared = declared_reader() if declared_reader is not None else None
        if declared and int(declared) > 1:
            return SourceFact(int(declared), MEASURED_NB_FRAMES)
        packets = packet_reader() if packet_reader is not None else None
        if packets and int(packets) > 1:
            return SourceFact(int(packets), MEASURED_PACKETS)
    return SourceFact(estimate, MEASURED_DURATION_X_FPS)


# --------------------------------------------------------------------------------------------------------------------
# Parsers for text output kept as public seams (declared csv / packet pts / framecrc)
# --------------------------------------------------------------------------------------------------------------------

def declared_frame_count(text: str) -> int | None:
    """The frame count a stream DECLARES (`nb_frames`) from one-per-line text, else None."""
    for line in (text or "").splitlines():
        value = line.strip().rstrip(",")
        if value.isdigit() and int(value) > 1:
            return int(value)
    return None


def gaps_from_pts_text(text: str) -> tuple[int, float, float, int]:
    """(packets, median step, max step, steps above 1.5x median) from `packet=pts_time` output.

    The packet list is in DECODE order, so sorting before differencing is the whole point:
    unsorted differencing reports false gaps on every B-frame stream.
    """
    pts = []
    for line in (text or "").splitlines():
        value = line.strip().rstrip(",")
        if _PTS.match(value):
            pts.append(float(value))
    if len(pts) < 3:
        return len(pts), 0.0, 0.0, 0
    pts.sort()
    steps = [b - a for a, b in zip(pts, pts[1:]) if b > a]
    if not steps:
        return len(pts), 0.0, 0.0, 0
    ordered = sorted(steps)
    median = ordered[len(ordered) // 2]
    above = sum(1 for step in steps if step > 1.5 * median)
    return len(pts), median, max(steps), above


def _framecrc_pts_text(text: str) -> str:
    """Packet pts times (one per line) from ffmpeg's `-c copy -f framecrc -` output."""
    tb = None
    values: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("#tb 0:"):
            try:
                num, den = stripped.split(":", 1)[1].strip().split("/", 1)
                tb = (float(num), float(den))
            except (ValueError, ZeroDivisionError):
                tb = None
            continue
        if not stripped.startswith("0,") or tb is None:
            continue
        cells = [cell.strip() for cell in stripped.split(",")]
        if len(cells) < 3:
            continue
        try:
            pts = int(cells[2])
        except ValueError:
            continue
        values.append(f"{pts * tb[0] / tb[1]:.9f}")
    return "\n".join(values)


# --------------------------------------------------------------------------------------------------------------------
# Document parsing -> VideoProbeSnapshot
# --------------------------------------------------------------------------------------------------------------------

def parse_probe_document(document, *, probe_version: str = "") -> VideoProbeSnapshot | None:
    """Build the canonical snapshot from one decoded `ffprobe -show_format -show_streams` document."""
    if not isinstance(document, dict):
        return None
    raw_format = document.get("format")
    format_doc = raw_format if isinstance(raw_format, dict) else {}
    raw_streams = document.get("streams")
    streams = [stream for stream in raw_streams if isinstance(stream, dict)] if isinstance(raw_streams, list) else []
    if not format_doc and not streams:
        return None

    video_stream = _select_video_stream(streams)
    audio = tuple(_audio_entry(stream) for stream in streams
                  if str(stream.get("codec_type", "")).lower() == "audio")
    text = tuple(_text_entry(stream) for stream in streams
                 if str(stream.get("codec_type", "")).lower() == "subtitle")

    pixel_format = video_stream.get("pix_fmt") if video_stream else None
    fps_rational, fps = parse_stream_rate(video_stream)
    duration, duration_measured = _duration_from(format_doc, video_stream)
    declared = _declared_from_stream(video_stream)
    frames = declared if declared is not None else slots_from_duration(duration, fps, fps_rational)
    frame_count_measured = MEASURED_NB_FRAMES if declared is not None else MEASURED_DURATION_X_FPS

    color_space = _normalize_colour_tag(video_stream.get("color_space") if video_stream else None,
                                        FFMPEG_COLORSPACES)
    color_primaries = _normalize_colour_tag(video_stream.get("color_primaries") if video_stream else None,
                                            FFMPEG_COLOR_PRIMARIES)
    color_transfer = _normalize_colour_tag(video_stream.get("color_transfer") if video_stream else None,
                                           FFMPEG_COLOR_TRC)
    color_range = normalize_color_range(video_stream.get("color_range") if video_stream else None)

    fields = {
        "container": format_doc.get("format_name"),
        "codec": video_stream.get("codec_name") if video_stream else None,
        "width": _safe_int(video_stream.get("width")) if video_stream else 0,
        "height": _safe_int(video_stream.get("height")) if video_stream else 0,
        "pixel_format": pixel_format,
        "chroma_subsampling": chroma_subsampling_from_pix_fmt(pixel_format),
        "chroma_location": normalize_chroma_location(
            video_stream.get("chroma_location") if video_stream else None
        ),
        "bit_depth": source_bit_depth(pixel_format) if pixel_format else None,
        "fps": fps,
        "fps_rational": fps_rational,
        "duration": duration,
        "duration_measured": duration_measured,
        "frames": int(frames or 0),
        "frame_count_measured": frame_count_measured,
        "bitrate": _bitrate_kbps(format_doc, video_stream),
        "color_space": color_space,
        "color_primaries": color_primaries,
        "color_transfer": color_transfer,
        "color_range": color_range,
        "is_hdr": is_hdr_signal(color_transfer, color_primaries),
    }
    return VideoProbeSnapshot(
        fields=fields,
        audio=audio,
        text=text,
        video_stream=video_stream,
        format=format_doc,
        probe_version=probe_version or "",
    )


# --------------------------------------------------------------------------------------------------------------------
# Fallback probes (ffmpeg only, or bounded segment semantics)
# --------------------------------------------------------------------------------------------------------------------

def _source_gaps_via_ffmpeg(ffmpeg_path, input_file, start_time=None, end_time=None, timeout=FFPROBE_TIMEOUT_S):
    """Fallback packet-timestamp probe through ffmpeg's framecrc muxer (no decode, no ffprobe)."""
    if not ffmpeg_path:
        return None
    command = [str(ffmpeg_path), "-hide_banner", "-v", "error", "-nostdin"]
    try:
        start = max(0.0, float(start_time)) if start_time not in (None, "") else 0.0
        end = float(end_time) if end_time not in (None, "") else None
    except (TypeError, ValueError):
        start, end = 0.0, None
    if start > 0.0:
        command += ["-ss", f"{start:.6f}"]
    command += ["-i", str(input_file), "-map", "0:v:0", "-c", "copy"]
    if end is not None and end > start:
        command += ["-t", f"{end - start:.6f}"]
    command += ["-f", "framecrc", "-"]
    result = _run_command(command, timeout)
    if result is None:
        return None
    _rc, out, _err = result
    return _framecrc_pts_text(out)


def _count_packets_via_ffmpeg(ffmpeg_path, input_file, start_time=None, end_time=None, timeout=FFPROBE_TIMEOUT_S):
    """Exact demux count through ffmpeg's copy/null writer (the pre-ffprobe path)."""
    command = [str(ffmpeg_path), "-hide_banner", "-nostdin"]
    start = 0.0
    if start_time not in (None, ""):
        try:
            start = max(0.0, float(start_time))
        except (TypeError, ValueError):
            start = 0.0
    if start > 0.0:
        command += ["-ss", f"{start:.6f}"]
    command += ["-i", str(input_file), "-map", "0:v:0", "-c", "copy"]
    if end_time not in (None, ""):
        try:
            end = float(end_time)
            if end > start:
                command += ["-t", f"{end - start:.6f}"]
        except (TypeError, ValueError):
            pass
    command += ["-f", "null", "-"]
    result = _run_command(command, timeout)
    if result is None:
        return None
    _rc, _out, err = result
    matches = _FRAME.findall(err or "")
    return int(matches[-1]) if matches else None


def has_pts_gaps_for(
    input_file,
    *,
    ffprobe_path=None,
    ffmpeg_path=None,
    start_time=None,
    end_time=None,
    timeout: float = FFPROBE_TIMEOUT_S,
) -> bool | None:
    """True when sorted packet timestamps step by more than 1.5 frame intervals anywhere.

    When ffprobe is available it is the only source; the ffmpeg framecrc fallback runs ONLY
    when ffprobe is absent, so a dev/Windows run without ffprobe still answers.
    """
    out = None
    if ffprobe_path:
        command = [
            str(ffprobe_path),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
        ]
        if start_time not in (None, ""):
            try:
                if float(start_time) > 0:
                    command += ["-read_intervals", f"{float(start_time):.6f}%+#100000"]
            except (TypeError, ValueError):
                pass
        command += [str(input_file)]
        result = _run_command(command, timeout)
        if result is not None and result[0] == 0:
            out = result[1]
        if not out:
            return None
    else:
        ffmpeg = _resolve_ffmpeg(ffmpeg_path, None)
        out = _source_gaps_via_ffmpeg(ffmpeg, input_file, start_time, end_time, timeout)
        if not out:
            return None
    packets, median, _maximum, above = gaps_from_pts_text(out)
    if packets < 3 or median <= 0.0:
        return None
    return above > 0


def count_packets_for(
    input_file,
    *,
    ffprobe_path=None,
    ffmpeg_path=None,
    start_time=None,
    end_time=None,
    timeout: float = FFPROBE_TIMEOUT_S,
) -> int | None:
    """The number of video packets a demux pass sees, or None when the file cannot be read.

    A bounded read keeps the legacy ffmpeg `-c copy -f null -` semantics: it is a `-ss` before
    the input (keyframe seek refined to the timestamp) plus `-t` after it, matching the reader's
    own segment args. ffprobe's `-read_intervals` does not reproduce that seek/cut shape, so the
    bounded case stays on ffmpeg; an unbounded read uses ffprobe `-count_packets` first.
    """
    bounded = start_time not in (None, "") or end_time not in (None, "")
    if not bounded and ffprobe_path:
        command = [
            str(ffprobe_path),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(input_file),
        ]
        result = _run_command(command, timeout)
        if result is not None and result[0] == 0:
            for line in result[1].splitlines():
                stripped = line.strip()
                if stripped.isdigit():
                    return int(stripped)
    ffmpeg = _resolve_ffmpeg(ffmpeg_path, ffprobe_path)
    if not ffmpeg:
        return None
    if bounded:
        return _count_packets_via_ffmpeg(ffmpeg, input_file, start_time, end_time, timeout)
    return _count_packets_via_ffmpeg(ffmpeg, input_file, None, None, timeout)


def declared_frame_count_for(input_file, *, ffprobe_path=None, timeout: float = FFPROBE_TIMEOUT_S) -> int | None:
    """The video stream's declared `nb_frames` (>1), or None when absent/unreadable."""
    if not ffprobe_path:
        return None
    probe = VideoProbe(input_file, ffprobe_path=ffprobe_path, timeout=timeout)
    return probe.declared_frame_count()


# --------------------------------------------------------------------------------------------------------------------
# The probe object
# --------------------------------------------------------------------------------------------------------------------

class VideoProbe:
    """One cached ffprobe metadata read plus the exact probes that share its binary/input."""

    def __init__(
        self,
        input_file: str,
        *,
        ffprobe_path=None,
        ffmpeg_path=None,
        timeout: float = FFPROBE_TIMEOUT_S,
    ) -> None:
        self.input_file = "" if input_file is None else str(input_file)
        self.ffmpeg_path = ffmpeg_path
        self.timeout = float(timeout)
        self.ffprobe_path = resolve_ffprobe(ffprobe_path, ffmpeg_path=ffmpeg_path)
        self.reason: str | None = None
        self._snapshot: VideoProbeSnapshot | None = None
        self._snapshot_loaded = False
        self._probe_version: str | None = None
        self._packet_count_cache: dict[tuple, int | None] = {}
        self._gaps_cache: dict[tuple, bool | None] = {}

    @property
    def probe_version(self) -> str:
        if self._probe_version is None:
            self._probe_version = ffprobe_version(self.ffprobe_path) if self.ffprobe_path else ""
        return self._probe_version

    def _load_snapshot(self) -> VideoProbeSnapshot | None:
        if self._snapshot_loaded:
            return self._snapshot
        self._snapshot_loaded = True
        if not self.ffprobe_path:
            self.reason = "ffprobe is not available"
            return None
        command = [
            self.ffprobe_path,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            self.input_file,
        ]
        result = _run_command(command, self.timeout)
        if result is None:
            self.reason = "ffprobe did not run"
            return None
        returncode, out, err = result
        if returncode != 0 and not out.strip():
            self.reason = err.strip() or f"ffprobe exited {returncode}"
            return None
        try:
            document = json.loads(out)
        except (TypeError, ValueError) as error:
            self.reason = f"invalid ffprobe JSON: {error}"
            return None
        try:
            snapshot = parse_probe_document(document, probe_version=self.probe_version)
        except Exception as error:  # malformed values must never escape into UI/render
            self.reason = f"invalid ffprobe payload: {error}"
            return None
        if snapshot is None:
            self.reason = "ffprobe returned no format or streams"
            return None
        self._snapshot = snapshot
        self.reason = None
        return snapshot

    def snapshot(self) -> VideoProbeSnapshot | None:
        """One cached `-show_format -show_streams` JSON read; None on any failure."""
        return self._load_snapshot()

    def declared_frame_count(self) -> int | None:
        snapshot = self.snapshot()
        if snapshot is None:
            return None
        return _declared_from_stream(snapshot.video_stream)

    def packet_count(self, *, start_time=None, end_time=None) -> int | None:
        key = (
            None if start_time in (None, "") else float(start_time) if not _is_bad_float(start_time) else str(start_time),
            None if end_time in (None, "") else float(end_time) if not _is_bad_float(end_time) else str(end_time),
        )
        if key not in self._packet_count_cache:
            self._packet_count_cache[key] = count_packets_for(
                self.input_file,
                ffprobe_path=self.ffprobe_path,
                ffmpeg_path=self.ffmpeg_path,
                start_time=start_time,
                end_time=end_time,
                timeout=self.timeout,
            )
        return self._packet_count_cache[key]

    def has_pts_gaps(self, *, start_time=None, end_time=None) -> bool | None:
        key = (
            None if start_time in (None, "") else float(start_time) if not _is_bad_float(start_time) else str(start_time),
            None if end_time in (None, "") else float(end_time) if not _is_bad_float(end_time) else str(end_time),
        )
        if key not in self._gaps_cache:
            self._gaps_cache[key] = has_pts_gaps_for(
                self.input_file,
                ffprobe_path=self.ffprobe_path,
                ffmpeg_path=self.ffmpeg_path,
                start_time=start_time,
                end_time=end_time,
                timeout=self.timeout,
            )
        return self._gaps_cache[key]


def _is_bad_float(value) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return True
    return False


__all__ = [
    "FFPROBE_TIMEOUT_S",
    "MEASURED_CONTAINER",
    "MEASURED_DURATION_X_FPS",
    "MEASURED_FRAMES_OVER_FPS",
    "MEASURED_NB_FRAMES",
    "MEASURED_PACKETS",
    "MEASURED_SEGMENT",
    "SourceFact",
    "VideoProbe",
    "VideoProbeSnapshot",
    "chroma_subsampling_from_pix_fmt",
    "count_packets_for",
    "declared_frame_count",
    "declared_frame_count_for",
    "ffprobe_version",
    "frame_count_reading",
    "gaps_from_pts_text",
    "has_pts_gaps_for",
    "normalize_chroma_location",
    "normalize_color_range",
    "parse_probe_document",
    "parse_rate_rational",
    "parse_stream_rate",
    "rate_pair",
    "resolve_ffprobe",
    "seconds_from_frames",
    "slots_from_duration",
    "source_duration",
]
