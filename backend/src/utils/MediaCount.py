"""One frame count per file: `source_frame_count` reads it once and names the reading that answered.

Why this module exists: a container may have a PTS gap, so `duration x fps` (and OpenCV's
`CAP_PROP_FRAME_COUNT`) counts CFR SLOTS, not frames. Measured 2026-11-25 on a 24 fps clip: 493 video packets with one
gap at 20.479 -> 20.604 s, `duration x fps = 495`, and the UI read `493/495` as two lost frames that never existed. The
renderer's progress counts source frames (493) while the probe's total was the slot estimate (495). The writer rebuilds
CFR (495 packets in the output, two of them repeats): that is a SECOND population and must never be subtracted from the
source count.

Four readings were in use (measured 2026-12-09): the packet count, the container's declared `nb_frames`, the slots
estimate and, for the length, the container's `Duration`. Each consumer picked its own, so one file could be named three
ways depending on who asked. `source_frame_count` is the ONE read: the container's declaration when it carries a
non-zero one, else an exact demux count (`count_video_packets`, `-c copy -f null`, no decode), else `duration x fps`.
The answer carries `measured`, so a reader can tell a header count from an estimate.

The demux count includes the keyframe pre-roll for a segment seek, exactly like the reader's `-ss`, which is why a
bounded segment is answered by its own length instead (see `source_frame_count`). The count is a demux pass, the same
order of cost as the reader's own pass.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import NamedTuple

_FRAME = re.compile(r"frame=\s*(\d+)")
_PTS = re.compile(r"^(-?\d+(?:\.\d+)?)$")

#: Which reading answered a source fact, recorded ON the value. The names ARE the readings, so a property row or a log
#: line reads `495 (nb_frames)` and nobody has to remember what a word like "exact" was meant to cover.
MEASURED_NB_FRAMES = "nb_frames"        # the container's own declaration: a HEADER fact, the number players show
MEASURED_PACKETS = "packets"            # a demux pass, no decode: exactly the pictures the reader will see
MEASURED_DURATION_X_FPS = "duration_x_fps"  # CFR SLOTS from the header's Duration and rate: an estimate
MEASURED_CONTAINER = "container"        # the container's own `Duration` line
MEASURED_FRAMES_OVER_FPS = "frames_over_fps"  # a length derived from a count and a rate: an estimate
MEASURED_SEGMENT = "segment"            # the length of the bounded read this instance will perform


class SourceFact(NamedTuple):
    """One fact about a source file, and WHICH reading answered it (`measured`)."""

    value: int | float
    measured: str

    def __int__(self) -> int:
        return int(self.value or 0)

    def __float__(self) -> float:
        return float(self.value or 0.0)


def gaps_from_pts_text(text: str) -> tuple[int, float, float, int]:
    """(packets, median step, max step, steps above 1.5x the median) from ffprobe `packet=pts_time` output.

    **The packet list is in DECODE order, so consecutive lines are not consecutive pictures** - a reader that
    differences the raw list sees 219 "gaps" of two or three frames on a file whose sorted timestamps are a perfectly
    uniform 0.042 s (measured on bd_sample20s.mkv 2026-12-07). Sorting first is the whole point of this function; the
    unsorted form would fail every B-frame stream and disable the ring for no reason.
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
    above = sum(1 for s in steps if s > 1.5 * median)
    return len(pts), median, max(steps), above


def ffprobe_path(ffmpeg_path) -> str | None:
    """The ffprobe to ask: the one on PATH, else the one beside the bundled ffmpeg (the app ships only ffmpeg)."""
    probe = shutil.which("ffprobe")
    if probe:
        return probe
    candidate = str(ffmpeg_path).replace("ffmpeg", "ffprobe")
    if candidate != str(ffmpeg_path) and os.path.exists(candidate):
        return candidate
    return None


def _framecrc_pts_text(text: str) -> str:
    """Packet pts times (one per line) from ffmpeg's ``-c copy -f framecrc -`` output.

    The app ships only ffmpeg, not ffprobe: ffmpeg's framecrc muxer receives the demuxed packets with
    ``-c copy`` (no decode), printing their pts in the stream timebase. Parse those instead of giving up
    when the separate ffprobe binary is absent - on Windows it always is.
    """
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


def _source_gaps_via_ffmpeg(ffmpeg_path, input_file, start_time=None, end_time=None):
    """Fallback packet-timestamp probe through the bundled ffmpeg's framecrc muxer (no decode, no ffprobe)."""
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
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        out, _ = process.communicate(timeout=120)
    except Exception:
        return None
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    return _framecrc_pts_text(out)


def source_has_pts_gaps(ffmpeg_path: str, input_file: str, start_time=None, end_time=None):
    """True when the source's sorted packet timestamps step by more than 1.5 frame intervals anywhere.

    Asks ffprobe when it is present, else the bundled ffmpeg itself (``-c copy -f framecrc`` prints the
    same packets' pts without decoding). Returns None when neither can answer (an unreadable file),
    and the caller must treat None as "assume gaps": the render loop's CFR pad needs a synchronous copy
    of the previous picture, and a pooled payload slot cannot give one - a ring that runs where the pad
    fires puts a picture that exists in no source frame into the export (2 of 102 frames, measured
    2026-12-07).
    """
    probe = ffprobe_path(ffmpeg_path)
    out = None
    if probe:
        command = [probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0"]
        if start_time not in (None, ""):
            try:
                if float(start_time) > 0:
                    command += ["-read_intervals", f"{float(start_time):.6f}%+#100000"]
            except (TypeError, ValueError):
                pass
        command += [str(input_file)]
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            out, _ = process.communicate(timeout=120)
        except Exception:
            out = None
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
    if out is None:
        out = _source_gaps_via_ffmpeg(ffmpeg_path, input_file, start_time, end_time)
    if not out:
        return None
    packets, median, maximum, above = gaps_from_pts_text(out)
    if packets < 3 or median <= 0.0:
        return None
    return above > 0


def count_video_packets(ffmpeg_path: str, input_file: str, start_time=None, end_time=None) -> int | None:
    """The number of video packets ffmpeg demuxes from `input_file`, or None when it cannot read it.

    `start_time`/`end_time` bound the read the way the reader's `segment_args` do: `-ss` before the input (keyframe
    seek refined to the timestamp), `-t` after it. A copy read never decodes, so a 20 s clip costs milliseconds and a
    feature-length file the demux pass only.
    """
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
    try:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        text = process.stderr.read()
    except Exception:
        return None
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    matches = _FRAME.findall(text or "")
    return int(matches[-1]) if matches else None


def declared_frame_count(text: str) -> int | None:
    """The frame count a stream DECLARES (`nb_frames`) from `ffprobe -show_entries stream=nb_frames`, else None.

    ffprobe prints one value per selected stream and `N/A` when the container carries no such field, which is the
    normal case for Matroska. A declaration is a HEADER fact: it is the number every other reader of the file shows,
    and after a PTS gap it can disagree with the packets a demux pass finds - which is why the answer says which one
    it is. A zero or a negative value is not a count.
    """
    for line in (text or "").splitlines():
        value = line.strip().rstrip(",")
        if value.isdigit() and int(value) > 1:
            return int(value)
    return None


def container_frame_count(ffmpeg_path: str, input_file: str) -> int | None:
    """The video stream's declared `nb_frames`, or None when ffprobe is absent or the container declares none."""
    probe = ffprobe_path(ffmpeg_path)
    if not probe:
        return None
    command = [
        probe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames",
        "-of",
        "csv=p=0",
        str(input_file),
    ]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        out, _ = process.communicate(timeout=120)
    except Exception:
        return None
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    return declared_frame_count(out)


def rate_pair(fps_rational) -> tuple[int, int] | None:
    """`(numerator, denominator)` when the rate can answer arithmetic, else None.

    A rate is TWO facts (`24000/1001` and `23.976...`) and this module does its arithmetic with the exact one when the
    caller has it. A zero/negative/garbled pair is not a rate, so it answers None and the caller falls back to its
    float - the same shape as every other "this fact was not printed" answer here.
    """
    try:
        numerator, denominator = fps_rational
        numerator, denominator = int(numerator), int(denominator)
    except (TypeError, ValueError):
        return None
    if numerator <= 0 or denominator <= 0:
        return None
    return numerator, denominator


def slots_from_duration(duration, fps, fps_rational=None) -> int:
    """CFR slots: `duration x rate`, with the RATIONAL rate when the probe carries one.

    The float form of `24000/1001` is not exact, so for a long file `duration x fps` lands on a different integer than
    `duration x 24000 / 1001` - the 493/495 class. The rational wins whenever it is present; the float is only the
    fallback for a source that printed `N fps` and no ratio (measured 2026-12-09).
    """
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
    """`frames / rate`, with the RATIONAL rate when the probe carries one.

    Same rule as :func:`slots_from_duration` and the same reason: `495 / (24000/1001)` is `495 x 1001 / 24000`, and the
    float division inherits the float rate's rounding. Zero/unknown rates answer 0.0, never a ZeroDivisionError.
    """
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


def source_frame_count(
    ffmpeg_path: str,
    input_file: str,
    *,
    start_time=None,
    end_time=None,
    fps=0.0,
    fps_rational=None,
    duration=0.0,
    declared_reader=None,
    packet_reader=None,
) -> SourceFact:
    """THE frame count for one file, and the reading that answered it, in the plan's order.

    1. the container's own declaration (`nb_frames`) when it carries a non-zero one - a header fact;
    2. else the exact packet count (`count_video_packets`), which is what the reader will actually see;
    3. else `duration x fps`, the CFR-slot estimate, as the last resort and named as an estimate.

    The order is the decision this module exists to hold (measured 2026-12-09): the pane, the properties dialog and
    the renderer each used to pick a different reading of the same file, so one file could be called 493, 495 or 492
    depending on who asked.

    A bounded read (`start_time`/`end_time`) is answered by the estimate on purpose: the declaration is the WHOLE
    file's count and the demux pass would include the keyframe pre-roll, so neither is the segment's own length.
    `duration`/`fps` are the caller's - the probe's numbers for the range it will read. `fps_rational` is the exact
    rate when the container stated one, and the estimate prefers it over the float (see `slots_from_duration`).
    """
    estimate = slots_from_duration(duration, fps, fps_rational)
    if not (start_time or end_time):
        declared = (declared_reader or container_frame_count)(ffmpeg_path, input_file)
        if declared and int(declared) > 1:
            return SourceFact(int(declared), MEASURED_NB_FRAMES)
        packets = (packet_reader or count_video_packets)(ffmpeg_path, input_file)
        if packets and int(packets) > 1:
            return SourceFact(int(packets), MEASURED_PACKETS)
    return SourceFact(estimate, MEASURED_DURATION_X_FPS)


def source_duration(container_seconds, frames, fps, fps_rational=None) -> SourceFact:
    """THE length of one file: the container's own `Duration` when it states one, else frames / fps.

    Same rule as the frame count, and the same reason: the batch record and the properties dialog read the container's
    `Duration` while the window re-derived `frames / fps`, so one file had two lengths. `measured` says which one
    answered, because `frames / fps` inherits every slot the count exaggerates. `frames / fps` itself uses the
    RATIONAL rate when the probe carries one (`seconds_from_frames`).
    """
    try:
        seconds = float(container_seconds or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds > 0.0:
        return SourceFact(seconds, MEASURED_CONTAINER)
    return SourceFact(seconds_from_frames(frames, fps, fps_rational), MEASURED_FRAMES_OVER_FPS)
