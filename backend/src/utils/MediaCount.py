"""Exact source-frame counting for a container: video packets, not `duration x fps`.

Why this module exists: a container may have a PTS gap, so `duration x fps` (and OpenCV's
`CAP_PROP_FRAME_COUNT`) counts CFR SLOTS, not frames. Measured on the owner's clip (2026-11-25): 493 video packets with
one gap at 20.479 -> 20.604 s, `duration x fps = 495`. The renderer's progress is source frames (493) while the old
probe's total was the slot estimate (495), so the UI read `493/495` — "two frames lost" that never existed. The writer
rebuilds CFR (495 packets in the output, two of them repeats): that is a SECOND population and must never be subtracted
from the source count.

The count is a demux pass (`-c copy -f null`, no decode), the same order of cost as the reader's own pass; for a segment
seek the count includes the keyframe pre-roll, exactly like the reader's `-ss`.
"""

from __future__ import annotations

import re
import shutil
import subprocess

_FRAME = re.compile(r"frame=\s*(\d+)")
_PTS = re.compile(r"^(-?\d+(?:\.\d+)?)$")


def gaps_from_pts_text(text: str) -> tuple[int, float, float, int]:
    """(packets, median step, max step, steps above 1.5x the median) from ffprobe `packet=pts_time` output.

    **The packet list is in DECODE order, so consecutive lines are not consecutive pictures** - a reader that
    differences the raw list sees 219 "gaps" of two or three frames on a file whose sorted timestamps are a perfectly
    uniform 0.042 s (measured on bd_violet20s.mkv 2026-12-07). Sorting first is the whole point of this function; the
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


def source_has_pts_gaps(ffmpeg_path: str, input_file: str, start_time=None, end_time=None):
    """True when the source's sorted packet timestamps step by more than 1.5 frame intervals anywhere.

    Returns None when it cannot answer (no ffprobe next to the bundled ffmpeg and none on PATH, an unreadable file),
    and the caller must treat None as "assume gaps": the render loop's CFR pad needs a synchronous copy of the
    previous picture, and a pooled payload slot cannot give one - a ring that runs where the pad fires puts a
    picture that exists in no source frame into the export (2 of 102 frames, measured 2026-12-07).
    """
    probe = shutil.which("ffprobe")
    if not probe:
        candidate = str(ffmpeg_path).replace("ffmpeg", "ffprobe")
        probe = candidate if candidate != str(ffmpeg_path) and __import__("os").path.exists(candidate) else None
    if not probe:
        return None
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
        return None
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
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
