"""One frame rate per file, kept as TWO forms with names that say which one is used where.

A rate is a rational (`24000/1001` - what a container and a muxer name) and a float (`23.976...` - what the pane
shows). The probe used to parse only the decimal out of `N fps`, so every consumer multiplied by an inexact number:
`duration x fps` disagreed with the container by frames (the 493/495 class) and a muxer given the float wrote a rate
nobody gave it.

`FFMpegInfoWrapper.frame_rate()` now reads the stream line once and answers both forms. The count and the length use
the RATIONAL (`MediaCount.slots_from_duration` / `seconds_from_frames`, `video_probe.duration_seconds`); the pane, the
queue row and the log keep the float. The lines here are the shapes `ffmpeg -i` prints - synthetic on purpose, so the
parser is pinned without a media file, and the arithmetic is pinned with numbers a float cannot land on.
"""

from __future__ import annotations

import sys
import types

import pytest

from backend.src.utils.MediaCount import (
    MEASURED_DURATION_X_FPS,
    seconds_from_frames,
    slots_from_duration,
    source_duration,
    source_frame_count,
)
from backend.src.utils.video_info import FFMpegInfoWrapper, parse_frame_rate

#: `24000/1001 fps` - the NTSC rate a container may state as a ratio.
NTSC_RATIONAL_LINE = (
    "Stream #0:0: Video: h264 (High), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], "
    "24000/1001 fps, 24000/1001 tbr, 24k tbn"
)
#: `25/1 fps` - a whole rate still stated as a ratio.
PAL_RATIONAL_LINE = (
    "Stream #0:0: Video: h264 (High), yuv420p(tv, progressive), 720x576 [SAR 1:1 DAR 5:4], "
    "25/1 fps, 25/1 tbr, 1k tbn"
)
#: The shape ffmpeg's `-i` actually prints for the same NTSC source: decimal only, no ratio.
DECIMAL_ONLY_LINE = (
    "Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), "
    "64x64 [SAR 1:1 DAR 1:1], 59 kb/s, 23.98 fps, 23.98 tbr, 24k tbn (default)"
)


def _probe(stream_line: str) -> FFMpegInfoWrapper:
    """A wrapper over one stream line: no ffmpeg process, the parser is pure string work."""
    probe = object.__new__(FFMpegInfoWrapper)
    probe.stream_line = stream_line
    probe.stream_line_2 = None
    probe.ffmpeg_output_stripped = stream_line.lower()
    probe.ffmpeg_output_raw = stream_line
    return probe


# --- the two forms, from one line ----------------------------------------------------------------

def test_a_rational_line_answers_the_ratio_and_its_float():
    probe = _probe(NTSC_RATIONAL_LINE)
    assert probe.get_fps_rational() == (24000, 1001)
    assert probe.get_fps() == pytest.approx(24000 / 1001)
    assert probe.get_fps() == pytest.approx(23.976, abs=1e-3)
    assert parse_frame_rate(NTSC_RATIONAL_LINE) == ((24000, 1001), 24000 / 1001)


def test_a_whole_rate_stated_as_a_ratio_is_still_a_ratio():
    probe = _probe(PAL_RATIONAL_LINE)
    assert probe.get_fps_rational() == (25, 1)
    assert probe.get_fps() == 25.0, "the float is derived from the ratio, not from a second read"
    # A field that carries the ratio alone (`r_frame_rate=24000/1001`) is the same fact.
    assert parse_frame_rate("r_frame_rate=24000/1001") == ((24000, 1001), 24000 / 1001)
    assert parse_frame_rate("time_base=1/24000 r_frame_rate=24000/1001")[0] is None, \
        "two ratios on one line are a time base beside a rate; do not guess which is the rate"
    assert parse_frame_rate("1920x1080 [SAR 1/1 DAR 16/9], 23.98 fps") == (None, 23.98), \
        "a sample aspect next to the decimal rate is not a frame ratio"


def test_a_decimal_only_line_has_no_ratio_to_invent():
    """`23.98 fps` is not `24000/1001`; the parser must answer None, not a plausible fraction."""
    probe = _probe(DECIMAL_ONLY_LINE)
    assert probe.get_fps_rational() is None
    assert probe.get_fps() == 23.98
    assert parse_frame_rate("") == (None, 0.0), "an unreadable line is a zero rate, never an exception"


# --- the arithmetic uses the ratio ---------------------------------------------------------------

def test_the_count_and_duration_maths_prefer_the_rational():
    """1000 s at 24000/1001 is 23976 slots; the decimal `23.98` would say 23980 - four frames apart on one file."""
    assert slots_from_duration(1000.0, 23.98, (24000, 1001)) == 23976
    assert int(1000.0 * 23.98) == 23980, "the float path is the drift this test exists to keep out"

    # 495 frames at 24000/1001 is 495 x 1001 / 24000, not 495 / 23.98.
    assert seconds_from_frames(495, 23.98, (24000, 1001)) == 495 * 1001 / 24000
    assert seconds_from_frames(495, 23.98, (24000, 1001)) != 495 / 23.98

    # The slots estimate reaches the caller through `source_frame_count`, so the ratio has to survive that seam.
    fact = source_frame_count(
        "ffmpeg", "clip.mp4", start_time=0.0, end_time=1000.0,
        duration=1000.0, fps=23.98, fps_rational=(24000, 1001),
    )
    assert int(fact) == 23976 and fact.measured == MEASURED_DURATION_X_FPS

    # And the length derived from a count uses the same ratio.
    length = source_duration(0, 495, 23.98, (24000, 1001))
    assert float(length) == 495 * 1001 / 24000


def test_a_missing_or_garbled_ratio_falls_back_to_the_float():
    """An older probe prints no ratio; a zero/garbled pair is not a rate either."""
    assert slots_from_duration(1000.0, 23.98) == int(1000.0 * 23.98)
    assert slots_from_duration(1000.0, 23.98, (0, 0)) == int(1000.0 * 23.98)
    assert slots_from_duration(1000.0, 23.98, "24000/1001") == int(1000.0 * 23.98)
    assert seconds_from_frames(240, 24) == 10.0
    assert seconds_from_frames(240, 0) == 0.0, "a zero rate is an unknown length, never ZeroDivisionError"


# --- the app carries both forms across the process boundary -------------------------------------

def test_the_window_reads_the_ratio_and_computes_its_length_with_it(monkeypatch):
    """The backend prints `FPS:` and `FPS Rational:`; the window keeps the float for display and the ratio for maths."""
    probe_text = (
        "Duration: 0.0 seconds\n"
        "Duration Measured: frames_over_fps\n"
        "Total Frames: 495\n"
        "Frame Count Measured: nb_frames\n"
        "Resolution: 1920x1080\n"
        "FPS: 23.98\n"
        "FPS Rational: 24000/1001\n"
    )

    class _Pipe:
        def __init__(self, body: str) -> None:
            self._body = body

        def read(self) -> str:
            return self._body

    class _Process:
        returncode = 0

        def __init__(self, text: str) -> None:
            self.stdout = _Pipe(text)
            self.stderr = _Pipe("")

    import src.Util
    from src.media.VideoInfo import VideoLoader

    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    monkeypatch.setattr(src.Util, "subprocess_popen_without_terminal", lambda *_a, **_k: _Process(probe_text))

    loader = VideoLoader("clip.mkv")
    loader.loadVideo()
    loader.getData()
    assert loader.fps == 23.98, "the pane shows the float the probe printed"
    assert loader.fps_rational == (24000, 1001)
    assert loader.duration == pytest.approx(495 * 1001 / 24000), "the fallback length divides by the ratio"


def test_the_properties_dialog_keeps_the_fractional_rate():
    """Display uses the float: matching only the integer prefix turned `23.976` into `23` on this row."""
    from src.ui.dialogs.queue_properties import parse_backend_info

    fields = parse_backend_info("Total Frames: 495\nFPS: 23.976023976023978\nFPS Rational: 24000/1001\n")
    assert fields["fps"] == pytest.approx(23.976023976023978)
