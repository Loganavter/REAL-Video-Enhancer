"""One frame rate per file, kept as TWO forms with names that say which one is used where.

A rate is a rational (`24000/1001` - what a container and a muxer name) and a float (`23.976...` - what the pane
shows). The probe reads both from ffprobe's stream fields once; every consumer multiplies by the exact rational
when present. `duration x fps` uses the RATIONAL (`MediaCount.slots_from_duration` / `seconds_from_frames`, and
the probe's frame-count precedence); the pane, the queue row and the log keep the float.

The rate fixtures here are ffprobe JSON documents (the ffmpeg `-i` stream-line parser was removed with the
header-scraping path), synthetic on purpose so the parser is pinned without a media file, and the arithmetic is
pinned with numbers a float cannot land on.
"""

from __future__ import annotations

import sys
import types

import pytest

from backend.rve_backend.utils.MediaCount import (
    MEASURED_DURATION_X_FPS,
    seconds_from_frames,
    slots_from_duration,
    source_duration,
    source_frame_count,
)
from backend.rve_backend.utils.ffprobe import parse_probe_document, parse_rate_rational, parse_stream_rate
from backend.rve_backend.utils.video_info import FFMpegInfoWrapper

#: `24000/1001` - the NTSC rate a container states as a ratio.
NTSC_RATE = "24000/1001"
#: `25/1` - a whole rate still stated as a ratio.
PAL_RATE = "25/1"


class _SnapshotProbe:
    def __init__(self, snapshot):
        self._snapshot = snapshot

    def snapshot(self):
        return self._snapshot

    def declared_frame_count(self):
        return None

    def packet_count(self, **_kwargs):
        return None

    def has_pts_gaps(self, **_kwargs):
        return None


def _document(stream_fields: dict):
    stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1920,
        "height": 1080,
        "pix_fmt": "yuv420p",
        "r_frame_rate": NTSC_RATE,
        "avg_frame_rate": NTSC_RATE,
    }
    stream.update(stream_fields)
    return {
        "format": {"format_name": "matroska,webm", "duration": "0.000000"},
        "streams": [stream],
    }


def _probe(stream_fields: dict) -> FFMpegInfoWrapper:
    """A wrapper over one ffprobe JSON stream: no ffprobe process, the parser is pure."""
    snapshot = parse_probe_document(_document(stream_fields), probe_version="test")
    assert snapshot is not None
    return FFMpegInfoWrapper("clip.mkv", probe=_SnapshotProbe(snapshot))


# --- the two forms, from one stream ---------------------------------------------------------------

def test_a_rational_stream_answers_the_ratio_and_its_float():
    probe = _probe({"r_frame_rate": NTSC_RATE, "avg_frame_rate": NTSC_RATE})
    assert probe.get_fps_rational() == (24000, 1001)
    assert probe.get_fps() == pytest.approx(24000 / 1001)
    assert probe.get_fps() == pytest.approx(23.976, abs=1e-3)
    assert parse_stream_rate({"r_frame_rate": NTSC_RATE}) == ((24000, 1001), 24000 / 1001)


def test_a_whole_rate_stated_as_a_ratio_is_still_a_ratio():
    probe = _probe({"r_frame_rate": PAL_RATE, "avg_frame_rate": PAL_RATE})
    assert probe.get_fps_rational() == (25, 1)
    assert probe.get_fps() == 25.0, "the float is derived from the ratio, not from a second read"
    assert parse_rate_rational("24000/1001") == (24000, 1001)
    assert parse_rate_rational("25/1") == (25, 1)
    assert parse_rate_rational("0/0") is None, "a zero denominator is not a rate"
    assert parse_rate_rational("") is None


def test_a_decimal_only_or_invalid_rational_falls_back_to_the_float_without_inventing_a_ratio():
    """`23.98` is not `24000/1001`; the parser must answer None for the ratio, not a plausible fraction."""
    probe = _probe({"r_frame_rate": "0/0", "avg_frame_rate": "23.98"})
    assert probe.get_fps_rational() is None
    assert probe.get_fps() == pytest.approx(23.98)
    assert parse_stream_rate({"r_frame_rate": "0/0", "avg_frame_rate": "23.98"}) == (None, 23.98)
    assert parse_stream_rate({}) == (None, 0.0), "an unreadable stream is a zero rate, never an exception"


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
    from backend.rve_backend.utils.ffprobe import parse_probe_document
    from src.ui.dialogs.queue_properties import probe_video_file

    snapshot = parse_probe_document(
        _document({"r_frame_rate": NTSC_RATE, "avg_frame_rate": NTSC_RATE}),
        probe_version="ffprobe version 7.0",
    )
    assert snapshot is not None

    class _Probe:
        probe_version = "ffprobe version 7.0"
        reason = None

        def snapshot(self):
            return snapshot

        def packet_count(self):
            return None

    result = probe_video_file("clip.mkv", probe=_Probe())
    assert result.fields["fps"] == pytest.approx(23.976023976023978)
