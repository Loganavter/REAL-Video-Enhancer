"""One frame count and one duration per file, read once - through the app's consumers.

The pane, the properties dialog and the renderer each read their own fact before 2026-12-09: an exact packet count,
the container's `nb_frames`, `duration x fps` and the container's `Duration`. One file could therefore be named three
ways (the owner's `493/495`).

The backend now answers one fact with the reading named on it (`Frame Count Measured:`), and the app's consumers read
that one line - `VideoLoader` (the window's `videoFrameCount` / `videoLength`) and `parse_backend_info` (the
properties dialog's Frames / Duration rows). This file drives both from ONE probe text, which is how they are kept
from drifting apart again: the text is synthetic on purpose (no clip is committed and no backend is started), and it is
exactly the shape `print_video_info` now prints.
"""

from __future__ import annotations

import sys
import types

if "resources_rc" not in sys.modules:  # the pages import the generated Qt resource module; the parser does not need it
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: 495 declared by the container, 493 packets in it, 20.5 s at 24 fps (492 slots). The three readings name three
#: numbers for one file - the file the plan calls the 493/495 class in miniature.
PROBE_TEXT = """Duration: 20.5 seconds
Duration Measured: container
Total Frames: 495
Frame Count Measured: nb_frames
Resolution: 1920x1080
FPS: 24.0
Color Space: bt709
Color Transfer: bt709
Color Primaries: bt709
Pixel Format: yuv420p10le
Video Codec: hevc
Video Bitrate: 4000 kbps
Is HDR: False
Bit Depth: 10 bit
"""


class _Pipe:
    def __init__(self, body: str) -> None:
        self._body = body

    def read(self) -> str:
        return self._body


class _Process:
    """The backend subprocess `VideoLoader` starts, answered with text instead of a probe."""

    returncode = 0

    def __init__(self, text: str) -> None:
        self.stdout = _Pipe(text)
        self.stderr = _Pipe("")


def _loader(monkeypatch, text: str = PROBE_TEXT):
    """A `VideoLoader` over one probe text - no subprocess, no backend runtime."""
    import src.Util
    from src.media.VideoInfo import VideoLoader

    monkeypatch.setattr(src.Util, "subprocess_popen_without_terminal", lambda *_a, **_k: _Process(text))
    loader = VideoLoader("clip.mkv")
    loader.loadVideo()
    assert loader.isValidVideo(), "the probe text has to be a usable video for the window to read it"
    loader.getData()
    return loader


def _dialog_probe(text: str = PROBE_TEXT):
    from src.ui.dialogs.queue_properties import probe_video_file

    return probe_video_file(
        "clip.mkv",
        mediainfo_reader=lambda _path, _binary=None: (None, "", "no mediainfo binary on this machine"),
        header_reader=lambda _path, _ffmpeg=None: ("", "ffmpeg printed no header"),
        backend_probe=lambda _path: __import__(
            "src.ui.dialogs.queue_properties", fromlist=["parse_backend_info"]
        ).parse_backend_info(text),
    )


# --- the one text, read by every consumer --------------------------------------------------------

def test_the_probe_text_carries_the_count_and_the_duration_with_their_reading():
    from src.ui.dialogs.queue_properties import parse_backend_info

    fields = parse_backend_info(PROBE_TEXT)
    assert fields["frames"] == 495
    assert fields["frame_count_measured"] == "nb_frames"
    assert fields["duration"] == 20.5
    assert fields["duration_measured"] == "container"


def test_the_window_and_the_dialog_name_one_number_and_one_length(monkeypatch):
    from src.ui.dialogs.queue_properties import parse_backend_info

    loader = _loader(monkeypatch)
    fields = parse_backend_info(PROBE_TEXT)
    assert loader.total_frames == fields["frames"] == 495, "one file, one count, whichever consumer asks"
    assert loader.frame_count_measured == fields["frame_count_measured"] == "nb_frames"
    # 495 / 24 would be 20.625: the length is the container's own Duration, not a frames / fps re-derivation.
    assert loader.duration == fields["duration"] == 20.5


def test_the_dialog_shows_which_reading_answered(monkeypatch):
    from src.ui.dialogs.queue_properties import build_queue_properties

    probe = _dialog_probe()
    assert probe.fields["frames"] == 495
    job = types.SimpleNamespace(
        inputFile="clip.mkv", outputPath="", videoFrameCount=495, videoFps=24.0,
        videoWidth=1920, videoHeight=1080, state=None,
    )
    properties = build_queue_properties(job, probe=lambda _path: probe)
    rows = {
        row.label: row
        for tab in properties.tabs
        for section in tab.sections
        for row in section.rows
    }
    assert rows["Frames"].value == "495 (nb_frames)", "a reader can tell a header count from an estimate"
    assert rows["Duration"].value == "00:00:20.500"


def test_a_probe_that_reports_no_reading_keeps_the_bare_number():
    """An older backend (no `Measured:` line) still answers the count - the kind is additive, not required."""
    from src.ui.dialogs.queue_properties import parse_backend_info

    fields = parse_backend_info("Total Frames: 495\nDuration: 20.5 seconds\nFPS: 24.0\n")
    assert fields["frames"] == 495 and "frame_count_measured" not in fields
