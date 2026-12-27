"""One frame count and one duration per file, read once - through the app's consumers.

The pane, the properties dialog and the renderer each read their own fact before 2026-12-09: an exact packet count,
the container's `nb_frames`, `duration x fps` and the container's `Duration`. One file could therefore be named three
ways (the user's `493/495`).

The backend answers one fact with the reading named on it (`Frame Count Measured:` / the shared ffprobe snapshot's
`frame_count_measured`), and the app's consumers read that one answer - `VideoLoader` (the window's
`videoFrameCount` / `videoLength`) and the properties dialog's `probe_video_file` (its Frames / Duration rows). This
file drives both from ONE source document, which is how they are kept from drifting apart again: the backend text and
the ffprobe JSON are synthetic on purpose (no clip is committed and no backend is started).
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

#: The same file as one ffprobe JSON document: the shared snapshot the properties dialog reads.
FFPROBE_DOCUMENT = {
    "format": {"format_name": "matroska,webm", "duration": "20.500000", "bit_rate": "4000000"},
    "streams": [{
        "codec_type": "video", "codec_name": "hevc", "width": 1920, "height": 1080,
        "pix_fmt": "yuv420p10le", "r_frame_rate": "24/1", "avg_frame_rate": "24/1",
        "nb_frames": "495", "duration": "20.500000", "bit_rate": "4000000",
        "color_range": "tv", "color_space": "bt709", "color_primaries": "bt709",
        "color_transfer": "bt709",
    }],
}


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


class _FakeProbe:
    """The shared probe's seam: a snapshot plus optional packet count, no ffprobe process."""

    def __init__(self, snapshot, *, packets=None, probe_version="ffprobe version 7.0"):
        self._snapshot = snapshot
        self._packets = packets
        self.reason = None
        self.probe_version = probe_version

    def snapshot(self):
        return self._snapshot

    def packet_count(self):
        return self._packets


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


def _dialog_probe():
    from backend.rve_backend.utils.ffprobe import parse_probe_document
    from src.ui.dialogs.queue_properties import probe_video_file

    snapshot = parse_probe_document(FFPROBE_DOCUMENT, probe_version="ffprobe version 7.0")
    assert snapshot is not None
    return probe_video_file("clip.mkv", probe=_FakeProbe(snapshot))


# --- the one source, read by every consumer ------------------------------------------------------

def test_the_probe_snapshot_carries_the_count_and_the_duration_with_their_reading():
    from backend.rve_backend.utils.ffprobe import parse_probe_document

    snapshot = parse_probe_document(FFPROBE_DOCUMENT, probe_version="ffprobe version 7.0")
    assert snapshot is not None
    fields = snapshot.fields
    assert fields["frames"] == 495
    assert fields["frame_count_measured"] == "nb_frames"
    assert fields["duration"] == 20.5
    assert fields["duration_measured"] == "container"


def test_the_window_and_the_dialog_name_one_number_and_one_length(monkeypatch):
    from backend.rve_backend.utils.ffprobe import parse_probe_document

    loader = _loader(monkeypatch)
    snapshot = parse_probe_document(FFPROBE_DOCUMENT, probe_version="ffprobe version 7.0")
    assert snapshot is not None
    fields = snapshot.fields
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
    """A snapshot without a `frame_count_measured` value still answers the count - the kind is additive."""
    from backend.rve_backend.utils.ffprobe import VideoProbeSnapshot
    from src.ui.dialogs.queue_properties import build_queue_properties, probe_video_file

    snapshot = VideoProbeSnapshot(
        fields={"frames": 495, "duration": 20.5},
        audio=(), text=(), video_stream=None, format={}, probe_version="",
    )
    probe = probe_video_file("clip.mkv", probe=_FakeProbe(snapshot))
    job = types.SimpleNamespace(inputFile="clip.mkv", outputPath="", state=None)
    properties = build_queue_properties(job, probe=lambda _path: probe)
    rows = {
        row.label: row
        for tab in properties.tabs
        for section in tab.sections
        for row in section.rows
    }
    assert rows["Frames"].value == "495"
