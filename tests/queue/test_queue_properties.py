"""The queue's **Properties…** row and the two-tab window it opens, pinned offscreen with a fake probe.

(2026-11-24) The window has *"TWO tabs"* (Video / RVE), and the RVE tab's own facts
(queue position, timestamps, models, coefficients, the run report's numbers).

What is pinned here, with no media, no ffmpeg decode, no GPU and no window:

(a) the queue menu carries a ``queue.properties`` row whose enabled state follows the selection (and does NOT follow
    the render lock: the window is read-only whatever the queue is doing);
(b) the row applies to the FIRST selected row, and the window says which row that is - including how many other rows
    were selected with it;
(c) the two tabs exist, are toolkit ``TopTabHost`` pages, and switch;
(d) the shared ffprobe snapshot fills the Video rows, and the caption names ffprobe and its version;
(e) a field the probe did not answer is a bare em dash (never a plausible default and never a caption beside it);
(f) the RVE tab reports the queue's own record: timestamps (em dashes for an entry that never ran), models by file
    name with absent ones omitted, the coefficients, and the run report's numbers with its file name;
(g) the window is built from toolkit controls only - no stock ``QLabel``/``QTableWidget``/``QTextEdit``, no QSS;
(h) ``RenderQueue.add``/``addToStart`` record when an item entered the queue (``added_wall``/``added_mono``).

The probes are injected in (a)-(g); the probe rules are pinned on ffprobe JSON documents (parsed by the shared
`backend.rve_backend.utils.ffprobe.parse_probe_document`) and on the injectable `VideoProbe` seam.
"""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The app and the backend both live in a `src` namespace package; the suite's conftest puts the backend first. The
# app's `ProcessTab` needs the app's `src.constants`, so the app root goes first for this module (same pattern as
# `test_queue_pane.py` / `test_display_wiring.py`).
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

pytest.importorskip("PySide6")

from src.ui.tabs.ProcessTab import queue_menu_entries, queue_properties_target  # noqa: E402
from src.ui.render.RenderQueue import JobState, RenderQueue  # noqa: E402
from src.ui.dialogs import queue_properties as properties_module  # noqa: E402
from src.sidecar_paths import report_path_for_output  # noqa: E402
from backend.rve_backend.utils.ffprobe import parse_probe_document, VideoProbeSnapshot  # noqa: E402

# Leave the suite's path order as it was (the app modules are imported and bound now).
sys.path[:] = _ORIGINAL_SYS_PATH


@pytest.fixture(autouse=True)
def _application(qapp):
    """The suite's one ``QApplication``: a ``QDialog`` cannot be constructed without it (Qt aborts, it does not raise)."""
    return qapp


@pytest.fixture(autouse=True)
def _reports_dir(tmp_path, monkeypatch):
    """Run reports live in the service reports folder: point it at this test's tmp tree."""
    from src import sidecar_paths

    monkeypatch.setattr(sidecar_paths, "REPORTS_PATH", str(tmp_path / "reports"))


#: The ffprobe `-version` first line: the caption keeps only the version token.
FFPROBE_VERSION_LINE = "ffprobe version 7.0 Copyright (c) 2007-2023 the FFmpeg developers"

#: ffprobe JSON for a plain SDR mp4 (`-show_format -show_streams`), trimmed to the keys this window reads.
SDR_DOCUMENT = {
    "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "2.000000", "bit_rate": "50000"},
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "profile": "High", "width": 320, "height": 240,
         "pix_fmt": "yuv420p", "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
         "duration": "2.000000", "bit_rate": "45000"},
    ],
}

#: ffprobe JSON for a 10-bit HDR clip with audio and subtitle streams, trimmed to the keys this window reads.
HDR_DOCUMENT = {
    "format": {"format_name": "matroska,webm", "duration": "2.000000", "bit_rate": "400000"},
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "profile": "High 10", "width": 320, "height": 240,
         "pix_fmt": "yuv420p10le", "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
         "nb_frames": "50", "duration": "2.000000", "bit_rate": "350000",
         "color_range": "tv", "color_space": "bt2020nc", "color_primaries": "bt2020",
         "color_transfer": "smpte2084"},
        {"codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "bits_per_sample": 16, "duration": "2.000000", "bit_rate": "128000",
         "tags": {"language": "eng"}},
        {"codec_type": "subtitle", "codec_name": "subrip", "duration": "2.000000",
         "tags": {"language": "ru"}},
    ],
}

#: ffprobe JSON for a muxed mp4 with a video, an audio and a subtitle stream.
AV_DOCUMENT = {
    "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "5.000000", "bit_rate": "400000"},
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 640, "height": 360,
         "pix_fmt": "yuv420p", "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
         "duration": "5.000000", "color_range": "tv", "color_space": "bt709",
         "color_primaries": "bt709", "color_transfer": "bt709"},
        {"codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "duration": "5.000000", "bit_rate": "128000", "tags": {"language": "eng"}},
        {"codec_type": "subtitle", "codec_name": "mov_text", "duration": "5.000000",
         "tags": {"language": "rus"}},
    ],
}

#: ffprobe JSON for an audio-only file with cover art: no real video stream at all.
AUDIO_ONLY_DOCUMENT = {
    "format": {"format_name": "mp3", "duration": "3.000000"},
    "streams": [
        {"codec_type": "video", "codec_name": "png", "width": 300, "height": 300,
         "disposition": {"attached_pic": 1}},
        {"codec_type": "audio", "codec_name": "mp3", "channels": 2, "sample_rate": "44100",
         "duration": "3.000000"},
    ],
}


# --- fakes ------------------------------------------------------------------------------------------


class _Queue:
    """The queue API the menu and the handler read - `RenderQueue` in the app, no widget here."""

    def __init__(self, items=(), selected=(), locked: bool = False) -> None:
        self._items = list(items)
        self._selected = list(selected)
        self._locked = locked

    def selectedRows(self) -> list[int]:
        return list(self._selected)

    def getQueue(self) -> list:
        return list(self._items)

    def is_locked(self) -> bool:
        return self._locked


def _job(path: str, **overrides):
    """A queued job: only the attributes the properties window reads."""
    values = dict(
        inputFile=path,
        outputPath=str(Path(path).with_name("clip_2x.mp4")),
        modelScale=4,
        interpolateTimes=2,
        encoderCommand="-c:v libx264 -crf 18",
        upscaleModelFile="/models/realesrgan-x4plus.pth",
        upscaleModelArch="realesrgan",
        interpolateModelFile="/models/rife-4.25.pth",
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
        state=None,
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _probe(fields: dict, reasons: dict | None = None, *, audio=(), text=(), source="fake probe"):
    """A probe as the window calls it: the shipped `ProbeResult` shape, no subprocess."""
    reasons = dict(reasons or {})

    def probe(_path: str) -> "properties_module.ProbeResult":
        return properties_module.ProbeResult(
            fields=dict(fields), reasons=reasons, audio=tuple(audio), text=tuple(text), source=source
        )

    return probe


class _FakeProbe:
    """The shared probe's seam: ``snapshot()``, ``packet_count()`` and ``probe_version``, no ffprobe process."""

    def __init__(self, snapshot, *, packets=None, reason=None, probe_version=""):
        self._snapshot = snapshot
        self._packets = packets
        self.reason = reason
        self.probe_version = probe_version
        self.packet_calls = 0

    def snapshot(self):
        return self._snapshot

    def packet_count(self):
        self.packet_calls += 1
        return self._packets


def _snapshot(document, *, probe_version=FFPROBE_VERSION_LINE):
    snapshot = parse_probe_document(document, probe_version=probe_version)
    assert snapshot is not None
    return snapshot


def _probe_for(document, **kwargs):
    return _FakeProbe(_snapshot(document), **kwargs)


def _tab(properties, title: str):
    return properties.tab(title)


def _rows(tab) -> dict:
    sections = (tab,) if isinstance(tab, properties_module.PropertySection) else tab.sections
    return {row.label: row for section in sections for row in section.rows}


def _section(tab, title: str):
    return next(section for section in tab.sections if section.title == title)


def _dialog(path, *, row=0, row_count=1, selected_count=1, fields=None, reasons=None, job=None):
    fields = _MEASURED if fields is None else fields
    return properties_module.QueuePropertiesDialog(
        job if job is not None else _job(str(path)),
        row=row,
        row_count=row_count,
        selected_count=selected_count,
        probe=_probe(fields, reasons or {"color_range": "the file does not declare a colour range"}),
        blocking=False,
    )


_MEASURED = {
    "container": "mov,mp4,m4a,3gp,3g2,mj2",
    "codec": "h264",
    "width": 1920,
    "height": 1080,
    "pixel_format": "yuv420p10le",
    "chroma_subsampling": "4:2:0",
    "bit_depth": 10,
    "fps": 23.976,
    "frames": 240,
    "duration": 10.01,
    "color_space": "bt709",
    "color_primaries": "bt709",
    "color_transfer": "bt709",
}


# --- (a) the menu row ---------------------------------------------------------------------------------


def test_queue_menu_offers_properties_and_follows_the_selection():
    entries = queue_menu_entries(_Queue(items=[_job("a.mp4")], selected=[0]))
    actions = {entry.action_id: entry for entry in entries if hasattr(entry, "action_id")}
    assert "queue.properties" in actions, "the queue menu must offer a Properties row"
    assert actions["queue.properties"].text == "Properties…"
    assert actions["queue.properties"].enabled is True

    empty = queue_menu_entries(_Queue(items=[_job("a.mp4")], selected=[]))
    empty_actions = {entry.action_id: entry for entry in empty if hasattr(entry, "action_id")}
    assert empty_actions["queue.properties"].enabled is False, "no selection -> nothing to show"


def test_queue_menu_properties_stays_enabled_while_rendering():
    entries = queue_menu_entries(_Queue(items=[_job("a.mp4")], selected=[0], locked=True))
    actions = {entry.action_id: entry for entry in entries if hasattr(entry, "action_id")}
    assert actions["queue.properties"].enabled is True, "reading a job's properties is not a queue mutation"
    assert actions["queue.remove"].enabled is True, "there is no render lock: destructive rows follow the selection"


# --- (b) which row, and what the window says about it -------------------------------------------------


def test_properties_applies_to_the_first_selected_row():
    first, second, third = _job("a.mp4"), _job("b.mp4"), _job("c.mp4")
    target = queue_properties_target(_Queue(items=[first, second, third], selected=[2, 0]))
    assert target is not None
    job, row, row_count, selected_count = target
    assert job is first, "the first selected row (lowest index) is the one shown"
    assert (row, row_count, selected_count) == (0, 3, 2)


def test_properties_target_is_none_without_a_selection():
    assert queue_properties_target(_Queue(items=[_job("a.mp4")], selected=[])) is None


def test_dialog_names_the_first_selected_row_and_the_rest_of_the_selection(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 1536)
    dialog = _dialog(path, row=2, row_count=7, selected_count=3)
    text = dialog.plain_text()
    assert "Render Queue row 3 of 7" in text, "the window names the row it describes"
    assert "3 rows selected" in text and "showing row 3" in text
    assert dialog.windowTitle() == "Properties"


# --- (c) the two tabs ---------------------------------------------------------------------------------


def test_the_window_has_two_tabs_and_they_switch(tmp_path):
    from sli_ui_toolkit.widgets import TopTabHost

    dialog = _dialog(tmp_path / "clip.mp4")
    assert isinstance(dialog.tabs, TopTabHost), "the tabs are the toolkit's host, never QTabWidget"
    assert dialog.tabs.count() == 2
    assert [dialog.tabs.tabText(index) for index in range(2)] == ["Video", "RVE"]
    assert dialog.tabs.currentIndex() == 0, "the probe's output opens first"
    dialog.tabs.setCurrentIndex(1)
    assert dialog.tabs.currentIndex() == 1
    assert dialog.tabs.currentWidget() is not None


def test_each_tab_renders_its_own_document(tmp_path):
    dialog = _dialog(tmp_path / "clip.mp4")
    media, rve = dialog.documents["Video"], dialog.documents["RVE"]
    assert media is not rve
    assert "Codec" in media.text() and "h264" in media.text()
    assert "Added" in rve.text() and "Upscale model" in rve.text()
    assert "Codec" not in rve.text(), "the probe's rows live on the Video tab only"


# --- (d) the probe: one shared ffprobe snapshot, caption names ffprobe --------------------------------


def test_ffprobe_snapshot_fills_the_video_rows_and_names_the_source(tmp_path):
    probe = _probe_for(HDR_DOCUMENT, packets=49)
    result = properties_module.probe_video_file(str(tmp_path / "hdr.mkv"), probe=probe)
    assert result.source == "ffprobe 7.0"
    assert result.fields["container"] == "matroska,webm"
    assert result.fields["codec"] == "h264"
    assert (result.fields["width"], result.fields["height"]) == (320, 240)
    assert result.fields["bit_depth"] == 10
    assert result.fields["chroma_subsampling"] == "4:2:0"
    assert result.fields["fps"] == 25.0
    assert result.fields["frames"] == 50, "the container's nb_frames answers the count"
    assert result.fields["frame_count_measured"] == "nb_frames"
    assert probe.packet_calls == 0, "a declared count does not start a packet count"
    assert result.fields["duration"] == 2.0
    assert result.fields["color_space"] == "bt2020nc"
    assert result.fields["color_primaries"] == "bt2020"
    assert result.fields["color_transfer"] == "smpte2084"
    assert result.fields["color_range"] == "tv"
    assert result.audio[0]["codec"] == "aac"
    assert result.audio[0]["channels"] == 2
    assert result.audio[0]["sample_rate"] == 48000
    assert result.audio[0]["bit_depth"] == 16
    assert result.audio[0]["bit_rate"] == 128000
    assert set(result.audio[0]) <= set(properties_module.AUDIO_FIELDS), "a stream dict uses the documented keys"
    assert result.text[0]["language"] == "ru"
    assert result.text[0]["codec"] == "subrip"
    assert set(result.text[0]) <= set(properties_module.TEXT_FIELDS)

    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "hdr.mkv")), probe=lambda _path: result
    )
    assert properties.probe_caption == "probe: ffprobe 7.0"
    rows = _rows(_section(_tab(properties, "Video"), "Video"))
    assert rows["Codec"].value == "h264"
    assert rows["Resolution"].value == "320 x 240"
    assert rows["Bit depth"].value == "10 bit"
    assert rows["Chroma subsampling"].value == "4:2:0"
    assert rows["Frame rate"].value == "25 fps"
    assert rows["Frames"].value == "50 (nb_frames)"
    assert rows["Colour range"].value == "tv"


def test_ffprobe_caption_parses_the_version_from_the_first_line(tmp_path):
    snapshot = _snapshot(HDR_DOCUMENT, probe_version="")
    probe = _FakeProbe(snapshot, probe_version="")
    result = properties_module.probe_video_file(str(tmp_path / "hdr.mkv"), probe=probe)
    assert result.source == "ffprobe"
    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "hdr.mkv")), probe=lambda _path: result
    )
    assert properties.probe_caption == "probe: ffprobe"

    other = properties_module.probe_video_file(
        "clip.mkv",
        probe=_FakeProbe(
            _snapshot(HDR_DOCUMENT, probe_version="ffprobe version 7.1-static Copyright")
        ),
    )
    assert other.source == "ffprobe 7.1-static"


def _estimated_document():
    return {
        "format": {"format_name": "matroska,webm", "duration": "2.000000"},
        "streams": [{
            "codec_type": "video", "codec_name": "h264", "width": 320, "height": 240,
            "pix_fmt": "yuv420p", "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
            "duration": "2.000000",
        }],
    }


def test_frame_count_uses_the_whole_file_packet_count_when_the_snapshot_only_estimates(tmp_path):
    probe = _probe_for(_estimated_document(), packets=49)
    result = properties_module.probe_video_file(str(tmp_path / "clip.mkv"), probe=probe)
    assert result.fields["frames"] == 49
    assert result.fields["frame_count_measured"] == "packets"
    assert probe.packet_calls == 1, "an estimate asks the packet count once, whole file"

    properties = properties_module.build_queue_properties(_job("clip.mkv"), probe=lambda _path: result)
    rows = _rows(_tab(properties, "Video"))
    assert rows["Frames"].value == "49 (packets)"


@pytest.mark.parametrize("packets", [None, 0, 1])
def test_frame_count_keeps_the_estimate_when_packet_count_is_unusable(packets):
    probe = _probe_for(_estimated_document(), packets=packets)
    result = properties_module.probe_video_file("clip.mkv", probe=probe)
    assert result.fields["frames"] == 50
    assert result.fields["frame_count_measured"] == "duration_x_fps"
    assert probe.packet_calls == 1


def test_the_sdr_snapshot_fills_the_video_rows_and_names_itself(tmp_path):
    result = properties_module.probe_video_file(str(tmp_path / "sdr.mp4"), probe=_probe_for(SDR_DOCUMENT))
    assert result.source == "ffprobe 7.0"
    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "sdr.mp4")), probe=lambda _path: result
    )
    assert properties.probe_caption == "probe: ffprobe 7.0"
    rows = _rows(_tab(properties, "Video"))
    for label in ("Codec", "Resolution", "Pixel format", "Bit depth", "Frame rate", "Duration"):
        assert rows[label].value, f"{label} is answered by the ffprobe snapshot too"
    assert rows["Codec"].value == "h264"
    assert rows["Pixel format"].value == "yuv420p"
    assert rows["Bit depth"].value == "8 bit"
    assert rows["Colour range"].display_value == properties_module.EM_DASH


def test_sdr_and_hdr_snapshots_answer_the_same_video_row_labels():
    sdr = properties_module.probe_video_file("x.mp4", probe=_probe_for(SDR_DOCUMENT))
    hdr = properties_module.probe_video_file("x.mkv", probe=_probe_for(HDR_DOCUMENT))
    sdr_rows = _rows(_section(_tab(
        properties_module.build_queue_properties(_job("x.mp4"), probe=lambda _path: sdr), "Video"
    ), "Video"))
    hdr_rows = _rows(_section(_tab(
        properties_module.build_queue_properties(_job("x.mkv"), probe=lambda _path: hdr), "Video"
    ), "Video"))
    assert set(sdr_rows) == set(hdr_rows), "a row that disappears with the probe is a row nobody can compare"
    assert sdr_rows["Codec"].value and hdr_rows["Codec"].value


def test_a_field_the_probe_cannot_answer_is_an_em_dash_with_its_reason(tmp_path):
    document = {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "2.000000"},
        "streams": [{
            "codec_type": "video", "codec_name": "h264", "width": 320, "height": 240,
            "r_frame_rate": "25/1", "avg_frame_rate": "25/1", "duration": "2.000000",
        }],
    }
    result = properties_module.probe_video_file(str(tmp_path / "clip.mp4"), probe=_probe_for(document))
    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "clip.mp4")), probe=lambda _path: result
    )
    rows = _rows(_tab(properties, "Video"))
    assert rows["Pixel format"].value == "", "the file declares no pixel format"
    assert rows["Pixel format"].display_value == properties_module.EM_DASH == "—"
    assert "pixel format" in rows["Pixel format"].reason.lower()
    assert rows["Bit depth"].value == "", "no pixel format means no invented bit depth"
    assert rows["Bit depth"].display_value == "—"


def test_an_audio_only_or_cover_art_file_does_not_invent_a_bit_depth():
    snapshot = _snapshot(AUDIO_ONLY_DOCUMENT)
    assert snapshot.video_stream is None
    assert snapshot.fields["bit_depth"] is None, "no video stream means no bit depth, not 8"
    result = properties_module.probe_video_file("song.mp3", probe=_FakeProbe(snapshot))
    assert "bit_depth" not in result.fields
    properties = properties_module.build_queue_properties(_job("song.mp3"), probe=lambda _path: result)
    rows = _rows(_tab(properties, "Video"))
    assert rows["Bit depth"].display_value == properties_module.EM_DASH
    assert "bit depth" in rows["Bit depth"].reason.lower()


def test_a_snapshot_without_a_pixel_format_cannot_show_a_bit_depth():
    snapshot = VideoProbeSnapshot(
        fields={"codec": None, "width": 0, "height": 0, "pixel_format": None, "bit_depth": 8,
                "fps": 0.0, "frames": 0, "duration": 0.0, "frame_count_measured": "duration_x_fps"},
        audio=(), text=(), video_stream=None, format={}, probe_version=FFPROBE_VERSION_LINE,
    )
    result = properties_module.probe_video_file("song.mp3", probe=_FakeProbe(snapshot))
    assert "bit_depth" not in result.fields


def test_audio_and_subtitle_streams_are_reported_from_the_ffprobe_snapshot(tmp_path):
    result = properties_module.probe_video_file(str(tmp_path / "hdr.mkv"), probe=_probe_for(HDR_DOCUMENT))
    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "hdr.mkv")), probe=lambda _path: result
    )
    video = _tab(properties, "Video")
    titles = [section.title for section in video.sections]
    assert "Audio 1" in titles and "Subtitle 1" in titles
    audio = _rows(_section(video, "Audio 1"))
    assert audio["Codec"].value == "aac"
    assert audio["Channels"].value == "2"
    assert audio["Sample rate"].value == "48000 Hz"
    assert audio["Bit depth"].value == "16 bit"
    assert audio["Language"].value == "eng"
    assert audio["Bit rate"].value == "128 kb/s", "ffprobe reports bits/s; the row keeps a readable unit"
    subtitle = _rows(_section(video, "Subtitle 1"))
    assert subtitle["Language"].value == "ru"
    assert subtitle["Codec"].value == "subrip"


def test_audio_and_subtitle_streams_are_reported_for_a_muxed_file(tmp_path):
    result = properties_module.probe_video_file(str(tmp_path / "av.mp4"), probe=_probe_for(AV_DOCUMENT))
    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "av.mp4")), probe=lambda _path: result
    )
    video = _tab(properties, "Video")
    audio = _rows(_section(video, "Audio 1"))
    assert audio["Codec"].value == "aac"
    assert audio["Sample rate"].value == "48000 Hz"
    assert audio["Channels"].value == "2", "ffprobe reports the channel count"
    assert audio["Language"].value == "eng"
    assert audio["Bit rate"].value == "128 kb/s"
    subtitle = _rows(_section(video, "Subtitle 1"))
    assert subtitle["Codec"].value == "mov_text"
    assert subtitle["Language"].value == "rus"


def test_a_file_with_no_audio_says_so_instead_of_omitting_the_group(tmp_path):
    properties = properties_module.build_queue_properties(
        _job(str(tmp_path / "clip.mp4")), probe=_probe(_MEASURED)
    )
    video = _tab(properties, "Video")
    audio = _section(video, "Audio")
    assert audio.rows[0].display_value == properties_module.EM_DASH
    assert "no audio stream" in audio.rows[0].reason


# --- (e) rows come from the probe, missing fields are em dashes ---------------------------------------


def test_rows_are_filled_from_the_probe_value_for_value(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 1536)

    properties = properties_module.build_queue_properties(
        _job(str(path)), row=0, row_count=1, selected_count=1, probe=_probe(_MEASURED)
    )
    rows = _rows(_tab(properties, "Video"))

    assert [section.title for section in _tab(properties, "Video").sections] == [
        "File", "Video", "Audio", "Subtitles"
    ]
    assert rows["Container"].value == "mov,mp4,m4a,3gp,3g2,mj2"
    assert rows["Codec"].value == "h264"
    assert rows["Resolution"].value == "1920 x 1080"
    assert rows["Pixel format"].value == "yuv420p10le"
    assert rows["Chroma subsampling"].value == "4:2:0"
    assert rows["Bit depth"].value == "10 bit"
    assert rows["Frame rate"].value == "23.976 fps"
    assert rows["Frames"].value == "240"
    assert rows["Duration"].value == "00:00:10.010"
    assert rows["Colour space"].value == "bt709"
    assert rows["Colour primaries"].value == "bt709"
    assert rows["Transfer"].value == "bt709"


def test_a_field_the_probe_could_not_answer_is_an_em_dash_with_its_reason(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 1536)
    properties = properties_module.build_queue_properties(
        _job(str(path)),
        row=0,
        row_count=1,
        selected_count=1,
        probe=_probe(_MEASURED, {"color_range": "the file does not declare a colour range"}),
    )
    rows = _rows(_tab(properties, "Video"))
    assert rows["Colour range"].value == "", "a missing measurement is not a value"
    assert rows["Colour range"].display_value == properties_module.EM_DASH == "—"
    assert rows["Colour range"].reason == "the file does not declare a colour range"


def test_a_missing_value_paints_and_copies_only_the_em_dash(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 1536)
    reason = "the file does not declare a colour range"
    properties = properties_module.build_queue_properties(
        _job(str(path)), probe=_probe(_MEASURED, {"color_range": reason})
    )
    label_cell, value_cell = properties_module._row_cells(
        _rows(_tab(properties, "Video"))["Colour range"]
    )
    assert [span.text for span in value_cell] == [properties_module.EM_DASH], "no caption beside the dash"
    text = properties.as_plain_text()
    assert "Colour range: —" in text
    assert reason not in text, "Copy all carries the value, not the probe's prose"


def test_the_handler_builds_the_window_from_the_first_selected_row(tmp_path, monkeypatch):
    from src.ui.tabs import ProcessTab as process_tab_module

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    first, second = _job(str(path)), _job(str(tmp_path / "other.mp4"))
    opened = []

    class _FakeDialog:
        def __init__(self, job, **kwargs):
            opened.append((job, kwargs))

        def exec(self):
            opened.append("exec")

    monkeypatch.setattr(process_tab_module, "QueuePropertiesDialog", _FakeDialog)
    tab = object.__new__(process_tab_module.ProcessTab)
    tab.parent = types.SimpleNamespace(renderQueue=_Queue(items=[first, second], selected=[1, 0]))

    tab.openQueueProperties()

    job, kwargs = opened[0]
    assert job is first, "the lowest selected index is the row described"
    assert (kwargs["row"], kwargs["row_count"], kwargs["selected_count"]) == (0, 2, 2)
    assert kwargs["blocking"] is False and opened[-1] == "exec", "the handler owns the blocking call"


def test_the_document_carries_the_same_values_the_model_has(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    dialog = _dialog(path)
    rendered = dialog.document.text()
    assert "Video" in rendered
    assert "1920 x 1080" in rendered
    assert "—" in rendered


def test_both_property_tabs_enable_the_scroll_edge_fade(tmp_path):
    """The Properties window is a separate top-level, so it must enable the fade its scroll areas carry."""
    from sli_ui_toolkit.widgets import OverlayScrollArea

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    dialog = _dialog(path)
    areas = dialog.findChildren(OverlayScrollArea)
    assert len(areas) == len(dialog.properties.tabs) == 2
    assert all(area.edge_fade_enabled() for area in areas)


def test_a_file_that_is_not_there_still_opens_with_em_dashes(tmp_path):
    missing = tmp_path / "gone.mp4"
    properties = properties_module.build_queue_properties(
        _job(str(missing)), row=0, row_count=1, selected_count=1, probe=_probe({})
    )
    media_rows = _rows(_tab(properties, "Video"))
    assert media_rows["Codec"].display_value == "—"
    assert media_rows["Codec"].reason, "a missing value always says why"
    rve_rows = _rows(_tab(properties, "RVE"))
    assert rve_rows["Input size"].display_value == "—"
    assert "gone.mp4" in rve_rows["Input size"].reason


# --- (f) the RVE tab: the app's own facts -------------------------------------------------------------


def _ran_state(*, added=1_766_000_000.0, started=1_766_000_010.0, finished=1_766_000_022.5):
    return JobState(
        status="done",
        progress=1.0,
        added_mono=100.0,
        added_wall=added,
        started_mono=110.0,
        started_wall=started,
        finished_mono=122.5,
        finished_wall=finished,
        source_seconds=10.01,
    )


def _wall(timestamp: float) -> str:
    return datetime.fromtimestamp(float(timestamp)).strftime("%Y-%m-%d %H:%M:%S")


def test_the_rve_tab_reports_the_queue_position_and_the_timestamps_of_an_entry_that_ran(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    job = _job(str(path), state=_ran_state())
    properties = properties_module.build_queue_properties(job, row=2, row_count=7, probe=_probe(_MEASURED))
    rve = _tab(properties, "RVE")
    rows = _rows(rve)

    assert rows["Position"].value == "3 of 7", "1-based, and 'n of m'"
    assert rows["Added"].value == _wall(1_766_000_000.0)
    assert rows["Started"].value == _wall(1_766_000_010.0)
    assert rows["Finished"].value == _wall(1_766_000_022.5)
    assert rows["Render duration"].value == "00:00:12.500"
    assert rows["Frames rendered"].value == "240", "a finished job rendered its input's frames"
    assert rows["Per-frame cost"].display_value == "—", "no report beside the output -> not measured"
    assert "report" in rows["Per-frame cost"].reason


def test_an_entry_that_never_ran_reads_em_dashes_not_zeros(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    job = _job(str(path), state=JobState(status="pending", added_mono=100.0, added_wall=1_766_000_000.0))
    properties = properties_module.build_queue_properties(job, probe=_probe(_MEASURED))
    rows = _rows(_tab(properties, "RVE"))

    assert rows["Added"].value == _wall(1_766_000_000.0), "entering the queue is a fact even for a pending item"
    for label in ("Started", "Finished", "Render duration", "Frames rendered", "Per-frame cost"):
        assert rows[label].value == "", f"{label} is not a zero"
        assert rows[label].display_value == "—"
        assert rows[label].reason, f"{label} says why it is empty"


def test_models_are_listed_by_file_name_and_absent_ones_are_omitted(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    job = _job(str(path), deblurModelFile="/models/deblur-v2.pth")
    rows = _rows(_tab(properties_module.build_queue_properties(job, probe=_probe(_MEASURED)), "RVE"))

    assert rows["Upscale model"].value == "realesrgan-x4plus.pth", "the file NAME, not the path"
    assert rows["Upscale model arch"].value == "realesrgan"
    assert rows["Interpolation model"].value == "rife-4.25.pth"
    assert rows["Deblur model"].value == "deblur-v2.pth"
    for label in ("Denoise model", "Decompress model", "Scene-change model"):
        assert label not in rows, "a model this job does not carry is omitted, not invented"


def test_the_coefficients_are_the_entry_s_own_numbers(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    job = _job(
        str(path),
        overrideUpscaleScale=2,
        startTime=1.5,
        endTime=8.25,
        denoiseModelFile="/models/denoise.pth",
    )
    rows = _rows(_tab(properties_module.build_queue_properties(job, probe=_probe(_MEASURED)), "RVE"))

    assert rows["Scale"].value == "×4"
    assert rows["Override upscale scale"].value == "×2", "only shown because it differs from the model scale"
    assert rows["Interpolate times"].value == "×2"
    assert rows["Ensemble"].value == "No", "booleans read Yes/No"
    assert rows["Dynamic scale optical flow"].value == "Yes", "the source spells it `dyanmicScaleOpticalFlow`"
    assert rows["Slow motion mode"].value == "No"
    assert rows["Benchmark mode"].value == "No"
    assert rows["Tiling"].value == "Yes"
    assert rows["Tile size"].value == "256 px"
    assert rows["Backend"].value == "tensorrt"
    assert rows["HDR mode"].value == "No"
    assert rows["Segment start"].value == "00:00:01.500"
    assert rows["Segment end"].value == "00:00:08.250"
    assert rows["Encoder"].value == "-c:v libx264 -crf 18"


def test_an_override_equal_to_the_model_scale_is_not_repeated(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    job = _job(str(path), overrideUpscaleScale=4)
    rows = _rows(_tab(properties_module.build_queue_properties(job, probe=_probe(_MEASURED)), "RVE"))
    assert "Override upscale scale" not in rows


def test_the_run_report_rows_are_labelled_with_the_report_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    output = tmp_path / "clip_2x.mp4"
    report_path = Path(report_path_for_output(str(output)))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "provenance": {"commit": "abc123"},
        "run": {"input": str(path), "output": str(output), "frames": 240},
        "settings": {
            "temporal_reuse_threshold_effective": 3.5,
            "temporal_reuse_max_chain": 2,
            "temporal_reuse_statistic": "median",
            "quality_preset": "best",
            "int8_fit": "fp16",
        },
        "phases_ms_per_frame": {"gate": 0.4, "up_wall": 31.2, "pack": 3.0, "read": 0.5, "frame": 35.1},
    }))
    job = _job(str(path), outputPath=str(output), state=_ran_state())
    properties = properties_module.build_queue_properties(job, probe=_probe(_MEASURED))
    rve = _tab(properties, "RVE")
    rows = _rows(rve)

    assert rows["Per-frame cost"].value == "35.1 ms/frame"
    assert rows["Run report"].value == str(report_path)
    assert report_path.name in _section(rve, f"From the run report — {report_path.name}").title
    report_rows = _rows(_section(rve, f"From the run report — {report_path.name}"))
    assert report_rows["Temporal reuse threshold"].value == "3.5"
    assert report_rows["Max chain"].value == "2"
    assert report_rows["Statistic"].value == "median"
    assert report_rows["Quality preset"].value == "best"
    assert report_rows["int8 fit"].value == "fp16"
    # The per-phase averages are no longer a row: they became the speed chart's tooltip (the curve replaces the row),
    # and this report predates `fps_series`, so the section says the curve is missing instead of drawing one.
    assert "Phases (ms/frame)" not in report_rows
    assert report_rows["Processing speed"].value == ""
    assert report_rows["Processing speed"].display_value == properties_module.EM_DASH
    assert "speed series" in report_rows["Processing speed"].reason


def test_without_a_report_the_report_rows_are_em_dashes_with_the_reason(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    job = _job(str(path), state=_ran_state())
    properties = properties_module.build_queue_properties(job, probe=_probe(_MEASURED))
    rve = _tab(properties, "RVE")
    report_section = _section(rve, "From the run report")
    assert Path(report_path_for_output(job.outputPath)).name in report_section.rows[0].reason
    for row in report_section.rows:
        assert row.value == ""
        assert row.display_value == "—"
        assert row.reason, "every empty report row says why"


def test_the_rve_tab_reports_the_input_and_output_paths_and_the_size(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 1536)
    properties = properties_module.build_queue_properties(_job(str(path)), probe=_probe(_MEASURED))
    rows = _rows(_tab(properties, "RVE"))
    assert rows["Input path"].value == str(path)
    assert rows["Input size"].value == "1.5 KB"
    assert rows["Output path"].value == str(path.with_name("clip_2x.mp4"))


# --- (h) the queue records when an item arrived --------------------------------------------------------


class _ListWidget:
    """The two list calls `RenderQueue` makes, no widget."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def addItem(self, value) -> None:
        self.items.append(str(value))

    def insertItem(self, index, value) -> None:
        self.items.insert(index, str(value))

    def clear(self) -> None:
        self.items.clear()


def test_render_queue_add_records_when_the_item_entered_the_queue():
    queue = RenderQueue(_ListWidget())
    job = _job("a.mp4")
    queue.add(job)
    assert job.state.added_wall is not None and job.state.added_mono is not None
    assert job.state.added_wall == pytest.approx(datetime.now().timestamp(), abs=5)


def test_render_queue_add_to_start_records_the_same_timestamp():
    queue = RenderQueue(_ListWidget())
    job = _job("a.mp4")
    queue.addToStart(job)
    assert job.state is not None, "an item inserted at the top needs a state record too"
    assert job.state.added_wall is not None
    assert job.state.started_wall is None and job.state.finished_wall is None


def test_the_queue_does_not_rewrite_an_arrival_it_already_recorded():
    queue = RenderQueue(_ListWidget())
    job = _job("a.mp4", state=JobState(added_wall=1_766_000_000.0, added_mono=1.0))
    queue.add(job)
    assert job.state.added_wall == 1_766_000_000.0


# --- (g) toolkit controls only -----------------------------------------------------------------------


def test_the_window_is_built_from_toolkit_controls_only(tmp_path):
    toolkit = pytest.importorskip("sli_ui_toolkit")
    from PySide6.QtWidgets import (
        QGroupBox,
        QLabel,
        QPlainTextEdit,
        QPushButton,
        QScrollArea,
        QTableWidget,
        QTabWidget,
        QTextEdit,
        QTreeWidget,
        QWidget,
    )

    dialog = _dialog(tmp_path / "clip.mp4")
    assert dialog.styleSheet() == "", "no QSS: a custom-painted toolkit widget ignores it anyway"

    children = dialog.findChildren(QWidget)
    banned = (QLabel, QPushButton, QTableWidget, QTreeWidget, QTextEdit, QPlainTextEdit, QGroupBox, QScrollArea,
              QTabWidget)
    # A toolkit widget may legitimately subclass a stock one (`OverlayScrollArea` is a `QScrollArea`) - the rule is
    # "nothing the app did not paint itself", so the class's own module decides.
    stock = [
        type(child).__name__
        for child in children
        if isinstance(child, banned) and not type(child).__module__.startswith("sli_ui_toolkit")
    ]
    assert stock == [], "every widget in the window is a toolkit widget"
    assert not dialog.findChildren(QTabWidget), "the tabs are TopTabHost, never QTabWidget"

    widgets = toolkit.widgets
    assert dialog.findChildren(widgets.Text), "the rows render on the toolkit's painted Text"
    assert dialog.findChildren(widgets.Button), "the actions are toolkit Buttons"
    assert dialog.findChildren(widgets.OverlayScrollArea), "each document scrolls on the toolkit's scroll area"
    assert dialog.findChildren(widgets.TopTabHost), "the two tabs are the toolkit host"


# --- the probe's own rules: ffprobe snapshots and fail-open behavior ----------------------------------


def test_ffprobe_snapshot_reports_fields_verbatim_and_absent_ones_stay_absent():
    result = properties_module.probe_video_file("sdr.mp4", probe=_probe_for(SDR_DOCUMENT))
    assert result.fields["container"] == "mov,mp4,m4a,3gp,3g2,mj2"
    assert result.fields["codec"] == "h264"
    assert (result.fields["width"], result.fields["height"]) == (320, 240)
    assert result.fields["pixel_format"] == "yuv420p"
    assert result.fields["bit_depth"] == 8
    assert result.fields["fps"] == 25.0
    assert result.fields["duration"] == 2.0
    assert "color_range" not in result.fields, "absent in the document: no invented default"
    assert "color_primaries" not in result.fields


def test_ffprobe_snapshot_drops_unknown_colour_placeholders():
    document = {
        "format": {"format_name": "matroska", "duration": "1.0"},
        "streams": [{
            "codec_type": "video", "codec_name": "h264", "width": 64, "height": 64,
            "pix_fmt": "yuv420p", "r_frame_rate": "25/1", "color_space": "bt2020nc",
            "color_primaries": "unknown", "color_transfer": "unknown", "color_range": "limited",
        }],
    }
    result = properties_module.probe_video_file("hdr.mkv", probe=_probe_for(document))
    assert result.fields["color_space"] == "bt2020nc"
    assert result.fields["color_range"] == "tv"
    assert "color_primaries" not in result.fields
    assert "color_transfer" not in result.fields


def test_probe_without_ffprobe_fails_open_with_em_dashes_and_a_reason(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 10)
    import backend.rve_backend.utils.ffprobe as ffprobe_module

    monkeypatch.setattr(ffprobe_module, "resolve_ffprobe", lambda *_args, **_kwargs: None)
    result = properties_module.probe_video_file(str(path))
    assert result.fields == {}
    assert result.source == ""
    assert "ffprobe" in result.error.lower()
    assert "ffprobe" in result.reasons["codec"].lower()

    properties = properties_module.build_queue_properties(_job(str(path)), probe=lambda _path: result)
    assert properties.probe_caption == "probe: no probe answered"
    rows = _rows(_tab(properties, "Video"))
    assert rows["Codec"].display_value == properties_module.EM_DASH == "—"
    assert "ffprobe" in rows["Codec"].reason.lower()
    assert rows["Resolution"].display_value == "—"
    assert "ffprobe" in rows["Resolution"].reason.lower()


def test_probe_without_a_reason_still_names_ffprobe():
    result = properties_module.probe_video_file("clip.mp4", probe=_FakeProbe(None))
    assert result.fields == {}
    assert "ffprobe" in result.error.lower()
    assert result.source == ""


def test_probe_uses_the_shared_video_probe_with_the_given_paths(monkeypatch):
    calls = []

    class _CapturingProbe:
        def __init__(self, path, *, ffprobe_path=None, ffmpeg_path=None):
            calls.append((path, ffprobe_path, ffmpeg_path))
            self.reason = "ffprobe is not available"
            self.probe_version = ""

        def snapshot(self):
            return None

    monkeypatch.setattr(properties_module, "VideoProbe", _CapturingProbe)
    result = properties_module.probe_video_file(
        "/videos/clip.mp4", ffprobe_path="/bin/ffprobe", ffmpeg_path="/bin/ffmpeg"
    )
    assert calls == [("/videos/clip.mp4", "/bin/ffprobe", "/bin/ffmpeg")]
    assert result.fields == {}
    assert result.error == "ffprobe is not available"


def test_probe_resolves_bundled_default_paths_from_constants(monkeypatch):
    from src import constants as app_constants

    monkeypatch.setattr(app_constants, "FFPROBE_PATH", "/app/bin/ffprobe")
    monkeypatch.setattr(app_constants, "FFMPEG_PATH", "/app/bin/ffmpeg")
    calls = []

    class _CapturingProbe:
        def __init__(self, path, *, ffprobe_path=None, ffmpeg_path=None):
            calls.append((path, ffprobe_path, ffmpeg_path))
            self.reason = "ffprobe is not available"
            self.probe_version = ""

        def snapshot(self):
            return None

    monkeypatch.setattr(properties_module, "VideoProbe", _CapturingProbe)
    result = properties_module.probe_video_file("/videos/clip.mp4")
    assert calls == [("/videos/clip.mp4", "/app/bin/ffprobe", "/app/bin/ffmpeg")]
    assert result.fields == {}
    assert result.error == "ffprobe is not available"


def test_the_dialog_tabs_use_the_main_windows_strip_style(tmp_path):
    """The user asked for the main window's tabs, not the toolkit default.

    `src/ui/widgets/tab_strip.py` exists because the process and settings strips drifted into two looks; a dialog that
    builds its host without `tab_style()`/`TabButtonFactory` is the third look. The default host builds `TopTabButton`;
    the shared factory hands it a plain toolkit `Button` and a flat, borderless style with a gap under the strip.
    """
    dialog = _dialog(tmp_path / "clip.mp4")
    try:
        host = dialog.tabs
        style = host.tab_bar._style
        assert style.flat is True, "the strip must be the flat button strip the pages use"
        assert style.border is False, "the main window's strip has no folder outline"
        assert style.gap == 8, f"the gap under the strip is the shared 8 px, got {style.gap}"
        # `TabItem` carries text/data only (the bar's own docstring says so); the built button lives in the bar's tab
        # list, which is exactly where `TabButtonFactory` records what it built.
        button = host.tab_bar._tabs[0].button
        assert type(button).__name__ == "Button", (
            f"a host-built tab is a toolkit Button; the default host would build {type(button).__name__}")
    finally:
        dialog.close()
