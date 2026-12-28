"""One ffprobe source for metadata, frame counts, packet counts and PTS gaps.

Pure parser/normaliser tests run without any media binary. Tests that need a real ffmpeg/ffprobe
generate a tiny clip with lavfi and skip when the binaries are absent; no network is used.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import shutil

import pytest

from backend.rve_backend.utils import MediaCount as mc
from backend.rve_backend.utils import ffprobe as fp
from backend.rve_backend.utils.video_info import FFMpegInfoWrapper, OpenCVInfo, print_video_info

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_binaries = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="no ffmpeg/ffprobe on PATH")


METADATA_DOCUMENT = {
    "format": {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration": "20.500000",
        "bit_rate": "4000000",
    },
    "streams": [
        {
            "codec_type": "audio",
            "codec_name": "aac",
            "channels": 2,
            "sample_rate": "48000",
            "bits_per_sample": 16,
            "duration": "20.500000",
            "bit_rate": "192000",
            "tags": {"language": "eng"},
        },
        {
            "codec_type": "video",
            "codec_name": "hevc",
            "width": 1920,
            "height": 1080,
            "pix_fmt": "yuv420p10le",
            "r_frame_rate": "24000/1001",
            "avg_frame_rate": "24000/1001",
            "nb_frames": "495",
            "duration": "20.500000",
            "bit_rate": "3800000",
            "color_range": "tv",
            "color_space": "bt2020nc",
            "color_primaries": "bt2020",
            "color_transfer": "smpte2084",
        },
        {
            "codec_type": "subtitle",
            "codec_name": "subrip",
            "duration": "20.400000",
            "bit_rate": "500",
            "tags": {"language": "eng"},
        },
    ],
}


def _fake_probe_with_snapshot(monkeypatch, document, calls=None):
    calls = calls if calls is not None else []
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: "/fake/ffprobe")

    def runner(command, timeout):
        calls.append((list(command), timeout))
        if "-version" in command:
            return 0, "ffprobe version 7.0-test Copyright (c) test\n", ""
        return 0, json.dumps(document), ""

    monkeypatch.setattr(fp, "_run_command", runner)
    return fp.VideoProbe("/fake/clip.mp4")


# --- metadata / JSON / colour / rational fps / audio+text ---------------------------------------

def test_snapshot_parses_metadata_colour_fps_rational_and_stream_tables(monkeypatch):
    calls = []
    probe = _fake_probe_with_snapshot(monkeypatch, METADATA_DOCUMENT, calls)
    snapshot = probe.snapshot()
    assert snapshot is not None
    fields = snapshot.fields

    assert fields["container"] == "mov,mp4,m4a,3gp,3g2,mj2"
    assert fields["codec"] == "hevc"
    assert (fields["width"], fields["height"]) == (1920, 1080)
    assert fields["pixel_format"] == "yuv420p10le"
    assert fields["chroma_subsampling"] == "4:2:0"
    assert fields["chroma_location"] is None
    assert fields["bit_depth"] == 10
    assert fields["fps_rational"] == (24000, 1001)
    assert fields["fps"] == pytest.approx(24000 / 1001)
    assert fields["duration"] == pytest.approx(20.5)
    assert fields["duration_measured"] == "container"
    assert fields["frames"] == 495
    assert fields["frame_count_measured"] == "nb_frames"
    assert fields["bitrate"] == 3800
    assert (fields["color_space"], fields["color_primaries"], fields["color_transfer"],
            fields["color_range"]) == ("bt2020nc", "bt2020", "smpte2084", "tv")
    assert fields["is_hdr"] is True

    assert snapshot.audio == ({
        "codec": "aac", "channels": 2, "sample_rate": 48000, "bit_depth": 16,
        "language": "eng", "duration": 20.5, "bit_rate": 192000,
    },)
    assert snapshot.text == ({
        "codec": "subrip", "language": "eng", "duration": 20.4, "bit_rate": 500,
    },)
    assert snapshot.video_stream["codec_name"] == "hevc"
    assert snapshot.format["format_name"] == "mov,mp4,m4a,3gp,3g2,mj2"
    assert snapshot.probe_version.startswith("ffprobe version 7.0-test")

    metadata_calls = [command for command, _timeout in calls if "-show_format" in command]
    assert metadata_calls == [[
        "/fake/ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "/fake/clip.mp4",
    ]]
    assert probe.snapshot() is snapshot
    assert len([command for command, _timeout in calls if "-show_format" in command]) == 1, (
        "snapshot is one cached ffprobe read"
    )


def test_stream_selection_skips_audio_and_cover_art_and_prefers_positive_geometry():
    document = {
        "format": {"format_name": "matroska,webm", "duration": "5.0"},
        "streams": [
            {"codec_type": "audio", "codec_name": "opus", "channels": 2},
            {"codec_type": "video", "codec_name": "mjpeg", "width": 600, "height": 600,
             "pix_fmt": "yuvj420p", "disposition": {"attached_pic": 1}},
            {"codec_type": "video", "codec_name": "vp9", "width": 0, "height": 0, "pix_fmt": "yuv420p"},
            {"codec_type": "video", "codec_name": "hevc", "width": 1920, "height": 1080,
             "pix_fmt": "yuv420p10le", "r_frame_rate": "25/1"},
        ],
    }
    snapshot = fp.parse_probe_document(document, probe_version="test")
    assert snapshot is not None
    assert snapshot.video_stream["codec_name"] == "hevc"
    assert snapshot.fields["codec"] == "hevc"
    assert (snapshot.fields["width"], snapshot.fields["height"]) == (1920, 1080)


def test_only_a_cover_art_video_stream_answers_no_video_metadata():
    document = {
        "format": {"format_name": "mp3", "duration": "3.0"},
        "streams": [
            {"codec_type": "video", "codec_name": "png", "width": 300, "height": 300,
             "disposition": {"attached_pic": 1}},
            {"codec_type": "audio", "codec_name": "mp3", "channels": 2},
        ],
    }
    snapshot = fp.parse_probe_document(document, probe_version="test")
    assert snapshot is not None
    assert snapshot.video_stream is None
    assert snapshot.fields["codec"] is None
    assert (snapshot.fields["width"], snapshot.fields["height"]) == (0, 0)
    assert snapshot.fields["fps"] == 0.0
    assert snapshot.fields["fps_rational"] is None


def test_fps_rational_falls_back_to_avg_frame_rate_float_without_inventing_a_ratio():
    assert fp.parse_stream_rate({"r_frame_rate": "24000/1001"}) == ((24000, 1001), 24000 / 1001)
    assert fp.parse_stream_rate({"r_frame_rate": "0/0", "avg_frame_rate": "25/1"}) == ((25, 1), 25.0)
    assert fp.parse_stream_rate({"r_frame_rate": "0/0", "avg_frame_rate": "23.98"}) == (None, 23.98)
    assert fp.parse_stream_rate({"r_frame_rate": "-25/1"}) == (None, 0.0)


def test_colour_placeholders_are_dropped_and_range_aliases_normalise():
    for placeholder in ("unknown", "unspecified", "reserved", "reserved0", "", None):
        document = {
            "format": {"format_name": "matroska"},
            "streams": [{
                "codec_type": "video", "codec_name": "h264", "width": 64, "height": 64,
                "pix_fmt": "yuv420p", "color_space": placeholder,
                "color_primaries": placeholder, "color_transfer": placeholder,
                "color_range": placeholder,
            }],
        }
        snapshot = fp.parse_probe_document(document)
        assert snapshot is not None
        fields = snapshot.fields
        assert (fields["color_space"], fields["color_primaries"], fields["color_transfer"],
                fields["color_range"]) == (None, None, None, None)
        assert fields["is_hdr"] is False
    assert fp.normalize_color_range("limited") == "tv"
    assert fp.normalize_color_range("full") == "pc"
    assert fp.normalize_color_range("pc") == "pc"


def test_duration_falls_back_to_stream_duration_and_format_bitrate_when_stream_has_none():
    document = {
        "format": {"format_name": "matroska", "bit_rate": "1500000"},
        "streams": [{
            "codec_type": "video", "codec_name": "vp9", "width": 320, "height": 240,
            "pix_fmt": "yuv420p", "duration": "3.250000", "r_frame_rate": "10/1",
        }],
    }
    snapshot = fp.parse_probe_document(document)
    assert snapshot is not None
    assert snapshot.fields["duration"] == pytest.approx(3.25)
    assert snapshot.fields["duration_measured"] == "stream"
    assert snapshot.fields["bitrate"] == 1500


# --- fail-open ------------------------------------------------------------------------------------

def test_malformed_documents_and_malformed_json_fail_open(monkeypatch):
    assert fp.parse_probe_document(None) is None
    assert fp.parse_probe_document("not a mapping") is None
    assert fp.parse_probe_document({}) is None
    assert fp.parse_probe_document({"streams": "not a list"}) is None

    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: "/fake/ffprobe")
    monkeypatch.setattr(fp, "_run_command", lambda command, timeout: (0, "{not json", ""))
    probe = fp.VideoProbe("/fake/clip.mp4")
    assert probe.snapshot() is None
    assert "invalid ffprobe JSON" in (probe.reason or "")
    assert probe.declared_frame_count() is None


def test_missing_ffprobe_is_fail_open_for_snapshot_count_and_gaps(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: None)
    missing = str(tmp_path / "missing.mkv")
    probe = fp.VideoProbe(missing)
    assert probe.ffprobe_path is None
    assert probe.snapshot() is None
    assert probe.declared_frame_count() is None
    assert probe.has_pts_gaps() is None
    assert probe.packet_count() is None


def test_ffprobe_version_and_resolve_priority(tmp_path, monkeypatch):
    monkeypatch.setattr(fp.shutil, "which", lambda name: None)
    assert fp.resolve_ffprobe(None, ffmpeg_path=None) is None
    assert fp.ffprobe_version(None) == ""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ffmpeg = bin_dir / "ffmpeg"
    ffprobe = bin_dir / "ffprobe"
    explicit = bin_dir / "custom-probe"
    for path in (ffmpeg, ffprobe, explicit):
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    assert fp.resolve_ffprobe(None, ffmpeg_path=str(ffmpeg)) == str(ffprobe)
    assert fp.resolve_ffprobe(str(explicit), ffmpeg_path=str(ffmpeg)) == str(explicit)
    assert fp.resolve_ffprobe(str(bin_dir / "missing"), ffmpeg_path=str(ffmpeg)) == str(ffprobe)

    ffmpeg_exe = bin_dir / "ffmpeg.exe"
    ffprobe_exe = bin_dir / "ffprobe.exe"
    for path in (ffmpeg_exe, ffprobe_exe):
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    assert fp.resolve_ffprobe(None, ffmpeg_path=str(ffmpeg_exe)) == str(ffprobe_exe)


# --- pixel depth / chroma ------------------------------------------------------------------------

@pytest.mark.parametrize("pix_fmt, depth, chroma", [
    ("yuv420p", 8, "4:2:0"),
    ("yuv420p10le", 10, "4:2:0"),
    ("p010le", 10, "4:2:0"),
    ("nv12", 8, "4:2:0"),
    ("yuv422p10le", 10, "4:2:2"),
    ("uyvy422", 8, "4:2:2"),
    ("yuv444p12le", 12, "4:4:4"),
    ("rgb48le", 16, "4:4:4"),
    ("gbrp", 8, "4:4:4"),
    ("gray10le", 10, "4:0:0"),
])
def test_pixel_depth_and_chroma_are_derived_from_the_pixel_format(pix_fmt, depth, chroma):
    document = {
        "format": {"format_name": "matroska"},
        "streams": [{"codec_type": "video", "codec_name": "ffv1", "width": 64, "height": 64,
                     "pix_fmt": pix_fmt}],
    }
    snapshot = fp.parse_probe_document(document)
    assert snapshot is not None
    assert snapshot.fields["bit_depth"] == depth
    assert snapshot.fields["chroma_subsampling"] == chroma
    assert fp.chroma_subsampling_from_pix_fmt(pix_fmt) == chroma


def test_undeterminable_chroma_is_omitted_and_unknown_depth_is_eight():
    assert fp.chroma_subsampling_from_pix_fmt("yuv410p") is None
    assert fp.chroma_subsampling_from_pix_fmt("") is None
    assert fp.chroma_subsampling_from_pix_fmt(None) is None
    document = {
        "format": {"format_name": "matroska"},
        "streams": [{"codec_type": "video", "codec_name": "x", "width": 64, "height": 64,
                     "pix_fmt": "yuv410p"}],
    }
    snapshot = fp.parse_probe_document(document)
    assert snapshot is not None
    assert snapshot.fields["chroma_subsampling"] is None
    assert snapshot.fields["bit_depth"] == 8


def test_chroma_location_is_parsed_normalised_and_next_to_chroma_subsampling():
    document = {
        "format": {"format_name": "matroska"},
        "streams": [{
            "codec_type": "video", "codec_name": "h264", "width": 64, "height": 64,
            "pix_fmt": "yuv420p", "chroma_location": "  LEFT ",
        }],
    }
    snapshot = fp.parse_probe_document(document)
    assert snapshot is not None
    assert snapshot.fields["chroma_location"] == "left"
    assert snapshot.fields["chroma_subsampling"] == "4:2:0"
    keys = list(snapshot.fields)
    assert keys.index("chroma_location") == keys.index("chroma_subsampling") + 1
    assert fp.normalize_chroma_location("  LEFT ") == "left"
    assert fp.normalize_chroma_location("center") == "center"
    assert fp.normalize_chroma_location("topleft") == "topleft"

    for placeholder in ("unknown", "unspecified", "reserved", "reserved0", "", None, "  "):
        doc = {
            "format": {"format_name": "matroska"},
            "streams": [{
                "codec_type": "video", "codec_name": "h264", "width": 64, "height": 64,
                "pix_fmt": "yuv420p", "chroma_location": placeholder,
            }],
        }
        parsed = fp.parse_probe_document(doc)
        assert parsed is not None
        assert parsed.fields["chroma_location"] is None, placeholder
        assert fp.normalize_chroma_location(placeholder) is None, placeholder

    missing = {
        "format": {"format_name": "matroska"},
        "streams": [{"codec_type": "video", "codec_name": "h264", "width": 64, "height": 64,
                     "pix_fmt": "yuv420p"}],
    }
    assert fp.parse_probe_document(missing).fields["chroma_location"] is None


# --- frame-count precedence with injection --------------------------------------------------------

def test_frame_count_precedence_declaration_then_packets_then_duration_x_fps():
    asked = []

    def packets(*_args):
        asked.append("packets")
        return 493

    fact = mc.source_frame_count(
        "ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
        declared_reader=lambda *_a: 495, packet_reader=packets,
    )
    assert (int(fact), fact.measured) == (495, mc.MEASURED_NB_FRAMES)
    assert asked == [], "a declaration answers the read; the demux pass is not a second opinion"

    for declared in (None, 0, 1, -1):
        fact = mc.source_frame_count(
            "ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
            declared_reader=lambda *_a, d=declared: d,
            packet_reader=lambda *_a: 493,
        )
        assert (int(fact), fact.measured) == (493, mc.MEASURED_PACKETS), declared

    fact = mc.source_frame_count(
        "ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
        declared_reader=lambda *_a: None, packet_reader=lambda *_a: None,
    )
    assert (int(fact), fact.measured) == (492, mc.MEASURED_DURATION_X_FPS)


def test_bounded_segment_uses_the_estimate_and_never_asks_the_readers():
    asked = []

    def reader(name, value):
        def _read(*_args):
            asked.append(name)
            return value
        return _read

    fact = mc.source_frame_count(
        "ffmpeg", "clip.mp4", start_time=5.0, end_time=10.0, duration=5.0, fps=24.0,
        declared_reader=reader("declared", 495), packet_reader=reader("packets", 493),
    )
    assert (int(fact), fact.measured) == (120, mc.MEASURED_DURATION_X_FPS)
    assert asked == []


def test_snapshot_frames_use_declaration_else_slots_estimate():
    no_declared = {
        "format": {"format_name": "matroska", "duration": "1.000000"},
        "streams": [{"codec_type": "video", "codec_name": "vp9", "width": 64, "height": 64,
                     "pix_fmt": "yuv420p", "r_frame_rate": "10/1"}],
    }
    snapshot = fp.parse_probe_document(no_declared)
    assert snapshot is not None
    assert snapshot.fields["frames"] == 10
    assert snapshot.fields["frame_count_measured"] == mc.MEASURED_DURATION_X_FPS


# --- packet count --------------------------------------------------------------------------------

def test_packet_count_prefers_ffprobe_and_caches_the_result(monkeypatch):
    calls = []
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: "/fake/ffprobe")
    monkeypatch.setattr(fp, "_resolve_ffmpeg", lambda *_a, **_k: "/fake/ffmpeg")

    def runner(command, timeout):
        calls.append(list(command))
        return 0, "10\n", ""

    monkeypatch.setattr(fp, "_run_command", runner)
    probe = fp.VideoProbe("/fake/clip.mkv")
    assert probe.packet_count() == 10
    assert probe.packet_count() == 10
    assert calls == [[
        "/fake/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=nb_read_packets",
        "-of", "default=noprint_wrappers=1:nokey=1", "/fake/clip.mkv",
    ]]


def test_bounded_packet_count_keeps_ffmpeg_ss_t_segment_semantics(monkeypatch):
    calls = []
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: "/fake/ffprobe")
    monkeypatch.setattr(fp, "_resolve_ffmpeg", lambda *_a, **_k: "/fake/ffmpeg")

    def runner(command, timeout):
        calls.append(list(command))
        return 0, "", "frame=    9\n"

    monkeypatch.setattr(fp, "_run_command", runner)
    probe = fp.VideoProbe("/fake/clip.mkv")
    assert probe.packet_count(start_time=0.0, end_time=1.0) == 9
    command = calls[-1]
    assert command[0] == "/fake/ffmpeg"
    assert "-ss" not in command and command[command.index("-i") + 1] == "/fake/clip.mkv"
    assert command[command.index("-t") + 1] == "1.000000"
    assert command[-3:] == ["-f", "null", "-"]

    assert probe.packet_count(start_time=1.5, end_time=3.0) == 9
    command = calls[-1]
    assert command[command.index("-ss") + 1] == "1.500000"
    assert command.index("-ss") < command.index("-i")
    assert command[command.index("-t") + 1] == "1.500000"


def test_unbounded_packet_count_falls_back_to_ffmpeg_when_ffprobe_is_absent(monkeypatch):
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: None)
    monkeypatch.setattr(fp, "_resolve_ffmpeg", lambda *_a, **_k: "/fake/ffmpeg")
    calls = []

    def runner(command, timeout):
        calls.append(list(command))
        return 0, "", "frame=   10\n"

    monkeypatch.setattr(fp, "_run_command", runner)
    probe = fp.VideoProbe("/fake/clip.mkv", ffmpeg_path="/fake/ffmpeg")
    assert probe.packet_count() == 10
    assert calls[-1][0] == "/fake/ffmpeg"
    assert calls[-1][-3:] == ["-f", "null", "-"]


# --- sorted PTS gaps -----------------------------------------------------------------------------

def test_pts_gap_parser_sorts_decode_order_before_differencing():
    uniform = [i * 0.042 for i in range(10)]
    shuffled = [uniform[i] for i in (0, 5, 2, 8, 1, 7, 3, 9, 4, 6)]
    packets, median, maximum, above = fp.gaps_from_pts_text("\n".join(f"{t:.3f}" for t in shuffled))
    assert packets == 10 and above == 0 and maximum == pytest.approx(0.042, abs=1e-3)
    naive = sum(1 for a, b in zip(shuffled, shuffled[1:]) if b - a > 1.5 * median)
    assert naive > 0, "the fixture must be reordered enough that raw consecutive differencing reports gaps"

    gapped = [t for i, t in enumerate(uniform) if i != 3]
    packets, median, maximum, above = fp.gaps_from_pts_text("\n".join(f"{t:.3f}" for t in gapped))
    assert packets == 9 and above == 1 and maximum == pytest.approx(0.084, abs=1e-3)
    assert fp.gaps_from_pts_text("")[0] == 0
    assert fp.gaps_from_pts_text("not a number\n")[0] == 0
    assert fp.gaps_from_pts_text("0\n1\n")[1] == 0.0, "fewer than 3 packets is an unknown median"


def test_video_probe_has_pts_gaps_false_true_and_start_interval(monkeypatch):
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: "/fake/ffprobe")
    responses = iter([
        "\n".join(str(t) for t in [0.0, 0.084, 0.042, 0.126, 0.168]),
        "0.000000\n0.042000\n0.168000\n0.210000\n",
        "0.000000\n0.042000\n0.084000\n",
    ])
    calls = []

    def runner(command, timeout):
        calls.append(list(command))
        return 0, next(responses), ""

    monkeypatch.setattr(fp, "_run_command", runner)
    assert fp.VideoProbe("/fake/clip.mkv").has_pts_gaps() is False
    assert fp.VideoProbe("/fake/clip.mkv").has_pts_gaps() is True
    assert fp.VideoProbe("/fake/clip.mkv").has_pts_gaps(start_time=1.5) is False
    first = calls[0]
    assert first[:-1] == [
        "/fake/ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time", "-of", "csv=p=0",
    ]
    assert first[-1] == "/fake/clip.mkv"
    interval_call = calls[2]
    assert interval_call[interval_call.index("-read_intervals") + 1] == "1.500000%+#100000"


def test_pts_gap_fallback_runs_only_when_ffprobe_is_absent(monkeypatch):
    fallback_calls = []
    monkeypatch.setattr(fp, "_source_gaps_via_ffmpeg", lambda *a, **k: fallback_calls.append((a, k)) or "0\n0.042\n0.084\n")

    # ffprobe present but failed: no ffmpeg fallback, fail closed with None.
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: "/fake/ffprobe")
    monkeypatch.setattr(fp, "_run_command", lambda command, timeout: None)
    probe = fp.VideoProbe("/fake/clip.mkv")
    assert probe.has_pts_gaps() is None
    assert fallback_calls == []

    # ffprobe absent: ffmpeg framecrc fallback answers.
    monkeypatch.setattr(fp, "resolve_ffprobe", lambda *_a, **_k: None)
    monkeypatch.setattr(fp, "_resolve_ffmpeg", lambda *_a, **_k: "/fake/ffmpeg")
    probe_without_ffprobe = fp.VideoProbe("/fake/clip.mkv", ffmpeg_path="/fake/ffmpeg")
    assert probe_without_ffprobe.has_pts_gaps() is False
    assert len(fallback_calls) == 1


# --- real media (skipped when ffmpeg/ffprobe are not installed) ----------------------------------

def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-v", "error", *args], check=True)


def _clip(path: str, frames: int = 10, fps: int = 10) -> None:
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=64x64:rate={fps}:duration={frames / fps}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", path)


def _gap_clip(tmp_path) -> str:
    source = str(tmp_path / "slots.mp4")
    gap = str(tmp_path / "gap.mkv")
    _clip(source, frames=10)
    _ffmpeg("-i", source, "-vf", "select='not(eq(n,5))'", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-y", gap)
    return gap


@needs_binaries
def test_real_clip_metadata_packets_and_gap_verdict(tmp_path):
    source = str(tmp_path / "clip.mp4")
    _clip(source, frames=10)
    probe = fp.VideoProbe(source, ffprobe_path=FFPROBE, ffmpeg_path=FFMPEG)
    snapshot = probe.snapshot()
    assert snapshot is not None
    fields = snapshot.fields
    assert fields["codec"] == "h264"
    assert (fields["width"], fields["height"]) == (64, 64)
    assert fields["pixel_format"] == "yuv420p"
    assert (fields["bit_depth"], fields["chroma_subsampling"]) == (8, "4:2:0")
    assert fields["fps_rational"] == (10, 1)
    assert fields["duration"] == pytest.approx(1.0, abs=0.05)
    assert fields["duration_measured"] == "container"
    assert fields["frames"] == 10
    assert fields["frame_count_measured"] == mc.MEASURED_NB_FRAMES
    assert probe.declared_frame_count() == 10
    assert probe.packet_count() == 10
    assert probe.has_pts_gaps() is False

    gap = _gap_clip(tmp_path)
    gap_probe = fp.VideoProbe(gap, ffprobe_path=FFPROBE, ffmpeg_path=FFMPEG)
    assert gap_probe.declared_frame_count() is None
    assert gap_probe.packet_count() == 9
    assert gap_probe.has_pts_gaps() is True
    assert gap_probe.packet_count(start_time=0.0, end_time=1.0) == 9
    fact = mc.source_frame_count(FFMPEG, gap, duration=1.0, fps=10.0)
    assert (int(fact), fact.measured) == (9, mc.MEASURED_PACKETS)


@needs_binaries
def test_real_clip_openCVInfo_getters_and_print_labels(tmp_path, capsys):
    source = str(tmp_path / "clip.mp4")
    _clip(source, frames=10)
    info = OpenCVInfo(source, ffmpeg_path=FFMPEG)
    assert info.is_valid_video() is True
    assert info.get_width_x_height() == [64, 64]
    assert info.get_codec() == "h264"
    assert info.get_bit_depth() == 8
    assert info.get_pixel_format() == "yuv420p"
    assert info.get_fps_rational() == (10, 1)
    assert info.get_fps() == pytest.approx(10.0)
    assert info.get_duration_seconds() == pytest.approx(1.0, abs=0.05)
    fact = info.frame_count()
    assert (int(fact), fact.measured) == (10, mc.MEASURED_NB_FRAMES)
    length = info.source_duration()
    assert float(length) == pytest.approx(1.0, abs=0.05)
    assert length.measured == mc.MEASURED_CONTAINER

    info_no_ffprobe = fp.VideoProbe(source, ffprobe_path=FFPROBE, ffmpeg_path=FFMPEG)
    wrapper = FFMpegInfoWrapper(source, ffmpeg_path=FFMPEG, probe=info_no_ffprobe)
    assert wrapper.get_width_x_height() == [64, 64]
    assert wrapper.get_total_frames() == 10

    print_video_info(info)
    text = capsys.readouterr().out
    for label in (
        "Duration:", "Duration Measured:", "Total Frames:", "Frame Count Measured:",
        "Resolution:", "FPS:", "FPS Rational:", "Color Space:", "Color Transfer:",
        "Color Primaries:", "Pixel Format:", "Video Codec:", "Video Bitrate:",
        "Is HDR:", "Bit Depth:",
    ):
        assert any(line.startswith(label) for line in text.splitlines()), label
    assert "Resolution: 64x64" in text
    assert "Total Frames: 10" in text
    assert "Frame Count Measured: nb_frames" in text
    assert "FPS Rational: 10/1" in text


@needs_binaries
def test_real_clip_absent_ffprobe_ffmpeg_fallback(tmp_path, monkeypatch):
    source = str(tmp_path / "clip.mp4")
    _clip(source, frames=10)
    gap = _gap_clip(tmp_path)
    monkeypatch.setattr(mc, "ffprobe_path", lambda *_args: None)

    assert mc.source_has_pts_gaps(FFMPEG, source) is False
    assert mc.source_has_pts_gaps(FFMPEG, gap) is True
    assert mc.count_video_packets(FFMPEG, source) == 10
    assert mc.count_video_packets(FFMPEG, gap) == 9
    assert mc.container_frame_count(FFMPEG, source) is None


@needs_binaries
def test_real_ffprobe_failure_on_missing_file_fails_open(tmp_path):
    probe = fp.VideoProbe(str(tmp_path / "missing.mkv"), ffprobe_path=FFPROBE, ffmpeg_path=FFMPEG)
    assert probe.snapshot() is None
    assert probe.declared_frame_count() is None
    assert probe.packet_count() is None
    assert probe.has_pts_gaps() is None


def test_unreadable_input_openCVInfo_fails_open_without_raising(tmp_path):
    info = OpenCVInfo(str(tmp_path / "missing.mkv"), ffmpeg_path="ffmpeg")
    assert info.get_duration_seconds() == pytest.approx(0.0)
    assert info.get_total_frames() == 0
    assert info.get_width_x_height() == [0, 0]
    assert info.get_fps() == 0.0
    assert info.get_codec() == "unknown"
    assert info.get_bit_depth() == 8
    assert info.get_color_space() is None
    assert info.get_color_range() is None
    assert info.get_chroma_subsampling() is None
    assert info.get_chroma_location() is None
    assert info.is_hdr() is False
