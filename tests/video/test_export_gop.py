"""Every render gets the preview's one-second GOP; the container flags stay as they were.

Measured 2026-12-13: 4K, CRF 20, x265 - a one-second GOP costs +2.9 % bytes against the encoder default of 250
frames. The pane and any player seek this file from its keyframes, so an export pays that cost too; the flag is
emitted for both preview and export renders and never duplicated when a user's `-c:v` line already declares one.

Pure argument-list tests: `object.__new__` skips the constructor (which opens the ffmpeg log and spawns the encoder),
so no ffmpeg, GPU or codec is needed.
"""
from __future__ import annotations

import io
import os
import pathlib
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _path in (str(_ROOT), str(_ROOT / "backend")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src.io.ffmpeg_write import FFmpegWrite, declares_gop, resolve_movflags  # noqa: E402
from src.utils.encoders import EncoderSettings  # noqa: E402


def _writer(output: str, preview: bool) -> FFmpegWrite:
    """The real argument builder, with ordinary render attributes and no process attached."""
    writer = object.__new__(FFmpegWrite)
    writer.ffmpeg_path = "ffmpeg"
    writer.outputFile = output
    writer.outputFileExtension = os.path.splitext(output)[1].lstrip(".")
    writer.inputFile = "input.mkv"
    writer.width = writer.outputWidth = 1920
    writer.height = writer.outputHeight = 1080
    writer.start_time = 0.0
    writer.end_time = 2.0
    writer.fps = 30.0
    writer.outputFPS = 30.0
    writer.interpolateFactor = 1
    writer.upscaleTimes = 1
    writer.crf = "20"
    writer.audio_bitrate = "192k"
    writer.pixelFormat = "yuv420p"
    writer.overwrite = True
    writer.custom_encoder = None
    writer.benchmark = False
    writer.slowmo_mode = False
    writer.mpv_output = False
    writer.hdr_mode = False
    writer.high_bitdepth = False
    writer.pipe_input_pixel_format = None
    writer.color_space = writer.color_primaries = writer.color_transfer = writer.color_range = None
    writer.merge_subtitles = True
    writer.video_encoder = EncoderSettings("libx264")
    writer.audio_encoder = EncoderSettings("aac", "audio")
    writer.subtitle_encoder = EncoderSettings("srt", "subtitle")
    writer.preview = preview
    writer.ffmpeg_log = io.StringIO()   # `__del__` closes it; nothing else in `command()` touches it
    return writer


def _gop(command: list[str]) -> int | None:
    """The `-g` value, or None when the command has no GOP statement."""
    if "-g" not in command:
        return None
    at = command.index("-g")
    assert at + 1 < len(command), "-g with no value"
    return int(command[at + 1])


def _movflags(command: list[str]) -> str | None:
    if "-movflags" not in command:
        return None
    at = command.index("-movflags")
    return command[at + 1]


def test_resolve_movflags_is_unchanged_for_exports_and_previews(tmp_path):
    """The +faststart / fragmented split is untouched: only the GOP changed."""
    assert resolve_movflags(None, None, preview=True) == []
    assert resolve_movflags("null", "null", preview=False) == []
    assert resolve_movflags("out.ts", "ts", preview=True) == []
    assert resolve_movflags("out.mkv", "mkv", preview=False) == []
    assert resolve_movflags("out.mp4", "mp4", preview=False) == ["+faststart"]
    assert resolve_movflags("out.mp4", "mp4", preview=True) == ["+frag_keyframe+empty_moov"]

    export = _writer(str(tmp_path / "out.mp4"), preview=False).command()
    preview = _writer(str(tmp_path / "out.mp4"), preview=True).command()
    assert _movflags(export) == "+faststart"
    assert _movflags(preview) == "+frag_keyframe+empty_moov"


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("extension", ["mp4", "mkv"])
def test_an_export_carries_the_same_one_second_gop_as_a_preview(tmp_path, preview, extension):
    writer = _writer(str(tmp_path / f"render.{extension}"), preview=preview)
    command = writer.command()

    assert _gop(command) == 30, "round(fps) is one second of output frames, for every render"
    assert command.count("-g") == 1
    at = command.index("-g")
    assert at < command.index(str(tmp_path / f"render.{extension}")), "it is an OUTPUT option"


def test_a_custom_encoder_line_does_not_get_a_duplicate_gop(tmp_path):
    writer = _writer(str(tmp_path / "export.mkv"), preview=False)
    writer.custom_encoder = "-c:v hevc_nvenc -cq:v 18 -g 60 -pix_fmt yuv420p10le"
    command = writer.command()

    assert command.count("-g") == 1, "the user's -g 60 is the only one"
    assert _gop(command) == 60


def test_declares_gop_only_matches_the_real_option():
    assert declares_gop("-c:v libx264 -g 250") is True
    assert declares_gop("-c:v libx264 -g=250") is True
    assert declares_gop("-c:v libx264 -crf 18") is False
    assert declares_gop("-c:v libx264 -gop 50") is False
    assert declares_gop(None) is False


def test_a_preview_and_an_export_differ_only_in_the_container_flags(tmp_path):
    preview = _writer(str(tmp_path / "render.mp4"), preview=True).command()
    export = _writer(str(tmp_path / "render.mp4"), preview=False).command()

    assert _gop(preview) == _gop(export) == 30
    p_at, e_at = preview.index("-movflags"), export.index("-movflags")
    assert preview[p_at + 1] == "+frag_keyframe+empty_moov"
    assert export[e_at + 1] == "+faststart"
    preview_rest = preview[:p_at] + preview[p_at + 2:]
    export_rest = export[:e_at] + export[e_at + 2:]
    assert preview_rest == export_rest
