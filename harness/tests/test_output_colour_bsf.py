"""The raw pipe's primaries/transfer reach the file through a codec metadata bitstream filter.

Measured 2026-12-09: the write command carried `-color_primaries bt709 -color_trc bt709` on a raw
pipe, yet ffprobe read `yuv420p10le(tv, bt709/unknown/unknown)` - hevc_nvenc writes only the matrix
into the stream VUI. `-bsf:v hevc_metadata=colour_primaries=1:transfer_characteristics=1:...`
restores all three; `-x265-params colorprim=...` does not. The codes must come from the same
resolved source description the colour options use, and a `-bsf:v` the user already wrote must not
be joined by a second one.

Pure argument-list tests: no ffmpeg, no GPU, no torch/cv2. `object.__new__` skips
`FFmpegWrite.__init__`, which opens the log and spawns the encoder.
"""

from __future__ import annotations

import io
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _path in (_ROOT, os.path.join(_ROOT, "backend")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src import FFmpegBuffers as FB  # noqa: E402
from src.utils.Encoders import EncoderSettings  # noqa: E402


def _writer(custom_encoder, *, color_space="bt709", color_primaries="bt709",
            color_transfer="bt709", color_range="tv", hdr_mode=False,
            high_bitdepth=False, pipe="yuv420p10le", video_encoder=None) -> FB.FFmpegWrite:
    """The real argument builder with export attributes and no process attached."""
    writer = object.__new__(FB.FFmpegWrite)
    writer.ffmpeg_path = "ffmpeg"
    writer.outputFile = "out.mkv"
    writer.outputFileExtension = "mkv"
    writer.inputFile = "input.mov"
    writer.width = writer.outputWidth = 1920
    writer.height = writer.outputHeight = 1080
    writer.start_time = 0.0
    writer.end_time = 2.0
    writer.fps = 30.0
    writer.outputFPS = 30.0
    writer.interpolateFactor = 1
    writer.upscaleTimes = 1
    writer.crf = "18"
    writer.audio_bitrate = "192k"
    writer.pixelFormat = "yuv420p10le" if high_bitdepth else "yuv420p"
    writer.overwrite = True
    writer.custom_encoder = custom_encoder
    writer.benchmark = False
    writer.slowmo_mode = False
    writer.mpv_output = False
    writer.hdr_mode = hdr_mode
    writer.high_bitdepth = high_bitdepth
    writer.pipe_input_pixel_format = pipe
    writer.color_space = color_space
    writer.color_primaries = color_primaries
    writer.color_transfer = color_transfer
    writer.color_range = color_range
    writer.merge_subtitles = True
    writer.video_encoder = video_encoder or EncoderSettings("libx265")
    writer.audio_encoder = EncoderSettings("aac", "audio")
    writer.subtitle_encoder = EncoderSettings("srt", "subtitle")
    writer.preview = False
    # `__init__` opens the log; `__del__` closes it. `command()` only builds the list.
    writer.ffmpeg_log = io.StringIO()
    return writer


def _bsf_values(command: list[str]) -> list[str]:
    return [command[index + 1] for index, token in enumerate(command) if token == "-bsf:v"]


def _bsf_count(command: list[str]) -> int:
    return sum(token == "-bsf:v" or token.startswith("-bsf:v=") for token in command)


def test_bt709_sdr_gets_hevc_metadata_codes_from_the_source():
    """(a) A bt709 SDR source: all three VUI codes are 1, matching the resolved tag names."""
    command = _writer("-c:v hevc_nvenc -crf 18").command()

    assert _bsf_values(command) == [
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"
    ]
    assert "-color_primaries" in command and "bt709" in command


def test_pq_bt2020_gets_the_pq_codes():
    """(b) PQ/bt2020: primaries 9, transfer 16, matrix 9."""
    command = _writer(
        "-c:v hevc_nvenc -crf 18",
        color_space="bt2020nc", color_primaries="bt2020", color_transfer="smpte2084",
        hdr_mode=True, high_bitdepth=True,
    ).command()

    assert _bsf_values(command) == [
        "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9"
    ]


def test_hlg_transfer_uses_code_18():
    """HLG shares bt2020 primaries/matrix but not PQ's transfer code."""
    command = _writer(
        "-c:v libx265 -crf 18",
        color_space="bt2020nc", color_primaries="bt2020", color_transfer="arib-std-b67",
        hdr_mode=True, high_bitdepth=True,
    ).command()

    assert _bsf_values(command) == [
        "hevc_metadata=colour_primaries=9:transfer_characteristics=18:matrix_coefficients=9"
    ]


def test_a_user_bsf_is_not_joined_by_a_second_one():
    """(c) A `-bsf:v` in the custom line is the user's chain and stays the only one."""
    command = _writer(
        "-c:v libx265 -crf 18 -bsf:v hevc_metadata=matrix_coefficients=6"
    ).command()

    assert _bsf_values(command) == ["hevc_metadata=matrix_coefficients=6"]
    assert _bsf_count(command) == 1


def test_an_h264_encoder_gets_h264_metadata():
    """(d) The codec selects the filter: H.264 gets h264_metadata, not hevc_metadata."""
    command = _writer("-c:v libx264 -crf 18").command()

    assert _bsf_values(command) == [
        "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"
    ]


def test_a_codec_without_a_metadata_bsf_gets_none():
    """No bsf name means no flag: an AV1 line is left as the user wrote it."""
    command = _writer("-c:v libsvtav1 -crf 18").command()
    assert _bsf_count(command) == 0


def test_the_encoder_settings_branch_gets_the_bsf_too():
    """The non-custom branch (preset encoder) needs the same VUI repair as a custom line."""
    command = _writer(None, video_encoder=EncoderSettings("x265_nvenc")).command()

    assert _bsf_values(command) == [
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"
    ]


@pytest.mark.parametrize("option,value,expected", [
    ("-colorspace", "bt709", 1),
    ("-colorspace", "bt2020nc", 9),
    ("-color_primaries", "bt2020", 9),
    ("-color_trc", "smpte2084", 16),
    ("-color_trc", "arib-std-b67", 18),
    ("-color_trc", "unknown", None),
])
def test_one_translation_function_codes_each_tag(option, value, expected):
    """The single name -> code lookup is what both the flag names and the bsf codes use."""
    assert FB.colour_tag_code(option, value) == expected
