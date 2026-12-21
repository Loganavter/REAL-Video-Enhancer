"""The CPU video encoder gets an explicit thread budget, never the whole machine.

W1 (`rve-preview-encoder-budget-2026-12-21`): `inference_limit.encoder_thread_cap()` computes a default share
(`max(1, min(N - 1, N // 2 + 1))`, 12 -> 7, 8 -> 5, 4 -> 3, 2 -> 1, 1 -> 1), `RVE_ENCODER_THREADS` can pin it
(a positive integer, or `0` to disable the cap), `backend_environment()` propagates it to the render child, and
`FFmpegWrite.command()` turns it into `-threads N` for software video encoders only. Hardware encoders, a user's
own `-threads`/`threads=` setting, and every existing token/order stay untouched; an absent or `0` value leaves
the command byte-identical to the pre-change command.

Pure argument-list tests: no ffmpeg, no GPU, no torch/cv2. `object.__new__` skips `FFmpegWrite.__init__`.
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

from src.io import ffmpeg_write as FB  # noqa: E402
from src.ui.render import inference_limit as IL  # noqa: E402
from src.ui.render.inference_limit import (  # noqa: E402
    ENCODER_THREADS_ENV,
    backend_environment,
    encoder_thread_cap,
)
from src.utils.encoders import EncoderSettings  # noqa: E402


def _writer(*, custom_encoder="-c:v libx264 -crf 18", video_encoder=None) -> FB.FFmpegWrite:
    """The real argument builder, with an export's attributes and no process attached."""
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
    writer.pixelFormat = "yuv420p"
    writer.overwrite = True
    writer.custom_encoder = custom_encoder
    writer.benchmark = False
    writer.slowmo_mode = False
    writer.mpv_output = False
    writer.hdr_mode = False
    writer.high_bitdepth = False
    writer.pipe_input_pixel_format = "yuv420p"
    writer.color_space = None
    writer.color_primaries = None
    writer.color_transfer = None
    writer.color_range = None
    writer.merge_subtitles = True
    writer.video_encoder = video_encoder or EncoderSettings("libx264")
    writer.audio_encoder = EncoderSettings("aac", "audio")
    writer.subtitle_encoder = EncoderSettings("srt", "subtitle")
    writer.preview = False
    writer.ffmpeg_log = io.StringIO()
    return writer


def _output_options(command: list[str]) -> list[str]:
    """Everything after the LAST input pair; an option there describes the output, not the pipe."""
    at = max(index for index, token in enumerate(command) if token == "-i")
    return command[at + 2:]


def _values(command: list[str], option: str) -> list[str]:
    output = _output_options(command)
    return [output[index + 1] for index, token in enumerate(output) if token == option]


# --- 1. the pure helper -----------------------------------------------------------------------------


def test_encoder_thread_cap_defaults_leave_at_least_one_cpu_free(monkeypatch):
    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    assert encoder_thread_cap(12) == 7
    assert encoder_thread_cap(8) == 5
    assert encoder_thread_cap(4) == 3
    assert encoder_thread_cap(2) == 1
    assert encoder_thread_cap(1) == 1
    # The helper's no-argument form reads the machine's logical CPU count.
    monkeypatch.setattr(IL.os, "cpu_count", lambda: 12)
    assert encoder_thread_cap() == 7


def test_encoder_threads_environment_override(monkeypatch):
    monkeypatch.setenv(ENCODER_THREADS_ENV, "3")
    assert encoder_thread_cap(12) == 3
    assert encoder_thread_cap(2) == 2          # clamped to the machine's CPU count
    monkeypatch.setenv(ENCODER_THREADS_ENV, "99")
    assert encoder_thread_cap(12) == 12        # positive explicit value is capped at N
    monkeypatch.setenv(ENCODER_THREADS_ENV, "0")
    assert encoder_thread_cap(12) == 0         # 0 means the cap is disabled
    monkeypatch.setenv(ENCODER_THREADS_ENV, "1")
    assert encoder_thread_cap(12) == 1


@pytest.mark.parametrize("raw", ["", "   ", "nonsense", "-2", "1.5", "4threads"])
def test_invalid_encoder_threads_environment_falls_back_to_default(monkeypatch, raw):
    monkeypatch.setenv(ENCODER_THREADS_ENV, raw)
    assert encoder_thread_cap(12) == 7
    assert encoder_thread_cap(8) == 5


# --- 2. backend_environment propagation -------------------------------------------------------------


def test_backend_environment_sets_the_encoder_budget_and_preserves_explicit_values(monkeypatch):
    monkeypatch.setattr(IL.os, "cpu_count", lambda: 12)
    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    env = backend_environment({})
    assert env[ENCODER_THREADS_ENV] == "7"
    # Existing thread-pool behaviour is unchanged.
    for key in IL.THREAD_ENV_KEYS:
        assert env[key] == "11"

    # A valid explicit value (positive or 0 = disabled) is preserved.
    assert backend_environment({ENCODER_THREADS_ENV: "3"})[ENCODER_THREADS_ENV] == "3"
    assert backend_environment({ENCODER_THREADS_ENV: "0"})[ENCODER_THREADS_ENV] == "0"

    # Empty/invalid text is replaced by the computed default.
    assert backend_environment({ENCODER_THREADS_ENV: ""})[ENCODER_THREADS_ENV] == "7"
    assert backend_environment({ENCODER_THREADS_ENV: "bogus"})[ENCODER_THREADS_ENV] == "7"

    # The rest of the environment is still passed through and existing pools keep their ceiling.
    env = backend_environment({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "64", "KEEP": "yes"}, cap=7)
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "7"
    assert env["KEEP"] == "yes"
    assert env[ENCODER_THREADS_ENV] == "7"


def test_render_job_spawn_env_carries_the_encoder_budget(monkeypatch):
    """The render worker's `backend_environment()` is what hands `RVE_ENCODER_THREADS` to the child."""
    pytest.importorskip("PySide6")
    from test_render_job import _Popen, _Queue, _job, _row, render_job

    monkeypatch.setattr(render_job.subprocess, "Popen", _Popen)
    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    controller, _host = _job()
    controller.worker(_Queue([_row()]))
    assert controller.renderProcess.kwargs["env"][ENCODER_THREADS_ENV] == str(encoder_thread_cap())

    monkeypatch.setenv(ENCODER_THREADS_ENV, "3")
    controller, _host = _job()
    controller.worker(_Queue([_row()]))
    assert controller.renderProcess.kwargs["env"][ENCODER_THREADS_ENV] == "3"


# --- 3. FFmpegWrite.command() software encoder budget ------------------------------------------------


@pytest.mark.parametrize("custom", [
    "-c:v libx264 -crf 18",
    "-c:v libx265 -crf 18",
    "-c:v libvpx-vp9 -crf 30",
    "-c:v libsvtav1 -crf 30",
])
def test_software_encoder_gets_one_threads_in_output_options(monkeypatch, custom):
    monkeypatch.setenv(ENCODER_THREADS_ENV, "7")
    command = _writer(custom_encoder=custom).command()

    assert _values(command, "-threads") == ["7"]
    output = _output_options(command)
    assert output.count("-threads") == 1
    at = command.index("-threads")
    assert at > max(index for index, token in enumerate(command) if token == "-i")
    assert at < command.index("out.mkv")
    assert command[at:at + 2] == ["-threads", "7"]


@pytest.mark.parametrize("preset", ["libx264", "libx265", "vp9", "av1"])
def test_non_custom_software_preset_encoder_gets_the_budget(monkeypatch, preset):
    monkeypatch.setenv(ENCODER_THREADS_ENV, "5")
    command = _writer(custom_encoder=None, video_encoder=EncoderSettings(preset)).command()
    assert _values(command, "-threads") == ["5"]
    assert command.index("-threads") < command.index("out.mkv")


@pytest.mark.parametrize("custom", [
    "-c:v libx264 -crf 18 -threads 3",
    "-c:v libx264 -crf 18 -threads=3",
    "-c:v libx264 -crf 18 -x264-params threads=4",
    "-c:v libx265 -crf 18 -x265-params hdr-opt=1:threads=4",
])
def test_user_threads_setting_is_preserved_without_a_duplicate(monkeypatch, custom):
    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    before = _writer(custom_encoder=custom).command()
    monkeypatch.setenv(ENCODER_THREADS_ENV, "7")
    after = _writer(custom_encoder=custom).command()

    assert after == before, "an explicit user threads setting was altered or joined by a second one"
    if "-threads 3" in custom:
        assert _values(after, "-threads") == ["3"]
    else:
        assert "-threads" not in after


@pytest.mark.parametrize("encoder", [
    "h264_nvenc", "hevc_nvenc", "av1_nvenc",
    "h264_vaapi", "hevc_vaapi", "av1_vaapi",
    "h264_qsv", "hevc_qsv", "av1_qsv",
    "h264_amf", "hevc_amf", "av1_amf",
    "h264_vulkan", "h264_videotoolbox",
])
def test_hardware_custom_encoder_gets_no_threads(monkeypatch, encoder):
    monkeypatch.setenv(ENCODER_THREADS_ENV, "7")
    command = _writer(custom_encoder=f"-c:v {encoder} -crf 18").command()
    assert "-threads" not in command, command


@pytest.mark.parametrize("tag", [
    "x264_nvenc", "x265_nvenc", "av1_nvenc",
    "x264_vaapi", "x265_vaapi", "av1_vaapi",
    "h264_qsv", "hevc_qsv", "av1_qsv",
    "h264_amf", "hevc_amf", "av1_amf",
    "x264_vulkan",
])
def test_hardware_preset_encoder_gets_no_threads(monkeypatch, tag):
    monkeypatch.setenv(ENCODER_THREADS_ENV, "7")
    writer = _writer(custom_encoder=None, video_encoder=EncoderSettings(tag))
    assert "-threads" not in writer.command()


def test_absent_or_zero_encoder_threads_leaves_the_old_command_byte_identical(monkeypatch):
    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    expected = [
        'ffmpeg', '-loglevel', 'error', '-framerate', '30.0', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
        '-colorspace', 'bt709', '-color_range', 'tv', '-vcodec', 'rawvideo', '-s', '1920x1080',
        '-i', '-', '-r', '30.0', '-fflags', '+genpts', '-t', '2.000000', '-i', 'input.mov',
        '-map', '0:v', '-map', '1:a?', '-map', '1:s?', '-avoid_negative_ts', 'make_zero',
        '-max_interleave_delta', '0', '-muxpreload', '0', '-muxdelay', '0',
        '-c:v', 'libx264', '-crf', '18',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
        '-pix_fmt', 'yuv420p',
        '-bsf:v', 'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
        '-cluster_time_limit', '100', '-flush_packets', '1', '-g', '30',
        'out.mkv', '-y',
    ]
    assert _writer().command() == expected
    for raw in ("0", "", "nonsense", "-1"):
        monkeypatch.setenv(ENCODER_THREADS_ENV, raw)
        assert _writer().command() == expected

    # The same holds for the preset (non-custom) encoder branch.
    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    baseline = _writer(custom_encoder=None, video_encoder=EncoderSettings("libx264")).command()
    monkeypatch.setenv(ENCODER_THREADS_ENV, "0")
    assert _writer(custom_encoder=None, video_encoder=EncoderSettings("libx264")).command() == baseline


def test_existing_tokens_and_order_survive_when_threads_is_added(monkeypatch):
    """Adding `-threads` only appends one output pair; colour tags, GOP, movflags and the output stay put."""
    def preview_writer():
        writer = _writer(custom_encoder="-c:v libx264 -crf 18")
        writer.preview = True
        writer.outputFile = "out.mp4"
        writer.outputFileExtension = "mp4"
        return writer

    monkeypatch.delenv(ENCODER_THREADS_ENV, raising=False)
    before = preview_writer().command()
    monkeypatch.setenv(ENCODER_THREADS_ENV, "7")
    after = preview_writer().command()

    assert "-movflags" in after and "+frag_keyframe+empty_moov" in after
    at = after.index("-threads")
    assert after[at:at + 2] == ["-threads", "7"]
    assert after[:at] + after[at + 2:] == before
