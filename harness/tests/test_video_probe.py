"""The two rules around reading a video's metadata, pinned where a traceback used to be.

(2026-11-22) on every encoder-settings change while a folder was loaded:

    SettingsTab.updateFFMpegCommand -> VideoLoader.getData -> total_frames / fps -> ZeroDivisionError

The field held the batch sentinel, the backend printed no FPS line, `get_fps()` answered `0.0`, and `getData()` divided
by it. Both halves are asserted here: what counts as probeable input, and that a missing frame rate is a zero duration
rather than an exception.
"""

from __future__ import annotations

import os

import pytest

from src.video_probe import duration_seconds, is_probeable_input


def test_a_real_file_is_probeable(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00")
    assert is_probeable_input(str(video)) is True


def test_the_batch_sentinel_is_not_probeable():
    # This is the value the input field carries while a folder is loaded, and the one that crashed the settings page.
    assert is_probeable_input(" { MULTIPLE_FILES } ") is False
    assert is_probeable_input("{MULTIPLE_FILES}") is False


def test_empty_text_and_folders_are_not_probeable(tmp_path):
    assert is_probeable_input("") is False
    assert is_probeable_input("   ") is False
    assert is_probeable_input(str(tmp_path)) is False
    assert is_probeable_input("/definitely/not/here.mp4") is False


def test_a_url_is_probeable():
    # `loadVideo` accepts URLs and the backend fetches them; a filesystem check must not rule them out.
    assert is_probeable_input("https://example.com/clip.mp4") is True
    assert is_probeable_input("http://example.com/clip.mp4") is True


def test_a_missing_frame_rate_reads_as_zero_duration():
    assert duration_seconds(240, 0) == 0.0
    assert duration_seconds(240, 0.0) == 0.0
    assert duration_seconds(0, 0) == 0.0


def test_the_normal_case_still_computes_a_duration():
    assert duration_seconds(240, 24) == 10.0
    assert duration_seconds(1_000, 25.0) == 40.0


def test_nonsense_values_do_not_raise():
    assert duration_seconds(None, None) == 0.0
    assert duration_seconds("not a number", 24) == 0.0


def test_hdr_mode_follows_the_signal_not_the_bit_depth():
    """A 10-bit bt709 clip is not HDR; queuing it as HDR cost half the frame rate (2026-12-09).

    The queue passed `--hdr_mode` for `videoBitDepth > 8`, so `Untitled1.mov` (10-bit, MediaInfo: bt709) ran a
    bt2020 pipe that the bt709 encoder converted back on the CPU: 14 fps against 25 with the flag off, frame 93.0 vs
    40.1 ms per frame. The bit depth still decides the DELIVERY (10-bit output); it must not decide this.
    """
    from src.video_probe import hdr_mode_wanted

    assert hdr_mode_wanted("True", False, 10) is False, "a 10-bit SDR clip must not take the HDR pipeline"
    assert hdr_mode_wanted("True", False, 12) is False
    assert hdr_mode_wanted("True", True, 10) is True, "a real HDR signal still does"
    assert hdr_mode_wanted("False", True, 10) is False, "auto HDR off keeps the SDR pipeline"
    assert hdr_mode_wanted("True", False, None) is False, "an unknown bit depth is not a signal either"
    assert hdr_mode_wanted("True", False, "Multi File") is False, "a batch sentinel must not raise or mean HDR"
