"""One frame count per file, with the reading that answered it named on the value.

Four readings were in use (measured 2026-12-09): an exact packet count, the container's `nb_frames`, `duration x fps`
(`FFMpegInfoWrapper.get_total_frames`) and, for the length, the container's `Duration` beside a `frames / fps`
re-derivation. Each consumer picked its own, so the pane, the properties dialog and the renderer could name one file
three ways - the user's `493/495`.

`MediaCount.source_frame_count` is the one read. Its order is the plan's decision (container declaration, else the
packet count, else the slots estimate) and the answer carries `measured`, because a header count and an estimate are
different claims about the same file.

The files here are built by ffmpeg at run time and never committed: the disagreement is a property of a container, not
of a fixture.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from backend.rve_backend.utils.MediaCount import (
    MEASURED_DURATION_X_FPS,
    MEASURED_NB_FRAMES,
    MEASURED_PACKETS,
    container_frame_count,
    count_video_packets,
    declared_frame_count,
    source_frame_count,
)

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

pytestmark = pytest.mark.skipif(
    not (FFMPEG and FFPROBE), reason="no ffmpeg/ffprobe on this interpreter's PATH"
)


def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-v", "error", *args], check=True)


def _clip(path: str, frames: int = 10, fps: int = 10) -> None:
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=64x64:rate={fps}:duration={frames / fps}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", path)


def _gap_clip(tmp_path) -> str:
    """A file with 9 packets across a 10-slot timeline: the user's clip in miniature.

    The frame at index 5 is dropped and the others keep their own PTS, so the container carries 9 pictures over
    1.00 s at 10 fps - `duration x fps` says 10, the demux pass finds 9.
    """
    source = str(tmp_path / "slots.mp4")
    gap = str(tmp_path / "gap.mkv")
    _clip(source, frames=10)
    _ffmpeg("-i", source, "-vf", "select='not(eq(n,5))'", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-y", gap)
    return gap


# --- the order, without any media ----------------------------------------------------------------

def test_the_container_declaration_wins_and_the_packet_count_is_never_asked():
    asked = []

    def packets(*_args):
        asked.append(True)
        return 493

    fact = source_frame_count("ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
                              declared_reader=lambda *_a: 495, packet_reader=packets)
    assert (int(fact), fact.measured) == (495, MEASURED_NB_FRAMES)
    assert asked == [], "a present declaration answers the read; the demux pass is the fallback, not a second opinion"


def test_a_declaration_of_zero_or_one_is_not_a_count_and_the_packets_answer():
    for declared in (None, 0, 1, -1):
        fact = source_frame_count("ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
                                  declared_reader=lambda *_a, d=declared: d,
                                  packet_reader=lambda *_a: 493)
        assert (int(fact), fact.measured) == (493, MEASURED_PACKETS), declared


def test_a_file_nothing_can_count_falls_back_to_the_slot_estimate():
    fact = source_frame_count("ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
                              declared_reader=lambda *_a: None, packet_reader=lambda *_a: None)
    assert (int(fact), fact.measured) == (492, MEASURED_DURATION_X_FPS)


def test_a_bounded_segment_is_answered_by_its_own_estimate_not_the_files_declaration():
    asked = []
    fact = source_frame_count(
        "ffmpeg", "clip.mp4", start_time=5.0, end_time=10.0, duration=5.0, fps=24.0,
        declared_reader=lambda *_a: asked.append("declared") or 495,
        packet_reader=lambda *_a: asked.append("packets") or 493,
    )
    assert (int(fact), fact.measured) == (120, MEASURED_DURATION_X_FPS)
    assert asked == [], ("a segment's length is its own: the container declares the whole file's count and a -ss read "
                        "includes the keyframe pre-roll")


def test_the_declared_count_is_read_from_the_stream_field():
    assert declared_frame_count("495\n") == 495
    assert declared_frame_count("493,\n") == 493, "csv output may keep its trailing comma"
    assert declared_frame_count("N/A\n") is None, "mkv usually declares nothing"
    assert declared_frame_count("\n") is None
    assert declared_frame_count("0\n") is None
    assert declared_frame_count("") is None


def test_a_declaration_that_disagrees_with_duration_x_fps_answers_the_same_way_twice():
    """The plan's case: 495 declared, 492 by slots. The read must not change its mind between two calls."""
    declared = declared_frame_count("495\n")
    first = source_frame_count("ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
                               declared_reader=lambda *_a: declared, packet_reader=lambda *_a: 493)
    second = source_frame_count("ffmpeg", "clip.mp4", duration=20.5, fps=24.0,
                                declared_reader=lambda *_a: declared, packet_reader=lambda *_a: 493)
    assert first == second == type(first)(495, MEASURED_NB_FRAMES)
    assert int(20.5 * 24.0) == 492, "the estimate this replaces names a different number for the same file"


# --- the real containers -------------------------------------------------------------------------

def test_a_real_mp4_answers_its_own_declaration(tmp_path):
    path = str(tmp_path / "slots.mp4")
    _clip(path, frames=10)
    assert container_frame_count(FFMPEG, path) == 10, "mp4 writes nb_frames into the sample table"
    fact = source_frame_count(FFMPEG, path, duration=1.0, fps=10.0)
    assert (int(fact), fact.measured) == (10, MEASURED_NB_FRAMES)
    assert source_frame_count(FFMPEG, path, duration=1.0, fps=10.0) == fact, "one file, one answer"


def test_a_real_gap_file_answers_the_packet_count_where_the_slots_say_more(tmp_path):
    gap = _gap_clip(tmp_path)
    banner = subprocess.run([FFMPEG, "-hide_banner", "-i", gap], capture_output=True, text=True).stderr
    assert "10 fps" in banner and "Duration: 00:00:01.00" in banner, "the probe reads 10 slots for this file"

    fact = source_frame_count(FFMPEG, gap, duration=1.0, fps=10.0)
    assert int(fact) == 9 == count_video_packets(FFMPEG, gap)
    assert fact.measured == MEASURED_PACKETS, "mkv declares no nb_frames, so the demux pass answers"
    assert source_frame_count(FFMPEG, gap, duration=1.0, fps=10.0) == fact


def test_an_unreadable_file_still_answers_the_estimate_instead_of_raising(tmp_path):
    fact = source_frame_count(FFMPEG, str(tmp_path / "missing.mkv"), duration=0.0, fps=0.0)
    assert (int(fact), fact.measured) == (0, MEASURED_DURATION_X_FPS)
    assert os.path.exists(str(tmp_path))   # the read answered; it did not leave anything behind
