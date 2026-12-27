"""One frame count per file: `source_frame_count` reads it once and names the reading that answered.

This module is the compatibility facade over `utils/ffprobe.py`; every ffprobe invocation, JSON
decode, stream selection, rational rate parse, colour normalisation, frame-count precedence,
packet count and PTS-gap sort lives there. The public names and injection seams here stay stable
so existing callers and tests keep working.

`source_frame_count` is the ONE read: the container's declaration when it carries a non-zero one,
else an exact demux count (`count_video_packets`), else `duration x fps`. The answer carries
`measured`, so a reader can tell a header count from an estimate. A bounded segment is answered by
its own length (the estimate), because the declaration is the whole file's count and the demux
pass would include the keyframe pre-roll.
"""

from __future__ import annotations

import importlib.util
import os
import sys

try:
    from . import ffprobe as _ffprobe
except ImportError:  # pragma: no cover - standalone spec load in tests/render/test_render_input_refusal.py
    _NAME = "_rve_backend_utils_ffprobe"
    if _NAME in sys.modules:
        _ffprobe = sys.modules[_NAME]
    else:
        _PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffprobe.py")
        _SPEC = importlib.util.spec_from_file_location(_NAME, _PATH)
        _ffprobe = importlib.util.module_from_spec(_SPEC)
        sys.modules[_NAME] = _ffprobe
        _SPEC.loader.exec_module(_ffprobe)

MEASURED_CONTAINER = _ffprobe.MEASURED_CONTAINER
MEASURED_DURATION_X_FPS = _ffprobe.MEASURED_DURATION_X_FPS
MEASURED_FRAMES_OVER_FPS = _ffprobe.MEASURED_FRAMES_OVER_FPS
MEASURED_NB_FRAMES = _ffprobe.MEASURED_NB_FRAMES
MEASURED_PACKETS = _ffprobe.MEASURED_PACKETS
MEASURED_SEGMENT = _ffprobe.MEASURED_SEGMENT
SourceFact = _ffprobe.SourceFact
gaps_from_pts_text = _ffprobe.gaps_from_pts_text
rate_pair = _ffprobe.rate_pair
seconds_from_frames = _ffprobe.seconds_from_frames
slots_from_duration = _ffprobe.slots_from_duration
source_duration = _ffprobe.source_duration


def ffprobe_path(ffmpeg_path=None) -> str | None:
    """The ffprobe to ask: explicit/bundled sibling of ffmpeg first, then PATH."""
    return _ffprobe.resolve_ffprobe(None, ffmpeg_path=ffmpeg_path)


def source_has_pts_gaps(ffmpeg_path: str, input_file: str, start_time=None, end_time=None):
    """True when the source's sorted packet timestamps step by more than 1.5 frame intervals anywhere.

    Asks ffprobe when it is present, else the bundled ffmpeg itself (`-c copy -f framecrc` prints
    the same packets' pts without decoding). Returns None when neither can answer (an unreadable
    file), and the caller must treat None as "assume gaps".
    """
    probe = ffprobe_path(ffmpeg_path)
    return _ffprobe.has_pts_gaps_for(
        input_file,
        ffprobe_path=probe,
        ffmpeg_path=ffmpeg_path,
        start_time=start_time,
        end_time=end_time,
    )


def count_video_packets(ffmpeg_path: str, input_file: str, start_time=None, end_time=None) -> int | None:
    """The number of video packets ffmpeg/ffprobe demuxes from `input_file`, or None when unreadable.

    A bounded read keeps the legacy ffmpeg `-ss`/`-t` segment semantics; an unbounded read prefers
    ffprobe `-count_packets` and falls back to ffmpeg `-c copy -f null -` when ffprobe is absent.
    """
    probe = ffprobe_path(ffmpeg_path)
    return _ffprobe.count_packets_for(
        input_file,
        ffprobe_path=probe,
        ffmpeg_path=ffmpeg_path,
        start_time=start_time,
        end_time=end_time,
    )


def declared_frame_count(text: str) -> int | None:
    """The frame count a stream DECLARES (`nb_frames`) from one-per-line text, else None."""
    return _ffprobe.declared_frame_count(text)


def container_frame_count(ffmpeg_path: str, input_file: str) -> int | None:
    """The video stream's declared `nb_frames`, or None when ffprobe is absent or none is declared."""
    probe = ffprobe_path(ffmpeg_path)
    return _ffprobe.declared_frame_count_for(input_file, ffprobe_path=probe)


def source_frame_count(
    ffmpeg_path: str,
    input_file: str,
    *,
    start_time=None,
    end_time=None,
    fps=0.0,
    fps_rational=None,
    duration=0.0,
    declared_reader=None,
    packet_reader=None,
) -> SourceFact:
    """THE frame count for one file, and the reading that answered it, in the plan's order.

    1. the container's own declaration (`nb_frames`) when it carries a non-zero one - a header fact;
    2. else the exact packet count (`count_video_packets`), which is what the reader will see;
    3. else `duration x fps`, the CFR-slot estimate, named as an estimate.

    A bounded read (`start_time`/`end_time`) is answered by the estimate on purpose.
    """
    def read_declared():
        return (declared_reader or container_frame_count)(ffmpeg_path, input_file)

    def read_packets():
        return (packet_reader or count_video_packets)(ffmpeg_path, input_file)

    return _ffprobe.frame_count_reading(
        start_time=start_time,
        end_time=end_time,
        fps=fps,
        fps_rational=fps_rational,
        duration=duration,
        declared_reader=read_declared,
        packet_reader=read_packets,
    )
