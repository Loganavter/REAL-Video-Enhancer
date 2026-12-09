"""The colour facts the pane reads: space, primaries, transfer, from ffmpeg's own stream line.

Pinned because one field was silently `None` for EVERY one-stream file: `check_color_opt("Space")`
dereferenced `stream_line_2` - the SECOND video-stream line - before falling back, so on the normal
single-stream input it raised, the parse returned None, and the facts card said `Color Space: None`
for a PQ clip whose ffprobe says `bt2020nc` (measured 2026-12-09).

The lines below are copied verbatim from `ffmpeg -hide_banner -i <file>` on this host; the parser is
pure string work, so the test needs no clip and no process.
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from src.utils.video_info import FFMpegInfoWrapper  # noqa: E402

#: `yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive)` - a PQ clip.
PQ_LINE = ("Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive), "
           "2880x2160 [SAR 1:1 DAR 4:3], 23.98 fps, 23.98 tbr, 1k tbn")
#: `yuv420p10le(tv, bt709/unknown/unknown, progressive)` - a 10-bit SDR clip.
SDR10_LINE = ("Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt709/unknown/unknown, progressive), "
              "2880x2160 [SAR 1:1 DAR 4:3], 23.98 fps, 23.98 tbr, 1k tbn")
#: Untagged 8-bit: ffmpeg prints the pixel format alone.
UNTAGGED_LINE = ("Stream #0:0: Video: h264 (High), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], "
                 "23.98 fps, 23.98 tbr, 1k tbn")


def _probe(stream_line: str, stream_line_2: str | None = None) -> FFMpegInfoWrapper:
    """A wrapper with the line(s) an ffmpeg run would have produced, without running one."""
    probe = object.__new__(FFMpegInfoWrapper)
    probe.stream_line = stream_line
    probe.stream_line_2 = stream_line_2
    probe.ffmpeg_output_stripped = stream_line.lower()
    probe.ffmpeg_output_raw = stream_line
    return probe


def test_a_pq_stream_names_its_matrix() -> None:
    probe = _probe(PQ_LINE)
    assert probe.get_color_space() == "bt2020nc"
    assert probe.get_color_primaries() == "bt2020"
    assert probe.get_color_transfer() == "smpte2084"
    assert probe.is_hdr() is True


def test_a_ten_bit_sdr_stream_names_709_and_leaves_the_unknown_tags_empty() -> None:
    probe = _probe(SDR10_LINE)
    assert probe.get_color_space() == "bt709"
    assert probe.get_color_primaries() is None, "ffmpeg printed 'unknown'; the card must not invent a primaries tag"
    assert probe.get_color_transfer() is None
    assert probe.is_hdr() is False


def test_an_untagged_stream_answers_none_rather_than_a_default() -> None:
    probe = _probe(UNTAGGED_LINE)
    assert probe.get_color_space() is None
    assert probe.get_color_primaries() is None
    assert probe.get_color_transfer() is None
    assert probe.is_hdr() is False


def test_a_second_stream_line_does_not_shadow_the_first() -> None:
    """`stream_line_2` is a legacy shape; when it is present the first line must still answer.

    Its own colour fragment reads `tv`, which is not a matrix, so the parse falls back to `stream_line`
    where the primaries and transfer already look - and that is the line the card has to trust.
    """
    probe = _probe(PQ_LINE, PQ_LINE)
    assert probe.get_color_space() == "bt2020nc"


def test_hdr_is_the_signal_not_a_substring() -> None:
    """`bt2020` in the text used to mean HDR; a bt2020 clip with an SDR transfer is wide-gamut SDR.

    Measured 2026-12-09: `is_hdr` searched the ffmpeg text for `bt2020`, and `getCurrentRenderOptions` fed
    that verdict into the pipeline decision - the clip ran the HDR path while the facts card said SDR.
    """
    cases = {
        # (transfer, primaries): expected
        ("smpte2084", "bt2020"): True,       # PQ
        ("arib-std-b67", "bt2020"): True,    # HLG
        ("bt2020-10", "bt2020"): False,      # wide-gamut SDR - the one the substring got wrong
        ("bt709", "bt709"): False,
    }
    for (transfer, primaries), expected in cases.items():
        line = (f"Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/{primaries}/{transfer}, "
                f"progressive), 1920x1080")
        probe = _probe(line)
        assert probe.is_hdr() is expected, f"{transfer}/{primaries} answered {probe.is_hdr()}"


def test_one_definition_of_the_rule() -> None:
    """The app, the probe and the writer must not each state the pair test again."""
    import inspect

    from src.utils import color_signal
    from src.video_probe import is_hdr_signal as app_rule
    from src.io.ffmpeg_write import is_hdr_signal as writer_rule

    # One SOURCE FILE, not one module object: the app imports it as `backend.src...`, the backend as `src...`,
    # so Python builds two module objects from the same definition. The file is the claim that matters.
    source = inspect.getsourcefile(color_signal.is_hdr_signal)
    assert inspect.getsourcefile(app_rule) == source
    assert inspect.getsourcefile(writer_rule) == source
    assert inspect.getsource(color_signal).count("def is_hdr_signal") == 1
