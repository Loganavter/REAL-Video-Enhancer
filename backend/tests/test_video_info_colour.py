"""The colour facts the pane reads: range, space, primaries, transfer, from ffmpeg's own stream line.

Every one of the four is read from the ONE block ffmpeg prints as `(range, matrix/primaries/transfer,
siting)`. Two bugs came from parsing that line piecemeal: `check_color_opt("Space")` dereferenced
`stream_line_2` - the SECOND video-stream line - so on the normal single-stream input it raised and the
facts card said `Color Space: None` for a PQ clip whose ffprobe says `bt2020nc`; and `get_color_range`
split on the line's FIRST `(`, which is the codec profile, so `hevc (Main 10)` answered `main 10` and a
declared `tv` was dropped for the caller's default (both measured 2026-12-09).

The lines below are copied verbatim from `ffmpeg -hide_banner -i <file>` on this host; the parser is
pure string work, so the test needs no clip and no process.
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from src.utils.video_info import FFMpegInfoWrapper, parse_colour_block  # noqa: E402

#: `yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive)` - a PQ clip.
PQ_LINE = ("Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive), "
           "2880x2160 [SAR 1:1 DAR 4:3], 23.98 fps, 23.98 tbr, 1k tbn")
#: The same colour block behind the `ffv1 (c)` profile, the line the old parser reached through a
#: special-cased `1,` split token.
FFV1_PQ_LINE = ("Stream #0:0: Video: ffv1 (c), yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive), "
                "2880x2160 [SAR 1:1 DAR 4:3], 23.98 fps, 23.98 tbr, 1k tbn")
#: `yuv420p10le(tv, bt709/unknown/unknown, progressive)` - a 10-bit SDR clip.
SDR10_LINE = ("Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt709/unknown/unknown, progressive), "
              "2880x2160 [SAR 1:1 DAR 4:3], 23.98 fps, 23.98 tbr, 1k tbn")
#: Untagged 8-bit: ffmpeg prints the pixel format alone.
UNTAGGED_LINE = ("Stream #0:0: Video: h264 (High), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], "
                 "23.98 fps, 23.98 tbr, 1k tbn")
#: Full range, JPEG's `pc`; the transfer tags are printed as placeholders.
FULL_RANGE_LINE = ("Stream #0:0: Video: h264 (High 4:4:4 Predictive), yuvj420p(pc, bt470bg/unknown/unknown, progressive), "
                   "1920x1080, 25 fps, 25 tbr, 1k tbn")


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
    """`yuv420p(progressive)` names no range and no tags: all four answers are None, one block read."""
    probe = _probe(UNTAGGED_LINE)
    assert probe.get_color_range() is None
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
    from src.media.video_probe import is_hdr_signal as app_rule
    from src.io.ffmpeg_write import is_hdr_signal as writer_rule

    # One SOURCE FILE, not one module object: the app imports it as `backend.src...`, the backend as `src...`,
    # so Python builds two module objects from the same definition. The file is the claim that matters.
    source = inspect.getsourcefile(color_signal.is_hdr_signal)
    assert inspect.getsourcefile(app_rule) == source
    assert inspect.getsourcefile(writer_rule) == source
    assert inspect.getsource(color_signal).count("def is_hdr_signal") == 1
# --- the range: the one field that was read from the WRONG parentheses ---------------------------------


def test_the_declared_range_survives_the_codec_profile() -> None:
    """`hevc (Main 10)` opens the line with parentheses that state a profile, not a range.

    Reading the first `(` answered `main 10`, so the declared `tv` was dropped and the caller fell back
    to its own default (measured 2026-12-09).
    """
    probe = _probe(PQ_LINE)
    assert probe.get_color_range() == "tv"


def test_an_untagged_stream_answers_none_for_every_colour_fact() -> None:
    """The same line read through the block: four Nones, and no invented siting beyond what ffmpeg printed."""
    block = _probe(UNTAGGED_LINE).colour_block()
    assert (block.range, block.space, block.primaries, block.transfer) == (None, None, None, None)
    assert block.siting == "progressive"


def test_the_ffv1_line_answers_the_range_from_the_same_block() -> None:
    """The ffv1 line used to need its own `1,` split token; the block parse does not care about the codec."""
    probe = _probe(FFV1_PQ_LINE)
    assert probe.get_color_range() == "tv"


def test_the_ffv1_line_answers_exactly_what_the_hevc_line_answers() -> None:
    hevc = _probe(PQ_LINE)
    ffv1 = _probe(FFV1_PQ_LINE)
    assert ffv1.colour_block() == hevc.colour_block()
    assert (ffv1.get_color_range(), ffv1.get_color_space(), ffv1.get_color_primaries(),
            ffv1.get_color_transfer()) == ("tv", "bt2020nc", "bt2020", "smpte2084")


def test_the_four_colour_facts_come_from_the_one_block() -> None:
    """Range, space, primaries and transfer are four answers to one parse, so they cannot disagree."""
    probe = _probe(PQ_LINE)
    block = probe.colour_block()
    assert (probe.get_color_range(), probe.get_color_space(), probe.get_color_primaries(),
            probe.get_color_transfer()) == ("tv", "bt2020nc", "bt2020", "smpte2084")
    assert (block.range, block.space, block.primaries, block.transfer) == (
        probe.get_color_range(), probe.get_color_space(), probe.get_color_primaries(), probe.get_color_transfer())


def test_a_full_range_stream_answers_pc() -> None:
    probe = _probe(FULL_RANGE_LINE)
    assert probe.get_color_range() == "pc"


# --- the parser itself, on its own --------------------------------------------------------------------


def test_a_codec_profile_group_is_not_a_colour_block() -> None:
    """`(Main 10)`, `(High)` and `(c)` share the parentheses but declare nothing about colour."""
    assert parse_colour_block("Stream #0:0: Video: hevc (Main 10), yuv420p, 1920x1080, 25 fps") is None
    assert parse_colour_block("Stream #0:0: Video: ffv1 (c), yuv420p, 1920x1080, 25 fps") is None
    assert parse_colour_block(None) is None


def test_ffmpeg_placeholders_answer_none_not_a_word() -> None:
    """`unknown` is printed like a tag; it is the absence of one."""
    block = parse_colour_block("Stream #0:0: Video: hevc (Main), "
                               "yuv420p10le(unknown, unknown/unknown/unknown, unknown), 1920x1080, 25 fps")
    assert block is not None
    assert (block.range, block.space, block.primaries, block.transfer) == (None, None, None, None)


def test_the_range_aliases_land_on_the_pair_swscale_takes() -> None:
    """`limited`/`full`/`jpeg` are ffmpeg's other spellings; every caller takes `tv` or `pc`."""
    limited = parse_colour_block("Stream #0:0: Video: hevc (Main), yuv420p(limited, bt709/bt709/bt709, progressive), 1x1")
    full = parse_colour_block("Stream #0:0: Video: hevc (Main), yuv420p(jpeg, bt709/bt709/bt709, progressive), 1x1")
    assert limited is not None and limited.range == "tv"
    assert full is not None and full.range == "pc"
