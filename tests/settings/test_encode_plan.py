"""The encoder LINE is the one source for what will be encoded.

Every other reader - the facts card, the queue dialog, the report - used to recompute a number of its own,
and they disagreed: the card said `8 bit` beside a command carrying `-pix_fmt yuv420p10le` (2026-12-09).
The rule that replaced the second computation is `describe_encode`: read the effective line, whatever
spelling the encoder uses.

These cases are commands this app and its hardware paths really produce; the `format=` ones are the shape a
specific encoder uses instead of `-pix_fmt`, which is why a table of YUV names was the wrong instrument.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from src.media.encode_plan import describe_encode  # noqa: E402

NVENC_10_BIT_BT709 = ("-c:v hevc_nvenc -cq:v 10 -preset p1 -pix_fmt yuv420p10le "
                      "-colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a copy")
NVENC_PQ = ("-c:v hevc_nvenc -cq:v 10 -pix_fmt yuv420p10le -colorspace bt2020nc "
            "-color_primaries bt2020 -color_trc smpte2084")
VAAPI_P010 = "-c:v hevc_vaapi -vf scale_vaapi=format=p010le -color_primaries bt2020 -color_trc smpte2084"
QSXVPP_420P10LE = "-c:v hevc_qsv -vf vpp_qsv=format=420p10le"
X264_8_BIT = "-c:v libx264 -crf 18 -pix_fmt yuv420p"


def test_a_ten_bit_bt709_line_reads_ten_bits_and_not_hdr() -> None:
    facts = describe_encode(NVENC_10_BIT_BT709)
    assert facts.pixel_format == "yuv420p10le"
    assert facts.bit_depth == 10
    assert facts.hdr is False, "10 bits is not HDR; the transfer/primaries decide that"
    assert facts.color_space == "bt709"
    assert facts.color_primaries == "bt709"
    assert facts.color_transfer == "bt709"


def test_a_pq_line_is_hdr_and_names_its_matrix() -> None:
    facts = describe_encode(NVENC_PQ)
    assert (facts.pixel_format, facts.bit_depth) == ("yuv420p10le", 10)
    assert facts.hdr is True
    assert facts.color_space == "bt2020nc"
    assert facts.color_transfer == "smpte2084"


def test_a_hardware_encoder_that_names_its_format_in_a_filter() -> None:
    facts = describe_encode(VAAPI_P010)
    assert facts.pixel_format == "p010le"
    assert facts.bit_depth == 10
    assert facts.hdr is True


def test_the_same_format_spelled_without_the_yuv_prefix() -> None:
    """`420p10le` is how some encoders spell `yuv420p10le`; a name table would miss it."""
    facts = describe_encode(QSXVPP_420P10LE)
    assert facts.pixel_format == "420p10le"
    assert facts.bit_depth == 10


def test_an_eight_bit_line_reads_eight() -> None:
    facts = describe_encode(X264_8_BIT)
    assert (facts.pixel_format, facts.bit_depth, facts.hdr) == ("yuv420p", 8, False)


def test_an_unparsable_line_says_unknown_rather_than_guessing() -> None:
    facts = describe_encode("")
    assert facts.known is False
    assert facts.bit_depth is None, "an invented 8 bit is the defect this replaces"
