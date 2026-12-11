"""The encoder command must not carry the source's colour tags as OUTPUT options.

What was measured (2026-12-08, bundled ffmpeg N-117060-gfec6a8df31): the builder prepended
`-color_primaries`, `-color_trc` and `-colorspace` to the encoder arguments, which in the final
command sit AFTER `-i` - i.e. they are output options. On an untagged raw pipe plus
`-colorspace bt709` after `-i`, ffmpeg inserts `auto_scale_0` and swscale logs "YUV color matrix
differs for YUV->YUV, using intermediate RGB to convert": a per-frame RGB round trip paid for a
metadata claim. The same encode without the flag has no filter at all, and the container still
reads `bt709` because `FFmpegBuffers._color_tags()` already declares the tags on the INPUT side
of the pipe (`test_color_pipe.py` pins that side). So the output-side copy adds nothing when the
two agree and costs a conversion when the source declares nothing.

The HDR params path stays: `-x265-params` / `-x264-params` carry the source's matrix/primaries/
transfer for the encoder's own SEI, and that is the only colour declaration the command keeps.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.media.GenerateFFMpegCommand import FFMpegCommand

PAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "pages" / "encoder_options.py"

#: The three options that describe the OUTPUT when they follow `-i`, and that this builder must not emit.
OUTPUT_COLOR_OPTIONS = ("-colorspace", "-color_primaries", "-color_trc")

#: A source that declares all three, which is what `SettingsTab.updateFFMpegCommand` passes from the probe.
DECLARED = ("bt2020nc", "bt2020", "smpte2084")  # colour_space, primaries, transfer


def _encoders_the_row_offers() -> list[str]:
    """Every value the settings row's encoder combo carries, read from the page itself.

    Read with `ast` so the pin follows the row instead of a second hand-kept list (the same choice
    `test_video_encoder_catalog.py` makes). A row that stops naming its items fails here loudly.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(PAGE.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if getattr(func, "attr", "") != "setItemText":
            continue
        if getattr(getattr(func, "value", None), "attr", "") != "encoder":
            continue
        if len(node.args) < 2:
            continue
        text = node.args[1]
        if isinstance(text, ast.Constant) and isinstance(text.value, str):
            found.append(text.value)
    assert found, "encoderOptions no longer names its encoders in `self.encoder.setItemText`; move this pin"
    return found


OFFERED = _encoders_the_row_offers()


def _command(encoder: str, *, hdr: bool = True, quality: str = "Medium",
             pix_fmt: str = "yuv420p10le") -> list[str]:
    space, primaries, transfer = DECLARED
    return FFMpegCommand(
        encoder, "medium", quality, pix_fmt, hdr, space, primaries, transfer,
    ).build_command()


@pytest.mark.parametrize("encoder", OFFERED)
@pytest.mark.parametrize("hdr", [True, False])
def test_no_output_colour_option_for_any_encoder_the_row_offers(encoder, hdr):
    """With a source that declares space, primaries and transfer, none of the three may be an
    output option - not for software, NVENC, intra-only or HDR encoders."""
    command = _command(encoder, hdr=hdr)
    carried = [option for option in OUTPUT_COLOR_OPTIONS if option in command]
    assert carried == [], (
        f"{encoder} (hdr={hdr}) puts {carried} on the command line after the input: "
        f"{' '.join(command)}")


@pytest.mark.parametrize("encoder", OFFERED)
def test_pixel_format_audio_and_subtitles_still_land(encoder):
    """The fix removes colour tokens and nothing else: the depth and the copied tracks stay."""
    command = _command(encoder)
    assert command[-6:] == ["-pix_fmt", "yuv420p10le", "-c:a", "copy", "-c:s", "copy"], command


@pytest.mark.parametrize("encoder,params_option", [("libx264", "-x264-params"), ("libx265", "-x265-params")])
def test_hdr_params_keep_the_source_colour_description(encoder, params_option):
    """The encoder's own SEI is where the description belongs, and its text is byte-pinned."""
    space, primaries, transfer = DECLARED
    command = _command(encoder, hdr=True)
    assert params_option in command, command
    params = command[command.index(params_option) + 1]
    assert params == f'"hdr-opt=1:colorprim={primaries}:transfer={transfer}:colormatrix={space}"', params


@pytest.mark.parametrize("encoder", ["libx264", "libx265"])
def test_non_hdr_x26x_carries_no_colour_description_at_all(encoder):
    """SDR has no SEI path here, and the output-side options are gone, so nothing colour-shaped remains."""
    command = _command(encoder, hdr=False)
    assert all(option not in command for option in OUTPUT_COLOR_OPTIONS), command
    assert not any("colorprim=" in token or "transfer=" in token or "colormatrix=" in token
                   for token in command), command
