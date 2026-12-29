"""The encoded stream is described by the SOURCE, not by a toggle or a hard-coded encoder line.

What was measured (2026-12-09, the user's `clip1.mov`, MediaInfo: bt709, 10-bit HEVC): with `--hdr_mode` the
pipe was `rgb48le`/bt2020 while the encoder line said bt709, so ffmpeg inserted a matrix conversion on the CPU -
frame 73.9 ms against 29.5 with the flag off, and the file's HDR tags lied about its own pixels. A control on plain
ffmpeg reproduced it: the same write with `bt709` output cost 74.5 ms/frame, with `bt2020nc` 13.2 ms/frame.

The four rules pinned here:

* R3 - the output's colour tags come from the source; a line that names them is respected for SDR and loses to a real
  HDR signal, and either disagreement is logged ONCE with its CPU-conversion cost;
* R4 - `-pix_fmt` comes from the source depth unless the line names one;
* R2 - HDR is PQ/HLG with bt2020 primaries, never the bit depth (`test_video_probe.py` pins the helper);
* R5 - when the tags agree, the command carries no colour `scale`/`format` filter.

Pure argument-list tests: no ffmpeg, no GPU, no torch/cv2. `object.__new__` skips `FFmpegWrite.__init__`, which
opens the log and spawns the encoder.
"""

from __future__ import annotations

import io

import pytest


from backend.rve_backend.io import ffmpeg_write as FB  # noqa: E402
from backend.rve_backend.utils.encoders import EncoderSettings

TAG_OPTIONS = ("-colorspace", "-color_primaries", "-color_trc")


def _writer(*, color_space=None, color_primaries=None, color_transfer=None, color_range=None,
            hdr_mode=False, high_bitdepth=False, pixel_format="yuv420p",
            custom_encoder="-c:v libx264 -crf 18", pipe=None) -> FB.FFmpegWrite:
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
    writer.pixelFormat = pixel_format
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
    writer.video_encoder = EncoderSettings("libx264")
    writer.audio_encoder = EncoderSettings("aac", "audio")
    writer.subtitle_encoder = EncoderSettings("srt", "subtitle")
    writer.preview = False
    # `__init__` opens the log; `__del__` closes it. `command()` only builds the list.
    writer.ffmpeg_log = io.StringIO()
    return writer


from qt_test_helpers import output_options as _output_options


def _values(command: list[str], option: str) -> list[str]:
    tokens = _output_options(command)
    return [tokens[index + 1] for index, token in enumerate(tokens) if token == option]


def test_a_bt709_8bit_source_gets_bt709_tags(tmp_path):
    """(a) A source that declares bt709 and an encoder line with no colour options -> bt709 on all three."""
    writer = _writer(color_space="bt709", color_primaries="bt709", color_transfer="bt709",
                     color_range="tv", pipe="yuv420p")
    command = writer.command()

    assert _values(command, "-colorspace") == ["bt709"]
    assert _values(command, "-color_primaries") == ["bt709"]
    assert _values(command, "-color_trc") == ["bt709"]
    assert _values(command, "-color_range") == ["tv"]
    assert _values(command, "-pix_fmt") == ["yuv420p"]


def test_a_bt709_10bit_source_keeps_its_tags_and_gets_10bit_output():
    """(b) The depth is the SOURCE's fact: the same line, but the encoder gets a 10-bit format."""
    writer = _writer(color_space="bt709", color_primaries="bt709", color_transfer="bt709",
                     color_range="tv", high_bitdepth=True, pixel_format="yuv420p",
                     pipe="yuv420p10le")
    command = writer.command()

    assert _values(command, "-colorspace") == ["bt709"]
    assert _values(command, "-color_primaries") == ["bt709"]
    assert _values(command, "-color_trc") == ["bt709"]
    assert _values(command, "-pix_fmt") == ["yuv420p10le"], (
        "a 10-bit source must not reach the encoder's 8-bit default")


def test_a_pq_source_beats_a_bt709_encoder_line_and_logs_it_once(monkeypatch):
    """(c) The source is PQ/bt2020: bt2020nc/bt2020/smpte2084, despite the line, plus ONE override line."""
    notices: list[str] = []
    monkeypatch.setattr(FB, "log", notices.append)
    writer = _writer(
        color_space="bt2020nc", color_primaries="bt2020", color_transfer="smpte2084",
        color_range="tv", hdr_mode=True, high_bitdepth=True, pipe="yuv420p10le",
        custom_encoder="-c:v libx265 -crf 18 -colorspace bt709 -color_primaries bt709 -color_trc bt709",
    )
    command = writer.command()

    # The line is passed verbatim (it is the user's encoder string); the SOURCE's tags are appended after it and the
    # last value is what ffmpeg applies. The line's own bt709 stays in place and no longer describes the output.
    assert _values(command, "-colorspace")[-1] == "bt2020nc"
    assert _values(command, "-color_primaries")[-1] == "bt2020"
    assert _values(command, "-color_trc")[-1] == "smpte2084"
    assert len(notices) == 1, notices
    line = notices[0].lower()
    assert "source" in line and "hdr" in line, line
    assert "smpte2084" in line or "2020" in line, line


def test_a_line_that_already_names_the_matching_tags_is_left_alone(monkeypatch):
    """(d) Nothing is added and nothing is duplicated when the line already describes the source."""
    notices: list[str] = []
    monkeypatch.setattr(FB, "log", notices.append)
    writer = _writer(
        color_space="bt709", color_primaries="bt709", color_transfer="bt709", color_range="tv",
        high_bitdepth=True, pixel_format="yuv420p",
        custom_encoder=("-c:v libx264 -crf 18 -colorspace bt709 -color_primaries bt709 "
                        "-color_trc bt709 -color_range tv -pix_fmt yuv420p10le"),
    )
    command = writer.command()

    output = _output_options(command)
    for option in TAG_OPTIONS + ("-color_range", "-pix_fmt"):
        assert output.count(option) == 1, f"{option} appears {output.count(option)} times on the output side: {output}"
    assert notices == [], notices


def test_a_source_with_no_tags_gets_the_pipeline_defaults_never_bt2020_for_sdr():
    """(e) An undeclared SDR source takes bt709; a source that declares bt709 is never reported as bt2020."""
    sdr = _writer(pipe="yuv420p").command()
    assert _values(sdr, "-colorspace") == ["bt709"]
    assert _values(sdr, "-color_primaries") == ["bt709"]
    assert _values(sdr, "-color_trc") == ["bt709"]
    assert not any("bt2020" in token for token in _output_options(sdr)), sdr

    # The HDR pipeline's own defaults (the caller already classified the source from its signal).
    hdr = _writer(hdr_mode=True, high_bitdepth=True, pipe="yuv420p10le").command()
    assert _values(hdr, "-colorspace") == ["bt2020nc"]
    assert _values(hdr, "-color_primaries") == ["bt2020"]
    assert _values(hdr, "-color_trc") == ["smpte2084"]


def test_matching_tags_do_not_add_a_colour_filter():
    """(R5) Input and output describing the same stream is metadata only: ffmpeg inserts no scale/format."""
    command = _writer(color_space="bt709", color_primaries="bt709", color_transfer="bt709",
                      color_range="tv", high_bitdepth=True, pipe="yuv420p10le").command()
    output = _output_options(command)
    assert not any("scale=" in token or token.startswith("format=") for token in output), output


def test_the_encoder_line_wins_for_sdr_but_the_cost_is_named_once(monkeypatch):
    """A deliberate SDR description in the line is respected; the log says ffmpeg now converts every frame."""
    notices: list[str] = []
    monkeypatch.setattr(FB, "log", notices.append)
    writer = _writer(
        color_space="bt709", color_primaries="bt709", color_transfer="bt709", color_range="tv",
        pipe="yuv420p",
        custom_encoder="-c:v libx264 -crf 18 -colorspace smpte170m -color_primaries smpte170m",
    )
    command = writer.command()

    assert _values(command, "-colorspace") == ["smpte170m"]
    assert _values(command, "-color_primaries") == ["smpte170m"]
    # The two tags the line leaves alone still come from the source.
    assert _values(command, "-color_trc") == ["bt709"]
    assert len(notices) == 1, notices
    assert "cpu" in notices[0].lower() and "conversion" in notices[0].lower(), notices[0]


def test_the_x265_sei_is_built_from_the_source_not_a_constant():
    """The encoder's own SEI used to hard-code bt2020/smpte2084; an HLG source must say arib-std-b67."""
    writer = _writer(custom_encoder=None, color_space="bt2020nc", color_primaries="bt2020",
                     color_transfer="arib-std-b67", color_range="tv",
                     hdr_mode=True, high_bitdepth=True, pipe="yuv420p10le")
    writer.video_encoder = EncoderSettings("libx265")
    command = writer.command()

    params = command[command.index("-x265-params") + 1]
    assert params == "hdr-opt=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc", params


def test_option_value_reads_both_spellings():
    assert FB.option_value("-colorspace bt709 -crf 18", "-colorspace") == "bt709"
    assert FB.option_value("-colorspace=bt709 -crf 18", "-colorspace") == "bt709"
    assert FB.option_value("-crf 18", "-colorspace") is None
    assert FB.option_value(None, "-colorspace") is None


@pytest.mark.parametrize("pipe,high", [
    ("yuv420p", False),
    ("yuv422p", False),
    ("yuv444p", False),
    ("yuv420p10le", True),
    ("yuv422p10le", True),
    ("yuv444p10le", True),
    ("p010le", True),
])
def test_pc_source_tag_clamps_to_tv_on_every_packed_yuv_pipe(monkeypatch, pipe, high):
    """The writer packs limited-range samples for every planar pipe, including 4:2:2/4:4:4."""
    notices: list[str] = []
    monkeypatch.setattr(FB, "log", notices.append)
    writer = _writer(color_space="bt709", color_primaries="bt709", color_transfer="bt709",
                     color_range="pc", high_bitdepth=high, pipe=pipe)
    command = writer.command()
    input_tags = command[:command.index("-i")]
    assert input_tags[input_tags.index("-color_range") + 1] == "tv"
    assert _values(command, "-color_range") == ["tv"]
    assert writer._source_colour_tags()["-color_range"] == "tv"
    assert any("packed YUV pipe" in line for line in notices), notices
    # A packed YUV input pipe must never get the RGB->YUV scale filter either.
    assert not any("scale=" in token for token in command)


@pytest.mark.parametrize("pipe,high", [("rgb24", False), ("rgb48le", True)])
def test_pc_source_tag_remains_pc_on_rgb_fallback_pipes(pipe, high):
    """An RGB fallback pipe really is full-range, so its source tag and output tag stay pc."""
    writer = _writer(color_space="bt709", color_primaries="bt709", color_transfer="bt709",
                     color_range="pc", high_bitdepth=high, pipe=pipe)
    command = writer.command()
    input_tags = command[:command.index("-i")]
    assert input_tags[input_tags.index("-color_range") + 1] == "pc"
    assert _values(command, "-color_range") == ["pc"]
    assert writer._source_colour_tags()["-color_range"] == "pc"


def test_the_source_description_falls_back_to_sdr_defaults():
    """A partially declared source fills only the missing fields, and SDR declarations never become HDR."""
    tags = FB.source_colour_description("bt709", None, None, None, False)
    assert tags == {"-colorspace": "bt709", "-color_primaries": "bt709",
                    "-color_trc": "bt709", "-color_range": "tv"}
    hdr = FB.source_colour_description(None, "bt2020", "smpte2084", None, False)
    assert hdr["-colorspace"] == "bt2020nc" and hdr["-color_primaries"] == "bt2020"
    # A bt709 declaration beside a stale HDR flag stays bt709.
    stale = FB.source_colour_description("bt709", "bt709", "bt709", "tv", True)
    assert stale["-colorspace"] == "bt709" and stale["-color_trc"] == "bt709"


def test_a_range_alone_does_not_override_the_hdr_defaults():
    """`tv` is what most SDR files declare; a range tag must not stop the HDR pipeline choosing its own tags."""
    tags = FB.source_colour_description(None, None, None, "tv", True)
    assert tags["-colorspace"] == "bt2020nc"
    assert tags["-color_trc"] == "smpte2084"


@pytest.mark.parametrize("transfer,primaries,expected", [
    ("smpte2084", "bt2020", True),
    ("arib-std-b67", "bt2020", True),
    ("bt709", "bt709", False),
    ("bt2020-10", "bt2020", False),
    ("smpte2084", "bt709", False),
])
def test_the_backend_hdr_signal_matches_the_gui_rule(transfer, primaries, expected):
    assert FB.is_hdr_signal(transfer, primaries) is expected


# --- the pipe format and output flags reach every stage, not only the upscaler ---------------------


class _FrameStub:
    """Just the fields and conversions `ensure_pipe_output_frame` reads or writes."""

    def __init__(self, *, yuv10_input=False, bytes_payload=None, yuv8_output=False,
                 yuv10_output=False, yuv10_matrix="bt709", yuv10_format="yuv420p10le"):
        self.yuv10_input = yuv10_input
        self._bytes = bytes_payload
        self.yuv8_output = yuv8_output
        self.yuv10_output = yuv10_output
        self.yuv10_matrix = yuv10_matrix
        self.yuv10_format = yuv10_format
        self.tensor_reads = 0
        self.tensor_sets = 0

    def get_frame_tensor(self):
        self.tensor_reads += 1
        return object()

    def set_frame_tensor(self, tensor):
        self.tensor_sets += 1
        self._bytes = None


def test_only_a_torch_stage_gets_the_8bit_yuv_pipe():
    """Every 8-bit path with a packable matrix uses yuv420p: torch stages on GPU, and
    no-model / ncnn / override rows through the generic NumPy packer. RVE_YUV8=0 and an
    unsupported declared matrix still keep rgb24."""
    common = dict(high_bitdepth=False, backend="pytorch", declared_color_space="bt709",
                  encoder_tag="x265_nvenc", env={})
    assert FB.resolve_pipe_pixel_format(torch_stage=True, **common) == "yuv420p"
    assert FB.resolve_pipe_pixel_format(torch_stage=False, **common) == "yuv420p"
    assert FB.resolve_pipe_pixel_format(torch_stage=True, backend="ncnn", high_bitdepth=False,
                                        declared_color_space="bt709", env={}) == "yuv420p"
    assert FB.resolve_pipe_pixel_format(torch_stage=True, override_upscale_scale=True, **common) == "yuv420p"
    assert FB.resolve_pipe_pixel_format(torch_stage=True, **dict(common, env={"RVE_YUV8": "0"})) == "rgb24"
    # matrix-aware contract: a supported non-bt709 declaration is packed with its own coefficients
    assert FB.resolve_pipe_pixel_format(torch_stage=True, **dict(common, declared_color_space="bt601")) == "yuv420p"
    # an unknown/unsupported matrix still keeps rgb24 so ffmpeg uses the declared tags
    assert FB.resolve_pipe_pixel_format(torch_stage=True, **dict(common, declared_color_space="unknown")) == "rgb24"
    # 10-bit keeps the 10-bit pipe regardless of the 8-bit guard
    assert FB.resolve_pipe_pixel_format(torch_stage=False, **dict(common, high_bitdepth=True)) == "yuv420p10le"


def test_an_8bit_rgb_frame_gets_the_yuv8_flag_only_for_a_yuv_pipe():
    frame = _FrameStub(bytes_payload=b"rgb")
    FB.ensure_pipe_output_frame(frame, False, "yuv420p")
    assert frame.yuv8_output is True and frame.yuv8_matrix == "bt709"
    assert frame.tensor_reads == 0 and frame.tensor_sets == 0
    assert frame._bytes == b"rgb", "bytes-only frames stay bytes; the host packer runs at get_frame_bytes"

    untouched = _FrameStub(bytes_payload=b"rgb")
    FB.ensure_pipe_output_frame(untouched, False, "yuv420p10le")   # writer reads rgb24
    assert untouched.yuv8_output is False
    assert untouched.tensor_reads == 0 and untouched._bytes == b"rgb"


def test_a_10bit_sdr_reader_frame_passes_its_packed_bytes_through():
    """It already carries planar yuv420p10le: no needless YUV -> RGB -> YUV round trip."""
    frame = _FrameStub(yuv10_input=True, bytes_payload=b"yuv420p10le")
    FB.ensure_pipe_output_frame(frame, True, "yuv420p10le", "bt709")
    assert frame.yuv10_output is True and frame.yuv10_format == "yuv420p10le"
    assert frame.yuv10_matrix == "bt709"
    assert frame.tensor_reads == 0 and frame._bytes == b"yuv420p10le"


def test_10bit_interpolated_and_hdr_frames_are_packed_with_the_source_matrix():
    frame = _FrameStub(bytes_payload=b"rgb48")
    FB.ensure_pipe_output_frame(frame, True, "yuv420p10le", "bt2020")
    assert frame.yuv10_output is True and frame.yuv10_matrix == "bt2020"
    assert frame.yuv10_format == "yuv420p10le"
    assert frame.tensor_sets == 1 and frame._bytes is None

    # an upscaler frame that already carries the right flags is returned untouched
    packed = _FrameStub(yuv10_output=True, yuv10_matrix="bt2020", yuv10_format="yuv420p10le")
    FB.ensure_pipe_output_frame(packed, True, "yuv420p10le", "bt2020")
    assert packed.tensor_reads == 0
