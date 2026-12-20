"""Guard A: the declared value is the source, and every consumer says the same thing.

The plan's invariant (2026-12-09): a delivery format declared as `yuv420p10le` must not be reported as
`yuv420p` by a consumer that re-derived it. The audit found that exact shape - the facts card recomputed the
depth from the HDR flag while the encoder line got it from the source - so this test compares the DECLARATION
with every consumer that shows it, and names the first one that disagrees.

What is compared, for one clip and one configuration:

  plan.pixel_format                     the declared delivery format
  describe_encode(command)              what the effective encoder line states
  render_command.build_command(argv)    what the backend is launched with
  the facts card's Pixel Format cell    what the window shows
  the facts card's Bit Depth cell       what the window shows
  probe.get_bit_depth() vs source_bit_depth()   the two rules that must agree on one name

The test uses the real page and the real builders; only the probe's facts are injected, because a probe would
spawn a process for a file the test does not need.
"""
from __future__ import annotations

import shlex
import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {"brand_raw": "unknown"}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.media.encode_plan import SourceFacts, describe_encode, resolve_encode_plan  # noqa: E402
from src.media.video_probe import source_bit_depth  # noqa: E402

#: A 10-bit bt709 clip with auto-HDR ON and the combo at its 8-bit default: the delivery is the combo's
#: format (the resolver no longer upgrades behind the user's choice, 2026-12-13), and the tags are the
#: source's. This is the configuration where the card used to say `8 bit` beside a 10-bit line.
SETTINGS = {"encoder": "hevc_nvenc", "video_encoder_speed": "p1", "video_quality": "10",
            "video_pixel_format": "yuv420p", "auto_hdr_mode": "True", "encoder_command": ""}
SOURCE = SourceFacts(pixel_format="yuv420p10le", color_space="bt709",
                     color_primaries="bt709", color_transfer="bt709")


class _Any:
    def __contains__(self, _item) -> bool:
        return True


class _Allowed(dict):
    def __missing__(self, _key):
        return _Any()


class _Values(dict):
    """Every settings key exists: the builder reads twenty, and a missing one is not what this test asserts."""

    def __missing__(self, _key):
        return "False"


class _Settings:
    def __init__(self, values: dict) -> None:
        self.settings = _Values(values)
        self.allowedSettings = _Allowed()


def test_the_plan_the_line_and_the_backend_argv_declare_one_format(monkeypatch) -> None:
    plan = resolve_encode_plan(_Settings(SETTINGS), SOURCE)
    line = plan.command_line()

    # 1. what the plan declares and what the line states are the same fact, read two ways: the combo's
    # 8-bit choice, NOT upgraded behind it despite the 10-bit source.
    facts = describe_encode(line)
    assert plan.pixel_format == "yuv420p", plan.pixel_format
    assert facts.pixel_format == plan.pixel_format, (facts.pixel_format, plan.pixel_format)
    assert facts.bit_depth == plan.bit_depth == 8, (facts.bit_depth, plan.bit_depth)

    # 2. the backend argv carries that same name in its encoder string
    from src.ui.render import render_command

    from src.ui.render.RenderQueue import RenderOptions

    options = RenderOptions(
        inputFile="clip.mkv", outputPath="out.mkv", videoWidth=1920, videoHeight=1080, videoFps=24.0,
        tilingEnabled=False, tilesize="", videoFrameCount=495, backend="pytorch (cuda)", modelScale=2,
        interpolateTimes=1, benchmarkMode=False, sloMoMode=False, dyanmicScaleOpticalFlow=False,
        ensemble=False, encoderCommand=line, hdrMode=plan.hdr)

    argv = render_command.build_command(
        options,
        _Settings({**SETTINGS, "auto_border_cropping": "False", "dynamic_tensorrt_engine": "False",
                   "scene_change_detection_enabled": "False", "ncnn_gpu_id": "0", "pytorch_gpu_id": "0",
                   "precision": "auto", "tensorrt_optimization_level": "5"}),
        is_overwrite=True, notice=lambda _m: None)
    encoder_text = argv[argv.index("--custom_encoder") + 1]
    encoder_tokens = shlex.split(encoder_text)
    assert encoder_tokens[encoder_tokens.index("-pix_fmt") + 1] == "yuv420p", encoder_text


def test_the_facts_card_shows_the_declared_format_and_depth(qapp) -> None:
    """The card is the consumer that lied: it recomputed the depth from the HDR flag."""
    from test_encoder_row_label import VALUES, _page, _settle   # bare name: every group dir is on sys.path

    plan = resolve_encode_plan(_Settings(SETTINGS), SOURCE)
    page = _page(qapp)
    values = dict(VALUES)
    values["Pixel Format:"] = (SOURCE.pixel_format, plan.pixel_format)
    values["Bit Depth:"] = (f"{SOURCE.bit_depth} bit", f"{plan.bit_depth} bit")
    page.set_video_info(values)
    _settle(qapp)

    shown_format = page.infoFactValues["Pixel Format:"].text()
    shown_depth = page.infoFactValues["Bit Depth:"].text()
    # in == out, so the cell states ONE value, and it is the declared one
    assert plan.pixel_format in shown_format, (shown_format, plan.pixel_format)
    expected_depth = (
        f"{plan.bit_depth} bit" if SOURCE.bit_depth == plan.bit_depth
        else f"{SOURCE.bit_depth} bit → {plan.bit_depth} bit"
    )
    assert shown_depth == expected_depth, (shown_depth, plan.bit_depth)


@pytest.mark.parametrize("name, expected", [
    ("yuv420p", 8), ("yuv420p10le", 10), ("p010le", 10), ("yuv420p12le", 12), ("rgb48le", 16),
])
def test_the_two_depth_rules_agree_on_one_name(name, expected) -> None:
    """`get_bit_depth` (`p10le?10:8`) and `source_bit_depth` disagreed; one of them decided the pipe."""
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "backend"))
    from src.utils.ffprobe import parse_probe_document
    from src.utils.video_info import FFMpegInfoWrapper

    class _SnapshotProbe:
        def __init__(self, snapshot):
            self._snapshot = snapshot

        def snapshot(self):
            return self._snapshot

        def declared_frame_count(self):
            return None

        def packet_count(self, **_kwargs):
            return None

        def has_pts_gaps(self, **_kwargs):
            return None

    document = {
        "format": {"format_name": "matroska,webm"},
        "streams": [{
            "codec_type": "video", "codec_name": "hevc", "width": 1920, "height": 1080,
            "pix_fmt": name,
        }],
    }
    snapshot = parse_probe_document(document, probe_version="test")
    assert snapshot is not None
    probe = FFMpegInfoWrapper("clip.mkv", probe=_SnapshotProbe(snapshot))

    assert source_bit_depth(name) == expected
    assert probe.get_bit_depth() == expected, f"the probe answered {probe.get_bit_depth()} for {name}"
