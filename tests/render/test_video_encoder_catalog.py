"""The speed row and the command builder must come from one table, and an upgrade must not change a render.

Two failures this pins. (1) The row offered libx264's five class names for every codec while the
builder mapped them to different tokens per encoder - so NVENC showed `placebo` and ran `-preset p7`,
and VP9 showed `medium` and ran `-preset medium`, an option libvpx-vp9 does not define (measured on
the bundled ffmpeg: `-preset nonsense` exits 0, the flag is ignored). (2) Every existing settings.txt
stores a class name, so the mapping class -> token must stay exactly what the old builder produced;
otherwise an upgrade silently re-encodes at a different speed.

The last test reads the page with `ast` instead of building a window (the same choice
`test_settings_domain_matches_control.py` makes): every encoder the row offers must exist here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.models import VideoEncoderCatalog as catalog

PAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "pages" / "encoder_options.py"

#: What the builder produced for a stored class before this table existed. bytes, not taste.
OLD_BUILDER = {
    "libx264": {"fastest": "veryfast", "fast": "fast", "medium": "medium", "slow": "slow", "placebo": "placebo"},
    "libx265": {"fastest": "veryfast", "fast": "fast", "medium": "medium", "slow": "slow", "placebo": "placebo"},
    "av1": {"fastest": "13", "fast": "12", "medium": "8", "slow": "4", "placebo": "0"},
    "x264_nvenc": {"fastest": "p1", "fast": "p2", "medium": "p4", "slow": "p6", "placebo": "p7"},
    "x265_nvenc": {"fastest": "p1", "fast": "p2", "medium": "p4", "slow": "p6", "placebo": "p7"},
    "av1_nvenc (40 series and up)": {"fastest": "p1", "fast": "p2", "medium": "p4", "slow": "p6", "placebo": "p7"},
}


@pytest.mark.parametrize("codec", sorted(OLD_BUILDER))
def test_an_upgrade_keeps_the_speed_a_render_had(codec):
    for klass, token in OLD_BUILDER[codec].items():
        assert catalog.coerce(codec, klass) == token, f"{codec}: {klass} changed meaning"


def test_every_class_is_still_a_storable_value():
    for klass in catalog.SPEED_CLASSES:
        assert klass in catalog.stored_values()


def test_the_row_is_fastest_first_and_each_rung_round_trips():
    for codec in ("libx264", "vp9", "av1", "x265_nvenc", "av1_nvenc (40 series and up)"):
        rows = catalog.options(codec)
        assert rows, codec
        assert all(label == value for label, value in rows), codec
        for _label, value in rows:
            assert catalog.coerce(codec, value) == value, f"{codec} does not accept its own rung {value}"


def test_nvenc_offers_the_real_presets_not_x265s_classes():
    assert [value for _label, value in catalog.options("x265_nvenc")] == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
    assert [value for _label, value in catalog.options("av1_nvenc (40 series and up)")][-1] == "p7"


def test_vp9_uses_cpu_used_because_libvpx_has_no_preset():
    args = catalog.option_args("vp9", "medium")
    assert "-preset" not in args
    assert args == ["-deadline", "good", "-cpu-used", "4"]


def test_a_codec_without_a_speed_control_produces_no_args():
    for codec in ("prores", "ffv1", "utvideo"):
        assert catalog.option_args(codec, "medium") == [], codec
        assert catalog.options(codec) == [], codec
        assert catalog.has_speed(codec) is False


def test_the_ffmpeg_name_is_what_goes_on_the_command_line():
    assert catalog.ffmpeg_name("x265_nvenc") == "hevc_nvenc"
    assert catalog.ffmpeg_name("av1") == "libsvtav1"
    assert catalog.ffmpeg_name("av1_nvenc (40 series and up)") == "av1_nvenc"
    # either spelling resolves (`libvpx-vp9` is the ffmpeg name of the stored `vp9`)
    assert catalog.spec("libvpx-vp9") is catalog.spec("vp9")
    # an encoder this build does not carry is passed through, never invented
    assert catalog.ffmpeg_name("x264_vaapi") == "x264_vaapi"
    assert catalog.spec("x264_vaapi") is None
    assert catalog.option_args("x264_vaapi", "medium") == []


def test_a_hand_edited_value_lands_on_the_default_rung():
    for codec in ("libx264", "vp9", "av1", "x264_nvenc"):
        assert catalog.coerce(codec, "9") in [value for _label, value in catalog.options(codec)]
        assert catalog.coerce(codec, "") in [value for _label, value in catalog.options(codec)]
        assert catalog.coerce(codec, "MEDIUM") in [value for _label, value in catalog.options(codec)]


def test_the_builder_matches_one_spelling_per_encoder():
    assert catalog.key("av1_nvenc (40 series and up)") == "av1_nvenc"
    assert catalog.key("x265_nvenc") == "x265_nvenc"
    assert catalog.key("libvpx-vp9") == "vp9"
    # an encoder this build does not carry keeps its own name, so its own arm still runs
    assert catalog.key("x264_vaapi") == "x264_vaapi"


def _run_positions(command: list[str], args: list[str]) -> list[int]:
    """Every index at which `args` appears as a contiguous run in `command`."""
    return [
        start for start in range(len(command) - len(args) + 1)
        if command[start:start + len(args)] == args
    ]


@pytest.mark.parametrize("codec", sorted(catalog.ENCODERS))
def test_the_builder_runs_the_ladder_token_the_row_shows(codec):
    """The row and the command must agree RUNG BY RUNG, not only in shape.

    The seam this pins was unowned in the first wave: the row was rebuilt from the catalog while the builder
    still matched the five legacy class names, so choosing `veryslow` or `p1` ran the builder's own `medium`
    instead - the row would have offered values the encoder never received.
    """
    from src.media.GenerateFFMpegCommand import FFMpegCommand

    for _label, token in catalog.options(codec):
        command = FFMpegCommand(codec, token, "High", "yuv420p", False, None, None, None).build_command()
        expected = catalog.option_args(codec, token)
        assert _run_positions(command, expected), (
            f"{codec}/{token}: the command does not carry {expected}: {' '.join(command)}")
        # and no OTHER preset flag slipped in: exactly one occurrence of the option
        option = expected[0]
        assert command.count(option) == 1, (
            f"{codec}/{token}: {option} appears {command.count(option)} times: {' '.join(command)}")


@pytest.mark.parametrize("codec", ("prores", "ffv1", "utvideo"))
def test_a_codec_without_a_speed_control_carries_no_speed_flag(codec):
    from src.media.GenerateFFMpegCommand import FFMpegCommand

    command = FFMpegCommand(codec, "medium", "High", "yuv420p", False, None, None, None).build_command()
    for flag in ("-preset", "-cpu-used", "-deadline"):
        assert flag not in command, f"{codec} carries {flag}: {' '.join(command)}"


def test_every_encoder_the_settings_row_offers_exists_in_the_table():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    offered: list[str] = []
    for node in ast.walk(tree):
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
            offered.append(text.value)
    assert offered, "encoderOptions no longer names its encoders in `self.encoder.setItemText`; move this pin"
    missing = [name for name in offered if catalog.spec(name) is None]
    assert missing == [], f"the row offers encoders the table cannot answer for: {missing}"
