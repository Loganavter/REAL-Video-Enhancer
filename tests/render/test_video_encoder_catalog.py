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
    # VAAPI/QSV/AMF are carried now: token -> ffmpeg name, real speed ladder
    assert catalog.ffmpeg_name("x264_vaapi") == "h264_vaapi"
    assert catalog.spec("x264_vaapi") is not None
    assert catalog.option_args("x264_vaapi", "medium") == ["-quality", "4"]
    assert catalog.ffmpeg_name("hevc_qsv") == "hevc_qsv"
    assert catalog.ffmpeg_name("hevc_amf") == "hevc_amf"
    # an encoder this build does not carry is passed through, never invented
    assert catalog.ffmpeg_name("some_future_codec") == "some_future_codec"
    assert catalog.spec("some_future_codec") is None
    assert catalog.option_args("some_future_codec", "medium") == []


def test_tune_args_only_for_codecs_that_expose_a_tune():
    assert catalog.tune_args("x265_nvenc", "uhq") == ["-tune", "uhq"]
    assert catalog.tune_args("x264_nvenc", "uhq") == []  # h264 NVENC has no uhq rung
    assert catalog.tune_args("libx264", "grain") == ["-tune", "grain"]
    assert catalog.tune_args("vp9", "film") == ["-tune-content", "film"]
    assert catalog.tune_args("av1", "film") == []  # SVT-AV1 exposes no tune
    assert catalog.tune_args("hevc_qsv", "uhq") == []
    # the default (and anything unrecognized) passes no flag at all
    assert catalog.tune_args("x265_nvenc", "") == []
    assert catalog.tune_args("x265_nvenc", "bogus") == []
    assert catalog.has_tune("x265_nvenc") is True
    assert catalog.has_tune("prores") is False
    assert catalog.tune_options("prores") == []
    assert catalog.tune_options("hevc_amf") == []


def test_the_builder_carries_the_chosen_tune():
    from src.media.GenerateFFMpegCommand import FFMpegCommand

    command = FFMpegCommand(
        "x265_nvenc", "p4", "High", "yuv420p", False, None, None, None,
        video_tune="uhq").build_command()
    assert _run_positions(command, ["-tune", "uhq"]), " ".join(command)
    default = FFMpegCommand(
        "x265_nvenc", "p4", "High", "yuv420p", False, None, None, None).build_command()
    assert "-tune" not in default, " ".join(default)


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
    # The row is populated from this table (`_populate_encoders` iterates
    # `catalog.ENCODERS.values()`), so the offered set is the table by construction;
    # pin the wiring, not a literal list that would drift from it.
    source = PAGE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert "catalog.ENCODERS.values()" in source, (
        "encoderOptions no longer populates its row from the catalog; move this pin")
    assert any(
        isinstance(node, ast.Attribute) and node.attr == "ENCODERS" for node in ast.walk(tree))
    offered = [spec.ffmpeg_name for spec in catalog.ENCODERS.values()]
    missing = [name for name in offered if catalog.spec(name) is None]
    assert missing == [], f"the row offers encoders the table cannot answer for: {missing}"


def test_applicability_gates_the_hardware_encoders():
    """Inapplicable codecs are not offered instead of carrying a hint label."""
    # Software always applies, hardware facts or not.
    assert catalog.encoder_applicable("libx264") is True
    assert catalog.encoder_applicable("some_future_codec") is True
    # NVENC needs an NVIDIA card; AV1 NVENC additionally Ada (compute capability 8.9).
    assert catalog.encoder_applicable("x265_nvenc", compute_capability=(7, 5)) is True
    assert catalog.encoder_applicable("x265_nvenc") is False
    assert catalog.encoder_applicable("x265_nvenc", vendors={"nvidia"}) is True
    assert catalog.encoder_applicable("av1_nvenc", compute_capability=(8, 6)) is False
    assert catalog.encoder_applicable("av1_nvenc", compute_capability=(8, 9)) is True
    # VAAPI is the Linux Intel/AMD path: an NVIDIA DRM node is not a VAAPI encoder, and
    # Windows/macOS do not have VAAPI at all.
    assert catalog.encoder_applicable("x264_vaapi", vendors={"intel"}) is True
    assert catalog.encoder_applicable("x264_vaapi", vendors={"amd"}) is True
    assert catalog.encoder_applicable("x264_vaapi", vendors={"nvidia"}) is False
    assert catalog.encoder_applicable("x264_vaapi", vendors={"nvidia", "intel"}) is True
    assert catalog.encoder_applicable("x264_vaapi") is False
    assert catalog.encoder_applicable("x264_vaapi", vendors={"intel"}, platform="win32") is False
    # QSV is Intel's, AMF is AMD's; the vendor probe must name the vendor on both Linux and
    # Windows - a Windows NVIDIA host used to get both because `platform == "win32"` was a
    # blanket offer, which is why the row showed the whole catalog.
    assert catalog.encoder_applicable("hevc_qsv", vendors={"intel"}) is True
    assert catalog.encoder_applicable("hevc_qsv", vendors={"amd"}) is False
    assert catalog.encoder_applicable("hevc_qsv", vendors={"nvidia"}, platform="win32") is False
    assert catalog.encoder_applicable("hevc_qsv", platform="win32") is False
    assert catalog.encoder_applicable("hevc_qsv", vendors={"intel"}, platform="win32") is True
    assert catalog.encoder_applicable("hevc_amf", vendors={"amd"}) is True
    assert catalog.encoder_applicable("hevc_amf", vendors={"intel"}) is False
    assert catalog.encoder_applicable("hevc_amf", vendors={"nvidia"}, platform="win32") is False
    assert catalog.encoder_applicable("hevc_amf", platform="win32") is False
    assert catalog.encoder_applicable("hevc_amf", vendors={"amd"}, platform="win32") is True
    assert catalog.encoder_applicable("hevc_amf", vendors={"amd"}, platform="darwin") is False


def test_a_windows_nvidia_host_offers_only_software_and_nvenc():
    """The reported shape: Windows + RTX 4060 Ti showed every codec in the catalog."""
    offered = [
        name for name in catalog.ENCODERS
        if catalog.encoder_applicable(name, compute_capability=(8, 9),
                                      vendors={"nvidia"}, platform="win32")
    ]
    assert offered == [
        "libx264", "libx265", "vp9", "av1", "prores", "ffv1", "utvideo",
        "x264_nvenc", "x265_nvenc", "av1_nvenc",
    ], offered


def test_the_host_vendor_parser_reads_adapter_descriptions():
    from src.ui.system.GPUDetect import _parse_vendor_names

    assert _parse_vendor_names("NVIDIA GeForce RTX 4060 Ti") == {"nvidia"}
    assert _parse_vendor_names("Intel(R) UHD Graphics 630") == {"intel"}
    assert _parse_vendor_names("AMD Radeon RX 7900 XTX") == {"amd"}
    assert _parse_vendor_names("Advanced Micro Devices, Inc. Radeon") == {"amd"}
    assert _parse_vendor_names("NVIDIA GeForce RTX 4060 Ti\nIntel(R) UHD Graphics") == {"nvidia", "intel"}
    assert _parse_vendor_names("Microsoft Basic Display Adapter") == set()
    assert _parse_vendor_names(None) == set()


def test_host_gpu_vendors_reads_windows_registry_and_falls_back_to_nvidia_smi(monkeypatch):
    import src.ui.system.GPUDetect as GD

    monkeypatch.setattr(GD, "PLATFORM", "win32")
    monkeypatch.setattr(GD, "_windows_registry_gpu_names", lambda: ["NVIDIA GeForce RTX 4060 Ti"])
    assert GD.host_gpu_vendors() == {"nvidia"}

    # No registry entries: PowerShell CIM is the fallback; NVIDIA + Intel hybrid reports both.
    monkeypatch.setattr(GD, "_windows_registry_gpu_names", lambda: [])
    monkeypatch.setattr(GD.subprocess, "check_output",
                        lambda *a, **k: "NVIDIA GeForce RTX 4060 Ti\nIntel(R) UHD Graphics\n")
    assert GD.host_gpu_vendors() == {"nvidia", "intel"}

    # PowerShell also fails: nvidia-smi is the last NVIDIA witness; an AMD-only failure stays empty
    # rather than inventing the other vendor's stack.
    calls = []

    def only_nvidia(cmd, *a, **k):
        calls.append(cmd)
        if cmd[0] == "nvidia-smi":
            return "NVIDIA GeForce RTX 4060 Ti\n"
        raise OSError("no powershell")

    monkeypatch.setattr(GD.subprocess, "check_output", only_nvidia)
    assert GD.host_gpu_vendors() == {"nvidia"}
    assert any(cmd[0] == "nvidia-smi" for cmd in calls)
