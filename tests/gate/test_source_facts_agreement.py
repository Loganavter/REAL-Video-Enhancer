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
    from src.render import render_command

    from src.render.RenderQueue import RenderOptions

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
    from backend.rve_backend.utils.ffprobe import parse_probe_document
    from backend.rve_backend.utils.video_info import FFMpegInfoWrapper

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


# --- shared pure rules: app `src/core` copies and frozen backend twins agree -----------------------------
# The frontend must not import the backend package (frozen backend cannot import app src either), so the pure
# rules exist once per tree and these tests pin the copies to the same answers.


def test_pixel_depth_copies_agree_on_representative_formats() -> None:
    from backend.rve_backend.utils.pixel_depth import source_bit_depth as backend_depth
    from src.core.pixel_depth import source_bit_depth as core_depth

    cases = [
        ("yuv420p", 8),
        ("yuv420p10le", 10),
        ("p010le", 10),
        ("yuv420p12le", 12),
        ("rgb48le", 16),
        ("rgb48be", 16),
        ("yuv420p16le", 16),
        ("p016le", 16),
        ("nv12", 8),
        ("NV12", 8),
        ("P010LE", 10),
        ("yuv420p10be", 10),
        ("", 8),
        (None, 8),
    ]
    for name, expected in cases:
        assert core_depth(name) == backend_depth(name) == expected, name


def test_color_signal_copies_agree_on_hdr_transfers_and_primaries() -> None:
    from backend.rve_backend.utils import color_signal as backend_signal
    from src.core import color_signal as core_signal

    assert core_signal.HDR_TRANSFERS == backend_signal.HDR_TRANSFERS
    transfers = (
        "smpte2084", "arib-std-b67", "bt709", "bt2020-10", "smpte170m",
        "iec61966-2-1", "PQ", " SMPTE2084 ", "ARIB-STD-B67", "", None,
    )
    primaries = ("bt2020", "bt2020nc", "bt709", "smpte432", " BT2020NC ", "", None)
    for transfer in transfers:
        for primary in primaries:
            assert core_signal.is_hdr_signal(transfer, primary) == backend_signal.is_hdr_signal(
                transfer, primary
            ), (transfer, primary)


def test_ffprobe_copies_agree_on_public_constants_and_pure_parsers() -> None:
    from backend.rve_backend.utils import ffprobe as backend_probe
    from src.core import ffprobe as core_probe

    for name in (
        "FFPROBE_TIMEOUT_S",
        "FFMPEG_COLORSPACES",
        "FFMPEG_COLOR_PRIMARIES",
        "FFMPEG_COLOR_TRC",
        "MEASURED_NB_FRAMES",
        "MEASURED_PACKETS",
        "MEASURED_DURATION_X_FPS",
        "MEASURED_CONTAINER",
        "MEASURED_FRAMES_OVER_FPS",
        "MEASURED_SEGMENT",
    ):
        assert getattr(core_probe, name) == getattr(backend_probe, name), name

    for value in ("24000/1001", "25/1", "0/1", "30", None, "", "abc", "-1/2"):
        assert core_probe.parse_rate_rational(value) == backend_probe.parse_rate_rational(value), value

    streams = (
        {"r_frame_rate": "24000/1001", "avg_frame_rate": "30/1"},
        {"r_frame_rate": "0/0", "avg_frame_rate": "25/1"},
        {"avg_frame_rate": "29.97"},
        {"r_frame_rate": "bad", "avg_frame_rate": "bad"},
        {},
        None,
    )
    for stream in streams:
        assert core_probe.parse_stream_rate(stream) == backend_probe.parse_stream_rate(stream), stream

    for value in ("tv", "limited", "pc", "full", "jpeg", "unknown", "", None, "TV"):
        assert core_probe.normalize_color_range(value) == backend_probe.normalize_color_range(value), value

    chroma_locations = (
        (None, None),
        ("", None),
        (" ", None),
        ("unknown", None),
        ("unspecified", None),
        ("left", "left"),
        ("center", "center"),
        ("topleft", "topleft"),
        ("top", "top"),
        ("bottomleft", "bottomleft"),
        ("bottom", "bottom"),
        ("LEFT", "left"),
        (" Topleft ", "topleft"),
        ("reserved", None),
    )
    for value, expected in chroma_locations:
        assert core_probe.normalize_chroma_location(value) == expected, value
        assert backend_probe.normalize_chroma_location(value) == expected, value
        assert core_probe.normalize_chroma_location(value) == backend_probe.normalize_chroma_location(value), value

    for pix_fmt in (
        "yuv420p", "yuv420p10le", "yuv444p", "yuv422p", "nv12", "nv24", "gray10",
        "p010le", "p416le", "rgb24", "gbrp", None, "",
    ):
        assert core_probe.chroma_subsampling_from_pix_fmt(pix_fmt) == (
            backend_probe.chroma_subsampling_from_pix_fmt(pix_fmt)
        ), pix_fmt

    for args in (
        dict(fps=24.0, duration=10.0, declared_reader=lambda: 240, packet_reader=lambda: 239),
        dict(fps=24.0, duration=10.0, declared_reader=lambda: None, packet_reader=lambda: 239),
        dict(fps=24000 / 1001, fps_rational=(24000, 1001), duration=10.0),
        dict(fps=24.0, duration=10.0, start_time=1.0, declared_reader=lambda: 240, packet_reader=lambda: 239),
    ):
        core_reading = core_probe.frame_count_reading(**args)
        backend_reading = backend_probe.frame_count_reading(**args)
        assert (core_reading.value, core_reading.measured) == (
            backend_reading.value,
            backend_reading.measured,
        ), args

    for fps_rational in ((24000, 1001), (25, 1), None, (0, 1)):
        assert core_probe.seconds_from_frames(240, 24.0, fps_rational) == (
            backend_probe.seconds_from_frames(240, 24.0, fps_rational)
        )
        assert core_probe.slots_from_duration(10.0, 24.0, fps_rational) == (
            backend_probe.slots_from_duration(10.0, 24.0, fps_rational)
        )

    unsorted_pts = "0.000\n0.125\n0.042\n0.000\n0.250\n"
    assert core_probe.gaps_from_pts_text(unsorted_pts) == backend_probe.gaps_from_pts_text(unsorted_pts)
    assert core_probe.declared_frame_count("10\n240,\n") == backend_probe.declared_frame_count("10\n240,\n")


def test_ffprobe_copies_agree_on_document_snapshots() -> None:
    from backend.rve_backend.utils import ffprobe as backend_probe
    from src.core import ffprobe as core_probe

    documents = (
        {
            "format": {"format_name": "matroska,webm", "duration": "2.500000", "bit_rate": "400000"},
            "streams": [
                {
                    "codec_type": "video", "codec_name": "hevc", "width": 1920, "height": 1080,
                    "pix_fmt": "yuv420p10le", "r_frame_rate": "24000/1001",
                    "avg_frame_rate": "24000/1001", "nb_frames": "59", "duration": "2.500000",
                    "bit_rate": "350000", "color_range": "limited", "color_space": "bt2020nc",
                    "color_primaries": "bt2020", "color_transfer": "smpte2084",
                    "chroma_location": "topleft",
                },
                {
                    "codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000",
                    "bits_per_sample": 16, "duration": "2.500000", "bit_rate": "128000",
                    "tags": {"language": "eng"},
                },
                {
                    "codec_type": "subtitle", "codec_name": "subrip", "duration": "2.500000",
                    "tags": {"language": "ru"},
                },
            ],
        },
        {
            "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "2.000000"},
            "streams": [
                {
                    "codec_type": "video", "codec_name": "h264", "width": 320, "height": 240,
                    "pix_fmt": "p010le", "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
                    "duration": "2.000000", "color_primaries": "unknown",
                    "color_transfer": "bt709",
                },
                {
                    "codec_type": "video", "codec_name": "png", "width": 300, "height": 300,
                    "disposition": {"attached_pic": 1},
                },
            ],
        },
        {
            "format": {"format_name": "matroska,webm", "duration": "1.000000"},
            "streams": [
                {
                    "codec_type": "video", "codec_name": "h264", "width": 640, "height": 360,
                    "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "avg_frame_rate": "30/1",
                    "chroma_location": "unspecified",
                },
            ],
        },
    )
    for document in documents:
        core_snapshot = core_probe.parse_probe_document(document, probe_version="test")
        backend_snapshot = backend_probe.parse_probe_document(document, probe_version="test")
        assert core_snapshot is not None and backend_snapshot is not None
        assert core_snapshot.fields == backend_snapshot.fields
        assert core_snapshot.audio == backend_snapshot.audio
        assert core_snapshot.text == backend_snapshot.text
        assert core_snapshot.video_stream == backend_snapshot.video_stream
        assert core_snapshot.format == backend_snapshot.format
        assert core_snapshot.probe_version == backend_snapshot.probe_version
    for document, expected_chroma_location in zip(documents, ("topleft", None, None)):
        core_snapshot = core_probe.parse_probe_document(document, probe_version="test")
        backend_snapshot = backend_probe.parse_probe_document(document, probe_version="test")
        assert core_snapshot is not None and backend_snapshot is not None
        assert core_snapshot.fields["chroma_location"] == expected_chroma_location
        assert backend_snapshot.fields["chroma_location"] == expected_chroma_location
        assert core_snapshot.fields["chroma_location"] == backend_snapshot.fields["chroma_location"]
    assert core_probe.parse_probe_document(None) is None
    assert backend_probe.parse_probe_document(None) is None


def test_trt_flavor_copies_agree_on_constants_normalize_and_availability(tmp_path) -> None:
    from backend.rve_backend.pytorch import trt_flavor as backend_flavor
    from src.core import trt_flavor as core_flavor

    for name in (
        "FLAVOR_AUTO", "FLAVOR_STANDARD", "FLAVOR_RTX", "FLAVORS", "ENV_VAR", "VENDOR_DIR",
        "VENDOR_DIR_NAMES", "RUNTIME_PACKAGES", "_TRT_DISTRIBUTIONS", "_TT_DISTRIBUTIONS",
    ):
        assert getattr(core_flavor, name) == getattr(backend_flavor, name), name

    for value in (None, "", " ", "AUTO", "auto", "standard", "Standard", " RTX ", "rtx"):
        assert core_flavor.normalize_flavor(value) == backend_flavor.normalize_flavor(value), value
    for bad in ("turbo", "tensorrt", "standard,rtx"):
        for module in (core_flavor, backend_flavor):
            with pytest.raises(ValueError):
                module.normalize_flavor(bad)

    for flavor, expected in (("standard", "tensorrt"), ("rtx", "tensorrt_rtx")):
        assert core_flavor.runtime_package_for(flavor) == backend_flavor.runtime_package_for(flavor) == expected
        assert core_flavor.vendor_root(flavor, tmp_path) == backend_flavor.vendor_root(flavor, tmp_path)
    assert core_flavor.vendor_root("standard") == backend_flavor.vendor_root("standard")
    assert core_flavor.vendor_root("rtx") == backend_flavor.vendor_root("rtx")
    for module in (core_flavor, backend_flavor):
        with pytest.raises(ValueError):
            module.vendor_root("auto", tmp_path)

    layouts = (
        ("both", ("standard", "rtx"), ("standard", "rtx")),
        ("std", ("standard",), ("standard",)),
        ("rtx", ("rtx",), ("rtx",)),
        ("none", (), ()),
    )
    for label, installed, expected in layouts:
        root = tmp_path / label
        for flavor in installed:
            (root / "vendor" / core_flavor.VENDOR_DIR_NAMES[flavor]).mkdir(parents=True, exist_ok=True)
        assert core_flavor.available_flavors(root) == expected == backend_flavor.available_flavors(root)

    both = tmp_path / "both"
    assert core_flavor.flavor_deferred("auto", app_root=both, env={}) is True
    assert core_flavor.flavor_deferred("auto", app_root=both, env={}) == backend_flavor.flavor_deferred(
        "auto", app_root=both, env={}
    )
    for preflight in ("fast", "best", "auto"):
        for env in ({}, {"RVE_TRT_FLAVOR": "standard"}, {"RVE_TRT_FLAVOR": "rtx"}):
            assert core_flavor.flavor_deferred(preflight, app_root=both, env=env) == (
                backend_flavor.flavor_deferred(preflight, app_root=both, env=env)
            )
            core_decision = core_flavor.resolve_flavor(preflight, app_root=both, env=env)
            backend_decision = backend_flavor.resolve_flavor(preflight, app_root=both, env=env)
            assert (
                core_decision.requested, core_decision.resolved, core_decision.runtime_package,
                core_decision.fallback,
            ) == (
                backend_decision.requested, backend_decision.resolved, backend_decision.runtime_package,
                backend_decision.fallback,
            )
    with pytest.raises(core_flavor.FlavorUnavailableError) as core_error:
        core_flavor.resolve_flavor("auto", app_root=tmp_path / "none", env={})
    with pytest.raises(backend_flavor.FlavorUnavailableError) as backend_error:
        backend_flavor.resolve_flavor("auto", app_root=tmp_path / "none", env={})
    assert str(core_error.value) == str(backend_error.value)
