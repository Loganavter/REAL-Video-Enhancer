"""The colour facts the pane reads: range, space, primaries, transfer, from ffprobe JSON.

Every one of the four is normalised in `utils/ffprobe.py` from the stream fields ffprobe reports
(`color_range`, `color_space`, `color_primaries`, `color_transfer`). Placeholders
(`unknown`, `unspecified`, `reserved`, `reserved0`, empty) answer None, range aliases land on
the pair swscale takes (`tv`/`pc`), and HDR is the transfer/primaries pair, never a substring.

The ffmpeg `-i` stream-line parser was removed with the header-scraping path; these fixtures are
ffprobe JSON documents instead of copied stream lines.

The app cannot import the frozen backend package and the backend cannot import `src`, so the pure
HDR rule has two twin copies: `src/core/color_signal.py` and `backend/rve_backend/utils/color_signal.py`.
`tests/gate/test_source_facts_agreement.py` pins them to the same answers.
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from backend.rve_backend.utils.ffprobe import normalize_color_range, parse_probe_document  # noqa: E402
from backend.rve_backend.utils.video_info import FFMpegInfoWrapper, OpenCVInfo  # noqa: E402


class _SnapshotProbe:
    """A VideoProbe with one already-parsed snapshot (no subprocess)."""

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


def _document(**stream_fields):
    stream = {
        "codec_type": "video",
        "codec_name": "hevc",
        "width": 2880,
        "height": 2160,
        "pix_fmt": "yuv420p10le",
        "r_frame_rate": "24000/1001",
        "avg_frame_rate": "24000/1001",
        "color_range": "tv",
        "color_space": "bt2020nc",
        "color_primaries": "bt2020",
        "color_transfer": "smpte2084",
    }
    stream.update(stream_fields)
    return {
        "format": {"format_name": "matroska,webm", "duration": "10.000000", "bit_rate": "20000000"},
        "streams": [stream],
    }


def _probe(document) -> FFMpegInfoWrapper:
    snapshot = parse_probe_document(document, probe_version="test")
    assert snapshot is not None
    return FFMpegInfoWrapper("clip.mkv", probe=_SnapshotProbe(snapshot))


def test_a_pq_stream_names_its_matrix() -> None:
    probe = _probe(_document())
    assert probe.get_color_space() == "bt2020nc"
    assert probe.get_color_primaries() == "bt2020"
    assert probe.get_color_transfer() == "smpte2084"
    assert probe.is_hdr() is True


def test_a_ten_bit_sdr_stream_names_709_and_leaves_the_unknown_tags_empty() -> None:
    probe = _probe(_document(color_space="bt709", color_primaries="unknown", color_transfer="unknown"))
    assert probe.get_color_space() == "bt709"
    assert probe.get_color_primaries() is None, "ffprobe printed 'unknown'; the card must not invent a primaries tag"
    assert probe.get_color_transfer() is None
    assert probe.is_hdr() is False


def test_an_untagged_stream_answers_none_rather_than_a_default() -> None:
    """No declared range or tags: all four answers are None."""
    probe = _probe(_document(color_range=None, color_space=None, color_primaries=None, color_transfer=None))
    assert probe.get_color_range() is None
    assert probe.get_color_space() is None
    assert probe.get_color_primaries() is None
    assert probe.get_color_transfer() is None
    assert probe.is_hdr() is False


def test_a_second_stream_does_not_shadow_the_first_video_stream() -> None:
    """The first real video stream answers; a later untagged video stream must not replace it."""
    document = _document()
    document["streams"].append({
        "codec_type": "video", "codec_name": "mjpeg", "width": 320, "height": 240,
        "pix_fmt": "yuvj420p", "color_range": None, "color_space": None,
        "color_primaries": None, "color_transfer": None,
    })
    probe = _probe(document)
    assert probe.get_color_space() == "bt2020nc"


def test_hdr_is_the_signal_not_a_substring() -> None:
    """`bt2020` in the tags used to mean HDR; a bt2020 clip with an SDR transfer is wide-gamut SDR."""
    cases = {
        ("smpte2084", "bt2020"): True,
        ("arib-std-b67", "bt2020"): True,
        ("bt2020-10", "bt2020"): False,
        ("bt709", "bt709"): False,
    }
    for (transfer, primaries), expected in cases.items():
        probe = _probe(_document(color_transfer=transfer, color_primaries=primaries))
        assert probe.is_hdr() is expected, f"{transfer}/{primaries} answered {probe.is_hdr()}"


def test_one_definition_of_the_rule() -> None:
    """Each tree states the HDR pair test once; the app and frozen backend copies are twins.

    The probe and the writer re-export their own tree's definition instead of restating the pair
    test. The two `color_signal.py` files must hold structurally identical `is_hdr_signal`
    definitions, and neither imports the other; `tests/gate/test_source_facts_agreement.py` pins
    the copies to the same answers.
    """
    import ast
    import inspect

    from backend.rve_backend.io.ffmpeg_write import is_hdr_signal as writer_rule
    from backend.rve_backend.utils import color_signal as backend_signal
    from src.core import color_signal as core_signal
    from src.media.video_probe import is_hdr_signal as app_rule

    backend_path = Path(inspect.getsourcefile(backend_signal.is_hdr_signal)).resolve()
    app_path = Path(inspect.getsourcefile(core_signal.is_hdr_signal)).resolve()
    assert backend_path.name == "color_signal.py"
    assert backend_path.parts[-3:] == ("rve_backend", "utils", "color_signal.py")
    assert app_path.name == "color_signal.py"
    assert app_path.parts[-3:] == ("src", "core", "color_signal.py")
    assert backend_path != app_path

    # the probe and the writer import their own tree's copy; neither restates the pair test
    assert Path(inspect.getsourcefile(app_rule)).resolve() == app_path
    assert Path(inspect.getsourcefile(writer_rule)).resolve() == backend_path
    assert Path(inspect.getsourcefile(backend_signal.is_hdr_signal)).resolve() == backend_path

    backend_tree = ast.parse(backend_path.read_text(encoding="utf-8"))
    app_tree = ast.parse(app_path.read_text(encoding="utf-8"))
    backend_defs = [node for node in ast.walk(backend_tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "is_hdr_signal"]
    app_defs = [node for node in ast.walk(app_tree)
                if isinstance(node, ast.FunctionDef) and node.name == "is_hdr_signal"]
    assert len(backend_defs) == 1
    assert len(app_defs) == 1
    assert ast.dump(backend_defs[0], include_attributes=False) == ast.dump(
        app_defs[0], include_attributes=False
    )

    # neither copy imports the other tree
    def _imports(tree):
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
        return modules

    assert all("rve_backend" not in module for module in _imports(app_tree))
    assert all(not module.startswith(("src", "core")) for module in _imports(backend_tree))


# --- the range: declared, aliased or absent -------------------------------------------------------


def test_the_declared_range_is_read_from_the_stream() -> None:
    assert _probe(_document(color_range="tv")).get_color_range() == "tv"
    assert _probe(_document(color_range="pc")).get_color_range() == "pc"


def test_the_range_aliases_land_on_the_pair_swscale_takes() -> None:
    """`limited`/`full`/`jpeg` are ffmpeg's other spellings; every caller takes `tv` or `pc`."""
    assert normalize_color_range("limited") == "tv"
    assert normalize_color_range("full") == "pc"
    assert normalize_color_range("jpeg") == "pc"
    assert normalize_color_range("tv") == "tv"
    assert normalize_color_range("pc") == "pc"


def test_the_four_colour_facts_come_from_one_snapshot() -> None:
    probe = _probe(_document())
    block = probe.colour_block()
    fields = probe.probe.snapshot().fields
    assert (probe.get_color_range(), probe.get_color_space(), probe.get_color_primaries(),
            probe.get_color_transfer()) == ("tv", "bt2020nc", "bt2020", "smpte2084")
    assert (block.range, block.space, block.primaries, block.transfer) == (
        fields["color_range"], fields["color_space"], fields["color_primaries"], fields["color_transfer"])


def test_a_full_range_stream_answers_pc() -> None:
    probe = _probe(_document(color_range="pc"))
    assert probe.get_color_range() == "pc"


def test_codec_name_does_not_change_the_colour_facts() -> None:
    hevc = _probe(_document(codec_name="hevc"))
    ffv1 = _probe(_document(codec_name="ffv1"))
    assert ffv1.colour_block() == hevc.colour_block()
    assert (ffv1.get_color_range(), ffv1.get_color_space(), ffv1.get_color_primaries(),
            ffv1.get_color_transfer()) == ("tv", "bt2020nc", "bt2020", "smpte2084")


def test_chroma_subsampling_and_location_are_exposed_as_pass_throughs() -> None:
    probe = _probe(_document(pix_fmt="yuv422p", chroma_location="left"))
    assert probe.get_chroma_subsampling() == "4:2:2"
    assert probe.get_chroma_location() == "left"
    assert probe.colour_block().siting == "left"

    absent = _probe(_document(pix_fmt="yuv420p10le"))
    assert absent.get_chroma_subsampling() == "4:2:0"
    assert absent.get_chroma_location() is None
    assert absent.colour_block().siting is None


def test_chroma_accessors_answer_none_on_placeholders_and_delegate_from_opencv_info() -> None:
    for placeholder in ("unknown", "unspecified", "reserved", "reserved0", "", None):
        probe = _probe(_document(chroma_location=placeholder))
        assert probe.get_chroma_location() is None, placeholder

    opencv = object.__new__(OpenCVInfo)
    opencv.ffmpeg_info = _probe(_document(chroma_location="center"))
    assert opencv.get_chroma_subsampling() == "4:2:0"
    assert opencv.get_chroma_location() == "center"

    empty = object.__new__(OpenCVInfo)
    empty.ffmpeg_info = _probe(_document(chroma_location=None))
    assert empty.get_chroma_location() is None


def test_ffmpeg_placeholders_answer_none_not_a_word() -> None:
    """`unknown`/`unspecified`/`reserved`/`reserved0`/empty are the absence of a tag."""
    for placeholder in ("unknown", "unspecified", "reserved", "reserved0", "", None):
        probe = _probe(_document(color_range=placeholder, color_space=placeholder,
                                 color_primaries=placeholder, color_transfer=placeholder))
        assert (probe.get_color_range(), probe.get_color_space(), probe.get_color_primaries(),
                probe.get_color_transfer()) == (None, None, None, None), placeholder
