"""Pure planar-YUV intake planning tables (W5a, stdlib only, no torch/Qt/ffmpeg).

Covers every mapped 8/10-bit YUV family with layout preservation (including
full-range `pc`/`yuvj*` plans), every fallback family (packed RGB, grey, unknown,
12/16-bit, unsupported matrices), the matrix/range alias contracts, untagged
HDR/SDR defaults and ceil chroma geometry for odd and even sizes.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from backend.rve_backend.utils.yuv_intake import (
    FORMAT_TABLE,
    MATRIX_ALIASES,
    RANGE_ALIASES,
    SUPPORTED_FORMATS,
    SUPPORTED_MATRICES,
    PlanarIntake,
    matrix_for_colour_space,
    packed_yuv_bytes,
    plan_intake,
    range_name,
)


def _plan(fmt, *, hdr=False, high=False, cs="bt709", rng="tv"):
    return plan_intake(
        fmt,
        hdr_mode=hdr,
        high_bitdepth=high,
        color_space=cs,
        color_range=rng,
    )


# --- 8-bit mappings -------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["yuv420p", "nv12", "nv21"])
def test_8bit_420_families_map_to_yuv420p(fmt):
    assert _plan(fmt) == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")


def test_yuvj420p_defaults_to_full_range_pc_and_explicit_tags_override():
    full = PlanarIntake("yuv420p", 8, 2, 2, "bt709", "pc")
    assert _plan("yuvj420p", rng=None) == full
    assert _plan("yuvj420p", rng="unknown") == full
    assert _plan("yuvj420p", rng="pc") == full
    assert _plan("yuvj420p", rng="full") == full
    assert _plan("yuvj420p", rng="tv") == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
    assert _plan("yuvj420p", rng="limited") == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")


@pytest.mark.parametrize("fmt", ["yuv422p", "yuyv422", "uyvy422", "yvyu422", "nv16", "nv61"])
def test_8bit_422_families_map_to_yuv422p(fmt):
    assert _plan(fmt) == PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv")


@pytest.mark.parametrize("fmt", ["yuv444p", "ayuv", "nv24", "nv42"])
def test_8bit_444_families_map_to_yuv444p(fmt):
    assert _plan(fmt) == PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv")


@pytest.mark.parametrize("fmt,expected_pc,expected_tv", [
    ("yuvj422p", PlanarIntake("yuv422p", 8, 2, 1, "bt709", "pc"),
     PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv")),
    ("yuvj444p", PlanarIntake("yuv444p", 8, 1, 1, "bt709", "pc"),
     PlanarIntake("yuv444p", 8, 1, 1, "bt709", "tv")),
])
def test_jpeg_422_444_variants_default_to_pc_and_keep_layout_when_tagged_tv(
        fmt, expected_pc, expected_tv):
    assert _plan(fmt, rng=None) == expected_pc
    assert _plan(fmt, rng="pc") == expected_pc
    assert _plan(fmt, rng="full") == expected_pc
    assert _plan(fmt, rng="tv") == expected_tv
    assert _plan(fmt, rng="limited") == expected_tv


# --- 10-bit mappings ------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["yuv420p10le", "yuv420p10be", "p010le", "p010be"])
def test_10bit_420_families_map_to_yuv420p10le(fmt):
    assert _plan(fmt, high=True) == PlanarIntake("yuv420p10le", 10, 2, 2, "bt709", "tv")


@pytest.mark.parametrize("fmt", ["yuv422p10le", "yuv422p10be", "p210le", "p210be", "y210le"])
def test_10bit_422_families_map_to_yuv422p10le(fmt):
    assert _plan(fmt, high=True) == PlanarIntake("yuv422p10le", 10, 2, 1, "bt709", "tv")


@pytest.mark.parametrize("fmt", ["yuv444p10le", "yuv444p10be", "p410le", "p410be"])
def test_10bit_444_families_map_to_yuv444p10le(fmt):
    assert _plan(fmt, high=True) == PlanarIntake("yuv444p10le", 10, 1, 1, "bt709", "tv")


def test_p010le_is_limited_range_by_default():
    assert _plan("p010le", high=True, rng=None).range == "tv"


def test_10bit_sources_require_the_high_bitdepth_path():
    assert _plan("yuv420p10le", high=False) is None
    assert _plan("yuv422p10le", high=False) is None
    assert _plan("p010le", high=False, hdr=True) is None
    assert _plan("yuv444p10le", high=True) is not None


# --- fallbacks ------------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", [
    # packed / planar RGB
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "gbrp", "gbrp10le",
    "0rgb", "0bgr", "rgb0", "bgr0", "rgb48le", "rgb48be", "rgba64le",
    # grey / mono / alpha-only
    "gray", "gray8", "gray10le", "gray16le", "mono", "ya8", "ya16le",
    # unknown / ambiguous / other chroma layouts
    "", None, "unknown", "yuv410p", "yuv440p", "yuv411p", "nv20le",
    # 12 / 16-bit sources
    "yuv420p12le", "yuv420p16le", "yuv422p12le", "yuv444p12le",
    "p012le", "p016le", "p212le", "p216le", "p412le", "p416le",
    "yuv420p9le", "yuv420p14le",
])
def test_unsupported_formats_fall_back_to_none(fmt):
    assert _plan(fmt, high=True) is None
    assert _plan(fmt, high=False) is None


@pytest.mark.parametrize("matrix", ["bt2020c", "fcc", "smpte240m", "ycgco", "ictcp", "rgb"])
def test_unsupported_matrices_fall_back_to_none_for_a_planar_source(matrix):
    assert _plan("yuv420p", cs=matrix) is None
    assert _plan("yuv420p10le", high=True, cs=matrix) is None
    assert _plan("yuv444p", cs=matrix) is None


def test_format_names_are_normalised_for_case_and_whitespace():
    assert _plan("  YUV420P  ") == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
    assert _plan("NV12") == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
    assert _plan(" YUV444P10LE ", high=True) == PlanarIntake(
        "yuv444p10le", 10, 1, 1, "bt709", "tv"
    )


# --- matrix and range contracts -------------------------------------------------------------------

@pytest.mark.parametrize("space,expected", [
    ("bt709", "bt709"),
    ("BT709", "bt709"),
    (" bt709 ", "bt709"),
    ("bt2020nc", "bt2020"),
    ("bt2020", "bt2020"),
    ("smpte170m", "smpte170m"),
    ("bt601", "smpte170m"),
    ("bt470bg", "bt470bg"),
])
def test_matrix_aliases_map_to_canonical_names(space, expected):
    assert matrix_for_colour_space(space) == expected
    assert matrix_for_colour_space(space, hdr_mode=True) == expected


@pytest.mark.parametrize("untagged", [None, "", "unknown", "unspecified", "reserved", "reserved0"])
def test_untagged_matrix_defaults_to_bt709_for_sdr_and_bt2020_for_hdr(untagged):
    assert matrix_for_colour_space(untagged) == "bt709"
    assert matrix_for_colour_space(untagged, hdr_mode=True) == "bt2020"


def test_hdr_plan_uses_bt2020_for_untagged_and_bt2020nc_sources():
    assert _plan("yuv420p10le", high=True, hdr=True, cs=None, rng="tv") == PlanarIntake(
        "yuv420p10le", 10, 2, 2, "bt2020", "tv"
    )
    assert _plan("yuv420p10le", high=True, hdr=True, cs="", rng="tv") == PlanarIntake(
        "yuv420p10le", 10, 2, 2, "bt2020", "tv"
    )
    assert _plan("yuv420p10le", high=True, hdr=True, cs="bt2020nc", rng="tv") == PlanarIntake(
        "yuv420p10le", 10, 2, 2, "bt2020", "tv"
    )
    assert _plan("yuv420p10le", high=True, hdr=True, cs="bt709", rng="tv") == PlanarIntake(
        "yuv420p10le", 10, 2, 2, "bt709", "tv"
    )


def test_sdr_plan_uses_bt709_for_untagged_sources():
    assert _plan("yuv420p", cs=None) == PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
    assert _plan("yuv422p", cs="") == PlanarIntake("yuv422p", 8, 2, 1, "bt709", "tv")


def test_tagged_smpte170m_and_bt470bg_are_preserved():
    assert _plan("yuv420p", cs="smpte170m").matrix == "smpte170m"
    assert _plan("yuv420p", cs="bt601").matrix == "smpte170m"
    assert _plan("yuv420p", cs="bt470bg").matrix == "bt470bg"


@pytest.mark.parametrize("tag,expected", [
    ("pc", "pc"), ("full", "pc"), ("jpeg", "pc"), ("full-range", "pc"), ("FULL-RANGE", "pc"),
    ("tv", "tv"), ("limited", "tv"), (None, "tv"), ("", "tv"), ("unknown", "tv"),
])
def test_range_aliases(tag, expected):
    assert range_name(tag) == expected


@pytest.mark.parametrize("fmt,target,depth,hsub,vsub", [
    ("yuv420p", "yuv420p", 8, 2, 2),
    ("yuv422p", "yuv422p", 8, 2, 1),
    ("yuv444p", "yuv444p", 8, 1, 1),
    ("yuv420p10le", "yuv420p10le", 10, 2, 2),
    ("yuv422p10le", "yuv422p10le", 10, 2, 1),
    ("yuv444p10le", "yuv444p10le", 10, 1, 1),
])
@pytest.mark.parametrize("tag", ["pc", "full", "jpeg", "full-range"])
def test_full_range_tags_plan_pc_on_all_supported_formats(fmt, target, depth, hsub, vsub, tag):
    expected = PlanarIntake(target, depth, hsub, vsub, "bt709", "pc")
    assert _plan(fmt, high=depth == 10, rng=tag) == expected


@pytest.mark.parametrize("fmt", ["yuv420p10le", "yuv422p10le", "yuv444p10le"])
def test_10bit_full_range_still_requires_the_high_bitdepth_path(fmt):
    assert _plan(fmt, high=False, rng="pc") is None
    assert _plan(fmt, high=False, rng="full") is None
    assert _plan(fmt, high=True, rng="pc").range == "pc"


def test_full_range_range_keeps_remaining_fallbacks_and_tv_tag():
    assert _plan("yuv420p", rng="limited").range == "tv"
    assert PlanarIntake("yuv420p", 8, 2, 2, "bt709", "pc").range == "pc"
    # Full-range tags do not turn unsupported formats/matrices into plans.
    assert _plan("rgb24", rng="pc") is None
    assert _plan("gray", rng="pc") is None
    assert _plan("yuv420p12le", high=True, rng="pc") is None
    assert _plan("yuv420p", cs="bt2020c", rng="pc") is None
    assert _plan("yuv420p10le", high=True, cs="fcc", rng="pc") is None


# --- geometry -------------------------------------------------------------------------------------

def test_planar_intake_is_frozen():
    intake = PlanarIntake("yuv420p", 8, 2, 2, "bt709", "tv")
    with pytest.raises(FrozenInstanceError):
        intake.depth = 10  # type: ignore[misc]


@pytest.mark.parametrize("fmt,depth,w,h,expected", [
    # 4:2:0, even
    ("yuv420p", 8, 1920, 1080, 1920 * 1080 * 3 // 2),
    ("yuv420p10le", 10, 1920, 1080, 1920 * 1080 * 3),
    # 4:2:2 keeps full height
    ("yuv422p", 8, 1920, 1080, 1920 * 1080 * 2),
    ("yuv422p10le", 10, 1920, 1080, 1920 * 1080 * 4),
    # 4:4:4 keeps both planes
    ("yuv444p", 8, 1920, 1080, 1920 * 1080 * 3),
    ("yuv444p10le", 10, 1920, 1080, 1920 * 1080 * 6),
    # odd 4:2:0 uses ceil chroma: 15 + 2 * (3 * 2) = 27 samples
    ("yuv420p", 8, 5, 3, 27),
    ("yuv420p10le", 10, 5, 3, 54),
    # odd 4:2:2 uses ceil width only: 15 + 2 * (3 * 3) = 33 samples
    ("yuv422p", 8, 5, 3, 33),
    ("yuv422p10le", 10, 5, 3, 66),
    # odd 4:4:4 is exact
    ("yuv444p", 8, 5, 3, 45),
    ("yuv444p10le", 10, 5, 3, 90),
    # 1x1 minima
    ("yuv420p", 8, 1, 1, 3),
    ("yuv420p10le", 10, 1, 1, 6),
    ("yuv422p", 8, 1, 1, 3),
    ("yuv444p", 8, 1, 1, 3),
    # odd width, even height and even width, odd height
    ("yuv420p", 8, 7, 4, 7 * 4 + 2 * (4 * 2)),
    ("yuv420p", 8, 4, 7, 4 * 7 + 2 * (2 * 4)),
])
def test_packed_yuv_bytes_exact_ceil_geometry(fmt, depth, w, h, expected):
    intake = _plan(fmt, high=depth == 10)
    assert intake is not None
    assert packed_yuv_bytes(intake, w, h) == expected


@pytest.mark.parametrize("w,h", [(0, 4), (4, 0), (-1, 4), (4, -1), (0, 0), (True, 4), (4, False),
                                 (4.0, 4), ("4", 4)])
def test_packed_yuv_bytes_rejects_invalid_geometry(w, h):
    intake = _plan("yuv420p")
    with pytest.raises(ValueError):
        packed_yuv_bytes(intake, w, h)


def test_packed_yuv_bytes_rejects_invalid_contract_fields():
    base = _plan("yuv420p")
    for intake in (
        PlanarIntake("yuv420p", 12, 2, 2, "bt709", "tv"),
        PlanarIntake("yuv420p", 8, 0, 2, "bt709", "tv"),
        PlanarIntake("yuv420p", 8, 2, 0, "bt709", "tv"),
    ):
        with pytest.raises(ValueError):
            packed_yuv_bytes(intake, 4, 4)
    assert isinstance(base, PlanarIntake)


# --- introspection table --------------------------------------------------------------------------

def test_supported_formats_table_is_introspectable_and_planar_only():
    assert SUPPORTED_FORMATS is FORMAT_TABLE
    assert {"yuv420p", "yuv422p", "yuv444p", "yuv420p10le",
            "yuv422p10le", "yuv444p10le"} <= set(SUPPORTED_FORMATS)
    for src, (target, depth, hsub, vsub) in SUPPORTED_FORMATS.items():
        assert src == src.lower()
        assert target in {"yuv420p", "yuv422p", "yuv444p",
                          "yuv420p10le", "yuv422p10le", "yuv444p10le"}
        assert depth in (8, 10)
        assert (hsub, vsub) in ((2, 2), (2, 1), (1, 1))
    for unwanted in ("rgb24", "bgr24", "rgba", "gbrp", "gray", "yuv420p12le",
                     "yuv420p16le", "rgb48le", "yuv410p"):
        assert unwanted not in SUPPORTED_FORMATS
    assert SUPPORTED_MATRICES == frozenset({"bt709", "bt2020", "smpte170m", "bt470bg"})
    assert MATRIX_ALIASES["bt601"] == "smpte170m"
    assert RANGE_ALIASES["full-range"] == "pc"
