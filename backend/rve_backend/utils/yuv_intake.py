"""Pure planar-YUV intake planning (stdlib only, no torch/Qt/ffmpeg).

W5a freezes the intake contract for the reader (W5b) and the GPU unpack paths (W5c):
a supported source pixel format maps to ONE planar YUV target layout at the source's
depth (8 or 10 bit) with its chroma subsampling, colour matrix and range. No process
is spawned and nothing is decoded here.

Fallback contract: `plan_intake` answers `None` for everything the planar path has
not been shown safe to preserve. The caller then keeps its existing RGB pipe
(`rgb24` for the 8-bit path, `rgb48le` for the high-bitdepth path). The fallback
set is:

* packed or interleaved RGB (`rgb24`, `bgr24`, `rgba`, `bgra`, `argb`, `abgr`,
  `gbrp`, and every other RGB layout);
* grey / monochrome (`gray*`, `mono*`, `ya8`, `ya16`);
* unknown, empty or ambiguous pixel-format names;
* 12-bit and 16-bit sources (`yuv420p12le`, `yuv420p16le`, `p012le`, `p016le`,
  `rgb48le`, ...);
* unsupported or chroma-subsampled matrices (`bt2020c`, `fcc`, `smpte240m`,
  `ycgco`, ...), which answer `None` instead of silently using a different matrix;
* chroma layouts other than 4:2:0 / 4:2:2 / 4:4:4 (for example 4:1:0 / 4:4:0).

Full-range (`pc`) sources are supported: a supported planar format plans
`range="pc"` instead of falling back to RGB. `yuvj*` names carry a full-range
(`pc`) default, so an untagged `yuvj420p` plans `pc`; an explicit
`tv`/`limited` tag overrides that default, and an explicit
`pc`/`full`/`jpeg`/`full-range` tag plans `pc` on any supported format. The
reader carries the planned range through ffmpeg
(`in_range=pc:out_range=pc`), the unpackers decode samples with that range, and
the writer's output packers always emit limited-range samples.

4:4:4 and 4:2:2 layouts are preserved as-is: a 4:2:2 or 4:4:4 source is never
silently subsampled into 4:2:0.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "PlanarIntake",
    "SUPPORTED_FORMATS",
    "FORMAT_TABLE",
    "TARGET_LAYOUTS",
    "SUPPORTED_MATRICES",
    "MATRIX_ALIASES",
    "RANGE_ALIASES",
    "CHROMA_LOCATION_ALIASES",
    "chroma_siting",
    "matrix_for_colour_space",
    "normalize_chroma_location",
    "packed_yuv_bytes",
    "pixel_format_layout",
    "plan_intake",
    "range_name",
]


@dataclass(frozen=True)
class PlanarIntake:
    """One supported planar-YUV intake target.

    `pixel_format` is the planar format the reader asks ffmpeg for (`yuv420p`,
    `yuv422p`, `yuv444p`, `yuv420p10le`, `yuv422p10le`, `yuv444p10le`), `depth` is
    8 or 10, `hsub`/`vsub` are the chroma subsampling factors (2/2 for 4:2:0,
    2/1 for 4:2:2, 1/1 for 4:4:4), `matrix` is a canonical H.273 matrix name and
    `range` is `"tv"` (limited) or `"pc"` (full).
    """

    pixel_format: str
    depth: int
    hsub: int
    vsub: int
    matrix: str
    range: str
    #: Chroma siting tag (H.273 / ffprobe spelling); ``None`` means unspecified and the
    #: unpacker treats it as ``"left"``, the MPEG-2 / swscale default for 4:2:0/4:2:2.
    chroma_location: str | None = None


#: Source pixel format -> `(target_pixel_format, depth, hsub, vsub)`.
#: All 10-bit entries occupy 16 bits per sample in the raw pipe (`*le` output).
SUPPORTED_FORMATS: dict[str, tuple[str, int, int, int]] = {
    # 8-bit 4:2:0 (planar, semi-planar and JPEG full-range variants)
    "yuv420p": ("yuv420p", 8, 2, 2),
    "yuvj420p": ("yuv420p", 8, 2, 2),
    "nv12": ("yuv420p", 8, 2, 2),
    "nv21": ("yuv420p", 8, 2, 2),
    # 8-bit 4:2:2 (planar, packed YUYV family and semi-planar)
    "yuv422p": ("yuv422p", 8, 2, 1),
    "yuvj422p": ("yuv422p", 8, 2, 1),
    "yuyv422": ("yuv422p", 8, 2, 1),
    "uyvy422": ("yuv422p", 8, 2, 1),
    "yvyu422": ("yuv422p", 8, 2, 1),
    "nv16": ("yuv422p", 8, 2, 1),
    "nv61": ("yuv422p", 8, 2, 1),
    # 8-bit 4:4:4 (planar, packed AYUV and semi-planar)
    "yuv444p": ("yuv444p", 8, 1, 1),
    "yuvj444p": ("yuv444p", 8, 1, 1),
    "ayuv": ("yuv444p", 8, 1, 1),
    "nv24": ("yuv444p", 8, 1, 1),
    "nv42": ("yuv444p", 8, 1, 1),
    # 10-bit 4:2:0
    "yuv420p10le": ("yuv420p10le", 10, 2, 2),
    "yuv420p10be": ("yuv420p10le", 10, 2, 2),
    "p010le": ("yuv420p10le", 10, 2, 2),
    "p010be": ("yuv420p10le", 10, 2, 2),
    # 10-bit 4:2:2
    "yuv422p10le": ("yuv422p10le", 10, 2, 1),
    "yuv422p10be": ("yuv422p10le", 10, 2, 1),
    "p210le": ("yuv422p10le", 10, 2, 1),
    "p210be": ("yuv422p10le", 10, 2, 1),
    "y210le": ("yuv422p10le", 10, 2, 1),
    # 10-bit 4:4:4
    "yuv444p10le": ("yuv444p10le", 10, 1, 1),
    "yuv444p10be": ("yuv444p10le", 10, 1, 1),
    "p410le": ("yuv444p10le", 10, 1, 1),
    "p410be": ("yuv444p10le", 10, 1, 1),
}

#: Backwards/forwards-readable alias for table inspectors.
FORMAT_TABLE = SUPPORTED_FORMATS

#: `yuvj*` names carry a full-range default; an explicit `tv` tag still wins.
_FULL_RANGE_DEFAULT_FORMATS = frozenset({"yuvj420p", "yuvj422p", "yuvj444p"})

#: Canonical matrices the planar path knows how to reproduce.
SUPPORTED_MATRICES = frozenset({"bt709", "bt2020", "smpte170m", "bt470bg"})

#: Source colour-space spellings -> canonical H.273 matrix names. `bt601` is the
#: 525-line / SMPTE 170M name; `bt470bg` stays distinct as the 625-line matrix.
MATRIX_ALIASES: dict[str, str] = {
    "bt709": "bt709",
    "bt2020nc": "bt2020",
    "bt2020": "bt2020",
    "smpte170m": "smpte170m",
    "bt601": "smpte170m",
    "bt470bg": "bt470bg",
}

#: Range spellings ffprobe / swscale / users print; anything else is limited (`tv`).
RANGE_ALIASES: dict[str, str] = {
    "pc": "pc",
    "full": "pc",
    "jpeg": "pc",
    "full-range": "pc",
    "full_range": "pc",
    "fullrange": "pc",
    "tv": "tv",
    "limited": "tv",
    "limited-range": "tv",
    "limited_range": "tv",
    "mpeg": "tv",
}

_UNSET_WORDS = frozenset({"", "unknown", "unspecified", "reserved", "reserved0", "none"})

#: Planar target pixel format -> `(depth, hsub, vsub)` for the unpacker entry points.
TARGET_LAYOUTS: dict[str, tuple[int, int, int]] = {
    "yuv420p": (8, 2, 2),
    "yuv422p": (8, 2, 1),
    "yuv444p": (8, 1, 1),
    "yuv420p10le": (10, 2, 2),
    "yuv422p10le": (10, 2, 1),
    "yuv444p10le": (10, 1, 1),
}

#: Chroma siting tags (ffprobe / H.273 spellings) -> canonical token.
CHROMA_LOCATION_ALIASES: dict[str, str] = {
    "left": "left",
    "center": "center",
    "centre": "center",
    "topleft": "topleft",
    "top-left": "topleft",
    "top_left": "topleft",
    "top": "top",
    "bottomleft": "bottomleft",
    "bottom-left": "bottomleft",
    "bottom_left": "bottomleft",
    "bottom": "bottom",
}

#: Chroma sample offset `(x, y)` in luma samples relative to the top-left luma
#: sample of the subsampled block.  A half offset means the chroma sample is
#: centred between the two luma samples (cubic interpolation); an integer offset
#: means nearest / replicated placement.
_CHROMA_SITING: dict[str, tuple[float, float]] = {
    "left": (0.0, 0.5),
    "center": (0.5, 0.5),
    "topleft": (0.0, 0.0),
    "top": (0.5, 0.0),
    "bottomleft": (0.0, 1.0),
    "bottom": (0.5, 1.0),
}


def _normalise_token(value) -> str:
    return str(value or "").strip().lower()


def _is_unset(value) -> bool:
    return _normalise_token(value) in _UNSET_WORDS


def matrix_for_colour_space(color_space: str | None, *, hdr_mode: bool = False) -> str:
    """Canonical matrix for a source colour-space tag.

    `bt709` / `bt2020nc` -> `bt2020` / `bt2020` / `smpte170m` / `bt601` ->
    `smpte170m` / `bt470bg` map to the canonical H.273 names. Untagged input
    (None, empty or an ffmpeg placeholder) chooses the documented default:
    `bt2020` under `hdr_mode=True`, otherwise `bt709`. An unsupported matrix
    falls back to the same default here; `plan_intake` rejects it with `None`
    before reaching that fallback.
    """
    text = _normalise_token(color_space)
    if text in _UNSET_WORDS:
        return "bt2020" if hdr_mode else "bt709"
    mapped = MATRIX_ALIASES.get(text)
    if mapped is not None:
        return mapped
    return "bt2020" if hdr_mode else "bt709"


def range_name(color_range: str | None) -> str:
    """Canonical range `"pc"` for full-range aliases (`pc`/`full`/`jpeg`/`full-range`), else `"tv"`."""
    text = _normalise_token(color_range)
    return RANGE_ALIASES.get(text, "tv")


def _matrix_is_unsupported(color_space: str | None) -> bool:
    text = _normalise_token(color_space)
    if text in _UNSET_WORDS:
        return False
    return text not in MATRIX_ALIASES


def plan_intake(
    input_pixel_format: str | None,
    *,
    hdr_mode: bool,
    high_bitdepth: bool,
    color_space: str | None,
    color_range: str | None,
) -> PlanarIntake | None:
    """Plan the planar-YUV intake for one source, or `None` to keep the RGB fallback.

    Depth follows the SOURCE format (8-bit names stay 8-bit, 10-bit names stay
    10-bit); a 10-bit source needs `high_bitdepth=True` because an 8-bit data path
    cannot carry it, and falls back otherwise. `hdr_mode` selects the untagged
    matrix default and never invents a tag for a tagged source. Full-range
    sources plan `range="pc"`: `yuvj*` names default to `pc` when the range tag
    is unset, an explicit `pc`/`full`/`jpeg`/`full-range` tag plans `pc` on any
    supported format, and an explicit `tv`/`limited` tag overrides a `yuvj*`
    default to `tv`. The planar unpackers decode with the planned range, while
    the writer's output packers always emit limited-range samples.
    """
    name = _normalise_token(input_pixel_format)
    entry = SUPPORTED_FORMATS.get(name)
    if entry is None:
        return None
    target, depth, hsub, vsub = entry
    if depth > 8 and not high_bitdepth:
        return None
    if _matrix_is_unsupported(color_space):
        return None
    matrix = matrix_for_colour_space(color_space, hdr_mode=bool(hdr_mode))
    if name in _FULL_RANGE_DEFAULT_FORMATS and _is_unset(color_range):
        range_value = "pc"
    else:
        range_value = range_name(color_range)
    return PlanarIntake(
        pixel_format=target,
        depth=depth,
        hsub=hsub,
        vsub=vsub,
        matrix=matrix,
        range=range_value,
    )


def normalize_chroma_location(value) -> str | None:
    """Canonicalize a chroma siting tag; unset/placeholder values answer ``None``.

    Known ffprobe/H.273 names map to one of ``left``, ``center``, ``topleft``,
    ``top``, ``bottomleft`` and ``bottom``.  Any other non-empty spelling raises
    ``ValueError`` instead of silently assuming a siting.
    """
    text = _normalise_token(value)
    if text in _UNSET_WORDS:
        return None
    canonical = CHROMA_LOCATION_ALIASES.get(text)
    if canonical is None:
        raise ValueError(
            f"unsupported chroma location {value!r}; supported: "
            f"{', '.join(sorted(set(CHROMA_LOCATION_ALIASES.values())))}"
        )
    return canonical


def chroma_siting(value) -> tuple[float, float]:
    """``(x, y)`` chroma sample offset in luma samples; unspecified means ``"left"``.

    ``left`` places the chroma sample at the left luma column and vertically
    between the two luma rows (the MPEG-2 / swscale 4:2:0 default), which is why
    the swscale-compatible unpacker's vertical kernel is cubic while its
    horizontal kernel replicates.
    """
    canonical = normalize_chroma_location(value) or "left"
    return _CHROMA_SITING[canonical]


def pixel_format_layout(pixel_format: str) -> tuple[int, int, int]:
    """``(depth, hsub, vsub)`` for one supported planar target pixel format."""
    name = _normalise_token(pixel_format)
    try:
        return TARGET_LAYOUTS[name]
    except KeyError as error:
        raise ValueError(
            f"unsupported planar pixel format {pixel_format!r}; supported: "
            f"{', '.join(TARGET_LAYOUTS)}"
        ) from error


def packed_yuv_bytes(intake: PlanarIntake, width: int, height: int) -> int:
    """Exact raw-pipe bytes for one planar YUV frame, using ceil chroma geometry.

    Y is `w*h` samples; each chroma plane is `ceil(w/hsub) * ceil(h/vsub)` samples,
    and there are two chroma planes. 8-bit samples take 1 byte, 10-bit samples
    take 2 bytes (16-bit container). Raises `ValueError` for non-positive or
    non-integer geometry or an invalid subsampling/depth contract.
    """
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive integer, got {height!r}")
    if isinstance(intake.hsub, bool) or not isinstance(intake.hsub, int) or intake.hsub <= 0:
        raise ValueError(f"hsub must be a positive integer, got {intake.hsub!r}")
    if isinstance(intake.vsub, bool) or not isinstance(intake.vsub, int) or intake.vsub <= 0:
        raise ValueError(f"vsub must be a positive integer, got {intake.vsub!r}")
    if isinstance(intake.depth, bool) or intake.depth not in (8, 10):
        raise ValueError(f"depth must be 8 or 10, got {intake.depth!r}")

    luma_samples = width * height
    chroma_width = (width + intake.hsub - 1) // intake.hsub
    chroma_height = (height + intake.vsub - 1) // intake.vsub
    chroma_samples = chroma_width * chroma_height
    total_samples = luma_samples + 2 * chroma_samples
    bytes_per_sample = 2 if intake.depth == 10 else 1
    return total_samples * bytes_per_sample
