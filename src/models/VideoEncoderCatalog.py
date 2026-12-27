"""The per-codec speed ladder: what each encoder really accepts, and what the settings row shows.

Why this is a module and not a `match` inside the command builder. The speed row and the builder were
two copies of one idea, and they disagreed. The row offered libx264's five class names
(`fastest … placebo`) for EVERY codec, while the builder quietly mapped those classes to different
options per encoder: `-preset p1..p7` for NVENC, `-preset 13..0` for SVT-AV1, and `-preset <class>`
for libvpx-vp9 - an option libvpx-vp9 does not define. Measured on the bundled ffmpeg
(N-117060-gfec6a8df31, `-h encoder=libvpx-vp9`): no `-preset` in its options, and
`-preset nonsense` on a real encode exits 0 because the flag is accepted and ignored. The VP9 row
therefore changed nothing and said nothing.

The ladder is declared here in DISPLAY order, fastest first, and each rung carries the exact token
that goes on the command line. `src/ui/pages/encoder_options.py` paints `options()`; `src/media/GenerateFFMpegCommand.py`
asks for `option_args()`. One table, so the row cannot offer a value the builder does not run.

The five legacy class names stay accepted forever: every existing `settings.txt` on this machine
carries one of them (`video_encoder_speed,medium`), and a stored value that suddenly means nothing
would be dropped by the store's writer and read back as a default - the reset this wave is fixing.
`coerce()` maps a class to the codec's own rung; the mapping is copied from the old builder
(`medium` -> `p4` for NVENC, `veryfast` for libx264, `8` for SVT-AV1), so an upgrade does not silently
change any render.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The class names the row used to offer for every encoder, fastest first. Accepted on input forever.
SPEED_CLASSES: tuple[str, ...] = ("fastest", "fast", "medium", "slow", "placebo")


@dataclass(frozen=True)
class Encoder:
    """One encoder as the settings row and the command builder both see it.

    `settings_name` is the value stored in `settings.txt` (what the combo's item data carries);
    `ffmpeg_name` is the `-c:v` argument (the legacy NVENC/VAAPI tokens differ from it; the row
    shows the ffmpeg name). `option` is the flag that carries the rung (`-preset` or `-cpu-used`); `None`
    means the encoder has no speed control at all (an intra-only or lossless codec) and the row must
    not pretend otherwise.
    """

    settings_name: str
    ffmpeg_name: str
    option: str | None
    rungs: tuple[str, ...]  # native tokens, fastest first
    legacy: tuple[tuple[str, str], ...]  # class name -> native token
    #: The tune flag (`-tune`, `-tune-content` for VP9) and its values; `None` = the
    #: encoder exposes no tune, so the row says so instead of offering a knob that does nothing.
    tune_option: str | None = None
    tunes: tuple[str, ...] = ()

    def options(self) -> list[tuple[str, str]]:
        """`[(label, stored value)]`, fastest first - what the combo is populated with."""
        return [(rung, rung) for rung in self.rungs]

    def tune_options(self) -> list[tuple[str, str]]:
        """`[(label, stored value)]` for the tune row: the encoder default (no flag) first."""
        if not self.tune_option:
            return []
        return [("default", "")] + [(tune, tune) for tune in self.tunes]

    def coerce_tune(self, value: str | None) -> str:
        """A tune token THIS encoder accepts, or "" (no flag) for anything else incl. None."""
        text = str(value or "").strip()
        return text if text in self.tunes else ""

    def coerce(self, value: str | None) -> str:
        """A native token for THIS encoder, from a native token, a legacy class, or nothing.

        Never raises and never returns something outside `rungs`: a hand-edited or upgraded-away
        value must land on the default rung, not on a token the encoder rejects.
        """
        text = str(value or "").strip()
        if text in self.rungs:
            return text
        mapped = dict(self.legacy).get(text)
        if mapped is not None:
            return mapped
        return dict(self.legacy)["medium"]


def _legacy(fastest: str, fast: str, medium: str, slow: str, placebo: str) -> tuple[tuple[str, str], ...]:
    return tuple(zip(SPEED_CLASSES, (fastest, fast, medium, slow, placebo)))


#: libx264 / libx265 carry the ten x264 preset names. `-preset veryfast` is what `fastest` always
#: meant here, so it stays the mapping for that class.
_X26X_RUNGS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
_X26X_LEGACY = _legacy("veryfast", "fast", "medium", "slow", "placebo")

#: NVENC (h264/hevc/av1): `-preset` is p1..p7, p1 fastest. `-h encoder=hevc_nvenc` reports the range
#: 0..18 with `p4` as the default; only p1..p7 are speed presets, the rest are aliases.
_NVENC_RUNGS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
_NVENC_LEGACY = _legacy("p1", "p2", "p4", "p6", "p7")

#: SVT-AV1: `-preset` is an integer 0..13, 13 fastest - the reverse of the numeric order, which is why
#: the display order is spelled out rather than generated.
_SVTAV1_RUNGS = tuple(str(value) for value in range(13, -1, -1))
_SVTAV1_LEGACY = _legacy("13", "12", "8", "4", "0")

#: libvpx-vp9 has no `-preset`. Its speed is `-cpu-used` 0..8, 8 fastest, with `-deadline good` as the
#: default the app already runs. A value of 9..15 exists in libvpx but ffmpeg's range is -8..8.
_VP9_HEAD = ("-deadline", "good")
_VP9_RUNGS = tuple(str(value) for value in range(8, -1, -1))
_VP9_LEGACY = _legacy("8", "6", "4", "2", "0")

#: VAAPI: `-quality` trades speed against quality, higher is faster (`-h encoder=h264_vaapi`:
#: "Set encode quality (trades off against speed, higher is faster)", the Intel/AMD driver
#: range is 1..7). Display order fastest first.
_VAAPI_RUNGS = ("7", "6", "5", "4", "3", "2", "1")
_VAAPI_LEGACY = _legacy("7", "6", "4", "2", "1")

#: QSV: `-preset` takes the x264 preset names (`-h encoder=hevc_qsv`: veryfast 7 .. veryslow 1).
_QSV_RUNGS = ("veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")
_QSV_LEGACY = _legacy("veryfast", "fast", "medium", "slow", "veryslow")

#: AMF: `-preset` is balanced/speed/quality/high_quality (`-h encoder=h264_amf`).
_AMF_RUNGS = ("speed", "balanced", "quality", "high_quality")
_AMF_LEGACY = _legacy("speed", "speed", "balanced", "quality", "high_quality")


ENCODERS: dict[str, Encoder] = {
    encoder.settings_name: encoder
    for encoder in (
        Encoder("libx264", "libx264", "-preset", _X26X_RUNGS, _X26X_LEGACY,
                tune_option="-tune",
                tunes=("film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode", "zerolatency")),
        Encoder("libx265", "libx265", "-preset", _X26X_RUNGS, _X26X_LEGACY,
                tune_option="-tune",
                tunes=("film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode", "zerolatency")),
        # VP9's `-tune` is only psnr/ssim metric tuning; `-tune-content` is its quality lever.
        Encoder("vp9", "libvpx-vp9", "-cpu-used", _VP9_RUNGS, _VP9_LEGACY,
                tune_option="-tune-content", tunes=("default", "screen", "film")),
        Encoder("av1", "libsvtav1", "-preset", _SVTAV1_RUNGS, _SVTAV1_LEGACY),
        # Intra-only / lossless codecs: no speed control exists, and the row must say so instead of
        # offering five values that reach no option. `prores_ks` has `-profile`, `ffv1` its coder,
        # `utvideo` its `-compression_level`; those are the quality row's business, not this one.
        Encoder("prores", "prores_ks", None, (), ()),
        Encoder("ffv1", "ffv1", None, (), ()),
        Encoder("utvideo", "utvideo", None, (), ()),
        Encoder("x264_nvenc", "h264_nvenc", "-preset", _NVENC_RUNGS, _NVENC_LEGACY,
                tune_option="-tune", tunes=("hq", "ll", "ull", "lossless")),
        Encoder("x265_nvenc", "hevc_nvenc", "-preset", _NVENC_RUNGS, _NVENC_LEGACY,
                tune_option="-tune", tunes=("hq", "uhq", "ll", "ull", "lossless")),
        # Plain name now: inapplicable cards are filtered out of the row by
        # `encoder_applicable` instead of carrying a "(40 series and up)" hint the row
        # would happily offer on a card that cannot run it.
        Encoder("av1_nvenc", "av1_nvenc", "-preset", _NVENC_RUNGS, _NVENC_LEGACY,
                tune_option="-tune", tunes=("hq", "uhq", "ll", "ull", "lossless")),
        # Hardware encoders for Intel/AMD GPUs. VAAPI is the Linux path both vendors'
        # drivers speak; QSV is Intel's own stack, AMF AMD's. The tokens match the
        # backend preset tags (`backend/rve_backend/utils/encoders.py`).
        Encoder("x264_vaapi", "h264_vaapi", "-quality", _VAAPI_RUNGS, _VAAPI_LEGACY),
        Encoder("x265_vaapi", "hevc_vaapi", "-quality", _VAAPI_RUNGS, _VAAPI_LEGACY),
        Encoder("av1_vaapi", "av1_vaapi", "-quality", _VAAPI_RUNGS, _VAAPI_LEGACY),
        Encoder("h264_qsv", "h264_qsv", "-preset", _QSV_RUNGS, _QSV_LEGACY),
        Encoder("hevc_qsv", "hevc_qsv", "-preset", _QSV_RUNGS, _QSV_LEGACY),
        Encoder("av1_qsv", "av1_qsv", "-preset", _QSV_RUNGS, _QSV_LEGACY),
        Encoder("h264_amf", "h264_amf", "-preset", _AMF_RUNGS, _AMF_LEGACY),
        Encoder("hevc_amf", "hevc_amf", "-preset", _AMF_RUNGS, _AMF_LEGACY),
        Encoder("av1_amf", "av1_amf", "-preset", _AMF_RUNGS, _AMF_LEGACY),
    )
}

#: AV1 NVENC needs Ada Lovelace or newer (RTX 40 series): compute capability 8.9.
AV1_NVENC_MIN_CAPABILITY = (8, 9)


def encoder_applicable(
    settings_name: str,
    *,
    compute_capability=None,
    vendors=frozenset(),
    platform: str = "linux",
) -> bool:
    """Whether this machine can actually run the encoder - the row's filter, pure and testable.

    Software encoders always apply. NVENC needs an NVIDIA card (a compute capability is
    the evidence; the vendor set is the fallback), AV1 NVENC additionally Ada or newer.
    VAAPI is the Linux Intel/AMD path: an NVIDIA DRM node does not make the VAAPI encoders
    usable, and Windows/macOS have no VAAPI. QSV needs Intel, AMF needs AMD; both are
    Windows/Linux stacks and need the vendor in the probe's set, never a blanket platform
    guess (that offered QSV and AMF on every Windows NVIDIA machine). macOS's hardware path
    is VideoToolbox, not in this catalog.
    An encoder this build does not know stays offered: filtering must never hide a
    codec a newer catalog added without its rule.
    """
    found = spec(settings_name)
    if found is None:
        return True
    ffmpeg_name = found.ffmpeg_name
    vendor_set = {str(vendor).lower() for vendor in vendors}
    if ffmpeg_name.endswith("_nvenc"):
        if ffmpeg_name == "av1_nvenc":
            return compute_capability is not None and tuple(compute_capability) >= AV1_NVENC_MIN_CAPABILITY
        return compute_capability is not None or "nvidia" in vendor_set
    if ffmpeg_name.endswith("_vaapi"):
        return platform == "linux" and bool(vendor_set - {"nvidia"})
    if ffmpeg_name.endswith("_qsv"):
        return platform in ("linux", "win32") and "intel" in vendor_set
    if ffmpeg_name.endswith("_amf"):
        return platform in ("linux", "win32") and "amd" in vendor_set
    return True


def _base(codec: str) -> str:
    """The encoder key without a trailing hardware/experiment hint: `av1_nvenc (40 series and up)`."""
    text = str(codec or "").strip()
    if text.endswith(")") and " (" in text:
        text = text.split(" (", 1)[0]
    return text


def spec(codec: str) -> Encoder | None:
    """The encoder's declaration, or None for a codec this build does not know."""
    text = str(codec or "").strip()
    found = ENCODERS.get(text)
    if found is not None:
        return found
    base = _base(text)
    if base in ENCODERS:
        return ENCODERS[base]
    # `av1_nvenc` is the settings_name-without-hint; reach it from both spellings.
    for encoder in ENCODERS.values():
        if encoder.ffmpeg_name == base or encoder.settings_name == base:
            return encoder
    return None


def key(codec: str) -> str:
    """The logical name the command builder matches on: the stored value without its hardware hint.

    The settings row stores `av1_nvenc (40 series and up)` and the builder's arms are written against
    `av1_nvenc`; one spelling has to be chosen for the `match`, and this is that spelling. An encoder this
    build does not carry comes back unchanged, so its own arm still runs.
    """
    declared = spec(codec)
    return _base(declared.settings_name) if declared is not None else str(codec or "").strip()


def has_speed(codec: str) -> bool:
    found = spec(codec)
    return bool(found and found.option and found.rungs)


def options(codec: str) -> list[tuple[str, str]]:
    """The combo's `[(label, stored value)]` for this codec; empty when it has no speed control."""
    found = spec(codec)
    return found.options() if found else []


def coerce(codec: str, value: str | None) -> str:
    """A token THIS codec accepts, from a class name, a token, or anything else."""
    found = spec(codec)
    return found.coerce(value) if found else ""


def option_args(codec: str, value: str | None) -> list[str]:
    """The command-line args for the chosen speed; `[]` when the codec has no speed option."""
    found = spec(codec)
    if found is None or not found.option or not found.rungs:
        return []
    args = list(_VP9_HEAD) if found.ffmpeg_name == "libvpx-vp9" else []
    return args + [found.option, found.coerce(value)]


def has_tune(codec: str) -> bool:
    found = spec(codec)
    return bool(found and found.tune_option and found.tunes)


def tune_options(codec: str) -> list[tuple[str, str]]:
    """The tune combo's `[(label, stored value)]` for this codec; empty when it has no tune."""
    found = spec(codec)
    return found.tune_options() if found else []


def coerce_tune(codec: str, value: str | None) -> str:
    """A tune token THIS codec accepts, or "" (no flag) for anything else incl. None."""
    found = spec(codec)
    return found.coerce_tune(value) if found else ""


def tune_args(codec: str, value: str | None) -> list[str]:
    """The command-line args for the chosen tune; `[]` for the default or a tuneless codec."""
    found = spec(codec)
    if found is None or not found.tune_option:
        return []
    tune = found.coerce_tune(value)
    return [found.tune_option, tune] if tune else []


def ffmpeg_name(codec: str) -> str:
    """The `-c:v` argument for a stored encoder value; the value itself when it is unknown."""
    found = spec(codec)
    return found.ffmpeg_name if found else str(codec or "").strip()


def stored_values() -> tuple[str, ...]:
    """Every token a settings file may legitimately carry, for any codec - the store's domain.

    The union, not the current codec's list: the store validates a value without knowing which
    encoder it will be paired with, and dropping a token that is valid for another codec is how a
    codec switch used to lose the row's value.
    """
    values: list[str] = list(SPEED_CLASSES)
    for encoder in ENCODERS.values():
        for rung in encoder.rungs:
            if rung not in values:
                values.append(rung)
    return tuple(values)
