"""What will actually be encoded, resolved ONCE.

The encoder line, the facts card, the queue dialog and the backend invocation all answer questions about
the same decision - which pixel format, how deep, HDR or not, which colour tags - and until 2026-12-09
they answered them in different places with slightly different rules. The card said `8 bit` for a 10-bit
source while its own Encoder row read `-pix_fmt yuv420p10le`, because the delivery-depth upgrade lived in
`SettingsTab` (which builds the command) and the card recomputed the number from the HDR flag.

This module owns that decision. Everything else reads a plan:

    plan = resolve_encode_plan(settings, source=SourceFacts(...))
    plan.pixel_format      # the name ffmpeg gets: plan.command() carries it as `-pix_fmt`
    plan.bit_depth         # derived from `pixel_format`, never from a flag
    plan.hdr               # the TRANSFER/primaries signal and the user's auto switch, together
    plan.color_space/...   # what the encoder is told

Pure Python, no Qt: the rule is testable without a window, and `FFMpegCommand` stays the executor.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..models.VideoEncoderCatalog import coerce_tune as _catalog_coerce_tune
from .GenerateFFMpegCommand import FFMpegCommand
from .video_probe import is_hdr_signal, source_bit_depth


def _coerce_tune(encoder: str, tune) -> str:
    """The tune token THIS encoder accepts, or "" (no flag) - one table, the catalog's."""
    return _catalog_coerce_tune(encoder, tune)

#: The settings page stores what the combo SHOWS; the encoder needs the ffmpeg name.
PIXEL_FORMAT_ITEMS: dict[str, str] = {
    "yuv420p": "yuv420p",
    "yuv422p": "yuv422p",
    "yuv444p": "yuv444p",
    "yuv420p (10 bit)": "yuv420p10le",
    "yuv422p (10 bit)": "yuv422p10le",
    "yuv444p (10 bit)": "yuv444p10le",
}

#: ffmpeg pixel-format token -> the label the Video Pixel Format combo shows. The plain forms are the reverse of
#: `PIXEL_FORMAT_ITEMS`; the aliases cover hardware spellings a hand-written encoder line may carry (`p010le`,
#: `nv12`) and the short software names. Used when a manual command line is handed back to the rows by an encoder or
#: speed change: the line's bit depth is the user's choice and must not silently drop to the combo's default 8-bit.
_PIXEL_FORMAT_LABELS: dict[str, str] = {value: key for key, value in PIXEL_FORMAT_ITEMS.items()}
_PIXEL_FORMAT_ALIASES: dict[str, str] = {
    "p010le": "yuv420p10le",
    "p010": "yuv420p10le",
    "420p10le": "yuv420p10le",
    "yuv420p10": "yuv420p10le",
    "nv12": "yuv420p",
    "420p": "yuv420p",
    "yuvj420p": "yuv420p",
    "yuvj422p": "yuv422p",
    "yuvj444p": "yuv444p",
}


def pixel_format_label(token) -> str | None:
    """The Video Pixel Format combo label for an ffmpeg pixel-format token, or None when unrecognised."""
    key = str(token or "").strip().lower()
    if not key:
        return None
    key = _PIXEL_FORMAT_ALIASES.get(key, key)
    return _PIXEL_FORMAT_LABELS.get(key)

@dataclass(frozen=True)
class SourceFacts:
    """What the probe found. Empty strings are honest: an untagged file says nothing."""

    pixel_format: str = ""
    color_space: str = ""
    color_primaries: str = ""
    color_transfer: str = ""

    @property
    def bit_depth(self) -> int:
        return source_bit_depth(self.pixel_format)

    @property
    def hdr_signal(self) -> bool:
        return is_hdr_signal(self.color_transfer, self.color_primaries)


@dataclass(frozen=True)
class EncodePlan:
    pixel_format: str
    bit_depth: int
    hdr: bool
    color_space: str | None
    color_primaries: str | None
    color_transfer: str | None
    encoder: str
    speed: str
    quality: str
    tune: str = ""

    def command(self) -> list[str]:
        """The encoder line, built from the plan and nothing else."""
        return FFMpegCommand(
            self.encoder,
            self.speed,
            self.quality,
            self.pixel_format,
            self.hdr,
            self.color_space,
            self.color_primaries,
            self.color_transfer,
            video_tune=self.tune,
        ).build_command()

    def command_line(self) -> str:
        return " ".join(self.command())


def resolve_encode_plan(settings, source: SourceFacts, *, hdr_mode: bool | None = None) -> EncodePlan:
    """Resolve the plan from the stored settings and what the probe found.

    The two decisions worth stating, because both were wrong somewhere before:

    * **The combo's pixel format is the delivery format.** A >=10-bit source or an HDR delivery used to
      upgrade an 8-bit choice to its 10-bit sibling here, so the value the user saw in the Video Pixel
      Format combo was silently not what encoded (reported 2026-12-13). The resolver no longer rewrites
      it: want 10-bit out, pick the 10-bit item. (The facts card still reads the depth from this plan,
      so card and line cannot disagree the way they did in 2026-12-09.)
    * **HDR is the transfer/primaries signal**, never the bit depth (a 10-bit bt709 clip is SDR), and only
      when the user's auto switch is on. `hdr_mode` may be passed explicitly by a caller that already
      decided; otherwise it is resolved here from the same rule.
    """
    stored = settings.settings
    pixel_format = PIXEL_FORMAT_ITEMS.get(stored["video_pixel_format"], stored["video_pixel_format"])

    if hdr_mode is None:
        hdr_mode = bool(source.hdr_signal and str(stored.get("auto_hdr_mode", "True")) == "True")
    else:
        hdr_mode = bool(hdr_mode)

    # The tags the encoder is told are the SOURCE's, and only when the pipe is not plain 8-bit 4:2:0: an
    # untagged source keeps the encoder's own default rather than an invented one.
    declare_tags = source.pixel_format != "yuv420p"
    return EncodePlan(
        pixel_format=pixel_format,
        bit_depth=source_bit_depth(pixel_format),
        hdr=hdr_mode,
        color_space=(source.color_space or None) if declare_tags else None,
        color_primaries=(source.color_primaries or None) if declare_tags else None,
        color_transfer=(source.color_transfer or None) if declare_tags else None,
        encoder=str(stored["encoder"]).replace(" (experimental)", "").replace(" (40 series and up)", ""),
        speed=str(stored["video_encoder_speed"]),
        quality=str(stored["video_quality"]),
        tune=_coerce_tune(str(stored["encoder"]), stored.get("video_tune", "")),
    )


# --- reading the truth back out of the line that will run ------------------------------------------------

#: Tokens that carry a pixel format, in the order a command may state one. `-pix_fmt` is the plain form;
#: a hardware filter says `format=<name>` inside its own argument (`scale_vaapi=format=p010le`, where the
#: name is `p010le`, not `yuv420p10le`).
_FORMAT_OPTIONS = ("-pix_fmt", "-pixel_format", "-pix_fmt:v")


@dataclass(frozen=True)
class EncodeFacts:
    """What an encoder line actually encodes. Read from the line, never recomputed beside it."""

    pixel_format: str | None
    bit_depth: int | None
    hdr: bool
    color_space: str | None
    color_primaries: str | None
    color_transfer: str | None
    source: str
    # The encoder name and quality flag/value the line carries (`-c:v`, `-cq:v`/`-crf`/`-qp`):
    # read so a row can tell whether ITS value is the one the line runs, not only the format.
    encoder: str | None = None
    quality_flag: str | None = None
    quality_value: str | None = None

    @property
    def known(self) -> bool:
        return self.pixel_format is not None


def _option(tokens: list[str], names: tuple[str, ...]) -> str | None:
    for i, token in enumerate(tokens):
        if token in names and i + 1 < len(tokens):
            return tokens[i + 1].strip()
        for name in names:
            if token.startswith(name + "="):
                return token.split("=", 1)[1].strip()
    return None


def _format_from_tokens(tokens: list[str]) -> str | None:
    explicit = _option(tokens, _FORMAT_OPTIONS)
    if explicit:
        return explicit
    # A filter or device argument: `format=p010le`, `format=420p10le`, `format=nv12|p010le`.
    for token in tokens:
        if "format=" not in token:
            continue
        value = token.split("format=", 1)[1]
        for sep in (":", ",", "|", "["):
            value = value.split(sep, 1)[0]
        value = value.strip()
        if value:
            return value
    return None


def describe_encode(command: str | list[str]) -> EncodeFacts:
    """Read the effective encoder line: the format, the depth, the HDR verdict and the tags.

    This is the single source the pane, the queue dialog and the report read. It is deliberately tolerant of
    HOW an encoder names its format - `yuv420p10le`, `p010le`, `420p10le` inside a vaapi `format=`, `nv12` -
    because a fixed table of names is exactly what breaks when a hardware encoder spells it differently
    (user, 2026-12-09: "what about an encoder that writes 420p10le?").

    An unparsable line reports `pixel_format=None` rather than a guess: a card that invents `8 bit` is the
    defect this replaces.
    """
    import shlex

    tokens = command if isinstance(command, list) else shlex.split(command or "")
    pixel_format = _format_from_tokens(tokens)
    bit_depth = source_bit_depth(pixel_format) if pixel_format else None
    transfer = _option(tokens, ("-color_trc", "-color_transfer"))
    primaries = _option(tokens, ("-color_primaries",))
    space = _option(tokens, ("-colorspace", "-color_space"))
    quality_flag = next(
        (flag for flag in ("-cq:v", "-crf", "-qp") if _option(tokens, (flag,)) is not None),
        None,
    )
    return EncodeFacts(
        pixel_format=pixel_format,
        bit_depth=bit_depth,
        hdr=bool(transfer and primaries and is_hdr_signal(transfer, primaries)),
        color_space=space,
        color_primaries=primaries,
        color_transfer=transfer,
        source=command if isinstance(command, str) else " ".join(command),
        encoder=_option(tokens, ("-c:v", "-codec:v")),
        quality_flag=quality_flag,
        quality_value=_option(tokens, (quality_flag,)) if quality_flag else None,
    )
