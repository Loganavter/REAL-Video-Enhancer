from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List
import subprocess
import re
try:
    import cv2
except ImportError:  # `FFMpegInfoWrapper` is pure string work on ffmpeg's own output; only `OpenCVInfo` needs OpenCV.
    cv2 = None       # Its probe keeps that dependency local, so a colour parse runs where OpenCV is not installed.
from typing import Optional
import sys

from ..pytorch.unicode_paths import staged_path


FFMPEG_COLORSPACES = [
    "rgb",
    "bt709",
    "unknown",
    "reserved",
    "fcc",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "ycgco",
    "bt2020nc",
    "bt2020c",
    "smpte2085",
    "chroma-derived-nc",
    "chroma-derived-c",
    "ictcp"
]

FFMPEG_COLOR_PRIMARIES = [
    "reserved0",
    "bt709",
    "unknown",
    "reserved",
    "bt470m",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "film",
    "bt2020",
    "smpte428",
    "smpte431",
    "smpte432",
    "jedec-p22"
]
FFMPEG_COLOR_TRC = [
    "reserved0",
    "bt709",
    "unknown",
    "reserved",
    "bt470m",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "linear",
    "log100",
    "log316",
    "iec61966-2-4",
    "bt1361e",
    "iec61966-2-1",
    "bt2020-10",
    "bt2020-12",
    "smpte2084",
    "smpte428",
    "arib-std-b67"
]

#: ffmpeg's two words for "limited range" and three for "full range", mapped to the pair swscale and the
#: encoders take (`-color_range tv|pc`).
_RANGE_ALIASES = {"tv": "tv", "limited": "tv", "pc": "pc", "full": "pc", "jpeg": "pc"}
#: ffmpeg prints these placeholders exactly like a real tag; they must answer None, never a value.
_UNSET_WORDS = frozenset({"unknown", "reserved", "reserved0", ""})
#: The field-order words that close the colour block.
_SITING_WORDS = ("progressive", "interlaced")
#: Every parenthesised group on the stream line; the colour block is one of them.
_PARENTHESISED = re.compile(r"\(([^()]*)\)")
#: The rate as a ratio, when the source states it that way: `24000/1001 fps`, `25/1 fps` (and `tbr`, which ffmpeg
#: prints beside the rate and which some lines carry instead of it).
_FPS_RATIONAL = re.compile(r"(?<![\w/.])(\d+)\s*/\s*(\d+)\s*(?:fps|tbr)\b", re.IGNORECASE)
#: A bare ratio on the line (`24000/1001` - e.g. a `r_frame_rate` field): accepted only when the line holds exactly
#: one, so a time base (`1/24000`) beside a rate cannot be mistaken for it. The word boundaries keep a codec tag
#: (`avc1 / 0x31637661`) from reading as a fraction.
_RATE_RATIO = re.compile(r"(?<![\w/.])(\d+)\s*/\s*(\d+)(?![\w/.])")
#: The rate as a decimal: `23.98 fps`. ffmpeg's `-i` stream line prints this form even for a 24000/1001 source.
_FPS_DECIMAL = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)\b", re.IGNORECASE)


def parse_frame_rate(stream_line: str | None) -> tuple[tuple[int, int] | None, float]:
    """One line's frame rate in BOTH forms: `(rational, float)`.

    The rational is what a container and a muxer named (`24000/1001`, `25/1`) and what `duration x rate` must
    multiply by to land on the container's own count; the float is what the pane shows. When the line prints only
    `23.98 fps` the rational is None and the float is all there is - the caller may not invent a ratio from a decimal
    (23.98 is not 24000/1001). An unreadable line answers `(None, 0.0)`, the same "no rate" the old `get_fps` gave.
    """
    text = stream_line or ""
    match = _FPS_RATIONAL.search(text)
    if match is not None:
        numerator, denominator = int(match.group(1)), int(match.group(2))
        if numerator > 0 and denominator > 0:
            return (numerator, denominator), numerator / denominator
    match = _FPS_DECIMAL.search(text)
    if match is not None:
        return None, float(match.group(1))
    # A ratio without the `fps`/`tbr` word (`r_frame_rate=24000/1001`) is accepted only when it is the line's ONLY
    # ratio: the decimal form wins when the line states one, and a sample-aspect (`SAR 1/1`) must not become a rate.
    ratios = _RATE_RATIO.findall(text)
    if len(ratios) == 1:
        numerator, denominator = int(ratios[0][0]), int(ratios[0][1])
        if numerator > 0 and denominator > 0:
            return (numerator, denominator), numerator / denominator
    return None, 0.0


@dataclass(frozen=True)
class ColourBlock:
    """The colour facts ffmpeg states in ONE place: `(range, matrix/primaries/transfer, siting)`.

    `ffmpeg -i` prints e.g. `yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive)`. Every field is
    optional: an untagged file prints `yuv420p(progressive)` and answers None for all four.
    """

    range: str | None = None
    space: str | None = None
    primaries: str | None = None
    transfer: str | None = None
    siting: str | None = None


def _known_tag(value: str | None, catalogue: List[str]) -> str | None:
    """`value` when ffmpeg named a real tag, None for a placeholder or a word this build does not know."""
    if value is None:
        return None
    value = value.strip().lower()
    if value in _UNSET_WORDS or value not in catalogue:
        return None
    return value


def _read_colour_fields(fields: List[str]) -> ColourBlock | None:
    """Turn the comma-separated fields of one parenthesised group into a `ColourBlock`.

    None means "this group is not the colour block": a codec profile (`hevc (Main 10)`, `h264 (High)`,
    `ffv1 (c)`) shares the parentheses but states no colour. The colour block itself is recognised by a
    range word, a `matrix/primaries/transfer` trio, or a trailing siting word.
    """
    if not fields:
        return None
    first = fields[0].strip().lower()
    range_value = _RANGE_ALIASES.get(first)
    # A range field (declared or a placeholder for one) is always followed by the tag/siting fields.
    rest = fields[1:] if (range_value is not None or first in _UNSET_WORDS) else fields

    space = primaries = transfer = None
    recognised = range_value is not None
    if rest and "/" in rest[0]:
        parts = [part.strip() for part in rest[0].split("/")]
        if len(parts) >= 3:
            space, primaries, transfer = parts[:3]
            recognised = True
            rest = rest[1:]
    elif rest and rest[0].strip().lower() not in _UNSET_WORDS and _known_tag(rest[0], FFMPEG_COLORSPACES):
        # A block without a range field: `yuv420p(bt709)` names the matrix and nothing else.
        space = rest[0]
        recognised = True
        rest = rest[1:]

    siting = rest[0].strip().lower() if rest else None
    if not recognised and not (siting and siting.startswith(_SITING_WORDS)):
        return None
    return ColourBlock(
        range=range_value,
        space=_known_tag(space, FFMPEG_COLORSPACES),
        primaries=_known_tag(primaries, FFMPEG_COLOR_PRIMARIES),
        transfer=_known_tag(transfer, FFMPEG_COLOR_TRC),
        siting=siting,
    )


def parse_colour_block(stream_line: str | None) -> ColourBlock | None:
    """Read the stream's one colour block, or None when the line carries none.

    The line is searched for its FIRST parenthesised group that reads as `(range, tags, siting)` - the
    codec profile's own parentheses are skipped - so the answer does not depend on the shape around
    the block (`hevc (Main 10),` and `ffv1 (c),` both reach it).
    """
    if not stream_line:
        return None
    for group in _PARENTHESISED.findall(stream_line):
        block = _read_colour_fields([field.strip() for field in group.split(",")])
        if block is not None:
            return block
    return None


if not __name__ == "__main__":
    from .MediaCount import (
        MEASURED_CONTAINER,
        MEASURED_DURATION_X_FPS,
        MEASURED_SEGMENT,
        SourceFact,
        slots_from_duration as _slots_from_duration,
        source_duration as _source_duration,
        source_frame_count as _source_frame_count,
    )
    from .color_signal import is_hdr_signal
    from .pixel_depth import source_bit_depth
    from .util import log, subprocess_popen_without_terminal
else:
    from color_signal import is_hdr_signal
    from util import log, subprocess_popen_without_terminal
    from pixel_depth import source_bit_depth
    from MediaCount import (
        MEASURED_CONTAINER,
        MEASURED_DURATION_X_FPS,
        MEASURED_SEGMENT,
        SourceFact,
        slots_from_duration as _slots_from_duration,
        source_duration as _source_duration,
        source_frame_count as _source_frame_count,
    )

class VideoInfo(ABC):
    @abstractmethod
    def get_duration_seconds(self) -> float: ...
    @abstractmethod
    def get_total_frames(self) -> int: ...
    @abstractmethod
    def get_width_x_height(self) -> List[int]: ...
    @abstractmethod
    def get_fps(self) -> float: ...
    def get_fps_rational(self) -> tuple[int, int] | None:
        """The rate's exact form (`24000/1001`) when the source stated one, else None.

        A concrete default because a reader that knows only the float is not wrong, it is less exact: the arithmetic
        falls back to `get_fps()` (see `MediaCount.slots_from_duration`).
        """
        return None
    @abstractmethod
    def get_color_space(self) -> str: ...
    @abstractmethod
    def get_pixel_format(self) -> str: ...
    @abstractmethod
    def get_color_transfer(self) -> str: ...
    @abstractmethod
    def get_color_primaries(self) -> str: ...
    @abstractmethod
    def get_color_range(self) -> str: ...
    @abstractmethod
    def get_bitrate(self) -> int: ...
    @abstractmethod
    def get_codec(self) -> str: ...
    @abstractmethod
    def is_hdr(self) -> bool: ...
    @abstractmethod
    def get_bit_depth(self) -> int: ...

    def frame_count(self) -> SourceFact:
        """The frame count this reader can answer, and the reading that answered it.

        A header-only reader (`FFMpegInfoWrapper`) can only estimate from `duration x fps`; `OpenCVInfo` overrides this
        with the one read (`MediaCount.source_frame_count`). Every consumer asks THIS, never its own idea. The
        estimate multiplies the RATIONAL rate when the line stated one (`slots_from_duration`).
        """
        return SourceFact(
            _slots_from_duration(self.get_duration_seconds(), self.get_fps(), self.get_fps_rational()),
            MEASURED_DURATION_X_FPS,
        )

    def source_duration(self) -> SourceFact:
        """The file's length, and the reading that answered it."""
        return SourceFact(float(self.get_duration_seconds()), MEASURED_CONTAINER)

class FFMpegInfoWrapper(VideoInfo):
    def __init__(self, input_file: str, ffmpeg_path: str = "./bin/ffmpeg"):
        self.input_file = input_file
        self.ffmpeg_path = ffmpeg_path
        self.stream_line = None
        self.stream_line_2 = None
        #: `(rational, float)` read ONCE from the stream line by `frame_rate()`; the two names below are its faces.
        self._frame_rate = None
        self._get_ffmpeg_info()

    def _get_ffmpeg_info(self):
        # NO OUTPUT SPEC. `-t 00:00:00 -f null /dev/null` ran ffmpeg's whole output pipeline (open the muxer, analyse
        # the input for it) for text it prints anyway: measured 2026-12-09 on a 2880x2160 clip, 134.5 ms per file
        # against 7.6 ms for the same stderr from a plain `-i`. A folder read pays that per file, which is what made a
        # batch listing feel slow; the parser below reads Duration/Stream/bitrate lines and needs no output at all
        # (ffmpeg exits 1 with "At least one output file must be specified", and only stderr is read).
        command = [
                self.ffmpeg_path,
                "-hide_banner",
                "-i",
                self.input_file,
        ]

        self.ffmpeg_output_raw:str = subprocess_popen_without_terminal(command,  stderr=subprocess.PIPE, errors="replace").stderr.read()
        self.ffmpeg_output_stripped = self.ffmpeg_output_raw.lower().strip()
        try:
            for line in self.ffmpeg_output_raw.split("\n"):
                if "Stream #" in line and "Video" in line:
                    self.stream_line = line
                    self.ffmpeg_output_raw = self.ffmpeg_output_raw.replace(line, "")
                    break

            for line in self.ffmpeg_output_raw.split("\n"):
                if "Stream #" in line and "Video" in line:
                    self.stream_line_2 = line
                    self.ffmpeg_output_raw = self.ffmpeg_output_raw.replace(line, "")
                    break
            if self.stream_line is None:
                log("No video stream found in the input file.")
        except Exception:
            log(f"ERROR: Input file seems to have no video stream!", file=sys.stderr)
            exit(1)
            

    def get_duration_seconds(self) -> float:
        total_duration:float = 0.0

        duration = re.search(r"duration: (.*?),", self.ffmpeg_output_stripped).groups()[0]
        hours, minutes, seconds = duration.split(":")
        total_duration += int(int(hours) * 3600)
        total_duration += int(int(minutes) * 60)
        total_duration += float(seconds)
        return round(total_duration, 2)

    def get_total_frames(self) -> int:
        """`duration x fps` - the SLOTS estimate. `frame_count()` is the answer; this is the estimate it may carry."""
        return _slots_from_duration(
            self.get_duration_seconds(), self.get_fps(), self.get_fps_rational()
        )

    def get_width_x_height(self) -> List[int]:
        width, height = re.search(r"video:.* (\d+)x(\d+)",self.ffmpeg_output_stripped).groups()[:2]
        return [int(width), int(height)]

    def frame_rate(self) -> tuple[tuple[int, int] | None, float]:
        """The stream's ONE frame rate, as `(rational, float)`, parsed once and cached.

        The stream line is the only place this reader looks: its first video stream states the rate, and a second
        video line is only a fallback for a file whose first stream printed none. Everything that needs the rate asks
        here or through `get_fps`/`get_fps_rational`, so one file cannot answer two rates.
        """
        cached = getattr(self, "_frame_rate", None)
        if cached is None:
            cached = parse_frame_rate(getattr(self, "stream_line", None))
            if cached[1] <= 0.0:
                cached = parse_frame_rate(getattr(self, "stream_line_2", None))
            if cached[1] <= 0.0:
                # Last resort for a synthetic/old wrapper that kept only the whole text: never a second media read.
                cached = parse_frame_rate(getattr(self, "ffmpeg_output_stripped", None))
            self._frame_rate = cached
        return cached

    def get_fps(self) -> float:
        """The rate as the pane displays it. An unreadable file answers 0.0, not an exception."""
        return self.frame_rate()[1]

    def get_fps_rational(self) -> tuple[int, int] | None:
        """The rate as the container stated it (`24000/1001`), or None when ffmpeg printed only a decimal."""
        return self.frame_rate()[0]
    
    def colour_block(self) -> ColourBlock:
        """The stream's declared colour facts, parsed once from its single `(...)` colour block.

        The block - `yuv420p10le(tv, bt2020nc/bt2020/smpte2084, progressive)` - is the only place a
        file declares what its samples mean, so range, space, primaries and transfer all read it here.
        `stream_line_2` is only a fallback for a file whose first video line states no colour at all.
        """
        cached = getattr(self, "_colour_block_cache", None)
        if cached is None:
            cached = (parse_colour_block(self.stream_line)
                      or parse_colour_block(self.stream_line_2)
                      or ColourBlock())
            self._colour_block_cache = cached
        return cached

    def check_color_opt(self, color_opt: str) -> str | None:
        """The named colour tag; kept as one door so the getters cannot drift apart again."""
        block = self.colour_block()
        match color_opt:
            case "Space":
                return block.space
            case "Primaries":
                return block.primaries
            case "Transfer":
                return block.transfer
        return None

    def get_color_space(self) -> str:
        return self.check_color_opt("Space")

    def get_color_primaries(self) -> str:
        return self.check_color_opt("Primaries")

    def get_color_range(self) -> str | None:
        """ffmpeg prints e.g. 'yuv420p10le(tv, bt709, progressive)'; the first field is
        the range. Without it swscale falls back to its own defaults and the RGB<->YUV
        round trip shifts colours (measured: |dU| ~6.6 levels on a bt709 source).

        The range is read from that colour block and NOWHERE else: splitting the line on its first
        `(` answered the codec profile instead (`hevc (Main 10)` -> `main 10`), so a declared `tv`
        was dropped and the caller fell back to its own default (measured 2026-12-09). None means the
        file does not declare a range - the caller, not this parser, decides what to do about that.
        """
        return self.colour_block().range

    def get_color_transfer(self) -> str:
        return self.check_color_opt("Transfer")

    def get_pixel_format(self) -> str:
        if self.stream_line:
            try:
                pixel_format = self.stream_line.split(",")[1].split("(")[0].strip()
                return pixel_format
            except Exception:
                log("ERROR: Cant detect pixel format.")
        return None
    
    def is_hdr(self) -> bool:
        """HDR is the transfer/primaries pair, never a substring (`utils/color_signal.py`).

        The search for `bt2020` anywhere in the text answered True for a bt2020 clip with an SDR transfer, and
        `getCurrentRenderOptions` fed that verdict to the pipeline decision - measured 2026-12-09: the clip ran
        the HDR path while the facts card said SDR.
        """
        return is_hdr_signal(self.get_color_transfer(), self.get_color_primaries())
    
    def get_bitrate(self) -> int:
        bitrate = re.search(r"bitrate: (\d+)", self.ffmpeg_output_stripped)
        if bitrate:
            return int(bitrate.groups()[0])
        return 0
    
    def get_codec(self) -> str:
        codec = re.search(r"video: (\w+)", self.ffmpeg_output_stripped)
        if codec:
            return codec.groups()[0]
        return "unknown"
    
    def get_bit_depth(self) -> int:
        """The source depth, read from the format NAME - the same answer the GUI's card shows.

        `10 if "p10le" in text else 8` answered 8 for `p010le` (what a hardware encoder writes),
        `yuv420p12le` and `rgb48le`, so the renderer kept those sources on an 8-bit pipe while the
        GUI said 10/12/16 for the same file (measured 2026-12-09). `pixel_depth.source_bit_depth` is
        the single rule, shared with `src/video_probe.py`; this method only feeds it the name.
        """
        return source_bit_depth(self.get_pixel_format())
    


class OpenCVInfo(VideoInfo):
    def __init__(self, input_file: str, start_time: Optional[float] = None, end_time: Optional[float] = None, ffmpeg_path: str = "./bin/ffmpeg"):
        log("Getting Input Video Properties")
        self.input_file = input_file
        self.start_time = start_time
        self.end_time = end_time
        # OpenCV builds the capture path in its own C++ (ANSI code page on Windows),
        # so a non-ASCII source is opened through an ASCII staging path. The staging
        # must outlive __init__: the capture reads frames for the object's lifetime,
        # which is why this is an entered context closed in __del__, not a `with`.
        self._staging = staged_path(input_file)
        staged_input = self._staging.__enter__()
        try:
            self.cap = cv2.VideoCapture(staged_input)
        except BaseException:
            self._staging.__exit__(*sys.exc_info())
            self._staging = None
            raise
        self.ffmpeg_path = ffmpeg_path
        self.ffmpeg_info = FFMpegInfoWrapper(input_file, ffmpeg_path=ffmpeg_path)

    def is_valid_video(self):
        #frame_count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        #log(f"Frame count: {frame_count}")
        #if frame_count <= 1:
        #    log("Invalid video: Frame count is less than or equal to 1.")
        #    return False
        
        return self.cap.isOpened() and self.cap.get(cv2.CAP_PROP_FRAME_COUNT) 

    def get_duration_seconds(self) -> float:
        # A probe of an UNREADABLE file answers 0.0, never a crash: the fps is 0 when the file could not be opened (an
        # empty path, a container with no video stream), and dividing by it raised ZeroDivisionError out of the probe
        # path - the app then showed `Rendering failed: ... Traceback` for what is really "this input cannot be read"
        # (measured 2026-11-27).
        fps = float(self.get_fps() or 0.0)
        duration = (float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0) / fps) if fps > 0.0 else 0.0

        if self.start_time is not None and self.end_time is not None:
            duration = self.end_time - self.start_time
        elif self.start_time and not self.end_time:
            duration = duration - self.start_time
        elif self.end_time and not self.start_time:
            duration = self.end_time
        return duration

    def frame_count(self) -> SourceFact:
        """The SOURCE frame count: ONE read per file, and the reading that answered it on the value.

        `MediaCount.source_frame_count` owns the order (the container's `nb_frames`, else an exact packet count, else
        `duration x fps`); this method only supplies the estimate's inputs and remembers the answer, because one probe
        must not be able to answer twice with different numbers. The count is exact for a whole file; a bounded segment
        is answered by its own timeline length, because the exact count over `-ss` would include the keyframe pre-roll
        (see `count_video_packets`).
        """
        cached = getattr(self, "_frame_count", None)
        if cached is not None:
            return cached
        fact = _source_frame_count(
            self.ffmpeg_path,
            self.input_file,
            start_time=self.start_time,
            end_time=self.end_time,
            fps=self.get_fps(),
            fps_rational=self.get_fps_rational(),
            duration=self.get_duration_seconds(),
        )
        self._frame_count = fact
        return fact

    def source_duration(self) -> SourceFact:
        """The file's length, read once: the container's own `Duration`, else frames / fps.

        `get_duration_seconds` stays what it is - the length THIS instance will read (a segment's own span, and the
        slot estimate the writer's CFR timeline pads against). This is the file's declared length, which is what the
        batch record, the printed info and the window report.
        """
        if self.start_time or self.end_time:
            return SourceFact(float(self.get_duration_seconds()), MEASURED_SEGMENT)
        return _source_duration(
            self.ffmpeg_info.get_duration_seconds(),
            self.frame_count(),
            self.get_fps(),
            self.get_fps_rational(),
        )

    def get_total_frames(self) -> int:
        return int(self.frame_count())

    def get_width_x_height(self) -> List[int]:
        res = [int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        return res


    def get_fps(self) -> float:
        """The ONE rate this file has: the stream line's, not OpenCV's second opinion.

        `cv2.CAP_PROP_FPS` read the same container a second time and could disagree with the line the backend already
        parsed (and it carried no rational at all). One file, one rate - the probe's (`FFMpegInfoWrapper.frame_rate`).
        """
        return self.ffmpeg_info.get_fps()

    def get_fps_rational(self) -> tuple[int, int] | None:
        return self.ffmpeg_info.get_fps_rational()

    def get_color_space(self) -> str:
        return self.ffmpeg_info.get_color_space()
    
    def get_pixel_format(self) -> str:
        return self.ffmpeg_info.get_pixel_format()
    
    def get_color_transfer(self) -> str:
        return self.ffmpeg_info.get_color_transfer()

    def get_color_primaries(self) -> str:
        return self.ffmpeg_info.get_color_primaries()

    def get_color_range(self) -> str:
        return self.ffmpeg_info.get_color_range()

    def get_bitrate(self) -> int:
        return self.ffmpeg_info.get_bitrate()
    
    def get_codec(self) -> str:
        return self.ffmpeg_info.get_codec()
    
    def is_hdr(self) -> bool:
        return self.ffmpeg_info.is_hdr()
    
    def get_bit_depth(self) -> int:
        return self.ffmpeg_info.get_bit_depth()
    

    def __del__(self):
        cap = getattr(self, "cap", None)
        if cap is not None:
            cap.release()
        staging = getattr(self, "_staging", None)
        if staging is not None:
            self._staging = None
            # After the capture is released, never before: the staged file is what
            # OpenCV reads frames from for the object's whole lifetime.
            staging.__exit__(None, None, None)

def print_video_info(video_info: VideoInfo):
    # The count and the length come with the reading that answered them: a header count, a demux count and a slots
    # estimate are different claims, and the app's consumers read this one answer (`Frame Count Measured:`).
    length = video_info.source_duration()
    frames = video_info.frame_count()
    print(f"Duration: {float(length)} seconds")
    print(f"Duration Measured: {length.measured}")
    print(f"Total Frames: {int(frames)}")
    print(f"Frame Count Measured: {frames.measured}")
    print(f"Resolution: {video_info.get_width_x_height()[0]}x{video_info.get_width_x_height()[1]}")
    print(f"FPS: {video_info.get_fps()}")
    # The two forms travel together across the process boundary: the app's arithmetic uses the ratio, its pane shows
    # the float. `None` means the source printed only `N fps` and the float is all there is.
    rational = video_info.get_fps_rational()
    print(f"FPS Rational: {rational[0]}/{rational[1]}" if rational else "FPS Rational: None")
    print(f"Color Space: {video_info.get_color_space()}")
    print(f"Color Transfer: {video_info.get_color_transfer()}")
    print(f"Color Primaries: {video_info.get_color_primaries()}")
    print(f"Pixel Format: {video_info.get_pixel_format()}")
    print(f"Video Codec: {video_info.get_codec()}")
    print(f"Video Bitrate: {video_info.get_bitrate()} kbps")
    print(f"Is HDR: {video_info.is_hdr()}")
    print(f"Bit Depth: {video_info.get_bit_depth()}")

__all__ = [
    "ColourBlock",
    "FFMpegInfoWrapper",
    "OpenCVInfo",
    "parse_colour_block",
    "parse_frame_rate",
    "print_video_info",
]

if __name__ == "__main__":
    video_path = "/home/pax/Downloads/ffv1_youtube_test2.mkv"
    #video_path = "/home/pax/Documents/test/LG New York HDR UHD 4K Demo.ts"
    #video_path = "/home/pax/Documents/test/out.mkv"
    #video_path = "/home/pax/Videos/TVアニメ「WIND BREAKER Season 2」ノンクレジットオープニング映像「BOYZ」SixTONES [AWlUVr7Du04]_gmfss-pro_deh264-span_janai-v2_72.0fps_3840x2160.mkv"
    """print("Using FFMpeg:")
    video_info = FFMpegInfoWrapper(video_path)
    print(f"Duration: {video_info.get_duration_seconds()} seconds")
    print(f"Total Frames: {video_info.get_total_frames()}")
    print(f"Resolution: {video_info.get_width_x_height()}")
    print(f"FPS: {video_info.get_fps()}")
    print(f"Color Space: {video_info.get_color_space()}")
    print("\nUsing OpenCV:")"""
    video_info = OpenCVInfo(video_path)
    print(f"Duration: {video_info.get_duration_seconds()} seconds")
    print(f"Total Frames: {video_info.get_total_frames()}")
    print(f"Resolution: {video_info.get_width_x_height()}")
    print(f"FPS: {video_info.get_fps()}")
    print(f"Color Space: {video_info.get_color_space()}")
    print(f"Color Transfer: {video_info.get_color_transfer()}")
    print(f"Color Primaries: {video_info.get_color_primaries()}")
    print(f"Pixel Format: {video_info.get_pixel_format()}")
    print(f"Video Codec: {video_info.get_codec()}")
    print(f"Video Bitrate: {video_info.get_bitrate()} kbps")
    print(f"Is HDR: {video_info.is_hdr()}")
    print(f"Bit Depth: {video_info.get_bit_depth()}")