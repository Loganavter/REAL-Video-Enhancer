"""Video info readers over one ffprobe-backed `VideoProbe`.

`FFMpegInfoWrapper` is a thin compatibility wrapper over `ffprobe.VideoProbe` (ffprobe JSON,
never `ffmpeg -i` text scraping). `OpenCVInfo` keeps its constructor and getter API but no longer
opens `cv2.VideoCapture` for metadata: every getter reads the same `VideoProbe` snapshot, and the
frame count/duration still go through `MediaCount`'s one-read precedence.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

if __package__:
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
    from .ffprobe import VideoProbe
    from .pixel_depth import source_bit_depth
    try:
        from .util import log
    except Exception:  # pragma: no cover - minimal standalone load
        def log(*args, **kwargs):
            print(*args, **kwargs)
else:
    import importlib.util as _importlib_util
    import os as _os
    import sys as _sys

    def _load_sibling(module_name: str):
        full_name = f"_rve_backend_utils_{module_name}"
        cached = _sys.modules.get(full_name)
        if cached is not None:
            return cached
        path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), f"{module_name}.py")
        spec = _importlib_util.spec_from_file_location(full_name, path)
        module = _importlib_util.module_from_spec(spec)
        _sys.modules[full_name] = module
        spec.loader.exec_module(module)
        return module

    _ffprobe = _load_sibling("ffprobe")
    _mediacount = _load_sibling("MediaCount")
    _pixel_depth = _load_sibling("pixel_depth")
    _color_signal = _load_sibling("color_signal")
    VideoProbe = _ffprobe.VideoProbe
    source_bit_depth = _pixel_depth.source_bit_depth
    is_hdr_signal = _color_signal.is_hdr_signal
    MEASURED_CONTAINER = _mediacount.MEASURED_CONTAINER
    MEASURED_DURATION_X_FPS = _mediacount.MEASURED_DURATION_X_FPS
    MEASURED_SEGMENT = _mediacount.MEASURED_SEGMENT
    SourceFact = _mediacount.SourceFact
    _slots_from_duration = _mediacount.slots_from_duration
    _source_duration = _mediacount.source_duration
    _source_frame_count = _mediacount.source_frame_count

    def log(*args, **kwargs):
        print(*args, **kwargs)


@dataclass(frozen=True)
class ColourBlock:
    """The four colour facts plus siting, in one shape for compatibility with older callers."""

    range: str | None = None
    space: str | None = None
    primaries: str | None = None
    transfer: str | None = None
    siting: str | None = None


class VideoInfo(ABC):
    @abstractmethod
    def get_duration_seconds(self) -> float:
        """A reader that cannot read a file answers 0.0, never raises."""
        return 0.0
    @abstractmethod
    def get_total_frames(self) -> int: ...
    @abstractmethod
    def get_width_x_height(self) -> List[int]: ...
    @abstractmethod
    def get_fps(self) -> float: ...
    def get_fps_rational(self) -> tuple[int, int] | None:
        """The rate's exact form (`24000/1001`) when the source stated one, else None."""
        return None
    @abstractmethod
    def get_color_space(self) -> str: ...
    @abstractmethod
    def get_pixel_format(self) -> str: ...
    def get_chroma_subsampling(self) -> str | None:
        """The source chroma layout (`4:2:0`/`4:2:2`/`4:4:4`/`4:0:0`) when the probe names one."""
        return None
    def get_chroma_location(self) -> str | None:
        """The source chroma siting (`left`/`center`/...) when the stream tag names one."""
        return None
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
        """The frame count this reader can answer, and the reading that answered it."""
        return SourceFact(
            _slots_from_duration(self.get_duration_seconds(), self.get_fps(), self.get_fps_rational()),
            MEASURED_DURATION_X_FPS,
        )

    def source_duration(self) -> SourceFact:
        """The file's length, and the reading that answered it."""
        return SourceFact(float(self.get_duration_seconds()), MEASURED_CONTAINER)


class FFMpegInfoWrapper(VideoInfo):
    """Compatibility reader over a `VideoProbe` snapshot (same getter names as before)."""

    def __init__(self, input_file: str, ffmpeg_path: str = "./bin/ffmpeg", *, ffprobe_path=None, probe=None):
        self.input_file = input_file
        self.ffmpeg_path = ffmpeg_path
        self.probe = probe if probe is not None else VideoProbe(
            input_file, ffprobe_path=ffprobe_path, ffmpeg_path=ffmpeg_path
        )
        self._frame_rate = None
        self._colour_block_cache = None

    def _fields(self) -> dict:
        snapshot = self.probe.snapshot()
        if snapshot is None:
            return {}
        return snapshot.fields

    def get_duration_seconds(self) -> float:
        try:
            return float(self._fields().get("duration") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def get_total_frames(self) -> int:
        """`duration x fps` - the SLOTS estimate. `frame_count()` is the answer; this is the estimate it may carry."""
        return _slots_from_duration(
            self.get_duration_seconds(), self.get_fps(), self.get_fps_rational()
        )

    def get_width_x_height(self) -> List[int]:
        fields = self._fields()
        try:
            return [int(fields.get("width") or 0), int(fields.get("height") or 0)]
        except (TypeError, ValueError):
            return [0, 0]

    def frame_rate(self) -> tuple[tuple[int, int] | None, float]:
        """The stream's ONE frame rate, as `(rational, float)`, read from the snapshot once and cached."""
        if self._frame_rate is None:
            fields = self._fields()
            rational = fields.get("fps_rational")
            if isinstance(rational, list):
                rational = tuple(rational)
            try:
                fps = float(fields.get("fps") or 0.0)
            except (TypeError, ValueError):
                fps = 0.0
            self._frame_rate = (rational, fps)
        return self._frame_rate

    def get_fps(self) -> float:
        return self.frame_rate()[1]

    def get_fps_rational(self) -> tuple[int, int] | None:
        return self.frame_rate()[0]

    def colour_block(self) -> ColourBlock:
        if self._colour_block_cache is None:
            fields = self._fields()
            self._colour_block_cache = ColourBlock(
                range=fields.get("color_range"),
                space=fields.get("color_space"),
                primaries=fields.get("color_primaries"),
                transfer=fields.get("color_transfer"),
                siting=fields.get("chroma_location"),
            )
        return self._colour_block_cache

    def check_color_opt(self, color_opt: str) -> str | None:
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
        return self.colour_block().range

    def get_color_transfer(self) -> str:
        return self.check_color_opt("Transfer")

    def get_pixel_format(self) -> str:
        return self._fields().get("pixel_format")

    def get_chroma_subsampling(self) -> str | None:
        return self._fields().get("chroma_subsampling")

    def get_chroma_location(self) -> str | None:
        return self._fields().get("chroma_location")

    def is_hdr(self) -> bool:
        return bool(self._fields().get("is_hdr"))

    def get_bitrate(self) -> int:
        try:
            return int(self._fields().get("bitrate") or 0)
        except (TypeError, ValueError):
            return 0

    def get_codec(self) -> str:
        codec = self._fields().get("codec")
        return codec if codec else "unknown"

    def get_bit_depth(self) -> int:
        """The source depth, read from the pixel-format name through the shared rule."""
        return source_bit_depth(self.get_pixel_format())


class OpenCVInfo(VideoInfo):
    """Backend video-info API kept over `VideoProbe`/`MediaCount` (no `cv2.VideoCapture` metadata probe)."""

    def __init__(
        self,
        input_file: str,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        ffmpeg_path: str = "./bin/ffmpeg",
        *,
        ffprobe_path=None,
    ):
        log("Getting Input Video Properties")
        self.input_file = input_file
        self.start_time = start_time
        self.end_time = end_time
        self.ffmpeg_path = ffmpeg_path
        self.video_probe = VideoProbe(input_file, ffprobe_path=ffprobe_path, ffmpeg_path=ffmpeg_path)
        self.ffmpeg_info = FFMpegInfoWrapper(
            input_file, ffmpeg_path=ffmpeg_path, probe=self.video_probe
        )

    def is_valid_video(self):
        snapshot = self.video_probe.snapshot()
        if snapshot is None:
            return False
        fields = snapshot.fields
        try:
            return bool(int(fields.get("width") or 0) > 0 and int(fields.get("height") or 0) > 0)
        except (TypeError, ValueError):
            return False

    def get_duration_seconds(self) -> float:
        # An unreadable file answers 0.0, never a crash.
        duration = float(self.ffmpeg_info.get_duration_seconds() or 0.0)
        if self.start_time is not None and self.end_time is not None:
            duration = self.end_time - self.start_time
        elif self.start_time and not self.end_time:
            duration = duration - self.start_time
        elif self.end_time and not self.start_time:
            duration = self.end_time
        return duration

    def frame_count(self) -> SourceFact:
        """The SOURCE frame count: ONE read per file, and the reading that answered it on the value."""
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
            declared_reader=lambda *_args: self.ffmpeg_info.probe.declared_frame_count(),
            packet_reader=lambda *_args: self.ffmpeg_info.probe.packet_count(),
        )
        self._frame_count = fact
        return fact

    def source_duration(self) -> SourceFact:
        """The file's length, read once: the container's own `Duration`, else frames / fps."""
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
        return self.ffmpeg_info.get_width_x_height()

    def get_fps(self) -> float:
        return self.ffmpeg_info.get_fps()

    def get_fps_rational(self) -> tuple[int, int] | None:
        return self.ffmpeg_info.get_fps_rational()

    def get_color_space(self) -> str:
        return self.ffmpeg_info.get_color_space()

    def get_pixel_format(self) -> str:
        return self.ffmpeg_info.get_pixel_format()

    def get_chroma_subsampling(self) -> str | None:
        return self.ffmpeg_info.get_chroma_subsampling()

    def get_chroma_location(self) -> str | None:
        return self.ffmpeg_info.get_chroma_location()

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
        pass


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
    "VideoInfo",
    "print_video_info",
]
