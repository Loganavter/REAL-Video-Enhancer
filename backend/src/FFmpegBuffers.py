import queue
import re
import threading
import sys
from abc import ABC, abstractmethod
import os
import subprocess
import queue
import time
# Guarded like `utils/Util.py` does it: these two are used only by the reader's yuv420p path, and the argument
# builder must stay importable where they are absent (the harness unit tests, a verification cell).
try:
    import cv2
    import numpy as np
except ImportError:
    pass

from .utils.Util import (
    log,
    subprocess_popen_without_terminal,
)
from .utils.Encoders import  EncoderSettings
from .utils.Frame import Frame
from .utils.Segment import audio_trim_filter, segment_args

class Buffer(ABC):
    @abstractmethod
    def command(self) -> list[str]:
        pass


class FFmpegRead(Buffer):
    def __init__(
            self, 
            inputFile, 
            width, 
            height, 
            start_time, 
            end_time, 
            borderX, 
            borderY, 
            hdr_mode,
            high_bitdepth: bool | None = None,
            backend: str = "pytorch",
            device: str = "cuda",
            gpu_id: int = 0,
            dtype: str = "float16",
            color_space=None, 
            color_primaries=None, 
            color_transfer=None, 
            color_range=None,
            input_pixel_format: str | None = None,
            ffmpeg_path: str = "./bin/ffmpeg",
            stamp_pts: bool = False,
        ):
        
        self.inputFile = inputFile
        self.width = width
        self.height = height
        self.start_time = start_time
        self.end_time = end_time
        self.borderX = borderX
        self.borderY = borderY
        self.hdr_mode = hdr_mode
        # "high_bitdepth" is the DATA path (16-bit frames/pipe); "hdr_mode" is the COLOUR
        # tagging (bt2020/PQ). A 10-bit SDR source needs the former without the latter,
        # otherwise its precision is thrown away by an 8-bit rgb24 round trip (measured:
        # the conversion caps at ~44 dB vs ~79.5 dB for the 16-bit path).
        self.high_bitdepth = hdr_mode if high_bitdepth is None else high_bitdepth
        self.backend = backend
        self.device = device
        self.gpu_id = gpu_id
        self.dtype = dtype
        self.color_space = color_space
        self.color_primaries = color_primaries
        self.color_transfer = color_transfer
        self.color_range = color_range
        self.input_pixel_format = input_pixel_format
        self.yuv420pMOD = self.input_pixel_format == "yuv420p" and not self.high_bitdepth
        self.ffmpeg_path = ffmpeg_path
        #: Name every frame with its SOURCE presentation time (see `Frame.pts`). It costs one `showinfo` line per frame
        #: and one stderr drain thread, and it switches the pipe to `-fps_mode passthrough`: with the default CFR the
        #: muxer inserts held frames for PTS gaps, and those inserted frames exist in NO source frame, so a counter can
        #: never name them (495 pipe frames against a 493-frame container, measured).
        self.stamp_pts = bool(stamp_pts)
        #self.yuv420pMOD = False
        if self.high_bitdepth and not self.hdr_mode:
            # 3 bytes/pixel: the GPU does YUV->RGB itself (see TorchUtils.yuv420p10_to_tensor)
            self.inputFrameChunkSize = width * height * 3
        elif self.high_bitdepth:
            self.inputFrameChunkSize = width * height * 6
        else:
            if self.yuv420pMOD:
                self.inputFrameChunkSize = width * height * 3 // 2
            else:
                self.inputFrameChunkSize = width * height * 3
        command = self.command()
        log("FFMPEG READ COMMAND: " + str(command))
        self.readProcess = subprocess_popen_without_terminal(
            self.command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if self.stamp_pts else subprocess.DEVNULL,
        )
        self.readQueue = queue.Queue(maxsize=25)
        self._pts_queue = None
        self._pts_thread = None
        if self.stamp_pts:
            # `showinfo` prints one line per frame that enters the pipe, and pairing is by COUNT, not by wall order:
            # stderr is unbuffered and runs AHEAD of the pipe, so a frame's line is always ready before its bytes -
            # never missing. The drain thread is mandatory: an unread stderr fills its pipe and ffmpeg blocks.
            self._pts_queue = queue.Queue()
            self._pts_thread = threading.Thread(target=self._drain_pts, daemon=True)
            self._pts_thread.start()

    def command(self):

        command = [f"{self.ffmpeg_path}"]
        # the segment bound, before the input so the seek does not decode what precedes it (see segment_args)
        command += segment_args(self.start_time, self.end_time)
        command += [
            "-i",
            f"{self.inputFile}",
        ]

        filter_string = f"crop={self.width}:{self.height}:{self.borderX}:{self.borderY},scale=w=iw*sar:h=ih"
        if self.high_bitdepth and not self.hdr_mode:
            # YUV in, YUV out: only the SAR fix applies, no colour matrix involved
            pass
        elif not self.hdr_mode:
            # swscale defaults to bt601 when nothing says otherwise, which shifts chroma on
            # a bt709 source (measured |dU| ~6.6 levels without these two options).
            if self.color_space and not self.yuv420pMOD:
                filter_string += f":in_color_matrix={self.color_space}"
            # RGB output is full range; a YUV stream must stay in its own range.
            filter_string += (
                f":in_range={self.color_range or 'tv'}"
                f":out_range={'tv' if self.yuv420pMOD else 'pc'}"
            ) #+ ":in_range=limited:out_range=full,format=yuv420p" if self.yuv420pMOD == "yuv420p" else "" # fix dar != sar
        #if not self.hdr_mode:
        #    if self.input_pixel_format == "yuv420p":
        #        filter_string += ":in_range=tv:out_range=pc" # color shifts a smidgen but helps with artifacts when converting yuv to raw
        if self.stamp_pts:
            # The timestamp of the frame this filter chain hands over, printed once per frame; and NO CFR conversion,
            # so the pipe carries the container's own frames (493, not 495) and the line count matches the chunk count.
            filter_string += ",showinfo"
        command += [
            "-vf",
            filter_string,
            "-f",
            "image2pipe",
            "-pix_fmt",
            ("yuv420p10le" if not self.hdr_mode else "rgb48le") if self.high_bitdepth
            else (self.input_pixel_format if self.yuv420pMOD else "rgb24"),
            #"rgb48le" if self.hdr_mode else "rgb24",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{self.width}x{self.height}",
        ]
        if self.stamp_pts:
            # After the output spec: passthrough is an output option, and the default (CFR) inserts duplicate frames
            # for PTS gaps - frames no source contains.
            command += ["-fps_mode", "passthrough"]
        command += ["-"]

        log("FFMPEG READ COMMAND: " + str(command))
        return command

    # -- timestamps ---------------------------------------------------------------------------------
    _PTS_TIME = re.compile(r"pts_time:(-?\d+(?:\.\d+)?)")

    def _drain_pts(self) -> None:
        """One `pts_time` per pipe frame, in order; the sentinel None ends the stream (EOF or a dead process)."""
        stream = self.readProcess.stderr
        try:
            for line in iter(stream.readline, b""):
                match = self._PTS_TIME.search(line.decode("utf-8", "replace"))
                if match is not None:
                    self._pts_queue.put(float(match.group(1)))
        except Exception:
            pass
        self._pts_queue.put(None)

    def _take_pts(self) -> float | None:
        """The next frame's source time; None when the stream ended or the line never came."""
        if not self.stamp_pts or self._pts_queue is None:
            return None
        try:
            value = self._pts_queue.get(timeout=5.0)
        except queue.Empty:
            return None
        return None if value is None else float(value)

    def read_frame(self):
        chunk = self.readProcess.stdout.read(self.inputFrameChunkSize)
        if len(chunk) < self.inputFrameChunkSize:
            return None

        if self.yuv420pMOD:
            # Convert raw YUV420p data to RGB
            # The data is Y plane, then U plane, then V plane, concatenated.
            # cv2.COLOR_YUV420P2RGB expects a single channel image of shape (height * 3 // 2, width)
            np_frame = np.frombuffer(chunk, dtype=np.uint8)
            # Ensure height is an integer for reshape, Python 3 // operator already does this.
            yuv_image_height = self.height * 3 // 2
            yuv_image = np_frame.reshape((yuv_image_height, self.width))
            rgb_image = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2RGB_I420)
            # cv2.imwrite("temp_rgb_image.png", rgb_image)  # Debugging line, can be removed
            chunk = rgb_image.tobytes()
        
        return chunk

    def read_frames_into_queue(self):
        while True:
            chunk = self.read_frame()
            if chunk is None:
                break
            frame = Frame(self.backend, self.width, self.height, self.device, self.gpu_id, self.hdr_mode, self.dtype,
                          high_bitdepth=self.high_bitdepth)
            frame.yuv10_input = bool(self.high_bitdepth and not self.hdr_mode)
            frame.set_frame_bytes(chunk)
            if self.stamp_pts:
                # Paired AFTER the chunk was read: the line is buffered or imminent (stderr runs ahead), never late.
                frame.pts = self._take_pts()
            self.readQueue.put(frame)
        self.readQueue.put(None)

    def get(self) -> Frame:
        return self.readQueue.get()

    def close(self):
        self.readProcess.stdout.close()
        self.readProcess.terminate()


#: Containers whose index (`moov`) is written last: with `+faststart` ffmpeg relocates it at close.
_MP4_FAMILY = ("mp4", "mov", "m4v")


def resolve_movflags(output_file: str | None, extension: str | None, preview: bool) -> list[str]:
    """The `-movflags` value for this output, or `[]` when the container takes none.

    An export keeps `+faststart`: a finished file with its index at the front, seekable immediately.
    A *preview* render instead writes fragmented mp4 (`+frag_keyframe+empty_moov` - one fragment per
    keyframe, an empty index up front), because `+faststart` moves the index to the end **at close**:
    until ffmpeg exits the growing file has no index, so a reader following it cannot demux it at all.
    That reader is the preview surface's tail reader (plan-rve-video-preview-widget-2026-11-23).
    Matroska/TS (and everything else) are readable as they grow and stay untouched.
    """
    if not output_file:
        return []
    if str(extension or "").lower() not in _MP4_FAMILY:
        return []
    return ["+frag_keyframe+empty_moov"] if preview else ["+faststart"]


def resolve_output_pixel_format(requested: str | None, high_bitdepth: bool,
                                interpolating: bool = False) -> str:
    """Output pixel format when the caller did not choose one.

    A 10-bit source keeps its depth. That used to be a speed trade ("10-bit costs 2x NVENC"),
    and it was not: the encoder costs 1.47x (9.4 against 6.4 ms/frame at 2160p), and the 2x
    was swscale, inserted because the colour tags were declared on the *output* side - see
    `FFmpegWrite._color_tags`. With the tags on the input side the same 94-frame 2160p render
    takes 4.67 s at 10-bit against 4.64 s at 8-bit, so the ~6 dB are free.
    An explicit request always wins, and interpolated frames keep 8-bit because the
    interpolator works in 8 bits.
    """
    if requested:
        return requested
    return "yuv420p10le" if (high_bitdepth and not interpolating) else "yuv420p"


#: The four ffmpeg output options that describe the encoded stream, and the attribute each is read from.
OUTPUT_COLOUR_OPTIONS = (
    ("-colorspace", "color_space"),
    ("-color_primaries", "color_primaries"),
    ("-color_trc", "color_transfer"),
    ("-color_range", "color_range"),
)

#: Transfers that mean HDR, mirroring `src/video_probe.py` (the backend cannot import the GUI module).
_HDR_TRANSFERS = ("smpte2084", "arib-std-b67")

#: The output description a renderer falls back to when the source declares nothing. HDR appears here only when the
#: caller asked for the HDR pipeline, which is a signal decision made from the probe (`hdr_mode_wanted`).
SDR_OUTPUT_COLOUR = {"-colorspace": "bt709", "-color_primaries": "bt709",
                     "-color_trc": "bt709", "-color_range": "tv"}
HDR_OUTPUT_COLOUR = {"-colorspace": "bt2020nc", "-color_primaries": "bt2020",
                     "-color_trc": "smpte2084", "-color_range": "tv"}


def is_hdr_signal(color_transfer, color_primaries) -> bool:
    """PQ or HLG with bt2020 primaries; a bit depth is not a signal. See `src/video_probe.is_hdr_signal`."""
    transfer = str(color_transfer or "").strip().lower()
    primaries = str(color_primaries or "").strip().lower()
    return transfer in _HDR_TRANSFERS and primaries.startswith("bt2020")


def option_value(encoder_line: str | None, option: str) -> str | None:
    """The value `encoder_line` gives `option`, in either `-opt value` or `-opt=value` spelling."""
    tokens = (encoder_line or "").split()
    for index, token in enumerate(tokens):
        if token == option and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(option + "="):
            return token.split("=", 1)[1]
    return None


def named_colour_options(encoder_line: str | None) -> dict[str, str]:
    """The colour options the encoder line already names, keyed by the ffmpeg option."""
    named = {}
    for option, _attribute in OUTPUT_COLOUR_OPTIONS:
        value = option_value(encoder_line, option)
        if value is not None:
            named[option] = value
    return named


def source_colour_description(color_space, color_primaries, color_transfer, color_range,
                              hdr_mode: bool) -> dict[str, str]:
    """The colour description the OUTPUT must carry: the source's own tags, else the pipeline defaults.

    This is the write-side half of the rule `src/video_probe.hdr_mode_wanted` states for the pipeline: the tags
    describe the PIXELS, so they come from the source; a flag or a hard-coded encoder string cannot describe them.
    An untouched source (`None` from the probe) is not "bt709": it is undeclared, and only then do the defaults
    apply - bt709 for SDR, bt2020/PQ for a render the caller has already classified as HDR.
    """
    declared = {}
    for option, value in (("-colorspace", color_space), ("-color_primaries", color_primaries),
                          ("-color_trc", color_transfer), ("-color_range", color_range)):
        text = str(value or "").strip()
        if text:
            declared[option] = text
    transfer = declared.get("-color_trc", "").lower()
    primaries = declared.get("-color_primaries", "").lower()
    # PQ/HLG with bt2020 primaries is the signal. A missing primaries field beside PQ is still an HDR delivery
    # (every real PQ stream is bt2020), but a declared bt709 beside PQ is a contradiction we do not "fix" here.
    signal = transfer in _HDR_TRANSFERS and (not primaries or primaries.startswith("bt2020"))
    # The range says nothing about HDR (`tv` is the default of most SDR files), so only the three description
    # fields decide whether the source "declared" itself. An SDR description wins even over a stale HDR flag.
    described = any(declared.get(option) for option in ("-colorspace", "-color_primaries", "-color_trc"))
    hdr_description = signal or (bool(hdr_mode) and not described)
    defaults = HDR_OUTPUT_COLOUR if hdr_description else SDR_OUTPUT_COLOUR
    return {option: declared.get(option) or default for option, default in defaults.items()}


def resolve_output_colour_args(source: dict[str, str], named: dict[str, str],
                               source_is_hdr: bool) -> tuple[list[str], str | None]:
    """The output colour options this command still needs, and the ONE log line a disagreement earns.

    A tag the encoder line already names is left alone when it agrees (no duplicate flag). When it disagrees the
    SOURCE wins for a real HDR signal - a bt709 label on PQ/bt2020 pixels is the mislabelled-HDR class of bug - and
    the line wins for SDR, because the line is a deliberate user decision; either way the cost is named once:
    after the input, ffmpeg treats the output tag as a conversion request and pays it on the CPU every frame.
    """
    args: list[str] = []
    disagreements: list[tuple[str, str, str]] = []
    for option, value in source.items():
        line_value = named.get(option)
        if line_value is None:
            args += [option, value]
            continue
        if line_value.strip().lower() == value.lower():
            continue
        disagreements.append((option, line_value, value))
        if source_is_hdr:
            args += [option, value]
    if not disagreements:
        return args, None
    line_text = ", ".join(f"{option} {value}" for option, value, _source in disagreements)
    source_text = ", ".join(f"{option} {source}" for option, _line, source in disagreements)
    if source_is_hdr:
        notice = (f"colour tags: the source is HDR ({source_text}) but the encoder line says {line_text}; "
                  f"the source wins - a bt709/SDR label on PQ/HLG pixels misdescribes the file")
    else:
        notice = (f"colour tags: the encoder line overrides the source ({line_text} against {source_text}); "
                  f"ffmpeg inserts a CPU colour conversion for every frame")
    return args, notice


class FFmpegWrite(Buffer):
    def __init__(
        self,
        inputFile: str,
        outputFile: str,
        width: int,
        height: int,
        start_time: float,
        end_time: float,
        fps: float,
        crf: str,
        audio_bitrate: str,
        pixelFormat: str,
        overwrite: bool,
        custom_encoder: str,
        benchmark: bool,
        slowmo_mode: bool,
        upscaleTimes: int,
        interpolateFactor:int,
        ceilInterpolateFactor: int,
        video_encoder: EncoderSettings,
        audio_encoder: EncoderSettings,
        subtitle_encoder: EncoderSettings,
        hdr_mode: bool,
        mpv_output: bool,
        merge_subtitles: bool,
        high_bitdepth: bool | None = None,
        pipe_input_pixel_format: str | None = None,
        color_space: str = None,
        color_primaries: str = None,
        color_transfer: str = None,
        color_range: str = None,
        ffmpeg_path: str = "./bin/ffmpeg",
        ffmpeg_log_file: str = "ffmpeg_log.txt",
        preview: bool = False,
    ):
        self.inputFile = inputFile
        self.outputFile = outputFile
        if self.outputFile:
            self.outputFileExtension = os.path.split(self.outputFile)[-1].split(".")[-1]
        self.width = width
        self.height = height
        self.start_time = start_time
        self.end_time = end_time
        self.outputWidth = width * upscaleTimes
        self.outputHeight = height * upscaleTimes
        self.fps = fps
        self.crf = crf
        self.audio_bitrate = audio_bitrate
        self.pixelFormat = pixelFormat
        self.overwrite = overwrite
        self.custom_encoder = custom_encoder
        self.benchmark = benchmark
        self.slowmo_mode = slowmo_mode
        self.upscaleTimes = upscaleTimes
        self.interpolateFactor = interpolateFactor
        self.ceilInterpolateFactor = ceilInterpolateFactor
        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.subtitle_encoder = subtitle_encoder
        self.mpv_output = mpv_output
        self.hdr_mode = hdr_mode
        self.high_bitdepth = hdr_mode if high_bitdepth is None else high_bitdepth
        self.pipe_input_pixel_format = pipe_input_pixel_format
        self.merge_subtitles = merge_subtitles
        self.writeQueue = queue.Queue(maxsize=25)
        # Where the frame time actually goes on the writer side. `write_ms` is the part where
        # the pipe blocks us (ffmpeg draining); `wait_ms` is the writer idling because the
        # render loop has not produced anything. Comparing their sums against the render
        # loop's own total answers "is the encoder serialized behind the model?" without
        # guessing from a wall-clock difference that also contains startup and flush.
        self.write_stats = {"frames": 0, "bytes": 0, "write_ms": 0.0, "wait_ms": 0.0,
                            "max_write_ms": 0.0, "queue_max": 0}
        self.framesRendered: int = 1
        self.writeProcess = None
        self.color_space = color_space
        self.color_primaries = color_primaries
        self.color_transfer = color_transfer
        self.color_range = color_range
        self.ffmpeg_path = ffmpeg_path
        self.ffmpeg_log_file = ffmpeg_log_file
        # A preview render must be readable while it is still being written (fragmented mp4); an export must
        # not be (it keeps `+faststart`). Explicit, never inferred from the output path or its name.
        self.preview = preview
        self.outputFPS = (
            (self.fps * self.interpolateFactor)
            if not self.slowmo_mode
            else self.fps
        )
        self.ffmpeg_log = open(self.ffmpeg_log_file, "w", encoding='utf-8')
        try:
            command = self.command()
            log("\nFFMPEG WRITE COMMAND: " + str(command) + "\n")
            self.writeProcess = subprocess_popen_without_terminal(
                command,
                stdin=subprocess.PIPE,
                stderr=self.ffmpeg_log,
                stdout=subprocess.PIPE if self.mpv_output else self.ffmpeg_log,
                text=True,
                universal_newlines=True,
            )
        except Exception as e:
            self.onErroredExit()



    def _pipe_input_pixel_format(self) -> str:
        """What the raw pipe carries from the renderer to ffmpeg.

        This MUST be what the renderer packed, not what the encoder would prefer. It used to
        be derived from the encoder tag ("NVENC wants P010"), while the packer emits planar
        `yuv420p10le` unless `RVE_P010` is set - so every 10-bit source rendered with NVENC fed
        ffmpeg planar samples labelled P010 and came out at 12.7 dB against the reference.
        A format disagreement here cannot fail loudly: both are 16-bit words at 3 bytes/pixel.
        """
        forced = os.environ.get("RVE_PIPE")
        if forced:
            # Diagnostic only: the A/B of the pipe formats has to run on one build, or the comparison measures the code
            # as much as the pipe (`RVE_PIPE=rgb48le` is the old 6-bytes-per-pixel path).
            return forced
        if self.high_bitdepth:
            # HDR included: the packer converts with the source's matrix, so the pipe no longer carries rgb48le
            # (6 bytes/px) for ffmpeg to convert on the CPU.
            return self.pipe_input_pixel_format or "yuv420p10le"
        if not self.high_bitdepth and self.pipe_input_pixel_format == "yuv420p":
            # 8-bit planar pipe (RVE_YUV8): what the renderer packed, 1.5 bytes/pixel
            return "yuv420p"
        return "rgb48le" if self.high_bitdepth else "rgb24"

    def _color_tags(self) -> list[str]:
        """The colour description of the raw pipe, for the INPUT side of ffmpeg.

        These are input options, not output options, and that is not cosmetic: `-colorspace`
        placed after the input tells ffmpeg the *output* must be that space, so it inserts a
        swscale matrix conversion of every frame - measured 79.0 ms/frame against 16.6 ms/frame
        for the same stream at 2880x2160 10-bit (a 4.8x tax for a metadata declaration, and the
        real explanation of what looked like "10-bit output costs 2x NVENC": NVENC itself is
        9.4 against 6.4 ms/frame). On the input side the same tags produce the same container
        tags and no conversion at all.

        One matrix for every pipe: the SOURCE's, or bt709 when the source declares nothing. The old code returned
        nothing at all under `hdr_mode`, which left an RGB pipe to swscale's default matrix - measured bt601 against a
        bt709 source: -6.4 levels of green on saturated content, and only there (2026-11-23, 1440x1080, 24 frames).
        """
        pipe = self._pipe_input_pixel_format()
        args: list[str] = []
        if self.color_space:
            args += ["-colorspace", self.color_space]
        if self.color_range:
            args += ["-color_range", self.color_range]
        if self.color_primaries:
            args += ["-color_primaries", self.color_primaries]
        if self.color_transfer:
            args += ["-color_trc", self.color_transfer]
        if pipe in ("yuv420p10le", "p010le", "yuv420p", "rgb48le", "rgb24"):
            if not self.color_space:
                args += ["-colorspace", "bt2020nc" if self.hdr_mode else "bt709"]
            if not self.color_range:
                args += ["-color_range", "tv"]
        return args

    def _color_convert_args(self) -> list[str]:
        """RGB pipe -> YUV with an explicit matrix.

        When ffmpeg converts RGB rawvideo to YUV it picks its own default matrix (bt601),
        which shifts chroma on a bt709/bt2020 source - measured |dU| ~6.6 levels on a
        bt709 clip. Passing the source's own matrix/range removes that shift entirely.

        Only the RGB pipe needs a filter here; a YUV pipe is described by `_color_tags()` on the
        input side and must not be touched again. P010 used to fall through to this branch and got
        `scale=in_range=pc:...`: a full-range reinterpretation of a limited-range stream, which is
        what cost that pipe 31 dB against the planar reference (ledger C4).
        """
        if self.hdr_mode or self.custom_encoder is not None:
            return []
        if self._pipe_input_pixel_format() in ("yuv420p10le", "p010le", "yuv420p"):
            return []
        cs = self.color_space or "bt709"
        rng = self.color_range or "tv"
        args = ["-vf", f"scale=in_range=pc:out_color_matrix={cs}:out_range={rng}"]
        return args

    # -- the OUTPUT description ---------------------------------------------------------------------

    def _source_colour_tags(self) -> dict[str, str]:
        """What the encoded stream is, taken from the SOURCE probe (see `source_colour_description`)."""
        return source_colour_description(
            self.color_space, self.color_primaries, self.color_transfer, self.color_range,
            bool(self.hdr_mode),
        )

    def _source_is_hdr(self) -> bool:
        return is_hdr_signal(self.color_transfer, self.color_primaries)

    def _output_colour_args(self, skip: tuple[str, ...] = ()) -> list[str]:
        """Colour tags for the OUTPUT side, and one log line when the encoder line disagrees with the source.

        These are output options on purpose: the container's tags come from the encoder's stream, and a raw pipe
        cannot carry them itself. When the value equals the pipe's input tag ffmpeg sees no conversion to insert -
        the filter appears only when the two disagree (measured 2026-12-08: a `-colorspace` after `-i` that
        conflicts with the input added `auto_scale_0`, 79.0 against 16.6 ms/frame at 2880x2160 10-bit).

        `skip` names options this branch has already emitted itself (the prores full-range declaration).
        """
        source = {option: value for option, value in self._source_colour_tags().items() if option not in skip}
        args, notice = resolve_output_colour_args(
            source, named_colour_options(self.custom_encoder), self._source_is_hdr())
        if notice:
            log(notice)
        return args

    def _output_pixel_format(self) -> str:
        """The encoder's `-pix_fmt`, derived from the source DEPTH when the encoder line names none.

        A 10-bit source with no explicit pixel format used to reach the encoder's own default (8-bit). The
        delivery follows the source depth, the same fact `RenderVideo` uses to keep the pipe at 16 bit; an
        explicit `-pix_fmt` in the encoder line is a user request and is never overridden.
        """
        fmt = str(self.pixelFormat or "").strip()
        if not self.high_bitdepth:
            return fmt or "yuv420p"
        if fmt in ("", "yuv420p", "yuv422p", "yuv444p"):
            return {"yuv422p": "yuv422p10le", "yuv444p": "yuv444p10le"}.get(fmt, "yuv420p10le")
        return fmt

    def _output_pixel_format_args(self) -> list[str]:
        """`-pix_fmt` for the encoder, omitted when the encoder line already names one."""
        if option_value(self.custom_encoder, "-pix_fmt") is not None:
            return []
        return ["-pix_fmt", self._output_pixel_format()]



    def command(self):
        if self.mpv_output:
            command = [
                f"{self.ffmpeg_path}",
                "-loglevel",
                "error",
                "-framerate",
                f"{self.outputFPS}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                self._pipe_input_pixel_format(),
                *self._color_tags(),
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.outputWidth}x{self.outputHeight}",
                "-i",
                "-",
                "-r",
                f"{self.outputFPS}",
                "-f",
                "matroska",
                "-b:v",
                "15000k",
                "-crf",
                "0",
                *self._color_convert_args(),
                "-af",
                audio_trim_filter(self.start_time, self.end_time),

            ]
            
            
            if self.hdr_mode:

                # override pixel format
                pxfmtdict = {
                    "yuv420p": "yuv420p10le",
                    "yuv422": "yuv422p10le",
                    "yuv444": "yuv444p10le",
                }

                if self.pixelFormat in pxfmtdict:
                    self.pixelFormat = pxfmtdict[self.pixelFormat]
                
                command += [
                    "-pix_fmt",
                    self.pixelFormat,
                ]
                
            command += [
                "-",
            ]
            return command


        if not self.benchmark:
            # maybe i can split this so i can just use ffmpeg normally like with vspipe
            command = [
                f"{self.ffmpeg_path}",
                "-loglevel",
                "error",
            ]

            if self.custom_encoder is None:
                pre_in_set = self.video_encoder.getPreInputSettings()
                if pre_in_set is not None:
                    command += pre_in_set.split()

            command += [
                "-framerate",
                f"{self.outputFPS}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                self._pipe_input_pixel_format(),
                *self._color_tags(),
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.outputWidth}x{self.outputHeight}",
                "-i",
                "-",
                "-r",
                f"{self.outputFPS}",
            ]

            if not self.slowmo_mode:
                command += [
                    # Input 1: original file for audio/subtitles.
                    # Put timestamp hygiene flags *before* the input they apply to.
                    "-fflags",
                    "+genpts",
                ]
                # The same segment bound on the audio input. `-af atrim` cannot do this job on the shipped path:
                # the audio is usually COPIED (`-c:a copy`), and a filter does not apply to a copied stream - a
                # 3-second segment render came out 6:25 long, with the source's remaining audio after the last
                # video frame. Bounding the input works for copy and for re-encode alike.
                command += segment_args(self.start_time, self.end_time)
                command += [
                    "-i",
                    f"{self.inputFile}",
                    "-map",
                    "0:v",  # Map video stream from input 0
                    "-map",
                    "1:a?",
                    "-map",
                    "1:s?",
                ]

                # Output timestamp/interleave hygiene.
                command += [
                    "-avoid_negative_ts",
                    "make_zero",
                    "-max_interleave_delta",
                    "0",
                    "-muxpreload",
                    "0",
                    "-muxdelay",
                    "0",
                ]

                

            if self.custom_encoder is not None:

                for i in self.custom_encoder.split():
                    command.append(i)
                # The line names the encoder, not the stream: whatever it does not say is read from the source.
                command += self._output_colour_args()
                command += self._output_pixel_format_args() + self._output_metadata_bsf_args(self.custom_encoder)
            else:
                if not self.audio_encoder.getPresetTag() == "copy_audio":
                    command += [
                        "-b:a",
                        self.audio_bitrate,
                    ]
                command += self.video_encoder.getPostInputSettings().split()
                # NVENC defaults to p4; p1 is ~36% faster at a slightly worse quality/bit
                # (measured 3.46x -> 4.71x realtime at 2880x2160 10-bit). The encoder is on the
                # critical path again once the model and the gate are in place, so this is
                # worth ~8% of the frame. Override with RVE_NVENC_PRESET=p4/p7.
                try:
                    _tag = self.video_encoder.getPresetTag()
                except Exception:
                    _tag = ""
                if _tag in ("x265_nvenc", "x264_nvenc", "av1_nvenc"):
                    command += ["-preset", os.environ.get("RVE_NVENC_PRESET", "p1")]
                command += [self.video_encoder.getQualityControlMode(), str(self.crf)]
                command += self.audio_encoder.getPostInputSettings().split()
                command += self.subtitle_encoder.getPostInputSettings().split()

                already_declared: set[str] = set()
                if self.hdr_mode:
                    
                    # override pixel format
                    pxfmtdict = {
                        "yuv420p": "yuv420p10le",
                        "yuv422": "yuv422p10le",
                        "yuv444": "yuv444p10le",
                    }

                    if self.pixelFormat in pxfmtdict:
                        self.pixelFormat = pxfmtdict[self.pixelFormat]

                    if self.video_encoder.getPresetTag() == "libx265" or self.video_encoder.getPresetTag() == "x265_nvenc":
                        # The encoder's own SEI, built from the SOURCE's description: a hard-coded bt2020/PQ
                        # string mislabels an HLG stream and contradicts an SDR source carried by a stale flag.
                        tags = self._source_colour_tags()
                        command += [
                            "-x265-params",
                            (f"hdr-opt=1:colorprim={tags['-color_primaries']}"
                             f":transfer={tags['-color_trc']}:colormatrix={tags['-colorspace']}"),
                        ]
                    elif self.video_encoder.getPresetTag() == "prores":
                        command += [
                            "-profile:v",
                            "4",
                            "-vendor",
                            "ap10",
                            "-color_range",
                            "full",
                        ]
                        already_declared.add("-color_range")

                command += self._color_convert_args()
                command += self._output_colour_args(skip=tuple(already_declared)) + self._output_metadata_bsf_args(self.video_encoder.getPostInputSettings())
                command += [
                    "-pix_fmt",
                    self._output_pixel_format(),

                ]

            # Streamability, for both encoder branches - a preview is a file that is READ while it is written, and
            # this used to sit inside the `else` above: a custom `-c:v` line, which is this app's default
            # (`encoder_command` in settings), skipped all of it. The preview then wrote a plain matroska with the
            # encoder's default GOP and 5 s clusters, and the tail reader had nothing to show until the file closed
            # (measured 2026-11-23: the pane stayed on the thumbnail for a whole 12 s preview while the code that
            # should have prevented it never ran).
            #
            # An EXPORT's command line stays exactly as it was: the flag is added there only by the branch that always
            # added it, so a user's own `-c:v` line is never joined by a faststart rewrite it did not ask for.
            if self.preview or self.custom_encoder is None:
                # MP4/MOV: an export moves the moov atom to the front; a preview fragments instead so the written part
                # is a readable stream while the file is still growing (see resolve_movflags).
                movflags = resolve_movflags(
                    self.outputFile, getattr(self, "outputFileExtension", None), self.preview)
                if movflags:
                    command += ["-movflags", *movflags]
            # Matroska holds a cluster until it has ~5 s of content by default, so a file being written grows in 5 s
            # steps: the pane that follows it moves like a slideshow, and its first picture waits for the first
            # cluster. 250 ms of content costs a few hundred bytes per cluster and keeps the file fully seekable.
            # This is not a preview-only flag any more: a plain render is followed too, and an export that a user can
            # watch benefits from the same granularity (2026-11-24, the video disappeared).
            if str(getattr(self, "outputFileExtension", "") or "").lower() in ("mkv", "mka", "mks", "webm"):
                # 100 ms, measured: at 720p/24 fps fed at 1x the last PTS ffprobe can read on the growing file trails
                # the frames fed by 0.167 s with a 100 ms cluster against 0.292 s at 250 ms (and 0.167 s is the floor -
                # 50 and 20 ms measure the same, and the encoder's own delay is below it: `-zerolatency` changes
                # nothing). A cluster header is a few dozen bytes, so this costs well under a megabyte over a long
                # render and buys the pane a file whose edge is twice as close.
                command += ["-cluster_time_limit", "100"]
                # THE PANE READS THIS FILE WHILE IT IS WRITTEN, and ffmpeg's own output buffer delays that read.
                # Measured 2026-12-08 with the writer's flags, NVENC and the 250 ms cluster: the last PTS ffprobe can
                # read on the growing file trails the frames fed by 0.54-1.04 s; with `-flush_packets 1` it is
                # 0.17-0.42 s. That delay is what the preview tail meets as "no new frames" every second - six late
                # frames in a row then stop the pane (MAX_LATE_STREAK). ffmpeg's OTHER buffering is already off above
                # (`-max_interleave_delta 0`, `-muxpreload 0`, `-muxdelay 0`); this is the I/O buffer's flush.
                command += ["-flush_packets", "1"]
            if self.preview:
                # A SHORT GOP (~one second of output frames). Two measured reasons
                # (projects/rve/docs/measurements/measure-video-preview-2026-11-23.md): with the encoder's default GOP
                # a seek costs ~0.5-1 s of decode (480 ms mean, 932 ms p95 on a 4K clip), and `+frag_keyframe` emits a
                # fragment per keyframe - a 250-frame GOP would hand the tail reader new data once per ~8 s instead of
                # ~1 Hz. `-g` is AVCodecContext's gop_size: generic for every encoder this app exposes.
                command += ["-g", str(max(1, int(round(float(self.outputFPS or 30)))))]

            if str(self.outputFile) == "null":
                # Fixed-cost measurement path: rawvideo encoding is a memcpy and the null muxer
                # discards the packets, so the wall measures read + gate + inference only. Without
                # it the encoder's cost depends on the content's entropy, which is what made a
                # quantised output look 1.55x faster when the engine was not.
                command += ["-c:v", "rawvideo", "-f", "null", "-"]
            else:
                command +=[
                    f"{self.outputFile}",
                ]

            if self.overwrite:
                command.append("-y")

            if self.slowmo_mode:
                log("Slowmo mode enabled, will not merge audio or subtitles.")

        else: # Benchmark mode

            command = [
                f"{self.ffmpeg_path}",
                "-hide_banner",
                "-loglevel",
                "error",
                "-stats",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-video_size",
                f"{self.width * self.upscaleTimes}x{self.upscaleTimes * self.height}",
                "-pix_fmt",
                self._pipe_input_pixel_format(),
                *self._color_tags(),
                "-r",
                str(self.outputFPS),
                "-i",
                "-",
                "-benchmark",
                "-f",
                "null",
                "-",
            ]

        
        return command

    def get_num_frames_rendered(self):
        return self.framesRendered

    def put_frame_in_write_queue(self, frame):
        
        self.writeQueue.put(frame)

    def write_out_frames(self):
        log("Rendering")
        self.startTime = time.time()
        started_at = time.time()

        exit_code: int = 0
        try:
            while True:
                _t_wait = time.perf_counter()
                frame = self.writeQueue.get()
                _wait_ms = (time.perf_counter() - _t_wait) * 1000.0
                if frame is None:
                    break
                
                # A pooled-output item is the Frame itself (its payload is a live view on a
                # pinned host slot); plain bytes still go through unchanged.
                payload = frame.get_frame_bytes() if hasattr(frame, "get_frame_bytes") else frame
                # a payload copied on the side stream is only readable once its event has fired
                _ev = getattr(frame, "_payload_event", None)
                if _ev is not None:
                    _ev.synchronize()
                _t_write = time.perf_counter()
                self.writeProcess.stdin.buffer.write(payload)
                _write_ms = (time.perf_counter() - _t_write) * 1000.0
                if hasattr(frame, "release_payload"):
                    # the bytes are in the pipe's own buffer now: the slot may be rewritten
                    frame.release_payload()

                st = self.write_stats
                st["frames"] += 1
                st["bytes"] += (getattr(payload, "nbytes", None)
                                or (len(payload) if payload is not None else 0))
                st["write_ms"] += _write_ms
                st["wait_ms"] += _wait_ms
                st["max_write_ms"] = max(st["max_write_ms"], _write_ms)
                try:
                    st["queue_max"] = max(st["queue_max"], self.writeQueue.qsize())
                except Exception:
                    pass

            self.writeProcess.stdin.close()
            self.writeProcess.wait()
            exit_code = self.writeProcess.returncode

            renderTime = time.time() - self.startTime
            log(f"\nTime to complete render: {round(renderTime, 2)}")
            st = self.write_stats
            n = st["frames"] or 1
            log(f"writer: {st['frames']} frames, write {st['write_ms']/n:.2f} ms/frame "
                f"(max {st['max_write_ms']:.1f}), wait for frames "
                f"{st['wait_ms']/n:.2f} ms/frame, {st['bytes']/1e6:.0f} MB total, "
                f"busy {st['write_ms']/1000.0:.2f} s of {time.time()-started_at:.2f} s, "
                f"queue max {st['queue_max']}")
            
        except Exception as e:
            log(str(e))
            self.onErroredExit()

        if exit_code != 0:
            self.onErroredExit()
            return
        
        

    def onErroredExit(self):
        log("FFmpeg failed to render the video.")
        try:
            with open(self.ffmpeg_log_file, "r") as f:
                log("FULL FFMPEG LOG:")
                for line in f.readlines():
                    log(line)

            with open(self.ffmpeg_log_file, "r") as f:
                for line in f.readlines():
                    if f"[{self.outputFileExtension}" in line:
                        log(line)

            if self.video_encoder.getPresetTag() == "x264_vulkan":
                log("Vulkan encode failed, try restarting the render.")
                log(
                    "Make sure you have the latest drivers installed and your GPU supports vulkan encoding."
                )
        except Exception as e:
            print("Failed to read FFmpeg log file.")
            print(str(e))

        time.sleep(1)
        os._exit(1)

    def __del__(self):
        self.ffmpeg_log.close()

    def _output_metadata_bsf_args(self, encoder_line: str | None) -> list[str]:
        """`-bsf:v` stamping the SOURCE colour description into the encoded stream's VUI.

        The raw pipe cannot carry the container tags and the NVENC encoders write only the matrix
        from the `-color_*` options (measured 2026-12-09). This writes all three codes - the same
        description `_output_colour_args` resolves from the source - into the bitstream itself. A
        `-bsf:v` already in the encoder line belongs to the user: it is respected, not doubled.
        """
        if names_bitstream_filter(encoder_line):
            return []
        bsf = metadata_bsf_name(encoder_line)
        if bsf is None:
            return []
        tags = self._source_colour_tags()
        parts = []
        for option, key in (("-color_primaries", "colour_primaries"),
                            ("-color_trc", "transfer_characteristics"),
                            ("-colorspace", "matrix_coefficients")):
            code = colour_tag_code(option, tags[option])
            if code is not None:
                parts.append(f"{key}={code}")
        return ["-bsf:v", f"{bsf}={':'.join(parts)}"] if parts else []

class MPVOutput:
    def __init__(self, FFMpegWrite: FFmpegWrite, width, height,fps, outputFrameChunkSize):
        self.proc = None
        self.startTime = time.time()
        self.FFMPegWrite = FFMpegWrite
        self.outputFrameChunkSize = outputFrameChunkSize
        self.width = width
        self.height = height
        self.fps = fps


    def command(self):
        command = [
        "mpv",
        f"--audio-file={self.FFMPegWrite.inputFile}",
        "--no-config",
        "--cache=yes",
        "--cache-secs=5",                    # Cache 30 seconds of video
        "--demuxer-max-bytes=500Mib",         # Increase max bytes
        "--demuxer-readahead-secs=5",        # Read ahead 30 seconds
        "--demuxer-seekable-cache=yes",       # Enable seekable cache
        "--stream-buffer-size=500MiB",        # Increase buffer size
        "--hr-seek-framedrop=no",            # Prevent frame dropping during seeks
        "-"
        ]
        return command

    def write_out_frames(self):
        with open('mpv_log.txt', "w") as f:
            while not self.FFMPegWrite.writeProcess:
                time.sleep(1)
            self.proc = subprocess_popen_without_terminal(
                self.command(),
                stdin=self.FFMPegWrite.writeProcess.stdout,
                stderr=f,
                stdout=f,
            )
            self.FFMPegWrite.writeProcess.stdout.close()
            self.proc.wait()
            self.stop()
            os._exit(0) # force exit

    def stop(self):
        """
        Stop mpv by closing stdin.
        """
        if self.proc:
            self.proc.terminate()
            self.proc.wait()


#: Stream-VUI integer codes for the colour names the output options use. The metadata bsfs
#: (`hevc_metadata`, `h264_metadata`) take codes, not ffmpeg's option values.
_COLOUR_TAG_CODES = {
    "-colorspace": {"bt709": 1, "bt2020nc": 9},
    "-color_primaries": {"bt709": 1, "bt2020": 9},
    "-color_trc": {"bt709": 1, "smpte2084": 16, "arib-std-b67": 18},
}


def colour_tag_code(option: str, value: str | None) -> int | None:
    """One translation from an ffmpeg colour tag value to its VUI integer code.

    A raw pipe carries no container tags, and hevc_nvenc/h264_nvenc write only the matrix into the
    stream VUI (measured 2026-12-09: `yuv420p10le(tv, bt709/unknown/unknown)` despite the write
    command naming `-color_primaries bt709 -color_trc bt709`). The bsfs need codes while
    `_output_colour_args` needs the names; this single lookup keeps the two from drifting apart.
    """
    return _COLOUR_TAG_CODES.get(option, {}).get(str(value or "").strip().lower())


def names_bitstream_filter(encoder_line: str | None) -> bool:
    """True when a custom encoder line already names `-bsf:v`, in either spelling."""
    tokens = (encoder_line or "").split()
    return any(token == "-bsf:v" or token.startswith("-bsf:v=") for token in tokens)


def metadata_bsf_name(encoder_line: str | None) -> str | None:
    """The encoder's metadata bsf, or None when the codec has none on this write path."""
    text = str(encoder_line or "").lower()
    if "hevc" in text or "265" in text:
        return "hevc_metadata"
    if "h264" in text or "264" in text:
        return "h264_metadata"
    return None