"""The reader half of the old ``FFmpegBuffers`` module (PEP 8 package layout)."""

import os
import queue
import re
import subprocess
import threading
from threading import current_thread

from .read_buffer import ReadBuffer
from ..utils.util import (
    log,
    subprocess_popen_without_terminal,
)
from ..utils.frame import Frame
from ..utils.Segment import segment_args

# `utils.yuv_intake` is imported inside the planning/command methods, not at module scope:
# shared startup modules must stay free of new src modules (startup import guard baseline).
#: Diagnostic opt-out: set to ``0`` to keep the legacy RGB-fallback pipe for A/B comparisons.
#: The default (planar) path asks ffmpeg for the layout-preserving 8/10-bit planar YUV target
#: planned by `plan_intake`; the reader never converts planar bytes to RGB on the CPU.
PLANAR_INTAKE_ENV = "RVE_PLANAR_INTAKE"

_UNSET_RANGE_WORDS = frozenset({"", "unknown", "unspecified", "reserved", "reserved0", "none"})
_FULL_RANGE_DEFAULT_FORMATS = frozenset({"yuvj420p", "yuvj422p", "yuvj444p"})


def _planar_intake_enabled() -> bool:
    return str(os.environ.get(PLANAR_INTAKE_ENV, "1")).strip() != "0"


def fallback_pixel_format(high_bitdepth: bool) -> str:
    """The RGB pipe format used when `plan_intake` has no layout-preserving target."""
    return "rgb48le" if high_bitdepth else "rgb24"


def legacy_yuv10_input_flag(intake) -> bool:
    """Legacy ``Frame.yuv10_input`` compatibility tag for an exact legacy-equivalent intake.

    The old tag meant packed planar ``yuv420p10le`` bytes with the implicit BT.709 limited-range
    contract of ``yuv420p10_to_tensor``. A descriptor with any other layout/matrix/range keeps the
    tag ``False`` so legacy consumers cannot silently decode it with the wrong contract; the
    authoritative ``Frame.yuv_input`` descriptor is attached in every planar case.
    """
    return bool(
        intake is not None
        and intake.pixel_format == "yuv420p10le"
        and intake.depth == 10
        and intake.matrix == "bt709"
        and intake.range == "tv"
    )


class FFmpegRead(ReadBuffer):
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
            quiet: bool = False,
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
        self.ffmpeg_path = ffmpeg_path
        #: Short-lived calibration probe readers open and SIGTERM one ffmpeg per scan; their command lines and
        #: benign termination stderr ("Broken pipe"/"Exiting normally, received signal 15") would flood the log
        #: during the first seconds of a render. Quiet readers keep the same pipe contract without logging.
        self._quiet = bool(quiet)
        #: Name every frame with its SOURCE presentation time (see `Frame.pts`). It costs one `showinfo` line per frame
        #: and one stderr drain thread, and it switches the pipe to `-fps_mode passthrough`: with the default CFR the
        #: muxer inserts held frames for PTS gaps, and those inserted frames exist in NO source frame, so a counter can
        #: never name them (495 pipe frames against a 493-frame container, measured).
        self.stamp_pts = bool(stamp_pts)
        # One pure planning call owns the pipe layout/depth/matrix/range contract; no process is spawned here.
        from ..utils.yuv_intake import packed_yuv_bytes, plan_intake

        self.intake = None
        if _planar_intake_enabled():
            self.intake = plan_intake(
                input_pixel_format,
                hdr_mode=bool(self.hdr_mode),
                high_bitdepth=bool(self.high_bitdepth),
                color_space=color_space,
                color_range=color_range,
            )
            if self.intake is None and not self._quiet:
                log(
                    "planar intake: fallback to "
                    f"{fallback_pixel_format(bool(self.high_bitdepth))} "
                    f"(pixel_format={input_pixel_format!r}, hdr_mode={bool(self.hdr_mode)}, "
                    f"high_bitdepth={bool(self.high_bitdepth)}, color_space={color_space!r}, "
                    f"color_range={color_range!r})"
                )
        elif not self._quiet:
            log(
                f"planar intake: disabled by {PLANAR_INTAKE_ENV}=0 - keeping "
                f"{fallback_pixel_format(bool(self.high_bitdepth))}"
            )
        if self.intake is not None:
            self.inputFrameChunkSize = packed_yuv_bytes(self.intake, width, height)
        else:
            # RGB fallback pipe: rgb24 (3 bytes/px) or rgb48le (6 bytes/px, 16-bit data path).
            self.inputFrameChunkSize = width * height * (6 if self.high_bitdepth else 3)
        command = self.command()
        if not self._quiet:
            log("FFMPEG READ COMMAND: " + str(command))
        self.readProcess = subprocess_popen_without_terminal(
            self.command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if self.stamp_pts else subprocess.DEVNULL,
        )
        #: Last few non-`showinfo` stderr lines: an input-reader failure used to be invisible (the drain thread kept
        #: only `pts_time` lines, and a dead reader read as plain EOF - the backend then exited 0 after 6377 of 9752
        #: frames, measured 2026-12-14). Kept for the failure message when the reader exits non-zero.
        self._stderr_tail: list[str] = []
        self.readQueue = queue.Queue(maxsize=25)
        self._pts_queue = None
        self._pts_thread = None
        #: The prefetch thread that drains the child's stdout into `readQueue`. Started by
        #: `start_reader_thread()` as soon as the reader is constructed so the child's pipe
        #: never blocks while models/engines are being prepared on the main thread.
        self._reader_thread = None
        self._reader_closed = False
        self._closing = False
        if self.stamp_pts:
            # `showinfo` prints one line per frame that enters the pipe, and pairing is by COUNT, not by wall order:
            # stderr is unbuffered and runs AHEAD of the pipe, so a frame's line is always ready before its bytes -
            # never missing. The drain thread is mandatory: an unread stderr fills its pipe and ffmpeg blocks.
            self._pts_queue = queue.Queue()
            self._pts_thread = threading.Thread(target=self._drain_pts, daemon=True)
            self._pts_thread.start()

    def _effective_intake(self):
        """The planned intake; objects built with ``object.__new__`` (argument-only tests) plan here."""
        if hasattr(self, "intake"):
            return self.intake
        if not _planar_intake_enabled():
            return None
        from ..utils.yuv_intake import plan_intake

        return plan_intake(
            getattr(self, "input_pixel_format", None),
            hdr_mode=bool(getattr(self, "hdr_mode", False)),
            high_bitdepth=bool(getattr(self, "high_bitdepth", False)),
            color_space=getattr(self, "color_space", None),
            color_range=getattr(self, "color_range", None),
        )

    def _source_range(self) -> str:
        """The source range for the RGB fallback filter, including `yuvj*`'s default full range."""
        from ..utils.yuv_intake import range_name

        raw = str(getattr(self, "color_range", None) or "").strip().lower()
        pixel_format = str(getattr(self, "input_pixel_format", None) or "").strip().lower()
        if raw in _UNSET_RANGE_WORDS and pixel_format in _FULL_RANGE_DEFAULT_FORMATS:
            return "pc"
        return range_name(raw)

    def command(self):

        command = [f"{self.ffmpeg_path}"]
        # the segment bound, before the input so the seek does not decode what precedes it (see segment_args)
        command += segment_args(self.start_time, self.end_time)
        command += [
            "-i",
            f"{self.inputFile}",
        ]

        intake = self._effective_intake()
        # exact=1 keeps odd crop dimensions instead of rounding them to the chroma grid;
        # packed_yuv_bytes sizes the pipe with ceil chroma geometry for odd sources.
        filter_string = f"crop={self.width}:{self.height}:{self.borderX}:{self.borderY}:exact=1,scale=w=iw*sar:h=ih"
        if intake is not None:
            # YUV in, YUV out: preserve the planned range and apply only the geometry/SAR fix.
            # No matrix conversion (and no PQ/HLG transfer conversion) belongs in the reader filter.
            filter_string += f":in_range={intake.range}:out_range={intake.range}"
            output_pixel_format = intake.pixel_format
        else:
            # RGB fallback: full-range RGB output with an explicit, canonical source matrix/range.
            # ffmpeg scale rejects chroma-subsampled spellings like `bt2020c`; normalize known
            # aliases (bt2020c -> bt2020) and use the SDR/HDR default for unknown names.
            from ..utils.YuvMatrices import normalize_matrix
            from ..utils.yuv_intake import matrix_for_colour_space

            declared = str(getattr(self, "color_space", None) or "").strip()
            matrix = normalize_matrix(declared) if declared else None
            if matrix is None:
                matrix = matrix_for_colour_space(None, hdr_mode=bool(getattr(self, "hdr_mode", False)))
            filter_string += (
                f":in_color_matrix={matrix}"
                f":in_range={self._source_range()}"
                f":out_range=pc"
            )
            output_pixel_format = fallback_pixel_format(bool(getattr(self, "high_bitdepth", False)))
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
            output_pixel_format,
            "-vcodec",
            "rawvideo",
            # No output `-s WxH`: the crop+scale filter graph already sets the output geometry
            # (including odd widths/heights), and on the bundled ffmpeg (N-117060) an output `-s`
            # makes swscale ignore the filter's explicit `in_color_matrix` and decode with its
            # bt601 default (measured: a bt601-encoded solid red clip came out pure red instead
            # of bt709-orange). Raw video on image2pipe needs no output size.
        ]
        if self.stamp_pts:
            # After the output spec: passthrough is an output option, and the default (CFR) inserts duplicate frames
            # for PTS gaps - frames no source contains.
            command += ["-fps_mode", "passthrough"]
        command += ["-"]

        if not getattr(self, "_quiet", False):
            log("FFMPEG READ COMMAND: " + str(command))
        return command

    # -- timestamps ---------------------------------------------------------------------------------
    _PTS_TIME = re.compile(r"pts_time:(-?\d+(?:\.\d+)?)")

    def _drain_pts(self) -> None:
        """One `pts_time` per pipe frame, in order; the sentinel None ends the stream (EOF or a dead process)."""
        stream = self.readProcess.stderr
        tail = getattr(self, "_stderr_tail", None)
        if tail is None:
            tail = self._stderr_tail = []
        try:
            for line in iter(stream.readline, b""):
                text = line.decode("utf-8", "replace").strip()
                match = self._PTS_TIME.search(text)
                if match is not None:
                    self._pts_queue.put(float(match.group(1)))
                elif text and "Parsed_showinfo" not in text:
                    tail.append(text)
                    del tail[:-8]
        except Exception:
            pass
        self._pts_queue.put(None)
        if tail and not getattr(self, "_quiet", False):
            for text in tail[-4:]:
                log(f"input reader stderr: {text}")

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
        # Raw pipe bytes exactly as ffmpeg emitted them: planar YUV when an intake was planned
        # (the Frame carries `yuv_input` for the GPU/NumPy unpacker), else rgb24/rgb48le.
        # There is no cv2 CPU I420 conversion on this path.
        return chunk

    def read_frames_into_queue(self):
        while True:
            if getattr(self, "_closing", False):
                return
            try:
                chunk = self.read_frame()
            except (OSError, ValueError):
                if getattr(self, "_closing", False):
                    return
                raise
            if chunk is None:
                break
            frame = Frame(self.backend, self.width, self.height, self.device, self.gpu_id, self.hdr_mode, self.dtype,
                          high_bitdepth=self.high_bitdepth)
            intake = getattr(self, "intake", None)
            frame.yuv_input = intake
            # Compatibility alias only for the exact legacy yuv420p10le/bt709/tv contract; the
            # descriptor above is authoritative for every planar layout/matrix/range.
            frame.yuv10_input = legacy_yuv10_input_flag(intake)
            frame.set_frame_bytes(chunk)
            if self.stamp_pts:
                # Paired AFTER the chunk was read: the line is buffered or imminent (stderr runs ahead), never late.
                frame.pts = self._take_pts()
            self.readQueue.put(frame)
        # A SHORT STREAM IS NOT A FINISHED RENDER: `read_frame()` returns None for both clean EOF and a reader that
        # died (short pipe read). A dead ffmpeg used to end the render quietly with exit 0 - the app then called
        # 6377 of 9752 frames "Finished 100%" (measured 2026-12-14). Surface a non-zero reader exit as a real failure
        # with the reader's own last stderr line, so the renderer fails loudly instead of reporting a short clip.
        if getattr(self, "_closing", False):
            return
        code = self.readProcess.poll()
        if code is None:
            try:
                code = self.readProcess.wait(timeout=2.0)
            except Exception:
                code = None
        if code not in (None, 0):
            tail = getattr(self, "_stderr_tail", None) or []
            detail = tail[-1] if tail else "no reader stderr"
            message = f"input reader ffmpeg exited with code {code}: {detail}"
            log(message)
            raise RuntimeError(message)
        self.readQueue.put(None)

    def get(self) -> Frame:
        return self.readQueue.get()

    def start_reader_thread(self) -> threading.Thread:
        """Start draining the child's stdout on a daemon thread, idempotently.

        The thread is a daemon so a failure before the render loop can never hang the
        process on an unjoined reader; `close()` still joins it explicitly on every
        normal/error/cancel path to reap the child and leave no orphan.
        """
        thread = self._reader_thread
        if thread is not None and thread.is_alive():
            return thread
        from ..utils.util import guard_render_thread

        thread = threading.Thread(
            target=guard_render_thread,
            args=(self.read_frames_into_queue,),
            kwargs={"path": "FFmpegRead.read_frames_into_queue"},
            name="reader",
            daemon=True,
        )
        self._reader_thread = thread
        thread.start()
        return thread

    def close(self):
        """Stop the reader and reap the child ffmpeg process; safe to call more than once.

        Closing stdout first unblocks a writer blocked on `read()`; terminating the child
        then ends it even when its stderr drain is full. The prefetch thread is joined
        with a bounded timeout so an error path cannot hang behind a wedged child.
        """
        if self._reader_closed:
            return
        self._reader_closed = True
        self._closing = True
        process = getattr(self, "readProcess", None)
        try:
            stdout = getattr(process, "stdout", None)
            if stdout is not None:
                stdout.close()
        except Exception:
            pass
        try:
            if process is not None and process.poll() is None:
                process.terminate()
        except Exception:
            pass
        thread = getattr(self, "_reader_thread", None)
        if thread is not None and thread is not current_thread():
            thread.join(timeout=5.0)
        try:
            if process is not None and process.poll() is None:
                process.kill()
        except Exception:
            pass
        try:
            if process is not None:
                process.wait(timeout=5.0)
        except Exception:
            pass
        try:
            stderr = getattr(process, "stderr", None)
            if stderr is not None:
                stderr.close()
        except Exception:
            pass
