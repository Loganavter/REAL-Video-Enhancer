"""The reader half of the old ``FFmpegBuffers`` module (PEP 8 package layout)."""

import queue
import re
import subprocess
import threading
from threading import current_thread

# Guarded like ``utils/util.py`` does it: these two are used only by the reader's yuv420p path, and the argument
# builder must stay importable where they are absent (the harness unit tests, a verification cell).
try:
    import cv2
    import numpy as np
except ImportError:
    pass

from .read_buffer import ReadBuffer
from ..utils.util import (
    log,
    subprocess_popen_without_terminal,
)
from ..utils.frame import Frame
from ..utils.Segment import segment_args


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
        self.yuv420pMOD = self.input_pixel_format == "yuv420p" and not self.high_bitdepth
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
            frame.yuv10_input = bool(self.high_bitdepth and not self.hdr_mode)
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
