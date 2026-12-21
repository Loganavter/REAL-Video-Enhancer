"""The file half of the preview player: PyAV on the CPU, driven one tick at a time.

Route (plan-rve-video-preview-widget-2026-11-23, "Decode"): PyAV, hardware decode never requested, no
`QMediaPlayer`. `QMediaPlayer` hands frames over as `QVideoFrame` and owns a native surface; we need
the PTS of a *source* frame for "hold LMB to see the original" and a seek we control, and neither is
ours with Qt Multimedia. PyAV costs one wheel and gives a PTS per frame, a keyframe seek and a
decoder we can pace.

Shape of the object: it is a `QObject` with signals, never a widget, and it owns no thread. The
caller moves it to a `QThread` (started with its default `run()`, so the thread has an event loop) and
starts that thread; every tick then runs there, and frames reach the surface as `frame_ready`
signal deliveries. The class itself never blocks, never sleeps and never touches a widget.

Pacing: no audio, so the PTS clock owns time (`src/preview/transport/clock.py`, reused rather than duplicated).
A tick decodes at most ``max_frames_per_tick`` frames: frames already due are published at once, the
first frame still in the future is held and the next tick is scheduled for the moment it falls due.
A decoder that cannot keep up therefore falls behind the picture, not the GUI - the consumer's
`FrameQueue` drops the late ones.

Seek policy: `container.seek(..., backward=True)` to the previous keyframe in microseconds, decode
forward, and publish the last frame at or before the requested PTS. While a seek is in flight the
surface keeps its previous picture; this class publishes only when it has the frame to publish.

``import av`` happens inside `open()`, not at module scope: an interpreter without PyAV can still
import this module (the surface may be showing the live stream, which needs no decoder at all) and
gets a clear `error` signal if it asks for a file.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QMetaObject, QObject, QThread, Qt, QTimer, Signal, Slot

from .clock import PlaybackClock
from .frames import FORMATS, FrameRef, frame_pts, pack_frame, stream_color_tags

#: Microsecond seek unit: `av.time_base` is 1/1000000 and `container.seek()` without `stream=` reads
#: its offset in that unit.
_MICROS = 1_000_000

#: How far ahead of its read position the decoder will still decode FORWARD before choosing the keyframe rewind, in
#: seconds. Twelve frames at 24 fps is the compare's own lead, so a lead-sized ask steps; anything longer than that is
#: a jump (a cold start, a scrub, a tail that outran the decoder) and the rewind is cheaper. Measured crossover on this
#: 1440p HEVC source: ~12.5 ms a decoded frame forward against a ~176 ms keyframe rewind, so the two meet around a
#: second - the constant is set below that to keep the normal lead ask on the cheap branch.
FORWARD_WALK_LIMIT_S = 0.75

def forward_walk_is_cheap(position: float, target: float, interval: float) -> bool:
    """Whether a seek lands close enough AHEAD that decoding forward beats rewinding to a keyframe.

    One rule, two readers: the decoder chooses its own route with it (`seek`), and the press path reads it to know
    whether a still is worth a separate `ffmpeg -ss` run (`preview/use_cases/seek.py`). A drag presses once per
    movement and every one of those is a cheap forward step - asking a whole second process for each would put two
    decodes on the card for a picture the decoder already has on the way.
    """
    return (target >= float(position) - 0.5 * float(interval)
            and target <= float(position) + FORWARD_WALK_LIMIT_S)


#: Text used by the surface to tell "no decoder here" from "this file is broken".
NO_PYAV = "PyAV is not installed: the file player needs `pip install av`"


#: Containers store PTS rounded to whole milliseconds; the names this decoder is asked to find are exact (`n/fps`, or
#: a request's seconds). Half a millisecond of slack is the exact inverse of that rounding: without it the frame whose
#: stored PTS rounded UP reads as "after the target" and the PREVIOUS frame is published. Measured on the user's clip
#: (2026-11-25): the name 3.21154s is stored as 3.212s, so `pts <= name` published 3.170s - one frame early, on half of
#: all presses, while the render's own path (`-ss`, ceil) returned 3.212s. That one frame is the compare's desync.
PTS_QUANTISATION_S = 0.0005


def frame_belongs_to(frame_pts: float, target: float) -> bool:
    """Whether the frame at `frame_pts` is the last one at or before the target (playback: the frame it lands in)."""
    try:
        return float(frame_pts) <= float(target) + PTS_QUANTISATION_S
    except (TypeError, ValueError):
        return False


def frame_at_or_after(frame_pts: float, target: float, *, tolerance: float = 0.0) -> bool:
    """Whether the frame at `frame_pts` is the FIRST one at or after the target - the frame `-ss target` returns.

    This is the rule the render's own seek path uses (`SeekReader._index_at` is a `ceil`), so a ONE-OFF request (the
    LMB compare) must use it too: a `floor` here and a `ceil` there put the source one frame behind the result on every
    press whose target sits between two frames. Measured 2026-11-25: ask 8.105s, frames at 8.091/8.133, the result was
    the 8.133 frame and the compare showed 8.091.

    `tolerance` is for the caller whose target is a NAME rather than an exact boundary: the pane names a picture with
    the backend's grid time, and that grid is fitted from millisecond-quantised probe samples, so the name sits a few
    milliseconds off the frame it belongs to (measured: name 8.136s, the frame's own PTS 8.133s, and a plain `ceil`
    then picked the NEXT frame at 8.175). The caller passes half a frame interval - the exact inverse of "a name is a
    frame's time" - and the frame the picture came from is chosen again.
    """
    try:
        return float(frame_pts) >= float(target) - PTS_QUANTISATION_S - float(tolerance)
    except (TypeError, ValueError):
        return False


class VideoDecoder(QObject):
    """One video file, opened once and played/seeked from its own thread."""

    #: One `FrameRef`, published in presentation order.
    frame_ready = Signal(object)
    #: Emitted once per successful `open`: duration_s, fps, frames_total (0 where unknown).
    opened = Signal(float, float, float)
    #: Emitted when a seek finished and the frame at the target was published.
    seeked = Signal(float)
    #: A human-readable failure; a decode error stops playback, it is never swallowed.
    error = Signal(str)
    #: One line about a decode request (`step/rewind target= landed= walked=`), at level 2. A SIGNAL, not a direct
    #: telemetry call: the pump runs on this decoder's own QThread, and writing the pane's telemetry from that thread
    #: crashed the suite with SIGSEGV (exit -11, 2026-11-27). A queued connection delivers it on the GUI thread.
    trace = Signal(str)

    def __init__(self, parent: QObject | None = None, *, pixel_format: str = "rgb24",
                 max_frames_per_tick: int = 4, codec_threads: int = 2,
                 max_size: tuple[int, int] | None = None, content_time: bool = False,
                 color_space: str | None = None, color_range: str | None = None) -> None:
        super().__init__(parent)
        #: Off until the user asks for the level-2 `trace` lines (see `set_trace`).
        self._trace_on = False
        self._rewind_walk: list[FrameRef] = []
        if pixel_format not in FORMATS:
            raise ValueError(f"unknown frame format {pixel_format!r}, expected one of {FORMATS}")
        self._pixel_format = pixel_format
        #: The matrix/range the shader converts the planes with. `None` means "read the stream's own
        #: tags at open, and let the renderer fall back to bt709/tv when the file has none" - which
        #: is what this app's writer declares. A caller that produced the file itself (the playback
        #: host knows the job's settings) may pass them and they win.
        self._color_space = color_space
        self._color_range = color_range
        #: True when the CALLER stated them: an auto-read pair must be re-read on the next file.
        self._color_explicit = color_space is not None or color_range is not None
        self._max_frames_per_tick = max(1, int(max_frames_per_tick))
        self._codec_threads = max(1, int(codec_threads))
        #: The largest picture this decoder will hand over, or ``None`` for the file's own resolution.
        #:
        #: Playback cost is decode + conversion + upload per frame, and all three grow with the pixel count. Packed
        #: RGB24 is ``width * height * 3`` bytes: 24.9 MB for a 3840x2160 frame, 6.2 MB at 1080p, 1.56 MB at 960x540.
        #: The queue pane shows one held picture in a box that is a few hundred pixels wide, so the extra pixels are
        #: paid for by the decoder, copied and uploaded only to be thrown away by the surface. `_fit` asks PyAV for the
        #: smaller picture instead (swscale, in the decode already happening) - a 4K item on a 960x540 pane packs 16x
        #: less per frame. The file's timestamps and the seek path are untouched.
        self._max_size = None if max_size is None else (max(2, int(max_size[0])), max(2, int(max_size[1])))

        #: Name frames in CONTENT time: the file's PTS minus the container's own start. A rendered output is written
        #: with `-avoid_negative_ts make_zero`, which shifts the whole timeline by the encoder's B-frame delay
        #: (measured 2026-11-25: 0.083 s, two frames at 23.976) while the first frame is still the source's first.
        #: A SOURCE file must keep its own absolute times - the renderer seeks by them - so this is opt-in and only the
        #: playback of an output turns it on.
        self._content_time = bool(content_time)
        self._media_origin: float | None = None
        self._origin = 0.0

        self._container = None
        self._stream = None
        self._demux = None
        self._frame_iter = None
        self._duration = 0.0
        self._fps = 0.0
        self._interval = 0.04      # 25 fps until the stream says otherwise
        self._frames_total = 0.0
        self._decode_pts = 0.0     # last decoded frame's PTS: the fallback for one that has none
        self._packed = 0           # frames packed so far: the index of last resort
        self._at_eof = False

        self._playing = False
        self._held: FrameRef | None = None
        self._pending_seek: float | None = None
        #: A CLOSE-FORWARD jump: answered by decoding the frames between the read position and the target instead of
        #: rewinding to a keyframe (see `seek`).
        self._pending_step: float | None = None
        #: Which rounding a pending seek/step uses. Playback keeps the FLOOR (the frame the position lands in); a
        #: reposition after a one-shot still keeps the CEIL, so the decoder stands on the SAME frame the still painted
        #: instead of its one-frame neighbour (2026-12-21: `landed=139.473` against a painted `139.512`).
        self._pending_exact = False
        self._pending_step_exact = False
        #: A one-off decode request ("the original at this PTS"), independent of the play position.
        self._request: float | None = None
        self._pumps = 0
        #: The renderer's names for the pictures it wrote (`<file>.srcpts`): a CFR export fills a source gap with a
        #: copy of the previous picture, so the file's PTS is not the source moment the picture carries. None means
        #: "name frames by their PTS", which is what every non-render file does.
        self._names: list[float] | None = None
        #: Where a walk's time goes: `next()` (the codec) against `_pack()` (the scaler + the RGB copy). The two have
        #: different fixes - one is the source's size, the other is how many frames we ask the scaler for - and only
        #: the split can say which one is the wall (measured 2026-11-27: a walk of 14 frames cost 0.9 s).
        self._decode_ms = 0.0
        self._pack_ms = 0.0
        #: The thread that built the decoder. `_pump` is queued to the object's own thread, and "which thread answered"
        #: is the difference between a slow decode and a decode running on the GUI thread (see the pump trace).
        self._gui_thread = QThread.currentThread()
        self._opened_at = time.monotonic()
        self._pump_pending = False

        self._clock = PlaybackClock()

    def _since_open(self) -> int:
        """Milliseconds since the decoder was built: the ONE clock both the caller's and the pump's lines carry, so
        "the decoder is slow" and "the decoder is asked late" can be told apart from one log."""
        return int((time.monotonic() - self._opened_at) * 1000.0)

    # -- lifecycle ---------------------------------------------------------------------------------

    def open(self, path: str) -> bool:
        """Open the container and report the stream's shape through `opened`."""
        # A caller on another thread (the GUI) must not touch the container beside a running pump: queue the
        # call onto the decoder's own event loop and wait for its answer, which is what this method returns.
        if self._invoke_control("_rve_open_sync", (str, str(path))):
            error = getattr(self, "_rve_open_error", None)
            if error is not None:
                raise error
            return bool(getattr(self, "_rve_open_result", False))
        try:
            import av
        except ImportError:
            self.error.emit(NO_PYAV)
            return False

        self.close()
        try:
            from .frame_names import read_names

            self._names = read_names(str(path))
        except Exception:
            self._names = None
        try:
            container = av.open(path, mode="r")
        except Exception as exc:  # a missing file, a container without a header, a broken codec
            self.error.emit(f"cannot open {path!r}: {exc}")
            return False

        if not container.streams.video:
            container.close()
            self.error.emit(f"{path!r} has no video stream")
            return False

        stream = container.streams.video[0]
        # The plan's budget: decode may not compete with inference, so the codec thread pool is CAPPED. The TYPE is
        # ours too, and it is the whole difference on a 4K seek: libavcodec's default is SLICE threading, which does
        # not parallelise this stream at all - measured on a 2880x2160 HEVC output, a 59-frame keyframe walk took
        # 1347 ms (22.8 ms a frame), 773 ms with FRAME threading on the SAME two threads, and 295 ms with eight. The
        # queue pane's press is exactly that walk, so the type is set to FRAME; the count stays the configured budget.
        stream.codec_context.thread_count = self._codec_threads
        stream.codec_context.thread_type = "FRAME"

        duration = 0.0
        if container.duration:
            duration = float(container.duration) / _MICROS
        elif stream.duration:
            duration = float(stream.duration * stream.time_base)
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        frames_total = float(stream.frames or (round(duration * fps) if fps else 0))

        try:
            start = stream.start_time
            self._media_origin = float(start * stream.time_base) if start is not None else 0.0
        except Exception:
            self._media_origin = None
        self._origin = (self._media_origin if (self._content_time and self._media_origin is not None) else 0.0)
        if self._origin:
            # The timeline the caller sees starts where the CONTENT starts: the file's first frame is time zero of
            # the render, not `origin` (the encoder's delay). The frame count is untouched - it is a count.
            duration = max(0.0, duration - self._origin)

        self._container = container
        self._stream = stream
        #: The stream's own colour tags, read once: the YUV planes are converted in the shader with
        #: THIS file's matrix, and a caller that knows them better (the renderer's own settings) may
        #: pass them in. Tuple order is `(color_space, color_range)`.
        if not self._color_explicit:
            self._color_space, self._color_range = stream_color_tags(stream)
        self._duration = duration
        self._fps = fps
        self._interval = 1.0 / fps if fps > 0 else 0.04
        self._frames_total = frames_total
        self._decode_pts = 0.0
        self._packed = 0
        self._at_eof = False
        self._reset_stream()

        now = time.monotonic()
        self._clock.start(now, 0.0)
        self._clock.pause(now)
        self.opened.emit(duration, fps, frames_total)
        return True

    def close(self) -> None:
        """Stop, release the container and forget every pending action."""
        # Queued onto the decoder's thread when it is running: a GUI close must not pull the container out from
        # under a pump. A thread that has already stopped has no pump left to race, so the direct body is safe.
        if self._invoke_control("_rve_close_sync"):
            error = getattr(self, "_rve_close_error", None)
            if error is not None:
                raise error
            return
        self._playing = False
        self._pump_pending = False
        self._held = None
        self._pending_seek = None
        self._pending_step = None
        self._pending_exact = False
        self._pending_step_exact = False
        self._request = None
        self._origin = 0.0
        self._media_origin = None
        self._demux = None
        self._frame_iter = None
        self._stream = None
        container, self._container = self._container, None
        if container is not None:
            try:
                container.close()
            except Exception as exc:  # report it: a container that will not close is a bug
                self.error.emit(f"closing the container failed: {exc}")

    # -- transport ---------------------------------------------------------------------------------

    def play(self) -> None:
        """Start (or resume) playback; after the end of the file, restart from the beginning."""
        if self._dispatch_control("_rve_play"):
            return
        if self._container is None:
            self.error.emit("play() called before open()")
            return
        if self._playing:
            return
        if self._at_eof:
            # Play after the end starts the file again; the surface keeps its last picture until the
            # first frame of the new pass arrives.
            self._pending_seek = 0.0
            self._at_eof = False
        self._playing = True
        self._clock.resume(time.monotonic())
        self._kick()

    def pause(self) -> None:
        """Stop presenting; the position is frozen and the next `play` resumes from it."""
        if self._dispatch_control("_rve_pause"):
            return
        if not self._playing:
            return
        self._clock.pause(time.monotonic())
        self._playing = False

    def seek(self, seconds: float, *, exact: bool = False) -> None:
        """Jump to `seconds`: forward from the read position when it is CLOSE AHEAD, else a keyframe rewind.

        A strip DRAG sends a press per movement, and every press used to rewind to its keyframe and walk back - the
        expensive half of a 4K seek (measured 2026-12-03: 59 frames, 1.3 s with slice threading). When the target is
        ahead of the read position and inside the cheap window, `_step_and_publish` decodes only the frames between
        the two moments, which is the same picture for a fraction of the work.

        ``exact=True`` picks the FIRST frame at or after `seconds` (the one-shot/`-ss` ceil) instead of the LAST one
        at or before it (playback's floor). Only a caller that just painted a one-shot still should ask for it: the
        decoder then stands on the frame the picture on screen came from, not on the neighbour before it. The flag
        names a rounding, not a new seek route - playback and ordinary presses keep the floor.
        """
        if self._dispatch_control("_rve_seek", (float, float(seconds)), (bool, bool(exact))):
            return
        if self._container is None:
            self.error.emit("seek() called before open()")
            return
        target = self._clamp(seconds)
        self._held = None
        self._at_eof = False
        self._pending_exact = bool(exact)
        position = self._decode_pts - self._origin
        if self._packed and not self._playing and not exact \
                and forward_walk_is_cheap(position, target, self._interval):
            self._kick_step(target)
            return
        self._pending_seek = target
        now = time.monotonic()
        self._clock.start(now, target)
        if not self._playing:
            self._clock.pause(now)
        self._kick()

    def set_trace(self, on: bool) -> None:
        """Enable the `trace` signal (level 2). The receiver must live in the GUI thread - the emit crosses threads."""
        if self._dispatch_control("_rve_set_trace", (bool, bool(on))):
            return
        self._trace_on = bool(on)

    def request_frame(self, seconds: float, *, exact: bool = False, seek: bool = True,
                      span: bool = False, tail_s: float = 0.0) -> None:
        """Decode and publish one frame at `seconds` without moving the play position.

        This is the LMB "show the original" path and the compare modes' second surface. `seek=False` decodes FORWARD
        from the current read position instead of rewinding to a keyframe - the difference is measured, not stylistic:
        on a 1440p HEVC source an exact request with the rewind costs a median of 176 ms (p95 321) against 12.5 ms for
        one frame decoded in sequence (48 frames in 0.60 s, an 80 fps ceiling), and a compare asks once per playhead
        step. At the old price the pair ran at a quarter of real time and arrived in two halves (measured 2026-11-26). A target BEHIND the read
        position still rewinds, so a press/scrub is unchanged.
        """
        if self._dispatch_control("_rve_request_frame",
                                  (float, float(seconds)), (bool, bool(exact)), (bool, bool(seek)),
                                  (bool, bool(span)), (float, max(0.0, float(tail_s)))):
            if self._trace_on:
                self.trace.emit(f"request at={float(seconds):.3f} seek={int(bool(seek))} span={int(bool(span))} "
                                f"ms={self._since_open()}")
            return
        if self._container is None:
            self.error.emit("request_frame() called before open()")
            return
        self._request = (self._clamp(seconds), bool(exact), bool(seek), bool(span), max(0.0, float(tail_s)))
        self._kick()
        if self._trace_on:
            # Emitted on the CALLER's thread (the GUI): "the request reached the decoder" is the fact the stall probe
            # needs - the pump's own trace says whether it then ran. The signal is queued, so this is safe.
            self.trace.emit(f"request at={float(seconds):.3f} seek={int(bool(seek))} span={int(bool(span))} "
                            f"ms={self._since_open()}")

    def stream_size(self) -> tuple[int, int] | None:
        """The CODED picture size, before any `max_size` fit.

        The units a render's `BORDERS` box is written in: the compare crops the source with that box, so a decoder that
        hands over a fitted picture (the compare's does, at the pane's box) has to scale the box by the same ratio or the
        crop lands on the wrong region - or, worse, is refused and the whole letterboxed frame is compared.
        """
        context = getattr(getattr(self, "_stream", None), "codec_context", None)
        try:
            return int(context.width), int(context.height)
        except Exception:
            return None

    def is_playing(self) -> bool:
        return self._playing

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def media_origin(self) -> float | None:
        """The container's own first timestamp (file time); non-zero means its PTS are shifted from its content."""
        return self._media_origin

    # -- the pump ----------------------------------------------------------------------------------

    @Slot()
    def _pump(self) -> None:
        """One tick, in the decoder's own thread: honour a request/seek, then advance playback."""
        self._pump_pending = False
        self._pumps += 1
        if self._trace_on:
            # THE PUMP'S OWN CENSUS. A request that is traced but never turns into a walk/rewind line is either
            # overwritten in the single slot or never pumped at all, and those two need different fixes; this line is
            # what tells them apart (2026-11-27: 150-200 `request` lines per window against 10-40 walks, and nothing in
            # the log said whether the pump ran).
            self.trace.emit(f"pump n={self._pumps} request={int(self._request is not None)} "
                            f"playing={int(self._playing)} at={float(self._decode_pts - self._origin):.3f} "
                            f"gui={int(QThread.currentThread() is self._gui_thread)} ms={self._since_open()}")
        if self._container is None:
            return

        # A request and a seek are both "decode to this PTS now"; each may chain the other (a request
        # while playing has to put the play position back afterwards).
        while True:
            if self._request is not None:
                request, self._request = self._request, None
                target, exact, seek, span, *rest = request
                tail_s = float(rest[0]) if rest else 0.0
                resume_at = self._clock.position(time.monotonic())
                if seek:
                    self._seek_and_publish(target, announce=False, exact=exact, tail_s=tail_s)
                else:
                    # The DECODER decides forward vs rewind: it owns the read position, and `_step_and_publish` falls
                    # back to the rewind when the target is behind it. The caller must not answer that question from a
                    # register reading - see `ProcessTab._on_original_requested` (measured 2026-11-27: the register
                    # lagged the GUI's queue, every ask looked "behind" and every ask paid a keyframe rewind).
                    self._step_and_publish(target, exact=exact, span=span, tail_s=tail_s)
                if self._playing:
                    self._pending_seek = resume_at
                continue
            if self._pending_step is not None:
                target, self._pending_step = self._pending_step, None
                # `announce=True`: a seek keeps the playback rounding - the last frame at or before the target.
                self._step_and_publish(target, announce=True, exact=self._pending_step_exact)
                self._pending_step_exact = False
                continue
            if self._pending_seek is not None:
                target, self._pending_seek = self._pending_seek, None
                self._seek_and_publish(target, announce=True, exact=self._pending_exact)
                self._pending_exact = False
                continue
            break

        if not self._playing:
            return
        try:
            delay_ms = self._advance()
        except Exception as exc:  # a decode error stops the picture loudly; it is not retried
            self._playing = False
            self._clock.pause(time.monotonic())
            self.error.emit(f"decode failed: {exc}")
            return
        if delay_ms is not None and self._playing:
            self._schedule(delay_ms)

    def _advance(self) -> int | None:
        """Publish the frames that are due; return ms until the next tick, or None at end of file."""
        now = time.monotonic()
        position = self._clock.position(now)
        for _ in range(self._max_frames_per_tick):
            frame = self._take()
            if frame is None:
                self._end_of_file(now)
                return None
            if frame.pts <= position:
                self.frame_ready.emit(frame)
                continue
            # Not due yet: hold it and come back when its PTS arrives. Holding one frame keeps the
            # decode one frame ahead of the picture without a busy loop.
            self._held = frame
            return self._delay_until(frame.pts, position)
        return 0

    def _take(self) -> FrameRef | None:
        if self._held is not None:
            frame, self._held = self._held, None
            return frame
        if self._frame_iter is None:
            return None
        try:
            started = time.monotonic()
            decoded = next(self._frame_iter)
            self._decode_ms += (time.monotonic() - started) * 1000.0
        except StopIteration:
            return None
        started = time.monotonic()
        packed = self._pack(decoded)
        self._pack_ms += (time.monotonic() - started) * 1000.0
        return packed

    def _take_decoded(self):
        """Decode ONE frame and name it, without converting a pixel: `(decoded, pts, index)` or None at the end."""
        if self._frame_iter is None:
            return None
        try:
            started = time.monotonic()
            decoded = next(self._frame_iter)
            self._decode_ms += (time.monotonic() - started) * 1000.0
        except StopIteration:
            return None
        pts, index = self._named_time(decoded)
        return decoded, pts, index

    def _pack_item(self, item):
        """The picture of one `_take_decoded` item (the ONLY place a walked frame becomes pixels)."""
        return self._pack_decoded(item[0], item[1], item[2])

    def _pack(self, decoded) -> FrameRef:
        pts, index = self._named_time(decoded)
        return self._pack_decoded(decoded, pts, index)

    def _named_time(self, decoded) -> tuple[float, int]:
        """(effective pts, output ordinal) of one DECODED frame, without touching a pixel.

        The derivation `_pack` used to do inline, split out so a rewind walk can compare timestamps WITHOUT converting
        every picture it passes: after a job finished, the pane reads the 2880x2160 HEVC output, whose GOP is 250
        frames, and converting all of them to RGB24 on the GUI thread is why a seek that took 0.5 s during the render
        took 10+ s afterwards (measured 2026-12-13).
        """
        raw = frame_pts(decoded)
        if getattr(decoded, "time", None) is None:
            raw = self._decode_pts + self._interval
        self._decode_pts = raw
        # The name the pane reads is CONTENT time when this decoder was opened for a rendered output (`_origin` is 0
        # for a source file, so a compare's own decoder keeps the source's absolute times).
        pts = raw - self._origin
        index = int(round(pts / self._interval)) if self._fps > 0 else self._packed + 1
        # The name is looked up by the picture's OUTPUT ORDINAL, which is the container's own grid (`index` above) -
        # never by `_packed`: after a seek the decoder re-reads from a keyframe and the counter no longer matches the
        # file's frame number (measured 2026-11-27: the last frame of a 495-frame file was named 0.167, the name of
        # frame 4, because the pack counter had restarted).
        named = self._names[index] if self._names and 0 <= index < len(self._names) else None
        if named is not None:
            # The renderer's own name for this picture (see `frame_names`): the SOURCE time it carries, which is what
            # the compare's other half is named by - and it is ALREADY in the source's content time, so the output
            # container's own start offset must NOT be subtracted from it again (that subtraction put the last frame
            # back on 20.521 while its picture is the source's 20.604, measured 2026-11-27).
            pts = float(named)
        return float(pts), int(index)

    def _pack_decoded(self, decoded, pts: float, index: int) -> FrameRef:
        self._packed += 1
        # ONE resample, not two. `_fit` scaled the picture (YUV -> YUV) and `pack_frame` then converted it to the
        # requested pixel format - two full passes over the pixels to produce one picture. `pack_frame(size=)` does
        # both in a single swscale call, and the split instrument says the resample is the wall, not the codec:
        # measured 2026-11-27 on the user's 1440p source, 38.8 ms of every 66.7 ms frame was the pack against
        # 27.8 ms of decode. `size` keeps the aspect and never upscales, the same rules `_fit` applied.
        return pack_frame(decoded, index, self._pixel_format, pts=pts, size=self._max_size,
                          color_space=self._color_space, color_range=self._color_range,
                          materialize_buffer=False)

    def _fit(self, frame):
        """The frame at the decoder's size cap, aspect kept, or the frame itself when it already fits.

        ``frame.reformat`` is PyAV's own scaler: one call inside the decode tick, down to a WIDTHxHEIGHT of our
        choosing. The cap is applied to BOTH axes with a single scale factor, so a 3840x2160 source on a 960x540 pane
        becomes exactly 960x540 rather than a stretched or centre-cropped picture. Even dimensions keep the RGB rows
        and the YUV chroma planes happy (a 2-pixel floor stops a thumbnail-sized cap from producing a zero).
        """
        if self._max_size is None:
            return frame
        limit_w, limit_h = self._max_size
        width, height = int(frame.width), int(frame.height)
        if width <= limit_w and height <= limit_h:
            return frame
        scale = min(limit_w / float(width), limit_h / float(height))
        target_w = max(2, int(width * scale)) & ~1
        target_h = max(2, int(height * scale)) & ~1
        if target_w == width and target_h == height:
            return frame
        return frame.reformat(width=target_w, height=target_h)

    def _delay_until(self, pts: float, position: float) -> int:
        delay_ms = (pts - position) * 1000.0
        # Never sleep longer than a second: a stream with a gap (or a clock that jumped) re-evaluates
        # instead of parking the thread on a stale estimate.
        return int(min(max(delay_ms, 0.0), 1000.0))

    def _end_of_file(self, now: float) -> None:
        self._playing = False
        self._at_eof = True
        self._clock.pause(now)
        self._held = None

    # -- seeking -----------------------------------------------------------------------------------

    def _seek_and_publish(self, target: float, *, announce: bool = True, exact: bool = False,
                          tail_s: float = 0.0) -> None:
        """Keyframe rewind, decode forward, publish the frame the target names.

        Two rounding rules, and the caller chooses the one its counterpart uses:

        * ``announce=True`` (playback start): the LAST frame at or before the target - the frame the position lands in;
        * ``announce=False`` (a one-off request, the LMB compare): the FIRST frame at or after it - the frame the
          render's own `-ss` seek returns (`SeekReader._index_at` is a `ceil`). Using the other rule here is what put
          the compared original one frame behind the rendered picture on every press (2026-11-25).

        The frame is published but the playhead did not move, so the surface must not be told that it did.
        """
        self._rewind(target)
        published: FrameRef | None = None
        #: The last frame before the name, kept ONLY as a fallback for a file that ends before reaching it. It must not
        #: go back into `_held`: `_take()` returns `_held` first, so putting a frame there while walking would read the
        #: same frame forever - an infinite loop on the GUI thread (measured live 2026-11-25: the request logged and
        #: then the app stopped answering, no further line in either log).
        fallback: FrameRef | None = None
        # The walk compares TIMESTAMPS and converts only what it will publish. Packing every frame it passes was the
        # whole cost of a seek on a finished 4K output: a 250-frame GOP at ~100 ms a picture is 25 s of GUI thread,
        # while the two or three pictures that actually reach the pane cost ~300 ms (measured 2026-12-13).
        self._rewind_walk = []
        while True:
            item = self._take_decoded()
            if item is None:
                break
            self._rewind_walk.append(item)
            if announce:
                if exact:
                    # A reposition after a one-shot still: the FIRST frame at or after the target, the same rule
                    # ffmpeg's `-ss` used for the picture already on screen. The playback floor would land one
                    # frame BEFORE it and the pane would later adopt that neighbour (2026-12-21).
                    if frame_at_or_after(item[1], target, tolerance=0.0):
                        published = item
                        break
                    fallback = item
                    continue
                if not frame_belongs_to(item[1], target):
                    # First frame after the name: it belongs to the next playback tick, not to this seek's result.
                    self._held = self._pack_item(item)
                    break
                published = item
                continue
            # EXACT when the caller's target is the frame's own timestamp (the renderer names its pictures with the
            # source PTS now): no slack, so a frame BEFORE the target can never be chosen. The slack exists only for a
            # FITTED name - the seek answer's grid time can sit a few milliseconds off - and a half-frame slack was
            # measured to be the one thing that picks the previous frame (mpv's own tolerance is 3-5 ms, inclusive on
            # the past side; tdesktop uses none when the timestamp is exact).
            if frame_at_or_after(item[1], target,
                                 tolerance=0.0 if exact else 0.5 * self._interval):
                published = item
                break
            fallback = item
        if published is None:
            published = fallback if fallback is not None else self._held
            self._held = None
        elif not isinstance(published, (FrameRef, type(None))):
            published = self._pack_item(published)
        # NEVER CONSUME WITHOUT PUBLISHING, bounded: the rewind's walk starts at a keyframe and can be a whole GOP, so
        # publishing all of it would hand the caller hundreds of pictures in one tick. The frames that matter are the
        # ones at/after the ask's target (the target's own frame and its neighbours): everything older belongs to the
        # playback that has already passed it. Same rule as the forward step, applied where it is safe.
        # `tail_s` is the caller's own span BACK from the target: the compare asks a LEAD past the moment on screen
        # (so the next paint has its source already decoded), and a rewind to that target walks over the moment on
        # screen on the way - withholding it was how a rewind left the pane's own frame missing while the read position
        # jumped past it (measured 2026-11-27: `compare gap wanted=0.584 nearest=0.0 held=1` on every paint). Bounded
        # by the caller's lead, never by the GOP.
        near = max(self._interval, float(tail_s))
        walked_tail = [self._pack_item(item) for item in getattr(self, "_rewind_walk", [])
                       if float(item[1]) >= target - near]
        for frame in walked_tail:
            self.frame_ready.emit(frame)
        if published is not None and not any(frame is published for frame in walked_tail):
            self.frame_ready.emit(published)
        if self._trace_on:
            self.trace.emit(f"rewind target={float(target):.3f} "
                            f"landed={'-' if published is None else format(float(published.pts), '.3f')} "
                            f"exact={int(bool(exact))}")
        if announce:
            self.seeked.emit(float(target))

    def _step_and_publish(self, target: float, *, exact: bool = False, span: bool = False,
                          tail_s: float = 0.0, announce: bool = False) -> None:
        """Publish the frame at `target` by decoding forward from the read position (no keyframe rewind).

        The cheap half of `_seek_and_publish`: the LAST frame at or before the target for a playback step, the FIRST at
        or after it for an exact request - the same two rounding rules, because the callers stay the same. Falls back to
        the rewind when the target is behind what this decoder has already decoded, when the stream ended, or before
        the first frame is known - a wrong-way jump has no cheap answer.
        """
        position = self._decode_pts - self._origin
        # FORWARD OR REWIND is a COST decision, and the decoder is the only place that knows the read position.
        #
        # A gap of a few frames is cheapest decoded forward (~12.5 ms a frame on this 1440p source, measured); a gap of
        # a second or more is cheapest answered by the keyframe rewind (~176 ms plus the walk from the keyframe). The
        # cold start is the case that made this rule necessary: a render's first result arrives at ~3.5 s while the
        # source decoder has just been opened at 0, and a forward walk from 0 costs 84 frames - the pane painted its
        # first result ALONE because its source could not arrive inside the pair valve (`half=lone:result` at 3.337 /
        # 3.504 / 4.087, measured 2026-11-27). The limit is a measured crossover, not a picture bound: both branches
        # deliver the same frame, one of them is simply faster.
        if self._at_eof or target < position - 0.5 * self._interval \
                or target > position + FORWARD_WALK_LIMIT_S:
            self._seek_and_publish(target, announce=announce, exact=exact, tail_s=tail_s)
            return
        if announce:
            # A SEEK's rounding, forward: keep decoding while the frame is at or before the target, publish the LAST
            # such frame and hold the first one after it. Emitting the intermediates (what the streaming branch below
            # does for a compare) would paint a burst of pictures the press never asked for. The walk reads TIMESTAMPS
            # and converts only the two pictures it keeps (the published one and the held one) - packing every frame
            # it passed is the same cost the rewind walk had (867 ms for 12 walked frames, measured 2026-12-19).
            published_frame: FrameRef | None = None
            published_item = None
            started = time.monotonic()
            self._decode_ms = 0.0
            self._pack_ms = 0.0
            while True:
                held = self._held
                if held is not None:
                    self._held = None
                    if frame_belongs_to(held.pts, target):
                        published_frame, published_item = held, None
                        continue
                    self._held = held
                    break
                item = self._take_decoded()
                if item is None:
                    break
                if frame_belongs_to(item[1], target):
                    published_item, published_frame = item, None
                    continue
                self._held = self._pack_item(item)
                break
            published: FrameRef | None = None
            if published_item is not None:
                published = self._pack_item(published_item)
            elif published_frame is not None:
                published = published_frame
            if published is None:
                self._at_eof = self._held is None
                published = self._held
                self._held = None
            if published is not None:
                self.frame_ready.emit(published)
                self.seeked.emit(float(target))
            if self._trace_on:
                self.trace.emit(f"seek-step target={float(target):.3f} "
                                f"landed={'-' if published is None else format(float(published.pts), '.3f')} "
                                f"walk_ms={round((time.monotonic() - started) * 1000.0, 1)} "
                                f"decode_ms={round(self._decode_ms, 1)} pack_ms={round(self._pack_ms, 1)} "
                                f"ms={self._since_open()}")
            return
        if not span:
            # A POINT ask (the single-mode LMB flash, a one-off request): the caller wants ONE picture, the frame at
            # or after the target - it does not need the intermediates the streaming branch below publishes for the
            # compare's register. Walk timestamps with `_take_decoded` and pack ONLY the chosen frame (plus the
            # fallback at end of stream): packing every walked frame cost 867 ms for 12 frames at 1440x1080, which is
            # why the single-mode compare took most of a second before it could match the pair (measured 2026-12-19).
            started = time.monotonic()
            self._decode_ms = 0.0
            self._pack_ms = 0.0
            walked = 0
            tolerance = 0.0 if exact else 0.5 * self._interval
            published_item = None
            fallback_item = None
            published_frame: FrameRef | None = None
            fallback_frame: FrameRef | None = None
            while True:
                held = self._held
                if held is not None:
                    self._held = None
                    walked += 1
                    if frame_at_or_after(held.pts, target, tolerance=tolerance):
                        published_frame = held
                        break
                    fallback_frame, fallback_item = held, None
                    continue
                item = self._take_decoded()
                if item is None:
                    break
                walked += 1
                if frame_at_or_after(item[1], target, tolerance=tolerance):
                    published_item, published_frame = item, None
                    break
                fallback_item, fallback_frame = item, None
            published = None
            if published_item is not None:
                published = self._pack_item(published_item)
            elif published_frame is not None:
                published = published_frame
            elif fallback_item is not None:
                published = self._pack_item(fallback_item)
            elif fallback_frame is not None:
                published = fallback_frame
            if published is not None:
                self.frame_ready.emit(published)
            # The frame iterator was already exhausted at the entry. A live compare walks a stream it has read past,
            # and without this flag every later step re-walks a DEAD iterator: asks kept arriving, nothing came back,
            # for the rest of the session (measured 2026-11-26: `asks=9 arrivals=0 pool=0`, the source half frozen
            # while the result played on). Recording it makes the next ask take the rewind branch and reopen the
            # stream.
            self._at_eof = walked == 0
            if self._trace_on:
                self.trace.emit(f"step target={float(target):.3f} "
                                f"landed={'-' if published is None else format(float(published.pts), '.3f')} "
                                f"walked={walked} exact={int(bool(exact))} point=1 "
                                f"walk_ms={round((time.monotonic() - started) * 1000.0, 1)} "
                                f"decode_ms={round(self._decode_ms, 1)} pack_ms={round(self._pack_ms, 1)} "
                                f"ms={self._since_open()}")
            return
        walked: list[FrameRef] = []
        started = time.monotonic()
        self._decode_ms = 0.0
        self._pack_ms = 0.0
        while True:
            frame = self._take()
            if frame is None:
                break
            walked.append(frame)
            # STREAM the walk: emit each frame as it is decoded, not as one burst at the end. The caller's register then
            # advances per frame, its `pending` (one ask in flight) clears on the FIRST arrival, and the next ask is
            # issued while the walk is still running. Emitting at the end made the register jump by 30-40 frames at once
            # and tied the ask cadence to the walk's END (`decode step target=6.131 walked=30`, a ~0.4 s stall with the
            # pane waiting, measured 2026-11-27).
            self.frame_ready.emit(frame)
            if frame_at_or_after(frame.pts, target, tolerance=0.0 if exact else 0.5 * self._interval):
                break
        if not walked:
            # The frame iterator was already exhausted at the entry. A live compare walks a stream it has read past, and
            # without this flag every later step re-walks a DEAD iterator: asks kept arriving, nothing came back, for the
            # rest of the session (measured 2026-11-26: `asks=9 arrivals=0 pool=0`, the source half frozen while the
            # result played on). Recording it makes the next ask take the rewind branch and reopen the stream.
            self._at_eof = True
            published = self._held
            self._held = None
            if published is not None:
                self.frame_ready.emit(published)
            return
        # One round trip per walk still holds (the frames were emitted above, inside the loop); the caller's policy
        # decides what to SHOW from them, and the decoder's job is not to withhold a picture it already paid for.
        self._at_eof = False
        if self._trace_on:
            # `ms` is the walk's own cost: the difference between "the decoder is slow" and "the decoder was asked
            # late" is invisible without it, and the two need opposite fixes (measured 2026-11-27: 33 walks took most
            # of a 45 s window, which only this number can confirm).
            self.trace.emit(f"step target={float(target):.3f} "
                            f"landed={'-' if not walked else format(float(walked[-1].pts), '.3f')} "
                            f"walked={len(walked)} exact={int(bool(exact))} "
                            f"walk_ms={round((time.monotonic() - started) * 1000.0, 1)} "
                            f"decode_ms={round(self._decode_ms, 1)} pack_ms={round(self._pack_ms, 1)} "
                            f"ms={self._since_open()}")

    def _rewind(self, target: float) -> None:
        # A frame held from the old position belongs to that position, not to this one. `target` is the caller's clock
        # (content time when `content_time` is on); the container seeks in FILE time, so the origin goes back on here.
        self._held = None
        self._container.seek(int(max(0.0, target + self._origin) * _MICROS), backward=True)
        self._reset_stream()

    def _reset_stream(self) -> None:
        """Point the demuxer at the current container position and flush the decoder state."""
        self._stream.codec_context.flush_buffers()
        self._demux = self._container.demux(self._stream)
        self._frame_iter = self._frame_stream()

    def _frame_stream(self):
        """Decoded frames from the current demux position, one packet at a time.

        Kept as one generator across ticks on purpose: abandoning the inner `packet.decode()` loop
        between ticks would throw away the frames of a packet that is already in the decoder.
        """
        while True:
            try:
                packet = next(self._demux)
            except StopIteration:
                return
            for frame in packet.decode():
                yield frame

    # -- scheduling --------------------------------------------------------------------------------

    def _clamp(self, seconds: float) -> float:
        target = max(0.0, float(seconds))
        if self._duration > 0:
            target = min(target, self._duration)
        return target

    def _kick_step(self, target: float, *, exact: bool = False) -> None:
        """Ask for a CLOSE-FORWARD seek: the pump decodes to `target` from where it is, no keyframe rewind."""
        self._pending_step = float(target)
        self._pending_step_exact = bool(exact)
        self._kick()

    def _kick(self) -> None:
        """Ask for a tick in the decoder's own thread; the caller may be the GUI thread."""
        if self._pump_pending:
            return
        self._pump_pending = True
        QMetaObject.invokeMethod(self, "_pump", Qt.ConnectionType.QueuedConnection)

    def _schedule(self, delay_ms: int) -> None:
        """Re-arm the pump from inside the decoder's thread, where a timer belongs to that thread."""
        if self._pump_pending:
            return
        self._pump_pending = True
        QTimer.singleShot(int(delay_ms), self, self._pump)

    # -- cross-thread control dispatch -------------------------------------------------------------

    def _dispatch_control(self, slot: str, *specs) -> bool:
        """Queue one control slot on the decoder's own thread when a caller stands on another one.

        Every public control (play/pause/seek/request_frame/set_trace) is called from the GUI by the page and
        the use cases while the pump runs on the decoder's QThread. Mutating `_playing`, `_pending_seek` or
        `_request` here and calling `_kick` across the boundary races the pump; one queued slot per call keeps
        every mutation on the thread that owns it. False means "you are already on the owner thread (or it is
        not running) - run the body here".
        """
        try:
            owner = self.thread()
        except Exception:
            owner = None
        if owner is None or QThread.currentThread() is owner or not owner.isRunning():
            return False
        from PySide6.QtCore import Q_ARG

        args = [Q_ARG(kind, value) for kind, value in specs]
        QMetaObject.invokeMethod(self, slot, Qt.ConnectionType.QueuedConnection, *args)
        return True

    def _invoke_control(self, slot: str, *specs) -> bool:
        """Blocking form for open/close: run the slot on the decoder's thread and wait for its answer."""
        try:
            owner = self.thread()
        except Exception:
            owner = None
        if owner is None or QThread.currentThread() is owner or not owner.isRunning():
            return False
        from PySide6.QtCore import Q_ARG

        args = [Q_ARG(kind, value) for kind, value in specs]
        QMetaObject.invokeMethod(self, slot, Qt.ConnectionType.BlockingQueuedConnection, *args)
        return True

    @Slot(str)
    def _rve_open_sync(self, path: str) -> None:
        self._rve_open_error = None
        try:
            self._rve_open_result = bool(self.open(str(path)))
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller's try/except, never swallowed
            self._rve_open_error = exc
            self._rve_open_result = False

    @Slot()
    def _rve_close_sync(self) -> None:
        self._rve_close_error = None
        try:
            self.close()
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller
            self._rve_close_error = exc

    @Slot()
    def _rve_play(self) -> None:
        self.play()

    @Slot()
    def _rve_pause(self) -> None:
        self.pause()

    @Slot(float, bool)
    def _rve_seek(self, seconds: float, exact: bool) -> None:
        self.seek(float(seconds), exact=bool(exact))

    @Slot(bool)
    def _rve_set_trace(self, on: bool) -> None:
        self.set_trace(bool(on))

    @Slot(float, bool, bool, bool, float)
    def _rve_request_frame(self, seconds: float, exact: bool, seek: bool, span: bool, tail_s: float) -> None:
        self.request_frame(float(seconds), exact=bool(exact), seek=bool(seek),
                           span=bool(span), tail_s=float(tail_s))
