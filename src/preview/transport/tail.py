"""Following the preview file while the renderer is still writing it.

The plan moved the live picture off the shared-memory thumbnail and onto the preview file itself
("Full resolution on both sides", user decision 2026-11-23), because the file costs the renderer
nothing: the encoder already writes it. The catch is that we are reading a file that is being
appended to at 4K, and a demuxer is not built for that. The rules this class exists to keep:

* **Never block the writer.** The file is opened read-only, the reader never writes, and it only ever
  asks libavformat for what has been written: `poll` is called by the user (a timer), and a poll
  that finds no growth does no I/O at all. Nothing here sleeps or waits.
* **EOF is "wait", not an error.** The writer has caught up with the reader; the next growth is the
  next picture.
* **Never read past the last complete fragment.** libavformat will not hand over a frame it could not
  decode, so a truncated tail is simply "nothing this time". A failure at the file's end drops the
  read position and resumes from the last published frame's PTS (backward seek, i.e. always inside
  written data) on the next growth; nothing is skipped without being decoded.
* **No duplicates.** Resuming re-decodes from the previous keyframe; frames at or before the last
  published PTS are skipped, so the surface sees each frame exactly once.
* **A seek repositions inside what is written.** The user can drag the strip while the render still
  runs. The target becomes the de-duplication floor, the container is dropped, and the next `poll`
  reopens the file at that frame - so the picture follows the strip within one poll instead of at the
  renderer's next fragment. Past the produced edge the reader does not assume there is nothing: a HELD
  pane stops polling, so "past the edge" only means "past what this reader last published" while the
  muxer may have flushed since the pause. Such a target is attempted, and the press is judged
  unreachable only by the read that answers it.
* **A position asked for before the file opens is the start.** A resume builds a tail and asks for the
  pane's moment in the same breath, while the reader has no path yet - no file clock to convert into and
  no edge to clamp to. Such an ask is remembered (`begin_at`) and applied by the open, in the file's own
  timeline, so the first picture a resumed tail publishes is the pane's moment rather than the file's
  first frame (the ask used to be dropped, and a pause at 9.635 s resumed at 0.0, 2026-12-09).
* **A seek that is not in the file publishes NOTHING.** When the container holds no frame at the
  target (the renderer is mid-fragment, or the press reached beyond what it flushed) the picture and
  its marker stay where they are and the refusal is reported. It is never answered by the published
  edge: on a held pane that edge is stale, so it lands the picture somewhere the finger did not ask
  for - and once behind the standing frame (measured live 2026-11-24: a strip press at 30 % put the
  playhead on 0.79 s after it had stood at 3.88 s, which is the user's "any attempt to move it puts
  me at the current end of the upscale").
* **A held pane seeks ONE frame.** A press on a paused preview, and the start position a held resume is
  created on, are answered by `poll(1)`: the target, with no backlog behind it and no overshoot. A playing
  pane keeps the normal per-poll rate.

`import av` happens in the default container factory, not at module scope: the surface can import
this module on an interpreter without PyAV and gets an `error` signal only if it actually tails a
file.
"""

from __future__ import annotations

import threading
import time

import os

from PySide6.QtCore import QObject, QThread, Qt, Signal

from .frame_names import read_names
from .frames import FORMATS, frame_pts, pack_frame, stream_color_tags
from . import telemetry

_MICROS = 1_000_000

#: How many consecutive failed resumes at the file's end are treated as "this file really does not
#: parse" instead of "the next fragment is half written". One truncated fragment is the normal state
#: of a growing file; three in a row, with the file growing between them, is not.
_ERROR_AFTER_FAILURES = 3

NO_PYAV = "PyAV is not installed: the live preview needs `pip install av` to follow the preview file"


def _default_container_factory(path: str):
    """The real demuxer. Kept behind a factory so the growth logic is testable without PyAV."""
    import av

    return av.open(path, mode="r")



def _median_ms(values) -> str:
    """The median of a second's present costs, one decimal, or `-` when nothing was presented."""
    if not values:
        return "-"
    ordered = sorted(float(v) for v in values)
    middle = len(ordered) // 2
    value = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
    return f"{value:.1f}"


class TailReader(QObject):
    """Decode what a growing file has already written; poll for the rest."""

    #: One `FrameRef`, in presentation order.
    frame_ready = Signal(object)
    #: The file's new size in bytes, each time `poll` sees growth.
    grew = Signal(int)
    #: A failure worth reporting; a successful read clears the de-duplication.
    error = Signal(str)
    #: A seek the container could not satisfy: its target is past the last complete frame the file holds. The picture
    #: does not move; the message is for the user's log, because a press that silently does nothing reads as a bug.
    seek_unavailable = Signal(str)

    def __init__(self, parent: QObject | None = None, *, pixel_format: str = "rgb24",
                 max_frames_per_poll: int = 4, codec_threads: int = 2,
                 container_factory=None, open_grace_polls: int = 40,
                 target_size: tuple[int, int] | None = None,
                 color_space: str | None = None, color_range: str | None = None) -> None:
        super().__init__(parent)
        if pixel_format not in FORMATS:
            raise ValueError(f"unknown frame format {pixel_format!r}, expected one of {FORMATS}")
        self._pixel_format = pixel_format
        #: The matrix/range the shader converts the planes with (see `VideoDecoder`): the stream's own
        #: tags when the caller has none, and the renderer's bt709/tv fallback when the file has none.
        self._color_space = color_space
        self._color_range = color_range
        #: True when the CALLER stated them: an auto-read pair must be re-read on the next file.
        self._color_explicit = color_space is not None or color_range is not None
        #: `(w, h)` the decoded picture is converted to; None keeps the file's own size. The pane cannot show more
        #: than its box, and converting a 2880x2160 frame to RGB costs 24.9 MB of traffic per frame.
        self._target_size = None if target_size is None else (max(1, int(target_size[0])), max(1, int(target_size[1])))
        self._max_frames_per_poll = max(1, int(max_frames_per_poll))
        self._codec_threads = max(1, int(codec_threads))
        self._container_factory = container_factory or _default_container_factory
        #: A file whose header is still being written fails to open for a while; that is a wait. The
        #: count turns an indefinite silence into one honest error if the header never appears.
        self._open_grace_polls = max(1, int(open_grace_polls))

        self._path: str | None = None
        #: The renderer's own names for the pictures it wrote (`<output>.srcpts`, one source time per OUTPUT frame).
        #: The export is CFR, so the file's PTS is the muxer's grid, not the source moment a held picture carries; the
        #: compare's source half is named by the source's PTS, and the two must be the same number to pair at all.
        self._names: list[float] | None = None
        self._size = 0
        self._container = None
        self._stream = None
        self._demux = None
        self._frame_iter = None
        self._fps = 0.0
        self._emitted = 0
        #: The container's own first timestamp, seconds. A writer that shifts the whole timeline
        #: (`-avoid_negative_ts make_zero` + an encoder's B-frame delay, measured 2026-11-25: the first frame of a
        #: source at 0.000 s lands at 0.083 s) makes every PTS a little LATER than the frame it names. It is subtracted
        #: from every published name and index, and added back to every container seek, so the pane's clock is the
        #: CONTENT's; see `_origin`.
        self._media_origin: float | None = None
        self._last_pts: float | None = None
        #: The highest PTS this reader has published - the produced edge as far as the reader knows it.
        #: Unlike `_last_pts` (the de-duplication floor) a seek never lowers it: it is what a seek is
        #: clamped to.
        self._edge_pts: float | None = None
        self._exhausted = True      # the current demux position has nothing left to give
        #: The last poll stopped because its per-poll cap was reached, not because the demuxer ran dry: written
        #: frames are buffered behind the playhead, so the published edge is NOT the end of the file.
        self._backlog = False
        #: The seek this reader still owes an answer to: `(target seconds, pts of the frame on screen)`. Only set for a
        #: target past everything published, whose reachability only the answering `poll` can decide. `None` = no such
        #: press outstanding.
        self._seek_attempt: tuple[float, float | None] | None = None
        #: A position (CONTENT seconds) asked for BEFORE this reader had a container: "start here". `seek` cannot
        #: serve that ask - it converts the pane's clock with the container's own origin and clamps to the published
        #: edge, and before the first open there is neither - so `begin_at` remembers it and the open applies it
        #: (`_apply_start`). Dropping it is how a resume played the file from its beginning (measured 2026-12-09).
        self._start_at: float | None = None
        #: Whether a container has opened for this file at least once: `seek` needs the file's own origin, a
        #: position asked for before that is a `begin_at` (see `has_opened`).
        self._opened_once = False
        self._open_failures = 0
        self._decode_failures = 0
        self._signature: tuple | None = None   # de-duplicates a repeated error

    # -- lifecycle ---------------------------------------------------------------------------------

    def open(self, path: str) -> bool:
        """Point the reader at a growing file; the container itself opens lazily on the first bytes.

        A missing file is NOT an error here: the renderer creates its output when the encoder starts, so a reader that
        begins at "the render just launched" legitimately sees nothing for a moment. `False` means "wait and try again",
        and it is deliberately silent - a preview that spams the log before the first byte is worse than one that waits
        (measured against a real preview render: ten "no such file" lines before the first fragment).
        """
        # An ask made before the file existed belongs to the open that follows it, not to the file this call
        # replaces: `close` below must not throw it away (the renderer writes its first byte a poll later).
        start_at = self._start_at
        self.close()
        self._start_at = start_at
        path = str(path)
        if not os.path.isfile(path):
            return False
        self._path = path
        self._names = None
        return True

    def close(self) -> None:
        """Release the demuxer; the next `open` starts a new file."""
        self._path = None
        self._names = None
        self._size = 0
        self._emitted = 0
        self._last_pts = None
        self._edge_pts = None
        self._media_origin = None
        self._exhausted = True
        self._backlog = False
        self._seek_attempt = None
        self._start_at = None
        self._opened_once = False
        self._open_failures = 0
        self._decode_failures = 0
        self._signature = None
        self._drop_container()

    # -- the poll ----------------------------------------------------------------------------------

    def poll(self, max_frames: int | None = None) -> int:
        """Decode what the file has grown by; return how many frames were emitted.

        Called from the user's timer. A poll that finds no growth and an exhausted demuxer does no
        I/O at all, which is the common case while the renderer is busy with a frame; a poll that
        finds buffered frames left over from a capped read continues them without waiting for growth.

        `max_frames` caps what THIS call may emit, for a poll that is not a read of the file but the
        answer to one ask: a press on a held pane and the start position a resume is created on both own
        exactly one frame, and neither may drag the backlog behind it onto the surface (see `seek`,
        `begin_at`). `None` is the reader's own cap.
        """
        if self._path is None:
            return 0
        try:
            size = os.path.getsize(self._path)
        except OSError as exc:
            self._fail(("stat",), f"tail: cannot stat {self._path}: {exc}")
            return 0
        if size < self._size:
            # The writer replaced the file (a new render at the same path): start over rather than
            # reading the old file's tail as if it belonged to the new one.
            self._restart()
        if size <= self._size and self._exhausted:
            return 0
        if size > self._size:
            self._size = size
            self.grew.emit(size)

        if self._container is None:
            if not self._open_container():
                return 0
        elif self._exhausted:
            # The last read ended at the file's end. A fragmented container picks the new bytes up
            # where it stopped, so try that before paying for a reopen.
            self._reset_stream()

        emitted = self._read(max_frames)
        if emitted == 0 and self._exhausted and self._container is not None:
            # libavformat did not notice the growth (its EOF flag is set). The resume that always works is a SEEK BACK on
            # the container we already hold - it re-decodes the current fragment only, and `_decode_available` skips what
            # is already on screen. Reopening was the old answer and it is the expensive one: measured 2026-12-08 on an
            # mkv written at 10 fps, a 9 s live read made 35 `av.open` calls and 280 decodes for 80 frames; the same read
            # with a seek-back on growth made ZERO opens and 242 decodes for 60 of 60 frames (lag mean 0.759 s against
            # today's 0.763 s). Seeking only when the file GREW is what keeps it cheap - an empty poll on an unchanged
            # file must stay free (seeking every empty poll cost 1254 decodes for 60 frames, 20x).
            #
            # A container is still dropped and reopened when it RAISES, and when the file was replaced (`size <
            # self._size` above), because a demuxer that failed is not a demuxer to seek in.
            # A seek back is the cheap resume WHEN IT LANDS: it saves the open. It cannot be trusted alone - a
            # container that cannot seek (a fragmented mp4 mid-fragment), or a reader whose seek lands on nothing,
            # must still take the reopen that always works. So: try the seek, and fall back to the open.
            if self._seek_back_to_last_frame():
                emitted = self._read(max_frames)
            if emitted == 0:
                self._drop_container()
                if not self._open_container():
                    return 0
                emitted = self._read(max_frames)
        if emitted and self._seek_attempt is not None:
            # The press was answered: the target (or the first frame after it) is in the file.
            self._seek_attempt = None
        if emitted == 0 and self._seek_attempt is not None:
            # The target is past the last COMPLETE frame the container holds: the renderer is mid-fragment, or the press
            # reached beyond what it flushed (a held pane does not poll, so its published edge says nothing about the
            # file). Say so and publish NOTHING - the pane keeps the frame it stands on. Falling back to the published
            # edge here is what moved the picture backwards live (2026-11-24): that edge is stale on a held pane.
            target, standing = self._seek_attempt
            self._seek_attempt = None
            self._last_pts = standing           # the de-duplication floor goes back to the frame on screen (FILE time)
            self._drop_container()
            self._exhausted = False             # the next poll reopens at that frame instead of waiting for growth
            where = (f"{max(0.0, float(standing) - self._origin()):.3f} s"
                     if standing is not None else "no frame published yet")
            self.seek_unavailable.emit(
                f"seek to {target:.3f} s is not in the flushed file ({self._path}); "
                f"the picture stays at {where}")
        return emitted

    # -- seeking -----------------------------------------------------------------------------------

    @property
    def produced_seconds(self) -> float:
        """Media time of the last frame this reader published: the produced edge, as far as it knows."""
        edge = self._edge_pts
        if edge is None:
            return 0.0
        return max(0.0, float(edge) - self._origin())

    def _origin(self) -> float:
        """The file timeline's own start, seconds; 0 until the container says otherwise.

        Media time here is CONTENT time: a file written with `-avoid_negative_ts make_zero` starts at the encoder's
        B-frame delay (measured 2026-11-25: 0.083 s, two frames at 23.976), while its first frame is the source's
        first. Without this subtraction the pane names every picture two frames later than the frame it shows, and
        the LMB compare then decodes the source at a time two frames after the result's frame.
        """
        value = self._media_origin
        return 0.0 if value is None else float(value)

    @property
    def media_origin(self) -> float | None:
        """The file's own first timestamp, seconds; None until the container is open.

        It is SUBTRACTED from every published media time and index (the pane's clock is content time) and added back
        to every container seek; it stays readable for the log line and for tests that pin the shift.
        """
        return self._media_origin

    @property
    def published_frames(self) -> int:
        """How many frames the surface has seen from this reader (0 until the first one)."""
        return int(self._emitted)

    def seek(self, seconds: float, *, attempt_past_edge: bool = False) -> float:
        """Move the playhead inside the already-written part; return where it landed, in seconds.

        `seconds` is CONTENT time (the pane's clock); the container is asked for `seconds + media_origin`, the file's
        own timestamp for that content.

        Only `poll` reads, so a seek is cheap and a drag coalesces: it moves the de-duplication
        floor, drops the demuxer and marks the reader as having work. The next `poll` reopens the
        file at the target and emits its frames from there, which is what makes the picture follow
        the strip within one poll instead of at the renderer's next produced frame.

        Before the first open there is no file clock to convert into and no edge to clamp to, so the ask becomes
        `begin_at`'s start position instead of being dropped - a tail built for a resume is asked for the pane's
        moment before it can have opened anything (see `begin_at`).

        A target past what has been PUBLISHED is only clamped to the published edge when nothing says
        the file may hold more (`attempt_past_edge` false and no buffered frames - i.e. a playing pane
        that read to the end of the demuxer, where the edge IS the file). A HELD pane passes
        `attempt_past_edge`: it stopped polling at the pause, so its edge is stale and the muxer may
        have flushed since, and only the answering `poll` can tell. That poll publishes the target, or
        nothing at all when the file has no frame there (see `poll`); it never falls back to the edge,
        which would put the picture behind itself.
        """
        if self._path is None:
            # No container yet: there is no clock to convert into and no edge to clamp to, so the ask is
            # REMEMBERED for the open (`begin_at`) instead of dropped.
            return self.begin_at(seconds)
        try:
            size = os.path.getsize(self._path)
        except OSError as exc:
            self._fail(("stat",), f"tail: cannot stat {self._path}: {exc}")
            return 0.0
        if size < self._size:
            # A new render at the same path: the old playhead says nothing about this file.
            self._restart()
        target = max(0.0, float(seconds))          # CONTENT time (the pane's clock), not the file's
        origin = self._origin()
        edge = self.produced_seconds
        standing = self._last_pts        # the frame on screen, in FILE time (the de-duplication floor's unit)
        self._seek_attempt = None
        # The floor sits just under the target: the frame AT the target is emitted, while the frames
        # of the keyframe re-read behind it stay de-duplicated. Both are FILE time.
        floor = target - self._interval() * 0.5 + origin if target > 0.0 else None
        if target > edge:
            if attempt_past_edge or self._backlog:
                self._seek_attempt = (target, standing)
                if floor is not None and standing is not None:
                    # An attempt past the edge may never land BEHIND the frame on screen: the floor under a target
                    # that is barely past it would otherwise admit one frame the picture already passed.
                    floor = max(floor, standing)
            else:
                target = edge
                floor = target - self._interval() * 0.5 + origin if target > 0.0 else None
        self._last_pts = floor
        self._drop_container()
        self._exhausted = False      # there is work at the new position even if the file has not grown
        return target

    def begin_at(self, seconds: float) -> float:
        """Start this reader AT `seconds` (CONTENT time) when it first opens, and return that position.

        The resume's ask: the transport creates the tail for a Play and asks for the pane's moment in the SAME
        breath, before the loop has opened anything (`TailBridge.ensure` seeks then `start`; the transport's
        `_resume_tail_at_the_pane` seeks again). A `seek` cannot serve that moment - it converts the pane's clock
        with the container's own origin and clamps to the published edge, and an unopened reader has neither - so
        the ask used to land as `TailReader.seek`'s `path is None` early return and vanish: the tail then opened at
        the file's first frame while the caption still named the held moment (measured 2026-12-09: `tail paused=0
        opened=1 frames=0 anchor=- edge=0.0`, the picture decoding the file from 0.0 with the pane at 9.635 s).

        Remembered, then applied by `_apply_start` at the first open, where the file's own origin and frame rate
        are known - so the first picture published is the one AT the pane's moment, in CONTENT time. A position
        the file has not written yet is not a refusal: it stays the de-duplication floor, so the reader skips
        everything before it and publishes the moment itself as soon as the writer reaches it (never the file's
        beginning). A press on an OPEN file still goes through `seek`, with its own edge rule.

        `attempt_past_edge` has no counterpart here: before the first open NOTHING is published, so every ask is
        equally "past what this reader knows".
        """
        target = max(0.0, float(seconds))
        self._start_at = target
        return target

    @property
    def start_pending(self) -> bool:
        """Whether a `begin_at` position is still waiting for the open that applies it."""
        return self._start_at is not None

    @property
    def has_opened(self) -> bool:
        """Whether a container has EVER opened for this file.

        The line between the two asks: before it, a position has no file clock to be converted with and no edge to
        be clamped to (`begin_at`); after it, `seek` keeps its own rule even while the container is momentarily
        dropped by a refused press or a failed read - the file's origin is already known.
        """
        return bool(self._opened_once)

    def _read(self, max_frames: int | None = None) -> int:
        """One decode pass at the current end of the file, with the failure policy in one place."""
        try:
            emitted = self._decode_available(max_frames)
        except Exception as exc:
            # The read position is now inside a fragment libavformat could not finish. Dropping the
            # container is what makes the next growth re-read from the last complete frame instead of
            # continuing from a broken position.
            self._decode_failures += 1
            self._exhausted = True
            self._drop_container()
            if self._decode_failures >= _ERROR_AFTER_FAILURES:
                self._fail(("decode",),
                           f"tail: {self._path}: {self._decode_failures} consecutive failed reads "
                           f"at {self._size} bytes, last: {exc}")
            return 0
        if emitted:
            self._decode_failures = 0
            self._signature = None
        return emitted

    def _decode_available(self, limit: int | None = None) -> int:
        """Pull frames until the demuxer runs dry or this call's cap is reached, skipping what is published.

        `limit` is what THIS call may emit; `None` means the reader's per-poll cap. A `while/else` tells
        the two stop reasons apart: reaching the cap leaves written frames buffered behind the playhead
        (`_backlog`), which is what lets a held pane seek deeper than the last frame it published.
        """
        cap = self._max_frames_per_poll if limit is None else max(1, int(limit))
        emitted = 0
        fps = self._fps
        self._backlog = False
        while emitted < cap:
            try:
                decoded = next(self._frame_iter)
            except StopIteration:
                self._exhausted = True
                break
            pts = frame_pts(decoded)
            if getattr(decoded, "time", None) is None:
                pts = (self._last_pts if self._last_pts is not None else 0.0) + self._interval()
            if self._last_pts is not None and pts <= self._last_pts:
                continue  # a re-read after a resume: this frame is already on screen
            self._emitted += 1
            # The pane's clock is CONTENT time, the file's PTS is not (see `_origin`): subtract the file's own start
            # from the name AND from the index, so a picture's label, its frame number and the source decoder's answer
            # are the same number.
            origin = self._origin()
            shown_pts = pts - origin
            index = int(round(shown_pts * fps)) if fps > 0 else self._emitted
            named = self._name_for(index)
            if named is not None:
                shown_pts = named
            self._last_pts = pts
            if self._edge_pts is None or pts > self._edge_pts:
                self._edge_pts = pts
            self.frame_ready.emit(pack_frame(decoded, index, self._pixel_format, pts=shown_pts,
                                             size=self._target_size,
                                             color_space=self._color_space,
                                             color_range=self._color_range,
                                             materialize_buffer=False))
            emitted += 1
        else:
            # The cap stopped the read, not the file: there is more written data behind the playhead.
            self._backlog = True
        return emitted

    def _name_for(self, index: int) -> float | None:
        """The SOURCE time the renderer recorded for output picture `index`, or None to keep the container's PTS.

        Read once per file (the list is written when the render ends, so a live tail finds it as soon as the render
        closes; until then the container's own PTS names the frames, which is what this reader always did).
        """
        if self._path:
            # The renderer flushes one name per QUEUED picture, so the list grows while this reader consumes the file:
            # a name is re-read whenever the list does not reach the frame being painted. A file that is not there yet
            # (or one with no sidecar at all) leaves the container's PTS as the name, which is the old behaviour.
            if self._names is None or index >= len(self._names):
                fresh = read_names(self._path)
                if fresh:
                    self._names = fresh
        names = self._names or []
        if 0 <= index < len(names):
            return names[index]
        return None

    def _interval(self) -> float:
        return 1.0 / self._fps if self._fps > 0 else 0.04

    # -- stream handling ---------------------------------------------------------------------------

    def _open_container(self) -> bool:
        try:
            container = self._container_factory(self._path)
        except ImportError:
            self._fail(("pyav",), NO_PYAV)
            return False
        except Exception as exc:
            self._open_failures += 1
            if self._open_failures >= self._open_grace_polls:
                # Still unreadable after the grace window: the header is not coming, say so once.
                self._fail(("open",),
                           f"tail: {self._path} is still not readable after "
                           f"{self._open_failures} polls: {exc}")
            return False

        video = getattr(container.streams, "video", None)
        if not video:
            container.close()
            self._fail(("no-video",), f"tail: {self._path} has no video stream")
            return False

        stream = video[0]
        stream.codec_context.thread_count = self._codec_threads
        # FRAME threading, as the finished-file decoder (`VideoDecoder`) sets it: without it the codec runs slice
        # threads only. Measured 2026-12-21 on a 2880x2160 10-bit HEVC output at 2 threads: 25.6 ms/frame slice vs
        # 13.6 ms frame, and under the GUI thread's GIL 52.4 vs 25.9 ms - over the 41.7 ms a 24 fps preview needs,
        # which is why the live tail delivered ~20 fps (playback at ~0.84x) while the render stood still. A codec that
        # refuses the type keeps its default rather than losing the picture.
        try:
            stream.codec_context.thread_type = "FRAME"
        except Exception:
            pass
        if not self._color_explicit:
            # The file's own tags, read once per reader: the writer emits bt709/tv for a 10-bit output,
            # but the SHADER's matrix must come from the file rather than from a constant (an HDR or a
            # bt601 source would otherwise be converted with the wrong coefficients).
            self._color_space, self._color_range = stream_color_tags(stream)
        self._container = container
        self._stream = stream
        self._fps = float(stream.average_rate) if stream.average_rate else 0.0
        try:
            start = stream.start_time
            origin = float(start * stream.time_base) if start is not None else 0.0
        except Exception:
            origin = None
        # Pin it: the file's own start is read once, and a reopen of the same growing file may not move it under
        # pictures already named (the header can be parsed before its first cluster's timestamp is known).
        if origin is not None and (self._media_origin is None or self._emitted == 0):
            self._media_origin = origin
        self._open_failures = 0
        self._opened_once = True
        self._apply_start()
        self._resume_at_last_frame()
        self._reset_stream()
        return True

    def _apply_start(self) -> None:
        """Stand on the position asked for before this open (`begin_at`), in the file's own timeline.

        The floor is built exactly as `seek` builds it (half a frame under the target so the frame AT it is the
        first emitted while the keyframe re-read behind it stays de-duplicated), converted from CONTENT to FILE
        time with the origin just read - which is why it cannot happen earlier: the old file's `make_zero` shift
        (measured 0.083 s) would put the first picture two frames before the pane's moment. `_resume_at_last_frame`,
        the next line of the open, then places the fresh container on that floor before any frame is decoded.
        """
        start = self._start_at
        if start is None:
            return
        self._start_at = None
        target = max(0.0, float(start))
        if target <= 0.0:
            return
        self._last_pts = target - self._interval() * 0.5 + self._origin()

    def _seek_back_to_last_frame(self) -> bool:
        """Seek the LIVE container back over the last published frame; False when there is nothing to seek to.

        The demuxer's EOF is sticky: once it has reported the end of a file it stays there even as the file grows
        (measured 2026-12-08: 12 frames, then none over 200 polls while the file grew 52 KB -> 138 KB). A seek back
        clears that state without paying for a new `av.open` - which is the whole cost the reopen loop was paying.
        """
        if self._container is None or self._last_pts is None:
            return False
        try:
            target = max(0.0, float(self._last_pts) - 0.2)
            self._container.seek(int(target * 1_000_000), backward=True)
        except Exception:
            return False
        self._exhausted = False
        self._reset_stream()
        return True

    def _resume_at_last_frame(self) -> None:
        """Seek back to the last published PTS so a resume re-decodes only the current fragment.

        Backward seek, so it cannot look past what the writer has written. A container that cannot
        seek yet (a fragmented file with no index for that position) falls back to reading from the
        start; `_decode_available` skips what was already shown, so the picture stays correct.
        """
        if self._last_pts is None:
            return
        try:
            self._container.seek(int(max(0.0, self._last_pts) * _MICROS), backward=True)
        except Exception as exc:
            self._fail(("seek",),
                       f"tail: cannot resume {self._path} at {self._last_pts:.3f} s ({exc}); "
                       f"reading from the start and skipping what was shown")

    def _reset_stream(self) -> None:
        self._stream.codec_context.flush_buffers()
        self._demux = self._container.demux(self._stream)
        self._frame_iter = self._frame_stream()
        self._exhausted = False

    def _frame_stream(self):
        """Decoded frames from the current demux position, one packet at a time.

        One generator across polls: dropping it between polls would throw away the frames of a packet
        that is already in the decoder.
        """
        while True:
            try:
                packet = next(self._demux)
            except StopIteration:
                return
            for frame in packet.decode():
                yield frame

    def _drop_container(self) -> None:
        self._demux = None
        self._frame_iter = None
        self._stream = None
        self._exhausted = True
        self._backlog = False
        container, self._container = self._container, None
        if container is not None:
            try:
                container.close()
            except Exception as exc:  # a container that will not close is a bug, not a silent state
                self.error.emit(f"tail: closing {exc}")

    def _restart(self) -> None:
        self._drop_container()
        self._size = 0
        self._emitted = 0
        self._last_pts = None
        self._edge_pts = None
        self._media_origin = None
        self._seek_attempt = None
        self._start_at = None
        self._opened_once = False
        self._decode_failures = 0
        self._signature = None

    # -- reporting ---------------------------------------------------------------------------------

    def _fail(self, signature: tuple, message: str) -> None:
        """Emit one error per distinct failure, not one per poll."""
        if signature == self._signature:
            return
        self._signature = signature
        self.error.emit(message)


class LiveTailThread(QThread):
    """Drive a `TailReader` from its own thread.

    The reader needs a clock. The first attempt gave it a `QTimer` built inside the render's worker
    (`threading.Thread`) - a thread with no Qt event loop, so the timer never fired and the pane never
    showed a live frame (measured 2026-11-23: a 12 s preview left the pane on the 640x360 thumbnail; the
    only trace was one swallowed `TypeError` in log.txt). The GUI thread is not an option either: one
    poll decodes up to `max_frames_per_poll` frames, which is exactly the work a 4K preview must not do
    between paints.

    So the loop lives here, and the two things that cross the thread boundary are explicit:

    * `frame_ready` / `error` are signals, delivered to whoever the user connected (the GUI thread);
    * a seek arrives as a *pending target* - `seek` only stores it, and the loop applies it between
      polls (as a `TailReader.seek` on an open file, or as `begin_at` for a reader that has not opened yet).
      `TailReader`'s state is then touched by one thread only.
    """

    #: One `FrameRef`, in presentation order (re-emitted from the reader).
    frame_ready = Signal(object)
    #: A failure worth reporting (re-emitted from the reader).
    error = Signal(str)
    #: A press the file could not satisfy: the picture stays, the message goes to the user's log.
    seek_unavailable = Signal(str)
    #: The render has not written a frame for `EDGE_IDLE_S` while the pane was playing: the tail holds the last
    #: picture and STOPS (measured 2026-12-08). The transport is told so it can show
    #: "paused" instead of a play button that promises motion the file cannot supply.
    reached_edge = Signal()

    #: The longest a single frame may be held back: a gap in the file (or a seek to a distant point) must not park the
    #: thread on a stale estimate - the picture catches up instead of freezing.
    MAX_PRESENT_WAIT_S = 0.5

    #: How many frames in a row may be dropped for being late before the media clock re-anchors to the newest one. At 24
    #: fps this is ~0.25 s of lag: long enough that a normal catch-up still plays the timeline, short enough that a source
    #: slower than realtime (a render in progress) still puts pictures on screen.
    MAX_LATE_STREAK = 6
    #: How far behind the media clock a frame may be before it is dropped, in frame intervals. Measured 2026-12-08 on
    #: the user's level-2 session: 200 painted frames against 40 dropped in 10 s, with the arrival spread between
    #: -58.6 and +57.4 ms and a median of -10.9 ms (the reader polls every 20 ms, so half a poll is a constant lag).
    #: A 1.5-frame tolerance (62 ms at 24 fps) sits INSIDE that spread, so it drops one frame in six for jitter the eye
    #: cannot see. Four intervals (167 ms) is outside the measured spread and still catches a real outage - and the
    #: catch-up below keeps a genuinely slow source from stalling the picture.
    LATE_TOLERANCE_FRAMES = 4.0
    #: Drops in a row after which the pane re-anchors on the newest frame (catches up to live). Small: three frames at
    #: 24 fps is 125 ms, the point where skipping has stopped buying anything and the picture is about to stall.
    CATCH_UP_STREAK = 3

    #: How long a PLAYING pane may see no new frame before it holds the last picture and stops. This replaced the old
    #: live-edge rule (``LIVE_EDGE_S``), which let the picture take the writer's pace near the produced edge - i.e. it
    #: played slower than realtime and chased the render (measured 2026-12-08). Half a second is longer than any poll gap of a
    #: healthy writer (the loop polls at ~33 ms) and shorter than a person's patience.
    EDGE_IDLE_S = 0.5

    def __init__(self, path: str, parent: QObject | None = None, *, interval_ms: int = 33,
                 paused: bool = True, clock=None, sleep=None, target_size=None,
                 pixel_format: str = "rgb24", color_space: str | None = None,
                 color_range: str | None = None, **reader_kwargs) -> None:
        super().__init__(parent)
        #: The picture format this player asks the reader for: `rgb24` (the default, the QImage path)
        #: or one of the planar formats (`yuv420p10le` preferred for a 10-bit file, `yuv420p` as the
        #: 8-bit fallback), which the pane uploads as three plane textures. OPT-IN: the queue pane and
        #: the source decoder stay rgb24, so nothing changes for them.
        if pixel_format not in FORMATS:
            raise ValueError(f"unknown frame format {pixel_format!r}, expected one of {FORMATS}")
        self._pixel_format = pixel_format
        self._color_space = color_space
        self._color_range = color_range
        #: Injected by tests; the thread itself uses the real clocks. Pacing by media time is the whole difference
        #: between "the preview plays at the renderer's production rate" and "at the file's own fps".
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        #: The pane's box: the reader converts each decoded frame to it instead of to the file's own (4K-class) size.
        self._target_size = None if target_size is None else (max(1, int(target_size[0])), max(1, int(target_size[1])))
        #: `(pts, wall)` the media clock is anchored to, or None before the first presented frame / after a seek.
        self._present_anchor: tuple[float, float] | None = None
        #: When a PLAYING pane last saw the file produce nothing, or None while frames are arriving.
        self._idle_since: float | None = None
        #: One source interval, learned from the reader once it opens; 24 fps until then.
        self._frame_interval = 1.0 / 24.0
        #: Frames skipped because they were already behind the media clock (evidence for the log, not a cost).
        self._dropped_late = 0
        #: Consecutive frames dropped by the lateness rule (see `_present`): reset by any emitted frame. DIAGNOSTIC
        #: ONLY - a run of drops does not stop the pane any more (2026-12-08): dropping keeps the timeline at 1x, and a
        #: stop belongs to the one honest condition, "the file has nothing new".
        self._late_streak = 0
        #: When a frame was last handed to the pane, and how many were: the stop line reports the age of the picture
        #: it froze on (see `_pause_at_edge`), which is what separates a starved source from a mis-accounted clock.
        self._last_present_wall: float | None = None
        self._presented = 0
        #: The last second's present cost and worst lateness, for the per-second line: a burst of frames delivered
        #: together shows up here as a rising `present_ms` and a `late_ms` peak, which is what a run of drops looks
        #: like from the outside. Kept as a rolling list, cleared by the second that reports it.
        self._present_ms_seen: list[float] = []
        self._late_ms_max = 0.0
        self._path = str(path)
        self._interval_ms = max(20, int(interval_ms))
        self._reader_kwargs = reader_kwargs
        self._reader: TailReader | None = None
        #: (seconds, attempt_past_edge): the flag is True when the ask may be ahead of what this reader
        #: has published (a held press, or a resume that jumps to the renderer's head).
        #: The seek slot is written by the GUI thread (`seek`) and taken by the loop's own thread. The take must be
        #: atomic with the clear: `ask, self._pending_seek = self._pending_seek, None` reads, then stores `None`, and a
        #: `seek()` landing between the two stores was silently lost - the tail kept its old position and the press
        #: timed out (audit 2026-11-27 §6.9). The lock makes "take what is there and leave nothing" one step.
        self._seek_lock = threading.Lock()
        self._pending_seek: tuple[float, bool] | None = None
        #: The last target asked for through `seek` (also read by the transport to avoid asking twice for the same
        #: resume: TailBridge.ensure seeks the render head, then _resume_tail_at_the_pane asks the same number).
        self._last_seek_target: float | None = None
        self._stop_requested = False
        #: A preview stands still until its transport is pressed (the user's default), so `paused` starts True: the
        #: loop still reads until the FIRST frame exists (an empty pane would be "paused on nothing"), then holds it.
        self._paused = bool(paused)
        self._present_anchor = None

    # -- what the user reads while the loop runs ----------------------------------------------------

    @property
    def path(self) -> str:
        return self._path

    @property
    def published_frames(self) -> int:
        reader = self._reader
        return int(reader.published_frames) if reader is not None else 0

    @property
    def produced_seconds(self) -> float:
        reader = self._reader
        return float(reader.produced_seconds) if reader is not None else 0.0

    @property
    def media_origin(self) -> float | None:
        """The file's own first timestamp (see `TailReader.media_origin`)."""
        reader = self._reader
        return reader.media_origin if reader is not None else None

    def seek(self, seconds: float, *, attempt_past_edge: bool = False) -> None:
        """Ask the loop to reposition before its next poll; coalesces while a drag is in flight.

        `attempt_past_edge` says the ask is allowed to be ahead of what this reader published - a held press asks the
        renderer-side machinery for a frame, and resuming asks for the RENDERER's head, which the tail has not read yet.
        Without it the ask is clamped to the published edge, which is right for an implicit follow and wrong for both of
        those (measured live 2026-11-24: a resume aimed at 2.544 s landed on 0.334 s because the edge still said 0.1).
        """
        target = max(0.0, float(seconds))
        with self._seek_lock:
            self._pending_seek = (target, bool(attempt_past_edge))
            self._last_seek_target = target
        # A new position re-anchors the media clock: the next frame is due NOW, not where the old position was.
        # The loop clears it again when it APPLIES the seek (a frame from the old position may be in flight here).
        self._present_anchor = None

    @property
    def requested_target(self) -> float | None:
        """The newest position asked for through `seek` (content seconds), or None before any ask."""
        return getattr(self, "_last_seek_target", None)

    @property
    def paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> None:
        """Hold the picture (no polling at all) or let it follow the file again.

        While paused the loop does no I/O: the renderer keeps writing and the reader's position is untouched, so
        resuming reads the backlog and catches up at the per-poll frame rate. A pending seek still applies - a strip
        press while paused must show its target - and that poll is the only read a paused loop performs.
        """
        self._paused = bool(paused)
        # A pause ends the run the clock was measuring; the resume starts a fresh one (see `_present`).
        self._present_anchor = None

    def request_stop(self) -> None:
        """Ask the loop to end WITHOUT joining the thread (the GUI thread calls this from render start).

        The loop reads `_stop_requested` at every tick; teardown waits for it on its own path, so a render start never
        parks the GUI behind a pacing sleep or a slow poll.
        """
        self._stop_requested = True

    def stop_and_wait(self, timeout_ms: int = 3000) -> None:
        self.request_stop()
        self.wait(timeout_ms)

    # -- pacing --------------------------------------------------------------------------------------

    # Cross-thread contract: the DirectConnection in `run` puts `_present` on the reader's thread, while
    # `set_paused`/`seek` are called from the GUI. The pacing hop reads `_paused`, `_clock`, `_sleep`, its
    # media-clock fields and the reader's `_edge_pts`; the GUI writes `_paused` (a bool - one word under the
    # GIL, so no torn read) and `_pending_seek` (already under `_seek_lock`). No extra lock is needed.
    def _present(self, frame) -> None:
        """Hand the frame on at its MEDIA time, not as fast as the file grew.

        The reader polls every `interval_ms` and hands over whatever it found; with no pacing the picture advances at the
        renderer's production rate, so a 23.976 fps source plays at whatever fps the upscaler happens to run at (measured 2026-11-25: play did not follow the source frame rate). Here the media clock is anchored to the first presented
        frame and advances with wall time; a frame is held back until its pts is reached, and a frame that is already
        late is shown at once so the picture catches up instead of falling further behind.

        A bounding wait keeps a gap or a distant seek from parking the thread on a stale estimate.
        """
        if self._paused:
            # A held pane shows the ONE frame it has: no pacing and no dropping there, or a seek's target would be
            # skipped for being "late" against a clock that stopped (the anchor is reset by `set_paused`/`seek`).
            self._hand_on(frame)
            return
        _t_present = time.monotonic()
        pts = float(getattr(frame, "pts", 0.0) or 0.0)
        now = float(self._clock())
        # The media clock owns the timeline, always: a preview file is a video like any other, so it plays at its own
        # rate. The old live-edge branch took the WRITER's pace near the produced edge, which is the "it plays at some
        # other speed than the file's fps" behaviour that was reported and removed (2026-12-08). A render slower than
        # realtime now shows a couple of frames, freezes and stops (`_pause_at_edge`) instead of playing in slow
        # motion.
        anchor = self._present_anchor
        if anchor is None or pts < anchor[0]:
            anchor = (pts, now)
            self._present_anchor = anchor
        due = anchor[0] + (now - anchor[1])
        ahead = pts - due
        if ahead > self.MAX_PRESENT_WAIT_S:
            # A frame this far ahead of the media clock is not pacing jitter - it is a SEEK or a gap (a 4K tail seek
            # can land seconds ahead of the old anchor). Sleeping at all here charged MAX_PRESENT_WAIT_S per frame:
            # the 2026-12-19 session showed 9 frames at ~500 ms each (2 fps for 4.5 s) after Play jumped from 0.125 s
            # to 7.007 s while the anchor still pointed at 0.125 s. Re-anchor on the frame we have: it is due NOW.
            anchor = (pts, now)
            self._present_anchor = anchor
            due = pts
            ahead = 0.0
        if ahead > 0.0:
            self._sleep(min(ahead, self.MAX_PRESENT_WAIT_S))
        elif -ahead > self.LATE_TOLERANCE_FRAMES * self._frame_interval:
            # The decoder fell more than a frame behind the media clock (a 4K-class decode does): play the TIMELINE,
            # not every frame. Emitting this one would make the picture advance at the decode rate - the reported "play
            # runs at some other speed than the file's fps" (measured 2026-11-25). The next frame is closer to `due`.
            self._dropped_late += 1
            self._late_streak += 1
            self._late_ms_max = max(getattr(self, "_late_ms_max", 0.0), -ahead * 1000.0)
            if telemetry.level() >= 2:
                # WHY a frame is late, per frame: the aggregate line shows the drops, this one shows where the time
                # went. Only at level 2 - it is a row per frame.
                telemetry.event("tail frame", decision="drop", pts=f"{pts:.3f}", due=f"{due:.3f}",
                                late_ms=f"{-ahead * 1000.0:.1f}", streak=self._late_streak)
            # NO STOP HERE. A run of late frames is a burst of delivery, not the end of the media: the timeline keeps
            # advancing at 1x and the late frames are skipped, so the picture never plays in slow motion AND never
            # stops for a reason that is not "there is nothing to show". The one stop left is the idle branch above:
            # the file has produced nothing for `EDGE_IDLE_S`.
            #
            # BUT SKIPPING ALONE CAN RUN AWAY. Skipping does not move the anchor, so a pane that falls behind keeps
            # falling: measured 2026-12-08 (user's session 13:13), the playhead stuck at 9.635 while the reader decoded
            # every second and `late_ms` grew 116 -> 185 -> 358 ms, `present_ms=-` because NOTHING was presented any
            # more. The picture froze without a stop line, which reads as "it stops again" - and it does. So after a
            # short run of drops the pane CATCHES UP TO LIVE: it re-anchors the media clock on the frame it has and
            # presents THAT one. That is frame dropping, not slow motion - the timeline continues from the newest
            # picture instead of replaying a backlog - and it is bounded to one re-anchor per run.
            if self._late_streak >= self.CATCH_UP_STREAK:
                self._present_anchor = (pts, now)
                self._late_streak = 0
                self._hand_on(frame)
                self._note_present_cost(_t_present)
                return
            return
        self._late_streak = 0
        self._hand_on(frame)
        self._note_present_cost(_t_present)
        if telemetry.level() >= 2:
            telemetry.event("tail frame", decision="paint", pts=f"{pts:.3f}", due=f"{due:.3f}",
                            ahead_ms=f"{ahead * 1000.0:.1f}",
                            present_ms=f"{(time.monotonic() - _t_present) * 1000.0:.1f}")

    def _hand_on(self, frame) -> None:
        """Emit a frame and stamp it: the stop line reports the age of the picture it froze on."""
        self._last_present_wall = time.monotonic()
        self._presented = int(getattr(self, "_presented", 0)) + 1
        self.frame_ready.emit(frame)

    def _note_present_cost(self, started: float) -> None:
        """Record how long this frame took to reach the pane, for the per-second line."""
        seen = getattr(self, "_present_ms_seen", None)
        if seen is None:
            return
        seen.append((time.monotonic() - started) * 1000.0)
        if len(seen) > 240:                      # a second of 24 fps with room; the line clears it anyway
            del seen[:-240]

    def _pause_at_edge(self, reason: str) -> None:
        """Hold the last picture and stop: the transport is told so it can stop promising motion.

        Called from the loop thread; `reached_edge` is the queued hop to the GUI (the transport sets itself to
        paused), and `paused` is the thread's own state so the loop does no further I/O until Play is pressed again.
        """
        anchor = self._present_anchor
        age_ms = -1.0
        if self._last_present_wall is not None:
            age_ms = (time.monotonic() - self._last_present_wall) * 1000.0
        self._paused = True
        self._present_anchor = None
        self._idle_since = None
        # THE STOP IS THE ONE LINE A READER GETS, and both stop branches leave the loop before its per-second
        # telemetry (`run`), so the last `tail paused=...` row can be a second stale. Measured 2026-12-08 (research
        # cell, preview-log.txt:279407): a stop at a 4.7 % band said only WHY, and "the source could not keep the
        # rate" could not be told from "the pacer mis-accounted". `age_ms` is wall since the last frame handed on
        # (-1 = never), `dropped_late` the total since open, `late_streak` the run that fired this rule.
        telemetry.event("tail", paused_at_edge=reason, dropped_late=int(self._dropped_late),
                        age_ms=f"{age_ms:.1f}",
                        presented=int(self._presented),
                        anchor="-" if anchor is None else round(float(anchor[0]), 3),
                        edge=round(float(getattr(self._reader, "_edge_pts", 0.0) or 0.0), 3))
        self.reached_edge.emit()

    # -- the loop ------------------------------------------------------------------------------------

    def run(self) -> None:
        reader = TailReader(pixel_format=self._pixel_format, target_size=self._target_size,
                            color_space=self._color_space, color_range=self._color_range,
                            **self._reader_kwargs)
        interval_of = getattr(reader, "_interval", None)
        # `_present` PACES: it may sleep up to MAX_PRESENT_WAIT_S (0.5 s) per frame. `self` was built on the GUI
        # thread, so an AutoConnection queues this slot THERE even though the signal is emitted in the loop thread -
        # measured 2026-12-03: that 0.5 s sleep on the GUI froze the window during a preview render. Make the hop
        # explicit so pacing stays in the reader's thread; `self.frame_ready` (emitted from `_present`) is still
        # queued to the GUI, which only shows the picture.
        reader.frame_ready.connect(self._present, Qt.ConnectionType.DirectConnection)
        reader.error.connect(self.error)
        reader.seek_unavailable.connect(self.seek_unavailable)
        self._reader = reader
        opened = False
        #: One line per second of what the LOOP did - the tail had no number at all, so "play did nothing" could only be
        #: answered by reading the code. `frames` is what the reader emitted in that second, `edge` the newest PTS it has
        #: published, `size` the bytes the writer had grown to.
        produced_since = 0
        late_seen = 0
        reported_at = 0.0
        try:
            while not self._stop_requested:
                #: What the poll presented this cycle; 0 when the branch below did not reach one (held, unopened, a
                #: seek applied). The trailing sleep reads it, so it must exist on every path.
                produced = 0
                with self._seek_lock:
                    ask = self._pending_seek
                    self._pending_seek = None
                pending, ask_past_edge = ask if ask is not None else (None, False)
                if not opened:
                    # The container does not exist for the first moment of a render; the reader's own grace
                    # period turns "not yet a container" into a wait. This is done BEFORE the ask below: a
                    # position asked for at creation is applied by the open it precedes, not against a reader
                    # that has no path (see `TailReader.begin_at`).
                    opened = bool(reader.open(self._path))
                    if opened:
                        try:
                            self._frame_interval = float(reader._interval())
                        except Exception:
                            pass
                if pending is not None:
                    # The seek is being APPLIED here, after any frames the previous poll already moved through
                    # `_present` (whose DirectConnection runs on this thread and may have set the anchor AFTER the
                    # GUI cleared it in `seek`). Clear it here, in the thread that owns the clock, so the first
                    # frame from the new position anchors the media clock and is due immediately.
                    self._present_anchor = None
                    self._idle_since = None
                    # A reader that has opened a container keeps `seek`'s own edge rule - its origin is known even
                    # while the container is momentarily dropped by a refused press. One that never has can only
                    # REMEMBER the position for the open (`TailReader.begin_at`); calling `seek` there is exactly
                    # the drop that made a resume decode the file from 0.
                    if getattr(reader, "has_opened", True) or not callable(getattr(reader, "begin_at", None)):
                        # A held pane's press is capped to one frame (`poll(1)` below) so the picture and the
                        # marker land on the target, not past it.
                        reader.seek(pending, attempt_past_edge=self._paused or ask_past_edge)
                    elif opened:
                        # The file is here but nothing has been opened yet: the ask belongs to the open.
                        reader.begin_at(pending)
                    else:
                        # No file yet: keep the ask for the poll that opens it, unless a newer one replaced it.
                        with self._seek_lock:
                            if self._pending_seek is None:
                                self._pending_seek = (pending, ask_past_edge)
                elif self._paused and reader.published_frames > 0 \
                        and not bool(getattr(reader, "start_pending", False)):
                    # Held: no read, no decode, the pane keeps this frame. A seek above skips this branch exactly
                    # once, so its target becomes visible.
                    self.msleep(self._interval_ms)
                    continue
                if opened and not self._stop_requested:
                    #: A held pane owns ONE frame - a press's target or the position a resume starts on - so the
                    #: poll that applies the ask is capped. A playing pane keeps the normal per-poll rate.
                    held_seek = self._paused and (pending is not None
                                                  or bool(getattr(reader, "start_pending", False)))
                    produced = reader.poll(1 if held_seek else None) or 0
                    produced_since += int(produced or 0)
                    if produced:
                        self._idle_since = None
                    if not produced:
                        # The writer has nothing more right now. While PLAYING, hold the last picture and stop once
                        # the gap is longer than any healthy poll (`EDGE_IDLE_S`) - the "freeze and stop" rule.
                        if self._present_anchor is not None:
                            if self._idle_since is None:
                                self._idle_since = time.monotonic()
                            elif time.monotonic() - self._idle_since >= self.EDGE_IDLE_S:
                                self._pause_at_edge("the render has written nothing for "
                                                    f"{self.EDGE_IDLE_S:.1f}s")
                                continue
                        # The clock is NOT re-anchored on a stall any more: re-anchoring was what let a slow render
                        # become slow motion (the next frame is due "now" again). The stall is counted above and ends
                        # in `_pause_at_edge`; on Play `set_paused(False)` resets the anchor, so a resume starts at the
                        # held picture's own moment.
                now = time.monotonic()
                if now - reported_at >= 1.0:
                    reported_at = now
                    dropped = int(getattr(self, "_dropped_late", 0)) - late_seen
                    late_seen += dropped
                    anchor = getattr(self, "_present_anchor", None)
                    telemetry.event("tail", paused=int(self._paused), opened=int(bool(opened)),
                                    frames=produced_since, dropped_late=dropped,
                                    anchor=round(float(anchor[0]), 3) if anchor else "-",
                                    edge=round(float(getattr(reader, "_edge_pts", 0.0) or 0.0), 3),
                                    # A BYTE count, not pixel dimensions: `size` is reserved for `compare aspect`.
                                    bytes=int(getattr(reader, "_size", 0) or 0),
                                    # A BURST SHOWS HERE: frames delivered together make `present_ms` rise and
                                    # `late_ms` peak in the same second the drops happen. Without these two a run of
                                    # six drops can only be inferred from the aggregate (measured 2026-12-08).
                                    present_ms=_median_ms(getattr(self, "_present_ms_seen", [])),
                                    late_ms=round(float(getattr(self, "_late_ms_max", 0.0)), 1))
                    if isinstance(getattr(self, "_present_ms_seen", None), list):
                        self._present_ms_seen.clear()
                    self._late_ms_max = 0.0
                    produced_since = 0
                if not self._stop_requested:
                    # SLEEP ONLY WHEN THE POLL HAD NOTHING TO PRESENT. A poll that presented a frame has already spent
                    # wall time pacing it, and adding the idle interval on top is a fixed 20 ms of lateness per cycle -
                    # measured 2026-12-08 on the user's level-2 session: `ahead_ms` sat at a median of -10.9 ms (half a
                    # poll) with a spread of -58.6..+57.4, and 40 of 240 frames crossed the drop threshold. An idle or
                    # held poll still sleeps, so a stopped file costs nothing and a held pane keeps its frame.
                    if not produced or self._paused:
                        self.msleep(self._interval_ms)
        finally:
            try:
                reader.close()
            finally:
                self._reader = None
