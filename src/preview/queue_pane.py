"""The Render Queue tab's pane: one owner of the surface while its tab is current (plan P5b-1).

This is a MOVE out of `ProcessTab`, not a rewrite. The queue's fields and the methods that decide what the pane
shows live here; the page keeps a thin `self._queue` and delegates the old `_queue_*` names to it. Every decision,
signal, decoder and pane call is the same one the page made before the move - only `self` changed: it is now this
controller, and page-level work goes through `self._host`.

The host is passed in `__init__` (this module never imports `ProcessTab`, so there is no import cycle). Its public
surface is six methods:

    pause()                                  hold the transport (once per tab switch)
    show_picture(source, moment, image)       hand a picture (INPUT or RESULT) to the pane
    open_playback(path, position)             re-open the render's finished file on a hand-back
    close_playback()                          close the finished-file publisher
    pane_box()                               the pane's device box (the decoder's cap)
    source_name()                            the compare source this pane names

The rest of the host calls below are thin wrappers over operations that already lived on the page (shadow events,
strip wiring, transport sync, the sink's clear, the compare's own decoder, etc). They are named, method-only calls:
the controller never reads or writes a page *field*. Its own state is the ten `_queue_pane_*` fields below plus the
per-picture "nothing to compare" marker.
"""

from __future__ import annotations

import os
import time

from PySide6.QtCore import QObject

from .diagnostics import log
from .paths import same_file
from .engine import OwnerNamed, Source
from .frame_key import next_instance_id
from .sink import QUEUE as QUEUE_SOURCE
from .transport import telemetry

__all__ = ["QueuePaneController"]


def _declared_origin(path: str | None, output: str | None) -> str:
    """The origin of the file a queue decoder is about to open, decided from the FILE, not defaulted by the sink.

    `job_paths` answers a job's OUTPUT only when the job is `done` and that file exists; `show_item` resolves the
    asked INPUT to that OUTPUT and records it in `_queue_pane_output`. So the resolved path IS the job's result iff
    it is that output (compared as `realpath`, like `shows_result`). Everything else - the item's own file, a
    stopped pass's INPUT, the source-preview read of an item - is an INPUT whose identity is the decoder instance.
    """
    shown = str(path or "")
    produced = str(output or "")
    if same_file(shown, produced):
        return "RESULT"
    return "INPUT"


class QueuePaneController(QObject):
    """The queue pane's state and behaviour. Construction-time host injection, no import of the page."""

    def __init__(self, host) -> None:
        super().__init__()
        self._host = host
        #: The selected queue file's path, the playhead remembered per path, and the one decoder that serves the
        #: queue tab. The pane has exactly one owner at a time - `render` or `queue-item` - and every switch hands it
        #: over (the comments on each field travel with the field from `ProcessTab`).
        self._queue_pane_path: str | None = None
        #: The selected JOB's own file, which is the compare's source of truth while the queue owns the pane.
        self._queue_pane_input: str | None = None
        #: That job's OUTPUT, while it is `done` and the file exists: the pane shows the job's RESULT.
        self._queue_pane_output: str | None = None
        self._queue_pane_positions: dict[str, float] = {}
        self._queue_pane_position = 0.0
        self._queue_pane_duration = 0.0
        self._queue_pane_decoder = None
        self._queue_pane_decoder_path: str | None = None
        #: The origin DECLARED by the one decoder that serves the queue tab, from the file it opened. INPUT is gated
        #: by identity alone; RESULT is gated by the epoch it was produced in. It travels with every frame this pane
        #: publishes, so the sink never has to default the queue source to RESULT (the killed-pass regression).
        self._queue_pane_origin: str = "INPUT"
        #: Whether the queue's selected item is the pane's picture right now. Raised by the item's own lifecycle
        #: (`show_item`/`on_row_changed` with a path) and dropped by `release_pane` when the remembered item leaves
        #: the queue - never by which settings tab happens to be open: the pane follows the queue's state, so a
        #: tab switch neither captures nor releases it (removed 2026-12-13: the tab-driven capture was the last
        # place where the same file painted differently depending on the visible tab).
        self._queue_pane_owns = False
        #: The queue picture for which "there is nothing to compare against yet" was logged, so one input asks once.
        self._queue_compare_no_result_for: str | None = None

    # -- the fields `inputs_of` reads, and the predicates the page asks --------------------------------

    def owns(self) -> bool:
        """Whether the selected queue item, not the render, is the picture on the pane right now.

        A property of the selection's lifetime, not of the visible tab: raised by `show_item`/`on_row_changed`,
        dropped by `release_pane` when the remembered item is no longer queued. `inputs()` reads it as the
        `queue_owns` fact the user table decides from.
        """
        return bool(getattr(self, "_queue_pane_owns", False))

    def current_path(self):
        """The path the pane actually opened - the per-path playhead key (the selection memory)."""
        return getattr(self, "_queue_pane_path", None)

    def reset_position(self) -> None:
        """The empty pane has no queue playhead and no queue timeline (the render's own playhead is untouched)."""
        self._queue_pane_position = 0.0
        # A field with nothing to show has no length either: the bar would otherwise keep the previous item's duration
        # over a placeholder (measured 2026-12-10, a cancelled row next to a finished one).
        self._queue_pane_duration = 0.0

    def inputs(self):
        """The five queue facts `inputs_of` reads: owns, path, input, output, decoder.

        OWNED here, never written on the host: one frozen read of each field means a selection landing between two
        reads cannot make the user decision from two different frames.
        """
        return (bool(self._queue_pane_owns), self._queue_pane_path, self._queue_pane_input,
                self._queue_pane_output, self._queue_pane_decoder)

    def playhead(self) -> float:
        """Where the QUEUE ITEM's picture stands, in ITS file's time - the playhead its bar must show."""
        shown_time = self._host.shown_time()
        if shown_time is not None:
            return max(0.0, float(shown_time))
        return max(0.0, float(getattr(self, "_queue_pane_position", 0.0) or 0.0))

    def job_paths(self, job) -> tuple[str, str]:
        """`(input, shown)` for a queue job: its OUTPUT when `done` and that file exists, else its INPUT.

        A STOPPED job - `cancelled`, or `failed`, which is what the transport's cross leaves behind - shows its INPUT:
        the whole clip, as it is, with no result beside it. It must never show the job's own OUTPUT, which for a stopped
        pass is a PARTIAL file: that fragment painted its produced prefix and the plate past it, so the pane disagreed
        with itself about where the clip ended (measured 2026-12-11). A stop is not a result - but the source is still
        the source, and a person must be able to look at the whole thing they queued. `job_paths` only ever answers the
        OUTPUT for a `done` job with a readable file, which is what keeps the fragment off the pane.
        """
        input_path = str(getattr(job, "inputFile", "") or "")
        output_path = str(getattr(job, "outputPath", "") or "")
        done = str(getattr(getattr(job, "state", None), "status", "") or "") == "done"
        if done and output_path:
            try:
                if os.path.isfile(output_path):
                    return input_path, output_path
            except OSError:
                pass
        return input_path, input_path

    def selection(self) -> str | None:
        """The item the queue tab may show: the remembered path, while the queue still HOLDS that file."""
        path = str(getattr(self, "_queue_pane_path", None) or "")
        if not path:
            return None
        if not self._host.facts().has_queue:
            # A tab wired by hand (no queue object) keeps the old answer - the memory is all it has.
            return path
        items = self._host.queue_jobs()
        for job in items:
            input_path, shown_path = self.job_paths(job)
            if path in (input_path, shown_path):
                self._queue_pane_input = input_path
                self._queue_pane_output = (shown_path or None) if shown_path != input_path else None
                return shown_path
        log(f"queue pane: the remembered selection {path!r} is no longer queued; the field stays EMPTY")
        return None

    # -- owning and handing back the pane ------------------------------------------------------------

    def _selection_alive(self) -> bool:
        """Whether the remembered item is still queued - a membership read, no files touched, nothing written.

        A host that cannot name its queue answers True: releasing the pane on a guess would drop a live item's
        picture for a failed read, and the next row change re-asks anyway.
        """
        remembered = str(getattr(self, "_queue_pane_input", None) or "")
        if not remembered:
            remembered = str(getattr(self, "_queue_pane_path", None) or "")
        if not remembered:
            return False
        try:
            items = self._host.queue_jobs()
        except Exception:
            return True
        return any(str(getattr(job, "inputFile", "") or "") == remembered
                   or str(getattr(job, "outputPath", "") or "") == remembered
                   for job in (items or ()))

    def release_pane(self) -> None:
        """The remembered item left the queue: stop its decoder and hand the pane back to the render owner.

        The hand-back's first frames must meet an engine that has already adopted the render owner, so the new
        user is named (the host's `name_owner`: the user table's answer, read after ownership dropped) BEFORE
        anything repaints - the same order the tab-era `TabChanged` kept. The position is remembered first, so
        re-adding or re-selecting the file lands where it stood. The pause stays: it is the hand-back's own hold
        (the render's picture comes back held, at ITS position), not a tab rule - and flag and decoders must
        agree on it.
        """
        self._host.pause()
        self._reset_press_for_job()
        self._remember_queue_position()
        self._queue_pane_owns = False
        self._host.name_owner()
        self._stop_queue_decoder()
        self.repaint_render_owner()
        self._host.sync_transport()

    def _reset_press_for_job(self) -> None:
        """Close the pane's open ticket because the JOB changed: a press cannot outlive it."""
        self._host.reset_press()

    def repaint_render_owner(self) -> None:
        """Hand the pane back to whoever followed the render, standing where IT stood.

        Four possible render owners, checked in the order the pane's painters are installed: the live tail (a
        preview), the finished-file decoder (after a preview job), the finished file the queue tab CLOSED to take an
        empty field, and the display feed (an export). The position is the render's own - never the queue item's.
        """
        facts = self._host.facts()
        tail = facts.live_tail
        # The render's own position is the moment the pane stood on when the queue tab covered it; the queue item
        # never writes it. Restoring THAT is what keeps a switch away from the queue from looking like a reload: the
        # render head / produced edge below are the fallbacks for a pane that has no moment yet, not the default.
        standing = max(0.0, float(getattr(facts, "preview_playhead", 0.0) or 0.0))
        if tail is not None:
            # Follow the live edge only when the pane has NO moment of its own. `standing <= 0` treated "the render
            # stands on frame 0" as "no moment yet" and seeked the pane forward to the produced edge on the way out of
            # the queue tab (measured 2026-12-09 from the user's log: `playhead 0.000s -> 4.963s`, leaving_queue=1).
            # A non-zero standing IS a moment (the old rule, and a host that does not report the flag at all keeps
            # it); the flag adds the case a number cannot express - the pane stood on frame 0 on purpose.
            trying_head = not (bool(getattr(facts, "pane_moment_known", False)) or standing > 0.0)
            target = self._host.render_head(tail) if trying_head else standing
            try:
                if target > 0.0:
                    tail.seek(target, attempt_past_edge=trying_head)
                tail.set_paused(True)
            except Exception as exc:
                log(f"queue pane: handing back to the tail failed ({exc})")
            return
        decoder = facts.preview_decoder
        if decoder is not None:
            try:
                decoder.pause()
                decoder.seek(standing)
            except Exception as exc:
                log(f"queue pane: handing back to the finished file failed ({exc})")
            return
        if facts.display_attached:
            clip = self._host.clip_duration()
            fraction = standing / clip if clip > 0.0 and standing > 0.0 else self._host.produced_fraction()
            if fraction <= 0.0 and clip > 0.0:
                fraction = min(1.0, max(0.0, float(facts.preview_playhead or 0.0) / clip))
            if self._host.request_seek(fraction):
                return
        # No render owner at all: nobody may paint a queue item outside the queue's ownership.
        self._host.clear_pane()

    # -- a row, an item and its decoder --------------------------------------------------------------

    def on_row_changed(self, row: int) -> None:
        """A queue row was selected (a click, or the list's own selection move): that file goes on the pane."""
        try:
            row = int(row)
        except (TypeError, ValueError):
            return
        items = self._host.queue_jobs()
        if row < 0:
            # `-1` is the list saying "nothing is current" (a rebuild, a removal, or the queue emptied). A rebuild
            # keeps the remembered item queued and the pane alone; a remembered item that LEFT the queue releases
            # the pane to the render owner - its picture must not outlive it. The remembered PATH is kept either
            # way: it is the selection memory, not the row.
            if self.owns() and not self._selection_alive():
                self.release_pane()
            return
        if not 0 <= row < len(items):
            return
        job = items[row]
        input_path, shown_path = self.job_paths(job)
        if not input_path:
            return
        # BOTH paths for the selected row: the job's input is the compare's source, the shown path is what the pane
        # opens. `_queue_pane_path` stays the path ACTUALLY opened - it is the per-path playhead key. Recording the
        # selection IS the capture now: ownership follows the item, not the open tab, so the pane shows it from
        # any settings page (and the user table's live-render exceptions still take it back while the job runs).
        self._queue_pane_input = input_path
        self._queue_pane_output = (shown_path or None) if shown_path != input_path else None
        self._queue_pane_path = shown_path
        self._queue_pane_owns = True
        self._host.wire_strip()
        self._host.show_item(input_path)
        self._host.follow_source()

    def show_item(self, path: str, position: float | None = None) -> None:
        """One decoder on the selected file, held at its remembered playhead.

        Re-entering the same path reuses the open decoder; a different file closes the previous one first, so exactly
        one queue decoder exists. Decoding happens at the PANE's box, not the file's own resolution.

        `path` may be a job's INPUT: a finished job is shown as its OUTPUT (the result the pane's compare is against),
        so the job is resolved here as well - `_on_queue_row_changed` and the hand-back both land on this funnel.

        `position` is the moment the caller KNOWS the pane stands on, used only when the resolved file has no
        remembered playhead. The finish hand-over passes it because its file is new to the pane (the output replaces
        the input); a selection passes nothing and the file opens where it stood before.
        """
        path = str(path or "")
        asked = path
        for job in self._host.queue_jobs():
            input_path, shown_path = self.job_paths(job)
            if path and path == input_path:
                self._queue_pane_input = input_path
                self._queue_pane_output = (shown_path or None) if shown_path != input_path else None
                path = shown_path
                break
        if not path:
            self._queue_pane_path = None
            self._reset_press_for_job()
            # The field is EMPTY now: the engine names it and refuses its pictures, so a decoder this call closes
            # cannot paint a frame it emitted before the close. Name it while the queue still owns the pane, then
            # drop the ownership: nothing is queued on the pane any more, so the render owners are free to take it.
            if self.owns():
                self._host.observe_owner(OwnerNamed(source=Source.QUEUE, queue_empty=True))
            self._queue_pane_owns = False
            self._stop_queue_decoder()
            self._host.clear_pane()
            return
        # The field has an ITEM: the queue owns the pane from here (ownership follows the item now, not a tab),
        # and says so BEFORE the first frame arrives. An empty field left `queue_empty` true, and filling it
        # changes no painter - the engine then refused every picture of an item the pane was showing (measured
        # 2026-12-10: the pane stayed empty until another row was chosen).
        self._queue_pane_owns = True
        self._host.wire_strip()
        self._host.observe_owner(OwnerNamed(source=Source.QUEUE, queue_empty=False))
        if path != getattr(self, "_queue_pane_path", None):
            # Another item on the pane is another job: a press that was open on the previous file cannot answer here.
            self._reset_press_for_job()
        self._queue_pane_path = path
        remembered = self._queue_pane_positions.get(path)
        explicit_position = position is not None
        if position is None:
            position = remembered
        landing = "asked" if remembered is None and position is not None else (
            "remembered" if remembered is not None else "zero")
        position = float(position or 0.0)
        # The instrument: which file was asked for, which file opens, and where. A finished job arrives as its INPUT
        # and resolves to its OUTPUT - a different path with no memory of its own - so the caller that KNOWS the moment
        # (the finish hand-over) states it instead of leaving the pane to open at 0 s, which reads as "at the end of
        # the render it seeks itself back to the start" (measured 2026-12-04).
        log(f"queue pane: show_item {path!r} asked={asked!r} remembered={remembered!r} "
            f"position={position:.3f}s ({landing})")
        previous_position = float(getattr(self, "_queue_pane_position", 0.0) or 0.0)
        opened_new = False
        if self._queue_pane_decoder is None or self._queue_pane_decoder_path != path:
            self._stop_queue_decoder()
            opened_new = True
            decoder = self._host.new_decoder()
            if decoder is None:
                self._host.clear_pane()
                return
            try:
                opened = decoder.open(path)
            except Exception as exc:
                opened = False
                log(f"queue pane: cannot open {path!r} ({exc})")
            if not opened:
                log(f"queue pane: cannot open {path!r}")
                self._shutdown_decoder(decoder)
                self._host.clear_pane()
                return
            self._queue_pane_decoder = decoder
            self._queue_pane_decoder_path = path
            # Declare the origin HERE, where the file is opened: the queue decoder knows which file it read, the sink
            # does not. `job_paths` set `_queue_pane_output` to the job's own OUTPUT only when that file exists and the
            # job is done - that is a RESULT. An item's own file, a stopped pass's INPUT and the source-preview read
            # are INPUTs. The declaration rides on the decoder and on every frame it emits (`on_frame` -> `show_still`).
            self._queue_pane_origin = _declared_origin(path, self._queue_pane_output)
            decoder.origin = self._queue_pane_origin
            # A different picture on the pane: the crop reason and the "nothing to compare" line are per picture, so
            # a new job gets its own honest line instead of inheriting the previous job's silence.
            self._host.forget_source_crop()
            self._queue_compare_no_result_for = None
            # Opening another file is a landing site, so the page mints one new RESULT generation here (the one
            # writer, `next_result_generation`). The decoder's own identity is separate: issued once at construction
            # and never changed. A decoder a later row replaced keeps its id, so its queued frames are refused by
            # INSTANCE, not by the generation that mints on every press (`producer-surface.md` §D, D1).
            self._host.mint_generation()
            decoder.instance_id = next_instance_id()
            # Plan P3d: the seek below publishes this decoder's own held picture; the engine admits that one open.
            self._host.observe_source_opened()
        decoder = self._queue_pane_decoder
        # A queue item is an INPUT picture: its epoch is meaningless. It is written as the pane's CURRENT generation
        # for the record only; the decoder's identity is its instance id, issued above at construction. Re-stamping
        # here (the 2026-12-12 hotfix) made a long-lived decoder's frames survive every mint only by borrowing the
        # RESULT fence - the split gives them an identity that does not need it.
        try:
            decoder.pause()
        except Exception as exc:
            log(f"queue pane: pause failed ({exc})")
        self._queue_pane_position = position
        # Already showing this file at this moment: do not seek again. A cancelled queue-owned pass reaches this
        # funnel three times in one finish (the two hand-over passes and the stop clear), each at the same position;
        # re-seeking the same moment cost a keyframe rewind per call and churned the picture the person was on
        # (measured 2026-12-19: `queue decoder rewind target=40.123 landed=40.123 exact=0` twice after Cancel).
        # Only a caller that STATES the moment (the finish hand-over / stop clear) can claim the pane is already there;
        # re-selecting a row passes no position and keeps re-asserting the remembered moment (pinned by
        # `test_clicking_a_row_loads_it_and_remembers_the_position`).
        already_there = (explicit_position and not opened_new
                         and abs(position - previous_position) <= 1e-3)
        if already_there:
            log(f"queue pane: show_item already at {position:.3f}s - no re-seek")
        else:
            try:
                # A paused seek publishes exactly one frame at the target and stays held: the remembered position is
                # shown, playback does not start by itself (the transport's own rule for this pane).
                decoder.seek(position)
            except Exception as exc:
                log(f"queue pane: seek to {position:.3f}s failed ({exc})")
        # The user changed with the field: re-assert the request byte for the item now on the pane.
        self._host.update_wanted()

    def new_decoder(self):
        """Build the queue decoder at the pane's box; `None` when this build has no `max_size` (an older decoder).

        CONTENT time, like the finished-file playback and the compare's own source decoder: a render's output
        container starts at the encoder's B-frame delay while its first frame is the SOURCE's first, so a decoder
        opened on the container's own PTS names every picture two frames late. It also makes the frame ORDINAL
        right, which is what the `.srcpts` sidecar is indexed by.
        """
        from .transport.decode import VideoDecoder
        from .transport.frames import PLANAR_FORMATS, choose_pixel_format, probe_stream_format

        # THE GPU QUEUE PATH (wave B2): a pane that takes a `PreviewFrame` (`set_frame`/`set_frame_planes` - the
        # shipped `VideoPreviewSurface`) prefers the stream's native 4:2:0 planes, exactly as the compare decoder does
        # (wave B1): 8-bit -> `yuv420p`, 10-bit -> `yuv420p10le`, uploaded without swscale, without rgb24 bytes and
        # without a CPU box downscale (`max_size=None`; the shader scales native planes). A 4:2:2/4:4:4 stream, an
        # unknown format or a raster `ImageLabel` pane stays on `rgb24` with the pane-box scale exactly as before.
        try:
            prefer_planar = bool(self._host.pane_prefers_planes())
        except AttributeError:
            prefer_planar = False      # an older host double predates the capability question: keep rgb24
        path = str(getattr(self, "_queue_pane_path", None) or "")
        stream_format = probe_stream_format(path) if (prefer_planar and path) else None
        pixel_format = choose_pixel_format(stream_format, prefer_planar=prefer_planar)
        planar = pixel_format in PLANAR_FORMATS
        max_size = None if planar else self._host.pane_box()

        #: The queue reader's decode budget. The codec pool is capped so decode never competes with inference
        #: (`VideoDecoder(codec_threads=2)`), but a PRESS is a short burst on a FINISHED file, and the walk from the
        #: keyframe is the whole latency: measured 2026-12-03 on a 2880x2160 HEVC output, a 59-frame walk takes
        #: 782 ms on two frame-threaded decoders, 528 on three and **504 on four** - the knee. Four is a burst, not a
        #: stream: the decoder spends its life paused on one held picture.
        decode_threads = 4
        try:
            decoder = VideoDecoder(pixel_format=pixel_format, max_size=max_size, content_time=True,
                                   codec_threads=decode_threads)
        except TypeError:              # a decoder without the cap: full resolution, still one painter
            decoder = VideoDecoder(pixel_format=pixel_format, content_time=True)
        # The queue decoder decodes AND packs the requested pixel format on the thread that pumps it (rgb24 on the
        # raster fallback; native YUV planes on the GPU path): a 1440x1080 10-bit HEVC RGB24 frame costs ~45 ms here.
        # Left on the GUI thread its `_advance()` burst (max_frames_per_tick=4) saturates the event loop, and the
        # pane paints only ~3 fps while ~20-24 frames/s are accepted (`frames=24 paints=3 int_ms~385`). Give it its
        # own QThread + FrameRelay (the same shape the compare source decoder uses) so only the cheap hand-over and
        # the paint run on the GUI thread.
        relay = None
        thread = None
        if callable(getattr(decoder, "moveToThread", None)):
            from PySide6.QtCore import QThread

            from .transport.relay import FrameRelay

            thread = QThread()
            decoder.moveToThread(thread)
            thread.start()
            relay = FrameRelay(
                lambda frame, decoder=decoder: self.on_frame(
                    frame, producer=decoder,
                    instance_id=getattr(decoder, "instance_id", None)),
                report_event="queue decoder",
            )
            decoder._rve_queue_thread = thread
            decoder._rve_queue_relay = relay
            decoder.frame_ready.connect(relay.deliver)
        else:
            # A decoder double in the test harness has no Qt affinity to move.
            decoder.frame_ready.connect(
                lambda frame, decoder=decoder: self.on_frame(
                    frame, producer=decoder,
                    instance_id=getattr(decoder, "instance_id", None)))
        decoder.opened.connect(self.on_decoder_opened)
        decoder.error.connect(lambda message: log(f"queue pane: {message}"))
        # The decoder's own census (`request`/`pump`/`walk`/`rewind`) at level 2. A queue-item press was measured at
        # 6049 ms with NOTHING in either file saying whether the pump ran, was busy, or never got the seek (owner,
        # 2026-12-03) - the same blind spot the preview's trace closed for the source decoder. The handler drops the
        # line below level 2, so level 1 pays nothing.
        def report(line: str) -> None:
            if telemetry.level() >= 2:
                telemetry.event("queue decoder", what=line)

        try:
            # A decoder DOUBLE (the harness) has no trace channel: the instrument is a bonus, never a requirement.
            if relay is not None:
                decoder.trace.connect(relay.report)
            else:
                decoder.trace.connect(report)
            decoder.set_trace(True)
        except AttributeError:
            pass
        return decoder

    def on_decoder_opened(self, duration: float, fps: float, frames_total: float) -> None:
        self._queue_pane_duration = float(duration) or 0.0

    def on_frame(self, frame, epoch=None, producer=None, instance_id=None) -> None:
        """One frame from the queue decoder, gated by its DECLARED origin (the same rule as `file_bridge._on_frame`).

        The queue decoder names the file it opened when it was created (`show_item`), and that origin rides on the
        frame into this arrival and on into the sink (`show_still`). An INPUT - the item's own file, a stopped pass,
        the source-preview read - is admitted by INSTANCE alone: its epoch is a record, never a fence (the 2026-12-12
        killed-pass hole, where a seek/sweep mint made a long-lived decoder's originals look stale forever). A RESULT
        - the job's own finished output - is fenced by the epoch it was produced in as well as by its instance.

        `frame_ready` is delivered queued, so a decoder closed by a release can deliver a frame it emitted before
        the close. That frame has no owner any more and is dropped: the hand-back is the rule, not the delivery order.
        `producer` is the DECODER INSTANCE that emitted the frame and `instance_id` its construction-time stamp.
        `producer=None` (an older caller, a double) has no identity to name, so it keeps the epoch check.
        """
        # The declaration belongs to the decoder that opened the file; the pane's own value is the fallback for a
        # caller that did not pass its producer (a one-shot still, an older double). Read before the guards so an
        # early drop still names who would have painted (W7).
        origin = getattr(producer, "origin", None) or getattr(self, "_queue_pane_origin", "INPUT")
        pane_epoch = self._epoch_now()
        path = str(getattr(self, "_queue_pane_path", None) or "-")

        def drop(why: str) -> None:
            telemetry.event("producer dropped", source=QUEUE_SOURCE, why=why, origin=origin,
                            path=path,
                            epoch="-" if instance_id is None else int(instance_id),
                            pane_epoch="-" if pane_epoch is None else int(pane_epoch))

        if not self._may_paint():
            drop("no-painter")          # the sink/page named no painter; a different fact from an empty frame
            return
        if frame is None:
            drop("no-frame")            # no picture arrived: no FrameArrived for the shadow either
            return

        if producer is not None:
            if producer is not self._queue_pane_decoder:
                drop("instance")
                return
            if origin == "RESULT" and not self._epoch_is_current(epoch):
                # A RESULT's producing epoch is its fence; an INPUT's is written for the record only.
                drop("epoch")
                return
        elif not self._epoch_is_current(epoch):
            # The legacy no-producer caller has no instance to name; the result generation is its only identity.
            drop("epoch")
            return
        # A target a newer press already replaced still finishes its decode on the worker and delivers its frame
        # here. It may paint PROGRESSIVELY (the picture updates as each ~50-250 ms step lands, while the bar's thumb
        # stays on the requested target), but a frame behind the picture already shown or past the target must not
        # drag the pane backwards (measured 2026-12-19: rapid arrow seeks bounced back).
        try:
            session = self._host._preview_session_existing()
        except AttributeError:
            session = None
        stale = getattr(session, "picture_stale", None)
        if callable(stale) and stale(getattr(frame, "pts", None), route="queue"):
            drop("stale-frame")
            return
        from .transport.frames import SAMPLE_BYTES, PLANAR_FORMATS, plane_sizes

        frame_format = str(getattr(frame, "format", "") or "")
        planar_planes = getattr(frame, "planes", None)
        planar = frame_format in PLANAR_FORMATS and planar_planes is not None
        path_started = time.perf_counter()
        image = None
        if not planar:
            from PySide6.QtGui import QImage

            # ONE copy, not two: `bytes()` already owns a private buffer, so the QImage is built over it and only the
            # CROP (or the whole frame when there is no crop) is copied. The planar branch above never reaches here:
            # a planar queue frame has no QImage spelling and uploads its planes directly (`set_frame_planes`).
            raw = bytes(frame.buffer)
            image = QImage(raw, frame.width, frame.height, frame.stride, QImage.Format.Format_RGB888)
        # The ORIGIN travels with the picture: the frame carries it for anyone who reads the arrival, and the
        # picture handed to the host's funnel carries it into the sink, which must not default the queue source.
        # An INPUT's epoch is the pane's CURRENT generation for the RECORD only - the instance gate above is its
        # identity.
        try:
            setattr(frame, "origin", origin)
        except Exception:
            pass                        # a frozen/slotted frame double has no writable stamp; the gate still ran
        moment = getattr(frame, "pts", None)
        stamp = epoch if pane_epoch is None else int(pane_epoch)
        # A frame heading BACKWARD (a Left hold, or a target older than the picture already shown) is legitimately
        # older than the picture on screen. Both the engine's admission (`_not_passed`) and the pane's own gate
        # (`may_paint`: older_than within ONE generation) reset their moment baseline only when the generation rises.
        # Minting a fresh generation for such a progressive frame is what lets the picture update step by step on a
        # backward scrub instead of refusing the target frame after the first intermediate step painted. Forward
        # steps keep the generation (their moments only grow).
        try:
            shown = self._host.shown_time()
        except Exception:
            shown = None
        if (moment is not None and shown is not None
                and float(moment) < float(shown) - 1e-3):
            try:
                stamp = int(self._host.mint_generation())
            except Exception:
                pass
        elapsed_ms = (time.perf_counter() - path_started) * 1000.0
        if planar:
            width, height = int(frame.width), int(frame.height)
            strides = getattr(frame, "strides", None)
            if not strides:
                sample = int(SAMPLE_BYTES.get(frame_format, 1))
                (luma_w, _luma_h), (chroma_w, _chroma_h) = plane_sizes(frame_format, width, height)
                strides = (luma_w * sample, chroma_w * sample, chroma_w * sample)
            self.show_still_planes(
                moment, planar_planes, strides, width, height,
                index=getattr(frame, "index", None), format=frame_format,
                color_space=getattr(frame, "color_space", None),
                color_range=getattr(frame, "color_range", None),
                gui_ms=elapsed_ms, epoch=stamp, origin=origin, instance_id=instance_id)
            return
        self.show_still(moment, image, index=getattr(frame, "index", None),
                        gui_ms=elapsed_ms, epoch=stamp, origin=origin, instance_id=instance_id)

    def reopen_at_current(self) -> None:
        """Re-open the item's decoder at the CURRENT box, held where it stands.

        `VideoDecoder(max_size=...)` is fixed when the decoder opens, and the pane's box now follows the view (a zoom
        asks for the file's own pixels - see `ProcessTab._pane_display_box`). Without this the zoom would keep decoding
        into the fitted box: the quad would grow over a texture that never did.
        """
        path = str(getattr(self, "_queue_pane_path", None) or "")
        if not path:
            telemetry.decision_line("handover refused", ("no-reopen-path",),
                                    why="no-path-to-reopen", source=QUEUE_SOURCE, path="-")
            return
        # The moment the queue picture stands on: the queue pane's own clock, or the pane's shown moment. The RENDER's
        # `preview_playhead` is only a fallback for a queue item fed by a live render before its own decoder exists:
        # for a finished item the queue decoder's position is the user's seek, and the render clock is stale at the
        # moment the render stood on. Measured 2026-12-26: after seeking a finished 2880x2160 item from 359.568 s to
        # 135.038 s, zooming out to Fit reopened the decoder at the render's old 359.568 s, painting that frame and
        # pulling the playhead/scrubber back (`scrub snapback asked_s=135.038 shown_s=359.568`).
        position = float(getattr(self, "_queue_pane_position", 0.0) or 0.0)
        try:
            shown = self._host.shown_time()
        except Exception:
            shown = None
        if shown is not None:
            position = float(shown)
        elif getattr(self, "_queue_pane_decoder", None) is None:
            # While the render feeds the pane the queue's own clock still reads 0.0; only then does the page's render
            # playhead name the moment on screen (measured 2026-12-10: reopen after a 1:1 press landed at 0.000 s over
            # a frame the pane was showing at 3.670 s).
            try:
                standing = float(getattr(self._host.facts(), "preview_playhead", 0.0) or 0.0)
            except Exception:
                standing = 0.0
            if standing > 0.0:
                position = standing
        self._stop_queue_decoder()
        self.show_item(path, position)

    def show_still(self, pts, image, *, index=None, gui_ms: float | None = None, epoch=None,
                   origin: str | None = None, instance_id: int | None = None) -> None:
        """Paint ONE picture through the queue pane's OWN bookkeeping - the decoder's frames and a one-shot still.

        A paused press is answered by `ffmpeg -ss` when the GOP is long (`src/preview/transport/fast_seek.py`), and that picture must
        land exactly where a decoded frame lands: the same frame gate, the same playhead, the same `FrameArrived` for
        the shadow, the same state push. The decoder is the caller for a walk; the page is the caller for the still.

        `origin` is the declaration made where the decoder opened its file. It is stamped on the PICTURE - the object
        handed to the host's one funnel - so it travels to the sink with the frame instead of being defaulted from the
        source name. The host's `show_picture` signature is unchanged: a host that does not read the stamp still gets
        the same three keyword numbers it always did.
        """
        if not self._may_paint():
            return
        origin = origin or getattr(self, "_queue_pane_origin", "INPUT")
        try:
            setattr(image, "origin", origin)
            # The producing INSTANCE travels with the picture too: `instance=None` in the frame verdict was the log
            # saying the sink had no identity to compare (measured 2026-12-13).
            setattr(image, "instance_id", instance_id)
        except Exception:
            pass                        # a picture double that cannot carry a stamp keeps the pane's declaration
        self._host.show_picture(QUEUE_SOURCE, pts, image, index=index, gui_ms=gui_ms, epoch=epoch)
        self._finish_still(pts, index)

    def show_still_planes(self, pts, planes, strides, width, height, *, index=None,
                          format: str = "yuv420p10le", color_space=None, color_range=None,
                          gui_ms: float | None = None, epoch=None, origin: str | None = None,
                          instance_id: int | None = None) -> None:
        """Paint ONE planar picture through the queue pane's OWN bookkeeping (the `show_still` planes twin).

        No QImage and no RGBA conversion happen on the GUI thread: the three YUV planes reach the host's planes
        funnel and the pane's `set_frame_planes`, with the SAME origin/instance/epoch stamps, playhead update,
        `FrameArrived`/painted observation and state push as a QImage picture. The one-shot still (`show_still`) and
        the raster `rgb24` route stay QImage paths.
        """
        if not self._may_paint():
            return
        origin = origin or getattr(self, "_queue_pane_origin", "INPUT")
        planes = tuple(planes)
        strides = tuple(int(stride) for stride in strides)
        try:
            shower = self._host.show_picture_planes
        except AttributeError:
            shower = None              # an older host double: hand it a descriptor through its `show_picture`
        if callable(shower):
            shower(QUEUE_SOURCE, pts, planes, strides, int(width), int(height),
                   index=index, gui_ms=gui_ms, epoch=epoch,
                   origin=origin, instance_id=instance_id, format=str(format or "yuv420p10le"),
                   color_space=color_space, color_range=color_range)
        else:
            from types import SimpleNamespace

            picture = SimpleNamespace(
                format=str(format or "yuv420p10le"), width=int(width), height=int(height),
                planes=planes, strides=strides, pts=pts, index=index,
                color_space=color_space, color_range=color_range,
                origin=origin, instance_id=instance_id)
            self.show_still(pts, picture, index=index, gui_ms=gui_ms, epoch=epoch,
                            origin=origin, instance_id=instance_id)
            return
        self._finish_still(pts, index)

    def _finish_still(self, pts, index) -> None:
        """The queue bookkeeping every painted picture shares (`show_still` and its planes twin)."""
        moment = float(pts or 0.0)
        self._queue_pane_position = moment
        path = getattr(self, "_queue_pane_path", None)
        if path:
            self._queue_pane_positions[path] = moment
        # A press on the queue item is answered by the picture its painter publishes: the session closes the ticket
        # on it, the same closure the tail and the finished file use (plan P4).
        self._host.observe_painted(moment, index)
        # The queue's numbers reach the bar through the SNAPSHOT: the pane's hidden strip is fed from that same
        # snapshot inside the host's state push, so no queue-specific `set_progress` overwrites the next user's.
        self._host.push_state()

    def _epoch_now(self) -> int | None:
        """The page's current result epoch, or `None` when this host cannot name one (a hand-built double)."""
        try:
            return int(self._host.generation())
        except AttributeError:
            return None
        except (TypeError, ValueError):
            return None

    def _epoch_is_current(self, epoch) -> bool:
        """Whether a picture stamped `epoch` belongs to the pane's epoch NOW (a page that cannot say keeps the old rule)."""
        if epoch is None:
            return True
        current = self._epoch_now()
        return True if current is None else int(epoch) == current

    def _may_paint(self) -> bool:
        """Whether a picture arriving now still has a painter: the sink's answer when it exists, else ownership."""
        facts = self._host.facts()
        if facts.has_sink:
            return bool(self._host.sink_accepts(QUEUE_SOURCE))
        return self.owns()

    def _remember_queue_position(self) -> None:
        path = getattr(self, "_queue_pane_path", None)
        if path:
            self._queue_pane_positions[path] = float(getattr(self, "_queue_pane_position", 0.0) or 0.0)

    def _remembered_position(self, path) -> float | None:
        """The playhead this item will be re-opened at: the same dictionary entry `show_item` will read (B.10).

        `selection()` answers the SHOWN path (a finished job resolves to its output), which is the key both this read
        and `show_item`'s own lookup use, so the engine's ask and the decoder's seek cannot name different moments.
        `None` is "this item has no remembered playhead": the pane opens it at zero, and the engine's ask keeps the
        historical fallback.
        """
        if not path:
            return None
        remembered = self._queue_pane_positions.get(str(path))
        if remembered is None:
            return None
        return max(0.0, float(remembered))

    def _shutdown_decoder(self, decoder) -> None:
        """Stop a queue decoder's worker loop and close it safely.

        Close on the decoder's own event loop FIRST, then quit and join that loop: the reverse order (`quit()` before
        `close()`) left `VideoDecoder.close()` waiting on an event loop already told to exit whenever the pump took
        longer than the join timeout - a GUI-thread deadlock (the preview decoder thread refactor, 2026-12-21).
        """
        if decoder is None:
            return
        thread = getattr(decoder, "_rve_queue_thread", None)
        relay = getattr(decoder, "_rve_queue_relay", None)
        if relay is not None:
            try:
                decoder.frame_ready.disconnect(relay.deliver)
            except Exception:
                pass
            try:
                decoder.trace.disconnect(relay.report)
            except Exception:
                pass
        try:
            decoder.close()
        except Exception:
            pass
        if thread is not None:
            try:
                thread.quit()
            except Exception:
                pass
            try:
                thread.wait(2000)
            except Exception:
                pass
            try:
                decoder._rve_queue_thread = None
                decoder._rve_queue_relay = None
            except Exception:
                pass

    def _stop_queue_decoder(self) -> None:
        """Release the queue decoder: nothing decodes while the queue does not own the pane."""
        decoder = getattr(self, "_queue_pane_decoder", None)
        self._queue_pane_decoder = None
        self._queue_pane_decoder_path = None
        self._shutdown_decoder(decoder)

    def _follow_queue_source(self) -> None:
        """Point the compare's own decoder at THIS picture's source; reopen when another file was open."""
        if not self.owns():
            return
        wanted = self._host.source_name()
        if not wanted:
            return
        facts = self._host.facts()
        if facts.source_decoder is None:
            return
        if str(facts.source_decoder_path or "") == wanted:
            return
        self._host.stop_source_decoder()
        if self._host.compare_mode_active():
            self._host.open_source_decoder()

    # -- the compare's answer for this pane ---------------------------------------------------------

    def shows_result(self) -> bool:
        """Whether the pane's picture is a RESULT with a compare - the SINK is the source of truth."""
        facts = self._host.facts()
        if facts.has_sink:
            source = facts.sink_source
            if source == QUEUE_SOURCE:
                shown = str(getattr(self, "_queue_pane_path", None) or "")
                produced = str(getattr(self, "_queue_pane_output", None) or "")
                # ONE path identity: `owner_of` compares `realpath`s, and a raw string compare here answered
                # "not the result" for the same file reached through another spelling (2026-12-03 review).
                return same_file(shown, produced)
            if source in ("feed", "tail", "file", "poster"):
                return True
            return bool(facts.rendering)
        shown = str(getattr(self, "_queue_pane_path", None) or "")
        produced = str(getattr(self, "_queue_pane_output", None) or "")
        if bool(shown) and shown == produced:
            return True
        if not facts.rendering:
            return False
        source = str(facts.form_input or "")
        if not shown:
            return bool(source)
        return bool(self._host.item_is_the_job())
