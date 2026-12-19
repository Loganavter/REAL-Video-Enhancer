"""The two file-backed owners of the preview pane: one file still growing, one finished.

A MOVE out of ``ProcessTab`` (phase 5b-3). The live tail (``TailBridge``) follows the renderer's output while it is
still being written; the finished-file playback (``FileBridge``) reads a file that exists. The bodies are the page's
old ones, with only ``self`` changed: this object now owns the state, and the page work goes through ``self._host``.
Both bridges share the parts they need - one decoder following a file, a pane, a transport hold and one commit path -
in ``_FileFollower``.

What stays on the host is everything a bridge may not own: the display block, the queue, the job lifecycle, the
transport hold (``_preview_paused`` is only READ here), the progress policy and the frame admission gate. The page
keeps ``_on_preview_frame`` as the one entry that decides the producer's NAME from the signal connection and calls
``TailBridge.on_frame`` or ``FileBridge.on_frame``; the bridges do not export one generic frame slot, because the
name must travel with the picture and survive a hand-over (``test_preview_contracts`` row 7).

The host is injected in ``__init__``; this module never imports ``ProcessTab``. The six named host calls are
``pane()``, ``commit_planes(...)``, ``observe(source)``, ``wire_strip()``, ``produced_fraction()`` and ``paused()``.
The rest of the page work uses the page's existing names via ``getattr`` so the harness's hand-built tabs - which
carry the page's FIELDS but not always its methods - keep working, exactly as ``display_bridge`` does.
"""

from __future__ import annotations

import os
import time

from PySide6 import QtGui
from PySide6.QtCore import QObject
from PySide6.QtGui import QImage

from .diagnostics import log
from .engine import Source, SourceOpened, TailChanged
from .frame_key import next_instance_id
from .port import PreviewHostPort
from .session import Painted
from .shadow import MismatchView
from .sink import FILE, TAIL
from .transport import telemetry

__all__ = ["TailBridge", "FileBridge"]


class _FileFollower(QObject):
    """What a growing file and a finished one share: a decoder, a pane, a hold and the one commit path.

    ``host_backed`` is the harness seam: an unbound frame slot handed a plain tab that carries the page's fields has no
    bridge, and the rules then read and write THOSE fields instead of holding a second copy. The shipped page builds
    the normal mode in ``__init__``.
    """

    def __init__(self, host, *, host_backed: bool = False) -> None:
        super().__init__()
        self._host = host
        self._host_backed = bool(host_backed)

    # -- the six host accessors -----------------------------------------------------------------------

    def pane(self):
        """The widget the result is painted on; the page owns the handle."""
        getter = getattr(self._host, "pane", None)
        if callable(getter):
            return getter()
        return getattr(getattr(getattr(self._host, "page_handles", None), "proc", None), "previewLabel", None)

    def paused(self) -> bool:
        """Whether the transport holds a frame - read from the host, never written here."""
        getter = getattr(self._host, "paused", None)
        if callable(getter):
            return bool(getter())
        return bool(getattr(self._host, "_preview_paused", True))

    def position(self) -> float:
        """Where the picture stands, in seconds - the page's clock, which the frame itself sets."""
        return float(getattr(self._host, "_preview_playhead", 0.0) or 0.0)

    def wire_strip(self) -> None:
        """The strip's signals are wired once per pane, on the GUI thread."""
        getter = getattr(self._host, "wire_strip", None)
        if callable(getter):
            return getter()
        self._call("_wire_preview_strip")

    def produced_fraction(self) -> float:
        """How much of the file the renderer has produced - the page's progress fact, not this object's."""
        getter = getattr(self._host, "produced_fraction", None)
        if callable(getter):
            return float(getter() or 0.0)
        return float(self._call("_live_produced_fraction", default=0.0) or 0.0)

    def epoch_now(self) -> int | None:
        """The page's current result epoch, or `None` when this page cannot name one (a hand-built tab)."""
        value = self._call("generation", default=None)
        if value is None:
            value = self._field("_result_generation", None)
        try:
            return None if value is None else int(value)
        except (TypeError, ValueError):
            return None

    def epoch_is_current(self, epoch) -> bool:
        """Whether a RESULT picture stamped `epoch` is still the answer to the pane's last ask.

        This is the RESULT fence ONLY. An INPUT picture's epoch is meaningless - its identity is the instance that
        produced it, checked at the producer gate - so an INPUT frame is admitted here whatever number it carries.
        A page that cannot name an epoch keeps the historical behaviour: nothing is refused on identity alone.
        """
        if epoch is None:
            return True
        current = self.epoch_now()
        return True if current is None else int(epoch) == current

    def commit_planes(self, frame, source: str, gui_ms: float, *, pane=None, planes_frame=None, epoch=None) -> None:
        """Hand an admitted picture to the page's one painter (planes or QImage, whichever the producer sent).

        The page owns the pane API, its generation and the sink's commit; this is the one call into it. A hand-built
        tab has no host method, so the effective paint is done on its pane directly - the path the page's
        ``_pane_result``/``_pane_result_planes`` take for such a double.
        """
        commit = getattr(self._host, "commit_planes", None)
        if callable(commit):
            return commit(frame, source, gui_ms, pane=pane, planes_frame=planes_frame, epoch=epoch)
        if pane is None:
            pane = self.pane()
        if planes_frame is None:
            planes_frame = str(getattr(frame, "format", "") or "") in ("yuv420p10le", "yuv420p")
        generation = epoch if epoch is not None else int(getattr(self._host, "_result_generation", 0) or 0)
        if planes_frame:
            setter = getattr(pane, "set_frame_planes", None)
            if not callable(setter):
                return
            values = dict(index=getattr(frame, "index", None), pts=getattr(frame, "pts", None),
                          format=str(getattr(frame, "format", "") or ""),
                          color_space=getattr(frame, "color_space", None),
                          color_range=getattr(frame, "color_range", None), gui_ms=gui_ms,
                          result_generation=generation)
            try:
                setter(frame.planes, frame.strides, frame.width, frame.height, **values)
            except TypeError:      # a harness double from before the generation argument
                values.pop("result_generation")
                setter(frame.planes, frame.strides, frame.width, frame.height, **values)
            return
        image = QImage(bytes(frame.buffer), frame.width, frame.height, frame.stride,
                       QImage.Format.Format_RGB888).copy()
        setter = getattr(pane, "set_result", None)
        if callable(setter):
            from .source_register import ResultPicture
            setter(ResultPicture(moment=getattr(frame, "pts", None), picture=image, generation=generation))
            return
        legacy = getattr(pane, "set_frame", None)
        if callable(legacy):
            legacy(image, gui_ms=gui_ms, index=getattr(frame, "index", None),
                   media_time=getattr(frame, "pts", None), generation=generation)

    # -- the bridge's own fields, with the harness seam ------------------------------------------------

    def _field(self, name, default=None):
        if self._host_backed:
            return getattr(self._host, name, default)
        return getattr(self, name, default)

    def _set(self, name, value) -> None:
        if self._host_backed:
            setattr(self._host, name, value)
        else:
            setattr(self, name, value)

    def _host_set(self, name, value) -> None:
        """Write a fact the host owns (a page flag, never a bridge field)."""
        setattr(self._host, name, value)

    def _call(self, name, *args, default=None, **kwargs):
        method = getattr(self._host, name, None)
        if callable(method):
            return method(*args, **kwargs)
        return default

    @staticmethod
    def _stamp(frame, producer) -> None:
        """Put the emitting instance's id on the picture itself, before the page converts it to a `FrameRef`.

        The page's one funnel carries the frame object through to `on_frame`, so this is the identity that survives a
        queued delivery: a frame the REPLACED tail/decoder emitted keeps its own id and is refused here, while the
        successor's frame carries the id of the instance that is now the pane's.
        """
        try:
            setattr(frame, "instance_id", getattr(producer, "instance_id", None))
        except Exception:
            pass                      # a frozen or slotted frame double has no stamp; the epoch fence still applies

    # -- the post-gate half of `_on_preview_frame`, moved verbatim --------------------------------------

    def _on_frame(self, frame, source: str, epoch=None, origin: str = "RESULT", instance_id=None,
                  current_instance=None) -> None:
        """The arrival after the page's admission gate: the moment, the paint, the playhead and the pair.

        `epoch` is the generation this RESULT was produced in; it is a fence for RESULTS only. An INPUT picture (a
        file a person opened) is admitted whatever the generation has climbed to - its identity is the instance
        that produced it. `instance_id` is the emitting instance's construction-time stamp; a frame from an instance
        the page has already replaced is refused by identity before it can paint or move the playhead. The refusal
        line prints that id in place of the epoch so the two numbers can no longer be confused (`producer-surface.md`).
        """
        if instance_id is not None and current_instance is not None and int(instance_id) != int(current_instance):
            telemetry.event("producer dropped", source=source, why="instance", origin=origin,
                            epoch=int(instance_id),
                            pane_epoch="-" if self.epoch_now() is None else int(self.epoch_now()))
            return
        if origin == "RESULT" and not self.epoch_is_current(epoch):
            telemetry.event("producer dropped", source=source, why="epoch", origin=origin,
                            epoch="-" if instance_id is None else int(instance_id),
                            pane_epoch="-" if self.epoch_now() is None else int(self.epoch_now()))
            return
        # A decoder target a newer press already replaced still emits its frame: it may paint PROGRESSIVELY toward
        # the open press's target (the picture updates while the thumb stays on the request), but a frame behind the
        # picture already shown or past the target must not drag the pane backwards ("debounce back", owner
        # 2026-12-19).
        session_of = getattr(self._host, "_press_session", None)
        session = session_of() if callable(session_of) else None
        press_route = "tail" if source == TAIL else "decoder"
        stale = getattr(session, "picture_stale", None)
        if callable(stale) and stale(getattr(frame, "pts", None), route=press_route):
            telemetry.event("producer dropped", source=source, why="stale-frame", origin=origin,
                            epoch="-" if instance_id is None else int(instance_id),
                            pane_epoch="-" if self.epoch_now() is None else int(self.epoch_now()))
            return
        path_started = time.perf_counter()
        pane = self.pane()
        planes_frame = str(getattr(frame, "format", "") or "") in ("yuv420p10le", "yuv420p")
        if hasattr(pane, "set_frame") or hasattr(pane, "set_result"):
            self.commit_planes(frame, source, (time.perf_counter() - path_started) * 1000.0,
                               pane=pane, planes_frame=planes_frame, epoch=epoch)
            # SHOWN is the PANE's accepted moment, not the producer's offered pts: restamping here used to move the
            # marker to a picture the page had refused. Read the pane back when it can name the moment and route the
            # write through the one setter; a bare harness pane falls back to the offered pts, as before.
            shown_reader = getattr(pane, "shown_time", None)
            shown = shown_reader() if callable(shown_reader) else None
            moment = float(shown) if shown is not None else float(getattr(frame, "pts", 0.0) or 0.0)
            PreviewHostPort(self._host).set_shown_moment(moment, why="shown")
            # ... and a painted frame IS a moment - frame 0 included. Without this the flag stayed False for a
            # preview render (only the feed path set it) and the queue tab's hand-back seeked the pane to the
            # produced edge on the way out (measured 2026-12-09: the user's log, `playhead 0.000s -> 4.963s`).
            self._host_set("_pane_moment_known", True)
            stats = getattr(self._host, "_pane_frame_stats", None)
            if stats is not None:
                stats["painted"] += 1
            # Both halves in one paint: the source frame for this moment is already decoded (the pool runs ahead).
            paint_pair = getattr(self._host, "_source_paint_pair", None)
            if callable(paint_pair):
                paint_pair()          # the pane's own time: the picture that has just been painted
            # The press is CLOSED by the session (plan P4), not here: `observe(Painted)` decides whether this picture
            # is the one that was asked for (two frames' slack) and calls the page's formatter for the user's landing
            # line. The page's `_seek_watch` timeout no longer decides anything - a press nothing answers is abandoned
            # by the session's deadline (`check_deadline`, called from the 100 ms tick), and a late frame then only
            # updates the picture. The frame's own index travels with the event - the tail numbers frames, so the
            # session can name the picture the same way the producer does.
            session_of = getattr(self._host, "_press_session", None)
            if callable(session_of):
                session_of().observe(Painted(media_time=float(getattr(frame, "pts", 0.0) or 0.0),
                                             index=getattr(frame, "index", None)))
            duration = float(getattr(self._host, "_preview_duration", 0.0) or 0.0)
            live_tail = getattr(self._host, "_live_tail", None)
            render = getattr(self._host, "renderProcess", None)
            poll = getattr(render, "poll", None)
            running = render is not None and callable(poll) and poll() is None
            if live_tail is not None or running:
                # Live: the TINTED BAND is what the RENDERER has produced (`currentFrame/max_value`; it is the played
                # blue at PRODUCED_ALPHA, not a second colour - see `PreviewTimeline`), and the playhead is where the
                # tail stands, which lags the edge after a seek, so the strip must show it. The duration is the
                # estimate the produced share implies; without it the strip would draw no playhead at all and a seek
                # would be invisible until the renderer caught up with the target.
                pane.set_progress(rendered=getattr(self._host, "currentFrame", 0),
                                  total=getattr(self._host, "max_value", 0),
                                  playhead=getattr(frame, "pts", None),
                                  duration=self._call("_live_duration_estimate", default=0.0))
            else:
                # Finished file: everything exists, so the strip is fully produced; the playhead is the only marker.
                pane.set_progress(rendered=duration, total=duration,
                                  playhead=getattr(frame, "pts", None), duration=duration)
        else:
            image = QImage(bytes(frame.buffer), frame.width, frame.height, frame.stride,
                           QImage.Format.Format_RGB888)
            pixmap = QtGui.QPixmap.fromImage(image)
            pane.setPixmap(self._call("getRoundedPixmap", pixmap, corner_radius=10, default=pixmap))
        # The frame names the playhead; the readout and the scrubber follow the picture, not a timer.
        self._call("_push_preview_state")


class TailBridge(_FileFollower):
    """The live preview: the renderer's still-growing output file, followed in its own thread.

    Owns ``_live_tail`` / ``_live_tail_path`` / ``_live_tail_wanted`` / ``_tail_origin_logged``. The request is made
    from the render's worker thread, which has no Qt event loop, so ``start`` only records it: ``ensure`` builds the
    loop on the GUI tick, once per job.
    """

    def start(self, path: str, *, reset_press: bool = True) -> None:
        """Ask for the live tail; the pane's own GUI tick creates it.

        This is the live preview: the renderer pays nothing for it (it writes the file anyway), the pane decodes what
        has been produced so far, and the strip's render head tracks the produced range.

        The call is a JOB change (or the user pressing Play, which supersedes a press as well): an open ticket from the
        previous picture is closed here, so ``_result_playhead`` can never answer with the old job's ``target_s``.
        A SEEK that starts the tail on its own press passes ``reset_press=False``: the press being served is the one
        that asked for the tail, and closing it here abandoned it as ``job-changed`` before its frame arrived
        (live 2026-12-14: `seek abandoned press=1 route=undecided reason=job-changed`, then `seek decide press=1
        route=tail` on the closed ticket).

        It is called from the render's worker (``threading.Thread``, ProcessTab.py:429) - a thread with no Qt event
        loop. A ``QTimer`` built here never fires, and a signal connected here is queued to a thread that never runs
        its queue: both mistakes were live at once (measured 2026-11-23: the pane showed the 640x360 thumbnail for a
        whole 12 s preview and a strip press during the render did nothing, while the seek wiring and the timer looked
        present in the code). So this only records the request; ``ensure`` runs on the GUI thread from
        ``updateProcessTab``, which is the pane's 100 ms clock.
        """
        if reset_press:
            self._call("_reset_press_for_job")
        self.stop()
        self._set("_live_tail_path", str(path))
        self._set("_live_tail_wanted", True)

    def ensure(self) -> None:
        """Build the tail and wire the strip - on the GUI thread, once per job (see ``start``)."""
        if not self._field("_live_tail_wanted", False) or self._field("_live_tail") is not None:
            return
        path = self._field("_live_tail_path")
        if not path:
            return
        from .transport.tail import LiveTailThread

        try:
            # The tail decodes at the FILE's native size, not the pane's fit box: a pane-box frame (500x374 for a
            # 1440x1080 output) made the 1:1 and 5x views upsample the pane-sized picture, which reads as a constant
            # smear even when the target/pan are exact (live finding 2026-12-14). The shader downsamples at fit and
            # samples the native picture at 1:1/5x; BlinkTable's canvas uploads 1:1 for the same reason.
            tail = LiveTailThread(path, paused=self.paused(), target_size=None,
                                  pixel_format="yuv420p10le")
            # The live tail is a RESULT: it follows the render's own output. Its INSTANCE id is issued here, where
            # the tail is born, and never changes. A frame a replaced tail emitted before the successor existed is
            # refused by the instance gate in `on_frame`, never by a generation that mints per press.
            tail.instance_id = next_instance_id()
            tail.frame_ready.connect(
                lambda frame, tail=tail: (self._stamp(frame, tail),
                                          self._call("_on_preview_frame", frame, source=TAIL,
                                                     epoch=self.epoch_now())))
            tail.error.connect(lambda message: log(f"preview tail: {message}"))
            # A press the file could not answer must be legible in log.txt: "it did nothing" and "it snapped to the
            # end of the upscale" are the same silence from the outside (user, 2026-11-24).
            tail.seek_unavailable.connect(lambda message: log(f"preview tail: {message}"))
            # The tail stops itself when the render has written nothing for a while (playback is 1x only, so a slow
            # render freezes the picture rather than playing in slow motion). The transport is the page's state, so it
            # has to hear about it or the bar would show a Play button over a stopped tail.
            tail.reached_edge.connect(lambda: self._call("_on_live_tail_edge"))
            # The strip's signals too: a press must seek the tail, and the LMB compare must decode the source at the
            # current playhead. Connected here (GUI thread) or the seek lands in a queue nobody drains.
            self.wire_strip()
            self._set("_live_tail", tail)
            self._set("_live_tail_wanted", False)
            # Plan P3d: the tail's first picture is a newly opened decoder's own frame - the one a held pane admits
            # without an ask. And the tail NAMES itself (wave W2, D2): a start can only name the block, because the
            # tail does not exist when the job starts.
            self._call("_shadow_observe", SourceOpened(Source.TAIL), MismatchView())
            self._call("_shadow_observe", TailChanged(available=True), MismatchView())
            # Playback continues where the picture stands - but only where FRAMES EXIST. A seek past the produced edge is
            # answered on demand by the renderer's display channel (it decodes one frame), which does NOT write that
            # frame to the output; the file therefore holds nothing after the edge, and a tail asked to start there
            # cannot read it and would play from the file's beginning (measured live 2026-11-25: seek to 9.384 s on a
            # render that had written 4.9 s, playback started at 1.1 s). So the start is clamped to the produced edge and
            # the log says both numbers: an honest "from here, because that is all there is".
            start = self.position()
            # The PANE is the authority on the picture it holds: a poster or first frame at 0.000 is a real moment
            # even though `_pane_moment_known` is not written by the poster commit (`_commit_result` calls the pane
            # directly). Without this read, Play at 0.000 while the render head was 7.256 s still logged
            # `resuming at the pane's position 7.256s (pane 0.000s, ...)`.
            shown_moment = None
            try:
                pane_widget = self.pane()
                shown_reader = getattr(pane_widget, "shown_time", None)
                has_picture = getattr(pane_widget, "has_frame", None)
                if callable(shown_reader) and (not callable(has_picture) or bool(has_picture())):
                    named = shown_reader()
                    if named is not None:
                        shown_moment = float(named)
            except Exception:
                shown_moment = None
            pane_known = shown_moment is not None or bool(getattr(self._host, "_pane_moment_known", False))
            if shown_moment is not None:
                start = shown_moment
            clip = float(self._call("_clip_duration", default=0.0) or 0.0)
            produced = self.produced_fraction()
            edge = produced * clip if clip > 0.0 and produced > 0.0 else 0.0
            if edge > 0.0 and start > edge:
                log(f"preview: playback starts at the render's edge {edge:.3f}s - {start:.3f}s is not written yet")
                start = edge
            if (not self.paused() and not pane_known and start <= 0.0 and edge > 0.0):
                # PLAY on a pane that has NO named moment yet (true unknown, not "frame 0"): the render head is the
                # only honest start. A pane standing on frame 0 HAS a moment (the pane's shown_time / the page's
                # `_pane_moment_known`) - jumping it to the render head is the "Play throws me into the tail"
                # behaviour the user reported on 2026-12-19; that pane plays from 0.000.
                start = edge
            if start > 0.0:
                try:
                    tail.seek(start, attempt_past_edge=True)
                except Exception:
                    pass
            tail.start()
            self._call("_sync_preview_transport")
        except Exception as exc:  # a preview that cannot follow must not take the render down
            self._set("_live_tail_wanted", False)
            # The engine heard "the tail exists" nowhere: it named the block at the start. Say the failure anyway,
            # so the two sides cannot drift if a tail is stopped and never rebuilt inside one job (D2).
            self._call("_shadow_observe", TailChanged(available=False), MismatchView())
            log(f"preview tail failed: {exc}")

    def stop(self) -> None:
        self._set("_live_tail_wanted", False)
        self._host_set("_playback_tail", False)
        self._set("_tail_origin_logged", False)
        tail = self._field("_live_tail")
        if tail is not None:
            try:
                tail.stop_and_wait()
            except Exception:
                pass
            self._set("_live_tail", None)
            # Whoever paints next is named by its own event (the hand-over's `JobFinished`, a start, a tab); what the
            # engine must not keep is a tail that is gone (D2). The stop also runs on the render's worker thread
            # (`end_painters`), where the shadow must not be written: the GUI-thread question is the page's.
            if bool(self._call("_on_gui_thread", default=True)):
                self._call("_shadow_observe", TailChanged(available=False), MismatchView())
        self._call("_sync_preview_transport")

    def on_frame(self, frame, epoch=None) -> None:
        """One frame from the loop: named TAIL here, so a queued frame keeps its NAME and its ORIGIN (RESULT)."""
        # A stopped tail has no owner: a frame it emitted before the stop arrives queued, and nobody paints it.
        # Name the tail that EMITTED the frame (its stamped instance id) and the reason, through the funnel's own
        # busy-drop policy: every queued frame is counted, one line prints per change (W7).
        tail = self._field("_live_tail")
        if tail is None:
            tail_id = getattr(frame, "instance_id", None)
            telemetry.event("producer dropped", source=TAIL, why="tail-stopped", origin="RESULT",
                            tail="-" if tail_id is None else int(tail_id),
                            epoch="-" if tail_id is None else int(tail_id),
                            pane_epoch="-" if self.epoch_now() is None else int(self.epoch_now()))
            return
        # The file's own clock, once: the writer's `make_zero` muxes a content-zero frame at the encoder's B-frame
        # delay, and the tail subtracts that origin from every name (measured 2026-11-25: 0.083 s, two frames).
        if not self._field("_tail_origin_logged", False):
            origin = getattr(self._field("_live_tail"), "media_origin", None)
            if origin is not None:
                self._set("_tail_origin_logged", True)
                named = float(getattr(frame, "pts", 0.0) or 0.0)
                log(f"preview: file timeline starts at {float(origin):.3f}s; picture names are CONTENT times "
                    f"(this one is {named:.3f}s = {named + float(origin):.3f}s in the file)")
        self._on_frame(frame, TAIL, epoch, origin="RESULT",
                       instance_id=getattr(frame, "instance_id", None),
                       current_instance=getattr(tail, "instance_id", None))


class FileBridge(_FileFollower):
    """The finished preview file: one decoder, opened HELD at the picture's position, into the same pane.

    Owns ``_preview_decoder`` / ``_preview_playback_path`` / ``_preview_duration``.
    """

    def _open_origin(self, path: str) -> str:
        """Declare this file's provenance once, at open: RESULT for the job's own output, INPUT otherwise.

        `use_cases.job.on_job_finished` raises a one-shot declaration before every hand-over; the path check covers
        a hand-back that re-opens the finished render file. A file a person opened is INPUT - its pictures are gated on
        identity alone and the result generation is written for the record only.
        """
        port = PreviewHostPort(self._host)
        declared = port.playback_origin()
        if str(declared or "").upper() == "RESULT":
            return "RESULT"
        options = port.render_options()
        output = str(getattr(options, "outputPath", "") or "")
        try:
            if output and os.path.realpath(output) == os.path.realpath(str(path)):
                return "RESULT"
        except OSError:
            pass
        return "INPUT"

    def start(self, path: str) -> None:
        """Play the finished preview file through our own decoder into the preview pane.

        Replaces the old ``QMediaPlayer`` stub, which handed a plain QWidget to ``setVideoOutput`` (no surface at all)
        and wired the scrollbar with two different time units - it could not have shown a frame.
        """
        from .transport.decode import VideoDecoder

        try:
            self.stop()
            origin = self._open_origin(str(path))
            # The STABLE file stamp: one decision at open, read on every frame. Distinct from the one-shot token the
            # port consumed above (`_preview_playback_token`), which existed only for this open.
            self._set("_preview_file_origin", origin)
            # A finished preview file is a new source: its frames are a new generation.
            self._call("_next_result_generation")
            # CONTENT time: this decoder reads the render's OWN output, whose container timeline starts at the
            # encoder's B-frame delay (0.083 s on the user's clip) while its first frame is the source's first.
            # Without this the pane's times, its strip and the LMB compare are all two frames late.
            # Native-size frames (the preview output), not the pane's fit box: a 500x374 frame made the 1:1 and 5x
            # views upsample the pane-sized picture, which reads as a constant smear even when the target and pan are
            # exact (live finding 2026-12-14). The fit view downsamples in the shader; 1:1/5x samples the native
            # picture. The 2880x2160 cost measured on 2026-11-25 (24.9 MB pack + 33 MB upload, ~9 fps) is the price
            # of the 1:1 contract; the decode tier is recorded in the device-pixel target plan.
            # One frame per tick: this decoder runs on the GUI thread, so a burst of due frames lands as several
            # `set_frame` calls before Qt paints ONCE - the pane then shows only the last of the burst and skips the
            # rest (measured: 96 frames delivered, 66 painted, every second picture lost). One per tick leaves the
            # event loop a paint between frames.
            decoder = VideoDecoder(pixel_format="yuv420p10le", content_time=True,
                                   max_size=None, max_frames_per_tick=1)
            decoder.frame_ready.connect(
                lambda frame, decoder=decoder: (self._stamp(frame, decoder),
                                                self._call("_on_preview_frame", frame, source=FILE,
                                                           epoch=self.epoch_now())))
            decoder.opened.connect(self.on_opened)
            decoder.error.connect(lambda message: log(f"preview decoder: {message}"))
            if not decoder.open(str(path)):
                # The hand-over had a path but no decoder could open it: name both, once per path. This is the
                # same `handover refused` vocabulary the other "nothing was handed over and why" guards use.
                telemetry.decision_line("handover refused", ("cannot-open", str(path)),
                                        why="cannot-open-file", source=FILE, path=str(path))
                log(f"preview decoder: cannot open {path}")
                return
            self._set("_preview_decoder", decoder)
            # The instance id is issued HERE, where the decoder is born, and never changes. It - not the result
            # generation - is this decoder's identity; a decoder a later playback replaced is refused by instance.
            decoder.instance_id = next_instance_id()
            # Plan P3d: this decoder publishes ITS OWN first picture (the seek/play below), and a held pane admits
            # that one - the engine buys exactly one frame for the open (`why=paused` in the 2026-12-03 session).
            self._call("_shadow_observe", SourceOpened(Source.FILE), MismatchView())
            # The file this playback plays.
            self._set("_preview_playback_path", str(path))
            self.wire_strip()
            if self.paused():
                # A paused preview stands at the POSITION a hand-over chose (the render's edge after a live tail),
                # not at 0: `seek` publishes exactly one frame and stays paused. A file opened without a hand-over
                # leaves the field unset, and the pane's current SHOWN moment is the honest fallback.
                position = PreviewHostPort(self._host).open_position()
                if position is None:
                    position = self.position()
                decoder.seek(max(0.0, float(position or 0.0)))
            else:
                decoder.play()
            self._call("_sync_preview_transport")
        except Exception as exc:  # a preview that cannot play must not take the render down
            log(f"preview playback failed: {exc}")

    def stop(self) -> None:
        self._call("_stop_source_decoder")
        decoder = self._field("_preview_decoder")
        # The file is forgotten with the decoder that played it: a path whose decoder is gone is a picture nobody
        # paints.
        self._set("_preview_playback_path", None)
        if decoder is not None:
            try:
                decoder.close()
            except Exception:
                pass
            self._set("_preview_decoder", None)

    def on_opened(self, duration: float, fps: float, frames_total: float) -> None:
        # A new file opened: the pane's previous pictures (and the compare's register) belong to the previous one.
        self._call("_next_result_generation")
        self._set("_preview_duration", float(duration) or 0.0)
        # The compare's decoder is opened HERE, in the quiet moment after a file opens, so the first switch to
        # side-by-side costs one seek instead of an open plus a seek (user, 2026-11-26: "в первый раз при переключении на
        # side by side - пролаг больше секунды").
        self._call("_warm_source_decoder")

    def on_frame(self, frame, epoch=None) -> None:
        """One frame from the finished-file decoder: named FILE, whatever a tail is doing at the same time."""
        decoder = self._field("_preview_decoder")
        if decoder is None:
            return
        self._on_frame(frame, FILE, epoch,
                       origin=str(self._field("_preview_file_origin", "RESULT") or "RESULT"),
                       instance_id=getattr(frame, "instance_id", None),
                       current_instance=getattr(decoder, "instance_id", None))
