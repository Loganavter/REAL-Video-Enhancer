"""The compare's owner: the source decoder, the register's books, and the one ask/answer pair.

Moved out of ``ProcessTab`` (phase 5b-5). The LMB flash and the standing fill were the same three questions asked from
two places - what moment is the pane showing, is a picture held for it, and what is still worth decoding - and every
fact behind them lived in a field three thousand lines from the body that moved it. One object now owns those facts:
the source decoder and its thread, the register both producers offer into, the ask's own record (when it went out,
which generation it belongs to, what the pane was showing), the fill's retry budget, and the press ticket the seek
routes and this ask share.

The bodies are the page's old ones with only ``self`` changed: ``self`` is this controller, and page work goes through
``self._host``. The order of every call inside ``ask``/``on_frame``/``sync``/``open_source_decoder`` is the page's order,
unchanged, and the comments moved with their code.

The host is injected in ``__init__``; this module never imports ``ProcessTab``, so there is no import cycle. Its declared
surface is six calls - ``pane()``, ``sink_source()``, ``shown_time()``, ``generation()``, ``paused()`` and
``observe(event)`` - plus the page methods the moved bodies already called, which keep their names
(``_compare_source_path``, ``_pane_display_box``, ``_queue_owns_pane``, ``_queue_pane_shows_result``,
``_log_queue_compare_no_result``, ``_source_crop_for_pane``, ``_log_source_crop_unknown``, ``_preview_playhead``,
``_compare_playhead``, ``_preview_session``, ``_on_preview_settled``). It may not touch the display block, the queue,
the tail/file followers or the job lifecycle: the poster rule, the pair's atomicity and the picture's admission belong
to the page's presenters, and ``sync()``/``paint_for()`` CALL them rather than restating them. ``sink_source()``,
``paused()`` and ``observe()`` are the seam's forward half: the moved bodies read those facts through ``supply``/
``present`` today, which ask the same page, so the three accessors are declared for the host this partition hands to.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QObject

from .diagnostics import log
from .port import PreviewHostPort
from .source_register import SourceRegister
from .use_cases import present, supply, transport

__all__ = ["CompareController", "COMPARE_LEAD_FRAMES", "COMPARE_POOL_FRAMES"]

#: How far AHEAD of the result's playhead the compare's source half is decoded, in frames. The point is HEADROOM, not
#: throughput: a source frame costs 12.5 ms to decode (measured on the 1440p HEVC source: 48 frames in 0.60 s, an 80 fps
#: ceiling against a 24 fps stream), so three frames ahead cost 37 ms once and 12.5 ms per 41.7 ms after that - ~30 % of
#: one core, and in exchange the frame the pane is about to show is already decoded when the result arrives, so both
#: halves change in ONE repaint (measured 2026-11-26).
#: How far ahead of the playhead the source half is kept, in frames.
#:
#: TWELVE, not one (measured 2026-11-27). A one-frame lead is not a buffer: the fill walks to `playhead + 1 frame`,
#: stands down because both ends are held, the playhead then advances past it and every paint is a CATCH-UP - the source
#: was delivered AFTER the result it belongs to in 300 of 300 painted moments of one window, and the walks grew to 58
#: frames (`step target=13.013 walked=58`). Twelve frames (half a second at 24 fps) absorb the tail's burst shape (the
#: largest paint-to-paint jump measured in that window was 0.333 s) and give the decoder a walk it finishes in ~150 ms
#: while the playhead advances 1.6 frames.
#:
#: A bigger lead is not free and was measured: three frames with the OLD ask rules walked past the pane's next moment
#: (`compare gap wanted=14.056`), because those rules asked at the LEAD EDGE instead of at the playhead. The buffer
#: only works with the current rule (the playhead is always part of an ask), which is why this is a pair of facts.
COMPARE_LEAD_FRAMES = 12

#: How many decoded source frames are kept. One second at 24 fps: a live tail's pictures are SPARSE (its lateness rule
#: skips frames, so consecutive ones can be six frames apart) and the pool is pruned to this window, so a six-frame jump
#: against a 0.25 s window emptied it on every skip and no pair ever closed (measured 2026-11-26). The frames are decoded
#: at the pane's box (1.5 MB), so a second of them is 36 MB - the cap is a memory budget, not a scheduling knob.
#: Raised to two seconds' worth WITH the twelve-frame lead: a pool smaller than the lead would evict the lead's own
#: head on every walk (the eviction rule protects the anchor, so the lead frames are the first to go).
COMPARE_POOL_FRAMES = 48


class CompareController(QObject):
    """The compare's state and behaviour. Construction-time host injection, no import of the page."""

    def __init__(self, host) -> None:
        super().__init__()
        self._host = host
        #: Every page fact this controller reads goes through the port (boundary wave, 2026-12-11), so the
        #: page's field names are spelled in one file instead of across the package.
        self._port = PreviewHostPort(host)
        #: THE compare's source half: both producers OFFER their pictures here, named by the moment they belong to, and
        #: `sync()` is the only thing that hands one to the pane. The register is the pool: bounded, and a lookup
        #: outside the tolerance answers None instead of a neighbour.
        self._source_register = SourceRegister(COMPARE_POOL_FRAMES)
        #: The file `_source_decoder` was opened on. A queue selection can change the pane's source while the compare
        #: mode stays on: the decoder then belongs to the previous file, and the register must not hand its pictures
        #: to the new picture (`open_source_decoder` closes it and opens the new one).
        self._source_decoder_path: str | None = None
        #: The decoder, its own thread and the relay that carries its frames onto the GUI thread. The decoder lives in
        #: that event loop (`decode.py` is written for "the caller moves it to a QThread"); the relay is what makes the
        #: callback run where widgets may be touched.
        self._source_decoder = None
        self._source_thread = None
        self._compare_relay = None
        #: The ask's own record: the moment asked for, WHEN it went out (the walk's deadline is measured from here) and
        #: the generation it belongs to - an arrival after a seek's mint answers the PREVIOUS ask, and stamping it with
        #: the tab's current generation made a picture of the previous moment answerable in the new one.
        self._compare_watch = None
        self._compare_watch_at = None
        self._compare_ask_generation = None
        #: The compare's own instrument (`_compare_fill_report` on the page prints it once a second): what was asked,
        #: and what came back. Created on the first ask or arrival, as a small dict the report resets.
        self._compare_fill_stats = None
        #: One ask in flight (its target and when it went out), the retry budget of the current target, the moment the
        #: budget was abandoned on, and the previous playhead (the fill's "is the playhead moving" question).
        self._source_fill_pending = None
        self._source_fill_tries = (None, 0)
        self._source_fill_gave_up = None
        self._source_fill_last = None
        #: True only while the fill's own ask runs: an ask from the tick is a span ask with a lead, and the pane's own
        #: signal is a point ask with none.
        self._compare_from_tick = False
        #: The press record: the session's ticket, and the page facts the display route settles it with. Written by the
        #: seek use case through the page's forwarding properties, cleared here when the job changed or the press was
        #: answered.
        self._press = None
        self._seek_watch = None
        self._seek_pressed_at = None
        self._seek_target_s = None
        self._seek_target_frame = None
        #: Why the last source open FAILED, as ``(reason, path)``; None when it succeeded. The preview log's
        #: `compare source ask failed` line reads it, because the open verdict and the source path used to live only in
        #: `log.txt` - which is why the user's failing session could not say whether the ask ever reached the decoder.
        self._source_open_failure = None
        #: The moments already reported as an ask that could not go out (the log's dedupe, not a decision: the fill
        #: retries a failing target up to `COMPARE_FILL_MAX_TRIES` times, and three identical lines measure the retry
        #: rate instead of the failure).
        self._ask_failure_seen = set()

    # -- the declared host surface --------------------------------------------------------------------

    def pane(self):
        """The widget the result is painted on; None when there is no pane to hold."""
        return self._host.pane()

    def shown_time(self):
        """The pane's own clock: the moment of the RESULT picture it paints, or None when it names none."""
        reader = getattr(self.pane(), "shown_time", None)
        if not callable(reader):
            return None
        try:
            return reader()
        except Exception:
            return None

    def generation(self) -> int:
        """The result generation both pictures must belong to - the job's token, read here, never minted here."""
        return int(self._host.generation())

    def paused(self) -> bool:
        """Whether the transport holds a frame (the fill's pause policy is the host's answer, not a second flag)."""
        return bool(self._host.paused())

    def sink_source(self):
        """The producer of the picture the sink last committed (`poster` is a fallback, not a frame's own original)."""
        return self._host.sink_source()

    def observe(self, event) -> None:
        """Hand one event to the page's shadow observers (they observe; they never perform)."""
        self._host.observe(event)

    # -- the declared surface: the ask, the arrival, the presentation, the press ---------------------

    def source_path(self) -> str:
        """THE file this pane's compare decodes - one answer for the decoder open and the supply's file guard."""
        return str(self._host._compare_source_path() or "")

    def ticket(self):
        """The press record the routes and this ask share, or None before the first press."""
        return self._press

    def sync(self, publication=None) -> bool:
        """Bring the pane's source half into step with the result half it is showing.

        `publication` is the display block's own original for the picture it just published (plan P4b),
        ``(pane, moment, picture, index)``: the pair then comes from THAT picture through
        ``present.paint_publication_pair`` - called, never re-implemented, because whether a pair is atomic and when the
        halves must be a GAP is the pane's rule and not this object's to decide. Without a publication the pane's own
        moment is answered from the register (``present.sync_compare_source``), which is the same rule for the standing
        fill, for the LMB flash and for the renderer's own source feed.

        Returns whether the publication owned the source half (a pair painted, or the gap that replaced one), False
        when the register path ran.
        """
        if publication is not None:
            pane, moment, picture, index = publication
            return bool(present.paint_publication_pair(self._host, pane, moment, picture, index=index))
        present.sync_compare_source(self._host)
        return False

    def paint_for(self, playhead: float | None = None) -> None:
        """One entry point for "the result was just painted; give it its other half". Logic: `present.paint_pair`."""
        present.paint_pair(self._host, playhead)

    def ask(self, seconds: float, *, span: bool = False, mode_entry: bool = False) -> None:
        """Decode ONE source frame at the playhead for the LMB compare (the input file, never the renderer).

        The image is what the platform's decoder produces from the input, which is the honest comparison: the
        renderer's own source buffer would need a second channel and would make the render pay for a preview-only
        action. It is then cropped to the box the render reported (`BORDERS`, parsed out of this job's output) - see
        `on_frame`.

        `mode_entry` says the pane's `originalRequested` came from ENTERING a compare mode (the toolbar or the `2`
        shortcut - both the same `SET_MODE`), not from its playhead moving. That distinction is the whole of a defect
        the user named as "то работает, то не работает": a compare-mode ask used to be discarded and delegated to the
        fill, which spends its three-ask budget in ~240 ms and stands down - so a switch onto a cold or failed source
        painted the retained result alone until a scrub minted a new generation, while the same switch onto a warm
        register paired instantly (user's log, 2026-12-02: `view mode=sbs`, one `compare fill asks=1 ... held=0`, then
        `asks=0` for 3 000 records). The delegation stays for PLAYBACK asks (it keeps one ask in flight and the fill's
        lead - a direct ask there overwrote the span and left the source permanently a frame behind); the gesture asks
        once, now, for the source of the pane's OWN moment.
        """
        gesture_ask = False
        if not self._compare_from_tick:
            pane_now = self.pane()
            mode_now = getattr(pane_now, "view_mode", None)
            comparing = False
            if callable(mode_now):
                try:
                    comparing = mode_now() != "single"
                except Exception:
                    comparing = False
            if comparing and mode_entry:
                # A MODE ENTRY IS A GESTURE FOR A PAIR: give the fill its own budget (the one a cold open spent is a
                # statement about the previous mode's attempt) and ask at the moment the pane is showing, here.
                supply.rearm_source_fill(self._host)
                self._host._sync_compare_source()
                moment = self.pane_moment(seconds)
                held = None
                register = self._source_register
                if register is not None:
                    try:
                        held = register.picture_for(moment, self.tolerance(), generation=self.generation())
                    except Exception:
                        held = None
                if held is not None:
                    # The register already answers this moment (the warm switch that always worked): `sync()` above
                    # presented it, and a second decode of the same picture would be waste, not insurance.
                    return
                seconds = moment
                # NOT the press's exactness: a press names a frame's own timestamp, while a mode entry names the
                # MOMENT THE PANE SHOWS - and on a live tail that grid is derived from the render's content times, a
                # fraction of a frame off the source's stored PTS. Exact there picks the next frame and the pane's
                # half-frame identity refuses it; the half-frame slack the fill's point asks use accepts the same
                # picture (the derivation of this rule is in `decode._seek_and_publish`).
                gesture_ask = True
            elif comparing:
                # PLAYBACK: the pane's clock moved (a compare mode). The register decides WHAT to show, and the fill
                # decides what still needs decoding. A direct ask here overwrote the fill's span (the decoder keeps
                # only the last request), which left the source permanently a frame behind - measured 2026-11-26: the
                # pane asked 14.139 / 14.181 / 14.223 while the lead's newest stayed at 0.292.
                self._host._sync_compare_source()
                self._host._source_fill(self._host._compare_playhead())
                return
        if self._host._queue_owns_pane():
            # The queue tab's picture is the JOB's result; its input beside itself would not be a comparison. A job
            # that has produced nothing yet has nothing to compare against, and this says so once instead of faking a
            # second picture (the old body refused EVERY queue ask for this reason, even with a finished result on
            # the pane - which threw away a correct source, the user's "почему ... только одно без сравнения").
            if not self._host._queue_pane_shows_result():
                self._host._log_queue_compare_no_result()
                return
        # The pane's own `originalRequested` (a compare mode's playhead moved) and the 100 ms tick both arrive here.
        # The one-decode-per-playhead marker is recorded when a frame ARRIVES (`on_frame`), not here: an ask
        # that never lands (the decoder still opening, a dropped request) used to leave the marker on the asked time, so
        # the tick saw "already asked for this playhead" and never retried - the half stayed empty for as long as the
        # pane was paused (measured 2026-11-26: `compare: asked for the source at 0.125s ... mode split` with no
        # "source frame" line after it, and no divider, because the divider is drawn only when the source exists).
        self._compare_watch = float(seconds)
        # WHEN the ask went out, and WHICH generation it belongs to. The watch is the ask's instrument: an arrival
        # BEHIND the asked moment is a walk frame (the compare's lead, published on the way to the target) and must not
        # close it, so the deadline needs a start (`transport.COMPARE_WATCH_DEADLINE_S`). The generation travels with
        # the ask because an arrival after a seek's `_next_result_generation` answers the PREVIOUS ask: stamping it with
        # the tab's current generation made a picture of the previous moment answerable in the new one, and the paused
        # pane then held the result alone (`pair hold half=result why=no-source`, user 2026-12-02).
        self._compare_watch_at = time.monotonic()
        self._compare_ask_generation = self.generation()
        # The compare's own instrument: what was asked, and (in `on_frame`) what came back. The user's
        # report was "a couple of frames after the right one" and neither number existed anywhere before this line.
        if not self._compare_from_tick:
            pane = self.pane()
            showing = "-"
            try:
                shown = pane.shown_time() if hasattr(pane, "shown_time") else None
                showing = "-" if shown is None else f"{float(shown):.3f}"
            except Exception:
                pass
            log(f"compare: asked for the source at {seconds:.3f}s (pane playhead "
                f"{self._port.playhead():.3f}s, showing {showing}s, "
                f"mode {getattr(pane, '_view_mode', '?')})")
        if self._source_decoder is None and not self.open_source_decoder():
            failure = self._source_open_failure or ("no-decoder", "")
            self._note_ask_failure(seconds, str(failure[0]), path=str(failure[1] or ""))
            return
        decoder = self._source_decoder
        try:
            # A step FORWARD from the latest picture the register holds is one decode (12.5 ms measured on this 1440p
            # source, an 80 fps ceiling); a jump pays a keyframe rewind (median 176 ms, p95 321). The compare asks once
            # per playhead step, and at the rewind price the pair ran at a quarter of real time with the halves arriving
            # apart (measured 2026-11-26). Forward motion is the
            # one case that can be cheap, so only it skips the seek; a scrub backwards still rewinds.
            # FORWARD OR REWIND IS THE DECODER'S ANSWER, not the register's. It used to be decided here from
            # `register.newest_moment()` - a fact about what the GUI has already OFFERED, which lags the decoder's own
            # read position by the queued-signal backlog. The result was that every ask looked "behind", took the
            # keyframe rewind, and published only the target's frame: measured 2026-11-27, `held` stayed at 1-3 while
            # the playhead ran two seconds ahead, `rewind` 12 times per window and every paint a `compare gap
            # why=tolerance nearest_moment=0.0`. `_step_and_publish` already falls back to the rewind when the target is
            # behind its read position, so `seek=False` states "cheap if you can" and lets the user of the read position
            # answer. `tail_s` is the compare's lead: a rewind to the lead edge still hands over the frame on screen.
            # EXACT only for a press: its target is a frame's own name, and "the frame before it" is the desync the
            # exactness rule was written for. The register's asks walk a live grid (the tail's content times are derived,
            # not the source's stored PTS), and a target a fraction of a frame off the grid made the walk miss, run to the
            # end of the source and disable the decoder for the rest of the session - measured 2026-11-26: `arrivals=57`
            # for two seconds, then `arrivals=0` while the asks kept coming. Half a frame of slack picks the same frame.
            # A mode ENTRY is the register's case, not the press's (`gesture_ask` above): it names the moment the pane
            # shows, which is a derived grid on a live tail.
            exact = not bool(self._compare_from_tick) and not gesture_ask
            # `tail_s` is the compare's LEAD, and it is the same for a point ask and a span ask: a rewind to the lead
            # edge still hands the frame on screen over (`decode._seek_and_publish` publishes every walked frame at or
            # after `target - tail_s`), which is pinned by `test_the_compare_decoder_is_really_opened_and_then_asked`.
            # That is also why an ask's FIRST arrival is the moment `target - lead` and not the answer: the walk starts
            # there on purpose. The instrument tells the two apart (`transport.on_original_frame`: only a frame at or
            # after the asked moment closes the ask), so the user's `6.048s for an ask of 6.548s` line was the walk's
            # start being read as a miss, not a decoder that answered half a second late (measured 2026-12-02).
            # A POINT ask (the LMB flash) names ONE frame: the target's own timestamp. Handing it the compare's LEAD
            # was the walk starting at `target - lead` (the user's `6.006s for an ask of 6.467s`, 11 frames early),
            # so the pane's moment gate refused the only arrival and the flash stayed empty (2026-12-03). The lead is
            # the CONTINUOUS fill's instrument (a span ask keeps the next pair's source decoded); it is not a bound on
            # what a single asked frame means.
            decoder.request_frame(max(0.0, float(seconds)), exact=exact,
                                  seek=False,
                                  span=bool(span),
                                  tail_s=(self.lead() if span else 0.0))
        except Exception as exc:
            log(f"original frame failed: {exc}")
            self._note_ask_failure(seconds, "request-failed",
                                   path=str(self._source_decoder_path or ""), detail=str(exc))

    def pane_moment(self, fallback: float | None = None) -> float:
        """The moment a pair must answer: the RESULT picture's own, then the page's one clock.

        The same answer `present.sync_compare_source` looks the register up with (`pane.shown_moment()`), so an ask
        made on a mode entry and the lookup that will present its answer name ONE moment. The pane names nothing before
        its first picture (a queue item, a compare opened on an empty pane), which is why the page's clock is the
        fallback - never the other order: a tab clock read first is how the supply was sent to 0.0 while the pane
        showed 0.167 (`harness/docs/CODE_PATTERNS.md` §4 "one clock: the pane's", measured 2026-11-27).
        """
        shown = self.shown_time()
        if shown is not None:
            return float(shown)
        named = self._port.compare_playhead()
        if named is not None:
            return named
        if fallback is not None:
            return float(fallback)
        return self._port.playhead()

    def _note_ask_failure(self, seconds: float, reason: str, *, path: str = "", detail: str = "") -> None:
        """Say in the PREVIEW log WHY an ask has no answer - one line, for the user's attached file.

        `present._note_ask` already names the register's side (`compare source ask ... answer=<moment>/decoder` or
        `answer=none`), but it cannot say whether the decoder was ever ASKED: the open verdict, its path and a request
        that raised live only in `log.txt`. The user's failing session (2026-12-02) could therefore not be decided
        between "the decoder never opened" and "it opened and answered late" - the recon's own kill condition. This
        line closes that hole at the exits themselves: `no-source-file` (the pane names no input), `cannot-open` (the
        container refused the file), `request-failed` (the decoder's slot raised after the open), `no-decoder` (the
        open answered False without naming a reason).

        Deduped by (reason, path, moment): the fill retries one target, and three identical lines would measure the
        retry rate rather than the failure. Failure to write telemetry is not worth masking the caller's own line.
        """
        key = (str(reason), str(path), round(float(seconds), 3))
        seen = self._ask_failure_seen
        if key in seen:
            return
        seen.add(key)
        if len(seen) > 256:
            seen.clear()
            seen.add(key)
        mode = None
        pane = self.pane()
        mode_of = getattr(pane, "view_mode", None)
        if callable(mode_of):
            try:
                mode = mode_of()
            except Exception:
                mode = None
        try:
            from .transport import telemetry

            telemetry.event("compare source ask failed",
                            wanted=f"{float(seconds):.3f}", answer="none", reason=str(reason),
                            path=str(path or "-"), mode=str(mode or "?"),
                            generation=int(self.generation()),
                            detail=(str(detail) or None))
        except Exception:
            pass

    # -- the compare's source half: decoded AHEAD of the playhead, shown in step ---------------------

    def fps(self) -> float:
        """The source's frame rate, with a usable fallback: the lead and the matching slack are measured in frames."""
        try:
            fps = float(self._source_decoder.fps) if self._source_decoder is not None else 0.0
        except Exception:
            fps = 0.0
        return fps if fps > 0.0 else 24.0

    def lead(self) -> float:
        """How far ahead of the playhead the source half is kept, in seconds (`COMPARE_LEAD_FRAMES`)."""
        return COMPARE_LEAD_FRAMES / self.fps()

    def tolerance(self) -> float:
        """Half the pane's own cadence: the largest distance that is still the same picture. Logic: `supply`."""
        return supply.source_tolerance(self._host)

    def source_fill(self, playhead: float) -> None:
        """One ask in flight, the lead, the pause policy, the arrival counter. Logic: `supply.source_fill`."""
        supply.source_fill(self._host, playhead)

    def note_arrival(self) -> None:
        """Count one decoder picture that came back.

        The fill line exists to tell "never asked" from "asked and never answered", so the counter must be written
        where a picture actually arrives. It was deleted in the compare-seam refactor while the line kept printing it,
        and every run then read as a frozen pool (`asks` climbing, `arrivals` a permanent 0) - including runs where the
        source half was painting correctly (user's log, 2026-11-27). A counter nobody writes is worse than none.
        """
        stats = self._compare_fill_stats
        if stats is None:
            stats = self._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": time.monotonic()}
        stats["arrivals"] = int(stats.get("arrivals", 0)) + 1

    def on_frame(self, frame) -> None:
        """The decoder's source frame: OFFER it to the register, never write the pane. Logic: `transport`."""
        transport.on_original_frame(self._host, frame)

    def warm_source_decoder(self) -> None:
        """Open the compare decoder before the mode needs it. Logic: `supply.warm_source_decoder`."""
        supply.warm_source_decoder(self._host)

    # -- the source decoder: its own thread, at the pane's box, in content time -----------------------

    def open_source_decoder(self) -> bool:
        """Open the compare's source decoder (own thread, pane-boxed, content time). True when one is ready.

        Factored out of `ask` so the FIRST switch to a compare mode does not pay for it: opening a
        1440p file costs a few hundred milliseconds on top of the first seek, which the user felt as "пролаг больше
        секунды" when switching to side by side (2026-11-26). `warm_source_decoder` opens it while the preview settles.

        The body must stay OUTSIDE the early-return guard. The first cut of this split left it indented under
        `return True`, so the method answered "ready" without ever creating a decoder: `_source_decoder` stayed None, the
        pool stayed empty and sbs/split painted the result half with nothing beside it (`compare fill asks=11
        arrivals=0`, live 2026-11-26).
        """
        if self._source_decoder is not None:
            # Already open - but on WHICH file? A queue selection change repoints the pane's source while the compare
            # mode stays on; a decoder still reading the previous job's input would offer ITS pictures for this
            # picture's moments. The wrong file is closed (its register too) and the right one opened below.
            wanted = self.source_path()
            if str(self._source_decoder_path or "") == wanted:
                return True
            self.stop_source_decoder()
        from PySide6.QtCore import QThread

        from .transport.frames import choose_pixel_format, probe_stream_format
        from .transport.relay import FrameRelay
        from .transport.decode import VideoDecoder

        path = self.source_path()
        # THE GPU SOURCE PATH (wave B1): a pane that accepts `PreviewFrame` planes (`set_frame`/`set_original`) prefers
        # the stream's native 4:2:0 planes - 8-bit -> `yuv420p`, 10-bit -> `yuv420p10le` - and uploads them without
        # swscale, without rgb24 bytes, and WITHOUT a CPU box downscale (the shader scales native planes). A 4:2:2/4:4:4
        # stream, an unknown format or a raster `ImageLabel` pane stays on `rgb24` with the pane-box scale, exactly as
        # before: never force a lossy chroma subsample just to reach the planar path.
        pane = self.pane()
        prefer_planar = callable(getattr(pane, "set_frame", None))
        stream_format = probe_stream_format(path) if (prefer_planar and path) else None
        pixel_format = choose_pixel_format(stream_format, prefer_planar=prefer_planar)
        planar = pixel_format in ("yuv420p", "yuv420p10le")
        box = self._host._pane_display_box()
        max_size = None if planar else box

        # ITS OWN THREAD, which `decode.py` is written for ("the caller moves it to a QThread") and nothing did:
        # on the GUI thread a 1440p source frame costs 12.5 ms of decode + a 6.2 MB pack, and the paint queue
        # waits behind it. Measured 2026-11-26: split playback ran at 0.20x wall with both decoders on the GUI
        # thread, while the same two decoders in their own event loops ran at 0.94x - the decode was never the
        # limit, the thread was. The lead below only has capacity once this decode is off the paint thread.
        # CONTENT time, like both of the pane's other painters (the tail subtracts the output's start, the
        # finished-file decoder does the same): the compare names its halves by timestamp and, before this, the
        # source's own file times sat a fraction of a frame off the tail's derived ones, so the pair gate saw
        # two moments for stretches and painted on its timeout (measured 2026-11-26: `pair_off` 1-9 of 15-22
        # paints during inference, while the halves were the same picture). The decoder seeks by adding the
        # origin back (`_rewind`), so an ask in content time still lands on the right frame.
        # Raster panes decode at the pane's box (no native planes to carry; the worker-side rgb24 conversion exists).
        # GPU panes request native planar planes (`max_size=None`): the renderer scales them in the shader, so nothing
        # is CPU-downscaled (LANCZOS) and then re-upscaled by the pane.
        decoder = VideoDecoder(pixel_format=pixel_format, max_size=max_size, content_time=True)
        thread = QThread()
        decoder.moveToThread(thread)
        thread.start()
        self._source_thread = thread
        # Through the relay, not straight into this controller: see `transport/relay.py` (the connection is made from the
        # decoder's own thread, and the page's widgets may only be touched on the GUI one).
        relay = FrameRelay(self.on_frame)
        self._compare_relay = relay
        decoder.frame_ready.connect(relay.deliver)
        decoder.trace.connect(relay.report)          # queued: the pump runs on the decoder's thread
        decoder.set_trace(True)                       # `report` drops the line when telemetry is below level 2
        decoder.error.connect(lambda message: log(f"source decoder: {message}"))
        if not path:
            self._source_open_failure = ("no-source-file", "")
            log("source decoder: this pane names no source file")
            self._close_failed_source_open(thread, decoder)
            return False
        if not decoder.open(str(path)):
            self._source_open_failure = ("cannot-open", str(path))
            log(f"source decoder: cannot open {path}")
            self._close_failed_source_open(thread, decoder)
            return False
        self._source_open_failure = None
        if planar:
            log(f"source decoder: opened {path} at native planes {pixel_format} (content time)")
        else:
            log(f"source decoder: opened {path} at box {int(box[0])}x{int(box[1])} fmt={pixel_format} (content time)")
        self._source_decoder = decoder
        self._source_decoder_path = str(path)
        return True

    def _close_failed_source_open(self, thread, decoder) -> None:
        """A failed source open must not leave its thread running or its decoder half-built.

        The thread is started BEFORE the file is opened (the decoder has to live in its own event loop for the walk to
        pump), so an unreadable path left a running `QThread` that nobody owns: a `QThread` destroyed while running is a
        hard abort, and every retry built another one. The fill's own budget made that visible - three failed opens at
        one moment and the compare stood down for the session (user's log 2026-12-02: `asks=0 arrivals=0 held=0`).
        """
        try:
            thread.quit()
            thread.wait(500)
        except Exception:
            pass                # a thread that will not stop is not worth masking the caller's log line with
        try:
            decoder.close()
        except Exception:
            pass                # a decoder that never opened has nothing to release
        try:
            self._source_thread = None
        except Exception:
            pass                # a harness double may not carry the field

    def request_stop_source_decoder(self) -> None:
        """Retire the source decoder WITHOUT waiting on its thread (render start / refresh non-blocking path).

        The GUI state (register, fill marker, path, decoder field) is settled at once, the decoder's signal path is
        disconnected here, and the blocking close/quit/join runs on a background daemon. The close is ordered BEFORE
        `quit()` there: `VideoDecoder.close()` hops onto the decoder's event loop, which a quit-first order has
        already told to exit - the old order could block the GUI forever.
        """
        register = self._source_register
        if register is not None:
            register.clear()
        self._source_fill_pending = None
        self._source_decoder_path = None
        thread = self._source_thread
        self._source_thread = None
        decoder = self._source_decoder
        self._source_decoder = None
        if decoder is not None:
            try:
                decoder.frame_ready.disconnect()
            except Exception:
                pass
            try:
                decoder.error.disconnect()
            except Exception:
                pass
        self._compare_relay = None
        if thread is None and decoder is None:
            return
        import threading

        def retire() -> None:
            if decoder is not None:
                try:
                    decoder.close()
                except Exception:
                    pass
            elif thread is not None:
                pass
            if thread is not None:
                try:
                    thread.quit()
                    thread.wait(2000)
                except Exception:
                    pass
        retained = getattr(self, "_retired_source_workers", None)
        if retained is None:
            retained = self._retired_source_workers = []
        if thread is not None:
            retained.append(thread)
        if decoder is not None:
            retained.append(decoder)
        try:
            threading.Thread(target=retire, name="rve-compare-stop", daemon=True).start()
        except Exception:  # pragma: no cover
            retire()

    def stop_source_decoder(self) -> None:
        """Close the decoder, its thread and the pictures it produced; safe twice, and safe before the first open."""
        # The register belongs to that decoder: keeping pictures from it after it is closed would show a frame of a file
        # that is no longer being compared.
        register = self._source_register
        if register is not None:
            register.clear()
        self._source_fill_pending = None
        self._source_decoder_path = None
        decoder = self._source_decoder
        if decoder is not None:
            try:
                decoder.frame_ready.disconnect()
            except Exception:
                pass
            self._compare_relay = None
            try:
                # Close BEFORE quitting the loop: `VideoDecoder.close()` invokes onto that loop and would wait forever
                # behind a `quit()` whose event loop has already been told to exit.
                decoder.close()
            except Exception:
                pass
            self._source_decoder = None
        thread = self._source_thread
        if thread is not None:
            thread.quit()
            thread.wait(2000)
            self._source_thread = None

    # -- the press ticket: one record per press, cleared when the job or the answer closes it -------------

    def press_session(self):
        """The pane's session with THIS page's landing-line formatter attached (plan P4).

        The session owns the closure (a painted answer, the deadline, a job change); the page only formats the one line
        the user reads. Idempotent: `set_settle` is a plain assignment, so every access re-points it at the same bound
        method of this page.
        """
        session = self._host._preview_session()
        setter = getattr(session, "set_settle", None)
        if callable(setter):
            setter(self._host._on_preview_settled)
        return session

    def on_settled(self, settle) -> None:
        """Format the user's landing line for a ticket the SESSION closed - the page decides nothing here.

        `asked` / `landed` / the turnaround come from the session (the picture's own time and the moment the ticket
        ended); the text below is the same line, with the same numbers, the user has read since 2026-11-24. A deadline
        that closed the press says so with the same `NOT the asked frame (gave up)` tail.
        """
        asked = getattr(settle, "asked", None)
        if asked is None:
            return
        landed = getattr(settle, "landed", None)
        if landed is None:
            landed = self._port.playhead()
        asked = float(asked)
        landed = float(landed)
        turnaround_ms = getattr(settle, "turnaround_ms", None)
        timing = "" if turnaround_ms is None else f", {float(turnaround_ms):.0f} ms"
        verdict = "" if bool(getattr(settle, "matched", False)) else ", NOT the asked frame (gave up)"
        log(f"seek: press wanted {asked:.3f}s, the picture landed at {landed:.3f}s "
            f"(delta {landed - asked:+.3f}s{timing}{verdict})")
        # The press is answered (or gave up): the next picture is an ordinary one, not the answer to this press.
        # Both closes go through their one owner: the press clock through seek's reason-bearing closer, the
        # generation through the ask's writer (the port method is the surface, not a second store).
        from .use_cases import seek as seek_use_case

        self._seek_watch = None
        seek_use_case.close_press(self._host, why="settled")
        self._port.clear_seek_generation()

    def reset_press(self) -> None:
        """Close the pane's open ticket because the JOB changed: a press cannot outlive it.

        A job change is a new tail (`_start_live_tail`), the end of the painters (`_end_job_painters`) or the queue
        hand-over (entering/leaving the queue tab, selecting another item). The session closes its own ticket on the
        `JobChanged` event; the page drops its reference so `_result_playhead` can never answer with the old job's
        `target_s` - the marker falls back to the picture (`shown_time`) immediately.
        """
        session_of = getattr(self, "press_session", None)
        if callable(session_of):
            from .session import JobChanged

            try:
                session_of().observe(JobChanged())
            except Exception:
                pass
        from .use_cases import seek as seek_use_case

        self._press = None
        self._seek_watch = None
        seek_use_case.close_press(self._host, why="job-changed")
        self._port.clear_seek_generation()
