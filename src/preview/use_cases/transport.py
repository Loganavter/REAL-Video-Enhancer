"""Transport use cases: the play/pause state, the decoder's arrived picture, and the job's playback hand-over.

What this module owns:

* the transport state push (`_sync_preview_transport`), including the cross-thread hand-off: the bars read widget
  facts, so a caller on a worker thread (the render's `Thread` starting a tail) must not push from there. The
  three-argument `QTimer.singleShot(0, context, fn)` is the sanctioned form - the controller is the CONTEXT object, so
  the push lands on the GUI thread (the page's hidden pause button was deleted in phase 5b-6: the bar is the one
  transport, and its hold is written by `PreviewHost.set_paused`);
* the pause handler's effect on the three possible pane owners (live tail, finished-file decoder, queue item);
* one decoder picture's arrival (`on_original_frame`): crop, offer to the compare register, the `arrivals` counter,
  and the RE-ASK when the arrival does not answer the pane's moment. That counter is the fix for audit §6 /
  `rules.md` §6: `_compare_fill_note_arrival` had lost its only write site in the compare-seam refactor while the fill
  line kept printing `arrivals=0`, so "never asked" and "asked and never answered" read the same in every log.
  The re-ask is every mode's, not a pair's: a COLD decoder publishes its file's first frame before the seek lands, so
  a `single` flash that asked once kept the gap (measured 2026-12-02).
* which arrival is the ask's ANSWER (`_answers_the_ask`): a walk publishes the moments BEFORE its target first (the
  compare's lead), and those fill the register but do not close the ask. Only a frame at or after the asked moment
  does, or - for a decoder that cannot reach it - the newest walk frame once `COMPARE_WATCH_DEADLINE_S` has passed,
  which is the one line that says "asked and never answered" (measured 2026-12-02).

What it may NOT touch: signal connections, widget construction, the pane's picture APIs (`set_result`/`set_source`
belong to the presenter), or any state of its own. Every helper it calls is a method with its current name on the tab.
"""

from __future__ import annotations

import time

from ..transport import telemetry
from ..inputs import inputs_of
from ..owner import owner_of
from ..state import PreviewBackendKind
from .seek import set_display_ask

__all__ = ["COMPARE_WATCH_DEADLINE_S", "sync_preview_transport", "on_preview_pause_toggled",
           "on_original_frame"]

#: How long an ask may stay unanswered before an arrival BEHIND it is reported as the miss.
#:
#: An answer is recognised by its own moment: the first arrival at or after the asked frame closes the ask
#: (`_answers_the_ask`). A decoder that re-asks a span publishes the moments BEFORE its target first (the compare's
#: lead, `COMPARE_LEAD_FRAMES`), and those are walk frames, not answers - the ask stays open for them. Only when
#: nothing at or after the ask arrives in this window is the ask a REAL miss, and the newest walking frame is then
#: reported as what came back. The bound covers a 1440p keyframe rewind (median 176 ms, p95 321 ms, measured
#: 2026-11-26) with headroom, so a slow rewind is never reported as a miss.
COMPARE_WATCH_DEADLINE_S = 1.0


def _log(message: str, level: str = "info") -> None:
    """Write one line through the preview package's own seam (`diagnostics`), importable without the app's deps.

    `level="debug"` is the per-arrival detail (one line per pair arrival); the transport's own state changes stay
    at `info`.
    """
    from ..diagnostics import log

    log(message, level=level)


def sync_preview_transport(tab, *, push: bool = True) -> bool:
    """Push the transport's state to the one bar (GUI thread only).

    `push=False` lets the page's tick run the transport sync without the state push and publish once itself after
    the tick's held progress, so one tick still causes one push. Returns whether a push actually happened.

    Since phase 5b-6 the bar's PLAY_PAUSE is the ONLY transport: the page's hidden pause button is gone, so there is no
    widget to paint here - the state the bars render is what `_push_preview_state` publishes.

    A caller on a worker thread must still not read widgets from there (`_push_preview_state` reads the pane's numbers).
    `_stop_live_tail` runs in the render's worker thread, which has no event loop to paint from, and that thread starts
    the job's tail (`_start_live_tail` -> `_stop_live_tail` -> here). The three-argument
    `QTimer.singleShot(0, context, fn)` is the sanctioned form: the controller is the CONTEXT object, so the push lands
    on the GUI thread. A hand-built harness tab has no controller and no pane thread, and pushes directly.
    """
    context = getattr(tab, "_preview_controller", None)
    if context is None:
        proc = getattr(getattr(tab, "page_handles", None), "proc", None)
        context = getattr(proc, "previewLabel", None)
    thread_of = getattr(context, "thread", None)
    if callable(thread_of):
        from PySide6.QtCore import QThread, QTimer
        if QThread.currentThread() != thread_of():
            QTimer.singleShot(0, context, lambda: sync_preview_transport(tab))
            return False
    if not push:
        return False
    tab._push_preview_state()
    return True


def on_preview_pause_toggled(tab, paused: bool) -> None:
    """Apply the hold `PreviewHost.set_paused` has ALREADY written to whichever owner paints the pane.

    One state for both owners of the pane: the live tail simply stops polling (no decode, no I/O, the picture
    stands, and a strip press still repositions it), the finished-file decoder pauses on its frame. The state comes IN
    with the signal, so the handler cannot act on a half-applied toggle; the flag itself is written once, by the
    presenter's state object (`PreviewHost`), which calls this for the effects.
    """
    telemetry.event("transport", paused=int(bool(paused)))
    # The ask's ONE writer: a transport toggle closes the page's ask, and the engine's loan goes with it (`LoanClosed`).
    # Before this the page's flag was cleared here and the engine kept its copy, which `_admit_picture` read back.
    set_display_ask(tab, pending=False, why="transport")
    # One line per change, with the user: the pane can be painted by three different things, and "the button did
    # nothing" needs to be answerable from log.txt alone.
    owner = "tail" if getattr(tab, "_live_tail", None) is not None else (
        "queue" if getattr(tab, "_queue_pane_decoder", None) is not None else (
            "file" if getattr(tab, "_preview_decoder", None) is not None else "thumbnail"))
    holding = bool(paused)
    _log(f"preview transport: {'paused' if holding else 'playing'} (owner={owner})")
    # ONE producer at a time: while the queue tab owns the pane, pressing play starts the QUEUE item, not the
    # render's tail/decoder behind it - a decoder playing under a picture nobody shows is pure cost.
    queue_owns = owner_of(inputs_of(tab)).kind is PreviewBackendKind.QUEUE_FILE
    if holding and getattr(tab, "_playback_tail", False):
        # The tail this PLAY created exists only while the transport plays; pausing drops it and the feed's cheap
        # path (the renderer's own composited frame) takes the pane back. A PREVIEW's tail and a tail somebody else
        # owns (the queue tab's hand-back) are NOT ours to stop - they are the picture there.
        tab._stop_live_tail()
    tail = getattr(tab, "_live_tail", None)
    decoder = getattr(tab, "_preview_decoder", None)
    if not holding and decoder is not None and getattr(tab, "_playback_tail", False):
        # A finished file has a real player (media-rate pacing, one frame per tick, box-capped). The playback tail
        # polls the file every 120 ms and hands a backlog burst to the GUI, which paints once per burst - measured
        # 2026-11-25: 18 frames/s delivered, 9 painted, the drawn index stepping by 2. The tail is the player for a
        # file still being WRITTEN; once the job is done its decoder owns the timeline.
        tab._stop_live_tail()
        tail = None
    if (not holding and tail is None and not queue_owns and not bool(getattr(tab, "isPreview", False))
            and decoder is None):
        # PLAY, export, no tail and no finished-file decoder: the pane was following the renderer's newest frames,
        # which is not playback. The output file is the timeline; start the tail here (the GUI tick builds it) at
        # the pane's own position, and the feed stands down while it paints. Pausing drops it again, so the feed's
        # cheap path is what a held pane uses (measured 2026-11-25).
        options = getattr(tab, "currentRenderOptions", None)
        path = str(getattr(options, "outputPath", "") or "")
        if path:
            tab._start_live_tail(path)
            tab._ensure_live_tail()
            tab._playback_tail = getattr(tab, "_live_tail", None) is not None
            tail = getattr(tab, "_live_tail", None)
    if tail is not None:
        if not holding and not queue_owns:
            # Its own try: a resume that cannot work out the head must still unpause the tail (the first version
            # put both in one block, and an AttributeError in the head arithmetic skipped `set_paused` entirely).
            try:
                tab._resume_tail_at_the_pane(tail)
            except Exception as exc:
                _log(f"preview transport: resume at the head failed ({exc})")
        try:
            tail.set_paused(holding or queue_owns)
        except Exception as exc:
            _log(f"preview transport: {exc}")
    if decoder is not None:
        try:
            decoder.pause() if (holding or queue_owns) else decoder.play()
        except Exception as exc:
            _log(f"preview transport: {exc}")
    queue_decoder = getattr(tab, "_queue_pane_decoder", None)
    if queue_decoder is not None:
        try:
            queue_decoder.pause() if (holding or not queue_owns) else queue_decoder.play()
        except Exception as exc:
            _log(f"queue pane: {exc}")
    # A held picture clears `wanted`: the renderer must stop staging frames for a pane that is not following
    # (the whole cost of the channel when nobody watches is one byte read per frame).
    tab._update_display_wanted()
    tab._sync_preview_transport()


def on_original_frame(tab, frame) -> None:
    """The source frame from the decoder, cropped to the box THE RENDER used, then handed to the pane.

    The crop is applied here rather than in the decoder because the decoder exposes no crop and the surface
    (`src/preview/widgets/video_preview.py`) is another lane's file: `QImage.copy` of the same rectangle is the same
    pixels, and the surface then scales it to the rendered frame's size - which is what makes the two pictures
    comparable. Without the crop the compare shows the whole source (black bars included) and the eye reads the
    letterbox as a scale difference.

    The arrival counter (`_compare_fill_note_arrival`) is written HERE, at the decoder's arrival, because that is
    the only place a picture actually comes back (audit §6 / `rules.md` §6); a counter written anywhere else makes
    "asked and never answered" indistinguishable from "never asked". The same site re-asks the fill IN EVERY MODE when
    the arrival did not answer the pane's moment - a cold decoder's first frame is its file's first frame, not the
    seek's answer, and `single` used to stop after that miss (measured 2026-12-02).
    """
    # The box rule is pure and lives in the preview package (`preview/crop.py`); the page's own parser
    # (`parse_borders_line`) stays on the page, where the render log is read.
    from ..crop import crop_planes, crop_region
    from ..transport.frames import PLANAR_FORMATS

    # The box the TAB says is valid for the picture on the pane (it tags each parsed `BORDERS` box with the output
    # whose render reported it). A raw `_source_crop` read would apply a stranger's rectangle after a queue
    # selection change; the accessor answers `None` for any other file, and this then shows the uncropped source.
    crop_for_pane = getattr(tab, "_source_crop_for_pane", None)
    box = crop_for_pane() if callable(crop_for_pane) else None
    raw_box = getattr(tab, "_source_crop", None)
    planar_format = str(getattr(frame, "format", "") or "")
    planar = planar_format in PLANAR_FORMATS and getattr(frame, "planes", None) is not None
    source_decoder = getattr(tab, "_source_decoder", None)
    image = None
    offered_frame = None
    if planar:
        # A PLANAR ARRIVAL STAYS PLANES: no QImage, no bytes copy, no CPU colour conversion. The renderer's fragment
        # shader converts colour in the GPU pass; the crop (if the render reported a BORDERS box) is the only pixel
        # copy here, and it preserves the planes' tight strides/format for the same visual rectangle as the QImage path.
        from ..widgets.preview_renderer import PreviewFrame

        width, height = int(frame.width), int(frame.height)
        crop_box = box
        if crop_box is not None:
            # The box is written in SOURCE pixels; if a decoder ever handed over a fitted picture, the box scales with
            # it exactly as the QImage path below does. The GPU compare decoder requests native planes (`max_size`
            # is None), so this ratio is 1 there and the native picture crops directly.
            source_size = None
            size_of = getattr(source_decoder, "stream_size", None)
            if callable(size_of):
                try:
                    source_size = size_of()
                except Exception:
                    source_size = None
            if source_size and source_size[0] > 0 and width != source_size[0]:
                scale = width / float(source_size[0])
                crop_box = tuple(int(round(value * scale)) for value in crop_box)
        region = crop_region(crop_box, width, height)
        planes = tuple(memoryview(plane) for plane in frame.planes)
        strides = tuple(int(stride) for stride in (frame.strides or ()))
        if region is None:
            if crop_box is None:
                if raw_box is None:
                    tab._log_source_crop_unknown("this render's output carried no readable BORDERS line")
                else:
                    tab._log_source_crop_unknown(
                        f"the BORDERS box {raw_box} belongs to another file than the picture on the pane")
            else:
                tab._log_source_crop_unknown(
                    f"the render reported {crop_box} but the source frame is {width}x{height}")
        else:
            planes, strides, width, height = crop_planes(
                planes, strides, width, height, region, pixel_format=planar_format)
        pts_value = float(getattr(frame, "pts", 0.0) or 0.0)
        index_value = getattr(frame, "index", None)
        offered_frame = PreviewFrame(
            format=planar_format,
            width=int(width),
            height=int(height),
            pts=pts_value,
            index=None if index_value is None else int(index_value),
            planes=planes,
            strides=strides,
            color_space=getattr(frame, "color_space", None),
            color_range=getattr(frame, "color_range", None),
        )
        if telemetry.level() >= 2:
            # No `pixelColor` on planes: name the layout/geometry the shader will convert instead.
            telemetry.event("source frame", w=int(width), h=int(height), fmt=planar_format,
                            planes=len(planes), color_space=getattr(frame, "color_space", None),
                            color_range=getattr(frame, "color_range", None))
        else:
            telemetry.event("source frame", w=int(width), h=int(height), fmt=planar_format)
    else:
        from PySide6.QtGui import QImage

        # Keep the decoder's buffer alive while the QImage views it; the one owned copy below (whole or crop) is the
        # picture that leaves this function. An immutable bytes buffer is viewed directly (no `bytes()` copy).
        raw = frame.buffer
        if not isinstance(raw, bytes):
            raw = bytes(raw)
        image = QImage(raw, frame.width, frame.height, frame.stride,
                       QImage.Format.Format_RGB888)
        if box is not None:
            # The box is written in SOURCE pixels; this decoder hands over a fitted picture, so it is scaled by the same
            # ratio (`stream_size` is the coded size, the one the render's BORDERS line describes).
            source_size = None
            size_of = getattr(source_decoder, "stream_size", None)
            if callable(size_of):
                try:
                    source_size = size_of()
                except Exception:
                    source_size = None
            if source_size and source_size[0] > 0 and image.width() != source_size[0]:
                scale = image.width() / float(source_size[0])
                box = tuple(int(round(value * scale)) for value in box)
        region = crop_region(box, image.width(), image.height())
        if region is None:
            # Today's picture (the whole source) is the fallback, and the log says once why: a silent
            # uncropped frame is indistinguishable from "crop detection found nothing".
            if box is None:
                if raw_box is None:
                    tab._log_source_crop_unknown("this render's output carried no readable BORDERS line")
                else:
                    tab._log_source_crop_unknown(
                        f"the BORDERS box {raw_box} belongs to another file than the picture on the pane")
            else:
                tab._log_source_crop_unknown(
                    f"the render reported {box} but the source frame is {image.width()}x{image.height()}")
            # No crop: the QImage still points into `raw`, which dies with this function - own the pixels with ONE copy.
            image = image.copy()
        else:
            # The crop copy is the ONE owned copy of the whole arrival (no full-frame copy before it).
            image = image.copy(*region)
        # What the decoder actually produced, before the crop and the scale: a compare half that ends up black is
        # either an empty decode or a viewer-side problem, and only this line can tell them apart.
        if telemetry.level() >= 2:
            # Three `pixelColor` reads per source frame exist for one line of evidence; at 24 fps they are 72 a second
            # on the GUI thread for a log nobody is reading. Level 2 is the "one line per frame" mode, so ask there.
            _samples = []
            for _fx, _fy in ((1, 1), (image.width() // 2, image.height() // 2),
                             (max(0, image.width() - 2), max(0, image.height() - 2))):
                _c = image.pixelColor(int(_fx), int(_fy))
                _samples.append(f"{_c.red()},{_c.green()},{_c.blue()}")
            telemetry.event("source frame", w=image.width(), h=image.height(), fmt=image.format().name,
                            px="/".join(_samples))
        else:
            telemetry.event("source frame", w=image.width(), h=image.height(), fmt=image.format().name)
    watched = getattr(tab, "_compare_watch", None)
    pts = float(getattr(frame, "pts", 0.0) or 0.0)
    index = getattr(frame, "index", None)
    pane = tab.page_handles.proc.previewLabel
    # The LAST step's other half: what the pane was showing when the press asked for this source frame. The labels
    # can agree and the pictures still differ (a shifted file timeline names every frame late), so the draw line in
    # the pane's own log carries a content fingerprint next to this one.
    result_time = None
    result_kind = None
    try:
        result_time = pane.shown_time() if hasattr(pane, "shown_time") else None
        result_kind = pane.shown() if hasattr(pane, "shown") else None
    except Exception:
        pass
    if watched is not None:
        fps = 0.0
        try:
            fps = float(tab._source_decoder.fps()) if getattr(tab, "_source_decoder", None) is not None else 0.0
        except Exception:
            fps = 0.0
        fps = fps if fps > 0.0 else 24.0
        # WHICH ARRIVAL IS THE ASK'S ANSWER, and which is one of the walk frames before it.
        #
        # A compare ask is answered by a WALK, and every ask covers the moments before its target as well: a span ask
        # starts at the pane's own playhead (`target - COMPARE_LEAD_FRAMES`), and `_seek_and_publish` publishes that
        # whole tail so the pane's frame is in the register when the next result paints. The FIRST arrival of such a
        # walk is therefore the moment `target - lead`, and it used to consume the watch and be logged as "the answer"
        # - which is how the user's log reads `the source frame is 6.048s for an ask of 6.548s (delta -0.500s, 12.0
        # frames)` while the register already held 6.548 (measured 2026-12-02). That line named the walk's start as a
        # 12-frame miss, and it is not one: the ask is answered by the frame AT its moment, which arrives later in the
        # same walk.
        #
        # So an arrival before the ask is offered to the register (it is a real picture of an earlier moment) but does
        # NOT close the watch. The ask is closed by the first arrival at or after its moment (half a frame of slack is
        # the pane's own identity bound), or - when nothing reaches it - by the newest walking frame once the ask has
        # outlived `COMPARE_WATCH_DEADLINE_S`, so a decoder that cannot answer still says what came back instead.
        answered = _answers_the_ask(pts, watched, fps)
        started = getattr(tab, "_compare_watch_at", None)
        expired = started is None or (_now() - float(started)) >= COMPARE_WATCH_DEADLINE_S
        if answered or expired:
            tab._compare_watch = None
            gap = "" if result_time is None else (
                f", result {float(result_time):.3f}s {result_kind}"
                f" -> gap {pts - float(result_time):+.3f}s ({(pts - float(result_time)) * fps:+.1f} frames)")
            # A deadline miss is named as one: the arrival is the newest frame the decoder produced, and the ask's own
            # moment never came back. Reading the two the same made "12 frames behind" indistinguishable from "the
            # decoder is dead".
            missed = "" if answered else ", nothing at or after the asked moment; this is the newest walk frame"
            _log(f"compare: the source frame is {pts:.3f}s idx={index} for an ask of {watched:.3f}s "
                f"(delta {pts - watched:+.3f}s, {abs(pts - watched) * fps:.1f} frames at {fps:.2f} fps{gap}{missed})", level="debug")
        elif telemetry.level() >= 2:
            # One line per walk frame at level 2 only: it fills the register for a moment BEFORE the ask, and a level-1
            # line would report it as the ask's outcome.
            telemetry.event("compare walk", pts=round(pts, 3), ask=round(float(watched), 3),
                            delta=round(pts - float(watched), 3), index=index)
    # OFFER, never write the pane: the frame is one candidate for the moment it names, and `_sync_compare_source`
    # decides which candidate the pane's own moment gets. A producer that wrote directly could bypass the pane's
    # half-frame refusal; this one cannot.
    #: When the source side last delivered a picture: the pair writer's hard limit stands down while this is fresh
    #: (see `PairWriter.note_source_alive`). One stamp, one reader, no second clock.
    try:
        tab._source_last_arrival_mono = _now()
    except Exception:
        pass
    register = getattr(tab, "_source_register", None)
    if register is not None:
        # THE GENERATION OF THE ASK THIS FRAME ANSWERS, not the tab's current one. A seek bumps
        # `_result_generation` and empties the register (`job.next_result_generation`), and a picture decoded for the
        # ask that was in flight when the seek landed arrives AFTER the bump. Stamping it with the CURRENT generation
        # made a picture of the previous moment answerable in the new one: the pane stood on 6.507 with a 6.548
        # picture in the register (one source frame away - inside the fill's 1.5-frame coverage, outside the pane's
        # half-frame identity), so the fill stood down and the pair held the result alone (`pair hold half=result
        # why=no-source`, user 2026-12-02). Its ask belonged to the previous generation, so it is offered as one and
        # the pane's own moment is asked for again.
        asked_in = getattr(tab, "_compare_ask_generation", None)
        generation = (int(getattr(tab, "_result_generation", 0)) if asked_in is None else int(asked_in))
        # THE PANE'S OWN MOMENT IS THE IDENTITY. A finished-file hand-over mints a new result generation while the
        # SAME moment stays on screen (the output's first frame), so the ask's frame arrives one generation late and
        # the pane's same-generation rule refused it - the LMB flash painted nothing after the render ended (owner,
        # 2026-12-02: "лог врёт - ничего не переключается"; the log showed the source frame arriving at 0.000 s).
        # Re-stamp ONLY an arrival that is the pane's current moment, so a picture of another moment still cannot
        # answer in the new generation.
        try:
            pane_moment = pane.shown_moment() if callable(getattr(pane, "shown_moment", None)) else None
            tolerance = float(tab._source_tolerance())
        except Exception:
            pane_moment, tolerance = None, 0.0
        if pane_moment is not None and abs(float(pts) - float(pane_moment)) <= tolerance + 1e-9:
            generation = int(getattr(tab, "_result_generation", 0))
        if planar:
            arrived = register.offer(pts, frame=offered_frame, origin="decoder", generation=generation)
        else:
            arrived = register.offer(pts, image, "decoder", generation=generation)
        if arrived is not None:
            tab._compare_fill_note_arrival()
        drain = getattr(tab, "_drain_register_trace", None)
        if callable(drain):
            drain(register)
    if telemetry.level() >= 2:
        telemetry.event("compare put", pts=round(float(pts), 3),
                        pool=len(register) if register is not None else 0)
    if not callable(getattr(pane, "set_source", None)):
        # A pane from before the register API (an old harness double) still gets the picture here; the real pane
        # only ever receives `set_source` from `_sync_compare_source`. A planar frame has no QImage spelling for a
        # pre-register pane: the raster path asks the compare decoder for rgb24, so this branch sees QImages only.
        legacy = getattr(pane, "set_original", None)
        if callable(legacy) and not planar:
            pane.set_original(image, media_time=pts, index=index)
        return
    tab._sync_compare_source()
    mode = getattr(pane, "view_mode", None)
    single = True
    if callable(mode):
        try:
            single = mode() == "single"
        except Exception:
            single = True
    # The PANE's clock, like every other supply entry point: an arrival must not re-target the fill at a third clock
    # (the pair queue's oldest result). That was the last path still doing it, so a source answered at the queue's
    # moment while the pane showed another - the mismatch the fill's own target/playhead line reports (audit
    # 2026-11-27 §4, CODE_PATTERNS §4: one clock).
    playhead_of = getattr(tab, "_compare_playhead", None)
    if not callable(playhead_of):
        return                      # an owner that cannot name its moment has nothing to ask for
    playhead = float(playhead_of())
    if single and _pane_moment_is_held(tab, playhead):
        # `single` is the LMB flash, one picture on demand: while the pane's OWN moment is answered there is nothing
        # to ask for, and a lead there would decode frames nobody holds a button for.
        return
    # EVERY mode, not only a pair: an arrival that does not answer the pane's moment must not be the last word. The
    # retry was pair-only, and the case that loses is the COLD OPEN - a press opens the decoder, the fresh file
    # publishes its FIRST frame (0.000 s) before the seek lands, the pane's moment guard rightly refuses it, and the
    # flash then asked once and stopped (measured 2026-12-02). The fill's
    # own one-in-flight window and its per-target budget bound the retry; the flash ends on release.
    tab._source_fill(playhead)


def _now() -> float:
    """The one clock this module reads (monotonic), kept as a function so a test can replace `time`."""
    return time.monotonic()


def _answers_the_ask(pts: float, asked: float, fps: float) -> bool:
    """Whether a frame at `pts` is the picture the ask at `asked` was made for.

    The ask names a moment; the decoder answers with the first frame at or after it (the rewind's `ceil`, the LMB
    press's own rule), and the pane accepts a source within half a frame of the result (`VideoPreviewSurface.
    source_half_frame_s`). So a frame at or after `asked - half a frame` IS the answer, and one strictly before it is a
    walk frame that merely fills the register for an earlier moment.
    """
    half = 0.5 / max(1.0, float(fps))
    return float(pts) >= float(asked) - half - 1e-9


def _pane_moment_is_held(tab, playhead: float) -> bool:
    """Whether the register already holds THIS moment's picture (the one the pane is asking for).

    The pane's own lookup, not a proxy: `picture_for` is the bounded match presentation applies, so "held" here means
    exactly "the arrival above presented a picture, not a gap". An owner that cannot answer the question (no register,
    no tolerance helper - a minimal harness double) is read as "nothing held", which is the case the retry exists for.
    """
    register = getattr(tab, "_source_register", None)
    tolerance_of = getattr(tab, "_source_tolerance", None)
    if register is None or not callable(tolerance_of):
        return False
    try:
        return register.picture_for(float(playhead), float(tolerance_of()),
                                    generation=int(getattr(tab, "_result_generation", 0))) is not None
    except Exception:
        return False
