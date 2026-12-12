"""Seek use cases: a press on the strip, and the renderer's one-frame request.

What this module owns:

* routing a press/drag to the object that can answer it (queue item, live tail, finished-file decoder, the renderer's
  on-demand block), and refusing when no route can;
* the ANSWER of that routing (`on_preview_seek` -> bool). Audit §6.4: the route recorded its refusal on the ticket and
  in the log but answered nothing, so the adapter above it reported every press as accepted and the marker stood on a
  request nothing would answer until the 1.5 s deadline abandoned it. A route that cannot take the press now says so to
  its caller; the record and the log keep exactly the shape they had;
* the result-generation bump: it happens ONLY where a route actually asks (`bump_generation`), never at the top of the
  press. That is the fix for audit §6.3 (commit `b33df4c1`): a refused press used to bump `_result_generation` and clear
  the compare register while nothing on screen moved, so every source offer was refused as the wrong generation until
  the next result - the blank left half after a click, and a register wiped 10-60x/second during a drag;
* the display-seek request (`(seconds, generation + 1)` in the renderer's one slot, newest wins) and its parking.

What it may NOT touch: widgets, signal connections, the pane's picture APIs, or any state of its own. Every helper it
calls is a method with its current name on the tab (the owner), and the tab keeps a delegator with the old name.
"""

from __future__ import annotations

import time

from ..engine import OwnerNamed, Source
from ..shadow import MismatchView
from ..transport import telemetry
from ..transport.decode import forward_walk_is_cheap
from ..inputs import inputs_of
from ..owner import owner_of
from ..sink import FILE, QUEUE
from ..state import PreviewBackendKind

__all__ = ["arm_display_wanted", "close_press", "on_preview_seek", "open_press", "request_display_seek",
           "set_display_ask", "settle_display_answer"]


#: "the generation is not part of this write": `None` is a VALUE (an ask the block could not name), so the writer needs
#: a sentinel of its own.
_UNSET = object()


def arm_display_wanted(tab, wanted: bool) -> None:
    """Arm the renderer's request byte through the page's ONE writer (wave W4c2, B.6).

    A press on a held pane is the one case where the byte must go ON before the ask is written: the renderer publishes
    an on-demand frame only while it is set. The page's writer answers through the engine, so the byte and the pane's
    state cannot disagree. A hand-built harness tab (`SimpleNamespace`) predates the writer and keeps the chain write it
    always had - its fields are the whole contract, and the chain is the object the byte belongs to.
    """
    writer = getattr(tab, "_write_display_wanted", None)
    if callable(writer):
        writer(bool(wanted))
        return
    chain = tab._display_chain()
    if chain is not None:
        chain.set_wanted(bool(wanted))


def set_display_ask(tab, *, pending: bool | None, generation=_UNSET, fraction: float | None = None,
                    why: str = "", holder=None, asked_moment=_UNSET) -> bool:
    """THE one writer of the pane's open ask (`_display_seek_pending`) and the generation it names.

    The ask was a page field written from six places in five modules: one open (`request_display_seek`) and five closes,
    four of which told the engine nothing. The engine models the same fact (`loan_pending`/`loan_seek`), so the two
    copies could disagree - and they did (`ProcessTab._admit_picture` read the engine's stale loan back after a close).
    Every transition now goes through this function, which writes the field and ANNOUNCES the fact to the engine:

    * `pending=True` + `fraction` - `LoanAsked` (the same announcement `request_display_seek` used to make separately);
    * `pending=False` - `LoanClosed`, so the engine's loan cannot outlive the page's ask;
    * `pending=None` - name the generation the ask went out with WITHOUT opening or closing one. An export's press
      (`hold=False`) does not park the pane, but it does write the block's slot, and every picture it answers names that
      generation - so the field is still this writer's to set, and the ask it is not opening stays as it was.

    `asked_moment` names the ASKED fact (its own field, `_preview_asked_moment`) without moving SHOWN or the loan;
    a held press's route sets it through this one writer. `generation=None` is the ONE closer of the generation too:
    every close (settled answer, compare job-change, page display-commit, port) calls this function with a reason.

    `generation` is written only when the caller has one; the arm of a press happens BEFORE the block's write, which is
    the order the publish gate needs (`RenderVideo` publishes a forced frame only while `wanted` is set). `holder` is the
    object the field LIVES on when it is not the page (`DisplayBridge` keeps its own copy in its unbound mode); the
    announcement still goes to the page, which owns the engine. Returns whether the ask's state CHANGED, so a close that
    closes nothing is visible to the caller and to a test.
    """
    holder = tab if holder is None else holder
    if pending is None:
        if generation is not _UNSET:
            holder._seek_generation = generation
        if asked_moment is not _UNSET:
            # ASKED is its own fact now: the moment a held press asked for, before any answer exists. This branch
            # writes neither the ask's pending state nor the pane's SHOWN moment, so a reader can tell them apart.
            holder._preview_asked_moment = float(asked_moment)
        return False
    pending = bool(pending)
    was = bool(getattr(tab, "_display_seek_pending", False)) if holder is tab else \
        bool(getattr(holder, "_display_seek_pending", False))
    if generation is not _UNSET:
        holder._seek_generation = generation
    holder._display_seek_pending = pending
    if not pending:
        if was:
            _announce_close(tab, why)
        return was
    if fraction is not None:
        _announce_ask(tab, float(fraction))
    return not was


def open_press(tab, *, why: str) -> None:
    """Stamp the page's press clock from the session's ONE clock - the only decision-time open of `_seek_pressed_at`.

    The session stamped `_opened_at` when it opened the ticket; the page used to call `time.perf_counter()` again at
    the start of the route, so two numbers named the same press. Reading the session back makes the copy a delegate:
    the turnaround and the "is a press in flight" guards on both sides now measure the same instant. `why` is carried
    for the reader; nothing here emits an engine event.
    """
    session = tab._press_session()
    opened = getattr(session, "press_opened_at", None)
    tab._seek_pressed_at = opened() if callable(opened) else getattr(session, "_opened_at", None)


def close_press(tab, *, why: str) -> None:
    """THE one closer of the press clock, called with a reason by every site that ends a press.

    Four sites used to clear `_seek_pressed_at` directly (the settled answer, the compare's settlement and job reset,
    and the page's display commit), two of which could run for the same answer. All four now call here; the reason
    stays at the call site so a reader knows which rule closed the press. No engine event: the page's own settlement
    already told the engine, and a close that closes nothing is a no-op.
    """
    tab._seek_pressed_at = None


def _announce_ask(tab, fraction: float) -> None:
    """Tell the engine which generation the ask went out with - the page's one announcement (`_shadow_loan_asked`)."""
    announce = getattr(tab, "_shadow_loan_asked", None)
    if callable(announce):
        announce(float(fraction))


def _announce_close(tab, why: str) -> None:
    """Tell the engine the ask is closed, through the page's own seam (which owns the "is there an engine" guard)."""
    try:
        getattr(tab, "_shadow_loan_closed")(why)
    except AttributeError:
        return                  # a page double with no presenter seam: there is no engine to tell
    except Exception:
        pass                    # a diagnostic beside the ask must never change the ask


def name_display_painter(tab) -> None:
    """Tell the engine that the display block is the pane's painter for the ask just written (rule 8, D2).

    A preview whose tail was never started (or could not be built) still has a usable block, and a press inside the
    produced band is served by it (`owner.may_paint` gives the feed exactly that one frame). The engine's own name,
    however, is the block (`JobStarted`), and the 100 ms owner tick may have named the EMPTY pane since - so the
    answer to this ask can arrive before the next tick names the feed again, and is refused for its source. The ask
    is the moment the painter becomes certain, so the ask names it. An action that names nothing would make the
    refusal the engine's silence, which is exactly the "press does nothing" this wave closes.

    `MismatchView()` is the honest report: this is a fact the page announces, not a verdict to compare (`OwnerNamed`
    is skipped by the shadow's comparisons for the same reason).
    """
    observe = getattr(tab, "_shadow_observe", None)
    if not callable(observe):
        return
    try:
        observe(OwnerNamed(source=Source.FEED), MismatchView())
    except Exception:
        pass                    # a diagnostic beside the press must never change the press


def ping_source_half(tab, seconds: float) -> None:
    """Tell the compare's SOURCE decoder the target NOW, in parallel with the result's own seek.

    Measured on the owner's finished file (2026-11-27): a press at 61.7% seeks the finished-file decoder, which lands
    2943-3112 ms later (a GOP of 2880x2160 10-bit HEVC), and the compare's source half was only asked for the new moment
    AFTER that - so the pane held the previous pair, the pair valve expired, the result painted alone and the left half
    stayed empty for ~3.5 s. The source decoder needs ~0.5 s for the same target, so asking it at press time puts its
    picture in the register BEFORE the result lands and the pair commits in one paint.

    A press does not change WHICH moment is wanted - only when it is asked for - so this is the same ask the fill would
    make, moved earlier. Skipped outside a compare mode: `single` has no second half to fill.
    """
    pane = getattr(getattr(getattr(tab, "page_handles", None), "proc", None), "previewLabel", None)
    mode_of = getattr(pane, "view_mode", None)
    if not callable(mode_of):
        return
    try:
        if mode_of() == "single":
            return
    except Exception:
        return
    fill = getattr(tab, "_source_fill", None)
    if not callable(fill):
        return
    try:
        fill(float(seconds))
    except Exception as exc:      # a fill that cannot run must not eat the press
        _log(f"seek: the source half was not asked for {float(seconds):.3f}s ({exc})")


def _log(message: str, level: str = "info") -> None:
    """Write one line through the preview package's own seam (`diagnostics`), importable without the app's deps.

    `level="debug"` is the per-call detail of this module (one line per press); the shared policy drops it unless
    `RVE_LOG_DEBUG=1`.
    """
    from ..diagnostics import log

    log(message, level=level)


def _page_field(tab, name: str, default=None):
    """Read one allowed page field, presenter-backed on a shipped page or plain on a hand-built double.

    The field names are the ones the port's allowlist already names for this module; the single reader keeps the
    page's getattr surface from growing when the seek facts are assembled.
    """
    return getattr(tab, name, default)


def _past_the_produced_band(tab, target_s, edge_s) -> bool:
    """Whether the asked moment lies beyond what the render has produced (plus one frame of tolerance).

    The pane has nothing honest to show there - the render will produce it later - so the press paints the dark
    "not processed" screen instead of asking for a decode (2026-12-08). A finished file has no such band (`edge_s` is
    its whole length), and an unknown length (`edge_s is None`) keeps the old routing: there is nothing to compare
    against.
    """
    if target_s is None or edge_s is None:
        return False
    fps = float(getattr(tab, "fps", 0) or 0.0) or 24.0
    tolerance = 0.5 / max(1.0, fps)
    return float(target_s) > float(edge_s) + tolerance


def on_preview_seek(tab, fraction: float) -> bool:
    """A press or drag on the strip seeks whoever owns the picture - the ROUTE is all that is decided here.

    Live, that is the tail: it repositions inside what the renderer has already written, and the next poll
    (120 ms) shows the target. A press PAST the produced band is different only while the pane's block is usable:
    the tail has nothing there, but the renderer can render that one frame on demand - so the press becomes a
    newest-wins request (`_request_display_seek`) and the pane holds it until play hands it back. A finished file
    seeks its own decoder. The strip reports a share of the WHOLE timeline, so while the timeline length is
    unknown the produced share stands in for it - which is the same assumption the strip itself makes when it
    fills its white band.

    The REACH is not checked here: `PreviewSession.seek_to` has already refused a target past it before this
    method is called (plan P1 - the clamp lives in one place). The press record is the session's too: this method
    asks for the ticket for the press it is routing and fills in the route facts only the page knows. Those facts
    go to `decide_seek` once; the verdict's winner says whether the press is served by an askable route or parked
    as unprocessed - the arbiter, not the order of the branches below, owns that precedence.

    Returns True when a route ACCEPTED the press and False on every refusal path. The answer is the whole point of
    audit §6.4: the refusal used to live only on the ticket and in the log, while the adapter above
    (`backends._HostBackend.seek_to`) answered "accepted" to the session and the controller, so the marker stood on a
    request nothing would answer until the deadline abandoned it. The ticket calls and the log lines below are
    unchanged - this is about the ANSWER, not the record.

    The generation is minted by a route that asks, never by the attempt (audit §6.3, fix `b33df4c1`).
    """
    from ..arbiter import decide_seek

    fraction = float(fraction)
    # A SEEK starts a new result generation - but only a seek that is actually ASKED FOR. The bump used to run here,
    # before any route was chosen, so a press the pane could not serve invalidated the picture identity and cleared
    # the compare register while nothing on screen moved (audit 2026-11-27 §6.3, probe B: a refused press took
    # generation 7 -> 8 and the register 3 -> 0, and every source offer was refused as the wrong generation until
    # the next result arrived - the owner's blank left half after a press). Every route below bumps when it asks.
    bumped = False

    def bump_generation() -> None:
        nonlocal bumped
        if not bumped:
            bumped = True
            tab._next_result_generation()
    # The press clock comes from the session, not from a second `perf_counter()` here: the session stamps it when the
    # ticket opens, just below, and `open_press` reads that one number back. See `open_press`.
    # The press names the FRAME it points at, not only the share: a turnaround in milliseconds says nothing about
    # whether the picture is the one asked for (owner, 2026-11-24: "write where the seek went and what is shown").
    total_frames = float(getattr(tab, "max_value", 0) or 0)
    if total_frames <= 0:
        # The render publishes its total late; the CLIP's own frame count is known from the probe at load time and
        # is the right denominator for a share -> frame conversion in the meantime. It is read, never re-derived: a
        # `duration x fps` here named a different number for the same file whenever the container has a PTS gap
        # (493 packets against 495 slots, measured 2026-11-25).
        total_frames = float(getattr(tab, "videoFrameCount", 0) or 0)
    target_frame = int(round(fraction * total_frames)) if total_frames > 0 else None
    tab._seek_target_frame = target_frame
    # The produced share goes with the press: a press past what the renderer has written is a different event from
    # a press inside it, and only the log can tell them apart afterwards.
    produced = 0.0
    total = float(getattr(tab, "max_value", 0) or 0)
    if total > 0:
        produced = max(0.0, min(1.0, float(getattr(tab, "currentFrame", 0) or 0) / total))
    target_s = None
    owner = owner_of(inputs_of(tab))
    duration_s = float(tab._clip_duration(owner) or 0.0)
    if duration_s > 0.0:
        target_s = fraction * duration_s
    tab._seek_target_s = target_s
    # Where the pane STANDS goes with the press: the one-shot is declined for a close forward step, and without the
    # position a reader cannot tell "declined because cheap" from "the route never ran" (same reasoning as the target).
    standing = float(getattr(tab, "_preview_playhead", 0.0) or 0.0)
    if owner.kind is PreviewBackendKind.QUEUE_FILE:
        standing = float(getattr(tab, "_queue_pane_position", 0.0) or 0.0)
    # A press is an ACTION, not a decision: level 1. The arbitrate line below is the decision and stays at 0.
    if telemetry.level() >= 1:
        telemetry.event("seek press", fraction=f"{fraction:.4f}", produced=f"{produced:.4f}",
                        target_s=None if target_s is None else f"{target_s:.3f}",
                        target_frame=target_frame, at=f"{standing:.3f}")
    # One record per press, created BEFORE a route is chosen: the intent, the route it took, whether that route
    # can answer it, and (from whichever painter answers) the picture. Without this a press could end in silence -
    # the owner's three sessions pressed four times each and left no line about the result at all (2026-11-24).
    # The record lives in the pane's press session now (plan P1): a press that came through the controller already
    # owns one, and `press()` hands that back instead of opening a second; a direct press opens its own.
    # The produced edge in SECONDS is the band the strip paints, read from the page's ONE derivation. A second
    # `produced_seconds` call used to live here and answer "past the band" from its own numbers; the grep invariant
    # in the plan allows the function only in facts.py and the page's single state push. A hand-built page with no
    # state push falls back to the same share the strip reports, without re-entering `preview.facts`.
    edge_s = None
    if duration_s > 0.0:
        band_fraction = produced
        live_fraction = getattr(tab, "_live_produced_fraction", None)
        if callable(live_fraction):
            try:
                band_fraction = float(live_fraction())
            except Exception:
                band_fraction = produced
        band_reader = _page_field(tab, "_produced_seconds_now")
        if callable(band_reader):
            edge_s = float(band_reader(owner, duration_s))
        else:
            # The hand-built page's own share, with the same finished-file exception `preview.facts` applies:
            # a finished item (or a queue item that is not the live render) has the whole clip produced.
            queue_rendering = getattr(tab, "_queue_item_is_the_job", None)
            try:
                is_the_job = bool(queue_rendering()) if callable(queue_rendering) else False
            except Exception:
                is_the_job = False
            if owner.kind in (PreviewBackendKind.FINISHED_FILE, PreviewBackendKind.QUEUE_FILE) and not is_the_job:
                edge_s = duration_s
            else:
                edge_s = max(0.0, min(1.0, band_fraction)) * duration_s
    ticket = tab._press_session().press(
        target_s=target_s, target_frame=target_frame, produced=produced, edge_s=edge_s)
    open_press(tab, why="press")
    tab._press = ticket
    # The ROUTE is the arbiter's, not statement order. A grey-band check used to stand ABOVE every route, so a stopped
    # pass with a source-preview read parked at 160 s even though the item's own decoder could answer it (case study,
    # 2026-12-12). The seek table orders the two: an askable route is SERVED and only `park-unproduced` paints the
    # dark screen. The old one-shot/keyframe behaviour of every route below is untouched.
    # The source-preview fact comes from the fields this use case is already allowed to read (the port's page-read
    # budget): the pane names the item's OUTPUT only once that exists, and a pass that is no longer running leaves
    # the item's own file as the playable subject. The engine's copy is the same fact, announced on the state push.
    process = _page_field(tab, "renderProcess")
    idle = process is None or process.poll() is not None
    source_preview = bool(owner.kind is PreviewBackendKind.QUEUE_FILE and idle
                          and not str(_page_field(tab, "_queue_pane_output", "") or ""))
    fps_value = float(_page_field(tab, "fps", 0) or 0) or 24.0
    route = "none"
    askable = False
    if owner.kind is PreviewBackendKind.QUEUE_FILE:
        decoder = _page_field(tab, "_queue_pane_decoder")
        decoder_duration = float(getattr(decoder, "duration", 0.0) or 0.0) if decoder is not None else 0.0
        route = "queue" if decoder_duration > 0.0 else "none"
        askable = decoder_duration > 0.0 and (target_s is None or decoder_duration + 1e-6 >= target_s)
    elif owner.kind is PreviewBackendKind.LIVE_TAIL:
        route = "tail"
        tail = _page_field(tab, "_live_tail")
        tail_edge = float(getattr(tail, "produced_seconds", 0.0) or 0.0) if tail is not None else 0.0
        askable = tail_edge > 0.0 and target_s is not None and target_s <= tail_edge + 0.5 / fps_value
    elif owner.kind is PreviewBackendKind.FINISHED_FILE:
        route = "file"
        askable = bool(_page_field(tab, "_preview_decoder") is not None) and (
            target_s is None or duration_s + 1e-6 >= target_s)
    elif owner.kind is PreviewBackendKind.DISPLAY_FEED:
        route = "display"
        reader = _page_field(tab, "_display")
        # A live render's askable range is its PRODUCED EDGE, not every moment the block could render on demand:
        # the grey band is a deliberate refusal to decode a frame the export does not contain (2026-12-08).
        askable = bool(reader is not None and getattr(reader, "attached", False)
                       and process is not None and process.poll() is None) and duration_s > 0.0 \
            and (target_s is None or target_s <= edge_s + 0.5 / fps_value)
    seek_verdict = decide_seek({
        "duration": duration_s, "produced_edge_s": edge_s, "source_preview": source_preview,
        "route": route, "askable": askable or source_preview, "target_s": target_s, "fps": fps_value,
    })
    # ONE line for the rule that won this press: the verdict's OWN reads (so `source_preview` is named, the fact no
    # single recorded line carried), every rule that also matched but lost, and the code that was acted on. Deduped on
    # (press, winner), so a drag that keeps the same winner says it once and a changed winner says it again.
    telemetry.arbitrate(f"press={getattr(ticket, 'id', '-')}", inputs=seek_verdict.inputs,
                        candidates=seek_verdict.candidates,
                        winner=seek_verdict.winner, code=seek_verdict.code)
    if seek_verdict.code == "park-unproduced" and _past_the_produced_band(tab, target_s, edge_s):
        if bool(getattr(tab, "isPreview", False)) and not bool(getattr(tab, "_preview_paused", True)):
            # A preview press PARKS the transport, as every preview press does: a playing tail would paint its own
            # produced frame over the dark screen a moment later.
            tab._on_preview_pause_toggled(True)
        # A SERVED press mints, and this one is served: the picture on the pane is gone (the dark screen replaced it),
        # so the identity of the old picture must move on too - and the engine treats a served press as a mint
        # (`engine.py` rule 2), so a page that stayed silent would leave the two sides one epoch apart and every later
        # picture would be refused as the wrong generation.
        bump_generation()
        ticket.decide(route="unprocessed", answerable=True)
        tab._show_unprocessed(float(target_s))
        return True
    if owner.kind is PreviewBackendKind.QUEUE_FILE:
        decoder = getattr(tab, "_queue_pane_decoder", None)
        duration = float(getattr(decoder, "duration", 0.0) or 0.0)
        if decoder is not None and duration > 0.0:
            ticket.decide(route="queue", answerable=True)
            # THE MINT, and it is not bookkeeping: every other route mints, and the engine takes a served press as a
            # mint of its own (`engine.py` rule 2 - "a served press mints"). Without it the engine's serial moves and
            # the page's does not, so EVERY picture the queue pane publishes after the press arrives one epoch behind
            # and is refused - the pane keeps the frame it had while the session still closes the press on it, which
            # reads exactly as "the seek does not move the picture, but only on the Render Queue tab" (owner,
            # 2026-12-04; the same line is `engine mismatch event=press engine=yes page=no why=route` in the log).
            bump_generation()
            # The queue item is a finished file: the frame that lands answers the press, so the session watches
            # the same seconds the decoder is asked for (plan P4).
            target = fraction * duration
            tab._press_session().watch(target)
            # The same one-shot as the finished file's route, for the same reason: a walk from the nearest KEYFRAME.
            # Measured live on the owner's own 2880x2160 output (2026-12-03): a press at 14.968 s sits behind a 6.5 s
            # GOP, 1257 ms on the queue reader with four frame threads, and `ffmpeg -ss` answers that file's moments
            # in 580-748 ms. Asked only for the job's FINISHED output - a file still being written has no index yet,
            # so a decoder holding it is the only safe answer.
            fast = getattr(tab, "_seek_fast_frame", None)
            path = str(getattr(tab, "_queue_pane_path", "") or "")
            shown_output = str(getattr(tab, "_queue_pane_output", "") or "")
            if callable(fast) and path and path == shown_output and bool(getattr(tab, "_preview_paused", True)) \
                    and not _is_a_cheap_step(getattr(tab, "_queue_pane_position", 0.0), target, decoder):
                fast(path, target, QUEUE)
                _log(f"queue pane: one-shot asked for {target:.3f}s (the decoder repositions after the picture)")
                return True            # the one-shot takes the press; the decoder follows the picture
            try:
                decoder.seek(target)
            except Exception as exc:
                ticket.refused(f"queue-decode-failed: {exc}")
                _log(f"queue pane: seek failed ({exc})")
                return False
            return True                # the queue item's decoder took the press
        telemetry.decision_line("handover refused", ("queue", "queue-has-no-duration"),
                                why="queue-has-no-duration", route="queue",
                                duration=float(getattr(decoder, "duration", 0.0) or 0.0))
        ticket.refused("queue-has-no-duration")
        return False
    live = getattr(tab, "_live_tail", None)
    produced = tab._live_produced_fraction()
    clip = tab._clip_duration()
    # The instrument: every press says what it meant, in the units the answer will be checked against. One line per
    # press (a drag sends many), which is why the target is what is logged and not the fraction alone.
    _log(f"seek: press {fraction:.1%} of the strip (clip {clip:.3f}s, produced {produced:.1%}, "
        f"tail={'yes' if live is not None else 'no'}, preview={bool(getattr(tab, 'isPreview', False))})", level="debug")
    # Two edges, not one: the band is the RENDERER's progress (`currentFrame / max_value`) and the tail can only
    # serve what the muxer has FLUSHED - a preview at 60% whose file holds 20% refused every press between them
    # inside the tail ("not in the flushed file"), with the strip advertising the whole 60% as reachable (owner's
    # log, 2026-11-26: press at 8.164 s with produced=0.603, no seek record, the thumb stayed at 4.17 s).
    tail_edge = float(getattr(live, "produced_seconds", 0.0) or 0.0) if live is not None else 0.0
    tail_tolerance = 0.5 / max(1.0, float(getattr(tab, "fps", 0) or 0.0) or 24.0)
    past_tail = (live is not None and target_s is not None and tail_edge > 0.0
                 and float(target_s) > tail_edge + tail_tolerance)
    if (bool(getattr(tab, "isPreview", False))
            and owner.may_seek_any
            and (live is None or fraction > produced + 1e-6 or past_tail)):
        # Past the produced band there is nothing to show yet, so the pane paints the UNPROCESSED screen instead of
        # decoding a frame the render has not reached (2026-12-08). Asking the renderer for one frame there was the
        # old behaviour - it cost a model pass and showed a picture the export does not contain, over a strip whose
        # grey band says otherwise.
        if tab._request_display_seek(fraction, hold=True):
            bump_generation()
            name_display_painter(tab)
            return True                # the renderer will render that one frame
        telemetry.decision_line("handover refused", ("display", "no-process-or-unknown-length"),
                                why="no-process-or-unknown-length", route="display",
                                process="none" if idle else "alive", clip=f"{clip:.3f}")
        ticket.refused("no-process-or-unknown-length")
        _log("seek: refused - the running render cannot answer that press (no process, or the clip length is unknown)")
        return False
    if live is not None:
        edge = float(getattr(live, "produced_seconds", 0.0) or 0.0)
        if edge <= 0.0:
            telemetry.decision_line("handover refused", ("tail", "nothing-written-yet"),
                                    why="nothing-written-yet", route="tail", edge=f"{tail_edge:.3f}")
            ticket.decide(route="tail", answerable=False, why="nothing-written-yet")
            ticket.refused("nothing-written-yet")
            _log("seek: refused - nothing is written yet")
            return False                # nothing is written yet, so there is nothing to seek to
        target = fraction * tab._live_timeline(edge)
        # The tail maps a strip share onto ITS timeline (the clip length, or the flushed edge when it is unknown),
        # so the asked time it must be judged against is this one, not the ticket's whole-clip target.
        bump_generation()
        ping_source_half(tab, target)
        tab._press_session().watch(target)
        live.seek(target)
        ticket.decide(route="tail", answerable=True)
        _log(f"seek: tail asked for {target:.3f}s (published edge {edge:.3f}s)")
        return True                    # the tail took the target
    decoder = getattr(tab, "_preview_decoder", None)
    duration = float(getattr(tab, "_preview_duration", 0.0) or 0.0)
    if decoder is not None and duration > 0:
        ticket.decide(route="decoder", answerable=True)
        # The same landing instrument as the tail's: the session watches the time the decoder was asked for, and
        # the frame it publishes closes the press - not the page's timeout.
        bump_generation()
        target = fraction * duration
        ping_source_half(tab, target)
        tab._press_session().watch(target)
        # A PAUSED pane wants ONE still, and a keyframe walk on a long GOP costs seconds (the owner's own 4K output:
        # 2393-3232 ms at presses 4.7 / 13.3 / 14.8 s, keyframes at 8.43 s and 15.77 s). ffmpeg's own `-ss` answers
        # those moments in 580-748 ms, so the still is decoded from there and the decoder is repositioned BEHIND it
        # for playback's sake. A playing pane keeps the decoder alone: its frames are seconds apart from a walk.
        fast = getattr(tab, "_seek_fast_frame", None)
        playback_paused = bool(getattr(tab, "_preview_paused", True))
        path = str(getattr(tab, "_preview_playback_path", "") or "")
        if callable(fast) and playback_paused and path \
                and not _is_a_cheap_step(getattr(tab, "_preview_playhead", 0.0), target, decoder):
            # The still alone, and the decoder is repositioned AFTER the picture lands (`_paint_fast_frame`). Both at
            # once was measured on the owner's 2880x2160 output (2026-12-04): the two decoders reading the same 163
            # frames competed, the press closed on the decoder at 2535 ms, and the still arrived afterwards - the
            # one-shot paying for the walk twice over. Alone it answers that press in ~750 ms.
            fast(path, target, FILE)
            _log(f"seek: one-shot asked for {target:.3f}s (the decoder repositions after the picture)")
            return True                # the one-shot took the press; the decoder follows the picture
        decoder.seek(target)
        _log(f"seek: decoder asked for {target:.3f}s")
        return True                    # the file's own decoder took the target
    # EXPORT, third route: no tail and no file decoder, but a renderer is alive and publishing into the pane's
    # block. The strip's share becomes a newest-wins request - `(seconds, generation + 1)` - and the renderer
    # decodes that one frame through the model path and publishes it without writing it to the export. A request
    # only ever goes out while something renders; with no process the block is left alone (nothing would answer).
    # A PREVIEW with no usable block keeps today's refusal: its tail is all there is.
    if bool(getattr(tab, "isPreview", False)):
        telemetry.decision_line("handover refused", ("preview", "preview-without-a-block"),
                                why="preview-without-a-block", route="none", preview=1)
        ticket.refused("preview-without-a-block")
        return False                   # a preview's tail is all there is, and this press cannot reach it
    # An export press used to pass `hold=False` - "its feed keeps painting the moving band" - which is exactly what
    # the owner saw: the newest upscaled frame painted over his request and the marker dragged to the produced edge,
    # pause notwithstanding (2026-11-24). A press on a PAUSED pane parks on the requested picture; while playing it
    # stays a live follow, and the answer is one publication in the stream.
    if tab._request_display_seek(fraction, hold=bool(getattr(tab, "_preview_paused", False))):
        bump_generation()
        name_display_painter(tab)
        return True                    # the export's feed took the request
    # Nobody will answer: the render has finished (or never started), and an export has no file decoder behind
    # the pane. Refusing keeps the pane honest - it also clears the pending flag, because a parked pane that
    # waits forever for a picture is the "video became unavailable after the render" the owner reported
    # (2026-11-25). Reported instead of silent: the press was logged as decided and then vanished.
    # A REFUSAL DOES NOT TOUCH A LOAN IT DID NOT ASK FOR. This branch used to clear `_display_seek_pending` and
    # re-assert `wanted`, so a press nothing could answer cancelled the one-frame loan an EARLIER press had in
    # flight - the answer then arrived with its pending flag gone and was refused (2026-12-03 review). The loan is
    # cleared by its own answer (`_on_display_frame`) or by the pause toggle; `_request_display_seek` returns False
    # without setting it when there is nobody to answer.
    telemetry.decision_line("handover refused", ("export", "no-render-and-no-file-decoder"),
                            why="no-render-and-no-file-decoder", route="none",
                            process="none" if idle else "alive",
                            decoder="none" if decoder is None else "present")
    ticket.refused("no-render-and-no-file-decoder")
    return False


def request_display_seek(tab, fraction: float, *, hold: bool) -> bool:
    """Ask the running render for ONE frame at `fraction` of the clip; True when the request went out.

    The block holds one `(seconds, generation + 1)` slot, so a drag replaces its predecessor (newest wins) and the
    renderer decodes the requested timestamp between frames (`RenderVideo._seek_preview`), publishing it without
    writing it to the export. `_on_display_frame` paints it.

    `hold` is a PREVIEW press: its tail cannot pass a frame it has not produced, so the transport parks on the
    requested picture (and play hands the pane back, following the produced edge as before). An export's press
    does not park anything - its feed keeps painting the moving band.

    Returns False without writing anything when no block is attached, no process is alive, or the clip length is
    unknown: nothing would answer, so the seek slot is left alone.
    """
    reader = getattr(tab, "_display", None)
    if reader is None or not bool(getattr(reader, "attached", False)):
        # The ask did not go out and no press was touched: without this line the refusal lived only in the return.
        telemetry.decision_line("handover refused", ("display-ask", "no-block"),
                                why="no-block", route="display", attached=0, fraction=f"{float(fraction):.4f}")
        return False
    process = getattr(tab, "renderProcess", None)
    if process is None or process.poll() is not None:
        telemetry.decision_line("handover refused", ("display-ask", "no-process"),
                                why="no-process", route="display", attached=1, fraction=f"{float(fraction):.4f}")
        return False                # nothing would answer a request; the block is left alone
    clip = tab._clip_duration()
    if clip <= 0.0:
        telemetry.decision_line("handover refused", ("display-ask", "unknown-length"),
                                why="unknown-length", route="display", attached=1, clip="0.000")
        return False                # the timeline length is unknown, so a share cannot become seconds
    target = fraction * clip
    # The seek slot belongs to the reader's block; with a feed attached the write goes through the feed, which
    # is the object that owns "the pane asked for this generation" (newest wins, one slot).
    chain = tab._display_chain()
    if hold and not bool(getattr(tab, "_preview_paused", True)):
        # Park the transport on the frame it asked for. A playing tail would otherwise paint its own (produced)
        # frame over it a moment later; play resumes the follow from the produced edge, as before.
        tab._on_preview_pause_toggled(True)
    # ARM BEFORE THE WRITE. A held pane has `wanted` 0, and the renderer only PUBLISHES an on-demand frame while that
    # byte is set (`RenderVideo` gates the forced publish on it), while the generation is consumed when the channel
    # takes it. Writing the generation first therefore hands the ask to a channel whose publish gate is still shut:
    # the generation is spent, the picture never comes, the 1.5 s watch expires and the strip snaps back - and the
    # NEXT press works, because the lost ask left `_display_seek_pending` set (measured from the owner's log
    # 2026-12-07: press#1 lost at 1.871 s, press#2 answered in 561 ms; report in the research cell's REPORT.md).
    held_ask = hold or bool(getattr(tab, "_preview_paused", True))
    if held_ask:
        # The ask's ONE writer opens it here, before the block is written (see the paragraph above): the generation is
        # not known yet, and the engine hears the ask as one it could not name until the second call names it. The
        # byte is armed through the page's ONE writer (wave W4c2, B.6): a direct chain write would be a second writer
        # the engine never hears, and the next tick's clear would then contradict a byte nobody set.
        set_display_ask(tab, pending=True, fraction=fraction, why="press")
        arm_display_wanted(tab, True)
    generation = chain.request_seek(target)
    # ONE call for the slot's generation in both cases: a held ask is already open (the arm above) and this names the
    # generation it went out with; an export's un-held press names it too, without touching the ask.
    set_display_ask(tab, pending=True if held_ask else None, generation=generation or None,
                    fraction=fraction if held_ask else None, why="press")
    spot = getattr(tab, "_press", None)
    if spot is not None and spot.open:
        # "Can this be answered" is known now, in milliseconds: a produced frame exists or it does not. No stopwatch
        # - `answerable=0` with `why=target-past-produced-edge` is the explanation for a press that used to leave no
        # line at all (owner, 2026-11-24: four presses, produced=0.0000, nothing drawn, nothing logged).
        produced_s = float(tab._live_produced_fraction() or 0.0) * clip
        ahead = target > produced_s + 1e-6
        spot.decide(route="display", answerable=True, ahead=ahead,
                    why="decoded-on-demand" if ahead else None, generation=generation)
    if hold:
        # ASKED is its own fact now: the press's target is recorded by the ask's one writer before any answer exists.
        set_display_ask(tab, pending=None, asked_moment=float(target), why="held-press")
        # The pane is parked on that frame, so the legacy SHOWN mirror moves through ITS one setter as well. A reader
        # that only wants the picture's moment keeps answering the same number as before the split.
        from ..port import PreviewHostPort

        PreviewHostPort(tab).set_shown_moment(float(target), why="held-press")
    _log(f"seek: requested {target:.3f}s (generation {generation}) from the running render", level="debug")
    return True


def settle_display_answer(tab, *, landed_gen: int | None, landed=None,
                          landed_time: float | None = None,
                          turnaround_ms: float | None = None, now: float | None = None) -> bool:
    """Close an open display press on the picture it ACTUALLY painted, named by that picture's generation.

    The on-demand route used to leave its press open after the renderer published the answer: its decide line existed
    and the backend's stage line existed, but the pane had no close line for `seek_profile` to join (E1, 2026-12-01).
    This is that route's settlement entry point, called with the frame the painter handed to the pane and the seek
    generation that frame answers - never with a frame or generation reconstructed from the tab's current state.

    Fails closed: no line for a press that is already closed (refused, superseded, abandoned, or settled), none when
    the frame cannot name its generation (a streaming picture, not an answer), and none when the generation is OLDER
    than the one the press asked for (a stale picture). The known fields are written; unknown ones stay absent.
    """
    spot = getattr(tab, "_press", None)
    if spot is None or not spot.open or getattr(spot, "route", None) != "display":
        return False
    asked = getattr(spot, "generation", None)
    if asked is None or landed_gen is None:
        return False
    try:
        answered = int(landed_gen)
        if answered < int(asked):
            return False                     # a picture for an older request cannot answer this press
    except (TypeError, ValueError):
        return False
    if turnaround_ms is None:
        pressed_at = getattr(tab, "_seek_pressed_at", None)
        if pressed_at is None:
            return False                     # no honest start: never invent a turnaround
        moment = time.perf_counter() if now is None else float(now)
        turnaround_ms = max(0.0, (moment - float(pressed_at)) * 1000.0)
    closed = spot.close_display(landed=landed, landed_gen=answered, landed_time=landed_time,
                                turnaround_ms=turnaround_ms)
    if closed:
        close_press(tab, why="settled")
        set_display_ask(tab, pending=None, generation=None, why="settled")
    return bool(closed)


def _is_a_cheap_step(position, target: float, decoder) -> bool:
    """Whether this press is a drag step the decoder answers on its own (see `decode.forward_walk_is_cheap`)."""
    try:
        fps = float(getattr(decoder, "fps", 0) or 0) or 24.0
        current = float(position or 0.0)
    except (TypeError, ValueError):
        return False
    return forward_walk_is_cheap(current, float(target), 1.0 / max(1.0, fps))
