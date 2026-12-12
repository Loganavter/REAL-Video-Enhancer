"""Job use cases: the one result-generation token, and the render-end hand-over.

What this module owns:

* `next_result_generation` - the ONE token that says "which render/file/seek is current". It is minted only by a
  landing site (a new job, a new file, a seek that was actually asked for), never by an attempt that was refused,
  and it clears the compare register because a stale source is exactly as wrong as a stale result;
* `on_job_finished` - what happens after the job's painters are stopped: a preview opens its finished file HELD at 0 s;
  a successful export hands its finished file to the pane the same way - held at 0 s - or keeps the last painted frame
  when there is no readable file. Neither starts playing (owner, 2026-12-02): playback is the transport's Play and
  nothing else. The thread code (`renderToPipeThread`) and the queue's own state stay in the tab; this function only
  performs the hand-over.

What it may NOT touch: threads (no start/stop), widgets (no signal, no picture write), or any state of its own.
Every helper it calls is a method with its current name on the tab.
"""

from __future__ import annotations

from ..host import hold
from ..port import PreviewHostPort

__all__ = ["next_result_generation", "on_job_finished", "set_open_position"]


def set_open_position(tab, position, *, why: str) -> None:
    """POSITION intent for the file a hand-over is about to open - the hand-over's one write of its own field.

    This is a different fact from SHOWN (`_preview_playhead`, written only by `port.set_shown_moment`) and from
    ASKED (`_preview_asked_moment`, written only by `use_cases.seek`). `FileBridge.start` reads this field when it
    decides where a paused decoder stands; a file a person opens with no hand-over leaves it unset and keeps the
    pane's current SHOWN moment. `why` names the branch that chose the position.
    """
    tab._preview_open_position = float(position)


def _log(message: str) -> None:
    """Write one line through the preview package's own seam (`diagnostics`), importable without the app's deps."""
    from ..diagnostics import log

    log(message)


def next_result_generation(tab) -> int:
    """Start a new result generation: a render/file/seek changed, so the previous pictures are not answers.

    Returning it lets every producer in this generation stamp its offers with the same number; the pane refuses
    anything older than what it holds, and the register is emptied because a stale source is exactly as wrong as a
    stale result. Call it only where something actually landed - a refused press must be a no-op (audit §6.3).
    """
    port = PreviewHostPort(tab)
    tab._result_generation = port.minted(port.generation() + 1)
    # No producer is re-stamped here. An instance's `instance_id` is issued at construction and never changes, so a
    # superseded producer's queued frame is refused by INSTANCE, not by a generation that mints per press. A mint
    # only moves the RESULT fence (`_result_generation`); an INPUT picture's epoch is the pane's current number,
    # written for the record and never used as its gate (the 2026-12-12 killed-pass regression).
    register = port.source_register()
    if register is not None:
        register.clear()
    return tab._result_generation


def on_job_finished(tab) -> None:
    """The render-end hand-over: decide what the finished job leaves on the pane.

    A PREVIEW job repaints from its own finished file a moment later: the queue it set aside is restored and the file
    is opened HELD at 0 s. An EXPORT whose render succeeded hands the output file to the pane HELD AT THE POSITION THE
    RENDER STOOD ON - the owner's own earlier decision ("the finished file is the pane source, held at the position the
    render stood on", 2026-11-25), which this change does NOT touch; what today's request removes is the PLAYBACK, not
    the position. An unreadable output keeps the last painted frame.

    NOTHING here starts playback (owner, 2026-12-02: "не включать автоматическое воспроизведение. Просто сик на 0
    секунде"). A hand-over opens a decoder that STANDS at 0 (`_start_preview_playback` seeks when the transport is
    paused); the only thing that starts the media-rate player is a press on the transport's Play
    (`transport.on_preview_pause_toggled`). The tab-switch and queue hand-back rules are unchanged - they already pause.

    The failure flag is recomputed from the tab's own return codes rather than passed in, so the function answers
    "did this job finish successfully" from the state the tab already owns.
    """
    tab._restoreQueueAfterPreview()
    # `pane_keeps_its_frame` is imported here, not at module level: `render_job` imports THIS module, and the predicate
    # is that module's, so the call is made after both are loaded. One rule, not a second copy of "what is complete".
    from ...jobs.render_job import pane_keeps_its_frame

    port = PreviewHostPort(tab)
    completed = pane_keeps_its_frame(port.return_codes(), failures=port.pass_failures())
    if port.render_options().isPreview:
        if not completed:
            # Name the pass's own return codes and the outcome: nothing was handed over, so the pane keeps its frame.
            # One line per distinct code set, in the `handover refused` vocabulary the other guards already use; the
            # `completed` rule above stays exactly as it was (W7).
            codes = tuple(port.return_codes())
            from ..transport import telemetry  # local: keep the pinned mint line above at 52
            telemetry.decision_line("handover refused", ("not-completed", str(codes)),
                                    why="not-completed", codes=list(codes), pane_frame="kept")
            # A STOPPED PREVIEW HAS NO FILE OF ITS OWN: its output is a PARTIAL file, and opening it put a fragment on
            # the pane - the frames its attempt produced, then the plate past the killed edge - presented as the clip
            # (measured 2026-12-11). What the pane shows instead is the job's INPUT, held: `_clear_incomplete_job_pane`
            # does that, a few lines later in `finish`, and this branch must not open the partial file in between.
            _log(f"preview: the pass stopped before its clip was complete ({list(port.return_codes())}); "
                 f"its output is not handed to the pane")
            return
        # The still at 0 s: the playback decoder stands where the hand-over tells it to, so set the POSITION and
        # the hold before opening it. SHOWN is mirrored through its one setter for the strip and Play.
        hold(tab, True)
        set_open_position(tab, 0.0, why="preview-hand-over")
        PreviewHostPort(tab).set_shown_moment(0.0, why="hand-over")
        # The hand-over opens the job's OWN finished output: a RESULT, gated on the epoch and the instance that
        # produced it. This is the one-shot TOKEN, consumed once by `port.playback_origin`; the STABLE file stamp
        # is decided by `FileBridge.start` and lives under `_preview_file_origin`.
        tab._preview_playback_token = "RESULT"
        tab._start_preview_playback(port.render_options().outputPath)
        return
    # The page's ONE verdict (computed above from the pass's own exit codes) answers the export too: an export whose
    # pass did not complete has a PARTIAL file, and the page's clear below puts the job's INPUT up instead. This branch
    # used to re-spell the exit-code rule with `userKilled` as an exception, so a stopped export opened its fragment
    # for a moment before the clear took it away - a second answer to the question `pane_keeps_its_frame` owns.
    if not completed:
        return
    # The export is done, and its pane had NO source after this point: the display feed is released, the tail
    # was stopped, and `_request_display_seek` refuses a press because no process will answer it. That is why
    # "the last seeks do nothing on a fully rendered file" (owner, 2026-11-25). The finished file becomes the
    # pane's source, HELD WHERE THE RENDER STOOD: the strip scrubs it, Play runs it at the media rate (the decoder
    # paces by PTS), and the picture is the real output rather than the last live frame. The POSITION is the 2026-11-25
    # decision and stays; only the playback is gone (owner, 2026-12-02).
    output = str(getattr(port.render_options(), "outputPath", "") or "")
    try:
        import os as _os

        readable = bool(output) and _os.path.exists(output) and _os.path.getsize(output) > 0
    except Exception:
        readable = False
    if readable:
        # The render's own position, NOT 0: a person who rendered to the end expects the finished file where the
        # render stopped (owner, 2026-11-25). Today's request is the hold, not the position. Measured live
        # (2026-12-02): the hold leaves `_preview_playhead` at 0 for a paused export, so a hand-over that read the
        # playhead alone opened a 60 s render at frame 0; the produced counters are the render's own answer.
        hold(tab, True)
        # THE MOMENT ON SCREEN WINS (owner, 2026-12-04: "по концу рендера он сам по себе сикается ... а не сохраняет
        # тот, что был"). A person who scrubbed to 10 s while the render still wrote expects the finished file where
        # their picture was, and that picture IS the playhead - the pane stamps it on every frame it paints, whichever
        # route painted it. The render's PRODUCED edge is the fallback, and it is the right one for the case that made
        # this rule exist: a hold can leave the playhead at 0 with the render at 100 %, and a hand-over at 0 then
        # opened a completed 60 s render at frame 0 (2026-12-02). Zero is what a pane with nothing named answers, and
        # only then does the edge speak.
        edge = None
        try:
            fraction = float(tab._live_produced_fraction())
            duration = float(tab._clip_duration())
            if fraction > 0.0 and duration > 0.0:
                edge = fraction * duration
        except Exception:
            edge = None
        playhead = port.playhead()
        if playhead > 0.0:
            position, source = playhead, "the pane's moment"
        elif edge is not None:
            position, source = edge, "the produced edge"
        else:
            position, source = 0.0, "zero"
        set_open_position(tab, position, why="export-hand-over")
        PreviewHostPort(tab).set_shown_moment(position, why="hand-over")
        # Same hand-over rule as the preview branch: this is the job's own finished output, a RESULT. The token is
        # one-shot - the port consumes it when `FileBridge.start` asks, so a later file a person opens stays INPUT.
        tab._preview_playback_token = "RESULT"
        # The instrument for "it jumps to the start at the end of a render": the inputs the position is chosen from, so
        # the next session reads the decision instead of replaying it.
        try:
            _log(f"preview: hand-over position={position:.3f}s "
                 f"(playhead {playhead:.3f}s, produced edge "
                 f"{'-' if edge is None else format(edge, '.3f')}s, source={source})")
        except Exception:
            pass
        tab._start_preview_playback(output)
        tab._sync_preview_transport()
        _log(f"preview: the finished file is the pane's source ({output}); held where the render stopped, "
             f"the strip scrubs it")
    else:
        _log(f"preview: no finished file to hand the pane ({output!r}); the last painted frame stays")
