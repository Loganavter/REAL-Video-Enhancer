"""The previewer's engine: one pure `step(state, event)`, no Qt, no page, no I/O (plan P3).

Why this module exists. The previewer's decisions are spread over four places today: `owner.owner_of` answers who
paints, `session.PreviewSession` answers whether a press was answered, the page's frame slots answer whether a picture
is allowed, and `_preview_paused` is written from the GUI, the render worker and the job controller. Every one of them
answers a slice of one question - "given that this happened, what may the pane show now?" - and the audit records are
the places where two slices disagreed for a frame: two painters on one pane (`3791f9e8`), the thumbnail undoing a seek
(`48455ff9`), the queue hand-back (`f17cbfff`), the one-frame loan (`b3e4b7b1`).

`step(state, event)` is that question as ONE function over ONE frozen state and ONE event, returning the next state
plus the effects a caller must perform. The page ADOPTS it (3f steps 1-2): a picture's admission is the engine's verdict
(`PreviewHost.decide`, asked at both result funnels and inside the display bridge) and the sink's painter name is
`state.source`. The events whose effects the page performs itself are still only OBSERVED (`PreviewHost.observe`), and a
disagreement between the two sides is what `shadow` writes to `preview-log.txt` (`engine mismatch`).

No Qt, no page, no clock, no I/O: `state` is built from the page's raw facts by its caller, an event is one frozen
dataclass per real thing that happens, and an effect is a frozen dataclass whose `kind` names the log line. That is
what makes the rules below a table a test can read.

The rules, and where each comes from:

1. **Acceptance is serial equality plus source equality.** A frame is admitted only when `event.serial == state.serial`
   AND `event.source == state.source` - the frame's own passport, checked against the pane's (plan P2). A refused
   picture is a NO-OP: the SAME state object and no effect - a refusal has nothing to undo and nothing to say.
2. **A served press mints; a refused press is not a press.** `Press(served=True)` mints the epoch after the one the
   press was made under and returns `SetSerial`; a press no route could answer returns the same state and no effects.
   A refused press must not bump the serial (the passport would then admit a frame the press never asked for) and must
   not clear a pending loan (S0-D: a refusal used to clear the loan flag it shared, cancelling an unrelated ask).
   A press is not the only mint: the page mints a result generation where IT landed (a hand-over to a finished file, a
   file opening) and says so with `SerialMinted(serial)` - the engine's serial follows that too, never backwards.
3. **A held pane paints one frame per ask.** While `paused`, a frame is admitted only when it answers the outstanding
   ask (`loan_pending`, `loan_source`, `loan_seek`, `loan_target`) - the one-frame loan of `b3e4b7b1` - or when it is
   the first picture of a source that was just opened (`open_frame`, `SourceOpened`): a decoder publishes its own
   open/seek frame while the transport already holds, and the page admits exactly that one. A streaming frame is
   refused and the loan stays pending, so the ask outlives the publications that arrive instead of it. The loan lives
   only while paused: a resume drops it, because a frame that answers it while playing would be admitted anyway and a
   stale flag would later admit one streaming frame for free.
   The answer itself is judged by the page's ONE comparison (`preview.decision.may_paint`, which the pane, the sink
   and the display route all ask): a picture of an older epoch is not this pane's
   (rule 1), an answer naming another seek generation is not this ask's, and a moment older than the picture on
   screen by more than half a frame is a picture the pane has already passed.
4. **A tab switch moves the pane and never starts it.** `TabChanged(queue_shows_item=True)` makes the queue the
   painter (`QUEUE`) and holds; leaving restores what the queue covered - `FILE` when the job's file is readable,
   `FEED` while a render can feed it - and holds. A switch is never a play.
5. **A clear empties the picture, the ask, and the painter it named.** `Cleared()` drops `has_picture`/`moment`, the
   open-frame allowance, the outstanding loan - and, because the page's clear drops the SINK's painter as well, the
   source, which becomes `NONE`. `serial` is untouched: only a mint moves an epoch. What may paint after a clear is
   what the page asks for next, and that is a tab switch, a start or an owner read - each of which names a painter. An
   ask does not: `LoanAsked` records a loan, it does not name who paints.
   That is what the page does: `ProcessTab._clear_pane` is only reached where NOTHING may paint (the empty Render
   Queue field, whose `_queue_field_is_empty` refuses every publication; an item that would not open; no render owner
   at all), it drops the sink's painter (`PreviewSink.clear`: `_current_source = None`) and the pair
   (`VideoPreviewSurface._accept_result(None)`), whose SOURCE half is then refused until a result is offered again
   (`preview/pair.py`, `_cleared`/`_cleared_moment`). An ask that outlived the picture would admit exactly the frame
   `_queue_field_is_empty` refuses.
   The PANE's own result gate has no cleared latch - the moment rule measures only against the picture on screen, and
   a clear leaves none - so a result of the same generation would still be accepted INTO the widget. The
   refusal modelled here is the page's, not the widget's; the source-half latch is a third mechanism the engine has no
   event for. The tests name all three so a later pass does not have to rediscover them.
6. **A finish is a hand-over, not a replay.** `JobFinished(readable=True, completed=True)` - a file is there AND the
   pass finished its clip - makes the finished file the source, holds the pane, and leaves `moment` where the picture
   stood (the owner's hand-over rule): the one frame it asks for is asked FOR that moment, so a decoder that answers it
   does not move the picture. A pass that did not complete (killed from outside, cancelled, crashed) still leaves a
   PARTIAL file at the output path, so `readable` alone is not a result: the hand-over needs the page's `completed`
   verdict, and anything else keeps the last state.
7. **Two counters never lie.** `serial` never decreases and `moment` changes only on an admitted frame, on the pane's
   own report of the picture it ACCEPTED (`FrameShown` - the pane can refuse an admission, and the baseline belongs to
   the screen), or on an explicit clear: a job start, a press, a tab switch, a mint, an open and a pause all leave the
   picture where it stood.
8. **A start names what EXISTS, and a tail that is built names itself.** `JobStarted` is emitted when the pane is
   handed a new job, which is before the tail thread exists - so a start names the display block when that block may
   serve the job (the feed's permission is the page's, `owner.may_paint`), and `NONE` otherwise. The tail is named by
   the tail: `TailChanged(available=True)` when `TailBridge.ensure` builds the loop, `TailChanged(available=False)` on
   its failure and on its stop. Before this, a preview's start named `TAIL` on the strength of `rendering` alone; with
   no tail started (or a tail that failed to build) a press inside the produced band wrote a display ask
   (`use_cases/seek.py`) that no gate could admit, and the press was abandoned at 1.5 s with the pane empty
   (`producer-surface.md` §D, D2). The start's `display_attached` is only a SNAPSHOT (the block can appear tens of
   seconds after `Popen`): `DisplayAttached` keeps the fact live, and a block that appears while `source` is still
   `NONE` is the painter the phase and the tail's fallback read (B.8).
9. **The phase is the engine's reading of the clip's numbers.** `Progressed` carries what only the page can see - how
   much of the clip is produced, how long it is, how far a press may reach, where the transport stands, the frame
   clock, whether anything is showable, and whether the shown item failed - and `EngineState.phase` names
   `IDLE`/`READY`/`PLAYING`/`BUFFERING` from them. `BUFFERING` is a growing file (`source is TAIL`) that is playing
   with the transport at the produced edge: `produced < duration` (there are frames still to write) and the playhead
   no further than half a frame behind the reach. It is the ONE place that name is returned (wave W4c1); `CLOSED` is
   the pane's lifecycle latch and stays the controller's. The page still owns every fact; only the decision moved.

An ask the page CLOSES without an answer (`start_loan`, `clear_pending`, a transport toggle) says so
(`LoanClosed`): the page's field and the engine's loan are one fact read twice, and a close that reached only the page
left the engine's copy for the next picture to read.

`source_preview` (B.5) is the third fact the engine keeps only to STOP a second reading. A queued item whose job has
written no output, with the render idle, is played as its own source: the file exists in full, so the reach is the
clip's length and no moment of it is "not processed yet". The page owns the rule (it alone sees the queue's fields and
the render's state) and announces the answer (`SourcePreview`); `reachable()` reads the engine's copy. Before this, the
page's ceiling said "the whole clip" and the engine's own reach said "nothing exists" for the same pane.

The loan also carries the SEEK GENERATION it went out with (`AskLoan.seek`, `EngineState.loan_seek`) and the moment
it asked for (`loan_target`), because the page's held pane admits only the picture its ask names - and a moment it has
not passed. The ask is a fact the page WRITES, so the page announces it (`LoanAsked`): `_request_display_seek` (the
frame-0 ask of a start, and every press) and `_renew_start_loan` (each re-ask writes a NEW generation) both name the
generation that went out. An ask the page could not name (a block that answered no generation) carries `None`, and
then the MOMENT is the evidence: the display route names every picture it publishes, so a streaming frame (`None`)
still answers no ask, and a named one is admitted only at or after the moment that was asked for - which is the
pane's own moment rule (a moment older than the picture, or than the ask, is a picture already passed).

`EngineState.covered` is the one field the rules need that the page has no name for yet: `source` becomes `QUEUE`
while the queue tab shows its item, so "what leaving restores" has to be remembered somewhere else. It carries the
same `Source` enum - it is not a new boolean describing a picture (the moratorium, `harness/docs/CODE_PATTERNS.md` §11
"ask the pane; do not add a flag"), it is "which source the queue tab is covering".

The renderer's request byte is the one effect the page PERFORMS (B.6): `Wanted(page_wants)` reports the owner table's
answer and `SetWanted` answers the byte to write, because "nobody may paint" and "the queue field is empty" are the
engine's facts and the page's byte was set before its own clear. Every other effect stays the engine's own reading.

Every source change made while held asks for exactly one frame of the new source (`AskLoan`) - that follows from rule
3 rather than adding to it: a held pane can only ever paint through the loan, so a switch that did not ask would leave
the pane blank until the next press.

The page imports this module: `ProcessTab` builds one `PreviewHost` per page and the host owns that page's engine, so a
verdict given here is the shipped decision, not a second opinion beside it. `PreviewHost.decide` has two answers,
`True` and `False`; a page with no engine raises `NoPresenter` (wave W3b removed the old `None` = "keep the page's
gates" answer, which a hand-built double could take silently).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from . import decision
from .arbiter import Verdict, decide_pane
from .session import SEEK_SLACK
from .state import PreviewPhase, frame_interval
from .transport import telemetry

__all__ = [
    "AskLoan",
    "Clear",
    "Cleared",
    "DisplayAttached",
    "Effect",
    "EngineState",
    "Event",
    "FrameArrived",
    "FrameShown",
    "JobFinished",
    "JobStarted",
    "LoanAsked",
    "LoanClosed",
    "OwnerNamed",
    "PauseToggled",
    "Press",
    "Progressed",
    "SerialMinted",
    "SetPaused",
    "SetSerial",
    "SetSource",
    "SetWanted",
    "Source",
    "SourceOpened",
    "SourcePreview",
    "TabChanged",
    "TailChanged",
    "Wanted",
    "pane_verdict",
    "phase_of",
    "plate_stands",
    "step",
]


class Source(str, Enum):
    """Who may paint the pane. A `str` enum so a log line and a control-channel answer read as the word itself.

    `NONE` = nobody may paint (`owner_of`'s `PreviewBackendKind.NONE`); `FEED` = the export's display block;
    `TAIL` = the file-following reader of a render that is still writing; `FILE` = a finished file's own decoder
    (a preview or the queue item's); `QUEUE` = the queue tab's own item, which owns the pane while its tab is current.
    """

    NONE = "none"
    FEED = "feed"
    TAIL = "tail"
    FILE = "file"
    QUEUE = "queue"


@dataclass(frozen=True)
class EngineState:
    """Everything the previewer's next decision needs, and nothing else.

    * `source` - who may paint now (rule 1 compares a frame's source against it);
    * `serial` - the mint of the current epoch: raised by a served press and by the page's `SerialMinted`, never
      decreased;
    * `paused` - the transport is holding; a held pane admits only the one-frame ask or an opened source (rule 3);
    * `loan_pending` / `loan_source` / `loan_seek` / `loan_target` - one frame was asked of `loan_source`, answering
      seek generation `loan_seek` (`None` = an ask the page could not name) at content time `loan_target` (`None` =
      wherever it stood), and no frame has answered it yet;
    * `half_frame` - the pane's own tolerance (`VideoPreviewSurface.source_half_frame_s`, half of its learned result
      cadence): an answer further behind the picture on screen than this is a picture the pane has passed;
    * `open_frame` - the source of a decoder that was just opened: its own first picture may paint once (rule 3);
    * `has_picture` / `moment` / `picture_serial` - a picture is on the pane, where in content time it is, and the
      epoch it was minted in. `moment` moves only on an admitted frame, the pane's own accepted picture (`FrameShown`)
      or an explicit clear (rule 7), and
      `picture_serial` is what makes the pane's "older than the picture" gate an IN-EPOCH rule: a mint resets the
      pane's baseline (`VideoPreviewSurface._accept_result` drops its shown moment when the generation rises, and
      `FrameArrived.half_frame` carries the pane's own tolerance so the two use one rule - wave W4b);
    * `covered` - the source the queue tab covers, i.e. what leaving the queue tab restores (rule 4). It is `NONE`
      whenever no tab switch is covering anything.
    * `produced` / `duration` / `reach` / `playhead` / `fps` - the clip's own numbers as the page reports them
      (`Progressed`): how much the backend has produced, how long the clip is, the furthest moment a press may ask for
      (`None` = the produced edge), where the transport stands and the frame clock the edge's half frame comes from.
      They are the phase's inputs and nothing else; the engine does not paint from them.
    * `showable` - the page's "something can be shown or answered" (`ProcessTab`'s `has_picture`: a frame is up, a
      painter exists, or a render can answer). It is NOT `has_picture`, which is "an ADMITTED picture is on screen";
      the phase's IDLE is the page's broader question. `None` = "not reported": the engine then reads `has_picture`.
    * `failed` - the shown queue item's job ended in failure (B.4). A fact the caption reads; nothing derives from it.
    * `source_preview` - the pane is playing a QUEUED item's OWN source because nothing is being rendered (B.5): the
      item's file exists in full while the job that would upscale it has written nothing, so every moment of it is
      reachable and none of it is "not processed yet". It is the page's fact (`ProcessTab._queue_source_preview`: the
      item has no output AND the render is idle), announced once per push; `reachable()` is the reading that needs it.

    The phase is a READING, not a field: `phase()` derives it from the facts above, so there is no second copy to keep
    in step (wave W4c1).
    """

    source: Source = Source.NONE
    #: The queue tab owns the field but shows NO item: the sink is named `queue` (the owner table does the same) and
    #: nothing may paint until an item fills the field or another painter is named. Without this fact step 1 of 3f
    #: either refused the name (`engine=queue page=feed`) or admitted a picture the page's gate refuses.
    queue_empty: bool = False
    serial: int = 0
    paused: bool = True
    loan_pending: bool = False
    loan_source: Source = Source.NONE
    loan_seek: int | None = None
    loan_target: float | None = None
    half_frame: float = 0.0
    open_frame: Source | None = None
    has_picture: bool = False
    moment: float | None = None
    picture_serial: int = 0
    covered: Source = Source.NONE
    #: The display block may feed THIS job's pictures (`JobStarted.display_attached and rendering`). It is what a
    #: tail that fails to build falls back to (rule 8): the block can answer a press while the file cannot be read.
    #: `JobStarted` is a snapshot; `DisplayAttached` keeps it live, so a block that attaches after the start is still
    #: the painter the fallback and the phase can name (B.8).
    feed: bool = False
    #: The clip's numbers (`Progressed`), the phase's inputs - see the class docstring.
    produced: float = 0.0
    duration: float = 0.0
    reach: float | None = None
    playhead: float = 0.0
    fps: float = 0.0
    showable: bool | None = None
    failed: bool = False
    #: The pane plays a queued item's own SOURCE while nothing renders (B.5). Its own file exists in full, so the
    #: whole clip is reachable - unlike an item whose job is mid-pass, where nothing of it is produced yet.
    source_preview: bool = False
    #: The renderer's request byte as the engine last answered it (B.6): should the display block stage a picture right
    #: now? Written by `Wanted` (the page's own owner read) and silenced by a clear - the byte's one place is the effect
    #: `SetWanted`, which the page writes through one method.
    wanted: bool = False

    def reachable(self) -> float:
        """The furthest content time this backend can show: the reported reach, else the produced edge.

        The same fallback `PreviewState.seekable_ceiling` makes; the phase's edge question and a press's ceiling are
        readings of one number, so the engine does not invent a second one. A SOURCE PREVIEW is the exception
        (B.5): its item's file exists in full while the upscaler has produced nothing, so the reach is the clip's
        length - the page's own ceiling (`ProcessTab._preview_seek_ceiling`) answers the same number, and the fact
        is on the state so the two readers cannot disagree.
        """
        if self.reach is not None:
            return max(0.0, float(self.reach))
        if self.source_preview:
            return max(0.0, float(self.duration))
        return max(0.0, float(self.produced))

    def pictured(self) -> bool:
        """Whether there is anything to show: the page's report, else the engine's own admitted picture."""
        if self.showable is not None:
            return bool(self.showable)
        return bool(self.has_picture) or self.source is not Source.NONE

    def not_ready(self) -> bool:
        """This state's plate answer (rule 10) - the dark screen and its sentence, or neither."""
        return plate_of(
            source_preview=self.source_preview,
            failed=self.failed,
            has_picture=self.has_picture,
            produced=self.produced,
            duration=self.duration,
            playhead=self.playhead,
            fps=self.fps,
        )

    def phase(self) -> PreviewPhase:
        """This state's phase, derived (rule 9) - `IDLE`/`READY`/`PLAYING`/`BUFFERING`."""
        return phase_of(
            pictured=self.pictured(),
            playing=not self.paused,
            growing=self.source is Source.TAIL,
            produced=self.produced,
            duration=self.duration,
            reach=self.reach,
            playhead=self.playhead,
            fps=self.fps,
        )


def phase_of(*, pictured: bool, playing: bool, growing: bool, produced: float, duration: float,
             reach: float | None, playhead: float, fps: float) -> PreviewPhase:
    """The ONE phase rule (rule 9), over plain facts so the engine's state and the view state read the same table.

    `pictured` is "something can be shown or answered", `playing` the inverse of the hold, `growing` "this is a file
    still being written" (only a tail has a produced edge), and `reach` the furthest moment the backend can show
    (`None` = the produced edge). `BUFFERING` is playing a growing file with frames still to write and the transport no
    more than half a frame behind the reach - the pane is at the edge, waiting. `CLOSED` is deliberately not here: it
    is the pane's lifecycle latch (the controller's), not a reading of the clip.
    """
    if not pictured:
        return PreviewPhase.IDLE
    if not playing:
        return PreviewPhase.READY
    if growing and float(duration) > 0.0 and float(produced) < float(duration) - SEEK_SLACK:
        ceiling = max(0.0, float(produced) if reach is None else float(reach))
        # `decision.older_than` is the one comparison: "the playhead is not more than half a frame behind the edge".
        if not decision.older_than(playhead, ceiling, frame_interval(float(fps)) / 2.0):
            return PreviewPhase.BUFFERING
    return PreviewPhase.PLAYING


def _plate_fact(*, source_preview: bool, failed: bool, has_picture: bool, produced: float,
                duration: float, playhead: float, fps: float) -> bool:
    """Whether the dark screen stands, as a FACT fed to the pane verdict - never a second answer.

    A moment past the produced band (or nothing produced at all) stands; so does a pane holding no picture while
    the output is still being made. A SOURCE PREVIEW is the exception - its item's own file exists in full - and a
    CRASHED pass cancels the exception (measured 2026-12-12: `job=Failed` -> a 12 s queue decode over a stale frame).
    """
    # One expression, not a ladder: the row-cover contract measures every rule function's branches, and this is a
    # reading the table never executes from `step()`. Its four cases are pinned by test_unprocessed_preview.py.
    duration = max(0.0, float(duration))
    produced = max(0.0, float(produced))
    return (not (bool(source_preview) and not bool(failed))
            and duration > 0.0
            and (produced <= 0.0
                 or max(0.0, float(playhead)) > produced + frame_interval(float(fps))
                 or ((not bool(has_picture)) and produced + 1e-6 < duration)))


def pane_verdict(*, source_preview: bool, failed: bool, has_picture: bool, duration: float,
                 band_s: float, askable_s: float, moment_s: float = 0.0,
                 fps: float = 0.0, source: str | None = None, appearance: bool = True) -> Verdict:
    """ONE answer for the plate, the band and the ceiling: the engine's side of `decide_pane`.

    `band_s` (what is produced), `askable_s` (what the pane can actually show - a live render's produced edge, a
    finished file's whole clip, a source-preview read's whole clip) and ``plate`` (whether the dark screen stands)
    go into the table as named facts and come back in ``Verdict.inputs``. The page FORMATS those three values; it
    never derives a second band, ceiling or plate. A caller holding only plain facts uses `plate_of`, which supplies
    the same reach `EngineState.reachable()` reports as this input.
    """
    band = max(0.0, float(band_s))
    ceiling = max(0.0, float(askable_s))
    plate = _plate_fact(source_preview=source_preview, failed=failed, has_picture=has_picture,
                        produced=band, duration=duration, playhead=moment_s, fps=fps)
    # When the dark screen stands it IS the painter, whatever picture the pane still holds behind it (a stale
    # frame over an unproduced moment is the case study). The page names a source picture; the verdict owns the
    # plate and replaces that name when the plate wins.
    painter = "none" if plate else (source if source else ("file" if has_picture else "none"))
    verdict = decide_pane({
        "appearance": bool(appearance),
        "pass_failed": bool(failed),
        "picture": True if has_picture else None,
        "plate": plate,
        "moment_s": float(moment_s),
        "askable_s": ceiling,
        "band_s": band,
        "source": painter,
    })
    # THE pane line: the plate, the band and the askable ceiling are the verdict's inputs, the other rules that
    # matched are its candidates, and its winner is the rule the page acts on. Deduped on (pane+moment, winner), so
    # a tick that holds the same answer is silent and a changed verdict speaks.
    # `t=` is the moment the pane stands on, the same number the verdict compares against `askable_s`.
    telemetry.arbitrate(f"pane t={float(moment_s):.3f}",
                        inputs={name: verdict.inputs.get(name) for name in ("band_s", "askable_s", "plate")},
                        candidates=verdict.candidates,
                        winner=verdict.winner, code=verdict.code)
    return verdict


def plate_stands(verdict: Verdict) -> bool:
    """Format ONE verdict into the boolean the dark screen and the caption act on.

    A refusal that stands over a moment (`position-unprocessed`), a failed pass or a paint of the plate itself
    means "not ready"; a plain empty pane (`no-picture`) and a painted picture do not. Only the winner and its
    code are read - no band, ceiling or plate is recomputed here.
    """
    return (verdict.code in ("pass-failed", "position-unprocessed", "no-appearance")
            or verdict.painter == "plate")


def plate_of(*, source_preview: bool, failed: bool, has_picture: bool, produced: float, duration: float,
             playhead: float, fps: float) -> bool:
    """THE one "the pane is not ready" rule (rule 10): the dark screen and its sentence, or neither.

    Its body is a delegation now: plate, band and ceiling are three outputs of ONE `decide_pane` verdict, so this
    name stays for the callers holding only plain facts (the engine's state, the controller's fallback, the Qt-side
    reader) and cannot disagree with the page's single push. The fact the verdict reads - a moment past the band,
    an output still being made with no picture, a source preview or a failed pass - lives in `_plate_fact`.
    """
    # The plain-facts caller's reach is the produced edge, or the whole clip for a source preview: the same reading
    # `EngineState.reachable()` reports. It is an INPUT to the verdict, never a second verdict of its own.
    askable_s = max(0.0, float(produced))
    if bool(source_preview):
        askable_s = max(0.0, float(duration))
    return plate_stands(pane_verdict(
        source_preview=source_preview, failed=failed, has_picture=has_picture, duration=duration,
        band_s=produced, askable_s=askable_s, moment_s=playhead, fps=fps))


# --- events: one frozen dataclass per real thing that happens --------------------------------------------


@dataclass(frozen=True)
class JobStarted:
    """A render (or a preview) started, as the page knows it at the moment it starts.

    `display_attached` - the renderer's frame-on-demand block is usable; `rendering` - the renderer can answer, i.e.
    there is something alive to paint from or to ask for a frame.
    """

    preview: bool = False
    display_attached: bool = False
    #: The Render Queue tab owns the pane at the moment the job starts (a job can be started from that tab). A FRESH
    #: engine has no `covered`/`source` history, so without this fact it starts on FEED/TAIL and refuses the queue
    #: item's first picture - measured live 2026-12-03: `frame engine=refuse page=admit why=source source=file->queue`
    #: right after `pane owner source=queue`.
    queue_owns: bool = False
    rendering: bool = True


@dataclass(frozen=True)
class FrameArrived:
    """A producer delivered a picture: its own name for itself, the epoch it was produced in, and its moment.

    `seek_answer` is the seek generation the picture answers, or `None` when it answers no request (a streamed
    frame). It is a fact of the display route, which names every picture it publishes; the decoder/tail routes name
    none and pass `None`.

    `half_frame` is the PANE's tolerance at the instant this picture is judged (`VideoPreviewSurface.
    source_half_frame_s`, half its learned result cadence), so the engine's moment rule and `decision.may_paint` use
    ONE number. `None` - a hand-built caller from before W4b - keeps the tolerance the state was seeded with
    (`LoanAsked`), which is the historical behaviour.
    """

    source: Source = Source.NONE
    serial: int = 0
    moment: float | None = None
    seek_answer: int | None = None
    half_frame: float | None = None


@dataclass(frozen=True)
class FrameShown:
    """The pane ACCEPTED the picture it was offered, at `moment`: the engine's baseline follows the pane's.

    A picture is ADMITTED by `FrameArrived` and SHOWN by the pane's own `set_result`, which can still refuse it (a pan,
    an empty field, a pair without a moment - rules the engine does not model). The engine's `moment` used to move at
    admission, so a picture the pane refused left the engine one picture ahead of the screen and it then refused the
    pane's OWN moment as "older". The page announces what the pane actually holds, once, in the same function that moves
    its playhead - so the baseline has one owner (the picture on screen) and the engine's copy is derived from it.
    """

    moment: float = 0.0


@dataclass(frozen=True)
class Progressed:
    """The page's periodic reading of the clip: the phase's facts, and the shown item's failure (wave W4c1).

    Only the page can see these (`ProcessTab._push_preview_state` reads them once per tick): how much the renderer has
    produced, the clip's length, the reach a press may ask for, where the transport stands, the frame clock, whether
    anything is showable and whether the shown queue item's job failed. The event carries FACTS, never a phase: the
    engine derives the phase (`EngineState.phase`) from them, and this is their one writer.

    `showable=None` means "not reported" (a hand-built caller from before the fact): the engine then reads its own
    `has_picture`. `reach=None` means "the produced edge".
    """

    produced: float = 0.0
    duration: float = 0.0
    reach: float | None = None
    playhead: float = 0.0
    fps: float = 0.0
    showable: bool | None = None
    failed: bool = False


@dataclass(frozen=True)
class Press:
    """A strip press (or any seek) was made under `serial`, at `target_s`, and `served` says a route can answer it.

    `seek` is the seek generation the ask went out with when a route named one (the display route writes one; the
    tail and file decoders do not), so a held pane can be paid only by the answer to THIS ask.
    """

    serial: int = 0
    target_s: float | None = None
    served: bool = False
    seek: int | None = None


@dataclass(frozen=True)
class SerialMinted:
    """The page minted a new result generation: the epoch its frames will carry from now on.

    The page mints where something actually landed and the engine cannot see it (a hand-over to a finished file, a
    file opening), so the mint arrives as its own event. It never goes backwards and carries no effect: a mint is a
    fact about the passport, nothing for the pane to do.
    """

    serial: int = 0


@dataclass(frozen=True)
class SourceOpened:
    """A decoder was opened for `source`: it publishes its own first picture, even on a held pane (rule 3)."""

    source: Source = Source.NONE


@dataclass(frozen=True)
class SourcePreview:
    """The pane is playing a queued item's OWN source because nothing renders (B.5), or it stopped doing so.

    The fact is the page's alone: the item has no output file yet AND the render is idle (`ProcessTab.
    _queue_source_preview`), and the page reads both from the queue's fields and the render's state. What the engine
    needs it for is the REACH: the item's own file exists in full, so every moment of it is watchable - while the same
    item under a running pass has produced nothing and reaches nothing. A separate event rather than a `Progressed`
    field because the reach is reported in the same `Progressed` the fact would ride on: the tab switch has to be
    readable before the tick that carries the ceiling, or the ceiling would be one push stale.
    """

    active: bool = False


@dataclass(frozen=True)
class LoanAsked:
    """The page WROTE an ask: one frame of `source`, at `target_s`, answering seek generation `seek`.

    `seek` is `None` when the route named none (a block that answered no generation), and `target_s` is the content
    time the ask named, or `None` when it asked wherever the pane stood. `half_frame` is the pane's tolerance at the
    ask, so the answer is judged by the same gate the pane uses. The ask is a fact, not a command: nothing is
    performed for it, and a page that asks twice says so twice - the second ask supersedes the first.
    """

    source: Source = Source.NONE
    serial: int = 0
    target_s: float | None = None
    seek: int | None = None
    half_frame: float = 0.0


@dataclass(frozen=True)
class LoanClosed:
    """The page CLOSED its open ask without a picture answering it: a new job's loan, a clear, a transport toggle.

    The ask is one fact with two readers (the page's `_display_seek_pending` and the engine's `loan_pending`), and until
    this event the page's close told the engine nothing: `start_loan` and `clear_pending` cleared the field while the
    engine's loan stayed open, and `ProcessTab._admit_picture` read the engine's copy back
    (`if not seek_pending and shadow.state.loan_pending ...`) - a closed ask resurrected for the next picture, which
    then answered no ask and was refused. `source` names WHOSE ask (the page's is `FEED`); a close of another owner's
    loan is that owner's fact and a no-op here.
    """

    source: Source = Source.FEED


@dataclass(frozen=True)
class OwnerNamed:
    """The page's painter changed WITHOUT a tab switch: the Render Queue tab is already current when its field fills.

    Measured live 2026-12-03 (3d run 6, level 2): the app opens the Render Queue tab on start, so a job begins with
    the tab already current; the pane's owner becomes `QUEUE_FILE` later, when a row fills the field, and no
    `TabChanged` is ever emitted. The engine heard nothing and kept `FILE` while the page painted the item
    (`source=file->queue`). This event carries the fact the page OBSERVED (the policy's own answer), not a guess.

    `queue_empty` is the other half of the same hand-over, and it is why this event also fires when the NAME has not
    moved: a tab entered with nothing selected tells the engine `queue_empty=True`, and the field filling afterwards
    changes no name at all - so the engine kept refusing every picture of an item the pane was showing (measured
    2026-12-10: the pane stayed empty over a selected queue item, and choosing ANOTHER row was the first thing that
    painted, because that path re-enters the pane's owner).
    """

    source: Source = Source.NONE
    #: The Render Queue field has NO item (nothing to paint there). Carried only when the source is `QUEUE`.
    queue_empty: bool = False


@dataclass(frozen=True)
class PauseToggled:
    """The user toggled the transport, or the page reported the hold it decided."""

    paused: bool = True


@dataclass(frozen=True)
class TabChanged:
    """The page tab changed: `queue_shows_item` is True while the Render Queue tab is showing one of its own items.

    `position` is the item's OWN remembered playhead - where the queue pane will re-open its decoder
    (`queue_pane.show_item` seeks to `_queue_pane_positions[path]`). It is a different number from the render's
    moment the covered painter stood on, and the tab switch is the moment the two were confused: the engine's ask
    named the render's, while the page's own ask named the item's (B.10). `None` = "the page named no moment" (a
    caller from before the fact), and the historical ask is kept.
    """

    queue_shows_item: bool = False
    #: ... and its field is EMPTY (no item to show): the name is `queue`, the pane paints nothing.
    queue_empty: bool = False
    #: The item's remembered playhead, in ITS file's time; `None` = the page named none.
    position: float | None = None


@dataclass(frozen=True)
class JobFinished:
    """The render ended: `readable` says a file is there, `completed` says the pass finished its clip.

    `completed` is the PAGE's verdict (`render_job.pane_keeps_its_frame` over the pass's exit codes, carried here so
    the engine's hand-over and the page's pane rule are one answer). A pass killed from outside, cancelled or crashed
    still leaves a PARTIAL file at the output path - "a file is there" is not "there is a result to hand over to".
    """

    readable: bool = False
    #: Every job of the pass exited with `COMPLETED_EXIT_CODES` (`[]`, no job ran, also keeps).
    completed: bool = False


@dataclass(frozen=True)
class Cleared:
    """The pane was emptied on purpose (a stop, a job change handled by the page, an explicit clear).

    `cause` is the caller's own name for which of those paths it was. It travels with the event so the clear's line
    can say why, instead of five callers collapsing into one indistinguishable `what=Cleared` pair.
    """

    cause: str = "explicit"


@dataclass(frozen=True)
class TailChanged:
    """The live tail exists (`available=True`) or does not (`False`: never built, its build failed, or it stopped).

    The tail is created on the GUI tick after (`TailBridge.ensure`) the job start, and its build can fail - the page
    learns both from the same object, so it reports both here. A tail that exists is the pane's painter; one that does
    not leaves the display block (when this job has one) as the fallback, which is the only thing that can answer a
    press inside the produced band (`producer-surface.md` §D, D2).
    """

    available: bool = True


@dataclass(frozen=True)
class DisplayAttached:
    """The display block attaches or detaches while a job is live: `available` + the renderer can answer.

    `JobStarted.display_attached` is a START-TIME snapshot, and for a PREVIEW nothing later repairs it: the owner table
    answers `NONE` for a preview's block by construction (`owner.py`: `display_attached and not is_preview`), so a
    block that attaches after the start reached the engine only as `OwnerNamed(FEED)` - which never fires for a
    preview. The job then ran with `source=NONE`, and the answer to a press inside the produced band was refused for a
    painter the engine had never named (B.8). `feed` is the fact this event keeps live; the block names the painter
    only when nobody else does.
    """

    available: bool = True
    rendering: bool = True


@dataclass(frozen=True)
class Wanted:
    """The page's answer to "does this pane want a picture right now?" - the renderer's request byte, as an event.

    The byte is what makes the renderer stop staging for a pane nobody follows (`owner.may_want` ANDed with the pane
    being on screen). The page is the only reader of that answer - the pan, the widget's visibility and the hold are
    facts of the page - but the painting state is the engine's: the byte belongs to the pictures the pane may show, so
    the engine holds the last answer and emits `SetWanted` when it changes. A page that clears its pane then has no
    second place to clear the byte from (B.6): the clear silences it here, not at four write sites.
    """

    wanted: bool = False


# --- effects: what the caller must do, named for the log ------------------------------------------------


@dataclass(frozen=True)
class SetSource:
    """Who may paint now changed."""

    source: Source = Source.NONE
    kind: str = field(default="set_source", init=False)


@dataclass(frozen=True)
class SetSerial:
    """The mint moved: a newer epoch is the only one the pane may accept."""

    serial: int = 0
    kind: str = field(default="set_serial", init=False)


@dataclass(frozen=True)
class SetPaused:
    """The hold changed."""

    paused: bool = True
    kind: str = field(default="set_paused", init=False)


@dataclass(frozen=True)
class AskLoan:
    """Ask `source` for exactly one frame of `serial`, ideally at `target_s` (`None` = wherever it stands).

    `seek` is the seek generation the ask went out with, or `None` when the page could not name it; the frame that
    answers with that generation is the only one a held pane admits (rule 3).
    """

    source: Source = Source.NONE
    serial: int = 0
    target_s: float | None = None
    seek: int | None = None
    kind: str = field(default="ask_loan", init=False)


@dataclass(frozen=True)
class SetWanted:
    """The renderer's request byte changed: stage a picture (True) or stop paying for one (False).

    The one effect the page PERFORMS (B.6): every other effect on these events is the engine's own reading and is
    discarded by the shadow, but this byte has no second writer - the page's four write sites collapse into this.
    """

    wanted: bool = False
    kind: str = field(default="set_wanted", init=False)


@dataclass(frozen=True)
class Clear:
    """Empty the pane."""

    kind: str = field(default="clear", init=False)


Event = (JobStarted | FrameArrived | FrameShown | Press | PauseToggled | TabChanged | OwnerNamed | JobFinished
         | Cleared | SerialMinted | SourceOpened | SourcePreview | LoanAsked | LoanClosed | TailChanged | Wanted
         | DisplayAttached | Progressed)
Effect = SetSource | SetSerial | SetPaused | SetWanted | AskLoan | Clear


def step(state: EngineState, event: Event) -> tuple[EngineState, tuple[Effect, ...]]:
    """One decision: the next state and the effects the caller must perform.

    A refusal (an old serial, a stranger's source, a streamed frame under a held pane, a press nobody could serve, a
    finish with no file) returns the SAME state object and an empty effect tuple. Identity is the cheapest thing a
    shadow caller can compare - "nothing happened" has one representation, not two.
    """
    if isinstance(event, FrameArrived):
        return _frame_arrived(state, event)
    if isinstance(event, FrameShown):
        return _frame_shown(state, event)
    if isinstance(event, Press):
        return _pressed(state, event)
    if isinstance(event, OwnerNamed):
        return _owner_named(state, event)
    if isinstance(event, PauseToggled):
        return _pause_toggled(state, event)
    if isinstance(event, TabChanged):
        return _tab_changed(state, event)
    if isinstance(event, JobStarted):
        return _job_started(state, event)
    if isinstance(event, JobFinished):
        return _job_finished(state, event)
    if isinstance(event, Cleared):
        return _pane_cleared(state, event)
    if isinstance(event, SerialMinted):
        return _serial_minted(state, event)
    if isinstance(event, SourceOpened):
        return _source_opened(state, event)
    if isinstance(event, SourcePreview):
        return _source_preview(state, event)
    if isinstance(event, LoanAsked):
        return _loan_asked(state, event)
    if isinstance(event, LoanClosed):
        return _loan_closed(state, event)
    if isinstance(event, TailChanged):
        return _tail_changed(state, event)
    if isinstance(event, Wanted):
        return _wanted(state, event)
    if isinstance(event, DisplayAttached):
        return _display_attached(state, event)
    if isinstance(event, Progressed):
        return _progressed(state, event)
    raise TypeError(f"step() does not know {type(event).__name__}")


def _frame_arrived(state: EngineState, event: FrameArrived) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 1, then rule 3: this epoch's picture, from this painter, and - held - the one frame it may paint."""
    if not _frame_admitted(state, event):
        # A stranger's picture, or one no ask of this pane names: nothing to undo, so nothing happens.
        return state, ()
    return replace(state, has_picture=True, moment=event.moment, picture_serial=int(event.serial),
                   loan_pending=False, loan_source=Source.NONE, loan_seek=None, loan_target=None,
                   open_frame=None), ()


def _frame_shown(state: EngineState, event: FrameShown) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 7: the picture on screen is the pane's, so its moment is the pane's - the engine's copy derives from it.

    Only a picture that is actually there moves the baseline (`has_picture`): a `FrameShown` from a pane that accepted
    nothing is the page's mistake, and the engine keeps what it had rather than inventing an empty screen.
    """
    if not state.has_picture:
        return state, ()
    moment = float(event.moment)
    if state.moment is not None and float(state.moment) == moment:
        return state, ()
    return replace(state, moment=moment), ()


def _frame_admitted(state: EngineState, event: FrameArrived) -> bool:
    """Whether this picture may paint now: the passport (rule 1) and, while held, the ask or the open (rule 3)."""
    if state.queue_empty:
        # The field has no item: the name exists (the sink is told `queue`) but there is no picture to paint.
        return False
    if event.serial != state.serial or event.source != state.source:
        return False
    if not state.paused:
        return True
    if state.open_frame is not None and state.open_frame is event.source:
        # The decoder that was just opened publishes its own first picture; that is the one it may paint.
        return True
    if event.source is not Source.FEED:
        # A DECODER's picture is its own playback: the tail, the finished file and the queue item publish at their own
        # position while the pane is held (that IS the still), so the one-frame-per-ask rule is the FEED's alone - the
        # renderer streams, and only the answer to an ask may paint over a held pane. Measured live 2026-12-03 (3d
        # run 7): the queue item published 0.000 then 0.042 with no ask between them and the page painted both.
        return _not_passed(state, event)
    if not state.loan_pending or state.loan_source is not event.source:
        return False
    if event.source is Source.FEED:
        # The display route names every picture it publishes, so an unnamed one is a streaming frame and answers
        # no ask.
        if event.seek_answer is None:
            return False
        if state.loan_seek is not None:
            # The ask named its generation: only the answer to THIS ask paints. An answer to an older one is not
            # this ask's answer (and a re-ask writes a newer generation, so the old answer must not close it).
            return int(event.seek_answer) == int(state.loan_seek) and _not_passed(state, event)
        # The ask named no generation: the MOMENT is the only evidence there is, and the pane refuses a picture it
        # has already passed (rule 3's second paragraph).
        return _at_or_after_the_ask(state, event) and _not_passed(state, event)
    # A decoder's picture answers its own open/seek: there is no display generation to compare it with, but the
    # pane's own moment gate still applies to the picture it hands over.
    return _not_passed(state, event)


def _tolerance(state: EngineState, event: FrameArrived) -> float:
    """The tolerance this picture is judged by: the PANE's when the caller supplied it, else the state's (W4b).

    `state.half_frame` is the one a `LoanAsked` named - it belongs to the ask, not to the picture on screen, and it
    stays `0.0` until somebody presses. The pane's own answer (`source_half_frame_s`) is what `may_paint` uses, so the
    picture carries it.
    """
    if event.half_frame is not None:
        return max(0.0, float(event.half_frame))
    return max(0.0, float(state.half_frame))


def _not_passed(state: EngineState, event: FrameArrived) -> bool:
    """The pane's "older than the picture on screen" gate - `decision.older_than`, the one spelling (W4b)."""
    if not state.has_picture:
        return True
    if int(state.picture_serial) != int(event.serial):
        # A mint resets the pane's baseline: the standing picture belongs to the previous epoch.
        return True
    return not decision.older_than(event.moment, state.moment, _tolerance(state, event))


def _at_or_after_the_ask(state: EngineState, event: FrameArrived) -> bool:
    """An unnamed ask admits a named answer only at or after the moment it asked for (the pane's own gate)."""
    return not decision.older_than(event.moment, state.loan_target, _tolerance(state, event))


def _loan_asked(state: EngineState, event: LoanAsked) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 3: the page wrote one ask; the loan names its generation and its moment, and supersedes the last one."""
    if event.source is Source.NONE:
        # Nobody can answer an ask of nobody. It was a silent no-op; the guard now names the missing inputs.
        telemetry.decision_line("loan guard", ("no-owner", str(event.source)),
                                why="no-loan-of-nobody", source=str(event.source),
                                seek=event.seek, target_s=event.target_s)
        return state, ()                 # nobody can answer an ask of nobody: no loan, no line
    return replace(state, loan_pending=True, loan_source=event.source, loan_seek=event.seek,
                   loan_target=event.target_s, half_frame=max(0.0, float(event.half_frame))), ()


def _loan_closed(state: EngineState, event: LoanClosed) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 3: the page closed the ask it wrote; the loan it opened goes with it, and nothing else moves.

    An idempotent close: a state with no open loan (or another owner's) is a no-op returning the SAME object, so the
    shadow's identity comparison still reads "nothing happened".
    """
    if not state.loan_pending or state.loan_source is not event.source:
        telemetry.decision_line("loan guard", ("idempotent-close", str(event.source)),
                                why="no-open-loan", source=str(event.source),
                                pending=int(state.loan_pending),
                                owner=str(state.loan_source))
        return state, ()
    return replace(state, loan_pending=False, loan_source=Source.NONE, loan_seek=None,
                   loan_target=None), ()


def _serial_minted(state: EngineState, event: SerialMinted) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 2/7: the page's mint raises the epoch, never lowers it, and is nothing for the pane to do."""
    serial = int(event.serial)
    if serial <= state.serial:
        return state, ()
    return replace(state, serial=serial), ()


def _source_opened(state: EngineState, event: SourceOpened) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 3: a just-opened decoder earns one frame on a held pane; the frame that uses it clears it."""
    return replace(state, open_frame=event.source), ()


def _source_preview(state: EngineState, event: SourcePreview) -> tuple[EngineState, tuple[Effect, ...]]:
    """B.5: the pane plays a queued item's own source; the fact is the reach's, and it performs nothing.

    A repeated announcement is the SAME state object, so the shadow's identity comparison still reads "nothing
    happened" - the page announces the fact on every push, and most pushes carry the same answer.
    """
    active = bool(event.active)
    if active == state.source_preview:
        return state, ()
    return replace(state, source_preview=active), ()


def _tail_changed(state: EngineState, event: TailChanged) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 8: a tail that exists is the painter; one that fails to build (or stops) hands back to the block."""
    fallback = Source.FEED if state.feed else Source.NONE
    if state.source is Source.QUEUE:
        # The Render Queue tab owns the pane: the tail is only what leaving restores, so it changes `covered`.
        if event.available:
            if state.covered is Source.TAIL:
                return state, ()
            return replace(state, covered=Source.TAIL), ()
        if state.covered is not Source.TAIL:
            return state, ()
        return replace(state, covered=fallback), ()
    if event.available:
        if state.source is Source.TAIL:
            return state, ()
        return replace(state, source=Source.TAIL), (SetSource(Source.TAIL),)
    if state.source is not Source.TAIL:
        # The tail was never named (the ordinary case: a start names the feed and the tail failed to build), so
        # there is nothing to correct and nothing to say.
        return state, ()
    return replace(state, source=fallback,
                   covered=fallback if state.covered is Source.TAIL else state.covered,
                   open_frame=None if state.open_frame is Source.TAIL else state.open_frame), (SetSource(fallback),)


def _display_attached(state: EngineState, event: DisplayAttached) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 8, kept LIVE: a block that attaches after the start is named, and a failed tail can fall back to it.

    The block names the painter only when nobody else does (`source is NONE`): a tail or a finished file that already
    paints keeps the pane, and the fact still says the block could answer a press. On a held pane the new painter asks
    for exactly one frame - the block publishes on demand, and nothing else would ask (rule 3's follow-through). A
    DETACH is a fact about a fallback and never takes a painting tail's (or file's) pane.

    The event is idempotent: the page reports the live fact on every push, and only a CHANGE of it is an event - a
    repeated report returns the SAME state, so it cannot re-name a painter a clear or a tab switch has since moved.
    """
    feed = bool(event.available and event.rendering)
    if feed == state.feed:
        return state, ()
    new = replace(state, feed=feed)
    effects: list[Effect] = []
    if feed and state.source is Source.NONE:
        new = replace(new, source=Source.FEED, loan_pending=True, loan_source=Source.FEED, loan_seek=None,
                      loan_target=None)
        effects = [SetSource(Source.FEED), AskLoan(Source.FEED, state.serial, state.moment)]
    elif feed and state.source is Source.QUEUE and state.covered is Source.NONE:
        # The queue tab owns the pane: what leaving restores becomes the block that attached while it was covered.
        new = replace(new, covered=Source.FEED)
    elif not feed and state.covered is Source.FEED:
        new = replace(new, covered=Source.NONE)
    return new, tuple(effects)


def _wanted(state: EngineState, event: Wanted) -> tuple[EngineState, tuple[Effect, ...]]:
    """B.6: the page's answer for the request byte, and the engine's own check on it.

    The page's `may_want` is the transport's answer, not the pane's: it is computed from the owner table before a clear
    lands (`take_the_empty_field` asks FIRST, then empties), so a byte set for a pane with nothing left to paint reached
    the renderer and nothing took it back. "No painter" and "an empty queue field" are the engine's own facts, and both
    mean no picture is wanted. A repeated answer is the SAME state: the page reports the byte on every tick.
    """
    wanted = bool(event.wanted) and state.source is not Source.NONE and not state.queue_empty
    if wanted == state.wanted:
        return state, ()
    return replace(state, wanted=wanted), (SetWanted(wanted),)


def _progressed(state: EngineState, event: Progressed) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 9: the page's reading of the clip is the phase's input; it is a fact, so it performs nothing.

    The ONE writer of `produced`/`duration`/`reach`/`playhead`/`fps`/`showable`/`failed`. A tick that changes no number
    returns the SAME state, so the shadow's identity comparison still reads "nothing happened".
    """
    new = replace(
        state,
        produced=max(0.0, float(event.produced)),
        duration=max(0.0, float(event.duration)),
        reach=None if event.reach is None else max(0.0, float(event.reach)),
        playhead=max(0.0, float(event.playhead)),
        fps=max(0.0, float(event.fps)),
        showable=state.showable if event.showable is None else bool(event.showable),
        failed=bool(event.failed),
    )
    if new == state:
        return state, ()
    return new, ()


def _pressed(state: EngineState, event: Press) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 2: a served press mints the next serial; a refusal is a no-op (no mint, no cancelled loan)."""
    if not event.served:
        return state, ()
    # The press was made under `event.serial`; the mint is one past it, and never behind an epoch the page already
    # announced through `SerialMinted` (the page mints inside the route, before this event reaches us).
    serial = max(state.serial, int(event.serial) + 1)
    effects: list[Effect] = [SetSerial(serial)]
    new = replace(state, serial=serial)
    if new.paused:
        # Rule 3: a press into a held pane IS the one-frame ask, under the serial this press just minted.
        new = replace(new, loan_pending=True, loan_source=new.source, loan_seek=event.seek,
                      loan_target=event.target_s)
        effects.append(AskLoan(new.source, serial, event.target_s, event.seek))
    return new, tuple(effects)


def _owner_named(state: EngineState, event: OwnerNamed) -> tuple[EngineState, tuple[Effect, ...]]:
    """The page named a new painter: adopt it, keep the picture, do not touch `covered` or the epoch.

    A tab switch is a hand-over with its own covered/restore rules; this is the plainer fact "the owner table answers
    differently now" (the queue field filled while its tab was already current). The first picture of the new painter
    is admitted by the ask/open the page emits (`SourceOpened`, `LoanAsked`), never by this event alone.

    The QUEUE field's emptiness travels with it because that flag is what admits or refuses the painter's pictures: a
    field that fills after the tab was entered changes no name, and `queue_empty` staying true refused every picture of
    an item the pane was showing (measured 2026-12-10).
    """
    empty = bool(event.queue_empty) if event.source is Source.QUEUE else state.queue_empty
    if event.source is Source.NONE and state.source is Source.FEED and state.feed:
        # The owner table names no CLOCK object (`NONE`) while the display block can still serve this job's pictures:
        # a preview with no tail is exactly that (`owner.py`: `display_attached and not is_preview`). "No transport
        # object" is not "no painter" - the block's painter role is the engine's own fact (`DisplayAttached`, B.8), and
        # letting the table's NONE take the pane is what kept a started preview at `source=NONE` for its whole life.
        return state, ()
    if event.source is state.source and empty == state.queue_empty:
        return state, ()
    return replace(state, source=event.source, queue_empty=empty), (SetSource(event.source),)


def _pause_toggled(state: EngineState, event: PauseToggled) -> tuple[EngineState, tuple[Effect, ...]]:
    """The hold changes; a resume drops the loan (it only exists while paused), and only a real change speaks."""
    paused = bool(event.paused)
    new = replace(state, paused=paused,
                  loan_pending=state.loan_pending if paused else False,
                  loan_source=state.loan_source if paused else Source.NONE,
                  loan_seek=state.loan_seek if paused else None,
                  loan_target=state.loan_target if paused else None)
    if new == state:
        return state, ()
    return new, (SetPaused(paused),)


def _tab_changed(state: EngineState, event: TabChanged) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 4: the queue tab takes the pane and holds; leaving restores what it covered and holds too."""
    if event.queue_shows_item:
        covered = state.covered if state.source is Source.QUEUE else state.source
        # The item stands at its OWN remembered playhead (B.10): the page names it on the event, because that is the
        # moment its own decoder seek will ask for. `state.moment` is the moment the COVERED painter stood on, which
        # is a different file's clock - it is only the fallback for a caller that named no position.
        target = state.moment if event.position is None else max(0.0, float(event.position))
        new = replace(state, source=Source.QUEUE, queue_empty=bool(event.queue_empty), covered=covered, paused=True,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None,
                      loan_target=None if event.position is None else target)
        effects: list[Effect] = [SetSource(Source.QUEUE)]
        if not state.paused:
            effects.append(SetPaused(True))
        effects.append(AskLoan(Source.QUEUE, state.serial, target))
        return new, tuple(effects)
    # Leaving: the covered source paints again - FILE for a job that finished, FEED while a render feeds, TAIL for a
    # preview still writing. NONE when nothing was covered (the pane simply stops owning anything).
    #
    # The LEAVING direction names no MOMENT for its ask: a hand-back stands at the RENDER's position, which is not the
    # moment the pane was showing, so `state.moment` would be a guess the engine cannot check. A display ask is named by
    # the page itself (`LoanAsked`, from `_request_display_seek`). The ENTERING direction is the queue item's own
    # remembered playhead (B.10), and the page names it on the event.
    source = state.covered
    new = replace(state, source=source, queue_empty=False, covered=Source.NONE, paused=True,
                  loan_pending=True, loan_source=source, loan_seek=None, loan_target=None)
    effects = [SetSource(source)]
    if not state.paused:
        effects.append(SetPaused(True))
    effects.append(AskLoan(source, state.serial, state.moment))
    return new, tuple(effects)


def _job_started(state: EngineState, event: JobStarted) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 8: a new job is a new epoch and a held pane: mint, name what EXISTS, hold, and ask for its first frame.

    The picture already on the pane is NOT touched (rule 7): a start does not clear, it replaces the epoch, so the old
    picture is refused by rule 1 on its own and the pane's own clear rules decide what a hold shows.
    """
    # The display block can serve this job when it is attached and the renderer can answer. A PREVIEW has one too (a
    # press inside the produced band is served by the block, `owner.may_paint`), so `preview` does NOT name the tail
    # here: the tail is named by the tail (`TailChanged`, rule 8), which is the object that knows whether it exists.
    feed = bool(event.display_attached and event.rendering)
    if event.preview:
        shape = Source.FEED if feed else Source.NONE
    elif feed:
        shape = Source.FEED
    else:
        shape = Source.NONE
    if shape is Source.NONE:
        telemetry.decision_line("handover refused", ("start", "no-painter"),
                                why="no-process-or-block", preview=int(event.preview),
                                display_attached=int(event.display_attached), rendering=int(event.rendering))
    # 3f STEP 3b (the mint): a start does not mint a number the engine does not own - the PAGE's
    # `_next_result_generation` is the one writer (the job mints at pick, the hold announces it). The start ASKS for the
    # next serial through `SetSerial` and keeps its own copy until the page reports it, so a hand-built start (a harness
    # row, a caller that holds the pane directly) cannot leave the engine one epoch ahead of the page - which made every
    # picture of that job a stranger (`serial=1` against page `0`).
    serial = state.serial
    next_serial = serial + 1
    covered = shape
    if event.queue_owns:
        # A fresh engine has no history: the queue tab is the painter NOW, and `covered` is what leaving restores.
        new = replace(state, serial=serial, source=Source.QUEUE, covered=covered, paused=True, feed=feed,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None, loan_target=None)
        effects: list[Effect] = [SetSerial(next_serial), SetSource(Source.QUEUE)]
        if not state.paused:
            effects.append(SetPaused(True))
        effects.append(AskLoan(Source.QUEUE, next_serial, None))
        return new, tuple(effects)
    if state.source is Source.QUEUE:
        # The queue tab still owns the pane: only what it covers changes (leaving must restore the new shape).
        new = replace(state, serial=serial, covered=covered, paused=True, feed=feed,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None, loan_target=None)
        effects: list[Effect] = [SetSerial(next_serial)]
        if not state.paused:
            effects.append(SetPaused(True))
        return new, tuple(effects)
    new = replace(state, serial=serial, source=shape, covered=covered, paused=True, feed=feed,
                  loan_pending=True, loan_source=shape, loan_seek=None, loan_target=None)
    effects = [SetSerial(next_serial)]
    if shape != state.source:
        effects.append(SetSource(shape))
    if not state.paused:
        effects.append(SetPaused(True))
    effects.append(AskLoan(shape, next_serial, None))
    return new, tuple(effects)


def _job_finished(state: EngineState, event: JobFinished) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 6: a COMPLETED, readable finish hands the pane to the file AT the moment the picture stood; anything else -
    no file, or a pass that did not finish its clip (its output is a partial file) - keeps the last state."""
    if not (event.readable and event.completed):
        telemetry.decision_line("handover refused", ("finish", bool(event.readable), bool(event.completed)),
                                why="not-a-completed-readable-file", readable=int(event.readable),
                                completed=int(event.completed), source=str(state.source))
        return state, ()
    if state.source is Source.QUEUE:
        # The queue tab still owns the pane; what leaving restores becomes the file.
        new = replace(state, covered=Source.FILE, paused=True,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None, loan_target=state.moment)
        effects: list[Effect] = []
        if not state.paused:
            effects.append(SetPaused(True))
        return new, tuple(effects)
    new = replace(state, source=Source.FILE, covered=Source.FILE, paused=True,
                  loan_pending=True, loan_source=Source.FILE, loan_seek=None, loan_target=state.moment)
    effects: list[Effect] = []
    if state.source is not Source.FILE:
        effects.append(SetSource(Source.FILE))
    if not state.paused:
        effects.append(SetPaused(True))
    # The one frame the hand-over asks for is asked FOR the moment the picture stood, so answering it does not move it.
    effects.append(AskLoan(Source.FILE, state.serial, state.moment))
    return new, tuple(effects)


def _pane_cleared(state: EngineState, event: Cleared | None = None) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 5: the picture AND the ask go; the painter decision and the epoch stay.

    What may paint after a clear is what the page asks for next - the page's clear path is only reached where nobody
    may paint, and it drops the sink's painter with the picture. The renderer's request byte goes with them (B.6): the
    page's owner read runs BEFORE its own clear, so the byte it wrote for that pane was never taken back.
    """
    # The sink's `clear()` empties its PAINTER as well as the picture (`_current_source = None`), and every frame
    # route asks the sink for the name: a cleared pane admits nothing until a new painter is named (a tab, a start, an
    # owner change) or asked for. Keeping `source` made the engine admit a decoder frame the page refuses
    # (`engine=admit page=refuse why=loan source=file->-`, live 2026-12-03 3d run 3).
    cause = "explicit" if event is None else str(event.cause)
    telemetry.decision_line("clear", (cause, str(state.source), int(state.queue_empty)),
                            why=cause, source=str(state.source), queue_empty=int(state.queue_empty),
                            serial=state.serial, had_picture=int(state.has_picture))
    effects: list[Effect] = [Clear()]
    if state.wanted:
        effects.append(SetWanted(False))
    if state.queue_empty:
        # The EMPTY queue field clears its picture but not its NAME: the tab still owns the field (the owner table
        # answers `QUEUE_FILE` there, pinned), it simply has no item to show. Dropping the name made the tab's own
        # clear a disagreement (`engine=none page=queue`) and left the engine unable to name the painter the page
        # shows; `queue_empty` already refuses every picture, so the name paints nothing by construction.
        return replace(state, has_picture=False, moment=None, picture_serial=0, wanted=False,
                       loan_pending=False, loan_source=Source.NONE, loan_seek=None, loan_target=None,
                       open_frame=None), tuple(effects)
    return replace(state, has_picture=False, moment=None, picture_serial=0, source=Source.NONE, wanted=False,
                   loan_pending=False, loan_source=Source.NONE, loan_seek=None, loan_target=None,
                   open_frame=None), tuple(effects)
