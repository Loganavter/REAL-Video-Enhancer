"""The previewer's engine: one pure `step(state, event)`, no Qt, no page, no I/O (plan P3).

Why this module exists. The previewer's decisions are spread over four places today: `owner.owner_of` answers who
paints, `session.PreviewSession` answers whether a press was answered, the page's frame slots answer whether a picture
is allowed, and `_preview_paused` is written from the GUI, the render worker and the job controller. Every one of them
answers a slice of one question - "given that this happened, what may the pane show now?" - and the audit records are
the places where two slices disagreed for a frame: two painters on one pane (`3791f9e8`), the thumbnail undoing a seek
(`48455ff9`), the queue hand-back (`f17cbfff`), the one-frame loan (`b3e4b7b1`).

`step(state, event)` is that question as ONE function over ONE frozen state and ONE event, returning the next state
plus the effects a caller must perform. This wave does NOT wire it into `ProcessTab`: phase 3 runs it in shadow beside
the page's own decision and writes the disagreements to `preview-log.txt` (`engine mismatch`), and the page adopts it
only when a real session shows none that is unexplained.

No Qt, no page, no clock, no I/O: `state` is built from the page's raw facts by its caller, an event is one frozen
dataclass per real thing that happens, and an effect is a frozen dataclass whose `kind` names the log line. That is
what makes the rules below a table a test can read.

The rules, and where each comes from:

1. **Acceptance is serial equality plus source equality.** A frame is admitted only when `event.serial == state.serial`
   AND `event.source == state.source` (plan P2's passport; `PREVIEWER_RULES.md` §1). A refused picture is a NO-OP:
   the SAME state object and no effect - a refusal has nothing to undo and nothing to say.
2. **A served press mints; a refused press is not a press.** `Press(served=True)` mints the epoch after the one the
   press was made under and returns `SetSerial`; a press no route could answer returns the same state and no effects.
   A refused press must not bump the serial (the passport would then admit a frame the press never asked for) and must
   not clear a pending loan (S0-D: a refusal used to clear the loan flag it shared, cancelling an unrelated ask).
   A press is not the only mint: the page mints a result generation where IT landed (a hand-over to a finished file, a
   file opening) and says so with `SerialMinted(serial)` - the engine's serial follows that too, never backwards.
3. **A held pane paints one frame per ask.** While `paused`, a frame is admitted only when it answers the outstanding
   ask (`loan_pending`, `loan_source`, `loan_seek`) - the one-frame loan of `b3e4b7b1` - or when it is the first
   picture of a source that was just opened (`open_frame`, `SourceOpened`): a decoder publishes its own open/seek frame
   while the transport already holds, and the page admits exactly that one. A streaming frame is refused and the loan
   stays pending, so the ask outlives the publications that arrive instead of it. The loan lives only while paused: a
   resume drops it, because a frame that answers it while playing would be admitted anyway and a stale flag would later
   admit one streaming frame for free.
4. **A tab switch moves the pane and never starts it.** `TabChanged(queue_shows_item=True)` makes the queue the
   painter (`QUEUE`) and holds; leaving restores what the queue covered - `FILE` when the job's file is readable,
   `FEED` while a render can feed it - and holds. A switch is never a play.
5. **A clear touches the picture, not the gates.** `Cleared()` empties `has_picture`/`moment` and leaves `source`,
   `serial` and the loan exactly as they were, so a later frame of the same serial is admitted exactly as it would
   have been. There is no second clear rule in here: what is drawn after a clear is the pane's own business.
6. **A finish is a hand-over, not a replay.** `JobFinished(readable=True)` makes the finished file the source, holds
   the pane, and leaves `moment` where the picture stood (the owner's hand-over rule): the one frame it asks for is
   asked FOR that moment, so a decoder that answers it does not move the picture. An unreadable finish keeps the last
   state - there is nothing to hand over to.
7. **Two counters never lie.** `serial` never decreases and `moment` changes only on an admitted frame or an explicit
   clear: a job start, a press, a tab switch, a mint, an open and a pause all leave the picture where it stood.

The loan also carries the SEEK GENERATION it went out with (`AskLoan.seek`, `EngineState.loan_seek`), because the
page's held pane admits only the picture whose seek answer is the one it asked for (`ProcessTab._picture_answers_seek`):
an answer to an older ask is not this ask's answer. A display ask always names its generation - the display route names
every picture it publishes, so an unnamed picture is a streaming frame, not an answer; an ask the page could not name
(the frame-0 request written before the renderer attaches) carries `None` and admits any NAMED answer.

`EngineState.covered` is the one field the rules need that the page has no name for yet: `source` becomes `QUEUE`
while the queue tab shows its item, so "what leaving restores" has to be remembered somewhere else. It carries the
same `Source` enum - it is not a new boolean describing a picture (the moratorium, `PREVIEWER_RULES.md` §7), it is
"which source the queue tab is covering".

Every source change made while held asks for exactly one frame of the new source (`AskLoan`) - that follows from rule
3 rather than adding to it: a held pane can only ever paint through the loan, so a switch that did not ask would leave
the pane blank until the next press.

No behaviour change is claimed for this wave: nothing imports this module yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

__all__ = [
    "AskLoan",
    "Clear",
    "Cleared",
    "Effect",
    "EngineState",
    "Event",
    "FrameArrived",
    "JobFinished",
    "JobStarted",
    "PauseToggled",
    "Press",
    "SerialMinted",
    "SetPaused",
    "SetSerial",
    "SetSource",
    "Source",
    "SourceOpened",
    "TabChanged",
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
    * `loan_pending` / `loan_source` / `loan_seek` - one frame was asked of `loan_source`, answering seek generation
      `loan_seek` (`None` = an ask the page could not name), and no frame has answered it yet;
    * `open_frame` - the source of a decoder that was just opened: its own first picture may paint once (rule 3);
    * `has_picture` / `moment` - a picture is on the pane, and where in content time it is. `moment` moves only on an
      admitted frame or an explicit clear (rule 7);
    * `covered` - the source the queue tab covers, i.e. what leaving the queue tab restores (rule 4). It is `NONE`
      whenever no tab switch is covering anything.
    """

    source: Source = Source.NONE
    serial: int = 0
    paused: bool = True
    loan_pending: bool = False
    loan_source: Source = Source.NONE
    loan_seek: int | None = None
    open_frame: Source | None = None
    has_picture: bool = False
    moment: float | None = None
    covered: Source = Source.NONE


# --- events: one frozen dataclass per real thing that happens --------------------------------------------


@dataclass(frozen=True)
class JobStarted:
    """A render (or a preview) started, as the page knows it at the moment it starts.

    `display_attached` - the renderer's frame-on-demand block is usable; `rendering` - the renderer can answer, i.e.
    there is something alive to paint from or to ask for a frame.
    """

    preview: bool = False
    display_attached: bool = False
    rendering: bool = True


@dataclass(frozen=True)
class FrameArrived:
    """A producer delivered a picture: its own name for itself, the epoch it was produced in, and its moment.

    `seek_answer` is the seek generation the picture answers, or `None` when it answers no request (a streamed
    frame). It is a fact of the display route, which names every picture it publishes; the decoder/tail routes name
    none and pass `None`.
    """

    source: Source = Source.NONE
    serial: int = 0
    moment: float | None = None
    seek_answer: int | None = None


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
class PauseToggled:
    """The user toggled the transport, or the page reported the hold it decided."""

    paused: bool = True


@dataclass(frozen=True)
class TabChanged:
    """The page tab changed: `queue_shows_item` is True while the Render Queue tab is showing one of its own items."""

    queue_shows_item: bool = False


@dataclass(frozen=True)
class JobFinished:
    """The render ended; `readable` says a file is there to hand the pane over to."""

    readable: bool = False


@dataclass(frozen=True)
class Cleared:
    """The pane was emptied on purpose (a stop, a job change handled by the page, an explicit clear)."""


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
class Clear:
    """Empty the pane."""

    kind: str = field(default="clear", init=False)


Event = JobStarted | FrameArrived | Press | PauseToggled | TabChanged | JobFinished | Cleared | SerialMinted | SourceOpened
Effect = SetSource | SetSerial | SetPaused | AskLoan | Clear


def step(state: EngineState, event: Event) -> tuple[EngineState, tuple[Effect, ...]]:
    """One decision: the next state and the effects the caller must perform.

    A refusal (an old serial, a stranger's source, a streamed frame under a held pane, a press nobody could serve, a
    finish with no file) returns the SAME state object and an empty effect tuple. Identity is the cheapest thing a
    shadow caller can compare - "nothing happened" has one representation, not two.
    """
    if isinstance(event, FrameArrived):
        return _frame_arrived(state, event)
    if isinstance(event, Press):
        return _pressed(state, event)
    if isinstance(event, PauseToggled):
        return _pause_toggled(state, event)
    if isinstance(event, TabChanged):
        return _tab_changed(state, event)
    if isinstance(event, JobStarted):
        return _job_started(state, event)
    if isinstance(event, JobFinished):
        return _job_finished(state, event)
    if isinstance(event, Cleared):
        return _pane_cleared(state)
    if isinstance(event, SerialMinted):
        return _serial_minted(state, event)
    if isinstance(event, SourceOpened):
        return _source_opened(state, event)
    raise TypeError(f"step() does not know {type(event).__name__}")


def _frame_arrived(state: EngineState, event: FrameArrived) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 1, then rule 3: this epoch's picture, from this painter, and - held - the one frame it may paint."""
    if not _frame_admitted(state, event):
        # A stranger's picture, or one no ask of this pane names: nothing to undo, so nothing happens.
        return state, ()
    return replace(state, has_picture=True, moment=event.moment, loan_pending=False,
                   loan_source=Source.NONE, loan_seek=None, open_frame=None), ()


def _frame_admitted(state: EngineState, event: FrameArrived) -> bool:
    """Whether this picture may paint now: the passport (rule 1) and, while held, the ask or the open (rule 3)."""
    if event.serial != state.serial or event.source != state.source:
        return False
    if not state.paused:
        return True
    if state.open_frame is not None and state.open_frame is event.source:
        # The decoder that was just opened publishes its own first picture; that is the one it may paint.
        return True
    if not state.loan_pending or state.loan_source is not event.source:
        return False
    if event.source is Source.FEED:
        # The display route names every picture it publishes, so an unnamed one is a streaming frame and answers
        # no ask. The ask's own generation, when the page could name it, must be the answer's.
        if event.seek_answer is None:
            return False
        return state.loan_seek is None or int(event.seek_answer) == int(state.loan_seek)
    # A decoder's picture answers its own open/seek: there is no display generation to compare it with.
    return True


def _serial_minted(state: EngineState, event: SerialMinted) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 2/7: the page's mint raises the epoch, never lowers it, and is nothing for the pane to do."""
    serial = int(event.serial)
    if serial <= state.serial:
        return state, ()
    return replace(state, serial=serial), ()


def _source_opened(state: EngineState, event: SourceOpened) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 3: a just-opened decoder earns one frame on a held pane; the frame that uses it clears it."""
    return replace(state, open_frame=event.source), ()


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
        new = replace(new, loan_pending=True, loan_source=new.source, loan_seek=event.seek)
        effects.append(AskLoan(new.source, serial, event.target_s, event.seek))
    return new, tuple(effects)


def _pause_toggled(state: EngineState, event: PauseToggled) -> tuple[EngineState, tuple[Effect, ...]]:
    """The hold changes; a resume drops the loan (it only exists while paused), and only a real change speaks."""
    paused = bool(event.paused)
    new = replace(state, paused=paused,
                  loan_pending=state.loan_pending if paused else False,
                  loan_source=state.loan_source if paused else Source.NONE,
                  loan_seek=state.loan_seek if paused else None)
    if new == state:
        return state, ()
    return new, (SetPaused(paused),)


def _tab_changed(state: EngineState, event: TabChanged) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 4: the queue tab takes the pane and holds; leaving restores what it covered and holds too."""
    if event.queue_shows_item:
        covered = state.covered if state.source is Source.QUEUE else state.source
        new = replace(state, source=Source.QUEUE, covered=covered, paused=True,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None)
        effects: list[Effect] = [SetSource(Source.QUEUE)]
        if not state.paused:
            effects.append(SetPaused(True))
        effects.append(AskLoan(Source.QUEUE, state.serial, state.moment))
        return new, tuple(effects)
    # Leaving: the covered source paints again - FILE for a job that finished, FEED while a render feeds, TAIL for a
    # preview still writing. NONE when nothing was covered (the pane simply stops owning anything).
    source = state.covered
    new = replace(state, source=source, covered=Source.NONE, paused=True,
                  loan_pending=True, loan_source=source, loan_seek=None)
    effects = [SetSource(source)]
    if not state.paused:
        effects.append(SetPaused(True))
    effects.append(AskLoan(source, state.serial, state.moment))
    return new, tuple(effects)


def _job_started(state: EngineState, event: JobStarted) -> tuple[EngineState, tuple[Effect, ...]]:
    """A new job is a new epoch and a held pane: mint, name the painter, hold, and ask for its first frame.

    The picture already on the pane is NOT touched (rule 7): a start does not clear, it replaces the epoch, so the old
    picture is refused by rule 1 on its own and the pane's own clear rules decide what a hold shows.
    """
    if event.preview:
        shape = Source.TAIL if event.rendering else Source.NONE
    elif event.display_attached and event.rendering:
        shape = Source.FEED
    else:
        shape = Source.NONE
    serial = state.serial + 1
    covered = shape
    if state.source is Source.QUEUE:
        # The queue tab still owns the pane: only what it covers changes (leaving must restore the new shape).
        new = replace(state, serial=serial, covered=covered, paused=True,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None)
        effects: list[Effect] = [SetSerial(serial)]
        if not state.paused:
            effects.append(SetPaused(True))
        return new, tuple(effects)
    new = replace(state, serial=serial, source=shape, covered=covered, paused=True,
                  loan_pending=True, loan_source=shape, loan_seek=None)
    effects = [SetSerial(serial)]
    if shape != state.source:
        effects.append(SetSource(shape))
    if not state.paused:
        effects.append(SetPaused(True))
    effects.append(AskLoan(shape, serial, None))
    return new, tuple(effects)


def _job_finished(state: EngineState, event: JobFinished) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 6: a readable finish hands the pane to the file AT the moment the picture stood; an unreadable one is
    not a hand-over and keeps the last state."""
    if not event.readable:
        return state, ()
    if state.source is Source.QUEUE:
        # The queue tab still owns the pane; what leaving restores becomes the file.
        new = replace(state, covered=Source.FILE, paused=True,
                      loan_pending=True, loan_source=Source.QUEUE, loan_seek=None)
        effects: list[Effect] = []
        if not state.paused:
            effects.append(SetPaused(True))
        return new, tuple(effects)
    new = replace(state, source=Source.FILE, covered=Source.FILE, paused=True,
                  loan_pending=True, loan_source=Source.FILE, loan_seek=None)
    effects: list[Effect] = []
    if state.source is not Source.FILE:
        effects.append(SetSource(Source.FILE))
    if not state.paused:
        effects.append(SetPaused(True))
    # The one frame the hand-over asks for is asked FOR the moment the picture stood, so answering it does not move it.
    effects.append(AskLoan(Source.FILE, state.serial, state.moment))
    return new, tuple(effects)


def _pane_cleared(state: EngineState) -> tuple[EngineState, tuple[Effect, ...]]:
    """Rule 5: the picture goes, the gates stay. Nothing here decides whether the next frame is admitted."""
    return replace(state, has_picture=False, moment=None), (Clear(),)
