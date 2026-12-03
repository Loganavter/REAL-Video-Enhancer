"""The previewer's engine, run in SHADOW beside the page's own decision (plan P3b).

Why this module exists. `engine.step(state, event)` is now a pure answer to "given this happened, what may the pane
show now?" - but a pure answer is only useful if somebody asks it at the moments the page decides. This module is that
somebody, with one rule: **it watches and speaks, it never acts**. The page keeps painting, minting, holding and
switching exactly as it did before this wave; the engine computes what IT would have done and writes one line to
`preview-log.txt` where the two disagree. Phase 3d adopts the engine only after a real session shows no unexplained
line here.

There is no Qt, no page and no clock of the pane's in here: `observe` takes one frozen event and one frozen
`MismatchView` - the facts the page actually realised, filled AFTER it acted - and returns the engine's effects to its
caller. It never calls them. An effect that would have changed behaviour is a fact for the log, not a write to a
widget, a sink, a generation or a transport. That is what makes this safe to run in a live session beside the page.

The comparisons are deliberately only the ones the plan names; nothing speculative is logged:

* `FrameArrived` - the engine admitted (a NEW state object, i.e. `has_picture`/`moment` moved) or refused (the SAME
  state object) vs the page's `admitted` (did the sink commit this picture?). `why` names the gate that decided:
  `serial` (epoch), `source` (producer), `paused` (held with no ask), or `loan` (the one frame a held pane asked for -
  the frame's `seek_answer` is what the ask is judged by, so an answer to an older ask is this reason too).
* `Press` - `SetSerial` in the effects vs the page's `minted` (did the generation move?).
* `PauseToggled` - the engine's hold vs the page's hold.
* `TabChanged` - the engine's source vs the page's sink source name, mapped onto `Source`.
* `JobStarted` / `Cleared` - the engine's source and hold vs the page's.
* `JobFinished` - the engine's HOLD vs the page's, and the source is deliberately NOT compared: this runs inside
  `on_job_finished`, before the hand-over has painted, so the sink still names the painter that is being replaced.
  The new source is the next `FrameArrived`'s fact, and that comparison already covers the producer.
* `SerialMinted` / `SourceOpened` / `LoanAsked` - nothing to compare: the page announced a fact only the engine
  models (its epoch, a decoder's own first picture, the generation an ask went out with). They never write a line,
  and `None` means "not reported" everywhere else.

Every disagreement is ONE line through the injected logger with the keys `event`, `engine`, `page`, `why` - and the
facts that make it diagnosable without the session: `source` (the engine's painter and the page's, `feed->-` when the
page reported none), `serial` (the epoch the picture/event named) with `pane_serial` (the page's generation, when it
reported one), `moment` (the picture's content time, to the millisecond), `seek_answer` (the generation the picture
answers, `-` for a display picture that names none) and `loan_seek` (the generation the outstanding ask went out with,
`-` when the ask named none). Without them a live line says "these two disagreed" and leaves the reader to reproduce
the session to find out about what; the second live session (2026-12-03) needed exactly that. The default writes
`telemetry.event("engine mismatch", ...)`, which lands in `preview-log.txt`. A `(event, engine, page, why)` seen in
the last five seconds is not written again: one mismatch per frame is one fact, not sixty identical lines. The clock
is injectable so a test can cross that window without sleeping.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from ..video import telemetry
from .engine import (
    Cleared,
    OwnerNamed,
    Effect,
    EngineState,
    FrameArrived,
    JobFinished,
    JobStarted,
    LoanAsked,
    PauseToggled,
    Press,
    SetSerial,
    Source,
    TabChanged,
    step,
)

__all__ = ["DEDUPE_WINDOW_S", "MismatchView", "ShadowEngine", "source_of"]

#: One fact per five seconds, not one per frame at 24-60 fps.
DEDUPE_WINDOW_S = 5.0

#: The sink's source names (and `None`) as the engine's `Source`. POSTER is the sink's own fallback, not a producer
#: the owner table names, so it reads as NONE here: the engine has no state in which the poster may paint.
_SOURCE_NAMES = {name.value: name for name in Source}


def source_of(name: str | Source | None) -> Source:
    """Map a page/sink source name onto `Source`; anything unnamed or unknown is NONE, never a guess."""
    if isinstance(name, Source):
        return name
    return _SOURCE_NAMES.get(str(name or ""), Source.NONE)


@dataclass(frozen=True)
class MismatchView:
    """What the PAGE did for this event, filled by the page AFTER it decided.

    Every field is `None` when the page has no honest answer: `None` is "not reported", not "False" and not a value to
    guess. The shadow compares only the fields a rule names and skips the rest.
    """

    #: Frame events: did the sink commit this picture (`present()` returned True)?
    admitted: bool | None = None
    #: The sink's current source after the event (its `current_source()`, never read for a page decision).
    source: str | None = None
    #: The page's transport hold after the event (`_preview_paused`).
    paused: bool | None = None
    #: The page's result generation after the event (`_result_generation`).
    serial: int | None = None
    #: Press events: did the page bump its generation for this press?
    minted: bool | None = None


def _default_logger(fields: dict) -> None:
    """The shipped seam: one `engine mismatch` line at level 1 or above, into the pane's own file."""
    if telemetry.level() >= 1:
        telemetry.event("engine mismatch", **fields)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _page_name(page: MismatchView) -> str:
    """The page's own painter name, `-` when it reported none (`None` is "not reported", never a guess)."""
    if page.source is None:
        return "-"
    return source_of(page.source).value


class ShadowEngine:
    """`engine.step` beside the page, with a frozen state of its own and no way to touch the page.

    `log_mismatch` is called with one dict per disagreement (`event`, `engine`, `page`, `why`). `clock` is injectable
    for the five-second dedupe; with no clock the monotonic one is used.
    """

    def __init__(self, log_mismatch: Callable[[dict], None] | None = None, *,
                 clock: Callable[[], float] | None = None) -> None:
        self._state = EngineState()
        self._log = log_mismatch or _default_logger
        self._clock = clock or time.monotonic
        self._seen: dict[tuple[str, str, str, str], float] = {}

    @property
    def state(self) -> EngineState:
        """The engine's own next state; the page never reads it to decide anything."""
        return self._state

    def decide(self, event) -> bool:
        """ADOPTED (3f step 2): advance by one event and answer whether it may HAPPEN.

        `engine.step` refuses by returning the SAME state object, so identity is the verdict. The event is applied
        exactly once - a caller that adopts a decision must not also `observe` it. No comparison: for an event the page
        adopts, the engine's answer IS the page's.
        """
        before = self._state
        new, _effects = step(before, event)
        self._state = new
        self._trace(event, before, new)
        return new is not before

    def observe(self, event, *, page: MismatchView) -> tuple[Effect, ...]:
        """Advance the engine by one event and report any disagreement with `page`. Return the effects, unperformed."""
        before = self._state
        new, effects = step(before, event)
        self._state = new
        self._trace(event, before, new)
        self._compare(event, before, new, effects, page)
        return effects

    def _trace(self, event, before: EngineState, new: EngineState) -> None:
        """Level 2 only: the event the shadow ACTUALLY received, with the state it produced.

        A mismatch line names the disagreement, not the sequence that led to it: five live sessions were spent
        inferring the order from the surrounding page log (3d adoption, 2026-12-03). At level 2 (`RVE_PREVIEW_LOG=2`)
        every observed event is one line, so the next session can be read instead of reconstructed. Off by default:
        one line per frame at 24-60 fps is exactly the flood level 1 exists to avoid.
        """
        try:
            if telemetry.level() < 2:
                return
            serial = getattr(event, "serial", None)
            source = getattr(event, "source", None)
            # `what=`, not `kind=`: the first positional of `telemetry.event` IS the kind, and a field with the same
            # name raises inside the guarded call (measured while writing the tracer: the line silently vanished).
            telemetry.event(
                "engine event", what=type(event).__name__,
                event_source=getattr(source, "value", source) or "-",
                event_serial="-" if serial is None else int(serial),
                state_source=new.source.value, state_serial=int(new.serial),
                paused=int(bool(new.paused)), loan=int(bool(new.loan_pending)),
                loan_seek="-" if new.loan_seek is None else int(new.loan_seek),
                moment="-" if new.moment is None else round(float(new.moment), 3),
            )
        except Exception:
            pass        # a trace line may never change what the shadow observes

    # -- the seven comparisons ------------------------------------------------------------------------

    def _compare(self, event, before: EngineState, new: EngineState,
                 effects: tuple[Effect, ...], page: MismatchView) -> None:
        if isinstance(event, FrameArrived):
            if page.admitted is None:
                return
            engine = "admit" if new is not before else "refuse"
            observed = "admit" if page.admitted else "refuse"
            if engine != observed:
                self._mismatch("frame", engine, observed, self._frame_why(before, event),
                               self._frame_facts(before, event, page))
            return
        if isinstance(event, Press):
            if page.minted is None:
                return
            minted = any(isinstance(effect, SetSerial) for effect in effects)
            if minted != bool(page.minted):
                self._mismatch("press", _yes_no(minted), _yes_no(page.minted), "route",
                               {"serial": int(event.serial)})
            return
        if isinstance(event, PauseToggled):
            if page.paused is None:
                return
            engine = _yes_no(new.paused)
            observed = _yes_no(page.paused)
            if engine != observed:
                self._mismatch("pause", engine, observed, "hold")
            return
        if isinstance(event, TabChanged):
            if page.source is None:
                return
            engine = new.source.value
            observed = source_of(page.source).value
            if engine != observed:
                self._mismatch("tab", engine, observed, "owner", self._owner_facts(new, page))
            return
        if isinstance(event, OwnerNamed):
            return                      # a fact the page observed; nothing to compare (see `_owner_named`)
        if isinstance(event, (JobStarted, JobFinished, Cleared)):
            # Only the fields the page named: a start with no sink source yet, or a clear whose hold was not pushed,
            # is "nothing to compare" and must stay silent. A FINISH names the hold only: it runs before the hand-over
            # paints, so the sink still says `feed` while the engine has already named the file - the source belongs
            # to the next frame, which compares it as `frame`/`source`.
            # A FINISH runs before the hand-over paints (the sink still says `feed`); a CLEAR drops the sink's painter
            # on purpose (`_current_source = None`) while the owner table still names the tab. Neither names a source
            # disagreement: the next frame's own `source` comparison covers the real thing.
            name = _JOB_EVENT[type(event)]
            if page.source is not None and not isinstance(event, (JobFinished, Cleared)):
                engine, observed = new.source.value, source_of(page.source).value
                if engine != observed:
                    self._mismatch(name, engine, observed, "source", self._owner_facts(new, page))
            if page.paused is not None and new.paused != bool(page.paused):
                self._mismatch(name, _yes_no(new.paused), _yes_no(page.paused), "paused",
                               self._owner_facts(new, page, with_source=False))

    @staticmethod
    def _frame_facts(before: EngineState, event: FrameArrived, page: MismatchView) -> dict:
        """What a frame disagreement is ABOUT: both painter names, the epoch, the moment, and the ask it names."""
        facts: dict = {"source": f"{before.source.value}->{_page_name(page)}",
                       "serial": int(event.serial)}
        if page.serial is not None:
            facts["pane_serial"] = int(page.serial)
        if event.moment is not None:
            facts["moment"] = f"{float(event.moment):.3f}"
        if event.source is Source.FEED:
            # The display route names every picture it publishes: `-` is a streaming frame, not a missing fact.
            facts["seek_answer"] = "-" if event.seek_answer is None else int(event.seek_answer)
        if before.loan_pending:
            facts["loan_seek"] = "-" if before.loan_seek is None else int(before.loan_seek)
        return facts

    @staticmethod
    def _owner_facts(new: EngineState, page: MismatchView, *, with_source: bool = True) -> dict:
        """A tab/start/clear disagreement: the two names, and the generation the page reported."""
        facts: dict = {}
        if with_source:
            facts["source"] = f"{new.source.value}->{_page_name(page)}"
        if page.serial is not None:
            facts["serial"] = int(page.serial)
        return facts

    @staticmethod
    def _frame_why(state: EngineState, event: FrameArrived) -> str:
        """The gate that decided the engine's verdict on one frame (one of the plan's four reasons)."""
        if event.serial != state.serial:
            return "serial"
        if event.source != state.source:
            return "source"
        if state.paused:
            # A held pane admits the one frame it asked for (its seek answer is what the ask is judged by); without
            # that ask it is simply held - unless a just-opened decoder's own first picture is being admitted.
            return "loan" if state.loan_pending else "paused"
        # A playing pane admits on the passport: the epoch matched the painter that produced the picture.
        return "serial"

    # -- one line per fact ----------------------------------------------------------------------------

    def _mismatch(self, event: str, engine: str, page: str, why: str,
                  facts: dict | None = None) -> None:
        key = (event, engine, page, why)
        now = self._clock()
        last = self._seen.get(key)
        if last is not None and now - last < DEDUPE_WINDOW_S:
            return
        self._seen[key] = now
        line = {"event": event, "engine": engine, "page": page, "why": why}
        for name, value in (facts or {}).items():
            if value is not None:
                line[name] = value
        self._log(line)


_JOB_EVENT = {
    JobStarted: "start",
    JobFinished: "finish",
    Cleared: "clear",
}
