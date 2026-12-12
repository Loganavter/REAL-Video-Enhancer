"""The pane's ONE comparison: may THIS picture paint now?

Why this module exists. "May this picture paint" was answered in four places with four different rules, each reading
the same handful of facts in a different order:

* `PreviewSink.present` asked the owner table for a NAME and compared it, then compared the picture's epoch in a second
  branch (`sink.py`);
* `ProcessTab._active_picture_source` ANDed `owner_of(...).may_paint` into that name, so a pan stood the feed down with
  a `None` the sink could only report as `why=source` (`ProcessTab.py`);
* `DisplayBridge.picture_answers_seek` answered `answer >= wanted` while the engine answered `==`
  (`display_bridge.py`, engine rule A9);
* the pane measured the moment against the picture on screen, in its own words (`widgets/video_preview.py`).

Four readers of one triple is four chances to answer differently, and the audit records are exactly the frames where
two of them did (`3791f9e8`, `48455ff9`, `f17cbfff`, `b3e4b7b1`). This module is the single reader.

What it is NOT. It is not the owner policy: `owner_of(inputs)` still answers WHICH producer owns the pane, and its
`may_paint` field is an INPUT here (`permitted`). It is not the engine: the engine's `step(state, event)` is the
event-driven state machine that is adopted as the presenter, and W3b removes its `None` fallback. This module is the
one question the page, the sink and the pane ask about one picture - *is its own triple the pane's current one* - so a
picture admitted by one site can no longer be refused by the next.

The triple. A picture travels with `(source, epoch, target_moment)` minted where it was produced (a `FrameRef` in the
sink's path). The pane's state is one frozen `PaneState`: who paints, which epoch, which moment is on screen, which ask
is open. The rules, each one the rule a deleted site held:

* **the field has no item** - an EMPTY queue field refuses every publication (`queue_field_empty`); the predicate is
  read from the same `PreviewInputs` the owner is built from, so it cannot be one event old against it;
* **this source is the painter** - the sink's name gate and the engine's rule 1, one comparison;
* **the owner permits it** - `may_paint` is the DISPLAY FEED's permission, and a pan stands it down. The refusal keeps
  the gesture as its REASON (`panning`), because a name erased to `None` cannot say why;
* **not an epoch the pane has left** - `picture.epoch < pane.epoch` is the pane's "older generation" (and the sink's
  passport rule);
* **the moment is not behind the picture on screen** - within one epoch, by the pane's own half frame;
* **a held feed paints only the ask it named** - `seek_answer` equals the open ask's generation EXACTLY (`==`, not
  `>=`), and a streaming frame (no generation) answers no ask. A decoder's picture is its own playback and passes on
  the moment instead.

No Qt, no page, no clock, no I/O: a plain snapshot and a triple in, a `Verdict` out, so the whole table is testable
with no window and a caller cannot reach back into a live object to answer differently.
"""

from __future__ import annotations

from dataclasses import dataclass

from .inputs import PreviewInputs

__all__ = ["PaneState", "Picture", "Verdict", "WriteRegistry", "may_paint", "older_than", "queue_field_empty"]


class WriteRegistry:
    """The one writer of each decision fact, recorded at the write site instead of scanned out of the source.

    Two greps used to stand in for this: an AST store scan of the pane's picture facts and a text scan for the pair
    counter's one caller. Both read the SOURCE, so a second writer spelled differently (`setattr`, `__dict__`) passed
    while the invariant was broken. This records every write the decision objects actually make: the pane's one result
    writer and the pair's one commit site call `record(fact, writer)` beside the store, so a second writer shows up as a
    second name in `writers(fact)` whether the test asks about the shipped path or its own gate object.

    The AST gates stay as the registry's red-proof: they prove the detector still notices a second writer in a
    synthetic module, and this proves the shipped write sites declare themselves.
    """

    def __init__(self) -> None:
        self._writes: dict[str, list[str]] = {}

    def record(self, fact: str, writer: str) -> None:
        """Note that `writer` wrote `fact`; the ORDER is kept so a commit-before-store probe stays legible."""
        self._writes.setdefault(str(fact), []).append(str(writer))

    def writes(self, fact: str) -> list[str]:
        """Every writer name recorded for `fact`, in write order (empty when it was never written)."""
        return list(self._writes.get(str(fact), ()))

    def writers(self, fact: str) -> set[str]:
        """The SET of distinct writers of `fact` - the answer the single-writer pins read."""
        return set(self._writes.get(str(fact), ()))

    def clear(self) -> None:
        """Forget every write; a test that wants one pump's records starts here."""
        self._writes.clear()


@dataclass(frozen=True)
class Picture:
    """One picture's identity: the source it names, the epoch it was minted in, the moment it shows.

    `seek_answer` is the display generation the picture says it answers, or `None` for a streaming frame (the only
    producers that name generations are the display route's; a decoder answers its own playback).
    """

    source: str
    epoch: int
    moment: float | None = None
    seek_answer: int | None = None


@dataclass(frozen=True)
class PaneState:
    """The pane's current answer, frozen once: who paints, which epoch, which moment, which ask is open.

    `painter` is the name the page adopted (`_active_picture_source`): the engine's source once it has spoken, the
    owner table's seed before that. `permitted` is the owner's `may_paint` for the DISPLAY FEED - the one permission
    the policy carries; a pan or a playing tail sets it false. The remaining facts are the pane's own (epoch, moment)
    and the transport's (held, the open ask).
    """

    painter: str | None
    permitted: bool
    queue_empty: bool
    panning: bool
    epoch: int
    moment: float | None
    half_frame: float
    paused: bool
    seek_pending: bool
    seek_generation: int | None
    names_seek: bool
    pair_required: bool


@dataclass(frozen=True)
class Verdict:
    """The one answer: paint or not, a short code for the log, and the pane's own words for the refusal."""

    paint: bool
    code: str | None = None
    why: str | None = None


_ADMIT = Verdict(True)


def queue_field_empty(inputs: PreviewInputs) -> bool:
    """Whether the queue tab owns an EMPTY field - the one predicate `_queue_field_is_empty` used to spell.

    B.1/B.7: the rule used the page's raw fields in one place and the adapter's `queue_has_item` in another. It is read
    from the SAME snapshot the owner is built from, so "owns the pane" and "has an item" cannot be one event apart.
    A live render is the exception: an empty field with a render running shows the render, so the feed's frames must
    reach the pane.
    """
    return bool(inputs.queue_owns and not inputs.queue_has_item and not inputs.rendering)


def older_than(moment, pane_moment, half_frame) -> bool:
    """Whether `moment` is a picture the pane has already PASSED: behind the one on screen by more than half a frame.

    THE one spelling of the moment rule (wave W4b). `may_paint` and the engine's own admission (`engine._not_passed`,
    `engine._at_or_after_the_ask`) both call it, because they used to spell it twice with two different tolerances: the
    pane's `half_frame` is its learned result cadence, while the engine's `EngineState.half_frame` was written only by a
    `LoanAsked` and stayed `0.0` until somebody pressed - so one picture 10 ms behind the pane was refused by the engine
    and admitted by the pane, and the copy that moved last named a moment the other never showed.

    An unknown moment on either side is not a pass: a pane with no picture has nothing to be behind, and a picture with
    no time (a streaming frame) is judged by the ask, not by the moment.
    """
    if moment is None or pane_moment is None:
        return False
    return float(moment) < float(pane_moment) - max(0.0, float(half_frame))


def may_paint(picture: Picture, pane: PaneState) -> Verdict:
    """May `picture` paint into a pane in state `pane`? One comparison; every refusal names its reason."""
    if pane.queue_empty:
        # The field has no item: the name may exist, but there is no picture to paint (B.1).
        return Verdict(False, "queue-empty", "the queue field has no item")
    if pane.painter is None or picture.source != pane.painter:
        # The sink's one name gate, and the engine's rule 1: a stranger's picture is not this pane's.
        return Verdict(False, "source", "source")
    if not pane.permitted:
        # The owner's permission is the DISPLAY FEED's. A pan is the gesture's own reason, not an erased name.
        return Verdict(False, "panning" if pane.panning else "source", "panning" if pane.panning else "source")
    if int(picture.epoch) < int(pane.epoch):
        return Verdict(False, "epoch", "older generation")
    if picture.source == "feed":
        # A picture of an OPEN ask may paint only if it is that ask's answer, whether or not the pane is held: a
        # streamed frame while a press is pending is the flash the ask exists to stop (A9, `==`).
        if pane.seek_pending and pane.names_seek:
            if picture.seek_answer is None:
                return Verdict(False, "seek", "a streaming frame answers no ask")
            if pane.seek_generation is not None and int(picture.seek_answer) != int(pane.seek_generation):
                return Verdict(False, "seek", "not this ask's answer")
        if pane.paused and not pane.seek_pending:
            # A held pane paints exactly the one frame its ask asked for.
            return Verdict(False, "held", "the transport holds the pane")
    if pane.pair_required and picture.moment is None:
        return Verdict(False, "moment", "no moment while a pair is required")
    if int(picture.epoch) == int(pane.epoch) and older_than(picture.moment, pane.moment, pane.half_frame):
        return Verdict(False, "moment", "older than the picture on screen")
    return _ADMIT
