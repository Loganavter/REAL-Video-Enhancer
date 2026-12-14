"""One picture, one painter - decided once.

Why this module exists. "Who paints this pane" used to be eight separate predicates on `ProcessTab`
(`_display_paints_pane`, `_display_owns_pane`, `_preview_backend_kind`, `_tail_should_run`, `_display_should_want`,
`_display_can_seek_any_frame` and the two hand-written frame gates). Every one of them asked the same handful of raw
facts - is the queue tab showing its item, is there a live tail, is there a preview decoder, is the display block
attached, is this a preview job, is a render process alive - and answered a different slice of the same question. The
painter races the audit records (`3791f9e8` two painters on one pane, `48455ff9` the thumbnail undoing a seek,
`f17cbfff` the queue hand-back, `b3e4b7b1` the one-frame loan) are each a place where two of those predicates disagreed
for a frame. Nine readers of one fact is nine chances to add a tenth; one function is the guard that cannot drift.

`owner_of(inputs)` is that function: a pure read of one frozen `PreviewInputs`, in the order a painter is installed.
`may_paint` answers "who paints the NEXT frame", `may_want` "may the renderer be asked to stage one", `may_seek_any`
"is every timeline frame reachable on demand", `kind` "who answers the transport". What the owner deliberately does
NOT answer is anything that depends on the picture's own identity (the pane's `shown`, a seek generation, a frame
index): those checks stay in the page, at the frame they are about, because they are about THIS picture and not about
the pane.

No Qt here: no widget is called and nothing is imported from PySide6, so the decision is testable as a table of
snapshots with no window. `inputs` is built by `preview.inputs.inputs_of(page)` - the ONE adapter that reads the page,
once per field - which is what lets a test build a snapshot with a plain constructor and no page at all.

The two readings that need a widget stay out on purpose:

* the pane's VISIBILITY (`pane.isVisible()`) is ANDed onto `may_want` by the page: `may_want` is "the transport wants a
  frame", visibility is "somebody is there to see it", and folding a widget call in here would make the decision
  untestable without a window;
* `has_frame()`/`shown()`/`shown_time()` are the pane's own facts, read where the frame is handled.
"""

from __future__ import annotations

from dataclasses import dataclass

from .inputs import PreviewInputs
from .state import PreviewBackendKind
from .transport import telemetry

__all__ = ["Owner", "owner_of"]


@dataclass(frozen=True)
class Owner:
    """Who owns the pane right now: the transport, the painter, the write permission and the reach.

    `clock` is the object that answers this pane's timeline when `kind` names one - the live tail, the finished file's
    decoder, or the feed chain over the display block - and `None` when nobody does. It is the raw object, not the
    transport adapter: the page still wraps it in a `ports.Clock` (`backends.backend_for`) this phase, and P4 binds the
    session's clock from it.

    `surface` is the pane itself when this owner paints it (the queue item's decoder, an export's feed, or a preview's
    one-frame loan), so a caller that wants to hand the picture somewhere has the one object that is allowed to take it.
    """

    kind: PreviewBackendKind
    clock: object | None
    surface: object | None
    may_paint: bool
    may_want: bool
    may_seek_any: bool


def owner_of(inputs: PreviewInputs) -> Owner:
    """The one painter decision: read the frozen inputs, answer who paints, who may ask, how far a press reaches.

    Every input is a field of `PreviewInputs` - `inputs_of` reads the page once, so two reads in one frame cannot
    disagree (the old code read `_queue_pane_decoder` twice). Nothing is written and no widget is called:

    * **queue_owns** - the queue tab is showing one of its own items on the pane;
    * **queue_has_item** - that field names a path or carries its own item player;
    * **queue_is_live_job** - the item shown is the file being rendered (a `realpath` identity from the adapter);
    * **queue_has_decoder** - the queue item's own player (its transport, and the pane's painter there);
    * **has_tail** - the file-following thread of the current job, if one was started;
    * **has_finished_decoder** - the finished preview file's own player;
    * **display_attached** - the renderer's frame-on-demand block is usable;
    * **is_preview** - this job is a preview, not an export;
    * **rendering** - a render process is alive (`poll()` was None when the snapshot was taken);
    * **paused** / **seek_pending** - the transport is holding, and whether it asked for one frame anyway;
    * **panning** - the pane is being dragged: a full-size display upload would land on the GPU the inference is
      using, on a picture the eye is not looking at. The display feed stands down (no paint, no want) for the length
      of the gesture. The ONE exception is a frame an outstanding loan asked for (`seek_pending`): dropping that
      answer would leave the press that asked for it open forever (review 2026-12-04 §4.3e).

    The answers, in the rules the deleted gates each held:

    * **kind** - the queue item is its OWN clock (`QUEUE_FILE`: a finished file the queue owns, whose own length is
      the axis); a finished file's decoder is; a live tail is; an export whose block is usable is the display feed;
      otherwise nobody.
    * **may_paint** - the display feed paints an export whenever the block is usable, UNLESS a playing tail is the
      timeline (the two-painter race: the feed publishing at the same time as a tail is the 18.9 s ↔ 8.97 s playhead).
      A preview's pane belongs to its tail, except for the ONE frame a strip press asked the block for. A queue item
      is painted by its own decoder, so the feed may NOT paint there (`may_paint` is the feed's permission).
    * **may_want** - paints, the transport is not holding (or it asked for one frame), and the renderer is alive: a
      held picture costs the renderer nothing, which is the whole reason the request byte exists. The queue feed
      stages nothing.
    * **may_seek_any** - the block is attached, i.e. the renderer can render ANY timeline frame on demand. This is the
      strip's REACH, not the band: what has been produced is `facts.produced_seconds`, and they are different facts.
      A queue item is a finished file, so every one of its frames is reachable without the block.

    The queue item's own decoder IS an input now: it is the object that answers that pane's transport (`clock`), and
    `queue_owns` stays the only producer of "the queue is the pane's owner".

    Two rules are carried over byte-for-byte from the old page reads:

    * an EMPTY field is one that owns the pane but shows no path and no item player - unless a render is live: then
      the only thing there is to show IS the render, and its feed/tail must paint rather than the empty field
      swallowing every frame (owner, 2026-12-02: "превью не поехало" on the Render Queue tab at 80 %);
    * the field showing the item THAT IS BEING RENDERED falls through too: the pane's only picture with a compare is
      the renderer's own (the feed/tail), not the item's input. Owning it there would hand the pane to the input and
      the compare would refuse itself ("the input beside itself is not a comparison") - the owner's "нет сравнения"
      (2026-12-02) on the queue tab at 80 %.
    """
    if inputs.queue_owns and not ((not inputs.queue_has_item or inputs.queue_is_live_job) and inputs.rendering):
        # The queue item is the pane's one owner there: the feed stages nothing, the tail's frames are dropped.
        # An EMPTY field or the item ITSELF while a render is live is the exception (the render is what there is to
        # show and to compare), so that page falls through to the ordinary selection below.
        kind = PreviewBackendKind.QUEUE_FILE
    elif inputs.has_finished_decoder:
        kind = PreviewBackendKind.FINISHED_FILE
    elif inputs.has_tail:
        kind = PreviewBackendKind.LIVE_TAIL
    elif inputs.display_attached and not inputs.is_preview:
        kind = PreviewBackendKind.DISPLAY_FEED
    else:
        kind = PreviewBackendKind.NONE

    if kind is PreviewBackendKind.QUEUE_FILE:
        # The queue item's own decoder paints: the feed may not (`may_paint` is the feed's permission), and it never
        # stages anything. Every frame of a finished file is reachable without the renderer's block.
        may_paint = False
        may_want = False
        may_seek_any = True
    else:
        if not inputs.display_attached:
            # No block, nothing to show through it.
            may_paint = False
        elif not inputs.is_preview:
            # An export: the feed owns the pane only while NO tail exists. A tail - playing or held - is the timeline
            # and the pane's painter: a press during an export starts one (seek.py) and answers from the growing file.
            # Naming the feed whenever a tail existed while paused dropped every tail frame and left the seek snapping
            # back (live 2026-12-14: `pane frames dropped_kind=6 painted=0`, `scrub snapback why=ask-not-shown`).
            may_paint = not inputs.has_tail
        else:
            # A preview: the tail is the painter, except for exactly the frame a strip press asked the block for.
            may_paint = inputs.seek_pending
        if inputs.panning and not inputs.seek_pending:
            # A pan runs alone. `may_paint` is the DISPLAY FEED's permission, so this is where the gesture stands it
            # down - not a second refusal in the host. `may_want` below falls with it, so the renderer stops paying
            # for pictures nobody shows. A pending loan keeps its one answer: the press must still close.
            may_paint = False
        # A held pane costs the renderer nothing: the transport asked for one frame, or nobody is watching. This is
        # the whole reason the request byte exists.
        may_want = bool(may_paint and (not inputs.paused or inputs.seek_pending) and inputs.rendering)
        # ONE authority for "how far can a press reach": `facts.reach_seconds` already answers the whole clip for a
        # finished file (its own decoder seeks it) and for a queue item. `may_seek_any` said only "the block is
        # attached", so a finished preview with no block reported False while reach said duration (2026-12-03 review).
        may_seek_any = bool(inputs.display_attached or inputs.has_finished_decoder)

    if kind is PreviewBackendKind.QUEUE_FILE:
        clock = inputs.queue_decoder
    elif kind is PreviewBackendKind.LIVE_TAIL:
        clock = inputs.tail
    elif kind is PreviewBackendKind.FINISHED_FILE:
        clock = inputs.finished_decoder
    elif kind is PreviewBackendKind.DISPLAY_FEED:
        clock = inputs.feed or inputs.display
    else:
        clock = None

    surface = None
    if kind is PreviewBackendKind.QUEUE_FILE or may_paint:
        # The queue item paints the pane through its own decoder; the display paints it through the feed.
        surface = inputs.surface

    # The old line printed only the WINNER (`pane owner source=...`), never the facts that produced it. This one
    # names every permission input and the three answers, deduped on that whole tuple: a tick that answers the same
    # question is silent, a changed owner or permission speaks. It is still a read - nothing here writes state.
    telemetry.decision_line(
        "owner decide",
        (str(getattr(kind, "value", kind)), bool(may_paint), bool(may_want), bool(may_seek_any)),
        winner=str(getattr(kind, "value", kind)),
        queue_owns=int(inputs.queue_owns), queue_has_item=int(inputs.queue_has_item),
        queue_is_live_job=int(inputs.queue_is_live_job), queue_has_decoder=int(inputs.queue_has_decoder),
        has_tail=int(inputs.has_tail), has_finished_decoder=int(inputs.has_finished_decoder),
        display_attached=int(inputs.display_attached), is_preview=int(inputs.is_preview),
        rendering=int(inputs.rendering), paused=int(inputs.paused), seek_pending=int(inputs.seek_pending),
        panning=int(inputs.panning),
        may_paint=int(bool(may_paint)), may_want=int(bool(may_want)),
        may_seek_any=int(bool(may_seek_any)))
    return Owner(kind=kind, clock=clock, surface=surface, may_paint=bool(may_paint),
                 may_want=may_want, may_seek_any=may_seek_any)
