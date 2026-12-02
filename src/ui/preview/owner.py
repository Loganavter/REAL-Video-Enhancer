"""One picture, one painter - decided once.

Why this module exists. "Who paints this pane" used to be eight separate predicates on `ProcessTab`
(`_display_paints_pane`, `_display_owns_pane`, `_preview_backend_kind`, `_tail_should_run`, `_display_should_want`,
`_display_can_seek_any_frame` and the two hand-written frame gates). Every one of them asked the same handful of raw
facts - is the queue tab showing its item, is there a live tail, is there a preview decoder, is the display block
attached, is this a preview job, is a render process alive - and answered a different slice of the same question. The
painter races the audit records (`3791f9e8` two painters on one pane, `48455ff9` the thumbnail undoing a seek,
`f17cbfff` the queue hand-back, `b3e4b7b1` the one-frame loan) are each a place where two of those predicates disagreed
for a frame. Nine readers of one fact is nine chances to add a tenth; one function is the guard that cannot drift.

`owner_of(page)` is that function: a pure read of the page's raw inputs, in the order a painter is installed.
`may_paint` answers "who paints the NEXT frame", `may_want` "may the renderer be asked to stage one", `may_seek_any`
"is every timeline frame reachable on demand", `kind` "who answers the transport". What the owner deliberately does NOT
answer is anything that depends on the picture's own identity (the pane's `shown`, a seek generation, a frame index):
those checks stay in the page, at the frame they are about, because they are about THIS picture and not about the pane.

No Qt here: no widget is called and nothing is imported from PySide6, so the decision is testable as a table of page
shapes with no window. `page` is duck-typed - any object with the raw attributes works, which is what lets the page's
harness build one with `object.__new__` and a test build one with `SimpleNamespace`.

The two readings that need a widget stay out on purpose:

* the pane's VISIBILITY (`pane.isVisible()`) is ANDed onto `may_want` by the page: `may_want` is "the transport wants a
  frame", visibility is "somebody is there to see it", and folding a widget call in here would make the decision
  untestable without a window;
* `has_frame()`/`shown()`/`shown_time()` are the pane's own facts, read where the frame is handled.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .state import PreviewBackendKind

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


def owner_of(page) -> Owner:
    """The one painter decision: read the page's raw inputs, answer who paints, who may ask, how far a press reaches.

    The raw inputs, and nothing else (no widget is called, nothing is written):

    * `_queue_pane_owns` - the queue tab is showing one of its own items on the pane;
    * `_queue_pane_decoder` - the queue item's own player (its transport, and the pane's painter there);
    * `_live_tail` - the file-following thread of the current job, if one was started;
    * `_preview_decoder` - the finished preview file's own player;
    * `_display.attached` - the renderer's frame-on-demand block is usable;
    * `isPreview` - this job is a preview, not an export;
    * `renderProcess` - alive (`poll()` is None) while the renderer can answer;
    * `_preview_paused` / `_display_seek_pending` - the transport is holding, and whether it asked for one frame anyway.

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
    `_queue_pane_owns` stays the only producer of "the queue is the pane's owner".
    """
    queue_owns = bool(getattr(page, "_queue_pane_owns", False))
    queue_path = str(getattr(page, "_queue_pane_path", None) or "")
    queue_decoder = getattr(page, "_queue_pane_decoder", None)
    #: The queue tab owns the pane but shows NOTHING there (no path, no item player). That field is empty on
    #: purpose - unless a render is live: then the only thing there is to show IS the render, and its feed/tail
    #: must paint rather than the empty field swallowing every frame (owner, 2026-12-02: "превью не поехало" on the
    #: Render Queue tab at 80 % - a live render behind an empty field).
    queue_empty = queue_owns and not queue_path and queue_decoder is None
    #: The queue tab shows the item THAT IS BEING RENDERED: the pane's only picture with a compare is the renderer's
    #: own (the feed/tail), not the item's input file. Owning it there would hand the pane to the input, and the
    #: compare would refuse itself ("the input beside itself is not a comparison") - the owner's "нет сравнения"
    #: (2026-12-02) on the queue tab at 80 %.
    queue_live_job = False
    if queue_owns and not queue_empty:
        shown_input = str(getattr(page, "_queue_pane_input", None) or queue_path or "")
        render_input = str(getattr(getattr(page, "currentRenderOptions", None), "inputFile", "") or "")
        if shown_input and render_input:
            try:
                queue_live_job = os.path.realpath(shown_input) == os.path.realpath(render_input)
            except Exception:
                queue_live_job = shown_input == render_input
    queue_decoder = getattr(page, "_queue_pane_decoder", None)
    tail = getattr(page, "_live_tail", None)
    decoder = getattr(page, "_preview_decoder", None)
    reader = getattr(page, "_display", None)
    attached = reader is not None and bool(getattr(reader, "attached", False))
    preview = bool(getattr(page, "isPreview", False))
    paused = bool(getattr(page, "_preview_paused", True))
    pending = bool(getattr(page, "_display_seek_pending", False))
    process = getattr(page, "renderProcess", None)
    rendering = process is not None and process.poll() is None

    if queue_owns and not ((queue_empty or queue_live_job) and rendering):
        # The queue item is the pane's one owner there: the feed stages nothing, the tail's frames are dropped.
        # An EMPTY field or the item ITSELF while a render is live is the exception (the render is what there is to
        # show and to compare), so that page falls through to the ordinary selection below.
        kind = PreviewBackendKind.QUEUE_FILE
    elif decoder is not None:
        kind = PreviewBackendKind.FINISHED_FILE
    elif tail is not None:
        kind = PreviewBackendKind.LIVE_TAIL
    elif attached and not preview:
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
        if not attached:
            # No block, nothing to show through it.
            may_paint = False
        elif not preview:
            # An export: the feed owns the pane unless a PLAYING tail is the timeline. A held export has no tail, so the
            # one-frame loan is untouched.
            may_paint = not (tail is not None and not paused)
        else:
            # A preview: the tail is the painter, except for exactly the frame a strip press asked the block for.
            may_paint = pending
        # A held pane costs the renderer nothing: the transport asked for one frame, or nobody is watching. This is
        # the whole reason the request byte exists.
        may_want = bool(may_paint and (not paused or pending) and rendering)
        # ONE authority for "how far can a press reach": `facts.reach_seconds` already answers the whole clip for a
        # finished file (its own decoder seeks it) and for a queue item. `may_seek_any` said only "the block is
        # attached", so a finished preview with no block reported False while reach said duration (2026-12-03 review).
        may_seek_any = bool(attached or decoder is not None)

    if kind is PreviewBackendKind.QUEUE_FILE:
        clock = queue_decoder
    elif kind is PreviewBackendKind.LIVE_TAIL:
        clock = tail
    elif kind is PreviewBackendKind.FINISHED_FILE:
        clock = decoder
    elif kind is PreviewBackendKind.DISPLAY_FEED:
        clock = getattr(page, "_feed", None) or reader
    else:
        clock = None

    surface = None
    if kind is PreviewBackendKind.QUEUE_FILE or may_paint:
        # The queue item paints the pane through its own decoder; the display paints it through the feed.
        surface = getattr(getattr(getattr(page, "page_handles", None), "proc", None), "previewLabel", None)

    return Owner(kind=kind, clock=clock, surface=surface, may_paint=bool(may_paint),
                 may_want=may_want, may_seek_any=may_seek_any)
