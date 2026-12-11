"""One typed snapshot of the page's raw owner inputs (plan P2a).

`owner_of` used to reach into the live page ten-plus times with `getattr` and even read `_queue_pane_decoder` twice -
once for "is the field empty" and again for "which object answers the transport". Between the two reads a queue
selection could land, so the answer came from two different frames. It also hid its dependencies: adding a fact
meant another invisible `getattr` in the policy and no construction site had to change.

Now there is ONE adapter, `inputs_of(page)`, and one frozen answer, `PreviewInputs`. Every page read lives here and
happens exactly once; the policy takes the snapshot and cannot read the page at all. Every field but `panning` is
required: a new input is an error at every construction site, not a field that silently answers `False`. `panning`
alone defaults to `False`, because a page that never mirrored the gesture must keep answering "not panning".

The eleven policy facts are all booleans; `panning` is the twelfth and the one with a default. The page mirrors the
pane's gesture into `_pane_panning` before each decision, so the adapter reads one field rather than calling a widget
from a Qt-free module. A page that never mirrored it (an older harness double, a pane with no gesture API) answers
`False`, which is the historical behaviour. The six object fields are the carriers `Owner.clock`/`Owner.surface`
need: the policy still decides WHICH of them answers the transport and which may take a picture, but it names them
from this one snapshot instead of reaching back into the page. They are required for the same reason the booleans are.

No Qt here: the adapter reads page attributes only (no paint, no seek), and the policy is testable with a table of
plain snapshots and no window.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = ["PreviewInputs", "inputs_of"]


@dataclass(frozen=True)
class PreviewInputs:
    """The complete, frozen set of facts the owner decision may look at. No field has a default."""

    queue_owns: bool
    queue_has_item: bool
    queue_is_live_job: bool
    queue_has_decoder: bool
    has_tail: bool
    has_finished_decoder: bool
    display_attached: bool
    is_preview: bool
    rendering: bool
    paused: bool
    seek_pending: bool

    #: The objects the policy names as `Owner.clock` / `Owner.surface`, read here just like the booleans.
    queue_decoder: object | None
    tail: object | None
    finished_decoder: object | None
    display: object | None
    feed: object | None
    surface: object | None

    #: The ONE defaulted input: the pane's gesture, mirrored by the page from `pane.is_panning()` before a decision.
    #: Old callers that never heard of the gesture keep answering "not panning".
    panning: bool = False


def inputs_of(page) -> PreviewInputs:
    """The ONE adapter: read each page input once, answer one frozen snapshot.

    The page is duck-typed (a real `ProcessTab` or a harness double); a field it does not carry answers the same
    default `getattr` answered before. Nothing is written and no widget method is called - `renderProcess.poll()` is
    the process's own question, not a paint or a seek.
    """
    #: The queue's fields now live on `page._queue` (the controller is their one writer). Read them through its one
    #: `inputs()` adapter. A page double without a controller - the harness's counted page - still answers the same
    #: four fields directly, so the read-once contract is unchanged. `__dict__` is used for the probe so a counting
    #: double never sees an extra `page._queue` read.
    queue = getattr(page, "__dict__", {}).get("_queue")
    if queue is not None and callable(getattr(queue, "inputs", None)):
        queue_owns, queue_path, shown_input, queue_output, queue_decoder = queue.inputs()
        queue_owns, queue_decoder = bool(queue_owns), queue_decoder
        queue_path = str(queue_path or "")
    else:
        queue_owns = bool(getattr(page, "_queue_pane_owns", False))
        queue_decoder = getattr(page, "_queue_pane_decoder", None)
        queue_path = str(getattr(page, "_queue_pane_path", None) or "")
        shown_input = getattr(page, "_queue_pane_input", None)
        queue_output = getattr(page, "_queue_pane_output", None)
    queue_has_item = bool(queue_path) or queue_decoder is not None

    #: The queue tab shows the very file being rendered: that picture's compare is the renderer's own (the feed/tail),
    #: not the item's input. The `realpath` identity used to live in `owner_of`; it belongs with the page reads.
    #:
    #: A FINISHED item is decided by what it HAS, not by whether the pipeline is busy (measured 2026-12-08): an item
    #: whose own output file exists paints that file even when a render is running - including a render of the same
    #: input, where the path identity alone would call the finished item "the live job" and hand the pane to the feed.
    #: `queue_has_output` is the state's own answer (job done + file readable, resolved by `job_paths`), so the
    #: finished -> FILE rule no longer waits for the pipeline to be idle.
    queue_is_live_job = False
    queue_has_output = bool(str(queue_output or ""))
    if queue_owns and queue_has_item:
        shown_input = str(shown_input or queue_path or "")
        options = getattr(page, "currentRenderOptions", None)
        render_input = str(getattr(options, "inputFile", "") or "")
        if not queue_has_output and shown_input and render_input:
            try:
                queue_is_live_job = os.path.realpath(shown_input) == os.path.realpath(render_input)
            except Exception:
                queue_is_live_job = shown_input == render_input

    tail = getattr(page, "_live_tail", None)
    decoder = getattr(page, "_preview_decoder", None)
    display = getattr(page, "_display", None)
    process = getattr(page, "renderProcess", None)
    handles = getattr(page, "page_handles", None)
    proc = getattr(handles, "proc", None)

    return PreviewInputs(
        queue_owns=queue_owns,
        queue_has_item=queue_has_item,
        queue_is_live_job=queue_is_live_job,
        queue_has_decoder=queue_decoder is not None,
        has_tail=tail is not None,
        has_finished_decoder=decoder is not None,
        display_attached=display is not None and bool(getattr(display, "attached", False)),
        is_preview=bool(getattr(page, "isPreview", False)),
        rendering=process is not None and process.poll() is None,
        paused=bool(getattr(page, "_preview_paused", True)),
        seek_pending=bool(getattr(page, "_display_seek_pending", False)),
        queue_decoder=queue_decoder,
        tail=tail,
        finished_decoder=decoder,
        display=display,
        feed=getattr(page, "_feed", None),
        surface=getattr(proc, "previewLabel", None),
        panning=bool(getattr(page, "_pane_panning", False)),
    )
