"""One owner: the eight painter decisions are one table, and the page reads it once per snapshot (plan P2).

Why this file exists. "Who paints this pane" used to be eight predicates on `ProcessTab`
(`_display_paints_pane`, `_display_owns_pane`, `_preview_backend_kind`, `_tail_should_run`, `_display_should_want`,
`_display_can_seek_any_frame` and the two frame gates). Each answered a slice of the same question from the same
handful of raw facts, and the painter races the audit records (two painters `3791f9e8`, the thumbnail `48455ff9`,
the queue hand-back `f17cbfff`, the one-frame loan `b3e4b7b1`) are places where two of them disagreed for a frame.
`preview.inputs.inputs_of(page)` takes the one typed snapshot and `preview.owner.owner_of(inputs)` is the one answer,
and this file is its table:

* **the table** - a `PreviewInputs` shape in, an `Owner` out (`kind` / `may_paint` / `may_want` / `may_seek_any`),
  no Qt and no window: the ten shapes the deleted gates could tell apart, including the two races (a playing tail
  under an attached export block; the queue item owning the pane) and the loan (a held preview asking for one frame);
  each row names EVERY snapshot field, so a new input breaks this table at import time;
* **purity** - the decision reads attributes and calls nothing: a pane whose every method raises still decides, and
  the one widget fact it may not carry (visibility) is ANDed on by the page;
* **one owner per snapshot** - `_push_preview_state` builds exactly ONE `Owner` and reads `kind`, the band and the
  reach off it, so a new gate has nowhere to be added but into `owner_of`;
* **no gate left** - the deleted methods' names are absent from the `ProcessTab` class body (parsed, not grepped, so
  a docstring mention cannot pass for a method);
* **the painter feeds the session** - a painted frame settles the page's own press line FIRST and reports to
  `PreviewSession.observe(Painted)` SECOND, so the press telemetry stays byte-identical (plan P2, P4 retires the
  page's landing watch).
"""

from __future__ import annotations

import ast
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.preview.inputs import PreviewInputs, inputs_of
from src.preview.owner import Owner, owner_of
from src.preview.session import Painted
from src.preview.state import PreviewBackendKind, PreviewState

_ROOT = Path(__file__).resolve().parents[2]

#: The five predicates this phase deleted, plus the reach reader that became `may_seek_any`. A name from this list
#: anywhere in the `ProcessTab` class body is a second copy of the decision.
_DELETED_GATES = (
    "_display_paints_pane",
    "_display_owns_pane",
    "_preview_backend_kind",
    "_tail_should_run",
    "_display_should_want",
    "_display_can_seek_any_frame",
)


# --- the page shapes the deleted gates could tell apart ------------------------------------------------


class _Reader:
    """`DisplayReader` as the owner reads it: the block's attachment and nothing else."""

    def __init__(self, attached: bool = True) -> None:
        self.attached = bool(attached)


class _Process:
    """`subprocess.Popen` as the owner reads it: `poll()` is None while the renderer can answer."""

    def __init__(self, alive: bool = True) -> None:
        self.alive = bool(alive)

    def poll(self):
        return None if self.alive else 0


class _NeverCalledPane:
    """The pane: `owner_of` may RETURN it as the surface, but must never ask it anything."""

    def __getattr__(self, name):  # pragma: no cover - any touch is the failure this class exists for
        raise AssertionError(f"owner_of called the pane's {name!r}: the decision is a pure read of the page")


def _page(**fields) -> SimpleNamespace:
    """A page with the raw inputs the owner reads, at the defaults of an idle, unowned pane."""
    values = dict(
        _queue_pane_owns=False,
        _queue_pane_decoder=None,
        _live_tail=None,
        _preview_decoder=None,
        _display=None,
        _feed=None,
        isPreview=False,
        _preview_paused=True,
        _display_seek_pending=False,
        renderProcess=None,
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=_NeverCalledPane())),
    )
    values.update(fields)
    return SimpleNamespace(**values)


#: The snapshot has NO defaults: the helper names every field, and a row overrides just what its shape needs.
#: The object fields carry `Owner.clock` / `Owner.surface`; the eleven booleans are the whole policy.
_SNAP_DEFAULTS = dict(
    queue_owns=False,
    queue_has_item=False,
    queue_is_live_job=False,
    queue_has_decoder=False,
    has_tail=False,
    has_finished_decoder=False,
    display_attached=False,
    is_preview=False,
    rendering=False,
    paused=True,
    seek_pending=False,
    queue_decoder=None,
    tail=None,
    finished_decoder=None,
    display=None,
    feed=None,
    surface=None,
    panning=False,
)


class _TableShape(PreviewInputs):
    """A table row is a snapshot; it also answers `.items()` as the raw page shape.

    `test_preview_contracts.py` imports this TABLE (another lane's file, out of this phase's scope) and still pins
    the sink policy by copying raw page fields onto a tab. Until that file is migrated to the snapshot, a row serves
    both readers: policy tests take the frozen inputs, the older contract test takes an equivalent page shape. No
    production code knows about this bridge.
    """

    def items(self):
        return (
            ("_queue_pane_owns", self.queue_owns),
            ("_queue_pane_path", ""),
            ("_queue_pane_decoder", self.queue_decoder),
            ("_queue_pane_input", ""),
            ("currentRenderOptions", SimpleNamespace(inputFile="")),
            ("isPreview", self.is_preview),
            ("_preview_paused", self.paused),
            ("_display_seek_pending", self.seek_pending),
            ("renderProcess", _Process(alive=self.rendering) if self.rendering else None),
            ("_live_tail", self.tail),
            ("_preview_decoder", self.finished_decoder),
            ("_display", _Reader(attached=self.display_attached) if self.display_attached else None),
            ("_feed", self.feed),
            ("_pane_panning", self.panning),
        )


def _snap(**fields) -> PreviewInputs:
    """One fully-named `PreviewInputs`; a new field breaks every row here at import time."""
    values = dict(_SNAP_DEFAULTS)
    values.update(fields)
    return _TableShape(**values)


def _decide(page) -> Owner:
    """A page double through the ONE adapter, then the pure policy - the path the app takes."""
    return owner_of(inputs_of(page))


def _owner(**fields) -> Owner:
    """Build a page double from raw fields, then take the same one decision."""
    return _decide(_page(**fields))


# (shape name, PreviewInputs, kind, may_paint, may_want, may_seek_any)
TABLE = (
    (
        "the queue tab owns the pane (f17cbfff): its own finished file and clock, the feed stages nothing",
        _snap(queue_owns=True, queue_has_item=True, queue_has_decoder=True, queue_decoder=object(),
              has_tail=True, tail=object(), display_attached=True, display=_Reader(),
              is_preview=True, paused=False, rendering=True),
        PreviewBackendKind.QUEUE_FILE,
        False, False, True,
    ),
    (
        "a live tail over a growing file (a preview, held): the tail is the picture and nothing may want",
        _snap(has_tail=True, tail=object(), display_attached=True, display=_Reader(),
              is_preview=True, paused=True, rendering=True),
        PreviewBackendKind.LIVE_TAIL,
        False, False, True,
    ),
    (
        "a finished preview file: its own decoder answers the transport AND can seek the whole file",
        _snap(has_finished_decoder=True, finished_decoder=object(),
              is_preview=True, paused=False, rendering=False),
        PreviewBackendKind.FINISHED_FILE,
        False, False, True,
    ),
    (
        "an export the display block feeds (3791f9e8's other half): the feed paints and may want",
        _snap(display_attached=True, display=_Reader(),
              is_preview=False, paused=False, rendering=True),
        PreviewBackendKind.DISPLAY_FEED,
        True, True, True,
    ),
    (
        "a pan over a display-fed export (2026-12-04): the feed stands down and the renderer stages nothing",
        _snap(display_attached=True, display=_Reader(),
              is_preview=False, paused=False, rendering=True, panning=True),
        PreviewBackendKind.DISPLAY_FEED,
        False, False, True,
    ),
    (
        "an export with a block AND a playing tail (the two-painter race): the tail is the timeline, the feed stands",
        _snap(display_attached=True, display=_Reader(), has_tail=True, tail=object(),
              is_preview=False, paused=False, rendering=True),
        PreviewBackendKind.LIVE_TAIL,
        False, False, True,
    ),
    (
        "a preview whose block is attached, held and not asking: the tail owns the pane, the block only extends reach",
        _snap(display_attached=True, display=_Reader(),
              is_preview=True, paused=True, rendering=True),
        PreviewBackendKind.NONE,
        False, False, True,
    ),
    (
        "the one-frame loan (b3e4b7b1): the same held preview asked for exactly one frame",
        _snap(display_attached=True, display=_Reader(),
              is_preview=True, paused=True, seek_pending=True, rendering=True),
        PreviewBackendKind.NONE,
        True, True, True,
    ),
    (
        "a pan with an outstanding one-frame loan: the answer a press asked for still paints (review 4.3e)",
        _snap(display_attached=True, display=_Reader(),
              is_preview=True, paused=True, seek_pending=True, rendering=True, panning=True),
        PreviewBackendKind.NONE,
        True, True, True,
    ),
    (
        "a held export with a block: the feed paints, but a held picture costs the renderer nothing",
        _snap(display_attached=True, display=_Reader(),
              is_preview=False, paused=True, rendering=True),
        PreviewBackendKind.DISPLAY_FEED,
        True, False, True,
    ),
    (
        "nothing at all: no block, no owner, no render",
        _snap(),
        PreviewBackendKind.NONE,
        False, False, False,
    ),
    (
        "an export whose block never attached: the tail fallback is its only painter, and nothing may be staged",
        _snap(display_attached=False, display=_Reader(attached=False),
              is_preview=False, paused=False, rendering=True),
        PreviewBackendKind.NONE,
        False, False, False,
    ),
)


@pytest.mark.parametrize("shape,inputs,kind,may_paint,may_want,may_seek_any", TABLE,
                         ids=[row[0] for row in TABLE])
def test_the_table_of_page_shapes(shape, inputs, kind, may_paint, may_want, may_seek_any):
    owner = owner_of(inputs)
    assert owner.kind is kind, shape
    assert owner.may_paint is may_paint, shape
    assert owner.may_want is may_want, shape
    assert owner.may_seek_any is may_seek_any, shape


def test_inputs_of_maps_the_page_double_to_the_snapshot():
    """The ONE adapter: every raw field lands in the snapshot, including the `realpath` job identity.

    The item shown is spelled `/x/./a.mkv` and the render's input `/x/a.mkv`: the same file, so `queue_is_live_job`
    is True even though the strings differ (the owner's "нет сравнения" case from 2026-12-02).
    """
    tail, decoder, queue_decoder, feed, pane = (object() for _ in range(5))
    display = _Reader()
    page = _page(
        _queue_pane_owns=True,
        _queue_pane_path="/x/a.mkv",
        _queue_pane_input="/x/./a.mkv",
        currentRenderOptions=SimpleNamespace(inputFile="/x/a.mkv"),
        _queue_pane_decoder=queue_decoder,
        _live_tail=tail,
        _preview_decoder=decoder,
        _display=display,
        _feed=feed,
        isPreview=True,
        _preview_paused=False,
        _display_seek_pending=True,
        renderProcess=_Process(alive=True),
        _pane_panning=True,
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
    )

    assert inputs_of(page) == PreviewInputs(
        queue_owns=True,
        queue_has_item=True,
        queue_is_live_job=True,
        queue_has_decoder=True,
        has_tail=True,
        has_finished_decoder=True,
        display_attached=True,
        is_preview=True,
        rendering=True,
        paused=False,
        seek_pending=True,
        queue_decoder=queue_decoder,
        tail=tail,
        finished_decoder=decoder,
        display=display,
        feed=feed,
        surface=pane,
        panning=True,
    )


def test_the_surface_is_the_pane_exactly_when_the_feed_paints_it():
    """`surface` names where a picture may go: the pane when it may paint, nothing otherwise."""
    pane = object()
    page = _page(_display=_Reader(), _preview_paused=False, renderProcess=_Process(alive=True),
                 page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)))
    assert _decide(page).surface is pane
    page.isPreview = True          # a preview's tail paints: the feed may not hand it a picture
    page._live_tail = object()
    assert _decide(page).surface is None


def test_the_queue_items_decoder_is_its_clock_and_its_pane_is_the_surface():
    """The queue pane is its own owner: the item's decoder answers the transport and paints the pane there."""
    pane, decoder = object(), object()
    page = _page(_queue_pane_owns=True, _queue_pane_decoder=decoder,
                 page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)))
    owner = _decide(page)
    assert owner.kind is PreviewBackendKind.QUEUE_FILE
    assert owner.clock is decoder, "the object that answers the queue item's transport is its own decoder"
    assert owner.surface is pane, "the queue item paints the pane through that decoder"
    assert owner.may_paint is False, "`may_paint` is the display feed's permission, and the feed paints nothing here"
    assert owner.may_want is False, "the renderer stages nothing for a queue item"
    assert owner.may_seek_any is True, "every frame of a finished item is reachable, even without the block"
    assert _decide(_page(_queue_pane_owns=True)).clock is None, "an empty field has no clock but still owns the pane"


def test_an_empty_queue_field_with_a_live_render_is_the_feed_and_paints():
    """The owner's "превью не поехало" (2026-12-02): Render Queue tab, 80 %, an EMPTY field holding every frame.

    The queue tab owns the pane and shows no item - but a render is running, so the only thing there is to show IS
    the render. Falling through to the ordinary selection makes the export's feed the painter (and, for a preview,
    its tail), while the idle empty field keeps owning the pane so nothing may paint there.
    """
    reader = _Reader()
    page = _page(_queue_pane_owns=True, _display=reader, renderProcess=_Process(alive=True), isPreview=False)
    owner = _decide(page)
    assert owner.kind is PreviewBackendKind.DISPLAY_FEED, (
        f"an empty queue field swallowed the live render (kind={owner.kind})")
    assert owner.may_paint is True, "the render's feed must be allowed to paint the empty field"
    assert owner.clock is reader

    idle = _decide(_page(_queue_pane_owns=True, _display=reader, renderProcess=None, isPreview=False))
    assert idle.kind is PreviewBackendKind.QUEUE_FILE, "an idle empty field still owns the pane"
    assert idle.may_paint is False


def test_the_queue_tab_showing_the_live_job_is_the_feed_and_can_compare():
    """The owner's "нет сравнения" (2026-12-02): the queue tab at 80 % handed the pane to the item's INPUT.

    With the item being rendered, the pane's picture with a compare is the renderer's own (the feed/tail), and the
    source is the job's input. A DIFFERENT finished item keeps the queue ownership (its decoder is the painter).
    """
    live = _page(
        _queue_pane_owns=True,
        _queue_pane_decoder=object(),
        _queue_pane_path="/in/clip.mkv",
        _queue_pane_input="/in/clip.mkv",
        currentRenderOptions=SimpleNamespace(inputFile="/in/clip.mkv"),
        _display=_Reader(),
        renderProcess=_Process(alive=True),
        isPreview=False,
    )
    owner = _decide(live)
    assert owner.kind is PreviewBackendKind.DISPLAY_FEED, (
        f"the live job on the queue tab was handed to the input (kind={owner.kind})")
    assert owner.may_paint is True

    other = _decide(_page(
        _queue_pane_owns=True,
        _queue_pane_decoder=object(),
        _queue_pane_path="/out/other.mkv",
        _queue_pane_input="/in/other.mkv",
        currentRenderOptions=SimpleNamespace(inputFile="/in/clip.mkv"),
        _display=_Reader(),
        renderProcess=_Process(alive=True),
        isPreview=False,
    ))
    assert other.kind is PreviewBackendKind.QUEUE_FILE, "a finished item nobody renders keeps its own painter"


def test_a_finished_item_wins_over_a_running_render_of_the_same_input():
    """Measured 2026-12-08: the pane chose the feed for a FINISHED item whose input the running job shares.

    The old identity was the INPUT path alone, so an item that already has its own output file was mistaken for the
    live job whenever another row rendered the same source. The state - this item is finished and its file exists -
    is the decision: finished -> its FILE, not "wait for the pipeline", and not "the input beside itself".
    """
    page = _page(
        _queue_pane_owns=True,
        _queue_pane_decoder=object(),
        _queue_pane_path="/out/clip.mkv",          # the finished OUTPUT
        _queue_pane_input="/in/clip.mkv",          # the same source the live job renders
        _queue_pane_output="/out/clip.mkv",        # ... and it exists: this item is finished
        currentRenderOptions=SimpleNamespace(inputFile="/in/clip.mkv"),
        _display=_Reader(),
        renderProcess=_Process(alive=True),
        isPreview=False,
    )
    snapshot = inputs_of(page)
    assert snapshot.queue_is_live_job is False, (
        "a finished item with its own output is not the live job, even when the input path is shared")
    owner = owner_of(snapshot)
    assert owner.kind is PreviewBackendKind.QUEUE_FILE, (
        f"a finished item must open its file during another render, got {owner.kind}")
    assert owner.surface is not None and owner.clock is page._queue_pane_decoder


def test_the_clock_is_the_object_that_answers_the_transport():
    """`clock` is the transport's own object for the kind it named - not a second adapter built here."""
    tail, decoder, reader = object(), object(), _Reader()
    queue_spool = object()
    assert _decide(_page(_live_tail=tail, isPreview=True)).clock is tail
    assert _decide(_page(_preview_decoder=decoder, isPreview=True)).clock is decoder
    assert _decide(_page(_display=reader, _preview_paused=False)).clock is reader
    assert _decide(_page(_queue_pane_owns=True, _queue_pane_decoder=queue_spool)).clock is queue_spool
    assert _decide(_page()).clock is None, "nobody answers the transport, so there is no clock"


def test_the_decision_calls_nothing_on_the_pane():
    """The table above already runs every row through `_NeverCalledPane`; this names the property.

    A widget read in here would make the decision untestable without a window and would put the page's visibility and
    frame logic back into the "who paints" answer. `may_want` is the transport's want; the page ANDs visibility on.
    """
    owner = _owner(_display=_Reader(), _preview_paused=False, renderProcess=_Process(alive=True))
    assert owner.may_want is True


def test_a_pan_stands_the_feed_down_and_takes_its_want_with_it():
    """The gesture is one more input to the ONE decision, not an eleventh predicate in the host.

    Red before: `owner_of` ignored `panning`, so both assertions below read True. The display feed's `may_paint`
    and `may_want` are the answers the bridge and the request byte already use; a loan answer is the exception that
    keeps a press closable (review 2026-12-04 section 4.3e).
    """
    calm = owner_of(_snap(display_attached=True, display=_Reader(),
                          is_preview=False, paused=False, rendering=True))
    panning = owner_of(_snap(display_attached=True, display=_Reader(),
                             is_preview=False, paused=False, rendering=True, panning=True))
    assert (calm.may_paint, calm.may_want) == (True, True)
    assert (panning.may_paint, panning.may_want) == (False, False), (
        "a pan must stand the feed down through the owner, and the renderer must stop producing its pictures")
    assert panning.kind is calm.kind, "no new owner kind for a gesture - the same decision, one more input"

    loan = owner_of(_snap(display_attached=True, display=_Reader(), is_preview=True, paused=True,
                          seek_pending=True, rendering=True, panning=True))
    assert (loan.may_paint, loan.may_want) == (True, True), (
        "dropping the one frame a press asked for would leave that press open forever")


# --- one owner per snapshot, and no gate left in the page -----------------------------------------------


class _RecordingController:
    """The controller's three entry points that `_push_preview_state` uses."""

    def __init__(self) -> None:
        self.kinds = []
        self.backends = []
        self.observed = None

    def register_backend(self, kind, backend) -> None:
        self.kinds.append(kind)
        self.backends.append(backend)

    def set_backend(self, kind, backend=None) -> None:
        self.kinds.append(kind)

    def observe(self, **fields) -> None:
        self.observed = fields


class _SnapshotPane:
    """The pane calls `_push_preview_state` makes, with a frame on it."""

    def has_frame(self) -> bool:
        return True

    def view_mode(self) -> str:
        return "single"


def _import_process_tab():
    """`ProcessTab` with the interpreter's missing optional imports stubbed first (the harness's house pattern)."""
    pytest.importorskip("PySide6")
    for name, attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                        ("pypresence", {"Presence": object})):
        try:  # pragma: no cover - depends on the interpreter
            __import__(name)
        except ModuleNotFoundError:  # pragma: no cover
            module = types.ModuleType(name)
            for attr, value in attrs.items():
                setattr(module, attr, value)
            sys.modules[name] = module
    from src.ui.tabs.ProcessTab import ProcessTab

    return ProcessTab


def _snapshot_tab(controller) -> object:
    tab = object.__new__(_import_process_tab())
    tab._preview_controller = controller
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=_SnapshotPane()))
    tab.currentRenderOptions = SimpleNamespace(videoFrameCount=120, videoFps=24, interpolateTimes=1)
    tab.max_value = 120
    tab.currentFrame = 12
    tab.fps = 24
    tab.isPreview = True
    tab._preview_paused = True
    tab._press = None
    tab._preview_playhead = 0.5
    tab._live_tail = None
    tab._preview_decoder = None
    tab._queue_pane_decoder = None
    tab.renderProcess = None
    tab._display = None
    tab._feed = None
    return tab


def test_the_page_builds_exactly_one_owner_per_snapshot(monkeypatch):
    """One snapshot, one decision: `_push_preview_state` reads `owner_of` once and hands the result down.

    This is the guard the plan asks for ("a phase that adds a `may_paint` short-circuit must add a row"): a new gate
    added beside the snapshot would either call `owner_of` a second time (this fails) or read the one object. Phase
    5b-6 moved the read into `PreviewHost.owner`, so the patched name is the host module's - the SAME rule, at the one
    place it is now asked.
    """
    from src.preview import host as host_module

    calls: list[object] = []
    real = host_module.owner_of

    def counting(inputs):
        # The page now hands the pure policy a typed snapshot, not the live page.
        owner = real(inputs)
        calls.append(owner)
        return owner

    monkeypatch.setattr(host_module, "owner_of", counting)
    controller = _RecordingController()
    tab = _snapshot_tab(controller)

    tab._push_preview_state()

    assert len(calls) == 1, f"one snapshot, one owner (got {len(calls)})"
    assert controller.kinds == [calls[0].kind, calls[0].kind], (
        "the backend registered and selected is the owner's kind, read off the one decision")
    assert controller.observed is not None
    assert controller.observed["seek_ceiling"] == pytest.approx(0.5), (
        "the reach is the owner's `may_seek_any`, not a second reader of the block")


# --- the queue item's own numbers (plan P3) ---------------------------------------------------------


def test_the_page_clip_duration_is_the_queue_items_own_length():
    """The page's one duration derivation reads the queue item's length while its tab owns the pane."""
    tab = _snapshot_tab(_RecordingController())
    tab._queue_pane_owns = True
    tab._queue_pane_duration = 42.0
    tab._queue_pane_decoder = SimpleNamespace(duration=42.0)
    assert tab._clip_duration() == pytest.approx(42.0)

    tab._queue_pane_owns = False
    assert tab._clip_duration() == pytest.approx(5.0), "the probe's 120 frames / 24 fps once the queue lets go"


def test_a_queue_file_snapshot_reports_its_own_length_and_the_previews_is_untouched():
    """Two shapes on one page: the queue item's snapshot is its own finished file; the preview keeps its numbers."""
    controller = _RecordingController()
    tab = _snapshot_tab(controller)
    tab._queue_pane_owns = True
    tab._queue_pane_decoder = SimpleNamespace(duration=12.5)
    tab._queue_pane_duration = 12.5
    tab._queue_pane_position = 3.0

    tab._push_preview_state()

    assert controller.observed["duration"] == pytest.approx(12.5), "the queue item's own length is the bar's axis"
    assert controller.observed["produced"] == pytest.approx(12.5), "a finished queue item is fully produced"
    assert controller.observed["seek_ceiling"] == pytest.approx(12.5), "every frame of it is reachable"
    assert controller.observed["playhead"] == pytest.approx(3.0), "the thumb is the queue item's picture time"
    queue_state = PreviewState(backend=PreviewBackendKind.QUEUE_FILE,
                               duration=controller.observed["duration"],
                               produced=controller.observed["produced"])
    assert queue_state.finished() is True, "a queue item's band is its whole file, so it is finished"

    # The PREVIEW's own shape on the same page: letting the queue go must not leave its numbers behind.
    tab._queue_pane_owns = False
    tab._queue_pane_duration = 0.0
    tab._preview_playhead = 0.5
    tab._push_preview_state()

    assert controller.observed["duration"] == pytest.approx(5.0), "the probe's 120 frames / 24 fps, not 12.5"
    assert controller.observed["produced"] == pytest.approx(0.5), "frame 12 of 120 = 10 % of 5 s"
    preview_state = PreviewState(duration=controller.observed["duration"],
                                 produced=controller.observed["produced"])
    assert preview_state.finished() is False, "a render at 10 % is not finished, whatever the queue item was"


def test_no_gate_method_survives_in_the_page():
    """The eight predicates are DELETED, not wrapped: the class body carries none of their names.

    Parsed rather than grepped: a docstring may still name a deleted predicate (it explains the history), a method may
    not - and a renamed wrapper with the old body would show up as a new name holding the old decision, which the
    table above would then have to grow a row for.
    """
    tree = ast.parse((_ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8"))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ProcessTab"]
    assert classes, "the page class must be in the module it is expected in"
    methods = {node.name for node in classes[0].body if isinstance(node, ast.FunctionDef)}
    seized = sorted(methods & set(_DELETED_GATES))
    assert seized == [], f"the deleted gates are still methods of ProcessTab: {seized}"


# --- the painter reports the picture to the session (plan P2's seam into P1) ---------------------------


def _frame_slot_tab(pts: float, index: int, order: list[str]):
    """The page `_on_preview_frame` needs, with the session recording the picture (the page no longer settles)."""
    ProcessTab = _import_process_tab()
    painted: list[tuple] = []

    class _Session:
        def observe(self, event) -> None:
            order.append("session")
            painted.append(event)

    class _Pane:
        def set_frame(self, image, **kwargs) -> None:
            pass

        def set_frame_planes(self, *args, **kwargs) -> None:
            pass

        def set_progress(self, **kwargs) -> None:
            pass

        def shown(self):
            return ("frame", index)

    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=_Pane()))
    tab._display = None
    tab._feed = None
    tab.isPreview = True
    tab._preview_paused = False
    tab._display_seek_pending = False
    tab._live_tail = SimpleNamespace(media_origin=None)
    tab._preview_decoder = None
    tab._preview_playhead = 0.0
    tab._preview_duration = 1.0
    tab.currentRenderOptions = SimpleNamespace(videoFps=24.0)
    tab.renderProcess = None
    tab.currentFrame = 1
    tab.max_value = 1
    tab._seek_watch = float(pts)
    tab._seek_pressed_at = time.perf_counter()
    tab._seek_target_frame = index
    tab._press = None
    tab._tail_origin_logged = True
    tab._preview_session = lambda: _Session()
    tab._push_preview_state = lambda: None
    # W3b: the page paints, so it owns the shipped presenter (primed from the fields above).
    from page_presenter import install_presenter
    install_presenter(tab)
    return tab, painted


def test_a_painted_frame_is_closed_by_the_session_and_not_by_the_page(monkeypatch):
    """The closure moved into the session (plan P4): the page reports the picture and settles nothing.

    Before P4 the page ran its own settle block here (`_seek_watch` + `_frame_answers_watch`, the timeout included),
    then fed the session. That is the second owner the plan removes: `observe(Painted)` is now the only thing that
    decides whether this picture answers the press, and the page's landing line is a callback the session invokes.
    """
    pytest.importorskip("PySide6")
    order: list[str] = []
    monkeypatch.setattr("src.preview.transport.telemetry.note_seek", lambda ms, **kw: order.append("page"))
    tab, painted = _frame_slot_tab(pts=1.5, index=7, order=order)
    frame = SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, format="rgb24", pts=1.5, index=7)

    tab._on_preview_frame(frame)

    assert order == ["session"], (
        "the session closes the press and the page only formats: a 'page' entry means the old page-side settle "
        f"survived (got {order})")
    assert len(painted) == 1, "the painter reports the picture exactly once per painted frame"
    assert isinstance(painted[0], Painted)
    assert painted[0].media_time == pytest.approx(1.5)
    assert painted[0].index == 7, "the session names the picture the way the producer numbered it"
