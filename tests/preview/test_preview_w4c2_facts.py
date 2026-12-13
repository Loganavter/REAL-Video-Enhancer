"""Wave W4c2: the four facts and effects the engine was still missing (B.5, B.6, B.8, B.10).

The plan's W4 bullet names them: `source_preview`, the queue item's remembered playhead, a `SetWanted(bool)` effect, and
the display block that attaches after a job has started. Each item is measured on the tree BEFORE its own change; the
rows live in `REPORT.md` under `<!-- wave-w4c2-facts -->`, and this file pins the marker.

Everything is proven offscreen: the engine states are hand-built, the page halves use the same hand-built tabs the
neighbouring files use, and nothing needs a render, a decoder or a display.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from src.preview.engine import (  # noqa: E402
    AskLoan,
    Cleared,
    DisplayAttached,
    EngineState,
    FrameArrived,
    JobStarted,
    LoanAsked,
    OwnerNamed,
    Progressed,
    SetSource,
    SetWanted,
    Source,
    SourcePreview,
    TabChanged,
    TailChanged,
    Wanted,
    step,
)
from src.preview.state import PreviewBackendKind, PreviewPhase  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "REPORT.md"
ANCHOR = "<!-- wave-w4c2-facts -->"
CLIP = 12.5


# --- the marker and its rows ------------------------------------------------------------------------


def _rows() -> list[list[str]]:
    """The wave's rows, as `[header, *rows]` with the `|---|` rule dropped."""
    text = REPORT.read_text(encoding="utf-8")
    assert ANCHOR in text, "the W4c2 table lost its anchor"
    rows: list[list[str]] = []
    for line in text.split(ANCHOR, 1)[1].splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
            continue
        if rows:
            break
    assert len(rows) >= 2, "the W4c2 table is empty"
    return [rows[0]] + rows[2:]


def test_the_wave_row_names_where_each_fact_lives_who_writes_it_and_what_changes():
    """One row per item, each naming the fact, its reader, its writer and the engine field that now owns it."""
    header, *body = _rows()
    assert header == ["item", "where it lives today", "who writes it", "who reads it", "what the engine owns"], header
    items = [row[0].strip("`") for row in body]
    assert items == ["B.5", "B.10", "B.6", "B.8"], items
    for row in body:
        assert len(row) == 5, f"a row has {len(row)} cells: {row}"
        assert "**yes**" in row[4], f"{row[0]}: the engine does not own the fact: {row[4]}"


# --- 1. source_preview (B.5) ------------------------------------------------------------------------


def test_the_engine_and_the_page_name_the_same_reach_for_a_source_preview():
    """B.5's red: the page says "the whole clip is reachable", the engine could only say "nothing exists".

    An idle queue item whose job wrote no output is playable in full (`_queue_source_preview`): the item's own file is
    there, so a press may ask for any moment. The engine's `reachable()` - the same question over its own facts - had
    only `produced` (0.0 for an item nobody upscaled), because the one fact that made the difference was not on the
    engine. Measured before the change on this tree: `page ceiling: 20.0`, `engine reachable: 0.0`. With
    `SourcePreview` the engine answers the clip's length, so the two readers agree.
    """
    from test_unprocessed_preview import _queue_tab

    page = _queue_tab(output=None, render_state="idle")
    owner = SimpleNamespace(kind=PreviewBackendKind.QUEUE_FILE, may_seek_any=True)
    assert page._preview_seek_ceiling(owner, CLIP) == pytest.approx(CLIP), "the fixture must be a source preview"

    state, _ = step(EngineState(), Progressed(produced=0.0, duration=CLIP, fps=24.0))
    assert state.reachable() == pytest.approx(0.0), "without the fact the engine can only name the produced edge"

    state, effects = step(state, SourcePreview(active=True))
    assert state.source_preview is True
    assert state.reachable() == pytest.approx(CLIP), (
        "one pane, two reaches: the page says the whole clip, the engine says nothing exists")
    assert effects == (), "a fact performs nothing"


def test_a_source_preview_that_stops_being_one_falls_back_to_the_produced_edge():
    """The other direction: the render starts (or an output appears) and the engine's reach shrinks with the fact."""
    state, _ = step(EngineState(), Progressed(produced=4.0, duration=CLIP, fps=24.0))
    state, _ = step(state, SourcePreview(active=True))
    assert state.reachable() == pytest.approx(CLIP)
    state, _ = step(state, SourcePreview(active=False))
    assert state.reachable() == pytest.approx(4.0)


def test_the_engine_keeps_the_source_preview_fact_of_the_shown_item():
    """`Progressed` does not overwrite it and a repeated announcement is the SAME state (the shadow's identity rule)."""
    state, _ = step(EngineState(), SourcePreview(active=True))
    same, effects = step(state, SourcePreview(active=True))
    assert same is state and effects == ()
    tick, _ = step(state, Progressed(produced=0.0, duration=CLIP, fps=24.0))
    assert tick.source_preview is True, "a tick of the clip's numbers is not a statement about the pane's source"


def test_the_page_reads_the_engines_copy_of_the_source_preview():
    """One writer, one reader: the page computes the fact once per push and the ceiling reads the engine's copy.

    A page with no engine keeps its own predicate (the harness contract), so the fallback is pinned here as well.
    """
    page_source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    ceiling = page_source.split("def _preview_seek_ceiling", 1)[1].split("\n    def ", 1)[0]
    assert "_engine_source_preview()" in ceiling, "the ceiling no longer reads the engine's copy of the fact"
    assert "_queue_source_preview()" not in ceiling, "the ceiling re-derives the fact the engine now owns"

    from test_unprocessed_preview import _queue_tab

    no_engine = _queue_tab(output=None, render_state="idle")
    assert getattr(no_engine, "_shadow", None) is None
    assert no_engine._engine_source_preview() is True, "a page with no engine keeps the page's own rule"


# --- 2. the remembered playhead (B.10) --------------------------------------------------------------


def test_the_engines_tab_ask_names_the_items_remembered_playhead():
    """B.10's red: the engine's ask named the RENDER's moment while the page re-opened the item at its own position.

    `queue_pane.show_item` seeks the item to `_queue_pane_positions[path]` (12.5 s here); the engine's `TabChanged` ask
    passed `state.moment` (8.4 s, where the covered painter stood), so one re-opened item had two moments. The event
    now carries the page's position and the ask names it.
    """
    covered = EngineState(source=Source.FILE, serial=3, paused=True, has_picture=True, moment=8.4, picture_serial=3)
    state, effects = step(covered, TabChanged(queue_shows_item=True, position=CLIP))
    ask = next(effect for effect in effects if isinstance(effect, AskLoan))
    assert ask.source is Source.QUEUE
    assert ask.target_s == pytest.approx(CLIP), (
        "the engine's ask names the render's moment, not the item's remembered playhead")
    assert state.loan_target == pytest.approx(CLIP), "the engine's loan must record the moment its own ask named"
    assert state.moment == pytest.approx(8.4), "a tab switch is not a picture: the baseline does not move"


def test_an_item_with_no_remembered_playhead_keeps_the_old_ask():
    """`position=None` is "the page named no moment" - a harness call from before the fact keeps its behaviour."""
    covered = EngineState(source=Source.FILE, serial=3, paused=True, has_picture=True, moment=8.4, picture_serial=3)
    state, effects = step(covered, TabChanged(queue_shows_item=True))
    ask = next(effect for effect in effects if isinstance(effect, AskLoan))
    assert ask.target_s == pytest.approx(8.4)
    assert state.loan_target is None, "no moment was named, so the loan records none"


def test_the_queue_pane_names_the_position_its_own_show_item_will_seek_to():
    """The page's half: `enter` hands the engine the SAME number `show_item` will pass to the decoder."""
    from src.preview.queue_pane import QueuePaneController

    calls: list = []
    host = SimpleNamespace(
        pause=lambda: None, reset_press=lambda: None, selection=lambda: "/out/clip.mkv",
        observe_owner=lambda event: calls.append(("owner", event)),
        wire_strip=lambda: None, show_item=lambda path: calls.append(("show", path)),
        follow_source=lambda: None, sync_transport=lambda: None, update_wanted=lambda: None,
        clear_pane=lambda: None, facts=lambda: SimpleNamespace(live_tail=None),
    )
    controller = QueuePaneController(host)
    controller._queue_pane_positions["/out/clip.mkv"] = CLIP
    controller.enter()
    event = next(event for kind, event in calls if kind == "owner")
    assert isinstance(event, TabChanged) and event.position == pytest.approx(CLIP), (
        "the tab entered without telling the engine where the item stands")


# --- 3. SetWanted (B.6) -----------------------------------------------------------------------------


def _feed_tab() -> tuple:
    """An EXPORT page whose pane the display feed paints, with every byte write recorded."""
    from src.ui.tabs.ProcessTab import ProcessTab

    writes: list[bool] = []
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=None))
    tab.isPreview = False
    tab._queue = SimpleNamespace(owns=lambda: False)
    # The bridge FIRST: `_display`, `_display_seek_pending`, `_live_tail` and `_preview_decoder` are its fields, so
    # writing them before it exists would put them on a bridge this fixture then throws away.
    tab._display_bridge = SimpleNamespace(set_wanted=lambda value: writes.append(bool(value)))
    tab._display = SimpleNamespace(attached=True)
    tab._live_tail = None
    tab._preview_decoder = None
    tab.renderProcess = SimpleNamespace(poll=lambda: None)
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mov", videoFps=24.0)
    tab.__dict__["_preview_paused"] = False
    tab._pane_panning = False
    tab._display_seek_pending = False
    tab._clip_duration = lambda owner=None: CLIP
    return tab, writes


def test_a_cleared_pane_leaves_the_renderer_staging_for_nobody():
    """B.6's red, measured on the page: the empty queue field writes the byte for a live feed, then clears the pane.

    `QueuePaneController.take_the_empty_field` asks the owner for the byte FIRST (`may_want` is True: a live render and
    an empty field is the feed's pane) and then clears. Nothing clears the byte afterwards - `_clear_pane` touches no
    byte - so the renderer keeps paying for full-size pictures that `_queue_field_is_empty` refuses. The engine now
    answers the byte from its own state, where a clear means nobody paints.
    """
    tab, writes = _feed_tab()
    tab._update_display_wanted()
    assert writes == [True], "the fixture must have a pane the owner wants pictures for"

    tab._clear_pane()
    assert writes == [True], (
        "the page cleared the pane and never touched the byte - the state this test exists to move into the engine")

    engine = EngineState(source=Source.FEED, serial=2, paused=False, wanted=True)
    cleared, effects = step(engine, Cleared())
    assert cleared.source is Source.NONE
    assert [effect.wanted for effect in effects if isinstance(effect, SetWanted)] == [False], (
        "a clear is nobody painting: the byte it leaves behind must be OFF")


def test_the_engine_emits_the_byte_once_per_change_and_the_page_reads_it_back():
    """The effect's table: the engine emits `SetWanted` on a change, and a repeated fact is the SAME state."""
    state = EngineState(source=Source.FEED, serial=2, paused=False)
    on, effects = step(state, Wanted(True))
    assert on.wanted is True
    assert [effect.kind for effect in effects] == ["set_wanted"]
    assert [effect.wanted for effect in effects] == [True]

    off, effects = step(on, Wanted(True))
    assert off is on and effects == (), "a repeated byte is not a change"

    held, effects = step(on, Wanted(False))
    assert held.wanted is False
    assert [effect.wanted for effect in effects] == [False]


def test_the_engine_never_wants_pictures_it_has_no_painter_for():
    """The page's owner read can lag the clear by a tick: the engine's own state is the last word on the byte."""
    silent = EngineState(source=Source.NONE, serial=2, paused=False)
    same, effects = step(silent, Wanted(True))
    assert same.wanted is False and effects == (), "a pane nobody may paint asked the renderer for pictures"

    empty = EngineState(source=Source.QUEUE, queue_empty=True, serial=2, paused=False)
    same, effects = step(empty, Wanted(True))
    assert same.wanted is False and effects == (), "an empty queue field asked the renderer for pictures"


def test_the_page_answers_the_byte_through_the_engine():
    """The adopted effect, end to end on a hand-built page: the write is the engine's answer, not the page's desire."""
    from src.preview.engine import Source
    from src.preview.host import PreviewHost
    from src.preview.shadow import ShadowEngine

    tab, writes = _feed_tab()
    host = PreviewHost.__new__(PreviewHost)
    host._page = tab
    host._sink = None
    host._preview_paused = False
    host._shadow = ShadowEngine(log_mismatch=lambda line: None)
    host.set_held(True)
    host._shadow = ShadowEngine(log_mismatch=lambda line: None)
    engine_state, _ = step(EngineState(source=Source.FEED, serial=0), Wanted(False))
    host._shadow._state = engine_state
    assert host.wanted(True) is True, "a feed pane that follows wants pictures"
    assert host.wanted(True) is True

    tab._shadow = None
    tab.__dict__["_host"] = host
    tab.__dict__["_shadow"] = host._shadow
    tab._write_display_wanted(True)
    assert writes == [True]


def test_the_request_byte_has_one_writer_on_the_page():
    """Every page-side write goes through `_write_display_wanted`; the chain is written nowhere else by the page.

    The retired on-demand ask used to arm the byte before a press. It fails closed now, so the same invariant is
    stronger: no press writes the byte at all - there is no frame for it to publish.
    """
    page_source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    assert page_source.count("_display_bridge.set_wanted(") == 1, (
        "the byte is written from more than one place on the page")
    writer = page_source.split("def _write_display_wanted", 1)[1].split("\n    def ", 1)[0]
    assert "set_wanted(" in writer, "the page's writer does not write"

    seek_source = (ROOT / "src" / "preview" / "use_cases" / "seek.py").read_text(encoding="utf-8")
    press = seek_source.split("def request_display_seek", 1)[1].split("\ndef ", 1)[0]
    assert "set_wanted(" not in press, "a press writes the renderer's byte behind the engine's back"
    assert "arm_display_wanted(" not in press, "a press arms the byte for a frame no renderer produces on demand"
    assert "return False" in press, "the retired ask must fail closed"


# --- 4. the late display attach (B.8) ---------------------------------------------------------------


def test_a_block_that_attaches_after_the_start_is_named_by_the_engine():
    """B.8's red: `JobStarted` snapshots `display_attached`, and for a PREVIEW nothing else names the block.

    The start happens before the renderer's block exists (the engine build alone is tens of seconds), so the engine
    named `NONE`. Today a later attach reaches the engine only as `OwnerNamed(FEED)` from the tick - and the owner
    table answers NONE for a preview's block by construction (`display_attached and not is_preview`), so for the job's
    whole life the engine keeps `NONE`. `DisplayAttached` is the fact kept live.
    """
    started, _ = step(EngineState(), JobStarted(preview=True, display_attached=False, rendering=True))
    assert started.source is Source.NONE and started.feed is False
    assert started.phase() is PreviewPhase.IDLE, "nothing may paint, so there is nothing to show"

    attached, effects = step(started, DisplayAttached(available=True, rendering=True))
    assert attached.feed is True, "the block may serve this job now"
    assert attached.source is Source.FEED, "the block that attached is the painter the engine still calls NONE"
    assert [effect.source for effect in effects if isinstance(effect, SetSource)] == [Source.FEED]
    asks = [effect for effect in effects if isinstance(effect, AskLoan)]
    assert asks and asks[0].source is Source.FEED, "a new painter on a held pane asks for one frame"
    assert attached.phase() is PreviewPhase.READY, "the phase reads the painter the late attach named"


def test_the_blocks_first_answer_is_admitted_after_a_late_attach():
    """The press that used to be abandoned: the engine now admits the picture the block publishes for it."""
    started, _ = step(EngineState(), JobStarted(preview=True, display_attached=False, rendering=True))
    attached, _ = step(started, DisplayAttached(available=True, rendering=True))
    # The page's own ask names the generation it went out with (`LoanAsked`, wave W4b); the block's answer carries it.
    asked, _ = step(attached, LoanAsked(source=Source.FEED, serial=attached.serial, target_s=0.0, seek=7))
    late = FrameArrived(source=Source.FEED, serial=asked.serial, moment=0.0, seek_answer=7)
    admitted, _ = step(asked, late)
    assert admitted.has_picture is True, "the block's own answer was refused for a painter the engine never named"


def test_a_late_attach_gives_the_failed_tail_something_to_fall_back_to():
    """Rule 8's fallback reads the same fact: a tail that fails to build hands the pane to the block, not to nothing."""
    started, _ = step(EngineState(), JobStarted(preview=True, display_attached=False, rendering=True))
    attached, _ = step(started, DisplayAttached(available=True, rendering=True))
    tail, _ = step(attached, TailChanged(available=True))
    assert tail.source is Source.TAIL
    failed, effects = step(tail, TailChanged(available=False))
    assert failed.source is Source.FEED, "the block was attached; the fallback still said NONE"
    assert [effect.source for effect in effects if isinstance(effect, SetSource)] == [Source.FEED]


def test_a_block_that_attaches_while_another_painter_holds_the_pane_moves_nothing():
    """The fact is not a command: a tail or a finished file that already paints keeps the pane."""
    tail = EngineState(source=Source.TAIL, serial=4, paused=False, has_picture=True, moment=1.0, picture_serial=4)
    same, effects = step(tail, DisplayAttached(available=True, rendering=True))
    assert same.source is Source.TAIL and [e for e in effects if isinstance(e, SetSource)] == []
    assert same.feed is True, "the fact still says the block could serve a fallback"

    away, effects = step(same, DisplayAttached(available=False, rendering=False))
    assert away.feed is False and away.source is Source.TAIL, "a detach does not take a painting tail's pane"
    assert effects == (), "a detach is a fact about a fallback, not a picture"


def test_the_queue_tab_hands_back_to_a_block_that_attached_while_it_was_covered():
    """The covered source is the same fact: leaving the tab restores the block that appeared while it owned the pane."""
    covering = EngineState(source=Source.QUEUE, covered=Source.NONE, serial=5, paused=True)
    attached, effects = step(covering, DisplayAttached(available=True, rendering=True))
    assert attached.source is Source.QUEUE and attached.covered is Source.FEED
    assert [effect for effect in effects if isinstance(effect, SetSource)] == [], (
        "the tab still owns the pane: the fact only changes what leaving restores")
    back, _ = step(attached, TabChanged(queue_shows_item=False))
    assert back.source is Source.FEED


def test_the_page_reports_the_live_attach_and_not_the_starts_snapshot():
    """The wiring: the state push asks the block itself (`inputs_of`), so a block that appears later is reported."""
    page_source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    push = page_source.split("def _push_preview_state", 1)[1].split("\n    def ", 1)[0]
    assert "self._shadow_display_attached()" in push, "the state push does not report the block's live attachment"
    reporter = page_source.split("def _shadow_display_attached", 1)[1].split("\n    def ", 1)[0]
    assert "DisplayAttached(" in reporter and "inputs_of(self)" in reporter, (
        "the report must read the block's own `attached` fact, not a cached snapshot")


def test_a_preview_keeps_the_block_the_owner_table_names_no_clock_for():
    """The tick's `OwnerNamed(NONE)` must not take a painter the block owns (B.8).

    A preview with no tail has no ownership OBJECT, so the owner table answers `NONE` - and the tick reports that name
    on every push. Letting it move the engine is what kept a started preview at `source=NONE`: the block was installed,
    `JobStarted` had named it, and the next owner read took it back. "No transport object" is not "no painter".
    """
    started, _ = step(EngineState(), JobStarted(preview=True, display_attached=True, rendering=True))
    assert started.source is Source.FEED and started.feed is True
    kept, effects = step(started, OwnerNamed(source=Source.NONE))
    assert kept is started and effects == (), "the owner table took a painter the block owns"

    # ... and without a block there is nothing to keep: the table's answer is the only one there is.
    bare, _ = step(EngineState(), JobStarted(preview=True, display_attached=False, rendering=True))
    lost, effects = step(bare, OwnerNamed(source=Source.NONE))
    assert lost is bare and effects == ()


def test_a_repeated_attach_is_the_same_state():
    """The page reports the live fact on every push: only a change is an event, so it cannot re-name a moved painter."""
    attached, _ = step(EngineState(), DisplayAttached(available=True, rendering=True))
    assert attached.source is Source.FEED
    cleared, _ = step(attached, Cleared())
    assert cleared.source is Source.NONE
    same, effects = step(cleared, DisplayAttached(available=True, rendering=True))
    assert same is cleared and effects == (), "a repeated report re-named the painter a clear had moved"
