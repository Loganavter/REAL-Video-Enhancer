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
    EngineState,
    Progressed,
    SetSource,
    SetWanted,
    Source,
    SourcePreview,
    TabChanged,
    Wanted,
    step,
)
from src.preview.state import PreviewBackendKind  # noqa: E402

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
    """Every page-side write goes through `_write_display_wanted`; the chain is written nowhere else by the page."""
    page_source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    assert page_source.count("_display_bridge.set_wanted(") == 1, (
        "the byte is written from more than one place on the page")
    writer = page_source.split("def _write_display_wanted", 1)[1].split("\n    def ", 1)[0]
    assert "set_wanted(" in writer, "the page's writer does not write"

    seek_source = (ROOT / "src" / "preview" / "use_cases" / "seek.py").read_text(encoding="utf-8")
    press = seek_source.split("def request_display_seek", 1)[1].split("\ndef ", 1)[0]
    assert "chain.set_wanted(True)" not in press, (
        "the press writes the renderer's byte behind the engine's back")
    assert "arm_display_wanted(tab, True)" in press, "the arm before a press must use the one writer"
