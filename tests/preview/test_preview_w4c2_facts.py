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
    EngineState,
    Progressed,
    SourcePreview,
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
