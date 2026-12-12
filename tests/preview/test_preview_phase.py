"""Wave W4c1's specification: the phase is the ENGINE's, derived from facts the engine owns.

`BUFFERING` is declared a STATE (`state.py:5-6`) and derived from `PreviewState`'s numbers in
`PreviewController._derived_phase` - a page-side rule over a page-side snapshot. The wave moves the derivation into
`src/preview/engine.py`: the engine gains the facts the phase needs (`produced`, `duration`, the reach, where the
transport stands, the frame clock, whether anything is showable, and whether the shown item failed), fed by ONE
`Progressed` event, and answers the phase itself.

The red this file was written against (`916e1e7c`, recorded in `REPORT.md` under `<!-- wave-w4c1-phase -->`): the
page named `BUFFERING` at the produced edge while the engine, owning only `has_picture`/`paused`/`source`, could name
`PLAYING` - the engine could not even express the phase, so no test could make the two agree.
"""

from __future__ import annotations

import ast
import re
from dataclasses import fields, replace
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from src.preview.controller import PreviewController  # noqa: E402
from src.preview.engine import EngineState, Progressed, Source, step  # noqa: E402
from src.preview.state import PreviewBackendKind, PreviewPhase  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "REPORT.md"
ANCHOR = "<!-- wave-w4c1-phase -->"

#: One entry per table row: the fact, and the `EngineState` field(s) that now own it. The test reads the cited
#: `file:line` and its quoted line out of REPORT.md; only the identities live here, because those are what a reader may
#: not silently rename.
FACTS = {
    "`produced`": "produced",
    "`duration`": "duration",
    "the reach": "reach",
    "the buffering edge": ("playhead", "fps"),
    "`failed`": "failed",
}

#: The facts whose only writer must be the one `Progressed` handler.
PROGRESSED_FIELDS = ("produced", "duration", "reach", "playhead", "fps", "failed")


def _table() -> list[list[str]]:
    """The wave's one table, as `[header, *rows]`."""
    text = REPORT.read_text(encoding="utf-8")
    assert ANCHOR in text, "the W4c1 phase table lost its anchor"
    rows: list[list[str]] = []
    for line in text.split(ANCHOR, 1)[1].splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
            continue
        if rows:
            break
    assert len(rows) >= 2, "the W4c1 table is empty"
    return [rows[0]] + rows[2:]          # drop the `|---|---|` rule


def test_the_table_names_every_fact_and_every_engine_field():
    header, *body = _table()
    assert header == ["fact", "read today", "written by", "engine has it?"], header
    assert [row[0] for row in body] == list(FACTS), f"the measured fact list moved: {[row[0] for row in body]}"
    for row in body:
        assert len(row) == 4, f"a row has {len(row)} cells: {row}"
    engine_fields = {field.name for field in fields(EngineState)}
    for row in body:
        owner = FACTS[row[0]]
        wanted = (owner,) if isinstance(owner, str) else owner
        assert "**yes**" in row[3], f"{row[0]}: the engine no longer owns the fact: {row[3]}"
        for name in wanted:
            assert name in engine_fields, f"{row[0]}: EngineState has no field {name!r}"
            assert f"`{name}`" in row[3] or f".{name}`" in row[3] or name in row[3], (
                f"{row[0]}: the row does not name EngineState.{name}")


def test_every_cited_read_site_still_carries_its_line():
    """Each `read today` cell is a real `file:line` and the quoted source line is still there."""
    for row in _table()[1:]:
        cell = row[1]
        located = re.search(r"`([^`]+\.py):(\d+)`", cell)
        assert located, f"{row[0]}: no `file:line` in {cell!r}"
        quoted = re.findall(r"`([^`]+)`", cell)
        anchor = next((text for text in quoted if " " in text and ".py" not in text), None)
        assert anchor, f"{row[0]}: no quoted line anchor in {cell!r}"
        path, number = located.group(1), int(located.group(2))
        lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
        # The QUOTED LINE is the gate; the number is where it was when the row was written. A citation whose text is
        # still in the file is true whatever its line - failing on the offset made every insertion above it a false
        # red (2026-12-12).
        assert any(anchor in line for line in lines), (
            f"{row[0]}: {path} carries {anchor!r} nowhere (cited at {number})")


def test_progressed_is_the_one_writer_of_every_phase_fact():
    """A new writer of a phase fact must go through `_progressed`, or fail here."""
    tree = ast.parse((ROOT / "src" / "preview" / "engine.py").read_text(encoding="utf-8"))
    spans: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append((node.name, node.lineno, node.end_lineno or node.lineno))
    for field in PROGRESSED_FIELDS:
        writers: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None)
            if name != "replace":
                continue
            for keyword in node.keywords:
                if keyword.arg != field:
                    continue
                for function, start, end in spans:
                    if start <= node.lineno <= end:
                        writers.add(function)
        assert writers == {"_progressed"}, f"EngineState.{field} is written by {sorted(writers)}"


def test_the_page_derives_no_phase_and_the_engine_names_buffering_once():
    controller_source = (ROOT / "src" / "preview" / "controller.py").read_text(encoding="utf-8")
    assert "PreviewPhase.BUFFERING" not in controller_source, (
        "the controller still derives BUFFERING: the rule belongs to engine.phase_of")
    engine_source = (ROOT / "src" / "preview" / "engine.py").read_text(encoding="utf-8")
    assert engine_source.count("return PreviewPhase.BUFFERING") == 1, (
        "BUFFERING must be returned in exactly one place (engine.phase_of)")
    page_source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    assert "Progressed(" in page_source, "the page no longer reports the clip's numbers to the engine"
    assert "phase=self._engine_phase()" in page_source, "the page no longer hands the ENGINE's phase to the state"
    assert "self._shadow_hold_sync()" in page_source, (
        "the phase reads the engine's hold: a state-only hold write must be reconciled at the next push")


class _Surface:
    def set_view_mode(self, mode: str) -> None:
        pass

    def set_zoom(self, zoom: float, *, fit: bool) -> None:
        pass

    def set_compare(self, held: bool) -> None:
        pass

    def set_fullscreen(self, fullscreen: bool) -> None:
        pass


class _Backend:
    position = 0.0

    def play(self) -> None:
        pass

    def pause(self) -> None:
        pass

    def step(self, frames: int) -> bool:
        return True

    def seek(self, target: float) -> bool:
        return True


def _page_at_the_edge() -> PreviewController:
    """The page's controller, observed exactly as `ProcessTab._push_preview_state` observes it at the edge."""
    controller = PreviewController(_Surface())
    controller.register_backend(PreviewBackendKind.LIVE_TAIL, _Backend())
    controller.set_backend(PreviewBackendKind.LIVE_TAIL)
    controller.observe(is_playing=True, has_picture=True, playhead=12.0, produced=12.0, duration=20.0, fps=24.0)
    return controller


def _engine_at_the_edge() -> EngineState:
    """The engine's own facts for that same moment, through its ONE writer (`Progressed`)."""
    state, _ = step(EngineState(), Progressed(produced=12.0, duration=20.0, reach=None, playhead=12.0,
                                              fps=24.0, showable=True))
    return replace(state, source=Source.TAIL, serial=1, paused=False, has_picture=True, moment=12.0)


def test_the_engine_and_the_page_name_the_same_phase_at_the_produced_edge():
    """THE wave's red: the page said BUFFERING where the engine's facts could only say PLAYING."""
    page = _page_at_the_edge().state().phase
    engine = _engine_at_the_edge().phase()
    assert page == engine, f"one moment, two phases: page={page.value} engine={engine.value}"
    assert page is PreviewPhase.BUFFERING


def test_a_finished_file_never_buffers_even_at_its_end():
    """Only a growing file has a produced EDGE; a finished file's end is the end of the clip, not a wait."""
    engine = _engine_at_the_edge()
    assert engine.phase() is PreviewPhase.BUFFERING        # the tail at its edge is waiting for frames
    finished = replace(engine, source=Source.FILE, reach=20.0, produced=20.0, playhead=20.0)
    assert finished.phase() is PreviewPhase.PLAYING


def test_a_held_pane_is_ready_and_an_empty_one_is_idle():
    engine = _engine_at_the_edge()
    assert replace(engine, paused=True).phase() is PreviewPhase.READY
    assert replace(engine, showable=False, has_picture=False).phase() is PreviewPhase.IDLE


def test_the_engine_keeps_the_failed_fact_of_the_shown_item():
    """B.4: the failed row's state fact lives on the engine now, written by the same `Progressed`."""
    state, _ = step(EngineState(), Progressed(failed=True))
    assert state.failed is True
    state, _ = step(state, Progressed(failed=False))
    assert state.failed is False
