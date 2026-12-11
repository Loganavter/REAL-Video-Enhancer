"""A seek past the produced band shows the dark "not processed" screen instead of decoding a frame.

The strip already paints a grey band over what the render has not produced yet. A press there used to ask the
renderer for one on-demand frame (a model pass) and show it over that band - a picture the export does not contain.
The decision (2026-12-08) is the opposite: the unprocessed region shows the dark screen instead of a decode, and
nothing is decoded for it.

Two halves are pinned: the band test (what counts as "not produced yet", with one frame of tolerance so the boundary
does not flicker), and the page's own effect (the pane is emptied - its matte IS the dark surface - and the playhead
moves to the asked moment).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


def _process_tab():
    try:  # pragma: no cover - depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        stub = types.ModuleType("pypresence")
        stub.Presence = object
        sys.modules["pypresence"] = stub
    from src.ui.tabs.ProcessTab import ProcessTab

    return ProcessTab


def test_the_band_test_is_a_frame_of_tolerance_around_the_edge():
    from src.preview.use_cases.seek import _past_the_produced_band

    tab = types.SimpleNamespace(fps=24.0)
    assert _past_the_produced_band(tab, 5.0, 10.0) is False, "inside the produced band"
    assert _past_the_produced_band(tab, 10.0, 10.0) is False, "the edge itself is produced"
    assert _past_the_produced_band(tab, 10.01, 10.0) is False, "half a frame past the edge is still the edge"
    assert _past_the_produced_band(tab, 11.0, 10.0) is True, "a second past the edge is not produced"
    # Unknown inputs keep the old routing: there is nothing to compare against.
    assert _past_the_produced_band(tab, None, 10.0) is False
    assert _past_the_produced_band(tab, 5.0, None) is False


def test_the_page_empties_the_pane_and_moves_the_playhead():
    ProcessTab = _process_tab()
    tab = ProcessTab.__new__(ProcessTab)
    calls: list[object] = []
    pane = types.SimpleNamespace(set_frame=lambda image: calls.append(image))
    tab.pane = lambda: pane
    synced: list[int] = []
    tab._sync_preview_transport = lambda: synced.append(1)

    tab._show_unprocessed(12.5)

    assert calls == [None], "the pane must be emptied - its matte is the dark screen"
    assert tab._preview_playhead == pytest.approx(12.5)
    assert synced == [1], "the transport/marker must be synced to the moment that was asked for"
