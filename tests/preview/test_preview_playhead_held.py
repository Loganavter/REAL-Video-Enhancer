"""A held preview reports the moment it holds - never the render's produced edge.

Reported 2026-12-08: during an export the transport said "(paused)" and the readout kept standing at the newest
rendered frame. The preview log names the mechanism exactly: `scrub apply ... thumb=0.0009 fill=0.0 produced=0.0009`
- the thumb fraction equalled the produced fraction while the FILL (the picture's own moment) stayed at 0. So the
picture never moved; the READOUT did.

`ProcessTab._result_playhead` is where that number is chosen. It prefers the picture's own time (`shown_time`), then a
press target, then a tail/decoder playhead, and only then falls back to the render's produced share - which is right
for a PLAYING pane with no picture of its own and wrong for a HELD one, where the produced share is the render head.
The docstring already records the same failure being fixed for a press ("увела туда же головку произведения несмотря на
паузу"); a start hold has no press ticket, so it walked into the same fallback.

This file pins the rule for the fallback only: while the transport is paused and the pane has no picture of its own,
the reported playhead is the held moment.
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

# The pages import the compiled resource module; the suite stubs it (it is generated per checkout).
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


def _process_tab():
    """`ProcessTab` imports `DiscordRPC` -> `pypresence`, optional on this interpreter (the house pattern)."""
    try:  # pragma: no cover - depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        stub = types.ModuleType("pypresence")
        stub.Presence = object
        sys.modules["pypresence"] = stub
    from src.ui.tabs.ProcessTab import ProcessTab

    return ProcessTab


def _page(*, paused: bool, shown=None, playhead=0.0, frame=316, total=9238, clip=385.302):
    """The page fields `_result_playhead` reads, and nothing else."""
    ProcessTab = _process_tab()
    tab = ProcessTab.__new__(ProcessTab)
    pane = types.SimpleNamespace(shown_time=(lambda: shown) if shown is not None else (lambda: None))
    tab.page_handles = types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=pane))
    tab._preview_paused = paused
    tab._preview_playhead = playhead
    tab._live_tail = None
    tab._preview_decoder = None
    tab._press = None
    tab.currentFrame = frame
    tab.max_value = total
    tab._clip_duration = lambda owner=None: clip
    return tab


def test_a_held_pane_reports_its_held_moment_not_the_render_head():
    tab = _page(paused=True)
    assert tab._result_playhead() == pytest.approx(0.0), (
        "a held pane claimed the render's produced edge as its playhead")


def test_a_held_pane_keeps_the_moment_it_was_asked_for():
    tab = _page(paused=True, playhead=12.5)
    assert tab._result_playhead() == pytest.approx(12.5)


def test_a_playing_pane_with_no_picture_still_follows_the_produced_share():
    tab = _page(paused=False)
    produced = (316 / 9238) * 385.302
    assert tab._result_playhead() == pytest.approx(produced, rel=1e-6)


def test_the_picture_on_screen_wins_over_both():
    tab = _page(paused=True, shown=37.871)
    assert tab._result_playhead() == pytest.approx(37.871)


def test_a_queue_press_stands_the_marker_on_the_requested_time_until_the_frame_lands():
    """The 100 ms tick used to push the queue item's old painted moment over the target SEEK_TO had just set, so the
    bar's thumb bounced backwards between rapid arrow presses (measured 2026-12-19)."""
    tab = _page(paused=True)
    tab._ensure_queue = lambda: types.SimpleNamespace(playhead=lambda: 3.754)
    tab._press = types.SimpleNamespace(open=True, target_s=6.758, route="queue")
    assert tab._queue_pane_playhead() == pytest.approx(6.758), (
        "an unanswered queue press must keep the marker on the requested target")

    tab._press = types.SimpleNamespace(open=False, target_s=6.758, route="queue")
    assert tab._queue_pane_playhead() == pytest.approx(3.754), "after landing the picture's moment wins"

    tab._press = types.SimpleNamespace(open=True, target_s=6.758, route="tail")
    assert tab._queue_pane_playhead() == pytest.approx(3.754), "another route's press does not move the queue bar"
