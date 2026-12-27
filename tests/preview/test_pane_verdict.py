"""W3: one pane verdict owns the plate, the band and the ceiling - and one seek verdict owns the route.

The strip used to carry three answers to "how far is this pane alive" (the band, the press ceiling and the press
route's own produced derivation). `pane_verdict` builds the `decide_pane` facts once; the page formats the three
values back out of its inputs. These tests pin that contract and the two seek winners the case study needs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.preview.arbiter import decide_seek
from src.preview.engine import pane_verdict, plate_of, plate_stands

ROOT = Path(__file__).resolve().parents[2]


def _verdict(**changes) -> object:
    facts = dict(source_preview=False, failed=False, has_picture=True, duration=406.74,
                 band_s=3.0, askable_s=406.74, moment_s=1.0, fps=24.0, source="file")
    facts.update(changes)
    return pane_verdict(**facts)


# -- one verdict, three values ---------------------------------------------------------------------


def test_one_verdict_carries_band_ceiling_and_plate_in_its_inputs():
    verdict = _verdict()
    assert verdict.winner == "pane.paint"
    assert verdict.painter == "file"
    assert verdict.inputs["band_s"] == 3.0
    assert verdict.inputs["askable_s"] == 406.74
    assert verdict.inputs["plate"] is False
    assert plate_stands(verdict) is False


def test_a_source_preview_with_an_empty_band_paints_over_its_whole_clip():
    # The case study's pane: band 0, askable 406.74, a moment at 160 s. The old three authorities said "nothing
    # ready / ask anywhere / park"; one verdict says the clip is watchable and the plate does not stand.
    verdict = _verdict(source_preview=True, band_s=0.0, moment_s=160.255, source="queue_file")
    assert verdict.winner == "pane.paint"
    assert verdict.inputs["band_s"] == 0.0
    assert verdict.inputs["askable_s"] == 406.74
    assert plate_stands(verdict) is False


def test_a_moment_past_the_askable_ceiling_stands_the_plate():
    verdict = _verdict(askable_s=3.0, moment_s=160.255)
    assert verdict.inputs["band_s"] == 3.0
    assert verdict.inputs["askable_s"] == 3.0
    assert plate_stands(verdict) is True


def test_plate_of_is_a_delegation_to_the_same_verdict():
    # The plain-facts callers (engine state, controller fallback, timeline) keep the old answer, but now read it
    # from the arbiter rather than from a second copy of the rule.
    base = dict(duration=20.0, fps=24.0)
    assert plate_of(**base, source_preview=True, failed=False, has_picture=True,
                    produced=0.0, playhead=6.1) is False
    assert plate_of(**base, source_preview=True, failed=True, has_picture=True,
                    produced=0.0, playhead=6.1) is True
    assert plate_of(**base, source_preview=False, failed=False, has_picture=False,
                    produced=10.0, playhead=0.0) is True
    assert plate_of(**base, source_preview=False, failed=False, has_picture=False,
                    produced=20.0, playhead=0.0) is False


# -- the press route: askable is served, an unaskable live edge parks -------------------------------


def _seek_facts(**changes) -> dict:
    facts = dict(duration=406.74, produced_edge_s=7.508, source_preview=True, route="queue",
                 askable=True, target_s=160.255, fps=24.0)
    facts.update(changes)
    return facts


@pytest.mark.parametrize("target", [0.5, 4.88, 160.255, 406.70])
def test_source_preview_press_inside_the_clip_is_served_never_parked(target):
    verdict = decide_seek(_seek_facts(target_s=target))
    assert verdict.winner == "seek.owner-route"
    assert verdict.painter == "queue"
    assert verdict.inputs["source_preview"] is True


def test_the_case_study_park_is_a_candidate_that_lost():
    verdict = decide_seek(_seek_facts())
    assert ("seek.park-unproduced", "park-unproduced") in verdict.candidates


def test_live_render_past_its_produced_edge_without_an_askable_route_parks():
    verdict = decide_seek(_seek_facts(source_preview=False, route="display", askable=False,
                                      produced_edge_s=7.508, target_s=160.255))
    assert verdict.winner == "seek.park-unproduced"
    assert verdict.code == "park-unproduced"
    assert verdict.painter is None
    assert verdict.inputs["target_s"] == 160.255


def test_the_askable_route_wins_over_the_park_that_also_matched():
    verdict = decide_seek(_seek_facts())
    assert [candidate[0] for candidate in verdict.candidates] == [
        "seek.park-unproduced", "seek.serve"]


# -- the page and the strip only FORMAT the verdict -------------------------------------------------


def test_one_state_push_reads_the_verdict_outputs():
    source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    push = source.split("def _push_preview_state", 1)[1].split("\n    def ", 1)[0]
    assert "pane_verdict(" in push, "the page does not ask the engine's pane verdict"
    assert "verdict.inputs" in push, "the page re-derives instead of formatting the verdict's values"
    assert "not_ready=not_ready" in push, "the page holds a second plate opinion"
    assert "self._engine_not_ready()" not in push
    ceiling = source.split("def _preview_seek_ceiling", 1)[1].split("\n    def ", 1)[0]
    assert "reach_seconds(" in ceiling and "_engine_source_preview()" in ceiling


def test_the_strip_reads_the_state_the_push_filled():
    source = (ROOT / "src" / "preview" / "widgets" / "timeline.py").read_text(encoding="utf-8")
    set_state = source.split("def set_state", 1)[1].split("\n    def ", 1)[0]
    assert "progress_percent()" in set_state, "the blue band no longer reads the verdict-fed state number"
    state_src = (ROOT / "src" / "preview" / "state.py").read_text(encoding="utf-8")
    percent = state_src.split("def progress_percent", 1)[1].split("\n    def ", 1)[0]
    assert "self.produced" in percent
