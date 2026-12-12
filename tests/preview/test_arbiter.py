"""W1: one verdict per decision, with the deciding inputs, the losers and the winner named.

The 18 rows below are one crafted fact set per rule: each asserts the rule it was built for wins, that the
painter is the one that rule names, and that ``inputs`` contains exactly the keys that rule declared it
reads (never the whole bag). The case study is kept as its own test because its disagreement - the owner
route was available while the grey band parked - is the reason this module exists.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping

import pytest

from src.preview.arbiter import Verdict, decide_frame, decide_pane, decide_seek
from src.preview.rule_tables import FRAME_RULES, PANE_RULES, SEEK_RULES

# -- one case per table row: (decide, facts, winner, painter, read keys) ----------------------------

_NEUTRAL_SEEK = {
    "duration": 10.0, "produced_edge_s": 10.0, "source_preview": True, "route": "none",
    "askable": True, "target_s": 1.0, "fps": 24.0,
}
_NEUTRAL_FRAME = {
    "painter": "file", "tab_changed": False, "instance_matches": True, "origin": "INPUT",
    "epoch_matches": True, "queue_empty": False, "panning": False, "moment_behind": False,
    "answers_seek": True, "source": "file",
}
_NEUTRAL_PANE = {
    "appearance": True, "pass_failed": False, "picture": object(), "plate": False,
    "moment_s": 1.0, "askable_s": 3.0, "band_s": 10.0, "source": "file",
}


def _seek(**changes) -> dict:
    return dict(_NEUTRAL_SEEK, **changes)


def _frame(**changes) -> dict:
    return dict(_NEUTRAL_FRAME, **changes)


def _pane(**changes) -> dict:
    return dict(_NEUTRAL_PANE, **changes)


CASE_STUDY = _seek(duration=406.74, produced_edge_s=3.0, source_preview=True, route="decoder",
                   askable=False, target_s=160.255, fps=24.0)

ROWS = [
    (decide_seek, _seek(duration=None), "seek.unknown-length", None, ("duration",)),
    (decide_seek, _seek(produced_edge_s=0.0, source_preview=False), "seek.not-yet-produced", None,
     ("produced_edge_s", "source_preview")),
    (decide_seek, _seek(route="decoder", askable=True), "seek.owner-route", "file",
     ("route", "askable", "source_preview")),
    (decide_seek, _seek(route="none", askable=False, source_preview=False,
                        produced_edge_s=3.0, target_s=160.255), "seek.park-unproduced", None,
     ("target_s", "produced_edge_s", "fps")),
    (decide_seek, _seek(route="file", askable=False, source_preview=False), "seek.serve", "file", ("route",)),

    (decide_frame, _frame(painter=None), "frame.no-pane", None, ("painter",)),
    (decide_frame, _frame(tab_changed=True), "frame.tab-changed", None, ("tab_changed",)),
    (decide_frame, _frame(instance_matches=False), "frame.foreign-instance", None, ("instance_matches",)),
    (decide_frame, _frame(origin="RESULT", epoch_matches=False), "frame.stale-result", None,
     ("origin", "epoch_matches")),
    (decide_frame, _frame(queue_empty=True), "frame.queue-empty", None, ("queue_empty",)),
    (decide_frame, _frame(panning=True), "frame.panning", None, ("panning",)),
    (decide_frame, _frame(moment_behind=True, answers_seek=False), "frame.moment-behind", None,
     ("moment_behind", "answers_seek")),
    (decide_frame, _frame(), "frame.admit", "file", ("source",)),

    (decide_pane, _pane(appearance=False), "pane.no-appearance", None, ("appearance",)),
    (decide_pane, _pane(pass_failed=True), "pane.pass-failed", None, ("pass_failed",)),
    (decide_pane, _pane(picture=None, plate=False), "pane.no-picture", None, ("picture", "plate")),
    (decide_pane, _pane(moment_s=160.255, askable_s=3.0, band_s=3.0), "pane.position-unprocessed", None,
     ("moment_s", "askable_s", "band_s", "plate")),
    (decide_pane, _pane(), "pane.paint", "file", ("band_s", "askable_s", "plate", "source")),
]


@pytest.mark.parametrize("decide,facts,winner,painter,read", ROWS)
def test_every_table_row_wins_on_its_own_facts(decide, facts, winner, painter, read):
    verdict = decide(facts)
    assert verdict.winner == winner
    assert verdict.painter == painter
    assert set(verdict.inputs) == set(read)       # not the whole fact bag
    assert isinstance(verdict.candidates, tuple)


# -- the case study: two authorities, one winner, the loser visible -------------------------------


def test_case_study_serves_by_the_askable_route_with_the_park_as_a_candidate():
    # A stopped pass, a source-preview read, a 3 s produced edge and a press at 160.255 s: the old code let
    # the grey band park first; the arbiter serves because "reachable" and "produced" are different facts.
    verdict = decide_seek(CASE_STUDY)
    assert verdict.winner == "seek.owner-route"
    assert verdict.code == "owner-route"
    assert verdict.painter == "file"
    assert ("seek.park-unproduced", "park-unproduced") in verdict.candidates
    assert verdict.inputs["source_preview"] is True
    assert verdict.inputs["route"] == "decoder"


def test_no_askable_route_parks_the_unprocessed_moment():
    facts = dict(CASE_STUDY, source_preview=False, route="none", askable=False)
    verdict = decide_seek(facts)
    assert verdict.winner == "seek.park-unproduced"
    assert verdict.code == "park-unproduced"
    assert verdict.painter is None
    assert verdict.inputs["target_s"] == 160.255
    assert verdict.inputs["produced_edge_s"] == 3.0


# -- the two table corrections ---------------------------------------------------------------------

# A moment inside the askable range is watchable even when the produced band is empty: the pane must not
# resurrect a plate over the clip just because `askable_s > band_s`.
def test_a_watchable_clip_with_an_empty_band_paints_instead_of_being_positioned():
    verdict = decide_pane(_pane(moment_s=160.255, askable_s=406.74, band_s=0.0))
    assert verdict.winner == "pane.paint"
    assert verdict.painter == "file"
    assert verdict.inputs["band_s"] == 0.0
    assert verdict.inputs["askable_s"] == 406.74


def test_a_moment_past_the_askable_ceiling_is_positioned_unprocessed():
    verdict = decide_pane(_pane(moment_s=160.255, askable_s=3.0, band_s=3.0))
    assert verdict.winner == "pane.position-unprocessed"
    assert verdict.code == "position-unprocessed"
    assert verdict.painter is None
    assert verdict.inputs["moment_s"] == 160.255
    assert verdict.inputs["askable_s"] == 3.0


# The total serve fallback resolves a route rather than emitting a painter of its own.
_SERVE_BASE = _seek(duration=10.0, produced_edge_s=10.0, source_preview=False,
                    route="file", askable=False, target_s=1.0, fps=24.0)


@pytest.mark.parametrize("route,painter", [("file", "file"), ("none", "none")])
def test_serve_resolves_the_route_into_the_painter_vocabulary(route, painter):
    verdict = decide_seek(dict(_SERVE_BASE, route=route))
    assert verdict.winner == "seek.serve"
    assert verdict.code == "serve"
    assert verdict.painter == painter
    assert verdict.inputs == {"route": route}


# -- deciding inputs and candidates ----------------------------------------------------------------


def test_inputs_are_not_the_whole_bag_and_candidates_are_the_losers():
    noise = dict(CASE_STUDY, unrelated="a value nobody declared", another=42)
    verdict = decide_seek(noise)
    assert set(verdict.inputs) == {"route", "askable", "source_preview"}
    assert "unrelated" not in verdict.inputs and "another" not in verdict.inputs
    # The park read the produced edge and lost; serve is the total fallback and lost too.
    matched_losers = {"seek.park-unproduced", "seek.serve"}
    assert {candidate[0] for candidate in verdict.candidates} == matched_losers
    assert all(code == candidate_id.split(".", 1)[1] for candidate_id, code in verdict.candidates)


def test_a_plate_paints_without_a_picture_and_carries_all_three_outputs():
    verdict = decide_pane(_pane(picture=None, plate=True, askable_s=160.255, band_s=3.0, source="none"))
    assert verdict.winner == "pane.paint"
    assert verdict.painter == "plate"
    assert verdict.inputs == {"band_s": 3.0, "askable_s": 160.255, "plate": True, "source": "none"}


def test_verdict_is_frozen():
    verdict = decide_seek(_seek())
    with pytest.raises(Exception):
        verdict.winner = "seek.serve"


# -- totality: the last row is a total fallback ----------------------------------------------------


def _values(key: str) -> tuple[object, object]:
    if key in ("route", "painter", "source"):
        return ("none", "decoder")
    if key == "origin":
        return ("INPUT", "RESULT")
    if key == "picture":
        return (None, object())
    return (None, 10.0)


@pytest.mark.parametrize("decide,rules", [
    (decide_seek, SEEK_RULES),
    (decide_frame, FRAME_RULES),
    (decide_pane, PANE_RULES),
])
def test_every_sampled_fact_set_yields_exactly_one_winner(decide, rules):
    keys = tuple(dict.fromkeys(key for rule in rules for key in rule.read))
    samples = itertools.islice(itertools.product(*(_values(key) for key in keys)), 2048)
    for values in samples:
        facts = dict(zip(keys, values))
        verdict = decide(facts)
        assert verdict.winner in {rule.id for rule in rules}
        assert isinstance(verdict, Verdict)
        assert isinstance(verdict.code, str) and verdict.code
        assert verdict.candidates is not None
        assert not any(candidate[0] == verdict.winner for candidate in verdict.candidates)
    # An empty bag is a legal (if unusual) input: a verdict still exists.
    assert decide({}).winner in {rule.id for rule in rules}
