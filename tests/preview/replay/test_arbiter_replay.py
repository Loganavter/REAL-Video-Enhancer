"""W3: every press recorded in the four sessions replays through the arbiter, and its verdict is asserted.

The frozen `expected.presses` rows keep the RAW log's `route=...` (the parser reads it from `seek decide`); they
are unchanged. This module reads the new `expected.seek_replay` rows instead: each one carries the seek facts
built from that press's log context - duration, produced edge, target, fps and the route available then - plus the
verdict they must produce. A later wave that resurrects the grey-band park over an askable queue item fails here.

The case study is press 6 at 160.255 s (15:10). No single recorded line carries the fact that made it askable:
the five lines split `source_preview` across a `SourcePreview` event, the pane state and the route, so the replay
row records it explicitly as ``askable_fact: source_preview`` and says so here rather than inferring it from a
line that does not exist. The frozen verdict changed on purpose from `unprocessed` to `owner-route` (served),
with `park-unproduced` still visible as the losing candidate.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.preview.arbiter import decide_seek

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "preview_sessions"


def _json_files() -> list[Path]:
    return sorted(FIXTURES.glob("*.json"))


@pytest.mark.parametrize("record", _json_files(), ids=lambda path: path.stem)
def test_every_recorded_press_replays_to_its_frozen_verdict(record: Path) -> None:
    frozen = json.loads(record.read_text(encoding="utf-8"))
    for row in frozen["expected"]["seek_replay"]:
        verdict = decide_seek(row["facts"])
        assert verdict.winner == row["winner"], row
        assert verdict.code == row["code"], row
        assert verdict.painter == row["painter"], row
        assert [list(candidate) for candidate in verdict.candidates] == row["candidates"], row


@pytest.mark.parametrize("record", _json_files(), ids=lambda path: path.stem)
def test_every_press_has_a_replay_row(record: Path) -> None:
    frozen = json.loads(record.read_text(encoding="utf-8"))
    presses = frozen["expected"]["presses"]
    replay = frozen["expected"]["seek_replay"]
    assert len(replay) == len(presses)
    assert [row["lineno"] for row in replay] == [row["lineno"] for row in presses]
    assert [row["target_s"] for row in replay] == [row["target_s"] for row in presses]
    for row in replay:
        assert row["facts"]["target_s"] == float(row["target_s"])


def test_the_four_sessions_replay_all_ten_presses() -> None:
    total = sum(len(json.loads(path.read_text())["expected"]["seek_replay"]) for path in _json_files())
    assert total == 10


def test_the_case_study_is_now_served_by_the_askable_route() -> None:
    frozen = json.loads((FIXTURES / "2026-12-12T15-10-14.json").read_text(encoding="utf-8"))
    case = [row for row in frozen["expected"]["seek_replay"] if row["target_s"] == "160.255"]
    assert len(case) == 1
    row = case[0]
    assert row["winner"] == "seek.owner-route"
    assert row["code"] == "owner-route"
    assert ("seek.park-unproduced", "park-unproduced") in [tuple(c) for c in row["candidates"]]
    assert row["askable_fact"] == "source_preview", "the deciding fact must be recorded in the fixture"
    assert decide_seek(row["facts"]).winner == "seek.owner-route"


def test_a_live_render_press_past_its_edge_still_parks() -> None:
    frozen = json.loads((FIXTURES / "2026-12-12T15-10-14.json").read_text(encoding="utf-8"))
    row = next(row for row in frozen["expected"]["seek_replay"] if row["target_s"] == "4.473")
    assert row["winner"] == "seek.park-unproduced"
    assert decide_seek(row["facts"]).winner == "seek.park-unproduced"
