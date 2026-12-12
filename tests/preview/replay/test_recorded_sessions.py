"""The recorded sessions are the oracle: today's log claims, frozen as JSON.

These tests assert that a fixture parses into the counts and verdicts frozen on
2026-12-12. A later wave that changes a verdict changes the behaviour, so it
must change the JSON in the same commit - a green replay is not a silent one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .records import app_log_pid, clear_facts, counts, parse_fields, parse_file, press_facts

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "preview_sessions"


def _json_files() -> list[Path]:
    return sorted(FIXTURES.glob("*.json"))


def test_four_frozen_sessions_exist() -> None:
    assert len(_json_files()) == 4
    stamps = [path.stem for path in _json_files()]
    assert len(set(stamps)) == 4
    for stamp in stamps:
        assert (FIXTURES / (stamp + ".log")).is_file()


@pytest.mark.parametrize("record", _json_files(), ids=lambda path: path.stem)
def test_fixture_parses_to_its_frozen_baseline(record: Path) -> None:
    session = parse_file(str(FIXTURES / (record.stem + ".log")))[0]
    frozen = json.loads(record.read_text(encoding="utf-8"))
    assert session.header == frozen["header"]
    assert session.pid == frozen["pid"]
    assert counts(session) == frozen["counts"]
    assert press_facts(session) == frozen["expected"]["presses"]
    assert clear_facts(session) == frozen["expected"]["clears"]
    assert [arrival.lineno for arrival in session.arrivals] == frozen["expected"]["arrival_linenos"]


@pytest.mark.parametrize("fixture", sorted(FIXTURES.iterdir()), ids=lambda path: path.name)
def test_no_fixture_carries_a_private_path(fixture: Path) -> None:
    if not fixture.is_file():
        return
    text = fixture.read_text(encoding="utf-8", errors="replace")
    assert "/home/" not in text
    assert "/tmp/" not in text


def test_case_study_press_is_frozen_as_unprocessed() -> None:
    """The 160.255 s press of the final session is the audit's case study."""
    frozen = json.loads((FIXTURES / "2026-12-12T15-10-14.json").read_text(encoding="utf-8"))
    case = [row for row in frozen["expected"]["presses"] if row["target_s"] == "160.255"]
    assert len(case) == 1
    assert case[0]["route"] == "unprocessed"
    assert case[0]["answerable"] == "1"


def test_app_log_joins_to_the_final_session_by_pid() -> None:
    frozen = json.loads((FIXTURES / "2026-12-12T15-10-14.json").read_text(encoding="utf-8"))
    app_path = FIXTURES / ("app-" + frozen["pid"] + ".log")
    text = app_path.read_text(encoding="utf-8")
    assert app_log_pid(text) == frozen["pid"]
    app = parse_file(str(app_path))[0]
    assert len(app.plate) == 5
    assert {plate.fields["state"] for plate in app.plate} == {"shown", "hidden"}
    assert all(plate.fields["_event"] == "preview unprocessed" for plate in app.plate)
    assert all("not_ready" in plate.fields for plate in app.plate)


def test_field_extraction_agrees_with_the_writer() -> None:
    """The parser reads a `preview:` line exactly as `telemetry.parse` would."""
    from src.preview.transport.telemetry import parse as telemetry_parse

    fixture = FIXTURES / "2026-12-12T15-10-14.log"
    checked = 0
    for raw in fixture.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("preview: "):
            continue
        assert parse_fields(raw) == telemetry_parse(raw), raw
        checked += 1
    assert checked > 1000
