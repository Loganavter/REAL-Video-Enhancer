"""Malformed, empty and unfamiliar input: every line is accounted for, never guessed."""

from __future__ import annotations

from pathlib import Path

from .records import parse_file, parse_session, parse_text

HEADER = "# preview telemetry session 2026-12-12T15:10:14 level=2 pid=3856163"


def test_truncated_last_line_is_kept_as_unknown() -> None:
    text = HEADER + "\npreview: seek refused reason=\"unbalanced quote\n"
    session = parse_session(text)
    assert session.refusals == []
    assert session.unknown == ['preview: seek refused reason="unbalanced quote']
    assert session.unknown_count == 1


def test_session_with_no_presses() -> None:
    text = HEADER + "\npreview: stats frames=0 paints=0 up=0\npreview: snapshot kind=none duration=0.000\n"
    session = parse_session(text)
    assert session.presses == []
    assert session.decides == []
    assert len(session.snapshots) == 1
    assert session.snapshots[0].fields["kind"] == "none"
    assert session.unknown == ["preview: stats frames=0 paints=0 up=0"]


def test_unknown_kind_is_not_silently_dropped() -> None:
    line = "preview: brand new kind foo=bar"
    session = parse_session(HEADER + "\n" + line + "\n")
    assert session.unknown == [line]
    assert session.unknown_count == 1
    assert session.presses == [] and session.clears == []


def test_header_only_file(tmp_path: Path) -> None:
    path = tmp_path / "header-only.log"
    path.write_text(HEADER + "\n", encoding="utf-8")
    sessions = parse_file(str(path))
    assert len(sessions) == 1
    session = sessions[0]
    assert session.header == HEADER
    assert session.pid == "3856163"
    assert session.unknown == []
    assert all(not getattr(session, name) for name in
               ("presses", "decides", "arrivals", "refusals", "clears", "snapshots", "plate", "video"))


def test_headers_split_and_lineno_starts_at_one_again() -> None:
    text = (HEADER + "\npreview: seek press target_s=1.000\n"
            + HEADER.replace("15:10:14", "15:11:00").replace("3856163", "3856164")
            + "\npreview: seek press target_s=2.000\n")
    sessions = parse_text(text)
    assert len(sessions) == 2
    assert [s.presses[0].lineno for s in sessions] == [2, 2]
    assert [s.presses[0].fields["target_s"] for s in sessions] == ["1.000", "2.000"]


def test_plate_and_video_lines() -> None:
    text = (HEADER
            + "\npreview unprocessed -> shown (first pass) (not_ready=1, picture=0, duration=60.0, failed=0, says=not-processed-yet)"
            + "\npreview: video run=running job=Rendering row=cancelled\n")
    session = parse_session(text)
    assert len(session.plate) == 1
    plate = session.plate[0]
    assert plate.fields["state"] == "shown"
    assert plate.fields["note"] == "first pass"
    assert plate.fields["not_ready"] == "1"
    assert plate.fields["says"] == "not-processed-yet"
    assert len(session.video) == 1
    assert session.video[0].fields["row"] == "cancelled"


def test_headerless_file_is_one_session() -> None:
    session = parse_session("preview: seek press target_s=0.500\n")
    assert session.header == ""
    assert session.pid is None
    assert len(session.presses) == 1
    assert session.presses[0].lineno == 1


def test_all_three_clear_families_are_extracted() -> None:
    text = (HEADER
            + "\npreview: frame cleared gen=5"
            + "\npreview: engine event what=Cleared state_source=none"
            + "\npreview: engine event what=SourcePreview state_source=queue\n")
    session = parse_session(text)
    assert [clear.cause for clear in session.clears] == ["frame cleared", "Cleared", "SourcePreview"]
