"""The `db orphans` view on a synthetic store: a verdict points at a page, the page names files.

The real corpus is deliberately not used here - its 132 files and 45 verdicts make a pass or failure
hard to attribute. These records and pages are tiny, and each case isolates one rule of the view.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

# `harness/db.py` parses the verdict registry with PyYAML at import time. A cell whose interpreter has no PyYAML cannot
# import it at all, so these rows are skipped rather than collected as an error. Restored by: installing PyYAML.
pytest.importorskip("yaml", reason="harness/db.py reads verdicts.yaml through PyYAML; install PyYAML to run these rows")

from harness import db  # noqa: E402

RECORD_NAMES = (
    "alpha-measured.jsonl",
    "beta-measured.jsonl",
    "int8-window.jsonl",
    "int8-window-measured.jsonl",
)


def _record(path: Path, rid: str) -> None:
    line = {
        "id": rid,
        "value": 1.0,
        "unit": "ms",
        "statistic": "median",
        "tier": "measured",
        "population": {"kind": "frames", "items_sha": "abc123", "n": 1, "label": "one frame"},
    }
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")


def _store(tmp_path: Path, pages: dict[str, str]) -> tuple[Path, Path]:
    """Build a ledger the way `db.build` does, with one verdict per page of `pages`."""
    records = tmp_path / "records"
    records.mkdir()
    for i, name in enumerate(RECORD_NAMES, 1):
        _record(records / name, f"R{i}")

    page_dir = tmp_path / "pages"
    page_dir.mkdir()
    verdicts = []
    for i, (page_name, text) in enumerate(pages.items(), 1):
        page = page_dir / page_name
        page.parent.mkdir(parents=True, exist_ok=True)
        if text is not None:  # None models a locator whose file does not exist
            page.write_text(text, encoding="utf-8")
        verdicts.append({
            "id": f"V{i}",
            "lane": "test",
            "status": "current",
            "scope": "synthetic",
            "date": "2026-12-07",
            "statement": "a synthetic verdict",
            "evidence": str(page),
        })

    registry = tmp_path / "verdicts.yaml"
    registry.write_text(json.dumps(verdicts), encoding="utf-8")  # YAML is a superset of JSON
    db.build(str(tmp_path / "ledger.db"),
             records=str(records / "*.jsonl"),
             claims=str(tmp_path / "claims-*.txt"),
             verdicts=str(registry))
    return tmp_path / "ledger.db", page_dir


def _orphan_names(con) -> set[str]:
    return {Path(row["source"]).name for row in db.orphans(con)}


def test_page_mention_covers_the_named_record_only(tmp_path) -> None:
    db_path, _ = _store(tmp_path, {
        "one.txt": "Records: `alpha-measured.jsonl`; raw: `probe.json`.",
        "two.txt": "No record file is named on this page.",
    })
    con = db.connect(str(db_path))
    assert _orphan_names(con) == {
        "beta-measured.jsonl", "int8-window.jsonl", "int8-window-measured.jsonl",
    }


def test_mention_of_a_longer_name_does_not_cover_a_shorter_one(tmp_path) -> None:
    db_path, _ = _store(tmp_path, {
        "one.txt": "Records: `records/int8-window-measured.jsonl`.",
        "two.txt": "Nothing about records here.",
    })
    con = db.connect(str(db_path))
    orphans = _orphan_names(con)
    assert "int8-window-measured.jsonl" not in orphans
    assert "int8-window.jsonl" in orphans


def test_missing_evidence_page_leaves_records_orphaned_without_raising(tmp_path) -> None:
    db_path, _ = _store(tmp_path, {"gone.txt": None, "empty.txt": ""})
    con = db.connect(str(db_path))
    assert _orphan_names(con) == set(RECORD_NAMES)
    prose, missing = db.evidence_pages(con)
    assert not prose
    assert [Path(p).name for p in missing] == ["gone.txt"]


def test_evidence_locator_is_resolved_through_paths(tmp_path, monkeypatch) -> None:
    """`docs/...` means `harness/docs/...`, not a path relative to the checkout root."""
    db_path, page_dir = _store(tmp_path, {"wsp/one.txt": "Records: `alpha-measured.jsonl`."})
    monkeypatch.setattr(db.paths, "DOCS", page_dir)
    con = db.connect(str(db_path))
    con.execute("UPDATE verdict SET evidence = ? WHERE vid = 'V1'", ("docs/wsp/one.txt",))
    con.commit()
    assert "alpha-measured.jsonl" not in _orphan_names(con)
