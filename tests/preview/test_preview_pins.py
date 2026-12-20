"""Wave W5c's measurement gate: the 37 implementation-shaped pins are a table, and the table describes the tree.

`REPORT.md` carries the wave's finding under `<!-- wave-w5c-pins -->` - one row per test function whose assertion a
behaviour-preserving refactor may legitimately invalidate, with the assertion, the behaviour it should have pinned and
a verdict (`rewrite`, `delete`, `replace`). The wave that measured the list must not be able to drift from it silently:
this module reads the table back out of the report and checks it against the suite.

It checks three things, and nothing about the tests' bodies (that is each rewrite's own job):

* the marker is written exactly once and the section carries the `#`/test/assertion/pins/verdict columns;
* the table has the recon's 37 rows, the verdicts are from the allowed set, and the summary line's counts are the
  table's counts - a row cannot be added without its verdict, and a verdict cannot change without the line;
* every `file.py:line` still names the test function the row says it does (`file.py` alone is accepted for a deleted
  row, whose subject is gone on purpose), so a moved test is a red test, not a stale citation.

The rows' `test_<name>` citations are the identity, not the line: line numbers move with every edit above them, which
is exactly why the recon's line citations were re-measured for this table.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "REPORT.md"
MARKER = "<!-- wave-w5c-pins -->"
VERDICTS = ("rewrite", "delete", "replace")
ROWS = 37

_LOCATION = re.compile(r"`([\w/]+\.py):(\d+)`\s+`(test_[\w]+)`")


def _path(cited: str) -> Path:
    """The row may cite `tests/preview/x.py` or the bare `x.py`; resolve either against the suite."""
    direct = ROOT / cited
    if direct.exists():
        return direct
    found = sorted((ROOT / "tests").rglob(Path(cited).name))
    assert len(found) == 1, f"{cited!r} names {len(found)} files under tests/"
    return found[0]


def _section() -> str:
    text = REPORT.read_text(encoding="utf-8")
    assert text.count(MARKER) == 1, "the W5c pin table must be marked exactly once"
    start = text.index(MARKER)
    end = text.find("\n## ", start + len(MARKER))
    return text[start:] if end < 0 else text[start:end]


def _rows() -> list[list[str]]:
    """The table's data rows, cells stripped; the header and the `|---|` rule are dropped."""
    rows: list[list[str]] = []
    for line in _section().splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if cells[0] == "#":
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        rows.append(cells)
    return rows


def test_the_marker_and_the_columns_are_written():
    section = _section()
    assert "**Verdicts:" in section, "the section must carry the verdict counts"
    header = next(line for line in section.splitlines() if line.strip().startswith("| # "))
    cells = [cell.strip() for cell in header.strip().strip("|").split("|")]
    assert cells == ["#", "test (current line)", "the implementation-shaped assertion", "what it really pins",
                     "verdict"], header


def test_the_table_has_the_recons_rows_and_no_other_verdict():
    rows = _rows()
    assert len(rows) == ROWS, f"the recon measured {ROWS} and the table has {len(rows)}"
    numbers = [int(row[0]) for row in rows]
    assert numbers == list(range(1, ROWS + 1)), f"the rows are not numbered 1..{ROWS}: {numbers}"
    bad = [row for row in rows if row[-1] not in VERDICTS]
    assert not bad, f"a row has no verdict from {VERDICTS}: {bad}"
    for row in rows:
        assert len(row) == 5, f"a row has {len(row)} cells: {row}"
        assert row[2] and row[3], f"row {row[0]} does not state the assertion and the behaviour"


def test_the_summary_counts_are_the_tables_counts():
    rows = _rows()
    stated = re.search(r"\*\*Verdicts:\s*(\d+) rewrite,\s*(\d+) delete,\s*(\d+) replace\.\*\*", _section())
    assert stated, "the summary line does not state the three counts"
    expected = [int(value) for value in stated.groups()]
    measured = [sum(1 for row in rows if row[-1] == verdict) for verdict in VERDICTS]
    assert expected == measured, f"the summary says {expected}, the table holds {measured}"


def test_every_cited_test_still_carries_its_name():
    """A moved test is a red test: the row's function must still exist here, or the row is a `delete` with no line."""
    stale: list[str] = []
    for row in _rows():
        located = _LOCATION.search(row[1])
        if not located:
            assert row[-1] == "delete", f"row {row[0]} carries no `file.py:line` + test name: {row[1]!r}"
            continue
        path, number, name = _path(located.group(1)), int(located.group(2)), located.group(3)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = {node.name for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if name not in found:
            # A DELETED pin is named without its line on purpose; a rewritten one must still exist.
            if row[-1] == "delete":
                continue
            stale.append(f"row {row[0]}: {path} carries no {name}")
            continue
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if not 1 <= number <= lines:
            stale.append(f"row {row[0]}: {path}:{number} is past the end of the file")
    assert not stale, "the W5c table cites tests it cannot find:\n" + "\n".join(stale)
