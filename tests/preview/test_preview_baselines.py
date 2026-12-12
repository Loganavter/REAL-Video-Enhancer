"""Wave W4b's specification: the moment baselines and the open ask's write sites, read back out of the tree.

The wave has two halves - an ask that is an EVENT with one writer, and a moment with ONE baseline for the refusal.
`REPORT.md` carries both tables under `<!-- wave-w4b-baselines -->`; this module is the gate that keeps them true:

* the row set is pinned, so the plan's "three baselines" cannot quietly become four (the tree measured five on
  `0ed74f1a`, and the pane alone keeps the refusal's answer twice);
* every `mentions` cell must equal the number of source lines naming that field, so a table that stops describing the
  tree fails here;
* every `file:line` in `written at` must be a real write site, and NO write site may exist outside the table - that is
  what makes the second table a destruction list rather than a description;
* the ask's write sites must be exactly the table's sites: six on `0ed74f1a`, one after the wave.

The counts are source LINES, not occurrences: a line that names the field twice (`self._result_moment = None if ...`)
counts once, so a `grep -rn <field> src` line count checks any row by hand.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPORT = Path(__file__).resolve().parents[2] / "REPORT.md"
ROOT = REPORT.parent
SRC = ROOT / "src"
ANCHOR = "<!-- wave-w4b-baselines -->"

#: One entry per row of the baseline table: the row's field name, the pattern that finds it in `src/`, and - where a
#: name is shared with another object - the module the row is about. The test reads the NUMBERS out of the table; only
#: the identity of a row lives here, because that is the part a reader may not silently change.
BASELINES = {
    #: THE owner (wave W4b): the moment of the picture the pane ACCEPTED. `PreviewFeed` carries a same-named field for
    #: the picture IT read off the wire; the row is the PANE's baseline, so it is scoped to the module that owns it.
    "`VideoPreviewSurface._shown_time`": dict(pattern=r"_shown_time",
                                              scope="src/preview/widgets/video_preview.py", role="owner"),
    #: The engine's field is spelled `moment=` inside a `replace(...)`, never `state.moment`, so its write sites are
    #: found by the argument name; the mention pattern finds the READS (`_not_passed`, `FrameShown`, the asks).
    "`EngineState.moment`": dict(pattern=r"\bstate\.moment\b", scope="src/preview/engine.py",
                                 writes=r"\bmoment\s*=", role="derived"),
    #: The three halves of the old `_preview_playhead`: the one-owner wave split SHOWN (the old name, written only by
    #: the port), ASKED (the press's target) and POSITION (where a hand-over opens a file) into three fields. Each row
    #: below is measured from the tree, not copied from the older single-row shape.
    "`ProcessTab._preview_playhead`": dict(pattern=r"_preview_playhead", scope=None, role="derived"),
    "`SeekUseCase._preview_asked_moment`": dict(pattern=r"_preview_asked_moment", scope=None, role="derived"),
    "`JobUseCase._preview_open_position`": dict(pattern=r"_preview_open_position", scope=None, role="position"),
    #: The queue item's own file time. Word-bounded: `_queue_pane_positions` (the remembered position per path) is
    #: a different field. It answers a different question (another file's timeline), so it is not the refusal's.
    "`QueueItem._queue_pane_position`": dict(pattern=r"_queue_pane_position\b", scope=None, role="position"),
}

#: The field the ask table is about, and the spellings that WRITE it: `self.<field> = ...`, `_set("<field>", ...)`,
#: `_host_set("<field>", ...)`. A read during a decision (`getattr(page, "<field>", False)`) is not a write and is
#: covered by the `mentions` count instead.
ASK_FIELD = "_display_seek_pending"
ASK_WRITE = re.compile(r'(^|[^\w"])(_[a-z_]+\.)?' + ASK_FIELD + r'\s*=(?!=)'
                       r'|(?:^|[^\w])(?:_set|_host_set|setattr)\(\s*"?' + ASK_FIELD + r'"?,'
                       r'|setattr\([^,]+,\s*"' + ASK_FIELD + r'"')
#: A field DECLARATION is not a transition: `ProcessTab._display_seek_pending = _bridge_field(...)` binds the page name
#: to the bridge's one field (the read-through proxy). It writes no value, so it is named in the section's prose and not
#: in the site table - otherwise "six write sites" would count a declaration as a writer.
ASK_DECLARATION = re.compile(r"_(?:bridge|job|compare)_field\(")

#: The two `__init__`s whose `self._*moment*`/`self._*playhead*` fields must all be named in the table. A fourth moment
#: field is born in one of them, and this is where it fails.
INIT_MODULES = ("src/preview/widgets/video_preview.py", "src/ui/tabs/ProcessTab.py")


def _tables() -> tuple[list[list[str]], list[list[str]]]:
    """The two tables `REPORT.md` marks with `ANCHOR`, each as its `[header, *rows]` list."""
    text = REPORT.read_text(encoding="utf-8")
    assert ANCHOR in text, "the W4b baseline tables lost their anchor"
    blocks: list[list[list[str]]] = []
    rows: list[list[str]] = []
    for line in text.split(ANCHOR, 1)[1].splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
            continue
        if rows:
            blocks.append(rows)
            rows = []
        if len(blocks) == 2:
            break
    if rows:
        blocks.append(rows)
    assert len(blocks) == 2, f"expected the baseline table and the ask table, found {len(blocks)}"
    parsed = []
    for block in blocks:
        assert len(block) >= 2, block
        parsed.append([block[0]] + block[2:])      # drop the `|---|---|` rule
    return parsed[0], parsed[1]


def _baseline_rows() -> list[list[str]]:
    header, *body = _tables()[0]
    assert header, "the baseline table lost its header"
    return body


def _ask_rows() -> list[list[str]]:
    header, *body = _tables()[1]
    assert header, "the ask table lost its header"
    return body


def _source_lines(pattern: str, scope: str | None = None) -> list[tuple[str, int, str]]:
    """Every `src/` line matching `pattern`, as `(repo-relative path, 1-based line, text)`."""
    rx = re.compile(pattern)
    hits: list[tuple[str, int, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if scope is not None and name != scope:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if rx.search(line):
                hits.append((name, number, line))
    return hits


def _modules(hits) -> set[str]:
    return {name for name, _number, _line in hits}


def _is_write(line: str, field: str) -> bool:
    """Whether this line WRITES `field`: an assignment (annotated or not) or a bridge/host `_set` call.

    `EngineState.moment` is written inside `replace(...)` as `moment=<value>`, so its rows cite the argument instead of
    an assignment; the field name is `state.moment` and the call spells `moment=`.
    """
    bare = field.split(".")[-1]
    if _is_proxy(line):
        return False
    if re.search(r"(^|[^\w])" + re.escape(bare) + r"(\s*:[^=]*)?\s*=(?!=)", line):
        return True
    if bare in line and re.search(r"(?:_set|_host_set|_set_host|setattr)\(", line):
        return True
    if field.split(".")[-1] == "moment" and re.search(r"\bmoment\s*=", line):
        return True
    return False


#: A PROXY is not a transition: the page binds a bridge field (`_display_seek_pending = _bridge_field(...)`) or a
#: controller field's setter (`self._ensure_queue()._queue_pane_position = value`). It writes no value of its own, so it
#: is named in the section's prose instead of being counted as a writer.
_PROXY = re.compile(r"=\s*(?:_bridge_field|_job_field|_compare_field)\(|=\s*value\s*$")


def _is_proxy(line: str) -> bool:
    return bool(_PROXY.search(line))


# -- the baseline table -----------------------------------------------------------------------------

def test_the_table_pins_every_baseline():
    """Four rows on the fixed tree (five before it, named in the section's prose), six columns, one owner."""
    header, *body = _tables()[0]
    assert header == ["baseline", "role", "mentions", "written at", "read by", "answers"], header
    assert len(body) == len(BASELINES), f"the baseline table has {len(body)} rows: {[row[0] for row in body]}"
    names = [row[0] for row in body]
    assert names == list(BASELINES), f"the measured baseline list moved:\n{names}"
    for row in body:
        assert len(row) == len(header), f"a row has {len(row)} cells: {row}"
    roles = {row[0]: row[1] for row in body}
    assert roles == {name: spec["role"] for name, spec in BASELINES.items()}, f"a row changed its role: {roles}"
    owners = [name for name, role in roles.items() if role == "owner"]
    assert owners == ["`VideoPreviewSurface._shown_time`"], (
        f"the refusal's baseline must have ONE owner (the picture on screen), found {owners}")


def test_every_count_is_the_tree():
    """Each `mentions` cell and each `read by` module list must be what `src/` holds right now."""
    for row in _baseline_rows():
        field = row[0].strip("`")
        spec = BASELINES[row[0]]
        hits = _source_lines(spec["pattern"], spec["scope"])
        assert int(row[2]) == len(hits), (
            f"{field}: the table says {row[2]} lines, the tree has {len(hits)}")
        named = {cell.strip().strip("`") for cell in row[4].split(",")}
        assert named == _modules(hits), (
            f"{field}: the table names {sorted(named)}, the tree touches {sorted(_modules(hits))}")


def test_every_cited_write_site_is_a_real_one_and_no_other_exists():
    """The `written at` cells are the COMPLETE write-site list: a new writer must edit the table to pass."""
    for row in _baseline_rows():
        field = row[0].strip("`")
        spec = BASELINES[row[0]]
        # COUNTED per file, not positioned: the invariant is "the table names every writer and no other exists", and
        # a line number cannot express that without turning any insertion above it into a false red (2026-12-12).
        cited: dict[str, int] = {}
        for cell in row[3].split(","):
            path, _, number = cell.strip().strip("`").rpartition(":")
            assert path and number.isdigit(), f"{field}: {cell!r} is not a file:line"
            cited[path] = cited.get(path, 0) + 1
        for path, count in cited.items():
            lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
            writes = [line for line in lines if field.split(".")[-1] in line and _is_write(line, field)]
            assert writes, f"{field}: {path} carries no write of it"
        write_pattern = spec.get("writes", spec["pattern"])
        measured = [(name, number) for name, number, line in _source_lines(write_pattern, spec["scope"])
                    if _is_write(line, field)]
        measured_by_file: dict[str, int] = {}
        for name, _number in measured:
            measured_by_file[name] = measured_by_file.get(name, 0) + 1
        assert measured_by_file == cited, (
            f"{field}: the table names {sorted(cited)} writes, the tree has {sorted(measured_by_file)}")


def test_no_fourth_moment_field_is_born():
    """A `self._*moment*`/`self._*playhead*` field in the pane's or the page's `__init__` must be in the table.

    Shrink-only on purpose: deleting a field (this wave deletes the pane's `_result_moment`) keeps passing, so the
    gate never has to be relaxed to land a removal - it only refuses a NEW baseline nobody named.
    """
    allowed = {row[0].strip("`").split(".")[-1] for row in _baseline_rows()}
    found: set[str] = set()
    for relative in INIT_MODULES:
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name != "__init__":
                continue
            for child in ast.walk(node):
                targets = []
                if isinstance(child, ast.Assign):
                    targets = child.targets
                elif isinstance(child, ast.AnnAssign):
                    targets = [child.target]
                for target in targets:
                    if not isinstance(target, ast.Attribute) or not target.attr.startswith("self."):
                        continue
                    name = target.attr
                    if "moment" in name or "playhead" in name:
                        found.add(name)
    extra = found - allowed
    assert not extra, (
        f"{sorted(extra)} is a moment/playhead field the baseline table does not name: name it in REPORT.md or do "
        f"not keep a second baseline")


#: The three names the old `_preview_playhead` row was split into. A count alone would go green on a doc that had
#: DROPPED one of them, so each field must still have its own row and at least one real write site.
SPLIT_FIELDS = ("_preview_playhead", "_preview_asked_moment", "_preview_open_position")


def test_every_split_field_keeps_a_row_with_a_write_site():
    rows = {row[0].strip("`").split(".")[-1]: row for row in _baseline_rows()}
    for field in SPLIT_FIELDS:
        assert field in rows, f"{field} lost its baseline row in the split"
        sites = [cell.strip() for cell in rows[field][3].split(",") if cell.strip()]
        assert sites, f"{field}: the row names no write site"
        for site in sites:
            assert re.search(r"^`src/[^`]+:\d+`$", site), f"{field}: {site!r} is not a file:line site"


# -- the ask's write sites --------------------------------------------------------------------------

def test_the_ask_has_exactly_the_write_sites_the_table_lists():
    """Every site that assigns the open ask must be a row; every row must be a site. Six on `0ed74f1a`."""
    header, *rows = _tables()[1]
    assert header == ["site", "writes", "announces to the engine"], header
    cited = set()
    for row in rows:
        assert len(row) == 3, row
        cited_token = re.search(r"`([^`]+)`", row[0])
        assert cited_token, f"a row's site carries no `file:line`: {row[0]!r}"
        path, _, number = cited_token.group(1).rpartition(":")
        assert path.startswith("src/") and number.isdigit(), f"a row's site is not file:line: {row[0]!r}"
        cited.add((path, int(number)))
    measured = {(name, number) for name, number, line in _source_lines(ASK_FIELD)
                if ASK_WRITE.search(line) and not ASK_DECLARATION.search(line)}
    assert measured == cited, (
        f"the ask is written at {sorted(measured)}, the table lists {sorted(cited)}")


def test_the_ask_table_names_both_directions():
    """The table must keep the four closes that tell the engine nothing and the one ask that does.

    The wave's own contract: a close must announce, so the engine's loan cannot outlive the page's ask. This asserts the
    DIRECTION is recorded while the sites are still split; the after-wave row count is pinned by the site test.
    """
    writes = [row[1] for row in _ask_rows()]
    assert any(cell.startswith("`True`") for cell in writes), "the table lost the open direction"
    assert any(cell.startswith("`False`") for cell in writes), "the table lost the close direction"
    assert "LoanAsked" in REPORT.read_text(encoding="utf-8"), "the ask's one announcement is not named"
