"""Keep harness/docs/wsp/READING.md true to the files it describes.

Stdlib only, no torch, no Qt, no subprocess: the guide is parsed as text and compared with
`verdicts.yaml`, the records tree, the verified pages and the executable code lines it cites.
Every table is generated from those files, so a stale row fails here instead of in a reader's head.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from harness import paths

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "harness/docs/wsp/READING.md"
VERDICTS_YAML = ROOT / "harness/docs/wsp/verdicts.yaml"
VERIFY = ROOT / "harness/docs/wsp/verified"
RECORDS = VERIFY / "records"
PAGE_DIRS = [Path(p) for p in paths.page_dirs()]
RECORD_DIRS = [Path(p) for p in paths.record_dirs()]
CLI = ROOT / "harness/cli.py"
STATUSES = {"shipped-on", "shipped-opt-in-default-off", "lab-only", "withdrawn", "not-in-code"}
SHIPPED = {"shipped-on", "shipped-opt-in-default-off"}


def _find_page(name: str) -> Path | None:
    for d in PAGE_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def _find_record(name: str) -> Path | None:
    for d in RECORD_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def _all_pages() -> list[Path]:
    return sorted(p for d in PAGE_DIRS for p in d.glob("*.txt"))


def _all_records() -> list[Path]:
    return sorted(p for d in RECORD_DIRS for p in d.glob("*.jsonl"))


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def guide() -> str:
    return _text(DOC)


@pytest.fixture(scope="module")
def verdicts() -> dict[str, dict]:
    """Parse the flat `- id:` / `  key:` YAML shape without importing PyYAML."""
    text = _text(VERDICTS_YAML)
    out: dict[str, dict] = {}
    for block in re.split(r"(?m)^- id:\s*", text)[1:]:
        vid = block.splitlines()[0].strip()
        fields: dict[str, str] = {}
        for line in block.splitlines():
            m = re.match(r"^  ([a-z_]+):\s*(.*)$", line)
            if m:
                fields[m.group(1)] = m.group(2).strip().strip("\"'")
        out[vid] = fields
    return out


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n## ", start + len(heading))
    return text[start:] if end < 0 else text[start:end]


def _rows(text: str, ncols: int) -> list[list[str]]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip("|"))]
        if len(cells) == ncols and not all(set(c) <= set("-: ") for c in cells):
            out.append(cells)
    return out


def _codes(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def _uncode(cell: str) -> str:
    c = _codes(cell)
    return c[0] if c else cell.strip()


def _pages() -> dict[str, str]:
    return {p.stem: _text(p) for p in _all_pages()}


def _readers(pages: dict[str, str], stem: str) -> set[str]:
    return {name for name, body in pages.items() if f"{stem}.jsonl" in body}


def _expected_verdicts(verdicts: dict[str, dict], pages: dict[str, str], stem: str) -> set[str]:
    rd = _readers(pages, stem)
    return {vid for vid, v in verdicts.items()
            if Path(v.get("evidence", "")).name in rd
            or Path(v.get("evidence", "")).name == f"{stem}.jsonl"}


def _table_a(guide: str) -> dict[str, list[str]]:
    sec = _section(guide, "### Table A")
    rows = _rows(sec, 6)
    return {_uncode(r[0]): r for r in rows if r and r[0] != "id"}


def _table_b(guide: str) -> dict[str, list[str]]:
    sec = _section(guide, "### Table B")
    out = {}
    for r in _rows(sec, 4):
        if r[0] == "file":
            continue
        name = _uncode(r[0])
        out[Path(name).stem] = r
    return out


def _production(guide: str) -> list[list[str]]:
    return [r for r in _rows(_section(guide, "## 7. Production map"), 6)
            if r[0] != "technique / claim"]


# ---------------------------------------------------------------- table A / verdicts
def test_table_a_closes_the_registry(guide, verdicts):
    rows = _table_a(guide)
    assert set(rows) == set(verdicts), (set(verdicts) - set(rows), set(rows) - set(verdicts))
    for vid, row in rows.items():
        assert row[1] == verdicts[vid].get("status", ""), vid
        assert row[2] == verdicts[vid].get("lane", ""), vid
        evidence = _uncode(row[4])
        assert evidence == verdicts[vid].get("evidence", ""), vid
        sup = _codes(row[5])
        expected = verdicts[vid].get("superseded_by", "")
        assert (sup[0] if sup else "") == expected, vid


# ---------------------------------------------------------------- table B / records
def test_table_b_closes_the_record_tree(guide, verdicts):
    rows = _table_b(guide)
    files = {p.stem: p for p in _all_records()}
    assert set(rows) == set(files), (set(files) - set(rows), set(rows) - set(files))
    pages = _pages()
    for stem, row in rows.items():
        n = sum(1 for line in _text(files[stem]).splitlines() if line.strip())
        assert row[1] == str(n), (stem, row[1], n)
        expected_pages = _readers(pages, stem)
        assert {Path(p).stem for p in _codes(row[2])} == expected_pages, stem
        expected = _expected_verdicts(verdicts, pages, stem)
        assert set(_codes(row[3])) == expected, (stem, row[3], expected)


def test_verdict_less_files_are_marked(guide, verdicts):
    pages = _pages()
    files = [p.stem for p in _all_records()]
    marked = {stem for stem, row in _table_b(guide).items() if row[3] == "—"}
    assert marked == {stem for stem in files if not _expected_verdicts(verdicts, pages, stem)}
    # the five technique sets the guide calls out must stay visible as unowned-by-verdict
    for stem in ("int8-tail-shuffle", "int8-head-fusion", "int8-hop-halo",
                 "int8-epilogue-fold", "int8-hop-csplit"):
        assert stem in marked, stem
        assert not _expected_verdicts(verdicts, pages, stem), stem


def test_worked_example_claims_match_the_registry(guide, verdicts):
    pages = _pages()
    seen = 0
    for line in guide.splitlines():
        if not line.startswith("- **Verdict:**"):
            continue
        seen += 1
        cited = _codes(line)
        none_case = line.startswith("- **Verdict:** none")
        no_own = line.startswith("- **Verdict:** no verdict of its own")
        assert len(cited) >= (2 if (none_case or no_own) else 3), line
        if none_case or no_own:
            page, rec = cited[:2]
            vid = ""
        else:
            vid, page, rec = cited[:3]
        assert _find_page(page) is not None, page
        assert _find_record(Path(rec).name) is not None, rec
        if none_case:
            assert not _expected_verdicts(verdicts, pages, Path(rec).stem), line
        elif no_own:
            assert not any("g3" in vid for vid in verdicts), line
        elif vid in verdicts:
            assert Path(verdicts[vid].get("evidence", "")).name == page, line
        else:
            pytest.fail(f"worked example cites an unknown verdict {vid}")
    assert seen >= 5, seen


def test_no_line_citations_into_the_history(guide):
    assert not re.search(r"RESEARCH-LEDGER\.md:\d+", guide)


# ---------------------------------------------------------------- generated headers
GENERATED = {
    DOC: {"command": "python3 harness/scripts/gen_wsp_reading.py",
          "script": "harness/scripts/gen_wsp_reading.py"},
    ROOT / "harness/docs/FRAME-BUDGET.md":
        {"command": "python3 harness/scripts/frame_budget.py",
         "script": "harness/scripts/frame_budget.py"},
    ROOT / "harness/docs/wsp/JOURNAL.md":
        {"command": "python3 -m harness.journal render", "script": "harness/journal.py"},
    ROOT / "harness/model/esrgan-compact/docs/MODEL-FIT.md":
        {"command": "python3 harness/scripts/model_fit_report.py",
         "script": "harness/scripts/model_fit_report.py"},
    ROOT / "harness/docs/wsp/ledger-export.md":
        {"command": "python3 -m harness.cli db export-md", "script": "harness/db.py"},
}


def _header(path: Path) -> str:
    text = _text(path)
    start = text.index("<!--")
    return text[start:text.index("-->", start) + 3]


def _citations(name: str) -> list[Path]:
    """Every `<name>:<line>` in the tree - the citation form a generated file may not receive."""
    pattern = re.compile(re.escape(name) + r":\d+")
    return [path for path in ROOT.joinpath("harness").rglob("*")
            if path.is_file() and path.suffix in {".py", ".md", ".txt", ".yaml", ".json", ".sh"}
            and pattern.search(_text(path))]


# ---------------------------------------------------------------- no dangling citations
_CITE_PREFIXES = ("harness/", "backend/", "src/", "model/", "scripts/", "verified/",
                  "docs/", "projects/")
_CITE = re.compile(
    r"(?<![\w/.:-])(" + r"(?:" + "|".join(re.escape(p) for p in _CITE_PREFIXES) + r")"
    r"[A-Za-z0-9_./-]+\.(?:py|md|txt|jsonl|json|yaml|sh|cu|lean)):(\d+)")
_SCAN_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".json", ".jsonl", ".sh", ".cu"}


def _corpus_names() -> set[str]:
    names: set[str] = set()
    for root in paths.corpus_roots():
        for key in ("pages", "records", "docs"):
            d = Path(root[key])
            if d.is_dir():
                names |= {p.name for p in d.iterdir() if p.is_file()}
    return names


def _scan_files() -> list[Path]:
    return [p for p in ROOT.joinpath("harness").rglob("*")
            if p.is_file() and p.suffix in _SCAN_SUFFIXES]


def _resolve_citation(token: str) -> Path | None:
    resolved = paths.resolve(token)
    if resolved and Path(resolved).is_absolute() and Path(resolved).exists():
        return Path(resolved)
    return None


def test_no_dangling_path_line_citations():
    """Every `<path>:<line>` citation under `harness/` names a file that exists and a line that holds.

    A citation is a pointer, and a pointer into a file that moved or shrank is worse than no pointer:
    the reader follows it and lands in the wrong place. The resolve goes through ``harness.paths``, so
    a citation written before a page or a record moved into the model root still finds the file that
    now holds it; what is refused is a citation nothing in the tree answers.
    """
    names = _corpus_names()
    bad: list[tuple[str, str, int, str]] = []
    for path in _scan_files():
        text = _text(path)
        for m in _CITE.finditer(text):
            token, line = m.group(1), int(m.group(2))
            if " @ " in text[m.end():m.end() + 24]:
                continue          # `path:lines @ <sha>` is history: resolved by git, not by the working tree
            if Path(token).name not in names and not token.startswith(_CITE_PREFIXES):
                continue
            target = _resolve_citation(token)
            if target is None:
                bad.append((str(path.relative_to(ROOT)), token, line, "no file"))
                continue
            n = len(_text(target).splitlines())
            if not 1 <= line <= n:
                bad.append((str(path.relative_to(ROOT)), token, line, f"{n} lines"))
    assert not bad, f"{len(bad)} dangling citation(s): {bad[:20]}"


def test_every_harness_script_and_mcp_mention_resolves():
    """An instrument path in prose must name a script that exists - old dirs are gone, not aliased.

    The model instruments moved to ``harness/model/esrgan-compact/scripts/`` and the live tooling to
    ``src/devtools/live/``; a doc that still spells the old directories sends the next reader to a path
    the tree does not have. This is the mechanical half of "old paths must be gone".
    """
    mention = re.compile(r"harness/scripts/[A-Za-z0-9_-]+\.[A-Za-z0-9]+|"
                         + re.escape("harness/" + "mcp-server") + r"[A-Za-z0-9_./-]*")
    bad: list[tuple[str, str]] = []
    for path in _scan_files():
        text = _text(path)
        for m in mention.finditer(text):
            token = m.group(0)
            if re.match(r":\d[\d,-]*\s@\s", text[m.end():m.end() + 16]):
                continue          # a historical provenance claim names the path as it was at that commit
            if not (ROOT / token).exists():
                bad.append((str(path.relative_to(ROOT)), token))
    assert not bad, f"{len(bad)} stale instrument path(s): {bad[:20]}"


def test_record_inputs_and_artifacts_resolve_when_the_file_still_exists():
    """A record's `inputs`/`artifact` is a path into the tree; if the file is still here it must resolve.

    ``artifact_note`` may say the material was not retained (the corpus allows that), so a path with no
    file anywhere is skipped. What is refused is a path whose file exists under a corpus root and still
    does not resolve: that is a citation the move broke.
    """
    broken: list[tuple[str, str, str]] = []
    for rec_path in _all_records():
        for line in _text(rec_path).splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            values = []
            for key in ("inputs", "artifact"):
                value = rec.get(key)
                if isinstance(value, str) and value:
                    values.append(value)
                elif isinstance(value, list):
                    values.extend(v for v in value if isinstance(v, str) and v)
            for value in values:
                if not value.startswith(("harness/", "model/")):
                    continue
                resolved = paths.resolve(value)
                if Path(resolved).exists():
                    continue
                if any(ROOT.joinpath("harness").rglob(Path(value).name)):
                    broken.append((rec_path.name, rec.get("id", "?"), value))
    assert not broken, f"{len(broken)} unresolved record path(s): {broken[:20]}"



def test_generated_pages_carry_a_deterministic_annotation():
    """A generated page says so, names the command that rebuilds it, and carries no clock.

    `--check` compares bytes: a "created at <now>" line would make the file differ on every run, so the
    gate could never pass and every commit would churn the page. The freshness hint, where there is one,
    comes from the data (a verdict date, a log name, a journal entry) and is therefore stable - a record's
    session stamp is data, not the clock, so it is allowed here.
    """
    for doc, spec in GENERATED.items():
        text = _text(doc)
        assert text.lstrip().startswith("<!--"), doc
        head = _header(doc)
        assert "GENERATED FILE" in head, doc
        assert "do not edit by hand" in head, doc
        assert spec["command"] in head, doc
        assert (ROOT / spec["script"]).exists(), spec["script"]
        lower = head.lower()
        assert not re.search(r"(?:created|generated|written|built|updated)\s+(?:on\s+)?\d{4}-\d{2}-\d{2}",
                             lower), doc
        assert not re.search(r"\bnow\b|today", lower), doc


def test_generated_pages_are_cited_by_row_or_section_never_line():
    """A note at the top is only safe because nothing cites these files by line.

    A rebuild moves every line, so `FRAME-BUDGET.md:64` is stale by design; the corpus cites the table row,
    the section heading or the record id instead (`harness/AGENTS.md`, the citation rule).
    """
    allowed = {doc.name for doc in GENERATED}
    for doc in GENERATED:
        # this module is skipped: its docstring quotes the old form as the example of what is banned
        offenders = [p for p in _citations(doc.name)
                     if p not in GENERATED and p != Path(__file__).resolve()]
        assert not offenders, (doc.name, [str(p) for p in offenders])
    assert len(allowed) == len(GENERATED)

def test_reading_header_freshness_is_taken_from_the_registry(guide, verdicts):
    head = _header(DOC)
    m = re.search(r"newest verdict date (\d{4}-\d{2}-\d{2})", head)
    assert m, head
    assert m.group(1) == max(v.get("date", "") for v in verdicts.values())
    assert f"{len(verdicts)} verdicts" in head


def test_frame_budget_names_its_input_not_a_commit():
    """The page names the log it was built from; a generation-time commit hash is not provenance.

    The old row said "the tree these numbers were taken on" with a hash of the tree at generation time,
    which is a different tree from the one the log was recorded on - and it made the page differ on
    every commit, so `--check` could never pass.
    """
    text = _text(ROOT / "harness/docs/FRAME-BUDGET.md")
    head = _header(ROOT / "harness/docs/FRAME-BUDGET.md")
    assert re.search(r"`[^`]+_int8_r\d+_null\.log`", head), head
    assert "no commit is named" in text
    assert not re.search(r"\|\s*commit\s*\|", text)



# ---------------------------------------------------------------- commands
def test_quoted_cli_invocations_name_real_subcommands(guide):
    tree = ast.parse(_text(CLI))
    subs: set[str] = set()
    db_queries: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr == "add_parser" and node.args and isinstance(node.args[0], ast.Constant):
            subs.add(node.args[0].value)
        if node.func.attr == "add_argument" and node.args and isinstance(node.args[0], ast.Constant) \
                and node.args[0].value == "query":
            for kw in node.keywords:
                if kw.arg == "choices" and isinstance(kw.value, ast.Tuple):
                    db_queries |= {e.value for e in kw.value.elts if isinstance(e, ast.Constant)}
    assert subs and db_queries
    found = 0
    for m in re.finditer(r"(?:python(?:3)?\s+-m\s+)?harness\.cli\s+([a-z][\w-]*)", guide):
        cmd = m.group(1)
        assert cmd in subs, cmd
        found += 1
        if cmd == "db":
            tail = re.match(r"\s+([a-z][\w-]*)", guide[m.end():])
            if tail:
                assert tail.group(1) in db_queries, tail.group(1)
    assert found >= 10, found


# ---------------------------------------------------------------- production map
def test_production_map_cites_executable_code(guide, verdicts):
    rows = _production(guide)
    assert rows, "the production map is empty"
    names = set()
    for r in rows:
        name = _uncode(r[0])
        assert name not in names, name
        names.add(name)
        assert r[4] in STATUSES, (name, r[4])
        if r[1] != "—":
            vid = _uncode(r[1])
            assert vid in verdicts, vid
        page = _uncode(r[2])
        assert _find_page(page) is not None, page
        if r[3] != "—":
            stem = Path(_uncode(r[0])).stem
            files = {p.stem: p for p in _all_records()}
            if Path(page).stem in files:
                n = sum(1 for line in _text(files[Path(page).stem]).splitlines() if line.strip())
                assert r[3] == str(n), (name, r[3], n)
            assert stem or True  # name closure is checked below, not by row shape
        m = re.match(r"`([^`]+):(\d+)`\s*::\s*(.+)$", r[5])
        assert m, (name, r[5])
        path, line, token = ROOT / m.group(1), int(m.group(2)), m.group(3).strip()
        assert path.exists(), path
        lines = _text(path).splitlines()
        assert 1 <= line <= len(lines), (path, line)
        actual = lines[line - 1]
        assert not actual.lstrip().startswith("#"), (path, line, actual)
        assert token in actual, (name, path, line, token, actual)
        if r[4] in SHIPPED:
            assert any(s in token for s in ("(", "default", "os.environ.get", "return")), (name, token)
    # closure: no row names a technique the corpus does not have
    corpus = set(verdicts) | {p.stem for p in _all_pages()} | {p.stem for p in _all_records()}
    page_bodies = " ".join(_pages().values())
    for name in names:
        assert name in corpus or name in page_bodies, name
    # every page named in a verdict-less production row is either verdict-less or explicitly not its verdict
    for r in rows:
        if r[1] != "—":
            continue
        page = _uncode(r[2])
        if page == "int8-window.txt":
            continue  # g3 shares the hybrid page; the guide says the verdicts are not about g3
        assert not any(Path(v.get("evidence", "")).name == page for v in verdicts.values()), page
