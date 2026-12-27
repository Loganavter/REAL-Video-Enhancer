"""The preview package's boundary: four gates, each derived from the tree, not from a hand-written list.

The wave this file pins (2026-12-11) gave `src/preview` a real edge. Before it, the package was 42 files that read the
page **by name** - 181 `getattr(host|page|tab|self._host, "<field>")` reads over 87 page fields - and five modules that
could not even be imported without the app's `cpuinfo`/`pypresence`. The four gates:

1. **Import probe** - every module under `src/preview` imports with `src.Util` and `src.ui.tabs.ProcessTab` blocked; the
   modules whose own import closure names no Qt toolkit import with `PySide6`/`sli_ui_toolkit` blocked too.
2. **Port contract** - a page read may only happen through `PreviewHostPort`, or from a module the shrink-only
   `ALLOWED_PAGE_READS` still lists. A read from an unlisted module fails; an entry a module no longer uses fails.
3. **Port liveness** - every method on the port, and every page callback the package makes (`REPORTS`), has at least
   one live caller in `src/`. A surface nobody uses is how the sibling app's `TilePolicy` ended with 7 unread of 10 fields.
4. **The cycle gate** - nothing under `src/preview` imports a tab module, function-body imports included.

Each gate can be made red without touching the gate: (1) add `from ..Util import log` to a preview module; (2) add
`getattr(page, "_anything", None)` to a preview module; (3) delete a port call; (4) add a file under `src/preview` that
imports `src.ui.tabs.ProcessTab`. The wave's own record: adding `src/preview/_cycle_probe.py` with that import made
gate 4 fail with the file and line, and deleting it made the gate green again.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PREVIEW = ROOT / "src" / "preview"

#: What a module may not import at all. `src.Util` is the app's own runtime (requests/psutil/cpuinfo/distro); the tab
#: module is the page itself.
FORBIDDEN_IMPORTS = ("src.Util", "src.ui.tabs.ProcessTab")

#: The toolkits whose absence defines a "pure" module: no PySide6, no `sli_ui_toolkit`.
QT_ROOTS = ("PySide6", "sli_ui_toolkit")

#: The homes this wave created for modules that left the preview package. The forbidden-import probe and the cycle
#: gate scan them too: an edge that leaves `src/preview` must not leave the gate's scope with it - a rule enforced
#: only where someone remembered to look is the class this wave exists to end.
AUX_ROOTS = (ROOT / "src" / "jobs", ROOT / "src" / "ipc")

#: The upward imports the moves left open, named one by one with the follow-up that closes each. A stale entry (the
#: import is gone) fails the gate, and so does an unlisted one, so the edge stays visible instead of hiding in a
#: module the old scope no longer reached.
ALLOWED_UPWARD_IMPORTS = {
    "src.jobs.render_job": {
        "src.ui.files",
        "src.ui.render.inference_limit",
        "src.ui.render.render_failure",
        "src.ui.render.render_log",
        "src.ui.render.terminal_log",
    },
}

#: The page-attribute reads the package still makes with `getattr`, per module: 171 reads over 87 distinct fields at
#: the merge point plus W3 and W4b (measured 2026-12-11 by this module's own `_page_reads`, from 166/84 before W3).
#: W4c2 added two: the request byte's one writer is the page's (`_write_display_wanted`), read by `display_bridge.py`
#: and by the press arm in `use_cases/seek.py`; a hand-built host that predates it keeps the bridge's own `set_wanted`.
#: W4b added two in `use_cases/seek.py`: the ask's one writer reads the page's current ask (so a close that closes
#: nothing is visible) and calls the page's close seam (`_shadow_loan_closed`), whose "is there an engine" guard lives
#: where the engine is owned. The
#: ratchet may only go DOWN after this entry. W3 added two reads and retired one field: `DisplayBridge` asks the page's
#: `_admit_picture` (the one comparison) and `_refuse_picture` (the sink still counts and names a refusal decided before
#: a commit), while `policy_source` lost its last caller. `_result_generation` was already read elsewhere.
#:
#: W4 re-measured 2026-12-12 with this module's own `_page_reads` over the merged W2/W3 tree: 171 reads over 87
#: distinct fields (12/12, 15/15, 17/17, 17/17, 17/14, 45/30, 19/19, 29/19 per module; `port.py` excluded by design).
#: That is the same number as the W4c2 entry, so the budget was ALREADY at the measured value: no raise was applied,
#: and no smaller number is honest for this tree, since lowering either constant below the measurement is red. The
#: ratchet stays pinned here until a wave actually moves a read onto `PreviewHostPort`.
GETATTR_READ_BASELINE = 171
GETATTR_FIELD_BASELINE = 87


# -- reading the tree -----------------------------------------------------------------------------


def _files() -> list[Path]:
    return sorted(path for path in PREVIEW.rglob("*.py"))


def _aux_files() -> list[Path]:
    """Every module in the homes this wave created, for the gates that must follow a module out of the package."""
    return sorted(path for root in AUX_ROOTS if root.exists() for path in root.rglob("*.py"))


def _dotted(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _is_hostish(node: ast.AST) -> bool:
    """The four spellings the package uses for "the page": the controller's `self._host`, and a use case's parameter."""
    if isinstance(node, ast.Name):
        return node.id in {"host", "page", "tab"}
    return (isinstance(node, ast.Attribute) and node.attr == "_host"
            and isinstance(node.value, ast.Name) and node.value.id == "self")


def _page_reads(path: Path) -> dict[str, int]:
    """`{page field: call count}` for `getattr(<page>, "<field>", ...)` in one module."""
    found: dict[str, int] = {}
    for node in ast.walk(_parse(path)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2 and _is_hostish(node.args[0])
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            name = node.args[1].value
            found[name] = found.get(name, 0) + 1
    return found


def _resolve_relative(path: Path, node: ast.ImportFrom) -> list[Path]:
    """The files a relative `from ..x import y` could name, as candidates (a module file or a package)."""
    base = path.parent
    for _ in range(node.level - 1):
        base = base.parent
    candidates: list[Path] = []
    if node.module:
        module = base.joinpath(*node.module.split("."))
        candidates.append(module.with_suffix(".py"))
        candidates.append(module / "__init__.py")
    for alias in node.names:
        if node.module:
            # `from .transport import telemetry` names a module, not the package
            sub = base.joinpath(*node.module.split(".")).joinpath(alias.name)
        else:
            sub = base.joinpath(alias.name)
        candidates.append(sub.with_suffix(".py"))
        candidates.append(sub / "__init__.py")
    return candidates


def _imports_at_import_time(path: Path) -> list[ast.stmt]:
    """The module-level import statements only.

    A function-body import costs the import graph nothing (`src/preview/compare.py` imports `QThread` and the decoder
    inside `open_source_decoder`) and is deliberately NOT part of this closure: the probe below asks what a plain
    `import` of the module pulls in, which is exactly the module-level set.
    """
    return [node for node in _parse(path).body if isinstance(node, (ast.Import, ast.ImportFrom))]


def _local_imports(path: Path) -> set[Path]:
    """The `src/preview` files one module imports at import time."""
    files = {candidate.resolve() for candidate in _files()}
    found: set[Path] = set()
    for node in _imports_at_import_time(path):
        if isinstance(node, ast.ImportFrom) and node.level:
            for candidate in _resolve_relative(path, node):
                if candidate.is_file() and candidate.resolve() in files:
                    found.add(candidate.resolve())
    return found


def _external_roots(path: Path) -> set[str]:
    """The top-level packages a module imports by absolute name, at import time."""
    roots: set[str] = set()
    for node in _imports_at_import_time(path):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _qt_free_modules() -> list[str]:
    """The modules whose import closure (inside `src/preview`) never names a Qt toolkit.

    Derived, not listed: a module that imports `transport` inherits whatever `transport` imports, so this walks the
    local graph instead of trusting a module's own import lines.
    """
    cache: dict[Path, bool] = {}

    def needs_qt(path: Path, seen: frozenset[Path] = frozenset()) -> bool:
        if path in cache:
            return cache[path]
        if path in seen:                              # a cycle: neither branch has been proven Qt-free yet
            return False
        if _external_roots(path) & set(QT_ROOTS):
            cache[path] = True
            return True
        verdict = any(needs_qt(dep, seen | {path}) for dep in _local_imports(path))
        cache[path] = verdict
        return verdict

    return sorted(_dotted(path) for path in _files() if not needs_qt(path))


# -- gate 1: the import probe ---------------------------------------------------------------------

_PROBE = r'''
import importlib, json, sys

blocked = tuple(json.loads(sys.argv[1]))
modules = json.loads(sys.argv[2])


class _Blocker:
    """Refuse the imports this probe is about, wherever they are attempted (module level or a function body)."""

    def find_spec(self, name, path=None, target=None):
        for bad in blocked:
            if name == bad or name.startswith(bad + "."):
                raise ImportError("blocked by the preview boundary probe: " + name)
        return None


sys.meta_path.insert(0, _Blocker())
failures = {}
for name in modules:
    try:
        importlib.import_module(name)
    except BaseException as exc:                       # a probe reports, it does not abort on the first module
        failures[name] = f"{type(exc).__name__}: {exc}"
loaded = sorted(name for name in list(blocked) if name in sys.modules)
print(json.dumps({"failures": failures, "loaded": loaded}))
'''


def _probe(blocked: tuple[str, ...], modules: list[str]) -> dict:
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", QT_QPA_PLATFORM="offscreen")
    done = subprocess.run([sys.executable, "-c", _PROBE, json.dumps(list(blocked)), json.dumps(modules)],
                          cwd=ROOT, capture_output=True, text=True, env=environment)
    assert done.returncode == 0, f"the probe itself failed:\n{done.stderr}"
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_every_preview_module_imports_without_the_app_or_the_page():
    result = _probe(FORBIDDEN_IMPORTS, [_dotted(path) for path in list(_files()) + list(_aux_files())])
    assert result["failures"] == {}, (
        "a preview module imports the app's Util or the page (the boundary wave removed both): "
        + json.dumps(result["failures"], indent=2))
    assert result["loaded"] == [], f"forbidden modules ended up in sys.modules: {result['loaded']}"


def test_the_qt_free_modules_import_with_no_qt_toolkit():
    pure = _qt_free_modules()
    assert len(pure) >= 20, f"the Qt-free half of the package shrank to {len(pure)} modules: {pure}"
    result = _probe(tuple(QT_ROOTS) + FORBIDDEN_IMPORTS, pure)
    assert result["failures"] == {}, (
        "a module whose import closure names no Qt toolkit still needs one: " + json.dumps(result["failures"], indent=2))
    assert result["loaded"] == [], f"a Qt toolkit was imported by the pure half: {result['loaded']}"


# -- gate 2: the port contract --------------------------------------------------------------------


def test_page_reads_stay_inside_the_port_or_the_shrink_only_allowlist():
    from src.preview.port import ALLOWED_PAGE_READS

    measured = {_dotted(path): _page_reads(path) for path in _files()}
    measured = {module: fields for module, fields in measured.items() if fields and module != "src.preview.port"}

    problems: list[str] = []
    for module in sorted(set(measured) - set(ALLOWED_PAGE_READS)):
        problems.append(f"{module} reads page fields with getattr and has no allowlist entry: {sorted(measured[module])}")
    for module in sorted(set(ALLOWED_PAGE_READS) - set(measured)):
        problems.append(f"{module} is on the allowlist but reads no page field (stale entry): "
                        f"{sorted(ALLOWED_PAGE_READS[module])}")
    for module in sorted(set(measured) & set(ALLOWED_PAGE_READS)):
        extra = sorted(set(measured[module]) - set(ALLOWED_PAGE_READS[module]))
        stale = sorted(set(ALLOWED_PAGE_READS[module]) - set(measured[module]))
        if extra:
            problems.append(f"{module} reads outside its allowlist entry: {extra}")
        if stale:
            problems.append(f"{module} has stale allowlist entries (the read is gone): {stale}")
    assert problems == [], "the port contract broke:\n" + "\n".join(problems)

    reads = sum(sum(fields.values()) for fields in measured.values())
    fields = len(set().union(*measured.values())) if measured else 0
    assert reads <= GETATTR_READ_BASELINE, f"the getattr surface grew: {reads} reads > {GETATTR_READ_BASELINE}"
    assert fields <= GETATTR_FIELD_BASELINE, f"the getattr surface grew: {fields} fields > {GETATTR_FIELD_BASELINE}"


# -- gate 3: port liveness ------------------------------------------------------------------------


def _port_bound_names(tree: ast.Module) -> set[str]:
    """Every name bound to a `PreviewHostPort(...)`: `port = ...`, `self._port = ...`."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "PreviewHostPort"):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


def _live_port_calls() -> dict[str, int]:
    """Method names called on a port object in `src/` (the port module itself excluded)."""
    live: dict[str, int] = {}
    for path in sorted((ROOT / "src").rglob("*.py")):
        if path == PREVIEW / "port.py":
            continue
        tree = _parse(path)
        bound = _port_bound_names(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func.value
            direct = isinstance(target, ast.Call) and isinstance(target.func, ast.Name) \
                and target.func.id == "PreviewHostPort"
            named = ((isinstance(target, ast.Name) and target.id in bound)
                     or (isinstance(target, ast.Attribute) and target.attr in bound))
            if direct or named:
                live[node.func.attr] = live.get(node.func.attr, 0) + 1
    return live


def _live_page_callbacks() -> set[str]:
    """Page methods the package calls today, through `self._host` or a `host`/`page`/`tab` parameter."""
    live: set[str] = set()
    for path in _files():
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and _is_hostish(node.value):
                if any(isinstance(parent, ast.Call) and parent.func is node for parent in ast.walk(tree)):
                    live.add(node.attr)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                  and len(node.args) >= 2 and _is_hostish(node.args[0])
                  and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
                  and any(isinstance(parent, ast.Call) and parent.func is node for parent in ast.walk(tree))):
                live.add(node.args[1].value)
    return live


def test_every_port_method_has_a_live_caller():
    from src.preview.port import READS, REPORTS, PreviewHostPort

    implemented = {name for name, _ in inspect.getmembers(PreviewHostPort, inspect.isfunction)
                   if not name.startswith("_")}
    assert implemented == set(READS), (
        "a port method is not declared in READS (or a declared one has no body): "
        f"extra={sorted(implemented - set(READS))}, missing={sorted(set(READS) - implemented)}")

    live = _live_port_calls()
    dead = sorted(name for name in READS if not live.get(name))
    assert dead == [], f"PreviewHostPort methods with no caller in src/: {dead}"

    callbacks = _live_page_callbacks()
    dead_callbacks = sorted(name for name in REPORTS if name not in callbacks)
    assert dead_callbacks == [], (
        "PreviewHostPort.REPORTS declares page methods the package no longer calls: " + str(dead_callbacks))


# -- gate 4: the cycle gate -----------------------------------------------------------------------
def test_nothing_under_src_preview_imports_a_tab_module():
    offenders: list[str] = []
    for path in _files():
        for node in ast.walk(_parse(path)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    names = [node.module]
                # `from ...ui.tabs import ProcessTab` names the tab by its symbol, not its module path
                names += [alias.name for alias in node.names]
            for name in names:
                parts = name.split(".")
                tab_module = parts[-1] == "ProcessTab" or "tabs" in parts and "ui" in parts
                if tab_module:
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}: imports {name}")
    assert offenders == [], (
        "a preview module imports the page (function-body imports count - V1/V2 were exactly that):\n"
        + "\n".join(offenders))


def test_modules_that_left_the_package_keep_their_upward_edges_named():
    """A module may leave `src/preview`; its upward imports may not leave the gate.

    The wave moved `render_job` (and the shared-memory helper) out of the package. Those modules still name the app:
    the five imports below are the open edges, listed here with the follow-up that closes them. An unlisted import
    fails, and so does an entry whose import is gone - so the list can only shrink.
    """
    offenders: list[str] = []
    stale: list[str] = []
    for path in _aux_files():
        rel = path.relative_to(ROOT).as_posix()
        allowed = set(ALLOWED_UPWARD_IMPORTS.get(".".join(Path(rel).with_suffix("").parts), set()))
        seen: set[str] = set()
        package = list(Path(rel).with_suffix("").parts)[:-1]
        for node in ast.walk(_parse(path)):
            if not (isinstance(node, ast.ImportFrom) and node.level and node.module):
                continue
            base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
            target = ".".join(base + node.module.split("."))
            if not target.startswith("src.ui"):
                continue
            seen.add(target)
            if target not in allowed:
                offenders.append(f"{rel}:{node.lineno}: imports {target} (not in ALLOWED_UPWARD_IMPORTS)")
        for missing in sorted(allowed - seen):
            stale.append(f"{rel}: allowlisted {missing} is not imported any more")
    assert offenders == [], "an unpinned upward import:\n" + "\n".join(offenders)
    assert stale == [], "a stale allowance (the edge is gone; delete the entry):\n" + "\n".join(stale)


# -- gate 5: the one comparison -------------------------------------------------------------------

#: The ONE module allowed to define the comparison. W3's whole point: a picture's admission is one function's
#: answer (`preview.decision.may_paint`), not four predicates that can disagree for a frame.
DECISION_MODULE = "src.preview.decision"

#: The decision edges still spelled outside that module, each a NAME-only adapter that delegates to it.
#:
#: Shrink-only: an entry whose call no longer exists fails the gate, and a new spelling fails it too. The sink keeps
#: `accepts` for producers with non-paint work (a playhead, a pair) - it asks the same `may_paint` with a name-only
#: picture, it does not decide anything itself. Delete the method and this entry together.
ALLOWED_DECISION_EDGES = {
    "src.preview.sink": frozenset({"accepts"}),
    # The page's frame slot asks the presenter's name-only adapter before running a producer's non-paint side
    # effects (the playhead, the pair); the adapter asks `decision.may_paint`. The page holds no rule of its own.
    "src.ui.tabs.ProcessTab": frozenset({"accepts"}),
}

#: The predicate names the four re-askings used. A definition of either outside the decision module is the
#: regression this gate exists for; `_result_refusal` may not be defined anywhere any more (the pane calls the one
#: function directly).
_FORBIDDEN_DECISION_DEFS = ("may_paint", "_result_refusal")


def _decision_edge_problems(path: Path, source: str) -> list[str]:
    """The definition/call sites of the three old predicates in one module's source.

    A pure `(path, source) -> problems` function so the gate can be shown red on deliberately broken source: a gate
    that cannot fail pins nothing (`CODE_PATTERNS.md` §9).
    """
    dotted = _dotted(path)
    allowed = set(ALLOWED_DECISION_EDGES.get(dotted, set()))
    problems: list[str] = []
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "_result_refusal":
                problems.append(f"{dotted}:{node.lineno}: defines _result_refusal (the pane must ask the one reader)")
            elif node.name in _FORBIDDEN_DECISION_DEFS and dotted != DECISION_MODULE:
                problems.append(f"{dotted}:{node.lineno}: defines {node.name} outside {DECISION_MODULE}")
            elif node.name == "accepts" and node.name not in allowed and dotted != DECISION_MODULE:
                problems.append(f"{dotted}:{node.lineno}: defines accepts outside {DECISION_MODULE} (no rule here)")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "accepts" and node.func.attr not in allowed):
            problems.append(f"{dotted}:{node.lineno}: calls .accepts() outside the one comparison")
    return problems


def test_the_three_old_predicates_live_only_in_the_one_comparison():
    """W3's gate: `may_paint`, `sink.accepts` and `_result_refusal` are not re-defined per module.

    Red before: `_result_refusal` was defined in `widgets/video_preview.py`, `sink.accepts` decided source and epoch,
    and `_active_picture_source` re-ANDed `may_paint` into the name. The use-before-delete proof is the diff itself;
    this gate keeps the deleted spellings from coming back.
    """
    problems: list[str] = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        problems.extend(_decision_edge_problems(path, path.read_text(encoding="utf-8")))
    assert problems == [], "the one comparison was re-spelled:\n" + "\n".join(problems)

    # The shrink-only half: every allowance must still name a live spelling, or it is slack a later change spends.
    stale: list[str] = []
    for module, names in ALLOWED_DECISION_EDGES.items():
        path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
        source = path.read_text(encoding="utf-8") if path.is_file() else ""
        for name in names:
            if f"def {name}(" not in source and f".{name}(" not in source:
                stale.append(f"{module}: {name} is allowlisted but no longer spelled")
    assert stale == [], "a stale allowance (delete the entry):\n" + "\n".join(stale)


def test_the_one_comparison_gate_can_be_shown_red():
    """A gate that cannot fail pins nothing: a second `may_paint`/`_result_refusal`/`accepts` is caught by name."""
    other = ROOT / "src" / "preview" / "_gate_probe.py"
    broken = "def may_paint(triple):\n    return True\n\ndef _result_refusal():\n    return None\n"
    problems = _decision_edge_problems(other, broken)
    assert any("may_paint" in problem for problem in problems), problems
    assert any("_result_refusal" in problem for problem in problems), problems

    call = "def f(sink):\n    return sink.accepts('feed')\n"
    assert any(".accepts()" in problem for problem in _decision_edge_problems(other, call))

    # The allowlisted adapter is the one exception, and only in its own module.
    adapter = ROOT / "src" / "preview" / "sink.py"
    assert _decision_edge_problems(adapter, "def accepts(self, source):\n    return True\n") == []


# -- gate 6: the retired "no presenter" fallback (wave W3b) ---------------------------------------


def test_a_page_with_no_presenter_raises_instead_of_deciding():
    """W3b: `_decide_frame` has no third answer. A page that paints owns an engine; without one it RAISES.

    Red-before: the body answered `None` - "this page has no engine, keep the older gates" - and a hand-built double
    that never built a presenter took that branch silently, so a second rule decided the frame. `NoPresenter` makes
    the missing presenter an error the test sees, instead of a migrated-looking double.
    """
    # The app's compiled Qt resources are absent in a source checkout; the page's import chain names the module but
    # never reads a resource here (the layout tests stub it the same way).
    if "resources_rc" not in sys.modules:
        import types
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from src.preview.host import NoPresenter
    from src.ui.tabs.ProcessTab import ProcessTab

    page = object.__new__(ProcessTab)                     # no `_host`, no `_shadow`: no presenter
    with pytest.raises(NoPresenter):
        page._decide_frame("feed", 0.0)


# -- gate 7: the page doubles (wave W3b) ----------------------------------------------------------

#: The measured `__new__(ProcessTab)` surface after the W3b migration, per test file (50 sites / 31 files).
#:
#: A page double is a page built without its constructor: the test drives the shipped methods but the presenter the
#: page would build in `__init__` is missing - which is exactly the "no presenter" fallback W3b retires. The baseline
#: may only go DOWN. A file above its number fails, a file with a double that is not listed fails (the surface grew),
#: and an entry whose file no longer builds one fails (a stale allowance). Deliberate no-presenter pins (this file's
#: own counter row) are excluded by name, never by a wildcard.
PAGE_DOUBLE_BASELINE: dict[str, int] = {
    "tests/control/test_control_start_refusal.py": 1,
    "tests/deck/test_video_info_pipeline.py": 3,
    #: Wave W4b: the ask's one writer is a use case + bridge pair, so its behavioural gate drives a hand-built page
    #: (`_feed_page`). One double, named here rather than hidden in a helper file.
    "tests/preview/test_preview_ask.py": 1,
    "tests/preview/test_preview_moment.py": 1,
    "tests/preview/test_preview_w4c2_facts.py": 1,
    "tests/preview/test_compare_controller.py": 1,
    "tests/preview/test_compare_source_lag.py": 2,
    "tests/preview/test_parked_moment_production.py": 1,
    "tests/preview/test_pause_answers_requests.py": 1,
    "tests/preview/test_preview_after_start.py": 1,
    "tests/preview/test_preview_contracts.py": 2,
    "tests/preview/test_preview_controls.py": 2,
    "tests/preview/test_preview_decision.py": 1,
    "tests/preview/test_preview_frame_on_demand.py": 1,
    "tests/preview/test_preview_host.py": 1,
    "tests/preview/test_preview_owner.py": 1,
    "tests/preview/test_preview_playhead_held.py": 1,
    "tests/preview/test_preview_state_matrix.py": 1,
    "tests/preview/test_preview_state_tick.py": 1,
    "tests/preview/test_preview_stop_clears_pane.py": 2,
    "tests/preview/test_seek_past_band_shows_unprocessed.py": 3,
    "tests/preview/test_unprocessed_preview.py": 1,
    "tests/queue/test_overwrite_asked_at_add.py": 3,
    "tests/queue/test_queue_pane.py": 2,
    "tests/queue/test_queue_pane_compare.py": 1,
    "tests/queue/test_queue_start_overwrite.py": 1,
    "tests/queue/test_queue_task_state.py": 1,
    "tests/queue/test_run_card_lifecycle.py": 3,
    "tests/seek/test_preview_seek_held.py": 1,
    "tests/seek/test_seek_ceiling.py": 2,
    "tests/settings/test_general_settings_info.py": 1,
    "tests/settings/test_process_readouts_language.py": 1,
    "tests/telemetry/test_log_live_status.py": 4,
    "tests/video/test_display_wiring.py": 3,
}

#: This file builds a bare page to pin the fallback's counter (and, after the deletion, its raise): that is the pin of
#: the gate, not a harness double, so it stays out of the ratchet.
_PAGE_DOUBLE_GATE_FILE = "tests/contracts/test_preview_boundary.py"

TESTS = ROOT / "tests"


def _page_double_sites(path: Path) -> list[int]:
    """The line numbers of every `__new__(ProcessTab)` spelling in one file.

    Three spellings name the same thing - `object.__new__(ProcessTab)`, `ProcessTab.__new__(...)` (a subclass call that
    still skips `__init__`) and the bare `__new__(ProcessTab)` - and a gate that only knew the first would miss a
    second way back in.
    """
    found: list[int] = []
    for node in ast.walk(_parse(path)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        named = False
        if isinstance(func, ast.Attribute) and func.attr == "__new__":
            value = func.value
            named = (isinstance(value, ast.Name) and value.id == "ProcessTab") or any(
                isinstance(arg, ast.Name) and arg.id == "ProcessTab" for arg in node.args)
        elif isinstance(func, ast.Name) and func.id == "__new__":
            named = any(isinstance(arg, ast.Name) and arg.id == "ProcessTab" for arg in node.args)
        if named:
            found.append(node.lineno)
    return found


def _page_double_counts(root: Path | None = None) -> dict[str, int]:
    """`{repo-relative test file: page-double count}` over `tests/`, the gate's own file excluded."""
    base = TESTS if root is None else root
    counts: dict[str, int] = {}
    for path in sorted(base.rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if relative == _PAGE_DOUBLE_GATE_FILE:
            continue
        sites = _page_double_sites(path)
        if sites:
            counts[relative] = len(sites)
    return counts


def _page_double_problems(measured: dict[str, int], baseline: dict[str, int]) -> list[str]:
    """The shrink-only verdict, as a pure function so the gate can be shown red on a synthetic probe."""
    problems: list[str] = []
    for name in sorted(set(measured) - set(baseline)):
        problems.append(f"{name}: {measured[name]} page double(s) not in the baseline (the surface grew)")
    for name in sorted(set(measured) & set(baseline)):
        if measured[name] > baseline[name]:
            problems.append(f"{name}: {measured[name]} page double(s) > baseline {baseline[name]}")
    for name in sorted(set(baseline) - set(measured)):
        problems.append(f"{name}: baseline entry has no page double any more (delete it)")
    return problems


def test_the_page_double_surface_only_shrinks():
    """W3b's ratchet: a new page double fails, a file above its number fails, a stale entry fails."""
    measured = _page_double_counts()
    problems = _page_double_problems(measured, PAGE_DOUBLE_BASELINE)
    assert problems == [], "the page-double surface moved:\n" + "\n".join(problems)
    assert sum(measured.values()) <= sum(PAGE_DOUBLE_BASELINE.values()), "the baseline may only go down"


def test_the_page_double_ratchet_can_be_shown_red():
    """A ratchet that cannot fail pins nothing: a probe file with one page double is caught by name."""
    probe = TESTS / "contracts" / "_probe_page_double.py"
    probe.write_text("class ProcessTab:\n    pass\n\npage = object.__new__(ProcessTab)\n", encoding="utf-8")
    try:
        measured = _page_double_counts()
        problems = _page_double_problems(measured, PAGE_DOUBLE_BASELINE)
        assert any("_probe_page_double.py" in problem for problem in problems), problems
    finally:
        probe.unlink(missing_ok=True)


# -- gate 8: one owner for the verbs (wave W3.5) ---------------------------------------------------

#: The ONE module allowed to answer "may this verb run in this state?".
VERB_GATE_MODULE = "src.preview.verbs"

#: The modules the seven sites live in, and the spelling each uses to reach the predicate. A site that stops importing
#: it (or grows a second gate) has left the wave, and the `setEnabled`/`emit`/`dispatch` checks below say where.
VERB_GATE_SITES: dict[str, tuple[str, ...]] = {
    "src.preview.actions": ("can_run(",),
    "src.preview.widgets.controls": ("can_run(",),
    "src.preview.widgets.timeline": ("can_run(",),
    "src.ui.capture.capture_server": ("can_run(", "verdict("),
}

#: The two private predicates the catalog used to carry. Their names are the regression: a gate spelled `_picture` or
#: `_timeline` is the second rule this wave removes.
_OLD_GATE_DEFS = ("_picture", "_timeline")

#: The two implementations whose `setEnabled` calls ARE the widget gate (the bar's members and the scrubber), plus
#: their old-path compatibility shims so a shim cannot grow a second gate. A third module that disables a preview
#: control by reading the state directly would be a site outside the table.
_SETENABLED_MODULES = (
    "src.preview.widgets.controls",
    "src.preview.widgets.timeline",
    "src.preview.controls",
    "src.preview.timeline",
)
#: The controls implementation and its old-path compatibility shim: only `_emit_verb` may emit a command.
_CONTROL_EMIT_MODULES = ("src.preview.widgets.controls", "src.preview.controls")


def _enclosing_function(tree: ast.Module, line: int) -> str | None:
    """The innermost function definition around `line`, for "this call must live in that handler" checks."""
    spans = [(node.end_lineno - node.lineno, node.name) for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= line <= node.end_lineno]
    return min(spans)[1] if spans else None


def _verb_gate_problems(dotted: str, source: str) -> list[str]:
    """The gate's whole verdict on one module's source, as a pure function so it can be shown red on a probe.

    Four spellings fail: a second definition of the predicate or of an old gate name; a `setEnabled` whose argument is
    not the predicate's answer; a command emitted outside `PreviewControls._emit_verb`; and a `SET_MODE` dispatched
    outside the control channel's `preview_mode_report`.
    """
    tree = ast.parse(source, filename=dotted)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name in _OLD_GATE_DEFS:
            problems.append(f"{dotted}:{node.lineno}: defines {node.name} - the gate is {VERB_GATE_MODULE}.can_run")
        elif node.name in ("can_run", "output_missing") and dotted != VERB_GATE_MODULE:
            problems.append(f"{dotted}:{node.lineno}: defines {node.name} outside {VERB_GATE_MODULE}")
    if dotted == "src.preview.actions" and "enabled_when" in source:
        problems.append(f"{dotted}: carries an enabled_when predicate; enablement is verbs.can_run")
    if dotted in _SETENABLED_MODULES:
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "setEnabled"):
                continue
            argument = ast.get_source_segment(source, node.args[0]) if node.args else ""
            if "enabled_for(" not in argument and "can_run(" not in argument:
                problems.append(f"{dotted}:{node.lineno}: setEnabled({argument}) spells its own gate")
    if dotted in _CONTROL_EMIT_MODULES:
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "emit"
                    and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "commandRequested"):
                if _enclosing_function(tree, node.lineno) != "_emit_verb":
                    problems.append(f"{dotted}:{node.lineno}: emits a command outside _emit_verb")
    if dotted == "src.ui.capture.capture_server":
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "dispatch"):
                continue
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Attribute) and first.attr == "SET_MODE":
                if _enclosing_function(tree, node.lineno) != "preview_mode_report":
                    problems.append(f"{dotted}:{node.lineno}: dispatches SET_MODE outside preview_mode_report")
        if "def preview_mode_report(" not in source:
            problems.append(f"{dotted}: the mode verb has no predicate report")
        elif not any(marker in source for marker in ("verdict(", "can_run(")):
            problems.append(f"{dotted}: preview_mode_report does not ask the predicate")
    return problems


def test_no_module_spells_its_own_verb_gate():
    """W3.5's gate: the seven sites ask `verbs.can_run`; none reads `PreviewState` for a gate of its own.

    Scanned over every module under `src/`, not only the seven: a new site must inherit the rule, and the only way to
    fail this is to spell a second gate.
    """
    problems: list[str] = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        problems.extend(_verb_gate_problems(_dotted(path), path.read_text(encoding="utf-8")))
    assert problems == [], "a verb gate was spelled outside verbs.can_run:\n" + "\n".join(problems)

    missing: list[str] = []
    for dotted, markers in VERB_GATE_SITES.items():
        source = ROOT.joinpath(*dotted.split(".")).with_suffix(".py").read_text(encoding="utf-8")
        if "verbs" not in source or not any(marker in source for marker in markers):
            missing.append(f"{dotted}: does not reach {VERB_GATE_MODULE} ({markers})")
    assert missing == [], "a site stopped asking the one predicate:\n" + "\n".join(missing)


def test_the_verb_gate_can_be_shown_red():
    """A gate that cannot fail pins nothing: each forbidden spelling is caught on a synthetic probe."""
    other = "src.preview._verb_gate_probe"
    assert _verb_gate_problems(other, "def _picture(state):\n    return state.has_picture()\n")
    assert _verb_gate_problems(other, "def _timeline(state):\n    return True\n")
    assert _verb_gate_problems(other, "def can_run(verb, state):\n    return True\n")
    assert _verb_gate_problems(other, "def output_missing(state):\n    return False\n")
    assert _verb_gate_problems(
        "src.preview.actions", "spec = ActionSpec(id='x', enabled_when=_picture)\n")
    assert _verb_gate_problems(
        "src.preview.widgets.timeline", "def set_state(self, state):\n    self.setEnabled(state.has_picture())\n")
    assert _verb_gate_problems(
        "src.preview.widgets.controls", "def shortcut(self):\n    self.commandRequested.emit(command, None)\n")
    assert _verb_gate_problems(
        "src.preview.controls", "def shortcut(self):\n    self.commandRequested.emit(command, None)\n")
    assert _verb_gate_problems(
        "src.preview.timeline", "def set_state(self, state):\n    self.setEnabled(state.has_picture())\n")
    assert _verb_gate_problems(
        "src.ui.capture.capture_server",
        "def set_view_mode(self):\n    controller.dispatch(PreviewCommand.SET_MODE, 'sbs')\n")

    # The allowed spelling is the one the tree uses.
    assert _verb_gate_problems(
        "src.preview.widgets.timeline",
        "def set_state(self, state):\n    self.setEnabled(can_run(PreviewCommand.SEEK_TO, state))\n") == []
    assert _verb_gate_problems(
        "src.preview.widgets.controls",
        "def _emit_verb(self, command, value=None):\n    self.commandRequested.emit(command, value)\n") == []


# -- the seam gate 1 is built on: the package's logging -----------------------------------------------------------------


def test_the_logging_seam_takes_an_injected_sink_and_honours_the_gate():
    """`preview/diagnostics.py`: the page injects the sink, and the level gate is asked before a line is written."""
    from src.preview import diagnostics

    lines: list[tuple[str, str]] = []
    try:
        diagnostics.install(sink=lambda message, level="info": lines.append((message, level)),
                            level_enabled=lambda level: level != "debug")
        diagnostics.log("the pane is standing", "info")
        diagnostics.log("per-frame detail", "debug")
        assert lines == [("the pane is standing", "info")], (
            "the seam wrote a gated line, or dropped an enabled one: " + repr(lines))
        assert diagnostics.debug_enabled() is False
    finally:
        diagnostics.install(sink=None, level_enabled=None)


# -- gate 9: the four decisions the page keeps (wave W4c3) ---------------------------------------
#
# The plan's W4 tail records B.9, B.12, B.13 and B.14 as deliberately page-owned. This gate keeps the record from
# silently migrating: the engine's state may not grow a field/event for a view fact, `dispatch` may not re-derive the
# phase, the compare's source half may not move behind the sink, and every cited subject must still exist.

#: The record's marker in `REPORT.md`. The marker is pinned, not just the prose: a section without it is a section a
#: reader (and this gate) cannot find.
OWNED_RECORD_MARKER = "<!-- wave-w4c3-owned -->"

#: One row per deliberately page-owned decision: the symbols the row's claim rests on. A rename or a deletion makes the
#: row stale - it must be re-read, not left green (the same "an entry whose read is gone fails" rule the other gates
#: use). The strings are `"<module>:<Class>.<member>"` or `"<module>:<function>"`.
PAGE_OWNED_RECORDS: dict[str, tuple[str, ...]] = {
    # B.9 - losing the queue selection hands the pane back and seeks the restored painter itself.
    "B.9": (
        "src.preview.queue_pane:QueuePaneController.release_pane",
        "src.preview.queue_pane:QueuePaneController.repaint_render_owner",
        "src.preview.queue_pane:QueuePaneController._remembered_position",
    ),
    # B.12 - zoom and the view mode are view facts the pane reads; no admission asks them.
    "B.12": (
        "src.preview.controller:PreviewController._on_set_mode",
        "src.preview.controller:PreviewController._on_zoom_in",
        "src.preview.state:PreviewState.mode",
        "src.preview.state:PreviewState.zoom",
        "src.preview.state:PreviewState.zoom_fit",
    ),
    # B.13 - the keyboard/gamepad input is the page's, but its gate is the engine's phase.
    "B.13": (
        "src.preview.controller:PreviewController.dispatch",
        "src.preview.controller:PreviewController._resolve_phase",
        "src.preview.controller:PreviewController._derived_phase",
        "src.preview.engine:phase_of",
        "src.ui.tabs.ProcessTab:ProcessTab._engine_phase",
    ),
    # B.14 - the compare mode switch/hold; its source half is the pane's own `set_source`, not the sink.
    "B.14": (
        "src.preview.controller:PreviewController._on_compare_down",
        "src.preview.controller:PreviewController._on_compare_up",
        "src.preview.state:PreviewState.compare",
        "src.preview.use_cases.present:sync_compare_source",
        "src.preview.use_cases.present:paint_publication_pair",
    ),
}

#: The modules that may hand the compare's SOURCE half to the pane's own `set_source`, and nothing else.
#:
#: `present` is the one presentation path: the pane's own moment -> the register's bounded answer -> the pane's
#: `set_source`. `transport` only asks whether the pane has the register API before routing presentation through
#: `present`. The page's surface port clears the source half when a compare is released. None of these writes goes
#: through `PreviewSink`, which paints the RESULT half; a source snapshot is the pane's, so it has no engine field or
#: event (B.14). Shrink-only: a stale entry fails, and so does a new module that spells the API.
ALLOWED_SOURCE_HALF_EDGES: dict[str, frozenset[str]] = {
    "src.preview.use_cases.present": frozenset({"set_source"}),
    "src.preview.use_cases.transport": frozenset({"set_source"}),
    "src.ui.tabs.ProcessTab": frozenset({"set_source"}),
}

#: The pane API whose spelling defines "the compare's source half reaches the pane".
_SOURCE_HALF_API = "set_source"

#: The engine-state words a page-owned view fact would use. The hand-back moment is the one that needs two words: the
#: engine legitimately owns `moment` (the picture's) and `covered` (the source a tab switch restores), so a hand-back
#: moment is only the COMBINATION - a hand-back verb plus a content-time noun.
_ENGINE_HANDBACK_VERBS = ("handback", "handoff", "return", "restore", "leave", "depart", "covered")
_ENGINE_TIME_NOUNS = ("moment", "seek", "target", "position", "time")


def _class_def(tree: ast.Module, name: str) -> ast.ClassDef | None:
    return next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name), None)


def _method(cls: ast.ClassDef | None, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if cls is None:
        return None
    return next((node for node in cls.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name), None)


def _module_has_symbol(tree: ast.Module, symbol: str) -> bool:
    """Whether a module defines `<function>`, `<Class>` or `<Class>.<method|field>`."""
    class_name, _, member = symbol.partition(".")
    if not member:
        return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == class_name
                   for node in tree.body)
    cls = _class_def(tree, class_name)
    if cls is None:
        return False
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == member:
            return True
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == member:
            return True
        if isinstance(item, ast.Assign) and any(isinstance(target, ast.Name) and target.id == member
                                                for target in item.targets):
            return True
    return False


def _record_problems(records: dict[str, tuple[str, ...]], sources: dict[str, str]) -> list[str]:
    """The rot guard: every subject a row cites must still be a symbol in the module it names.

    A pure function over sources so the gate can be shown red on a synthetic module (a deleted hand-back, a renamed
    dispatch).
    """
    problems: list[str] = []
    for record, subjects in records.items():
        for subject in subjects:
            module, _, symbol = subject.partition(":")
            source = sources.get(module)
            if source is None:
                problems.append(f"{record}: {module} is not in the tree (the record is stale)")
                continue
            if not _module_has_symbol(ast.parse(source, filename=module), symbol):
                problems.append(f"{record}: {module}:{symbol} is gone - re-read the record, do not leave it green")
    return problems


def _engine_foreign_reason(name: str) -> str:
    """Why a class/field name is a page-owned view fact, or `""` when it is the engine's own vocabulary.

    The names checked are: `zoom`; a view mode (`mode`/`view_mode`/`*_mode`); the compare hold; and a hand-back moment
    (a hand-back verb plus `moment`/`seek`/`target`/`position`/`time`). `moment`, `covered` and `playback` alone are
    legitimate engine words and deliberately do not match.
    """
    flat = name.lower().replace("_", "").replace("-", "")
    if "zoom" in flat:
        return "zoom"
    if flat == "mode" or flat.endswith("mode"):
        return "a view mode"
    if "compare" in flat:
        return "the compare hold"
    if any(verb in flat for verb in _ENGINE_HANDBACK_VERBS) and any(noun in flat for noun in _ENGINE_TIME_NOUNS):
        return "a hand-back moment"
    return ""


def _engine_foreign_problems(source: str) -> list[str]:
    """Every field or event name in `engine.py` that carries a page-owned view fact.

    Parsed from the dataclasses themselves, not a hand-written list: a new event is scanned the day it is added.
    """
    tree = ast.parse(source, filename="engine.py")
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        reason = _engine_foreign_reason(node.name)
        if reason:
            problems.append(f"engine.py:{node.lineno}: class {node.name} carries {reason}")
        for item in node.body:
            names: list[str] = []
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                names = [item.target.id]
            elif isinstance(item, ast.Assign):
                names = [target.id for target in item.targets if isinstance(target, ast.Name)]
            for name in names:
                reason = _engine_foreign_reason(name)
                if reason:
                    problems.append(f"engine.py:{item.lineno}: {node.name}.{name} carries {reason}")
    return problems


def _contains(root: ast.AST, target: ast.AST) -> bool:
    return any(node is target for node in ast.walk(root))


def _names_phase_literal(test: ast.AST) -> bool:
    return any((isinstance(node, ast.Name) and node.id in {"IDLE", "CLOSED"})
               or (isinstance(node, ast.Attribute) and node.attr in {"IDLE", "CLOSED"})
               for node in ast.walk(test))


def _phase_chain_problems(source: str) -> list[str]:
    """The phase chain a dispatch gate rests on: stored answer in, engine rule underneath.

    `dispatch` must read the state's stored phase (the answer `observe` received) and must not derive one itself.
    W4c1 left `_derived_phase` as the same `engine.phase_of` function for command re-emits, so a grep for `phase_of`
    would pass a `dispatch` that re-derived: this checks what `dispatch` itself asks.
    """
    tree = ast.parse(source, filename="controller.py")
    problems: list[str] = []
    cls = _class_def(tree, "PreviewController")
    if cls is None:
        return ["PreviewController is gone - the page-owned phase gate has no subject"]

    dispatch = _method(cls, "dispatch")
    if dispatch is None:
        problems.append("dispatch is gone - the page-owned input gate has no subject")
    else:
        derived = [call for call in ast.walk(dispatch)
                   if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                   and call.func.attr in {"_derived_phase", "phase_of"}]
        if derived:
            problems.append("dispatch derives the phase itself instead of reading the engine's answer")
        phase_reads = [node for node in ast.walk(dispatch)
                       if isinstance(node, ast.Attribute) and node.attr == "phase"]
        if not phase_reads:
            problems.append("dispatch reads no stored phase (the gate is no longer the engine's answer)")
        elif not any(isinstance(node, ast.If) and _names_phase_literal(node.test)
                     and any(_contains(node.test, read) for read in phase_reads)
                     for node in ast.walk(dispatch)):
            problems.append("dispatch's phase gate is not a read of the stored phase")

    observe = _method(cls, "observe")
    stores = observe is not None and any(
        isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr == "_resolve_phase" and any(isinstance(arg, ast.Name) and arg.id == "phase"
                                                       for arg in call.args)
        for call in ast.walk(observe))
    if not stores:
        problems.append("observe no longer stores the caller's (engine) phase through _resolve_phase")

    resolve = _method(cls, "_resolve_phase")
    precedence = False
    if resolve is not None:
        for node in ast.walk(resolve):
            if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name) and node.test.left.id == "phase"
                    and any(isinstance(op, ast.IsNot) for op in node.test.ops)):
                continue
            if any(isinstance(item, ast.Return) and isinstance(item.value, ast.Name) and item.value.id == "phase"
                   for item in node.body):
                precedence = True
    if not precedence:
        problems.append("_resolve_phase no longer prefers the caller's (engine) phase over its own derivation")

    derived_fn = _method(cls, "_derived_phase")
    calls_engine = derived_fn is not None and any(
        isinstance(call, ast.Call) and ((isinstance(call.func, ast.Name) and call.func.id == "phase_of")
                                        or (isinstance(call.func, ast.Attribute) and call.func.attr == "phase_of"))
        for call in ast.walk(derived_fn))
    if not calls_engine:
        problems.append("_derived_phase no longer applies engine.phase_of")

    imports_engine = any(isinstance(node, ast.ImportFrom) and node.module == "engine"
                         and any(alias.name == "phase_of" for alias in node.names)
                         for node in ast.walk(tree))
    if not imports_engine:
        problems.append("controller no longer imports phase_of from engine")
    return problems


def _page_phase_wiring_problems(source: str) -> list[str]:
    """The page's state push must hand `observe` the ENGINE's phase, not `None` (which would re-derive locally)."""
    tree = ast.parse(source, filename="ProcessTab.py")
    push = _method(_class_def(tree, "ProcessTab"), "_push_preview_state")
    if push is None:
        return ["ProcessTab._push_preview_state is gone - the state push has no subject"]
    for call in ast.walk(push):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "observe"):
            continue
        for keyword in call.keywords:
            value = keyword.value
            if (keyword.arg == "phase" and isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "_engine_phase"):
                return []
    return ["the page's state push no longer passes the engine's phase (`phase=self._engine_phase()`) to observe"]


def _source_half_spellings(source: str) -> set[str]:
    """The pane source APIs one module spells: a direct `.set_source(...)` or a `getattr(pane, "set_source", ...)`."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == _SOURCE_HALF_API:
            found.add(func.attr)
        elif (isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2
              and isinstance(node.args[1], ast.Constant) and node.args[1].value == _SOURCE_HALF_API):
            found.add(node.args[1].value)
    return found


def _source_half_problems(sources: dict[str, str], allowed: dict[str, frozenset[str]]) -> list[str]:
    """The compare's source half may reach the pane only from the named modules, never through `PreviewSink`.

    Shrink-only: a module outside the allowance that spells the API fails, and an allowance whose spelling is gone
    fails too (the edge moved or died; delete the entry).
    """
    problems: list[str] = []
    for module, source in sorted(sources.items()):
        spelled = _source_half_spellings(source)
        permitted = set(allowed.get(module, frozenset()))
        extra = sorted(spelled - permitted)
        if extra:
            problems.append(f"{module}: hands the compare source half to the pane outside the named allowance "
                            f"({extra}); the sink paints the result half only")
        stale = sorted(permitted - spelled)
        if stale:
            problems.append(f"{module}: allowlisted {stale} is no longer spelled (delete the entry)")
    for module in sorted(set(allowed) - set(sources)):
        problems.append(f"{module}: is allowlisted but is not in the scanned tree (stale entry)")
    return problems


def _record_sources(records: dict[str, tuple[str, ...]]) -> dict[str, str]:
    modules = {subject.partition(":")[0] for subjects in records.values() for subject in subjects}
    return {module: ROOT.joinpath(*module.split(".")).with_suffix(".py").read_text(encoding="utf-8")
            for module in sorted(modules)}


def test_the_page_owned_records_are_written_down_with_their_marker():
    """B.9/B.12/B.13/B.14 are a RECORD: the marker and every row must be on the page a reader opens."""
    text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    assert text.count(OWNED_RECORD_MARKER) == 1, (
        f"REPORT.md must carry exactly one {OWNED_RECORD_MARKER} marker (found {text.count(OWNED_RECORD_MARKER)})")
    section = text.split(OWNED_RECORD_MARKER, 1)[1].split("\n## ", 1)[0]
    missing = [record for record in PAGE_OWNED_RECORDS if f"`{record}`" not in section]
    assert missing == [], f"a page-owned row is missing from the marked section: {missing}"
    for header in ("the fact", "where it lives today", "why it stays page-owned", "what would have to change"):
        assert header in section, f"the record table has no '{header}' column"


def test_every_page_owned_record_still_names_a_live_subject():
    """The rot guard: a renamed `leave`/`dispatch`/`sync_compare_source` makes its row stale, not green."""
    problems = _record_problems(PAGE_OWNED_RECORDS, _record_sources(PAGE_OWNED_RECORDS))
    assert problems == [], "a page-owned record points at a symbol that moved:\n" + "\n".join(problems)


def test_the_record_rot_guard_can_be_shown_red():
    """A rot guard that cannot fail pins nothing: a module without the cited hand-back is caught by name."""
    gone = {"src.preview.queue_pane": "class QueuePaneController:\n    def enter(self):\n        pass\n"}
    problems = _record_problems({"B.9": PAGE_OWNED_RECORDS["B.9"]}, gone)
    assert any("B.9" in problem and "leave" in problem for problem in problems), problems
    assert any("repaint_render_owner" in problem for problem in problems), problems


def test_the_engine_state_carries_no_page_owned_view_fact():
    """B.9/B.12/B.14: no engine dataclass field or event name carries a view fact the page owns."""
    problems = _engine_foreign_problems((PREVIEW / "engine.py").read_text(encoding="utf-8"))
    assert problems == [], "a page-owned view fact moved onto the engine's state:\n" + "\n".join(problems)


def test_the_engine_state_gate_can_be_shown_red():
    """The names checked are named: zoom, a view mode, the compare hold, and a hand-back moment."""
    probe = """
from dataclasses import dataclass

@dataclass
class EngineState:
    zoom: float = 1.0

@dataclass
class SetMode:
    mode: str = "single"

@dataclass
class CompareHeld:
    pass

@dataclass
class QueueLeaveMoment:
    moment: float | None = None
"""
    problems = _engine_foreign_problems(probe)
    for expected in ("zoom", "view mode", "compare", "hand-back moment"):
        assert any(expected in problem for problem in problems), (expected, problems)

    # The engine's own words stay legal: `moment` alone, `covered` alone, and the playback concepts.
    legal = "class EngineState:\n    moment: float | None = None\n    covered: str = 'none'\n"
    assert _engine_foreign_problems(legal) == []


def test_dispatch_reads_the_engines_phase_not_a_local_derivation():
    """B.13: the page owns the key, but `dispatch` asks the stored phase the engine answered."""
    problems = _phase_chain_problems((PREVIEW / "controller.py").read_text(encoding="utf-8"))
    problems += _page_phase_wiring_problems(
        (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8"))
    assert problems == [], "the dispatch phase gate left the engine's answer:\n" + "\n".join(problems)


def test_the_dispatch_phase_gate_can_be_shown_red():
    """W4c1 left `_derived_phase` as the same function, so the red probe is a dispatch that calls it itself."""
    probe = """
from .engine import phase_of

class PreviewController:
    def observe(self, *, phase=None):
        self._state = self._state.with_(phase=self._resolve_phase(phase))

    def dispatch(self, command):
        if self._derived_phase() in (PreviewPhase.IDLE, PreviewPhase.CLOSED):
            return

    def _resolve_phase(self, phase):
        return self._derived_phase()

    def _derived_phase(self):
        return phase_of()
"""
    problems = _phase_chain_problems(probe)
    assert any("dispatch derives the phase" in problem for problem in problems), problems
    assert any("_resolve_phase" in problem for problem in problems), problems

    bad_page = ("class ProcessTab:\n"
                "    def _push_preview_state(self):\n"
                "        controller.observe(phase=None)\n")
    assert _page_phase_wiring_problems(bad_page), "a page that stops passing the engine's phase must be caught"

    good = """
from .engine import phase_of

class PreviewController:
    def observe(self, *, phase=None):
        self._state = self._state.with_(phase=self._resolve_phase(phase))

    def dispatch(self, command):
        state = self._state
        if state.phase in (PreviewPhase.IDLE, PreviewPhase.CLOSED):
            return

    def _resolve_phase(self, phase):
        if phase is not None:
            return phase
        return self._derived_phase()

    def _derived_phase(self):
        return phase_of()
"""
    assert _phase_chain_problems(good) == []


def test_the_compare_source_half_reaches_the_pane_without_the_sink():
    """B.14: `present` hands the source half to the pane's `set_source`; the sink paints only the result."""
    sources = {_dotted(path): path.read_text(encoding="utf-8") for path in _files()}
    sources["src.ui.tabs.ProcessTab"] = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    problems = _source_half_problems(sources, ALLOWED_SOURCE_HALF_EDGES)
    assert problems == [], "the compare source half moved off the pane:\n" + "\n".join(problems)
    assert _source_half_spellings(sources["src.preview.sink"]) == set(), (
        "PreviewSink now spells the pane's source API: the compare's source half moved behind the sink")


def test_the_compare_source_allowance_can_be_shown_red():
    """A new spelling outside the allowance fails, and so does a stale entry (the edge is gone)."""
    present = "def f(pane):\n    pane.set_source(snapshot)\n"
    sink = "def f(pane):\n    pane.set_source(None)\n"
    allowed = {"src.preview.use_cases.present": frozenset({_SOURCE_HALF_API})}
    problems = _source_half_problems({"src.preview.use_cases.present": present, "src.preview.sink": sink}, allowed)
    assert any("src.preview.sink" in problem for problem in problems), problems

    stale = _source_half_problems({"src.preview.use_cases.present": "pass\n"}, allowed)
    assert any("no longer spelled" in problem for problem in stale), stale


# -- gate 10: the engine's transition cover (wave W5a) --------------------------------------------

#: The wave's measurement marker in `REPORT.md`. The marker is pinned, not only the prose: a section without it is a
#: section a reader (and the gate below) cannot find.
COVER_RECORD_MARKER = "<!-- wave-w5a-cover -->"


def test_the_cover_measurement_is_written_down_with_its_marker():
    """W5a's spec: the row -> branch map is on the page, under one marker, with its two readings named."""
    text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    assert text.count(COVER_RECORD_MARKER) == 1, (
        f"REPORT.md must carry exactly one {COVER_RECORD_MARKER} marker (found {text.count(COVER_RECORD_MARKER)})")
    section = text.split(COVER_RECORD_MARKER, 1)[1].split("\n## ", 1)[0]
    for header in ("### The measurement: which row reaches which branch",
                   "### The recon's eleven, re-verified on this tree"):
        assert header in section, f"the cover section has no '{header}' reading"
    assert "have no row" in section, "the measurement does not name the branches it leaves uncovered"

#: The functions of `engine.py` the row cover does NOT measure, each with its reason. Shrink-only: an entry whose
#: function is gone, or has no branch to cover, fails - a silent exemption is the same failure as a missing row.
NOT_A_TRANSITION: dict[str, str] = {
    "phase_of": (
        "rule 9 as a READING over Progressed's numbers, not an event transition: no table row reaches it from step(). "
        "Its four branches are pinned by tests/preview/test_preview_phase.py, which also asserts BUFFERING is returned "
        "in exactly one place."),
    "EngineState.reachable": (
        "a reading of the clip's numbers (reach, else the produced edge, else a source preview's length), not an event "
        "transition; pinned by tests/preview/test_preview_w4c2_facts.py (the reach rows) and by the phase edge rows."),
    "plate_of": (
        "rule 10 as a READING over the state's own facts, not an event transition: no table row reaches it from "
        "step(). Its four branches are pinned by tests/preview/test_unprocessed_preview.py - the unproduced moment, "
        "the empty pane over an unfinished output, a healthy source preview, and a FAILED one (the exemption that "
        "must not swallow the plate)."),
    "EngineState.pictured": (
        "the page's `showable` report, else has_picture/source - the phase's input, not a transition; pinned through "
        "tests/preview/test_preview_phase.py's IDLE/READY rows."),
}


#: The cover gate as pure helpers: the AST side finds the branch entries, the trace side records what the rows
#: execute, and the verdict is their difference - a function of the two, so it can be shown red on synthetic source.


def _engine_functions(source: str) -> dict[str, ast.AST]:
    """Every module-level function and class method of `engine.py`, keyed `name` / `Class.name`."""
    found: dict[str, ast.AST] = {}
    for node in ast.parse(source, filename="engine.py").body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found[f"{node.name}.{item.name}"] = item
    return found


def _engine_rule_functions(source: str) -> dict[str, ast.AST]:
    """The functions the cover is measured over: every one but the named readings.

    Derived from the tree, not listed: a new rule function (or a new method) is in scope the day it is added, and the
    only way to leave is `NOT_A_TRANSITION` with a reason.
    """
    return {name: node for name, node in _engine_functions(source).items() if name not in NOT_A_TRANSITION}


def _branch_entries(function: ast.AST) -> dict[int, str]:
    """`{line: what it is}` for every branch ENTRY of one function: the first line of each `if` body and `else` body.

    `elif` is the `else` of the `if` above it, so it appears as its own line. A branch that is reachable by no table
    row is a body line that never executes; the test line itself always executes when its caller runs, which is why
    the entries are the bodies and not the tests.
    """
    entries: dict[int, str] = {}
    for node in ast.walk(function):
        if not isinstance(node, ast.If):
            continue
        entries[node.body[0].lineno] = f"the body of `if` at {node.lineno}"
        if node.orelse:
            entries[node.orelse[0].lineno] = f"the `else` of `if` at {node.lineno}"
    return entries


def _exemption_problems(source: str) -> list[str]:
    """The shrink-only half of the exemption map: no reason, no such function, or no branch to exempt is stale."""
    everything = _engine_functions(source)
    problems: list[str] = []
    for name, reason in sorted(NOT_A_TRANSITION.items()):
        if not reason.strip():
            problems.append(f"{name}: is exempt from the row cover with no reason")
        if name not in everything:
            problems.append(f"{name}: is exempt from the row cover but is not a function in engine.py (stale entry)")
        elif not _branch_entries(everything[name]):
            problems.append(f"{name}: is exempt from the row cover but has no branch to exempt (stale entry)")
    return problems


def _cover_problems(source: str, reached: set[int]) -> list[str]:
    """The cover verdict: every branch entry of every rule function must be in `reached`."""
    lines = source.splitlines()
    problems: list[str] = []
    for name, function in sorted(_engine_rule_functions(source).items()):
        for line, what in sorted(_branch_entries(function).items()):
            if line in reached:
                continue
            text = lines[line - 1].strip() if line <= len(lines) else ""
            problems.append(f"engine.py:{line}: {name} - {what} is reached by no table row: {text[:96]}")
    return problems


def _table_reached_lines() -> set[int]:
    """The engine lines the transition table executes, recorded with the stdlib tracer (no coverage plugin)."""
    import sys

    from src.preview.engine import step
    from tests.preview.test_preview_engine import TABLE

    engine_file = str((PREVIEW / "engine.py").resolve())
    reached: set[int] = set()

    def local(frame, event, arg):
        if event == "line" and frame.f_code.co_filename == engine_file:
            reached.add(frame.f_lineno)
        return local

    previous = sys.gettrace()
    sys.settrace(local)
    try:
        for _, state, event, _, _, _ in TABLE:
            step(state, event)
    finally:
        sys.settrace(previous)
    assert reached, "the tracer recorded no engine line: the table never ran the engine (a path or import change)"
    return reached


def test_every_branch_of_the_engine_rules_is_reached_by_a_table_row():
    """W5a's gate: the table is a cover, not a sample. A new branch in a rule function without a row fails the build.

    The mechanism is stdlib only: an AST walk names the branch entries, `sys.settrace` records what the table executes
    (with `_table_reached_lines`), and the difference must be empty. The repo has no coverage plugin and gains none.
    """
    source = (PREVIEW / "engine.py").read_text(encoding="utf-8")
    problems = _exemption_problems(source) + _cover_problems(source, _table_reached_lines())
    assert problems == [], (
        "a branch of the engine's rules is reached by no row of tests/preview/test_preview_engine.py's TABLE "
        "(add a row, or name it in NOT_A_TRANSITION with the reason it cannot be reached):\n" + "\n".join(problems))


def test_the_engine_cover_gate_can_be_shown_red():
    """A cover gate that cannot fail pins nothing: an unreached branch is caught by line, and a stale exemption too."""
    probe = '''
def _rule(state, event):
    if event.served:
        return state, ()
    return state, ()


def phase_of(*, pictured):
    if not pictured:
        return "idle"
    return "playing"
'''
    problems = _cover_problems(probe, {3})
    assert any("engine.py:4" in problem and "_rule" in problem for problem in problems), problems

    assert _cover_problems("def gone():\n    return 1\n", set()) == [], "a function with no branch needs no row"
    assert set(_engine_rule_functions("def phase_of():\n    return 1\n")) == set(), (
        "phase_of is exempt, so the gate must take it out of its own scope")
    for name in NOT_A_TRANSITION:
        assert NOT_A_TRANSITION[name].strip(), f"the exemption for {name} carries no reason"
    assert _exemption_problems("def gone():\n    return 1\n"), (
        "an exemption for a function that is gone (or has no branch) must fail, not sit green")
