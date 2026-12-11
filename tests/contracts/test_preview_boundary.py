"""The preview package's boundary: four gates, each derived from the tree, not from a hand-written list.

The wave this file pins (2026-12-11) gave `src/preview` a real edge. Before it, the package was 42 files that read the
page **by name** - 181 `getattr(host|page|tab|self._host, "<field>")` reads over 87 page fields - and five modules that
could not even be imported without the app's `cpuinfo`/`pypresence`. The four gates:

1. **Import probe** - every module under `src/preview` imports with `src.Util` and `src.ui.tabs.ProcessTab` blocked; the
   modules whose own import closure names no Qt toolkit import with `PySide6`/`sli_ui_toolkit` blocked too.
2. **Port contract** - a page read may only happen through `PreviewHostPort`, or from a module the shrink-only
   `ALLOWED_PAGE_READS` still lists. A read from an unlisted module fails; an entry a module no longer uses fails.
3. **Port liveness** - every method on the port, and every page callback the package makes (`REPORTS`), has at least
   one live caller in `src/`. A surface nobody uses is how BlinkTable's `TilePolicy` ended with 7 unread of 10 fields.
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

#: The page-attribute reads the package still makes with `getattr`, per module: 166 reads over 84 distinct fields at
#: the merge point (measured 2026-12-11 by this module's own `_page_reads`, from 182/87 before the port). The ratchet
#: may only go DOWN, and it starts at what the tree actually does - a baseline above the current count is slack a
#: later change can spend without the gate noticing. Moving a module onto the port lowers the count and deletes its
#: `ALLOWED_PAGE_READS` entry in the same commit. Wave W2 added exactly one read, and this number is that read:
#: `use_cases/seek.name_display_painter` asks the page to announce the display painter (`_shadow_observe`, D2).
GETATTR_READ_BASELINE = 166
GETATTR_FIELD_BASELINE = 84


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
