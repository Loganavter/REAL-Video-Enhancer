"""Shrink-only architecture contract for the app package layering.

The layers this gate freezes are deliberately modest and all measured from the current tree:
the Qt-free core packages; the UI-free domain layers (models, integrations, Backendhandler and
the queue service, which takes its page policy injected); the jobs edge into UI; the UI
page/widget direction; the preview split - preview core (everything outside ``src/preview/widgets``)
imports no ``src.ui`` module at all, while preview widgets may import only the foundation
packages (theme/text/layout); the preview package's ban on importing the jobs package (one-way:
jobs may read preview, preview reads the shared pure leaves); and the frontend -> backend package
boundary. Every rule is an AST scan over ``src/**/*.py`` (top-level and function-body imports
alike); no module is imported and no widget is built.

A violation may only remain in ``architecture_allowlist.json`` with a reason. The allowlist is
shrink-only in both directions: a new unlisted edge fails, and an entry whose edge disappeared
fails as stale, so every future wave removes debt instead of accumulating it.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = Path(__file__).with_name("architecture_allowlist.json")

QT_ROOTS = ("PySide6", "sli_ui_toolkit")
QT_FREE_ROOTS = ("src/core", "src/system", "src/media", "src/runtime", "src/ipc")
PREVIEW_UI_FOUNDATIONS = ("src.ui.theme", "src.ui.text", "src.ui.layout")
WIDGET_FORBIDDEN = ("src.ui.pages", "src.ui.tabs", "src.ui.dialogs", "src.preview")
ROOT_FACADES = ("src/ui/__init__.py", "src/ui/widgets/__init__.py")
RULE_NAMES = (
    "qt_free_core",
    "core_ui",
    "jobs_ui",
    "preview_jobs",
    "pages_tabs",
    "widgets_forbidden",
    "preview_ui",
    "backend_import",
    "models_ui",
    "integrations_ui",
    "backendhandler_ui",
    "queue_service_ui",
    "preview_core_ui",
)


@dataclass(frozen=True)
class Edge:
    """One import edge: repo-relative source file, resolved target module, line, lazy flag."""

    source: str
    target: str
    line: int
    lazy: bool


def _in_dir(source: str, directory: str) -> bool:
    return source.startswith(directory.rstrip("/") + "/")


def _under_any(source: str, directories: tuple[str, ...]) -> bool:
    return any(_in_dir(source, directory) for directory in directories)


def _matches(target: str, prefixes: tuple[str, ...]) -> bool:
    return any(target == prefix or target.startswith(prefix + ".") for prefix in prefixes)


def _is_ui(target: str) -> bool:
    return _matches(target, ("src.ui",))


def _is_qt(target: str) -> bool:
    return target.split(".", 1)[0] in QT_ROOTS


def _is_preview(target: str) -> bool:
    return _matches(target, ("src.preview",))


def _is_backend(target: str) -> bool:
    return _matches(target, ("backend",))


def _module_name(rel: str) -> tuple[str, bool]:
    """Dotted module name of a repo-relative ``.py`` path and whether it is a package ``__init__``."""
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _known_modules(sources: dict[str, str]) -> set[str]:
    """Every module name present in the in-memory tree, plus every importable package prefix."""
    known: set[str] = set()
    for rel in sources:
        if not rel.endswith(".py"):
            continue
        module, _ = _module_name(rel)
        if module:
            known.add(module)
        path_parts = rel[:-3].split("/")
        for index in range(1, len(path_parts)):
            prefix = ".".join(path_parts[:index])
            if prefix:
                known.add(prefix)
    return known


def _interesting_target(target: str) -> bool:
    return target.split(".", 1)[0] in ("src", "backend", *QT_ROOTS)


def _resolution_targets(node: ast.Import | ast.ImportFrom, module: str, is_pkg: bool, known: set[str]):
    """Yield the dotted module targets of one import statement, resolving relative imports."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name
        return

    if node.level:
        package_parts = module.split(".") if is_pkg else module.split(".")[:-1]
        up = node.level - 1
        if up > len(package_parts):
            return
        base_parts = package_parts[: len(package_parts) - up] if up else package_parts
        if node.module:
            base = ".".join(base_parts + node.module.split("."))
        else:
            base = ".".join(base_parts)
    else:
        base = node.module or ""
    if not base:
        return

    if not node.names:
        yield base
        return
    for alias in node.names:
        if alias.name == "*":
            yield base
            continue
        candidate = f"{base}.{alias.name}"
        # `from M import a` targets submodule M.a when it exists as a module/package, else M itself.
        yield candidate if candidate in known else base


class _ImportCollector(ast.NodeVisitor):
    """Collect every import statement, including imports nested inside function bodies."""

    def __init__(self, rel: str, module: str, is_pkg: bool, known: set[str]) -> None:
        self.rel = rel
        self.module = module
        self.is_pkg = is_pkg
        self.known = known
        self.function_depth = 0
        self.edges: set[Edge] = set()

    def _add(self, node: ast.Import | ast.ImportFrom) -> None:
        lazy = self.function_depth > 0
        for target in _resolution_targets(node, self.module, self.is_pkg, self.known):
            if _interesting_target(target):
                self.edges.add(Edge(self.rel, target, node.lineno, lazy))

    def visit_Import(self, node: ast.Import) -> None:
        self._add(node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._add(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef


def _scan_sources(sources: dict[str, str]) -> set[Edge]:
    """AST-scan an in-memory mapping of repo-relative path -> source text."""
    known = _known_modules(sources)
    edges: set[Edge] = set()
    for rel in sorted(sources):
        if not rel.endswith(".py"):
            continue
        tree = ast.parse(sources[rel], filename=rel)
        module, is_pkg = _module_name(rel)
        collector = _ImportCollector(rel, module, is_pkg, known)
        collector.visit(tree)
        edges.update(collector.edges)
    return edges


def _load_sources(root: Path = ROOT) -> dict[str, str]:
    sources: dict[str, str] = {}
    src_root = root / "src"
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        sources[rel] = path.read_text(encoding="utf-8")
    return sources


def _load_allowlist(path: Path = ALLOWLIST_PATH) -> dict[str, dict[tuple[str, str], str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("architecture allowlist must be a JSON object")
    unexpected = sorted(set(raw) - set(RULE_NAMES))
    missing = sorted(set(RULE_NAMES) - set(raw))
    if unexpected or missing:
        raise ValueError(f"allowlist rule mismatch: unexpected={unexpected}, missing={missing}")

    parsed: dict[str, dict[tuple[str, str], str]] = {}
    for rule in RULE_NAMES:
        entries = raw[rule]
        if not isinstance(entries, list):
            raise ValueError(f"allowlist[{rule!r}] must be a list")
        parsed_rule: dict[tuple[str, str], str] = {}
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"source", "target", "reason"}:
                raise ValueError(f"allowlist[{rule!r}] entry must have source, target and reason: {entry!r}")
            source, target, reason = entry["source"], entry["target"], entry["reason"]
            if not all(isinstance(value, str) and value.strip() for value in (source, target, reason)):
                raise ValueError(f"allowlist[{rule!r}] entry needs non-empty strings: {entry!r}")
            key = (source, target)
            if key in parsed_rule:
                raise ValueError(f"duplicate allowlist entry in {rule!r}: {key}")
            parsed_rule[key] = reason.strip()
        parsed[rule] = parsed_rule
    return parsed


_PREDICATES = {
    "qt_free_core": lambda e: _under_any(e.source, QT_FREE_ROOTS) and _is_qt(e.target),
    "core_ui": lambda e: _under_any(e.source, QT_FREE_ROOTS) and _is_ui(e.target),
    "jobs_ui": lambda e: _in_dir(e.source, "src/jobs") and _is_ui(e.target),
    "preview_jobs": lambda e: _in_dir(e.source, "src/preview") and _matches(e.target, ("src.jobs",)),
    "pages_tabs": lambda e: _in_dir(e.source, "src/ui/pages") and _matches(e.target, ("src.ui.tabs",)),
    "widgets_forbidden": lambda e: _in_dir(e.source, "src/ui/widgets") and _matches(e.target, WIDGET_FORBIDDEN),
    "preview_ui": lambda e: (
        _in_dir(e.source, "src/preview")
        and _is_ui(e.target)
        and not _matches(e.target, PREVIEW_UI_FOUNDATIONS)
    ),
    "backend_import": lambda e: _in_dir(e.source, "src") and _is_backend(e.target),
    "models_ui": lambda e: _in_dir(e.source, "src/models") and _is_ui(e.target),
    "integrations_ui": lambda e: _in_dir(e.source, "src/integrations") and _is_ui(e.target),
    "backendhandler_ui": lambda e: e.source == "src/Backendhandler.py" and _is_ui(e.target),
    "queue_service_ui": lambda e: e.source == "src/ui/queue/service.py" and _is_ui(e.target),
    "preview_core_ui": lambda e: (
        _in_dir(e.source, "src/preview")
        and not _in_dir(e.source, "src/preview/widgets")
        and _is_ui(e.target)
    ),
}


def _evaluate(
    sources: dict[str, str],
    allowlist: dict[str, dict[tuple[str, str], str]],
) -> tuple[dict[str, set[tuple[str, str]]], dict[str, set[tuple[str, str]]], list[str]]:
    """Return ``(new_violations, stale_allowlist_entries, facade_violations)`` for every rule."""
    edges = _scan_sources(sources)
    violations: dict[str, set[tuple[str, str]]] = {}
    stale: dict[str, set[tuple[str, str]]] = {}
    for rule in RULE_NAMES:
        found = {(edge.source, edge.target) for edge in edges if _PREDICATES[rule](edge)}
        allowed = set(allowlist.get(rule, ()))
        violations[rule] = found - allowed
        stale[rule] = allowed - found
    facades = sorted(path for path in ROOT_FACADES if path in sources)
    return violations, stale, facades


def _describe(pairs: set[tuple[str, str]]) -> list[str]:
    return [f"{source} -> {target}" for source, target in sorted(pairs)]


def test_real_tree_has_no_unlisted_architecture_violations() -> None:
    sources = _load_sources()
    allowlist = _load_allowlist()
    violations, _, facades = _evaluate(sources, allowlist)
    unlisted = {rule: _describe(pairs) for rule, pairs in violations.items() if pairs}
    assert not unlisted, f"unlisted architecture violations (add a reasoned allowlist entry only if debt is accepted): {unlisted}"
    assert not facades, f"root UI facade modules are forbidden: {facades}"


def test_allowlist_has_no_stale_entries() -> None:
    sources = _load_sources()
    allowlist = _load_allowlist()
    _, stale, _ = _evaluate(sources, allowlist)
    dead = {rule: _describe(pairs) for rule, pairs in stale.items() if pairs}
    assert not dead, f"stale architecture allowlist entries (remove them): {dead}"


def test_real_tree_has_no_root_ui_facades() -> None:
    sources = _load_sources()
    present = [path for path in ROOT_FACADES if path in sources]
    assert not present, f"root UI facade modules are forbidden: {present}"


def test_allowlist_entries_carry_reasons() -> None:
    allowlist = _load_allowlist()
    assert set(allowlist) == set(RULE_NAMES)
    for rule, entries in allowlist.items():
        for (source, target), reason in entries.items():
            assert source and target and reason.strip(), f"allowlist entry without a reason: {rule} {source} -> {target}"


@pytest.mark.parametrize(
    ("rule", "sources", "expected"),
    [
        (
            "qt_free_core",
            {"src/core/bad.py": "def f():\n    from PySide6.QtCore import QObject\n"},
            ("src/core/bad.py", "PySide6.QtCore"),
        ),
        (
            "core_ui",
            {"src/system/bad.py": "def f():\n    from ..ui.theme import tokens\n"},
            ("src/system/bad.py", "src.ui.theme"),
        ),
        (
            "jobs_ui",
            {"src/jobs/bad.py": "from ..ui.text.i18n import trans\n"},
            ("src/jobs/bad.py", "src.ui.text.i18n"),
        ),
        (
            "preview_jobs",
            {"src/preview/bad.py": "def f():\n    from ..jobs.render_job import pane_keeps_its_frame\n"},
            ("src/preview/bad.py", "src.jobs.render_job"),
        ),
        (
            "pages_tabs",
            {"src/ui/pages/bad.py": "from ..tabs.ProcessTab import Main\n"},
            ("src/ui/pages/bad.py", "src.ui.tabs.ProcessTab"),
        ),
        (
            "widgets_forbidden",
            {"src/ui/widgets/bad.py": "from ...preview.engine import X\n"},
            ("src/ui/widgets/bad.py", "src.preview.engine"),
        ),
        (
            "preview_ui",
            {"src/preview/bad.py": "def f():\n    from ..ui.dialogs.toolkit_dialogs import confirm\n"},
            ("src/preview/bad.py", "src.ui.dialogs.toolkit_dialogs"),
        ),
        (
            "backend_import",
            {"src/ui/pages/bad.py": "from backend.rve_backend.utils.ffprobe import parse\n"},
            ("src/ui/pages/bad.py", "backend.rve_backend.utils.ffprobe"),
        ),
        (
            "backend_import",
            {"src/core/bad.py": "from backend.rve_backend.pytorch.trt_flavor import normalize_flavor\n"},
            ("src/core/bad.py", "backend.rve_backend.pytorch.trt_flavor"),
        ),
        (
            "models_ui",
            {"src/models/bad.py": "from ..ui.text import i18n\n"},
            ("src/models/bad.py", "src.ui.text"),
        ),
        (
            "integrations_ui",
            {"src/integrations/bad.py": "from ..ui.dialogs import X\n"},
            ("src/integrations/bad.py", "src.ui.dialogs"),
        ),
        (
            "backendhandler_ui",
            {"src/Backendhandler.py": "def f():\n    from .ui.text import i18n\n"},
            ("src/Backendhandler.py", "src.ui.text"),
        ),
        (
            "queue_service_ui",
            {"src/ui/queue/service.py": "def f():\n    from ..tabs.ProcessTab import OVERWRITE_QUESTION\n"},
            ("src/ui/queue/service.py", "src.ui.tabs.ProcessTab"),
        ),
        (
            "preview_core_ui",
            {"src/preview/ok.py": "def f():\n    from ..ui.theme import tokens\n"},
            ("src/preview/ok.py", "src.ui.theme"),
        ),
    ],
)
def test_scanner_detects_synthetic_violation(rule, sources, expected) -> None:
    violations, _, _ = _evaluate(sources, {})
    assert expected in violations[rule], f"{rule} missed synthetic violation {expected}: {violations[rule]}"


def test_preview_foundation_imports_are_allowed() -> None:
    sources = {
        "src/preview/widgets/ok.py": (
            "from ...ui.theme.toolkit_theme import tokens\n"
            "from ...ui.text import i18n\n"
            "from ...ui.layout.layout_metrics import metrics\n"
        )
    }
    violations, _, _ = _evaluate(sources, {})
    assert not violations["preview_ui"], violations["preview_ui"]
    assert not violations["preview_core_ui"], violations["preview_core_ui"]


def test_preview_core_gets_no_widget_foundation_exception() -> None:
    sources = {
        "src/preview/ok.py": (
            "from ..ui.theme.toolkit_theme import tokens\n"
            "from ..ui.text import i18n\n"
            "from ..ui.layout.layout_metrics import metrics\n"
        )
    }
    violations, _, _ = _evaluate(sources, {})
    assert not violations["preview_ui"], "preview_ui keeps its foundation allowance for widgets"
    assert {
        ("src/preview/ok.py", "src.ui.theme.toolkit_theme"),
        ("src/preview/ok.py", "src.ui.text"),
        ("src/preview/ok.py", "src.ui.layout.layout_metrics"),
    } <= violations["preview_core_ui"]


def test_allowlisted_edge_passes_and_disappearing_edge_is_stale() -> None:
    pair = ("src/jobs/bad.py", "src.ui.text.i18n")
    allowlist = {"jobs_ui": {pair: "synthetic accepted debt"}}
    present = {"src/jobs/bad.py": "from ..ui.text.i18n import trans\n"}
    violations, stale, _ = _evaluate(present, allowlist)
    assert pair not in violations["jobs_ui"]
    assert not stale["jobs_ui"]

    removed = {"src/jobs/bad.py": "x = 1\n"}
    violations, stale, _ = _evaluate(removed, allowlist)
    assert pair in stale["jobs_ui"]
    assert not violations["jobs_ui"]


@pytest.mark.parametrize("facade", ROOT_FACADES)
def test_root_facade_is_detected(facade) -> None:
    _, _, facades = _evaluate({facade: ""}, {})
    assert facade in facades
