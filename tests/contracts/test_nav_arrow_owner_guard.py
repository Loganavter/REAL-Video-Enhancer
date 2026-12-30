"""Guard: every RVE UI arrow-key owner is declared in a documented contract registry.

``NavigationManager`` owns arrow routing on ``QApplication`` (toolkit
``docs/dev/NAVIGATION.md`` §1, §1.1 and §18). An RVE ``src/ui`` widget key-event entrypoint
(``keyPressEvent``, ``event``, ``eventFilter``, ``shortcutOverride``) or a same-class / same-module
helper it dispatches to may consume ``Left``/``Right``/``Up``/``Down``/``Home``/``End`` only in a
documented mode:

* ``value-edit`` — gated on ``is_editing()`` (§1.1);
* ``idle-arrows`` — gated on ``accepts_idle_arrows()`` (§1.1);
* ``documented-key-map`` — a documented composite key map with a contract reference.

The registry lives in ``tests/fixtures/nav_arrow_allowlist.txt`` (one line per handler:
``module:Class.handler | mode | contract | reason``). It is a shrinking per-symbol list: an
arrow-accepting handler that is not listed fails the scan, a listed entry that matches no
consuming handler fails as stale, and ``widgets.tile_deck`` must have ZERO entries — the deck
section is the single arrow owner for the cards (RVE NAVIGATION §2.4/§3).

The scanner is pure ``ast`` over source strings: comments and docstrings are ignored, Qt key
imports/aliases resolve, and no regex or string scan is used. It also forbids arrow/Escape
ownership through ``QApplication.installEventFilter`` or ``installEventFilter(self)`` inside
``src/ui/widgets/tile_deck/**`` unless explicitly documented and allowlisted.

The gate is falsified by synthetic red/green selftests (undeclared accept handler fails, declared
or ``event.ignore()``-only or non-arrow handler passes, alias imports and helper dispatch are
detected, syntax/unknown-root/unresolvable-allowlist failures fail closed).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC_UI = ROOT / "src" / "ui"
ALLOWLIST_PATH = ROOT / "tests" / "fixtures" / "nav_arrow_allowlist.txt"

ARROW_KEY_NAMES = frozenset(
    {"Key_Left", "Key_Right", "Key_Up", "Key_Down", "Key_Home", "Key_End"}
)

#: Qt key-event entrypoints. A helper they dispatch to inherits the arrow scope.
KEY_ENTRYPOINTS = frozenset(
    {"keyPressEvent", "keyReleaseEvent", "event", "eventFilter", "shortcutOverride"}
)

#: Calls that prove a key is consumed rather than yielded.
_ACCEPT_CALLS = frozenset({"accept", "setAccepted"})

_ALLOWED_MODES = frozenset({"value-edit", "idle-arrows", "documented-key-map"})

_APPLICATION_RECEIVERS = frozenset({"QApplication", "QCoreApplication", "QGuiApplication"})

#: Qt key constants that make a tile_deck eventFilter a key-ownership filter.
_FILTER_OWNED_KEYS = ARROW_KEY_NAMES | {"Key_Escape"}

#: Event types an arrow/Escape-owning event filter inspects.
_FILTER_EVENT_ATTRS = frozenset({"KeyPress", "KeyRelease", "ShortcutOverride"})

#: Explicit registry for ``installEventFilter(self)`` / ``QApplication.installEventFilter`` handlers
#: in ``src/ui/widgets/tile_deck`` that consume arrow or Escape keys. MUST stay empty: the deck's
#: Escape/arrow ownership lives in the tile/section key handlers and the panel-scoped QShortcut,
#: never in an event filter over panel descendants.
TILE_DECK_FILTER_ALLOWLIST: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ArrowOwnerContract:
    """One declared arrow-owning handler."""

    mode: str
    contract: str
    reason: str


@dataclass(frozen=True)
class ArrowOwner:
    """One key-event entrypoint (plus dispatched helpers) that references arrow/Home/End keys."""

    module: str
    cls: str
    handler: str
    line: int
    keys: frozenset[str]
    ignore_only: bool

    @property
    def key(self) -> str:
        return f"{self.module}:{self.cls}.{self.handler}"


# ---------------------------------------------------------------------------
# Source scanning (pure ast)
# ---------------------------------------------------------------------------


def _module_id(path: Path, root: Path) -> str:
    """Dotted module id relative to *root*; raises when *path* is not under *root*."""
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"unresolvable relative path: {path} is not under scan root {root}") from exc
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unresolvable relative path: {path} under {root}")
    return ".".join(parts)


def _import_bindings(tree: ast.AST) -> dict[str, str]:
    """Resolve local import aliases to canonical names (Qt, Key_* constants, application classes)."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                bindings[local] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                if alias.name in ARROW_KEY_NAMES or alias.name == "Qt" or module.endswith(".Qt"):
                    bindings[local] = alias.name
                elif alias.name in _APPLICATION_RECEIVERS:
                    bindings[local] = alias.name
    return bindings


def _arrow_name(node: ast.AST, bindings: dict[str, str]) -> str | None:
    """Resolve a key attribute or imported name to its canonical ``Key_*`` constant."""
    if isinstance(node, ast.Name):
        bound = bindings.get(node.id, node.id)
        return bound if bound in ARROW_KEY_NAMES else None
    if isinstance(node, ast.Attribute) and node.attr in ARROW_KEY_NAMES:
        return node.attr
    return None


def _arrow_keys(funcs: list[ast.AST], bindings: dict[str, str]) -> frozenset[str]:
    return frozenset(
        name
        for func in funcs
        for node in ast.walk(func)
        if (name := _arrow_name(node, bindings)) is not None
    )


def _called_self_names(func: ast.AST) -> frozenset[str]:
    return frozenset(
        node.func.attr
        for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )


def _called_module_names(func: ast.AST, module_functions: dict[str, ast.AST]) -> frozenset[str]:
    return frozenset(
        node.func.id
        for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in module_functions
    )


def _is_ignore_only(funcs: list[ast.AST], bindings: dict[str, str]) -> bool:
    """True only when every arrow key reference lives in a branch that demonstrably yields.

    An arrow-bearing ``if`` whose body does anything other than ``event.ignore()`` / bare
    ``return`` / ``super().keyPressEvent(event)`` (or contains an accept) makes this False; an
    arrow constant used outside such an ``if`` test also makes it False. Fail-closed.
    """
    arrow_branches = [
        node
        for func in funcs
        for node in ast.walk(func)
        if isinstance(node, ast.If) and _arrow_keys([node.test], bindings)
    ]
    if not arrow_branches:
        return False

    def yields(body: list[ast.stmt]) -> bool:
        for stmt in body:
            if isinstance(stmt, ast.If):
                if not yields(stmt.body) or not yields(stmt.orelse):
                    return False
                continue
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if isinstance(call.func, ast.Attribute):
                    if call.func.attr == "ignore":
                        continue
                    if call.func.attr in _ACCEPT_CALLS:
                        return False
                    if call.func.attr.startswith("keyPressEvent"):
                        continue
                    if call.func.attr.startswith("keyReleaseEvent"):
                        continue
                return False
            if isinstance(stmt, ast.Return):
                if stmt.value is None or (
                    isinstance(stmt.value, ast.Constant) and stmt.value.value in (False, None)
                ):
                    continue
                return False
            return False
        return True

    if not all(yields(node.body) and yields(node.orelse) for node in arrow_branches):
        return False

    # Every arrow constant must sit inside an arrow-bearing branch's TEST; an arrow used to build a
    # step / call a setter elsewhere is not a demonstrable yield.
    test_node_ids: set[int] = set()
    for branch in arrow_branches:
        for node in ast.walk(branch.test):
            test_node_ids.add(id(node))
    for func in funcs:
        for node in ast.walk(func):
            if _arrow_name(node, bindings) is not None and id(node) not in test_node_ids:
                return False

    # A handler that also accepts some other key (or returns True) is a key consumer, not pure yield.
    for func in funcs:
        for node in ast.walk(func):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in _ACCEPT_CALLS and not (
                    node.func.attr == "setAccepted"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value is False
                ):
                    return False
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant):
                if node.value.value is True:
                    return False
    return True


def _dispatched_units(entry: ast.FunctionDef, methods: dict[str, ast.FunctionDef],
                      module_functions: dict[str, ast.FunctionDef]) -> list[ast.AST]:
    """The entrypoint plus same-class and same-module helper functions it reaches."""
    unit: list[ast.AST] = []
    seen: set[int] = set()
    stack: list[ast.AST] = [entry]
    while stack:
        func = stack.pop()
        if id(func) in seen:
            continue
        seen.add(id(func))
        unit.append(func)
        for name in _called_self_names(func):
            helper = methods.get(name)
            if helper is not None and id(helper) not in seen:
                stack.append(helper)
        for name in _called_module_names(func, module_functions):
            helper = module_functions[name]
            if id(helper) not in seen:
                stack.append(helper)
    return unit


def scan_source(source: str, module: str = "<string>") -> list[ArrowOwner]:
    """Return arrow-bearing key-event handlers in *source* (pure AST; no Qt import).

    Comments and docstrings are ignored by ``ast.parse``. A syntax error propagates (fail-closed).
    """
    tree = ast.parse(source, filename=module)
    bindings = _import_bindings(tree)
    module_functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    owners: list[ArrowOwner] = []
    for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        methods = {
            item.name: item
            for item in cls.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for entry in (item for item in cls.body
                      if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and item.name in KEY_ENTRYPOINTS):
            unit = _dispatched_units(entry, methods, module_functions)
            keys = _arrow_keys(unit, bindings)
            if not keys:
                continue
            owners.append(
                ArrowOwner(
                    module=module,
                    cls=cls.name,
                    handler=entry.name,
                    line=entry.lineno,
                    keys=frozenset(sorted(keys)),
                    ignore_only=_is_ignore_only(unit, bindings),
                )
            )
    return sorted(owners, key=lambda owner: (owner.key, owner.line))


def scan_package(root: Path = SRC_UI) -> list[ArrowOwner]:
    """Scan every ``*.py`` under *root*; unknown root or unreadable syntax fails closed."""
    if not root.is_dir():
        raise FileNotFoundError(f"arrow-owner scan root does not exist: {root}")
    owners: list[ArrowOwner] = []
    for path in sorted(root.rglob("*.py")):
        module = _module_id(path, root)
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RuntimeError(f"cannot read source for arrow scan: {path}") from exc
        owners.extend(scan_source(source, module))
    return owners


# ---------------------------------------------------------------------------
# Tile-deck event-filter ownership (arrow / Escape)
# ---------------------------------------------------------------------------


def _references_key_events(func: ast.AST, bindings: dict[str, str]) -> bool:
    """True when *func* mentions an arrow/Escape key or a key-press event type."""
    for node in ast.walk(func):
        if isinstance(node, ast.Attribute):
            if node.attr in _FILTER_OWNED_KEYS or node.attr in _FILTER_EVENT_ATTRS:
                return True
        elif isinstance(node, ast.Name):
            bound = bindings.get(node.id, node.id)
            if bound in _FILTER_OWNED_KEYS or bound in _FILTER_EVENT_ATTRS:
                return True
    return False


def _is_application_receiver(expr: ast.AST, bindings: dict[str, str]) -> bool:
    if isinstance(expr, ast.Name):
        bound = bindings.get(expr.id, expr.id)
        return bound.rsplit(".", 1)[-1] in _APPLICATION_RECEIVERS
    if isinstance(expr, ast.Attribute):
        return expr.attr in _APPLICATION_RECEIVERS
    return False


class _TileDeckFilterVisitor(ast.NodeVisitor):
    """Collect ``installEventFilter`` calls that hand key ownership to an event filter."""

    def __init__(self, module: str, bindings: dict[str, str]) -> None:
        self.module = module
        self.bindings = bindings
        self.class_stack: list[ast.ClassDef] = []
        self.func_stack: list[str] = []
        self.violations: set[str] = set()

    def _symbol(self) -> str:
        cls_name = self.class_stack[-1].name if self.class_stack else "<module>"
        func_name = self.func_stack[-1] if self.func_stack else "<module>"
        return f"{self.module}:{cls_name}.{func_name}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.func_stack.append(node.name)
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.func_stack.append(node.name)
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "installEventFilter":
            if _is_application_receiver(func.value, self.bindings):
                self.violations.add(self._symbol())
            elif node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == "self":
                if self.class_stack:
                    cls = self.class_stack[-1]
                    for item in cls.body:
                        if (isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and item.name == "eventFilter"
                                and _references_key_events(item, self.bindings)):
                            self.violations.add(self._symbol())
                            break
        self.generic_visit(node)


def scan_tile_deck_filter_source(source: str, module: str = "<string>") -> list[str]:
    """Return key-ownership event-filter violation symbols in one tile_deck source string."""
    tree = ast.parse(source, filename=module)
    visitor = _TileDeckFilterVisitor(module, _import_bindings(tree))
    visitor.visit(tree)
    return sorted(visitor.violations)


def scan_tile_deck_filter_ownership(
    root: Path = SRC_UI,
    allowlist: frozenset[str] | None = TILE_DECK_FILTER_ALLOWLIST,
) -> list[str]:
    """Key-ownership event-filter violations under ``<root>/widgets/tile_deck`` (fail-closed)."""
    accepted = TILE_DECK_FILTER_ALLOWLIST if allowlist is None else allowlist
    if not root.is_dir():
        raise FileNotFoundError(f"tile_deck scan root does not exist: {root}")
    deck_root = root / "widgets" / "tile_deck"
    if not deck_root.is_dir():
        raise FileNotFoundError(f"tile_deck scan root does not exist: {deck_root}")
    violations: set[str] = set()
    for path in sorted(deck_root.rglob("*.py")):
        module = _module_id(path, root)
        source = path.read_text(encoding="utf-8")
        violations.update(scan_tile_deck_filter_source(source, module))
    return sorted(key for key in violations if key not in accepted)


# ---------------------------------------------------------------------------
# Allowlist registry
# ---------------------------------------------------------------------------


def _resolve_allowlist_module(root: Path, module: str) -> Path:
    """Map a dotted module id to an existing file under *root*; raises when unresolvable."""
    parts = module.split(".")
    if not parts or any(not part or part in (".", "..") for part in parts):
        raise ValueError(f"unresolvable relative path for allowlist module: {module!r}")
    resolved_root = root.resolve()
    candidates = (
        root.joinpath(*parts).with_suffix(".py"),
        root.joinpath(*parts, "__init__.py"),
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved != resolved_root and resolved_root not in resolved.parents:
            continue
        if candidate.is_file():
            return candidate
    raise ValueError(f"allowlist module does not resolve under {root}: {module!r}")


def validate_registry(allowlist: dict[str, ArrowOwnerContract], root: Path = SRC_UI) -> None:
    """Validate modes, contract references and module paths; rejects all tile_deck entries."""
    for key, entry in allowlist.items():
        if not isinstance(entry, ArrowOwnerContract):
            raise ValueError(f"{key}: registry entry must be an ArrowOwnerContract")
        if entry.mode not in _ALLOWED_MODES:
            raise ValueError(f"{key}: unknown mode {entry.mode!r}")
        if not entry.contract.strip():
            raise ValueError(f"{key}: missing contract reference")
        if not entry.reason.strip():
            raise ValueError(f"{key}: missing reason")
        if "\n" in entry.contract or "\n" in entry.reason:
            raise ValueError(f"{key}: contract and reason must be one line")
        if ":" not in key:
            raise ValueError(f"{key}: registry key must be module:Class.handler")
        module, symbol = key.split(":", 1)
        if module == "widgets.tile_deck" or module.startswith("widgets.tile_deck."):
            raise ValueError(f"tile_deck must have zero arrow-owner allowlist entries: {key}")
        if "." not in symbol or symbol.startswith(".") or symbol.endswith("."):
            raise ValueError(f"{key}: registry key must name Class.handler")
        _resolve_allowlist_module(root, module)


def parse_allowlist_text(text: str, root: Path = SRC_UI) -> dict[str, ArrowOwnerContract]:
    """Parse ``module:Class.handler | mode | contract | reason`` lines (fail-closed)."""
    entries: dict[str, ArrowOwnerContract] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 4:
            raise ValueError(f"allowlist line {lineno}: expected 4 '|' fields, got {len(parts)}")
        key, mode, contract, reason = parts
        if key in entries:
            raise ValueError(f"allowlist line {lineno}: duplicate entry for {key}")
        entries[key] = ArrowOwnerContract(mode=mode, contract=contract, reason=reason)
    validate_registry(entries, root)
    return entries


def load_allowlist(path: Path = ALLOWLIST_PATH, root: Path = SRC_UI) -> dict[str, ArrowOwnerContract]:
    if not path.is_file():
        raise FileNotFoundError(f"arrow-owner allowlist does not exist: {path}")
    return parse_allowlist_text(path.read_text(encoding="utf-8"), root)


def find_unregistered(
    owners: list[ArrowOwner],
    allowlist: dict[str, ArrowOwnerContract] | None = None,
) -> list[str]:
    """Sorted ``module:Class.handler`` keys that consume arrows without a documented contract."""
    accepted = load_allowlist() if allowlist is None else allowlist
    return sorted(
        {
            owner.key
            for owner in owners
            if owner.key not in accepted and not owner.ignore_only
        }
    )


def dead_allowlist_entries(
    owners: list[ArrowOwner],
    allowlist: dict[str, ArrowOwnerContract] | None = None,
) -> list[str]:
    """Allowlist entries that match no consuming handler (including entries on ignore-only ones)."""
    accepted = load_allowlist() if allowlist is None else allowlist
    consuming = {owner.key for owner in owners if not owner.ignore_only}
    return sorted(key for key in accepted if key not in consuming)


# ---------------------------------------------------------------------------
# The gates on the real RVE tree
# ---------------------------------------------------------------------------


def test_every_arrow_accepting_handler_is_declared():
    allowlist = load_allowlist()
    owners = scan_package(SRC_UI)
    offenders = find_unregistered(owners, allowlist)
    assert offenders == [], (
        "undeclared arrow-consuming handler(s): "
        f"{', '.join(offenders)} — declare a mode + contract reference in "
        "tests/fixtures/nav_arrow_allowlist.txt, or call event.ignore() and let "
        "NavigationManager / the deck section route the key"
    )


def test_allowlist_entries_name_real_handlers():
    allowlist = load_allowlist()
    owners = scan_package(SRC_UI)
    dead = dead_allowlist_entries(owners, allowlist)
    assert dead == [], f"stale arrow-owner allowlist entries: {', '.join(dead)}"


def test_allowlist_entries_carry_mode_contract_and_reason():
    allowlist = load_allowlist()
    validate_registry(allowlist)
    for key, entry in allowlist.items():
        assert entry.mode in _ALLOWED_MODES, f"{key}: unknown mode {entry.mode!r}"
        assert entry.contract.strip(), f"{key}: missing contract reference"
        assert entry.reason.strip(), f"{key}: missing reason"
        assert "\n" not in entry.reason, f"{key}: reason is not one line"


def test_tile_deck_has_zero_allowlist_entries():
    allowlist = load_allowlist()
    enclosed = sorted(key for key in allowlist if key.startswith("widgets.tile_deck"))
    assert enclosed == [], f"tile_deck must have zero arrow-owner allowlist entries: {enclosed}"
    with pytest.raises(ValueError):
        validate_registry(
            {
                "widgets.tile_deck.deck:TileDeck.keyPressEvent": ArrowOwnerContract(
                    mode="documented-key-map",
                    contract="synthetic",
                    reason="a tile_deck arrow owner must never be allowlisted",
                )
            }
        )


def test_tile_deck_has_no_arrow_key_event_owner():
    owners = scan_package(SRC_UI)
    enclosed = [owner.key for owner in owners if owner.module.startswith("widgets.tile_deck")]
    assert enclosed == [], (
        f"tile_deck must not own arrow/Home/End keys in a key-event handler: {enclosed}"
    )


def test_tile_deck_installs_no_key_ownership_event_filter():
    assert scan_tile_deck_filter_ownership(SRC_UI) == []
    assert TILE_DECK_FILTER_ALLOWLIST == frozenset()


# ---------------------------------------------------------------------------
# Synthetic red/green selftests (pure ast)
# ---------------------------------------------------------------------------

_ACCEPT_SOURCE = """
from PySide6.QtCore import Qt

class Stray(QWidget):
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.step(1)
            event.accept()
            return
        super().keyPressEvent(event)
"""

_IGNORE_ONLY_SOURCE = """
from PySide6.QtCore import Qt as Q

class Yielding(QWidget):
    def keyPressEvent(self, event):
        if event.key() in (Q.Key.Key_Left, Q.Key.Key_Right):
            event.ignore()
            return
        super().keyPressEvent(event)
"""

_NON_ARROW_SOURCE = """
from PySide6.QtCore import Qt

class EnterOnly(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Return:
            self.activate()
            event.accept()
            return
        super().keyPressEvent(event)
"""

_COMMENT_AND_DOCSTRING_SOURCE = '''
from PySide6.QtCore import Qt

class NotesOnly(QWidget):
    def keyPressEvent(self, event):
        """Arrow keys are mentioned here: Qt.Key.Key_Up, Qt.Key.Key_Down."""
        # Qt.Key.Key_Left and Qt.Key.Key_Home in a comment only
        super().keyPressEvent(event)
'''

_DOCUMENTED_SOURCE = """
from PySide6.QtCore import Qt as Q

class Registered(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Q.Key.Key_Down:
            event.accept()
            return
        super().keyPressEvent(event)
"""

_HELPER_METHOD_SOURCE = """
from PySide6.QtCore import Qt

class Indirect(QWidget):
    def keyPressEvent(self, event):
        if self._handle_arrow(event):
            event.accept()

    def _handle_arrow(self, event):
        return event.key() == Qt.Key.Key_End
"""

_HELPER_MODULE_SOURCE = """
from PySide6.QtCore import Qt

def _row_key(widget, event):
    key = event.key()
    if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
        return True
    return False

class ModuleIndirect(QWidget):
    def keyPressEvent(self, event):
        if _row_key(self, event):
            return
        super().keyPressEvent(event)
"""

_FILTER_ACCEPT_SOURCE = """
from PySide6.QtCore import QEvent, Qt

class Filtering(QObject):
    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Home:
            event.accept()
            return True
        return False
"""

_GENERIC_EVENT_SOURCE = """
from PySide6.QtCore import Qt

class Generic(QWidget):
    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Left:
            event.accept()
            return True
        return super().event(event)
"""

_SHORTCUT_OVERRIDE_SOURCE = """
from PySide6.QtCore import Qt

class Override(QWidget):
    def shortcutOverride(self, event):
        if event.key() == Qt.Key.Key_Right:
            event.accept()
            return True
        return False
"""

_TILEDECK_LIKE_SOURCE = """
from PySide6.QtCore import Qt

class TileDeck(QWidget):
    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                   Qt.Key.Key_Home, Qt.Key.Key_End):
            if self._move_focus(event):
                event.accept()
            else:
                event.ignore()
            return
        super().keyPressEvent(event)
"""

_IGNORE_WITH_OTHER_ACCEPT_SOURCE = """
from PySide6.QtCore import Qt

class Mixed(QWidget):
    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            event.ignore()
            return
        if key == Qt.Key.Key_Return:
            event.accept()
            return
        super().keyPressEvent(event)
"""

_TILEDECK_FILTER_SOURCE = """
from PySide6.QtCore import QEvent, Qt

class TileDeck(QWidget):
    def eventFilter(self, watched, event):
        if self._open is not None and event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self._close_from_anywhere()
            return True
        return super().eventFilter(watched, event)

    def _watch_panel(self, widget):
        widget.installEventFilter(self)
"""

_TILEDECK_APP_FILTER_SOURCE = """
from PySide6.QtWidgets import QApplication

class TileDeck(QWidget):
    def _install(self):
        QApplication.installEventFilter(self)
"""

_TILEDECK_RESIZE_FILTER_SOURCE = """
from PySide6.QtCore import QEvent

class DeckTile(QWidget):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            self._place_panel()
        return super().eventFilter(obj, event)

    def _attach(self, child):
        child.installEventFilter(self)
"""


def _contract(mode: str = "documented-key-map") -> ArrowOwnerContract:
    return ArrowOwnerContract(
        mode=mode,
        contract="docs/dev/NAVIGATION.md §18",
        reason="synthetic documented arrow map",
    )


def test_undeclared_accepting_handler_fails_and_declared_one_passes():
    owners = scan_source(_ACCEPT_SOURCE, "synthetic.owner")
    assert [owner.key for owner in owners] == ["synthetic.owner:Stray.keyPressEvent"]
    assert owners[0].keys == frozenset({"Key_Left", "Key_Right"})
    assert owners[0].ignore_only is False
    assert find_unregistered(owners, {}) == ["synthetic.owner:Stray.keyPressEvent"]
    for mode in ("documented-key-map", "value-edit", "idle-arrows"):
        allow = {
            "synthetic.owner:Stray.keyPressEvent": _contract(mode)
        }
        assert find_unregistered(owners, allow) == []
        assert dead_allowlist_entries(owners, allow) == []


def test_ignore_only_and_non_arrow_and_comment_handlers_pass():
    yielders = scan_source(_IGNORE_ONLY_SOURCE, "synthetic.owner")
    assert [owner.ignore_only for owner in yielders] == [True]
    assert find_unregistered(yielders, {}) == []
    # Allowlisting an ignore-only handler is stale/misleading: it does not consume arrows.
    assert dead_allowlist_entries(
        yielders, {"synthetic.owner:Yielding.keyPressEvent": _contract()}
    ) == ["synthetic.owner:Yielding.keyPressEvent"]
    for source in (_NON_ARROW_SOURCE, _COMMENT_AND_DOCSTRING_SOURCE):
        assert scan_source(source, "synthetic.owner") == []
        assert find_unregistered(scan_source(source, "synthetic.owner"), {}) == []


def test_ignore_only_detection_is_fail_closed():
    mixed = scan_source(_IGNORE_WITH_OTHER_ACCEPT_SOURCE, "synthetic.owner")
    assert len(mixed) == 1
    assert not mixed[0].ignore_only
    assert find_unregistered(mixed, {}) == ["synthetic.owner:Mixed.keyPressEvent"]


@pytest.mark.parametrize(
    "alias_import",
    (
        "from PySide6.QtCore import Qt as Q",
        "import PySide6.QtCore as C",
        "from PySide6.QtCore.Qt import Key as K",
        "from PySide6.QtCore import Key_Down",
        "from PySide6.QtCore import Key_Down as K_DOWN",
    ),
)
def test_import_alias_forms_resolve(alias_import):
    if alias_import.endswith("as K_DOWN"):
        key = "K_DOWN"
    elif alias_import.endswith("from PySide6.QtCore import Key_Down"):
        key = "Key_Down"
    elif "import PySide6.QtCore as C" in alias_import:
        key = "C.Qt.Key.Key_Down"
    elif "Key as K" in alias_import:
        key = "K.Key_Down"
    else:
        key = "Q.Key.Key_Down"
    source = f"""
{alias_import}

class Aliased(QWidget):
    def keyPressEvent(self, event):
        if event.key() == {key}:
            self.step()
            event.accept()
"""
    owners = scan_source(source, "synthetic.owner")
    assert [owner.keys for owner in owners] == [frozenset({"Key_Down"})]
    assert find_unregistered(owners, {}) == ["synthetic.owner:Aliased.keyPressEvent"]


def test_helper_dispatch_is_detected_for_methods_and_module_functions():
    method = scan_source(_HELPER_METHOD_SOURCE, "synthetic.owner")
    assert [owner.key for owner in method] == ["synthetic.owner:Indirect.keyPressEvent"]
    assert method[0].keys == frozenset({"Key_End"})
    assert find_unregistered(method, {}) == ["synthetic.owner:Indirect.keyPressEvent"]

    module_fn = scan_source(_HELPER_MODULE_SOURCE, "synthetic.owner")
    assert [owner.key for owner in module_fn] == ["synthetic.owner:ModuleIndirect.keyPressEvent"]
    assert module_fn[0].keys == frozenset({"Key_Up", "Key_Down"})
    assert find_unregistered(module_fn, {}) == ["synthetic.owner:ModuleIndirect.keyPressEvent"]


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (_FILTER_ACCEPT_SOURCE, "synthetic.owner:Filtering.eventFilter"),
        (_GENERIC_EVENT_SOURCE, "synthetic.owner:Generic.event"),
        (_SHORTCUT_OVERRIDE_SOURCE, "synthetic.owner:Override.shortcutOverride"),
    ),
)
def test_filter_and_event_entrypoints_are_scanned(source, expected):
    owners = scan_source(source, "synthetic.owner")
    assert [owner.key for owner in owners] == [expected]
    assert find_unregistered(owners, {}) == [expected]


def test_tiledeck_like_arrow_keypress_fails_and_cannot_be_allowlisted():
    owners = scan_source(_TILEDECK_LIKE_SOURCE, "widgets.tile_deck.deck")
    assert [owner.key for owner in owners] == ["widgets.tile_deck.deck:TileDeck.keyPressEvent"]
    assert find_unregistered(owners, {}) == ["widgets.tile_deck.deck:TileDeck.keyPressEvent"]
    with pytest.raises(ValueError):
        validate_registry(
            {"widgets.tile_deck.deck:TileDeck.keyPressEvent": _contract()}
        )


def test_tiledeck_event_filter_ownership_is_forbidden_unless_allowlisted(tmp_path):
    escape_filter = scan_tile_deck_filter_source(_TILEDECK_FILTER_SOURCE, "widgets.tile_deck.deck")
    assert escape_filter == ["widgets.tile_deck.deck:TileDeck._watch_panel"]
    app_filter = scan_tile_deck_filter_source(_TILEDECK_APP_FILTER_SOURCE, "widgets.tile_deck.deck")
    assert app_filter == ["widgets.tile_deck.deck:TileDeck._install"]
    assert scan_tile_deck_filter_source(_TILEDECK_RESIZE_FILTER_SOURCE, "widgets.tile_deck.deck") == []

    # The package-level scan fails closed on a synthetic tree and honours an explicit allowlist entry.
    synthetic_root = tmp_path / "ui"
    deck_dir = synthetic_root / "widgets" / "tile_deck"
    deck_dir.mkdir(parents=True)
    (deck_dir / "deck.py").write_text(_TILEDECK_FILTER_SOURCE, encoding="utf-8")
    assert scan_tile_deck_filter_ownership(synthetic_root) == [
        "widgets.tile_deck.deck:TileDeck._watch_panel"
    ]
    assert scan_tile_deck_filter_ownership(
        synthetic_root, allowlist=frozenset({"widgets.tile_deck.deck:TileDeck._watch_panel"})
    ) == []
    (deck_dir / "deck.py").write_text(_TILEDECK_RESIZE_FILTER_SOURCE, encoding="utf-8")
    assert scan_tile_deck_filter_ownership(synthetic_root) == []


def test_unknown_scan_root_and_unresolvable_path_and_parse_failure_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_package(tmp_path / "does-not-exist")
    with pytest.raises(FileNotFoundError):
        scan_tile_deck_filter_ownership(tmp_path / "does-not-exist")
    with pytest.raises(ValueError):
        _module_id(ROOT / "src" / "ui" / "does_not_belong.py", tmp_path)
    with pytest.raises(SyntaxError):
        scan_source("class Broken(:\n", "synthetic.broken")
    with pytest.raises(ValueError):
        parse_allowlist_text(
            "pages.missing_module:Thing.keyPressEvent | documented-key-map | ref | why\n"
        )
    with pytest.raises(ValueError):
        parse_allowlist_text("bad line without separators\n")
    with pytest.raises(ValueError):
        parse_allowlist_text(
            "pages.home_page:ReadOnlyScrollKeys.eventFilter | bogus-mode | ref | why\n"
        )
    with pytest.raises(ValueError):
        parse_allowlist_text(
            "pages.home_page:ReadOnlyScrollKeys.eventFilter | documented-key-map |  | why\n"
        )
    with pytest.raises(FileNotFoundError):
        load_allowlist(tmp_path / "missing.txt")
