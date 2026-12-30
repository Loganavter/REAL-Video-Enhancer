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

Three follow-up rules sit beside the arrow registry (all pure ``ast``, fail-closed):

* **Activation auto-repeat** (toolkit NAVIGATION §18, RVE §2.5): a key-event handler that
  consumes ``Space``/``Return``/``Enter`` must guard its activation/emit path with
  ``isAutoRepeat()`` (``if not event.isAutoRepeat():`` or an early return on repeat), or be
  declared in ``ACTIVATION_ALLOWLIST`` (mode, contract, reason). Ignore-only/super-delegating
  handlers are not flagged.
* **Shortcut / key-sequence ownership**: ``QShortcut``/``QKeySequence``/``setShortcut``/
  ``QAction`` bindings for arrows/Home/End are forbidden; Escape/Space/Return/Enter bindings must
  be registered per-symbol in ``SHORTCUT_REGISTRY`` with contract reference, owning widget,
  asserted context (widget-scoped, never Application/Window) and reason. Unregistered, dead,
  unresolved or mis-scoped entries fail.
* **Module-level key entrypoints**: module-scope ``keyPressEvent``/``event``/``eventFilter``/
  ``shortcutOverride`` functions are scanned as owners keyed ``module:function`` instead of
  being skipped by the class-only walk.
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

#: Activation keys: consuming them runs the control's action, which must ignore auto-repeat.
ACTIVATION_KEY_NAMES = frozenset({"Key_Space", "Key_Return", "Key_Enter"})

#: Keys whose shortcut bindings are policed (arrows forbidden; Escape/activation registered).
_SPECIAL_SHORTCUT_KEYS = ARROW_KEY_NAMES | {"Key_Escape"} | ACTIVATION_KEY_NAMES

_TRACKED_KEY_NAMES = ARROW_KEY_NAMES | ACTIVATION_KEY_NAMES | {"Key_Escape"}

#: Qt classes resolved through import aliases for the shortcut scan.
_SHORTCUT_CLASSES = frozenset({"QShortcut", "QKeySequence", "QAction"})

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
        return _symbol_key(self.module, self.cls, self.handler)


def _symbol_key(module: str, cls: str, handler: str) -> str:
    """Registry key for a handler: ``module:Class.handler`` or ``module:function`` at module level."""
    return f"{module}:{cls}.{handler}" if cls else f"{module}:{handler}"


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
                if (
                    alias.name in _TRACKED_KEY_NAMES
                    or alias.name in {"Qt", "QKeyEvent"} | _SHORTCUT_CLASSES
                    or module.endswith(".Qt")
                ):
                    bindings[local] = alias.name
                elif alias.name in _APPLICATION_RECEIVERS:
                    bindings[local] = alias.name
    return bindings


def _key_name(node: ast.AST, bindings: dict[str, str], names: frozenset[str]) -> str | None:
    """Resolve a key attribute or imported name to its canonical ``Key_*`` constant."""
    if isinstance(node, ast.Name):
        bound = bindings.get(node.id, node.id)
        return bound if bound in names else None
    if isinstance(node, ast.Attribute) and node.attr in names:
        return node.attr
    return None


def _arrow_name(node: ast.AST, bindings: dict[str, str]) -> str | None:
    return _key_name(node, bindings, ARROW_KEY_NAMES)


def _key_names(funcs: list[ast.AST], bindings: dict[str, str],
               names: frozenset[str]) -> frozenset[str]:
    return frozenset(
        name
        for func in funcs
        for node in ast.walk(func)
        if (name := _key_name(node, bindings, names)) is not None
    )


def _arrow_keys(funcs: list[ast.AST], bindings: dict[str, str]) -> frozenset[str]:
    return _key_names(funcs, bindings, ARROW_KEY_NAMES)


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


def _iter_key_entrypoints(tree: ast.AST, module_functions: dict[str, ast.FunctionDef]):
    """Yield ``(class_name, entry, methods)`` for class methods and module-level key entrypoints.

    A module-level ``def keyPressEvent/event/eventFilter/shortcutOverride/...`` is yielded with an
    empty class name so it is scanned as ``module:function`` instead of being silently skipped.
    """
    for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        methods = {
            item.name: item
            for item in cls.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for entry in (item for item in cls.body
                      if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and item.name in KEY_ENTRYPOINTS):
            yield cls.name, entry, methods
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in KEY_ENTRYPOINTS:
            yield "", node, {}


def scan_source(source: str, module: str = "<string>") -> list[ArrowOwner]:
    """Return arrow-bearing key-event handlers in *source* (pure AST; no Qt import).

    Comments and docstrings are ignored by ``ast.parse``. Module-level key-event handlers are
    included as owners keyed ``module:function``. A syntax error propagates (fail-closed).
    """
    tree = ast.parse(source, filename=module)
    bindings = _import_bindings(tree)
    module_functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    owners: list[ArrowOwner] = []
    for cls_name, entry, methods in _iter_key_entrypoints(tree, module_functions):
        unit = _dispatched_units(entry, methods, module_functions)
        keys = _arrow_keys(unit, bindings)
        if not keys:
            continue
        owners.append(
            ArrowOwner(
                module=module,
                cls=cls_name,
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
            raise ValueError(f"{key}: registry key must be module:Class.handler or module:function")
        module, symbol = key.split(":", 1)
        if module == "widgets.tile_deck" or module.startswith("widgets.tile_deck."):
            raise ValueError(f"tile_deck must have zero arrow-owner allowlist entries: {key}")
        if "." in symbol:
            if symbol.startswith(".") or symbol.endswith(".") or ".." in symbol:
                raise ValueError(f"{key}: registry key must name Class.handler or module:function")
        elif symbol not in KEY_ENTRYPOINTS:
            raise ValueError(f"{key}: registry key must name Class.handler or module:function")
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
# Activation auto-repeat rule (Space / Return / Enter)
# ---------------------------------------------------------------------------

_ACTIVATION_MODES = frozenset({"external-autorepeat-guard", "non-activating-accept"})


@dataclass(frozen=True)
class ActivationContract:
    """One declared activation-key consumer that does not prove its guard in-handler."""

    mode: str
    contract: str
    reason: str


@dataclass(frozen=True)
class ActivationOwner:
    """One key-event entrypoint that consumes Space/Return/Enter."""

    module: str
    cls: str
    handler: str
    line: int
    keys: frozenset[str]
    guarded: bool

    @property
    def key(self) -> str:
        return _symbol_key(self.module, self.cls, self.handler)


#: Explicit allowlist for activation-key consumers without an in-handler auto-repeat guard.
#: Empty by contract: every activation handler must suppress auto-repeat itself; an entry is a
#: documented exception (mode + contract + reason), never a way to silence a missing guard.
ACTIVATION_ALLOWLIST: dict[str, ActivationContract] = {}


def _is_accept_call(call: ast.Call) -> bool:
    """True for ``event.accept()`` / ``event.setAccepted(True)`` (a consumed key)."""
    if not isinstance(call.func, ast.Attribute):
        return False
    if call.func.attr == "accept":
        return True
    if call.func.attr == "setAccepted":
        return not (
            call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value is False
        )
    return False


def _is_activation_action(call: ast.Call) -> bool:
    """True for a call that performs the activation (emit / activate / click / trigger / toggle)."""
    if isinstance(call.func, ast.Attribute):
        name = call.func.attr
    elif isinstance(call.func, ast.Name):
        name = call.func.id
    else:
        return False
    low = name.lower()
    if low == "emit" or "activate" in low:
        return True
    return low in {"click", "trigger", "toggle", "setchecked"} or low.startswith(
        ("click", "trigger")
    )


def _repeat_state(expr: ast.AST) -> str | None:
    """Return ``'repeat'``/``'suppressed'`` for an auto-repeat predicate, else ``None``.

    ``event.isAutoRepeat()`` is the repeat state; ``not event.isAutoRepeat()`` is the suppressed
    state; boolean combinations that guarantee one of the two are recognised conservatively.
    """
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "isAutoRepeat"
    ):
        return "repeat"
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        inner = _repeat_state(expr.operand)
        if inner == "repeat":
            return "suppressed"
        if inner == "suppressed":
            return "repeat"
        return None
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        op = expr.ops[0]
        left, right = expr.left, expr.comparators[0]
        for state_expr, const_expr in ((left, right), (right, left)):
            state = _repeat_state(state_expr)
            if state is None or not isinstance(const_expr, ast.Constant):
                continue
            if not isinstance(const_expr.value, bool):
                continue
            if isinstance(op, (ast.Eq, ast.Is)):
                return "repeat" if (state == "repeat") == const_expr.value else "suppressed"
            if isinstance(op, (ast.NotEq, ast.IsNot)):
                return "repeat" if (state == "repeat") != const_expr.value else "suppressed"
        return None
    if isinstance(expr, ast.BoolOp):
        states = [_repeat_state(value) for value in expr.values]
        if isinstance(expr.op, ast.And) and "suppressed" in states:
            return "suppressed"
        if isinstance(expr.op, ast.Or) and states and all(s == "suppressed" for s in states):
            return "suppressed"
    return None


def _guard_context(funcs: list[ast.AST]) -> dict[int, bool]:
    """Map node id -> whether the node executes only when auto-repeat is suppressed."""
    guards: dict[int, bool] = {}

    def terminates(stmts: list[ast.stmt]) -> bool:
        return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break))

    def block(stmts: list[ast.stmt], guarded: bool) -> None:
        repeat_early = False
        for stmt in stmts:
            walk(stmt, guarded or repeat_early)
            if (
                isinstance(stmt, ast.If)
                and _repeat_state(stmt.test) == "repeat"
                and terminates(stmt.body)
            ):
                repeat_early = True

    def walk(node: ast.AST, guarded: bool) -> None:
        guards[id(node)] = guarded
        if isinstance(node, ast.If):
            state = _repeat_state(node.test)
            walk(node.test, guarded)
            block(node.body, guarded or state == "suppressed")
            block(node.orelse, guarded or state == "repeat")
            return
        if isinstance(node, ast.IfExp):
            state = _repeat_state(node.test)
            walk(node.test, guarded)
            walk(node.body, guarded or state == "suppressed")
            walk(node.orelse, guarded or state == "repeat")
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A nested function executes when called, not in the enclosing guard.
            block(node.body, False)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, guarded)

    for func in funcs:
        if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            block(func.body, False)
    return guards


def scan_activation_source(source: str, module: str = "<string>") -> list[ActivationOwner]:
    """Return consuming activation-key handlers in *source* (pure AST; no Qt import)."""
    tree = ast.parse(source, filename=module)
    bindings = _import_bindings(tree)
    module_functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    owners: list[ActivationOwner] = []
    for cls_name, entry, methods in _iter_key_entrypoints(tree, module_functions):
        unit = _dispatched_units(entry, methods, module_functions)
        keys = _key_names(unit, bindings, ACTIVATION_KEY_NAMES)
        if not keys:
            continue
        calls = [node for func in unit for node in ast.walk(func) if isinstance(node, ast.Call)]
        actions = [call for call in calls if _is_activation_action(call)]
        accepts = [call for call in calls if _is_accept_call(call)]
        returns_true = [
            node
            for func in unit
            for node in ast.walk(func)
            if isinstance(node, ast.Return)
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ]
        if not (actions or accepts or returns_true):
            # Ignore-only / super-delegating handlers do not consume the activation key.
            continue
        sites: list[ast.AST] = actions if actions else [*accepts, *returns_true]
        guards = _guard_context(unit)
        guarded = all(guards.get(id(site), False) for site in sites)
        owners.append(
            ActivationOwner(
                module=module,
                cls=cls_name,
                handler=entry.name,
                line=entry.lineno,
                keys=frozenset(sorted(keys)),
                guarded=guarded,
            )
        )
    return sorted(owners, key=lambda owner: (owner.key, owner.line))


def scan_activation_package(root: Path = SRC_UI) -> list[ActivationOwner]:
    """Scan every ``*.py`` under *root* for activation-key consumers (fails closed)."""
    if not root.is_dir():
        raise FileNotFoundError(f"activation scan root does not exist: {root}")
    owners: list[ActivationOwner] = []
    for path in sorted(root.rglob("*.py")):
        module = _module_id(path, root)
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RuntimeError(f"cannot read source for activation scan: {path}") from exc
        owners.extend(scan_activation_source(source, module))
    return owners


def validate_activation_registry(
    allowlist: dict[str, ActivationContract], root: Path = SRC_UI
) -> None:
    """Validate modes, contract references, reasons and module paths (fail-closed)."""
    for key, entry in allowlist.items():
        if not isinstance(entry, ActivationContract):
            raise ValueError(f"{key}: activation entry must be an ActivationContract")
        if entry.mode not in _ACTIVATION_MODES:
            raise ValueError(f"{key}: unknown activation mode {entry.mode!r}")
        if not entry.contract.strip():
            raise ValueError(f"{key}: missing contract reference")
        if not entry.reason.strip():
            raise ValueError(f"{key}: missing reason")
        if "\n" in entry.contract or "\n" in entry.reason:
            raise ValueError(f"{key}: contract and reason must be one line")
        if ":" not in key:
            raise ValueError(f"{key}: activation key must be module:Class.handler or module:function")
        module, symbol = key.split(":", 1)
        if not module or not symbol:
            raise ValueError(f"{key}: activation key must name module and symbol")
        _resolve_allowlist_module(root, module)


def find_unguarded_activations(
    owners: list[ActivationOwner],
    allowlist: dict[str, ActivationContract] | None = None,
) -> list[str]:
    """Sorted activation owners that consume Space/Return/Enter without an auto-repeat guard."""
    accepted = ACTIVATION_ALLOWLIST if allowlist is None else allowlist
    return sorted({owner.key for owner in owners if not owner.guarded and owner.key not in accepted})


def dead_activation_allowlist_entries(
    owners: list[ActivationOwner],
    allowlist: dict[str, ActivationContract] | None = None,
) -> list[str]:
    """Allowlist entries that match no UNGUARDED activation consumer (guarded ones are stale)."""
    accepted = ACTIVATION_ALLOWLIST if allowlist is None else allowlist
    unguarded = {owner.key for owner in owners if not owner.guarded}
    return sorted(key for key in accepted if key not in unguarded)


# ---------------------------------------------------------------------------
# Shortcut / key-sequence ownership (QShortcut / QKeySequence / setShortcut / QAction)
# ---------------------------------------------------------------------------

_STRING_KEY_NAMES = {
    "left": "Key_Left",
    "right": "Key_Right",
    "up": "Key_Up",
    "down": "Key_Down",
    "home": "Key_Home",
    "end": "Key_End",
    "esc": "Key_Escape",
    "escape": "Key_Escape",
    "space": "Key_Space",
    "return": "Key_Return",
    "enter": "Key_Enter",
}

_WIDGET_SCOPED_CONTEXTS = frozenset({"WidgetWithChildrenShortcut", "WidgetShortcut"})
_FORBIDDEN_SHORTCUT_CONTEXTS = frozenset({"ApplicationShortcut", "WindowShortcut"})
_REGISTERED_SHORTCUT_KEYS = frozenset({"Key_Escape"}) | ACTIVATION_KEY_NAMES


@dataclass(frozen=True)
class ShortcutBinding:
    """One AST-detected shortcut/key-sequence binding site."""

    module: str
    qualname: str
    kind: str
    line: int
    keys: frozenset[str]
    context: str | None
    object_name: str | None
    object_name_is_prefix: bool
    unresolved: bool

    @property
    def key(self) -> str:
        return f"{self.module}:{self.qualname}"


@dataclass(frozen=True)
class ShortcutContract:
    """Declared Escape/activation shortcut with its asserted widget-scoped context."""

    keys: frozenset[str]
    context: str
    object_name_prefix: str
    contract: str
    owner: str
    reason: str


#: Explicit registry of Escape/activation shortcuts (arrows/Home/End are always forbidden).
#: The single real binding is the deck panel's panel-scoped Escape (general_settings.py).
SHORTCUT_REGISTRY: dict[str, ShortcutContract] = {
    "pages.general_settings:GeneralSettingsPage.build": ShortcutContract(
        keys=frozenset({"Key_Escape"}),
        context="WidgetWithChildrenShortcut",
        object_name_prefix="deckEscape_",
        contract="projects/rve/docs/dev/NAVIGATION.md §2.5",
        owner="GeneralSettingsPage stage panel QShortcut (deckEscape_<tile_id>)",
        reason="panel-scoped Escape closes the open pipeline stage from any panel descendant and restores focus to the opener",
    ),
}


def _canonical_callee(func: ast.AST, bindings: dict[str, str]) -> str | None:
    if isinstance(func, ast.Name):
        return bindings.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _keys_from_sequence_text(text: str) -> frozenset[str]:
    keys: set[str] = set()
    for chord in text.split(","):
        for token in chord.split("+"):
            canonical = _STRING_KEY_NAMES.get(token.strip().lower())
            if canonical is not None:
                keys.add(canonical)
    return frozenset(keys)


def _resolve_key_expr(
    expr: ast.AST,
    bindings: dict[str, str],
    resolve_name,
    seen: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], bool]:
    """Resolve a key expression to ``(special keys, resolved)`` (pure AST, fail-closed)."""
    if isinstance(expr, ast.Constant):
        if isinstance(expr.value, str):
            return _keys_from_sequence_text(expr.value), True
        if expr.value is None:
            return frozenset(), True
        return frozenset(), False
    if isinstance(expr, ast.Attribute):
        if expr.attr in _SPECIAL_SHORTCUT_KEYS:
            return frozenset({expr.attr}), True
        if expr.attr.startswith("Key_"):
            return frozenset(), True
        if any(
            isinstance(sub, ast.Attribute) and sub.attr == "StandardKey"
            for sub in ast.walk(expr)
        ):
            return frozenset(), True
        return frozenset(), False
    if isinstance(expr, ast.Name):
        bound = bindings.get(expr.id, expr.id)
        if bound in _SPECIAL_SHORTCUT_KEYS:
            return frozenset({bound}), True
        if bound.startswith("Key_"):
            return frozenset(), True
        if expr.id in seen:
            return frozenset(), False
        values = resolve_name(expr.id)
        if not values:
            return frozenset(), False
        keys: set[str] = set()
        resolved = True
        for value in values:
            value_keys, value_resolved = _resolve_key_expr(
                value, bindings, resolve_name, seen | {expr.id}
            )
            keys.update(value_keys)
            resolved = resolved and value_resolved
        return frozenset(keys), resolved
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        keys: set[str] = set()
        resolved = True
        for element in expr.elts:
            element_keys, element_resolved = _resolve_key_expr(
                element, bindings, resolve_name, seen
            )
            keys.update(element_keys)
            resolved = resolved and element_resolved
        return frozenset(keys), resolved
    if isinstance(expr, ast.Call):
        callee = _canonical_callee(expr.func, bindings)
        if callee == "QKeySequence":
            if not expr.args:
                return frozenset(), True
            return _resolve_key_expr(expr.args[0], bindings, resolve_name, seen)
        if callee in {"fromString", "fromCombined"} and expr.args:
            return _resolve_key_expr(expr.args[0], bindings, resolve_name, seen)
        return frozenset(), False
    if isinstance(expr, ast.IfExp):
        body_keys, body_resolved = _resolve_key_expr(expr.body, bindings, resolve_name, seen)
        else_keys, else_resolved = _resolve_key_expr(expr.orelse, bindings, resolve_name, seen)
        return frozenset(body_keys | else_keys), body_resolved and else_resolved
    if isinstance(expr, ast.BinOp):
        left_keys, left_resolved = _resolve_key_expr(expr.left, bindings, resolve_name, seen)
        right_keys, right_resolved = _resolve_key_expr(expr.right, bindings, resolve_name, seen)
        return frozenset(left_keys | right_keys), left_resolved and right_resolved
    return frozenset(), False


def _looks_like_key_expr(expr: ast.AST, bindings: dict[str, str]) -> bool:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call) and _canonical_callee(sub.func, bindings) == "QKeySequence":
            return True
        if isinstance(sub, ast.Attribute) and (
            sub.attr in _SPECIAL_SHORTCUT_KEYS or sub.attr.startswith("Key_")
        ):
            return True
        if isinstance(sub, ast.Name):
            bound = bindings.get(sub.id, sub.id)
            if bound in _SPECIAL_SHORTCUT_KEYS or bound.startswith("Key_"):
                return True
    return False


class _ShortcutScope:
    def __init__(self, node_id: object) -> None:
        self.node_id = node_id
        self.assigns: dict[str, list[ast.expr]] = {}
        self.vars: dict[str, "_ShortcutRecord | None"] = {}
        self.loops: list[dict[str, list[ast.expr]]] = []


class _ShortcutRecord:
    def __init__(self, module: str, qualname: str, kind: str, line: int,
                 keys: frozenset[str], unresolved: bool) -> None:
        self.module = module
        self.qualname = qualname
        self.kind = kind
        self.line = line
        self.keys = keys
        self.unresolved = unresolved
        self.context: str | None = None
        self.object_name: str | None = None
        self.object_name_is_prefix = False

    def set_object_name(self, expr: ast.AST) -> None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            self.object_name = expr.value
            self.object_name_is_prefix = False
            return
        if isinstance(expr, ast.JoinedStr):
            prefix = ""
            for part in expr.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    prefix += part.value
                else:
                    break
            self.object_name = prefix
            self.object_name_is_prefix = True
            return
        self.object_name = None
        self.object_name_is_prefix = True

    def freeze(self) -> ShortcutBinding:
        return ShortcutBinding(
            module=self.module,
            qualname=self.qualname,
            kind=self.kind,
            line=self.line,
            keys=self.keys,
            context=self.context,
            object_name=self.object_name,
            object_name_is_prefix=self.object_name_is_prefix,
            unresolved=self.unresolved,
        )


class _ShortcutScanner(ast.NodeVisitor):
    """Collect QShortcut/QKeySequence/setShortcut/QAction binding sites from one module AST."""

    def __init__(self, module: str, tree: ast.Module) -> None:
        self.module = module
        self.bindings = _import_bindings(tree)
        self.parents: dict[int, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[id(child)] = parent
        self.module_assigns: dict[str, list[ast.expr]] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.module_assigns.setdefault(target.id, []).append(node.value)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                self.module_assigns.setdefault(node.target.id, []).append(node.value)
        func_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.call_sites: dict[str, list[ast.Call]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                callee = _canonical_callee(node.func, self.bindings)
                if callee in func_names:
                    self.call_sites.setdefault(callee, []).append(node)
        self.class_stack: list[str] = []
        self.func_stack: list[str] = []
        self.scopes: list[_ShortcutScope] = [_ShortcutScope("module")]
        self.pending_var: dict[int, tuple[_ShortcutScope, list[str]]] = {}
        self.consumed_key_nodes: set[int] = set()
        self.records: list[_ShortcutRecord] = []

    # -- scopes ---------------------------------------------------------------------------------

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.func_stack.append(node.name)
        scope = _ShortcutScope(id(node))
        param_names = [arg.arg for arg in node.args.posonlyargs + node.args.args]
        for index, name in enumerate(param_names):
            values = [
                call.args[index]
                for call in self.call_sites.get(node.name, [])
                if index < len(call.args)
            ]
            values.extend(
                kw.value
                for call in self.call_sites.get(node.name, [])
                for kw in call.keywords
                if kw.arg == name
            )
            if values:
                scope.assigns[name] = values
        for arg in node.args.kwonlyargs:
            values = [
                kw.value
                for call in self.call_sites.get(node.name, [])
                for kw in call.keywords
                if kw.arg == arg.arg
            ]
            if values:
                scope.assigns[arg.arg] = values
        self.scopes.append(scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()
        self.func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _qualname(self) -> str:
        parts = [*self.class_stack, *self.func_stack]
        return ".".join(parts) if parts else "<module>"

    def _resolve_name_values(self, name: str) -> list[ast.expr] | None:
        current = self.scopes[-1]
        for frame in reversed(current.loops):
            if name in frame:
                return frame[name]
        if name in current.assigns:
            return current.assigns[name]
        for outer in reversed(self.scopes[:-1]):
            for frame in reversed(outer.loops):
                if name in frame:
                    return frame[name]
            if name in outer.assigns:
                return outer.assigns[name]
        if name in self.module_assigns:
            return self.module_assigns[name]
        return None

    # -- assignments and loops ------------------------------------------------------------------

    def visit_Assign(self, node: ast.Assign) -> None:
        scope = self.scopes[-1]
        var_keys: list[str] = []
        for target in node.targets:
            var_keys.append(ast.unparse(target))
            if isinstance(target, ast.Name):
                scope.assigns.setdefault(target.id, []).append(node.value)
        if isinstance(node.value, ast.Call):
            self.pending_var[id(node.value)] = (scope, var_keys)
            for var_key in var_keys:
                scope.vars.setdefault(var_key, None)
        self.visit(node.value)
        for target in node.targets:
            if isinstance(target, (ast.Attribute, ast.Subscript)):
                self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        scope = self.scopes[-1]
        if node.value is None:
            return
        var_key = ast.unparse(node.target)
        if isinstance(node.target, ast.Name):
            scope.assigns.setdefault(node.target.id, []).append(node.value)
        if isinstance(node.value, ast.Call):
            self.pending_var[id(node.value)] = (scope, [var_key])
            scope.vars.setdefault(var_key, None)
        self.visit(node.value)

    def _expand_iterable(self, iterable: ast.expr) -> list[ast.expr] | None:
        if isinstance(iterable, (ast.Tuple, ast.List)):
            return list(iterable.elts)
        if isinstance(iterable, ast.Name):
            values = self._resolve_name_values(iterable.id)
            if values and len(values) == 1 and isinstance(values[0], (ast.Tuple, ast.List)):
                return list(values[0].elts)
        return None

    def visit_For(self, node: ast.For) -> None:
        scope = self.scopes[-1]
        frame: dict[str, list[ast.expr]] = {}
        elements = self._expand_iterable(node.iter)
        if elements is not None:
            if isinstance(node.target, ast.Name):
                frame[node.target.id] = list(elements)
            elif isinstance(node.target, (ast.Tuple, ast.List)):
                for target, element in zip(node.target.elts, elements):
                    if isinstance(target, ast.Name):
                        frame.setdefault(target.id, []).append(element)
        self.visit(node.iter)
        scope.loops.append(frame)
        for stmt in node.body:
            self.visit(stmt)
        scope.loops.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    # -- calls ----------------------------------------------------------------------------------

    def _key_arg_exprs(self, node: ast.Call, callee: str) -> list[ast.expr]:
        if callee == "QKeySequence":
            if node.args:
                return [node.args[0]]
            return [kw.value for kw in node.keywords if kw.arg in {"key", "sequence"}]
        if callee == "QShortcut":
            if node.args:
                return [node.args[0]]
            return [kw.value for kw in node.keywords if kw.arg in {"key", "sequence"}]
        if callee in {"setShortcut", "setShortcuts"}:
            if node.args:
                return list(node.args)
            return [kw.value for kw in node.keywords if kw.arg in {"shortcut", "shortcuts"}]
        if callee == "QAction":
            sources: list[ast.expr] = []
            for arg in node.args:
                if _looks_like_key_expr(arg, self.bindings):
                    sources.append(arg)
            for kw in node.keywords:
                if kw.arg in {"shortcut", "shortcuts"} or _looks_like_key_expr(kw.value, self.bindings):
                    sources.append(kw.value)
            return sources
        return []

    def _record_binding(self, node: ast.Call, callee: str,
                        pending: tuple[_ShortcutScope, list[str]] | None) -> None:
        exprs = self._key_arg_exprs(node, callee)
        if callee == "QAction" and not exprs:
            return
        for expr in exprs:
            for sub in ast.walk(expr):
                if (
                    isinstance(sub, ast.Call)
                    and _canonical_callee(sub.func, self.bindings) == "QKeySequence"
                ):
                    self.consumed_key_nodes.add(id(sub))
        keys: set[str] = set()
        resolved = bool(exprs)
        for expr in exprs:
            expr_keys, expr_resolved = _resolve_key_expr(
                expr, self.bindings, self._resolve_name_values
            )
            keys.update(expr_keys)
            resolved = resolved and expr_resolved
        record = _ShortcutRecord(
            module=self.module,
            qualname=self._qualname(),
            kind=callee,
            line=node.lineno,
            keys=frozenset(keys),
            unresolved=not resolved,
        )
        self.records.append(record)
        if pending is not None:
            scope, var_keys = pending
            for var_key in var_keys:
                scope.vars[var_key] = record

    def _is_conversion_receiver(self, call: ast.Call) -> bool:
        parent = self.parents.get(id(call))
        return (
            isinstance(parent, ast.Attribute)
            and parent.value is call
            and parent.attr in {"toString", "isEmpty", "count", "matches"}
        )

    def _handle_property(self, node: ast.Call, callee: str) -> None:
        if not isinstance(node.func, ast.Attribute):
            return
        receiver = ast.unparse(node.func.value)
        record: _ShortcutRecord | None = None
        for scope in reversed(self.scopes):
            candidate = scope.vars.get(receiver)
            if isinstance(candidate, _ShortcutRecord):
                record = candidate
                break
        if record is None:
            return
        if callee in {"setContext", "setShortcutContext"}:
            if node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Attribute):
                    record.context = arg.attr
                else:
                    record.context = ast.unparse(arg)
        elif callee == "setObjectName" and node.args:
            record.set_object_name(node.args[0])

    def visit_Call(self, node: ast.Call) -> None:
        callee = _canonical_callee(node.func, self.bindings)
        pending = self.pending_var.pop(id(node), None)
        if callee in {"QShortcut", "setShortcut", "setShortcuts", "QAction"}:
            self._record_binding(node, callee, pending)
        elif callee in {"setContext", "setShortcutContext", "setObjectName"}:
            self._handle_property(node, callee)
        elif callee == "QKeySequence":
            if id(node) not in self.consumed_key_nodes and not self._is_conversion_receiver(node):
                self._record_binding(node, callee, pending)
        self.generic_visit(node)


def scan_shortcut_source(source: str, module: str = "<string>") -> list[ShortcutBinding]:
    """Return shortcut/key-sequence binding sites in *source* (pure AST; no Qt import)."""
    tree = ast.parse(source, filename=module)
    scanner = _ShortcutScanner(module, tree)
    scanner.visit(tree)
    return sorted((record.freeze() for record in scanner.records), key=lambda b: (b.key, b.line))


def scan_shortcut_package(root: Path = SRC_UI) -> list[ShortcutBinding]:
    """Scan every ``*.py`` under *root* for shortcut bindings (fails closed)."""
    if not root.is_dir():
        raise FileNotFoundError(f"shortcut scan root does not exist: {root}")
    bindings: list[ShortcutBinding] = []
    for path in sorted(root.rglob("*.py")):
        module = _module_id(path, root)
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RuntimeError(f"cannot read source for shortcut scan: {path}") from exc
        bindings.extend(scan_shortcut_source(source, module))
    return bindings


def validate_shortcut_registry(
    registry: dict[str, ShortcutContract], root: Path = SRC_UI
) -> None:
    """Validate declared Escape/activation shortcuts (mode, contract, owner, context, reason)."""
    for key, entry in registry.items():
        if not isinstance(entry, ShortcutContract):
            raise ValueError(f"{key}: shortcut registry entry must be a ShortcutContract")
        if not entry.keys:
            raise ValueError(f"{key}: shortcut registry entry declares no keys")
        if entry.keys & ARROW_KEY_NAMES:
            raise ValueError(f"{key}: arrow/Home/End shortcuts are forbidden")
        if not entry.keys <= _REGISTERED_SHORTCUT_KEYS:
            raise ValueError(f"{key}: shortcut keys must be Escape/Space/Return/Enter")
        if entry.context not in _WIDGET_SCOPED_CONTEXTS:
            raise ValueError(
                f"{key}: context must be widget-scoped "
                f"({'/'.join(sorted(_WIDGET_SCOPED_CONTEXTS))}); "
                f"ApplicationShortcut/WindowShortcut are forbidden"
            )
        if not entry.object_name_prefix.strip():
            raise ValueError(f"{key}: missing objectName prefix")
        for field_name in ("contract", "owner", "reason"):
            value = getattr(entry, field_name)
            if not value.strip():
                raise ValueError(f"{key}: missing {field_name}")
            if "\n" in value:
                raise ValueError(f"{key}: {field_name} must be one line")
        if ":" not in key:
            raise ValueError(f"{key}: shortcut key must be module:QualName")
        module, symbol = key.split(":", 1)
        if not module or not symbol:
            raise ValueError(f"{key}: shortcut key must name module and symbol")
        _resolve_allowlist_module(root, module)


def find_shortcut_violations(
    bindings: list[ShortcutBinding],
    registry: dict[str, ShortcutContract] | None = None,
) -> list[str]:
    """Sorted violations: forbidden arrow shortcuts, unregistered/unscoped/special shortcuts."""
    accepted = SHORTCUT_REGISTRY if registry is None else registry
    if accepted:
        validate_shortcut_registry(accepted)
    violations: list[str] = []
    for binding in bindings:
        if binding.unresolved:
            violations.append(
                f"{binding.key}@{binding.line}: unresolved shortcut key expression ({binding.kind})"
            )
            continue
        arrows = binding.keys & ARROW_KEY_NAMES
        if arrows:
            violations.append(
                f"{binding.key}@{binding.line}: forbidden arrow/Home/End shortcut "
                f"{', '.join(sorted(arrows))}"
            )
            continue
        special = binding.keys & _REGISTERED_SHORTCUT_KEYS
        if not special:
            continue
        entry = accepted.get(binding.key)
        if entry is None:
            violations.append(
                f"{binding.key}@{binding.line}: unregistered Escape/activation shortcut "
                f"{', '.join(sorted(special))} — register it in SHORTCUT_REGISTRY with "
                "contract, owner, context and reason"
            )
            continue
        if entry.keys != binding.keys:
            violations.append(
                f"{binding.key}@{binding.line}: shortcut keys {sorted(binding.keys)} do not match "
                f"registered keys {sorted(entry.keys)}"
            )
            continue
        if (
            binding.context in _FORBIDDEN_SHORTCUT_CONTEXTS
            or binding.context != entry.context
            or binding.context not in _WIDGET_SCOPED_CONTEXTS
        ):
            violations.append(
                f"{binding.key}@{binding.line}: context {binding.context!r} is not the registered "
                f"widget-scoped {entry.context!r}"
            )
            continue
        if not binding.object_name or not binding.object_name.startswith(entry.object_name_prefix):
            violations.append(
                f"{binding.key}@{binding.line}: objectName {binding.object_name!r} does not start "
                f"with registered prefix {entry.object_name_prefix!r}"
            )
    return sorted(violations)


def dead_shortcut_registry_entries(
    bindings: list[ShortcutBinding],
    registry: dict[str, ShortcutContract] | None = None,
) -> list[str]:
    """Registry entries that match no real Escape/activation shortcut binding."""
    accepted = SHORTCUT_REGISTRY if registry is None else registry
    matched = {
        binding.key
        for binding in bindings
        if not binding.unresolved and (binding.keys & _REGISTERED_SHORTCUT_KEYS)
        and not (binding.keys & ARROW_KEY_NAMES)
    }
    return sorted(key for key in accepted if key not in matched)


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


def test_rve_activation_consumers_suppress_autorepeat():
    owners = scan_activation_package(SRC_UI)
    guarded = {owner.key for owner in owners if owner.guarded}
    assert {
        "widgets.tile_deck.deck:DeckTile.keyPressEvent",
        "widgets.queue_table.row:QueueRowButton.keyPressEvent",
    } <= guarded
    validate_activation_registry(ACTIVATION_ALLOWLIST)
    assert find_unguarded_activations(owners, ACTIVATION_ALLOWLIST) == []
    assert dead_activation_allowlist_entries(owners, ACTIVATION_ALLOWLIST) == []


def test_rve_shortcuts_are_registered_and_panel_scoped():
    bindings = scan_shortcut_package(SRC_UI)
    validate_shortcut_registry(SHORTCUT_REGISTRY)
    assert find_shortcut_violations(bindings, SHORTCUT_REGISTRY) == []
    assert dead_shortcut_registry_entries(bindings, SHORTCUT_REGISTRY) == []
    escapes = [
        binding
        for binding in bindings
        if binding.key == "pages.general_settings:GeneralSettingsPage.build"
        and binding.keys == frozenset({"Key_Escape"})
    ]
    assert len(escapes) == 1
    assert escapes[0].context == "WidgetWithChildrenShortcut"
    assert (escapes[0].object_name or "").startswith("deckEscape_")


def test_rve_has_no_module_level_key_event_entrypoints():
    found: list[str] = []
    for path in sorted(SRC_UI.rglob("*.py")):
        module_tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in module_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in KEY_ENTRYPOINTS:
                found.append(f"{_module_id(path, SRC_UI)}:{node.name}")
    assert found == []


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


# ---------------------------------------------------------------------------
# Synthetic selftests: module-level key entrypoints
# ---------------------------------------------------------------------------

_MODULE_EVENT_FILTER_SOURCE = """
from PySide6.QtCore import QEvent, Qt

def eventFilter(watched, event):
    if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Left:
        event.accept()
        return True
    return False
"""

_MODULE_NON_KEY_HELPER_SOURCE = """
from PySide6.QtCore import Qt

def step_for(key):
    if key == Qt.Key.Key_Left:
        return -1
    return 0
"""


def test_module_level_key_event_handler_is_reported_and_registerable():
    owners = scan_source(_MODULE_EVENT_FILTER_SOURCE, "synthetic.owner")
    assert [owner.key for owner in owners] == ["synthetic.owner:eventFilter"]
    assert owners[0].cls == ""
    assert owners[0].keys == frozenset({"Key_Left"})
    assert owners[0].ignore_only is False
    assert find_unregistered(owners, {}) == ["synthetic.owner:eventFilter"]
    allow = {"synthetic.owner:eventFilter": _contract()}
    assert find_unregistered(owners, allow) == []
    assert dead_allowlist_entries(owners, allow) == []
    # A module-level key is represented as module:function (validates against a real module path).
    validate_registry({"pages.home_page:eventFilter": _contract()})
    with pytest.raises(ValueError):
        parse_allowlist_text("pages.home_page:not_an_entrypoint | documented-key-map | ref | why\n")


def test_module_level_non_key_helper_is_not_reported():
    assert scan_source(_MODULE_NON_KEY_HELPER_SOURCE, "synthetic.owner") == []


# ---------------------------------------------------------------------------
# Synthetic selftests: activation auto-repeat
# ---------------------------------------------------------------------------

_ACTIVATION_RED_SOURCE = """
from PySide6.QtCore import Qt

class Stray(QWidget):
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.activated.emit()
            event.accept()
            return
        super().keyPressEvent(event)
"""

_ACTIVATION_GUARDED_IF_SOURCE = """
from PySide6.QtCore import Qt as Q

class Guarded(QWidget):
    def keyPressEvent(self, event):
        if event.key() in (Q.Key.Key_Space, Q.Key.Key_Return, Q.Key.Key_Enter):
            if not event.isAutoRepeat():
                self.activated.emit()
            event.accept()
            return
        super().keyPressEvent(event)
"""

_ACTIVATION_EARLY_RETURN_SOURCE = """
from PySide6.QtCore import Qt

class Early(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Return:
            if event.isAutoRepeat():
                event.accept()
                return
            self.activate()
            event.accept()
            return
        super().keyPressEvent(event)
"""

_ACTIVATION_STATIC_QKEYEVENT_SOURCE = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent as KeyEvent

class StaticGuard(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Enter:
            if not KeyEvent.isAutoRepeat(event):
                self.activated.emit()
            event.accept()
"""

_ACTIVATION_IGNORE_ONLY_SOURCE = """
from PySide6.QtCore import Qt

class Yielder(QWidget):
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            event.ignore()
            return
        super().keyPressEvent(event)
"""

_ACTIVATION_SUPER_ONLY_SOURCE = """
from PySide6.QtCore import Qt

class Plain(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Return:
            super().keyPressEvent(event)
            return
"""

_ACTIVATION_NON_ACTIVATION_SOURCE = """
from PySide6.QtCore import Qt

class ArrowOnly(QWidget):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.closed.emit()
            event.accept()
            return
        super().keyPressEvent(event)
"""


def test_activation_autorepeat_selftests_red_and_green():
    red = scan_activation_source(_ACTIVATION_RED_SOURCE, "synthetic.act")
    assert [owner.key for owner in red] == ["synthetic.act:Stray.keyPressEvent"]
    assert red[0].guarded is False
    assert red[0].keys == frozenset({"Key_Space", "Key_Return", "Key_Enter"})
    assert find_unguarded_activations(red, {}) == ["synthetic.act:Stray.keyPressEvent"]
    entry = ActivationContract(
        mode="non-activating-accept", contract="synthetic §18", reason="synthetic waiver"
    )
    allow = {"synthetic.act:Stray.keyPressEvent": entry}
    assert find_unguarded_activations(red, allow) == []
    assert dead_activation_allowlist_entries(red, allow) == []

    for source, expected in (
        (_ACTIVATION_GUARDED_IF_SOURCE, "synthetic.act:Guarded.keyPressEvent"),
        (_ACTIVATION_EARLY_RETURN_SOURCE, "synthetic.act:Early.keyPressEvent"),
        (_ACTIVATION_STATIC_QKEYEVENT_SOURCE, "synthetic.act:StaticGuard.keyPressEvent"),
    ):
        owners = scan_activation_source(source, "synthetic.act")
        assert [owner.key for owner in owners] == [expected]
        assert owners[0].guarded is True
        assert find_unguarded_activations(owners, {}) == []
        # Allowlisting an already-guarded handler is stale/misleading.
        assert dead_activation_allowlist_entries(owners, {expected: entry}) == [expected]

    for source in (
        _ACTIVATION_IGNORE_ONLY_SOURCE,
        _ACTIVATION_SUPER_ONLY_SOURCE,
        _ACTIVATION_NON_ACTIVATION_SOURCE,
    ):
        assert scan_activation_source(source, "synthetic.act") == []


def test_activation_registry_validation_fails_closed():
    valid = ActivationContract(
        mode="non-activating-accept", contract="projects/rve/docs/dev/NAVIGATION.md §2.5", reason="why"
    )
    validate_activation_registry({"pages.home_page:eventFilter": valid})
    for bad in (
        ActivationContract(mode="bogus", contract="ref", reason="why"),
        ActivationContract(mode="non-activating-accept", contract=" ", reason="why"),
        ActivationContract(mode="non-activating-accept", contract="ref", reason=" "),
    ):
        with pytest.raises(ValueError):
            validate_activation_registry({"pages.home_page:eventFilter": bad})
    with pytest.raises(ValueError):
        validate_activation_registry({"pages.missing_module:eventFilter": valid})


# ---------------------------------------------------------------------------
# Synthetic selftests: shortcut / key-sequence ownership
# ---------------------------------------------------------------------------

_SHORTCUT_ARROW_SOURCE = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut

class Arrow(QWidget):
    def _bind(self, panel):
        QShortcut(QKeySequence(Qt.Key.Key_Left), panel)
"""

_SHORTCUT_UNREGISTERED_ESCAPE_SOURCE = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut

class Esc(QWidget):
    def _bind(self, panel):
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), panel)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.setObjectName("escBind")
"""

_SHORTCUT_ACTION_ALIAS_SOURCE = """
from PySide6.QtCore import Qt as Q
from PySide6.QtGui import QAction as Act, QKeySequence as Seq

class Actions(QWidget):
    def build(self, parent):
        down = Act(parent)
        down.setShortcut(Seq(Q.Key.Key_Down))
        act = Act(Seq(Q.Key.Key_Left), parent)
        esc = Act(parent)
        esc.setShortcut("Ctrl+Esc")
"""

_SHORTCUT_STANDALONE_SEQ_SOURCE = """
from PySide6.QtCore import Qt as Q
from PySide6.QtGui import QKeySequence as Seq

SEQUENCE = Seq(Q.Key.Key_Up)
"""

_SHORTCUT_STRING_ARROW_SOURCE = """
from PySide6.QtGui import QKeySequence, QShortcut

class TextArrow(QWidget):
    def _bind(self, panel):
        QShortcut(QKeySequence("Ctrl+Left"), panel)
"""

_SHORTCUT_CONVERSION_ONLY_SOURCE = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence

class Label(QWidget):
    def _label(self, event):
        return QKeySequence(event.keyCombination()).toString()
"""

_SHORTCUT_UNRESOLVED_SOURCE = """
from PySide6.QtGui import QKeySequence, QShortcut

class Dynamic(QWidget):
    def _bind(self, panel, config):
        QShortcut(QKeySequence(config["key"]), panel)
"""

_SHORTCUT_ACTIVATION_SOURCE = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut

class SpaceBind(QWidget):
    def _bind(self, panel):
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), panel)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.setObjectName("spaceBind")
"""

_SHORTCUT_IMPORTED_KEY_ALIAS_SOURCE = """
from PySide6.QtCore import Key_Left as LEFT
from PySide6.QtGui import QKeySequence as Seq, QShortcut as SC

class Aliased(QWidget):
    def _bind(self, panel):
        SC(Seq(LEFT), panel)
"""


def _escape_source(context: str | None = "WidgetWithChildrenShortcut",
                   object_name: str | None = "deckEscape_1") -> str:
    lines = [
        "from PySide6.QtCore import Qt",
        "from PySide6.QtGui import QKeySequence, QShortcut",
        "",
        "class Synthetic(QWidget):",
        "    def build(self, panel):",
        "        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), panel)",
    ]
    if object_name is not None:
        lines.append(f'        escape.setObjectName("{object_name}")')
    if context is not None:
        lines.append(f"        escape.setContext(Qt.ShortcutContext.{context})")
    return "\n".join(lines) + "\n"


def _shortcut_contract(
    keys: frozenset[str] = frozenset({"Key_Escape"}),
    context: str = "WidgetWithChildrenShortcut",
    prefix: str = "deckEscape_",
) -> ShortcutContract:
    return ShortcutContract(
        keys=keys,
        context=context,
        object_name_prefix=prefix,
        contract="projects/rve/docs/dev/NAVIGATION.md §2.5",
        owner="synthetic stage panel",
        reason="synthetic panel-scoped shortcut",
    )


def test_shortcut_arrow_and_unregistered_bindings_fail():
    arrow = scan_shortcut_source(_SHORTCUT_ARROW_SOURCE, "synthetic.shortcuts")
    assert len(arrow) == 1
    assert arrow[0].keys == frozenset({"Key_Left"})
    arrow_violations = find_shortcut_violations(arrow, {})
    assert len(arrow_violations) == 1
    assert "forbidden arrow/Home/End shortcut" in arrow_violations[0]

    escape = scan_shortcut_source(_SHORTCUT_UNREGISTERED_ESCAPE_SOURCE, "synthetic.shortcuts")
    assert len(escape) == 1
    assert escape[0].context == "WidgetWithChildrenShortcut"
    assert escape[0].object_name == "escBind"
    violations = find_shortcut_violations(escape, {})
    assert len(violations) == 1
    assert "unregistered Escape/activation shortcut" in violations[0]

    space = scan_shortcut_source(_SHORTCUT_ACTIVATION_SOURCE, "synthetic.shortcuts")
    space_violations = find_shortcut_violations(space, {})
    assert len(space_violations) == 1
    assert "unregistered Escape/activation shortcut" in space_violations[0]


def test_registered_panel_scoped_escape_passes_and_global_contexts_fail():
    registry = {"pages.general_settings:Synthetic.build": _shortcut_contract()}
    bindings = scan_shortcut_source(_escape_source(), "pages.general_settings")
    assert len(bindings) == 1
    assert bindings[0].keys == frozenset({"Key_Escape"})
    assert bindings[0].context == "WidgetWithChildrenShortcut"
    assert bindings[0].object_name == "deckEscape_1"
    assert find_shortcut_violations(bindings, registry) == []
    assert dead_shortcut_registry_entries(bindings, registry) == []

    for forbidden in ("ApplicationShortcut", "WindowShortcut"):
        bad = scan_shortcut_source(_escape_source(context=forbidden), "pages.general_settings")
        violations = find_shortcut_violations(bad, registry)
        assert len(violations) == 1
        assert forbidden in violations[0]
        with pytest.raises(ValueError):
            validate_shortcut_registry(
                {"pages.general_settings:Synthetic.build": _shortcut_contract(context=forbidden)}
            )

    missing_context = scan_shortcut_source(_escape_source(context=None), "pages.general_settings")
    violations = find_shortcut_violations(missing_context, registry)
    assert len(violations) == 1
    assert "None" in violations[0]


def test_dead_registry_entry_and_invalid_registry_fail_closed():
    registry = {"pages.general_settings:Synthetic.build": _shortcut_contract()}
    assert dead_shortcut_registry_entries([], registry) == [
        "pages.general_settings:Synthetic.build"
    ]
    other = scan_shortcut_source(_escape_source(), "pages.general_settings")
    other_registry = {"pages.general_settings:Other.build": _shortcut_contract()}
    assert dead_shortcut_registry_entries(other, other_registry) == [
        "pages.general_settings:Other.build"
    ]

    for bad in (
        _shortcut_contract(keys=frozenset({"Key_Left"})),
        _shortcut_contract(context="ApplicationShortcut"),
        ShortcutContract(
            keys=frozenset({"Key_Escape"}),
            context="WidgetWithChildrenShortcut",
            object_name_prefix=" ",
            contract="ref",
            owner="owner",
            reason="why",
        ),
        ShortcutContract(
            keys=frozenset({"Key_Escape"}),
            context="WidgetWithChildrenShortcut",
            object_name_prefix="deckEscape_",
            contract=" ",
            owner="owner",
            reason="why",
        ),
        ShortcutContract(
            keys=frozenset({"Key_Escape"}),
            context="WidgetWithChildrenShortcut",
            object_name_prefix="deckEscape_",
            contract="ref",
            owner=" ",
            reason="why",
        ),
        ShortcutContract(
            keys=frozenset({"Key_Escape"}),
            context="WidgetWithChildrenShortcut",
            object_name_prefix="deckEscape_",
            contract="ref",
            owner="owner",
            reason=" ",
        ),
    ):
        with pytest.raises(ValueError):
            validate_shortcut_registry({"pages.general_settings:Synthetic.build": bad})


def test_shortcut_aliases_action_qkeysequence_and_strings_are_detected():
    bindings = scan_shortcut_source(_SHORTCUT_ACTION_ALIAS_SOURCE, "synthetic.shortcuts")
    keys = {key for binding in bindings for key in binding.keys}
    assert keys == frozenset({"Key_Down", "Key_Left", "Key_Escape"})
    violations = find_shortcut_violations(bindings, {})
    assert any("Key_Down" in message and "forbidden arrow" in message for message in violations)
    assert any("Key_Left" in message and "forbidden arrow" in message for message in violations)
    assert any("Key_Escape" in message and "unregistered" in message for message in violations)

    standalone = scan_shortcut_source(_SHORTCUT_STANDALONE_SEQ_SOURCE, "synthetic.shortcuts")
    assert [binding.keys for binding in standalone] == [frozenset({"Key_Up"})]
    assert any("forbidden arrow" in v for v in find_shortcut_violations(standalone, {}))

    string_arrow = scan_shortcut_source(_SHORTCUT_STRING_ARROW_SOURCE, "synthetic.shortcuts")
    assert [binding.keys for binding in string_arrow] == [frozenset({"Key_Left"})]
    assert any("forbidden arrow" in v for v in find_shortcut_violations(string_arrow, {}))

    alias = scan_shortcut_source(_SHORTCUT_IMPORTED_KEY_ALIAS_SOURCE, "synthetic.shortcuts")
    assert [binding.keys for binding in alias] == [frozenset({"Key_Left"})]
    assert any("forbidden arrow" in v for v in find_shortcut_violations(alias, {}))


def test_shortcut_conversion_is_ignored_and_unresolved_key_fails_closed():
    assert scan_shortcut_source(_SHORTCUT_CONVERSION_ONLY_SOURCE, "synthetic.shortcuts") == []

    unresolved = scan_shortcut_source(_SHORTCUT_UNRESOLVED_SOURCE, "synthetic.shortcuts")
    assert len(unresolved) == 1
    assert unresolved[0].unresolved is True
    violations = find_shortcut_violations(unresolved, {})
    assert len(violations) == 1
    assert "unresolved shortcut key expression" in violations[0]
