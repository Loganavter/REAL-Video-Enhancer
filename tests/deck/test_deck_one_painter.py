"""One painter of the card's form, enforced by EXISTENCE - not by a runtime self-report.

The deck fades a card's form by compositing a picture of it (`_PanelSnapshot`) at an opacity. Everything the deck
records about itself (`paint_violations`, `alpha_trace`, the mask it applies) is bookkeeping: it agrees with itself
while the screen shows something else, and that is exactly how the fade was green in the harness for a day while the
live form painted at full opacity underneath (Qt 6.12: `setMask(QRegion())` does not stop a widget's CHILDREN from
painting).

So the mechanism is pinned the other way round - by the SOURCE: there may be exactly one place that keeps a picture of
the form, exactly one place that shows it, and no offscreen-opacity pass that could paint the form a second time. A
new painter therefore fails this test the moment the file exists, before any run can look plausible.

Precedent: `harness/docs/CODE_PATTERNS.md` - "one producer per pane, enforced by existence; the strip tests fail on
the module existing".
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "widgets" / "tile_deck"


def _modules() -> dict[Path, ast.Module]:
    assert PACKAGE.is_dir(), f"the deck package is missing at {PACKAGE}"
    return {path: ast.parse(path.read_text(encoding="utf-8")) for path in sorted(PACKAGE.glob("*.py"))}


def _classes(module: ast.Module) -> dict[str, ast.ClassDef]:
    return {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}


def _owner_class(module: ast.Module, node: ast.AST) -> str | None:
    """The name of the class a node lives in (the deck's painting is per class; a module-level helper has none)."""
    for cls in (candidate for candidate in module.body if isinstance(candidate, ast.ClassDef)):
        for child in ast.walk(cls):
            if child is node:
                return cls.name
    return None


def _dotted(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:                                    # pragma: no cover - defensive for exotic nodes
        return ""


def test_the_form_has_exactly_one_painter_by_existence():
    modules = _modules()

    # 1. the shared picture type (toolkit SnapshotAlphaOverlay) has no local copy, and exactly one place constructs it
    snapshot_classes = [(path, cls) for path, module in modules.items()
                        for cls in (node for node in module.body if isinstance(node, ast.ClassDef))
                        if cls.name in {"_PanelSnapshot", "SnapshotAlphaOverlay"}]
    assert not snapshot_classes, (
        f"the picture type is the shared SnapshotAlphaOverlay, not a local class: {[str(p) for p, _ in snapshot_classes]}")

    constructions = [(path, node) for path, module in modules.items()
                     for node in ast.walk(module)
                     if isinstance(node, ast.Call) and _dotted(node.func) == "SnapshotAlphaOverlay"]
    assert len(constructions) == 1, (
        "the form's picture must be constructed in exactly one place; found "
        f"{[(str(p), node.lineno) for p, node in constructions]}")

    # 2. exactly one place that SHOWS it (a second show() is a second painter)
    shows = [(path, node) for path, module in modules.items()
             for node in ast.walk(module)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "show" and _dotted(node.func.value) == "self._snapshot"]
    assert len(shows) == 1, (
        "the picture is shown in exactly one place; found "
        f"{[(str(p), node.lineno) for p, node in shows]}")

    # 3. nobody in the deck keeps a picture of the form (SnapshotAlphaOverlay owns its pixmap in the toolkit helper)
    picture_stores = [(path, module, node) for path, module in modules.items()
                      for node in ast.walk(module)
                      if isinstance(node, ast.Attribute) and node.attr == "_pixmap"
                      and isinstance(node.ctx, ast.Store)]
    strangers = [(str(path), node.lineno, _owner_class(module, node))
                 for path, module, node in picture_stores]
    assert not strangers, f"a second place keeps a picture of the form: {strangers}"

    # 4. nobody in the deck DRAWS a picture of the form
    draws = [(path, module, node) for path, module in modules.items()
             for node in ast.walk(module)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "drawPixmap"
             and any(_dotted(argument) == "self._pixmap" for argument in node.args)]
    strangers = [(str(path), node.lineno, _owner_class(module, node))
                 for path, module, node in draws]
    assert not strangers, (
        f"a second painter draws the form's picture: {strangers} - the card's form has one painter, by existence")

    # 5. an opacity effect may exist ONLY as a full suppression (opacity 0). At any other opacity it renders the form
    #    a second time through an offscreen pass - a second painter by construction, invisible to the deck's own
    #    bookkeeping - and it must never be the thing that carries the fade.
    effects = [(path, module, node) for path, module in modules.items()
               for node in ast.walk(module)
               if isinstance(node, ast.Call) and _dotted(node.func) == "QGraphicsOpacityEffect"]
    assert len(effects) == 1, (
        "exactly one opacity effect exists (the suppression of the live form); found "
        f"{[(str(p), node.lineno) for p, _m, node in effects]}")
    datasets = [(str(path), node.lineno, arg.value) for path, module, _effect in effects
                for node in ast.walk(module)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setOpacity"
                for arg in node.args[:1] if isinstance(arg, ast.Constant)]
    assert datasets and all(value == 0.0 for _p, _l, value in datasets), (
        f"an opacity effect in the deck may only be set to 0.0 (a suppression), found {datasets}")


def test_the_one_painter_is_the_picture_and_not_the_live_form():
    """The single painter is the shared picture type; the live form is a plain QWidget the deck never draws itself."""
    from sli_ui_toolkit.ui.widgets.helpers import snapshot_alpha

    module = _modules()[PACKAGE / "deck.py"]
    classes = _classes(module)
    assert "_PanelSnapshot" not in classes, "the deck uses SnapshotAlphaOverlay instead of a local copy"
    imported = [alias for node in ast.walk(module)
                if isinstance(node, ast.ImportFrom)
                and node.module == "sli_ui_toolkit.ui.widgets.helpers.snapshot_alpha"
                for alias in node.names]
    assert any(alias.name == "SnapshotAlphaOverlay" for alias in imported), (
        "the deck imports the shared SnapshotAlphaOverlay helper")
    helper_module = ast.parse(Path(snapshot_alpha.__file__).read_text(encoding="utf-8"))
    helper_classes = _classes(helper_module)
    assert "SnapshotAlphaOverlay" in helper_classes
    snapshot = helper_classes["SnapshotAlphaOverlay"]
    paint_events = [node for node in snapshot.body if isinstance(node, ast.FunctionDef) and node.name == "paintEvent"]
    assert len(paint_events) == 1, "the picture type paints in exactly one place"
    body = ast.dump(paint_events[0])
    assert "drawPixmap" in body
    assert "setOpacity" in body, "the picture is what carries the fade's alpha"


@pytest.mark.parametrize("module_name", ["deck"])
def test_the_deck_does_not_grab_the_window_background_for_the_picture(module_name):
    """`grab()` fills a widget's unpainted parts with the WINDOW background - the page, inside the card.

    The picture must come from a render into a transparent pixmap (so the card's own plate shows through), never from
    `QWidget.grab()` of the transparent scroller/form. This is a source-level rule because the mistake is invisible:
    the picture looks plausible and is wrong (owner decision 2026-12-06).
    """
    module = _modules()[PACKAGE / f"{module_name}.py"]
    grabs = [(node.lineno, _dotted(node.func)) for node in ast.walk(module)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "grab"]
    offenders = [(line, name) for line, name in grabs if name not in {"self.grab"}]
    assert not offenders, (
        f"the form's picture must not be grabbed from a transparent widget: {offenders}")
