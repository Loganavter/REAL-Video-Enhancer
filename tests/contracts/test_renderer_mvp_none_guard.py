"""No renderer path may consume `scene.original_mvp` unless it knows the mvp exists.

`PreviewScene.original_mvp is None` is the documented "no source picture to place" (preview_renderer.py's scene
docstring), and the DRAW already refused that case - but the uniform upload did not, so a pane standing on a source-only
picture raised, once per frame, inside `QRhiWidget.render()`:

    File ".../preview_renderer.py", line 597, in _render_original_only
        updates.updateDynamicBuffer(self._original_uniforms, 0, 64, _floats(scene.original_mvp))
    TypeError: 'NoneType' object is not iterable                       (owner's console, 2026-12-02)

The fix wraps both upload blocks (`_render_original_only` and the pair path) in `if scene.original_mvp is not None:`. A
renderer cannot be driven without a QRhi in a test, so the guard itself is what is pinned: every use of
`scene.original_mvp` as a VALUE must sit under an `if` that tests it. The two `is not None` TESTS in the draw conditions
are of course allowed - this looks at the arguments of a call, not at comparisons.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
_SOURCE = _REPO / "src" / "preview" / "widgets" / "preview_renderer.py"


def _uses_mvp_as_value(node: ast.AST) -> bool:
    """A `scene.original_mvp` that is READ (an argument, an iterable) rather than compared."""
    if isinstance(node, ast.Attribute) and node.attr == "original_mvp":
        return True
    return False


def _guarded_by_mvp(ancestors: list[ast.AST]) -> bool:
    for ancestor in ancestors:
        if isinstance(ancestor, ast.If):
            for test_node in ast.walk(ancestor.test):
                if isinstance(test_node, ast.Attribute) and test_node.attr == "original_mvp":
                    return True
    return False


def test_every_use_of_the_original_mvp_is_behind_its_own_guard():
    tree = ast.parse(_SOURCE.read_text())
    offenders = []

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.stack: list[ast.AST] = []

        def generic_visit(self, node):
            self.stack.append(node)
            super().generic_visit(node)
            self.stack.pop()

        def visit_Call(self, node: ast.Call):
            for arg in list(node.args) + [keyword.value for keyword in node.keywords]:
                if _uses_mvp_as_value(arg) and not _guarded_by_mvp(self.stack):
                    offenders.append((node.lineno, ast.unparse(node)[:120]))
            self.generic_visit(node)

    Visitor().visit(tree)
    assert not offenders, (
        "a renderer call consumes scene.original_mvp without the guard - a None mvp then raises TypeError inside "
        f"QRhiWidget.render(): {offenders}"
    )


def test_the_guard_is_where_the_owner_crash_was():
    """The two blocks that crashed are the ones carrying the guard (a rename must move it, not drop it)."""
    text = _SOURCE.read_text()
    assert text.count("if scene.original_mvp is not None:") >= 2, (
        "the two original-uniform uploads (original-only and the pair path) must both be guarded")
