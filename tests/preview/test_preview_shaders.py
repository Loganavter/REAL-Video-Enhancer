"""The previewer's renderer and its baked shaders live together, and a caller can prove it without a GPU.

The regression this pins (2026-12-12): the boundary wave moved `preview_renderer.py` into `src/preview/widgets/`
and left `shaders/` behind in `src/ui/widgets/`, so `SHADER_DIR = "shaders"` resolved to a directory that did not
exist. Every offscreen test stayed green - there is no QRhi there - and the failure only appeared in a live pane, as
`FileNotFoundError: .../src/preview/widgets/shaders/hud.vert.qsb` on every frame the renderer committed.

The check is a file existence one on purpose: the pane's failure mode is "loud on the first paint", and the cheapest
thing that fails BEFORE the paint is the path arithmetic this test does.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RENDERER = ROOT / "src" / "preview" / "widgets" / "preview_renderer.py"


def _shader_dir() -> Path:
    tree = ast.parse(RENDERER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SHADER_DIR":
                    return Path(ast.literal_eval(node.value))
    raise AssertionError("preview_renderer.py has no SHADER_DIR")


def _shader_names() -> list[str]:
    tree = ast.parse(RENDERER.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_shader"
                and node.args and isinstance(node.args[0], ast.Constant)):
            names.append(str(node.args[0].value))
    return sorted(set(names))


def test_every_shader_the_renderer_loads_sits_beside_it():
    directory = RENDERER.parent / _shader_dir()
    assert _shader_names(), "the renderer's _shader() call sites are the inventory; none were found"
    missing = [name for name in _shader_names() if not (directory / name).is_file()]
    assert missing == [], (
        f"the renderer loads {missing} from {directory.relative_to(ROOT)}, which does not have them - a live pane "
        "raises on its first frame and every offscreen test stays green")
