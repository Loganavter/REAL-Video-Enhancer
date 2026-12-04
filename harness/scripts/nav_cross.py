"""Cross the Inspector's DECLARATION with the measure: per open deck stage, do the numbers agree?

The two halves this project now has:
  * `inspect_widget(deck)` answers the declaration - which stage is open, its own rows, how many controls it exposes
    (RVE's families live in `src/ui/devtools/inspector_families.py`);
  * the window dump (`src/ui/devtools/ui_dump.py`) answers the geometry, and the key-press audit answers what the arrows
    actually do.

This script puts the declaration next to a fresh count inside the SAME panel, which is the only comparison that means
anything: an earlier cross compared the inspector's count with a structural walk that stopped at the wrong container and
"found" a 5-vs-8 error that did not exist (measured 2026-12-04).

    python3 harness/scripts/nav_cross.py            # every stage, declared vs measured

Exit code 1 on any disagreement, so it can gate.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("DISPLAY", None)

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "src"), str(ROOT / "harness" / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def main() -> int:
    from PySide6.QtWidgets import QApplication, QWidget

    import nav_audit as A
    from sli_ui_toolkit.ui.inspector.registry import inspect_widget
    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    app = QApplication.instance() or QApplication([])
    from src.ui.devtools import inspector_families

    inspector_families.ensure()

    graph, _builder, window = A._shell(app)
    window.page_handles.menu.pages.show("proc")
    if graph is not None:
        graph.switch_page("proc")
    A.settle(app, 8)
    deck = window.findChild(QWidget, "pipelineDeck")
    if deck is None:
        print("nav_cross: no pipelineDeck on the process page")
        return 2

    failures = 0
    print(f"{'stage':12s} {'declared':>8s} {'measured':>8s}  rows")
    for tile_id in A.STAGE_IDS:
        deck.open(tile_id)
        A.settle(app, 10)
        declared = {field.name: field.value for field in inspect_widget(deck).state}
        panel = deck.tile(tile_id).panel() if deck.tile(tile_id) is not None else None
        measured = sum(1 for child in (panel.findChildren(QWidget) if panel is not None else ())
                       if accepts_keyboard_focus(child) and child.isVisible())
        want = declared.get("stage_controls")
        verdict = "" if want == measured else "  MISMATCH"
        if want != measured:
            failures += 1
        print(f"{tile_id:12s} {str(want):>8s} {measured:>8d}  {declared.get('rows')}{verdict}")
        deck.close()
        A.settle(app, 6)

    print(f"\n{failures} disagreement(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
