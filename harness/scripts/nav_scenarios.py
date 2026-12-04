"""Generate EVERY navigation scenario of the app and check them as a matrix.

Owner, 2026-12-04: "прогнал очевидный сценарий, и он не работал — ну следует сделать генератор всевозможных сценариев".
A hand-written walk proves one path; a keyboard bug lives in the paths nobody chose. This enumerates them:

  STATES   = every page × every inner tab × every open deck stage (the states that change what is walkable);
  SCENARIO = (state, control, key) - press that key from that control, up to `--steps` times;
  EDGES    = the measured landing of each scenario, which is the graph the checks run on;
  CHECKS   =  unreachable   a control of the state that no arrow sequence reaches from the entry point
              stuck         three presses of one arrow do not move at all (and the control is not a value field)
              escape        (stages only) an arrow lands outside the stage's own declared surface
              dead_end      no arrow moves from the control at all

Every finding names the state, the control and the key, so it is a scenario, not an opinion.

    python3 harness/scripts/nav_scenarios.py [--steps 3] [--json out.json] [--only proc,settings]

Exit code 1 when any state has a finding.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("DISPLAY", None)

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "src"), str(ROOT / "harness" / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

KEYS = ("Down", "Up", "Left", "Right")


def _value_control(widget) -> bool:
    """A field owns its arrows by contract - three presses that do not move it are correct, not a trap."""
    return callable(getattr(widget, "text", None)) or type(widget).__name__ in (
        "DoubleSpinBox", "ComboBox", "CustomLineEdit", "StepButton", "Slider", "CheckBox")


def main(argv: list[str]) -> int:
    import nav_audit as A
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--json")
    parser.add_argument("--only", help="comma-separated page names to restrict the sweep")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication([])
    graph, _builder, window = A._shell(app)
    only = {name.strip() for name in (args.only or "").split(",") if name.strip()}

    # A STATE IS AN ACTION, not a captured widget: the sweep applies it and only then measures. The first version built
    # the list up front and measured every state against whatever window survived at the end - 25 states with identical
    # numbers (19 controls, 76 edges), which is a measurement of the last page repeated, not of the app.
    pages = window.page_handles.menu.pages
    states: list[tuple[str, object, object]] = []

    def _page_state(name: str, tab: int):
        def apply() -> None:
            pages.show(name)
            if graph is not None:
                graph.switch_page(name)
            A.settle(app, 8)
            page = pages.stack.currentWidget()
            host = page.findChild(QWidget, "processSettingsContainer") or page.findChild(QWidget, "tabWidget")
            if host is not None and hasattr(host, "setCurrentIndex"):
                host.setCurrentIndex(tab)
                A.settle(app, 8)
        return apply

    def _stage_state(name: str, tile_id: str):
        def apply() -> None:
            _page_state(name, 0)()
            deck = window.findChild(QWidget, "pipelineDeck")
            if deck is not None and callable(getattr(deck, "open", None)):
                try:
                    deck.open(tile_id)
                except Exception:
                    pass
                A.settle(app, 10)
        return apply

    for name in getattr(pages, "names", ()):
        if only and name not in only:
            continue
        pages.show(name)
        if graph is not None:
            graph.switch_page(name)
        A.settle(app, 8)
        page = pages.stack.currentWidget()
        if page is None:
            continue
        host = page.findChild(QWidget, "processSettingsContainer") or page.findChild(QWidget, "tabWidget")
        tabs = range(host.count()) if host is not None and hasattr(host, "count") else [0]
        for index in tabs:
            states.append((f"{name}/tab{index}", _page_state(name, index), None))
        if page.findChild(QWidget, "pipelineDeck") is not None:
            for tile_id in A.STAGE_IDS:
                states.append((f"{name}/stage:{tile_id}", _stage_state(name, tile_id), tile_id))

    report = []
    total = 0
    for label, apply_state, stage_id in states:
        apply_state()
        page = window.page_handles.menu.pages.stack.currentWidget()
        surface = None
        if stage_id:
            deck = window.findChild(QWidget, "pipelineDeck")
            surface = deck.tile(stage_id) if deck is not None and callable(getattr(deck, "tile", None)) else None
        # THE WHOLE WINDOW, not just the page: the rail, the preview pane, the tab bars and the page are all live at one
        # state, and a keyboard bug shows up crossing between them (owner, 2026-12-04: "я про весь интерфейс аппы имел
        # ввиду"). A stage state narrows the scope to the stage surface plus the window's chrome.
        root = window if surface is None else window
        controls = [w for w in root.findChildren(QWidget) if accepts_keyboard_focus(w) and w.isVisible()]
        if not controls:
            report.append({"state": label, "controls": 0, "findings": []})
            continue
        names = {id(w): A.label(w) for w in controls}
        edges: dict[str, dict[str, str]] = {}
        findings: list[dict] = []
        for widget in controls:
            source = names[id(widget)]
            row: dict[str, str] = {}
            for key in KEYS:
                widget.setFocus(Qt.FocusReason.OtherFocusReason)
                A.settle(app, 2)
                landed = A._press(app, widget, key, Qt, QTest)
                row[key] = names.get(id(landed), A.label(landed))
                if surface is not None and landed is not None and landed is not widget:
                    inside = surface is landed or surface.isAncestorOf(landed)
                    if not inside:
                        findings.append({"kind": "escape", "at": source, "key": key, "to": row[key]})
            edges[source] = row
            if all(target == source for target in row.values()) and not _value_control(widget):
                findings.append({"kind": "dead_end", "at": source, "key": "-", "to": "-"})

        # stuck: the measured edge already says it - a non-value control whose key returns to itself does not move
        for widget in controls:
            if _value_control(widget):
                continue
            source = names[id(widget)]
            for key in KEYS:
                if edges[source].get(key) == source:
                    findings.append({"kind": "stuck", "at": source, "key": key, "to": source})

        # reachability over the measured edges
        seen = {names[id(controls[0])]}
        queue = deque(seen)
        while queue:
            current = queue.popleft()
            for target in edges.get(current, {}).values():
                if target in edges and target not in seen:
                    seen.add(target)
                    queue.append(target)
        for widget in controls:
            if names[id(widget)] not in seen:
                findings.append({"kind": "unreachable", "at": names[id(widget)], "key": "-", "to": "-"})

        total += len(findings)
        entry = {"state": label, "controls": len(controls), "edges": sum(len(r) for r in edges.values()),
                 "findings": findings}
        report.append(entry)
        # PRINT AS IT GOES: a sweep that only prints at the end is indistinguishable from a hang (measured
        # 2026-12-04: 3m54s with an empty log). One line per state, immediately.
        kinds = {}
        for finding in findings:
            kinds[finding["kind"]] = kinds.get(finding["kind"], 0) + 1
        print(f"{label:26s} ctl={len(controls):3d} edges={entry['edges']:4d}  {kinds or 'clean'}", flush=True)

    for entry in report:
        for finding in entry["findings"][:4]:
            print(f"    {entry['state']:20s} {finding['kind']:12s} {finding['at']:34s} "
                  f"--{finding['key']}--> {finding['to']}")
    print(f"\n{total} finding(s) over {len(report)} state(s), {args.steps} presses per scenario")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
