"""Every navigation state of the app, walked from the surface's entry - not seeded key by key.

The generator exists because one hand-written path proves nothing about the rest of the interface, and the first
attempt at a sweep was a scenario that did not work (measured 2026-12-04). Review of
`inv-navmap-crossing-review-2026-12-04` (2026-12-04) named the three structural faults this file used to have and this
version removes:

* the matrix seeded focus with `setFocus` before every press, so it measured the section's row model, never the path a
  user walks in from outside. The GATE is now `nav_probe.NavProbe.walk`: a real traversal from the surface's first
  VISIBLE control, all four arrows, with the path to every finding;
* visibility was read at a fixed moment, so a deferred scroll was judged before or after it happened. The probe waits
  for QUIESCENCE and records `scrolled` and the scroll range, and classifies the landing with the contract's taxonomy
  (`moved-visible`, `clipped`, `not-scrolled`, `off-window`, `no-move`, `handled-scroll`, `focus-fight`, ...);
* the declared rows came from the app's own declaration and were never crossed with geometry. The declaration is still
  compared with the measurement (that is the original sextant), and the report states both DENOMINATORS.

The reference for the declaration side is the dump (`ui_dump`) through `nav_map`, so a finding cites the window.

    PYTHONPATH="$PWD:$PWD/src:$TOOLKIT/src" python3 harness/scripts/nav_scenarios.py \
        [--sizes 1280x900,1163x700] [--only page,page] [--no-stages] [--json out.json]

The probe itself now lives in `sli_ui_toolkit.devtools.nav_probe` (the toolkit owns the navigation contract it
audits), so a run outside the app's own test environment needs the toolkit checkout's `src` on `PYTHONPATH` - the
suite gets that path from `toolkit_boot.ensure()`, a bare `python3 harness/scripts/nav_scenarios.py` does not.

Exit code 1 when a state breaks a contract invariant or reports a non-visible landing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("DISPLAY", None)

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "src"), str(ROOT / "harness" / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

KEYS = ("Down", "Up", "Left", "Right")

#: Outcomes that are findings on their own (the rest are legal or are counted separately).
#: What fails the gate. `disabled` is NOT here on purpose: a control disabled by the current state (the output row
#: before an input, a stage's parameters while the stage is off) is a FACT about the app, not a broken ring - but it is
#: counted in the denominator and printed, so the harness cannot claim "all reached" over a zone nobody can enter.
DEFECT_OUTCOMES = ("off-window", "clipped", "not-scrolled", "hidden", "occluded", "focus-fight",
                   "dead", "unreachable", "trap")


def _widget_of(target):
    """The QWidget a row member stands for.

    A row may hold the toolkit's `NavSubTarget` - a landing inside a composite control that is deliberately not a Tab
    stop, whose Qt focus lives on its `owner` (`navigation_sections.py`). Every geometry or visibility question in this
    file is about that widget, so it is resolved in ONE place: the first live probe caught `isVisible` on the target,
    and the second caught `mapToGlobal` two functions later (measured 2026-12-08, both on a real window).
    """
    if hasattr(target, "owner") and hasattr(target, "is_active"):
        return target.owner
    return target


def _usable(target) -> bool:
    """Can this row member take focus right now?

    A row may hold the toolkit's `NavSubTarget` - a landing inside a composite control that is deliberately not a Tab
    stop of its own (`navigation_sections.py`). It has no `isVisible`; the widget that carries Qt focus is its `owner`,
    so the question is asked of the owner. Measured 2026-12-08 on a real window: without this, the first visual-pairs
    state died with `'NavSubTarget' object has no attribute 'isVisible'`.
    """
    widget = _widget_of(target)
    try:
        return bool(widget is not None and widget.isVisible() and widget.isEnabled())
    except RuntimeError:
        return False


def _handles(widget, key: int) -> bool:
    """Does the widget itself want this arrow? The toolkit's trial-dispatch, not a second opinion."""
    from sli_ui_toolkit.ui.managers.navigation_sections import ToolbarRowsSection

    try:
        return bool(ToolbarRowsSection._widget_handles(key, widget))
    except Exception:
        return False


def _center_x(member) -> float:
    from PySide6.QtCore import QPoint

    widget = _widget_of(member)
    return float(widget.mapToGlobal(QPoint(widget.width() // 2, 0)).x())


def _nearest(row: list, reference) -> object:
    """The contract's vertical target: horizontal-overlap first, then centre distance (NAVIGATION.md §2.1)."""
    from PySide6.QtCore import QPoint

    ref_widget = _widget_of(reference)
    centre = ref_widget.mapToGlobal(ref_widget.rect().center()).x()

    def intervals_overlap(candidate) -> bool:
        candidate = _widget_of(candidate)
        left = candidate.mapToGlobal(QPoint(0, 0)).x()
        right = left + candidate.width()
        ref_left = centre - ref_widget.width() // 2
        return not (right < ref_left or left > ref_left + ref_widget.width())

    overlapping = [member for member in row if intervals_overlap(member)]
    pool = overlapping or row
    return min(pool, key=lambda member: abs(_center_x(member) - centre))


def _settle_widget(widget) -> None:
    """Close a dropdown the widget may have opened, so it cannot swallow the next press."""
    try:
        if callable(getattr(widget, "hideDropdown", None)) and getattr(widget, "is_editing", lambda: False)():
            widget.hideDropdown()
    except Exception:
        pass


def _rows(spec) -> list[list]:
    """The section's live rows, filtered to what can actually take focus right now."""
    visual = getattr(spec, "_visual_rows", None)
    if callable(visual):
        try:
            raw = [list(row) for row in visual()]
        except Exception:
            raw = []
        rows = [[w for w in row if _usable(w)] for row in raw]
        return [row for row in rows if row]
    try:
        walk = list(spec._walk())
    except Exception:
        return []
    rows = []
    for row, sub in walk:
        if sub is not None or row is None:
            continue
        members = spec._row_focusables(row) if callable(getattr(spec, "_row_focusables", None)) else []
        members = [w for w in members if _usable(w)]
        if members:
            rows.append(sorted(members, key=_center_x))
    return rows


def _walk_children(widget):
    from PySide6.QtWidgets import QWidget

    for child in widget.children():
        if isinstance(child, QWidget):
            yield child


def _path_index(root) -> dict[str, list]:
    """Dump paths -> widgets, built with the SAME rule `ui_dump.node`/`nav_map._walk` use."""
    index: dict[str, list] = {}

    def walk(node, ancestors: tuple[str, ...]) -> None:
        name = node.objectName() or type(node).__name__
        path = "/".join(ancestors + (name,))
        index.setdefault(path, []).append(node)
        for child in _walk_children(node):
            walk(child, ancestors + (name,))

    walk(root, ())
    return index


def _page_reference(window, app) -> dict:
    """The declared map of this exact state, from a live dump (same function the canonical dump uses)."""
    import nav_map
    from ui.devtools.ui_dump import dump_widget_tree

    app.processEvents()
    dump = dump_widget_tree(window)
    return nav_map.map_from_dump(dump)


def _islands(mgr):
    """[(owner, spec)] for every NESTED section the app registered right now (a deck, a queue card)."""
    found = []
    for _owner, spec in mgr._sections:
        try:
            walk = spec._walk()
        except Exception:
            continue
        for _row, sub in walk:
            if sub is None:
                continue
            owner = getattr(sub, "_owner", None)
            if owner is not None:
                found.append((owner, sub))
    return found


def _live_sections(mgr):
    """[(tag, widgets, entry)] for every registered section and nested island, as they are right now."""
    found = []
    for owner, spec in mgr._sections:
        found.append((getattr(spec, "_tag", "") or owner.objectName() or type(owner).__name__, spec, owner))
        for _row, sub in spec._walk():
            if sub is None:
                continue
            sub_owner = getattr(sub, "_owner", None)
            if sub_owner is not None:
                found.append((getattr(sub, "_tag", "") or sub_owner.objectName() or type(sub_owner).__name__,
                              sub, sub_owner))
    out = []
    for tag, spec, owner in found:
        rows = _rows(spec)
        widgets = [widget for row in rows for widget in row]
        out.append((tag, widgets, rows[0][0] if rows else None))
    return out


def _stage_panel(deck, tile_id: str):
    """The panel widget of an open tile: the deck child that contains the tile's own enable switch."""
    from PySide6.QtWidgets import QWidget

    probe = deck.findChild(QWidget, f"{tile_id}CheckBox")
    node = probe
    while node is not None and node is not deck:
        if node.parentWidget() is deck:
            return node
        node = node.parentWidget()
    return deck.findChild(QWidget, f"{tile_id}StagePanel")


def _section_rows(mgr) -> list[tuple[str, list[list]]]:
    """[(tag, rows)] for every registered section and island, as they are right now."""
    out = []
    for owner, spec in mgr._sections:
        out.append((getattr(spec, "_tag", "") or owner.objectName() or type(owner).__name__, _rows(spec)))
        for _row, sub in spec._walk():
            if sub is None:
                continue
            sub_owner = getattr(sub, "_owner", None)
            if sub_owner is not None:
                out.append((getattr(sub, "_tag", "") or sub_owner.objectName() or type(sub_owner).__name__, _rows(sub)))
    return out


def _declared_vs_visual(rows_by_section, name_of) -> tuple[int, list[dict]]:
    """Partition agreement: two controls in one DECLARED row must be in one VISUAL band, and vice versa.

    The third side the review demanded. Until this existed the harness only proved "the app does what the app declared"
    - the declared rows themselves were never crossed with geometry, so a container spanning two visual bands could not
    be seen as a defect. Counts every compared pair (the denominator) and reports each disagreement once.
    """
    from sli_ui_toolkit.ui.managers.nav_rows import group_visual_rows

    checked = 0
    findings: list[dict] = []
    for tag, rows in rows_by_section:
        members = [widget for row in rows for widget in row if _usable(widget)]
        if len(members) < 2:
            continue
        bands = group_visual_rows(members)
        band_of = {id(widget): index for index, band in enumerate(bands) for widget in band}
        declared_of = {id(widget): index for index, row in enumerate(rows) for widget in row if _usable(widget)}
        seen_pairs = set()
        for left in members:
            for right in members:
                if left is right:
                    continue
                key = tuple(sorted((id(left), id(right))))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                if id(left) not in band_of or id(right) not in band_of:
                    continue
                checked += 1
                same_declared = declared_of.get(id(left)) == declared_of.get(id(right))
                same_visual = band_of[id(left)] == band_of[id(right)]
                if same_declared != same_visual:
                    findings.append({"kind": "declared-vs-visual", "at": name_of(left), "key": name_of(right),
                                     "declared_same_row": same_declared, "visual_same_band": same_visual,
                                     "section": tag})
    return checked, findings


def _declared_checks(widgets_by_path, expected_by_path, published, name_of, Qt) -> tuple[int, list[dict], list[dict]]:
    """Cross the declared map with what the walk measured: `(checked, findings, notes)`."""
    findings, notes = [], []
    checked = 0
    for path, expected in expected_by_path.items():
        widget = widgets_by_path.get(path)
        if widget is None or id(widget) not in published:
            continue
        for key_name, target_path in expected.items():
            target = widgets_by_path.get(target_path)
            if target is None:
                # A shared dump path cannot name WHICH control the map means; that is the map's silence, not the app's
                # disagreement (every `renderPreviewBtn --Left-->` finding was this, measured 2026-12-04).
                notes.append({"kind": "ambiguous_expectation", "at": name_of(widget), "key": key_name})
                continue
            if callable(getattr(target, "verticalScrollBar", None)):
                notes.append({"kind": "pane_expectation", "suppression": "download-pane-member",
                              "at": name_of(widget), "key": key_name, "contract_ref": "NAVIGATION.md §2.3"})
                continue
            landed = published[id(widget)].get(key_name)
            if landed is None:
                continue
            if id(landed) == id(widget) and _handles(widget, getattr(Qt.Key, f"Key_{key_name}")):
                continue
            checked += 1
            if id(landed) == id(widget):
                findings.append({"kind": "stuck", "at": name_of(widget), "key": key_name,
                                 "to": name_of(landed), "expected": name_of(target)})
            elif id(landed) == id(target):
                continue
            elif target.isAncestorOf(landed) or landed.isAncestorOf(target):
                notes.append({"kind": "deeper_target", "suppression": "settings-container-step",
                              "at": name_of(widget), "key": key_name, "to": name_of(landed),
                              "expected": name_of(target), "contract_ref": "NAVIGATION.md §3"})
                continue
            elif callable(getattr(landed, "verticalScrollBar", None)):
                notes.append({"kind": "scroll_landing", "at": name_of(widget), "key": key_name,
                              "to": name_of(landed)})
            else:
                findings.append({"kind": "wrong", "at": name_of(widget), "key": key_name,
                                 "to": name_of(landed), "expected": name_of(target)})
    return checked, findings, notes


def main(argv: list[str]) -> int:
    import nav_audit as A
    from sli_ui_toolkit.devtools import nav_probe
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    from sli_ui_toolkit.managers import NavigationManager

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json")
    parser.add_argument("--only", help="comma-separated page names to restrict the sweep")
    parser.add_argument("--stage", help="restrict stage states to this tile id (debugging one card)")
    parser.add_argument("--no-stages", action="store_true", help="skip the open-stage states")
    parser.add_argument("--budget", type=int, default=260, help="key presses per state before the walk stops")
    parser.add_argument("--sizes", default="", help="comma-separated WxH client sizes, e.g. 1280x900,1163x700")
    parser.add_argument("--siblings", action="store_true",
                        help="also run nav_audit's seeded matrix on the SAME state list (review 6.3 control)")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication([])
    graph, _builder, window = A._shell(app)
    env = nav_probe.environment(app)
    env["window_client"] = [window.width(), window.height()]
    only = {name.strip() for name in (args.only or "").split(",") if name.strip()}

    pages = window.page_handles.menu.pages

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

    states: list[tuple[str, object, str | None]] = []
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
        if page.findChild(QWidget, "pipelineDeck") is not None and not args.no_stages:
            for tile_id in A.STAGE_IDS:
                if args.stage and tile_id != args.stage:
                    continue
                states.append((f"{name}/stage:{tile_id}", _page_state(name, 0), tile_id))

    sizes: list[tuple[int, int]] = []
    for chunk in (args.sizes or "").split(","):
        chunk = chunk.strip()
        if "x" in chunk:
            width, _, height = chunk.partition("x")
            sizes.append((int(width), int(height)))
    if not sizes:
        sizes = [(window.width(), window.height())]

    report: list[dict] = []
    total = 0
    probe = nav_probe.NavProbe(app, window, Qt, QTest)
    for size in sizes:
        # A REAL resize: `resize` to the current size sends no event, and the first (compact) layout is not the one the
        # user gets - the shell always serves a post-show resize.
        width, height = size
        window.resize(max(1, width - 1), height)
        A.settle(app, 6)
        window.resize(width, height)
        A.settle(app, 10)
        # The environment is captured at startup, when the shell is still at its build size; a report that says
        # 1280x900 for a run at 1163x700 is a record of the wrong window (measured 2026-12-04 in the first artefacts).
        env["window_client"] = [window.width(), window.height()]
        for label, apply_state, stage_id in states:
            if len(sizes) > 1:
                label = f"{width}x{height}:{label}"
            apply_state()
            if stage_id is not None:
                deck = window.findChild(QWidget, "pipelineDeck")
                if deck is not None:
                    deck.open(stage_id)
                    A.settle(app, 12)
            page = pages.stack.currentWidget()
            if page is None:
                continue
            probe.quiesce()
            entry = probe.entry_of(page)
            from PySide6.QtWidgets import QAbstractScrollArea

            traps = {tag: owner for owner, spec in _islands(NavigationManager.get_instance())
                     for tag in (getattr(spec, "_tag", "") or type(owner).__name__,)}
            traps.update({A.label(pane): pane for pane in page.findChildren(QAbstractScrollArea)})
            walked = probe.walk(page, entry, budget=args.budget, traps=traps)
            sibling = None
            if args.siblings:
                # THE CONTROL (review 6.3): the seeded matrix on the SAME state, so the two denominators sit next to each
                # other. They measure different things by construction (the matrix presses each control with a forced
                # focus; the walk presses only what a path reached), and that difference is the point of the table.
                seeded = A.audit(page, label_prefix=label)
                sibling = {
                    "seeded_controls": len(seeded.get("controls") or []),
                    "seeded_presses": sum(len(row) for row in (seeded.get("matrix") or {}).values()),
                    "seeded_findings": len(seeded.get("findings") or []),
                    "seeded_panes": seeded.get("documented_scroll_panes", 0),
                }
            restoration = None
            if stage_id is not None:
                deck_open = window.findChild(QWidget, "pipelineDeck")
                tile = deck_open.findChild(QWidget, f"deckTile_{stage_id}") if deck_open is not None else None
                ok, detail = probe.restoration(deck_open, tile)
                walked.invariants["restoration"] = ok
                restoration = detail
                if not ok:
                    walked.findings.append(("lost_opener" if "focus went" in detail else "no_escape",
                                            A.label(tile), "Escape", {"detail": detail}))
            findings = [{"kind": outcome, "at": at, "key": "", "path": path, "details": details}
                        for outcome, at, path, details in walked.findings]
            if not walked.invariants.get("reachability", True):
                findings.extend({"kind": "unreachable", "at": name, "key": "", "path": ""}
                                for name in walked.unreached)
            notes: list[dict] = []
            # The DECLARATION side: the dump's map against the edges the walk actually took.
            measured: dict[int, dict[str, object]] = {}
            for edge in walked.edges:
                if edge["from"] is not None:
                    measured.setdefault(id(edge["from"]), {})[edge["key"]] = edge["to"]
            reference = _page_reference(window, app)
            paths = _path_index(window)
            widgets_by_path = {path: seen[0] for path, seen in paths.items() if len(seen) == 1}
            name_of = lambda w: A.label(w)  # noqa: E731
            checked, declared_findings, declared_notes = _declared_checks(
                widgets_by_path, reference["map"], measured, name_of, Qt)
            findings.extend(declared_findings)
            notes.extend(declared_notes)
            visual_checked, visual_findings = _declared_vs_visual(_section_rows(NavigationManager.get_instance()), name_of)
            findings.extend(visual_findings)
            defects = [f for f in findings if f["kind"] in DEFECT_OUTCOMES or f["kind"] in ("wrong", "stuck")]
            total += len(defects)
            entry_report = {
                "state": label,
                "size": [window.width(), window.height()],
                "entry": name_of(entry) if entry is not None else None,
                "reached": walked.reached,
                "disabled": walked.disabled,
                "visible_controls": walked.total,
                "walk_steps": walked.steps,
                "declared_checks": checked,
                "sibling": sibling,
                "visual_pairs_checked": visual_checked,
                "outcomes": walked.outcomes,
                "invariants": walked.invariants,
                "exits": walked.exits,
                "restoration": restoration,
                "findings": defects,
                "notes": notes,
            }
            report.append(entry_report)
            kinds: dict[str, int] = {}
            for finding in defects:
                kinds[finding["kind"]] = kinds.get(finding["kind"], 0) + 1
            print(f"{label:34s} walk {walked.reached:2d}/{walked.total:2d} steps={walked.steps:3d} "
                  f"disabled={walked.disabled:2d} declared={checked:3d} visual-pairs={visual_checked:4d}  "
                  f"{kinds or 'clean'}  {walked.outcomes or ''}", flush=True)
            if stage_id is not None:
                deck = window.findChild(QWidget, "pipelineDeck")
                if deck is not None:
                    deck.close()
                    A.settle(app, 8)

    for entry in report:
        for finding in entry["findings"][:6]:
            print(f"    {entry['state']:34s} {finding['kind']:13s} {finding['at']:34s} "
                  f"--{finding['key']}--> {finding.get('to', '-')}  path={finding.get('path', '-')}")
    if args.siblings:
        print("\nseeded matrix (nav_audit) vs walk (nav_probe), same states:")
        print(f"  {'state':34s} {'seeded':>18s} {'walk':>18s}")
        for entry in report:
            seed = entry.get("sibling") or {}
            print(f"  {entry['state']:34s} "
                  f"{seed.get('seeded_controls', 0):3d} ctl/{seed.get('seeded_presses', 0):4d} presses/"
                  f"{seed.get('seeded_findings', 0):2d} f  "
                  f"{entry['reached']:3d}/{entry['visible_controls']:2d} reached/{entry['walk_steps']:3d} steps/"
                  f"{len(entry['findings']):2d} f", flush=True)
    print(f"\n{total} defect(s) over {len(report)} state/size pair(s)")
    print(f"environment: {env}")
    if args.json:
        Path(args.json).write_text(json.dumps({"environment": env, "states": [
            {"state": entry["state"], "size": entry.get("size"), "entry": entry["entry"],
             "sibling": entry.get("sibling"), "reached": entry["reached"], "disabled": entry.get("disabled", 0),
             "visible_controls": entry["visible_controls"], "walk_steps": entry["walk_steps"],
             "declared_checks": entry["declared_checks"], "outcomes": entry["outcomes"],
             "invariants": entry["invariants"], "exits": entry["exits"],
             "restoration": entry["restoration"], "findings": entry["findings"], "notes": entry["notes"]}
            for entry in report]}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
