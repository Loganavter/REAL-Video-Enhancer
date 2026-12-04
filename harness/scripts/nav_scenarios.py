"""Generate EVERY navigation scenario of the app and check it against the DECLARED rows.

Owner, 2026-12-04: "прогнал очевидный сценарий, и он не работал — ну следует сделать генератор всевозможных
сценариев", and then "я про весь интерфейс аппки имел ввиду". A hand-written walk proves one path; a keyboard bug
lives in the paths nobody chose.

WHAT A SCENARIO IS
    STATE    = every page x every inner tab x every open deck stage.
    REFERENCE = for a page state, the map `nav_map.py` derives from a LIVE dump of that same state (declared rows of
                every registered section, members ordered by x). For an open stage, the island's own declared rows
                (`deck.nav_rows()`).
    SCENARIO = (state, control, arrow) -> the MEASURED landing.
    CHECK    = the measured landing against the reference:
                 wrong        the reference names a neighbour, the arrow lands somewhere else
                 stuck        the reference names a neighbour, the arrow does not move
                 unreachable  a control of a section that no arrow path reaches from the section's entry
                 leak         (stage) the arrow lands inside the deck but outside the open surface
                 no_escape    (stage) Escape from inside does not close the panel
                 lost_opener  (stage) Escape closed it, but focus did not return to the tile
                 unowned      a focusable control that belongs to NO registered section
                 isolated     (informational) a control with no neighbour at all - nothing to walk to

Why the reference is the dump and not a rule I wrote: a rule can be bent to fit the measurement, a dumped geometry
cannot. `nav_map.py` is the same map `nav_audit.py --compare` uses, so a page finding here and a map disagreement there
are the same fact.

    python3 harness/scripts/nav_scenarios.py [--json out.json] [--only proc,settings]

Exit code 1 when a state has a defect (isolated controls are informational and do not count).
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

#: A control that owns its arrows by the toolkit's own contract is never "stuck" for staying put.
_INFORMATIONAL = {"isolated"}



def _usable(widget) -> bool:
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


def _center_x(widget) -> float:
    from PySide6.QtCore import QPoint

    return float(widget.mapToGlobal(QPoint(widget.width() // 2, 0)).x())


def _settle_widget(widget) -> None:
    """Close a dropdown the widget may have opened, so it cannot swallow the next press.

    `ComboBox.hideDropdown()` is the control's own close path (no Escape, which inside an open deck stage would close
    the CARD instead of the list - measured 2026-12-04).
    """
    try:
        if callable(getattr(widget, "hideDropdown", None)) and getattr(widget, "is_editing", lambda: False)():
            widget.hideDropdown()
    except Exception:
        pass


def _screen_state(window, widget) -> str:
    """Why the focused control is NOT on screen: "window", "viewport", or "" when it is fully visible.

    The keyboard ring and the eye disagree when focus moves into a control the user cannot see: the walk "works" in a
    matrix and the zone is unreachable in practice. The deck's stage panel is 359 px tall whatever the window does, so on
    a shorter window its lower rows (Quality Preset, the reuse switches) sit below the window's edge while the panel's
    own scroll range is 0 - nothing can bring them into view (measured 2026-12-04, owner: "в эту зону невозможно
    попасть никаким путем с клавиатуры").
    """
    if widget is None:
        return "none"
    from PySide6.QtCore import QPoint

    try:
        pos = widget.mapTo(window, QPoint(0, 0))
        width, height = widget.width(), widget.height()
    except RuntimeError:
        return "dead"
    if pos.x() < 0 or pos.y() < 0 or pos.x() + width > window.width() or pos.y() + height > window.height():
        return "window"
    # Only a pane that HOLDS the control in its own content can hide it: the deck's close button is drawn beside the
    # card's scroll area, so measuring it against that pane's viewport reported a visible button as clipped (measured
    # 2026-12-04). A pane with a different content is skipped, not used.
    area = widget.parentWidget()
    while area is not None:
        if callable(getattr(area, "viewport", None)):
            content = area.widget() if callable(getattr(area, "widget", None)) else None
            if content is not None and (content is widget or content.isAncestorOf(widget)):
                break
        area = area.parentWidget()
    if area is not None:
        viewport = area.viewport()
        try:
            vpos = widget.mapTo(viewport, QPoint(0, 0))
        except RuntimeError:
            return "dead"
        if (vpos.x() < 0 or vpos.y() < 0 or vpos.x() + width > viewport.width()
                or vpos.y() + height > viewport.height()):
            return "viewport"
    return ""


def _real_walk(app, window, start, steps: int, Qt, QTest) -> list:
    """What the USER gets: keys to the window, no programmatic focus, the focus read after every press.

    The seeded matrix sets focus before each press, so it measures the section's row model rather than the path a user
    walks in from outside. This walk starts where the user stands and records only what a key sequence actually reaches.
    """
    reached = []
    if start is not None:
        start.setFocus(Qt.FocusReason.OtherFocusReason)
        app.processEvents()
    for _ in range(steps):
        target = window.windowHandle() if window.windowHandle() is not None else window
        QTest.keyClick(target, Qt.Key.Key_Down)
        for _round in range(4):
            app.processEvents()
        focus = window.focusWidget()
        if focus is None:
            break
        reached.append(focus)
    return reached


def _nearest(row: list, reference) -> object:
    x = _center_x(reference)
    return min(row, key=lambda w: abs(_center_x(w) - x))


def _rows(spec) -> list[list]:
    """The section's live rows, filtered to what can actually take focus right now.

    A `ToolbarRowsSection` keeps ROW CONTAINERS and answers their members through `_row_focusables` (which already
    subtracts a nested island's controls); an auto section answers ready-made control rows. Both shapes reduce to a list
    of member lists here, because that is the granularity every check works at.

    A container's members are ordered by X, not by the order the widget tree happens to hold them: Left/Right is a
    HORIZONTAL move, and a container that stacks a download button above its uninstall button is one row only by
    declaration. Walking document order there jumps from a control at y=67 to one at y=459 (measured on `download`,
    2026-12-04) - the trap is the container, and the sorted order is what a user sees.
    """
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

def _expectations(rows: list[list], Qt) -> dict[int, dict[str, tuple[str, object]]]:
    """{id(widget): {key: (kind, target)}} for every interior move the row model states.

    An EDGE STATES NOTHING: a section's first/last row yields upward/downward (to the neighbour section or to its own
    parent island) and a row's last member consumes horizontally. Asserting those edges is how a generator reports a
    screen full of "stuck" for controls that are behaving exactly as designed (measured 2026-12-04: 455 of them).
    """
    out: dict[int, dict[str, tuple[str, object]]] = {}
    index_of_row = {id(row): i for i, row in enumerate(rows)}
    for i, row in enumerate(rows):
        for j, widget in enumerate(row):
            moves: dict[str, tuple[str, object]] = {}
            if j + 1 < len(row):
                moves["Right"] = ("move", row[j + 1])
            if j - 1 >= 0:
                moves["Left"] = ("move", row[j - 1])
            if i + 1 < len(rows):
                moves["Down"] = ("move", _nearest(rows[i + 1], widget))
            if i - 1 >= 0:
                moves["Up"] = ("move", _nearest(rows[i - 1], widget))
            if moves:
                out[id(widget)] = moves
    assert len(index_of_row) == len(rows)
    return out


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
    """[(tag, widgets, entry)] for every registered section and nested island, as they are right now.

    Membership is by OWNERSHIP (the section's own rows), not by a name match: `Button` is several controls and a
    name-based split silently merges the rail with the page.
    """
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


def main(argv: list[str]) -> int:
    import nav_audit as A
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    from sli_ui_toolkit.managers import NavigationManager

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json")
    parser.add_argument("--only", help="comma-separated page names to restrict the sweep")
    parser.add_argument("--stage", help="restrict stage states to this tile id (debugging one card)")
    parser.add_argument("--no-stages", action="store_true", help="skip the open-stage states")
    parser.add_argument("--sizes", default="",
                        help="comma-separated WxH windows to sweep, e.g. 1280x900,1163x700 (default: the current one)")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication([])
    graph, _builder, window = A._shell(app)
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

    # A STATE IS AN ACTION, applied immediately before its matrix is measured. The first version built the list up
    # front and measured every entry against whatever window survived at the end - 25 states with identical numbers,
    # a measurement of the last page repeated.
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

    report = []
    total = 0
    for size in sizes:
        # ALWAYS a resize, even for a single size: the live app serves a post-show resize (saved geometry), and the
        # first layout without it is compact - the deck's panel then fits by accident and the clipped layout that the
        # user actually sees is never measured (2026-12-04). `QWidget.resize` to the CURRENT size sends no event, so
        # the size is changed twice: the intermediate one is what actually re-lays the page out.
        width, height = size
        window.resize(max(1, width - 1), height)
        A.settle(app, 6)
        window.resize(width, height)
        A.settle(app, 10)
        for label, apply_state, stage_id in states:
            if len(sizes) > 1:
                label = f"{size[0]}x{size[1]}:{label}"
            apply_state()
            findings: list[dict] = []
            notes: list[dict] = []
            arcs: dict[str, dict[str, str]] = {}
            manager = NavigationManager.get_instance()

            if stage_id is None:
                # THE PAGE STATE: the reference is the dump's declared map, so a finding cites the window.
                reference = _page_reference(window, app)
                expected_by_path: dict[str, dict[str, str]] = reference["map"]
                paths = _path_index(window)
                widgets_by_path = {path: seen[0] for path, seen in paths.items() if len(seen) == 1}
                ambiguous = sum(1 for seen in paths.values() if len(seen) > 1)
                sections = _live_sections(manager)
                controls: list = []
                seen_controls: set[int] = set()
                for _tag, widgets, _entry in sections:
                    for widget in widgets:
                        if id(widget) not in seen_controls:
                            seen_controls.add(id(widget))
                            controls.append(widget)
                index_of = {id(widget): i for i, widget in enumerate(controls)}

                def _name(widget) -> str:
                    return A.label(widget, index_of.get(id(widget)))

                # MEASURE EVERY CONTROL first: the map declares moves only for the rows it can resolve, so a graph built
                # from the declared keys alone is half a graph and its reachability is meaningless (measured 2026-12-04:
                # 21 of 31 controls "unreachable" because only eight of them had a declared expectation to press).
                measured: dict[int, dict[str, object]] = {}
                # The visibility of a landing is captured AT the moment of the move: the page scrolls as the walk goes,
                # so judging every landing against the layout left at the end of the matrix reported the file row
                # "off the window" for moves that had happened while the page was scrolled elsewhere (measured
                # 2026-12-04).
                boundaries: dict[int, dict[str, str]] = {}
                for widget in controls:
                    row: dict[str, object] = {}
                    places: dict[str, str] = {}
                    for key in KEYS:
                        row[key] = A._press(app, widget, key, Qt, QTest)
                        A.settle(app, 3)
                        places[key] = _screen_state(window, row[key])
                    measured[id(widget)] = row
                    boundaries[id(widget)] = places
                    _settle_widget(widget)

                checked = 0
                for path, expected in expected_by_path.items():
                    widget = widgets_by_path.get(path)
                    if widget is None or id(widget) not in measured:
                        continue
                    for key_name, target_path in expected.items():
                        key = getattr(Qt.Key, f"Key_{key_name}")
                        # A CONTROL THAT OWNS THE ARROW is out of the ring's scope: a spin box steps its value on Up/Down
                        # and a closed combo keeps nothing. Asserting the map's row move for it reports a correct widget as
                        # stuck - the same reason the map states no horizontal expectation for a field.
                        target = widgets_by_path.get(target_path)
                        if target is None:
                            # AN AMBIGUOUS PATH IS NOT AN EXPECTATION: two unnamed siblings share the dump path, so the
                            # map cannot say WHICH one it means. Reporting "wrong" there blames the app for the map's
                            # inability to name a widget (measured 2026-12-04: every `renderPreviewBtn --Left-->` finding
                            # was this).
                            notes.append({"kind": "ambiguous_expectation", "at": _name(widget), "key": key_name})
                            continue
                        if callable(getattr(target, "verticalScrollBar", None)):
                            # The map still names a PANE as a row member; the ring never lands on one (its arrows scroll
                            # it), so the expectation cannot be asserted against a real landing.
                            notes.append({"kind": "pane_expectation", "at": _name(widget), "key": key_name})
                            continue
                        expected_name = _name(target)
                        landed = measured[id(widget)][key_name]
                        # The widget's own verdict is asked AFTER the press and only when the press did not move:
                        # trial-dispatching before a press opened a dropdown that then swallowed the following press
                        # (measured 2026-12-04: the interpolate model combo "moved" Down to the panel and Up into the page).
                        if id(landed) == id(widget) and _handles(widget, key):
                            continue
                        checked += 1
                        if landed is None:
                            continue
                        boundary = boundaries[id(widget)][key_name]
                        if boundary and id(landed) != id(widget):
                            findings.append({"kind": "off_screen", "at": _name(landed), "key": key_name,
                                             "to": _name(widget), "boundary": boundary})
                        if id(landed) == id(widget):
                            findings.append({"kind": "stuck", "at": _name(widget), "key": key_name,
                                             "to": _name(landed), "expected": expected_name})
                        elif id(landed) != id(target) and (target.isAncestorOf(landed) or landed.isAncestorOf(target)):
                            # The app entered the container's own child (or the container above it): a FINER move than the
                            # map's container-level expectation, not a disagreement (home page: Up from a link lands on the
                            # text canvas inside the pane the map names).
                            notes.append({"kind": "deeper_target", "at": _name(widget), "key": key_name,
                                          "to": _name(landed), "expected": expected_name})
                        elif id(landed) != id(target) and callable(getattr(landed, "verticalScrollBar", None)):
                            # A pane is a documented stop: its arrows scroll it, and the way out is Tab. The audit counts
                            # it apart for the same reason (`documented_scroll_panes`).
                            notes.append({"kind": "scroll_landing", "at": _name(widget), "key": key_name,
                                          "to": _name(landed)})
                        elif id(landed) != id(target):
                            findings.append({"kind": "wrong", "at": _name(widget), "key": key_name,
                                             "to": _name(landed), "expected": expected_name})

                # reachability, per declared section, from that section's entry (its first row's first member). Membership
                # is by OWNERSHIP, not by name: two controls share an objectName and a name-based split merges sections.
                for tag, section_widgets, entry in sections:
                    members = {id(w) for w in section_widgets}
                    if not members:
                        continue
                    seed = entry if entry is not None and id(entry) in members else next(iter(section_widgets), None)
                    if seed is None:
                        continue
                    seen = {id(seed)}
                    frontier = deque([seed])
                    while frontier:
                        current = frontier.popleft()
                        for landed in measured.get(id(current), {}).values():
                            # A path may pass THROUGH another section (the rail leads into the page, the page into a nested
                            # island): the question is "can the keyboard get here at all", not "without leaving home". The
                            # first version restricted hops to the section's own members and reported the transport row
                            # unreachable because Down entered the deck island on the way (measured 2026-12-04).
                            if landed is not None and id(landed) in measured and id(landed) not in seen:
                                seen.add(id(landed))
                                frontier.append(landed)
                    for widget in section_widgets:
                        if id(widget) not in seen:
                            findings.append({"kind": "unreachable", "section": tag, "at": _name(widget),
                                             "key": "-", "to": "-"})

                # A focusable control in NO section is a surface the keyboard cannot enter at all - the check the old
                # whole-window matrix could not make, because it had no notion of ownership.
                island_owners = {id(owner) for owner, _spec in _islands(manager)}
                for widget in A.focusables(window, Qt=Qt):
                    if id(widget) in seen_controls:
                        continue
                    if callable(getattr(widget, "verticalScrollBar", None)):
                        notes.append({"kind": "scroll_pane", "at": _name(widget)})
                        continue
                    if id(widget) in island_owners:
                        notes.append({"kind": "island_owner", "at": _name(widget)})
                        continue
                    if any(widget.isAncestorOf(member) for member in controls):
                        # A focusable CONTAINER of the row's own controls is not a stop: the row walks its children. It is
                        # still focusable (Tab), which is why it appears here - but it belongs to no row by design.
                        notes.append({"kind": "container", "at": _name(widget)})
                        continue
                    findings.append({"kind": "unowned", "at": _name(widget), "key": "-", "to": "-"})
                arcs = {_name(widget): {k: _name(v) for k, v in measured[id(widget)].items() if v is not None}
                        for widget in controls}
                if ambiguous:
                    notes.append({"kind": "ambiguous_paths", "count": ambiguous})

            else:
                # THE STAGE STATE: the surface is the open tile (the declaration), not the page behind it.
                deck = window.findChild(QWidget, "pipelineDeck")
                checked = 0
                _, island_spec = next(((owner, spec) for owner, spec in _islands(manager)
                                       if owner is not None and owner is deck), (None, None))
                if deck is None or island_spec is None:
                    notes.append({"kind": "no_island", "at": label})
                else:
                    deck.open(stage_id)
                    A.settle(app, 10)
                    rows = _rows(island_spec)
                    expected = _expectations(rows, Qt)
                    panel = _stage_panel(deck, stage_id)
                    measured = {}
                    for row in rows:
                        for widget in row:
                            moves = expected.get(id(widget), {})
                            landed_row = {}
                            for key_name, (kind, target) in moves.items():
                                landed = A._press(app, widget, key_name, Qt, QTest)
                                landed_row[key_name] = landed
                                checked += 1
                                if landed is None:
                                    continue
                                boundary = _screen_state(window, landed)
                                if boundary and id(landed) != id(widget):
                                    findings.append({"kind": "off_screen", "at": A.label(landed), "key": key_name,
                                                     "to": A.label(widget), "boundary": boundary})
                                if id(landed) == id(widget):
                                    if _handles(widget, getattr(Qt.Key, f"Key_{key_name}")):
                                        continue
                                    findings.append({"kind": "stuck", "at": A.label(widget), "key": key_name,
                                                     "to": A.label(landed), "expected": A.label(target)})
                                elif id(landed) != id(target):
                                    findings.append({"kind": "wrong", "at": A.label(widget), "key": key_name,
                                                     "to": A.label(landed), "expected": A.label(target)})
                                if panel is not None and deck.isAncestorOf(landed) and not panel.isAncestorOf(landed):
                                    findings.append({"kind": "leak", "at": A.label(widget), "key": key_name,
                                                     "to": A.label(landed)})
                            if not landed_row:
                                notes.append({"kind": "isolated", "at": A.label(widget)})
                            measured[id(widget)] = landed_row
                            _settle_widget(widget)

                    # reachability inside the card, from its first declared row
                    if rows:
                        seed = rows[0][0]
                        seen = {id(seed)}
                        frontier = deque([seed])
                        members = {id(w) for row in rows for w in row}
                        while frontier:
                            current = frontier.popleft()
                            for landed in measured.get(id(current), {}).values():
                                if landed is not None and id(landed) in members and id(landed) not in seen:
                                    seen.add(id(landed))
                                    frontier.append(landed)
                        for row in rows:
                            for widget in row:
                                if id(widget) not in seen:
                                    findings.append({"kind": "unreachable", "section": f"stage:{stage_id}",
                                                     "at": A.label(widget), "key": "-", "to": "-"})

                    # THE USER'S PATH, not the seeded one: from the tile the page hands focus to, Down as far as it goes.
                    # The graph above starts ON the card's close button, so it cannot see whether the card is enterable
                    # from outside, and it never asks whether the focus it proves is somewhere a person can SEE.
                    tile = deck.findChild(QWidget, f"deckTile_{stage_id}")
                    walked = _real_walk(app, window, tile, 40, Qt, QTest)
                    walked_ids = {id(w) for w in walked}
                    for index, focus in enumerate(walked):
                        boundary = _screen_state(window, focus)
                        if boundary:
                            findings.append({"kind": "off_screen_walk", "at": A.label(focus),
                                             "key": f"Down#{index + 1}", "to": "-", "boundary": boundary})
                        _settle_widget(focus)
                    for row in rows:
                        for widget in row:
                            if id(widget) not in walked_ids:
                                findings.append({"kind": "unwalked", "at": A.label(widget), "key": "Down",
                                                 "to": "-"})

                    # Escape, MEASURED: the deck installs its filter on the panel's descendants, so a key delivered to the
                    # focused inside control reaches it. The window-handle delivery is what offscreen cannot do; the
                    # filter is not the platform's business (measured 2026-12-04: direct delivery closes the panel).
                    inside = [w for row in rows for w in row if w.isVisible()]
                    if inside and panel is not None:
                        inside[0].setFocus(Qt.FocusReason.OtherFocusReason)
                        A.settle(app, 3)
                        QTest.keyClick(inside[0], Qt.Key.Key_Escape)
                        A.settle(app, 8)
                        still_open = getattr(deck, "_open", None)
                        if still_open is not None:
                            findings.append({"kind": "no_escape", "at": f"stage:{stage_id}", "key": "Escape",
                                             "to": "panel still open"})
                        else:
                            focus = window.focusWidget()
                            tile = deck.findChild(QWidget, f"deckTile_{stage_id}")
                            if tile is not None and focus is not tile:
                                findings.append({"kind": "lost_opener", "at": f"stage:{stage_id}", "key": "Escape",
                                                 "to": A.label(focus)})
                        if getattr(deck, "_open", None) is None:
                            try:
                                deck.close()
                            except Exception:
                                pass
                            A.settle(app, 4)

            defects = [f for f in findings if f["kind"] not in _INFORMATIONAL]
            total += len(defects)
            entry = {"state": label, "checked": checked, "findings": defects, "graph": arcs,
                     "notes": notes + [f for f in findings if f["kind"] in _INFORMATIONAL]}
            report.append(entry)
            kinds: dict[str, int] = {}
            for finding in defects:
                kinds[finding["kind"]] = kinds.get(finding["kind"], 0) + 1
            note_kinds: dict[str, int] = {}
            for note in entry["notes"]:
                note_kinds[note["kind"]] = note_kinds.get(note["kind"], 0) + 1
            extra = f"  notes={note_kinds}" if note_kinds else ""
            print(f"{label:26s} checks={checked:4d}  {kinds or 'clean'}{extra}", flush=True)

    for entry in report:
        for finding in entry["findings"][:8]:
            print(f"    {entry['state']:22s} {finding['kind']:11s} {finding['at']:36s} "
                  f"--{finding['key']}--> {finding['to']}  (expected {finding.get('expected', '-')})")
    print(f"\n{total} defect(s) over {len(report)} state(s)")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
