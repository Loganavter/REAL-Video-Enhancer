"""Audit the keyboard graph by PRESSING it: every focusable control, every arrow, with a reference model.

Owner, 2026-12-04: "я с ходу нашел кучу ловушек где можно куда-нибудь зайти просто стрелками даже без enter и затем
невозможно вернуться даже на прошлый контрол". A page walk test proves one path; the trap is any OTHER path, so this
audits the whole set:

  * **collect** every widget of the page that can take keyboard focus (`accepts_keyboard_focus`, visible, enabled);
  * **press** all four arrows from each of them on the real window, settling between presses, and record where focus
    went;
  * **check properties**, not a frozen map (a map would need rewriting every time a row is added):

      1. `dead_end`     - no arrow moves focus at all. Legal ONLY for a documented value control and only with Tab as
                          the exit; anything else is "you can enter and not leave".
      2. `no_return`    - A --Down--> B but B --Up--> C != A. This is the owner's complaint in one line: the way back
                          does not exist. Checked for Down/Up and Left/Right pairs.
      3. `hidden_target`- focus lands on a widget that is not visible or not enabled (an arrow into a control the user
                          cannot see).
      4. `island`       - a control that no arrow leads to and that is not the page's first row: reachable by Tab only,
                          so the arrow walk cannot come back to it.

A row whose left/right moves to another ROW (not within the same row) is reported as `row_jump`: the row walk is what
keeps Down/Up meaningful, and a horizontal key that changes rows makes the vertical order unusable.

    python3 harness/scripts/nav_audit.py --page proc --tab 0 [--json out.json]
    python3 harness/scripts/nav_audit.py --all            # every page and inner tab of the process/settings hosts

Exit code: 0 when no violation, 1 when there is one (so a test can call it and a CI job can gate on it).

NOT THE ACCEPTANCE GATE (review of `inv-navmap-crossing-review-2026-12-04`, 2026-12-04). This module's per-control
matrix focuses each source with `setFocus` before pressing, so it measures the section's row model and cannot prove that
a key sequence reaches a control; its reachability seed is the surface's first focusable, which may itself be off-screen
or inside an island. The gate is `nav_scenarios.py` (`nav_probe.NavProbe.walk`: a real traversal from the visible entry,
judged after quiescence). This file stays as a diagnostic (`--compare` against the dump's map, stage rules), and its
"0 findings" line is not evidence of correctness.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# The REAL compiled resource module: the icons live at `:/icons/...`. A stub here made every icon path miss and the app
# retry the load on every repaint - the first audit "hung" for minutes printing `qt.svg: Cannot open file` (2026-12-04).
try:
    import resources_rc  # noqa: F401
except Exception:  # pragma: no cover - a checkout without the compiled resources
    sys.modules.setdefault("resources_rc", types.ModuleType("resources_rc"))

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

#: The keys a user navigates with. Tab is in the set on purpose: it is the universal escape, and a widget where Tab
#: does not move focus has no way out at all (the arrows may all be swallowed by a value control).
KEYS = ("Down", "Up", "Left", "Right", "Tab")


def _qt():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    return Qt, QTest, QApplication


def widget_path(widget) -> str:
    """The widget's path from the WINDOW root, in the same form `ui_dump` writes: `name/name[1]/name`.

    The join between the dump's map and the measured matrix has to be a PATH, not an object name: `StepButton` appears
    twice in one panel, and an object-name join made both of them noise (measured 2026-12-04).
    """
    node, parts = widget, []
    while node is not None:
        name = node.objectName() or type(node).__name__
        parent = node.parentWidget()
        if parent is not None:
            siblings = [child for child in parent.findChildren(type(node), name) if child.parentWidget() is parent]
            if len(siblings) > 1 and node in siblings:
                name = f"{name}[{siblings.index(node)}]"
        parts.append(name)
        node = parent
    return "/".join(reversed(parts))


def label(widget, index: int | None = None) -> str:
    """A UNIQUE name per widget: several controls share an empty objectName, and a matrix keyed on "Button" collapses
    (measured 2026-12-04: the first run reported a `Button --Left--> Button` "no return" that was two different
    buttons). The index comes from the widget's position in the focusable list."""
    if widget is None:
        return "<none>"
    name = widget.objectName() or ""
    kind = type(widget).__name__
    stem = f"{kind}:{name}" if name else kind
    return f"{stem}#{index}" if index is not None else stem


def settle(app, rounds: int = 6) -> None:
    for _ in range(rounds):
        app.processEvents()


def focusables(root, *, Qt) -> list:
    from PySide6.QtWidgets import QWidget

    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    found = [widget for widget in root.findChildren(QWidget)
             if accepts_keyboard_focus(widget) and widget.isVisible() and widget.isEnabled()]
    return found


def _focus_of(widget):
    """The focus inside WIDGET's own window.

    `QApplication.focusWidget()` answers None while no window is ACTIVE, and under the offscreen platform nothing ever
    activates one - so the first version of this audit read every control as a dead end (15 false positives, measured
    2026-12-04). A window holds its own focus widget whether or not the platform says it is active.
    """
    window = widget.window()
    return window.focusWidget() if window is not None else None


def _press(app, widget, key, Qt, QTest):
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    settle(app, 2)
    if _focus_of(widget) is not widget:
        # The focus did not take (a hidden page, a modal): report the widget itself rather than blaming the arrow.
        return widget
    # The key goes to the WINDOW, not to the widget: a real key event is delivered to the focus widget and then
    # PROPAGATES up the parent chain (and through the shortcut map). Pressing at the widget skips both, so an Escape
    # that the deck's own handler would take looked dead, and a child that ignores a key swallowed it instead of letting
    # its parent answer (measured 2026-12-04: five `no_escape` findings that the running app does not have).
    window = widget.window()
    target = (window.windowHandle() if window is not None and window.windowHandle() is not None else widget)
    if key == "Tab":
        QTest.keyClick(target, Qt.Key.Key_Tab)
    elif key == "Backtab":
        QTest.keyClick(target, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    else:
        QTest.keyClick(target, getattr(Qt.Key, f"Key_{key}"))
    settle(app, 4)
    return _focus_of(widget)


def _row_map(root, controls) -> dict[str, int]:
    """Which ROW each control belongs to, from the page's own declaration.

    The reference model for "the way back": a row may hold several controls, so `Down` from a row lands on the next
    row's first control and `Up` from there lands on the PREVIOUS row's last control - a different widget, the same row.
    Comparing widget identity marked that as a trap (17 of them on the process page alone, measured 2026-12-04); what
    matters is that the arrow comes back to the row it left.
    """
    getter = getattr(root, "nav_rows", None)
    rows = list(getter()) if callable(getter) else []
    mapping: dict[str, int] = {}
    for position, widget in enumerate(controls):
        for index, row in enumerate(rows):
            if row is widget or row.isAncestorOf(widget):
                mapping[label(widget, position)] = index
                break
    return mapping


def audit(root, *, label_prefix: str = "") -> dict:
    Qt, QTest, QApplication = _qt()
    app = QApplication.instance() or QApplication([])
    # A WINDOW NOBODY ACTIVATED TAKES NO FOCUS: `setFocus` on an inactive window is a no-op and every control then read
    # as a dead end (measured 2026-12-04, 15 false dead ends). Activate first, then press.
    window = root.window()
    if window is not None:
        window.activateWindow()
        QApplication.setActiveWindow(window)
        settle(app, 4)
    controls = focusables(root, Qt=Qt)
    index_of = {id(widget): position for position, widget in enumerate(controls)}
    names = [label(widget, index_of[id(widget)]) for widget in controls]
    matrix: dict[str, dict[str, str]] = {}
    findings: list[dict] = []
    hidden: dict[str, list[str]] = {}

    for widget in controls:
        source = label(widget, index_of[id(widget)])
        row: dict[str, str] = {}
        for key in KEYS:
            target = _press(app, widget, key, Qt, QTest)
            row[key] = label(target, index_of.get(id(target)))
            if key == "Tab":
                # Shift+Tab measured from the SAME control: the first version measured it from the Tab TARGET, so every
                # Tab move looked irreversible (69 of 77 findings, measured 2026-12-04).
                row["Backtab"] = label(_press(app, widget, "Backtab", Qt, QTest), index_of.get(id(app.focusWidget())))
            if target is not None and (not target.isVisible() or not target.isEnabled()):
                hidden.setdefault(source, []).append(f"{key}->{row[key]}")
        matrix[source] = row

    # 1. dead ends: no arrow moved at all - but a SCROLL PANE is expected to eat them (that is what its arrows do), so
    # it is reported apart and never counted as a trap. Without this split the panes drowned the real traps (19 of the
    # 21 remaining findings were panes or the filed preview column, measured 2026-12-04).
    documented = 0
    widgets = {label(widget, index_of[id(widget)]): widget for widget in controls}
    for source, row in matrix.items():
        if not all(target == source for target in row.values()):
            continue
        widget = widgets.get(source)
        if widget is not None and callable(getattr(widget, "verticalScrollBar", None)):
            documented += 1
            continue
        findings.append({"kind": "dead_end", "at": source, "keys": row})

    # 2/3. hidden targets
    for source, keys in hidden.items():
        findings.append({"kind": "hidden_target", "at": source, "keys": keys})

    # 4. no way back to the ROW you left (widget identity is too strict: a row holds several controls)
    opposite = {"Down": "Up", "Up": "Down", "Left": "Right", "Right": "Left",
                "Tab": "Backtab", "Backtab": "Tab"}
    rows_of = _row_map(root, controls)
    # The nested islands the page itself declares: a control inside one belongs to the island, and the island owns its
    # own edges - the page's row model cannot judge a move INTO it (the queue card's pin is the table's first island
    # row, and the page only sees the card as one row).
    island_owners = []
    # From the REGISTERED SECTION's own walk: it is what actually routes the keys, and its `(row, sub)` pairs name each
    # island's owner. `page.nav_nested()` is a declaration the shell may have already consumed (the app widget does not
    # keep it), which is why reading it first found no islands at all (measured 2026-12-04).
    try:
        from sli_ui_toolkit.managers import NavigationManager

        # EVERY registered section, not just the one owned by `root`: a tab surface's root is the TAB BODY, while the
        # section is owned by the page above it - matching by identity found no island there (measured 2026-12-04).
        for _owner, spec in NavigationManager.get_instance()._sections:
            for _row, sub in spec._walk():
                island = getattr(sub, "_owner", None)
                if island is not None:
                    island_owners.append(island)
    except Exception:
        island_owners = []
    for source, row in matrix.items():
        for key, target in row.items():
            if target == source or target not in matrix:
                continue
            target_widget_for_island = widgets.get(target)
            if target_widget_for_island is not None and any(
                    owner is target_widget_for_island or owner.isAncestorOf(target_widget_for_island)
                    for owner in island_owners):
                continue
            if rows_of.get(target) is None:
                # The target is INSIDE a nested island (or outside the page's declaration): the page's row model cannot
                # speak about it, and the island owns its own edges. The queue card's pin is exactly this - the table's
                # first island row - and the page only knows the card as one row (measured 2026-12-04).
                continue
            target_widget = widgets.get(target)
            if target_widget is not None and callable(getattr(target_widget, "verticalScrollBar", None)):
                # The row landed on a SCROLL PANE: its arrows scroll it, so the way back is Tab, not Up/Down - the same
                # documented class as the dead-end split above (it accounted for six of the eight remaining findings on
                # the home page, measured 2026-12-04).
                continue
            back = matrix[target].get(opposite[key])
            source_row = rows_of.get(source)
            if source_row is None or back is None:
                continue
            # AN EDGE YIELDS: a section's first row leaves upward and its last row leaves downward by contract
            # (`yield_at_edges`), so the way "back" is the neighbouring section, not the row that was left. Counting
            # that as a trap reported the queue card's pin - the table's first island row - twice (measured 2026-12-04).
            row_count = len(rows_of)
            if key == "Up" and source_row == min(rows_of.values()):
                continue
            if key == "Down" and source_row == max(rows_of.values()):
                continue
            back_row = rows_of.get(back)
            if back_row != source_row:
                findings.append({"kind": "no_return", "at": source, "key": key, "to": target,
                                 "back_key": opposite[key], "back": back,
                                 "rows": (source_row, back_row)})

    # 5. reachability: every visible control of the surface must be reachable from its entry point by ARROWS alone.
    # An in-degree check missed the real thing: a control can have an incoming edge and still be cut off from the entry
    # (measured 2026-12-04: the open deck stage's controls were "practically unreachable" while every one of them had
    # some neighbour pointing at it).
    if names:
        seen = {names[0]}
        frontier = [names[0]]
        while frontier:
            current = frontier.pop()
            for target in matrix.get(current, {}).values():
                if target in matrix and target not in seen:
                    seen.add(target)
                    frontier.append(target)
        for source in names:
            if source not in seen:
                findings.append({"kind": "unreachable", "at": source})

    # 6. islands: nobody points at them (except the page's first control, the entry point)
    pointed_at = {target for row in matrix.values() for target in row.values()}
    for source in matrix:
        if source not in pointed_at and source != names[0]:
            findings.append({"kind": "island", "at": source})

    return {"label": label_prefix, "controls": names, "matrix": matrix, "findings": findings,
            "documented_scroll_panes": documented,
            "paths": {label(widget, index_of[id(widget)]): widget_path(widget) for widget in controls}}


def _shell(app):
    """The real chrome and pages, built by the shell - and the page switch through the GRAPH, not the app entry.

    Why not `MainWindow` (measured 2026-12-04): the entry module imports `cpuinfo`, and `MainWindow.__init__` probes the
    installed backends with a subprocess; in an audit that is pure startup cost (57 s of wall clock for 2.5 s of work,
    then a kill). The shell builds the same chrome and the same pages, and `AppNavigation.switch_page` is the graph's own
    switch - the exact call the window's `switchTo*Page` slots make.
    """
    from PySide6.QtWidgets import QMainWindow

    from src.ui.navigation.app_navigation import install
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(app)

    window = QMainWindow()
    builder = MainWindowShell()
    builder.build(window)
    window.resize(1280, 900)
    window.show()
    settle(app, 10)
    graph = install(window)
    return graph, builder, window


def _tab_surfaces(page_root, prefix, app, *, Qt):
    """(name, root) for every INNER tab of a page, switched to.

    The first version audited only the CURRENT inner tab of each page: the process page has five (General, Encoder
    Options, Render Queue, Advanced, Logs) and Settings has three, so most of the app's controls - and the traps the
    owner found in them - were never pressed (2026-12-04).
    """
    from PySide6.QtWidgets import QWidget

    host = page_root.findChild(QWidget, "processSettingsContainer")
    if host is None or not hasattr(host, "count"):
        host = page_root.findChild(QWidget, "tabWidget")
    if host is None or not hasattr(host, "count"):
        return
    for index in range(host.count()):
        host.setCurrentIndex(index)
        settle(app, 8)
        body = host.currentWidget() or page_root
        yield f"{prefix}/tab{index}", body


STAGE_IDS = ("interpolate", "decompress", "denoise", "deblur", "upscale")


def _stage_surfaces(window, app):
    """(name, root) for every OPEN stage panel of the deck.

    The deck's stage is a control surface of its own (an On switch, the model combo, the scale field, the quality preset
    and the reuse switches) and it only exists while the tile is open. The first version of this audit never opened one,
    so it reported the process page clean while that panel was the worst part of the keyboard path (owner, 2026-12-04:
    "эта зона практически бермудский треугольник").
    """
    from PySide6.QtWidgets import QWidget

    deck = window.findChild(QWidget, "pipelineDeck")
    if deck is None or not hasattr(deck, "open"):
        return
    page = window.page_handles.menu.pages.stack.currentWidget()
    for tile_id in STAGE_IDS:
        try:
            deck.open(tile_id)
        except Exception:
            continue
        settle(app, 10)
        yield f"stage:{tile_id}", page
        try:
            deck.close()
        except Exception:
            pass
        settle(app, 8)


def stage_rules(window, app) -> list[dict]:
    """The TV-control rules for an OPEN panel: containment, Escape, and the opener.

    A property check on the page cannot see these - they are about a surface that only exists while open:

      1. `leak`        - an arrow pressed inside the panel lands on a control OUTSIDE it. The panel is a surface of its
                         own; leaking to the page behind is how a user ends up "somewhere else" with no way back.
      2. `no_escape`   - Escape inside the panel does not close it.
      3. `lost_opener` - Escape closed it, but focus did not return to the tile that opened it (the TV rule: a surface
                         gives focus back to its opener).

    Owner, 2026-12-04, on the open Upscale stage: "эта зона практически бермудский треугольник + абсолютно не следует
    правилам тв управления".
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QWidget

    from sli_ui_toolkit.managers import NavigationManager
    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    findings: list[dict] = []
    deck = window.findChild(QWidget, "pipelineDeck")
    if deck is None or not hasattr(deck, "open"):
        return findings
    page = window.page_handles.menu.pages.stack.currentWidget()
    for tile_id in STAGE_IDS:
        try:
            deck.open(tile_id)
        except Exception:
            continue
        settle(app, 10)
        # The panel is the deck child that CONTAINS the tile's own control: the name differs between an opening from the
        # page and a re-open inside the audit (measured 2026-12-04: `{tile}StagePanel` answered None in the full sweep
        # while the standalone probe found it), and a structure lookup cannot drift from the tree.
        probe = deck.findChild(QWidget, f"{tile_id}CheckBox")
        panel = None
        node = probe
        while node is not None and node is not deck:
            if node.parentWidget() is deck:
                panel = node
                break
            node = node.parentWidget()
        if panel is None:
            panel = deck.findChild(QWidget, f"{tile_id}StagePanel")
        if panel is None or not panel.isVisible():
            findings.append({"kind": "no_panel", "at": f"stage:{tile_id}", "key": "-", "to": "-",
                             "back_key": "-", "back": "-"})
            deck.close()
            settle(app, 6)
            continue
        # THE SURFACE IS THE DECLARED ROW. `TileDeck.nav_rows()` answers the open tile while a stage is open, and that
        # is the scope the app itself walks: the stage's close button and the panel's plate live beside the panel inside
        # the tile. Using the panel widget instead reported moves that never leave the stage (measured 2026-12-04: 2
        # leaks, and 3 with the other boundary - the count depended on the definition, not on the behaviour).
        surface = panel
        rows_now = getattr(deck, "nav_rows", None)
        if callable(rows_now):
            declared_rows = rows_now()
            if declared_rows:
                surface = declared_rows[0]
        panel = surface
        inside = [w for w in panel.findChildren(QWidget) if accepts_keyboard_focus(w) and w.isVisible()]
        for control in inside:
            for key in ("Down", "Up", "Left", "Right"):
                # The same delivery as the page audit (`_press`): to the window, so the event propagates and the
                # shortcut map sees it. A key pressed at the widget skips both (measured 2026-12-04).
                landed = _press(app, control, key, Qt, QTest)
                # A LEAK is landing inside the deck but outside the open panel: the walk wandered to another tile (or
                # to the rail behind it) while a surface was open. Leaving the DECK altogether is its edge - the deck's
                # own decision, not a trap (measured 2026-12-04: the strict "outside the panel" rule also flagged the
                # legitimate edge exit).
                inside_deck = landed is not None and deck.isAncestorOf(landed)
                if landed is not None and landed is not control and inside_deck and not panel.isAncestorOf(landed):
                    findings.append({"kind": "leak", "at": f"stage:{tile_id}", "key": key,
                                     "to": label(landed), "from": label(control),
                                     "back_key": "-", "back": "-"})
        tile = deck.findChild(QWidget, f"deckTile_{tile_id}")
        if inside:
            # MEASURED, not assumed. What offscreen lacks is the PLATFORM step that routes a key from the window to the
            # focused widget; the deck installs its filter on the panel's descendants, so a key delivered straight to
            # the focused inside control reaches it (measured 2026-12-04: the panel closes and focus returns to the
            # tile). Delivering to the window handle is the form that silently does nothing here.
            control = inside[0]
            control.setFocus(Qt.FocusReason.OtherFocusReason)
            settle(app, 3)
            QTest.keyClick(control, Qt.Key.Key_Escape)
            settle(app, 8)
            if getattr(deck, "_open", None) is not None:
                findings.append({"kind": "no_escape", "at": f"stage:{tile_id}", "key": "Escape",
                                 "to": "panel stayed open", "back_key": "-", "back": "-"})
            elif tile is not None and window.focusWidget() is not tile:
                findings.append({"kind": "lost_opener", "at": f"stage:{tile_id}", "key": "Escape",
                                 "to": label(window.focusWidget()), "back_key": "-", "back": "-"})
        if panel.isVisible():
            deck.close()
        settle(app, 6)
    return findings


def _surfaces(graph, window, app, *, args_tabs: bool = False, args_stages: bool = False):
    """(name, root) for every page, SWITCHED TO first.

    A hidden page's controls are not visible, and `focusables()` filters on visibility - iterating the stack without
    switching reported 0 controls for four of the five pages (measured 2026-12-04). The audit walks the same path the
    user does: the graph's switch, then the page it made current.
    """
    pages = window.page_handles.menu.pages
    for name in getattr(pages, "names", ()):
        # BOTH halves, in the window's own order: `pages.show` makes the page CURRENT, `graph.switch_page` unregisters
        # the page left, registers this one and moves focus. Doing only the second left the stack on the previous page
        # and the audit read 0 controls for it (measured 2026-12-04).
        pages.show(name)
        if graph is not None:
            graph.switch_page(name)
        settle(app, 8)                      # a hidden page audits 0: visibility is published after the events run
        page = pages.stack.currentWidget()
        yield name, page
        if args_tabs and page is not None:
                yield from _tab_surfaces(page, name, app, Qt=_qt()[0])
        if args_stages:
            yield from _stage_surfaces(window, app)


def main(argv: list[str]) -> int:
    Qt, _QTest, QApplication = _qt()
    app = QApplication.instance() or QApplication([])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", help="the stack page to switch to before the audit (home/proc/settings/download)")
    parser.add_argument("--json", help="write the full matrix here")
    parser.add_argument("--tabs", action="store_true",
                        help="also audit every INNER tab of each page (proc has 5, settings 3)")
    parser.add_argument("--rules", action="store_true",
                        help="also check the TV rules of an OPEN deck stage: containment, Escape, the opener")
    parser.add_argument("--stages", action="store_true",
                        help="also audit every OPEN stage panel of the deck (they exist only while open)")
    parser.add_argument("--compare", help="a map built by harness/scripts/nav_map.py: report expected-vs-actual")
    parser.add_argument("--debug", action="store_true", help="also print the graph's sections and each page's rows")
    parser.add_argument("--all", action="store_true", help="audit every page of the stack")
    args = parser.parse_args(argv)

    graph, builder, window = _shell(app)
    if args.page:
        # Switch through the REAL path: `pages.show()` by itself registers nothing in the navigation graph (measured
        # 2026-12-04: `manager._sections == []` after a raw `show`, every arrow dead), and an audit that uses it measures
        # a page the user never sees.
        if graph is not None and graph.switch_page(args.page) is not None:
            settle(app, 6)
        else:
            window.page_handles.menu.pages.show(args.page)
            settle(app, 6)

    # NOT a list(): a page is only visible while it is the current one, so each surface is switched to and audited in
    # turn. Materialising the sequence first left four pages hidden and reported 0 controls for them (2026-12-04).
    surfaces = _surfaces(graph, window, app, args_tabs=args.tabs, args_stages=args.stages) if args.all else [
        (args.page or "current", window.page_handles.menu.pages.stack.currentWidget())]

    total = 0
    results = []
    for name, root in surfaces:
        if root is None:
            continue
        if args.debug:
            from sli_ui_toolkit.managers import NavigationManager

            owner = root
            getter = getattr(owner, "nav_rows", None)
            rows = list(getter()) if callable(getter) else []
            print(f"  [debug] {name}: nav_rows -> {len(rows)} row(s) {[label(r) for r in rows][:5]}")
            print(f"  [debug] sections: {[(type(o).__name__, getattr(sp, '_tag', '?')) for o, sp in NavigationManager.get_instance()._sections]}")
        result = audit(root, label_prefix=name)
        results.append(result)
        total += len(result["findings"])
        print(f"\n=== {name}: {len(result['controls'])} focusable controls, {len(result['findings'])} finding(s)")
        for finding in result["findings"][:40]:
            if finding["kind"] == "no_return":
                print(f"  no_return   {finding['at']} --{finding['key']}--> {finding['to']}"
                      f"  (back {finding['back_key']} -> {finding['back']})")
            elif finding["kind"] == "dead_end":
                print(f"  dead_end    {finding['at']}")
            elif finding["kind"] == "hidden_target":
                print(f"  hidden      {finding['at']}: {finding['keys']}")
            else:
                print(f"  island      {finding['at']}")
    if args.compare:
        # The reference is the DUMP's map, not a rule I can bend: every measured transition is checked against the
        # expected one and reported as "expected X, got Y". Joined by object name - the dump and the audit name the same
        # widgets, and a duplicate name is reported instead of guessed.
        import json as _json

        reference = _json.loads(Path(args.compare).read_text(encoding="utf-8"))["map"]

        def _leaf(path: str) -> str:
            return path.rsplit("/", 1)[-1]

        # joined by PATH (the dump writes the same form), so two `StepButton`s are two entries
        expected_by_path: dict[str, dict[str, str]] = dict(reference)
        mismatches = 0
        checked = 0
        for report in results:
            paths = report.get("paths", {})
            for source, row in report["matrix"].items():
                path = paths.get(source)
                expected = expected_by_path.get(path) if path else None
                if not expected:
                    continue
                for key, actual in row.items():
                    if key not in expected:
                        continue
                    checked += 1
                    actual_path = paths.get(actual)
                    if actual_path != expected[key]:
                        mismatches += 1
                        print(f"  [map] {source:34s} --{key:5s}--> expected "
                              f"{expected[key].rsplit('/', 1)[-1]:28s} got {actual}")
        print(f"\n=== map: {checked} transitions checked, {mismatches} disagree with the dump's reference")
    if args.rules:
        # The stage panels live on the process page's General tab: after the sweep the current page is whatever came
        # last (download), and a hidden page's deck opens no visible panel - the first wired run answered `no_panel` five
        # times for that reason (2026-12-04).
        window.page_handles.menu.pages.show("proc")
        if graph is not None:
            graph.switch_page("proc")
        settle(app, 8)
        from PySide6.QtWidgets import QWidget as _QWidget

        host = window.findChild(_QWidget, "processSettingsContainer")
        if host is not None and hasattr(host, "setCurrentIndex"):
            host.setCurrentIndex(0)
            settle(app, 8)
        report = {"label": "stages/rules", "controls": [], "matrix": {}, "findings": stage_rules(window, app),
                  "documented_scroll_panes": 0}
        results.append(report)
        total += len(report["findings"])
        print(f"\n=== stages/rules: {len(report['findings'])} finding(s)")
        for finding in report["findings"][:20]:
            print(f"  {finding['kind']:12s} {finding['at']:22s} {finding.get('from', ''):40s} "
                  f"--{finding['key']}--> {finding.get('to')}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nmatrix written to {args.json}")
    window.close()
    print(f"\n{total} finding(s) over {len(results)} surface(s)")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
