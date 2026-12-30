"""Stateful scenario + seeded monkey proof for the open-card deck keyboard surface.

The card contract is exercised through the real toolkit ``NavScenario`` / ``NavMonkey``: real key and
mouse events over the GeneralSettingsPage deck, registered through the shell's one ``ToolbarRowsSection``
with ``decorate_navigation`` and the process-wide ``NavigationManager``. The open card is ONE keyboard
surface:

* content rows keep Up/Down (clamped at first/last row) and Left/Right within a row; Left at a row's left
  edge stays, Right at its right edge moves to the rail cursor;
* the rail is a vertical axis: Up/Down walk minis and consume at the ends, Left enters the card's first
  content control, Right stays on the rail, Home/End go to rail endpoints;
* Right from the open chrome (tile/close/panel) returns to the rail cursor; page rows are never an arrow
  neighbour of the open card;
* Tab/Backtab cycle only content controls -> close -> visible rail minis -> first content, and never
  visit the page, the open tile/panel wrapper or the scroll areas;
* Escape from a deep panel child or from the rail restores the opener tile; clicks open/switch/close and
  mouse-only focus does not paint the keyboard focus ring.

Offscreen only: the live focus ring and real-window click sequence are left to the supervisor
(``LIVE-PROOF WANTED`` in DONE.md).
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from qt_test_helpers import install_toolkit as _toolkit  # noqa: E402
from qt_test_helpers import settle_rounds_8 as _settle  # noqa: E402

from sli_ui_toolkit.devtools.nav_monkey import NavMonkey, NavScenario  # noqa: E402
from sli_ui_toolkit.devtools.nav_probe import NavProbe  # noqa: E402

_BUILT_ROOTS: list[QWidget] = []


@pytest.fixture
def nav_cleanup(qapp):
    """Remove only the sections these tests register and close every page root they built."""
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    yield manager
    for owner, _ in list(manager._sections):
        if owner not in before:
            manager.unregister(owner)
    while _BUILT_ROOTS:
        root = _BUILT_ROOTS.pop()
        try:
            root.close()
            root.deleteLater()
        except RuntimeError:
            pass
    qapp.processEvents()


def _build_page(qapp, nav_cleanup):
    """A shown, registered GeneralSettingsPage wired exactly as the shell wires it."""
    from sli_ui_toolkit.managers import ToolbarRowsSection

    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.text import i18n

    _toolkit(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp, 8)
    section = ToolbarRowsSection(page.nav_rows, tag="scenario-general")
    page.decorate_navigation(section)
    nav_cleanup.register(root, section)
    _settle(qapp, 4)
    # Animations are not what this file measures; settle geometry immediately so real mouse points land
    # on the final boxes (the live morph is the supervisor's window proof).
    page.pipelineDeck.set_animated(False)
    page._section = section
    page._test_root = root
    _BUILT_ROOTS.append(root)
    return page, root, section


def _focus_widget(widget: QWidget, qapp) -> None:
    from sli_ui_toolkit.managers import focus_reason

    widget.setFocus(focus_reason())
    _settle(qapp, 4)
    assert QApplication.focusWidget() is widget, (
        f"could not focus {_name(widget)}, actual focus is {_name(QApplication.focusWidget())}"
    )


def _name(widget: QWidget | None) -> str:
    if widget is None:
        return "<none>"
    return widget.objectName() or type(widget).__name__


def _content(deck) -> list[QWidget]:
    members: list[QWidget] = []
    for row in deck.nav_rows():
        members.extend(list(row) if isinstance(row, (list, tuple)) else [row])
    return members


def _open_card(page, qapp) -> QWidget:
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    from PySide6.QtTest import QTest

    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.current() == "upscale"
    return tile


def _rail(deck) -> list[QWidget]:
    return [tile for tile in deck._rail_tiles() if tile.isVisible() and tile.isEnabled()]


def _expected_ring(page) -> list[QWidget]:
    deck = page.pipelineDeck
    tile = deck.tile(deck.current())
    ring = list(_content(deck))
    close = getattr(tile, "_close", None)
    if close is not None and close.isVisible() and close.isEnabled():
        ring.append(close)
    ring.extend(_rail(deck))
    return ring


def _state_for(page, deck):
    def state():
        focus = QApplication.focusWidget()
        return {
            "deck_open": deck.current(),
            "current": deck.current(),
            "focus": _name(focus),
            "focus_inside_deck": bool(
                focus is not None and (focus is deck or deck.isAncestorOf(focus))
            ),
        }

    return state


def _deck_checks(page, deck):
    def open_state_valid(ctx):
        state = ctx.get("state") or {}
        current = state.get("current")
        if current != state.get("deck_open"):
            return False, f"state mismatch deck_open={state.get('deck_open')!r} current={current!r}"
        if current is not None and current not in {tile.tile_id() for tile in deck.tiles()}:
            return False, f"invalid open id {current!r}"
        return True

    def focus_inside_deck_when_open(ctx):
        state = ctx.get("state") or {}
        if state.get("deck_open") is None:
            return True
        focus = ctx.get("focus")
        if focus is None:
            return False, "focus is None while a stage is open"
        if not (focus is deck or deck.isAncestorOf(focus)):
            return False, f"focus left the open deck: {ctx.get('after')}"
        return True

    def no_page_control_when_open(ctx):
        state = ctx.get("state") or {}
        if state.get("deck_open") is None:
            return True
        focus = ctx.get("focus")
        for row in page.nav_rows():
            if row is deck or row is None:
                continue
            try:
                if focus is row or (focus is not None and row.isAncestorOf(focus)):
                    return False, (
                        f"page row {_name(row)} received focus {_name(focus)} while {state.get('deck_open')} "
                        "is open"
                    )
            except RuntimeError:
                continue
        return True

    return {
        "open-state-valid": open_state_valid,
        "focus-inside-deck-when-open": focus_inside_deck_when_open,
        "no-page-control-when-open": no_page_control_when_open,
    }


def _scenario(qapp, page, root):
    probe = NavProbe(QApplication.instance(), root, Qt, _qt_test())
    probe.quiesce()
    deck = page.pipelineDeck
    return NavScenario(
        probe,
        state=_state_for(page, deck),
        checks=_deck_checks(page, deck),
        traps=None,
    )


def _qt_test():
    from PySide6.QtTest import QTest

    return QTest


def _assert_clean(report) -> None:
    assert report.ok, report.summary() + "\n" + report.canonical()


# --- open by Return, Space and click; state callback records the open id ------------------------


def test_open_by_return_space_and_click_focus_the_first_content_control(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    first = page.upscaleCheckBox

    for key in ("Return", "Space"):
        if deck.current() is not None:
            deck.close()
            _settle(qapp, 10)
        _focus_widget(tile, qapp)
        scenario = _scenario(qapp, page, root)
        scenario.key(key, expect_focus=first, expect_state={"deck_open": "upscale", "current": "upscale"})
        _assert_clean(scenario.report())
        assert deck.current() == "upscale", f"{key} did not open the upscale stage"
        assert QApplication.focusWidget() is first, (
            f"{key} focused {_name(QApplication.focusWidget())}, not the first content control"
        )
        trace_state = scenario.report().trace[-1]["state"]
        assert trace_state["deck_open"] == "upscale" and trace_state["current"] == "upscale"
        assert trace_state["focus_inside_deck"] is True

    if deck.current() is not None:
        deck.close()
        _settle(qapp, 10)
    _focus_widget(tile, qapp)
    scenario = _scenario(qapp, page, root)
    scenario.click(tile, expect_focus=first, expect_state={"deck_open": "upscale", "current": "upscale"})
    _assert_clean(scenario.report())
    assert deck.current() == "upscale", "clicking a closed tile did not open its stage"
    assert QApplication.focusWidget() is first, (
        f"click-open focused {_name(QApplication.focusWidget())}, not the first content control"
    )


# --- content rows, edges, rail reachability, arm-consume rules ----------------------------------


def test_open_card_rows_edges_reach_the_rail_and_never_the_page(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_card(page, qapp)
    rows = [[m for m in (row if isinstance(row, (list, tuple)) else [row])] for row in deck.nav_rows()]
    content = [member for row in rows for member in row]
    rail = _rail(deck)
    assert len(rail) == 4 and [t.tile_id() for t in rail] == ["interpolate", "decompress", "denoise", "deblur"]

    def in_row(widget, row):
        return any(widget is member for member in row)

    scenario = _scenario(qapp, page, root)

    # Up/Down row walk across every declared band (the custom-model pair is one row; Down picks the
    # nearest-x member of it).
    scenario.key("Down", expect_focus=rows[1][0])
    scenario.key("Down", check=lambda ctx: in_row(ctx["focus"], rows[2]))
    for index in range(3, len(rows)):
        scenario.key("Down", expect_focus=rows[index][0])
    # Last row Down consumes and stays; first row Up consumes and stays (never the page).
    scenario.key("Down", expect_focus=rows[-1][-1], expect_state={"deck_open": "upscale"})
    scenario.key("Up", expect_focus=rows[-2][0])
    scenario.key("Home", expect_focus=content[0])
    scenario.key("Up", expect_focus=content[0], expect_state={"deck_open": "upscale"})
    scenario.key("End", expect_focus=content[-1])

    # Left at a row's left edge stays in the card.
    scenario.key("Home", expect_focus=content[0])
    scenario.key("Left", expect_focus=content[0])

    # The custom-model pair is one left/right row: Right/Left walk it, edges stay/enter rail.
    pair_first, pair_second = rows[2]
    scenario.key("Home", expect_focus=content[0])
    scenario.key("Down", expect_focus=rows[1][0])
    scenario.key("Down", check=lambda ctx: in_row(ctx["focus"], rows[2]))
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Right", expect_focus=rail[0], expect_state={"deck_open": "upscale"})
    scenario.key("Left", expect_focus=content[0])
    scenario.key("Home", expect_focus=content[0])
    scenario.key("Down", expect_focus=rows[1][0])
    scenario.key("Down", check=lambda ctx: in_row(ctx["focus"], rows[2]))
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Right", expect_focus=rail[0])

    # Rail: Up/Down walk and consume at the ends, Right stays, Home/End endpoints, Left enters content.
    scenario.key("Down", expect_focus=rail[1])
    scenario.key("Down", expect_focus=rail[2])
    scenario.key("Down", expect_focus=rail[3])
    scenario.key("Down", expect_focus=rail[3])
    scenario.key("Up", expect_focus=rail[2])
    scenario.key("Home", expect_focus=rail[0])
    scenario.key("Up", expect_focus=rail[0])
    scenario.key("End", expect_focus=rail[3])
    scenario.key("Right", expect_focus=rail[3])
    scenario.key("Left", expect_focus=content[0])
    # Right edge of the first and last single-control rows also reaches the rail cursor.
    scenario.key("Right", expect_focus=rail[3])
    scenario.key("Left", expect_focus=content[0])
    scenario.key("End", expect_focus=content[-1])
    scenario.key("Right", expect_focus=rail[3])

    # Right from the open chrome (close button reached by Tab from the first content control) returns to
    # the rail cursor.
    scenario.key("Left", expect_focus=content[0])
    for index in range(len(content) - 1):
        scenario.key("Tab")
    scenario.key("Tab", expect_focus=tile._close)
    scenario.key("Right", expect_focus=rail[3])
    _assert_clean(scenario.report())

    # No arrow inside the open card ever landed on a page control (checked per step by _deck_checks too).
    for record in scenario.report().trace:
        state = record.get("state") or {}
        if state.get("deck_open") is not None:
            assert state.get("focus_inside_deck") is True, (
                f"step {record['index']} {record['action']} left the open deck for {record['after']}"
            )

    # Direct checks from the tile/panel chrome (seeded only as a focus origin, then real keys); the
    # rail cursor is whichever mini was last focused (deblur at the end of the sequence above).
    scenario2 = _scenario(qapp, page, root)
    _focus_widget(tile, qapp)
    scenario2.key("Right", expect_focus=rail[3])
    _focus_widget(tile.panel(), qapp)
    scenario2.key("Right", expect_focus=rail[3])
    _assert_clean(scenario2.report())


# --- Tab/Backtab cycle confined to content -> close -> rail ------------------------------------


def test_tab_and_backtab_cycle_is_confined_to_open_card_and_rail(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_card(page, qapp)
    ring = _expected_ring(page)
    content = _content(deck)
    close = tile._close
    rail = _rail(deck)
    assert ring == content + [close] + rail, (
        f"ring order mismatch: {[_name(w) for w in ring]}"
    )

    # The closed set must be exactly content controls + close + rail minis; no page control,
    # open tile, panel wrapper or scroller is a Tab stop in the cycle.
    forbidden = {
        id(tile),
        id(tile.panel()),
        id(tile.scroll_area()),
        id(page.scrollArea_4),
        id(page.scrollAreaWidgetContents_4),
        id(page.inputFileText),
        id(page.addToRenderQueueButton),
        id(page.backendComboBox),
    }
    assert not (forbidden & {id(w) for w in ring}), "a forbidden chrome/page widget is in the Tab ring"

    scenario = _scenario(qapp, page, root)
    forward: list[QWidget] = []
    for _ in range(len(ring) * 2):
        scenario.key("Tab")
        forward.append(QApplication.focusWidget())
    forward_cycle = list(ring[1:]) + [ring[0]]
    assert forward == forward_cycle * 2, (
        "Tab must cycle content -> close -> rail -> content twice exactly: "
        f"{[_name(w) for w in forward]} vs {[_name(w) for w in forward_cycle * 2]}"
    )
    assert set(map(id, forward)) == set(map(id, ring))
    assert all(id(w) not in forbidden for w in forward)

    backward: list[QWidget] = []
    assert QApplication.focusWidget() is ring[0]
    for _ in range(len(ring) * 2):
        scenario.key("Backtab")
        backward.append(QApplication.focusWidget())
    reverse = list(reversed(ring)) * 2
    assert backward == reverse, (
        "Backtab must walk the ring in reverse twice exactly: "
        f"{[_name(w) for w in backward]} vs {[_name(w) for w in reverse]}"
    )
    assert set(map(id, backward)) == set(map(id, ring))
    _assert_clean(scenario.report())

    # Keyboard moves keep the painted ring modality on the deck tiles (keyboard focus, not mouse).
    _focus_widget(page.upscaleCheckBox, qapp)
    from PySide6.QtTest import QTest

    for _ in range(len(content)):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        _settle(qapp, 4)
    assert QApplication.focusWidget() is close
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
    _settle(qapp, 4)
    landed = QApplication.focusWidget()
    assert landed is rail[0], f"Tab after close must land on the first rail mini, got {_name(landed)}"
    assert landed._keyboard_focus is True, "a rail mini reached by Tab must paint its keyboard focus ring"
    QTest.keyClick(landed, Qt.Key.Key_Down)
    _settle(qapp, 4)
    assert QApplication.focusWidget() is rail[1]
    assert rail[1]._keyboard_focus is True, "a rail mini reached by arrow must paint its keyboard focus ring"


# --- Escape restoration, click close/rail switch, mixed click+key ------------------------------


def test_escape_deep_child_and_rail_restore_opener_and_clicks_work(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_card(page, qapp)
    first = page.upscaleCheckBox

    scenario = _scenario(qapp, page, root)
    # Reach a deep panel child via real arrows (Down to the model combo), then Escape closes and restores
    # the opener tile with keyboard focus ring.
    scenario.key("Down", expect_focus=page.upscaleModelComboBox)
    scenario.key("Escape", expect_focus=tile, expect_state={"deck_open": None, "current": None})
    _assert_clean(scenario.report())
    assert deck.current() is None
    assert QApplication.focusWidget() is tile
    assert tile._keyboard_focus is True, "Escape must restore the opener tile with keyboard focus modality"

    # Reopen via Space, reach the rail by arrows, Escape from the rail restores the opener too.
    scenario2 = _scenario(qapp, page, root)
    _focus_widget(tile, qapp)
    scenario2.key("Space", expect_focus=first, expect_state={"deck_open": "upscale"})
    scenario2.key("Right", expect_focus=rail_mini(deck, "interpolate"))
    scenario2.key("Escape", expect_focus=tile, expect_state={"deck_open": None})
    _assert_clean(scenario2.report())
    assert deck.current() is None and QApplication.focusWidget() is tile

    # Click close via a real window point on the close button: closes and restores the opener; mouse
    # modality must not leave the keyboard ring painted on the opener.
    scenario3 = _scenario(qapp, page, root)
    _focus_widget(tile, qapp)
    scenario3.key("Return", expect_focus=first)
    close = tile._close
    point = close.mapTo(root, close.rect().center())
    scenario3.click((point.x(), point.y()), expect_focus=tile, expect_state={"deck_open": None})
    _assert_clean(scenario3.report())
    assert deck.current() is None, "clicking the close button did not close the stage"
    assert QApplication.focusWidget() is tile
    assert tile._keyboard_focus is False, "mouse-only focus must not paint the keyboard focus ring"

    # Click open then click rail mini: switches stage and focuses the new card's first content control.
    scenario4 = _scenario(qapp, page, root)
    scenario4.click(tile, expect_focus=first, expect_state={"deck_open": "upscale"})
    decompress = rail_mini(deck, "decompress")
    scenario4.click(decompress, expect_state={"deck_open": "decompress", "current": "decompress"})
    _assert_clean(scenario4.report())
    assert deck.current() == "decompress"
    assert QApplication.focusWidget() is page.decompressCheckBox, (
        f"rail click focused {_name(QApplication.focusWidget())}, not the new card's first content"
    )

    # Mixed click + key: click opens, Right from content reaches rail, Down moves on rail, Left enters
    # the new card's first content, Tab stays confined, Escape restores the clicked opener tile.
    scenario5 = _scenario(qapp, page, root)
    scenario5.key("Escape", expect_state={"deck_open": None})
    scenario5.click(tile, expect_focus=first, expect_state={"deck_open": "upscale"})
    from sli_ui_toolkit.managers import NavigationManager
    scenario5.key("Right", expect_focus=rail_mini(deck, "interpolate"), expect_state={"deck_open": "upscale"})
    scenario5.key("Down", expect_focus=rail_mini(deck, "decompress"))
    scenario5.key("Left", expect_focus=first)
    scenario5.key("Tab", expect_focus=page.upscaleModelComboBox)
    scenario5.key("Escape", expect_focus=tile, expect_state={"deck_open": None})
    _assert_clean(scenario5.report())
    assert deck.current() is None and QApplication.focusWidget() is tile


def rail_mini(deck, tile_id: str):
    mini = deck.tile(tile_id)
    assert mini is not None and mini.state() == "mini", f"{tile_id} is not a rail mini"
    return mini


# --- seeded monkey over the deck targets, closed and open states --------------------------------


@pytest.mark.parametrize("seed,start_open", [(7, True), (23, False)])
def test_nav_monkey_open_card_both_states(qapp, nav_cleanup, seed, start_open):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    if start_open:
        from PySide6.QtTest import QTest

        QTest.keyClick(tile, Qt.Key.Key_Return)
        _settle(qapp, 12)
        assert deck.current() == "upscale"
    else:
        assert deck.current() is None

    def targets():
        return [
            t for t in deck.tiles()
            if t.isVisible() and t.isEnabled() and t.state() != "open"
        ]

    probe = NavProbe(QApplication.instance(), root, Qt, _qt_test())
    probe.quiesce()
    monkey = NavMonkey(
        probe,
        root=root,
        state=_state_for(page, deck),
        checks=_deck_checks(page, deck),
        targets=targets,
        keys=("Up", "Down", "Left", "Right", "Tab", "Backtab", "Escape"),
        mouse=("click",),
        buttons=("Left",),
    )
    report = monkey.run(seed=seed, steps=80)
    assert report.ok, (
        f"monkey seed {seed} (start_open={start_open}) failed: {report.summary()}\n{report.canonical()}"
    )
    seen = {record.get("state", {}).get("deck_open") for record in report.trace}
    assert None in seen, f"seed {seed} never visited the closed state: {sorted(map(str, seen))}"
    assert any(value is not None for value in seen), (
        f"seed {seed} never visited an open state: {sorted(map(str, seen))}"
    )
    # The open state is always a valid tile id and focus stayed in the deck / out of session.
    valid_ids = {t.tile_id() for t in deck.tiles()}
    for record in report.trace:
        state = record.get("state") or {}
        assert state.get("current") is None or state.get("current") in valid_ids
        assert state.get("deck_open") == state.get("current")
        if state.get("deck_open") is not None:
            assert state.get("focus_inside_deck") is True, (
                f"seed {seed} step {record['index']} {record['action']} left deck for {record['after']}"
            )
