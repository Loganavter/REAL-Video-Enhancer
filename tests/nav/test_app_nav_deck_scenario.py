"""Stateful scenario + seeded monkey proof for the open-card deck keyboard surface.

The card contract is exercised through the real toolkit ``NavScenario`` / ``NavMonkey``: real key and
mouse events over the GeneralSettingsPage deck, registered through the shell's one ``ToolbarRowsSection``
with ``decorate_navigation`` and the process-wide ``NavigationManager``. The open card is ONE keyboard
surface:

* content rows keep Up/Down (clamped at first/last row) and Left/Right within a row; the rail column is
  visually LEFT of the open card, so Left at a row's left edge moves to the rail cursor and Right at its
  right edge stays;
* the rail is a vertical axis: Up/Down walk minis and consume at the ends, Right enters the card's first
  content control, Left stays on the rail, Home/End go to rail endpoints;
* Left from the open chrome (tile/close/panel) returns to the rail cursor (other chrome arrows consume);
  page rows are never an arrow neighbour of the open card;
* Tab/Backtab cycle only content controls -> close -> visible rail minis -> first content, and never
  visit the page, the open tile/panel wrapper or the scroll areas;
* Escape from a deep panel child or from the rail restores the opener tile; clicks open/switch/close and
  mouse-only focus does not paint the keyboard focus ring;
* a mouse press outside the deck while a stage is open closes it immediately but still reaches the
  clicked control (observe-only filter, no modal swallowing).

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

from sli_ui_toolkit.devtools.nav_layout import LayoutMap  # noqa: E402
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

    # The rail is LEFT of the content: Left at a row's left edge reaches the rail cursor, Right from the
    # rail returns to the first content control, and Right at a single row's right edge stays put.
    scenario.key("Left", expect_focus=rail[0], expect_state={"deck_open": "upscale"})
    scenario.key("Right", expect_focus=content[0])
    scenario.key("Right", expect_focus=content[0])
    scenario.key("Left", expect_focus=rail[0])
    scenario.key("Right", expect_focus=content[0])

    # The custom-model pair is one left/right row: Right/Left walk it, its left edge enters the rail
    # cursor and its right edge stays.
    pair_first, pair_second = rows[2]
    scenario.key("Down", expect_focus=rows[1][0])
    scenario.key("Down", check=lambda ctx: in_row(ctx["focus"], rows[2]))
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Left", expect_focus=rail[0], expect_state={"deck_open": "upscale"})
    scenario.key("Right", expect_focus=content[0])
    scenario.key("Down", expect_focus=rows[1][0])
    scenario.key("Down", check=lambda ctx: in_row(ctx["focus"], rows[2]))
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Left", expect_focus=rail[0])

    # Rail: Up/Down walk and consume at the ends, Left stays, Home/End endpoints, Right enters content.
    scenario.key("Down", expect_focus=rail[1])
    scenario.key("Down", expect_focus=rail[2])
    scenario.key("Down", expect_focus=rail[3])
    scenario.key("Down", expect_focus=rail[3])
    scenario.key("Up", expect_focus=rail[2])
    scenario.key("Home", expect_focus=rail[0])
    scenario.key("Up", expect_focus=rail[0])
    scenario.key("End", expect_focus=rail[3])
    scenario.key("Left", expect_focus=rail[3])
    scenario.key("Right", expect_focus=content[0])
    # Left edge of the last single-control row reaches the rail cursor (deblur was last on the rail).
    scenario.key("Left", expect_focus=rail[3])
    scenario.key("Right", expect_focus=content[0])
    scenario.key("End", expect_focus=content[-1])
    scenario.key("Left", expect_focus=rail[3])

    # Left from the open chrome (close button reached by Tab from the first content control) returns to
    # the rail cursor; Right/Up/Down on the chrome consume and stay.
    scenario.key("Right", expect_focus=content[0])
    for index in range(len(content) - 1):
        scenario.key("Tab")
    scenario.key("Tab", expect_focus=tile._close)
    scenario.key("Right", expect_focus=tile._close)
    scenario.key("Up", expect_focus=tile._close)
    scenario.key("Down", expect_focus=tile._close)
    scenario.key("Left", expect_focus=rail[3])
    report = scenario.report()
    _assert_clean(report)

    # No arrow inside the open card ever landed on a page control (checked per step by _deck_checks too).
    for record in report.trace:
        state = record.get("state") or {}
        if state.get("deck_open") is not None:
            assert state.get("focus_inside_deck") is True, (
                f"step {record['index']} {record['action']} left the open deck for {record['after']}"
            )
    # Every arrow that moved focus was direction-consistent in the 2D map: no spatial-jump anywhere.
    arrows = [record["geometry"]["arrow"] for record in report.trace
              if (record.get("geometry") or {}).get("arrow") is not None]
    assert arrows, "expected geometry-aware arrow records in the scenario trace"
    assert all(arrow["ok"] and arrow["kind"] is None for arrow in arrows), (
        f"an arrow moved against the 2D map: {[a for a in arrows if not a['ok']]}"
    )
    assert not [finding for finding in report.findings if finding.get("kind") == "spatial-jump"]

    # Direct checks from the tile/panel chrome (seeded only as a focus origin, then real keys); the
    # rail cursor is whichever mini was last focused (deblur at the end of the sequence above).
    scenario2 = _scenario(qapp, page, root)
    _focus_widget(tile, qapp)
    scenario2.key("Left", expect_focus=rail[3])
    _focus_widget(tile.panel(), qapp)
    scenario2.key("Left", expect_focus=rail[3])
    _focus_widget(tile, qapp)
    scenario2.key("Right", expect_focus=tile)
    _focus_widget(tile.panel(), qapp)
    scenario2.key("Down", expect_focus=tile.panel())
    report2 = scenario2.report()
    _assert_clean(report2)
    for record in report2.trace:
        arrow = (record.get("geometry") or {}).get("arrow")
        if arrow is not None:
            assert arrow["ok"] and arrow["kind"] is None, f"chrome arrow jumped: {arrow}"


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
    scenario2.key("Left", expect_focus=rail_mini(deck, "interpolate"))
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
    # ... and a click inside the deck never closes it: the rail click switched cards, the stage stayed open.
    assert deck.current() == "decompress"

    # Mixed click + key: click opens, Left from content reaches rail, Down moves on rail, Right enters
    # the new card's first content, Tab stays confined, Escape restores the clicked opener tile.
    scenario5 = _scenario(qapp, page, root)
    scenario5.key("Escape", expect_state={"deck_open": None})
    scenario5.click(tile, expect_focus=first, expect_state={"deck_open": "upscale"})
    from sli_ui_toolkit.managers import NavigationManager
    scenario5.key("Left", expect_focus=rail_mini(deck, "interpolate"), expect_state={"deck_open": "upscale"})
    scenario5.key("Down", expect_focus=rail_mini(deck, "decompress"))
    scenario5.key("Right", expect_focus=first)
    scenario5.key("Tab", expect_focus=page.upscaleModelComboBox)
    scenario5.key("Escape", expect_focus=tile, expect_state={"deck_open": None})
    _assert_clean(scenario5.report())
    assert deck.current() is None and QApplication.focusWidget() is tile


def rail_mini(deck, tile_id: str):
    mini = deck.tile(tile_id)
    assert mini is not None and mini.state() == "mini", f"{tile_id} is not a rail mini"
    return mini


# --- click outside an open stage closes it; the click still reaches its target -------------------


def test_click_outside_open_stage_closes_and_click_reaches_target(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    first = page.upscaleCheckBox

    # Closed: a page-control click focuses it normally and opens nothing.
    scenario = _scenario(qapp, page, root)
    scenario.click(page.inputFileText, expect_focus=page.inputFileText,
                   expect_state={"deck_open": None, "current": None})
    _assert_clean(scenario.report())
    assert deck.current() is None
    assert QApplication.focusWidget() is page.inputFileText

    # Open via Return, then click the page input: the outside press closes the stage, the click
    # still reaches the input (focus moves there), and no keyboard ring stays on the opener/card.
    _focus_widget(tile, qapp)
    scenario2 = _scenario(qapp, page, root)
    scenario2.key("Return", expect_focus=first, expect_state={"deck_open": "upscale"})
    scenario2.click(page.inputFileText, expect_focus=page.inputFileText,
                    expect_state={"deck_open": None, "current": None})
    report = scenario2.report()
    _assert_clean(report)
    assert deck.current() is None, "click outside an open stage did not close it"
    assert QApplication.focusWidget() is page.inputFileText, (
        f"outside click did not reach the target: focus is {_name(QApplication.focusWidget())}"
    )
    assert tile._keyboard_focus is False, "outside click left a keyboard focus ring on the opener"
    for record in report.trace:
        state = record.get("state") or {}
        if state.get("deck_open") is not None:
            assert state.get("focus_inside_deck") is True, (
                f"step {record['index']} {record['action']} left the open deck for {record['after']}"
            )

    # Open via click, then outside click again closes and still reaches the target.
    scenario3 = _scenario(qapp, page, root)
    scenario3.click(tile, expect_focus=first, expect_state={"deck_open": "upscale"})
    scenario3.click(page.inputFileText, expect_focus=page.inputFileText,
                    expect_state={"deck_open": None, "current": None})
    _assert_clean(scenario3.report())
    assert deck.current() is None
    assert QApplication.focusWidget() is page.inputFileText
    assert tile._keyboard_focus is False


def test_click_outside_non_focusable_background_closes_without_keyboard_ring(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    label = page.label_12
    assert not (label.focusPolicy() & Qt.FocusPolicy.TabFocus), "label_12 must be non-focusable background"
    assert label.isVisible() and label.isEnabled()

    _focus_widget(tile, qapp)
    scenario = _scenario(qapp, page, root)
    scenario.key("Return", expect_focus=page.upscaleCheckBox, expect_state={"deck_open": "upscale"})
    scenario.click(label, expect_state={"deck_open": None, "current": None})
    _assert_clean(scenario.report())
    assert deck.current() is None, "click on non-focusable background did not close the stage"
    assert QApplication.focusWidget() is tile, (
        f"background click should leave the restored opener focused, got {_name(QApplication.focusWidget())}"
    )
    assert tile._keyboard_focus is False, "mouse close on non-focusable background painted a keyboard ring"


def test_outside_click_guard_ignores_other_window_and_inside_deck_clicks(qapp, nav_cleanup):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton, QVBoxLayout

    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    scenario = _scenario(qapp, page, root)
    scenario.key("Return", expect_focus=page.upscaleCheckBox, expect_state={"deck_open": "upscale"})
    # A click INSIDE the deck switches the stage and keeps the card open (existing deck click behaviour).
    scenario.click(rail_mini(deck, "decompress"),
                   expect_state={"deck_open": "decompress", "current": "decompress"})
    _assert_clean(scenario.report())
    assert deck.current() == "decompress"
    assert QApplication.focusWidget() is page.decompressCheckBox

    # A press in ANOTHER top-level window is not an outside-press of this page's window.
    other = QWidget()
    other.setObjectName("outsideGuardOtherWindow")
    other_layout = QVBoxLayout(other)
    button = QPushButton("other", other)
    button.setObjectName("outsideGuardOtherButton")
    other_layout.addWidget(button)
    clicked: list[bool] = []
    button.clicked.connect(lambda _checked=False: clicked.append(True))
    other.resize(200, 100)
    other.show()
    _settle(qapp, 4)
    try:
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        _settle(qapp, 4)
        assert clicked == [True], "the other window's button did not receive its click"
        assert deck.current() == "decompress", "a press in another window closed this page's open card"
    finally:
        other.close()
        other.deleteLater()
        _settle(qapp, 2)


def test_propagated_press_inside_deck_does_not_close_and_rail_click_swaps(qapp, nav_cleanup):
    """An ignored MouseButtonPress propagates up the parent chain; the guard must use the pointer target.

    Live repro (real xdotool click on a rail mini while ``upscale`` was open): Qt propagated the press
    from the mini through the deck to ``scrollAreaWidgetContents_4`` (an ancestor OUTSIDE the deck), and the
    old watched-based guard saw that ancestor copy as "outside" and closed the stage. Delivering a real
    press at the rail mini's global point to an outside-deck ancestor reproduces that copy deterministically.
    """
    from PySide6.QtTest import QTest

    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.current() == "upscale"

    mini = rail_mini(deck, "denoise")
    center_global = mini.mapToGlobal(mini.rect().center())
    hit = QApplication.widgetAt(center_global)
    assert hit is not None and (hit is mini or mini.isAncestorOf(hit)), (
        f"rail mini is not the pointer target at its own center: hit={_name(hit)}"
    )
    ancestor = page.scrollAreaWidgetContents_4
    assert ancestor is not deck and not deck.isAncestorOf(ancestor), "test ancestor must be outside the deck"
    local = ancestor.mapFromGlobal(center_global)
    assert ancestor.rect().contains(local), "rail mini center does not map into the page content ancestor"

    QTest.mousePress(ancestor, Qt.MouseButton.LeftButton, pos=local)
    _settle(qapp, 4)
    assert deck.current() == "upscale", (
        "a press over an inside-deck rail mini delivered to an outside-deck ancestor closed the card"
    )
    QTest.mouseRelease(ancestor, Qt.MouseButton.LeftButton, pos=local)
    _settle(qapp, 4)
    assert deck.current() == "upscale"

    # A direct rail-mini click still swaps the stage (never closes): click target is the mini itself.
    scenario = _scenario(qapp, page, root)
    scenario.click(mini, expect_state={"deck_open": "denoise", "current": "denoise"})
    _assert_clean(scenario.report())
    assert deck.current() == "denoise", f"rail click while open produced {deck.current()!r} instead of 'denoise'"

    # And a QTest press delivered straight to the mini propagates through the same ancestors without closing.
    scenario2 = _scenario(qapp, page, root)
    scenario2.click(tile, expect_state={"deck_open": "upscale", "current": "upscale"})
    _assert_clean(scenario2.report())
    mini2 = rail_mini(deck, "denoise")
    QTest.mouseClick(mini2, Qt.MouseButton.LeftButton)
    _settle(qapp, 8)
    assert deck.current() == "denoise", (
        f"direct rail-mini click while open produced {deck.current()!r} instead of 'denoise'"
    )


# --- 2D layout map: closed grid rows/columns/nearest vs open card rail-left geometry -------------


def test_layout_map_closed_grid_and_open_card_2d_geometry(qapp, nav_cleanup):
    """The live 2D map proves the deck's real placement: a grid when closed, rail LEFT of content when open."""
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    layout = LayoutMap(root, window=root)

    # --- closed grid: real row bands + columns + nearest directional neighbours for the tiles ---
    tiles = list(deck.tiles())
    tile_boxes = [layout.box(tile) for tile in tiles]
    assert all(box is not None and box.visible and box.focusable for box in tile_boxes)
    closed_rows = layout.rows_for(tiles)
    assert [len(row) for row in closed_rows] == [4, 1], (
        f"expected the closed deck to map to a 4-tile band above a 1-tile band: "
        f"{[[box.label for box in row] for row in closed_rows]}"
    )
    closed_columns = layout.columns_for(tiles)
    assert len(closed_columns) == 4, "four distinct card columns are mapped"
    # Center x grows within each row band; rows are stacked strictly top-to-bottom (real y geometry).
    for row in closed_rows:
        centers = [box.cx for box in row]
        assert centers == sorted(centers), f"row band is not x-ordered: {centers}"
    assert all(box.cy < closed_rows[1][0].cy for box in closed_rows[0])
    # Interpolate and upscale share the leftmost column (same x band); each column is ordered by x.
    left_column_ids = {id(box.widget) for box in closed_columns[0]}
    assert id(deck.tile("interpolate")) in left_column_ids
    assert id(deck.tile("upscale")) in left_column_ids
    col_x = [column[0].cx for column in closed_columns]
    assert col_x == sorted(col_x)
    # Nearest Left/Right/Up/Down for the top-row tiles, queried over the deck's own boxes.
    by_box = {box.widget: box for box in tile_boxes}
    nearest = {tile.tile_id(): layout.neighbors(by_box[tile], controls=tile_boxes) for tile in tiles}
    assert nearest["interpolate"]["Right"].widget is deck.tile("decompress")
    assert nearest["decompress"]["Left"].widget is deck.tile("interpolate")
    assert nearest["decompress"]["Right"].widget is deck.tile("denoise")
    assert nearest["denoise"]["Right"].widget is deck.tile("deblur")
    assert nearest["deblur"]["Right"] is None, "nothing is right of the top row's last tile"
    assert nearest["upscale"]["Up"].widget is deck.tile("interpolate"), (
        "Up from the second-row lead tile maps to the tile directly above")
    assert nearest["interpolate"]["Down"].widget is deck.tile("upscale")

    # --- open card: the rail minis are LEFT of every content control; content rows stack vertically ---
    tile = _open_card(page, qapp)
    layout.refresh()
    rail = _rail(deck)
    content = _content(deck)
    rail_boxes = [layout.box(mini) for mini in rail]
    content_boxes = [layout.box(member) for member in content]
    assert len(rail_boxes) == 4 and all(box is not None and box.visible for box in rail_boxes)
    assert all(box is not None and box.visible for box in content_boxes)
    # Relative geometry, no magic coordinates: the whole rail column sits strictly left of all content.
    rail_right = max(box.x + box.width for box in rail_boxes)
    content_left = min(box.x for box in content_boxes)
    assert rail_right <= content_left, (
        f"rail right edge {rail_right} must be left of content left edge {content_left}")
    assert all(rail_box.cx < content_box.cx for rail_box in rail_boxes for content_box in content_boxes)
    # Nearest Left from the first content control (over the deck's leaf controls) is a rail mini.
    open_pool = rail_boxes + content_boxes
    first_box = layout.box(content[0])
    first_left = layout.nearest(first_box, "Left", controls=open_pool)
    assert first_left is not None and first_left.widget in rail, (
        f"nearest Left from {first_box.label} is {first_left.label if first_left else None}, not a rail mini")
    # Nearest Right from the rail cursor (first mini) is a content control (the first content control here).
    rail_cursor = layout.box(rail[0])
    cursor_right = layout.nearest(rail_cursor, "Right", controls=open_pool)
    assert cursor_right is not None and cursor_right.widget in content, (
        f"nearest Right from rail cursor is {cursor_right.label if cursor_right else None}, not content")
    assert cursor_right.widget is content[0] or layout.box(cursor_right.widget).x > rail_cursor.x + rail_cursor.width
    # Content rows mapped from geometry equal the deck's declared bands, one vertical stack top-to-bottom.
    mapped_rows = layout.rows_for(content)
    declared_rows = [[member for member in (row if isinstance(row, (list, tuple)) else [row])]
                     for row in deck.nav_rows()]
    assert [[id(box.widget) for box in row] for row in mapped_rows] == \
        [[id(member) for member in row] for row in declared_rows], (
            "the mapped 2D content bands must match the declared row bands")
    assert len(mapped_rows) >= 5
    for upper, lower in zip(mapped_rows, mapped_rows[1:]):
        assert max(box.cy for box in upper) < min(box.cy for box in lower), (
            "content bands must stack strictly downwards")
        assert max(box.y + box.height for box in upper) <= min(box.y for box in lower), (
            "stacked content bands must not vertically overlap")


# --- seeded geometry-aware monkey over the deck controls, closed and open states ----------------


def _deck_control_targets(deck, layout):
    """Targets callback returning ONLY deck controls (closed tiles, open content, close, rail minis)."""

    def targets():
        controls = [
            t for t in deck.tiles()
            if t.isVisible() and t.isEnabled() and t.state() != "open"
        ]
        current = deck.current()
        if current is not None:
            for row in deck.nav_rows() or []:
                members = row if isinstance(row, (list, tuple)) else [row]
                for member in members:
                    if isinstance(member, QWidget) and member.isVisible() and member.isEnabled():
                        controls.append(member)
            open_tile = deck.tile(current)
            close = getattr(open_tile, "_close", None)
            if close is not None and close.isVisible() and close.isEnabled():
                # Clicking close declares its own widget target hidden after the click; a map-sampled window
                # point targets the same close control without reading that self-hiding action as a defect.
                point = layout.sample_point(close)
                if point is not None:
                    controls.append(point)
        return controls

    return targets


def _general_control_targets(page, deck, layout):
    """Deck controls plus one safe non-focusable page target, so the monkey can click outside an open card.

    The page label is non-mutating and takes no keyboard focus: after the outside click closes the card,
    focus is restored to the opener tile (mouse modality) and the next key stays on the deck contract.
    (A focusable text field is covered deterministically in the scenario click-outside tests instead; leaving
    the monkey's random keys on a page line edit would insert text / clear focus outside the deck's contract.)
    """
    deck_targets = _deck_control_targets(deck, layout)

    def targets():
        return [*deck_targets(), page.label_12]

    return targets


def _deck_monkey_checks(deck):
    def focus_inside_deck_when_open(ctx):
        state = ctx.get("state") or {}
        if state.get("deck_open") is None:
            return True
        focus = ctx.get("focus")
        if focus is None:
            return False, "focus is None while a stage is open"
        if not (focus is deck or deck.isAncestorOf(focus)):
            return False, f"focus left the open deck for {ctx.get('after')}"
        return True

    return {"focus-inside-deck-when-open": focus_inside_deck_when_open}


def _assert_monkey_geometry_clean(report, deck, *, seed, label):
    assert report.ok, f"monkey {label} seed {seed} failed: {report.summary()}\n{report.canonical()}"
    assert report.findings == [], f"monkey {label} seed {seed} recorded findings: {report.findings}"
    assert not [finding for finding in report.findings if finding.get("kind") == "spatial-jump"]
    bad_violations = [
        violation
        for record in report.trace
        for violation in record.get("violations", [])
        if violation.get("kind") in ("focus-lost", "spatial-jump")
        or str(violation.get("kind") or "").startswith("click-")
    ]
    assert not bad_violations, f"monkey {label} seed {seed} recorded violations: {bad_violations}"
    seen = {record.get("state", {}).get("deck_open") for record in report.trace}
    assert None in seen, f"seed {seed} never visited the closed state: {sorted(map(str, seen))}"
    assert any(value is not None for value in seen), (
        f"seed {seed} never visited an open state: {sorted(map(str, seen))}"
    )
    valid_ids = {t.tile_id() for t in deck.tiles()}
    arrow_records = []
    for record in report.trace:
        state = record.get("state") or {}
        assert state.get("current") is None or state.get("current") in valid_ids
        assert state.get("deck_open") == state.get("current")
        if state.get("deck_open") is not None:
            assert state.get("focus_inside_deck") is True, (
                f"seed {seed} step {record['index']} {record['action']} left the open deck for {record['after']}"
            )
        arrow = (record.get("geometry") or {}).get("arrow")
        if arrow is not None:
            arrow_records.append(arrow)
        assert not [violation for violation in record.get("violations", [])
                    if violation.get("kind") == "spatial-jump"], (
            f"seed {seed} step {record['index']} recorded a spatial-jump: {record}"
        )
    assert arrow_records, f"seed {seed} exercised no direction-changing arrow"
    assert all(arrow["ok"] and arrow["kind"] is None and not arrow.get("allowed")
               for arrow in arrow_records), (
        f"seed {seed} arrow geometry failures/waivers: {[a for a in arrow_records if not a['ok'] or a.get('allowed')]}"
    )
    # Mouse clicks landed on map-sampled unoccluded points: widget targets take geometry.source == "layout",
    # and at least one such click hit its chosen target label (close is targeted by a map-sampled window point).
    clicks = [record for record in report.trace if (record.get("action") or {}).get("type") == "click"]
    assert clicks, f"seed {seed} executed no mouse click"
    widget_clicks = [record for record in clicks
                     if not str((record.get("action") or {}).get("target") or "").startswith("point(")]
    assert widget_clicks, f"seed {seed} clicked no deck widget through the layout map"
    assert all(record["geometry"].get("source") == "layout" for record in widget_clicks), (
        f"seed {seed} clicked a widget at a non-map-sampled point: "
        f"{[record['geometry'] for record in widget_clicks if record['geometry'].get('source') != 'layout']}"
    )
    sampled_hits = [
        record["geometry"] for record in widget_clicks
        if record["geometry"].get("source") == "layout"
        and record["geometry"].get("hit_control") is not None
        and record["geometry"].get("hit_control") == record["geometry"].get("target")
    ]
    assert sampled_hits, f"seed {seed} had no map-sampled click that hit its target label"


def _build_bare_deck(qapp, nav_cleanup):
    """A window holding ONLY the deck, so every arrow/Tab key is measurable without a page behind it."""
    from PySide6.QtWidgets import QComboBox, QPushButton, QVBoxLayout

    from sli_ui_toolkit import ThemeManager
    from sli_ui_toolkit.managers import ToolbarRowsSection

    from src.ui.navigation.page_navigation import decorate_nested
    from src.ui.theme import toolkit_theme
    from src.ui.widgets.tile_deck import TileDeck

    theme = ThemeManager.get_instance()
    theme.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    theme.set_theme("light")
    root = QWidget()
    root.setObjectName("bareDeckRoot")
    column = QVBoxLayout(root)
    deck = TileDeck(root)
    deck.setObjectName("pipelineDeck")
    deck.set_animated(False)
    for tile_id in ("interpolate", "decompress", "denoise", "deblur", "upscale"):
        deck.add_tile(tile_id, title=tile_id, detail=tile_id)
    for tile_id in ("interpolate", "decompress", "denoise", "deblur", "upscale"):
        panel = QWidget()
        panel.setObjectName(f"{tile_id}StagePanel")
        layout = QVBoxLayout(panel)
        for index in range(3):
            button = QPushButton(f"{tile_id} button {index}", panel)
            button.setObjectName(f"{tile_id}Button{index}")
            layout.addWidget(button)
        combo = QComboBox(panel)
        combo.setObjectName(f"{tile_id}Combo")
        combo.addItems(["a", "b"])
        layout.addWidget(combo)
        deck.tile(tile_id).set_panel(panel)
    column.addWidget(deck)
    root.resize(900, 1000)
    root.show()
    _settle(qapp, 8)
    section = ToolbarRowsSection(lambda: [deck], tag="bare-deck-scenario")
    decorate_nested(section, ((deck, deck),), tag="bare-deck")
    nav_cleanup.register(root, section)
    _settle(qapp, 4)
    deck.set_animated(False)
    _settle(qapp, 4)
    _BUILT_ROOTS.append(root)
    return deck, root


def _assert_outside_click_closed_open_card(report, page, *, initial_current, seed):
    """The trace must contain an outside click on a page control that closed an open card."""
    page_targets = {f"#{_name(page.label_12)}"}
    previous_current = initial_current
    for record in report.trace:
        action = record.get("action") or {}
        state = record.get("state") or {}
        target = str(action.get("target") or "")
        if (action.get("type") == "click"
                and any(target.endswith(suffix) for suffix in page_targets)
                and previous_current is not None
                and state.get("current") is None):
            return
        previous_current = state.get("current")
    raise AssertionError(
        f"seed {seed} trace has no outside-click step on a page control that closed an open card: "
        f"{[(r.get('action', {}).get('type'), r.get('action', {}).get('target'), (r.get('state') or {}).get('current')) for r in report.trace]}"
    )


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

    probe = NavProbe(QApplication.instance(), root, Qt, _qt_test())
    probe.quiesce()
    layout = LayoutMap(root, window=root)
    initial_current = deck.current()
    monkey = NavMonkey(
        probe,
        root=root,
        state=_state_for(page, deck),
        checks={**_deck_checks(page, deck), **_deck_monkey_checks(deck)},
        targets=_general_control_targets(page, deck, layout),
        layout=layout,
        geometry_checks=True,
        # The closed grid's Up/Down and Tab/Backtab edges yield to the page by contract, so this page-scoped
        # run uses the deck-confined horizontal/activation/Escape/click alphabet; the full default alphabet
        # (vertical arrows + Tab/Backtab) runs on the bare deck below, and the scenario test walks every key.
        keys=("Left", "Right", "Return", "Enter", "Space", "Escape"),
        mouse=("click",),
        buttons=("Left",),
    )
    report = monkey.run(seed=seed, steps=90)
    _assert_monkey_geometry_clean(report, deck, seed=seed, label=f"general(start_open={start_open})")
    _assert_outside_click_closed_open_card(
        report, page, initial_current=initial_current, seed=seed
    )


@pytest.mark.parametrize("seed,start_open", [(7, True), (23, False)])
def test_nav_geometry_monkey_full_key_alphabet_on_bare_deck(qapp, nav_cleanup, seed, start_open):
    deck, root = _build_bare_deck(qapp, nav_cleanup)
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    if start_open:
        from PySide6.QtTest import QTest

        QTest.keyClick(tile, Qt.Key.Key_Return)
        _settle(qapp, 12)
        assert deck.current() == "upscale"
    else:
        assert deck.current() is None

    probe = NavProbe(QApplication.instance(), root, Qt, _qt_test())
    probe.quiesce()
    layout = LayoutMap(root, window=root)
    monkey = NavMonkey(
        probe,
        root=root,
        state=_state_for(None, deck),
        checks=_deck_monkey_checks(deck),
        targets=_deck_control_targets(deck, layout),
        layout=layout,
        geometry_checks=True,
        mouse=("click",),
        buttons=("Left",),
    )
    report = monkey.run(seed=seed, steps=90)
    _assert_monkey_geometry_clean(report, deck, seed=seed, label=f"bare-deck(start_open={start_open})")
