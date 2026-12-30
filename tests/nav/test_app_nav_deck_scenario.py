"""Stateful scenario + seeded monkey proof for the inline open-card deck contract.

The card contract is exercised through the real toolkit ``NavScenario`` / ``NavMonkey``: real key and
mouse events over the GeneralSettingsPage deck, registered through the shell's one ``ToolbarRowsSection``
with ``decorate_navigation`` and the process-wide ``NavigationManager``. Open stages are ordinary INLINE
page content, not a modal surface:

* ``TileDeck.nav_rows()`` is the single row declaration: closed grid rows, or every open stage's
  close-button header row followed by its grouped content rows concatenated in ``open_stages()`` order
  (top-to-bottom visual order);
* Up/Down walk all open rows across card boundaries and yield at the deck's outer edges to the
  page rows above/below (ordinary ``ToolbarRowsSection`` hand-off, no clamp); Up from a card's first
  content row reaches that card's close button; Home/End are the first close / last content;
* Right inside a declared row follows the toolkit default (row edge consumed); Left at a row's left edge
  reaches the nearest visible closed rail mini by vertical geometry; Home/End map to the first/last content
  of the deck rows;
* rail minis are the CLOSED tiles only (``tile_id not in opens``); Left on a rail mini is consumed, Right
  enters the nearest visible declared row control (including a close header row) of any open stage by
  vertical geometry, and Up/Down walk the closed rail minis top-to-bottom (yielding at the ends to the
  page rows above/below); open tile/panel chrome keeps the toolkit bootstrap; native Qt Tab/click still
  reaches everything without a trap;
* Tab/Backtab are native: they leave the open card into the page and return, visiting page controls and
  closed rail minis without confinement;
* Escape closes the owning open card (panel-scoped QShortcut from panel content, deck-level fallback from
  close/tile/deck/rail focus) and restores THAT card's opener with the keyboard ring; remaining stages stay
  open and re-stack;
* Shift+Return/Space/Enter on a focused rail mini stacks the stage (same ``add_requested`` as the pointer
  rail + control); plain activation still swaps; auto-repeat is suppressed;
* a mouse press on a page control while a stage is open leaves the card open and reaches the target
  normally (no outside-close guard).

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

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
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
    # A click in a previous page/test can leave the toolkit's click-realign anchor pending in the shared
    # manager; clear it so the next page's first arrow navigates from its own focus.
    cancel = getattr(manager, "cancel_click_realign", None)
    if callable(cancel):
        cancel()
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


def _rows(deck) -> list[list[QWidget]]:
    rows: list[list[QWidget]] = []
    for row in deck.nav_rows() or []:
        members = list(row) if isinstance(row, (list, tuple)) else [row]
        rows.append([member for member in members if isinstance(member, QWidget)])
    return rows


def _content(deck) -> list[QWidget]:
    return [member for row in _rows(deck) for member in row]


def _stage_content(deck, tile_id: str) -> list[QWidget]:
    members: list[QWidget] = []
    for row in deck.stage_rows(tile_id):
        for member in (list(row) if isinstance(row, (list, tuple)) else [row]):
            if isinstance(member, QWidget):
                members.append(member)
    return members


def _open_card(page, qapp) -> QWidget:
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.current() == "upscale"
    return tile


def _add_by_shift(page, qapp, tile_id: str, key=Qt.Key.Key_Return) -> None:
    deck = page.pipelineDeck
    mini = deck.tile(tile_id)
    assert mini is not None and mini.state() == "mini", f"{tile_id} is not a closed rail mini"
    _focus_widget(mini, qapp)
    QTest.keyClick(mini, key, Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp, 12)


def _open_stack(page, qapp) -> None:
    _open_card(page, qapp)
    _add_by_shift(page, qapp, "deblur")
    deck = page.pipelineDeck
    assert deck.open_stages() == ["upscale", "deblur"]
    assert QApplication.focusWidget() is page.deblurCheckBox


def _rail(deck) -> list[QWidget]:
    return [tile for tile in deck._rail_tiles() if tile.isVisible() and tile.isEnabled()]


def _deck_rect(widget: QWidget, deck) -> "QRect":
    from PySide6.QtCore import QPoint, QRect

    return QRect(widget.mapTo(deck, QPoint(0, 0)), widget.size())


def _vertical_overlap(a, b) -> bool:
    return min(a.bottom(), b.bottom()) >= max(a.top(), b.top())


def _spatial_pick(deck, reference: QWidget, candidates: list[QWidget]) -> QWidget:
    ref = _deck_rect(reference, deck)
    rects = [(candidate, _deck_rect(candidate, deck)) for candidate in candidates]
    overlapping = [(candidate, rect) for candidate, rect in rects if _vertical_overlap(ref, rect)]
    pool = overlapping or rects
    return min(
        pool,
        key=lambda pair: (abs(pair[1].center().y() - ref.center().y()), pair[1].top(), pair[1].left()),
    )[0]


def _rail_order(deck) -> list[QWidget]:
    return sorted(_rail(deck), key=lambda mini: (_deck_rect(mini, deck).top(), _deck_rect(mini, deck).left()))


def _nearest_rail(deck, widget: QWidget) -> QWidget | None:
    rail = _rail(deck)
    return _spatial_pick(deck, widget, rail) if rail else None


def _nearest_content(deck, widget: QWidget) -> QWidget | None:
    content = _content(deck)
    return _spatial_pick(deck, widget, content) if content else None


def _arrow_records(report) -> list[tuple[dict, dict]]:
    return [
        (record, record["geometry"]["arrow"])
        for record in report.trace
        if (record.get("geometry") or {}).get("arrow") is not None
    ]


def _object_part(qualified: str) -> str:
    return qualified.split("#", 1)[-1] if "#" in qualified else qualified


def _state_for(page, deck):
    def state():
        focus = QApplication.focusWidget()
        return {
            "deck_open": deck.current(),
            "current": deck.current(),
            "open_stages": tuple(deck.open_stages()),
            "focus": _name(focus),
            "focus_inside_deck": bool(
                focus is not None and (focus is deck or deck.isAncestorOf(focus))
            ),
        }

    return state


def _deck_checks(page, deck):
    def open_state_valid(ctx):
        state = ctx.get("state") or {}
        opens = tuple(state.get("open_stages") or ())
        current = state.get("current")
        if current != state.get("deck_open"):
            return False, f"state mismatch deck_open={state.get('deck_open')!r} current={current!r}"
        valid_ids = {tile.tile_id() for tile in deck.tiles()}
        if any(open_id not in valid_ids for open_id in opens):
            return False, f"invalid open id in {opens!r}"
        if len(set(opens)) != len(opens):
            return False, f"duplicate open id in {opens!r}"
        expected = opens[-1] if opens else None
        if current != expected:
            return False, f"current {current!r} != last open {expected!r} ({opens!r})"
        return True

    return {"open-state-valid": open_state_valid}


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


def _in_row(widget, row) -> bool:
    return any(widget is member for member in row)


def _assert_arrows_geometry_clean(report, *, require_records: bool = True) -> None:
    arrows = [record["geometry"]["arrow"] for record in report.trace
              if (record.get("geometry") or {}).get("arrow") is not None]
    if require_records:
        assert arrows, "expected geometry-aware arrow records in the scenario trace"
    assert all(arrow["ok"] and arrow["kind"] is None for arrow in arrows), (
        f"an arrow moved against the 2D map: {[a for a in arrows if not a['ok']]}"
    )
    assert not [finding for finding in report.findings if finding.get("kind") == "spatial-jump"]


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
        scenario.key(key, expect_focus=first,
                     expect_state={"deck_open": "upscale", "current": "upscale",
                                   "open_stages": ("upscale",)})
        _assert_clean(scenario.report())
        assert deck.current() == "upscale", f"{key} did not open the upscale stage"
        assert deck.open_stages() == ["upscale"]
        assert QApplication.focusWidget() is first, (
            f"{key} focused {_name(QApplication.focusWidget())}, not the first content control"
        )
        trace_state = scenario.report().trace[-1]["state"]
        assert trace_state["deck_open"] == "upscale" and trace_state["current"] == "upscale"
        assert trace_state["open_stages"] == ("upscale",)
        assert trace_state["focus_inside_deck"] is True

    if deck.current() is not None:
        deck.close()
        _settle(qapp, 10)
    _focus_widget(tile, qapp)
    scenario = _scenario(qapp, page, root)
    scenario.click(tile, expect_focus=first,
                   expect_state={"deck_open": "upscale", "current": "upscale",
                                 "open_stages": ("upscale",)})
    _assert_clean(scenario.report())
    assert deck.current() == "upscale", "clicking a closed tile did not open its stage"
    assert QApplication.focusWidget() is first, (
        f"click-open focused {_name(QApplication.focusWidget())}, not the first content control"
    )


# --- single open: inline rows, page yield on edges, row-confined Left/Right --------------------


def test_open_card_rows_inline_yield_to_page_and_row_edges_consume(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    _open_card(page, qapp)
    rows = _rows(deck)
    assert rows == [[member for member in (row if isinstance(row, (list, tuple)) else [row])]
                    for row in deck.stage_rows("upscale")]
    close = deck.tile("upscale")._close
    assert rows[0] == [close], "an open stage declares its close button as its header row"
    assert rows[1] == [page.upscaleCheckBox]
    content = _content(deck)
    rail = _rail(deck)
    assert [t.tile_id() for t in rail] == ["interpolate", "decompress", "denoise", "deblur"]
    assert all(rail_mini not in content for rail_mini in rail), "rail minis are not declared content rows"

    scenario = _scenario(qapp, page, root)
    # Down walks every declared band (close row -> content rows); the composite custom-model pair is one row.
    _focus_widget(rows[0][0], qapp)
    scenario.key("Down", expect_focus=rows[1][0])
    scenario.key("Down", expect_focus=rows[2][0])
    scenario.key("Down", check=lambda ctx: _in_row(ctx["focus"], rows[3]))
    for index in range(4, len(rows)):
        scenario.key("Down", expect_focus=rows[index][0])
    # Down at the deck's bottom edge yields to the page row below (ordinary ToolbarRowsSection hand-off).
    scenario.key("Down", expect_focus=page.addToRenderQueueButton,
                 expect_state={"open_stages": ("upscale",)})
    assert not deck.isAncestorOf(QApplication.focusWidget())

    # Up from the first content row reaches the card's close header; Up at the stack's top close row
    # yields to the page row above.
    _focus_widget(rows[1][0], qapp)
    scenario.key("Up", expect_focus=close)
    scenario.key("Up", expect_focus=page.backendComboBox,
                 expect_state={"open_stages": ("upscale",)})
    assert not deck.isAncestorOf(QApplication.focusWidget())

    # Home/End map to the stack endpoints: the first close of the first open card / the last content control.
    _focus_widget(rows[3][0], qapp)
    scenario.key("Home", expect_focus=close)
    scenario.key("End", expect_focus=content[-1])

    # Right inside a row follows the toolkit default (right edge consumes); Left at a row's left edge
    # reaches the nearest visible closed rail mini by vertical geometry.
    pair_first, pair_second = rows[3]
    _focus_widget(pair_first, qapp)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Left", expect_focus=pair_first)
    expected_rail = _nearest_rail(deck, pair_first)
    assert expected_rail in rail
    scenario.key("Left", expect_focus=expected_rail, expect_state={"open_stages": ("upscale",)})

    # Close header row: Left reaches the nearest rail mini, Right consumes, Down enters first content.
    scenario.key("Home", expect_focus=close)
    scenario.key("Left", expect_focus=_nearest_rail(deck, close),
                 expect_state={"open_stages": ("upscale",)})
    _focus_widget(close, qapp)
    scenario.key("Right", expect_focus=close)
    scenario.key("Down", expect_focus=page.upscaleCheckBox)

    # Rail mini: Left consumes, Up/Down walk the closed rail minis top-to-bottom and yield to the page
    # rows above/below at the ends, Right enters the nearest visible row control by vertical geometry.
    rail_order = _rail_order(deck)
    assert rail_order == rail
    _focus_widget(rail_order[0], qapp)
    scenario.key("Left", expect_focus=rail_order[0])
    for upper, lower in zip(rail_order, rail_order[1:]):
        assert upper is not lower
        scenario.key("Down", expect_focus=lower)
    scenario.key("Down", expect_focus=page.addToRenderQueueButton,
                 expect_state={"open_stages": ("upscale",)})
    _focus_widget(rail_order[-1], qapp)
    for lower, upper in reversed(list(zip(rail_order, rail_order[1:]))):
        scenario.key("Up", expect_focus=lower)
    scenario.key("Up", expect_focus=page.backendComboBox,
                 expect_state={"open_stages": ("upscale",)})
    for mini in rail:
        _focus_widget(mini, qapp)
        scenario.key("Right", expect_focus=_nearest_content(deck, mini),
                     expect_state={"open_stages": ("upscale",)})

    # From the first content control, Left reaches the nearest rail mini; Right consumes at its row edge.
    _focus_widget(page.upscaleCheckBox, qapp)
    scenario.key("Left", expect_focus=_nearest_rail(deck, page.upscaleCheckBox))
    _focus_widget(page.upscaleCheckBox, qapp)
    scenario.key("Right", expect_focus=page.upscaleCheckBox)
    report = scenario.report()
    _assert_clean(report)
    _assert_arrows_geometry_clean(report)
    for record in report.trace:
        if record.get("action", {}).get("type") == "key":
            state = record.get("state") or {}
            assert state.get("open_stages") == ("upscale",)


# --- native Tab/Backtab: leaves the open card, visits page and rail, returns -------------------


def test_tab_is_native_leaves_and_returns_to_open_card(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_card(page, qapp)
    close = tile._close
    rail = _rail(deck)
    content = _content(deck)

    _focus_widget(page.upscaleCheckBox, qapp)
    scenario = _scenario(qapp, page, root)
    visited: list[QWidget] = []
    rail_keyboard: list[bool] = []
    for _ in range(140):
        scenario.key("Tab")
        focus = QApplication.focusWidget()
        visited.append(focus)
        if focus in rail:
            rail_keyboard.append(bool(focus._keyboard_focus))
    visited_ids = {id(widget) for widget in visited if widget is not None}
    # Tab is not confined: it reaches open content, the close header row, the closed rail minis and page controls.
    assert any(widget is page.inputFileText for widget in visited), "Tab never reached a page control"
    assert any(widget is page.addToRenderQueueButton or widget is page.backendComboBox for widget in visited)
    assert any(widget is rail_mini for widget in visited for rail_mini in rail), (
        "Tab never reached a closed rail mini"
    )
    assert any(widget is panel_control for widget in visited for panel_control in content), (
        "Tab never walked the open card content"
    )
    assert any(widget is close for widget in visited), "Tab never reached the close button"
    assert len(visited_ids) > 10, (
        f"Tab looped inside a tiny set (confinement): {[_name(w) for w in visited[:20]]}"
    )
    # Keyboard Tab focus paints the deck keyboard ring on a rail mini reached through native order.
    assert rail_keyboard and all(rail_keyboard), (
        f"a rail mini reached by Tab did not paint its keyboard ring: {rail_keyboard}"
    )
    report = scenario.report()
    _assert_clean(report)

    # Backtab from a page control returns to the open card content natively.
    _focus_widget(page.inputFileText, qapp)
    scenario2 = _scenario(qapp, page, root)
    returned = None
    for _ in range(80):
        scenario2.key("Backtab")
        focus = QApplication.focusWidget()
        if focus is not None and (focus is tile or tile.isAncestorOf(focus)):
            returned = focus
            break
    assert returned is not None, "Backtab from the page never returned to the open card"
    _assert_clean(scenario2.report())


# --- Escape restoration, click close/rail switch, mixed click+key ------------------------------


def test_escape_deep_child_rail_and_click_restore_opener_and_clicks_work(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = _open_card(page, qapp)
    first = page.upscaleCheckBox

    scenario = _scenario(qapp, page, root)
    # Reach a deep panel child via real arrows (Down to the model combo), then Escape closes and restores
    # the opener tile with keyboard focus ring.
    scenario.key("Down", expect_focus=page.upscaleModelComboBox)
    scenario.key("Escape", expect_focus=tile, expect_state={"deck_open": None, "current": None,
                                                            "open_stages": ()})
    _assert_clean(scenario.report())
    assert deck.current() is None
    assert QApplication.focusWidget() is tile
    assert tile._keyboard_focus is True, "Escape must restore the opener tile with keyboard focus modality"

    # Reopen via Space; Escape from a rail mini falls back to the last-opened card and restores its opener.
    scenario2 = _scenario(qapp, page, root)
    _focus_widget(tile, qapp)
    scenario2.key("Space", expect_focus=first, expect_state={"open_stages": ("upscale",)})
    rail_mini_widget = rail_mini(deck, "interpolate")
    _focus_widget(rail_mini_widget, qapp)
    scenario2.key("Escape", expect_focus=tile, expect_state={"open_stages": ()})
    _assert_clean(scenario2.report())
    assert deck.current() is None and QApplication.focusWidget() is tile

    # Click close via a real window point on the close button: closes and restores the opener; mouse
    # modality must not leave the keyboard ring painted on the opener.
    scenario3 = _scenario(qapp, page, root)
    _focus_widget(tile, qapp)
    scenario3.key("Return", expect_focus=first)
    close = tile._close
    point = close.mapTo(root, close.rect().center())
    scenario3.click((point.x(), point.y()), expect_focus=tile, expect_state={"open_stages": ()})
    _assert_clean(scenario3.report())
    assert deck.current() is None, "clicking the close button did not close the stage"
    assert QApplication.focusWidget() is tile
    assert tile._keyboard_focus is False, "mouse-only focus must not paint the keyboard focus ring"

    # Click open then click a closed rail mini: swaps the stage and focuses the new card's first content.
    scenario4 = _scenario(qapp, page, root)
    scenario4.click(tile, expect_focus=first, expect_state={"open_stages": ("upscale",)})
    decompress = rail_mini(deck, "decompress")
    scenario4.click(decompress, expect_state={"open_stages": ("decompress",)})
    _assert_clean(scenario4.report())
    assert deck.current() == "decompress"
    assert QApplication.focusWidget() is page.decompressCheckBox, (
        f"rail click focused {_name(QApplication.focusWidget())}, not the new card's first content"
    )
    assert deck.open_stages() == ["decompress"]

    # Mixed click + key: click opens, Tab moves to the next content control, Escape restores the opener tile.
    scenario5 = _scenario(qapp, page, root)
    scenario5.key("Escape", expect_state={"open_stages": ()})
    scenario5.click(tile, expect_focus=first, expect_state={"open_stages": ("upscale",)})
    scenario5.key("Tab", expect_focus=page.upscaleModelComboBox)
    scenario5.key("Escape", expect_focus=tile, expect_state={"open_stages": ()})
    _assert_clean(scenario5.report())
    assert deck.current() is None and QApplication.focusWidget() is tile


def rail_mini(deck, tile_id: str):
    mini = deck.tile(tile_id)
    assert mini is not None and mini.state() == "mini", f"{tile_id} is not a rail mini"
    return mini


# --- page clicks are ordinary inline mouse: open card stays open --------------------------------


def test_page_click_while_open_keeps_card_open_and_focuses_target(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    first = page.upscaleCheckBox
    assert not hasattr(page, "_deck_press_guard"), "the outside-press modal guard must be removed"
    assert not hasattr(page, "_deck_opener"), "the single opener slot was replaced by the per-tile map"

    # Closed: a page-control click focuses it normally and opens nothing.
    scenario = _scenario(qapp, page, root)
    scenario.click(page.inputFileText, expect_focus=page.inputFileText,
                   expect_state={"open_stages": ()})
    _assert_clean(scenario.report())
    assert deck.current() is None
    assert QApplication.focusWidget() is page.inputFileText

    # Open via Return, then click the page input: the click reaches and focuses the input, and the
    # open card stays open (inline content, no outside-close guard).
    _focus_widget(tile, qapp)
    scenario2 = _scenario(qapp, page, root)
    scenario2.key("Return", expect_focus=first, expect_state={"open_stages": ("upscale",)})
    scenario2.click(page.inputFileText, expect_focus=page.inputFileText,
                    expect_state={"open_stages": ("upscale",), "current": "upscale"})
    _assert_clean(scenario2.report())
    assert deck.current() == "upscale", "clicking a page control closed the open card"
    assert deck.open_stages() == ["upscale"]
    assert QApplication.focusWidget() is page.inputFileText, (
        f"page click did not reach the target: focus is {_name(QApplication.focusWidget())}"
    )

    # Click on a non-focusable page label while open leaves the card open too.
    scenario3 = _scenario(qapp, page, root)
    scenario3.click(page.label_12, expect_state={"open_stages": ("upscale",), "current": "upscale"})
    _assert_clean(scenario3.report())
    assert deck.open_stages() == ["upscale"]

    # Open via click, then a page click still leaves the card open and focuses the target.
    deck.close()
    _settle(qapp, 10)
    scenario4 = _scenario(qapp, page, root)
    scenario4.click(tile, expect_focus=first, expect_state={"open_stages": ("upscale",)})
    scenario4.click(page.inputFileText, expect_focus=page.inputFileText,
                    expect_state={"open_stages": ("upscale",)})
    _assert_clean(scenario4.report())
    assert deck.open_stages() == ["upscale"]
    assert QApplication.focusWidget() is page.inputFileText


def test_clicks_in_other_window_and_propagated_deck_press_leave_card_open(qapp, nav_cleanup):
    from PySide6.QtWidgets import QPushButton, QVBoxLayout

    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    scenario = _scenario(qapp, page, root)
    scenario.key("Return", expect_focus=page.upscaleCheckBox, expect_state={"open_stages": ("upscale",)})
    mini = rail_mini(deck, "decompress")
    # A press in ANOTHER top-level window is independent of this page's open card.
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
        assert deck.open_stages() == ["upscale"], "a press in another window closed this page's open card"
    finally:
        other.close()
        other.deleteLater()
        _settle(qapp, 2)

    # An ignored MouseButtonPress propagates to outside-deck ancestors; with no guard it must not close
    # the open card (and a rail click still swaps).
    center_global = mini.mapToGlobal(mini.rect().center())
    ancestor = page.scrollAreaWidgetContents_4
    assert ancestor is not deck and not deck.isAncestorOf(ancestor), "test ancestor must be outside the deck"
    local = ancestor.mapFromGlobal(center_global)
    assert ancestor.rect().contains(local), "rail mini center does not map into the page content ancestor"
    QTest.mousePress(ancestor, Qt.MouseButton.LeftButton, pos=local)
    _settle(qapp, 4)
    assert deck.open_stages() == ["upscale"], "a propagated press outside the deck closed the open card"
    QTest.mouseRelease(ancestor, Qt.MouseButton.LeftButton, pos=local)
    _settle(qapp, 4)
    assert deck.open_stages() == ["upscale"]
    scenario.click(mini, expect_state={"open_stages": ("decompress",)})
    _assert_clean(scenario.report())
    assert deck.open_stages() == ["decompress"]


# --- multi-open: Shift activation, stack rows, owning Escape, inline mouse ----------------------


def test_multi_open_shift_activation_stacks_and_plain_activation_swaps(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    upscale = deck.tile("upscale")
    deblur = deck.tile("deblur")

    _focus_widget(upscale, qapp)
    QTest.keyClick(upscale, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.open_stages() == ["upscale"]
    assert QApplication.focusWidget() is page.upscaleCheckBox
    assert page._deck_openers["upscale"] is upscale

    for key in (Qt.Key.Key_Return, Qt.Key.Key_Space, Qt.Key.Key_Enter):
        if deck.is_open("deblur"):
            deck.close("deblur")
            _settle(qapp, 8)
            assert deck.open_stages() == ["upscale"]
        _add_by_shift(page, qapp, "deblur", key=key)
        assert deck.open_stages() == ["upscale", "deblur"], f"Shift+{key.name} did not stack deblur"
        assert upscale.state() == "open" and deblur.state() == "open"
        assert QApplication.focusWidget() is page.deblurCheckBox, (
            f"Shift+{key.name} focused {_name(QApplication.focusWidget())}, not the added card's first content"
        )
        assert page._deck_openers["deblur"] is deblur
        assert [tile.tile_id() for tile in deck._rail_tiles()] == ["interpolate", "decompress", "denoise"]

    # The pointer rail + control is the same stacking signal.
    if deck.is_open("deblur"):
        deck.close("deblur")
        _settle(qapp, 8)
    control = deblur.add_control()
    assert control is not None
    control.click()
    _settle(qapp, 12)
    assert deck.open_stages() == ["upscale", "deblur"]
    assert QApplication.focusWidget() is page.deblurCheckBox

    # Shift auto-repeat emits once (suppressed), then a non-repeat adds exactly once.
    deck.close("deblur")
    _settle(qapp, 8)
    _focus_widget(deblur, qapp)
    repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier, "", True)
    QApplication.sendEvent(deblur, repeat)
    _settle(qapp, 6)
    assert repeat.isAccepted()
    assert deck.open_stages() == ["upscale"], "Shift auto-repeat added a card"
    QTest.keyClick(deblur, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp, 12)
    assert deck.open_stages() == ["upscale", "deblur"], "Shift activation did not add exactly one card"

    # Plain Return on a rail mini SWAPS: only the target stage stays open.
    _focus_widget(deblur, qapp)          # deblur is open here; close it to get a closed rail mini state
    deck.close("deblur")
    _settle(qapp, 8)
    mini = deck.tile("interpolate")
    _focus_widget(mini, qapp)
    QTest.keyClick(mini, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.open_stages() == ["interpolate"], (
        f"plain Return on a rail mini must swap, got {deck.open_stages()}")
    assert upscale.state() == "mini" and QApplication.focusWidget() is page.interpolateCheckBox

    # Shift on a closed GRID tile behaves as plain activation (swap), not stack.
    deck.close()
    _settle(qapp, 10)
    assert deck.open_stages() == []
    _focus_widget(upscale, qapp)
    assert upscale.state() == "grid"
    QTest.keyClick(upscale, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    _settle(qapp, 12)
    assert deck.open_stages() == ["upscale"], "Shift on a grid tile must act as plain activation"
    assert QApplication.focusWidget() is page.upscaleCheckBox


def test_multi_open_nav_rows_walk_across_cards_and_yield_to_page(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    _open_stack(page, qapp)
    upscale_close = deck.tile("upscale")._close
    deblur_close = deck.tile("deblur")._close
    upscale_rows = [[member for member in row] for row in deck.stage_rows("upscale")]
    deblur_rows = [[member for member in row] for row in deck.stage_rows("deblur")]
    assert deck.nav_rows() == upscale_rows + deblur_rows, (
        "an open stack declares each open card's close row + content rows in open_stages() order")
    assert upscale_rows[0] == [upscale_close] and upscale_rows[1] == [page.upscaleCheckBox]
    assert deblur_rows[0] == [deblur_close] and deblur_rows[1] == [page.deblurCheckBox]
    upscale_content = _stage_content(deck, "upscale")
    deblur_content = _stage_content(deck, "deblur")
    assert page.reuseMode in upscale_content  # noqa: SLF001 - stage content identity
    assert page.deblurModelComboBox in deblur_content
    assert [tile.tile_id() for tile in deck._rail_tiles()] == ["interpolate", "decompress", "denoise"]
    assert deck._rail_tiles() and all(tile.state() == "mini" for tile in deck._rail_tiles())
    assert page.upscaleCheckBox not in _rail(deck) and page.deblurCheckBox not in _rail(deck)

    scenario = _scenario(qapp, page, root)
    # Up from a card's first content reaches that card's close header; another Up crosses to the top
    # card's last content; Down walks back across close rows into the bottom card's content.
    _focus_widget(page.deblurCheckBox, qapp)
    scenario.key("Up", expect_focus=deblur_close,
                 expect_state={"open_stages": ("upscale", "deblur")})
    scenario.key("Up", expect_focus=page.reuseMode,
                 expect_state={"open_stages": ("upscale", "deblur")})
    scenario.key("Down", expect_focus=deblur_close)
    scenario.key("Down", expect_focus=page.deblurCheckBox)
    # Down at the bottom of the stack yields to the page row below.
    _focus_widget(page.deblurModelComboBox, qapp)
    scenario.key("Down", expect_focus=page.addToRenderQueueButton,
                 expect_state={"open_stages": ("upscale", "deblur")})
    assert not deck.isAncestorOf(QApplication.focusWidget())
    # Up from the top card's first content reaches its close; Up from the top close yields above.
    _focus_widget(page.upscaleCheckBox, qapp)
    scenario.key("Up", expect_focus=upscale_close,
                 expect_state={"open_stages": ("upscale", "deblur")})
    scenario.key("Up", expect_focus=page.backendComboBox,
                 expect_state={"open_stages": ("upscale", "deblur")})
    assert not deck.isAncestorOf(QApplication.focusWidget())

    # Home/End map to the stack endpoints: the first close of the first open card / last content of the last.
    _focus_widget(page.deblurCheckBox, qapp)
    scenario.key("Home", expect_focus=upscale_close)
    scenario.key("End", expect_focus=deblur_content[-1])
    assert QApplication.focusWidget() is page.deblurModelComboBox

    # Right inside declared rows; Right at the right edge consumes; Left at a row's left edge reaches the
    # nearest visible closed rail mini by vertical geometry.
    pair_first, pair_second = next(row for row in upscale_rows
                                  if page.selectPytorchCustomModel in row)
    _focus_widget(pair_first, qapp)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Right", expect_focus=pair_second)
    scenario.key("Left", expect_focus=pair_first)
    scenario.key("Left", expect_focus=_nearest_rail(deck, pair_first),
                 expect_state={"open_stages": ("upscale", "deblur")})

    # Left from either card's close row or first content reaches a closed rail mini (never an open tile/panel).
    rail_order = _rail_order(deck)
    assert [t.tile_id() for t in rail_order] == ["interpolate", "decompress", "denoise"]
    assert rail_order == _rail(deck)
    rail = _rail(deck)
    open_tiles = {deck.tile("upscale"), deck.tile("deblur")}
    open_panels = {deck.tile("upscale").panel(), deck.tile("deblur").panel()}
    for control in (upscale_close, page.upscaleCheckBox, deblur_close, page.deblurCheckBox):
        _focus_widget(control, qapp)
        expected = _nearest_rail(deck, control)
        assert expected in rail and expected not in open_tiles and expected not in open_panels
        scenario.key("Left", expect_focus=expected,
                     expect_state={"open_stages": ("upscale", "deblur")})
        assert QApplication.focusWidget() is expected
    # Close header rows: Right consumes, Down enters the card's first content.
    for close_row, first_content in ((upscale_close, page.upscaleCheckBox),
                                     (deblur_close, page.deblurCheckBox)):
        _focus_widget(close_row, qapp)
        scenario.key("Right", expect_focus=close_row)
        scenario.key("Down", expect_focus=first_content)

    # Rail minis: Left consumes; Right enters the nearest visible declared row control across BOTH open
    # cards; Up/Down walk the closed rail minis in visual order and hand off to the page rows at the ends.
    for mini in rail_order:
        _focus_widget(mini, qapp)
        scenario.key("Left", expect_focus=mini)
        expected_content = _nearest_content(deck, mini)
        assert expected_content in upscale_content + deblur_content
        scenario.key("Right", expect_focus=expected_content,
                     expect_state={"open_stages": ("upscale", "deblur")})
    _focus_widget(rail_order[0], qapp)
    for upper, lower in zip(rail_order, rail_order[1:]):
        scenario.key("Down", expect_focus=lower)
    scenario.key("Down", expect_focus=page.addToRenderQueueButton,
                 expect_state={"open_stages": ("upscale", "deblur")})
    _focus_widget(rail_order[-1], qapp)
    for lower, upper in reversed(list(zip(rail_order, rail_order[1:]))):
        scenario.key("Up", expect_focus=lower)
    scenario.key("Up", expect_focus=page.backendComboBox,
                 expect_state={"open_stages": ("upscale", "deblur")})

    report = scenario.report()
    _assert_clean(report)
    _assert_arrows_geometry_clean(report)
    arrows = _arrow_records(report)
    rail_names = {mini.objectName() for mini in rail}
    content_names = {member.objectName() for member in upscale_content + deblur_content}
    assert any(
        arrow["direction"] == "Left" and arrow["dx"] < 0
        and _object_part(arrow["before"]) in content_names
        and _object_part(arrow["after"]) in rail_names
        for _, arrow in arrows
    ), "expected a traced content->rail Left step"
    assert any(
        arrow["direction"] == "Right" and arrow["dx"] > 0
        and _object_part(arrow["before"]) in rail_names
        and _object_part(arrow["after"]) in content_names
        for _, arrow in arrows
    ), "expected a traced rail->content Right step"
    assert any(
        arrow["direction"] == "Up" and arrow["dy"] < 0
        and _object_part(arrow["before"]) in rail_names
        and _object_part(arrow["after"]) in rail_names
        for _, arrow in arrows
    ), "expected a traced rail Up step"
    assert any(
        arrow["direction"] == "Down" and arrow["dy"] > 0
        and _object_part(arrow["before"]) in rail_names
        and _object_part(arrow["after"]) in rail_names
        for _, arrow in arrows
    ), "expected a traced rail Down step"
    for record in report.trace:
        state = record.get("state") or {}
        if state.get("open_stages") == ("upscale", "deblur"):
            assert state.get("focus") is not None

    # Close activation: Enter/Space on a close button closes ONLY that card via the normal closed signal.
    assert deck.open_stages() == ["upscale", "deblur"]
    _focus_widget(deblur_close, qapp)
    scenario.key("Return", expect_focus=deck.tile("deblur"),
                 expect_state={"open_stages": ("upscale",), "current": "upscale"})
    assert deck.open_stages() == ["upscale"] and QApplication.focusWidget() is deck.tile("deblur")
    _focus_widget(upscale_close, qapp)
    scenario.key("Space", expect_focus=deck.tile("upscale"),
                 expect_state={"open_stages": (), "current": None})
    assert deck.open_stages() == [] and QApplication.focusWidget() is deck.tile("upscale")
    _assert_clean(scenario.report())


def test_multi_open_escape_closes_owning_card_and_restores_its_opener(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    upscale = deck.tile("upscale")
    deblur = deck.tile("deblur")
    _open_stack(page, qapp)
    assert page._deck_openers["upscale"] is upscale
    assert page._deck_openers["deblur"] is deblur

    # Escape from the bottom card's content closes only the bottom card; its opener (the deblur mini) gets
    # focus back with keyboard modality; the top card stays open and navigable.
    scenario = _scenario(qapp, page, root)
    scenario.key("Escape", expect_focus=deblur,
                 expect_state={"open_stages": ("upscale",), "current": "upscale"})
    _assert_clean(scenario.report())
    assert deck.open_stages() == ["upscale"]
    assert QApplication.focusWidget() is deblur
    assert deblur.state() == "mini" and deblur._keyboard_focus is True
    assert upscale.state() == "open"
    # Top card still navigable: Up from the deblur mini walks the closed rail column to the previous mini,
    # and Right from that rail mini enters the top card's nearest content control.
    QTest.keyClick(deblur, Qt.Key.Key_Up)
    _settle(qapp, 6)
    assert QApplication.focusWidget() is deck.tile("denoise"), "Up on a rail mini walks the rail column"
    expected_top = _nearest_content(deck, deck.tile("denoise"))
    assert expected_top in _stage_content(deck, "upscale")
    QTest.keyClick(deck.tile("denoise"), Qt.Key.Key_Right)
    _settle(qapp, 6)
    assert QApplication.focusWidget() is expected_top
    assert deck.open_stages() == ["upscale"]

    # Reopen the stack and Escape from the TOP close button closes only the top card.
    _add_by_shift(page, qapp, "deblur")
    assert deck.open_stages() == ["upscale", "deblur"]
    assert QApplication.focusWidget() is page.deblurCheckBox
    _focus_widget(upscale._close, qapp)
    QTest.keyClick(upscale._close, Qt.Key.Key_Escape)
    _settle(qapp, 8)
    assert deck.open_stages() == ["deblur"], "Escape on the top close button closed the wrong card"
    assert QApplication.focusWidget() is upscale
    assert upscale.state() == "mini" and upscale._keyboard_focus is True
    assert deblur.state() == "open" and deck.current() == "deblur"

    # Close button CLICK on the top card leaves the bottom card open and restores the top opener with mouse
    # modality (no keyboard ring).
    deck.close("deblur")
    _settle(qapp, 8)
    assert deck.open_stages() == []
    _focus_widget(upscale, qapp)
    QTest.keyClick(upscale, Qt.Key.Key_Return)
    _settle(qapp, 12)
    _add_by_shift(page, qapp, "deblur")
    assert deck.open_stages() == ["upscale", "deblur"]
    scenario2 = _scenario(qapp, page, root)
    close = upscale._close
    point = close.mapTo(root, close.rect().center())
    scenario2.click((point.x(), point.y()), expect_focus=upscale,
                    expect_state={"open_stages": ("deblur",), "current": "deblur"})
    _assert_clean(scenario2.report())
    assert deck.open_stages() == ["deblur"]
    assert QApplication.focusWidget() is upscale
    assert upscale._keyboard_focus is False, "mouse close must not paint the keyboard ring on the opener"
    assert deblur.state() == "open"


def test_multi_open_page_click_keeps_both_cards_open_and_ribbon_toggle_works(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    _open_stack(page, qapp)

    scenario = _scenario(qapp, page, root)
    scenario.click(page.inputFileText, expect_focus=page.inputFileText,
                   expect_state={"open_stages": ("upscale", "deblur"), "current": "deblur"})
    _assert_clean(scenario.report())
    assert deck.open_stages() == ["upscale", "deblur"], "a page click closed the open stack"
    assert QApplication.focusWidget() is page.inputFileText
    # Clicking a non-focusable page control leaves both cards open too.
    scenario.click(page.label_12, expect_state={"open_stages": ("upscale", "deblur")})
    _assert_clean(scenario.report())
    assert deck.open_stages() == ["upscale", "deblur"]

    # Ribbon cell clicks still toggle the card they name: close deblur only, then open another cell swaps.
    from src.ui.pages.general_settings import INFO_TILE_STAGE_KEYS

    deblur_cell = page.infoStages[INFO_TILE_STAGE_KEYS["deblur"]]["button"]
    deblur_cell.click()
    _settle(qapp, 8)
    assert deck.open_stages() == ["upscale"], "ribbon toggle of the bottom card closed the wrong card"
    upscale_cell = page.infoStages[INFO_TILE_STAGE_KEYS["upscale"]]["button"]
    upscale_cell.click()
    _settle(qapp, 8)
    assert deck.open_stages() == [], "ribbon toggle of the open card must close it"
    interpolate_cell = page.infoStages[INFO_TILE_STAGE_KEYS["interpolate"]]["button"]
    interpolate_cell.click()
    _settle(qapp, 8)
    assert deck.open_stages() == ["interpolate"]
    upscale_cell.click()
    _settle(qapp, 8)
    assert deck.open_stages() == ["upscale"], "a ribbon cell click on a closed stage must swap"


def test_multi_open_tab_native_reaches_both_cards_page_and_closed_rail(qapp, nav_cleanup):
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    _open_stack(page, qapp)
    upscale_content = _stage_content(deck, "upscale")
    deblur_content = _stage_content(deck, "deblur")
    rail = _rail(deck)

    _focus_widget(page.upscaleCheckBox, qapp)
    scenario = _scenario(qapp, page, root)
    forward: list[QWidget] = []
    for _ in range(160):
        scenario.key("Tab")
        forward.append(QApplication.focusWidget())
    assert any(w is page.inputFileText for w in forward), "Tab never reached a page control from the stack"
    assert any(w is page.addToRenderQueueButton or w is page.backendComboBox for w in forward)
    assert any(w in upscale_content for w in forward), "Tab never revisited the top card content"
    assert any(w in deblur_content for w in forward), "Tab never visited the bottom card content"
    assert all(any(w is mini for w in forward) for mini in rail), "Tab never visited every closed rail mini"
    assert len({id(w) for w in forward if w is not None}) > 15, "Tab looped inside a small confined set"
    _assert_clean(scenario.report())

    # Backtab from a page control returns into the stack natively.
    _focus_widget(page.inputFileText, qapp)
    scenario2 = _scenario(qapp, page, root)
    returned = None
    for _ in range(80):
        scenario2.key("Backtab")
        focus = QApplication.focusWidget()
        if focus is not None and deck.isAncestorOf(focus):
            returned = focus
            break
    assert returned is not None and deck.isAncestorOf(returned), (
        "Backtab from the page never returned into the open deck"
    )
    _assert_clean(scenario2.report())


# --- 2D layout map: closed grid rows/columns/nearest vs inline multi-open stacked geometry -----


def test_layout_map_closed_grid_and_open_card_2d_geometry(qapp, nav_cleanup):
    """The live 2D map proves the deck's real placement: grid closed; rail LEFT of stacked open cards."""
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
    for row in closed_rows:
        centers = [box.cx for box in row]
        assert centers == sorted(centers), f"row band is not x-ordered: {centers}"
    assert all(box.cy < closed_rows[1][0].cy for box in closed_rows[0])
    left_column_ids = {id(box.widget) for box in closed_columns[0]}
    assert id(deck.tile("interpolate")) in left_column_ids
    assert id(deck.tile("upscale")) in left_column_ids
    col_x = [column[0].cx for column in closed_columns]
    assert col_x == sorted(col_x)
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

    # --- single open: rail minis LEFT of every content control; content rows stack top-to-bottom ---
    _open_card(page, qapp)
    layout.refresh()
    rail = _rail(deck)
    content = _content(deck)
    rail_boxes = [layout.box(mini) for mini in rail]
    content_boxes = [layout.box(member) for member in content]
    assert len(rail_boxes) == 4 and all(box is not None and box.visible for box in rail_boxes)
    assert all(box is not None and box.visible for box in content_boxes)
    rail_right = max(box.x + box.width for box in rail_boxes)
    content_left = min(box.x for box in content_boxes)
    assert rail_right <= content_left, (
        f"rail right edge {rail_right} must be left of content left edge {content_left}")
    assert all(rail_box.cx < content_box.cx for rail_box in rail_boxes for content_box in content_boxes)
    close = deck.tile("upscale")._close
    assert content[0] is close, "the declared rows start with the open card's close-button header row"
    close_box = layout.box(close)
    assert close_box is not None and close_box.visible and close_box.focusable
    mapped_rows = layout.rows_for(content)
    declared_rows = _rows(deck)
    assert [[id(box.widget) for box in row] for row in mapped_rows] == \
        [[id(member) for member in row] for row in declared_rows], (
            "the mapped 2D rows (close header + content bands) must match the declared row bands")
    assert mapped_rows[0][0].widget is close, "the close box is its own top row above its card content"
    assert mapped_rows[0][0].cy < mapped_rows[1][0].cy
    assert len(mapped_rows) >= 5
    for upper, lower in zip(mapped_rows, mapped_rows[1:]):
        assert max(box.cy for box in upper) < min(box.cy for box in lower), (
            "content bands must stack strictly downwards")
        assert max(box.y + box.height for box in upper) <= min(box.y for box in lower), (
            "stacked content bands must not vertically overlap")
    open_boxes = rail_boxes + content_boxes
    by_widget = {box.widget: box for box in open_boxes}
    checkbox_box = by_widget[page.upscaleCheckBox]
    checkbox_left = layout.neighbors(checkbox_box, controls=open_boxes)["Left"]
    assert checkbox_left is not None and checkbox_left.widget in rail, (
        "the nearest control to the Left of upscaleCheckBox must be a closed rail mini")
    assert checkbox_left.widget is _nearest_rail(deck, page.upscaleCheckBox)
    close_left = layout.neighbors(close_box, controls=open_boxes)["Left"]
    assert close_left is not None and close_left.widget in rail, (
        "the nearest control to the Left of the close header row must be a closed rail mini")
    assert close_left.widget is _nearest_rail(deck, close)
    for mini, mini_box in zip(rail, rail_boxes):
        mini_right = layout.neighbors(mini_box, controls=open_boxes)["Right"]
        assert mini_right is not None and mini_right.widget in content, (
            "the nearest control to the Right of a rail mini must be a declared open-stage row control")
    assert by_widget[_nearest_content(deck, rail[0])] is not None
    assert layout.neighbors(rail_boxes[0], controls=open_boxes)["Right"].widget is _nearest_content(deck, rail[0])

    # --- multi-open: two stacked cards; rail minis LEFT of BOTH; top content y < bottom content y ---
    _add_by_shift(page, qapp, "deblur")
    assert deck.open_stages() == ["upscale", "deblur"]
    layout.refresh()
    rail2 = _rail(deck)
    upscale_content = _stage_content(deck, "upscale")
    deblur_content = _stage_content(deck, "deblur")
    assert [t.tile_id() for t in rail2] == ["interpolate", "decompress", "denoise"], (
        "open cards are never in the visible rail list")
    assert all(tile.tile_id() not in {"upscale", "deblur"} for tile in rail2)
    rail2_boxes = [layout.box(mini) for mini in rail2]
    up_boxes = [layout.box(member) for member in upscale_content]
    de_boxes = [layout.box(member) for member in deblur_content]
    assert all(box is not None and box.visible for box in rail2_boxes + up_boxes + de_boxes)
    rail2_right = max(box.x + box.width for box in rail2_boxes)
    both_left = min(box.x for box in up_boxes + de_boxes)
    assert rail2_right <= both_left, (
        f"rail right edge {rail2_right} must be left of both cards' content {both_left}")
    assert all(rail_box.cx < content_box.cx
               for rail_box in rail2_boxes for content_box in up_boxes + de_boxes)
    assert max(box.cy for box in up_boxes) < min(box.cy for box in de_boxes), (
        "the second open card's content must sit strictly below the first card's content")
    assert max(box.y + box.height for box in up_boxes) <= min(box.y for box in de_boxes), (
        "the two open cards' content bands must not vertically overlap")
    mapped_open_rows = layout.rows_for(upscale_content + deblur_content)
    declared_open_rows = _rows(deck)
    assert [[id(box.widget) for box in row] for row in mapped_open_rows] == \
        [[id(member) for member in row] for row in declared_open_rows], (
            "the mapped 2D bands of the stacked cards must match the combined declared rows")
    assert mapped_open_rows[0][0].cy < mapped_open_rows[-1][0].cy
    upscale_close = deck.tile("upscale")._close
    deblur_close = deck.tile("deblur")._close
    assert mapped_open_rows[0][0].widget is upscale_close
    deblur_close_row = next(i for i, row in enumerate(mapped_open_rows)
                           if any(box.widget is deblur_close for box in row))
    assert [box.widget for box in mapped_open_rows[deblur_close_row]] == [deblur_close]
    assert mapped_open_rows[deblur_close_row][0].cy < mapped_open_rows[deblur_close_row + 1][0].cy
    stacked_boxes = rail2_boxes + up_boxes + de_boxes
    stacked_by_widget = {box.widget: box for box in stacked_boxes}
    top_left = layout.neighbors(stacked_by_widget[page.upscaleCheckBox], controls=stacked_boxes)["Left"]
    assert top_left is not None and top_left.widget in rail2, (
        "nearest Left from the top card's first content must be a closed rail mini")
    assert top_left.widget is _nearest_rail(deck, page.upscaleCheckBox)
    for mini, mini_box in zip(rail2, rail2_boxes):
        right = layout.neighbors(mini_box, controls=stacked_boxes)["Right"]
        assert right is not None and right.widget in upscale_content + deblur_content, (
            "nearest Right from a rail mini must be content of one of the stacked open cards")


# --- seeded geometry-aware monkey over the multi-open deck controls ----------------------------


def _deck_control_targets(deck, layout):
    """Deck controls for the monkey: closed tiles, every open card's content, close button, rail minis.

    Close buttons are targeted by map-sampled window points: clicking close hides the button itself, and a
    point target records the click without reading that self-hiding action as a hidden-widget defect.
    """

    def targets():
        controls = [
            t for t in deck.tiles()
            if t.isVisible() and t.isEnabled() and t.state() != "open"
        ]
        for open_id in deck.open_stages():
            open_tile = deck.tile(open_id)
            close = getattr(open_tile, "_close", None)
            for row in deck.stage_rows(open_id):
                members = row if isinstance(row, (list, tuple)) else [row]
                for member in members:
                    if member is close:
                        continue
                    if isinstance(member, QWidget) and member.isVisible() and member.isEnabled():
                        controls.append(member)
            if close is not None and close.isVisible() and close.isEnabled():
                point = layout.sample_point(close)
                if point is not None:
                    controls.append(point)
        return controls

    return targets


def _multi_open_targets(page, deck, layout):
    """Multi-open targets: page input (safe page control), rail minis, close points, BOTH cards' content."""

    def targets():
        content: list[QWidget] = []
        closes: list[tuple[int, int]] = []
        for open_id in deck.open_stages():
            open_tile = deck.tile(open_id)
            close = getattr(open_tile, "_close", None)
            for row in deck.stage_rows(open_id):
                members = row if isinstance(row, (list, tuple)) else [row]
                for member in members:
                    if member is close:
                        continue
                    if isinstance(member, QWidget) and member.isVisible() and member.isEnabled():
                        content.append(member)
            if close is not None and close.isVisible() and close.isEnabled():
                point = layout.sample_point(close)
                if point is not None:
                    closes.append(point)
        rails = [tile for tile in deck._rail_tiles() if tile.isVisible() and tile.isEnabled()]
        return [page.inputFileText, *rails, *closes, *content]

    return targets


def _deck_monkey_checks(deck):
    def open_stages_valid(ctx):
        state = ctx.get("state") or {}
        opens = tuple(state.get("open_stages") or ())
        valid_ids = {tile.tile_id() for tile in deck.tiles()}
        if any(open_id not in valid_ids for open_id in opens):
            return False, f"invalid open stage id in {opens!r}"
        if len(set(opens)) != len(opens):
            return False, f"duplicate open stage id in {opens!r}"
        if state.get("current") != (opens[-1] if opens else None):
            return False, f"current {state.get('current')!r} disagrees with open_stages {opens!r}"
        return True

    return {"open-stages-valid": open_stages_valid}


def _assert_monkey_geometry_clean(report, deck, *, seed, label):
    assert report.ok, f"monkey {label} seed {seed} failed: {report.summary()}\n{report.canonical()}"
    assert report.findings == [], f"monkey {label} seed {seed} recorded findings: {report.findings}"
    bad_kinds = {
        "focus-lost", "focus-fight", "spatial-jump", "click-missing", "click-disabled",
        "click-occluded", "off-window", "occluded",
    }
    bad_violations = [
        violation
        for record in report.trace
        for violation in record.get("violations", [])
        if violation.get("kind") in bad_kinds
        or str(violation.get("kind") or "").startswith("click-")
    ]
    assert not bad_violations, f"monkey {label} seed {seed} recorded violations: {bad_violations}"
    valid_ids = {t.tile_id() for t in deck.tiles()}
    for record in report.trace:
        state = record.get("state") or {}
        opens = tuple(state.get("open_stages") or ())
        assert all(open_id in valid_ids for open_id in opens)
        assert state.get("current") == (opens[-1] if opens else None)
        arrow = (record.get("geometry") or {}).get("arrow")
        if arrow is not None:
            assert arrow["ok"] and arrow["kind"] is None and not arrow.get("allowed"), (
                f"seed {seed} step {record['index']} arrow geometry: {arrow}"
            )
    # Widget clicks landed on map-sampled unoccluded points (point targets for close buttons are explicit).
    clicks = [record for record in report.trace if (record.get("action") or {}).get("type") == "click"]
    assert clicks, f"seed {seed} executed no mouse click"
    widget_clicks = [record for record in clicks
                     if not str((record.get("action") or {}).get("target") or "").startswith("point(")]
    assert widget_clicks, f"seed {seed} clicked no widget through the layout map"
    assert all(record["geometry"].get("source") == "layout" for record in widget_clicks), (
        f"seed {seed} clicked a widget at a non-map-sampled point: "
        f"{[record['geometry'] for record in widget_clicks if record['geometry'].get('source') != 'layout']}"
    )


def _build_bare_deck(qapp, nav_cleanup):
    """A window holding ONLY the deck, so every arrow/Tab key is measurable without a page behind it."""
    from PySide6.QtWidgets import QPushButton, QVBoxLayout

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
        focus_control = QPushButton(tile_id, panel)
        focus_control.setObjectName(f"{tile_id}Combo")
        layout.addWidget(focus_control)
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


@pytest.mark.parametrize("seed", [7, 23])
def test_nav_monkey_multi_open_strict_geometry(qapp, nav_cleanup, seed):
    """Starting with TWO open stages, the geometry-aware monkey is clean and visits both cards + page inline."""
    page, root, _section = _build_page(qapp, nav_cleanup)
    deck = page.pipelineDeck
    _open_stack(page, qapp)
    initial_stages = deck.open_stages()
    assert initial_stages == ["upscale", "deblur"]
    upscale_content = _stage_content(deck, "upscale")
    deblur_content = _stage_content(deck, "deblur")
    top_names = {member.objectName() for member in upscale_content}
    bottom_names = {member.objectName() for member in deblur_content}

    probe = NavProbe(QApplication.instance(), root, Qt, _qt_test())
    probe.quiesce()
    layout = LayoutMap(root, window=root)
    monkey = NavMonkey(
        probe,
        root=root,
        state=_state_for(page, deck),
        checks={**_deck_checks(page, deck), **_deck_monkey_checks(deck)},
        targets=_multi_open_targets(page, deck, layout),
        layout=layout,
        geometry_checks=True,
        allowed_jumps=None,
        # Real arrow alphabet (including Up/Down) plus Space and map-sampled clicks: every arrow the monkey
        # presses is checked against the 2D map, including content->rail Left, rail->content Right and
        # rail Up/Down vertical moves.
        keys=("Left", "Right", "Up", "Down", "Space"),
        mouse=("click",),
        buttons=("Left",),
    )
    report = monkey.run(seed=seed, steps=90)
    _assert_monkey_geometry_clean(report, deck, seed=seed, label="general-multi-open")

    top_focus: set[str] = set()
    bottom_focus: set[str] = set()
    initial_focus = _name(QApplication.focusWidget())
    if initial_focus in bottom_names:
        bottom_focus.add(initial_focus)
    if initial_focus in top_names:
        top_focus.add(initial_focus)
    page_focus = False
    visited_initial_stack = 0
    for record in report.trace:
        state = record.get("state") or {}
        focus_name = state.get("focus")
        if focus_name == "inputFileText":
            page_focus = True
        if focus_name in top_names:
            top_focus.add(focus_name)
        if focus_name in bottom_names:
            bottom_focus.add(focus_name)
        if tuple(state.get("open_stages") or ()) == ("upscale", "deblur"):
            visited_initial_stack += 1
    assert visited_initial_stack > 0, f"seed {seed} never observed the starting two-open stack"
    assert top_focus, (
        f"seed {seed} monkey never landed focus on the TOP card's content: "
        f"{[(r.get('action'), (r.get('state') or {}).get('focus')) for r in report.trace[:20]]}"
    )
    assert bottom_focus, (
        f"seed {seed} monkey never landed focus on the BOTTOM card's content"
    )
    assert page_focus, (
        f"seed {seed} monkey never landed focus on the page control while a card was open"
    )
    # Both cards stayed open together across the initial part of the run, and a close-button point was clicked.
    assert any(
        (record.get("action") or {}).get("type") == "click"
        and str((record.get("action") or {}).get("target") or "").startswith("point(")
        for record in report.trace
    ), f"seed {seed} monkey never exercised a close-button target"

    # Strict 2D trace audit: content->rail Left (dx<0), rail->content Right (dx>0), rail Up/Down (dy sign),
    # all against visible closed rail minis and open-stage content.
    all_tile_names = {tile.objectName() for tile in deck.tiles()}
    spatial = {"content->rail": [], "rail->content": [], "rail-up": [], "rail-down": [],
               "close->rail": []}
    close_focus_keys: list[int] = []
    close_activate_keys: list[int] = []
    for record, arrow in _arrow_records(report):
        state = record.get("state") or {}
        open_ids = set(state.get("open_stages") or ())
        open_tile_names = {f"deckTile_{open_id}" for open_id in open_ids}
        before = _object_part(arrow["before"])
        after = _object_part(arrow["after"])
        before_rail = before in all_tile_names and before not in open_tile_names
        after_rail = after in all_tile_names and after not in open_tile_names
        if (arrow["direction"] == "Left" and arrow["dx"] < 0
                and not before.startswith("deckTile_") and after_rail):
            spatial["content->rail"].append(record["index"])
            if before.startswith("deckClose_"):
                spatial["close->rail"].append(record["index"])
        if (arrow["direction"] == "Right" and arrow["dx"] > 0 and before_rail
                and not after.startswith("deckTile_")):
            spatial["rail->content"].append(record["index"])
        if arrow["direction"] == "Up" and arrow["dy"] < 0 and before_rail and after_rail:
            spatial["rail-up"].append(record["index"])
        if arrow["direction"] == "Down" and arrow["dy"] > 0 and before_rail and after_rail:
            spatial["rail-down"].append(record["index"])
    for record in report.trace:
        action = record.get("action") or {}
        if action.get("type") != "key":
            continue
        state = record.get("state") or {}
        focus_name = state.get("focus") or ""
        if focus_name.startswith("deckClose_"):
            close_focus_keys.append(record["index"])
        before = _object_part(str(record.get("before") or ""))
        if before.startswith("deckClose_"):
            closed_id = before[len("deckClose_"):]
            if closed_id not in tuple(state.get("open_stages") or ()):
                close_activate_keys.append(record["index"])
    assert spatial["content->rail"], f"seed {seed} trace missed a content->rail Left step: {spatial}"
    assert spatial["close->rail"], f"seed {seed} trace missed a close->rail Left step: {spatial}"
    assert spatial["rail->content"], f"seed {seed} trace missed a rail->content Right step: {spatial}"
    assert spatial["rail-up"], f"seed {seed} trace missed a rail Up step: {spatial}"
    assert spatial["rail-down"], f"seed {seed} trace missed a rail Down step: {spatial}"
    assert close_focus_keys, f"seed {seed} trace never observed close-button focus by a real key press"
    assert close_activate_keys, f"seed {seed} trace never observed a close button closing its card by key"
    assert not [finding for finding in report.findings if finding.get("kind") == "spatial-jump"]


@pytest.mark.parametrize("seed", [7, 23])
def test_nav_geometry_monkey_bare_deck_without_page(qapp, nav_cleanup, seed):
    """Bare deck geometry monkey: closed grid and one-open card, strict map-sampled clicks and arrows."""
    deck, root = _build_bare_deck(qapp, nav_cleanup)
    tile = deck.tile("upscale")
    _focus_widget(tile, qapp)
    QTest.keyClick(tile, Qt.Key.Key_Return)
    _settle(qapp, 12)
    assert deck.open_stages() == ["upscale"]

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
        allowed_jumps=None,
        keys=("Return", "Enter", "Space", "Escape"),
        mouse=("click",),
        buttons=("Left",),
    )
    report = monkey.run(seed=seed, steps=90)
    _assert_monkey_geometry_clean(report, deck, seed=seed, label="bare-deck-open")
    seen_opens = {tuple((record.get("state") or {}).get("open_stages") or ()) for record in report.trace}
    assert any(opens for opens in seen_opens), f"seed {seed} never observed an open stage"
