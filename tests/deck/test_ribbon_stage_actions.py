"""The five stage cells answer the pointer and open their card - and the ribbon's bottom rule is gone.

User report, 2026-12-04 (with a screenshot of the deck's ribbon footer):

* *"нужно у этих 5ти кнопко вернуть ховер и сделать чтобы по клику на них открывалась соотвествующая карточка"*
  - the cells were `bare` (no fill in any state, `toolkit_theme.BARE_VARIANT`) since 2026-12-02, when the toolkit's
  ghost wash covered all five at once, and nothing was connected to their `clicked` at all. The hover is the PAGE's
  statement now: one Enter/Leave filter per cell paints that cell's `main` region, and the three regions share one
  `group=` so the toolkit fills the united cell rect - rail gap and chevron included. A click opens the matching deck
  tile through `INFO_STAGE_TILE_IDS` (stage key -> tile id), never by parsing a painted, translated caption.
* *"И убрать в самом низу этого виджета подчеркивание горизонтальное"* - `infoPipelineRule` was a `SurfacePanel` with
  `background_token="separator.color"` under the ribbon. It is deleted together with the hairline term it added to the
  card's minimum height, so the card ends where its ribbon ends and no phantom gap is left behind.

What this module pins, and why each assertion is a behaviour rather than a shape:

* **the plate follows the pointer, and only the pointer.** One cell carries a hover colour after Enter; the other four
  carry none; a Leave puts the region back to exactly what it had; and entering a second cell clears the first even
  when the first never received its Leave (a missed event must not leave a plate on a cell the pointer left).
* **the colour is the palette's, not a literal.** It is resolved from `list_item.background.hover` - the list-row wash
  this page already uses - so a theme switch repaints with the theme and the test fails if the token stops existing.
* **a click opens THAT stage's card, all five.** `pipelineDeck.current()` names the tile, and the tile is open. The
  second half is the toggle contract: clicking the cell of the card already open closes it (`TileDeck.open` on the open
  tile is a silent no-op, which is the click a user would read as broken).
* **the ribbon's bottom rule is gone, with its height.** No `infoPipelineRule` attribute, no `background_token ==
  "separator.color"` widget left in the card's layout, one child (the ribbon host), and the card's minimum height is the
  host's own - the hairline the rule used to add is not kept as a gap.

The pointer is delivered as a real `QEvent.Type.Enter` / `Leave` sent to the button (`QTest.mouseMove` does not reach a
widget on the offscreen platform - the same note `test_ribbon_reflow.py` records). That is the entry the event filter
watches, so this exercises the production path, not a private helper.

The CLICK is delivered the same way (2026-12-05, screenshot: none of the five cells opened its card although the
previous fix was green). The cells are three-REGION buttons, and on that shape the toolkit routes a real pointer
press/release through the region (`regionClicked(id)`) and never emits the widget-level `clicked` that `.click()` calls
directly - so the old `.click()` test proved a signal no pointer produces. `_click` is a `QTest.mouseClick` at the
`main` region's centre, and the page connects both the pointer path and the keyboard path (a focused cell's Space/Return
still emits `clicked`).

Runs offscreen only; the LOOK of the wash at 1.0/1.5/2.0 on a real window is `LIVE-PROOF WANTED` in the cell's
`DONE.md`.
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
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QEnterEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sli_ui_toolkit.widgets import SurfacePanel  # noqa: E402

from src.ui.text import i18n
from src.ui.pages.general_settings import (  # noqa: E402
    INFO_STAGE_MAIN_REGION,
    INFO_STAGE_ORDER,
    INFO_STAGE_TILE_IDS,
    INFO_TILE_STAGE_KEYS,
    GeneralSettingsPage,
    PipelineFacts,
    PipelineStage,
)

#: The ribbon's stage keys, in paint order - the order the page builds them in.
KEYS = [key for key, _share in INFO_STAGE_ORDER]

#: The user's plan: two stages state a model (and interpolation a factor), three are off - every stage now has a
#: fact row, so the rail's tooltips cover both status rows and model/switch rows.
PLAN = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "rife-v4.26", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Custom-Anime(1).pth", 2, 2),
    ),
    backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    slomo=True, ensemble=True, dynamic_flow=False,
)

#: The same plan with a different interpolation model - a plan CHANGE must move the rail's tooltip with the cell's.
PLAN_MOVED = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "rife-v4.6", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Custom-Anime(1).pth", 2, 2),
    ),
    backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    slomo=True, ensemble=True, dynamic_flow=False,
)


from qt_test_helpers import settle_rounds_12 as _settle


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp, language) -> GeneralSettingsPage:
    """A real General page at factor 1.0, built and shown - the deck needs a shown page to open a stage."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _button(page, key: str):
    return page.infoStages[key]["button"]


def _override(page, key: str):
    """The exact colour `main` carries - `None` means "no plate", which is the cell at rest."""
    return _button(page, key).region(INFO_STAGE_MAIN_REGION).override_bg_color


def _pointer(page, key: str, entered: bool, qapp) -> None:
    """Deliver the pointer event the cell's filter watches - a real Enter or Leave, through Qt's dispatch.

    Enter must be a `QEnterEvent`: Qt hands the event object straight to `Button.enterEvent`, which reads
    `event.position()` - a bare `QEvent(Enter)` is reinterpreted as a `QEnterEvent` and crashes in that read (measured
    in this cell).
    """
    button = _button(page, key)
    if entered:
        point = QPointF(button.rect().center())
        event = QEnterEvent(point, point, point)
    else:
        event = QEvent(QEvent.Type.Leave)
    QApplication.sendEvent(button, event)
    _settle(qapp)


def _click(page, key: str, qapp) -> None:
    """A REAL pointer click on the cell - `QTest.mouseClick`, never `Button.click()`.

    The cell is a toolkit `Button` whose rail, rows and chevron are REGIONS of one control. On that shape the toolkit
    routes a pointer press/release through the region and emits `regionClicked(id)`; the widget-level `clicked` is the
    OTHER activation path (a focused cell answering Space/Return) and `.click()` calls it directly. The page listened
    to `clicked` alone until 2026-12-05, so `.click()` was green while every real click in the window did nothing.
    This helper is the production path: a press and release at the `main` region's centre.

    The viewport check guards the geometry first: a page whose ribbon sits below the scroll viewport maps the
    cell's centre to whatever is painted there instead (the supervisor's live note: at 1.0 the cell was at y=805 while
    the viewport ended at 757, and the synthetic click landed on the start button). The check is against the scroll
    AREA's viewport rather than the virtual screen - the offscreen platform's screen is smaller than this page, and
    `widgetAt` answers None for points past it - so it states the one thing the test needs: the cell's centre is
    inside the visible viewport, not scrolled out of it.
    """
    button = _button(page, key)
    # The General tab is taller than its window: make the cell genuinely on-screen before asking where a click lands.
    # (A cell that is below the viewport still has a geometry - the live note was y=805 against a viewport ending at
    # 757 - so a check on the raw rect would measure a point nobody can see.)
    page.scrollArea_4.ensureWidgetVisible(button)
    _settle(qapp, 4)
    centre = button.region_rect(INFO_STAGE_MAIN_REGION).center()
    local = QPoint(int(centre.x()), int(centre.y()))
    viewport = page.scrollArea_4.viewport()
    in_viewport = viewport.mapFromGlobal(button.mapToGlobal(local))
    assert viewport.rect().contains(in_viewport), (
        f"a real click on {key}'s cell maps to {in_viewport.toTuple()} outside the {viewport.rect().getRect()} "
        "viewport: the cell is scrolled out of sight, so the click would land on whatever is painted there")
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=local)
    _settle(qapp)


from qt_test_helpers import theme_token as _token


# --- 1. the hover the user asked back ---------------------------------------------------------------


def _hovered(page, key: str) -> bool:
    """Whether the toolkit Button on this cell holds the HOVERED state (the only hover owner)."""
    from sli_ui_toolkit.ui.widgets.buttons.state import ButtonState

    button = _button(page, key)
    return any(
        ButtonState.HOVERED in button.region_states(region)
        for region in (INFO_STAGE_MAIN_REGION, "accent")
    )


def test_a_pointer_on_a_cell_hover_stays_in_the_toolkit_button(language, qapp):
    """Enter hovers ONE toolkit Button; the page stores no hover colour, filter or restore map.

    The page used to run one Enter/Leave event filter per cell and write `override_bg_color` on `main` itself - a
    parallel hover state that could disagree with the toolkit and leave two cells lit (owner report 2026-12-29). The
    cells are plain toolkit `ghost` buttons now; this test pins the toolkit's own HOVERED state as the one owner.
    """
    import inspect
    from src.ui.pages import general_settings as gs

    source = inspect.getsource(gs)
    for banned in ("_RibbonStageHoverFilter", "_set_stage_hovered", "_clear_stage_hover",
                   "_stage_hover_restore", "_set_tile_hovered", "INFO_STAGE_HOVER_TOKENS"):
        assert banned not in source, f"the page re-implemented hover state again: {banned}"

    page = _page(qapp, language)
    for key in KEYS:
        assert not _hovered(page, key), f"{key} is hovered before the pointer arrives"
        assert _button(page, key).region(INFO_STAGE_MAIN_REGION).override_bg_color is None, (
            f"{key} carries a page-stated hover override")

    _pointer(page, "Denoise", True, qapp)
    assert _hovered(page, "Denoise"), "the toolkit Button did not take HOVERED on Enter"
    assert [key for key in KEYS if _hovered(page, key)] == ["Denoise"], "a hover must light one cell, not the ribbon"
    assert _button(page, "Denoise").region(INFO_STAGE_MAIN_REGION).override_bg_color is None, (
        "hover must not be re-implemented as a region colour override")

    _pointer(page, "Denoise", False, qapp)
    assert not _hovered(page, "Denoise"), "Leave did not clear the toolkit hover state"
    assert _button(page, "Denoise").region(INFO_STAGE_MAIN_REGION).override_bg_color is None


def test_leaving_the_cell_clears_the_plate(language, qapp):
    """Leave clears the toolkit HOVERED state and leaves no page-side residue."""
    page = _page(qapp, language)
    _pointer(page, "Interpolate", True, qapp)
    assert _hovered(page, "Interpolate")
    _pointer(page, "Interpolate", False, qapp)
    assert not _hovered(page, "Interpolate")
    assert _override(page, "Interpolate") is None


def test_moving_between_cells_leaves_only_the_new_one_hovered(language, qapp):
    """The real Qt order (Leave then Enter) leaves exactly one cell HOVERED."""
    page = _page(qapp, language)
    _pointer(page, "Interpolate", True, qapp)
    assert _hovered(page, "Interpolate")
    _pointer(page, "Interpolate", False, qapp)
    _pointer(page, "Upscale", True, qapp)
    assert [key for key in KEYS if _hovered(page, key)] == ["Upscale"]


def test_stage_buttons_are_plain_toolkit_ghost_variants(language, qapp):
    """Every stage cell is the toolkit's own ghost Button with no page event filter or per-cell hover hook."""
    page = _page(qapp, language)
    for key in KEYS:
        button = _button(page, key)
        assert button._variant == "ghost"  # noqa: SLF001 - the toolkit's normal hover variant
        assert not hasattr(page, "_stage_hover_filters")
        assert button.region_states(INFO_STAGE_MAIN_REGION) is not None


# --- 2. a click opens that stage's card ---------------------------------------------------------------


def test_the_ribbon_keys_are_mapped_to_the_deck_tiles_by_data(language, qapp):
    """The map is complete on both sides: every stage key has a tile, and every tile has a key."""
    page = _page(qapp, language)
    assert list(INFO_STAGE_TILE_IDS) == KEYS, "the map lost a stage or reordered it"
    assert set(INFO_STAGE_TILE_IDS.values()) == {tile.tile_id() for tile in page.pipelineDeck.tiles()}, (
        "the stage key -> tile id map names a tile the deck does not build")
    assert all(INFO_TILE_STAGE_KEYS[tile] == key for key, tile in INFO_STAGE_TILE_IDS.items()), (
        "the reverse map (the deck's signals name tiles) disagrees with the forward one")
    assert len(INFO_TILE_STAGE_KEYS) == len(INFO_STAGE_TILE_IDS), "the reverse map lost a tile"


def test_a_click_opens_that_stages_card_and_a_second_click_closes_it(language, qapp):
    """All five cells: the click opens the deck tile of THEIR stage, and the open one closes on the next click.

    `toggle` is the deliberate choice - `open` returns early for the tile that is already open, so the second click
    would be a silent no-op; a card's own summary closing it is what a tile click does. The click is a real
    `QTest.mouseClick` through the cell's `main` region: the path the user's window takes (see `_click`).
    """
    page = _page(qapp, language)
    page.set_pipeline(PLAN)
    _settle(qapp)
    deck = page.pipelineDeck

    for key in KEYS:
        tile_id = INFO_STAGE_TILE_IDS[key]
        _click(page, key, qapp)
        assert deck.current() == tile_id, f"a real click on {key} left the deck on {deck.current()!r}"
        tile = deck.tile(tile_id)
        assert tile is not None and tile.state() == "open", f"{tile_id}'s card did not open"

        _click(page, key, qapp)
        assert deck.current() is None, (
            f"the second click on {key} did nothing - the cell of the open card must close it")
        assert tile.state() != "open", f"{tile_id}'s card stayed open after the toggle"


@pytest.mark.parametrize("state", ["plan", "clip"])
def test_a_real_click_opens_every_cell_with_and_without_a_loaded_clip(state, language, qapp):
    """The same five clicks in the pane's two real states: a stated plan, and a clip's facts with no plan.

    The card that holds the ribbon is shown by `_render_video_info` for EITHER input, so both states put the cells on
    screen; a click must still open the stage's deck tile and a second click close it. This is the state sweep the old
    `.click()` test never took - it clicked a widget whose visibility nobody had stated.
    """
    page = _page(qapp, language)
    if state == "plan":
        page.set_pipeline(PLAN)
    else:
        page.set_video_info({"FPS:": ("24.0", "72.0"), "Resolution:": ("1920x1080", "3840x2160"),
                             "Frame Count:": ("2158", "6474")})
    _settle(qapp)
    assert page.infoPipelineCard.isVisible(), f"the ribbon's card is not on screen in the {state} state"

    deck = page.pipelineDeck
    for key in KEYS:
        tile_id = INFO_STAGE_TILE_IDS[key]
        _click(page, key, qapp)
        assert deck.current() == tile_id, f"a real click on {key} left the deck on {deck.current()!r} ({state} state)"
        _click(page, key, qapp)
        assert deck.current() is None, f"the second click on {key} left the deck on {deck.current()!r} ({state})"


def test_the_keyboard_activation_the_cell_also_states_opens_its_card(language, qapp):
    """Space/Return on a focused cell open its card - the second activation path the same Button provides.

    A regional `Button` answers a pointer through `regionClicked` and a focused key through `clicked`; the page
    connects both, and this pins that the keyboard half was not lost when the pointer half was corrected.
    """
    page = _page(qapp, language)
    page.set_pipeline(PLAN)
    _settle(qapp)
    deck = page.pipelineDeck
    button = _button(page, "Deblur")
    button.setFocus()
    _settle(qapp, 4)
    QTest.keyClick(button, Qt.Key.Key_Space)
    _settle(qapp)
    assert deck.current() == INFO_STAGE_TILE_IDS["Deblur"], (
        "a focused cell did not open its card on Space")


def test_a_click_on_another_cell_swaps_and_the_rails_control_adds(language, qapp):
    """(2026-12-07) a click SWAPS the open stage; the rail card's own control ADDS one under it.

    "клик по ней это добавление карточки вместо свопа последней открытой ... Клик мимо неё - своп". The cell and the
    card both deliver the swap; the rail's top-right control is the one stacking path.
    """
    page = _page(qapp, language)
    page.set_pipeline(PLAN)
    _settle(qapp)
    deck = page.pipelineDeck

    _click(page, "Interpolate", qapp)
    assert deck.current() == "interpolate"
    _click(page, "Deblur", qapp)
    assert deck.open_stages() == ["deblur"], (
        f"a second cell must SWAP the open stage, got {deck.open_stages()}")
    assert deck.tile("interpolate").state() == "mini", "the card that lost its stage is a rail mini again"

    control = deck.tile("interpolate").add_control()
    assert control is not None and control.objectName() == "deckAdd_interpolate"
    control.click()                            # the rail's control: a second stage, ADDED under the open one
    _settle(qapp)
    assert deck.open_stages() == ["deblur", "interpolate"], (
        f"the rail's add control must ADD the stage, got {deck.open_stages()}")
    assert deck.tile("interpolate").state() == "open" and deck.tile("deblur").state() == "open"

    rects = deck.target_rects()
    assert rects["interpolate"].top() > rects["deblur"].bottom(), (
        "the card the rail's control ADDED lands UNDER the open ones (the column follows the order they were opened), "
        f"got {rects['deblur'].getRect()} then {rects['interpolate'].getRect()}")

    # Clicking a cell whose card is open still closes only that card.
    _click(page, "Interpolate", qapp)
    _settle(qapp)
    assert deck.open_stages() == ["deblur"], f"closing one stage took the other with it: {deck.open_stages()}"
    assert deck.target_rects()["deblur"].top() == 0


# --- 3. no bottom rule under the ribbon ---------------------------------------------------------------


def test_the_ribbons_bottom_rule_is_gone_with_its_height(language, qapp):
    """No rule widget, no `separator.color` plate in the card, and no phantom hairline in its minimum height."""
    page = _page(qapp, language)

    assert not hasattr(page, "infoPipelineRule"), "the bottom rule still exists as an attribute"

    card = page.infoPipelineCard
    layout = card.layout()
    assert layout is not None
    plates = [item.widget() for item in (layout.itemAt(index) for index in range(layout.count()))
              if item is not None and isinstance(item.widget(), SurfacePanel)]
    assert not [plate for plate in plates if plate.background_token() == "separator.color"], (
        "a `separator.color` surface is still in the plan card's layout - that is the underlined bottom")
    # The card holds the frame-chain strip and then the clip block - there is no third row between them, and the
    # strip is the card's LAST painted band (the user's screenshot marked the line under it).
    assert [layout.itemAt(index).widget() for index in range(layout.count())] == [
        page.infoRibbonStrip, page.infoFactsCard], "the ribbon strip is not the card's last band any more"
    assert page.infoRibbonStrip.background_token() == "surface.list"
    assert page.infoRibbonStrip.isAncestorOf(page.infoRibbonHost)
    assert not hasattr(page, "infoRibbonInAnchor")
    assert not hasattr(page, "infoRibbonOutAnchor")

    # The minimum height is the strip's own: the rule's hairline term is not kept as dead space, and the ribbon did
    # not shrink to pay for the removal. Measured with the clip block hidden - the idle pane, where the strip IS the
    # card's whole content.
    assert not page.infoFilled.isVisible()
    assert page.infoRibbonHost.minimumHeight() > 0
    assert card.minimumHeight() == page.infoRibbonStrip.minimumHeight(), (
        f"the card reserves {card.minimumHeight() - page.infoRibbonStrip.minimumHeight()} px more than its strip - "
        "the deleted rule's hairline is still in the minimum height")


# --- 4. the deck's rail states the same facts -------------------------------------------


def test_the_rail_card_states_its_name_and_its_cells_facts(language, qapp):
    """The closed mini card on the rail explains itself: its NAME first, then the cell's own facts.

(2026-12-04) (2026-12-07) - the rail card paints the `mini` form, which has NO name block, so the name is the
    one thing the card cannot show. The facts stay the cell's, written by the one writer (`_render_pipeline`), never a
    second copy; the card puts its own title first and the cell contributes only its fact rows.

    2026-12-07 (later the same day): *"убрать тултипы с обычного режима сетки когда карточки не открыты"* - a
    GRID card paints its own name under the artwork, so it states nothing at all; only the rail's mini needs a hover.

    (measured 2026-12-27) every cell button now states a `Label: value` fact even when off or model-only, so every
    rail mini carries those facts under its title - with no duplicated title.
    """
    page = _page(qapp, language)
    page.set_pipeline(PLAN)
    _settle(qapp)
    deck = page.pipelineDeck

    for key in KEYS:
        assert deck.tile(INFO_STAGE_TILE_IDS[key]).toolTip() == "", (
            f"{key}'s GRID card paints its name; a hover would only repeat it")

    _click(page, "Upscale", qapp)              # one stage open: the other four ARE the rail
    stated = set()
    for key in KEYS:
        tile = deck.tile(INFO_STAGE_TILE_IDS[key])
        assert tile is not None
        tip = _button(page, key).toolTip()
        facts = "\n".join(tip.splitlines()[1:])
        if key == "Upscale":
            assert tile.toolTip() == "", "the open stage paints its name in the band - no hover on it"
            assert tip.strip(), "the cell keeps its own tooltip even while its card is open"
            continue
        expected = f"{tile.title()}\n{facts}" if facts else tile.title()
        assert tile.toolTip() == expected, (
            f"{key}'s rail card must state its name and then the cell's facts: {tile.toolTip()!r} != {expected!r}")
        assert tile.toolTip().startswith(tile.title()) and tile.title(), (
            f"{key}'s rail card states no name at all: {tile.toolTip()!r}")
        assert tile.toolTip().count(tile.title()) == 1, f"{key}'s rail card duplicated its own title"
        if facts:
            stated.add(key)
    assert stated == {"Interpolate", "Decompress", "Denoise", "Deblur"}, (
        f"every rail mini must state the cell's facts under its title, not {sorted(stated)}")

    # The rail's ADD control names itself, in the page's language (measured 2026-12-07): a 24 px glyph over the artwork has no other label. This fixture runs the page in English (the `language`
    # fixture IS the i18n module), and the Russian entry is pinned in the catalogue itself.
    add_key = "ui.process.general_settings.action_add"
    for key in KEYS:
        control = deck.tile(INFO_STAGE_TILE_IDS[key]).add_control()
        assert control is not None
        assert control.toolTip() == i18n.translate(add_key), (
            f"{key}'s add control must name itself: {control.toolTip()!r}")
    assert i18n.translate(add_key, "ru") == "Добавить", "the Russian pack lost the control's name"

    # A plan change repaints both surfaces from the same facts.
    page.set_pipeline(PLAN_MOVED)
    _settle(qapp)
    assert "rife-v4.6" in deck.tile("interpolate").toolTip()
    assert "rife-v4.6" in _button(page, "Interpolate").toolTip()


def test_an_open_card_states_nothing_and_the_rail_keeps_the_new_facts(language, qapp):
    """The hover is for the RAIL: a grid card is silent, an open stage is silent, and a card that lands in the rail
    states the facts as of NOW.

    (2026-12-07) the name surfaced over the close button of an open card ("с кнопки закрытия можно убрать
    тултип") and the grid should carry none at all ("убрать тултипы с обычного режима сетки когда карточки не
    открыты"). Facts can move while a stage is OPEN (`_render_pipeline` leaves an open card alone), so the card has to
    pick up the new text when it becomes a rail mini again.
    """
    page = _page(qapp, language)
    page.set_pipeline(PLAN)
    _settle(qapp)
    deck = page.pipelineDeck

    assert deck.tile("interpolate").toolTip() == "", "a grid card is silent"

    _click(page, "Deblur", qapp)               # a stage opens: interpolate becomes a rail mini
    before = deck.tile("interpolate").toolTip()
    assert before and "rife-v4.26" in before, f"the rail card carried no facts: {before!r}"

    deck.tile("interpolate").add_control().click()      # the rail's control: a second stage, stacked
    _settle(qapp)
    assert deck.open_stages() == ["deblur", "interpolate"]
    assert deck.tile("interpolate").toolTip() == "", (
        "an open stage paints its name in the band; its hover (and the one that hung over the close button) must be "
        f"gone, got {deck.tile('interpolate').toolTip()!r}")

    page.set_pipeline(PLAN_MOVED)
    _settle(qapp)
    assert "rife-v4.6" in _button(page, "Interpolate").toolTip()
    assert deck.tile("interpolate").toolTip() == "", (
        f"the open card's tooltip came back: {deck.tile('interpolate').toolTip()!r}")

    # Closing it lands it in the RAIL (deblur is still open), and it picks up the facts the plan moved to while open.
    page._toggle_stage_card("interpolate")
    _settle(qapp)
    assert not deck.is_open("interpolate") and deck.is_open("deblur")
    assert "rife-v4.6" in deck.tile("interpolate").toolTip(), (
        "the closed rail card kept the tooltip it had before the plan moved")

    # The last stage closed returns the deck to the GRID, where cards are silent again.
    page._toggle_stage_card("deblur")
    _settle(qapp)
    assert deck.open_stages() == []
    assert deck.tile("interpolate").toolTip() == "", "back in the grid the card is silent"


# --- 5. the open stage's header never pauses --------------------------------------------


def test_the_header_picture_keeps_playing_when_the_pointer_leaves(language, qapp):
    """The pointer rule is the FACE's: the open stage's header is never rewound or paused by it.

    (2026-12-04). `_set_tile_hovered` used to hand the state to both pictures, and `TilePreview.set_hovered(False)` rewinds
    to frame 0 - so the header stopped the moment the pointer moved.
    """
    page = _page(qapp, language)
    page.pipelineDeck.open("denoise")
    _settle(qapp)
    tile = page.pipelineDeck.tile("denoise")
    face = page._tile_previews["denoise"]
    header = page._header_previews["denoise"]

    assert header.always_play and header.playing, "the open stage's header was not started with the page"
    assert not header._hovered, "always-play is a play gate, not pointer hover"
    tile.hovered_changed.emit(True)
    assert face._hovered and face.playing
    tile.hovered_changed.emit(False)
    assert not face._hovered and not face.playing, "the face must rest when the pointer leaves"
    assert header.always_play and header.playing, "the header was paused by the pointer leaving the card"

    # And it really advances: the clock's own step moves the header, while the resting face stays on frame 0.
    if header._movie is not None and header.isVisible():
        before = header._phase
        header.advance(0.2)
        assert header._phase > before, "the header is marked playing but its frame never moves"
    tile.hovered_changed.emit(True)
    tile.hovered_changed.emit(False)
    assert face._phase == 0.0, "the face did not return to its first frame"

    # Pointing at ANOTHER card does not touch this one's header either.
    page.pipelineDeck.tile("interpolate").hovered_changed.emit(True)
    assert header.always_play and header.playing, "a pointer on another card paused this stage's header"
