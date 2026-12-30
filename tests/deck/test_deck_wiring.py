"""The General page's five pipeline stages as deck tiles, with ONE page-owned preview clock.

These are offscreen, real-widget gates: the five faces carry a ``TilePreview``, the panel bodies are the SAME
control objects the flat form used, the clock starts/stops with the page, Escape is scoped to the opened panel
and restores focus to its opener, and the reduced-motion gate pins every preview to a still frame.

No pixels are asserted here - a real window's tile grid, a mid-morph frame and the five previews are
``LIVE-PROOF WANTED`` in the cell's ``DONE.md``.
"""
from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:
        __import__(_name)
    except ModuleNotFoundError:
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.managers import scaled_px  # noqa: E402
from sli_ui_toolkit.widgets import SurfacePanel  # noqa: E402

from src.ui.text import i18n
from src.ui.pages import general_settings as gs  # noqa: E402
from src.ui.widgets.tile_preview import TilePreview  # noqa: E402

#: tile id -> the effect its face previews. The app says "Decompress"; TilePreview calls that effect
#: "compression" (the same picture the mockup draws as an 8x8 before/after wipe).
TILES = (
    ("interpolate", "interpolation"),
    ("decompress", "compression"),
    ("denoise", "denoise"),
    ("deblur", "deblur"),
    ("upscale", "upscale"),
)
IDS = [tile_id for tile_id, _effect in TILES]


from qt_test_helpers import settle_rounds_8 as _settle


def _build(qapp) -> gs.GeneralSettingsPage:
    """A real General page at factor 1.0, built but NOT shown - the clock lifecycle test needs that."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    before = i18n.current_language()
    i18n.configure_i18n("en")
    page = gs.GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 1200)
    page._test_root = root
    page._test_language = before
    return page


def _show(page, qapp) -> None:
    page.generalSettings.show()
    _settle(qapp)


def _escape() -> QKeyEvent:
    return QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)


@contextmanager
def _page_nav(page):
    """Declare the page's canonical base surface for the duration of one test."""
    from sli_ui_toolkit.managers import NavigationManager

    manager = NavigationManager.get_instance()
    before = list(manager.layers)
    manager.declare_surface(page.generalSettings, page.navigation_regions(), kind="base")
    try:
        yield
    finally:
        for layer in reversed(list(manager.layers)):
            if layer not in before:
                manager.pop_layer(layer)


def test_a_grid_card_shows_its_face_and_not_the_stage_header(qapp):
    """First display: each card carries ONE picture. The stage header's copy waits for the open.

    (2026-12-09) The deck hid the header's preview at build time with a hide gated on `isVisible()`, which is False for
    every child of a window that is not up yet - so the hide never ran and every card showed its artwork twice until a
    card was opened and closed. The toolkit now hides by the widget's own flag; this pin is the user's exact state:
    the grid, as first displayed.
    """
    page = _build(qapp)
    _show(page, qapp)
    deck = page.pipelineDeck
    for tile_id in IDS:
        tile = deck.tile(tile_id)
        assert tile.state() == "grid"
        assert tile.face_picture().isVisible(), f"{tile_id}: the grid card's own preview is not painted"
        assert not tile.header_picture().isVisible(), (
            f"{tile_id}: the stage header's preview is on the grid card - the card shows two pictures")


# --- the five tiles and their faces --------------------------------------------------------------------


def test_five_tiles_carry_a_preview_face_and_open(qapp):
    page = _build(qapp)
    _show(page, qapp)
    deck = page.pipelineDeck

    assert [tile.tile_id() for tile in deck.tiles()] == IDS
    for tile_id, effect in TILES:
        tile = deck.tile(tile_id)
        face, header = tile.face_picture(), tile.header_picture()
        assert isinstance(face, TilePreview) and isinstance(header, TilePreview), (
            f"{tile_id} must carry BOTH a face and a header preview"
        )
        assert face is not header
        for preview in (face, header):
            assert preview.effect == effect
            assert preview.parent() is tile, "the preview must be parented to the tile"

    for tile_id, _effect in TILES:
        tile = deck.tile(tile_id)
        deck.open(tile_id)
        _settle(qapp)
        assert tile.state() == "open", f"{tile_id} did not open"
        assert tile.panel() is not None and tile.panel().isVisible()
        deck.close()
        _settle(qapp)


def test_panel_bodies_are_the_original_control_objects(qapp):
    page = _build(qapp)
    _show(page, qapp)
    deck = page.pipelineDeck

    # The five (checkbox, parameter container) pairs from the flat form are now inside the tile's
    # two cards - reparented, never copied. The old title row stays out: the header names the stage.
    for tile_id, _row, params, _label, check, _combo in page._deck_stages:
        panel = deck.tile(tile_id).panel()
        children = set(panel.findChildren(QWidget))
        assert check in children, f"{tile_id}'s original checkbox was replaced"
        assert params in children, f"{tile_id}'s parameter container was replaced"

    upscale_panel = deck.tile("upscale").panel()
    assert upscale_panel.isAncestorOf(page.upscaleModelComboBox)
    assert upscale_panel.isAncestorOf(page.upscaleScaleSpinBox)
    assert upscale_panel.isAncestorOf(page.upscaleCheckBox)


# --- ONE clock, owned by the page ----------------------------------------------------------------------


def test_preview_clock_starts_on_show_and_stops_on_hide(qapp, monkeypatch):
    page = _build(qapp)
    clock = page._preview_clock

    assert clock.isActive() is False, "the clock must not tick while the page has never been shown"
    assert clock.interval() == 33

    paints: list[str] = []
    original_paint = TilePreview.paintEvent

    def counted_paint(self, event):
        paints.append(self.effect)
        return original_paint(self, event)

    monkeypatch.setattr(TilePreview, "paintEvent", counted_paint)

    page.generalSettings.show()
    _settle(qapp)
    assert clock.isActive() is True, "showEvent did not start the page's clock"

    phases_before = [preview._phase for preview in page._tile_previews.values()]
    page.generalSettings.hide()
    _settle(qapp, rounds=20)
    assert clock.isActive() is False, "hideEvent did not stop the page's clock"
    paints_after_hide = len(paints)
    _settle(qapp, rounds=20)
    assert len(paints) == paints_after_hide, "a preview painted while the page was hidden"
    phases_after = [preview._phase for preview in page._tile_previews.values()]
    assert phases_after == phases_before, "a preview still advanced while the page was hidden"

    # Re-show: the same clock comes back, and one timeout advances all five from one dt. A tight
    # processEvents loop does not advance wall time, so tick the signal explicitly here.
    page.generalSettings.show()
    _settle(qapp)
    assert clock.isActive() is True
    # A resting card does not animate (2026-12-04): playback is gated on the pointer being over the card.
    resting = [preview._phase for preview in page._tile_previews.values()]
    clock.timeout.emit()
    _settle(qapp)
    assert [preview._phase for preview in page._tile_previews.values()] == resting
    for preview in page._tile_previews.values():
        preview.set_hovered(True)
    clock.timeout.emit()
    _settle(qapp)
    assert [preview._phase for preview in page._tile_previews.values()] != phases_before


# --- P3: focus, Escape, scroll, reduced motion ---------------------------------------------------------


def test_escape_is_panel_scoped_and_restores_focus_to_the_opener(qapp):
    page = _build(qapp)
    with _page_nav(page):
        _show(page, qapp)
        deck = page.pipelineDeck
        tile = deck.tile("upscale")
        panel = tile.panel()

        tile.setFocus()
        assert QApplication.focusWidget() is tile
        deck.open("upscale")
        _settle(qapp)
        rows = deck.keyboard_rows()
        assert list(rows[0]) == [tile._close], "row 0 is the open card's close-button header row"
        first_content = rows[1][0] if isinstance(rows[1], (list, tuple)) else rows[1]
        assert QApplication.focusWidget() is first_content, (
            "opening a stage must focus its first content control (row 1), not the close header or panel wrapper"
        )
        assert QApplication.focusWidget() is not panel
        assert panel.focusPolicy() & Qt.FocusPolicy.StrongFocus, "the panel stays a Tab-focusable wrapper"
        assert panel.focusProxy() is None, "with no proxy the panel itself takes focus"

        # Escape while focus is OUTSIDE the panel is somebody else's key press (the card's controls own on_escape).
        page.inputFileText.setFocus()
        QApplication.sendEvent(page.inputFileText, _escape())
        _settle(qapp)
        assert deck.current() == "upscale", "Escape outside the open card closed it"

        # Escape from a child INSIDE the panel closes it and puts focus back on the tile that opened it.
        page.upscaleModelComboBox.setFocus()
        QApplication.sendEvent(page.upscaleModelComboBox, _escape())
        _settle(qapp)
        assert deck.current() is None
        assert QApplication.focusWidget() is tile


def test_multi_open_per_tile_openers_owning_escape_and_page_click_stays_open(qapp):
    """Two open cards: per-tile opener map, owning-card Escape, and no outside-click close guard."""
    from PySide6.QtTest import QTest

    page = _build(qapp)
    with _page_nav(page):
        _show(page, qapp)
        deck = page.pipelineDeck
        deck.set_animated(False)
        upscale = deck.tile("upscale")
        deblur = deck.tile("deblur")

        upscale.setFocus()
        _settle(qapp)
        QTest.keyClick(upscale, Qt.Key.Key_Return)
        _settle(qapp, 10)
        assert deck.open_stages() == ["upscale"]
        assert QApplication.focusWidget() is page.upscaleCheckBox
        assert page._deck_openers["upscale"] is upscale

        deblur.setFocus()
        _settle(qapp)
        QTest.keyClick(deblur, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        _settle(qapp, 10)
        assert deck.open_stages() == ["upscale", "deblur"]
        assert QApplication.focusWidget() is page.deblurCheckBox
        assert page._deck_openers["deblur"] is deblur, "each open card records its own opener"

        # Escape from the bottom card's panel content closes ONLY the bottom card and restores its opener
        # (the deblur mini) with keyboard modality; the top card stays open.
        QApplication.sendEvent(page.deblurCheckBox, _escape())
        _settle(qapp, 10)
        assert deck.open_stages() == ["upscale"]
        assert QApplication.focusWidget() is deblur
        assert upscale.state() == "open"

        # Clicking a page control while open leaves the card open (no modal outside-press guard).
        page.inputFileText.setFocus()
        _settle(qapp)
        QTest.mouseClick(page.inputFileText, Qt.MouseButton.LeftButton)
        _settle(qapp)
        assert deck.open_stages() == ["upscale"], "a page click closed the open card"
        assert QApplication.focusWidget() is page.inputFileText
        assert not hasattr(page, "_deck_press_guard")


def test_open_scrolls_the_deck_to_the_top(qapp):
    page = _build(qapp)
    page.generalSettings.resize(460, 260)  # force the settings column to overflow
    _show(page, qapp)
    bar = page.scrollArea_4.verticalScrollBar()
    bar.setValue(bar.maximum())
    assert bar.value() > 0

    ensure_calls = []
    original = page._ensure_deck_visible
    page._ensure_deck_visible = lambda: (ensure_calls.append(1), original())[1]

    page.pipelineDeck.open("upscale")
    # The scroll decision is `ensureWidgetVisible(deck)`, twice: immediately and after the morph (2026-12-04:
    # the old `setValue(0)` jumped to the PAGE top and left the opened card below the fold on a narrow window).
    _settle(qapp)
    assert ensure_calls, "the ensureWidgetVisible half never ran"


def test_reduced_motion_pins_previews_and_stops_deck_frames(qapp, monkeypatch):
    # The gate itself, spelled three ways.
    assert gs.reduced_motion(preference=Qt.MotionPreference.ReducedMotion) is True
    assert gs.reduced_motion(duration_hint=0) is True
    assert gs.reduced_motion(kde_factor=0.0) is True
    assert gs.reduced_motion(preference=Qt.MotionPreference.NoPreference,
                             duration_hint=200, kde_factor=1.0) is False

    page = _build(qapp)
    _show(page, qapp)
    monkeypatch.setattr(gs, "reduced_motion", lambda: True)
    page._apply_preview_motion()
    both = (*page._tile_previews.values(), *page._header_previews.values())
    assert all(preview._still for preview in both), (
        "reduced motion did not pin BOTH preview lists to their still frame"
    )
    assert page.pipelineDeck._animated is False, "reduced motion still lets the deck animate"


def test_zero_duration_hint_settles_the_deck_without_our_help(qapp, monkeypatch):
    """The deck already animates in one pass at duration 0; the page must not duplicate that gate."""
    page = _build(qapp)
    _show(page, qapp)
    deck = page.pipelineDeck
    assert deck._animated is True, "the page must leave the deck's own 0-hint gate alone"
    monkeypatch.setattr(type(deck), "_duration_ms", staticmethod(lambda: 0))
    deck.open("upscale")
    _settle(qapp)
    assert deck.isAnimating() is False
    assert deck.tile("upscale").state() == "open"


def test_reduced_motion_survives_a_runtime_without_the_motion_preference(qapp, monkeypatch):
    """The app runs on a PySide6 6.8 venv where `Qt.MotionPreference` DOES NOT EXIST.

    `motionPreference()` landed in Qt 6.12; the offscreen tests run on the system 6.12 interpreter, so a bare
    `Qt.MotionPreference` passed every test and CRASHED THE APP AT STARTUP on the venv - the live proof caught it
    (2026-12-04). Both links of the chain are guarded now: the enum class and the reader. This row pins the older
    runtime instead of assuming the newer one.
    """
    from types import SimpleNamespace

    from src.ui.pages import general_settings

    class _NoAccessibility:
        pass

    class _Hints:
        @staticmethod
        def accessibility():
            return _NoAccessibility()

    monkeypatch.setattr(general_settings.QGuiApplication, "styleHints", staticmethod(lambda: _Hints()), raising=False)
    older = SimpleNamespace(Key=general_settings.Qt.Key)          # no MotionPreference attribute at all
    monkeypatch.setattr(general_settings, "Qt", older)

    assert general_settings.reduced_motion(duration_hint=200, kde_factor=1.0) is False, (
        "an older runtime must answer 'motion allowed' instead of raising")
    assert general_settings.reduced_motion(duration_hint=0, kde_factor=1.0) is True, (
        "and the style hint is still the source that works there")


# --- the open stage reads as the mockup's card ---------------------------------------------------------


#: The catalogue key whose painted text names each stage (the deck's header already says it once).
STAGE_TITLES = {
    "interpolate": "label_76",
    "decompress": "label_86",
    "denoise": "label_82",
    "deblur": "label_78",
    "upscale": "label_77",
}


def test_no_panel_repeats_the_stage_name(qapp):
    """The header band names the stage; a second `Text` inside the panel says it twice."""
    page = _build(qapp)
    _show(page, qapp)
    for tile_id, label_name in STAGE_TITLES.items():
        title = getattr(page, label_name).text()
        panel = page.pipelineDeck.tile(tile_id).panel()
        offenders = [w for w in panel.findChildren(QWidget)
                     if hasattr(w, "text") and callable(w.text) and w.text() == title]
        assert not offenders, (
            f"{tile_id}'s panel repeats its own name {title!r}: "
            f"{[w.objectName() for w in offenders]}"
        )


def test_each_panel_holds_its_cards(qapp):
    """One enable card (new "On" label + the checkbox) and one parameter card - plus, for upscale, the REUSE card.

    The quality preset and the two reuse switches belong to the stage that uses them (2026-12-04: they were
    thrown out of the upscale card); every other stage keeps exactly two cards.
    """
    page = _build(qapp)
    _show(page, qapp)
    pad = scaled_px(16)
    for tile_id, _row, params, _label, check, _combo in page._deck_stages:
        panel = page.pipelineDeck.tile(tile_id).panel()
        cards = [w for w in panel.findChildren(SurfacePanel) if w.parent() is panel]
        expected = 3 if tile_id == "upscale" else 2
        assert len(cards) == expected, f"{tile_id}'s panel holds {len(cards)} cards, expected {expected}"
        assert all(card.background_token() == "dialog.background" for card in cards)
        assert all(card.border_token() is None for card in cards)
        assert all(card.radius() == pad for card in cards)
        assert all(card.layout().contentsMargins().left() == pad for card in cards)
        assert check.parent() in cards, "the existing checkbox must live in the enable card"
        assert params.parent() in cards, "the parameter container must live in its own card"


def test_header_preview_is_parented_to_the_tile_and_visible_only_when_open(qapp):
    """Ownership, not motion: the header ARRIVES at the end of the flight (2026-12-05), so the visibility
    assertions need a settled deck - `set_animated(False)` settles in one pass, and the swap timing itself is pinned
    in the toolkit's `test_the_picture_and_the_body_swap_at_the_end_of_the_flight`."""
    page = _build(qapp)
    _show(page, qapp)
    deck = page.pipelineDeck
    deck.set_animated(False)
    for tile_id, _effect in TILES:
        tile = deck.tile(tile_id)
        face, header = tile.face_picture(), tile.header_picture()
        assert isinstance(header, TilePreview) and header.parent() is tile
        assert header is not face
        assert face.isVisible() and not header.isVisible(), f"{tile_id}: the header must be hidden in the grid"
        deck.open(tile_id)
        _settle(qapp)
        assert header.isVisible() and not face.isVisible(), f"{tile_id}: the header belongs to the open stage"
        deck.close()
        _settle(qapp)
        assert face.isVisible() and not header.isVisible(), f"{tile_id}: closing brings the face back"


def test_one_clock_tick_advances_both_preview_lists(qapp, monkeypatch):
    page = _build(qapp)
    _show(page, qapp)
    advanced: list[str] = []
    monkeypatch.setattr(TilePreview, "advance",
                        lambda self, dt: advanced.append(self.objectName()))
    page._preview_clock.timeout.emit()
    _settle(qapp)
    faces = {preview.objectName() for preview in page._tile_previews.values()}
    headers = {preview.objectName() for preview in page._header_previews.values()}
    assert len(faces) == len(headers) == len(TILES)
    assert set(advanced) == faces | headers, "one clock tick must drive BOTH the faces and the headers"


def test_panel_hint_fits_inside_the_open_stage_at_the_page_width(qapp):
    """No clipped last row: the deck sizes the stage from the panel's hint, not from a fit rule."""
    page = _build(qapp)
    page.generalSettings.resize(460, 1200)  # the narrow settings column, where clipping used to show
    _show(page, qapp)
    deck = page.pipelineDeck
    deck.set_animated(False)
    body_pad = scaled_px(20)
    for tile_id in IDS:
        tile = deck.tile(tile_id)
        panel = tile.panel()
        deck.open(tile_id)
        _settle(qapp)
        stage_height = deck.target_rects()[tile_id].height()
        needed = panel.sizeHint().height() + tile.header_height() + 2 * body_pad
        assert needed <= stage_height, (
            f"{tile_id}: the panel needs {needed} px but the stage is only {stage_height} px"
        )
        assert panel.height() >= panel.sizeHint().height(), (
            f"{tile_id}: the last row is clipped ({panel.height()} < {panel.sizeHint().height()})"
        )
        assert stage_height <= deck.stage_max_height()
        deck.close()
        _settle(qapp)



def test_the_card_pointer_gates_the_face_only(qapp):
    """(2026-12-04) the FACE plays while its card is pointed at; the open stage's HEADER never pauses.

    The header followed the same pointer rule until 2026-12-04, and `TilePreview.set_hovered(False)` rewinds to frame 0
    - so leaving the card (or pointing at another one) froze the animation above the open stage. The user's report:
    *"анимацию сверху нельзя прерывать даже когда курсор убран или направление на кнопку другой карточки"*. So the page
    starts the header once at build and the clock advances it while its stage is on screen; only the face is gated.
    """
    page = _build(qapp)
    _show(page, qapp)
    tile = page.pipelineDeck.tile("denoise")
    face = page._tile_previews["denoise"]
    header = page._header_previews["denoise"]
    assert header.always_play and header.playing, "the header is started with the page, not by the pointer"
    assert not header._hovered, "always-play is a play gate, not pointer hover"
    tile.hovered_changed.emit(True)
    assert face._hovered and face.playing, "hovering the card must start its face"
    tile.hovered_changed.emit(False)
    assert not face._hovered and not face.playing, "leaving must rest the face"
    assert header.always_play and header.playing, "leaving must not pause the open stage's header"


def test_the_open_stage_survives_a_width_sweep(qapp):
    """(2026-12-04) the page width is a splitter away.

    Sweeps the page from wide to narrow with the interpolate stage open and asserts the invariants that would read as
    broken: the deck's cards stay inside it, the stage's controls keep a real height (the 106-vs-232 px class of
    bug), and the body scrolls instead of clipping when the form re-wraps taller.
    """
    page = _build(qapp)
    _show(page, qapp)
    page.pipelineDeck.open("interpolate")
    _settle(qapp, rounds=8)
    host = page.generalSettings
    height = host.height() or 900
    for width in (1000, 860, 720, 620, 520, 440):
        host.resize(width, height)
        _settle(qapp, rounds=8)
        deck = page.pipelineDeck
        for tile in deck.tiles():
            rect = tile.geometry()
            assert rect.left() >= 0 and rect.right() < deck.width() + 1, (
                f"{tile.tile_id()} left the deck at {width} px: {rect} in {deck.width()}")
        combo = page.interpolateModelComboBox
        assert combo.height() > 0, f"the model field collapsed at {width} px"
        assert combo.isVisible()
        tile = deck.tile("interpolate")
        panel = tile.panel()
        assert panel is not None and panel.height() > 0
        scroll = tile.scroll_area()
        assert scroll is not None, "the stage lost its body scroller"
        # Either the panel fits its body, or the body has a real range to scroll - never a clipped form.
        fits = panel.height() >= panel.sizeHint().height() - 1
        scrolls = scroll.verticalScrollBar().maximum() > 0
        assert fits or scrolls, f"the form is clipped at {width} px with nothing to scroll"




def test_the_reuse_block_lives_in_the_upscale_card(qapp):
    """The quality preset and both reuse switches are inside the upscale stage's panel, not below the deck."""
    page = _build(qapp)
    _show(page, qapp)
    panel = page.pipelineDeck.tile("upscale").panel()
    container = page.qualityPresetContainer
    assert container.parent() is page._upscale_reuse_card
    assert page._upscale_reuse_card.parent() is panel
    assert page.reuseMode.parent() is container
    assert page.qualityPresetComboBox.parent() is page.qualityPresetRow


def test_quality_preset_row_is_a_typed_handle_and_hides_in_the_real_page(qapp, monkeypatch):
    """The applicability pass hides the REAL row (not a missing handle): SPAN hides, Compact returns."""
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    page = _build(qapp)
    monkeypatch.setattr("src.models.ModelHandler.model_facts",
                        lambda kind, name, backend: types.SimpleNamespace(
                            arch="SPAN" if name == "SPAN model" else "Compact",
                            architecture="SPAN" if name == "SPAN model" else ""))
    monkeypatch.setattr("src.system.gpu_detect.int8_body_available",
                        lambda: (True, "compute capability 8.9"))
    page.backendComboBox.clear()
    page.backendComboBox.addItem("pytorch (cuda)")
    page.upscaleModelComboBox.clear()
    page.upscaleModelComboBox.addItem("SPAN model")
    parent = types.SimpleNamespace(
        page_handles=types.SimpleNamespace(
            general=page._handles,
            advanced=types.SimpleNamespace(
                tilingCheckBox=types.SimpleNamespace(isChecked=lambda: False)
            ),
        )
    )
    settings = types.SimpleNamespace(settings={"quality_preset": "fast"},
                                     writeSetting=lambda key, value: settings.settings.__setitem__(key, value))
    apply_quality_preset_applicability(parent, settings)
    assert page.qualityPresetRow.isHidden() is True
    assert settings.settings["quality_preset"] == "best"
    page.upscaleModelComboBox.clear()
    page.upscaleModelComboBox.addItem("Compact model")
    apply_quality_preset_applicability(parent, settings)
    assert page.qualityPresetRow.isHidden() is False


def test_quality_preset_visibility_change_settles_open_panel_before_paint(qapp, monkeypatch):
    """Switching SPAN -> Compact must not leave a squeezed frame: the open panel/deck settle in the same call."""
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    page = _build(qapp)
    _show(page, qapp)
    page.pipelineDeck.set_animated(False)
    monkeypatch.setattr("src.models.ModelHandler.model_facts",
                        lambda kind, name, backend: types.SimpleNamespace(
                            arch="SPAN" if name == "SPAN model" else "Compact",
                            architecture="SPAN" if name == "SPAN model" else ""))
    monkeypatch.setattr("src.system.gpu_detect.int8_body_available",
                        lambda: (True, "compute capability 8.9"))
    page.backendComboBox.clear()
    page.backendComboBox.addItem("pytorch (cuda)")
    page.upscaleModelComboBox.clear()
    page.upscaleModelComboBox.addItem("Compact model")
    page.upscaleCheckBox.setChecked(True)
    page.pipelineDeck.open("upscale")
    for _ in range(8):
        qapp.processEvents()
    tile = page.pipelineDeck.tile("upscale")
    panel = tile.panel()
    import_w = page.selectPytorchCustomModel
    settled_height = import_w.height()
    assert settled_height >= 24, settled_height
    parent = types.SimpleNamespace(
        page_handles=types.SimpleNamespace(
            general=page._handles,
            advanced=types.SimpleNamespace(
                tilingCheckBox=types.SimpleNamespace(isChecked=lambda: False)
            ),
        )
    )
    settings = types.SimpleNamespace(settings={"quality_preset": "best"},
                                     writeSetting=lambda key, value: settings.settings.__setitem__(key, value))

    page.upscaleModelComboBox.clear()
    page.upscaleModelComboBox.addItem("SPAN model")
    apply_quality_preset_applicability(parent, settings)
    assert page.qualityPresetRow.isHidden() is True
    assert panel.height() == panel.sizeHint().height()

    page.upscaleModelComboBox.clear()
    page.upscaleModelComboBox.addItem("Compact model")
    apply_quality_preset_applicability(parent, settings)
    assert page.qualityPresetRow.isHidden() is False
    assert panel.height() == panel.sizeHint().height(), "panel kept its old (hidden-row) height for a frame"
    assert import_w.height() == settled_height, "the card rows stayed squeezed until the next event turn"


def test_the_row_under_the_deck_moves_with_it_in_the_same_turn(qapp):
    """The "Add to Render Queue" row must not stay where the GRID ended once the deck has changed height.

    The deck takes the destination height before the flight's clock; `setFixedHeight` only posts a LayoutRequest, so
    without an activation the row stayed at the old position while the deck's box had already changed - it painted
    OVER the travelling cards and cropped them (2026-12-05). Asserted synchronously, with no event turn in
    between: that is exactly what the host's layout must do on its own.
    """
    page = _build(qapp)
    _show(page, qapp)
    deck = page.pipelineDeck
    button = page.addToRenderQueueButton
    root = page._test_root

    def button_y() -> int:
        return button.mapTo(root, button.rect().topLeft()).y()

    before_y = button_y()
    before_height = deck.height()
    deck.open("upscale")
    assert deck.height() != before_height, "the open changes the deck's height (grid rows -> the stage)"
    assert button_y() != before_y, "and the row under it moves in the SAME turn, not on the next LayoutRequest"
    assert button.mapTo(root, button.rect().topLeft()).y() > deck.mapTo(root, deck.rect().bottomLeft()).y(), \
        "the row stays below the deck's new box"


def test_the_deck_trace_speaks_only_where_a_harness_is_attached(monkeypatch):
    """The per-tick trace is the harness's join key, and a normal run must not pay for it in `log.txt`.

(2026-12-07) The line itself stays the instrument's input (`deck-open/-settled/
    -closed` with the tick journal a recorded frame is judged against), so the switch is the control server: an
    agent's private stand sets `RVE_UI_CAPTURE_SERVER`, the user's window sets nothing, and `RVE_DECK_TRACE` overrides
    both ways.
    """
    monkeypatch.delenv("RVE_DECK_TRACE", raising=False)
    monkeypatch.delenv("RVE_UI_CAPTURE_SERVER", raising=False)
    assert gs._deck_trace_enabled() is False, "a normal run is silent"

    # The control channel does NOT switch it on: the user runs the app with that channel available and still had
    # wall-sized `ticklog=[...]` lines in his log (2026-12-07, twice: "нужно заглушить отладочные логи").
    monkeypatch.setenv("RVE_UI_CAPTURE_SERVER", "/tmp/ctl")
    assert gs._deck_trace_enabled() is False, "an attached channel alone is not a request for the trace"

    monkeypatch.setenv("RVE_DECK_TRACE", "1")
    assert gs._deck_trace_enabled() is True, "the stand asks for it with RVE_DECK_TRACE=1"

    monkeypatch.setenv("RVE_DECK_TRACE", "0")
    assert gs._deck_trace_enabled() is False, "and can silence it on the same stand"


def test_a_normal_run_prints_no_deck_trace(qapp, monkeypatch, capsys):
    """Opening a card in a normal run writes nothing to the terminal - the line exists for the harness only."""
    monkeypatch.delenv("RVE_UI_CAPTURE_SERVER", raising=False)
    monkeypatch.delenv("RVE_DECK_TRACE", raising=False)
    page = _build(qapp)
    _show(page, qapp)
    capsys.readouterr()
    page.pipelineDeck.open("upscale")
    page._safe_log_deck_placement("open", "upscale")
    out = capsys.readouterr().out
    assert "deck-" not in out, f"a normal run stayed silent, got {out!r}"


# --- the upscale card's row rhythm (owner report 2026-12-29) ------------------------------------------


@pytest.mark.parametrize("factor", [1.0, 1.5, 2.0])
def test_quality_and_reuse_rows_share_the_section_gap_and_row_height(qapp, factor):
    """The reuse card's two rows must breathe like the model rows, and each row is as tall as its whole row.

    The Designer left `verticalLayout_qualityPreset` at spacing=2 design px and `_apply_scale` never updated it, so
    Quality Preset and Frame Reuse collapsed together while the model/import rows used SECTION_GAP_PX (6). The row
    height is the tallest member (the combobox), not the label on the left.
    """
    from sli_ui_toolkit.managers import UiScale, scaled_px
    from src.ui.pages.general_settings import SECTION_GAP_PX

    scale = UiScale.get_instance()
    previous = scale.factor()
    try:
        page = _build(qapp)
        _show(page, qapp)
        page.pipelineDeck.set_animated(False)
        page.pipelineDeck.open("upscale")
        _settle(qapp)
        scale.set_factor(factor)
        page._apply_scale()
        _settle(qapp)

        layout = page.verticalLayout_qualityPreset
        expected_gap = scaled_px(SECTION_GAP_PX)
        assert layout.spacing() == expected_gap, (
            f"Quality Preset / Frame Reuse gap is {layout.spacing()} px, expected the section gap {expected_gap} px")
        assert page.qualityPresetRow.geometry().top() < page.reuseMode.geometry().top()
        gap = page.reuseMode.geometry().top() - page.qualityPresetRow.geometry().bottom() - 1
        assert abs(gap - expected_gap) <= 1, (
            f"the rendered gap between the two reuse rows is {gap} px, not {expected_gap} px")

        # Row height comes from the whole row (the combobox), never from the label alone.
        assert page.qualityPresetRow.height() >= page.qualityPresetComboBox.height()
        assert page.reuseMode.height() >= page.reuseModeLabel.sizeHint().height()
        assert page.qualityPresetRow.height() == page.qualityPresetComboBox.height()
    finally:
        scale.set_factor(previous)
