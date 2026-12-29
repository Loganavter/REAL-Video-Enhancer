"""A tab strip either fits its labels or exposes the overflow - never clips them.

(2026-11-21) The toolkit's
``TopTabBar`` fixes each tab to its own ``sizeHint`` and the strip to their sum, so a bar narrower than that sum draws
its last tabs past its own edge; the overflow bar it grows is a hover-only affordance, so a user who does not already
know it is there cannot reach the tabs. The host's half of the answer lives in ``src/ui/pages/proc_page.py``
(``fit_tab_strip`` + ``TabStripHost``) because both pages' strips share it and neither page may say "it does not fit"
without saying by how much and where the user can reach it.

Two pins per strip: the arithmetic (a pure function, no display, no Qt widget) and the real behaviour (a narrow strip
scrolls its SELECTED tab whole into view and shows the overflow row). The label widths and the bar's own gap are the
numbers the two real strips report today - the process strip in its 500 px column, the settings strip in its wide one.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

# The pages import the compiled Qt resource blob by name; a test tree has no build step for it, so the module is
# stubbed before the page module (which is where the strip's host half lives) can be imported.
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtCore import QPointF  # noqa: E402
from sli_ui_toolkit.widgets import ButtonState  # noqa: E402
from src.ui.pages.proc_page import TabButtonFactory, TabStripHost, fit_tab_strip, overflow_style  # noqa: E402

#: The process page's four labels at the app's font, as their buttons measure them (label + the shared style's
#: padding), the bar's own chrome and spacings around them, and the column the page caps itself at.
PROC_LABELS = ("General", "Encoder Options", "Render Queue", "Logs")
PROC_WIDTHS = (74, 132, 110, 53)
PROC_GAP = 24
PROC_COLUMN = 500

#: The settings page's four labels and the wide column they sit in.
SETTINGS_LABELS = ("RVE Settings", "Output Settings", "Render Settings", "Advanced")
SETTINGS_WIDTHS = (110, 132, 132, 82)
SETTINGS_GAP = 24
SETTINGS_COLUMN = 1027


# --- the arithmetic (pure: no display, no widget) ---------------------------------------------------------------


def test_the_process_strip_fits_its_real_column():
    fit = fit_tab_strip(PROC_WIDTHS, PROC_COLUMN, gap=PROC_GAP)

    assert fit.fits, f"the four process labels need {fit.needed} px and the column has {PROC_COLUMN}"
    assert fit.overflow == 0
    assert fit.needed == 393, "the pinned need changed - re-measure the labels before editing this number"


def test_the_process_strip_reports_its_overflow_when_the_column_narrows():
    """The defect: 300 px of bar, 393 px of tabs - the last tab sits outside it."""
    fit = fit_tab_strip(PROC_WIDTHS, 300, gap=PROC_GAP)

    assert not fit.fits
    assert fit.overflow == 93, "a strip that does not fit must say exactly how much does not"


def test_the_settings_strip_fits_its_real_column():
    fit = fit_tab_strip(SETTINGS_WIDTHS, SETTINGS_COLUMN, gap=SETTINGS_GAP)

    assert fit.fits
    assert fit.needed == 480


def test_a_single_huge_label_reports_the_whole_strip_as_overflow():
    fit = fit_tab_strip([900], 200, gap=12)

    assert fit.overflow == 712


def test_an_empty_strip_has_nothing_to_overflow():
    fit = fit_tab_strip([], 0, gap=0)

    assert fit.fits and fit.needed == 0


def test_the_answer_is_measured_in_whole_pixels():
    """Widths and the gap come from widgets, so they arrive as ints - and a fractional one must not skew the answer."""
    fit = fit_tab_strip([10.9, 20.2], 100.4, gap=6.6)

    assert fit.widths == (10, 20)
    assert (fit.available, fit.gap) == (100, 6)
    assert fit.needed == 36 and fit.fits


# --- the behaviour (offscreen: no display, the real widgets) -----------------------------------------------------


@pytest.fixture()
def narrow_strip(qapp):
    """The process page's strip in a bar too narrow for it: 393 px of tabs, ~300 px of room."""
    built = _build_strip(qapp, 300)
    yield built
    built[3].close()


def _build_strip(qapp, width, style=None):
    """A real `TopTabHost` with the process page's four labels, its style, factory and host half.

    The hover registry is process-wide and reconciled on physical pointer moves, so under a parallel runner a file
    that ran earlier IN THE SAME WORKER can leave a widget hovered: `setHoverActive(True)` then answers "already
    hovered" and the plate does not move (measured 2026-12-10: one failure under `-n auto`, green serially and alone).
    Clearing it here makes the test state-independent, which is what the serial run got for free.
    """
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")

    from sli_ui_toolkit.ui.widgets.helpers.hover_coordinator import hover_coordinator

    hover_coordinator().clear_all()

    from sli_ui_toolkit.widgets import TopTabHost

    from src.ui.widgets.tab_strip import TAB_HEIGHT, tab_style

    window = QtWidgets.QMainWindow()
    window.resize(width, 300)
    column = QtWidgets.QWidget(window)
    layout = QtWidgets.QVBoxLayout(column)
    window.setCentralWidget(column)
    style = style if style is not None else overflow_style(tab_style())
    factory = TabButtonFactory()
    host = TopTabHost(column, tab_height=TAB_HEIGHT, pane_radius=0, pane_inset=(10, 5, 10, 5), chrome_inset=0,
                      tab_radius=4, pane_fill_token=None, tab_factory=factory, tab_style=style)
    for label in PROC_LABELS:
        host.addTab(QtWidgets.QWidget(), label)
    layout.addWidget(host)
    strip = TabStripHost(host, style, factory)
    window.show()
    for _ in range(6):
        qapp.processEvents()
    return host, strip, factory, window


def _whole_in_view(host, factory, index) -> bool:
    bar = host.tabBar()
    button = factory.buttons[index]
    offset = bar.scroll_offset()
    return button.x() >= offset and button.x() + button.width() <= offset + bar.width()


def test_the_process_labels_fit_whole_in_the_real_column(qapp):
    """The user's report, pinned: "Logs" is not clipped when the four labels fit the column."""
    host, strip, factory, window = _build_strip(qapp, 502)
    try:
        assert strip.strip_fit().fits, "the four labels must fit the process page's 500 px column"
        for index in range(host.count()):
            assert _whole_in_view(host, factory, index), (
                f"tab {host.tabText(index)!r} is cut at the strip's edge in a column that has room for it"
            )
    finally:
        window.close()


def test_the_overflow_is_visible_and_the_selected_tab_stays_whole(narrow_strip, qapp):
    host, strip, factory, _window = narrow_strip
    bar = host.tabBar()

    fit = strip.strip_fit()
    assert not fit.fits and fit.overflow > 0, "this pin needs a strip that does not fit"
    assert bar.height() > bar.sizeHint().height(), (
        "a strip that overflows must grow its overflow row (a visible affordance), not wait for the pointer"
    )

    for index in range(host.count()):
        host.setCurrentIndex(index)
        qapp.processEvents()
        assert _whole_in_view(host, factory, index), (
            f"tab {index} ({host.tabText(index)!r}) is selected but not whole inside the bar: "
            f"offset={bar.scroll_offset()} width={bar.width()}"
        )


def test_the_overflow_row_is_reachable_by_wheel(narrow_strip, qapp):
    """The row is the affordance; this proves the strip behind it actually moves."""
    host, strip, factory, _ = narrow_strip
    bar = host.tabBar()
    maximum = bar.required_width() - bar.width()
    assert maximum > 0

    bar.set_scroll_offset(maximum)
    qapp.processEvents()

    assert bar.scroll_offset() == maximum
    assert _whole_in_view(host, factory, host.count() - 1), "the last tab must be readable at the far end of the strip"


def test_a_widened_strip_drops_its_offset(narrow_strip, qapp):
    host, strip, _factory, _ = narrow_strip
    bar = host.tabBar()
    host.setCurrentIndex(host.count() - 1)
    qapp.processEvents()
    assert bar.scroll_offset() > 0

    host.window().resize(900, 300)
    for _ in range(6):
        qapp.processEvents()

    assert strip.strip_fit().fits
    assert bar.scroll_offset() == 0, "a strip that fits again must not leave its first tabs pushed out of the bar"


def _plate(button, states=None):
    """The fill the tab variant resolver paints for this button in ``states`` (its live checked state by default)."""
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import ButtonState, get_variant, resolve_background

    if states is None:
        states = {ButtonState.CHECKED} if button.isChecked() else set()
    colour = resolve_background(get_variant(button.getVariant()), frozenset(states), ThemeManager.get_instance())
    return colour.name() if colour is not None else None


def test_a_width_only_resize_reuses_hints_and_does_not_reink(qapp):
    """Dragging the column resizes the bar every pixel; only the available width changes.

    The natural hints and the gap are label/font/theme facts, and the selection ink depends on the current tab and
    palette - neither changes on a width resize. A width-only resize must reuse the cached measurement, reset the
    strip offset when it fits again, and leave the tab buttons alone rather than calling set_override_bg_color/
    setForegroundColor on every pixel.
    """
    host, strip, _factory, window = _build_strip(qapp, 300)
    try:
        bar = host.tabBar()
        host.setCurrentIndex(host.count() - 1)
        for _ in range(6):
            qapp.processEvents()
        assert bar.scroll_offset() > 0, "the narrow strip must scroll the selected last tab into view"

        calls = {"measure": 0, "ink": 0}
        real_measure = strip._measure_fit
        real_ink = strip._paint_selection

        def measure():
            calls["measure"] += 1
            return real_measure()

        def ink():
            calls["ink"] += 1
            return real_ink()

        strip._measure_fit = measure
        strip._paint_selection = ink

        window.resize(502, 300)
        for _ in range(6):
            qapp.processEvents()

        assert strip._cached_fit(recompute=False).fits
        assert bar.scroll_offset() == 0, "a widened strip must drop its stale offset"
        assert calls["measure"] == 0, "a width-only resize remeasured every button hint"
        assert calls["ink"] == 0, "a width-only resize re-inked the tab buttons"

        host.setCurrentIndex(0)
        for _ in range(4):
            qapp.processEvents()
        assert calls["measure"] == 0, "a selection change does not change natural widths"
        assert calls["ink"] == 1, "a selection change must re-ink once (host + bar signals are deduplicated)"

        strip.refresh()
        assert calls["measure"] == 1, "an explicit refresh must re-measure widths"
    finally:
        window.close()


def test_the_painted_strip_keeps_the_light_hairline_and_rounded_chip(qapp):
    """The RVE light look's control hairline and all-corner chip shape survive the painted path."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QWidget
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import TopTabHost
    from src.ui.theme import toolkit_boot, toolkit_theme
    from src.ui.widgets.tab_strip import TAB_HEIGHT, tab_style

    toolkit_boot.ensure()
    tm = ThemeManager.get_instance()
    previous = tm.get_current_theme()
    style = overflow_style(tab_style())
    try:
        for theme in ("light", "dark"):
            toolkit_theme.install(qapp, theme)
            for _ in range(4):
                qapp.processEvents()
            host = TopTabHost(tab_height=TAB_HEIGHT, pane_radius=0, pane_inset=(10, 5, 10, 5),
                              chrome_inset=0, tab_radius=4, pane_fill_token=None,
                              painted_tabs=True, tab_style=style)
            host.resize(500, 90)
            host.addTab(QWidget(), "General")
            host.addTab(QWidget(), "Encoder Options")
            host.show()
            for _ in range(8):
                qapp.processEvents()
            bar = host.tabBar()
            bar.setCurrentIndex(0)
            rect = bar.tabRect(0)
            image = QImage(bar.size(), QImage.Format.Format_ARGB32)
            image.fill(0)
            bar.render(image)
            plate = QColor(tm.get_color("button.dialog.default.background.pressed")).name()
            top = image.pixelColor(QPoint(rect.center().x(), rect.top())).name()
            if theme == "light":
                hairline = QColor(tm.get_color("button.dialog.default.border")).name()
                assert top == hairline, "the light strip lost RVE's control hairline"
            else:
                assert top == plate, "the light-only hairline leaked into the dark strip"
            assert image.pixelColor(QPoint(rect.left(), rect.bottom())).name() != plate, (
                "the painted chip squares its bottom corners instead of staying a rounded chip")
            host.close()
            host.deleteLater()
            for _ in range(4):
                qapp.processEvents()
    finally:
        toolkit_theme.install(qapp, previous)


def test_the_painted_strip_ring_is_keyboard_only(qapp):
    """Clicking a painted RVE tab must not paint the keyboard focus ring; keyboard movement must."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
    from sli_ui_toolkit.widgets import TopTabBar
    from src.ui.theme import toolkit_boot, toolkit_theme
    from src.ui.widgets.tab_strip import TAB_HEIGHT, tab_style

    toolkit_boot.ensure()
    toolkit_theme.install(qapp, "light")
    bar = TopTabBar(tab_height=TAB_HEIGHT, style=overflow_style(tab_style()), painted_tabs=True)
    bar.set_items(["General", "Encoder Options"])
    bar.setCurrentIndex(0)
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.addWidget(bar)
    host.resize(500, 90)
    host.show()
    QApplication.setActiveWindow(host)
    for _ in range(8):
        qapp.processEvents()

    def render() -> QImage:
        image = QImage(bar.size(), QImage.Format.Format_ARGB32)
        image.fill(0)
        bar.render(image)
        return image

    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(0).center())
    for _ in range(4):
        qapp.processEvents()
    assert bar.hasFocus(), "a mouse click focuses the painted strip"
    assert bar._keyboard_focus is False, "a mouse click must not grant keyboard ring modality"
    mouse_image = render()

    QTest.keyClick(bar, Qt.Key.Key_Right)
    for _ in range(4):
        qapp.processEvents()
    assert bar._keyboard_focus is True, "keyboard movement turns the focus ring on"
    assert bar.currentIndex() == 0, "moving focus must not switch tabs"
    keyboard_image = render()
    assert bytes(mouse_image.constBits()) != bytes(keyboard_image.constBits()), (
        "keyboard focus painted no ring on the painted RVE strip")
    host.close()
    host.deleteLater()


def test_the_selected_plate_is_the_strips_own_token(qapp):
    """A theme that restyles `TabStyle.selected_token` restyles the selected tab - the host's token, not a fixed one."""
    from dataclasses import replace

    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.widgets.tab_strip import tab_style

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    from sli_ui_toolkit.theme import ThemeManager

    theme = ThemeManager.get_instance()

    default_style = overflow_style(tab_style())
    accent_style = overflow_style(replace(tab_style(), selected_token="accent"))
    first = _build_strip(qapp, 502, default_style)
    second = _build_strip(qapp, 502, accent_style)
    try:
        default_plate = _plate(first[2].buttons[0])
        accent_plate = _plate(second[2].buttons[0])

        assert default_plate == theme.try_get_color(default_style.selected_token).name()
        assert accent_plate == theme.try_get_color("accent").name()
        assert default_plate != accent_plate, "two different tokens must paint two different plates"
        from src.ui.widgets.tab_strip import TAB_RESTING_PLATE_TOKEN

        assert _plate(first[2].buttons[1]) == theme.try_get_color(TAB_RESTING_PLATE_TOKEN).name(), (
            "a resting tab wears the resting plate - the original's darker chip on the column")
    finally:
        first[3].close()
        second[3].close()


# --- the selected tab's plate is its state, not a hover target -----------------------------------


def _centre_colour(button) -> tuple[int, int, int]:
    image = button.grab().toImage()
    colour = image.pixelColor(button.width() // 2, button.height() // 2)
    return (colour.red(), colour.green(), colour.blue())


def test_the_selected_tab_keeps_its_plate_under_the_pointer(qapp):
    """Hovering the ACTIVE tab must not paint the variant's hover layer over its plate.

    The theme is installed HERE, not inherited from the test above: a suite-wide run reaches this file after modules
    that install their own palettes, and an unthemed button paints (0, 0, 0) in every state - which made the assertion
    "the inactive tab answers hover" fail on a state nobody had set up (measured 2026-12-11, after the suite was
    regrouped and the file order changed).

    (2026-12-02) two screenshots of the strip: the active tab is a light plate at rest and turns dark - "hover
    removes the activation effect" - the moment the pointer is over it. The legacy child-button strip now registers a
    `top_tab`-like variant whose resolver returns the selected plate for CHECKED (including CHECKED|HOVERED), so the
    hover layer is never composed over the selection; the painted path gets the same answer from `TabStyle`. Red
    before: the centre colour changes on hover.
    """
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    from sli_ui_toolkit.managers import UiScale

    toolkit_boot.ensure()
    # The palette and the FACTOR this assertion reads, stated explicitly. `install(None)` follows the stored setting, and
    # a control test that writes `settings.txt` earlier can leave the light theme in force; a sibling layout file leaves
    # `UiScale` at 1.25/2.0, which resizes the strip under the pinned 502 px and makes the centre pixel a border, so both
    # compared colours were (0, 0, 0) (measured 2026-12-11, after the suite was grouped and the order changed).
    tk = UiScale.get_instance()
    _stored_factor = tk.factor()
    tk.set_factor(1.0)
    toolkit_theme.install(qapp, "dark")
    host, strip, factory, window = _build_strip(qapp, 502)
    try:
        host.setCurrentIndex(2)
        for _ in range(6):
            qapp.processEvents()
        active = factory.buttons[2]
        inactive = factory.buttons[0]
        assert active.isChecked() and not inactive.isChecked(), "the strip did not select tab 2"

        rest = _centre_colour(active)
        # The REGION is what paints: `setHoverActive` derives its position from the REAL cursor, and under a
        # suite-wide run the pointer is wherever another test's window left it - outside this button - so the
        # coordinator's guess cleared the region it had just been asked to light (measured 2026-12-11: both
        # compared colours were identical). Stating the region AFTER the flag makes the test independent of the
        # cursor's position.
        active.setHoverActive(True)
        active._update_hover_region(QPointF(active.width() / 2, active.height() / 2))
        for _ in range(4):
            qapp.processEvents()
        hovered = _centre_colour(active)
        assert hovered == rest, (
            f"the active tab's plate moved under the pointer: {rest} -> {hovered} - the hover layer replaced it"
        )

        # ... while an INACTIVE tab still answers the pointer: the suppression is the selected tab's, not the strip's.
        # The STATE is asserted, not the painted wash: the wash's colour comes from the toolkit palette, and an app
        # palette registered by an earlier test legitimately does not define the toolkit's hover token - so a colour
        # comparison here measured the palette, not the strip (measured 2026-12-11: two identical RGB values, with the
        # hover region correctly HOVERED). `HOVERED` on the main region is what the painter reads.
        inactive.setHoverActive(True)
        inactive._update_hover_region(QPointF(inactive.width() / 2, inactive.height() / 2))
        for _ in range(4):
            qapp.processEvents()
        assert ButtonState.HOVERED in inactive.region_states("_main"), (
            "an inactive tab stopped answering hover")
        # The selected tab DOES receive HOVERED (the coordinator lights whatever the pointer is on); the variant
        # resolver returns the selected plate for CHECKED|HOVERED, which the colour comparison above already proved.
        assert active.is_bg_locked() is False, "hover suppression must come from the resolver, not bg_locked"
        assert getattr(active, "_override_bg_color", None) is None, "the plate is a variant colour, not an override"
    finally:
        tk.set_factor(_stored_factor)
        window.close()


def test_the_legacy_tab_plates_come_from_a_state_aware_variant(qapp):
    """Selection and hover are resolved by a variant from TabStyle's tokens - no override/bg_locked hover pair."""
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import ButtonState, get_variant, resolve_background_layers

    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.widgets.tab_strip import tab_style

    toolkit_boot.ensure()
    toolkit_theme.install(qapp, "dark")
    manager = ThemeManager.get_instance()
    style = tab_style()
    host, strip, factory, window = _build_strip(qapp, 502, style)
    try:
        host.setCurrentIndex(1)
        for _ in range(6):
            qapp.processEvents()
        selected, resting = factory.buttons[1], factory.buttons[0]
        assert selected.isChecked() and not resting.isChecked(), "the legacy strip lost its selection"
        for button in factory.buttons:
            assert button.is_bg_locked() is False, "a tab button still suppresses hover with bg_locked"
            assert getattr(button, "_override_bg_color", None) is None, (
                "a tab button still carries an override plate instead of a variant resolver")
        spec = get_variant(selected.getVariant())
        assert spec.name != "surface", "a plain surface variant cannot state the RVE resting/selected plates"

        def plate(token):
            colour = manager.try_get_color(token)
            assert colour is not None, f"theme lacks {token}"
            return colour.name()

        assert _plate(resting) == plate(style.resting_token), "a resting tab must resolve TabStyle.resting_token"
        assert _plate(resting, {ButtonState.HOVERED}) == plate(style.hover_token), (
            "an unselected tab must resolve TabStyle.hover_token")
        assert _plate(selected, {ButtonState.CHECKED}) == plate(style.selected_token), (
            "the selected tab must resolve TabStyle.selected_token")
        selected_hover = resolve_background_layers(
            spec, frozenset({ButtonState.CHECKED, ButtonState.HOVERED}), manager)
        assert [colour.name() for colour in selected_hover] == [plate(style.selected_token)], (
            "selected+hover stacked a hover layer over the selected plate")
    finally:
        window.close()


def test_tab_strip_selection_never_locks_or_overrides_the_plate():
    """AST guard: the scoped tab-strip module must not use the manual plate/hover coupling again."""
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "src" / "ui" / "widgets" / "tab_strip.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if called in {"set_bg_locked", "set_override_bg_color"}:
            offenders.append(f"tab_strip.py:{node.lineno}: {ast.unparse(node)}")
    assert not offenders, (
        "tab plates belong to the variant/TabStyle resolver, not to set_bg_locked/set_override_bg_color:\n"
        + "\n".join(offenders))
