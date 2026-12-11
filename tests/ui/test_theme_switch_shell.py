"""The shell's own surfaces follow a live theme switch - and the border sweep runs once per switch, not per polish.

`ThemeManager.set_theme` swaps the application palette and emits `theme_changed`; it does NOT restate a palette a host
copied for itself (`_reference/THEME_SWITCH_REPORT.md` §0, §2 item 1). The shell states its own surfaces in one writer:
the window backdrop `MainWindow.paintEvent` fills, the page-stack gutter, and (since 2026-12-09) the ONE rounded
`surface.page` plate under the stack that all four nav pages share. A widget-level `setPalette()` wins over the
application one, so before this pin a dark band framed a paper page after dark->light until restart (report rank 1).
This file builds the REAL shell and drives the real signal twice each way, asserting the resolved palettes AND the
painted bands, because a palette that agrees while the painter uses a frozen colour would pass a palette-only pin.

Two more host duties of the same pass are pinned here:

* **rank 9** - `ThemeManager` rebuilds the application palette with `q_palette.setColor(role, colour)`, an overload that
  writes EVERY colour group, so the `Disabled` group a theme ships is gone after the first apply and an "off" control
  reads as on. The host restates it after every switch, on the application palette and on the two the shell owns.
* **rank 8** - the light look's control hairline is applied by an app-wide sweep (`_SurfaceBorderFilter.apply_all`), and
  a widget's own `QEvent.Polish` used to redo the per-widget work for anything repolished. The sweep must run exactly
  once per theme change; a polish only fills in a control built after it.

Everything is offscreen. The live window walk (the owner's screen, the compositor) is the supervisor's instrument, not
this file's - `LIVE-PROOF WANTED:` lines are in `DONE.md`.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QEvent, QPoint  # noqa: E402
from PySide6.QtGui import QColor, QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The size every shell pin measures at (`test_page_geometry_pins.py`).
WINDOW_SIZE = (1163, 900)

#: The band the deleted window sheet used to paint (`QStackedWidget{padding:5px 10px}`): a point inside the stack's
#: own contents margin is painted by the stack's `autoFillBackground` fill, i.e. by the surface this file is about.
GUTTER_POINT = QPoint(2, 2)

#: A point at the window's own corner - the backdrop `MainWindow.paintEvent` fills.
CORNER_POINT = QPoint(1, 1)

#: Two full round trips: the owner's switch is not one-way, and a hook that only works on the first flip is the bug.
THEME_SEQUENCE = ("light", "dark", "light", "dark")

#: The dimmed roles whose ink a user reads; the plates are checked through the same helper.
DISABLED_INK_ROLES = ("Text", "WindowText", "ButtonText")


def _settle(app: QApplication, rounds: int = 4) -> None:
    for _ in range(rounds):
        app.processEvents()


@pytest.fixture
def shell():
    """The real window, built with `dark` in force; the look in force is restored afterwards.

    The theme manager is a process-wide singleton: a test that leaves the paper look in force changes every later
    file's pixels (and the border filter's `light` branch), so the previous look is put back in teardown.
    """
    from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    app = QApplication.instance() or QApplication([])
    manager = ThemeManager.get_instance()
    previous = manager.get_current_theme()
    toolkit_boot.ensure()
    i18n.configure_i18n("en")
    UiScale.get_instance().set_factor(1.0)
    toolkit_theme.install(app, "dark")
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(*WINDOW_SIZE)
    window.show()
    _settle(app, 8)
    yield app, window, shell
    manager.set_theme(previous, app, await_ripples=False)
    window.close()


def _backdrop_token() -> QColor:
    """The colour the theme in force says the WINDOW BODY is - never a literal this file could freeze.

    The shell frames the pages with `dialog.background` (the original's `#centralwidget`, #1f232a in the dark look),
    not with `surface.page`: the pages are `#16191d` and the window edge one step lighter, which is what the owner's
    2.4.x screenshot shows (2026-12-09).
    """
    from src.ui.theme import toolkit_theme

    colour = toolkit_theme.token_color("dialog.background") or toolkit_theme.token_color("surface.page")
    assert colour is not None, "the installed palette has neither `dialog.background` nor `surface.page`"
    return colour


def _switch(app: QApplication, theme: str) -> None:
    from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager

    ThemeManager.get_instance().set_theme(theme, app, await_ripples=False)
    _settle(app)


def _grab_colour(window: QMainWindow, widget, point_in_widget: QPoint) -> str:
    """The painted pixel at a point of `widget`, offscreen - the band/corner as the painter leaves it."""
    target = widget.mapTo(window, point_in_widget)
    image = window.grab().toImage()
    x = min(max(target.x(), 0), image.width() - 1)
    y = min(max(target.y(), 0), image.height() - 1)
    return image.pixelColor(x, y).name()


def test_the_gutter_and_the_backdrop_follow_a_live_switch_without_a_resize(shell):
    """Two full round trips, asserted on the resolved palette AND on the painted band."""
    app, window, shell_obj = shell
    stack = shell_obj.stackedWidget
    plate = shell_obj.page_plate
    sizes = (window.size(), stack.size(), plate.size())
    tokens: dict[str, str] = {}

    for theme in THEME_SEQUENCE:
        _switch(app, theme)
        from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager

        from src.ui.theme import toolkit_theme

        assert ThemeManager.get_instance().get_current_theme() == theme
        token = _backdrop_token()
        tokens[theme] = token.name()
        for name, palette in (("window backdrop", window.palette()), ("page gutter", stack.palette())):
            actual = palette.color(QPalette.ColorRole.Window).name()
            assert actual == token.name(), (
                f"after switching to {theme!r} the {name} palette is {actual}, but the window body is "
                f"{token.name()} - the previous look's palette copy outlived the switch")
        assert window._backdrop_colour.name() == token.name(), (  # noqa: SLF001 - the value paintEvent fills with
            "MainWindow.paintEvent would fill the window with the previous theme's colour")
        assert (window.size(), stack.size(), plate.size()) == sizes, (
            "a surface was restated by a resize (or the switch changed the geometry), not by the theme hook")
        # The pixels, not only the palette: the stack's own inset band and the window corner both show the body.
        assert _grab_colour(window, stack, GUTTER_POINT) == token.name(), (
            f"the gutter band painted the old theme after switching to {theme!r}")
        assert _grab_colour(window, window, CORNER_POINT) == token.name(), (
            f"the window corner painted the old theme after switching to {theme!r}")
        # The shared page plate is the third shell surface: its inside follows `surface.page` and its rounded
        # corner still reveals the body, on every flip.
        page_colour = toolkit_theme.token_color("surface.page").name().lower()
        assert plate.background_token() == "surface.page", "the page plate lost its token on a switch"
        assert _grab_colour(window, plate, QPoint(20, 20)) == page_colour, (
            f"the page plate painted the previous look's page inside after switching to {theme!r}")
        assert _grab_colour(window, plate, QPoint(0, 0)) == token.name(), (
            f"the page plate's corner stopped showing the body after switching to {theme!r}")

    assert tokens["light"] != tokens["dark"], "the two looks resolve `surface.page` to one colour - nothing to pin"


def test_the_disabled_palette_group_follows_the_switch(shell):
    """Rank 9: an "off" control must read as off in both looks, on every palette the shell owns."""
    app, window, shell_obj = shell
    stack = shell_obj.stackedWidget
    page = stack.currentWidget()
    # A label parented to the window resolves its palette through the shell's palettes - the ink a disabled control
    # actually gets, not just the dictionary this file also reads.
    probe_label = QLabel("disabled probe", window)

    for theme in THEME_SEQUENCE:
        _switch(app, theme)
        from src.ui.theme import toolkit_theme

        expected = toolkit_theme.disabled_roles(theme)
        palettes = {
            "application": app.palette(),
            "window": window.palette(),
            "page gutter": stack.palette(),
            "a widget under the shell": page.palette(),
            "a label parented to the window": probe_label.palette(),
        }
        for owner, palette in palettes.items():
            for role in DISABLED_INK_ROLES:
                actual = palette.color(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role)).name()
                assert actual == QColor(expected[role]).name(), (
                    f"{owner}: disabled {role} is {actual} in the {theme!r} look, expected {expected[role]} - "
                    "the toolkit's setColor(role, colour) rewrote the Disabled group with the enabled ink")
        enabled_ink = app.palette().color(QPalette.ColorRole.Text).name()
        disabled_ink = app.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text).name()
        assert enabled_ink != disabled_ink, f"in the {theme!r} look disabled text is full-strength ink"

    assert (QColor(toolkit_theme.disabled_roles("light")["Text"]).name()
            != QColor(toolkit_theme.disabled_roles("dark")["Text"]).name()), (
        "both looks state the same disabled ink - the group cannot be following the theme")


def test_the_border_sweep_runs_once_per_switch_and_never_for_a_polish(shell):
    """Rank 8: the sweep is the theme change's work; a repolish must not redo it (or reapply a stamped button)."""
    app, window, shell_obj = shell
    from sli_ui_toolkit.ui.widgets.buttons import Button

    from src.ui.theme import toolkit_theme

    filter_ = getattr(app, "_rve_border_filter", None)  # noqa: SLF001 - the one app-wide filter `install` owns
    assert filter_ is not None, "toolkit_theme.install() no longer installs the border filter"

    applied: list = []
    original = filter_.apply

    def counting(widget):
        applied.append(widget)
        return original(widget)

    filter_.apply = counting  # type: ignore[method-assign] - a Python-level spy on the instance
    try:
        sweep_before = getattr(filter_, "_sweep", 0)
        _switch(app, "light")
        assert applied, "the sweep did not reach any button - the light hairline is not restated"
        button = next(b for b in shell_obj.stackedWidget.findChildren(Button))

        applied.clear()
        for target in (button, window, shell_obj.stackedWidget, shell_obj.stackedWidget.currentWidget()):
            app.sendEvent(target, QEvent(QEvent.Type.Polish))
        assert applied == [], (
            "an unrelated QEvent.Polish re-ran the border work for widgets the sweep had already stated")

        assert filter_._sweep == sweep_before + 1, (  # noqa: SLF001 - the stamp every Button is compared against
            "the theme change must sweep the tree exactly once, and a polish must not re-run it")
        assert button.property(filter_.STAMP_PROPERTY) == filter_._sweep, (
            "a Button the sweep visited is not stamped - the polish path cannot tell it is already stated")

        # The polish branch still has one job: a control built AFTER the sweep was never visited by it.
        late = Button(parent=shell_obj.stackedWidget.currentWidget(), variant="surface", size=(40, 24), text="late")
        late.show()
        _settle(app)
        assert applied == [late], "a button built after the sweep was not picked up by its own polish"
        hairline = toolkit_theme.token_color("button.dialog.default.border")
        assert hairline is not None
        assert late.borderColor() is not None and late.borderColor().name() == hairline.name(), (
            "a button built after the sweep did not get the light look's hairline")
    finally:
        filter_.apply = original
