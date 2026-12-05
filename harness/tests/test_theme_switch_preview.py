"""A live theme switch restates the two preview elements that resolved a theme colour at BUILD.

Owner report (2026-12-05): "live theme switch is rough". Two frozen elements are pinned here:

* the ORIGINAL pill over the picture kept the previous theme's plate - `_style_original_badge` builds a QSS string
  once in ``__init__``;
* the play control's accent plate kept the previous theme's colour while its glyph had already re-inked - the plate
  was a ``QColor`` stored on the button at build (`actions.build_button`), the ink a token read on every paint
  (`controls.glyph_ink`).

Both are restated from TOKENS, never from a cached widget palette: a widget palette is a copy taken at build and does
not follow ``QApplication.setPalette`` in this app (measured: after dark->light the pane's own palette still answered
the dark Window), so "call the styler again" is only correct if the styler reads the theme, not the widget.

What is pinned offscreen: the resolved colours on dark -> light -> dark and the glyph/plate contrast rule. The pixels
of the real placement (the pill over a frame, the plate over the matte) are the supervisor's live proof.
"""

from __future__ import annotations

import re
import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

# The app's optional runtime imports, stubbed only when the interpreter lacks them (the same pattern as
# `test_preview_controls.py`): `ProcessTab` is the page this lane wires, and it imports `src.Util`.
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module
if "resources_rc" not in sys.modules:
    # A test tree has no compiled resource blob; the icons resolve to null QIcons and the widgets still build.
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtGui import QColor, QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager  # noqa: E402

from src.ui import toolkit_theme  # noqa: E402
from src.ui.preview.actions import (  # noqa: E402
    ACTIONS,
    PLAY_PLATE_VARIANT,
    build_button,
    play_plate_palette,
)
from src.ui.preview.controls import PreviewControls, glyph_ink  # noqa: E402
from src.ui.widgets.video_preview import VideoPreviewSurface  # noqa: E402

PANE_SIZE = (621, 721)
#: The play plate's tint: the toolkit's "surface" custom background (`variants._derive_tint_bordered`, 0.18 normal).
PLAY_TINT = 0.18

_BACK = re.compile(r"background: rgba\((\d+), (\d+), (\d+), (\d+)\)")
_INK = re.compile(r"color: rgba\((\d+), (\d+), (\d+), (\d+)\)")


@pytest.fixture(autouse=True)
def _rve_look(qapp):
    """The app registers ITS palettes at start-up; a bare ThemeManager carries the toolkit's FLUENT ones.

    The RVE look is what names `dialog.background` / `dialog.text` / `accent`, i.e. the tokens both fixes read, so the
    suite has to install it exactly as `toolkit_theme.install` does before the widgets are built.
    """
    theme = ThemeManager.get_instance()
    previous_theme = theme.get_current_theme()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    toolkit_theme.register_variants()
    yield theme
    theme._light_palette, theme._dark_palette = previous
    if previous_theme:
        theme.set_theme(previous_theme, qapp, await_ripples=False)


def _switch(theme: ThemeManager, app: QApplication, name: str) -> None:
    theme.set_theme(name, app, await_ripples=False)


def _badge_colours(surface: VideoPreviewSurface) -> tuple[QColor, QColor]:
    """The badge's plate and ink as its QSS string states them (the string IS the resolved colour)."""
    sheet = surface._original_badge.styleSheet()  # noqa: SLF001 - the badge is this widget's own child
    back = _BACK.search(sheet)
    ink = _INK.search(sheet)
    assert back is not None and ink is not None, f"the badge carries no plate/ink pair: {sheet!r}"
    return (QColor(int(back[1]), int(back[2]), int(back[3])),
            QColor(int(ink[1]), int(ink[2]), int(ink[3])))


def _rgb(colour: QColor) -> tuple[int, int, int]:
    return colour.red(), colour.green(), colour.blue()


def _composite(tint: QColor, base: QColor) -> QColor:
    """What a translucent tint paints over `base` - the same model `controls.glyph_ink` uses for the play plate."""
    alpha = tint.alphaF()
    return QColor(
        round(alpha * tint.red() + (1.0 - alpha) * base.red()),
        round(alpha * tint.green() + (1.0 - alpha) * base.green()),
        round(alpha * tint.blue() + (1.0 - alpha) * base.blue()),
    )


def _contrast(ink: QColor, plate: QColor) -> float:
    def linear(channel: int) -> float:
        value = channel / 255.0
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    def luminance(colour: QColor) -> float:
        return (0.2126 * linear(colour.red()) + 0.7152 * linear(colour.green())
                + 0.0722 * linear(colour.blue()))

    first, second = luminance(ink), luminance(plate)
    lighter, darker = max(first, second), min(first, second)
    return (lighter + 0.05) / (darker + 0.05)


def _matte_parent() -> QWidget:
    """The bar's own ground: a widget whose Window role IS the picture matte, as in the pane's letterbox."""
    parent = QWidget()
    parent.setAutoFillBackground(True)
    palette = parent.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(toolkit_theme.PICTURE_MATTE))
    parent.setPalette(palette)
    parent.resize(60, 60)
    parent.show()
    return parent


def _painted_play_plate() -> QColor:
    """Build the play control over the matte and read the plate pixel it actually painted."""
    spec = next(spec for spec in ACTIONS if spec.id == "play")
    parent = _matte_parent()
    button = build_button(spec, parent=parent)
    button.move(10, 10)
    button.show()
    image = parent.grab().toImage()
    # 4 px inside the left edge, at mid-height: inside the rounded plate, clear of the 18 px glyph in the middle.
    return image.pixelColor(14, 28)


def test_the_original_badge_re_derives_on_every_theme_switch(qapp, _rve_look):
    """dark -> light -> dark: the pill's plate and ink are the CURRENT theme's tokens on every pass.

    The resolved colours, not just "a repaint happened": the old string answered the dark pair after the switch, which
    is exactly the pill the owner saw keep the previous theme.
    """
    theme = _rve_look
    surface = VideoPreviewSurface()
    surface.resize(400, 300)
    surface.show()

    seen: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    for name in ("dark", "light", "dark"):
        _switch(theme, qapp, name)
        plate, ink = _badge_colours(surface)
        expected_plate = toolkit_theme.token_color("dialog.background")
        expected_ink = toolkit_theme.token_color("dialog.text")
        assert expected_plate is not None and expected_ink is not None
        assert _rgb(plate) == _rgb(expected_plate), f"{name}: badge plate {plate.name()} is not dialog.background"
        assert _rgb(ink) == _rgb(expected_ink), f"{name}: badge ink {ink.name()} is not dialog.text"
        # The badge is a plate over a picture: the ink must stay readable on it (the alpha values are the old ones).
        assert _contrast(ink, plate) >= 4.5, f"{name}: badge ink {ink.name()} on {plate.name()}"
        seen.append((_rgb(plate), _rgb(ink)))

    assert seen[0] != seen[1], "dark and light resolve the same badge plate"
    assert seen[0] == seen[2], "returning to dark did not restore the first pair"


def test_the_play_plate_is_read_at_paint_time_not_stored(qapp, _rve_look):
    """The real PreviewControls play button: a paint-time variant, no `QColor` frozen at build.

    The plate is resolved from the accent token by the toolkit's variant hook on every paint, so the glyph ink
    (`glyph_ink`, already paint-time) and the plate can never come from two different themes.
    """
    theme = _rve_look
    pane = QWidget()
    pane.resize(*PANE_SIZE)
    pane.show()
    controls = PreviewControls(pane, pane=pane)
    button = controls.button("play")
    assert button is not None
    assert button.property("variant") == PLAY_PLATE_VARIANT
    assert button.getBackgroundColor() is None, "the plate must not be a QColor stored on the button"

    seen: list[tuple[int, int, int]] = []
    for name in ("dark", "light", "dark"):
        _switch(theme, qapp, name)
        accent = QColor(theme.get_color("accent"))
        plate = play_plate_palette(theme).normal
        # The tint is the accent token itself (RGB preserved, alpha scaled) - the token the old code froze into a QColor.
        assert _rgb(plate) == _rgb(accent), f"{name}: play plate {plate.name()} is not the accent {accent.name()}"
        # 0.18 scaled onto the alpha channel; the toolkit truncates, so the exact byte may be one below `round`.
        assert abs(plate.alpha() - PLAY_TINT * 255) <= 1

        painted = _composite(plate, QColor(toolkit_theme.PICTURE_MATTE))
        ink = glyph_ink("play", button.parentWidget())
        assert ink == (QColor("#1b1d21") if painted.lightness() > 140 else QColor("#ffffff"))
        assert _contrast(ink, painted) >= 4.5, f"{name}: play ink {ink.name()} on {painted.name()}"
        # A stored QColor is exactly what would survive this assertion: the button is never asked to relearn a colour.
        assert button.getBackgroundColor() is None, f"{name}: the button grew a stored plate"
        seen.append(_rgb(plate))

    assert seen[0] != seen[1], "dark and light resolve the same accent"
    assert seen[0] == seen[2], "returning to dark did not restore the first plate"


def test_the_painted_play_plate_follows_the_token_on_each_pass(qapp, _rve_look):
    """The pixel the painter actually produces equals the accent tint over the matte - on dark, light, dark.

    This is the half a helper-only test cannot show: the variant hook is what the toolkit's paint pass asks, so a
    resolved palette and a painted plate that disagree would fail here.
    """
    theme = _rve_look
    seen: list[tuple[int, int, int]] = []
    for name in ("dark", "light", "dark"):
        _switch(theme, qapp, name)
        expected = _composite(play_plate_palette(theme).normal, QColor(toolkit_theme.PICTURE_MATTE))
        painted = _painted_play_plate()
        assert abs(painted.red() - expected.red()) <= 2, f"{name}: painted {painted.name()} vs {expected.name()}"
        assert abs(painted.green() - expected.green()) <= 2, f"{name}: painted {painted.name()} vs {expected.name()}"
        assert abs(painted.blue() - expected.blue()) <= 2, f"{name}: painted {painted.name()} vs {expected.name()}"
        seen.append(_rgb(painted))

    assert seen[0] != seen[1], "the painter kept one plate across the switch"
    assert seen[0] == seen[2], "returning to dark did not restore the painted plate"
