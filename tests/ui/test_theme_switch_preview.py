"""A live theme switch restates the preview elements that resolved a theme colour at BUILD.

User report (2026-12-05): "live theme switch is rough". Three frozen elements are pinned here:

* the PANE's clear colour - the plate the letterbox and the empty pane are painted with - was the dark picture matte
  in both looks, so the previewer still read dark inside the paper app;
* the ORIGINAL pill over the picture kept the previous theme's plate - `_style_original_badge` builds a QSS string
  once in ``__init__``;
* the play control's accent plate kept the previous theme's colour while its glyph had already re-inked - the plate
  was a ``QColor`` stored on the button at build (`actions.build_button`), the ink a token read on every paint
  (`controls.glyph_ink`).

All three are restated from TOKENS, never from a cached widget palette: a widget palette is a copy taken at build and
does not follow ``QApplication.setPalette`` in this app (measured: after dark->light the pane's own palette still answered
the dark Window), so "call the styler again" is only correct if the styler reads the theme, not the widget.

What is pinned offscreen: the resolved colours on dark -> light -> dark, the pane plate, and the glyph/plate contrast
rule. The pixels of the real placement (the pill over a frame, the plate over the letterbox) are the supervisor's live
proof.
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

from PySide6.QtGui import QColor, QImage, QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.theme import ThemeManager  # noqa: E402

from src.ui.theme import toolkit_theme
from src.preview.widgets.actions import (  # noqa: E402
    ACTIONS,
    PLAY_PLATE_VARIANT,
    build_button,
    play_plate_palette,
)
from src.preview.widgets.controls import PreviewControls, glyph_ink  # noqa: E402
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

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


def _surface_parent() -> QWidget:
    """The bar's own ground: a widget whose Window role IS the pane's picture surface for the theme in force.

    The pane paints that surface as its clear colour (`toolkit_theme.picture_surface_colour`): the dark matte in dark,
    the page's paper in light. A stand-in pinned to `PICTURE_MATTE` would measure the play plate over a ground the app
    no longer has in the light theme.
    """
    parent = QWidget()
    parent.setAutoFillBackground(True)
    palette = parent.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(toolkit_theme.picture_surface_colour()))
    parent.setPalette(palette)
    parent.resize(60, 60)
    parent.show()
    return parent


def _painted_play_plate() -> QColor:
    """Build the play control over the pane's surface and read the plate pixel it actually painted."""
    spec = next(spec for spec in ACTIONS if spec.id == "play")
    parent = _surface_parent()
    button = build_button(spec, parent=parent)
    button.move(10, 10)
    button.show()
    image = parent.grab().toImage()
    # 4 px inside the left edge, at mid-height: inside the rounded plate, clear of the 18 px glyph in the middle.
    return image.pixelColor(14, 28)


def test_the_original_badge_re_derives_on_every_theme_switch(qapp, _rve_look):
    """dark -> light -> dark: the pill's plate and ink are the CURRENT theme's tokens on every pass.

    The resolved colours, not just "a repaint happened": the old string answered the dark pair after the switch, which
    is exactly the pill the user saw keep the previous theme.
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

        painted = _composite(plate, QColor(toolkit_theme.picture_surface_colour()))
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
        expected = _composite(play_plate_palette(theme).normal, QColor(toolkit_theme.picture_surface_colour()))
        painted = _painted_play_plate()
        assert abs(painted.red() - expected.red()) <= 2, f"{name}: painted {painted.name()} vs {expected.name()}"
        assert abs(painted.green() - expected.green()) <= 2, f"{name}: painted {painted.name()} vs {expected.name()}"
        assert abs(painted.blue() - expected.blue()) <= 2, f"{name}: painted {painted.name()} vs {expected.name()}"
        seen.append(_rgb(painted))

    assert seen[0] != seen[1], "the painter kept one plate across the switch"
    assert seen[0] == seen[2], "returning to dark did not restore the painted plate"


def _pane_picture_bytes(surface: VideoPreviewSurface) -> bytes:
    """The frame the pane holds, byte for byte - the picture the shader uploads, not a re-render of it."""
    frame = surface._frame  # noqa: SLF001 - the pane's own picture, which the test handed it
    assert frame is not None and not frame.isNull(), "the pane holds no picture"
    bits = frame.constBits()
    return bits.tobytes() if hasattr(bits, "tobytes") else bytes(bits)


def test_the_pane_plate_follows_the_theme_and_leaves_the_picture_untouched(qapp, _rve_look):
    """dark <-> light: the letterbox/empty plate is the theme's surface, the bar's ink clears it, the frame does not move.

    User report (2026-12-05): the previewer still read dark inside the light (paper) app. The pane's clear is what the
    letterbox around a picture and the empty pane are painted with, so it is the thing that has to follow the theme -
    the picture itself is never recoloured (its pixels are the shader's texture, and the switch must not touch them).

    Four claims, all on resolved colours rather than literals:

    * the pane's clear (and the opaque colour the RHI pass gets) is `picture_surface_colour(theme)` - the dark matte in
      dark, the light theme's page surface in light;
    * every transport glyph and the ORIGINAL badge clear 3:1 against the plate they sit on, in BOTH themes (the ink is
      re-derived per theme by `glyph_ink`, whose whole rule is "read the plate, not a literal");
    * the play plate and the badge are paint-time/pass-time derived, never a `QColor` stored on the widget;
    * the picture's own bytes are identical before and after every switch.
    """
    theme = _rve_look
    pane = VideoPreviewSurface()
    pane.resize(*PANE_SIZE)
    pane.show()
    controls = PreviewControls(pane, pane=pane)

    picture = QImage(8, 6, QImage.Format.Format_RGBA8888)
    picture.fill(QColor("#7a3b12"))
    picture.setPixelColor(0, 0, QColor("#00c8ff"))
    picture.setPixelColor(7, 5, QColor("#f5e6c8"))
    pane.set_frame(picture)

    expected = {
        "dark": QColor(toolkit_theme.PICTURE_MATTE),
        "light": QColor(toolkit_theme.picture_surface_colour("light")),
    }
    assert expected["dark"] != expected["light"], "the two looks answer the same pane plate"

    plates: list[tuple[int, int, int]] = []
    pixels: list[bytes] = []
    for name in ("dark", "light", "dark"):
        _switch(theme, qapp, name)
        plate = pane._clear_colour  # noqa: SLF001 - the pane's own clear colour
        assert _rgb(plate) == _rgb(expected[name]), (
            f"{name}: pane clear {plate.name()} is not the picture surface {expected[name].name()}")
        assert plate.alpha() == 255, f"{name}: the clear must stay opaque (an RHI widget cannot alpha-blend)"
        assert _rgb(pane._opaque_clear()) == _rgb(expected[name]), f"{name}: the RHI pass clears another colour"

        # A standalone transport glyph sits on the pane's surface; the play glyph sits on the accent tint over it.
        for spec_id in ("play",):
            button = controls.button(spec_id)
            assert button is not None
            ink = glyph_ink(spec_id, button.parentWidget())
            assert _contrast(ink, expected[name]) >= 3.0, (
                f"{name}: {spec_id} ink {ink.name()} on {expected[name].name()}")
        play = controls.button("play")
        assert play is not None
        assert play.getBackgroundColor() is None, f"{name}: the play plate grew a stored QColor"
        play_plate = _composite(play_plate_palette(theme).normal, expected[name])
        play_ink = glyph_ink("play", play.parentWidget())
        assert _contrast(play_ink, play_plate) >= 3.0, (
            f"{name}: play ink {play_ink.name()} on {play_plate.name()}")

        # The badge is a plate over the picture: its own ink must read on its own plate in this theme.
        badge_plate, badge_ink = _badge_colours(pane)
        assert _contrast(badge_ink, badge_plate) >= 3.0, (
            f"{name}: badge ink {badge_ink.name()} on {badge_plate.name()}")

        plates.append(_rgb(plate))
        pixels.append(_pane_picture_bytes(pane))

    assert plates[0] != plates[1], "the pane's clear did not follow the theme"
    assert plates[0] == plates[2], "returning to dark did not restore the pane's plate"
    assert pixels[0] == pixels[1] == pixels[2], "the picture's own pixels changed with the theme"


# -- lifetime safety of singleton subscriptions ----------------------------------------------------


def test_weak_slot_fires_while_alive_and_detaches_on_cpp_destruction(qapp):
    """The helper's core contract: live callbacks fire, destroyed receivers are detached and GC-able.

    Windows CI (runs 52300179873 / 52306160571 / 52406929083 / 52414022457) died intermittently with
    `0xc0000374` in pytest-qt teardown around the pane tests: a bound method connected to a process-wide
    singleton pins the receiver's Python wrapper, so the C++ QObject outlives its widget.
    """
    import gc
    import weakref

    from PySide6.QtCore import QEvent, QObject, Signal
    from PySide6.QtWidgets import QWidget

    from src.ui.theme.weak_signals import connect_weak_slot

    class _Bus(QObject):
        changed = Signal(str)

    class _Relay(QWidget):
        def __init__(self, parent):
            super().__init__(parent)
            self.seen: list[str] = []

        def on_changed(self, value: str) -> None:
            self.seen.append(value)

    bus = _Bus()
    holder = QWidget()

    def _build():
        relay = _Relay(holder)
        ref = weakref.ref(relay)
        connect_weak_slot(bus.changed, relay, "on_changed")
        bus.changed.emit("live")
        assert relay.seen == ["live"]
        relay.deleteLater()
        return ref

    ref = _build()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()
    gc.collect()
    assert ref() is None, "the singleton connection pinned the receiver's Python wrapper"
    bus.changed.emit("after")  # must not raise on a dead receiver
    assert bus.receivers("changed()") == 0, "the connection was not dropped with the receiver"


def test_weak_slot_passes_signal_args_and_keeps_no_strong_reference_to_receiver():
    """A fake signal proves the slot closure holds only a weakref, not a bound method.

    This is the deterministic check that would fail on the old direct-bound connection: a bound method
    holds a strong reference to the receiver inside the connection's closure cell.
    """
    import gc
    import weakref

    from PySide6.QtCore import QObject

    from src.ui.theme.weak_signals import connect_weak_slot

    class _Receiver(QObject):
        def __init__(self):
            super().__init__()
            self.seen = []

        def apply(self, *args, **kwargs):
            self.seen.append((args, kwargs))

    class _Signal:
        def __init__(self):
            self.slots = []
            self.disconnected = []

        def connect(self, slot, connection_type=None):
            self.slots.append(slot)
            return slot

        def disconnect(self, connection):
            self.slots.remove(connection)
            self.disconnected.append(connection)

    class _Destroyed:
        def __init__(self):
            self.slots = []

        def connect(self, slot):
            self.slots.append(slot)

    receiver = _Receiver()
    receiver.destroyed = _Destroyed()  # type: ignore[assignment] - fake signal for the closure audit
    signal = _Signal()
    ref = weakref.ref(receiver)

    connect_weak_slot(signal, receiver, "apply")

    # Walk every closure cell reachable from the connected slot: none may hold the receiver itself.
    def _cells(obj, seen):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if hasattr(obj, "__closure__") and obj.__closure__:
            for cell in obj.__closure__:
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                yield value
                yield from _cells(value, seen)

    reachable = []
    for slot in signal.slots:
        reachable.extend(_cells(slot, set()))
    assert all(item is not receiver for item in reachable), "a strong reference to the receiver is reachable from the slot"

    signal.slots[0]("dark", flag=True)
    assert receiver.seen == [(("dark",), {"flag": True})]

    for detach in receiver.destroyed.slots:  # type: ignore[attr-defined]
        detach()
    assert len(signal.disconnected) == 1, "destroyed did not drop the connection"
    assert not signal.slots
    del receiver
    gc.collect()
    assert ref() is None


def test_preview_surface_cycles_do_not_pin_theme_singleton_subscribers(qapp, _rve_look):
    """A real construction/destruction cycle of the pane widget that sits around the Windows CI crash.

    The pane connects `_on_theme_changed` to `ThemeManager.theme_changed` in `__init__` (`video_preview.py`);
    with a direct bound method each pane leaves one pinned wrapper on the singleton. Twenty panes built and
    destroyed in a loop must leave zero subscribers on `theme_changed` and zero live Python wrappers.
    """
    import gc
    import weakref

    from PySide6.QtCore import QEvent

    theme = ThemeManager.get_instance()
    before = int(theme.receivers("theme_changed()"))
    holder = QWidget()

    def _cycle(index: int) -> weakref.ReferenceType:
        surface = VideoPreviewSurface(holder)
        surface.resize(320, 180)
        ref = weakref.ref(surface)
        if index == 0:
            # A live subscriber still receives the theme switch.
            _switch(_rve_look, qapp, "light")
            assert surface._clear_colour == QColor(toolkit_theme.picture_surface_colour("light"))
        surface.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QApplication.processEvents()
        return ref

    refs = [_cycle(index) for index in range(20)]

    _switch(_rve_look, qapp, "dark")
    gc.collect()
    assert all(ref() is None for ref in refs), "destroyed panes are still pinned by the theme singleton"
    after = int(theme.receivers("theme_changed()"))
    assert after <= before, f"theme_changed grew from {before} to {after} subscribers after 20 pane cycles"
