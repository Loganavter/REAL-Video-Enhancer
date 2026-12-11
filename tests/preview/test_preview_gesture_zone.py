"""The pane's gesture zone is the PICTURE's drawn rect, not the pane and not its control bars.

Measured 2026-12-08: a press on the transport plate (the row's padding, the time readout) propagated bar -> overlay ->
pane, where the `single` LMB path armed `_left_press` without consulting `_over_picture`; the first move then turned
that arm into a pan with the hand cursor. The same path did it on the letterbox beside a fitted picture. What is pinned
here:

* a press outside the drawn picture (the letterbox, the empty pane) arms no drag, moves nothing and never takes the
  hand cursor;
* a press ON the picture still arms the drag and still takes the hand - the fix must not remove the gesture;
* a press on the transport bar stays on the bar: the pane never sees it.

Everything is offscreen geometry plus real `QMouseEvent`s; the cursor shape is a widget property and is checked
directly. The pixels and the actual cursor over a live window are the supervisor's live proof.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

# The app's optional runtime imports, stubbed only when the interpreter lacks them (same pattern as
# `test_preview_controls.py`): `ProcessTab` is the page the controls lane wires and it imports `src.Util`.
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

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.preview.controls import PreviewControls  # noqa: E402
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

PANE_SIZE = (800, 600)
FRAME_SIZE = (1600, 900)
#: A 16:9 frame fitted in an 800x600 pane is drawn 800x450, y = 75..525: (400, 580) is the bottom letterbox, and
#: (400, 300) is the picture's middle.
LETTERBOX = QPointF(400.0, 580.0)
PICTURE = QPointF(400.0, 300.0)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _rve_look(qapp):
    """The bars read the app's theme tokens; a bare ThemeManager carries the toolkit's FLUENT ones."""
    from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager

    from src.ui.theme import toolkit_theme

    theme = ThemeManager.get_instance()
    previous_theme = theme.get_current_theme()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    toolkit_theme.register_variants()
    yield theme
    theme._light_palette, theme._dark_palette = previous
    if previous_theme:
        theme.set_theme(previous_theme, qapp, await_ripples=False)


def _picture(width: int = FRAME_SIZE[0], height: int = FRAME_SIZE[1], colour: str = "#204060") -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


@pytest.fixture()
def surface():
    _app()
    widget = VideoPreviewSurface()
    widget.resize(*PANE_SIZE)
    widget.set_frame(_picture())
    return widget


def _send(widget, kind, point: QPointF, *, button=Qt.MouseButton.NoButton,
          buttons=Qt.MouseButton.NoButton) -> QMouseEvent:
    event = QMouseEvent(kind, QPointF(point), QPointF(point), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)
    return event


def test_the_letterbox_is_not_a_drag_surface_and_the_picture_still_is(surface):
    """A press outside the drawn picture arms no pan and never takes the hand; the same press on the picture still
    pans. Red before the fix: the `single` LMB path armed `_left_press` without `_over_picture`, so the move below
    turned into a pan (ClosedHandCursor) over the letterbox."""
    assert surface._over_picture(PICTURE), "the fixture point must be on the picture"
    assert not surface._over_picture(LETTERBOX), "and the fixture must sit on the letterbox"

    # The empty band: no arm, no move, no hand.
    surface.set_view_mode("single")
    _send(surface, QEvent.Type.MouseButtonPress, LETTERBOX, button=Qt.MouseButton.LeftButton,
          buttons=Qt.MouseButton.LeftButton)
    assert surface._left_press is None, "the letterbox is not a drag surface"
    _send(surface, QEvent.Type.MouseMove, QPointF(460.0, 580.0), buttons=Qt.MouseButton.LeftButton)
    assert surface._panning is False, "a move from the empty band must not start a pan"
    assert surface.cursor().shape() != Qt.CursorShape.ClosedHandCursor, "and must not claim the hand"
    assert surface._pan == [0.0, 0.0], f"the picture did not move: {surface._pan}"
    _send(surface, QEvent.Type.MouseButtonRelease, QPointF(460.0, 580.0), button=Qt.MouseButton.LeftButton)

    # The picture: the gesture is unchanged.
    _send(surface, QEvent.Type.MouseButtonPress, PICTURE, button=Qt.MouseButton.LeftButton,
          buttons=Qt.MouseButton.LeftButton)
    assert surface._left_press is not None, "a press on the picture still arms the pan"
    _send(surface, QEvent.Type.MouseMove, QPointF(440.0, 320.0), buttons=Qt.MouseButton.LeftButton)
    assert surface._panning is True, "and a drag over it still pans"
    assert surface.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    _send(surface, QEvent.Type.MouseButtonRelease, QPointF(440.0, 320.0), button=Qt.MouseButton.LeftButton)
    assert surface._panning is False


def test_a_press_on_the_transport_plate_never_reaches_the_pane(qapp):
    """The bar owns its presses. Red before the fix: a press on the transport plate arrived at the pane (the overlay
    did not consume it), which armed the compare/drag path outside the picture."""
    surface = VideoPreviewSurface()
    surface.resize(621, 721)
    surface.set_frame(_picture())
    controls = PreviewControls(surface, pane=surface)
    surface.show()
    controls.show()
    qapp.processEvents()

    seen: list[tuple[float, float]] = []
    original = surface.mousePressEvent

    def record(event):
        seen.append(tuple(event.position().toTuple()))
        return original(event)

    surface.mousePressEvent = record            # type: ignore[method-assign]
    bar_point = QPoint(4, controls.bottom_bar.height() // 2)      # the plate's own padding, not a button
    QTest.mousePress(controls.bottom_bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, bar_point)
    try:
        assert seen == [], f"the transport plate's press reached the pane at {seen}"
        assert surface._left_press is None, "and armed no drag"
        assert surface._showing_original is False, "and no compare hold"
        assert surface._panning is False
        assert surface.cursor().shape() != Qt.CursorShape.ClosedHandCursor
    finally:
        QTest.mouseRelease(controls.bottom_bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, bar_point)
        surface.close()
