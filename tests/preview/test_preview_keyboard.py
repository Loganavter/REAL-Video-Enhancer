"""The preview's keyboard contract: what a viewer's hands expect on the picture.

The owner's words (2026-12-04): "пробел это пауза, влево - назад, вправо - вперёд, точка - на кадр вперёд", and the
comparison variants on their own keys. These are `WidgetShortcut` routes on the PANE, so they fire where the preview
holds the keyboard - never while a path field elsewhere does.

Red-before: the pane carried only the catalog's per-button routes (`Space` and the two frame steps), so an arrow did
nothing (or was swallowed by the row walk) and no digit switched the comparison.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from src.preview.controls import PreviewControls
from src.preview.state import PreviewCommand, PreviewPhase, PreviewState

PANE = (520, 320)
#: 4.171 s into a 20.563 s clip: every seek lands on a number the test can state, and a 10 s jump still fits.
READY = PreviewState(phase=PreviewPhase.READY, duration=20.563, produced=20.0, playhead=4.171, played=4.171,
                     fps=24.0, has_pair=True)


def _app():
    app = QApplication.instance() or QApplication([])
    return app


@pytest.fixture()
def pane():
    _app()
    widget = QWidget()
    widget.resize(*PANE)
    widget.show()
    yield widget
    widget.close()
    widget.deleteLater()
    _app().processEvents()


@pytest.fixture()
def controls(pane):
    widget = PreviewControls(pane, pane=pane)
    widget.set_state(READY)
    pane.setFocus(Qt.FocusReason.OtherFocusReason)
    _app().processEvents()
    yield widget
    widget.deleteLater()


def _press(pane, key, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.keyClick(pane, key, modifier)
    _app().processEvents()


def _emitted(controls):
    seen: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: seen.append((command, value)))
    return seen


def test_space_plays_and_pauses(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Space)
    assert seen == [(PreviewCommand.PLAY_PAUSE, None)]


def test_the_arrows_seek_one_second_through_the_clip(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Left)
    _press(pane, Qt.Key.Key_Right)
    assert [value for _command, value in seen] == [pytest.approx(3.171), pytest.approx(5.171)]
    assert all(command is PreviewCommand.SEEK_TO for command, _value in seen)


def test_shift_arrows_jump_ten_seconds_and_stay_inside_the_clip(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    _press(pane, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    values = [value for _command, value in seen]
    assert values[0] == pytest.approx(0.0), "a 10 s jump back from 4.171 must clamp at the start, not go negative"
    assert values[1] == pytest.approx(14.171)


def test_comma_and_period_step_one_frame(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Comma)
    _press(pane, Qt.Key.Key_Period)
    assert seen == [(PreviewCommand.STEP_BACK, None), (PreviewCommand.STEP_FORWARD, None)]


def test_home_and_end_go_to_the_ends(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Home)
    _press(pane, Qt.Key.Key_End)
    assert [value for _command, value in seen] == [pytest.approx(0.0), pytest.approx(20.563)]


def test_the_digits_pick_the_comparison(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_1)
    _press(pane, Qt.Key.Key_2)
    _press(pane, Qt.Key.Key_3)
    assert seen == [
        (PreviewCommand.SET_MODE, "single"),
        (PreviewCommand.SET_MODE, "sbs"),
        (PreviewCommand.SET_MODE, "split"),
    ]


def test_the_keys_do_not_fire_while_another_widget_has_the_keyboard(controls, pane):
    """Typing a path must not pause the picture: the routes are WidgetShortcut on the pane, not application-wide."""
    from PySide6.QtWidgets import QLineEdit

    field = QLineEdit(pane)
    field.show()
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    _app().processEvents()
    seen = _emitted(controls)
    _press(field, Qt.Key.Key_1)
    _press(field, Qt.Key.Key_Comma)
    assert seen == []


def test_the_zoom_keys(controls, pane):
    """+ / - step the zoom, 0 fits, 9 goes to 1:1, and "=" is the same key as "+" on a US layout."""
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Equal, Qt.KeyboardModifier.ShiftModifier)   # the "+" key on a US layout
    _press(pane, Qt.Key.Key_Minus)
    _press(pane, Qt.Key.Key_Equal)
    _press(pane, Qt.Key.Key_0)
    _press(pane, Qt.Key.Key_9)
    assert seen == [
        (PreviewCommand.ZOOM_IN, None),
        (PreviewCommand.ZOOM_OUT, None),
        (PreviewCommand.ZOOM_IN, None),
        (PreviewCommand.ZOOM_FIT, None),
        (PreviewCommand.ZOOM_ONE, None),
    ]


def test_f11_toggles_fullscreen(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_F11)
    assert seen == [(PreviewCommand.TOGGLE_FULLSCREEN, None)]


def test_the_pane_states_its_map_for_a_screen_reader(controls, pane):
    """The keys are a contract: README-like discovery must not depend on reading the code."""
    text = pane.accessibleDescription().lower()
    for phrase in ("space", "left/right", "one frame", "1, 2 and 3", "zoom", "f11"):
        assert phrase in text, f"the pane's description does not mention {phrase!r}: {text!r}"
