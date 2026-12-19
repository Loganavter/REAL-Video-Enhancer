"""The preview's keyboard contract: what a viewer's hands expect on the picture.

The user's words (2026-12-04): "пробел это пауза, влево - назад, вправо - вперёд, точка - на кадр вперёд", and the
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
    # The picture has not ticked between the two key presses: the second step composes on the still-open target
    # (4.171 - 1 = 3.171, then 3.171 + 1 = 4.171), so Left-then-Right returns to where it started.
    assert [value for _command, value in seen] == [pytest.approx(3.171), pytest.approx(4.171)]
    assert all(command is PreviewCommand.SEEK_TO for command, _value in seen)


def test_shift_arrows_jump_ten_seconds_and_stay_inside_the_clip(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    _press(pane, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    values = [value for _command, value in seen]
    assert values[0] == pytest.approx(0.0), "a 10 s jump back from 4.171 must clamp at the start, not go negative"
    # The second Shift+Right steps from the target the first press asked for (the clamped start), not from the
    # still-painted 4.171 s frame.
    assert values[1] == pytest.approx(10.0)


def test_holding_an_arrow_walks_the_target_while_the_picture_catches_up(controls, pane):
    """Owner: «скролл стрелками очень туго идет» - every auto-repeat must advance the ask, not repeat the same one.

    With the state frozen at the painted frame (4.171 s), five Right presses in a row ask for 5.171, 6.171 ... 9.171
    instead of minting five superseding presses for 5.171. Once the picture lands on the last ask, the next Right
    starts from there again.
    """
    seen = _emitted(controls)
    for _ in range(5):
        _press(pane, Qt.Key.Key_Right)
    assert [round(value, 3) for _command, value in seen] == [5.171, 6.171, 7.171, 8.171, 9.171]
    controls.set_state(READY.with_(playhead=9.171, played=9.171))
    seen.clear()
    _press(pane, Qt.Key.Key_Right)
    assert [round(value, 3) for _command, value in seen] == [10.171]


def test_repeated_right_at_the_clip_end_asks_once_until_the_picture_lands(controls, pane):
    """Holding Right against the end does not mint a fresh superseding ticket per auto-repeat for the same moment."""
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=20.0, playhead=19.5,
                                    played=19.5, fps=24.0, has_pair=True))
    seen = _emitted(controls)
    for _ in range(4):
        _press(pane, Qt.Key.Key_Right)
    assert seen == [(PreviewCommand.SEEK_TO, pytest.approx(20.0))]


def test_comma_and_period_step_one_frame(controls, pane):
    seen = _emitted(controls)
    _press(pane, Qt.Key.Key_Comma)
    _press(pane, Qt.Key.Key_Period)
    assert seen == [(PreviewCommand.STEP_BACK, None), (PreviewCommand.STEP_FORWARD, None)]


def test_comma_typed_with_shift_on_a_russian_layout_steps_back(controls, pane):
    """Owner: «а он точно на запятую реагирует? На точку вроде отзывается».

    On the Russian layout the comma is Shift + the period key (text `,`, key may still read Key_Period/Key_Comma with
    ShiftModifier). The pane's `QShortcut(",")` does not match that chord, so the KeyPress reaches the pane and the
    layout-proof fallback must map by character, not by key code + bare modifiers.
    """
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QKeyEvent

    seen = _emitted(controls)
    for key in (Qt.Key.Key_Period, Qt.Key.Key_Comma):
        event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.ShiftModifier, ",")
        QCoreApplication.sendEvent(pane, event)
        assert event.isAccepted(), (key, "comma with Shift was not consumed")
    assert seen == [(PreviewCommand.STEP_BACK, None), (PreviewCommand.STEP_BACK, None)]


def test_a_held_russian_comma_keeps_its_direction_when_shift_is_released_mid_hold():
    """user, 2026-12-19: on the Russian layout comma is Shift + the period key; releasing one key out of sync during
    the hold delivered a period KeyPress for the SAME native key and fired STEP_FORWARD, cancelling the STEP_BACK.
    A held physical key may repeat its starting direction but never reverse; a release ends the gesture."""
    import types

    from src.preview.timeline import FrameStepGuard

    def native_event(vk, scan):
        return types.SimpleNamespace(nativeVirtualKey=lambda: vk, nativeScanCode=lambda: scan)

    guard = FrameStepGuard()
    oem2 = native_event(191, 53)          # VK_OEM_2 / scan 0x35: period unshifted, comma with Shift (RU)
    oem_period = native_event(190, 52)    # VK_OEM_PERIOD (US period key)
    assert guard.allow(oem2, -1) is True, "Shift+period starts a STEP_BACK"
    assert guard.allow(oem2, -1) is True, "auto-repeat while Shift is held keeps stepping back"
    assert guard.allow(oem2, +1) is False, "Shift released mid-hold turns the same key into '.', must not cancel"
    assert guard.allow(oem2, +1) is False, "the guard keeps suppressing opposite repeats until the key is released"
    guard.release(oem2)
    assert guard.allow(oem2, +1) is True, "after a release the same key as '.' is a fresh, deliberate step forward"
    assert guard.allow(oem_period, +1) is True, "another physical key is independent"
    synthetic = types.SimpleNamespace(nativeVirtualKey=lambda: 0, nativeScanCode=lambda: 0)
    assert guard.allow(synthetic, -1) is True and guard.allow(synthetic, +1) is True, (
        "synthetic events without native identity are not tracked")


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
