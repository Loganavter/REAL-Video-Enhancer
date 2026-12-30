"""Wave 3 keyboard islands: the queue rows, the preview transport row and the scrubber.

Everything here is driven through real Qt key events (`QTest.keyClick` for activation, `QCoreApplication.sendEvent`
for the accepted/ignored verdict) on real app widgets, offscreen. The live focus ring and the preview chords need a
window and are left to the supervisor (`LIVE-PROOF WANTED:` in DONE.md).

Red-before, 2026-12-04: the queue edge-yield and the transport focus tests below were run with the change reverted
(table's old `keyPressEvent`, `NoFocus` bar buttons); they failed there and pass on the fixed tree.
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

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.theme import ThemeManager  # noqa: E402
from sli_ui_toolkit.ui.widgets.buttons.layers.focus import FocusLayer  # noqa: E402
from qt_test_helpers import nav_cleanup_layers, nav_layers  # noqa: E402

from src.preview.widgets.actions import ACTIONS  # noqa: E402
from src.preview.widgets.controls import PreviewControls  # noqa: E402
from src.preview.state import PreviewCommand, PreviewPhase, PreviewState  # noqa: E402
from src.preview.widgets.timeline import TRACK_STEPS  # noqa: E402
from src.ui.widgets.queue_table import RenderQueueTable  # noqa: E402


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _toolkit_palette():
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT

    theme = ThemeManager.get_instance()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(FLUENT_LIGHT, FLUENT_DARK)
    yield theme
    theme._light_palette, theme._dark_palette = previous


def _settle(rounds: int = 6) -> None:
    for _ in range(rounds):
        QCoreApplication.processEvents()


def _key(widget, key: int, modifiers=Qt.KeyboardModifier.NoModifier) -> QKeyEvent:
    """Send a key through the whole widget chain and return the event with its final accept verdict."""
    event = QKeyEvent(QEvent.Type.KeyPress, key, modifiers)
    QCoreApplication.sendEvent(widget, event)
    return event


# -- Render Queue: rows are the leaves -------------------------------------------------------------


@pytest.fixture()
def table(qapp):
    widget = RenderQueueTable(selection_mode="extended")
    widget.set_rows([f"D:/videos/clip-{i}.mkv" for i in range(5)])
    widget.resize(500, 320)
    widget.show()
    _settle()
    yield widget
    widget.close()


def test_rows_walk_with_the_focus_and_shift_extends(table):
    """Down/Up move the FOCUS from the row that received the key, not the table's private cursor."""
    rows = table.body().rows()
    assert len(rows) == 5
    rows[0].setFocus()
    assert QApplication.focusWidget() is rows[0]

    QTest.keyClick(rows[0], Qt.Key.Key_Down)
    assert QApplication.focusWidget() is rows[1]
    assert table.currentRow() == 1
    assert table.selectedRows() == [1]

    QTest.keyClick(rows[1], Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert QApplication.focusWidget() is rows[2]
    assert table.selectedRows() == [1, 2], "Shift did not extend from the anchored row"


def test_the_queue_yields_up_at_the_first_row_and_down_at_the_last(table):
    """An edge arrow is IGNORED all the way out, so a nesting section can route it (red-before: table ate it)."""
    rows = table.body().rows()
    rows[0].setFocus()
    up = _key(rows[0], Qt.Key.Key_Up)
    assert not up.isAccepted(), "Up at the first row was consumed; the section above cannot receive it"
    assert QApplication.focusWidget() is rows[0]

    rows[-1].setFocus()
    down = _key(rows[-1], Qt.Key.Key_Down)
    assert not down.isAccepted(), "Down at the last row was consumed; the section below cannot receive it"
    assert QApplication.focusWidget() is rows[-1]


def test_home_end_and_page_keys_move_the_focus_too(table):
    rows = table.body().rows()
    rows[0].setFocus()
    QTest.keyClick(rows[0], Qt.Key.Key_End)
    assert QApplication.focusWidget() is rows[-1]
    QTest.keyClick(rows[-1], Qt.Key.Key_Home)
    assert QApplication.focusWidget() is rows[0]
    QTest.keyClick(rows[0], Qt.Key.Key_PageDown)
    assert QApplication.focusWidget() is rows[-1], "PageDown did not move by a visible page"


def test_enter_and_space_activate_the_focused_row(table):
    rows = table.body().rows()
    rows[2].setFocus()
    QTest.keyClick(rows[2], Qt.Key.Key_Return)
    assert table.selectedRows() == [2]
    rows[3].setFocus()
    QTest.keyClick(rows[3], Qt.Key.Key_Space)
    assert table.selectedRows() == [3]


def test_escape_clears_a_selection_but_yields_when_there_is_none(table):
    rows = table.body().rows()
    rows[1].setFocus()
    QTest.keyClick(rows[1], Qt.Key.Key_Return)
    assert table.selectedRows() == [1]
    esc = _key(rows[1], Qt.Key.Key_Escape)
    assert esc.isAccepted()
    assert table.selectedRows() == []

    rows[1].setFocus()
    leave = _key(rows[1], Qt.Key.Key_Escape)
    assert not leave.isAccepted(), "Escape with no selection must leave the region (red-before: table ate it)"


def test_ctrl_a_still_selects_everything_from_a_focused_row(table):
    row = table.body().rows()[0]
    row.setFocus()
    QTest.keyClick(row, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert table.selectedRows() == list(range(5))


# -- Preview transport: focusable buttons walked as one row ---------------------------------------


@pytest.fixture()
def controls(qapp):
    pane = QWidget()
    pane.resize(820, 600)
    pane.show()
    widget = PreviewControls(pane, pane=pane)
    widget.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=10.0,
                                  playhead=4.0, source_frames=480, frames_done=120,
                                  output_frames=480, fps=24.0, has_pair=True))
    _app().processEvents()
    from sli_ui_toolkit.managers import NavigationManager
    from src.ui.navigation.page_navigation import region as nav_region
    from sli_ui_toolkit.managers import NavigationControl

    manager = NavigationManager.get_instance()
    before = nav_layers(manager)

    def bar_rows():
        return [widget.bar_navigation_controls()]

    def scrubber_rows():
        return [[NavigationControl(widget.timeline)]] if widget.timeline.isVisible() else []

    manager.declare_surface(pane, [
        nav_region("preview-bar", bar_rows, edges={"up": "yield", "down": "yield"}),
        nav_region("preview-scrubber", scrubber_rows, edges={"up": "yield", "down": "yield"}),
    ], kind="base")
    _app().processEvents()
    try:
        yield widget
    finally:
        nav_cleanup_layers(manager, before)
        widget.close()
        pane.close()


def test_every_bar_button_has_the_documented_focus_policy_and_the_toolkit_ring(controls):
    """NoFocus made the bar unreachable (red-before); StrongFocus + Button's FocusLayer is the whole recipe."""
    ids = [spec.id for spec in ACTIONS]
    for spec_id in ids:
        button = controls.button(spec_id)
        if button is None:
            continue          # catalogued with no control on the bar (the frame-step pair, removed 2026-12-09)
        assert button.focusPolicy() & Qt.FocusPolicy.StrongFocus, f"{spec_id} is still NoFocus"
        assert any(isinstance(layer, FocusLayer) for layer in button._painter.layers), spec_id


def test_left_right_and_home_end_walk_the_bar_in_visual_order(controls):
    chain = controls.focus_chain()
    assert len(chain) >= 7
    chain[0].setFocus()
    QTest.keyClick(chain[0], Qt.Key.Key_Right)
    assert QApplication.focusWidget() is chain[1]
    QTest.keyClick(chain[1], Qt.Key.Key_End)
    assert QApplication.focusWidget() is chain[-1]
    QTest.keyClick(chain[-1], Qt.Key.Key_Left)
    assert QApplication.focusWidget() is chain[-2]
    QTest.keyClick(chain[-2], Qt.Key.Key_Home)
    assert QApplication.focusWidget() is chain[0]


def test_enter_and_space_activate_a_focused_transport_button(controls):
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    play = controls.button("play")
    play.setFocus()
    QTest.keyClick(play, Qt.Key.Key_Space)
    assert len(emitted) == 1, f"Space on the focused play button emitted {emitted!r}; expected exactly one command"


def test_up_down_are_not_stolen_by_the_bar(controls):
    """Up/Down are the navigation section's keys; the row only owns the horizontal walk."""
    button = controls.button("play")
    up = _key(button, Qt.Key.Key_Up)
    assert not up.isAccepted()
    down = _key(button, Qt.Key.Key_Down)
    assert not down.isAccepted()


def test_the_pane_keeps_space_and_arrows_when_it_has_focus(controls):
    """The shortcuts are WidgetShortcut on the picture: a focusable button must not change that contract."""
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    controls._pane.setFocus()
    QTest.keyClick(controls._pane, Qt.Key.Key_Space)
    assert emitted, "the picture lost its Space chord"


# -- Scrubber: focused transport keys, then Enter for the explicit value edit -----------------------


def test_the_scrubber_states_its_keys_in_its_description(controls):
    """(2026-12-08) the keys are stated for a screen reader only.

    The strip used to carry a hover bubble with the same sentences; it covered the picture on every pass of the
    pointer, so it was removed and the removal is pinned here. The description names the transport map (Space,
    Left/Right, comma/period, Home/End) and the edit gate (Enter/arrows/Esc).
    """
    assert controls.timeline.toolTip() == "", (
        f"the scrubber shows a hover bubble again: {controls.timeline.toolTip()!r}")
    description = controls.timeline.accessibleDescription().lower()
    for phrase in ("space", "left/right", "one second", "shift", "one frame", "home", "end"):
        assert phrase in description, f"the scrubber description lost {phrase!r}: {description!r}"
    assert "enter" in description and "edit" in description
    assert "esc" in description


def test_the_focused_scrubber_owns_space_arrows_frames_and_ends(controls):
    """Real key presses on the focused timeline emit the same commands as the pane's own shortcuts."""
    timeline = controls.timeline
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    assert timeline.isEnabled()
    timeline.setFocus()

    QTest.keyClick(timeline, Qt.Key.Key_Space)
    QTest.keyClick(timeline, Qt.Key.Key_Right)
    QTest.keyClick(timeline, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClick(timeline, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClick(timeline, Qt.Key.Key_Comma)
    QTest.keyClick(timeline, Qt.Key.Key_Period)
    QTest.keyClick(timeline, Qt.Key.Key_Home)
    QTest.keyClick(timeline, Qt.Key.Key_End)
    _settle()

    # The fixture's state stands at 4.0 s of 20.0 s; every relative seek reads that playhead (no state tick between).
    assert emitted == [
        (PreviewCommand.PLAY_PAUSE, None),
        (PreviewCommand.SEEK_TO, pytest.approx(5.0)),
        (PreviewCommand.SEEK_TO, pytest.approx(0.0)),
        # Shift+Right composes on the pending target the Shift+Left asked for (0.0 + 10.0), not on the frozen 4.0 s
        # picture. The full state has not ticked between these synthetic key presses.
        (PreviewCommand.SEEK_TO, pytest.approx(10.0)),
        (PreviewCommand.STEP_BACK, None),
        (PreviewCommand.STEP_FORWARD, None),
        (PreviewCommand.SEEK_TO, pytest.approx(0.0)),
        (PreviewCommand.SEEK_TO, pytest.approx(20.0)),
    ]
    assert timeline.is_editing() is False


def test_the_scrubber_steps_by_the_character_the_layout_produced(controls):
    """A comma typed as Shift + the period key (Russian layout: text `,`) must still step back, not forward or die."""
    timeline = controls.timeline
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    timeline.setFocus()
    cases = (
        (Qt.Key.Key_Period, Qt.KeyboardModifier.ShiftModifier, ","),   # RU comma on the period key
        (Qt.Key.Key_Comma, Qt.KeyboardModifier.ShiftModifier, ","),    # RU comma on the comma key
        (Qt.Key.Key_Period, Qt.KeyboardModifier.NoModifier, "."),      # plain period
        (Qt.Key.Key_Comma, Qt.KeyboardModifier.NoModifier, ","),       # plain comma
        (Qt.Key.Key_Comma, Qt.KeyboardModifier.ShiftModifier, "<"),    # US Shift+Comma is not a frame step
    )
    accepted: list[bool] = []
    for key, mods, text in cases:
        event = QKeyEvent(QEvent.Type.KeyPress, key, mods, text)
        QCoreApplication.sendEvent(timeline, event)
        accepted.append(event.isAccepted())
    assert emitted == [
        (PreviewCommand.STEP_BACK, None),
        (PreviewCommand.STEP_BACK, None),
        (PreviewCommand.STEP_FORWARD, None),
        (PreviewCommand.STEP_BACK, None),
    ]
    assert accepted == [True, True, True, True, False]


def test_the_scrubber_yields_up_down_and_claims_bare_space_from_shortcuts(controls):
    timeline = controls.timeline
    timeline.setFocus()
    assert not _key(timeline, Qt.Key.Key_Up).isAccepted(), "Up belongs to the column walk"
    assert not _key(timeline, Qt.Key.Key_Down).isAccepted(), "Down belongs to the column walk"
    assert _key(timeline, Qt.Key.Key_Right).isAccepted(), "the timeline owns idle Right (seek)"

    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    claimed = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    assert timeline.event(claimed) is True and claimed.isAccepted(), "bare Space was left to a host QShortcut"
    modified = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
    timeline.event(modified)
    assert not modified.isAccepted(), "modified Space must stay available to host shortcuts"


def test_the_scrubber_edit_mode_arrows_seek_and_esc_seeks_back(controls):
    """Enter edits the track value; every arrow step asks the host, and Esc restores BOTH thumb and picture."""
    timeline = controls.timeline
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    timeline.setFocus()

    before = int(timeline.value())
    QTest.keyClick(timeline, Qt.Key.Key_Return)
    assert timeline.is_editing()
    QTest.keyClick(timeline, Qt.Key.Key_Left)
    assert int(timeline.value()) < before, "arrows must step the value inside edit mode"
    moved = int(timeline.value())
    assert emitted and emitted[-1][0] is PreviewCommand.SEEK_TO, "an edit arrow moved the thumb without asking"
    assert emitted[-1][1] == pytest.approx(moved / TRACK_STEPS * 20.0)

    # A state tick during the edit must not yank the thumb off the value the viewer is steering.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=10.0, playhead=4.0,
                                    source_frames=480, frames_done=120, output_frames=480, fps=24.0, has_pair=True))
    assert int(timeline.value()) == moved, "a state pass overwrote the value under edit mode"

    QTest.keyClick(timeline, Qt.Key.Key_Escape)
    assert not timeline.is_editing()
    assert int(timeline.value()) == before, "Esc must revert the captured value"
    assert emitted[-1] == (PreviewCommand.SEEK_TO, pytest.approx(4.0)), (
        "Esc moved the thumb back but never asked the host for the captured moment")
