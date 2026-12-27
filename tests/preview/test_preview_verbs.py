"""One predicate for the pane's verbs: the seven sites, the `(verb, state)` table, and C7.

The wave's specification is the site table in `REPORT.md` (the plan said "six sites"; the measured tree has seven - the
bar's buttons and its per-button keyboard routes are two paths, and the control channel answers both through the
controller and through Qt's hit test). These tests pin that table, then pin the one predicate every row delegates to:
`src/preview/verbs.can_run`.

Red-before: on `edbcf67e` a press of Space (or `,`/`.` or an arrow) on a queue item whose job has written nothing
(`output_missing`) emitted its command although the bar's own button was disabled - the catalog `QShortcut` and the
overflow menu emitted unconditionally. C7 is the transport row of the state matrix.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "REPORT.md"
ANCHOR = "<!-- wave-w3.5-sites -->"

#: The seven sites the tree answers a preview verb from, in the table's own words. The column pin below ties this list to
#: `REPORT.md`; the parity tests later in this module tie the same list to behaviour.
SITES = (
    "`actions.py` catalog predicates (the bar's buttons)",
    "`controls.py set_state` (widget disables)",
    "`timeline.py set_state` (the scrubber)",
    "catalog shortcuts (`_build_shortcuts`, first loop)",
    "pane shortcuts (`_build_shortcuts`, second loop)",
    "overflow menu (`_show_overflow_menu` / `_make_menu_handler`)",
    "control channel (`capture_server.py`): `mode:` and `click:`",
)

#: The table's columns: what, which verbs, what it read before this wave, what it asks now.
SITE_TABLE_COLUMNS = 4


def _site_table() -> tuple[list[str], list[list[str]]]:
    """The header and body of the table `REPORT.md` marks with `ANCHOR`."""
    text = REPORT.read_text(encoding="utf-8")
    assert ANCHOR in text, "the W3.5 site table lost its anchor"
    after = text.split(ANCHOR, 1)[1]
    rows: list[list[str]] = []
    for line in after.splitlines():
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        rows.append(cells)
    assert rows, "the W3.5 site table is empty"
    return rows[0], rows[2:]          # skip the `|---|---|` rule


def test_the_site_table_pins_its_columns_and_every_site():
    """The next reader must see what "six sites" means in this tree without reading the code.

    Four columns, one row per site, and the site column states the seven measured sites - a column added to the table
    (or a site dropped from it) fails here before it can quietly become the new specification.
    """
    header, body = _site_table()
    assert len(header) == SITE_TABLE_COLUMNS, f"the site table has {len(header)} columns: {header}"
    for row in body:
        assert len(row) == SITE_TABLE_COLUMNS, f"a site row has {len(row)} cells: {row}"
    sites = tuple(row[0] for row in body)
    assert sites == SITES, f"the measured site list moved:\n{sites}"
    assert "output_missing" in REPORT.read_text(encoding="utf-8"), (
        "the table must name the state C7 is about, or the wave's first row is unreadable")


# -- C7: the unprocessed queue item, pressed from the keyboard -------------------------------------

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt                                    # noqa: E402
from PySide6.QtGui import QKeySequence                           # noqa: E402
from PySide6.QtTest import QTest                                 # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget              # noqa: E402

from src.preview.widgets.actions import ACTIONS, actions_for, enabled_for  # noqa: E402
from src.preview.widgets.controls import PreviewControls                 # noqa: E402
from src.preview.state import (                                  # noqa: E402
    PreviewBackendKind,
    PreviewCommand,
    PreviewPhase,
    PreviewState,
)
from src.preview.widgets.timeline import PreviewTimeline                 # noqa: E402
from src.preview.verbs import (                                  # noqa: E402
    PICTURE_VERBS,
    TRANSPORT_VERBS,
    WINDOW_VERBS,
    can_run,
    verdict,
)

PANE = (520, 320)
SITE_VERBS = TRANSPORT_VERBS | PICTURE_VERBS | WINDOW_VERBS


def _app():
    return QApplication.instance() or QApplication([])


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
    yield widget
    widget.deleteLater()
    _app().processEvents()


def _state(**fields) -> PreviewState:
    return PreviewState(**fields)


def _output_missing() -> PreviewState:
    """A queue item whose job has written nothing, while its render runs: the C7 state."""
    return PreviewState(phase=PreviewPhase.READY, backend=PreviewBackendKind.QUEUE_FILE, duration=10.0,
                        produced=0.0, playhead=0.0, played=0.0, fps=24.0, picture=True)


#: The matrix the predicate answers: one representative state per fact the sites read. `SOURCE_PREVIEW` is the idle
#: queue item whose own file is playable; `OUTPUT_MISSING` is the same item while a render runs (C7).
MATRIX = {
    "empty": PreviewState(),
    "no-duration": PreviewState(phase=PreviewPhase.READY),
    "ready": PreviewState(phase=PreviewPhase.READY, duration=20.563, produced=20.563, playhead=4.171, played=4.171,
                          fps=24.0, picture=True),
    "playing": PreviewState(phase=PreviewPhase.PLAYING, duration=20.563, produced=20.563, playhead=6.0, fps=24.0,
                            picture=True),
    "buffering": PreviewState(phase=PreviewPhase.BUFFERING, backend=PreviewBackendKind.LIVE_TAIL, duration=20.563,
                              produced=10.0, playhead=10.0, fps=24.0, picture=True),
    "output-missing": _output_missing(),
    "source-preview": PreviewState(phase=PreviewPhase.READY, backend=PreviewBackendKind.QUEUE_FILE, duration=10.0,
                                   produced=0.0, playhead=0.0, fps=24.0, picture=True, source_preview=True),
    "closed": PreviewState(phase=PreviewPhase.CLOSED, duration=20.563, produced=20.563),
}


def _emitted(controls):
    seen: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: seen.append((command, value)))
    return seen


def _press(pane, key, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.keyClick(pane, key, modifier)
    _app().processEvents()


# -- the (verb, state) table -----------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(MATRIX))
def test_the_verb_state_table(name):
    """Every verb a site answers, against every state fact the sites read. This table is the wave's contract."""
    state = MATRIX[name]
    expected_transport = name in {"ready", "playing", "buffering", "source-preview"}
    expected_picture = name in {"no-duration", "ready", "playing", "buffering", "output-missing", "source-preview"}
    expected_window = name != "closed"
    for verb in PreviewCommand:
        if verb in (PreviewCommand.COMPARE_DOWN, PreviewCommand.COMPARE_UP):
            continue                     # the pane's LMB gesture: no widget and no shortcut site answers it
        assert verb in SITE_VERBS, f"{verb} is a command no site answers and the predicate has no rule for"
        got = can_run(verb, state)
        if verb in TRANSPORT_VERBS:
            assert got is expected_transport, f"{name}: {verb.value} -> {verdict(verb, state)}"
        elif verb in PICTURE_VERBS:
            assert got is expected_picture, f"{name}: {verb.value} -> {verdict(verb, state)}"
        else:
            assert verb in WINDOW_VERBS
            assert got is expected_window, f"{name}: {verb.value} -> {verdict(verb, state)}"


def test_an_unknown_verb_is_refused_with_a_reason():
    answer = verdict("not_a_command", MATRIX["ready"])
    assert answer.allowed is False and answer.code == "unknown-verb"


def test_the_closed_pane_refuses_every_site_verb():
    """`CLOSED` refused every catalog command before the wave; the predicate keeps that, window verb included."""
    for verb in SITE_VERBS:
        assert can_run(verb, MATRIX["closed"]) is False


# -- the seven sites, against the predicate --------------------------------------------------------

def test_the_catalog_buttons_answer_the_predicate(controls):
    """Site 1 and 2: the bar's `enabled_for` and the enabled state `set_state` writes are one answer.

    Two specs (`step_back`, `step_forward`) are keyboard-only since 2026-12-09 - the transport row kept one control -
    so their `enabled_for` answer is pinned but there is no widget to read. The set is named, so a control that loses
    its button silently fails here.
    """
    keyboard_only = {spec.id for spec in ACTIONS if controls.button(spec.id) is None}
    assert keyboard_only == {"step_back", "step_forward"}, f"the keyboard-only catalog set moved: {keyboard_only}"
    for name, state in MATRIX.items():
        controls.set_state(state)
        for spec in ACTIONS:
            assert enabled_for(spec, state) is can_run(spec.command, state, spec.value), f"{name}: {spec.id}"
            button = controls.button(spec.id)
            if button is None:
                continue
            assert button.isEnabled() is can_run(spec.command, state, spec.value), f"{name}: {spec.id} widget"


def test_the_scrubber_answers_the_predicate(qapp):
    """Site 3: the scrubber's own `setEnabled`, not a fourth spelling of `has_picture`/`output_missing`."""
    timeline = PreviewTimeline()
    for name, state in MATRIX.items():
        timeline.set_state(state)
        assert timeline.isEnabled() is can_run(PreviewCommand.SEEK_TO, state), name


def test_every_catalog_shortcut_answers_the_predicate(controls, pane):
    """Site 4: `Space`, `,`/`.` and the digits emit only what the button they mirror would allow."""
    routed = [spec for spec in ACTIONS if spec.shortcut]
    assert routed, "the catalog lost its keyboard routes"
    seen = _emitted(controls)
    for name, state in MATRIX.items():
        controls.set_state(state)
        pane.setFocus(Qt.FocusReason.OtherFocusReason)
        _app().processEvents()
        for spec in routed:
            seen.clear()
            sequence = QKeySequence(spec.shortcut)
            combination = sequence[0]
            _press(pane, combination.key(), combination.keyboardModifiers())
            expected = [(spec.command, spec.value)] if can_run(spec.command, state, spec.value) else []
            assert seen == expected, f"{name}: {spec.shortcut!r} -> {seen}"


def test_the_pane_transport_keys_answer_the_predicate(controls, pane):
    """Site 5: the arrow/Home/End seeks, `=` and `F11` ask the same predicate as their catalog controls."""
    keys = (
        (Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier, PreviewCommand.SEEK_TO),
        (Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier, PreviewCommand.SEEK_TO),
        (Qt.Key.Key_Home, Qt.KeyboardModifier.NoModifier, PreviewCommand.SEEK_TO),
        (Qt.Key.Key_End, Qt.KeyboardModifier.NoModifier, PreviewCommand.SEEK_TO),
        (Qt.Key.Key_Equal, Qt.KeyboardModifier.NoModifier, PreviewCommand.ZOOM_IN),
        (Qt.Key.Key_F11, Qt.KeyboardModifier.NoModifier, PreviewCommand.TOGGLE_FULLSCREEN),
    )
    seen = _emitted(controls)
    for name, state in MATRIX.items():
        controls.set_state(state)
        pane.setFocus(Qt.FocusReason.OtherFocusReason)
        _app().processEvents()
        for key, modifier, verb in keys:
            seen.clear()
            _press(pane, key, modifier)
            expected = [verb] if can_run(verb, state) else []
            assert [command for command, _value in seen] == expected, f"{name}: {Qt.Key(key).name} -> {seen}"


def test_the_overflow_menu_answers_the_predicate(controls):
    """Site 6: a menu entry is the button's callback, so it must refuse exactly where the button refuses."""
    seen = _emitted(controls)
    for name, state in MATRIX.items():
        controls.set_state(state)
        for spec in actions_for("top"):
            seen.clear()
            controls._make_menu_handler(spec)()          # noqa: SLF001 - the callback the popup installs
            expected = [(spec.command, spec.value)] if can_run(spec.command, state, spec.value) else []
            assert seen == expected, f"{name}: menu {spec.id} -> {seen}"


def test_a_disabled_preview_button_ignores_the_pointer(controls):
    """The control channel's `click:<preview_id>` row: Qt will not deliver a press to a disabled widget."""
    controls.set_state(_output_missing())
    seen = _emitted(controls)
    QTest.mouseClick(controls.button("play"), Qt.MouseButton.LeftButton)
    _app().processEvents()
    assert seen == [], "a disabled play button accepted a click"


class _ModeController:
    """The controller surface `preview_mode_report` reads: `state()` and `dispatch`."""

    def __init__(self, state: PreviewState) -> None:
        self._state = state
        self.calls: list[tuple[object, object]] = []

    def state(self) -> PreviewState:
        return self._state

    def dispatch(self, command, value=None) -> None:
        self.calls.append((command, value))
        self._state = self._state.with_(mode=str(value))


def test_the_control_channel_mode_verb_answers_the_predicate():
    """Site 7: `mode:` used to dispatch straight to the controller; it asks `can_run` before changing the view."""
    from src.ui.capture import capture_server

    for name, state in MATRIX.items():
        controller = _ModeController(state)
        window = SimpleNamespace(processTab=SimpleNamespace(_preview_controller=controller))
        report = capture_server.preview_mode_report(window, "sbs")
        if can_run(PreviewCommand.SET_MODE, state, "sbs"):
            assert controller.calls == [(PreviewCommand.SET_MODE, "sbs")], name
            assert report["error"] is None and report["refused"] is False, name
            assert report["mode"] == "sbs", name
        else:
            assert controller.calls == [], f"{name}: the channel changed a view the bar refuses"
            assert report["refused"] is True and report["error"], name


# -- C7 itself -------------------------------------------------------------------------------------

@pytest.mark.parametrize("key,modifier", [
    (Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_Comma, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_Period, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_End, Qt.KeyboardModifier.NoModifier),
])
def test_an_unprocessed_queue_item_answers_no_transport_key(controls, pane, key, modifier):
    """C7: the bar's button is disabled, so the keyboard must not start the same verb.

    `output_missing` is a state the buttons did not know: the play button was force-disabled in `set_state`, but the
    catalog's `Space` route and the pane's arrows emitted anyway. One predicate makes the shortcut and the button agree.
    """
    controls.set_state(_output_missing())
    assert controls.button("play").isEnabled() is False, "the bar already refuses the transport"
    pane.setFocus(Qt.FocusReason.OtherFocusReason)
    _app().processEvents()
    seen = _emitted(controls)
    QTest.keyClick(pane, key, modifier)
    _app().processEvents()
    assert seen == [], f"the keyboard started a verb the bar refuses: {seen}"
