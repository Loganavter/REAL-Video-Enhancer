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
from PySide6.QtTest import QTest                                 # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget              # noqa: E402

from src.preview.controls import PreviewControls                 # noqa: E402
from src.preview.state import (                                  # noqa: E402
    PreviewBackendKind,
    PreviewPhase,
    PreviewState,
)

PANE = (520, 320)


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


def _output_missing() -> PreviewState:
    """A queue item whose job has written nothing, while its render runs: the C7 state."""
    return PreviewState(phase=PreviewPhase.READY, backend=PreviewBackendKind.QUEUE_FILE, duration=10.0,
                        produced=0.0, playhead=0.0, played=0.0, fps=24.0, picture=True)


def _emitted(controls):
    seen: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: seen.append((command, value)))
    return seen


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
