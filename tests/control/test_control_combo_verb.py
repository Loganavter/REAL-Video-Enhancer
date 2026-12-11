"""`combo:<name>[@open]` must split "the widget never opened the list" from "it opened and the card is invisible".

The report that sent this test in (2026-12-08): on the reporter's desktop a combobox darkened under the press and no
list ever appeared, on every control and in every way. Both causes look identical on screen, and the two existing
instruments cannot tell them apart - `state:<name>` reports the FIELD (the card is a separate widget the toolkit owns),
and a screenshot can only say "I see nothing". The answer therefore has to carry the card's own visibility, geometry,
what Qt hit-tests at the card's centre, and its stacking index.

Red-before: `capture_server.combo_overlay_answer` did not exist; the channel had no verb that could see the card.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from src.ui.capture import capture_server
from src.ui.theme import toolkit_boot
from src.ui.theme import toolkit_theme
from sli_ui_toolkit.widgets import ComboBox  # noqa: E402


@pytest.fixture()
def host(qapp):
    """A real top-level window holding one combo - the shape the live app has (`window()` is not the page)."""
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QWidget()
    window.setObjectName("probeWindow")
    window.resize(420, 320)
    combo = ComboBox(window)
    combo.setObjectName("probeCombo")
    combo.setGeometry(40, 40, 200, 33)
    combo.addItem("first", "first")
    combo.addItem("second", "second")
    combo.addItem("third", "third")
    window.show()
    QApplication.processEvents()
    yield window, combo
    window.close()


def test_a_read_only_ask_says_nobody_opened_it(host):
    window, _combo = host

    report = capture_server.combo_overlay_answer(window, "probeCombo")

    assert report["error"] is None
    assert report["count"] == 3
    assert report["expanded"] is False, "a read-only ask must not open the list"
    assert "read only" in report["opened_by"]


def test_the_open_form_shows_the_card_and_names_what_sits_on_top_of_it(host):
    window, _combo = host

    report = capture_server.combo_overlay_answer(window, "probeCombo@open")

    assert report["error"] is None
    assert report["expanded"] is True
    card = report["overlay"]
    assert card is not None, "the combo declares no overlay - nothing can be reported about the list"
    assert card["visible"] is True
    assert card["hidden"] is False
    assert card["visible_region_empty"] is False, "the card is fully clipped by an ancestor"
    assert card["inside_parent"] is True, "the card is placed outside its parent's rect"
    # The card must be the topmost sibling after `raise_()`, and it must be what Qt hit-tests at its own centre -
    # those two are the difference between "drawn" and "visible on screen".
    assert card["sibling_index"] == card["sibling_count"] - 1, card
    assert card["at_centre"] is not None and card["at_centre"]["visible"] is True, card


def test_a_name_that_is_not_a_combo_is_answered_not_crashed(host):
    window, _combo = host
    label = QWidget(window)
    label.setObjectName("notACombo")
    label.setGeometry(10, 200, 80, 20)
    label.show()

    report = capture_server.combo_overlay_answer(window, "notACombo@open")

    assert report["error"] == "not a combo (no showDropdown)"
    assert report["overlay"] is None


def test_an_unknown_name_says_so(host):
    window, _combo = host

    report = capture_server.combo_overlay_answer(window, "noSuchWidget")

    assert report["error"] == "widget not found"
