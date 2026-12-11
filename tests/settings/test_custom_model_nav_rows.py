"""The custom-model pair is ONE keyboard row while it is laid out as one line.

Owner report (2026-12-05), screenshot of the two "Select Model (...)" buttons side by side: *"разметка кривая на
клавиатуре, он почему-то считает, что они расположены столбцом, а не строкой"*. The pair lays out as one row at the
shipped width, but the arrow walk treated it as a column.

Measured 2026-12-05 on this clone (offscreen, real `ToolbarRowsSection` + `decorate_navigation`, the same two
declarations the shell reads): `TileDeck.nav_rows()` returns one element per focusable control, so
`AutoNavigationSection` makes each its own row - Right from the PyTorch button did nothing and Down moved to the NCNN
button. The page folds the pair into one row while `group_visual_rows` puts the buttons in one band (`_deck_nav_rows`);
when the narrow card stacks them, they stay two rows.

What this pins, at factor 1.0 and offscreen only:

* **one line is one row.** Right from the first model button lands on the second; Left returns;
* **the pair is one unit vertically.** Down from either button leaves the pair (to the scale field), Up leaves it (to
  the model combo) - never a step between the two;
* **the reflow is live.** Narrow (pair stacked) -> the two buttons are two rows and Down is the way between them;
  wide again -> one row and Right is. This is the "stale list after a reflow" case.

The live focus ring and the pair's look at 1.5/2.0 need a window (`LIVE-PROOF WANTED:` in DONE.md).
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

from PySide6.QtCore import QCoreApplication, QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

#: The root width the pair is ONE line at (card inner ~650 px, both captions plus the gutter fit), and a narrow one
#: where `_reflow_custom_model_row` stacks them. The 900 px page is the shape the settings column ships with.
WIDE = 900
NARROW = 470


def _toolkit(qapp) -> None:
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def _settle(qapp, rounds: int = 10) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _label(widget) -> str:
    return "" if widget is None else (widget.objectName() or type(widget).__name__)


def _focus():
    return QApplication.focusWidget()


def _register(manager, page, root, tag):
    """What the shell does: one section over the page provider, its nested islands decorated once."""
    from sli_ui_toolkit.managers import ToolbarRowsSection

    section = ToolbarRowsSection(page.nav_rows, tag=tag)
    page.decorate_navigation(section)
    manager.register(root, section)
    return section


@pytest.fixture
def page(qapp):
    """The real General page, shown, with its shell section registered and the upscale card OPEN."""
    from sli_ui_toolkit.managers import NavigationManager

    from src.ui.text import i18n
    from src.ui.pages.general_settings import GeneralSettingsPage

    _toolkit(qapp)
    manager = NavigationManager.get_instance()
    before = [owner for owner, _ in manager._sections]
    built = GeneralSettingsPage()
    root = built.build()
    i18n.install(root)
    root.resize(WIDE, 1200)
    root.show()
    _settle(qapp)
    built._section = _register(manager, built, root, tag="custom-model-pair")
    built._test_root = root
    built.pipelineDeck.open("upscale")
    _settle(qapp, 12)
    try:
        yield built
    finally:
        for owner, _ in list(manager._sections):
            if owner not in before:
                manager.unregister(owner)
        root.close()
        root.deleteLater()
        _settle(qapp)


def _pair(page):
    return page.selectPytorchCustomModel, page.selectNCNNCustomModel


def _band(page):
    """How many visual bands the pair's two buttons occupy right now (1 = side by side, 2 = stacked)."""
    from sli_ui_toolkit.ui.managers.nav_rows import group_visual_rows

    return len(group_visual_rows(list(_pair(page))))


def _press(widget, key: int, qapp, rounds: int = 6):
    from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

    widget.setFocus(focus_reason())
    _settle(qapp, 4)
    assert _focus() is widget, f"could not focus {_label(widget)}"
    QTest.keyClick(_focus(), key)
    _settle(qapp, rounds)
    return _focus()


def test_the_pair_is_one_line_at_the_shipped_width(page, qapp, pinned_face):
    first, second = _pair(page)
    assert _band(page) == 1, (
        f"the pair is stacked at {WIDE} px (first y={first.mapToGlobal(QPoint(0, 0)).y()}, "
        f"second y={second.mapToGlobal(QPoint(0, 0)).y()}) - the acceptance width is wrong, not the walk")
    assert first.mapToGlobal(QPoint(0, 0)).y() == second.mapToGlobal(QPoint(0, 0)).y()


def test_right_lands_on_the_second_button_and_left_returns(page, qapp, pinned_face):
    first, second = _pair(page)
    assert _press(first, Qt.Key.Key_Right, qapp) is second, (
        "Right from the first model button did not land on the second: the pair is still read as a column")
    assert _press(second, Qt.Key.Key_Left, qapp) is first, (
        "Left from the second model button did not return to the first")


def test_down_and_up_leave_the_pair_as_one_unit(page, qapp, pinned_face):
    first, second = _pair(page)
    below = _press(first, Qt.Key.Key_Down, qapp)
    assert below is not second and below is not first, (
        f"Down from the pair stayed inside it ({_label(below)}): a one-line pair is one row, not two")
    assert below is page.upscaleScaleSpinBox, f"Down left the pair for {_label(below)}, not the next row"

    above = _press(second, Qt.Key.Key_Up, qapp)
    assert above is not first and above is not second, (
        f"Up from the pair stayed inside it ({_label(above)}): a one-line pair is one row, not two")
    assert above is page.upscaleModelComboBox, f"Up left the pair for {_label(above)}, not the row above"


def test_the_reflow_restates_the_rows_in_both_directions(page, qapp, pinned_face):
    """Narrow stacks the pair (two rows) and wide folds it again - the section reads its provider live."""
    first, second = _pair(page)
    root = page._test_root

    root.resize(NARROW, 1200)
    _settle(qapp, 12)
    assert _band(page) == 2, "the narrow card did not stack the pair; the reflow case is not being exercised"
    assert _press(first, Qt.Key.Key_Down, qapp) is second, (
        "with the pair stacked, Down must step between the two buttons")

    root.resize(WIDE, 1200)
    _settle(qapp, 12)
    assert _band(page) == 1, "the pair did not return to one line after the wide resize"
    assert _press(first, Qt.Key.Key_Right, qapp) is second, (
        "after narrow -> wide the walk still used the old stacked rows (a stale row list)")
    assert _press(first, Qt.Key.Key_Down, qapp) is page.upscaleScaleSpinBox, (
        "after narrow -> wide Down still stepped inside the pair instead of leaving it")
