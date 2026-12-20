"""A dialog sized before its typography must still fit its text on the first frame.

`ToolkitDialog.showEvent` applies the app's type sizes (BODY_PT labels) AFTER `exec()` has
already sized the window from the pre-typography minimum - the text grows a few points and its
wrapped lines clip at the dialog's edges (measured live 2026-12-13 on the unsaved-changes
prompt: the question lost its first and last lines on the first frame). The first show now
refits wrapping labels to their shown width and grows the window to the new floor.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

MESSAGE = "You have unsaved settings changes. Apply them before leaving this tab?"


@pytest.fixture()
def themed(qapp):
    from src.ui.theme import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    return qapp


def _build_like_unsaved_prompt(parent):
    from src.ui.dialogs.toolkit_dialogs import ToolkitDialog, _action_row, _message_row, _tk_button

    dialog = ToolkitDialog(parent=parent, title="REAL Video Enhancer", min_width=0, min_height=0, modal=True)
    message_row, dialog.label, _ = _message_row(dialog, MESSAGE, "warning", text_width=400)
    dialog.root_layout.addLayout(message_row, 1)
    dialog._fit_to_text()
    row = _action_row()
    for text in ("Stay", "Discard", "Apply"):
        row.addWidget(_tk_button(text, dialog))
    dialog.root_layout.addLayout(row)
    return dialog


def test_the_first_show_fits_the_wrapped_question(themed):
    from PySide6.QtWidgets import QWidget

    host = QWidget()
    host.resize(900, 600)
    host.show()
    themed.processEvents()

    dialog = _build_like_unsaved_prompt(host)
    dialog.show()
    for _ in range(6):
        themed.processEvents()

    label = dialog.label
    assert label.wordWrap()
    assert label.height() >= label.heightForWidth(label.width()), (
        f"label is {label.height()}px tall but its wrapped text needs "
        f"{label.heightForWidth(label.width())}px - lines clip on the first frame"
    )
    assert dialog.height() >= dialog.minimumSizeHint().height()
    dialog.hide()
    dialog.deleteLater()
    host.deleteLater()
