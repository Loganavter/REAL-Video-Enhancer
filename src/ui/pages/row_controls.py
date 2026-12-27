"""Shared controls for RVE settings rows.

A row shape every settings page needs lives here once, so a later fix to the control's size policy or Qt signal
spelling cannot land in one page and leave the others behind.
"""

from __future__ import annotations

from PySide6.QtWidgets import QSizePolicy
from sli_ui_toolkit.widgets import CheckBox


def row_checkbox(parent) -> CheckBox:
    """A toolkit `CheckBox` shaped for an RVE settings row.

    Two statements the row needs and the toolkit control does not carry as constructor arguments:

    * **the row size.** `CheckBox` builds on `Button`'s standalone control size, so an empty box is a fixed 36x36
      square (measured offscreen: `minimumSize() == maximumSize() == 36x36`, hint 24x30). RVE's row box is the
      indicator plus its label - the row's own height decides - so the square is released here.
    * **Qt's signal spelling.** RVE's glue binds `stateChanged(int)` (`src/ui/tabs/SettingsTab.py` and
      `src/ui/tabs/ProcessTab.py` write settings from it). The toolkit declares `stateChanged`, but emits it from
      `setCheckState` only: a plain two-state click or `setChecked` emits `toggled(bool)` alone (measured), so
      without this line a click would never be persisted.

    Both belong in the toolkit's `CheckBox` (a `size=` for a row shape, `stateChanged` on every state change); until
    it grows them they are stated once here instead of once per widget.
    """
    box = CheckBox(parent=parent)
    box.setMinimumSize(0, 0)
    box.setMaximumSize(16777215, 16777215)
    box.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    box.toggled.connect(lambda checked: box.stateChanged.emit(2 if checked else 0))
    return box
