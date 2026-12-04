"""The walk's denominator is what the eye sees: a visible DISABLED control is reported, not dropped.

Live measurement 2026-12-04: the upscale card's Quality Preset and both reuse switches were disabled while the stage's
On switch was off (the entry point called `qualityPresetContainer.setEnabled(isUpscale)`). The walk used
`accepts_keyboard_focus`, which requires `isEnabled()`, so those controls vanished from the denominator and the report
said "all controls reached" while the user saw a zone they could not enter. The owner's words: "твои инструменты
абсолютно врут".

The stage gating itself was removed the same day (owner: a stage's `on` only says whether the stage runs in the
processing, "а не то будут ли контроллы показаны"), so the app no longer produces that zone - the rule is pinned here on
a stand-built disabled button, because any future disabled control must still be counted.
"""

from __future__ import annotations

import sys
import types

import pytest

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget  # noqa: E402


def test_a_visible_but_disabled_control_is_a_finding_not_a_silent_drop(qapp):
    import nav_probe

    window = QWidget()
    layout = QVBoxLayout(window)
    first = QPushButton("first")
    disabled = QPushButton("cannot enter")
    disabled.setEnabled(False)
    layout.addWidget(first)
    layout.addWidget(disabled)
    window.show()
    window.activateWindow()
    QApplication.setActiveWindow(window)
    for _ in range(8):
        qapp.processEvents()

    probe = nav_probe.NavProbe(qapp, window, Qt, QTest)
    probe.quiesce()
    entry = probe.entry_of(window)
    assert entry is first, "the entry must be the enabled control"
    report = probe.walk(window, entry, budget=12)

    assert report.disabled == 1, f"the disabled control must be counted: {report.summary()}"
    kinds = [finding[0] for finding in report.findings]
    assert "disabled" in kinds, f"no `disabled` finding for a visible disabled control: {report.summary()}"
    assert report.total == 2, "the denominator is every visible control, enabled or not"
    window.close()
