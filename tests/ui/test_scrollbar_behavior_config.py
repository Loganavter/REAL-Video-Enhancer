"""RVE configures the toolkit global scrollbar behavior from one code-level constant."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from sli_ui_toolkit.widgets import ScrollbarBehavior

# The app and the backend both own a `src` namespace package; the suite's conftest puts the backend first. The app's
# `src.constants` owns SCROLLBAR_BEHAVIOR, so the app root goes first for this module.
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.constants import SCROLLBAR_BEHAVIOR  # noqa: E402


def test_the_configured_scrollbar_behavior_is_a_supported_toolkit_mode():
    assert SCROLLBAR_BEHAVIOR in {mode.value for mode in ScrollbarBehavior}


def test_the_shell_applies_the_constant_before_installing_the_scrollbar_policy(monkeypatch):
    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from PySide6.QtWidgets import QApplication, QMainWindow

    from src.ui.shell.window import MainWindowShell
    from src.ui.theme import toolkit_boot, toolkit_theme

    import sli_ui_toolkit.widgets as toolkit_widgets

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        toolkit_widgets,
        "set_scrollbar_behavior",
        lambda mode: calls.append(("behavior", mode)),
    )
    monkeypatch.setattr(
        toolkit_widgets,
        "install_scrollbar_policy",
        lambda: calls.append(("policy", None)),
    )
    app = QApplication.instance() or QApplication([])
    toolkit_boot.ensure()
    toolkit_theme.install(app)
    window = QMainWindow()
    try:
        MainWindowShell().build(window)
    finally:
        window.deleteLater()
        app.processEvents()
    assert calls[:2] == [("behavior", SCROLLBAR_BEHAVIOR), ("policy", None)]
