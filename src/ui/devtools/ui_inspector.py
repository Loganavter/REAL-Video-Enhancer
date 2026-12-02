"""The toolkit's UI inspector, wired into RVE behind an opt-in flag.

The toolkit ships a full inspector (`InspectorWindow` + `InspectorController`: widget tree, family, config, state, colours,
painted regions, layers, theme tokens, live layout and the constructor/code site), but RVE never installed it - so the
question "what is that rectangle on my screen" had no in-app answer, only screenshots and guesses.

`RVE_UI_INSPECTOR=1` installs it: the tool window opens next to the app, and a **Shift+click** on any widget in the app
commits it to the inspector. Ctrl+Shift+I brings the tool window back after the app takes focus.

The toolbar also carries **Dump widget** and **Dump window** (owner, 2026-12-02: "добавь в меню инспектора дампы
аналогично blinktable"): one writes the selected widget's subtree - or the whole last-focused window when nothing is
selected - to a JSON file in the temp dir, copies the path to the clipboard and says so in the toolbar. The dump itself
is `src/ui/devtools/ui_dump.py`; this module only wires the buttons to it.

Why a flag and not always-on: the controller installs an application-wide event filter (hover and Shift+click handling)
and the tool window is a second top-level dialog. That is right for development and wrong for a render session.
"""

from __future__ import annotations

import os

#: Environment variable that arms the inspector.
ENV_FLAG = "RVE_UI_INSPECTOR"

#: Tool-window shortcut (the controller itself only handles Shift+click).
SHORTCUT = "Ctrl+Shift+I"


def enabled() -> bool:
    """True when the host asked for the inspector (`RVE_UI_INSPECTOR=1`)."""
    return bool(os.environ.get(ENV_FLAG))


def _build_dump_window():
    """Build the window subclass once the toolkit is importable (the module imports lazily, like the rest of install)."""
    from PySide6.QtCore import Signal
    from sli_ui_toolkit.ui.inspector.view import InspectorWindow as _ToolkitWindow
    from sli_ui_toolkit.widgets import Button, Text

    class DumpInspectorWindow(_ToolkitWindow):
        """`InspectorWindow` with the two dump buttons the app adds (the sibling app's inspector has the same pair)."""

        dump_widget_requested = Signal()
        dump_window_requested = Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            self._dump_status = Text("", mode="plain", pixel_size=11)
            widget_dump = Button(text="Dump widget", variant="default", size=(0, 30))
            widget_dump.setToolTip("Dump the selected widget's subtree (the whole window when nothing is selected)")
            widget_dump.clicked.connect(self.dump_widget_requested)
            window_dump = Button(text="Dump window", variant="default", size=(0, 30))
            window_dump.setToolTip("Dump the whole last-focused window")
            window_dump.clicked.connect(self.dump_window_requested)
            for button in (widget_dump, window_dump):
                self.toolbar_layout.addWidget(button)
            self.toolbar_layout.addWidget(self._dump_status)
            #: Kept by name: the toolkit `Button` has no `text` attribute to search for, and the pair is what a reader
            #: (or a test) looks for on this toolbar.
            self.dump_widget_button = widget_dump
            self.dump_window_button = window_dump

        def show_dump_result(self, path: str) -> None:
            self._dump_status.setText(f"dumped: {path} (copied)")

    return DumpInspectorWindow


def _build_dump_controller(base_window, base_controller):
    """The controller subclass, bound to the window class built above."""
    from PySide6.QtWidgets import QApplication

    class DumpInspectorController(base_controller):
        def __init__(self, app, window, theme_manager):
            super().__init__(app, window, theme_manager)
            window.dump_widget_requested.connect(self._dump_widget)
            window.dump_window_requested.connect(self._dump_window)

        def _target(self):
            """What to dump: the committed widget, the last focused window, the active one, the host app window last.

            The host is the widget `install()` was called on - without it a dump asked for before the app window ever
            took focus (a headless run, a just-opened window) answers "no widget to dump" instead of dumping the thing
            the inspector is attached to.
            """
            return (self._committed_widget
                    or self._last_focused_window
                    or QApplication.activeWindow()
                    or getattr(self._window, "_ui_inspector_host", None))

        def _dump_widget(self) -> None:
            self._write_dump(self._target())

        def _dump_window(self) -> None:
            self._write_dump(self._last_focused_window or QApplication.activeWindow()
                             or getattr(self._window, "_ui_inspector_host", None))

        def _write_dump(self, target) -> None:
            from PySide6.QtGui import QGuiApplication

            from src.ui.devtools.ui_dump import write_dump

            try:
                path = write_dump(target)
            except Exception:                      # a dump that fails must say so, never take the app down
                self._window.show_dump_result("failed")
                return
            clipboard = QGuiApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(str(path))
            self._window.show_dump_result(str(path))

    return DumpInspectorController


def install(window) -> object | None:
    """Wire the toolkit inspector onto `window`; returns the controller, or None if already installed.

    The controller is application-wide (it filters the app's events, not just this window), so it is stored on the
    window only to keep it alive and to make a second call a no-op.
    """
    if getattr(window, "_ui_inspector_controller", None) is not None:
        return None

    from PySide6.QtGui import QKeySequence, QShortcut
    from PySide6.QtWidgets import QApplication

    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.inspector.controller import InspectorController
    from sli_ui_toolkit.ui.inspector.view import InspectorWindow

    app = QApplication.instance()
    if app is None:
        return None

    inspector = _build_dump_window()()
    inspector.setWindowTitle("UI Inspector - REAL Video Enhancer")
    controller = _build_dump_controller(InspectorWindow, InspectorController)(
        app, inspector, ThemeManager.get_instance())
    window._ui_inspector_window = inspector
    window._ui_inspector_controller = controller
    # The host the inspector was installed on: the dumps' last-resort target (see the controller's `_target`).
    inspector._ui_inspector_host = window

    def _raise_inspector() -> None:
        inspector.show()
        inspector.raise_()
        inspector.activateWindow()

    window._ui_inspector_shortcut = QShortcut(QKeySequence(SHORTCUT), window)
    window._ui_inspector_shortcut.activated.connect(_raise_inspector)
    inspector.show()
    return controller
