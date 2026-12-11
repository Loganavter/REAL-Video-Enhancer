"""Read-only canvases (home documents and the log console) scroll themselves, and Up/Down leave.

The app-side wrapper `ReadOnlyScrollKeys` is deliberately in the app: the toolkit is another checkout. One wrapper
serves both kinds of pane, because both answer the same duck-typed question - `verticalScrollBar()`. Home/End clamp
inside the document; PageUp/PageDown move by a page; Up/Down are left unaccepted so the navigation section above can
route them; Tab is Qt's own exit. No arrow is a dead end.
"""

from __future__ import annotations

import sys
import types

import pytest

import sys as _sys
from pathlib import Path as _Path

# THE APP ROOT GOES FIRST for `src.*`. Two `src` packages exist (this tree and `backend/src`), and a namespace package
# resolves a submodule by scanning the parent path in order: with the backend first, `src.version` is the backend's and
# the app's `src.*` imports fall over. Every module that imports the app's `src.*` at module level states this.
_ROOT = str(_Path(__file__).resolve().parents[2])
if _ROOT in _sys.path:
    _sys.path.remove(_ROOT)
_sys.path.insert(0, _ROOT)
_sys.modules.pop("src.constants", None)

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
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from sli_ui_toolkit.ui.managers.theme_manager import ThemeManager  # noqa: E402

from src.ui.pages import home_page as home_module  # noqa: E402


@pytest.fixture(autouse=True)
def _toolkit_palette():
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT

    theme = ThemeManager.get_instance()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(FLUENT_LIGHT, FLUENT_DARK)
    yield theme
    theme._light_palette, theme._dark_palette = previous


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _settle(rounds: int = 8) -> None:
    for _ in range(rounds):
        QCoreApplication.processEvents()


def _key(widget, key: int) -> QKeyEvent:
    event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(widget, event)
    return event


def _document():
    """A small pane with a long document - enough scroll range for Home/End/Page keys to be meaningful."""
    wrapper = getattr(home_module, "ReadOnlyScrollKeys", None)
    pane = home_module.RichTextView()
    pane.setTextPixelSize(12)
    pane.resize(240, 80)
    pane.setHtml("<p>" + "<br>".join(f"changelog line {i:03d}" for i in range(80)) + "</p>")
    if wrapper is not None:
        wrapper(pane)
    pane.show()
    _settle()
    return pane


# -- home: both read-only panes get the wrapper at build time --------------------------------------


def test_the_home_page_installs_the_scroll_keys_on_both_read_only_panes(qapp):
    """A canvas the user can focus must have a documented exit; both home panes get the same wrapper."""
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    wrapper = getattr(home_module, "ReadOnlyScrollKeys", None)
    assert wrapper is not None, "the app-side read-only key wrapper is missing"
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(1163, 900)
    window.show()
    _settle()
    try:
        for pane in (shell.homePage_page.changeLogText, shell.homePage_page.systemInfoText):
            assert getattr(pane, "_read_only_keys", None) is not None, "a home document canvas is a key island"
            assert pane.focusPolicy() & Qt.FocusPolicy.StrongFocus
    finally:
        window.close()


def test_home_and_end_clamp_inside_the_document(qapp):
    pane = _document()
    bar = pane.verticalScrollBar()
    assert bar.maximum() > 0, "the stand document has no scroll range; the keys prove nothing"
    pane.setFocus()
    QTest.keyClick(pane, Qt.Key.Key_End)
    assert bar.value() == bar.maximum(), "End did not reach the document's end"
    QTest.keyClick(pane, Qt.Key.Key_Home)
    assert bar.value() == bar.minimum(), "Home did not clamp to the document's start"
    pane.close()


def test_page_keys_scroll_the_document_itself(qapp):
    pane = _document()
    bar = pane.verticalScrollBar()
    assert bar.maximum() > 0
    pane.setFocus()
    QTest.keyClick(pane, Qt.Key.Key_PageDown)
    assert 0 < bar.value() <= bar.maximum()
    QTest.keyClick(pane, Qt.Key.Key_PageUp)
    assert bar.value() == bar.minimum()
    pane.close()


def test_up_and_down_are_not_consumed_by_a_read_only_canvas(qapp):
    """A read-only pane is not a vertical sink: Up at its top must reach the surrounding section."""
    pane = _document()
    pane.setFocus()
    up = _key(pane, Qt.Key.Key_Up)
    assert not up.isAccepted(), "Up was swallowed by a document canvas"
    down = _key(pane, Qt.Key.Key_Down)
    assert not down.isAccepted(), "Down was swallowed by a document canvas"
    pane.close()


# -- the log console: same app wrapper, same exit --------------------------------------------------


def test_the_console_scrolls_itself_with_page_keys_and_tab_leaves(qapp):
    from sli_ui_toolkit.widgets import ConsoleView

    wrapper = getattr(home_module, "ReadOnlyScrollKeys", None)
    assert wrapper is not None
    console = ConsoleView()
    console.setHtml("")
    console.setPlainText("\n".join(f"render log line {i:03d}" for i in range(200)))
    console.resize(400, 80)
    keys = wrapper(console)
    console.show()
    _settle()
    try:
        bar = console.verticalScrollBar()
        assert bar.maximum() > 0, "the console stand has no scroll range"
        console.setFocus()
        assert QApplication.focusWidget() is console
        QTest.keyClick(console, Qt.Key.Key_PageDown)
        assert 0 < bar.value() <= bar.maximum()
        QTest.keyClick(console, Qt.Key.Key_End)
        assert bar.value() == bar.maximum()
        QTest.keyClick(console, Qt.Key.Key_Home)
        assert bar.value() == bar.minimum()
        up = _key(console, Qt.Key.Key_Up)
        assert not up.isAccepted(), "the console must not own the navigation arrows"
        assert keys.pane is console
        # Tab is Qt's exit, not the wrapper's: an event the wrapper declines is what lets focus move on.
        tab = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
        assert keys.eventFilter(console, tab) is False
    finally:
        console.close()
