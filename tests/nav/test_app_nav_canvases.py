"""Read-only canvases (home documents and the log console) scroll themselves, and Up/Down leave.

The panes are declared canonically as ``PAGE_SCROLL`` controls: PageUp/PageDown scroll by a page, Home/End clamp
inside the document, Up/Down stay navigation keys, Tab stays Qt's own focus exit. No app-side event filter or key map
exists here; the page/surface declaration names the capability and callback.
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

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from qt_test_helpers import nav_owning_rows, nav_page_regions  # noqa: E402
from sli_ui_toolkit.managers import ControlCapability, NavigationManager  # noqa: E402
from sli_ui_toolkit.theme import ThemeManager  # noqa: E402

from src.ui.navigation.page_navigation import read_only_scroll_control, region  # noqa: E402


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


def _declare_terminal(pane):
    """A canonical terminal region over one read-only pane (the shape a page declares for it)."""
    return NavigationManager.get_instance().declare_surface(
        pane,
        [region("terminal", lambda: [[read_only_scroll_control(pane)]], layout="terminal",
                edges={"up": "yield", "down": "yield"})],
        kind="base",
    )


def _document():
    """A small pane with a long document - enough scroll range for Home/End/Page keys to be meaningful."""
    from src.ui.widgets.in_window_menus import InWindowRichTextView

    pane = InWindowRichTextView()
    pane.setTextPixelSize(12)
    pane.resize(240, 80)
    pane.setHtml("<p>" + "<br>".join(f"changelog line {i:03d}" for i in range(80)) + "</p>")
    pane.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    pane.show()
    _settle()
    _declare_terminal(pane)
    return pane


# -- home: both read-only panes are declared with PAGE_SCROLL at build time -------------------------


def test_the_home_page_installs_the_scroll_keys_on_both_read_only_panes(qapp):
    """A canvas the user can focus must have a documented exit; both home panes declare PAGE_SCROLL."""
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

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
        shell_panes = (shell.homePage_page.changeLogText, shell.homePage_page.systemInfoText)
        for pane in shell_panes:
            assert pane.focusPolicy() & Qt.FocusPolicy.StrongFocus
        from src.ui.pages.home_page import HomePagePage

        builder = HomePagePage()
        standalone = builder.build()
        i18n.install(standalone)
        standalone.resize(1000, 800)
        standalone.show()
        _settle()
        try:
            controls = [control for row in nav_owning_rows(nav_page_regions(builder)) for control in row]
            for pane in (builder.changeLogText, builder.systemInfoText):
                declared = next((c for c in controls if c.widget is pane), None)
                assert declared is not None, "a home document canvas is not declared in the page regions"
                assert ControlCapability.PAGE_SCROLL in declared.capabilities
                assert pane.focusPolicy() & Qt.FocusPolicy.StrongFocus
        finally:
            standalone.close()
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
    """A read-only pane is not a vertical sink: Up/Down yield when no row neighbour consumes them."""
    pane = _document()
    pane.setFocus()
    up = _key(pane, Qt.Key.Key_Up)
    assert not up.isAccepted(), "Up was swallowed by a document canvas"
    down = _key(pane, Qt.Key.Key_Down)
    assert not down.isAccepted(), "Down was swallowed by a document canvas"
    pane.close()


# -- the log console: same canonical declaration, same exit ----------------------------------------


def test_the_console_scrolls_itself_with_page_keys_and_tab_leaves(qapp):
    from sli_ui_toolkit.widgets import ConsoleView

    console = ConsoleView()
    console.setHtml("")
    console.setPlainText("\n".join(f"render log line {i:03d}" for i in range(200)))
    console.resize(400, 80)
    console.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    console.show()
    _settle()
    try:
        _declare_terminal(console)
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
        # Tab is Qt's own exit, not a pane key map: the declaration only claims PAGE_SCROLL.
        control = read_only_scroll_control(console)
        assert control.capabilities == frozenset({ControlCapability.PAGE_SCROLL})
    finally:
        console.close()
