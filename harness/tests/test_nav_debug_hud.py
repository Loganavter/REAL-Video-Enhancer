"""The arrow-navigation readout the user sees: what each key did, and whether the landing is on screen.

Owner, 2026-12-04: "да не инспектор, там буквально показывает что происходит по стрелочной навигации". The HUD is the
in-app half of the harness: the same `off_screen` rule the generator flags with, read out live per key press.

Runs offscreen only - no Xvfb (a HUD is a plain widget; the supervisor runs the live proof).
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
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402


def _settle(app, rounds: int = 8) -> None:
    for _ in range(rounds):
        app.processEvents()


def _toolkit(app) -> None:
    from src.ui import i18n, toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(app)


@pytest.fixture
def shell(qapp):
    """The real shell, built exactly as the generator builds it (`nav_audit._shell`, 1280x900).

    The geometry matters: at this size the deck's stage panel is 359 px tall and its last card row ends past the
    window's 900 px edge (`frameReuse` at 874..906), which is the live defect the readout has to mark.
    """
    from pathlib import Path
    import sys as _sys

    scripts = str(Path(__file__).resolve().parents[2] / "harness" / "scripts")
    if scripts not in _sys.path:
        _sys.path.insert(0, scripts)
    import nav_audit

    graph, _builder, window = nav_audit._shell(qapp)
    window.activateWindow()
    QApplication.setActiveWindow(window)
    # A RESIZE AFTER SHOW is what the live app always gets (saved geometry, , a drag) and it is what makes the
    # deck lay its 359 px panel below the fold: without it the first layout is compact and the card happens to fit
    # (measured 2026-12-04 - the same window, two layouts, one clipping).
    window.resize(1279, 900)
    nav_audit.settle(qapp, 6)
    window.resize(1280, 900)
    graph.switch_page("proc")
    nav_audit.settle(qapp, 12)
    yield window, graph
    window.close()


def _hud(window):
    from src.ui.devtools import nav_debug

    hud = nav_debug.install(window)
    assert hud is not None, "the HUD did not install"
    return hud


def _press(app, window, key, times: int = 1) -> None:
    for _ in range(times):
        target = window.windowHandle() if window.windowHandle() is not None else window
        QTest.keyClick(target, key)
        _settle(app, 6)


def test_an_arrow_writes_one_readable_line(shell, qapp):
    window, _graph = shell
    hud = _hud(window)
    hud.clear()
    hud.show()

    buttons = [w for w in window.findChildren(QWidget) if w.objectName() == "homeBtn"]
    assert buttons, "the rail is missing"
    buttons[0].setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp, 4)
    _press(qapp, window, Qt.Key.Key_Down)

    text = hud.text
    assert "Down" in text, text
    assert "&rarr;" in text or "->" in text, f"the line does not show a transition: {text}"
    assert "homeBtn" in text, f"the source control is not named: {text}"


def test_off_screen_names_the_boundary_that_hides_a_control(shell, qapp):
    """The marker's rule, without depending on a layout accident: a control past the window edge is `window`, one past
    its own pane's viewport is `viewport`, and one inside both is clean.

    (The e2e half - that the readout prints the marker - is the same call this asserts; a geometry-dependent walk would
    test the deck's layout, not the marker.)
    """
    from src.ui.devtools import nav_debug

    window, _graph = shell
    below = QWidget(window)
    below.setGeometry(0, window.height() + 8, 40, 30)
    below.show()
    _settle(qapp, 4)
    assert nav_debug.off_screen(window, below) == "window"

    inside = QWidget(window)
    inside.setGeometry(0, 0, 40, 30)
    inside.show()
    _settle(qapp, 4)
    assert nav_debug.off_screen(window, inside) == ""

    # The PAGE's scroller: its viewport is on screen and its content runs below it. (The deck's stage scroller is the
    # right shape only while a stage is open - closed, its viewport is 44 px - and the readout's job here is the
    # viewport-vs-window precedence, not the deck's own pane.)
    scroll = window.findChild(QWidget, "scrollArea_4")
    assert scroll is not None, "the General page's scroller is the surface this precedence is about"
    # Inside the pane's CONTENT (a control in the viewport itself does not belong to the scrolled area).
    pane = QWidget(scroll.widget())
    pane.setGeometry(0, scroll.viewport().height() + 4, 30, 20)
    pane.show()
    _settle(qapp, 4)
    assert nav_debug.off_screen(window, pane) == "viewport"


def test_the_toggle_hides_and_shows_without_touching_focus(shell, qapp):
    window, _graph = shell
    hud = _hud(window)
    hud.show()
    assert hud.visible
    button = window.findChild(QWidget, "homeBtn")
    button.setFocus(Qt.FocusReason.OtherFocusReason)
    _settle(qapp, 4)
    focus_before = window.focusWidget()

    hud.toggle()
    _settle(qapp, 4)
    assert not hud.visible
    hud.toggle()
    _settle(qapp, 4)
    assert hud.visible
    assert window.focusWidget() is focus_before, "the HUD stole focus while toggling"


def test_both_hotkeys_exist_and_the_install_message_names_the_log(shell, qapp, tmp_path, monkeypatch):
    """Ctrl+Shift+M is swallowed by the input method on this host (`Ctrl+Shift+<` in the log); F8 is the fallback.

    The install message used to be built inside the window constructor, where it called `log_file()` unqualified and
    raised - the entry logged "nav debug failed" while the readout was installed.
    """
    from src.ui.devtools import nav_debug

    log_path = tmp_path / "log.txt"
    monkeypatch.setenv("RVE_LOG_FILE", str(log_path))
    window, _graph = shell
    hud = _hud(window)
    assert len(hud._shortcuts) == 2, "the toggle must be reachable without the input method"
    message = nav_debug.install_message()
    assert nav_debug.TOGGLE in message and nav_debug.FUNCTION_TOGGLE in message
    assert str(log_path) in message, f"the install line must name the file: {message}"


def test_the_same_line_reaches_the_app_log(shell, qapp, tmp_path, monkeypatch):
    """`log.txt` is written by `src.Util.log`, not by `logging` - the readout must land there, at info level."""
    log_path = tmp_path / "log.txt"
    monkeypatch.setenv("RVE_LOG_FILE", str(log_path))
    window, _graph = shell
    hud = _hud(window)
    hud.clear()
    hud.log("Down  Button#homeBtn -> Button#processBtn  [app-rail 0] ok")

    text = log_path.read_text(encoding="utf-8")
    assert "[nav-debug]" in text, f"the app log has no readout line: {text!r}"
    assert "homeBtn" in text and "processBtn" in text
