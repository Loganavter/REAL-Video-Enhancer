"""The shell's one navigation graph: rail walk, Right/Left hand-off, no hidden target.

The app registered no ``NavigationSection`` at all before this wave, so a
keyboard user could Tab to the rail and then hit a dead end: Up/Down did
nothing, Right never reached the page, and the pages that were hidden behind
the stack were still part of Qt's focus chain.  These tests build the real
toolkit manager over a shell-shaped stand (a rail of four focusable buttons
plus a stack of two pages), so the assertions go through the manager's
``eventFilter`` — the same path a real ``QTest.keyClick`` takes — rather than
poking the section's ``navigate`` directly.

Offscreen only: the live walk through the real window is a supervisor proof.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import sys as _sys
from pathlib import Path as _Path

# THE APP ROOT GOES FIRST for `src.*`. Two `src` packages exist (this tree and `backend/rve_backend`), and a namespace package
# resolves a submodule by scanning the parent path in order: with the backend first, `src.version` is the backend's and
# the app's `src.*` imports fall over. Every module that imports the app's `src.*` at module level states this.
_ROOT = str(_Path(__file__).resolve().parents[2])
if _ROOT in _sys.path:
    _sys.path.remove(_ROOT)
_sys.path.insert(0, _ROOT)
_sys.modules.pop("src.constants", None)

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QStackedWidget, QWidget

from sli_ui_toolkit.managers import NavigationManager
from src.ui.navigation.app_navigation import install


class _Leaf(QWidget):
    """A focusable leaf with a printable label (plain QWidget, no paint code)."""

    def __init__(self, label: str, parent: QWidget, x: int, y: int) -> None:
        super().__init__(parent)
        self.label = label
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setGeometry(x, y, 60, 22)


class _Pages:
    """The slice of ``PageSelector`` the shell's navigation uses."""

    def __init__(self, stack: QStackedWidget, names: tuple[str, ...]) -> None:
        self.stack = stack
        self.names = names

    def index(self, name: str) -> int:
        return self.names.index(name)

    def show(self, name: str) -> int:
        index = self.index(name)
        self.stack.setCurrentIndex(index)
        return index


def _page(n: int) -> tuple[QWidget, list[QWidget], dict[str, _Leaf]]:
    page = QWidget()
    rows: list[QWidget] = []
    leaves: dict[str, _Leaf] = {}
    for row_idx in range(2):
        row = QWidget(page)
        row.setGeometry(0, row_idx * 40, 300, 30)
        rows.append(row)
        for col in range(2):
            label = f"p{n}r{row_idx}c{col}"
            leaves[label] = _Leaf(label, row, 10 + col * 80, 4)
    return page, rows, leaves


def _build(qtbot):
    """A shell-shaped stand: one rail of four buttons and a two-page stack."""
    # One top-level: two separate top-levels in offscreen Qt do not share the application focus correctly,
    # which would make a setFocus() on a rail button look like a dead key press.
    host = QWidget()
    host.resize(800, 400)
    qtbot.addWidget(host)
    rail = QWidget(host)
    rail.setObjectName("leftMenuSubContainer")
    rail.setGeometry(0, 0, 240, 320)
    buttons = {}
    for idx, name in enumerate(("homeBtn", "processBtn", "settingsBtn", "downloadBtn")):
        btn = _Leaf(name, rail, 10, 10 + idx * 45)
        btn.setObjectName(name)
        buttons[name] = btn

    stack = QStackedWidget(host)
    stack.setGeometry(250, 0, 400, 320)
    home, home_rows, home_leaves = _page(0)
    proc, proc_rows, proc_leaves = _page(1)
    stack.addWidget(home)
    stack.addWidget(proc)
    stack.setCurrentWidget(proc)

    menu = SimpleNamespace(
        stackedWidget=stack,
        pages=_Pages(stack, ("home", "proc")),
        **buttons,
    )
    window = SimpleNamespace(
        shell=SimpleNamespace(leftMenuSubContainer=rail),
        page_handles=SimpleNamespace(menu=menu),
    )
    host.show()
    for child in host.findChildren(QWidget):
        child.show()
    QApplication.processEvents()

    nav = install(window)
    return {
        "host": host,
        "nav": nav,
        "window": window,
        "rail": rail,
        "buttons": buttons,
        "home": home,
        "home_rows": home_rows,
        "home_leaves": home_leaves,
        "proc": proc,
        "proc_rows": proc_rows,
        "proc_leaves": proc_leaves,
    }


@pytest.fixture
def clean_nav():
    """The toolkit's manager is a singleton: no section survives into the next test."""
    mgr = NavigationManager.get_instance()
    for owner, _ in list(mgr._sections):
        mgr.unregister(owner)
    yield
    for owner, _ in list(mgr._sections):
        mgr.unregister(owner)


def _press(key: int) -> None:
    focused = QApplication.focusWidget()
    assert focused is not None, "test setup: nothing has focus"
    QApplication.sendEvent(
        focused, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    )
    QApplication.processEvents()


def _label() -> str:
    focused = QApplication.focusWidget()
    return getattr(focused, "label", "<none>")


def test_install_returns_none_without_a_window() -> None:
    assert install(None) is None


def test_up_down_walk_the_four_rail_buttons_in_visual_order(qapp, qtbot, clean_nav):
    built = _build(qtbot)
    nav = built["nav"]

    nav.focus_first()
    assert _label() == "homeBtn"
    for expected in ("processBtn", "settingsBtn", "downloadBtn"):
        _press(Qt.Key.Key_Down)
        assert _label() == expected
    _press(Qt.Key.Key_Down)
    assert _label() == "downloadBtn", "the rail's bottom edge must not wrap"
    for expected in ("settingsBtn", "processBtn", "homeBtn"):
        _press(Qt.Key.Key_Up)
        assert _label() == expected


def test_right_enters_near_the_rail_button_and_left_returns_to_that_button(qapp, qtbot, clean_nav):
    """(2026-12-07) Right always went to the page's TOP row and Left always to Home.

    "он почему-то при клике вправо всегда перемещает на самую верхнюю строку содержания справа, и аналогично в
    обратную сторону". The rail is a column and the page is a column: Right lands on the page row nearest the button
    the user is standing on, and Left returns to the button that page belongs to.
    """
    built = _build(qtbot)
    nav = built["nav"]
    built["proc"].nav_rows = lambda: built["proc_rows"]
    nav.switch_page("proc")                       # the graph learns which button this page belongs to
    assert nav._page_button is built["buttons"]["processBtn"]

    built["buttons"]["settingsBtn"].setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    _press(Qt.Key.Key_Right)
    assert _label() == "p1r1c0", (
        f"Right off the rail's BOTTOM button must land on the nearest page row, not the first one; got {_label()}")

    _press(Qt.Key.Key_Left)
    assert _label() == "processBtn", (
        f"Left off the page must return to the button this page belongs to, not to Home; got {_label()}")


def test_an_unregistered_page_is_not_a_down_target_from_the_rail(qapp, qtbot, clean_nav):
    built = _build(qtbot)
    nav = built["nav"]
    section = nav.register_page(built["proc"], built["proc_rows"], tag="proc")
    assert section is not None
    nav.unregister_page(built["proc"])

    built["buttons"]["downloadBtn"].setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    _press(Qt.Key.Key_Down)
    assert _label() == "downloadBtn", "a hidden page must not be reachable from the rail"


def test_focus_page_lands_on_the_first_row_of_that_page(qapp, qtbot, clean_nav):
    built = _build(qtbot)
    nav = built["nav"]
    nav.register_page(built["home"], built["home_rows"], tag="home")

    built["buttons"]["processBtn"].setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    assert nav.focus_page(built["home"]) is True
    assert _label() == "p0r0c0"
    assert nav.focus_page(built["proc"]) is False, "a page with no section cannot take focus"
