"""A page switch moves focus to the new page — unless the user is walking the rail.

The switch functions used to call ``QStackedWidget.show`` and nothing else: after a dropped file or a dialog chose
the processing page, focus stayed on a widget that had just been hidden, and the arrow keys went nowhere.  The
shell wave owns the graph hand-off (unregister the old page, register the new one, then focus), so these tests
drive the REAL ``MainWindow.switchTo*Page`` methods on a shell-shaped stand.  Offscreen only — the supervisor
replays the walk on a leased live instance.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path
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

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QStackedWidget, QWidget

from sli_ui_toolkit.managers import NavigationManager
from src.ui.navigation.app_navigation import install

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "REAL-Video-Enhancer.py"
PAGE_NAMES = ("home", "proc", "settings", "download")


class _Leaf(QWidget):
    def __init__(self, label: str, parent: QWidget, x: int, y: int) -> None:
        super().__init__(parent)
        self.label = label
        self.checked = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setGeometry(x, y, 60, 22)

    def setChecked(self, value: bool) -> None:
        self.checked = bool(value)

    def isChecked(self) -> bool:
        return self.checked


class _Page(QWidget):
    """A page root that declares its ordered rows the way app-nav-pages will."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self._rows: list[QWidget] = []
        for row_idx in range(2):
            row = QWidget(self)
            row.setGeometry(0, row_idx * 40, 300, 30)
            self._rows.append(row)
            for col in range(2):
                leaf = _Leaf(f"{name}r{row_idx}c{col}", row, 10 + col * 80, 4)
                leaf.setAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide, True)

    def nav_rows(self) -> list[QWidget]:
        return list(self._rows)


class _Pages:
    def __init__(self, stack: QStackedWidget, names: tuple[str, ...]) -> None:
        self.stack = stack
        self.names = names

    def show(self, name: str) -> int:
        index = self.names.index(name)
        self.stack.setCurrentIndex(index)
        return index


def _entry_module():
    """Import the app entry module under pytest (conftest stubs cpuinfo; DiscordRPC needs pypresence)."""
    if "pypresence" not in sys.modules:
        stub = SimpleNamespace(Presence=object)
        sys.modules["pypresence"] = stub
    spec = importlib.util.spec_from_file_location("rve_entry_nav_test", ENTRY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # The entry module sets PYTHONNOUSERSITE=1 at import time (it does not want the user site in the shipped
    # app). The toolkit used by this suite IS installed there, and subprocess-based tests later in the run
    # inherit the environment — leaving that flag set made `from sli_ui_toolkit.widgets import ...` fail in
    # their child. Restore the test session's environment after loading the module.
    before = dict(os.environ)
    try:
        spec.loader.exec_module(module)
    finally:
        os.environ.clear()
        os.environ.update(before)
    return module


def _stub_class(main_window):
    """Bind the real switch methods onto a stand; no full MainWindow build (no backend probe)."""

    class _Stub:
        def __init__(self, window) -> None:
            self.page_handles = window.page_handles
            self.shell = window.shell
            self._app_nav = install(window)

        def _switch_page(self, name: str) -> None:
            self._app_nav.switch_page(name)

        def setButtonsUnchecked(self, buttonToIgnore) -> None:
            for button in (
                self.page_handles.menu.homeBtn,
                self.page_handles.menu.processBtn,
                self.page_handles.menu.settingsBtn,
                self.page_handles.menu.downloadBtn,
            ):
                button.setChecked(button is buttonToIgnore)

    for method in (
        "switchToHomePage",
        "switchToProcessingPage",
        "switchToSettingsPage",
        "switchToDownloadPage",
    ):
        setattr(_Stub, method, getattr(main_window.MainWindow, method))
    return _Stub


def _build(qtbot, main_window):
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
    pages = {}
    for name in PAGE_NAMES:
        page = _Page(name)
        pages[name] = page
        stack.addWidget(page)
    stack.setCurrentWidget(pages["proc"])

    menu = SimpleNamespace(
        stackedWidget=stack,
        pages=_Pages(stack, PAGE_NAMES),
        homeBtn=buttons["homeBtn"],
        processBtn=buttons["processBtn"],
        settingsBtn=buttons["settingsBtn"],
        downloadBtn=buttons["downloadBtn"],
    )
    window = SimpleNamespace(
        shell=SimpleNamespace(leftMenuSubContainer=rail),
        page_handles=SimpleNamespace(menu=menu),
    )
    host.show()
    for child in host.findChildren(QWidget):
        child.show()
    QApplication.processEvents()

    stub = _stub_class(main_window)(window)
    return {
        "host": host,
        "stub": stub,
        "nav": stub._app_nav,
        "menu": menu,
        "buttons": buttons,
        "pages": pages,
    }


@pytest.fixture
def clean_nav():
    mgr = NavigationManager.get_instance()
    for owner, _ in list(mgr._sections):
        mgr.unregister(owner)
    yield
    for owner, _ in list(mgr._sections):
        mgr.unregister(owner)


def _label() -> str:
    focused = QApplication.focusWidget()
    return getattr(focused, "label", "<none>")


def test_switch_from_a_non_rail_source_focuses_the_new_page(qapp, qtbot, clean_nav):
    built = _build(qtbot, _entry_module())
    # A dropped file leaves focus on the old page, never on the rail.
    built["pages"]["proc"].findChildren(_Leaf)[0].setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()

    built["stub"].switchToHomePage()
    assert _label() == "homer0c0", "the switch must land on the new page's first row"
    owners = [user for user, _ in NavigationManager.get_instance()._sections]
    assert built["pages"]["home"] in owners, "the new page must be registered"
    assert built["pages"]["proc"] not in owners, "the page being left must be unregistered"


def test_switch_from_the_rail_keeps_focus_on_the_rail_button(qapp, qtbot, clean_nav):
    built = _build(qtbot, _entry_module())
    rail_button = built["buttons"]["homeBtn"]
    rail_button.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()

    built["stub"].switchToProcessingPage()
    assert QApplication.focusWidget() is rail_button, "walking the rail must not steal its button's focus"
    assert _label() == "homeBtn"


def test_switching_back_restores_the_page_section(qapp, qtbot, clean_nav):
    built = _build(qtbot, _entry_module())
    built["pages"]["proc"].findChildren(_Leaf)[0].setFocus(Qt.FocusReason.OtherFocusReason)
    built["stub"].switchToHomePage()
    built["stub"].switchToProcessingPage()
    assert _label() == "procr0c0"
    assert built["pages"]["proc"] in [owner for owner, _ in NavigationManager.get_instance()._sections]


def test_every_switch_function_wires_the_navigation_handoff() -> None:
    """Source gate: a page switch that only calls `show()` is the dead end this wave removes."""
    tree = ast.parse(ENTRY.read_text(encoding="utf-8"))
    window = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "MainWindow")
    switches = {
        n.name: n for n in window.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("switchTo") and n.name.endswith("Page")
    }
    assert set(switches) >= {"switchToHomePage", "switchToProcessingPage", "switchToSettingsPage", "switchToDownloadPage"}
    for name, node in switches.items():
        calls = {
            n.func.attr for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        assert "_switch_page" in calls, f"{name} no longer hands the switch to the navigation graph"
