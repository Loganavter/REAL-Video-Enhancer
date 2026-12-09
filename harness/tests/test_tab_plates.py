"""The two tab pages paint ONE frame: the Render Queue table and the Logs console start at the same place.

Measured 2026-12-09 (owner, two screenshots): switching between Render Queue and Logs moved the plate - the queue's
table sat 9 px inside the page while the console sat 18 px in, because each page's content layout carried its own
margin on top of the page root's. The frame is a property of the PAGE, so both origins and sizes must agree, and the
plate's rounded corner must show the page through it (content clipped, not painted square over it).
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
    try:
        __import__(_name)
    except ModuleNotFoundError:
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtWidgets import QMainWindow, QWidget  # noqa: E402


@pytest.fixture()
def shell(qapp):
    from src.ui import i18n, toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale
    from src.ui.shell.window import MainWindowShell

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    main = MainWindowShell()
    main.build(window)
    window.resize(1163, 900)
    window.show()
    for _ in range(12):
        qapp.processEvents()
    yield main, window
    window.close()


def test_both_tabs_start_and_end_at_the_same_place(shell):
    main, window = shell
    table = window.findChild(QWidget, "renderQueueListWidget")
    console = window.findChild(QWidget, "renderOutput")
    assert table is not None and console is not None

    table_tl = table.mapToGlobal(QPoint(0, 0))
    console_tl = console.mapToGlobal(QPoint(0, 0))
    assert (table_tl.x(), table_tl.y()) == (console_tl.x(), console_tl.y()), (
        f"the frame moves between tabs: table at {table_tl.x()},{table_tl.y()} "
        f"and console at {console_tl.x()},{console_tl.y()}")
    assert (table.width(), table.height()) == (console.width(), console.height()), (
        "the two pages' plates are different sizes")


def test_the_plate_corner_shows_the_page_through_it(shell):
    """A rounded plate is only rounded if the content inside stops at the corner."""
    from sli_ui_toolkit.theme import ThemeManager

    main, window = shell
    page = ThemeManager.get_instance().get_color("surface.page")
    for name in ("renderQueueListWidget", "renderOutput"):
        widget = window.findChild(QWidget, name)
        assert widget is not None
        image = widget.grab().toImage()
        corner = image.pixelColor(1, 1)
        centre = image.pixelColor(widget.width() // 2, widget.height() // 2)
        # The corner is ANTIALIASED, so it is a blend of the page and the plate - the question is which side it is on.
        to_page = sum(abs(a - b) for a, b, in ((corner.red(), page.red()), (corner.green(), page.green()),
                                               (corner.blue(), page.blue())))
        to_plate = sum(abs(a - b) for a, b, in ((corner.red(), centre.red()), (corner.green(), centre.green()),
                                                (corner.blue(), centre.blue())))
        assert to_page < to_plate, (
            f"{name}: the corner paints {corner.name()} - nearer the plate ({centre.name()}) than the page "
            f"({page.name()}): the rounded corner is being painted over")
        assert corner.name().lower() != centre.name().lower(), (
            f"{name}: the corner equals the plate's own fill - the rounded corner is being painted over")
