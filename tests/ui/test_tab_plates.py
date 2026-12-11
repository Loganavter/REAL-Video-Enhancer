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
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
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
    # The Logs tab's FRAME is the plate: the console itself is the content INSIDE that frame's pad (2026-12-09: the
    # plate is one surface and the text is inset from it, exactly as the queue's rows are inset from the table).
    console = window.findChild(QWidget, "consoleFrame")
    assert table is not None and console is not None

    table_tl = table.mapToGlobal(QPoint(0, 0))
    console_tl = console.mapToGlobal(QPoint(0, 0))
    assert (table_tl.x(), table_tl.y()) == (console_tl.x(), console_tl.y()), (
        f"the frame moves between tabs: table at {table_tl.x()},{table_tl.y()} "
        f"and console frame at {console_tl.x()},{console_tl.y()}")
    assert (table.width(), table.height()) == (console.width(), console.height()), (
        "the two pages' plates are different sizes")


def test_the_two_tabs_wear_one_plate_token(shell):
    """The Logs console and the Render Queue table are one frame: the SAME token, not two surfaces.

    Archived design (2026-12-09, first revision): each plate was rounded and the test asked the corner to show the page
    through it. The owner then asked for one token across the two tabs, and the plates turned out to be square - so the
    corner is the plate, not a hole. What still matters is the unity: two tabs of one page cannot be two colours.
    """
    from sli_ui_toolkit.theme import ThemeManager

    main, window = shell
    manager = ThemeManager.get_instance()
    tokens = {}
    for name in ("renderQueueListWidget", "consoleFrame"):
        widget = window.findChild(QWidget, name)
        assert widget is not None, f"{name} is gone"
        image = widget.grab().toImage()
        tokens[name] = image.pixelColor(widget.width() // 2, widget.height() // 2).name().lower()

    assert tokens["renderQueueListWidget"] == tokens["consoleFrame"], (
        f"the two tabs paint different plates: {tokens} - one page, one frame")

    backdrop = manager.try_get_color("dialog.background")
    assert backdrop is not None
    assert tokens["consoleFrame"] == backdrop.name().lower(), (
        f"the console frame is {tokens['consoleFrame']}, not the family's `dialog.background` ({backdrop.name()})")
    page = manager.get_color("surface.page")
    assert tokens["consoleFrame"] != page.name().lower(), "a plate the same colour as the page hides the tab"
