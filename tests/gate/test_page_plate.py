"""One page plate in the shell: all four nav pages share a single rounded source.

Measured 2026-12-09: each page used to fill itself with `surface.page`, and the Process page borrowed
`dialog.background` for its root, so the four pages could not share one rounded surface and their corners
never showed the window body. The shell now builds ONE `SurfacePanel(background_token="surface.page")`
under the page stack, inset `PAGE_PLATE_MARGIN_PX` and rounded `PAGE_PLATE_RADIUS_PX`; every page paints
nothing, so the plate is the one source they all show and its four corners reveal `dialog.background`.

The pins grab the real window offscreen, on EACH of the four pages: the plate's corner must read the body
colour and a point well inside it the page colour. They also check the four roots are transparent and that
the plate is the only page-level `surface.page` painter (`morePage` is a dormant page with no nav button,
outside this four-page model). A live-display walk of the four corners is the supervisor's instrument;
`LIVE-PROOF WANTED:` lines are in DONE.md.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtWidgets import QMainWindow  # noqa: E402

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

from sli_ui_toolkit.ui.managers.ui_scale import scaled_px  # noqa: E402

from src.ui.shell.window import (PAGE_PLATE_MARGIN_PX, PAGE_PLATE_RADIUS_PX,  # noqa: E402
                                 PAGE_PLATE_TOKEN, MainWindowShell)

#: The size every shell pin measures at (`test_process_column_plates.py`, `test_tab_plates.py`).
WINDOW_SIZE = (1163, 900)

#: The four nav pages and their roots - the pages this plate replaces. `morePage` has no nav button.
PAGES: dict[str, str] = {
    "home": "homePage", "proc": "procPage", "settings": "settingsPage", "download": "downloadPage",
}


@pytest.fixture()
def shell(qapp):
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp, "dark")
    window = QMainWindow()
    main = MainWindowShell()
    main.build(window)
    window.resize(*WINDOW_SIZE)
    window.show()
    for _ in range(15):
        qapp.processEvents()
    yield main, window, qapp
    window.close()


def _colour(token: str) -> str:
    """The token's value in the theme in force, lower-cased like `QColor.name()`."""
    from src.ui.theme import toolkit_theme

    colour = toolkit_theme.token_color(token)
    assert colour is not None, f"the installed palette has no {token!r}"
    return colour.name().lower()


def _pixel(window, widget, point: QPoint) -> str:
    """The painted pixel at `point` of `widget`, in the window's own coordinate space (offscreen grab)."""
    image = window.grab().toImage()
    target = widget.mapTo(window, point)
    x = min(max(target.x(), 0), image.width() - 1)
    y = min(max(target.y(), 0), image.height() - 1)
    return image.pixelColor(x, y).name().lower()


def test_each_of_the_four_pages_shows_the_one_rounded_plate(shell):
    """The plate's corner reveals the body and its inside is the page colour, on all four pages."""
    main, window, qapp = shell
    plate = main.page_plate
    body = _colour("dialog.background")
    page = _colour("surface.page")
    assert body != page, "the body and page resolve to one colour - there is no rounding to pin"

    for name, root_name in PAGES.items():
        main.page_handles.menu.pages.show(name)
        for _ in range(8):
            qapp.processEvents()
        assert main.stackedWidget.currentWidget().objectName() == root_name, f"{name} did not become current"
        corner = _pixel(window, plate, QPoint(0, 0))
        inside = _pixel(window, plate, QPoint(20, 20))
        assert corner == body, (
            f"{name}: the plate's top-left corner is {corner}, not the window body {body} - the rounding is gone")
        assert inside == page, (
            f"{name}: a point 20 px inside the plate is {inside}, not the page colour {page} - "
            "the page is painting over the shared plate")


def test_all_four_page_roots_paint_nothing_and_the_plate_is_the_only_page_painter(shell):
    """No page fills itself any more; among the page-level surfaces, only the shell's plate is `surface.page`."""
    main, _window, _qapp = shell
    roots = [getattr(main, name) for name in PAGES.values()]
    for root in roots:
        assert root.background_token() is None, (
            f"{root.objectName()} paints {root.background_token()!r}; every nav page must be transparent")

    surfaces = roots + [main.page_plate]
    painters = [surface for surface in surfaces if surface.background_token() == PAGE_PLATE_TOKEN]
    assert painters == [main.page_plate], (
        f"the page-level `surface.page` painters are {[s.objectName() for s in painters]}; "
        "the shell plate must be the only one")


def test_the_plate_is_a_lowered_inset_child_of_the_stack(shell):
    """The plate is an unmanaged, mouse-transparent child of the stack, inset by a resolved design margin."""
    main, _window, _qapp = shell
    plate = main.page_plate
    stack = main.stackedWidget
    assert plate.parent() is stack, "the plate is not parented to the page stack"
    assert plate.objectName() == "pagePlate"
    assert plate.background_token() == PAGE_PLATE_TOKEN
    assert plate.radius() == scaled_px(PAGE_PLATE_RADIUS_PX) > 0, "the plate's corners are not rounded"
    assert plate.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents), (
        "the plate can swallow a mouse press in its inset")

    margin = scaled_px(PAGE_PLATE_MARGIN_PX)
    rect = plate.geometry()
    assert (rect.left(), rect.top()) == (margin, margin), (
        f"the plate's top-left inset is {rect.left()},{rect.top()}, not {margin},{margin}")
    assert (stack.width() - rect.right() - 1, stack.height() - rect.bottom() - 1) == (margin, margin), (
        f"the plate's bottom-right inset is not {margin}: plate {rect} in stack {stack.rect()}")
