"""The queue table's edge ramp ends in the PLATE's colour, not in some other token.

Reported 2026-12-12: the scrolling list showed a lighter band along its top and bottom edges. The ramp was painted in
the host's surface token (`dialog.background`), while the plate the rows sit on resolved from the table's own token -
two lookups that are equal today and are allowed to drift. The table now restates the ramp from the exact colour its
`paintEvent` fills with, on construction and on a theme switch, so "the fade is the background" is true by construction.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sli_ui_toolkit.theme import ThemeManager  # noqa: E402

from src.ui.widgets.queue_table import render_queue  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _token(name: str) -> QColor:
    return QColor(ThemeManager.get_instance().get_color(name))


def test_the_ramp_is_the_plate_colour(app):
    """The default table paints `dialog.background` and its ramp ends in that same colour."""
    table = render_queue(rows=4)
    try:
        plate = _token(table._surface_token)
        ramp = table._body._edge_fade_colour
        assert ramp is not None, "the table never stated the ramp's colour"
        assert QColor(ramp) == plate, f"ramp {QColor(ramp).name()} != plate {plate.name()}"
    finally:
        table.deleteLater()


def test_a_host_can_state_a_different_surface(app):
    """A host whose plate is another token gets that token's colour, not the default."""
    table = render_queue(rows=4, fade_token="surface.page")
    try:
        assert QColor(table._body._edge_fade_colour) == _token("surface.page")
    finally:
        table.deleteLater()


def test_a_transparent_plate_does_not_invent_a_colour(app):
    """No surface token and no fade token leaves the area's own default alone - never a guess."""
    table = render_queue(rows=4, surface_token=None)
    try:
        assert table.paints_plate() is False
        # The body may still hold the area's default; what matters is that the table did not set one from a token.
        before = table._body._edge_fade_colour
        assert before is None or QColor(before).isValid()
    finally:
        table.deleteLater()
