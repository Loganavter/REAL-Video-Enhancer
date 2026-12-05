"""An app icon is a VECTOR at the requested size, painted in the theme's ink.

Owner, 2026-12-05: "Все иконки почему-то не влазят в размеры контролов. Кто-то сделал иконки для белой темы по
совершенно иным характеристикам". The measured cause is not a second icon set: the app ships ONE flat set drawn white for
the dark theme, and a `QIcon` built straight from a path answers every request with its own raster size, so a glyph asked
for at 32 px comes back at 24 and sits small inside its control - and in the light theme it is white on a beige plate.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from pathlib import Path  # noqa: E402

from PySide6.QtCore import QSize  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402

from src.ui.icons import themed_icon  # noqa: E402

# A real file, not the `:/icons/...` resource: the suite stubs `resources_rc` (a module stub registers no resources), and
# the engine's job - vector at any size, tinted - is the same for either source.
GLYPH = str(Path(__file__).resolve().parents[2] / "icons" / "home.svg")


def test_a_themed_icon_renders_at_the_requested_size(qapp):
    """The fixed-pixmap trap: `QIcon(path)` answers 48 with a 24 px image."""
    raw = themed_icon(GLYPH, QColor("#101010"))
    for size in (16, 24, 32, 48):
        pixmap = raw.pixmap(QSize(size, size))
        assert (pixmap.width(), pixmap.height()) == (size, size), f"asked {size}, got {pixmap.size()}"


def test_the_glyph_carries_the_ink_it_was_given(qapp):
    from PySide6.QtGui import QImage

    ink = QColor("#ff00ff")
    icon = themed_icon(GLYPH, ink)
    image = icon.pixmap(QSize(48, 48)).toImage().convertToFormat(QImage.Format.Format_ARGB32)
    painted = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            if pixel.alpha() > 200:
                painted += 1
                assert abs(pixel.red() - ink.red()) <= 8 and abs(pixel.blue() - ink.blue()) <= 8, pixel.name()
    assert painted > 0, "the glyph painted nothing"


def test_a_missing_source_is_a_blank_icon_not_a_crash(qapp):
    assert themed_icon(str(Path("/nonexistent/no.svg")), QColor("#000000")).pixmap(QSize(24, 24)).isNull()
