"""An app icon is a VECTOR at the requested size, painted in the theme's ink.

(2026-12-05). The measured cause is not a second icon set: the app ships ONE flat set drawn white for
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

from src.ui.theme.icons import themed_icon  # noqa: E402

# A real file, not the `:/icons/...` resource: the suite stubs `resources_rc` (a module stub registers no resources), and
# the engine's job - vector at any size, tinted - is the same for either source.
GLYPH = str(Path(__file__).resolve().parents[2] / "src" / "resources" / "icons" / "home.svg")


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


def test_a_small_glyph_paints_its_ink_not_a_ghost(qapp):
    """The asset's stroke weight is part of the look, and a 16 px control exposes it.

    Measured 2026-12-05: the bundled set drew a 24-unit viewBox with `stroke-width="1"`, so a 16 px glyph (the preview
    bar; the queue rows ask for 12) was a 0.67 px line antialiased to roughly 30 % - the darkest pixel of a full-ink
    render was 107 of 255 and the mean 136, which is what the user saw as "absolutely broken" icons in the light
    theme. The reference set (the sibling app, and the toolkit's own `resources/assets/icons`) strokes at 2 on a 24 viewBox.
    This pins the ink, so a future asset pass that lightens the set fails here instead of on the user's screen.
    """
    from PySide6.QtGui import QImage

    image = themed_icon(GLYPH, QColor("#000000")).pixmap(QSize(16, 16)).toImage()
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    shades = [
        image.pixelColor(x, y).red()
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() > 0
    ]
    assert shades, "the glyph painted nothing"
    assert min(shades) <= 60, f"a 16 px glyph never reaches its ink (darkest shade {min(shades)} of 255)"


def test_small_glyphs_get_an_optical_minimum_physical_stroke(qapp):
    """The preview zoom-out/zoom-in glyphs looked unreadable next to crisp `Fit`/`1:1` text on
    Windows 100% scaling. `stroke-width="1"` in the 24-unit viewBox becomes 0.83 px in a 20 px box there; Qt's SVG
    antialiasing fades it to pale grey (max alpha 210/255, only 23 pixels >= 160 alpha). The optical rule keeps the
    light 1.0 stroke when the physical raster is large enough (Wayland 125-200%, DPR 2), and raises it only below
    that, never past the shipped Feather 2.0."""
    from PySide6.QtGui import QImage

    from src.ui.theme import icons as icon_module
    from src.ui.theme.icons import themed_icon

    assert icon_module.stroke_width_for_size(20) == pytest.approx(1.3 * 24.0 / 20.0)
    assert icon_module.stroke_width_for_size(24) == pytest.approx(1.3)
    assert icon_module.stroke_width_for_size(38) == pytest.approx(1.0), "high-DPI keeps the light host stroke"
    assert icon_module.stroke_width_for_size(None) == pytest.approx(1.0)

    zoom = str(Path(__file__).resolve().parents[2] / "src" / "resources" / "icons" / "zoom-in.svg")
    icon_module._ICON_CACHE.clear()
    try:
        image = themed_icon(zoom, QColor("#ffffff")).pixmap(QSize(20, 20)).toImage()
    finally:
        icon_module._ICON_CACHE.clear()
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    alphas = [image.pixelColor(x, y).alpha() for y in range(image.height()) for x in range(image.width())]
    assert max(alphas) >= 250, f"20 px zoom glyph still fades out (max alpha {max(alphas)} of 255)"
    assert sum(1 for a in alphas if a >= 160) >= 45, "the 20 px zoom glyph has too few solid stroke pixels"


def test_a_tinted_glyph_carries_the_scale_it_was_asked_for(qapp):
    """`tinted` renders at the painter's scale, and the pixmap is tagged with that same scale.

    The preview bar's glyphs are the only `tinted` callers, so this engine is where a DPR mistake is visible; the rail
    and the queue go through `themed_icon` (a plain `GlyphEngine`) and never had the problem.
    """
    from src.ui.theme.icons import themed_icon, tinted

    icon = tinted(themed_icon(GLYPH, QColor("#000000")), QColor("#ff0000"))
    for dpr in (1.0, 1.25, 1.5, 2.0):
        pixmap = icon.pixmap(QSize(16, 16), dpr)
        assert pixmap.width() == round(16 * dpr), (dpr, pixmap.width())
        assert abs(pixmap.devicePixelRatio() - dpr) < 0.01, (dpr, pixmap.devicePixelRatio())


def test_a_tinted_glyph_ignores_the_application_ratio():
    """The application ratio and the painter's can disagree (KDE fractional scaling: app 2.0, window 1.25).

    Delegating to the 3-arg `QIcon.pixmap` applied the APPLICATION ratio, so a 16 px request came back as a 32 px
    pixmap that the outer `QIcon` re-tagged with the painter's 1.0 - drawn 2x from the control's top-left and clipped
    bottom-right (measured 2026-12-05). A subprocess sets the application ratio
    explicitly; the parent process is whatever the suite runs under.
    """
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    code = f"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, {str(repo)!r})
from PySide6.QtGui import QGuiApplication, QColor
from PySide6.QtCore import QSize
app = QGuiApplication([])
assert app.devicePixelRatio() == 2.0, app.devicePixelRatio()
from src.ui.theme.icons import themed_icon, tinted
from sli_ui_toolkit.widgets import normalized_icon_pixmap
glyph = themed_icon({str(repo / 'src' / 'resources' / 'icons' / 'square.svg')!r}, QColor("#000000"))
icon = tinted(glyph, QColor("#ff0000"))
for dpr, expected in ((1.0, 16), (1.25, 20), (2.0, 32)):
    pixmap = normalized_icon_pixmap(icon, 16, dpr=dpr)
    print(dpr, pixmap.width(), pixmap.devicePixelRatio())
    assert pixmap.width() == expected, (dpr, pixmap.width(), expected)
    assert abs(pixmap.devicePixelRatio() - dpr) < 0.01, (dpr, pixmap.devicePixelRatio())
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR="2", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr[-2000:]


def test_a_handle_without_a_source_is_falsy_like_the_null_icon_it_stands_for(qapp):
    """A paint-time handle must answer the size-hint question the same way the icon it stands for does.

    The toolkit's `Button.sizeHint` asks `if self._icon_unchecked` to choose between an icon-only control and the 36x36
    floor. A bare callable is always truthy, so a source that does not resolve (the suite stubs `resources_rc`) made an
    icon-less button measure as an icon control - measured 2026-12-05: three geometry pins 19 px wide.
    """
    from src.ui.theme.icons import themed_lazy

    blank = themed_lazy("/nonexistent/no.svg")
    assert not blank, "a handle whose source does not resolve must measure like a null QIcon"
    assert blank().isNull()

    real = themed_lazy(GLYPH, QColor("#000000"))
    assert real, "a handle with a real source is an icon"
    assert not real().isNull()


def test_the_apps_glyph_set_is_never_a_raw_qicon():
    """No control may carry the bundled (white) artwork unthemed.

    A raw `QIcon(":/icons/...")` paints the file's own white stroke, which is invisible on every light-theme plate -
    the home page's two link buttons rendered as empty white boxes (2026-12-05). The one exception is the brand
    logo, which is artwork rather than a glyph. `themed_icon` / `themed_lazy` keep the ink a palette token.
    """
    root = Path(__file__).resolve().parents[2]
    offenders: list[str] = []
    for path in sorted((root / "src").rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if ":/icons/icons/" not in line or "logo-v2" in line:
                continue
            if "QIcon(" in line or "addFile(" in line:
                offenders.append(f"{path.relative_to(root)}:{number}: {line.strip()}")
    assert offenders == [], "raw (untinted) app glyphs:\n" + "\n".join(offenders)
