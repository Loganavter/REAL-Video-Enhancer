"""The view rect decides the fit, so every mode change must re-settle zoom and pan - and the plates must say so.

Measured 2026-12-08 against the pane: `_view_rect()` flips between the whole pane and the right half on
`_pair_on_screen()`, and `_fit_scale()` follows it, but `set_view_mode` and the source half's arrival/leaving never
re-derived the fit or re-clamped `_pan` (`_clamp_pan` ran only on a wheel or a drag). A zoom factor that equalled the
NEW fit therefore stayed off-centre with a gutter: sbs at 2x, panned 150, then `single` drew the picture 150 px in
from the left although it was exactly pane-sized.

Pinned here:

* a fitted view stays fitted (and the scale plate says ``Fit``) across sbs -> single -> split -> sbs;
* a zoomed view keeps its factor across a mode switch and only its pan is clamped to the new view rect;
* the pair appearing/leaving re-clamps the pan the same way;
* both over-picture plates wear ``typography``'s face/size, and the zoom plate states the drawn scale
  (``Fit`` / ``100%`` / ``2.0x``).

Offscreen geometry and fonts only; the rendered pixels are the supervisor's live proof.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtGui import QColor, QFontInfo, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.ui import typography  # noqa: E402
from src.ui.widgets.video_preview import VideoPreviewSurface  # noqa: E402

PANE_SIZE = (800, 600)
FRAME_SIZE = (1600, 900)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _picture(colour: str = "#204060") -> QImage:
    image = QImage(FRAME_SIZE[0], FRAME_SIZE[1], QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


@pytest.fixture()
def surface():
    _app()
    widget = VideoPreviewSurface()
    widget.resize(*PANE_SIZE)
    widget.set_frame(_picture())
    return widget


def test_a_zoomed_sbs_view_keeps_its_factor_and_is_clamped_to_the_new_view(surface):
    """The reported side-gutter case at the arithmetic level: the factor is kept, the pan is not.

    Red before the fix: `set_view_mode("single")` left `_pan[0] = 150` although the 1600 px picture at 0.5 exactly
    fills the 800 px pane, so `_frame_rect()` started at x = 150 and put a gutter on the left.
    """
    surface.set_original(_picture("#804020"))
    surface.set_view_mode("sbs")
    surface.reset_view()
    sbs_fit = surface.zoom()
    assert sbs_fit == pytest.approx(surface._fit_scale())
    surface.set_zoom(sbs_fit * 2.0)                 # in `single` this factor IS the fit
    factor = surface.zoom()
    surface.pan_by(150.0, 0.0)
    assert surface._pan[0] == pytest.approx(150.0), "the half-sized view allowed this pan"

    surface.set_view_mode("single")

    assert surface.zoom() == pytest.approx(factor), "a zoomed view keeps its factor across a mode switch"
    assert surface.zoom() == pytest.approx(surface._fit_scale()), "here the kept factor equals the new fit"
    assert surface._pan[0] == pytest.approx(0.0, abs=0.5), f"and the pan is clamped: {surface._pan}"
    rect = surface._frame_rect()
    assert rect.left() >= -0.5 and rect.right() <= surface.width() + 0.5, f"the picture stays inside the pane: {rect}"


def test_the_pair_leaving_the_screen_re_clamps_the_pan(surface):
    """`sbs` falls back to the whole pane when the source leaves; the pan earned in the half must be re-clamped.

    Red before the fix: pan 500 was legal in the half (drawn 1600 in 400) and stayed after the pair left, where the
    whole-pane maximum is 400 - a 100 px gutter.
    """
    surface.set_view_mode("sbs")
    surface.set_original(_picture("#804020"))
    surface.set_zoom(1.0)
    surface.pan_by(500.0, 0.0)
    assert surface._pan[0] == pytest.approx(500.0)

    surface.set_original(None)                      # the pair leaves; `_view_rect` becomes the whole pane

    assert surface._pan[0] <= 400.0 + 0.5, f"the pan is clamped to the new view rect: {surface._pan}"
    rect = surface._frame_rect()
    assert rect.left() <= 0.5, f"no gutter on the left: {rect}"
    assert rect.right() >= surface.width() - 0.5, f"and the picture still covers the pane: {rect}"


def test_a_fitted_view_stays_fitted_across_single_split_and_sbs(surface):
    """The reported sequence, read through the plate: sbs + Fit, then single, split, sbs - still Fit, still centred.

    Red before the fix only where the state is missing: there was no scale plate at all (`_zoom_badge`), so the
    assertion that names the readout cannot even be evaluated.
    """
    surface.set_original(_picture("#804020"))
    surface.set_view_mode("sbs")
    surface.reset_view()                            # Fit
    assert surface.zoom_is_fit() is True
    assert surface._zoom_badge.text() == "Fit"

    for mode in ("single", "split", "sbs"):
        surface.set_view_mode(mode)
        assert surface.zoom_is_fit() is True, f"{mode} left the fit flag behind"
        assert surface.zoom() == pytest.approx(surface._fit_scale()), f"{mode} did not re-derive the fit"
        assert surface._pan == [0.0, 0.0], f"{mode} kept a pan from the previous view rect: {surface._pan}"
        assert surface._zoom_badge.text() == "Fit"


def test_the_zoom_plate_states_the_scale_the_picture_is_drawn_at(surface):
    """`Fit` while fitted, `100%` at 1:1, the factor otherwise - and no plate over an empty pane.

    Red before the fix: there was no zoom plate (`AttributeError`), and the original badge carried QLabel's own point
    size instead of the app's caption face.
    """
    badge = surface._zoom_badge
    assert badge.isHidden() is False, "a picture is on screen: the scale plate is up"
    assert badge.text() == "Fit", "the opening view is the fitted one"

    surface.set_zoom(2.0)
    assert badge.text() == "2.0x"

    surface.reset_view(actual_size=True)
    assert surface.zoom_is_fit() is False
    assert badge.text() == "100%"

    surface.reset_view()
    assert badge.text() == "Fit"

    surface.set_frame(None)
    assert badge.isHidden() is True, "an empty pane states no scale"


def test_both_plates_wear_the_app_typography_face_and_size(surface):
    """One family for both plates, from `src/ui/typography.py` - not `QLabel`'s inherited font.

    Red before the fix: the original badge came out at the bare application default (9.0 pt measured) instead of the
    typography caption's resolved size, and the zoom plate did not exist.
    """
    face = typography.font(typography.CAPTION_PT, bold=True)
    expected = QFontInfo(face)
    for label in (surface._original_badge, surface._zoom_badge):
        info = QFontInfo(label.font())
        assert info.family() == expected.family(), f"{label.objectName()} face: {info.family()!r}"
        assert info.pointSizeF() == pytest.approx(expected.pointSizeF(), abs=0.01), (
            f"{label.objectName()} size: {info.pointSizeF()} vs {expected.pointSizeF()}")
