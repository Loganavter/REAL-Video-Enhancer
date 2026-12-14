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

from src.ui.text import typography
from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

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


def test_a_zoomed_view_keeps_its_relative_zoom_and_pan_across_a_mode_switch(surface):
    """The factor is kept RELATIVE to the view rect's fit; sbs -> single doubles the absolute source-pixel scale.

    Measured 2026-12-14: the same number shared by single (whole-pane fit) and sbs (half-pane fit) made 1:1 in sbs
    read as half the relative magnification in single. The mode switch rescales zoom by new_fit / old_fit and scales
    the pan with it, so the same region stays framed; the picture still covers the pane (no gutter).
    """
    surface.set_original(_picture("#804020"))
    surface.set_view_mode("sbs")
    surface.reset_view()
    assert surface.zoom() == pytest.approx(surface._fit_scale())
    sbs_fit = surface._fit_scale()
    surface.set_zoom(1.0)                            # relative = 1.0 / sbs_fit (4x here)
    factor = surface.zoom()
    surface.pan_by(500.0, 0.0)
    assert surface._pan[0] == pytest.approx(500.0), "the half-sized view allowed this pan"

    surface.set_view_mode("single")

    single_fit = surface._fit_scale()
    assert single_fit == pytest.approx(sbs_fit * 2.0)
    assert surface.zoom() == pytest.approx(factor * (single_fit / sbs_fit)), (
        "the relative zoom survives the mode switch")
    assert surface._pan[0] == pytest.approx(1000.0, abs=0.5), "the pan scales with the drawn picture"
    rect = surface._frame_rect()
    assert rect.width() == pytest.approx(1600.0 * surface.zoom(), abs=1.0)
    assert rect.left() <= 0.0 and rect.right() >= surface.width(), f"no gutter: {rect}"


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

    The state is the assertion now: there is no scale plate to read, because the owner removed the fit/1:1 notice
    entirely (measured 2026-12-08) - what the pane must still get right is the fit flag and the derived scale.
    """
    surface.set_original(_picture("#804020"))
    surface.set_view_mode("sbs")
    surface.reset_view()                            # Fit
    assert surface.zoom_is_fit() is True
    assert not hasattr(surface, "_zoom_badge"), "no fit/1:1 notice is painted"

    for mode in ("single", "split", "sbs"):
        surface.set_view_mode(mode)
        assert surface.zoom_is_fit() is True, f"{mode} left the fit flag behind"
        assert surface.zoom() == pytest.approx(surface._fit_scale()), f"{mode} did not re-derive the fit"
        assert surface._pan == [0.0, 0.0], f"{mode} kept a pan from the previous view rect: {surface._pan}"


def test_the_pane_paints_no_fit_or_one_to_one_notice(surface) -> None:
    """The scale plate is gone: no label over the picture says fit, 100 % or 1:1 (measured 2026-12-08).

    The old pin grepped the class source for the deleted attribute NAME; a plate rebuilt under another name passed.
    This reads the pane's own children: a caption with the notice in it fails whichever attribute holds it.
    """
    from PySide6.QtWidgets import QLabel

    surface.set_original(_picture("#804020"))
    surface.reset_view()
    texts = [label.text() for label in surface.findChildren(QLabel)]
    notices = [text for text in texts
               if "fit" in text.lower() or "100%" in text or "1:1" in text]
    assert not notices, f"the pane still paints a scale notice: {notices}"


def test_the_compare_plate_wears_the_app_typography_face_and_size(surface):
    """The one remaining plate is the compare badge, in the app's caption face - not `QLabel`'s inherited font.

    Red before the fix: it came out at the bare application default (9.0 pt measured) instead of the typography
    caption's resolved size. The scale plate this test used to include alongside it is gone (measured 2026-12-08): the
    owner removed the fit/1:1 notice, and `test_the_pane_paints_no_fit_or_one_to_one_notice` pins its absence.
    """
    face = typography.font(typography.CAPTION_PT, bold=True)
    expected = QFontInfo(face)
    label = surface._original_badge
    info = QFontInfo(label.font())
    assert info.family() == expected.family(), f"{label.objectName()} face: {info.family()!r}"
    assert info.pointSizeF() == pytest.approx(expected.pointSizeF(), abs=0.01), (
        f"{label.objectName()} size: {info.pointSizeF()} vs {expected.pointSizeF()}")
