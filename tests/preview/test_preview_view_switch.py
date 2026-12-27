"""The view rect decides the fit, so every mode change must re-settle zoom and pan - and the plates must say so.

Measured 2026-12-08 against the pane: `_view_rect()` flips between the whole pane and the right half on
`_pair_on_screen()`, and `_fit_scale()` follows it, but `set_view_mode` and the source half's arrival/leaving never
re-derived the fit or re-clamped `_pan` (`_clamp_pan` ran only on a wheel or a drag). A zoom factor that equalled the
NEW fit therefore stayed off-centre with a gutter: sbs at 2x, panned 150, then `single` drew the picture 150 px in
from the left although it was exactly pane-sized.

Pinned here (2026-12-27: absolute source-pixel zoom, so mode/pair timing cannot rescale the factor):

* a fitted view stays fitted across sbs -> single -> split -> sbs;
* a zoomed view keeps its absolute factor across a mode switch and only its pan is clamped to the new view rect;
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
from src.preview.source_register import ResultPicture, SourcePicture  # noqa: E402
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


def test_a_zoomed_view_keeps_its_absolute_zoom_and_clamps_pan_across_a_mode_switch(surface):
    """Zoom is an ABSOLUTE source-pixel scale (2026-12-27); sbs -> single keeps 1:1 and clamps the pan.

    The earlier relative-to-fit ratio (new_fit / old_fit) keyed on `_pair_on_screen()` made the view depend on
    whether the SBS pair was already present at the mode switch or arrived right after it, and left `_zoom_target`
    stale. Keeping the absolute factor makes 1:1 mean native pixels in every mode and makes the final view
    independent of pair-arrival timing; the pan is clamped to the new view rect so there is no gutter.
    """
    surface.set_original(_picture("#804020"))
    surface.set_view_mode("sbs")
    surface.reset_view()
    assert surface.zoom() == pytest.approx(surface._fit_scale())
    sbs_fit = surface._fit_scale()
    surface.set_zoom(1.0)
    factor = surface.zoom()
    surface.pan_by(500.0, 0.0)
    assert surface._pan[0] == pytest.approx(500.0), "the half-sized view allowed this pan"

    surface.set_view_mode("single")

    single_fit = surface._fit_scale()
    assert single_fit == pytest.approx(sbs_fit * 2.0)
    assert surface.zoom() == pytest.approx(factor), "the absolute source-pixel zoom survives the mode switch"
    assert surface._zoom_target == pytest.approx(factor), "the target stays in sync"
    assert surface._pan[0] == pytest.approx(400.0, abs=0.5), "the pan is clamped to the whole-pane bounds"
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

    The state is the assertion now: there is no scale plate to read, because the user removed the fit/1:1 notice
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


def test_the_final_view_is_independent_of_pair_arrival_timing(surface):
    """The same start `single` manual 1:1+pan and end `sbs` with a pair must reach the same zoom/pan (2026-12-27).

    The SBS pair flips `_view_rect` from the whole pane to the right half and halves `_fit_scale`. Applying the mode
    ratio at `set_view_mode` but not on pair arrival made those two paths end in different views and left
    `_zoom_target` stale. With absolute source-pixel zoom and pan clamping at both writers, the final view matches.
    """
    pair = SourcePicture(moment=1.0, picture=_picture("#804020"), origin="decoder", generation=0)

    def start():
        widget = VideoPreviewSurface()
        widget.resize(*PANE_SIZE)
        widget.set_result(ResultPicture(moment=1.0, picture=_picture(), generation=0))
        widget.set_zoom(1.0)
        widget.pan_by(200.0, 0.0)
        return widget

    early = start()
    early.set_source(pair)                      # pair present BEFORE the mode switch
    early.set_view_mode("sbs")

    late = start()
    late.set_view_mode("sbs")                   # pair arrives AFTER the mode switch
    late.set_source(pair)

    for widget in (early, late):
        assert widget.zoom() == pytest.approx(1.0), "1:1 is real source-pixel scale in sbs too"
        assert widget._zoom_target == pytest.approx(1.0), "no stale fit in the wheel target"
        assert widget._zoom_is_fit is False
        assert widget._pan == pytest.approx(late._pan), (
            f"pair timing must not change the final pan: early={early._pan}, late={late._pan}")
        assert widget._frame_rect() == late._frame_rect()

    # Repeated toggles across all three modes never rescale the factor or emit a spurious zoomChanged.
    events: list[float] = []
    late.zoomChanged.connect(events.append)
    for mode in ("single", "split", "sbs", "single", "split"):
        late.set_view_mode(mode)
        assert late.zoom() == pytest.approx(1.0), f"{mode} changed the absolute zoom"
        assert late._zoom_target == pytest.approx(1.0), f"{mode} left a stale wheel target"
    assert events == [], f"a manual mode switch must not emit zoomChanged: {events}"


def test_mode_switches_and_pair_changes_keep_the_wheel_target_and_pan_bounds(surface):
    """Fitted views stay fitted with target derived from the fit; manual views keep target == zoom and a legal pan."""
    events: list[float] = []
    surface.zoomChanged.connect(events.append)
    surface.set_result(ResultPicture(moment=1.0, picture=_picture(), generation=0))
    pair = SourcePicture(moment=1.0, picture=_picture("#804020"), origin="decoder", generation=0)

    surface.set_zoom(2.0)
    surface.pan_by(100.0, 0.0)
    assert surface._zoom_target == pytest.approx(2.0)
    events.clear()

    for mode in ("sbs", "split", "single"):
        surface.set_view_mode(mode)
        assert surface.zoom() == pytest.approx(2.0)
        assert surface._zoom_target == pytest.approx(2.0)
        max_x, _ = surface._pan_limits()
        assert abs(surface._pan[0]) <= max_x + 0.5, f"{mode}: pan outside its bounds"
    assert events == [], f"manual switches emitted zoomChanged: {events}"

    surface.set_source(pair)
    surface.set_view_mode("sbs")
    surface.reset_view()
    assert surface.zoom_is_fit() is True
    assert surface._zoom_target == pytest.approx(surface._fit_scale())
    assert surface._pan == [0.0, 0.0]
    for mode in ("single", "split", "sbs"):
        surface.set_view_mode(mode)
        assert surface.zoom_is_fit() is True
        assert surface._zoom_target == pytest.approx(surface._fit_scale())
        assert surface._pan == [0.0, 0.0], f"{mode}: a fitted view keeps no pan"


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
