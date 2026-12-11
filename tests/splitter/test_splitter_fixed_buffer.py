"""The preview's color buffer is FIXED to the picture's own pixels, so a splitter drag cannot rebuild it.

`QRhiWidgetPrivate::ensureTexture` (Qt 6.12 `qrhiwidget.cpp`) derives the buffer's size from
`q->size() * devicePixelRatio()` unless `setFixedColorBufferSize` set one, and it sets `needsInit` - the only thing
that makes `paintEvent` call the virtual `initialize()` - exactly when that size CHANGED. A splitter drag resizes the
pane once per pixel, so an unfixed buffer destroys and re-creates the color texture, its depth/stencil buffer, its
render target and every SRB/pipeline built against them at every step. Measured on this tree, a real QRhi under
`LIBGL_ALWAYS_SOFTWARE=1`, the real `MainWindowShell` at 1163x900 with a 1920x1080 picture on the pane, one 60-step
`moveSplitter` gesture: **60 `initialize()` calls** on the unfrozen path against **0** once the size is pinned to the
picture (the method's own docstring in `video_preview.py` carries the wall-clock numbers, including the honest part:
the gesture's time is the settings reflow, so this structural defence does not make it faster on this tree).

What each pin proves:

* **the fixed size is the RENDERER's output size** - it follows a new picture's resolution, a planes descriptor, and
  it is a null QSize before the first picture (a guessed size would stretch a small source onto the pane);
* **a pane resize does not touch it** - it is `widget width`-independent by construction, which is the whole point;
* **the scene's clip rects arrive in the buffer's pixels** - with a fixed buffer the composite scales the buffer onto
  the widget's quad, so a raw framebuffer rectangle (a scissor) has to be stated in buffer pixels while the mvp and
  the HUD stay in pane fractions; the test pins both sides of that split;
* **one 60-step drag re-initialises at most once** - counted on the real shell, both the unfrozen path (which used to
  rebuild per pixel) and a handle-pressed gesture;
* **Qt's own rule, on a display** - a plain `QRhiWidget` re-`initialize()`s on every resize until a fixed size is set
  and not once after. That is the premise the whole file rests on, so it is measured rather than quoted; offscreen
  (no QRhi) it SKIPS, like `test_two_surfaces_rhi.py`.

Run the display arm on a leased Xvfb, never the owner's screen:

    DISPLAY=<leased> QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 RVE_UI_RHI_BACKEND=opengl \\
    python3 -m pytest tests/test_splitter_fixed_buffer.py -q -o addopts="" -p no:cacheprovider
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QSize, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMainWindow, QStackedWidget  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.preview.widgets.video_preview import VideoPreviewSurface  # noqa: E402

#: The geometry every other splitter gate uses (`test_splitter_drag_cost.py`).
WINDOW_SIZE = (1163, 900)
STEPS = 60
#: A picture large enough that its own size is nothing like the pane's: the fixed buffer must be THIS, not the pane's.
CONTENT = (1920, 1080)


def _picture(width: int, height: int, colour: str = "#204060") -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


def _surface(widget_size=(800, 600)) -> VideoPreviewSurface:
    widget = VideoPreviewSurface()
    widget.resize(*widget_size)
    return widget


def _has_rhi(surface: VideoPreviewSurface) -> bool:
    """Whether this platform gave the pane a QRhi at all (offscreen does not: `initialize` logs and returns)."""
    return surface.rhi() is not None


# -- the size is the picture's, never the pane's ----------------------------------------------------------------


def test_the_fixed_size_is_the_pictures_own_pixels(qapp):
    """A new picture states the buffer's size; a pane resize does not, and an empty pane leaves the default."""
    surface = _surface()
    try:
        assert surface.fixedColorBufferSize() == QSize(-1, -1), "before any picture the buffer must follow the widget"

        surface.set_frame(_picture(*CONTENT), media_time=0.0)
        assert surface.fixedColorBufferSize() == QSize(*CONTENT), (
            "the buffer must be fixed to the renderer's output size, not to the pane's 800x600")

        surface.resize(320, 240)
        assert surface.fixedColorBufferSize() == QSize(*CONTENT), (
            "a pane resize must not move the fixed size: that is what stops Qt rebuilding the texture per step")

        surface.set_frame(_picture(1280, 720), media_time=0.5)
        assert surface.fixedColorBufferSize() == QSize(1280, 720), "a new source resolution must be followed"

        surface.set_frame(None)
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "an empty pane must go back to the null size, not keep a stale picture's")
    finally:
        surface.deleteLater()


def test_a_planes_picture_fixes_the_buffer_to_its_descriptor(qapp):
    """A YUV result has three plane textures and no RGBA one: its descriptor is the output size."""
    surface = _surface()
    try:
        width, height = 64, 64
        planes = (bytes(width * height), bytes(width * height // 4), bytes(width * height // 4))
        strides = (width, width // 2, width // 2)
        surface.set_frame_planes(planes, strides, width, height, pts=0.0, format="yuv420p")
        assert surface.fixedColorBufferSize() == QSize(width, height), (
            "the planes path must fix the buffer to the frame descriptor, or a YUV result falls back to the pane size")
    finally:
        surface.deleteLater()


# -- the scene's clip rects are in the buffer's pixels, the mvp stays in pane fractions ---------------------------


def test_the_scene_states_clip_rects_in_the_buffers_pixels(qapp):
    """A fixed buffer is composited onto the widget's quad, so a scissor cannot be `widget pixels * dpr` any more."""
    surface = _surface(widget_size=(640, 180))
    try:
        surface.set_frame(_picture(320, 180), media_time=0.0)
        target = types.SimpleNamespace(pixelSize=lambda: QSize(320, 180))
        scale = surface._scene_rect_scale(target)
        assert scale == pytest.approx((0.5, 1.0)), (
            "a 320x180 buffer in a 640x180 pane is half the width and the same height; the renderer multiplies by "
            f"dpr afterwards, so the scale is per axis and not the uniform dpr ({scale})")

        clip = surface._view_rect()
        scaled = surface._scaled_rect(clip, scale)
        assert (scaled.left(), scaled.top(), scaled.width(), scaled.height()) == pytest.approx(
            (0.0, 0.0, 320.0, 180.0)), "the scaled whole-pane clip must be exactly the buffer, not its left half"

        scene = surface._preview_scene(target)
        assert scene.result_clip == scaled, "the scene must hand the renderer the scaled rect"
        assert scene.result_rect == surface._scaled_rect(surface._frame_rect(), scale), (
            "the rect the renderer intersects against the clip must be in the same space as the clip")
        assert scene.result_mvp == tuple(surface._mvp_floats(surface._frame_rect())), (
            "the mvp is NDC and must stay in PANE fractions: the composite multiplies the buffer back onto the "
            "widget, so any buffer-pixel scaling here would move the picture")
    finally:
        surface.deleteLater()


# -- one gesture, counted -----------------------------------------------------------------------------------------


def _shell(qapp):
    """The real window on the process page, like `test_splitter_drag_cost.py` builds it."""
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(*WINDOW_SIZE)
    window.show()
    for _ in range(10):
        qapp.processEvents()
    stack = window.findChild(QStackedWidget, "stackedWidget")
    assert stack is not None, "the nav page stack is missing"
    stack.setCurrentIndex(("home", "more", "proc", "settings", "download").index("proc"))
    page = shell.procPage_page
    page.generalSettings_page.generalUpscaleContainer.setVisible(True)
    page.processSettingsContainer.setCurrentIndex(0)
    for _ in range(10):
        qapp.processEvents()
    return window, page


def _drag(page, qapp, *, press: bool, steps: int = STEPS) -> list[QSize]:
    """Move the boundary across its range, `processEvents()` after each step; returns the fixed size per step."""
    splitter = page.preview_splitter
    handle = splitter.handle(1)
    body = page.pageScroll.viewport().width()
    lo = page._column_floor_px()
    hi = body - splitter.handleWidth() - 320
    if press:
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
        qapp.processEvents()
    sizes = []
    try:
        for step in range(steps):
            splitter.moveSplitter(int(round(lo + (hi - lo) * (step + 1) / steps)), 1)
            qapp.processEvents()
            sizes.append(page.procPage.findChild(VideoPreviewSurface).fixedColorBufferSize())
    finally:
        if press:
            QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
            qapp.processEvents()
    return sizes


def test_a_60_step_drag_reinitialises_the_preview_at_most_once(qapp, monkeypatch):
    """The gesture that used to rebuild the buffer per pixel: at most ONE `initialize()`, and a constant fixed size.

    The count is taken on the class before the shell builds its pane. Offscreen Qt never reaches `initialize` (there
    is no QRhi), so the count there is 0 and the pin is the INVARIANT that makes Qt skip the rebuild: the fixed size
    is the picture's and it does not move. On a display the same test counts the calls: 0..1 against 60 for the
    unfixed buffer (measured on this tree, `video_preview.py::_sync_fixed_color_buffer`).
    """
    calls: list[QSize] = []
    original = VideoPreviewSurface.initialize

    def counted(self, command_buffer):
        calls.append(self.fixedColorBufferSize())
        return original(self, command_buffer)

    monkeypatch.setattr(VideoPreviewSurface, "initialize", counted)

    window, page = _shell(qapp)
    surface = page.procPage.findChild(VideoPreviewSurface)
    try:
        surface.set_frame(_picture(*CONTENT), media_time=0.0)
        for _ in range(6):
            qapp.processEvents()
        assert surface.fixedColorBufferSize() == QSize(*CONTENT), (
            "the pane must be pinned to the picture before the gesture is measured")
        calls.clear()

        for press in (False, True):
            calls.clear()
            sizes = _drag(page, qapp, press=press)
            assert len(sizes) == STEPS
            assert set(sizes) == {QSize(*CONTENT)}, (
                f"the fixed size moved during the drag (saw {sorted({(s.width(), s.height()) for s in sizes})}): "
                "a resize that changes it re-enters Qt's rebuild branch, which is the cost this pins")
            assert len(calls) <= 1, (
                f"the drag re-initialised the preview {len(calls)} times (press={press}); a fixed buffer must not "
                "re-enter the rebuild branch at all, and the unfixed one did it once per pixel (60)")
    finally:
        window.close()


# -- the premise, measured on Qt itself --------------------------------------------------------------------------


def test_qt_reinitialises_a_following_buffer_on_every_resize_and_a_fixed_one_never(qapp):
    """Qt's own rule, so the strategy is not resting on a quotation: resize the buffer, count `initialize()`.

    Skips on a platform without QRhi (offscreen), like `test_two_surfaces_rhi.py`: a null result there is the honest
    answer, not a failure.
    """
    from PySide6.QtWidgets import QRhiWidget

    calls: list[tuple[int, int]] = []

    class Probe(QRhiWidget):
        def initialize(self, command_buffer):  # noqa: N802 - Qt spelling
            calls.append((self.width(), self.height()))

        def render(self, command_buffer):  # noqa: N802 - Qt spelling
            pass

    probe = Probe()
    probe.resize(320, 240)
    probe.show()
    try:
        for _ in range(10):
            qapp.processEvents()
        if not calls:
            pytest.skip("no QRhi on this platform - run on a lease display")

        calls.clear()
        for width in range(340, 440, 10):
            probe.resize(width, 240)
            for _ in range(4):
                qapp.processEvents()
        followed = len(calls)
        if followed == 0:
            pytest.skip("the widget did not paint after a resize on this platform - run on a lease display")

        probe.setFixedColorBufferSize(QSize(320, 240))
        for _ in range(6):
            qapp.processEvents()
        calls.clear()
        for width in range(440, 540, 10):
            probe.resize(width, 240)
            for _ in range(4):
                qapp.processEvents()
        fixed = len(calls)

        assert followed == 10, f"ten resizes of a widget-following buffer gave {followed} initialize() calls"
        assert fixed == 0, (
            f"a fixed buffer was re-initialised {fixed} times by ten resizes: the structural defence this file pins "
            "does not hold on this Qt")
    finally:
        probe.close()
        probe.deleteLater()
