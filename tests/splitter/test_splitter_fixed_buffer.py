"""The preview's QRhi color buffer FOLLOWS the widget (the device-pixel target), never the picture.

`_sync_fixed_color_buffer` keeps a null fixed size so `QRhiWidgetPrivate::ensureTexture` derives the target from
`q->size() * devicePixelRatio()` - the widget's device surface. The picture is a texture at its own pixel size and the
camera is expressed in widget pixels; pinning the target to the picture made Qt composite the buffer onto the widget's
quad and turned a native view into a constant smooth downscale (live finding 2026-12-14: a 1440x1080 buffer in a
500x374 pane at 1:1 read as a smear). The earlier picture-sized pin bought zero `initialize()` calls on a 60-step
splitter drag, and that trade is deliberately reversed: a resize of the following buffer re-enters `initialize()`.

What each pin proves:

* **the buffer is never pinned to the picture** - a picture, a planes descriptor, a pane resize and a clear all leave
  `fixedColorBufferSize()` at the null QSize (-1, -1), and a stale fixed size is cleared on the next frame;
* **the scene's clip rects follow the target's pixel size** - `_scene_rect_scale` converts widget pixels to the
  target's pixels per axis while the mvp stays in pane fractions; with a following buffer the scale is 1;
* **one 60-step drag keeps the buffer following the widget** - counted on the real shell, at most one `initialize()`
  per resize step and never a picture-sized fixed buffer;
* **Qt's own rule, on a display** - a plain `QRhiWidget` re-`initialize()`s on every resize until a fixed size is set
  and not once after. That is the premise behind the follow-widget contract, so it is measured rather than quoted;
  offscreen (no QRhi) it SKIPS, like `test_two_surfaces_rhi.py`.

Run the display arm on a leased Xvfb, never the user's screen:

    DISPLAY=<leased> QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 RVE_UI_RHI_BACKEND=opengl \\
    python3 -m pytest tests/splitter/test_splitter_fixed_buffer.py -q -o addopts="" -p no:cacheprovider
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


def test_the_buffer_follows_the_widget_not_the_picture(qapp):
    """A picture never pins the buffer: the target stays the widget's device surface at every resolution and clear."""
    surface = _surface()
    try:
        assert surface.fixedColorBufferSize() == QSize(-1, -1), "before any picture the buffer must follow the widget"

        # Even a stale fixed size (from the retired picture-sized contract) is cleared on the next frame.
        surface.setFixedColorBufferSize(QSize(*CONTENT))
        assert surface.fixedColorBufferSize() == QSize(*CONTENT)
        surface.set_frame(_picture(*CONTENT), media_time=0.0)
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "the buffer must follow the widget, not the 1920x1080 picture's own pixel size")

        surface.resize(320, 240)
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "a pane resize must keep the buffer following the widget")

        surface.set_frame(_picture(1280, 720), media_time=0.5)
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "a new source resolution must not pin the buffer either")

        surface.set_frame(None)
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "an empty pane must stay on the follow-widget null size")
    finally:
        surface.deleteLater()


def test_a_planes_picture_keeps_the_buffer_following_the_widget(qapp):
    """A YUV result has three plane textures at the descriptor size; the color buffer still follows the widget."""
    surface = _surface()
    try:
        width, height = 64, 64
        planes = (bytes(width * height), bytes(width * height // 4), bytes(width * height // 4))
        strides = (width, width // 2, width // 2)
        surface.set_frame_planes(planes, strides, width, height, pts=0.0, format="yuv420p")
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "the planes path must not pin the color buffer to the frame descriptor")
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
    from sli_ui_toolkit.managers import UiScale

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


def test_a_60_step_drag_keeps_the_buffer_following_the_widget(qapp, monkeypatch):
    """A splitter drag resizes the following buffer: at most one `initialize()` per step, never a picture pin.

    The count is taken on the class before the shell builds its pane. Offscreen Qt never reaches `initialize` (there
    is no QRhi), so the count there is 0; the pin is the INVARIANT the device-pixel target rests on: every drag step
    leaves `fixedColorBufferSize()` at the null QSize (follow the widget), and a resize step never triggers more than
    one re-initialise. On a display the following buffer is expected to re-init as the target changes size.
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
        assert surface.fixedColorBufferSize() == QSize(-1, -1), (
            "the pane buffer must keep following the widget before the gesture is measured")
        calls.clear()

        for press in (False, True):
            calls.clear()
            sizes = _drag(page, qapp, press=press)
            assert len(sizes) == STEPS
            assert set(sizes) == {QSize(-1, -1)}, (
                f"the buffer stopped following the widget during the drag (saw "
                f"{sorted({(s.width(), s.height()) for s in sizes})}): a picture-sized pin is the device-pixel "
                "target regression")
            assert len(calls) <= STEPS, (
                f"the drag re-initialised the preview {len(calls)} times over {STEPS} steps (press={press}); "
                "a follow-widget resize re-enters initialize at most once per step")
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
