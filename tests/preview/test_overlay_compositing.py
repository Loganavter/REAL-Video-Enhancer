"""RHI overlay compositing for the preview bars, and the per-frame logging gates the hot path relies on.

Offscreen and GPU-free. A pane that exposes ``set_overlay_layers`` (the real ``VideoPreviewSurface``) makes the
bars render offscreen and pass small RGBA layers to the pane's RHI pass. This pins the composition contract: the
frame clock repaints the dynamic time/timeline over the cached plate, and the decoder trace / scrub-apply lines stay
at level >= 2 instead of being written per frame at the default level 1.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.theme import ThemeManager  # noqa: E402

from src.preview.widgets.controls import PreviewControls  # noqa: E402
from src.preview.state import (  # noqa: E402
    PreviewBackendKind,
    PreviewPhase,
    PreviewState,
)
from src.preview.transport import telemetry  # noqa: E402
from src.preview.transport.relay import FrameRelay  # noqa: E402


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _toolkit_palette():
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT

    theme = ThemeManager.get_instance()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(FLUENT_LIGHT, FLUENT_DARK)
    yield theme
    theme._light_palette, theme._dark_palette = previous


class _OverlayPane(QWidget):
    """A bare widget implementing the one pane seam: ``set_overlay_layers``."""

    def __init__(self) -> None:
        super().__init__()
        self.layers: list[tuple] = []
        self.calls = 0

    def set_overlay_layers(self, layers) -> None:
        self.layers = list(layers)
        self.calls += 1


def _playing(playhead: float) -> PreviewState:
    return PreviewState(
        phase=PreviewPhase.PLAYING, not_ready=False, backend=PreviewBackendKind.QUEUE_FILE,
        mode="sbs", has_pair=True, playhead=playhead, picture=True, played=playhead,
        produced=4.0, duration=4.0, fps=60.0, source_frames=240, frames_done=240,
        output_frames=240, seek_ceiling=4.0,
    )


def _layer(layers, key: str):
    for entry in layers:
        if entry[0] == key:
            return entry
    return None


def test_a_plain_widget_pane_keeps_the_raster_controls():
    _app()
    pane = QWidget()
    pane.resize(621, 721)
    controls = PreviewControls(pane, pane=pane)
    assert controls.enable_surface_compositing() is False
    assert controls.updatesEnabled() is True, "a plain pane is not a QRhiWidget: raster painting stays on"


def test_overlay_compositing_publishes_bar_layers_and_repaints_the_clock_offscreen():
    app = _app()
    pane = _OverlayPane()
    pane.resize(900, 600)
    pane.show()
    controls = PreviewControls(pane, pane=pane)
    controls.set_state(_playing(0.0))
    assert controls.enable_surface_compositing() is True
    app.processEvents()

    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None, f"no bottom bar layer was published: {pane.layers}"
    _key, image, rect, generation = bottom
    assert isinstance(image, QImage) and not image.isNull()
    assert image.width() == round(rect.width() * pane.devicePixelRatioF())
    assert image.height() == round(rect.height() * pane.devicePixelRatioF())
    assert any(image.pixelColor(x, y).alpha() > 0 for y in range(0, image.height(), 7)
               for x in range(0, image.width(), 31)), "the offscreen bar layer is empty"

    before = image
    before_generation = generation
    controls.apply_clock(_playing(2.0))
    app.processEvents()
    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _key, after, _rect, after_generation = bottom
    assert after_generation > before_generation, "a clock-only state did not refresh the overlay layer"
    assert after != before, "the time readout / timeline repaint did not change the composed layer"
    assert controls.time_text.text().startswith("0:02.000")


def test_decoder_traces_stay_at_level_two(monkeypatch):
    captured: list[tuple[str, str]] = []
    previous = telemetry._writer
    telemetry.set_writer(lambda line, which: captured.append((line, which)))
    try:
        relay = FrameRelay(lambda _frame: None, report_event="queue decoder")
        monkeypatch.setenv(telemetry.ENV_NAME, "1")
        relay.report("pump n=1")
        assert captured == [], "a per-frame decoder trace was written at the default level 1"
        monkeypatch.setenv(telemetry.ENV_NAME, "2")
        relay.report("pump n=1")
        assert any("preview: queue decoder what=\"pump n=1\"" in line for line, _ in captured), captured
    finally:
        telemetry.set_writer(previous)


def test_clock_only_scrub_apply_is_recorded_but_not_logged_at_level_one(monkeypatch):
    app = _app()
    captured: list[tuple[str, str]] = []
    previous = telemetry._writer
    telemetry.set_writer(lambda line, which: captured.append((line, which)))
    try:
        monkeypatch.setenv(telemetry.ENV_NAME, "1")
        from src.preview.widgets.timeline import PreviewTimeline

        timeline = PreviewTimeline()
        timeline.resize(400, 24)
        timeline.show()
        app.processEvents()
        timeline.set_state(_playing(1.0))
        timeline._state = _playing(2.0)
        timeline._note_apply(_playing(2.0), before_value=0, before_fill=0.0)
        assert any(entry["kind"] == "apply" for entry in timeline.scrub_report()["recent"]), (
            "the control's own scrub report lost its apply record")
        assert not any("preview: scrub apply " in line for line, _ in captured), (
            "the per-frame scrub apply line was written at level 1")
        monkeypatch.setenv(telemetry.ENV_NAME, "2")
        timeline._note_apply(_playing(2.5), before_value=0, before_fill=0.0)
        assert any("preview: scrub apply " in line for line, _ in captured), captured
    finally:
        telemetry.set_writer(previous)
