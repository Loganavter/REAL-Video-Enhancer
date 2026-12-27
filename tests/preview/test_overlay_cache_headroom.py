"""Overlay cache headroom: persistent buffers, pixel identity, and skipped redundant uploads.

Offscreen and GPU-free, like `test_overlay_compositing.py`. The existing overlay contract is the read-only oracle:
this file adds the cache-headroom checks around it:

* the new persistent bottom-bar buffers produce byte-identical RGBA8888 layers to the old
  copy + paint-dynamic + convert path at the current DPR (run under `QT_SCALE_FACTOR=2` as well);
* a clock state whose rendered time/timeline pixels did not change publishes no new generation and does not render;
* a real time or timeline change still publishes a new generation and different pixels;
* hidden/empty bars keep the same layer-key contract, and a plain QWidget pane keeps the raster path;
* the RHI overlay renderer does not re-upload a texture or rewrite an unchanged mvp uniform when the layer's
  generation/mvp did not move.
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

from PySide6.QtCore import QRectF, QSize, Qt  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.theme import ThemeManager  # noqa: E402

from src.preview.widgets.controls import PreviewControls  # noqa: E402
from src.preview.state import (  # noqa: E402
    PreviewBackendKind,
    PreviewPhase,
    PreviewState,
)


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


def _playing(playhead: float, *, produced: float = 4.0, duration: float = 4.0,
             played: float | None = None) -> PreviewState:
    return PreviewState(
        phase=PreviewPhase.PLAYING, not_ready=False, backend=PreviewBackendKind.QUEUE_FILE,
        mode="sbs", has_pair=True, playhead=playhead, picture=True,
        played=playhead if played is None else played,
        produced=produced, duration=duration, fps=60.0, source_frames=240, frames_done=240,
        output_frames=240, seek_ceiling=duration,
    )


def _layer(layers, key: str):
    for entry in layers:
        if entry[0] == key:
            return entry
    return None


def _controls(initial: PreviewState | None = None):
    app = _app()
    pane = _OverlayPane()
    pane.resize(900, 600)
    pane.show()
    controls = PreviewControls(pane, pane=pane)
    controls.set_state(initial if initial is not None else _playing(0.0))
    assert controls.enable_surface_compositing() is True
    app.processEvents()
    return app, pane, controls


def _old_layer_image(controls: PreviewControls, key: str) -> QImage:
    """The pre-cache rendering path for one layer, reproduced with the widget's own paint helpers."""
    if key == "bottom":
        widget = controls.bottom_bar
        controls._settle_overlay_widget(widget)
        base = controls._new_overlay_image(widget)
        painter = QPainter(base)
        try:
            controls._paint_overlay_tree(
                widget, widget, painter,
                skip_ids=frozenset({id(controls.time_text), id(controls.timeline)}))
        finally:
            painter.end()
        image = base.copy()
        image.setDevicePixelRatio(float(widget.devicePixelRatioF() or 1.0))
        painter = QPainter(image)
        try:
            for dynamic in (controls.time_text, controls.timeline):
                controls._paint_overlay_tree(dynamic, controls.bottom_bar, painter)
        finally:
            painter.end()
        return image.convertToFormat(QImage.Format.Format_RGBA8888)
    widget = controls if key == "full" else controls.top_bar
    controls._settle_overlay_widget(widget)
    image = controls._new_overlay_image(widget)
    painter = QPainter(image)
    try:
        controls._paint_overlay_tree(widget, widget, painter)
    finally:
        painter.end()
    return image.convertToFormat(QImage.Format.Format_RGBA8888)


def _assert_pixel_identical(actual: QImage, expected: QImage, label: str) -> None:
    assert actual.format() == QImage.Format.Format_RGBA8888, f"{label}: format is not RGBA8888"
    assert expected.format() == QImage.Format.Format_RGBA8888
    assert actual.size() == expected.size(), f"{label}: {actual.size()} != {expected.size()}"
    assert actual.devicePixelRatioF() == pytest.approx(expected.devicePixelRatioF())
    assert bytes(actual.constBits()) == bytes(expected.constBits()), (
        f"{label}: the cached layer pixels differ from the old rendering path")


def test_persistent_layers_are_pixel_identical_to_the_old_path_at_dpr_1_and_2():
    """Run under `QT_SCALE_FACTOR=2` too: the same bytes, at the pane's actual DPR."""
    app, pane, controls = _controls(_playing(0.0))
    dpr = float(controls.bottom_bar.devicePixelRatioF() or 1.0)
    assert dpr == pytest.approx(float(pane.devicePixelRatioF() or 1.0))

    # Render the layer and the reference back-to-back with no event-loop turn between them, so an asynchronous
    # theme/animation tick from an earlier test in the full suite cannot land between the two snapshots.
    controls._refresh_overlay_now("top", "bottom")
    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _key, image, rect, _generation = bottom
    assert image.width() == round(rect.width() * dpr)
    assert image.height() == round(rect.height() * dpr)
    _assert_pixel_identical(image, _old_layer_image(controls, "bottom"), "initial bottom")

    top = _layer(pane.layers, "top")
    assert top is not None
    _assert_pixel_identical(top[1], _old_layer_image(controls, "top"), "initial top")

    controls.apply_clock(_playing(2.0))
    app.processEvents()
    controls._refresh_overlay_now("bottom")
    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _assert_pixel_identical(bottom[1], _old_layer_image(controls, "bottom"), "clock bottom")

    # The full pane (unprocessed plate) is also the same old path.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=4.0, produced=0.0, playhead=0.0))
    app.processEvents()
    controls._refresh_overlay_now("full")
    full = _layer(pane.layers, "full")
    assert full is not None
    _assert_pixel_identical(full[1], _old_layer_image(controls, "full"), "full unprocessed")


def test_unchanged_clock_pixels_do_not_render_or_publish_a_new_generation(monkeypatch):
    app, pane, controls = _controls(_playing(0.0))
    controls.apply_clock(_playing(2.0))
    app.processEvents()
    before = _layer(pane.layers, "bottom")
    assert before is not None
    before_generation = before[3]
    before_image = before[1]
    calls_before = pane.calls

    render_calls: list[int] = []
    original_render = controls._render_bottom_overlay

    def counting_render():
        render_calls.append(1)
        return original_render()

    monkeypatch.setattr(controls, "_render_bottom_overlay", counting_render)

    # 2.0001 s formats to the same 0:02.000 readout and the same timeline track value: identical pixels.
    controls.apply_clock(_playing(2.0001))
    app.processEvents()
    assert controls.time_text.text().startswith("0:02.000")
    assert render_calls == [], "an unchanged rendered clock state re-rendered the bottom layer"
    assert pane.calls == calls_before, "an unchanged rendered clock state republished the layer"
    after = _layer(pane.layers, "bottom")
    assert after is not None
    assert after[3] == before_generation
    assert after[1] == before_image

    # The exact same state is also a no-op.
    controls.apply_clock(_playing(2.0001))
    app.processEvents()
    assert render_calls == []
    assert pane.calls == calls_before
    assert _layer(pane.layers, "bottom")[3] == before_generation


def test_a_real_clock_change_still_changes_content_and_generation(monkeypatch):
    app, pane, controls = _controls(_playing(0.0))
    first = _layer(pane.layers, "bottom")
    assert first is not None
    first_image, first_generation = first[1], first[3]

    controls.apply_clock(_playing(3.0))
    app.processEvents()
    second = _layer(pane.layers, "bottom")
    assert second is not None
    assert second[3] > first_generation, "a real clock change did not bump the bottom layer generation"
    assert second[1] != first_image, "the time readout change did not change the layer pixels"
    assert controls.time_text.text().startswith("0:03.000")
    _assert_pixel_identical(second[1], _old_layer_image(controls, "bottom"), "time-change bottom")

    # Same time text, different produced band: a timeline-only real change still bumps and changes pixels.
    controls.apply_clock(_playing(3.0, produced=2.0))
    app.processEvents()
    third = _layer(pane.layers, "bottom")
    assert third is not None
    assert third[3] > second[3], "a real timeline change did not bump the bottom layer generation"
    assert third[1] != second[1], "the produced band change did not change the layer pixels"
    assert controls.time_text.text().startswith("0:03.000")
    _assert_pixel_identical(third[1], _old_layer_image(controls, "bottom"), "timeline-change bottom")


def test_hidden_and_empty_bars_keep_the_layer_key_contract():
    app, pane, controls = _controls(_playing(0.0))
    keys = [entry[0] for entry in pane.layers]
    assert keys == ["top", "bottom"], keys

    controls.top_bar.hide()
    controls._refresh_overlay_now("top", "bottom")
    app.processEvents()
    assert _layer(pane.layers, "top") is None
    assert _layer(pane.layers, "bottom") is not None

    controls.bottom_bar.hide()
    controls._refresh_overlay_now("top", "bottom")
    app.processEvents()
    assert pane.layers == [], "a hidden empty bar left a layer behind"

    controls.bottom_bar.show()
    controls._refresh_overlay_now("bottom")
    app.processEvents()
    assert [entry[0] for entry in pane.layers] == ["bottom"]

    # An unprocessed pane publishes only the full-screen plate, exactly as before.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=4.0, produced=0.0, playhead=0.0))
    app.processEvents()
    assert [entry[0] for entry in pane.layers] == ["full"]


def test_a_plain_widget_pane_keeps_the_qwidget_raster_path():
    _app()
    pane = QWidget()
    pane.resize(621, 721)
    controls = PreviewControls(pane, pane=pane)
    controls.set_state(_playing(1.0))
    assert controls.enable_surface_compositing() is False
    assert controls.updatesEnabled() is True, "a plain pane must stay on the raster path"
    assert controls.time_text.text().startswith("0:01.000")


# -- the renderer's generation gate ----------------------------------------------------------------


class _FakeTexture:
    def __init__(self, fmt, size: QSize) -> None:
        self.format = fmt
        self._size = size
        self.created = True
        self.destroyed = False

    def size(self) -> QSize:
        return self._size

    def create(self) -> bool:
        self.created = True
        return True

    def destroy(self) -> None:
        self.destroyed = True


class _FakeSampler:
    def __init__(self, *_args) -> None:
        self.created = False
        self.destroyed = False

    def create(self) -> bool:
        self.created = True
        return True

    def destroy(self) -> None:
        self.destroyed = True


class _FakeBuffer:
    def __init__(self, *_args) -> None:
        self.created = False
        self.destroyed = False

    def create(self) -> bool:
        self.created = True
        return True

    def destroy(self) -> None:
        self.destroyed = True


class _FakeBindings:
    def __init__(self) -> None:
        self.bindings: list[object] = []
        self.created = False
        self.destroyed = False

    def setBindings(self, bindings) -> None:  # noqa: N802 - QRhi spelling
        self.bindings = list(bindings)

    def create(self) -> bool:
        self.created = True
        return True

    def destroy(self) -> None:
        self.destroyed = True


class _FakeRhi:
    def __init__(self) -> None:
        self.textures: list[_FakeTexture] = []
        self.samplers: list[_FakeSampler] = []

    def newTexture(self, fmt, size, _levels, _flags):  # noqa: N802
        texture = _FakeTexture(fmt, size)
        self.textures.append(texture)
        return texture

    def newSampler(self, *_args):  # noqa: N802
        sampler = _FakeSampler(*_args)
        self.samplers.append(sampler)
        return sampler

    def newBuffer(self, *_args, **_kwargs):  # noqa: N802
        return _FakeBuffer(*_args)

    def newShaderResourceBindings(self):  # noqa: N802
        return _FakeBindings()


class _FakeBatch:
    def __init__(self) -> None:
        self.uploads: list[object] = []
        self.uniform_writes: list[tuple[int, int]] = []

    def uploadTexture(self, texture, _image) -> None:  # noqa: N802 - QRhi spelling
        self.uploads.append(texture)

    def updateDynamicBuffer(self, _buffer, _offset, _size, _data) -> None:  # noqa: N802
        self.uniform_writes.append((_offset, _size))


def test_renderer_skips_unchanged_generation_upload_and_mvp_uniform(monkeypatch):
    import src.preview.widgets.preview_renderer as renderer_module
    from src.preview.widgets.preview_renderer import OverlayLayer, PreviewRenderer

    class _FakeSrb:
        class StageFlag:
            VertexStage = 1
            FragmentStage = 2

        @staticmethod
        def uniformBuffer(*args):  # noqa: N802
            return ("uniform", args)

        @staticmethod
        def sampledTexture(*args):  # noqa: N802
            return ("sampled", args)

    monkeypatch.setattr(renderer_module, "QRhiShaderResourceBinding", _FakeSrb)
    _app()
    renderer = PreviewRenderer()
    renderer._rhi = _FakeRhi()
    rebuilt: list[object] = []

    class _FakePipeline:
        def __init__(self) -> None:
            self.destroyed = False

        def destroy(self) -> None:
            self.destroyed = True

    def fake_pipeline(bindings):
        rebuilt.append(bindings)
        renderer._overlay_pipeline = _FakePipeline()

    monkeypatch.setattr(renderer, "_build_overlay_pipeline", fake_pipeline)

    def scene_for(image: QImage, generation: int, mvp: tuple[float, ...]):
        layer = OverlayLayer(key="bottom", image=image, mvp=mvp, generation=generation)
        return types.SimpleNamespace(overlays=(layer,))

    identity = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    moved = (2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    image = QImage(12, 4, QImage.Format.Format_RGBA8888)
    image.fill(Qt.GlobalColor.black)

    first = _FakeBatch()
    prepared = renderer._prepare_overlays(scene_for(image, 7, identity), first)
    assert len(prepared) == 1
    assert len(renderer._rhi.textures) == 1
    assert len(first.uploads) == 1
    assert len(first.uniform_writes) == 1

    # Same generation and same mvp: no texture recreated, no upload, no uniform write, same SRB prepared.
    second = _FakeBatch()
    prepared_again = renderer._prepare_overlays(scene_for(image, 7, identity), second)
    assert prepared_again == prepared
    assert len(renderer._rhi.textures) == 1
    assert second.uploads == []
    assert second.uniform_writes == []

    # Same generation but moved mvp: only the uniform write is queued.
    third = _FakeBatch()
    renderer._prepare_overlays(scene_for(image, 7, moved), third)
    assert third.uploads == []
    assert len(third.uniform_writes) == 1

    # New generation same mvp: only the upload is queued.
    fourth = _FakeBatch()
    renderer._prepare_overlays(scene_for(image, 8, moved), fourth)
    assert len(fourth.uploads) == 1
    assert fourth.uniform_writes == []

    # A size change recreates the layer resources and re-uploads/rewrites uniforms, as before.
    resized = QImage(12, 6, QImage.Format.Format_RGBA8888)
    resized.fill(Qt.GlobalColor.black)
    fifth = _FakeBatch()
    renderer._prepare_overlays(scene_for(resized, 8, moved), fifth)
    assert len(renderer._rhi.textures) == 2
    assert len(fifth.uploads) == 1
    assert len(fifth.uniform_writes) == 1
    assert rebuilt, "a recreated overlay texture must keep rebuilding the shared pipeline"
