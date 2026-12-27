"""Per-clock cost of the RHI bottom overlay layer: persistent ARGB work canvas + RGBA publication pool.

Offscreen and GPU-free, like `test_overlay_compositing.py` / `test_overlay_cache_headroom.py`. The existing rendering
path (`_old_layer_image`) is the read-only pixel oracle at the current DPR (run under `QT_SCALE_FACTOR=2` as well):

* a changed clock tick uses one format conversion (ARGB32_Premultiplied -> RGBA8888), no conversion back on the
  reused work canvas, one work->published copy, dynamic-rect restores only, and no QImage allocations;
* unchanged clock states neither render nor publish;
* real time/timeline changes bump the generation and change pixels, pixel-identical to the old path;
* hidden/empty bars keep the layer-key contract and a plain QWidget pane stays on the raster path.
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

from PySide6.QtCore import QRect, Qt  # noqa: E402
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
    # Drain any compose deferred by the pane's show/resize event so later ticks measure only their own render.
    controls._flush_overlay_compose()
    app.processEvents()
    controls._flush_overlay_compose()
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
        f"{label}: the pooled layer pixels differ from the old rendering path")


def test_persistent_work_and_published_layers_are_pixel_identical_at_current_dpr():
    app, pane, controls = _controls(_playing(0.0))
    dpr = float(controls.bottom_bar.devicePixelRatioF() or 1.0)
    assert dpr == pytest.approx(float(pane.devicePixelRatioF() or 1.0))

    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _key, image, rect, _generation = bottom
    assert rect.width() > 0 and rect.height() > 0
    assert image.width() == round(rect.width() * dpr)
    assert image.height() == round(rect.height() * dpr)
    _assert_pixel_identical(image, _old_layer_image(controls, "bottom"), f"initial dpr={dpr}")

    controls.apply_clock(_playing(2.0))
    app.processEvents()
    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _assert_pixel_identical(bottom[1], _old_layer_image(controls, "bottom"), f"clock dpr={dpr}")

    # Timeline-only change (same readout text) is also pixel-identical.
    controls.apply_clock(_playing(2.0, produced=2.0))
    app.processEvents()
    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _assert_pixel_identical(bottom[1], _old_layer_image(controls, "bottom"), f"timeline dpr={dpr}")

    # Base invalidation (state/theme/resize/mask reset) reseeds the work canvas once and stays pixel-identical.
    controls._overlay_bottom_base = None
    controls._refresh_overlay_now("bottom")
    app.processEvents()
    bottom = _layer(pane.layers, "bottom")
    assert bottom is not None
    _assert_pixel_identical(bottom[1], _old_layer_image(controls, "bottom"), f"reseed dpr={dpr}")


def test_changed_clock_tick_one_conversion_reuses_buffers_and_allocates_nothing(monkeypatch):
    app, pane, controls = _controls(_playing(0.0))
    work_before = controls._overlay_work_buffers["bottom"]
    work_id = id(work_before)
    assert work_before.format() == QImage.Format.Format_ARGB32_Premultiplied
    pool_ids = {id(image) for image in controls._overlay_buffers["bottom"]}
    assert len(pool_ids) == 2

    allocations: list[int] = []
    conversions: list[tuple[QImage.Format, QImage.Format]] = []
    full_copies: list[tuple[int, int]] = []
    restore_copies: list[tuple[int, int, QRect | None]] = []
    paints: list[int] = []

    original_new = controls._new_overlay_image
    original_convert = PreviewControls._convert_overlay_rgba_inplace
    original_copy_image = PreviewControls._copy_overlay_image
    original_copy_pixels = PreviewControls._copy_overlay_pixels
    original_paint = controls._paint_overlay_tree

    def counted_new(widget):
        allocations.append(id(widget))
        return original_new(widget)

    def counted_convert(image: QImage):
        before = image.format()
        original_convert(image)
        conversions.append((before, image.format()))

    def counted_copy_image(target: QImage, source: QImage):
        full_copies.append((id(target), id(source)))
        original_copy_image(target, source)

    def counted_copy_pixels(target: QImage, source: QImage, rect: QRect | None = None):
        restore_copies.append((id(target), id(source), rect))
        original_copy_pixels(target, source, rect)

    def counted_paint(widget, root, painter, skip_ids=frozenset()):
        paints.append(id(widget))
        original_paint(widget, root, painter, skip_ids)

    monkeypatch.setattr(controls, "_new_overlay_image", counted_new)
    monkeypatch.setattr(PreviewControls, "_convert_overlay_rgba_inplace", staticmethod(counted_convert))
    monkeypatch.setattr(PreviewControls, "_copy_overlay_image", staticmethod(counted_copy_image))
    monkeypatch.setattr(PreviewControls, "_copy_overlay_pixels", staticmethod(counted_copy_pixels))
    monkeypatch.setattr(controls, "_paint_overlay_tree", counted_paint)

    ticks = 0
    published_ids: list[int] = []
    for playhead in (0.5, 1.0, 1.5, 2.0):
        allocations.clear()
        conversions.clear()
        full_copies.clear()
        restore_copies.clear()
        paints.clear()
        pane_calls_before = pane.calls
        controls.apply_clock(_playing(playhead))
        app.processEvents()
        ticks += 1

        assert allocations == [], "a steady-state clock tick allocated a new QImage"
        assert pane.calls == pane_calls_before + 1
        bottom = _layer(pane.layers, "bottom")
        assert bottom is not None
        _key, image, _rect, _generation = bottom
        assert image.format() == QImage.Format.Format_RGBA8888
        assert id(image) in pool_ids, "publication left the preallocated RGBA buffer pool"
        published_ids.append(id(image))

        # Exactly one conversion per changed tick, always ARGB -> RGBA (nothing converts back).
        assert conversions == [(QImage.Format.Format_ARGB32_Premultiplied,
                                 QImage.Format.Format_RGBA8888)]
        assert len(full_copies) == 1
        assert full_copies[0] == (id(image), work_id), "the tick copied the work canvas into its published buffer"
        # Only the two dynamic cells restore from the cached base (no whole-bar restore copy).
        assert len(restore_copies) == 2
        for target_id, _source_id, rect in restore_copies:
            assert target_id == work_id
            assert rect is not None and not rect.isEmpty(), "a steady tick restored the whole base instead of cells"
        # Painting touched only the dynamic cells, never the static plate/play button.
        assert paints and id(controls.bottom_bar) not in paints
        assert set(paints) == {id(controls.time_text), id(controls.timeline)}

    assert id(controls._overlay_work_buffers["bottom"]) == work_id
    assert controls._overlay_work_buffers["bottom"].format() == QImage.Format.Format_ARGB32_Premultiplied
    assert len(set(published_ids)) == 2, "the two preallocated publication buffers should ping-pong"
    assert ticks == 4


def test_unchanged_clock_does_not_render_convert_publish_or_allocate(monkeypatch):
    app, pane, controls = _controls(_playing(0.0))
    controls.apply_clock(_playing(2.0))
    app.processEvents()
    before = _layer(pane.layers, "bottom")
    assert before is not None
    before_generation, before_image = before[3], before[1]
    calls_before = pane.calls

    render_calls: list[int] = []
    convert_calls: list[int] = []
    allocate_calls: list[int] = []
    original_render = controls._render_bottom_overlay
    original_convert = PreviewControls._convert_overlay_rgba_inplace
    original_new = controls._new_overlay_image

    def counted_render():
        render_calls.append(1)
        return original_render()

    def counted_convert(image: QImage):
        convert_calls.append(1)
        original_convert(image)

    def counted_new(widget):
        allocate_calls.append(1)
        return original_new(widget)

    monkeypatch.setattr(controls, "_render_bottom_overlay", counted_render)
    monkeypatch.setattr(PreviewControls, "_convert_overlay_rgba_inplace", staticmethod(counted_convert))
    monkeypatch.setattr(controls, "_new_overlay_image", counted_new)

    # 2.0001 s renders the same 0:02.000 readout and timeline track value: identical pixels.
    controls.apply_clock(_playing(2.0001))
    app.processEvents()
    assert controls.time_text.text().startswith("0:02.000")
    assert render_calls == [], "an unchanged rendered clock state re-rendered the bottom layer"
    assert convert_calls == []
    assert allocate_calls == []
    assert pane.calls == calls_before, "an unchanged rendered clock state republished the layer"
    after = _layer(pane.layers, "bottom")
    assert after is not None
    assert after[3] == before_generation
    assert after[1] == before_image

    controls.apply_clock(_playing(2.0001))
    app.processEvents()
    assert render_calls == [] and convert_calls == [] and allocate_calls == []
    assert pane.calls == calls_before


def test_real_clock_and_timeline_changes_bump_generation_and_change_pixels():
    app, pane, controls = _controls(_playing(0.0))
    first = _layer(pane.layers, "bottom")
    assert first is not None
    first_image, first_generation = first[1], first[3]

    controls.apply_clock(_playing(3.0))
    app.processEvents()
    second = _layer(pane.layers, "bottom")
    assert second is not None
    assert second[3] > first_generation
    assert second[1] != first_image
    assert controls.time_text.text().startswith("0:03.000")
    _assert_pixel_identical(second[1], _old_layer_image(controls, "bottom"), "time-change bottom")

    controls.apply_clock(_playing(3.0, produced=2.0))
    app.processEvents()
    third = _layer(pane.layers, "bottom")
    assert third is not None
    assert third[3] > second[3]
    assert third[1] != second[1]
    assert controls.time_text.text().startswith("0:03.000")
    _assert_pixel_identical(third[1], _old_layer_image(controls, "bottom"), "timeline-change bottom")


def test_hidden_and_empty_bars_keep_the_layer_key_contract():
    app, pane, controls = _controls(_playing(0.0))
    assert [entry[0] for entry in pane.layers] == ["top", "bottom"]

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
    assert controls.updatesEnabled() is True
    assert controls.time_text.text().startswith("0:01.000")
