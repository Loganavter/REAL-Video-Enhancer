"""Quality Preset Fast/Best is shown only where the int8 body can actually run.

Single source of truth: ``src.ui.quality_preset.quality_preset_applicability``. The row hides for a
non-Compact model (SPAN/SPANPlus/etc), a non-PyTorch/TensorRT backend, tiling enabled, or a card
without int8 support; the stored ``fast`` value is clamped to ``best`` so the settings file never
disagrees with the visible row.
"""

from __future__ import annotations

import sys
import types

import pytest
from PySide6.QtWidgets import QCheckBox, QComboBox, QWidget

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


class _Settings:
    def __init__(self, **values):
        self.settings = dict(values)
        self.writes: list[tuple[str, str]] = []

    def writeSetting(self, key, value):
        self.settings[key] = value
        self.writes.append((key, value))


class _General:
    def __init__(self, *, combo, row, model, backend):
        self.qualityPresetComboBox = combo
        self.qualityPresetRow = row
        self.upscaleModelComboBox = model
        self.backendComboBox = backend


class _Advanced:
    def __init__(self):
        self.tilingCheckBox = QCheckBox()


class _Handles:
    def __init__(self, general, advanced):
        self.general = general
        self.advanced = advanced


class _Parent:
    def __init__(self, *, combo, row, model, backend):
        self.page_handles = _Handles(
            _General(combo=combo, row=row, model=model, backend=backend), _Advanced()
        )


def _combo(items, current=None):
    combo = QComboBox()
    for text, key in items:
        combo.addItem(text)
        combo.setItemData(combo.count() - 1, key)
    if current is not None:
        combo.setCurrentIndex(max(0, combo.findData(current)))
    return combo


def _parent(qapp, *, model_name="SPAN model", backend="pytorch (cuda)", tiling=False):
    combo = _combo([("Best quality", "best"), ("Fast", "fast")], current="fast")
    row = QWidget()
    row.setVisible(True)
    model = QComboBox()
    model.addItems([model_name])
    backend_combo = QComboBox()
    backend_combo.addItems([backend])
    parent = _Parent(combo=combo, row=row, model=model, backend=backend_combo)
    parent.page_handles.advanced.tilingCheckBox.setChecked(tiling)
    return parent, row, combo


@pytest.fixture()
def card_ready(monkeypatch):
    from src.ui.system import GPUDetect

    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "compute capability 8.9"))


def test_single_predicate_covers_every_reason():
    from src.ui.quality_preset import quality_preset_applicability

    def verdict(**overrides):
        base = dict(
            card_available=True,
            card_reason="compute capability 8.9",
            backend="pytorch (cuda)",
            architecture="RealESRGAN Compact",
            tiling_enabled=False,
        )
        base.update(overrides)
        return quality_preset_applicability(**base)

    assert verdict().available
    assert verdict(backend="TensorRT").available
    assert not verdict(card_available=False, card_reason="AMD GPU").available
    assert "AMD GPU" in verdict(card_available=False, card_reason="AMD GPU").reason
    for bad_backend in ("ncnn (vulkan)", "directml", ""):
        result = verdict(backend=bad_backend)
        assert not result.available and "backend" in result.reason
    assert not verdict(tiling_enabled=True).available
    assert "whole-frame" in verdict(tiling_enabled=True).reason
    assert verdict(architecture="Compact").available
    for arch in ("SPAN", "SPANPlus", "AnimeSR", "esrgan", ""):
        result = verdict(architecture=arch)
        assert not result.available, arch


def test_row_hidden_for_span_model_and_returns_for_compact_without_losing_fast(qapp, card_ready, monkeypatch):
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    def facts(kind, name, backend):
        return types.SimpleNamespace(arch="SPAN" if name == "SPAN model" else "Compact",
                                     architecture="SPAN" if name == "SPAN model" else "")

    monkeypatch.setattr("src.models.ModelHandler.model_facts", facts)

    parent, row, combo = _parent(qapp, model_name="SPAN model")
    settings = _Settings(quality_preset="fast")
    available, reason = apply_quality_preset_applicability(parent, settings)
    assert not available and "SPAN" in reason
    assert row.isHidden() is True
    assert combo.findData("fast") >= 0, "contextual hiding is reversible: the Fast item stays"
    assert combo.currentData() == "best"
    assert settings.settings["quality_preset"] == "best"
    assert "Not offered" in combo.toolTip()

    model_combo = parent.page_handles.general.upscaleModelComboBox
    model_combo.clear()
    model_combo.addItem("Compact model")
    available, reason = apply_quality_preset_applicability(parent, settings)
    assert available and reason == ""
    assert row.isHidden() is False
    assert parent.page_handles.advanced.tilingCheckBox.isChecked() is False
    assert combo.findData("fast") >= 0


@pytest.mark.parametrize("backend,visible", [
    ("pytorch (cuda)", True),
    ("TensorRT", True),
    ("ncnn (vulkan)", False),
])
def test_backend_switch_controls_applicability(qapp, card_ready, monkeypatch, backend, visible):
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    monkeypatch.setattr(
        "src.models.ModelHandler.model_facts",
        lambda kind, name, b: types.SimpleNamespace(arch="Compact", architecture=""),
    )
    parent, row, _combo_box = _parent(qapp, model_name="Compact model", backend=backend)
    settings = _Settings(quality_preset="best")
    available, _reason = apply_quality_preset_applicability(parent, settings)
    assert row.isHidden() is (not visible)
    assert available is visible


def test_tiling_hides_preset_and_clamps_fast(qapp, card_ready, monkeypatch):
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    monkeypatch.setattr(
        "src.models.ModelHandler.model_facts",
        lambda kind, name, b: types.SimpleNamespace(arch="Compact", architecture=""),
    )
    parent, row, combo = _parent(qapp, model_name="Compact model", tiling=True)
    settings = _Settings(quality_preset="fast")
    available, reason = apply_quality_preset_applicability(parent, settings)
    assert not available and "tiling" in reason
    assert row.isHidden() is True
    assert combo.currentData() == "best"
    assert settings.settings["quality_preset"] == "best"


def test_custom_model_architecture_comes_from_model_facts(qapp, card_ready, monkeypatch):
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    seen = {}

    def facts(kind, name, backend):
        seen["args"] = (kind, name, backend)
        return types.SimpleNamespace(arch="custom",
                                     architecture="SPAN" if "Spanimation" in name else "RealESRGAN Compact")

    monkeypatch.setattr("src.models.ModelHandler.model_facts", facts)
    parent, row, _combo_box = _parent(qapp, model_name="2x_ModernSpanimationV1.pth")
    apply_quality_preset_applicability(parent, _Settings(quality_preset="best"))
    assert row.isHidden() is True
    assert seen["args"] == ("upscale", "2x_ModernSpanimationV1.pth", "pytorch (cuda)")

    model_combo = parent.page_handles.general.upscaleModelComboBox
    model_combo.clear()
    model_combo.addItem("2x-AniScale.pth")
    available, _reason = apply_quality_preset_applicability(parent, _Settings(quality_preset="best"))
    assert available and row.isHidden() is False
