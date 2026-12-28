"""Quality Preset Fast/Best is shown only where the int8 body can actually run.

Single source of truth: ``src.system.quality_preset.quality_preset_applicability``. The row hides for a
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
    from src.system import gpu_detect as GPUDetect

    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "compute capability 8.9"))


def test_single_predicate_covers_every_reason():
    from src.system.quality_preset import quality_preset_applicability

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


def _fresh_settings(tmp_path, **lines):
    from src.core.settings_store import Settings

    path = tmp_path / "settings.txt"
    if lines:
        path.write_text("".join(f"{key},{value}\n" for key, value in lines.items()), encoding="utf-8")
    return path, Settings(settings_file=str(path), default_output_folder="/fixed/Videos")


def test_applicable_config_keeps_fresh_fast_selected(qapp, tmp_path, card_ready, monkeypatch):
    """A fresh store starts Fast and the applicable applicability pass must leave combo and store on Fast."""
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    monkeypatch.setattr(
        "src.models.ModelHandler.model_facts",
        lambda kind, name, b: types.SimpleNamespace(arch="Compact", architecture=""),
    )
    path, settings = _fresh_settings(tmp_path)
    assert settings.settings["quality_preset"] == "fast"
    parent, row, combo = _parent(qapp, model_name="Compact model")
    combo.setCurrentIndex(combo.findData(settings.settings["quality_preset"]))

    available, reason = apply_quality_preset_applicability(parent, settings)

    assert available and reason == ""
    assert row.isHidden() is False
    assert combo.currentData() == "fast"
    assert settings.settings["quality_preset"] == "fast"
    assert "quality_preset,fast\n" in path.read_text(encoding="utf-8")


def test_unavailable_config_clamps_fresh_fast_to_best(qapp, tmp_path, card_ready, monkeypatch):
    """When the row does not apply, the fresh fast still clamps to best and the Fast item stays reversible."""
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    monkeypatch.setattr(
        "src.models.ModelHandler.model_facts",
        lambda kind, name, b: types.SimpleNamespace(arch="Compact", architecture=""),
    )
    path, settings = _fresh_settings(tmp_path)
    assert settings.settings["quality_preset"] == "fast"
    parent, row, combo = _parent(qapp, model_name="Compact model", tiling=True)
    combo.setCurrentIndex(combo.findData(settings.settings["quality_preset"]))

    available, reason = apply_quality_preset_applicability(parent, settings)

    assert not available and "tiling" in reason
    assert row.isHidden() is True
    assert combo.findData("fast") >= 0
    assert combo.currentData() == "best"
    assert settings.settings["quality_preset"] == "best"
    assert "quality_preset,best\n" in path.read_text(encoding="utf-8")


def test_explicit_best_is_preserved_on_an_applicable_config(qapp, tmp_path, card_ready, monkeypatch):
    """An existing file's explicit Best is the user's choice, not the default to overwrite on refresh."""
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    monkeypatch.setattr(
        "src.models.ModelHandler.model_facts",
        lambda kind, name, b: types.SimpleNamespace(arch="Compact", architecture=""),
    )
    path, settings = _fresh_settings(tmp_path, quality_preset="best")
    assert settings.settings["quality_preset"] == "best"
    parent, row, combo = _parent(qapp, model_name="Compact model")
    combo.setCurrentIndex(combo.findData(settings.settings["quality_preset"]))

    available, reason = apply_quality_preset_applicability(parent, settings)

    assert available and reason == ""
    assert row.isHidden() is False
    assert combo.currentData() == "best"
    assert settings.settings["quality_preset"] == "best"
    assert "quality_preset,best\n" in path.read_text(encoding="utf-8")


def test_signal_burst_coalesces_into_one_applicability_refresh(qapp, monkeypatch):
    """Model/backend repopulation emits many signals in one turn; refresh only once after it settles."""
    from src.ui.tabs import SettingsTab as settings_tab_module
    from src.ui.tabs.SettingsTab import SettingsTab

    calls: list[object] = []
    monkeypatch.setattr(settings_tab_module, "apply_quality_preset_applicability",
                        lambda parent, settings: calls.append((parent, settings)) or (True, ""))
    tab = object.__new__(SettingsTab)
    tab.parent = object()
    tab.settings = object()
    for _ in range(5):
        tab._schedule_quality_preset_refresh()
    assert calls == [], "scheduling must be deferred, not run synchronously per signal"
    qapp.processEvents()
    assert len(calls) == 1
    tab._schedule_quality_preset_refresh()
    qapp.processEvents()
    assert len(calls) == 2, "a later burst must still refresh once"


def test_repeated_refresh_does_not_retoggle_row_or_reset_tooltip(qapp, card_ready, monkeypatch):
    from src.ui.tabs.SettingsTab import apply_quality_preset_applicability

    class _RowWidget(QWidget):
        def __init__(self):
            super().__init__()
            self.visible_calls: list[bool] = []

        def setVisible(self, value):  # noqa: N802 - Qt spelling
            self.visible_calls.append(bool(value))
            super().setVisible(value)

    class _Combo(QComboBox):
        def __init__(self):
            super().__init__()
            self.tooltip_calls = 0

        def setToolTip(self, text):  # noqa: N802 - Qt spelling
            self.tooltip_calls += 1
            super().setToolTip(text)

    monkeypatch.setattr(
        "src.models.ModelHandler.model_facts",
        lambda kind, name, b: types.SimpleNamespace(arch="SPAN", architecture=""),
    )
    combo = _Combo()
    combo.addItem("Best quality")
    combo.setItemData(0, "best")
    combo.addItem("Fast")
    combo.setItemData(1, "fast")
    combo.setCurrentIndex(1)
    row = _RowWidget()
    row.setVisible(True)
    row.visible_calls.clear()
    model = QComboBox()
    model.addItems(["SPAN model"])
    backend = QComboBox()
    backend.addItems(["pytorch (cuda)"])
    general = types.SimpleNamespace(
        qualityPresetComboBox=combo,
        qualityPresetRow=row,
        upscaleModelComboBox=model,
        backendComboBox=backend,
    )
    parent = types.SimpleNamespace(
        page_handles=types.SimpleNamespace(
            general=general,
            advanced=types.SimpleNamespace(tilingCheckBox=QCheckBox()),
        )
    )
    settings = _Settings(quality_preset="fast")
    apply_quality_preset_applicability(parent, settings)
    assert row.visible_calls == [False]
    assert combo.tooltip_calls == 1
    tooltip = combo.toolTip()
    apply_quality_preset_applicability(parent, settings)
    assert row.visible_calls == [False], "same state re-issued setVisible -> layout churn"
    assert combo.tooltip_calls == 1, "same tooltip re-issued -> repaint churn"
    assert combo.toolTip() == tooltip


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
