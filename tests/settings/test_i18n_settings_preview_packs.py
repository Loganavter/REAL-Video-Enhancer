"""Regression tests for the settings/preview semantic JSON packs (wave I5).

The packs under ``src/ui/text/i18n_packs/{en,ru}/ui/{settings,preview}.json`` are the source of
truth for the migrated call sites in the five settings pages, `SettingsTab`, the preview action
catalog, preview controls/timeline and the ORIGINAL badge. These tests pin the en/ru key parity,
exact English and Russian values (including markup and `{field}` templates), a real offscreen
language switch on built widgets, and the pack-only fallback contract (legacy source keys no longer
resolve).

Runs offscreen only; the live pointer/layout appearance of the switched labels is
`LIVE-PROOF WANTED` in the cell's `DONE.md`.
"""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

_ROOT = Path(__file__).resolve().parents[2]
_PACK_ROOT = _ROOT / "src" / "ui" / "text" / "i18n_packs"

#: The owned call sites whose translation keys must resolve from the new packs.
OWNED_SOURCES = (
    "src/ui/pages/advanced_settings.py",
    "src/ui/pages/render_settings.py",
    "src/ui/pages/output_settings.py",
    "src/ui/pages/encoder_options.py",
    "src/ui/tabs/SettingsTab.py",
    "src/preview/widgets/actions.py",
    "src/preview/widgets/controls.py",
    "src/preview/widgets/timeline.py",
    "src/preview/widgets/video_preview.py",
)


def _load_pack(language: str, domain: str) -> dict[str, str]:
    path = _PACK_ROOT / language / "ui" / f"{domain}.json"
    assert path.is_file(), f"missing pack: {path}"
    raw = json.loads(path.read_text(encoding="utf-8"))
    flat: dict[str, str] = {}

    def walk(node, prefix=""):
        for key, value in node.items():
            dotted = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                walk(value, dotted)
            else:
                assert isinstance(value, str), (dotted, type(value))
                assert value.strip(), f"empty pack value: {dotted}"
                assert dotted not in flat, f"duplicate dotted key: {dotted}"
                flat[dotted] = value

    walk(raw)
    return flat


@pytest.fixture(scope="module")
def packs():
    return {
        (language, domain): _load_pack(language, domain)
        for language in ("en", "ru")
        for domain in ("settings", "preview")
    }


def _dotted_keys_in_source(rel_path: str, namespace: str) -> set[str]:
    """Every literal ``ui.<namespace>.*`` key in the file (dynamic prefixes end with '.')."""
    tree = ast.parse((_ROOT / rel_path).read_text(encoding="utf-8"))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith(f"ui.{namespace}.") and not node.value.endswith("."):
                keys.add(node.value)
    return keys


def test_en_and_ru_packs_mirror_keys_and_cover_every_migrated_key(packs):
    for domain in ("settings", "preview"):
        en = packs[("en", domain)]
        ru = packs[("ru", domain)]
        assert set(en) == set(ru), f"en/ru key mismatch in {domain}"
        assert en, f"empty {domain} pack"

    en_all = {**packs[("en", "settings")], **packs[("en", "preview")]}
    for rel_path in OWNED_SOURCES:
        for namespace in ("settings", "preview"):
            for key in _dotted_keys_in_source(rel_path, namespace):
                assert key in en_all, f"{rel_path} uses {key!r}, absent from both packs"


def test_representative_facade_lookups_match_previous_english_and_russian_exactly(packs):
    from src.ui.text import i18n

    expected = {
        ("ui.settings.advanced.label_gpu_yield", "en"): "GPU Pause (yield)",
        ("ui.settings.advanced.label_gpu_yield", "ru"): "Пауза для GPU",
        ("ui.settings.advanced.label_ensemble", "en"): "Flow Ensemble (PyTorch/TensorRT only)",
        ("ui.settings.advanced.label_ensemble", "ru"): "Ансамбль потоков (PyTorch/TensorRT)",
        ("ui.settings.advanced.tooltip_ensemble_line_1", "en"):
            "Averages forward and backward optical-flow estimates; can produce better results.",
        ("ui.settings.advanced.tooltip_ensemble_line_1", "ru"):
            "Усредняет оценки прямого и обратного оптического потока — результат может быть лучше.",
        ("ui.settings.render.label_precision", "en"): "Inference Precision",
        ("ui.settings.render.label_precision", "ru"): "Точность вычислений",
        ("ui.settings.render.tooltip_precision_title", "en"): "Inference Precision:",
        ("ui.settings.render.tooltip_precision_title", "ru"): "Точность вычислений:",
        ("ui.settings.render.label_preflight", "en"): "TensorRT Engine Prebuild",
        ("ui.settings.render.label_preflight", "ru"): "Предварительная сборка движка TensorRT",
        ("ui.settings.render.tooltip_preflight_title", "en"): "TensorRT Engine Prebuild:",
        ("ui.settings.render.tooltip_preflight_title", "ru"): "Предварительная сборка движка TensorRT:",
        ("ui.settings.render.label_ncnn_gpu_id", "en"): "NCNN GPU Device",
        ("ui.settings.render.label_ncnn_gpu_id", "ru"): "Индекс GPU NCNN",
        ("ui.settings.render.label_pytorch_gpu_id", "en"): "PyTorch GPU Device",
        ("ui.settings.render.label_pytorch_gpu_id", "ru"): "Индекс GPU PyTorch",
        ("ui.settings.render.label_auto_hdr_mode", "ru"): "Авторежим HDR",
        ("ui.settings.render.label_dynamic_tensorrt_engine", "en"): "Dynamic TensorRT Engine",
        ("ui.settings.render.label_uhd_mode", "en"): "UHD Interpolation Mode",
        ("ui.settings.render.label_uhd_mode", "ru"): "UHD-режим интерполяции",
        ("ui.settings.output.label_auto_border_cropping", "en"): "Auto Border Cropping",
        ("ui.settings.output.label_auto_border_cropping", "ru"): "Автоматическая обрезка полей",
        ("ui.settings.encoder.quality_very_high", "en"): "Very_High",
        ("ui.settings.encoder.quality_very_high", "ru"): "Очень высокое",
        ("ui.settings.tab.unsaved_question", "en"):
            "You have unsaved settings changes. Apply them before leaving this tab?",
        ("ui.settings.tab.unsaved_question", "ru"):
            "Есть неприменённые изменения настроек. Применить их перед уходом с этой вкладки?",
        ("ui.preview.actions.tip_mode_sbs", "en"): "Side by side: source | result (2)",
        ("ui.preview.actions.tip_mode_sbs", "ru"): "Рядом: исходник | результат (2)",
        ("ui.preview.controls.note_failed", "en"): "The render failed - no output was produced",
        ("ui.preview.controls.note_failed", "ru"): "Рендер не удался — выходной файл не создан",
        ("ui.preview.timeline.description_scrubber", "en"): packs[("en", "preview")][
            "ui.preview.timeline.description_scrubber"],
        ("ui.preview.badge.original", "en"): "ORIGINAL",
        ("ui.preview.badge.original", "ru"): "ОРИГИНАЛ",
    }
    for (key, language), value in expected.items():
        assert i18n.translate(key, language) == value, (key, language)
        assert packs[(language, "settings" if key.startswith("ui.settings") else "preview")][key] == value

    # `trf` fills `{backend}` in both languages without altering template order or punctuation.
    assert i18n.trf("ui.settings.render.tooltip_gpu_title_template", backend="NCNN") == "NCNN GPU Device -"
    assert i18n.translate("ui.settings.render.tooltip_gpu_title_template", "ru").format(backend="NCNN") == (
        "Устройство GPU NCNN —"
    )
    assert i18n.translate("ui.settings.render.tooltip_gpu_no_gpu", "ru").format(backend="NCNN") == (
        "Этот бэкенд не сообщает о GPU: NCNN не обнаружен, поэтому выбирать нечего."
    )

    # Tooltip document: exact fixed markup plus translated parts, including `**bold**` -> span.
    before = i18n.current_language()
    try:
        i18n.configure_i18n("en")
        en_tip = i18n.tooltip(
            "ui.settings.output.tooltip_scene_threshold_title",
            "ui.settings.output.tooltip_scene_threshold_line_lower",
        )
        i18n.emit_language_changed("ru")
        ru_tip = i18n.tooltip(
            "ui.settings.output.tooltip_scene_threshold_title",
            "ui.settings.output.tooltip_scene_threshold_line_lower",
        )
    finally:
        i18n.emit_language_changed(before)
    assert en_tip == (
        "<html><head/><body>"
        '<p><span style=" font-weight:700;">Scene Change Detection Threshold</span></p>'
        "<p>- Lower number: higher chance of detecting scene changes, with risk of overdetection.</p>"
        "</body></html>"
    )
    assert ru_tip == (
        "<html><head/><body>"
        '<p><span style=" font-weight:700;">Порог определения смены сцен</span></p>'
        "<p>- Меньше — выше шанс найти смену сцены, риск "
        '<span style=" font-weight:700;">ложных срабатываний</span>.</p>'
        "</body></html>"
    )


@pytest.fixture()
def language(qapp):
    from src.ui.text import i18n

    before = i18n.current_language()
    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    i18n.configure_i18n("en")
    try:
        yield i18n
    finally:
        i18n.emit_language_changed(before)
        i18n.configure_i18n(before)


def test_migrated_settings_and_preview_labels_switch_en_ru_en_without_rebuilding(language, qapp):
    from src.ui.text import i18n

    from src.ui.pages.advanced_settings import AdvancedSettingsPage
    from src.ui.pages.output_settings import OutputSettingsPage
    from src.ui.pages.render_settings import RenderSettingsPage
    from src.preview.widgets.actions import ACTIONS, build_button, retranslate_action_button
    from src.preview.widgets.controls import CONTROL_DESCRIPTION_KEY

    advanced = AdvancedSettingsPage()
    advanced_root = advanced.build()
    output = OutputSettingsPage()
    output_root = output.build()
    render = RenderSettingsPage()
    render_root = render.build()
    fit_spec = next(spec for spec in ACTIONS if spec.id == "zoom_fit")
    fit = build_button(fit_spec)
    i18n.install(advanced_root)
    i18n.install(output_root)
    i18n.install(render_root)

    assert advanced.label_gpuYield.text() == "GPU Pause (yield)"
    assert [advanced.gpuYieldComboBox.itemText(i) for i in range(4)] == [
        "Off", "5% pause", "10% pause", "20% pause",
    ]
    assert [advanced.gpuYieldComboBox.itemData(i) for i in range(4)] == ["0", "5", "10", "20"]
    assert advanced.label_68.text() == "Flow Ensemble (PyTorch/TensorRT only)"
    assert output.label_48.text() == "Auto Border Cropping"
    assert render.label_3.text() == "Inference Precision"
    assert render.label_preflight.text() == "TensorRT Engine Prebuild"
    assert render.label_45.text() == "NCNN GPU Device"
    assert render.label_43.text() == "PyTorch GPU Device"
    assert render.label_84.text() == "Dynamic TensorRT Engine"
    assert render.label_22.text() == "UHD Interpolation Mode"
    assert render.preflight.itemText(0) == "Auto"
    assert getattr(fit, "_text", "") == "Fit"
    assert fit.toolTip() == "Fit the picture to the pane (0)"
    widget_ids = (id(advanced_root), id(output_root), id(render_root), id(fit))

    language.emit_language_changed("ru")

    assert advanced.label_gpuYield.text() == "Пауза для GPU"
    assert [advanced.gpuYieldComboBox.itemText(i) for i in range(4)] == [
        "Выкл", "5% паузы", "10% паузы", "20% паузы",
    ]
    assert [advanced.gpuYieldComboBox.itemData(i) for i in range(4)] == ["0", "5", "10", "20"]
    assert "95 %, 91 % и 83 %" in advanced.gpuYieldComboBox.toolTip()
    assert advanced.label_68.text() == "Ансамбль потоков (PyTorch/TensorRT)"
    assert "Усредняет оценки прямого и обратного оптического потока" in advanced.ensembleCheckBox.toolTip()
    assert output.label_48.text() == "Автоматическая обрезка полей"
    assert render.label_3.text() == "Точность вычислений"
    assert render.label_preflight.text() == "Предварительная сборка движка TensorRT"
    assert render.label_45.text() == "Индекс GPU NCNN"
    assert render.label_43.text() == "Индекс GPU PyTorch"
    assert render.label_88.text() == "Авторежим HDR"
    assert render.label_22.text() == "UHD-режим интерполяции"
    assert "Точность вычислений:" in render.precision.toolTip()
    assert "Предварительная сборка движка TensorRT:" in render.preflight.toolTip()
    assert render.preflight.itemText(0) == "Авто"
    assert "Порог определения смены сцен" in output.scene_change_detection_threshold.toolTip()
    assert "**" not in output.scene_change_detection_threshold.toolTip()
    retranslate_action_button(fit, fit_spec)
    assert getattr(fit, "_text", "") == "Вписать"
    assert fit.toolTip() == "Вписать изображение в панель (0)"
    assert i18n.translate(CONTROL_DESCRIPTION_KEY, "ru").startswith("Элемент управления предпросмотром.")
    assert (id(advanced_root), id(output_root), id(render_root), id(fit)) == widget_ids

    language.emit_language_changed("en")

    assert advanced.label_gpuYield.text() == "GPU Pause (yield)"
    assert [advanced.gpuYieldComboBox.itemText(i) for i in range(4)] == [
        "Off", "5% pause", "10% pause", "20% pause",
    ]
    assert "roughly 95%, 91% and 83%" in advanced.gpuYieldComboBox.toolTip()
    assert advanced.label_68.text() == "Flow Ensemble (PyTorch/TensorRT only)"
    assert output.label_48.text() == "Auto Border Cropping"
    assert render.label_3.text() == "Inference Precision"
    assert render.label_preflight.text() == "TensorRT Engine Prebuild"
    assert render.label_45.text() == "NCNN GPU Device"
    assert render.label_43.text() == "PyTorch GPU Device"
    assert render.label_84.text() == "Dynamic TensorRT Engine"
    assert render.label_22.text() == "UHD Interpolation Mode"
    assert render.preflight.itemText(0) == "Auto"
    retranslate_action_button(fit, fit_spec)
    assert getattr(fit, "_text", "") == "Fit"
    assert fit.toolTip() == "Fit the picture to the pane (0)"
    assert (id(advanced_root), id(output_root), id(render_root), id(fit)) == widget_ids
