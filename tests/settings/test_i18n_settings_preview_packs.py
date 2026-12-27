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
    "src/preview/actions.py",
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
        ("ui.settings.advanced.label_gpu_yield", "en"): "GPU yield",
        ("ui.settings.advanced.label_gpu_yield", "ru"): "Нагрузка GPU",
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
    assert i18n.trf("ui.settings.render.tooltip_gpu_title_template", backend="NCNN") == "NCNN GPU ID -"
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
    from src.preview.actions import ACTIONS, build_button, retranslate_action_button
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

    assert advanced.label_gpuYield.text() == "GPU yield"
    assert output.label_48.text() == "Auto Border Cropping"
    assert render.preflight.itemText(0) == "Auto"
    assert getattr(fit, "_text", "") == "Fit"
    assert fit.toolTip() == "Fit the picture to the pane (0)"
    widget_ids = (id(advanced_root), id(output_root), id(render_root), id(fit))

    language.emit_language_changed("ru")

    assert advanced.label_gpuYield.text() == "Нагрузка GPU"
    assert output.label_48.text() == "Автоматическая обрезка полей"
    assert render.preflight.itemText(0) == "Авто"
    assert "Порог определения смены сцен" in output.scene_change_detection_threshold.toolTip()
    assert "**" not in output.scene_change_detection_threshold.toolTip()
    retranslate_action_button(fit, fit_spec)
    assert getattr(fit, "_text", "") == "Вписать"
    assert fit.toolTip() == "Вписать изображение в панель (0)"
    assert i18n.translate(CONTROL_DESCRIPTION_KEY, "ru").startswith("Элемент управления предпросмотром.")
    assert (id(advanced_root), id(output_root), id(render_root), id(fit)) == widget_ids

    language.emit_language_changed("en")

    assert advanced.label_gpuYield.text() == "GPU yield"
    assert output.label_48.text() == "Auto Border Cropping"
    assert render.preflight.itemText(0) == "Auto"
    retranslate_action_button(fit, fit_spec)
    assert getattr(fit, "_text", "") == "Fit"
    assert fit.toolTip() == "Fit the picture to the pane (0)"
    assert (id(advanced_root), id(output_root), id(render_root), id(fit)) == widget_ids


def test_legacy_source_key_lookup_is_gone():
    from src.ui.text import i18n

    assert not hasattr(i18n, "TRANSLATIONS")
    key = "ui.process.general_settings.tooltip_queue_pin"
    assert i18n.translate(key, "ru") == "Открыть вкладку очереди рендера"
    assert i18n.translate(key, "en") == "Open the Render Queue tab"
    assert i18n.translate("Open the Render Queue tab", "ru") == "Open the Render Queue tab"
    assert i18n.translate("Open the Render Queue tab", "en") == "Open the Render Queue tab"
