"""Wave I3 (and I6 cleanup): queue/process/render strings resolve from the semantic JSON packs.

Pins the migrated queue-properties/rows/menu, process General page and render failure/jobs/batch strings:
the en and ru pack files mirror each other, the facade looks up dotted keys (plain, trf and tooltip), a real
GeneralSettingsPage retranslates live en -> ru -> en without being rebuilt, and the legacy source-key catalogue no
longer resolves.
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

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

ROOT = Path(__file__).resolve().parents[2]
_OWNED = (
    ROOT / "src/ui/dialogs/queue_properties.py",
    ROOT / "src/ui/widgets/fps_chart.py",
    ROOT / "src/ui/queue/queue_rows.py",
    ROOT / "src/ui/widgets/queue_table/constants.py",
    ROOT / "src/ui/widgets/queue_table/text.py",
    ROOT / "src/ui/widgets/queue_table/row.py",
    ROOT / "src/ui/tabs/ProcessTab.py",
    ROOT / "src/ui/pages/general_settings.py",
    ROOT / "src/ui/render/RenderQueue.py",
    ROOT / "src/ui/render/render_failure.py",
    ROOT / "src/ui/render/render_jobs.py",
    ROOT / "src/render_jobs.py",
    ROOT / "src/jobs/render_job.py",
)
_PACK_FILES = {
    "en": ROOT / "src/ui/text/i18n_packs/en/ui/queue.json",
    "ru": ROOT / "src/ui/text/i18n_packs/ru/ui/queue.json",
}


def _flatten(obj: dict, prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in obj.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


def _pack(language: str) -> dict[str, str]:
    return _flatten(json.loads(_PACK_FILES[language].read_text(encoding="utf-8")))


def _migrated_keys() -> set[str]:
    """Every semantic key literal referenced by the owned production modules."""
    keys: set[str] = set()
    for path in _OWNED:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                if text.startswith(("ui.queue.", "ui.process.", "ui.render.")):
                    keys.add(text)
    return keys


@pytest.fixture()
def language(qapp):
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot, toolkit_theme

    before = i18n.current_language()
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    i18n.configure_i18n("en")
    try:
        yield i18n
    finally:
        i18n.emit_language_changed(before)
        i18n.configure_i18n(before)


def test_pack_files_mirror_every_migrated_key_and_hold_no_empty_values():
    en, ru = _pack("en"), _pack("ru")
    assert set(en) == set(ru), {
        "only_en": sorted(set(en) - set(ru))[:20],
        "only_ru": sorted(set(ru) - set(en))[:20],
    }
    assert set(en) == _migrated_keys(), "a source key is missing from the packs or an unused key drifted in"
    assert all(key.startswith(("ui.queue.", "ui.process.", "ui.render.")) for key in en)
    for language, values in (("en", en), ("ru", ru)):
        empty = sorted(key for key, value in values.items() if not value.strip())
        assert empty == [], f"empty {language} pack values: {empty}"


def test_facade_lookups_trf_and_tooltip_return_exact_values(language):
    i18n = language
    language.configure_i18n("en")

    assert i18n.tr("ui.queue.properties.label_codec") == "Codec"
    assert i18n.tr("ui.process.general_settings.label_frame_reuse") == "Frame Reuse"
    assert i18n.tr("ui.render.failure.why_crash") == "the backend crashed"
    assert i18n.trf("ui.queue.properties.subtitle_row_of", row=3, rows=7) == "Render Queue row 3 of 7"
    assert i18n.trf("ui.render.batch_add.added_of_total", added=2, total=12) == "Added 2 of 12 to the queue"
    assert i18n.trf("ui.render.jobs.missing_input", name="clip.mkv") == "the input file is missing: clip.mkv"
    tooltip = i18n.tooltip(
        "ui.process.general_settings.tooltip_slomo_title",
        "ui.process.general_settings.tooltip_slomo_line_1",
    )
    assert "Increase video length instead of framerate when interpolating." in tooltip
    assert "Audio and Subtitles will not be transfered to output video." in tooltip

    language.configure_i18n("ru")

    assert i18n.tr("ui.queue.properties.label_codec") == "Кодек"
    assert i18n.tr("ui.process.general_settings.label_frame_reuse") == "Переиспользование кадров"
    assert i18n.tr("ui.render.failure.why_crash") == "бэкенд упал"
    assert i18n.trf("ui.queue.properties.subtitle_row_of", row=3, rows=7) == "Строка очереди рендера 3 из 7"
    assert i18n.trf("ui.render.batch_add.added_of_total", added=2, total=12) == "Добавлено 2 из 12 в очередь"
    assert i18n.trf("ui.render.jobs.missing_input", name="clip.mkv") == "входной файл отсутствует: clip.mkv"
    ru_tooltip = i18n.tooltip(
        "ui.process.general_settings.tooltip_slomo_title",
        "ui.process.general_settings.tooltip_slomo_line_1",
    )
    assert "Увеличивать длительность видео, а не частоту кадров при интерполяции." in ru_tooltip
    assert "Аудио и субтитры не попадут в выходное видео." in ru_tooltip


def test_real_page_retranslates_live_en_ru_en_without_rebuilding(language, qapp):
    from sli_ui_toolkit.managers import UiScale

    from src.ui.dialogs import queue_properties as qp
    from src.ui.pages.general_settings import GeneralSettingsPage

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    scale.set_factor(1.0)
    page = GeneralSettingsPage()
    root = page.build()
    language.install(root)
    root.resize(900, 1200)
    root.show()
    for _ in range(8):
        qapp.processEvents()
    try:
        assert page.label_12.text() == "Backend"
        assert "Increase video length instead of framerate when interpolating." in page.sloMoModeCheckBox.toolTip()
        assert [page.reuseMode.itemText(i) for i in range(page.reuseMode.count())] == [
            "Off", "Reuse", "Reuse cel", "Auto (calibrate)"]
        assert qp.format_fps(25.0) == "25 fps"
        assert qp.format_boolean(True) == "Yes"

        page.set_video_info({
            "FPS:": ("24.0", "48.0"),
            "Resolution:": ("1440x1080", "2880x2160"),
            "Frame Count:": ("493", "986"),
            "Encoder:": ("hevc", "libx264"),
            "Container:": ("mkv", "mkv"),
            "Color Space:": ("bt709", "bt709"),
            "Pixel Format:": ("yuv420p10le", "yuv420p10le"),
            "Is HDR:": ("False", "False"),
            "Bit Depth:": ("10 bit", "10 bit"),
        })
        page.set_run_status(frame=44, total=493, percent=9.0, eta="0:00:23", fps="42.0",
                            status="Rendering", elapsed="0:00:08")
        for _ in range(6):
            qapp.processEvents()
        assert page.infoFactLabels["Encoder:"].text() == "Encoder"
        assert page.infoStatus.text() == "Rendering"
        assert page.infoFrameLine.text() == "frame 44 / 493"
        assert page.infoElapsed.text() == "0:00:08 elapsed"

        language.emit_language_changed("ru")
        for _ in range(8):
            qapp.processEvents()
        assert page.label_12.text() == "Бэкенд"
        assert "Увеличивать длительность видео, а не частоту кадров при интерполяции." in page.sloMoModeCheckBox.toolTip()
        assert [page.reuseMode.itemText(i) for i in range(page.reuseMode.count())] == [
            "Выкл", "Переиспользование", "По целлу", "Авто (калибровка)"]
        assert page.infoFactLabels["Encoder:"].text() == "Кодировщик"
        assert page.infoStatus.text() == "Рендеринг"
        assert page.infoFrameLine.text() == "кадр 44 / 493"
        assert page.infoFpsLabel.text() == "к/с"
        assert page.infoRemainingLine.text() == "9% · 0:00:23 осталось"
        assert page.infoElapsed.text() == "0:00:08 прошло"
        assert qp.format_fps(25.0) == "25 к/с"
        assert qp.format_boolean(True) == "Да"

        language.emit_language_changed("en")
        for _ in range(8):
            qapp.processEvents()
        assert page.label_12.text() == "Backend"
        assert "Increase video length instead of framerate when interpolating." in page.sloMoModeCheckBox.toolTip()
        assert page.infoFactLabels["Encoder:"].text() == "Encoder"
        assert page.infoStatus.text() == "Rendering"
        assert page.infoFrameLine.text() == "frame 44 / 493"
        assert page.infoElapsed.text() == "0:00:08 elapsed"
        assert qp.format_fps(25.0) == "25 fps"
        assert qp.format_boolean(True) == "Yes"
    finally:
        root.close()
        scale.set_factor(factor_before)


def test_legacy_source_key_lookup_is_gone(language):
    i18n = language
    assert not hasattr(i18n, "TRANSLATIONS")
    # The semantic keys still translate exactly; their legacy English source strings no longer do.
    assert i18n.translate("ui.shell.process_page.tab_encoder_options", "ru") == "Параметры кодирования"
    assert i18n.translate("ui.shell.process_page.label_start_time", "ru") == "Начало (секунды)"
    assert i18n.translate("ui.rve_settings.label_language", "ru") == "Язык"
    assert i18n.translate("Encoder Options", "en") == "Encoder Options"
    assert i18n.translate("Encoder Options", "ru") == "Encoder Options"
    assert i18n.translate("Start Time (seconds)", "ru") == "Start Time (seconds)"
    assert i18n.translate("Language", "ru") == "Language"
