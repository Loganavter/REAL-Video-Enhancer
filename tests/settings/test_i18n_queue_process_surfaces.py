"""Wave Q: queue/process surfaces follow the RU catalogue and restore English on the way back.

These tests pin the translated queue/process surfaces with no GPU, no media and no window on a display:

* the RU JSON pack carries the run-state words and every canonical template the helper seams use;
* queue properties builds its labels, sections, tabs, subtitle, probe/report captions, formatters, reasons and chart
  cursor from the catalogue at build time;
* the queue menu and the overwrite confirm translate while the API constant/control verbs keep the English source;
* the Qt-free row/model/failure helpers accept injected translators and restore English when none is injected;
* `ProcessTab.retranslateModels()` refreshes the five combos preserving selected indices and registers its hook, and
  `prefer_scale_matched_model` matches the remembered raw model by its displayed label through the guarded seam;
* the queue row state tooltip follows an en -> ru -> en switch.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

for _name, _attrs in (
    ("cpuinfo", {"get_cpu_info": lambda *args, **kwargs: {}}),
    ("pypresence", {"Presence": object}),
):
    try:  # pragma: no cover - depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtCore import QPointF  # noqa: E402

from src.render_jobs import failure_reason, state_text  # noqa: E402
from src.ui.text import i18n  # noqa: E402
from src.ui.render.render_failure import describe_exit, describe_failure  # noqa: E402
from src.ui.render.render_jobs import missing_input, queue_tooltip as legacy_queue_tooltip  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


@pytest.fixture()
def language(qapp):
    """The real i18n module configured in English, restored to the language it found afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _ru_translators(lang: str = "ru"):
    def tr(key: str) -> str:
        return i18n.translate(key, lang)

    def trf(template: str, **fields) -> str:
        translated = i18n.translate(template, lang)
        try:
            return translated.format(**fields)
        except (KeyError, IndexError, ValueError):
            return template.format(**fields)

    return tr, trf


_QUEUE_PACK_FILES = {
    "en": Path(__file__).resolve().parents[2] / "src/ui/text/i18n_packs/en/ui/queue.json",
    "ru": Path(__file__).resolve().parents[2] / "src/ui/text/i18n_packs/ru/ui/queue.json",
}


def _queue_pack(lang: str) -> dict[str, str]:
    flat: dict[str, str] = {}

    def walk(node: dict, prefix: str = "") -> None:
        for key, value in node.items():
            dotted = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                walk(value, dotted)
            else:
                flat[dotted] = value

    walk(json.loads(_QUEUE_PACK_FILES[lang].read_text(encoding="utf-8")))
    return flat


def _state(status: str, **overrides):
    fields = dict(
        status=status,
        progress=0.5,
        error="",
        started_mono=0.0,
        finished_mono=10.0,
        finished_wall=1000.0,
        source_seconds=20.0,
        fps=24.0,
        elapsed=lambda: 10.0,
        duration=lambda: 10.0,
        produced_seconds=lambda: 5.0,
    )
    fields.update(overrides)
    state = SimpleNamespace(**fields)
    return state


# --------------------------------------------------------------------------------------------------------------------
# Catalogue: run-state keys and canonical templates
# --------------------------------------------------------------------------------------------------------------------


def test_run_state_keys_are_in_the_ru_pack(language):
    ru = _queue_pack("ru")
    expected = {
        "ui.process.general_settings.state_idle": "Ожидание",
        "ui.process.general_settings.state_preparing": "Подготовка",
        "ui.process.general_settings.state_building_engine": "Сборка движка…",
        "ui.process.general_settings.state_rendering": "Рендеринг",
        "ui.process.general_settings.state_finalising": "Финализация",
        "ui.process.general_settings.state_paused": "Пауза",
        "ui.process.general_settings.state_not_yet_started": "Ещё не начато",
        "ui.render.jobs.just_now": "только что",
    }
    for key, value in expected.items():
        assert key in ru, f"missing run-state key {key!r}"
        assert ru[key] == value
        assert language.translate(key, "ru") == value


def test_canonical_templates_are_catalogued_with_placeholders(language):
    ru = _queue_pack("ru")
    for key in (
        "ui.render.jobs.failed_count",
        "ui.render.jobs.failed_after",
        "ui.render.jobs.cancelled",
        "ui.render.jobs.ago",
        "ui.render.jobs.end_for",
        "ui.render.jobs.at_fps",
        "ui.render.jobs.rendering",
        "ui.render.failure.multi_template",
        "ui.render.jobs.missing_input",
        "ui.queue.properties.from_run_report_named",
        "ui.queue.properties.subtitle_row_of",
        "ui.queue.properties.subtitle_selected",
        "ui.queue.properties.probe_caption",
    ):
        assert key in ru, f"canonical template missing: {key!r}"
        assert ru[key] and ru[key] != key
        assert language.translate(key, "ru") == ru[key]


# --------------------------------------------------------------------------------------------------------------------
# Qt-free helpers: injected translators and English identity default
# --------------------------------------------------------------------------------------------------------------------


def test_state_text_and_failure_reason_translate_then_restore(language):
    tr, trf = _ru_translators()
    assert state_text(_state("pending"), now=1000.0) == "Not yet started"
    assert state_text(_state("pending"), now=1000.0, tr=tr, trf=trf) == "Ещё не начато"

    owner_error = (
        "the render process was killed by SIGTERM (outside the app - on this machine usually the "
        "system's memory killer (earlyoom)): [out#0/rawvideo @ 0x55d678352c40] Error closing file"
    )
    failed = _state("failed", progress=0.28, error=owner_error, finished_mono=85.0,
                    elapsed=lambda: 85.0)
    en_failed = state_text(failed, now=85.0)
    assert en_failed.startswith("28% failed after 1m25s.")
    assert "killed by SIGTERM (stopped from outside the app)" in en_failed
    ru_failed = state_text(failed, now=85.0, tr=tr, trf=trf)
    assert ru_failed.startswith("28% — ошибка через 1m25s.")
    assert "убит сигналом SIGTERM" in ru_failed
    assert "остановлен извне приложения" in ru_failed
    assert state_text(failed, now=85.0) == en_failed

    cancelled = _state("cancelled", progress=0.4, elapsed=lambda: 24.0)
    assert state_text(cancelled, now=0.0) == (
        "Cancelled at 40% after 24s. Put it back to work from the queue menu.")
    ru_cancelled = state_text(cancelled, now=0.0, tr=tr, trf=trf)
    assert ru_cancelled.startswith("Отменено на 40% через 24s.")
    assert "Верните задачу в работу через меню очереди" in ru_cancelled

    done = _state("done", progress=1.0, finished_wall=1000.0, duration=lambda: 301.0,
                  elapsed=lambda: 301.0)
    assert state_text(done, now=1002.0) == "100% end for 5m1s, just now. Duration: 20s"
    assert "только что" in state_text(done, now=1002.0, tr=tr, trf=trf)
    assert "назад" in state_text(done, now=1000.0 + 64800.0, tr=tr, trf=trf)

    rendering = _state("rendering", progress=0.5, elapsed=lambda: 10.0, source_seconds=20.0,
                       produced_seconds=lambda: 5.0, fps=24.0)
    assert state_text(rendering, now=0.0) == (
        "50% 10s of 20s at 24.0fps. Duration: 5s of 20s")
    ru_rendering = state_text(rendering, now=0.0, tr=tr, trf=trf)
    assert ru_rendering == "50%: 10s из 20s при 24.0fps. Длительность: 5s из 20s"

    # The composed failure text is parsed in the language it was produced in.
    ru_exit = describe_exit(-15, tr=tr, trf=trf)
    assert failure_reason(ru_exit, tr=tr, trf=trf) == (
        "убит сигналом SIGTERM (остановлен извне приложения)")
    assert failure_reason("2 of 3 render processes failed (codes: 1, 15); first: broken",
                          tr=tr, trf=trf) == "2 из 3 не удалось; broken"


def test_render_failure_and_missing_input_translate_then_restore(language):
    tr, trf = _ru_translators()
    en_exit = describe_exit(1, "FFmpeg failed to render the video.")
    assert en_exit == "the backend exited with code 1: FFmpeg failed to render the video."
    ru_exit = describe_exit(1, "FFmpeg failed to render the video.", tr=tr, trf=trf)
    assert ru_exit == "бэкенд завершился с кодом 1: FFmpeg failed to render the video."
    ru_signal = describe_exit(-9, tr=tr, trf=trf)
    assert "процесс рендера убит сигналом SIGKILL" in ru_signal
    assert "системный убийца при нехватке памяти" in ru_signal
    assert "signal 7" not in ru_signal
    assert "сигнал 7" in describe_exit(-7, tr=tr, trf=trf)
    assert describe_exit(1, "x") == "the backend exited with code 1: x"

    multi_en = describe_failure([0, -15], reasons=["killed by SIGTERM"], tr=None, trf=None)
    assert multi_en.startswith("1 of 2 render processes failed (codes: -15); first: killed by SIGTERM")
    multi_ru = describe_failure([0, -15], reasons=[ru_signal], tr=tr, trf=trf)
    assert multi_ru.startswith("1 из 2 процессов рендера завершились с ошибкой (коды: -15); первым: ")

    missing = SimpleNamespace(inputFile="/no/such/clip.mkv")
    assert missing_input([SimpleNamespace(inputFile="")]) == "a job has no input file"
    assert missing_input([SimpleNamespace(inputFile="")], tr=tr, trf=trf) == "у задачи нет входного файла"
    assert missing_input([missing]) == "the input file is missing: clip.mkv"
    assert missing_input([missing], tr=tr, trf=trf) == "входной файл отсутствует: clip.mkv"
    assert missing_input([]) == ""


# --------------------------------------------------------------------------------------------------------------------
# Queue properties: labels, sections, formatters, captions, reasons and the chart cursor
# --------------------------------------------------------------------------------------------------------------------


def _job(tmp_path: Path, *, state_status: str = "done"):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"x" * 10)
    output = tmp_path / "clip_2x.mp4"  # deliberately absent: exercises the output-size reason
    state = SimpleNamespace(
        status=state_status,
        progress=1.0,
        error="",
        added_wall=1_766_000_000.0,
        started_mono=100.0,
        started_wall=1_766_000_010.0,
        finished_mono=122.5,
        finished_wall=1_766_000_022.5,
        duration=lambda: 10.5,
    )
    return SimpleNamespace(
        inputFile=str(source),
        outputPath=str(output),
        modelScale=4,
        interpolateTimes=2,
        encoderCommand="-c:v libx264 -crf 18",
        upscaleModelFile="/models/realesrgan-x4plus.pth",
        upscaleModelArch="realesrgan",
        interpolateModelFile="/models/rife-4.25.pth",
        deblurModelFile=None,
        denoiseModelFile=None,
        decompressModelFile=None,
        sceneChangeModelFile=None,
        overrideUpscaleScale=None,
        ensemble=True,
        dyanmicScaleOpticalFlow=True,
        sloMoMode=False,
        benchmarkMode=False,
        tilingEnabled=True,
        tilesize="256",
        backend="tensorrt",
        hdrMode=False,
        startTime=None,
        endTime=None,
        videoFrameCount=240,
        state=state,
    )


def _probe_factory():
    from src.ui.dialogs import queue_properties as qp

    def probe(_path: str):
        return qp.ProbeResult(
            fields={"codec": "h264", "pixel_format": "yuv420p", "fps": 25.0, "frames": 50},
            reasons={"color_range": "ui.queue.properties.reason_color_range"},
            source="ffprobe 7.0",
            audio=(),
            text=(),
        )

    return probe


def _rows(tab):
    return {row.label: row for section in tab.sections for row in section.rows}


def test_queue_properties_labels_layout_and_reasons_translate(language, tmp_path, qapp):
    from src.ui.dialogs import queue_properties as qp
    from src.ui.theme import toolkit_boot, toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    job = _job(tmp_path)
    probe = _probe_factory()

    english = qp.build_queue_properties(job, row=2, row_count=7, selected_count=3, probe=probe)
    assert english.subtitle == "Render Queue row 3 of 7 · 3 rows selected — showing row 3"
    assert english.probe_caption == "probe: ffprobe 7.0"
    assert english.tab("Video").title == "Video"
    assert qp.format_boolean(True) == "Yes"
    assert qp.format_fps(25.0) == "25 fps"

    language.configure_i18n("ru")
    properties = qp.build_queue_properties(job, row=2, row_count=7, selected_count=3, probe=probe)
    assert properties.subtitle == "Строка очереди рендера 3 из 7 · выбрано строк: 3 — показана строка 3"
    assert properties.probe_caption == "проба: ffprobe 7.0"
    assert properties.name == "clip.mp4"
    assert [tab.title for tab in properties.tabs] == ["Видео", "RVE"]

    video_tab = properties.tab("Видео")
    assert [section.title for section in video_tab.sections] == [
        "Файл", "Видео", "Аудио", "Субтитры"]
    video_rows = _rows(video_tab)
    assert video_rows["Контейнер"].label == "Контейнер"
    assert video_rows["Кодек"].value == "h264"
    assert video_rows["Формат пикселей"].value == "yuv420p"
    assert video_rows["Частота кадров"].value == "25 к/с"
    assert video_rows["Цветовой диапазон"].reason == "файл не объявляет цветовой диапазон"
    audio_section = video_tab.sections[2]
    assert audio_section.title == "Аудио"
    assert audio_section.rows[0].label == "Потоки"
    assert audio_section.rows[0].reason == "проба не нашла аудиопотока в этом файле"
    subtitle_section = video_tab.sections[3]
    assert subtitle_section.title == "Субтитры"
    assert subtitle_section.rows[0].reason == "проба не нашла потока субтитров в этом файле"

    rve_tab = properties.tab("RVE")
    assert [section.title for section in rve_tab.sections] == [
        "Очередь", "Результат", "Метки времени", "Файлы", "Модели",
        "Коэффициенты", "Из отчёта о рендере"]
    rve_rows = _rows(rve_tab)
    assert rve_rows["Позиция"].value == "3 из 7"
    assert rve_rows["Состояние"].value == "Завершено"
    assert rve_rows["Ансамбль"].value == "Да"
    assert rve_rows["Динамический масштаб оптического потока"].value == "Да"
    assert rve_rows["Размер тайла"].value == "256 px"
    assert rve_rows["Длительность рендера"].value == "00:00:10.500"
    assert rve_rows["Отрендерено кадров"].value == "240"
    assert rve_rows["Стоимость кадра"].reason == (
        "ни один отчёт о рендере для этого вывода не записывает, сколько стоил кадр в этом запуске")
    assert rve_rows["Размер выходного файла"].reason.startswith("выходной файл отсутствует (")
    assert rve_rows["Пресет качества"].reason.startswith("нет отчёта о рендере для этого вывода (")
    assert rve_rows["Скорость обработки"].reason.startswith(
        "нет отчёта о рендере для этого вывода (")

    assert qp.format_boolean(True) == "Да"
    assert qp.format_boolean(False) == "Нет"
    assert qp.format_fps(25.0) == "25 к/с"

    # The window chrome: title, tab strip, buttons and document text.
    dialog = qp.QueuePropertiesDialog(job, row=2, row_count=7, selected_count=3,
                                      probe=probe, blocking=False)
    try:
        assert dialog.windowTitle() == "Свойства"
        assert dialog.tabs.tabText(0) == "Видео" and dialog.tabs.tabText(1) == "RVE"
        assert getattr(dialog.copy_button, "_text", None) == "Копировать всё"
        assert getattr(dialog.close_button, "_text", None) == "Закрыть"
        text = dialog.plain_text()
        assert "Состояние: Завершено" in text
        assert "Кодек: h264" in text
        assert "Цветовой диапазон: —" in text
    finally:
        dialog.close()

    # The chart's crosshair and axis unit use the existing `fps` key.
    series = qp.FpsSeries(frames=(0, 24, 60), seconds=(0.0, 1.0, 2.0), fps=(0.0, 24.0, 30.0))
    chart = qp.FpsChart(series)
    chart.resize(520, chart.height())
    cursor = chart._cursor_at(QPointF(chart.sample_x(2), chart.plot_box().center().y()))
    assert cursor is not None and cursor.text.endswith(" к/с")
    assert "30 к/с" in cursor.text

    # Back to English: every build-time seam restores its English source.
    language.emit_language_changed("en")
    restored = qp.build_queue_properties(job, row=2, row_count=7, selected_count=3, probe=probe)
    assert restored.subtitle == english.subtitle
    assert restored.probe_caption == english.probe_caption
    assert restored.tab("Video").title == "Video"
    assert _rows(restored.tab("Video"))["Colour range"].reason == "the file does not declare a colour range"
    assert qp.format_boolean(True) == "Yes"
    assert qp.format_fps(25.0) == "25 fps"


def test_render_job_translation_seam_uses_the_installed_catalogue(language):
    from src.jobs import render_job

    language.configure_i18n("ru")
    assert render_job._tr("ui.render.jobs.failure_prefix") == "Ошибка рендера: "
    assert render_job._trf("ui.render.jobs.renderer_stopped",
                           frames=6377, expected=9752) == (
        "рендерер остановился на 6377 из 9752 кадров")
    language.emit_language_changed("en")
    assert render_job._tr("ui.render.jobs.failure_prefix") == "Rendering failed: "
    assert render_job._trf("ui.render.jobs.renderer_stopped",
                           frames=6377, expected=9752) == (
        "renderer stopped after 6377 of 9752 frames")


# --------------------------------------------------------------------------------------------------------------------
# Queue menu, overwrite confirm and the API constant
# --------------------------------------------------------------------------------------------------------------------


class _Queue:
    def __init__(self, statuses=("rendering",), selected=None):
        rows = [SimpleNamespace(state=SimpleNamespace(status=status)) for status in statuses]
        self._rows = rows
        self._selected = list(selected) if selected is not None else [0]

    def getQueue(self):
        return list(self._rows)

    def selectedRows(self):
        return list(self._selected)

    def is_locked(self):
        return False


def test_queue_menu_translates_and_keeps_actions_enabled(language):
    from src.ui.tabs.ProcessTab import queue_menu_entries

    queue = _Queue(("rendering",))
    english = {entry.action_id: entry for entry in queue_menu_entries(queue, "paused")
               if getattr(entry, "action_id", None)}
    assert english["queue.properties"].text == "Properties…"
    assert english["queue.pause"].text == "Resume"
    assert english["queue.cancel"].text == "Cancel"
    assert english["queue.remove"].text == "Remove from queue"
    assert english["queue.up"].text == "Move Up"

    language.configure_i18n("ru")
    russian = {entry.action_id: entry for entry in queue_menu_entries(queue, "paused")
               if getattr(entry, "action_id", None)}
    assert set(russian) == set(english)
    assert {k: e.enabled for k, e in russian.items()} == {k: e.enabled for k, e in english.items()}
    expected = {
        "queue.properties": "Свойства…",
        "queue.pause": "Продолжить",
        "queue.cancel": "Отмена",
        "queue.requeue": "Вернуть в работу",
        "queue.remove": "Убрать из очереди",
        "queue.up": "Выше",
        "queue.down": "Ниже",
    }
    for action_id, text in expected.items():
        assert russian[action_id].text == text, action_id
    assert {entry.action_id: entry.text for entry in queue_menu_entries(queue, "running")
            if getattr(entry, "action_id", None)}["queue.pause"] == "Пауза"

    language.emit_language_changed("en")
    restored = {entry.action_id: entry for entry in queue_menu_entries(queue, "paused")
                if getattr(entry, "action_id", None)}
    assert {k: e.text for k, e in restored.items()} == {k: e.text for k, e in english.items()}


def test_overwrite_question_translates_at_confirm_and_constant_stays_english(language, monkeypatch):
    from src.ui.dialogs import toolkit_dialogs
    from src.ui.tabs.ProcessTab import OVERWRITE_QUESTION, ProcessTab

    ru_question = "Выходные файлы в очереди рендера уже существуют, перезаписать их?"
    question_key = "ui.queue.overwrite_question"
    assert OVERWRITE_QUESTION == (
        "Output files in render queue already exist, do you want to overwrite?")
    assert _queue_pack("ru")[question_key] == ru_question
    assert language.translate(question_key, "ru") == ru_question
    assert not hasattr(language, "TRANSLATIONS")

    shown: list[str] = []
    monkeypatch.setattr(toolkit_dialogs, "confirm", lambda parent, message: shown.append(str(message)) or True)
    class _Tab:
        questionToOverride = ProcessTab.questionToOverride

    tab = _Tab()
    tab.parent = object()

    language.configure_i18n("ru")
    assert tab.questionToOverride() is True
    assert shown[-1] == ru_question
    assert shown[-1] != OVERWRITE_QUESTION

    language.emit_language_changed("en")
    assert tab.questionToOverride() is True
    assert shown[-1] == OVERWRITE_QUESTION


# --------------------------------------------------------------------------------------------------------------------
# ProcessTab: model combo retranslation hook + displayed-form memory match
# --------------------------------------------------------------------------------------------------------------------


class _Combo:
    def __init__(self, items=(), index=-1):
        self.items = list(items)
        self.index = index
        self.blocks: list[bool] = []

    def currentIndex(self):
        return self.index

    def blockSignals(self, flag):
        self.blocks.append(bool(flag))

    def clear(self):
        self.items = []

    def addItems(self, items):
        self.items.extend(items)

    def count(self):
        return len(self.items)

    def setCurrentIndex(self, index):
        self.index = index

    def itemText(self, index):
        return self.items[index]

    def findText(self, text):
        return self.items.index(text) if text in self.items else -1


def test_retranslate_models_refreshes_five_combos_and_preserves_indices(monkeypatch):
    from src.ui.tabs import ProcessTab as process_tab_module
    from src.ui.tabs.ProcessTab import ProcessTab

    combos = {
        "interpolateModelComboBox": _Combo(["en-interp-1", "en-interp-2"], 1),
        "upscaleModelComboBox": _Combo(["en-up-1", "en-up-2", "en-up-3"], 2),
        "deblurModelComboBox": _Combo(["en-deblur"], 0),
        "denoiseModelComboBox": _Combo(["en-denoise-1", "en-denoise-2"], 0),
        "decompressModelComboBox": _Combo(["en-decompress-1", "en-decompress-2"], -1),
    }
    backend = SimpleNamespace(currentText=lambda: "pytorch (cuda)")

    class _Tab:
        retranslateModels = ProcessTab.retranslateModels

    tab = _Tab()
    tab.page_handles = SimpleNamespace(general=SimpleNamespace(backendComboBox=backend, **combos))

    def fake_get_models(selected_backend):
        assert selected_backend == "pytorch (cuda)"
        return (
            {"ru-interp-1": ("a",), "ru-interp-2": ("b",)},
            {"ru-up-1": ("a",), "ru-up-2": ("b",), "ru-up-3": ("c",)},
            {"ru-deblur": ("a",)},
            {"ru-denoise-1": ("a",), "ru-denoise-2": ("b",)},
            {"ru-decompress-1": ("a",), "ru-decompress-2": ("b",)},
            {"extra": ("z",)},
        )

    monkeypatch.setattr(process_tab_module, "getModels", fake_get_models)
    tab.retranslateModels()

    assert combos["interpolateModelComboBox"].items == ["ru-interp-1", "ru-interp-2"]
    assert combos["interpolateModelComboBox"].currentIndex() == 1
    assert combos["upscaleModelComboBox"].items == ["ru-up-1", "ru-up-2", "ru-up-3"]
    assert combos["upscaleModelComboBox"].currentIndex() == 2
    assert combos["deblurModelComboBox"].items == ["ru-deblur"]
    assert combos["deblurModelComboBox"].currentIndex() == 0
    assert combos["denoiseModelComboBox"].items == ["ru-denoise-1", "ru-denoise-2"]
    assert combos["denoiseModelComboBox"].currentIndex() == 0
    assert combos["decompressModelComboBox"].items == ["ru-decompress-1", "ru-decompress-2"]
    assert combos["decompressModelComboBox"].currentIndex() == -1
    for combo in combos.values():
        assert combo.blocks == [True, False], "the refresh blocks re-entrant selection signals"


def test_model_retranslate_hook_registers_on_handles_and_page():
    from src.ui.tabs.ProcessTab import ProcessTab

    @dataclasses.dataclass(frozen=True)
    class _FrozenHandles:
        pass

    class _Tab:
        _register_model_retranslate_hook = ProcessTab._register_model_retranslate_hook
        _general_settings_page = ProcessTab._general_settings_page
        retranslateModels = ProcessTab.retranslateModels

    handles = _FrozenHandles()
    page = SimpleNamespace()
    tab = _Tab()
    tab.page_handles = SimpleNamespace(general=handles)
    tab.parent = SimpleNamespace(shell=SimpleNamespace(
        procPage_page=SimpleNamespace(generalSettings_page=page)))
    tab._register_model_retranslate_hook()
    assert callable(getattr(handles, "_retranslate_models", None))
    assert handles._retranslate_models == tab.retranslateModels
    assert page._retranslate_models == tab.retranslateModels


def test_prefer_scale_matched_model_matches_displayed_remembered_label(monkeypatch):
    from src.models import ModelHandler
    from src.ui.tabs.ProcessTab import ProcessTab

    monkeypatch.setattr(ModelHandler, "display_model_label", lambda label: f"RU:{label}", raising=False)
    class _Tab:
        prefer_scale_matched_model = ProcessTab.prefer_scale_matched_model

    combo = _Combo(["RU:RIFE 4.6", "Other"], -1)
    tab = _Tab()
    tab.settings = SimpleNamespace(settings={"last_upscale_model": "RIFE 4.6"})
    tab.page_handles = SimpleNamespace(general=SimpleNamespace(
        upscaleModelComboBox=combo,
        upscaleScaleSpinBox=SimpleNamespace(value=lambda: 2),
    ))
    tab.prefer_scale_matched_model()
    assert combo.currentIndex() == 0

    # Without the seam helper the guard falls back to identity and the raw exact label still matches.
    monkeypatch.setattr(ModelHandler, "display_model_label", lambda label: label, raising=False)
    exact = _Combo(["RIFE 4.6", "Other"], -1)
    tab.page_handles.general.upscaleModelComboBox = exact
    tab.prefer_scale_matched_model()
    assert exact.currentIndex() == 0


# --------------------------------------------------------------------------------------------------------------------
# Queue row state tooltip follows the language switch
# --------------------------------------------------------------------------------------------------------------------


def test_queue_row_state_tooltip_is_language_aware_and_restores(language, tmp_path):
    from src.ui.widgets import queue_table

    state = _state("rendering", progress=0.5, elapsed=lambda: 10.0, source_seconds=20.0,
                   produced_seconds=lambda: 5.0, fps=24.0)
    job = SimpleNamespace(inputFile="D:/videos/clip.mkv", outputPath="D:/out/clip.mkv",
                          videoWidth=1920, videoHeight=1080, videoFps=30, videoFrameCount=240,
                          modelScale=2, interpolateTimes=1, upscaleModelFile=None,
                          interpolateModelFile=None, deblurModelFile=None, denoiseModelFile=None,
                          decompressModelFile=None, ensemble=False, state=state)
    queue = SimpleNamespace(getQueue=lambda: [job])
    provider = queue_table.queue_tooltip(queue)

    english = provider(0)
    assert english == state_text(state) == "50% 10s of 20s at 24.0fps. Duration: 5s of 20s"

    language.emit_language_changed("ru")
    russian = provider(0)
    assert russian == state_text(state, tr=lambda k: language.translate(k, "ru"),
                                 trf=lambda t, **f: language.translate(t, "ru").format(**f))
    assert russian != english and "Длительность:" in russian and " при 24.0fps" in russian

    language.emit_language_changed("en")
    assert provider(0) == english

    # The legacy Qt-free provider takes the same injected translators and keeps English by default.
    legacy = legacy_queue_tooltip(queue)
    assert legacy(0) == english
    tr, trf = _ru_translators()
    assert legacy_queue_tooltip(queue, tr=tr, trf=trf)(0) == russian

    # A row built without a provider can take the translators directly.
    direct = queue_table.queue_row_text(job, tr=tr, trf=trf)
    assert direct.tooltip == russian
    assert queue_table.queue_row_text(job).tooltip == english
