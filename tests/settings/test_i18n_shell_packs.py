"""Regressions for the I2 shell/settings/dialogs/startup JSON language packs.

Pins the exact English source and Russian translation for every migrated key, checks that
every migrated call site resolves a key present in both locales, and proves an offscreen
en -> ru -> en shell retranslate on unchanged widgets. The JSON packs are the single
catalogue: legacy source-string lookups no longer resolve after I6.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

EN_PACK = ROOT / "src/ui/text/i18n_packs/en/ui/shell.json"
RU_PACK = ROOT / "src/ui/text/i18n_packs/ru/ui/shell.json"

#: Every dotted key in the shell pack, with its exact (en, ru) values from the migrated strings.
PACK_VALUES: dict[str, tuple[str, str]] = {
    'ui.background.backend.error_detected': ('ERROR DETECTED IN BACKEND SETUP!\n{output}', 'ОБНАРУЖЕНА ОШИБКА НАСТРОЙКИ БЭКЕНДА!\n{output}'),
    'ui.background.backend.fatal_error': ('FATAL ERROR', 'КРИТИЧЕСКАЯ ОШИБКА'),
    'ui.background.main_window.added_to_queue': ('{name} Added to queue!', '{name} добавлен в очередь!'),
    'ui.background.main_window.adding_videos': ('Adding videos: {current} / {total}', 'Добавление видео: {current} / {total}'),
    'ui.background.main_window.backend_required_tooltip': ('Please install at least one backend to enable processing.', 'Установите хотя бы один бэкенд, чтобы включить обработку.'),
    'ui.background.main_window.cannot_start': ('Cannot start: {why}', 'Невозможно запустить: {why}'),
    'ui.background.main_window.confirm_exit': ('Are you sure you want to exit?', 'Вы уверены, что хотите выйти?'),
    'ui.background.main_window.could_not_read_folder': ('Could not read the folder: {message}', 'Не удалось прочитать папку: {message}'),
    'ui.background.main_window.end_time_error': ('End time must be greater than start time!', 'Время окончания должно быть больше времени начала!'),
    'ui.background.main_window.filter_ncnn_bin': ('NCNN Bin (*.bin)', 'Бинарный файл NCNN (*.bin)'),
    'ui.background.main_window.filter_pytorch_model': ('PyTorch Model (*.pth *.safetensors)', 'Модель PyTorch (*.pth *.safetensors)'),
    'ui.background.main_window.filter_video_files': ('Video files (*.mp4 *.mov *.webm *.mkv);;All Files (*)', 'Видеофайлы (*.mp4 *.mov *.webm *.mkv);;Все файлы (*)'),
    'ui.background.main_window.instance_running_heading': ('Instance Running', 'Приложение уже запущено'),
    'ui.background.main_window.instance_running_text': ('Another instance of REAL Video Enhancer is already running.\n\nUse --allow-multiple (or --unlock) to start another copy.', 'Другой экземпляр REAL Video Enhancer уже запущен.\n\nИспользуйте --allow-multiple (или --unlock), чтобы запустить ещё одну копию.'),
    'ui.background.main_window.loaded_of_videos': ('Loaded {loaded} of {total} videos - {count} could not be read: {names}', 'Загружено {loaded} из {total} видео — {count} не удалось прочитать: {names}'),
    'ui.background.main_window.loaded_videos': ('Loaded {loaded} videos', 'Загружено {loaded} видео'),
    'ui.background.main_window.model_import_failed': ('Failed to import model!\nPlease try again.', 'Не удалось импортировать модель!\nПопробуйте снова.'),
    'ui.background.main_window.model_imported': ('Model imported successfully!\nPlease restart the app for the changes to take effect.', 'Модель успешно импортирована!\nПерезапустите приложение, чтобы изменения вступили в силу.'),
    'ui.background.main_window.multi_file': ('Multi File', 'Несколько файлов'),
    'ui.background.main_window.no_valid_videos': ('No valid videos found in the selected folder!', 'В выбранной папке не найдено подходящих видео!'),
    'ui.background.main_window.no_videos_loaded': ('No videos loaded - pick the folder again.', 'Видео не загружены — выберите папку снова.'),
    'ui.background.main_window.no_videos_read': ('No videos could be read - {count} refused: {names}', 'Не удалось прочитать ни одного видео — отклонено {count}: {names}'),
    'ui.background.main_window.not_valid_input': ('Not a valid input!', 'Недопустимый входной файл!'),
    'ui.background.main_window.nothing_to_render': ('Nothing to render: every job is finished, cancelled or failed.', 'Запускать нечего: все задачи в очереди завершены, отменены или провалены.'),
    'ui.background.main_window.output_file_in_queue': ('Output file already in queue!', 'Выходной файл уже в очереди!'),
    'ui.background.main_window.reading_videos': ('Reading videos: {current} / {total}', 'Чтение видео: {current} / {total}'),
    'ui.background.main_window.render_queue_empty': ('Render queue is empty!', 'Очередь рендера пуста!'),
    'ui.background.main_window.select_bin_file': ('Please select a bin file!', 'Выберите файл .bin!'),
    'ui.background.main_window.select_file': ('Select File', 'Выбрать файл'),
    'ui.background.main_window.select_input_directory': ('Select Input Directory', 'Выбрать папку входа'),
    'ui.background.main_window.select_model': ('Please select at least one model!', 'Выберите хотя бы одну модель!'),
    'ui.background.main_window.select_model_file': ('Please select a model file!', 'Выберите файл модели!'),
    'ui.background.main_window.select_ncnn_bin': ('Select NCNN Bin', 'Выбрать bin-файл NCNN'),
    'ui.background.main_window.select_ncnn_param': ('Select NCNN Param', 'Выбрать param-файл NCNN'),
    'ui.background.main_window.select_output_directory': ('Select Output Directory', 'Выбрать папку вывода'),
    'ui.background.main_window.select_param_file': ('Please select a param file!', 'Выберите файл .param!'),
    'ui.background.main_window.select_pytorch_model': ('Select PyTorch Model', 'Выбрать модель PyTorch'),
    'ui.background.main_window.select_video_file': ('Please select a video file!', 'Выберите видеофайл!'),
    'ui.background.main_window.simple_install_question': ('Do you want to use simple installation?\n(Recommended for most users)', 'Использовать простую установку?\n(Рекомендуется большинству пользователей)'),
    'ui.background.main_window.still_adding_folder': ('Still adding the folder...', 'Добавление папки ещё идёт...'),
    'ui.background.main_window.still_reading_file': ('Still reading the file...', 'Чтение файла ещё идёт...'),
    'ui.background.main_window.still_reading_folder': ('Still reading the folder - adding every file when it finishes.', 'Чтение папки ещё идёт — все файлы будут добавлены по завершении.'),
    'ui.background.main_window.unable_add_queue': ("Unable to add to render queue.\nModel can't be downloaded.\nPlease check your network and try again.", 'Не удалось добавить в очередь рендера.\nМодель не может быть загружена.\nПроверьте сеть и попробуйте снова.'),
    'ui.background.main_window.unable_download_model': ('Unable to download model, please check your network and try again.', 'Не удалось загрузить модель. Проверьте сеть и попробуйте снова.'),
    'ui.background.main_window.unable_download_scene_model': ('Unable to download scene detection model, please check your network and try again.', 'Не удалось загрузить модель определения сцен. Проверьте сеть и попробуйте снова.'),
    'ui.background.main_window.video_not_loaded': ('Video is not loaded!', 'Видео не загружено!'),
    'ui.background.main_window.welcome_no_backend': ('Welcome to REAL Video Enhancer!\nPlease install at least one backend to get started.', 'Добро пожаловать в REAL Video Enhancer!\nУстановите хотя бы один бэкенд, чтобы начать.'),
    'ui.background.network.no_connection': ('No Network Connection', 'Нет подключения к сети'),
    'ui.background.network.required': ('Network is required for this action!\nPlease connect to a network.', 'Для этого действия нужна сеть!\nПодключитесь к сети.'),
    'ui.dialogs.backend_popup.return_code': ('Process finished with return code {code}', 'Процесс завершён с кодом возврата {code}'),
    'ui.dialogs.backend_popup.title': ('Setting Up Backend', 'Настройка бэкенда'),
    'ui.dialogs.buttons.cancel': ('Cancel', 'Отмена'),
    'ui.dialogs.buttons.no': ('No', 'Нет'),
    'ui.dialogs.buttons.ok': ('OK', 'ОК'),
    'ui.dialogs.buttons.yes': ('Yes', 'Да'),
    'ui.dialogs.command_output.download_mb': ('Downloading {done} / {total} MB ({percent}%)', 'Загрузка {done} / {total} МБ ({percent}%)'),
    'ui.dialogs.command_output.download_percent': ('Downloading {percent}%', 'Загрузка {percent}%'),
    'ui.dialogs.command_output.installing': ('Installing packages...', 'Установка пакетов...'),
    'ui.dialogs.command_output.title': ('Running Command', 'Выполнение команды'),
    'ui.dialogs.download_progress.progress': ('{title} — {percent}%', '{title} — {percent} %'),
    'ui.dialogs.download_progress.title': ('Downloading', 'Загрузка'),
    'ui.dialogs.setup_download.failed': ('Download failed: {message}', 'Ошибка загрузки: {message}'),
    'ui.dialogs.setup_download.finishing': ('(finishing)', '(завершение)'),
    'ui.dialogs.setup_download.preparing': ('Preparing downloads...', 'Подготовка загрузок...'),
    'ui.dialogs.setup_download.step': ('Step {i}/{n} — {title}', 'Шаг {i}/{n} — {title}'),
    'ui.dialogs.setup_download.step_error': ('{title}: {error}', '{title} — {error}'),
    'ui.dialogs.setup_download.title': ('Setting up REAL Video Enhancer', 'Настройка приложения'),
    'ui.dialogs.text_output.title': ('Information', 'Информация'),
    'ui.home.accessible_description': ('Read-only document. Home/End jump to the start/end; PageUp/PageDown scroll; Up/Down leave the pane; Tab moves focus on.', 'Документ только для чтения. Home/End переходят к началу/концу; PageUp/PageDown прокручивают; Up/Down покидают панель; Tab переводит фокус дальше.'),
    'ui.home.label_github_page': ('GitHub Page', 'Страница GitHub'),
    'ui.home.label_support_me': ('Support Me!', 'Поддержите меня!'),
    'ui.home.release_notes_fallback': ('_No release notes bundled._', '_Нет встроенных примечаний к выпуску._'),
    'ui.home.status_tip_support_me': ('"Support Me!"', '«Поддержите меня!»'),
    'ui.logs.tab_logs': ('Logs', 'Журнал'),
    'ui.shell.depth_warning.body': ("Warning: the selected bit depth ({chosen} bit) is below the source video's ({depth} bit). This can shift colours in the output. In most cases we recommend using the source bit depth. If you know what you are doing, you can turn this warning off in the Settings.", 'Внимание: выбранная битность ({chosen} бит) ниже исходной у видео ({depth} бит). Это может создать отклонения на выходе. В большинстве случаев советуем использовать исходную битность. Если вы знаете, что делаете, можете отключить это предупреждение в настройках.'),
    'ui.shell.depth_warning.recommended': ('This is the recommended setting', 'Это рекомендованный параметр'),
    'ui.shell.process_page.button_render_preview': ('Render Preview', 'Предпросмотр рендера'),
    'ui.shell.process_page.label_end_time': ('End Time (seconds)', 'Конец (секунды)'),
    'ui.shell.process_page.label_start_time': ('Start Time (seconds)', 'Начало (секунды)'),
    'ui.shell.process_page.tab_encoder_options': ('Encoder Options', 'Параметры кодирования'),
    'ui.shell.process_page.tab_general': ('General', 'Общие'),
    'ui.shell.process_page.tab_render_queue': ('Render Queue', 'Очередь рендера'),
    'ui.shell.process_page.tooltip_band_collapse': ('Collapse the preview band', 'Свернуть полосу превью'),
    'ui.shell.process_page.tooltip_band_expand': ('Expand the preview band', 'Развернуть полосу превью'),
    'ui.shell.process_page.tooltip_preview_line_1': ('- Renders a small portion of the video to show the results (most useful for upscaling)', '- Рендерит небольшой фрагмент видео, чтобы показать результат (полезнее всего для увеличения)'),
    'ui.shell.process_page.tooltip_preview_title': ('Render Preview:', 'Предпросмотр рендера:'),
    'ui.shell.rail.download': ('Download', 'Загрузки'),
    'ui.shell.rail.home': ('Home', 'Главная'),
    'ui.shell.rail.process': ('Process', 'Процесс'),
    'ui.shell.rail.settings': ('Settings', 'Настройки'),
    'ui.shell.settings_page.button_apply': ('Apply', 'Применить'),
    'ui.shell.settings_page.button_reset': ('Reset Settings', 'Сбросить настройки'),
    'ui.shell.settings_page.tab_advanced': ('Advanced', 'Дополнительно'),
    'ui.shell.settings_page.tab_output': ('Output Settings', 'Настройки вывода'),
    'ui.shell.settings_page.tab_render': ('Render Settings', 'Настройки рендера'),
    'ui.shell.settings_page.tab_rve': ('RVE Settings', 'Настройки RVE'),
    'ui.startup.line_app_version': ('  REAL Video Enhancer: {app_version}', '  REAL Video Enhancer, версия: {app_version}'),
    'ui.startup.line_backends': ('  Backends: {backends}', '  Бэкенды: {backends}'),
    'ui.startup.line_cpu': ('  CPU: {cpu_info}', '  ЦП: {cpu_info}'),
    'ui.startup.line_fp16_support': ('  FP16 support: {value}', '  Поддержка FP16: {value}'),
    'ui.startup.line_gpu': ('  GPU: {gpu}', '  GPU (видеокарта): {gpu}'),
    'ui.startup.line_gpu_indexed': ('  GPU {index}: {name}', '  Видеокарта {index}: {name}'),
    'ui.startup.line_gpu_none': ('  GPU: Not detected', '  GPU: не обнаружен'),
    'ui.startup.line_local_backend': ('  Local backend: {value}', '  Локальный бэкенд: {value}'),
    'ui.startup.line_ncnn': ('  NCNN: {ncnn}', '  NCNN версия: {ncnn}'),
    'ui.startup.line_os': ('  OS: {os_info}', '  ОС: {os_info}'),
    'ui.startup.line_python': ('  Python: {python_version}', '  Версия Python: {python_version}'),
    'ui.startup.line_pytorch': ('  PyTorch: {pytorch}', '  PyTorch версия: {pytorch}'),
    'ui.startup.line_ram': ('  RAM: {ram_info}', '  ОЗУ: {ram_info}'),
    'ui.startup.line_rve_backend': ('  RVE Backend: {version}', '  Бэкенд RVE: {version}'),
    'ui.startup.line_tensorrt': ('  TensorRT: {tensorrt}', '  Версия TensorRT: {tensorrt}'),
    'ui.startup.line_tensorrt_flavors': ('  TensorRT flavors: {flavors}', '  Варианты TensorRT: {flavors}'),
    'ui.startup.line_torch_tensorrt': ('  Torch-TensorRT: {torch_tensorrt}', '  Torch-TensorRT версия: {torch_tensorrt}'),
    'ui.startup.line_working_directory': ('  Working directory: {working_directory}', '  Рабочая папка: {working_directory}'),
    'ui.startup.no': ('No', 'Нет'),
    'ui.startup.software_heading': ('Software Information:', 'Программная информация:'),
    'ui.startup.system_heading': ('System Information:', 'Системная информация:'),
    'ui.startup.yes': ('Yes', 'Да'),
}

#: The 13 source files migrated in this wave (everything except the two packs and this test).
MIGRATED_SOURCES = (
    "REAL-Video-Enhancer.py",
    "src/ui/shell/window.py",
    "src/ui/pages/settings_page.py",
    "src/ui/pages/proc_page.py",
    "src/ui/pages/home_page.py",
    "src/ui/pages/logs_page.py",
    "src/ui/pages/render_queue_tab.py",
    "src/ui/tabs/HomeTab.py",
    "src/ui/dialogs/QTcustom.py",
    "src/ui/dialogs/toolkit_dialogs.py",
    "src/ui/use_cases/startup.py",
    "src/ui/widgets/combo_depth_warning.py",
    "src/Backendhandler.py",
)


def _flatten(obj: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in obj.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, dotted))
        else:
            out[dotted] = value
    return out


def _call_site_keys(rel: str) -> list[str]:
    """All literal dotted keys passed through a translation wrapper, plus pack-key constants."""
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
    module_constants: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(value, str) and value.startswith("ui."):
                module_constants[node.targets[0].id] = value
            elif isinstance(value, dict):
                for item in value.values():
                    if isinstance(item, str) and item.startswith("ui."):
                        module_constants.setdefault("__dict__", item)
    keys: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain: list[str] = []
        current = node.func
        while isinstance(current, ast.Attribute):
            chain.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            chain.append(current.id)
        chain.reverse()
        is_wrapper = (
            (len(chain) >= 2 and chain[-1] in {"translate", "tr", "trf", "tooltip"}
             and ("i18n" in chain[:-2] or chain[-2] == "i18n"))
            or (len(chain) >= 2 and chain[-1] == "translate" and "QCoreApplication" in chain[:-1])
        )
        if is_wrapper:
            for arg in node.args:
                for literal in ast.walk(arg) if isinstance(arg, ast.IfExp) else (arg,):
                    if isinstance(literal, ast.Constant) and isinstance(literal.value, str) and literal.value.startswith("ui."):
                        keys.append(literal.value)
                    elif isinstance(literal, ast.Name) and literal.id in module_constants:
                        keys.append(module_constants[literal.id])
        if chain and chain[-1] == "translate" and "QCoreApplication" in chain[:-1]:
            raise AssertionError(f"{rel}:{node.lineno}: QCoreApplication.translate bypasses JSON packs")
    return keys


@pytest.fixture()
def i18n_env(qapp):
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
        qapp.processEvents()


def _settle(qapp, rounds: int = 10) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _button_text(button) -> str:
    value = getattr(button, "_text", None)
    if isinstance(value, str) and value:
        return value
    try:
        return " ".join(region.text for region in button.regions() if getattr(region, "text", None))
    except Exception:
        return ""


# --- a) mirrored nested key sets and every migrated call site resolves -------------------------


def test_shell_packs_mirror_each_other_and_pin_exact_values():
    en = _flatten(json.loads(EN_PACK.read_text(encoding="utf-8")))
    ru = _flatten(json.loads(RU_PACK.read_text(encoding="utf-8")))
    assert set(en) == set(ru) == set(PACK_VALUES)
    assert all(value.strip() for value in (*en.values(), *ru.values()))
    for key, (english, russian) in PACK_VALUES.items():
        assert en[key] == english, key
        assert ru[key] == russian, key
    assert set(en) == set(PACK_VALUES)


def test_every_migrated_call_site_uses_a_key_present_in_both_packs():
    en = _flatten(json.loads(EN_PACK.read_text(encoding="utf-8")))
    ru = _flatten(json.loads(RU_PACK.read_text(encoding="utf-8")))
    used: set[str] = set()
    # logs_page and render_queue_tab own no translatable literals of their own: their retranslate passes delegate
    # to runtime log content and to the queue table's header strip.
    no_literal_sources = {
        "src/ui/pages/logs_page.py",
        "src/ui/pages/render_queue_tab.py",
        "src/ui/use_cases/startup.py",  # its REPORT_PACK_KEYS table is checked directly below
    }
    for rel in MIGRATED_SOURCES:
        keys = _call_site_keys(rel)
        if rel not in no_literal_sources:
            assert keys, f"no dotted pack keys found in {rel}"
        for key in keys:
            assert key in en and key in ru, f"{rel}: missing pack key {key!r}"
            used.add(key)
    # Report keys are reached through startup.REPORT_PACK_KEYS, not literals at the call site.
    from src.ui.use_cases.startup import REPORT_PACK_KEYS

    for key in REPORT_PACK_KEYS.values():
        assert key in en and key in ru, f"startup report missing pack key {key!r}"
        used.add(key)
    assert len(used) == len(PACK_VALUES), f"unexercised pack keys: {sorted(set(PACK_VALUES) - used)}"


# --- b) direct facade lookup for representative plain, formatted and tooltip-markup keys ------


def test_facade_lookup_returns_exact_en_and_ru_text(i18n_env):
    i18n = i18n_env
    representative = (
        "ui.shell.rail.home",
        "ui.shell.settings_page.tab_rve",
        "ui.shell.process_page.label_start_time",
        "ui.dialogs.download_progress.title",
        "ui.dialogs.buttons.ok",
        "ui.home.accessible_description",
        "ui.startup.system_heading",
        "ui.background.backend.fatal_error",
        "ui.background.main_window.simple_install_question",
        "ui.shell.depth_warning.body",
    )
    for key in representative:
        english, russian = PACK_VALUES[key]
        assert i18n.translate(key, "en") == english, key
        assert i18n.translate(key, "ru") == russian, key
        assert i18n.tr(key) == english, key
        i18n.emit_language_changed("ru")
        assert i18n.tr(key) == russian, key
        i18n.emit_language_changed("en")

    assert i18n.trf("ui.background.main_window.added_to_queue", name="clip.mp4") == "clip.mp4 Added to queue!"
    i18n.emit_language_changed("ru")
    assert i18n.trf("ui.background.main_window.added_to_queue", name="clip.mp4") == "clip.mp4 добавлен в очередь!"
    assert i18n.trf("ui.dialogs.setup_download.step", i=1, n=2, title="ffmpeg") == "Шаг 1/2 — ffmpeg"
    doc = i18n.tooltip(
        "ui.shell.process_page.tooltip_preview_title",
        "ui.shell.process_page.tooltip_preview_line_1",
    )
    assert doc.startswith("<html><head/><body>")
    assert "Предпросмотр рендера:" in doc
    assert "Рендерит небольшой фрагмент видео" in doc
    assert "<html>" not in i18n.translate("ui.shell.process_page.tooltip_preview_title", "ru")
    i18n.emit_language_changed("en")
    assert "Render Preview:" in i18n.tooltip(
        "ui.shell.process_page.tooltip_preview_title",
        "ui.shell.process_page.tooltip_preview_line_1",
    )


# --- c) real shell/page retranslate en -> ru -> en on unchanged widgets ------------------------


def test_real_shell_retranslate_switches_migrated_widgets_without_rebuild(i18n_env, qapp):
    from PySide6.QtWidgets import QMainWindow

    from src.ui.shell.window import MainWindowShell

    i18n = i18n_env
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    _settle(qapp)
    try:
        home_btn = shell.page_handles.menu.homeBtn
        apply_btn = shell.settingsPage_page.applySettingsBtn
        rve_tab = shell.settingsPage_page.tabWidget
        start_label = shell.procPage_page.label_9
        preview_button = shell.page_handles.proc.renderPreviewBtn
        rve_index = rve_tab.indexOf(shell.settingsPage_page.rveSettings)

        assert home_btn.toolTip() == "Home"
        assert _button_text(apply_btn) == "Apply"
        assert rve_tab.tabText(rve_index) == "RVE Settings"
        assert start_label.text() == "Start Time (seconds)"
        assert _button_text(preview_button) == "Render Preview"
        assert "Render Preview:" in preview_button.toolTip()

        i18n.emit_language_changed("ru")
        _settle(qapp)
        assert shell.page_handles.menu.homeBtn is home_btn
        assert shell.settingsPage_page.applySettingsBtn is apply_btn
        assert shell.procPage_page.label_9 is start_label
        assert home_btn.toolTip() == "Главная"
        assert _button_text(apply_btn) == "Применить"
        assert rve_tab.tabText(rve_index) == "Настройки RVE"
        assert start_label.text() == "Начало (секунды)"
        assert _button_text(preview_button) == "Предпросмотр рендера"
        preview_tip = preview_button.toolTip()
        assert "Предпросмотр рендера:" in preview_tip
        assert "Рендерит небольшой фрагмент видео" in preview_tip

        i18n.emit_language_changed("en")
        _settle(qapp)
        assert home_btn.toolTip() == "Home"
        assert _button_text(apply_btn) == "Apply"
        assert rve_tab.tabText(rve_index) == "RVE Settings"
        assert start_label.text() == "Start Time (seconds)"
        assert _button_text(preview_button) == "Render Preview"
        assert "Render Preview:" in preview_button.toolTip()
    finally:
        window.close()
        window.deleteLater()
        _settle(qapp)


# --- d) the JSON packs are the single catalogue; legacy source-string lookups are gone ----------


def test_legacy_source_key_lookup_is_gone(i18n_env):
    from src.ui.text import i18n

    assert not hasattr(i18n, "TRANSLATIONS")
    assert i18n.translate("ui.render.batch_add.nothing_added", "ru") == "Ничего не добавлено"
    assert i18n.translate("ui.queue.rows.caption_exports", "ru") == "Экспорт"
    assert i18n.translate("ui.render.batch_add.nothing_added", "en") == "Nothing added"
    # English source strings no longer resolve through a legacy table.
    assert i18n.translate("Nothing added", "ru") == "Nothing added"
    assert i18n.translate("Exports", "ru") == "Exports"
    assert i18n.translate("Nothing added", "en") == "Nothing added"
