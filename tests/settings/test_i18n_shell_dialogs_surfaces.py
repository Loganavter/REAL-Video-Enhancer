"""Offscreen proofs for wave S: shell/startup/dialog RU translations and runtime refresh.

Covers the owned surfaces end to end without a live display, network, backend, or modal exec():
* toolkit dialog chrome built non-modally under ``ru`` and restored under ``en``;
* the startup system report's injected translator seam and byte-identical English default;
* the Home report + read-only accessible description + release-notes fallback following en -> ru -> en;
* batch/toast template translation through ``i18n.trf`` (and the shipped call site for the progress toast);
* QTcustom network popups and Backendhandler's fatal popup through the translation seam;
* the model display-label seam: ``last_upscale_model`` stores the raw English catalogue label, with an identity
  fallback when ``ModelHandler.raw_model_label`` is absent.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

ROOT = Path(__file__).resolve().parents[2]

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
if "cpuinfo" not in sys.modules:
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *a, **k: {"brand_raw": "unknown"}
    sys.modules["cpuinfo"] = _cpuinfo
if "pypresence" not in sys.modules:
    _pypresence = types.ModuleType("pypresence")
    _pypresence.Presence = object
    sys.modules["pypresence"] = _pypresence


def _settle(qapp, rounds: int = 8) -> None:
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


@pytest.fixture()
def i18n_env(qapp):
    """The real i18n module at English with the session application and toolkit theme installed."""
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
        _settle(qapp)


# --- 1. toolkit dialogs: RU chrome at construction, EN restore ------------------------------------------------


def test_toolkit_dialog_chrome_is_russian_in_ru_and_restores_in_en(i18n_env, qapp):
    from src.ui.dialogs.toolkit_dialogs import (
        ConfirmPopup,
        DisplayCommandOutputPopup,
        DownloadProgressPopup,
        RegularQTPopup,
        SettingUpBackendPopup,
        SetupDownloadPopup,
        TextOutputPopup,
    )

    i18n = i18n_env
    i18n.emit_language_changed("ru")
    _settle(qapp)

    dialogs = []
    try:
        popup = RegularQTPopup(message="", blocking=False)
        dialogs.append(popup)
        assert _button_text(popup.ok_button) == "ОК"

        confirm = ConfirmPopup(message="", blocking=False)
        dialogs.append(confirm)
        assert _button_text(confirm.yes_button) == "Да"
        assert _button_text(confirm.no_button) == "Нет"

        progress = DownloadProgressPopup(
            link="https://example.invalid/x", downloadLocation="/tmp/unused", blocking=False
        )
        dialogs.append(progress)
        assert progress.windowTitle() == "Загрузка"
        assert _button_text(progress.cancel_button) == "Отмена"
        progress.setProgress(50)
        assert progress.label.text() == "Загрузка — 50 %"

        setup = SetupDownloadPopup([], blocking=False)
        dialogs.append(setup)
        assert setup.windowTitle() == "Настройка приложения"
        assert setup.label.text() == "Настройка приложения"
        assert setup.step_label.text() == "Подготовка загрузок..."
        assert _button_text(setup.cancel_button) == "Отмена"
        setup._on_failed("boom")
        assert setup.step_label.text() == "Ошибка загрузки: boom"

        command = DisplayCommandOutputPopup(command="", blocking=False)
        dialogs.append(command)
        assert command.windowTitle() == "Выполнение команды"
        assert _button_text(command.pushButton) == "Отмена"
        command.setProgress("Progress 5000000 of 10000000")
        assert command.statusLabel.text() == "Загрузка 5.0 / 10.0 МБ (50%)"
        command.setProgress("Installing collected packages: demo")
        assert command.statusLabel.text() == "Установка пакетов..."

        output = TextOutputPopup(message="", title="ui.background.backend.fatal_error", blocking=False)
        dialogs.append(output)
        assert output.windowTitle() == "КРИТИЧЕСКАЯ ОШИБКА"
        default_output = TextOutputPopup(message="", blocking=False)
        dialogs.append(default_output)
        assert default_output.windowTitle() == "Информация"

        backend = SettingUpBackendPopup(command=[], blocking=False)
        dialogs.append(backend)
        assert backend.windowTitle() == "Настройка бэкенда"
        assert backend.label.get_original_text() == "Настройка бэкенда"
    finally:
        for dialog in dialogs:
            dialog.close()
        _settle(qapp)

    i18n.emit_language_changed("en")
    _settle(qapp)
    restored = []
    try:
        progress_en = DownloadProgressPopup(
            link="https://example.invalid/x", downloadLocation="/tmp/unused", blocking=False
        )
        restored.append(progress_en)
        assert progress_en.windowTitle() == "Downloading"
        assert _button_text(progress_en.cancel_button) == "Cancel"
        progress_en.setProgress(50)
        assert progress_en.label.text() == "Downloading — 50%"

        setup_en = SetupDownloadPopup([], blocking=False)
        restored.append(setup_en)
        assert setup_en.windowTitle() == "Setting up REAL Video Enhancer"
        assert setup_en.step_label.text() == "Preparing downloads..."
        setup_en._on_failed("boom")
        assert setup_en.step_label.text() == "Download failed: boom"

        command_en = DisplayCommandOutputPopup(command="", blocking=False)
        restored.append(command_en)
        command_en.setProgress("Progress 5000000 of 10000000")
        assert command_en.statusLabel.text() == "Downloading 5.0 / 10.0 MB (50%)"

        text_en = TextOutputPopup(message="", blocking=False)
        restored.append(text_en)
        assert text_en.windowTitle() == "Information"

        popup_en = RegularQTPopup(message="", blocking=False)
        restored.append(popup_en)
        assert _button_text(popup_en.ok_button) == "OK"
        confirm_en = ConfirmPopup(message="", blocking=False)
        restored.append(confirm_en)
        assert _button_text(confirm_en.yes_button) == "Yes"
        assert _button_text(confirm_en.no_button) == "No"
    finally:
        for dialog in restored:
            dialog.close()
        _settle(qapp)


# --- 2. startup report: English identity, injected seam, RU output --------------------------------------------


def _report_kwargs():
    return {
        "os_info": "EndeavourOS rolling x86_64",
        "cpu_info": "AMD Ryzen 5 5600 6-Core Processor",
        "ram_info": "31.24 GB",
        "app_version": "2.4.1",
        "python_version": "3.12.9",
        "local_backend": True,
        "working_directory": "/workspace/REAL-Video-Enhancer",
        "backend_output": (
            "RVE Backend Version: 2.4.1-dev16\n"
            "TensorRT Version: 10.12.0.36\n"
            "TensorRT Flavor: standard\n"
            "TensorRT Flavors Available: standard\n"
            "PyTorch Version: 2.9.0+cu130\n"
            "PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti\n"
            "Half precision support: True\n"
            "Available Backends: ['tensorrt', 'pytorch (cuda)']"
        ),
    }


def test_startup_report_default_is_byte_identical_english_and_uses_injected_seam(i18n_env):
    from src.app import startup

    i18n = i18n_env
    kwargs = _report_kwargs()
    baseline = startup.format_system_report(**kwargs)
    translated_english = startup.format_system_report(**kwargs, tr=i18n.translate, trf=i18n.trf)
    assert translated_english == baseline
    assert "System Information:" in baseline
    assert "  Local backend: Yes" in baseline
    assert "  FP16 support: Yes" in baseline

    # Marker translator proves every report line passes through the injected seam (no hidden English literal).
    seen: list[str] = []

    def marker_tr(text: str) -> str:
        seen.append(text)
        return f"<{text}>"

    marked = startup.format_system_report(**kwargs, tr=marker_tr)
    assert seen, "format_system_report ignored the injected tr callable"
    assert "ui.startup.system_heading" in seen
    assert "ui.startup.line_local_backend" in seen
    assert "ui.startup.software_heading" in seen
    assert marked.splitlines()[0] == "<ui.startup.system_heading>"


def test_startup_report_round_trips_en_ru_en(i18n_env):
    from src.app import startup

    i18n = i18n_env
    kwargs = _report_kwargs()
    english = startup.format_system_report(**kwargs, tr=i18n.translate, trf=i18n.trf)

    i18n.emit_language_changed("ru")
    russian = startup.format_system_report(**kwargs, tr=i18n.translate, trf=i18n.trf)
    assert russian.splitlines()[0] == "Системная информация:"
    assert "  ОС: EndeavourOS rolling x86_64" in russian
    assert "  GPU (видеокарта): NVIDIA GeForce RTX 4060 Ti" in russian
    assert "  Локальный бэкенд: Да" in russian
    assert "  Поддержка FP16: Да" in russian
    assert "  Бэкенды: TensorRT, PyTorch (CUDA)" in russian
    assert "System Information:" not in russian

    no_backend = startup.format_system_report(
        **{**kwargs, "local_backend": False}, tr=i18n.translate, trf=i18n.trf
    )
    assert "  Локальный бэкенд: Нет" in no_backend

    i18n.emit_language_changed("en")
    restored = startup.format_system_report(**kwargs, tr=i18n.translate, trf=i18n.trf)
    assert restored == english


# --- 3. Home system report, accessible description and notes fallback follow the language switch --------------


def _window_home_report_method():
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    found = next(
        (node for node in window.body if isinstance(node, ast.FunctionDef) and node.name == "_home_report_text"),
        None,
    )
    assert found is not None, "MainWindow._home_report_text is missing"
    from src.app import startup as startup_io

    scope: dict = {"startup_io": startup_io}
    exec(compile(ast.Module(body=[found], type_ignores=[]), "REAL-Video-Enhancer.py", "exec"), scope)
    return scope["_home_report_text"]


def test_home_page_report_and_accessible_description_refresh_on_language_switch(i18n_env, qapp):
    from src.ui.pages.home_page import HomePagePage

    i18n = i18n_env
    i18n.install  # keep attribute accessed clearly
    page = HomePagePage()
    root = page.build()
    try:
        fake_window = SimpleNamespace(
            _home_report_inputs={
                key: value for key, value in _report_kwargs().items() if key != "backend_output"
            },
            fullOutput=_report_kwargs()["backend_output"],
        )
        provider = types.MethodType(_window_home_report_method(), fake_window)
        page.set_system_info_provider(provider)
        i18n.install(root)

        english = page.systemInfoText.toPlainText()
        assert "System Information:" in english
        assert "Local backend: Yes" in english
        assert "Read-only document." in page.systemInfoText.accessibleDescription()
        pane_identity = page.systemInfoText

        i18n.emit_language_changed("ru")
        _settle(qapp)
        russian = page.systemInfoText.toPlainText()
        assert page.systemInfoText is pane_identity, "the switch rebuilt the Home page instead of repainting it"
        assert russian.splitlines()[0] == "Системная информация:"
        assert "Локальный бэкенд: Да" in russian
        assert "System Information:" not in russian
        assert "Документ только для чтения." in page.systemInfoText.accessibleDescription()

        i18n.emit_language_changed("en")
        _settle(qapp)
        restored = page.systemInfoText.toPlainText()
        assert restored == english
        assert page.systemInfoText.accessibleDescription().startswith("Read-only document.")
    finally:
        root.close()
        root.deleteLater()
        _settle(qapp)


def test_home_notes_fallback_translates_and_preserves_real_notes(i18n_env, qapp, monkeypatch):
    from src.ui.tabs import HomeTab as home_tab_module
    from src.ui.tabs.HomeTab import HomeTab
    from src.ui.pages.home_page import HomePagePage

    i18n = i18n_env
    monkeypatch.setattr(home_tab_module, "NOTES_FETCH_DELAY_MS", 600000)
    monkeypatch.setattr(HomeTab, "getChangelog", lambda self: "")

    page = HomePagePage()
    root = page.build()
    parent = SimpleNamespace(page_handles=SimpleNamespace(home=page))
    i18n.install(root)
    tab = HomeTab(parent)
    try:
        assert "No release notes bundled" in page.changeLogText.toPlainText()

        i18n.emit_language_changed("ru")
        _settle(qapp)
        assert "Нет встроенных примечаний к выпуску" in page.changeLogText.toPlainText()
        assert "No release notes bundled" not in page.changeLogText.toPlainText()

        i18n.emit_language_changed("en")
        _settle(qapp)
        assert "No release notes bundled" in page.changeLogText.toPlainText()
    finally:
        tab.stop_notes_fetch()
        root.close()
        root.deleteLater()
        _settle(qapp)

    # Real (non-fallback) notes are runtime content and must survive a switch untouched.
    monkeypatch.setattr(HomeTab, "getChangelog", lambda self: "# Notes\n\nkeep these notes")
    page2 = HomePagePage()
    root2 = page2.build()
    parent2 = SimpleNamespace(page_handles=SimpleNamespace(home=page2))
    i18n.install(root2)
    tab2 = HomeTab(parent2)
    try:
        i18n.emit_language_changed("ru")
        _settle(qapp)
        assert "keep these notes" in page2.changeLogText.toPlainText()
    finally:
        tab2.stop_notes_fetch()
        i18n.emit_language_changed("en")
        root2.close()
        root2.deleteLater()
        _settle(qapp)


# --- 4. batch/toast template translation at the seam and at the shipped call site -----------------------------


def test_batch_and_toast_templates_translate_with_canonical_keys(i18n_env):
    i18n = i18n_env
    i18n.emit_language_changed("ru")

    assert i18n.trf("ui.background.main_window.added_to_queue", name="clip.mp4") == (
        "clip.mp4 добавлен в очередь!"
    )
    assert i18n.trf(
        "ui.background.main_window.adding_videos", current=25, total=100
    ) == "Добавление видео: 25 / 100"
    assert i18n.trf(
        "ui.background.main_window.reading_videos", current=10, total=100
    ) == "Чтение видео: 10 / 100"
    assert i18n.trf(
        "ui.background.main_window.cannot_start", why="no input"
    ) == "Невозможно запустить: no input"
    assert i18n.trf(
        "ui.background.main_window.could_not_read_folder", message="denied"
    ) == "Не удалось прочитать папку: denied"
    assert i18n.trf(
        "ui.background.main_window.loaded_of_videos",
        loaded=3, total=4, count=1, names="bad.mkv",
    ) == "Загружено 3 из 4 видео — 1 не удалось прочитать: bad.mkv"
    assert i18n.trf(
        "ui.background.main_window.no_videos_read",
        count=2, names="a.mkv, b.mkv",
    ) == "Не удалось прочитать ни одного видео — отклонено 2: a.mkv, b.mkv"
    assert i18n.translate("ui.background.main_window.still_reading_folder") == (
        "Чтение папки ещё идёт — все файлы будут добавлены по завершении."
    )
    assert i18n.translate("ui.background.main_window.select_video_file") == "Выберите видеофайл!"


def test_shipped_progress_toast_call_site_uses_ru_template(i18n_env, qapp):
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    method = next(node for node in window.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_pump_batch_queue_steps")
    notes: list[str] = []
    scope = {
        "QTimer": SimpleNamespace(singleShot=lambda *args, **kwargs: None),
        "NotificationOverlay": lambda message, parent, timeout=0: notes.append(str(message)),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "REAL-Video-Enhancer.py", "exec"), scope)
    i18n_env.emit_language_changed("ru")
    steps = iter([None])  # one slice, no StopIteration; count moves 24 -> 25 and fires the progress toast
    fake_window = SimpleNamespace(
        _batchQueueSteps=steps,
        _batchQueueTotal=100,
        _batchQueueCount=24,
        _batchAddBlockedPath=None,
        _pump_batch_queue_steps=lambda: None,
    )
    scope["_pump_batch_queue_steps"](fake_window)
    assert notes == ["Добавление видео: 25 / 100"]


# --- 5. QTcustom and Backendhandler fatal/network popups through the seam ------------------------------------


def test_qtcustom_network_popups_translate_and_preserve_exit(i18n_env, monkeypatch):
    from src.ui.dialogs import QTcustom

    i18n = i18n_env
    messages: list[str] = []
    exits: list[int] = []
    monkeypatch.setattr(QTcustom, "networkCheck", lambda hostname=None: False)
    monkeypatch.setattr(QTcustom, "RegularQTPopup", lambda message, *a, **k: messages.append(str(message)))
    monkeypatch.setattr(QTcustom.os, "_exit", lambda code: exits.append(code))

    i18n.emit_language_changed("ru")
    assert QTcustom.NetworkCheckPopup() is False
    assert messages[-1] == "Нет подключения к сети"

    QTcustom.needs_network_else_exit()
    assert messages[-1] == "Для этого действия нужна сеть!\nПодключитесь к сети."
    assert exits == [1]

    i18n.emit_language_changed("en")
    assert QTcustom.NetworkCheckPopup() is False
    assert messages[-1] == "No Network Connection"
    QTcustom.needs_network_else_exit()
    assert messages[-1] == "Network is required for this action!\nPlease connect to a network."
    assert exits == [1, 1]


def test_backendhandler_fatal_popup_translates_and_keeps_exit(i18n_env, monkeypatch, tmp_path):
    import subprocess

    from src import Backendhandler as backend_module
    from src.ui.backend_probe import show_fatal_backend_error
    from src.ui.dialogs import QTcustom

    i18n = i18n_env
    pops: list[tuple[str, str]] = []

    def fake_popup(message, title="", **kwargs):
        pops.append((str(message), str(title)))

    monkeypatch.setattr(QTcustom, "TextOutputPopup", fake_popup, raising=False)
    monkeypatch.setattr(backend_module.BackendHandler, "_cache_path", staticmethod(lambda: str(tmp_path / "cache.json")))
    monkeypatch.setattr(
        backend_module.BackendHandler,
        "_probe_plan",
        staticmethod(lambda: [{"kind": "legacy", "id": "legacy", "argv": ["probe"], "env": None}]),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(stdout="ERROR: boom\n", stderr="", returncode=0),
    )

    i18n.emit_language_changed("ru")
    with pytest.raises(SystemExit) as caught:
        backend_module.BackendHandler(None, fatal_error=show_fatal_backend_error).getAvailableBackends()
    assert caught.value.code == 1
    assert pops[-1] == (
        "ОБНАРУЖЕНА ОШИБКА НАСТРОЙКИ БЭКЕНДА!\nERROR: boom\n",
        "КРИТИЧЕСКАЯ ОШИБКА",
    )

    i18n.emit_language_changed("en")
    with pytest.raises(SystemExit) as caught_en:
        backend_module.BackendHandler(None, fatal_error=show_fatal_backend_error).getAvailableBackends()
    assert caught_en.value.code == 1
    assert pops[-1] == ("ERROR DETECTED IN BACKEND SETUP!\nERROR: boom\n", "FATAL ERROR")
    assert not (tmp_path / "cache.json").exists(), "the fatal callback path must not write the cache"


# --- 6. model raw-label storage seam --------------------------------------------------------------------------


def _start_render_method():
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    method = next(node for node in window.body if isinstance(node, ast.FunctionDef)
                  and node.name == "startRender")
    scope = {
        "NotificationOverlay": lambda *args, **kwargs: None,
        "log": lambda *args, **kwargs: None,
        "missing_input": None,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "REAL-Video-Enhancer.py", "exec"), scope)
    return scope["startRender"]


def _fake_start_window(chosen: str):
    writes: list[tuple[str, str]] = []

    class _Settings:
        def __init__(self):
            self.settings = {"last_upscale_model": ""}

        def writeSetting(self, key, value):
            writes.append((key, value))
            self.settings[key] = value

    general = SimpleNamespace(
        upscaleCheckBox=SimpleNamespace(isChecked=lambda: True),
        upscaleModelComboBox=SimpleNamespace(currentText=lambda: chosen),
    )
    queue = SimpleNamespace(getQueue=lambda: [])
    window = SimpleNamespace(
        page_handles=SimpleNamespace(general=general),
        settings=_Settings(),
        renderQueue=queue,
    )
    return window, writes


def test_start_render_stores_raw_model_label_with_identity_fallback(i18n_env, monkeypatch):
    from src.ui import model_catalogue

    start_render = _start_render_method()

    # Fallback path: no raw_model_label helper yet -> the chosen label is stored unchanged.
    monkeypatch.delattr(model_catalogue, "raw_model_label", raising=False)
    fallback_window, fallback_writes = _fake_start_window("Показанная модель 4x")
    start_render(fallback_window)
    assert fallback_writes == [("last_upscale_model", "Показанная модель 4x")]

    # With the wave-D seam present, the displayed (possibly translated) label is mapped back to its raw English form.
    monkeypatch.setattr(
        model_catalogue,
        "raw_model_label",
        lambda label: "RIFE 4.26 (Latest General Model, Recommended)",
        raising=False,
    )
    raw_window, raw_writes = _fake_start_window("RIFE 4.26 (русская подпись)")
    start_render(raw_window)
    assert raw_writes == [
        ("last_upscale_model", "RIFE 4.26 (Latest General Model, Recommended)")
    ]

    # An already-raw stored value is not written again.
    raw_window.settings.settings["last_upscale_model"] = "RIFE 4.26 (Latest General Model, Recommended)"
    start_render(raw_window)
    assert len(raw_writes) == 1


def test_home_tab_registers_retranslate_hook_on_shell_home_page_builder(i18n_env, qapp, monkeypatch):
    """Real shell: page_handles.home is the widget-handles dataclass; the hook lives on shell.homePage_page."""
    from src.ui.pages.home_page import HomePagePage
    from src.ui.tabs import HomeTab as home_tab_module
    from src.ui.tabs.HomeTab import HomeTab

    i18n = i18n_env
    monkeypatch.setattr(home_tab_module, "NOTES_FETCH_DELAY_MS", 600000)
    monkeypatch.setattr(HomeTab, "getChangelog", lambda self: "")

    page = HomePagePage()
    root = page.build()
    parent = SimpleNamespace(
        shell=SimpleNamespace(homePage_page=page),
        page_handles=SimpleNamespace(
            home=page._handles,
            menu=SimpleNamespace(pages=SimpleNamespace(name_of=lambda: "download")),
        ),
    )
    i18n.install(root)
    tab = HomeTab(parent)
    try:
        assert tab.retranslate in page._retranslate_hooks, (
            "HomeTab did not register its language hook on the shell's HomePagePage builder"
        )
        assert "No release notes bundled" in page.changeLogText.toPlainText()
        i18n.emit_language_changed("ru")
        _settle(qapp)
        assert "Нет встроенных примечаний к выпуску" in page.changeLogText.toPlainText()
        i18n.emit_language_changed("en")
        _settle(qapp)
        assert "No release notes bundled" in page.changeLogText.toPlainText()
    finally:
        tab.stop_notes_fetch()
        i18n.emit_language_changed("en")
        root.close()
        root.deleteLater()
        _settle(qapp)


def test_mainwindow_wires_home_report_provider_to_shell_home_page_builder():
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    assert "self.shell.homePage_page.set_system_info_provider(self._home_report_text)" in source
    assert "self.page_handles.home.set_system_info_provider" not in source
