"""Wave D surface tests: downloads/models RU catalogue, display labels and retranslation.

Covers the owned download/model surfaces without network, subprocess threads or a real display:
* the downloads/models JSON packs mirror en/ru keys with non-empty RU values, matching placeholders and no markup;
* ``DownloadDeps``/``DownloadModels``/``DownloadTab`` translate their user-visible titles, reasons and popups;
* ``DownloadTab``'s stateful TensorRT status tooltip is rebuilt through ``DownloadPagePage.retranslate()`` on a
  language switch and the page widgets keep their identity;
* ``ModelHandler`` exposes raw English catalogue source tables, translated ``getModels`` views, the
  ``display_model_label``/``raw_model_label`` seam, displayed-label-aware ``model_facts`` and language-stable
  ``getModelDisplayName`` output names, and the fallback popup through the seam.
"""

from __future__ import annotations

import json
import os
import re
import string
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


def _placeholders(text: str) -> set[str]:
    found: set[str] = set()
    for _literal, field, _spec, _conv in string.Formatter().parse(text):
        if field is None:
            continue
        name = re.split(r"[.\[!:]", field)[0]
        if name:
            found.add(name)
    return found


_PACK_FILES = {
    "en": ROOT / "src/ui/text/i18n_packs/en/ui/downloads.json",
    "ru": ROOT / "src/ui/text/i18n_packs/ru/ui/downloads.json",
}


def _flatten_pack(data: dict, prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in data.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_pack(value, dotted))
        else:
            flat[dotted] = value
    return flat


def _downloads_packs() -> tuple[dict[str, str], dict[str, str]]:
    return (
        _flatten_pack(json.loads(_PACK_FILES["en"].read_text(encoding="utf-8"))),
        _flatten_pack(json.loads(_PACK_FILES["ru"].read_text(encoding="utf-8"))),
    )


@pytest.fixture()
def language(qapp):
    from src.ui.text import i18n

    before = i18n.current_language()
    i18n.configure_i18n("en")
    try:
        yield i18n
    finally:
        i18n.configure_i18n(before)


@pytest.fixture()
def handler_env(language):
    from src.models import ModelHandler
    from src.ui import model_catalogue as ModelView

    # A shared user checkout may carry local custom models in custom_models/ that `scanCustomModels` merged into the
    # live tables at import; isolate these tests to the shipped catalogue and restore the caller's custom entries
    # afterwards so the assertions and cache sizes do not depend on the host's model directory.
    before = (
        dict(ModelHandler.customPytorchUpscaleModels),
        dict(ModelHandler.customNCNNUpscaleModels),
    )
    ModelHandler._publishCustomModels({}, {})
    try:
        yield language, ModelHandler, ModelView
    finally:
        ModelHandler._publishCustomModels(*before)
        language.configure_i18n("en")


# --- catalogue ------------------------------------------------------------------------------------------------


def test_downloads_ru_pack_is_well_formed_russian_catalogue():
    en, ru = _downloads_packs()
    assert set(en) == set(ru) and ru, "downloads packs must mirror their semantic key set"
    for key, value in ru.items():
        english = en[key]
        assert isinstance(value, str) and isinstance(english, str)
        assert key.strip() and value.strip(), key
        assert not re.search(r"</?[A-Za-z][^>]*>", value), f"markup in RU value for {key!r}"
        assert _placeholders(english) == _placeholders(value), (
            key, sorted(_placeholders(english)), sorted(_placeholders(value))
        )


def test_every_model_display_label_has_a_translation(handler_env):
    language, ModelHandler, ModelView = handler_env

    _en, ru = _downloads_packs()
    labels: set[str] = set()
    for backend in ("ncnn", "pytorch", "tensorrt", "directml"):
        for table in ModelView.getModels(backend):
            labels.update(table.keys())
    # `sudo_scene_detect` is the stored settings token/identifier (documented data), not prose.
    display_labels = labels - {"sudo_scene_detect"}
    assert len(display_labels) == 51, f"expected 51 model display labels, got {len(display_labels)}"
    for label in display_labels:
        key = ModelView._MODEL_LABEL_KEYS.get(label)
        assert key is not None, f"missing semantic key for model label {label!r}"
        assert key in ru, f"missing RU pack translation for model label {label!r} ({key})"
        translated = ru[key]
        assert translated.strip() and translated != label
    # User custom model file names are data, never translated or rewritten by the reverse map.
    for custom in ("2x-AniScale.pth", "2x-Futsuu-Anime(1).pth", "2x-LD-Anime-Compact.pth", "2x_Ani4K_Compact_35000.pth"):
        assert ModelView.display_model_label(custom) == custom
        assert ModelView.raw_model_label(custom) == custom


def test_model_label_translations_preserve_leading_scale_and_proper_names():
    from src.ui import model_catalogue as ModelView

    _en, ru = _downloads_packs()
    for label, key in ModelView._MODEL_LABEL_KEYS.items():
        if label.startswith(("RIFE ", "GMFSS", "Nomos8k", "DeH264", "SPAN", "AniSD", "ESRGAN")):
            translated = ru[key]
            assert translated != label and any("А" <= ch <= "я" for ch in translated), (label, translated)
    assert ru[ModelView._MODEL_LABEL_KEYS["sudo_maxxvit"]].startswith("sudo_maxxvit")
    assert "(4X)" in ru[ModelView._MODEL_LABEL_KEYS[
        "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)"]]
    assert "(2X)" in ru[ModelView._MODEL_LABEL_KEYS[
        "RealCUGAN Pro (Animation) (2X) (Slow)"]]


# --- DownloadDeps / DownloadModels ---------------------------------------------------------------------------


def _fake_download_surface(monkeypatch):
    from src.ui import downloads

    calls: list[tuple] = []
    networks: list[bool] = []

    class FakePopup:
        def __init__(self, *, link, downloadLocation, title):
            calls.append(("popup", title, link))

    monkeypatch.setattr(downloads.QTcustom, "DownloadProgressPopup", FakePopup)
    monkeypatch.setattr(downloads.QTcustom, "needs_network_else_exit", lambda: networks.append(True))
    return calls, networks, downloads.QtDownloadUI()


def test_download_deps_job_titles_are_translated(language, monkeypatch, tmp_path):
    from src.integrations import DownloadDeps
    from src.ui.downloads import QtDownloadUI

    language.configure_i18n("ru")
    monkeypatch.setattr(DownloadDeps, "USE_LOCAL_BACKEND", False)
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", "x86_64")
    monkeypatch.setattr(DownloadDeps, "PYTHON_VERSION", "3.12.9")
    monkeypatch.setattr(DownloadDeps.Backend, "download_path", str(tmp_path / "backend.tar.gz"))
    monkeypatch.setattr(DownloadDeps.Python, "download_path", str(tmp_path / "python" / "python.tar.gz"))
    monkeypatch.setattr(DownloadDeps.FFMpeg, "download_path", str(tmp_path / "ffmpeg"))
    monkeypatch.setattr(DownloadDeps.FFProbe, "download_path", str(tmp_path / "ffprobe_archive"))
    monkeypatch.setattr(DownloadDeps.VCRedList, "download_path", str(tmp_path / "VC_redist.x64.exe"))

    ui = QtDownloadUI()
    cases = [
        (DownloadDeps.Backend(), "Загрузка Backend"),
        (DownloadDeps.Python(), "Загрузка Python 3.12.9"),
        (DownloadDeps.FFMpeg(), "Загрузка FFMpeg"),
        (DownloadDeps.FFProbe(), "Загрузка FFProbe"),
        (DownloadDeps.VCRedList(), "Загрузка VCRedist"),
    ]
    for dependency, expected_title in cases:
        job = dependency.download_job()
        assert job.requires_network is True
        assert ui.to_popup_job(job)[0] == expected_title
    python_job = DownloadDeps.Python().download_job()
    assert python_job.title.fields == (("version", "3.12.9"),)


def test_download_deps_download_popup_titles_are_translated(language, monkeypatch, tmp_path):
    from src.integrations import DownloadDeps
    from src.ui import downloads

    language.configure_i18n("ru")
    calls, networks, ui = _fake_download_surface(monkeypatch)
    monkeypatch.setattr(DownloadDeps, "USE_LOCAL_BACKEND", False)
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "linux")
    monkeypatch.setattr(DownloadDeps, "CPU_ARCH", "x86_64")
    monkeypatch.setattr(DownloadDeps, "PYTHON_VERSION", "3.12.9")
    monkeypatch.setattr(DownloadDeps, "extractTarGZ", lambda path: None)
    monkeypatch.setattr(DownloadDeps, "extract_ffprobe_from_archive", lambda archive, target: target)
    monkeypatch.setattr(DownloadDeps.FileHandler, "createDirectory", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(DownloadDeps.FileHandler, "moveFile", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(DownloadDeps.FileHandler, "makeExecutable", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(DownloadDeps.Backend, "download_path", str(tmp_path / "backend.tar.gz"))
    monkeypatch.setattr(DownloadDeps.Python, "download_path", str(tmp_path / "python" / "python.tar.gz"))
    monkeypatch.setattr(DownloadDeps.FFMpeg, "download_path", str(tmp_path / "ffmpeg"))
    monkeypatch.setattr(DownloadDeps.FFMpeg, "installed_path", str(tmp_path / "bin" / "ffmpeg"))
    monkeypatch.setattr(DownloadDeps.FFProbe, "download_path", str(tmp_path / "ffprobe_archive"))
    monkeypatch.setattr(DownloadDeps.FFProbe, "installed_path", str(tmp_path / "bin" / "ffprobe"))
    monkeypatch.setattr(DownloadDeps.VCRedList, "download_path", str(tmp_path / "VC_redist.x64.exe"))

    DownloadDeps.Backend().download(ui)
    DownloadDeps.Python().download(ui)
    DownloadDeps.FFMpeg().download(ui)
    DownloadDeps.FFProbe().download(ui)

    # VCRedist.download runs only on Windows.
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")
    import ctypes

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(shell32=SimpleNamespace(ShellExecuteW=lambda *a: 42)),
        raising=False,
    )
    monkeypatch.setattr(downloads.QTcustom, "RegularQTPopup", lambda message: None)
    DownloadDeps.VCRedList().download(ui)

    assert len(networks) == 5, "every download asks the UI network gate first"
    assert [title for _kind, title, _link in calls] == [
        "Загрузка Backend",
        "Загрузка Python 3.12.9",
        "Загрузка FFMpeg",
        "Загрузка FFProbe",
        "Загрузка VCRedist",
    ]


def test_python_update_confirm_and_vcredist_failure_messages_are_translated(language, monkeypatch, tmp_path):
    from src.integrations import DownloadDeps
    from src.ui import downloads
    from src.ui.dialogs import toolkit_dialogs

    language.configure_i18n("ru")
    monkeypatch.setattr(DownloadDeps.Python, "download_path", str(tmp_path / "python" / "python.tar.gz"))
    dep = DownloadDeps.Python()
    monkeypatch.setattr(DownloadDeps, "PYTHON_VERSION", "3.12.9")
    monkeypatch.setattr(dep, "get_version", lambda: "3.11.0")
    confirm_calls: list[tuple] = []

    def fake_confirm(parent, message, **kwargs):
        confirm_calls.append((message, kwargs.get("title")))
        return False

    monkeypatch.setattr(toolkit_dialogs, "confirm", fake_confirm)
    ui = downloads.QtDownloadUI()
    assert dep.get_if_update_available(ui) is False
    assert confirm_calls == [
        (
            "Установленная версия Python старше текущей версии RVE. Обновить?",
            "Обновить Python?",
        )
    ]

    monkeypatch.setattr(DownloadDeps, "PLATFORM", "win32")
    _calls, _networks, ui = _fake_download_surface(monkeypatch)
    monkeypatch.setattr(DownloadDeps.VCRedList, "download_path", str(tmp_path / "VC_redist.x64.exe"))
    popups: list[str] = []
    monkeypatch.setattr(downloads.QTcustom, "RegularQTPopup", popups.append)
    import ctypes

    def failing_shell(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(shell32=SimpleNamespace(ShellExecuteW=failing_shell)),
        raising=False,
    )
    DownloadDeps.VCRedList().download(ui)
    assert popups[-1] == (
        "Ошибка запуска установщика VCRedist: boom\nУстановщик сейчас закроется."
    )

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(shell32=SimpleNamespace(ShellExecuteW=lambda *a: 5)),
        raising=False,
    )
    DownloadDeps.VCRedList().download(ui)
    assert popups[-1] == "Не удалось запустить установщик VCRedist. Запустите его вручную."


def test_download_model_title_preserves_filename(language, monkeypatch, tmp_path):
    from src.integrations import DownloadModels
    from src.ui import downloads

    calls: list[dict] = []
    monkeypatch.setattr(DownloadModels, "networkCheck", lambda: True)
    monkeypatch.setattr(downloads.QTcustom, "DownloadProgressPopup", lambda **kwargs: calls.append(kwargs))

    model = downloads.UiDownloadModel("model.pth", "2x-Custom.pth", modelPath=str(tmp_path / "models"))
    language.configure_i18n("ru")
    assert model.downloadModel() is True
    assert calls[-1]["title"] == "Загрузка: 2x-Custom.pth"
    language.configure_i18n("en")
    assert model.downloadModel() is True
    assert calls[-1]["title"] == "Downloading: 2x-Custom.pth"


# --- ModelHandler seam ---------------------------------------------------------------------------------------


def test_model_handler_display_and_raw_label_roundtrip(handler_env):
    language, ModelHandler, ModelView = handler_env
    raw_label = "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)"
    ru_label = "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"

    assert ModelView.display_model_label(raw_label) == raw_label
    language.configure_i18n("ru")
    assert ModelView.display_model_label(raw_label) == ru_label
    assert ModelView.raw_model_label(ru_label) == raw_label
    assert ModelView.raw_model_label(raw_label) == raw_label  # exact raw wins
    assert ModelView.raw_model_label("custom-file(6).pth") == "custom-file(6).pth"
    assert ModelView.display_model_label("custom-file(6).pth") == "custom-file(6).pth"

    # Every display label round-trips in Russian and maps back to the exact raw key.
    raw_labels = set(ModelHandler.totalModels)
    for raw in raw_labels:
        displayed = ModelView.display_model_label(raw)
        assert ModelView.raw_model_label(displayed) == raw


def test_getmodels_translated_view_keeps_raw_tables_and_values(handler_env):
    language, ModelHandler, ModelView = handler_env
    raw_table = ModelHandler.pytorchUpscaleModels
    raw_keys = set(raw_table)
    raw_snapshot = dict(raw_table)

    en_tables = ModelView.getModels("pytorch (cuda)")
    assert en_tables[1] is raw_table
    assert set(en_tables[1]) == raw_keys

    language.configure_i18n("ru")
    ru_tables = ModelView.getModels("pytorch (cuda)")
    ru_upscale = ru_tables[1]
    assert set(raw_table) == raw_keys and dict(raw_table) == raw_snapshot
    raw_label = "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)"
    ru_label = "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"
    assert ru_label in ru_upscale
    assert ru_upscale[ru_label] == raw_table[raw_label]
    # The translated view is a stable live mapping while the language stays the same.
    assert ModelView.getModels("pytorch (cuda)")[1] is ru_upscale

    # Custom model file names pass through unchanged in the translated view.
    entries = {"my_custom.pth": ("my_custom.pth", "my_custom.pth", 2, "custom")}
    ModelHandler._publishCustomModels(entries, {})
    ru_custom = ModelView.getModels("pytorch (cuda)")[1]
    assert ru_custom["my_custom.pth"] == ("my_custom.pth", "my_custom.pth", 2, "custom")
    assert ModelView.raw_model_label("my_custom.pth") == "my_custom.pth"


def test_model_facts_accepts_displayed_labels_and_keeps_raw_name(handler_env):
    language, ModelHandler, ModelView = handler_env
    raw_label = "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)"
    display = "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"
    raw_entry = ModelHandler.pytorchUpscaleModels[raw_label]

    language.configure_i18n("ru")
    by_display = ModelView.model_facts("upscale", display, "pytorch (cuda)")
    by_raw = ModelView.model_facts("upscale", raw_label, "pytorch (cuda)")
    assert by_display is not None and by_raw is not None
    assert by_display.name == raw_label and by_raw.name == raw_label
    assert by_display.file == raw_entry[0] == by_raw.file
    assert by_display.download == raw_entry[1] == by_raw.download
    assert by_display.scale == int(raw_entry[2]) == by_raw.scale
    assert by_display.arch == raw_entry[3] == by_raw.arch
    assert ModelView.model_facts("upscale", "nothing-like-this.pth", "pytorch (cuda)") is None


def test_get_model_display_name_is_language_stable_for_displayed_labels(handler_env):
    language, ModelHandler, ModelView = handler_env
    raw_label = "RealCUGAN Pro (Animation) (2X) (Slow)"
    expected = ModelView.getModelDisplayName(raw_label)
    assert expected == "realcugan-pro"

    language.configure_i18n("ru")
    displayed = ModelView.display_model_label(raw_label)
    assert displayed != raw_label
    assert ModelView.getModelDisplayName(displayed) == expected
    assert ModelView.getModelDisplayName(raw_label) == expected
    # Custom file names are not translated or rewritten by the reverse map.
    assert ModelView.getModelDisplayName("2x-Custom-Anime.pth") == "2x-custom-anime.pth"


def test_getmodels_directml_empty_tables_do_not_grow_view_cache(handler_env):
    language, ModelHandler, ModelView = handler_env
    language.configure_i18n("ru")
    size_before = len(ModelView._DISPLAY_MODEL_VIEWS)

    first = ModelView.getModels("directml")
    assert len(first) == 6
    assert first[2] is first[3] is first[4] is first[5] is ModelView._EMPTY_MODEL_TABLE
    size_after_first = len(ModelView._DISPLAY_MODEL_VIEWS)
    assert size_after_first - size_before <= 2, "only the two non-empty onnx tables may enter the view cache"
    assert not [
        table for table, _view in ModelView._DISPLAY_MODEL_VIEWS.values() if not table
    ], "empty model tables must not enter the view cache"

    for _ in range(100):
        again = ModelView.getModels("directml")
        assert len(again) == 6
        assert again[0] is first[0] and again[1] is first[1]
        assert again[2] is again[3] is again[4] is again[5] is ModelView._EMPTY_MODEL_TABLE
        assert again[2] is first[2]
    assert len(ModelView._DISPLAY_MODEL_VIEWS) == size_after_first

    # Non-empty backend tables still cache a stable live translated view under RU.
    pytorch_one = ModelView.getModels("pytorch (cuda)")
    pytorch_two = ModelView.getModels("pytorch (cuda)")
    assert pytorch_one[1] is pytorch_two[1]
    assert len(pytorch_one) == 6 and pytorch_one[1]

    # English still returns the raw catalogue tables by identity, including the shared empty table.
    language.configure_i18n("en")
    en_directml = ModelView.getModels("directml")
    assert len(en_directml) == 6
    assert en_directml[2] is ModelView._EMPTY_MODEL_TABLE
    assert ModelView.getModels("pytorch (cuda)")[1] is ModelHandler.pytorchUpscaleModels


def test_getmodels_unknown_backend_popup_is_translated_and_log_stays_raw(handler_env, monkeypatch):
    language, ModelHandler, ModelView = handler_env
    popups: list[str] = []
    logs: list[str] = []
    monkeypatch.setattr(ModelView.QTcustom, "RegularQTPopup", popups.append)
    monkeypatch.setattr(ModelView, "errorAndLog", logs.append)

    language.configure_i18n("ru")
    assert ModelView.getModels("unknown-backend") == {}
    assert popups == ["Не удалось импортировать бэкенды! Попробуйте переустановить приложение."]
    assert logs == ["Failed to import any backends!"]

    language.configure_i18n("en")
    assert ModelView.getModels("unknown-backend") == {}
    assert popups[-1] == "Failed to import any backends!, please try to reinstall the app!"


# --- DownloadTab / download page -----------------------------------------------------------------------------


class _FakeDownloadStatus:
    installed_channels = ()
    installed_stacks = ()
    legacy_installs = ()

    def is_channel_installed(self, channel_id):
        return False


class _FakeDownloadManager:
    def __init__(self, manifest):
        self.manifest = manifest
        self.status_obj = _FakeDownloadStatus()
        self.calls = []

    def status(self):
        return self.status_obj

    def cancel(self):
        self.cancelled = True


def _manifest():
    from src.runtime.manifest import load_manifest

    return load_manifest(str(ROOT / "runtime" / "manifest.json"))


def _probe():
    from src.runtime.select import HostProbe

    return HostProbe(
        platform="linux",
        arch="x86_64",
        python_version="3.12.9",
        gpu_vendors=frozenset({"nvidia"}),
        compute_capability=(8, 6),
        driver_version="595.45.04",
        disk_free_bytes=20_000_000_000,
    )


def test_tensorrt_stack_status_and_refusal_reasons_are_translated(language):
    from src.ui.tabs import DownloadTab as download_tab_module
    from src.ui.tabs.DownloadTab import _when_rejection, tensorrt_stack_status_text

    manifest = _manifest()
    language.configure_i18n("ru")
    linux = tensorrt_stack_status_text("linux", "x86_64", "3.12.9", manifest=manifest, probe=_probe())
    assert linux.startswith("Стеки TensorRT:")
    assert "TensorRT standard: доступно" in linux
    assert "TensorRT RTX: доступно" in linux

    mac = tensorrt_stack_status_text("darwin", "arm64", "3.12.9", manifest=manifest)
    assert mac.startswith("TensorRT недоступен в этой системе:")
    assert "не поддерживается" in mac

    language.configure_i18n("en")
    english_linux = tensorrt_stack_status_text("linux", "x86_64", "3.12.9", manifest=manifest, probe=_probe())
    assert english_linux.startswith("TensorRT stacks:")
    assert "TensorRT standard: available" in english_linux

    language.configure_i18n("ru")
    cases = [
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=(), min_driver=None, min_compute_capability=None),
         SimpleNamespace(platform="darwin", arch="x86_64", python_version="3.12.9", gpu_vendors=frozenset(),
                         driver_version=None, compute_capability=None),
         "платформа darwin не поддерживается"),
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=(), min_driver=None, min_compute_capability=None),
         SimpleNamespace(platform="linux", arch="arm64", python_version="3.12.9", gpu_vendors=frozenset(),
                         driver_version=None, compute_capability=None),
         "архитектура arm64 не поддерживается"),
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=(), min_driver=None, min_compute_capability=None),
         SimpleNamespace(platform="linux", arch="x86_64", python_version="3.11.9", gpu_vendors=frozenset(),
                         driver_version=None, compute_capability=None),
         "Python 3.11 не соответствует требуемой версии 3.12"),
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=("cpu",), min_driver=None, min_compute_capability=None),
         SimpleNamespace(platform="linux", arch="x86_64", python_version="3.12.9",
                         gpu_vendors=frozenset({"nvidia"}), driver_version=None, compute_capability=None),
         "только с CPU"),
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=("nvidia",), min_driver=None, min_compute_capability=None),
         SimpleNamespace(platform="linux", arch="x86_64", python_version="3.12.9",
                         gpu_vendors=frozenset({"amd"}), driver_version=None, compute_capability=None),
         "требуется производитель GPU nvidia"),
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=(), min_driver="600.0", min_compute_capability=None),
         SimpleNamespace(platform="linux", arch="x86_64", python_version="3.12.9",
                         gpu_vendors=frozenset(), driver_version="550.0", compute_capability=None),
         "драйвер 550.0 ниже минимальной версии 600.0"),
        (SimpleNamespace(platforms=frozenset({"linux"}), arches=frozenset({"x86_64"}), python="3.12",
                         gpu_vendors=(), min_driver=None, min_compute_capability=(8, 9)),
         SimpleNamespace(platform="linux", arch="x86_64", python_version="3.12.9",
                         gpu_vendors=frozenset(), driver_version=None, compute_capability=(8, 6)),
         "вычислительная способность 8.6 ниже минимальной 8.9"),
    ]
    for when, probe, expected in cases:
        reason = _when_rejection(when, probe)
        assert reason and expected in reason, (expected, reason)

    language.configure_i18n("en")
    assert "not supported" in _when_rejection(cases[0][0], cases[0][1])
    assert download_tab_module._python_major_minor("3.12.9") == "3.12"


def test_download_tab_retranslate_refreshes_status_tooltip_on_language_switch(language, qapp, monkeypatch):
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.tabs import DownloadTab as download_tab_module
    from src.ui.tabs.DownloadTab import DownloadTab

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    scale.set_factor(1.0)
    monkeypatch.setattr(download_tab_module.FileHandler, "getFreeSpace", staticmethod(lambda: 10**12))
    manifest = _manifest()
    page = DownloadPagePage()
    root = page.build()
    try:
        parent = SimpleNamespace(
            page_handles=SimpleNamespace(download=page._handles),
            shell=SimpleNamespace(downloadPage_page=page),
        )
        manager = _FakeDownloadManager(manifest)
        tab = DownloadTab(
            parent=parent,
            backends=[],
            runtime_manager=manager,
            manifest=manifest,
            host_probe=_probe(),
            skip_info_popup=True,
        )
        button = page.downloadTensorRTBtn
        label = page.label_8
        button_id = id(button)
        label_id = id(label)
        english = button.toolTip()
        assert "TensorRT standard: available" in english
        assert label.toolTip() == english
        assert getattr(page, "_download_tab", None) is tab

        language.configure_i18n("ru")
        page.retranslate("ru")
        russian = button.toolTip()
        assert russian != english
        assert "Стеки TensorRT:" in russian and "доступно" in russian
        assert label.toolTip() == russian
        assert id(page.downloadTensorRTBtn) == button_id and id(page.label_8) == label_id

        language.configure_i18n("en")
        page.retranslate("en")
        assert button.toolTip() == english
        assert label.toolTip() == english
    finally:
        root.deleteLater()
        scale.set_factor(factor_before)


def test_download_tab_popups_and_confirm_are_translated(language, monkeypatch):
    from src.runtime.manager import RuntimeAction
    from src.ui.dialogs import toolkit_dialogs
    from src.ui.tabs import DownloadTab as download_tab_module
    from src.ui.tabs.DownloadTab import DownloadTab, runtime_failure_text

    language.configure_i18n("ru")
    popups: list[str] = []
    monkeypatch.setattr(download_tab_module, "RegularQTPopup", popups.append)
    tab = object.__new__(DownloadTab)
    tab.parent = None
    tab.skip_info_popup = False
    tab.has_enough_space = True
    tab.on_dependencies_changed = None
    tab.backends = []
    tab.manifest = _manifest()
    tab.manager = _FakeDownloadManager(tab.manifest)
    tab._host_probe = _probe()

    assert runtime_failure_text(RuntimeAction(False, "hash_mismatch", ""), install=True) == (
        "Ошибка загрузки!\nЗагруженный пакет не прошёл проверку хеша"
    )
    assert runtime_failure_text(RuntimeAction(False, "network", ""), install=False) == (
        "Ошибка удаления!\nСетевая ошибка при загрузке среды"
    )
    assert tab._handle_action_result(RuntimeAction(True, "", "ok"), install=True, action_label="install") is True
    assert popups[-1] == "Установка завершена"
    assert tab._handle_action_result(RuntimeAction(True, "", "ok"), install=False, action_label="uninstall") is True
    assert popups[-1] == "Удаление завершено"
    assert tab._handle_action_result(RuntimeAction(False, "network", ""), install=True, action_label="install") is False
    assert popups[-1].startswith("Ошибка загрузки!")
    assert tab.download("directml") is False
    assert popups[-1] == "DirectML недоступен."
    assert tab.download("bogus") is False
    assert popups[-1] == "Неизвестный компонент среды: bogus"

    confirm_calls: list[tuple] = []
    monkeypatch.setattr(toolkit_dialogs, "confirm", lambda parent, message, **kwargs: confirm_calls.append(message) or False)
    tab.parent = object()
    assert tab.uninstallApp() is None
    assert confirm_calls == ["Вы уверены, что хотите удалить приложение?"]


def test_download_page_tooltips_translate_and_rebuild_on_retranslate(language, qapp):
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    scale.set_factor(1.0)
    page = DownloadPagePage()
    root = page.build()
    try:
        button = page.downloadTensorRTBtn
        label = page.label_8
        widget_ids = (id(page.downloadTensorRTBtn), id(page.label_8), id(page.label_25), id(page.label_6))
        english = button.toolTip()
        assert "TensorRT stacks" in english
        assert label.toolTip() == english

        language.configure_i18n("ru")
        page.retranslate("ru")
        russian = button.toolTip()
        assert russian != english
        assert "Стеки TensorRT" in russian
        assert "стандартный TensorRT" in russian
        assert label.toolTip() == russian
        assert page.label_25.text() == "Установить зависимости"
        assert (id(page.downloadTensorRTBtn), id(page.label_8), id(page.label_25), id(page.label_6)) == widget_ids

        language.configure_i18n("en")
        page.retranslate("en")
        assert button.toolTip() == english
        assert label.toolTip() == english
        assert page.label_25.text() == "Install Recommended Dependencies"
    finally:
        root.deleteLater()
        scale.set_factor(factor_before)
