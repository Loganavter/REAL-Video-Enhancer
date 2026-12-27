"""Regression tests for the downloads/models JSON packs (wave I4).

The migrated call sites in ``download_page``, ``DownloadTab``, ``DownloadDeps``, ``DownloadModels`` and
``ModelHandler`` resolve semantic dotted keys from ``i18n_packs/{en,ru}/ui/downloads.json`` instead of
English source strings. These tests pin:

* mirrored en/ru key sets, non-empty values and placeholder parity for every migrated key;
* representative facade lookups (``tr``/``trf``/``tooltip``/``translate``) in both languages;
* a real offscreen language switch en -> ru -> en on the live Download page without rebuilding widgets,
  including the stateful TensorRT status tooltip and the model display-label/raw-label seam;
* removal of the legacy English source-string lookup table.
"""

from __future__ import annotations

import json
import string
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

ROOT = Path(__file__).resolve().parents[2]
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

PACK_EN = ROOT / "src/ui/text/i18n_packs/en/ui/downloads.json"
PACK_RU = ROOT / "src/ui/text/i18n_packs/ru/ui/downloads.json"


def _flatten(obj: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in obj.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, dotted))
        else:
            out[dotted] = value
    return out


def _placeholders(text: str) -> set[str]:
    found: set[str] = set()
    for _literal, field, _spec, _conv in string.Formatter().parse(text):
        if field is None:
            continue
        name = field.split(".", 1)[0].split("[", 1)[0]
        if name:
            found.add(name)
    return found


@pytest.fixture()
def language(qapp):
    from src.ui.text import i18n

    before = i18n.current_language()
    i18n.configure_i18n("en")
    try:
        yield i18n
    finally:
        i18n.configure_i18n(before)


def _packs():
    return _flatten(json.loads(PACK_EN.read_text(encoding="utf-8"))), _flatten(
        json.loads(PACK_RU.read_text(encoding="utf-8"))
    )


def test_en_and_ru_downloads_packs_mirror_keys_and_placeholder_parity():
    from src.ui.text import i18n

    en, ru = _packs()
    assert en and ru
    assert set(en) == set(ru), "en and ru packs must expose the exact same dotted key set"
    assert en.keys() >= {
        "ui.downloads.runtime_detecting",
        "ui.downloads.tooltip_tensorrt_stacks_title",
        "ui.downloads.deps_downloading_python",
        "ui.downloads.models_downloading",
        "ui.downloads.error_network",
        "ui.models.label_nomos8k_realistic_high_quality_source_4x_fast",
        "ui.models.label_sudo_maxxvit",
    }
    assert all(key.startswith(("ui.downloads.", "ui.models.")) for key in en)
    for key, english in en.items():
        russian = ru[key]
        assert isinstance(english, str) and isinstance(russian, str)
        assert english.strip() and russian.strip(), key
        assert _placeholders(english) == _placeholders(russian), key
    assert not hasattr(i18n, "TRANSLATIONS")
    # All 51 catalogue model labels are covered under ui.models.* and resolve in both languages.
    assert sum(1 for key in en if key.startswith("ui.models.")) == 51


def test_download_dependency_text_keys_are_registered_and_in_packs():
    import ast

    from src.ui.downloads import DOWNLOAD_TEXT_KEYS

    en, ru = _packs()
    registered = set(DOWNLOAD_TEXT_KEYS.values())
    for rel in ("src/integrations/DownloadDeps.py", "src/integrations/DownloadModels.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        keys = {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "DownloadText"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        }
        assert keys, f"{rel} must build its download titles from semantic keys"
        assert keys <= registered, f"{rel} keys missing from DOWNLOAD_TEXT_KEYS: {sorted(keys - registered)}"
        assert keys <= set(en) and keys <= set(ru), f"{rel} keys missing from packs"


def test_facade_lookups_return_exact_en_ru_strings_including_trf(language):
    language.configure_i18n("en")
    assert language.tr("ui.downloads.runtime_detecting") == "Detecting runtime..."
    assert language.tr("ui.downloads.deps_downloading_backend") == "Downloading Backend"
    assert language.trf("ui.downloads.runtime_detected_gpu", gpu="NVIDIA") == "Detected GPU: NVIDIA"
    assert language.trf("ui.downloads.deps_downloading_python", version="3.12.9") == "Downloading Python 3.12.9"
    assert language.tr(
        "ui.models.label_nomos8k_realistic_high_quality_source_4x_fast"
    ) == "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)"
    assert language.tooltip("ui.downloads.tooltip_tensorrt_stacks_title") == (
        '<html><head/><body><p><span style=" font-weight:700;">TensorRT stacks</span></p></body></html>'
    )

    language.configure_i18n("ru")
    assert language.tr("ui.downloads.runtime_detecting") == "Определение среды..."
    assert language.tr("ui.downloads.deps_downloading_backend") == "Загрузка Backend"
    assert language.trf("ui.downloads.runtime_detected_gpu", gpu="NVIDIA") == "Обнаруженный GPU: NVIDIA"
    assert language.trf("ui.downloads.deps_downloading_python", version="3.12.9") == "Загрузка Python 3.12.9"
    assert language.tr(
        "ui.models.label_nomos8k_realistic_high_quality_source_4x_fast"
    ) == "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"
    assert language.tooltip("ui.downloads.tooltip_tensorrt_stacks_title") == (
        '<html><head/><body><p><span style=" font-weight:700;">Стеки TensorRT</span></p></body></html>'
    )


def test_live_download_page_switch_and_model_labels_use_packs(language, qapp, monkeypatch):
    from sli_ui_toolkit.managers import UiScale
    from src.models import ModelHandler
    from src.runtime.manifest import load_manifest
    from src.ui import model_catalogue as ModelView
    from src.runtime.select import HostProbe
    from src.ui.pages.download_page import DownloadPagePage, summarize_runtime
    from src.ui.tabs import DownloadTab as download_tab_module
    from src.ui.tabs.DownloadTab import DownloadTab

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    scale.set_factor(1.0)
    monkeypatch.setattr(download_tab_module.FileHandler, "getFreeSpace", staticmethod(lambda: 10**12))
    manifest = load_manifest(str(ROOT / "runtime/manifest.json"))
    probe = HostProbe(
        platform="linux",
        arch="x86_64",
        python_version="3.12.9",
        gpu_vendors=frozenset({"nvidia"}),
        compute_capability=(8, 6),
        driver_version="595.45.04",
        disk_free_bytes=20_000_000_000,
    )
    language.configure_i18n("en")
    page = DownloadPagePage()
    root = page.build()
    try:
        page.set_runtime_summary(summarize_runtime(manifest, probe, None))
        shell_parent = types.SimpleNamespace(
            page_handles=types.SimpleNamespace(download=page._handles),
            shell=types.SimpleNamespace(downloadPage_page=page),
        )
        tab = DownloadTab(
            parent=shell_parent,
            backends=[],
            runtime_manager=types.SimpleNamespace(
                manifest=manifest,
                status=lambda: None,
                cancel=lambda: None,
            ),
            manifest=manifest,
            host_probe=probe,
            skip_info_popup=True,
        )
        language.install(root)
        widget_ids = (
            id(page.label_25),
            id(page.label_8),
            id(page.downloadTensorRTBtn),
            id(page.runtimeSummaryLabel),
        )
        raw_label = "Nomos8k (Realistic) (High Quality Source) (4X) (Fast)"
        ru_label = "Nomos8k (реалистичная) (источник высокого качества) (4X) (быстрая)"

        assert page.label_25.text() == "Install Recommended Dependencies"
        assert page.label_67.text() == "Uninstall App"
        assert page.label_4.text() == "Backends"
        assert "Detected GPU: NVIDIA (cc 8.6)" in page.runtimeSummaryLabel.text()
        assert "TensorRT standard: available" in page.downloadTensorRTBtn.toolTip()
        assert "TensorRT stacks" in page.label_8.toolTip()
        assert ModelView.display_model_label(raw_label) == raw_label
        assert ModelView.getModels("pytorch (cuda)")[1] is ModelHandler.pytorchUpscaleModels

        language.emit_language_changed("ru")
        assert page.label_25.text() == "Установить зависимости"
        assert page.label_67.text() == "Удалить приложение"
        assert page.label_4.text() == "Бэкенды"
        assert "Обнаруженный GPU: NVIDIA (cc 8.6)" in page.runtimeSummaryLabel.text()
        assert "Выбранная среда:" in page.runtimeSummaryLabel.text()
        assert "Стеки TensorRT:" in page.downloadTensorRTBtn.toolTip()
        assert "TensorRT standard: доступно" in page.downloadTensorRTBtn.toolTip()
        assert page.label_8.toolTip() == page.downloadTensorRTBtn.toolTip()
        assert "стандартный TensorRT" in language.tooltip(
            "ui.downloads.tooltip_tensorrt_stacks_title",
            "ui.downloads.tooltip_tensorrt_stacks_standard",
        )
        assert (
            id(page.label_25),
            id(page.label_8),
            id(page.downloadTensorRTBtn),
            id(page.runtimeSummaryLabel),
        ) == widget_ids
        assert getattr(page, "_download_tab", None) is tab
        assert ModelView.display_model_label(raw_label) == ru_label
        assert ModelView.raw_model_label(ru_label) == raw_label
        assert ModelView.raw_model_label(raw_label) == raw_label
        assert ru_label in ModelView.getModels("pytorch (cuda)")[1]
        assert ModelView.getModels("pytorch (cuda)")[1][ru_label] == ModelHandler.pytorchUpscaleModels[raw_label]

        language.emit_language_changed("en")
        assert page.label_25.text() == "Install Recommended Dependencies"
        assert "Detected GPU: NVIDIA (cc 8.6)" in page.runtimeSummaryLabel.text()
        assert "TensorRT standard: available" in page.downloadTensorRTBtn.toolTip()
        assert ModelView.display_model_label(raw_label) == raw_label
        assert ModelView.getModels("pytorch (cuda)")[1] is ModelHandler.pytorchUpscaleModels
    finally:
        root.deleteLater()
        scale.set_factor(factor_before)


def test_legacy_source_key_lookup_is_gone(language):
    from src.ui.text import i18n

    language.configure_i18n("ru")
    # Semantic pack keys resolve; the removed English source-string table no longer translates.
    assert i18n.tr("ui.shell.process_page.tab_encoder_options") == "Параметры кодирования"
    assert i18n.translate("ui.rve_settings.label_language", "ru") == "Язык"
    assert i18n.trf("ui.render.batch_add.added_of_total", added=3, total=10) == "Добавлено 3 из 10 в очередь"
    assert not hasattr(i18n, "TRANSLATIONS")
    assert i18n.tr("Encoder Options") == "Encoder Options"
    assert i18n.translate("Language", "ru") == "Language"
    assert i18n.trf("Loaded {loaded} videos", loaded=3) == "Loaded 3 videos"
    language.configure_i18n("en")
    assert i18n.tr("Encoder Options") == "Encoder Options"
