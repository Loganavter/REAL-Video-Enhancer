"""Offscreen runtime language-switch scan over the real ``MainWindowShell`` and toolkit dialog chrome.

The static gate (``check_rve_translations.py``) catches raw strings at source sinks. This file is the runtime half:
build the real shell in English, snapshot every visible text channel (Text/Button/labels, tooltips, placeholders,
combo items, accessible names/descriptions, titles, tab texts, actions), switch the real i18n module to Russian, and
compare. It flags:

* **stale strings** - an English catalogue text whose RU value differs in the JSON packs (or a catalogue-document
  tooltip containing one) but stayed English after the switch;
* **lookup misses** - a non-empty key passed through ``i18n.translate`` during the switch that is missing from RU;
* **content identity** - empty RU values, RU equal to the English catalogue text (unless explicit ``IDENTICAL_BY_DESIGN``),
  markup in prose values, placeholder-name mismatches, or a non-empty widget channel that went blank;
* **untranslated prose** - a prose string unchanged across the switch that is neither a catalogue key nor an explicit
  known-debt/data allowance.

Current debt (audit ``research-rve-ui-text-popup-audit-2026-12-22`` A3) is named explicitly with reasons so the test is
green on base; a synthetic widget fixture and a synthetic dialog prove a newly added raw/stale string fails. Everything
runs offscreen (``QT_QPA_PLATFORM=offscreen``); no live display, no network, no download/subprocess thread is started.
"""

from __future__ import annotations

import json
import re
import string
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import QCheckBox, QLabel, QMainWindow, QPushButton, QWidget  # noqa: E402

from sli_ui_toolkit.widgets import Button, ComboBox, Text  # noqa: E402


def _flatten_pack(language: str) -> dict[str, str]:
    flat: dict[str, str] = {}
    base = Path(_ROOT) / "src" / "ui" / "text" / "i18n_packs" / language
    for path in sorted(base.rglob("*.json")):
        node = json.loads(path.read_text(encoding="utf-8"))

        def walk(value, prefix: str = "") -> None:
            for key, item in value.items():
                dotted = f"{prefix}.{key}" if prefix else key
                if isinstance(item, dict):
                    walk(item, dotted)
                else:
                    flat[dotted] = item

        walk(node)
    return flat


def _ru_value_table() -> dict[str, str]:
    """English catalogue text -> Russian catalogue text, the shape the channel analyser compares."""
    en = _flatten_pack("en")
    ru = _flatten_pack("ru")
    return {en[key]: ru[key] for key in en}


# --------------------------------------------------------------------------------------------------------------------
# Explicit current-debt allowlists (audit A3). Narrow: exact channel/text, each with a reason.
# --------------------------------------------------------------------------------------------------------------------

#: Channels whose English catalogue text is known to stay English after a switch (widget objectName, channel kind).
#: W3B removed the two PyTorch selector combos and their un-retranslated tooltips, so this debt is empty.
KNOWN_STALE_CHANNELS: dict[tuple[str, str], str] = {}

#: Unchanged raw prose channels in the real shell (exact text -> reason). Only toolkit-owned descriptions that the
#: real offscreen snapshot still reports unchanged remain here; RVE-owned prose must come through the catalogue.
KNOWN_UNTRANSLATED_TEXTS: dict[str, str] = {
    "Enter opens the stage; arrows move between stages": "toolkit-owned DeckTile accessible description",
    "Tabs": "toolkit-owned TopTabBar accessible name",
}

#: Known missing keys looked up through ``i18n.translate`` during a switch. Closed state: none.
KNOWN_MISSING_KEYS: dict[str, str] = {}

#: Catalogue values that intentionally equal their English text (units, ratios, tile sizes and encoder
#: identifiers; audit A4). These are data tokens, not prose to translate.
IDENTICAL_BY_DESIGN: frozenset[str] = frozenset({
    "5 %", "10 %", "20 %", "1:1",
    "64", "128", "256", "384", "512",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13",
    "p1", "p2", "p3", "p4", "p5", "p6", "p7",
    "- av1 (mkv, mp4, webm)", "- ffv1 (mkv, avi)", "- libx264 (mkv, mp4, mov, avi)",
    "- libx265 (mkv, mp4, mov)", "- prores (mkv, mov)", "- vp9 (mkv, webm)",
})

#: Raw toolkit dialog chrome that is known to bypass translation. Closed state: none.
KNOWN_DIALOG_CHROME: dict[str, str] = {}


# --------------------------------------------------------------------------------------------------------------------
# Channel collection and analysis (pure helpers, also used by synthetic fixtures)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Channel:
    key: str
    label: str
    object_name: str
    kind: str
    text: str


def _widget_path(widget: QWidget, root: QWidget) -> str:
    parts: list[str] = []
    current: QWidget | None = widget
    while current is not None and current is not root:
        parent = current.parentWidget()
        cls = type(current).__name__
        name = current.objectName()
        if name:
            parts.append(f"{cls}#{name}")
        elif parent is not None:
            try:
                index = parent.children().index(current)
            except ValueError:
                index = -1
            parts.append(f"{cls}[{index}]")
        else:
            parts.append(cls)
        current = parent
    parts.append(type(root).__name__ + (f"#{root.objectName()}" if root.objectName() else ""))
    return "/".join(reversed(parts))


def _text_widget_value(widget: QWidget) -> str | None:
    if isinstance(widget, Text):
        getter = getattr(widget, "get_original_text", None)
        return getter() if callable(getter) else widget.text()
    if isinstance(widget, Button):
        value = getattr(widget, "_text", None)
        if isinstance(value, str) and value:
            return value
        try:
            regions = widget.regions()
        except Exception:
            return None
        text = " ".join(r.text for r in regions if getattr(r, "text", None))
        return text or None
    if isinstance(widget, (QLabel, QPushButton, QCheckBox)):
        return widget.text()
    # Toolkit CheckBox and other label-like controls expose text()/get_original_text().
    if type(widget).__name__ in ("CheckBox", "ButtonRow"):
        getter = getattr(widget, "get_original_text", None)
        if callable(getter):
            return getter()
        value = getattr(widget, "text", None)
        if callable(value):
            return value()
        value = getattr(widget, "_text", None)
        if isinstance(value, str):
            return value
    return None


def collect_channels(root: QWidget) -> dict[str, Channel]:
    """Every visible text channel under ``root`` keyed by a stable widget-path + channel label."""
    found: dict[str, Channel] = {}

    def put(widget: QWidget, path: str, kind: str, text) -> None:
        if text is None:
            return
        value = str(text)
        if not value:
            return
        label = f"{type(widget).__name__}"
        if widget.objectName():
            label += f"#{widget.objectName()}"
        label += f"|{kind}"
        key = f"{path}|{kind}"
        found[key] = Channel(key, label, widget.objectName(), kind, value)

    widgets = [root] + [w for w in root.findChildren(QWidget) if isinstance(w, QWidget)]
    for widget in widgets:
        path = _widget_path(widget, root)
        value = _text_widget_value(widget)
        if value:
            put(widget, path, "text", value)
        if isinstance(widget, Button):
            try:
                for region in widget.regions():
                    if getattr(region, "text", None):
                        put(widget, path, f"region:{region.id}:text", region.text)
                    for index, row in enumerate(getattr(region, "rows", None) or ()):
                        row_text = getattr(row, "text", None)
                        if row_text:
                            put(widget, path, f"region:{region.id}:row{index}", row_text)
            except Exception:
                pass
        if isinstance(widget, ComboBox):
            for index in range(widget.count()):
                put(widget, path, f"item{index}", widget.itemText(index))
        if hasattr(widget, "toolTip"):
            put(widget, path, "tooltip", widget.toolTip())
        if hasattr(widget, "statusTip"):
            put(widget, path, "statustip", widget.statusTip())
        if hasattr(widget, "whatsThis"):
            put(widget, path, "whatsthis", widget.whatsThis())
        if hasattr(widget, "accessibleName"):
            put(widget, path, "accname", widget.accessibleName())
        if hasattr(widget, "accessibleDescription"):
            put(widget, path, "accdesc", widget.accessibleDescription())
        if hasattr(widget, "placeholderText"):
            try:
                put(widget, path, "placeholder", widget.placeholderText())
            except Exception:
                pass
        if hasattr(widget, "tabText") and hasattr(widget, "count"):
            try:
                for index in range(widget.count()):
                    put(widget, path, f"tab{index}", widget.tabText(index))
            except Exception:
                pass
    if hasattr(root, "windowTitle"):
        title = root.windowTitle()
        if title:
            found["window|title"] = Channel("window|title", "window|title", "", "title", title)
    for index, action in enumerate(root.findChildren(QAction)):
        text = action.text()
        if text:
            key = f"action{index}|text"
            found[key] = Channel(key, f"action{index}|text", action.objectName(), "text", text)
    return found


def _placeholders(text: str) -> set[str]:
    found: set[str] = set()
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError:
        return found
    for _literal, field_name, _spec, _conversion in parsed:
        if field_name is None:
            continue
        name = re.split(r"[.\[!:]", field_name)[0]
        if name:
            found.add(name)
    return found


_UNIT_TECH_WORDS = frozenset({
    "FPS", "fps", "px", "ms", "bit", "Hz", "kHz", "b/s", "kb/s", "Mb/s", "MB", "GB", "TB",
    "CUDA", "ROCm", "xpu", "DirectML", "NCNN", "PyTorch", "TensorRT", "mkv", "mp4", "mov", "webm",
    "avi", "flac", "aac", "opus", "srt", "ass", "vtt", "yuv420p", "yuv422p", "yuv444p",
    "libx264", "libx265", "libvpx-vp9", "libsvtav1", "h264_nvenc", "hevc_nvenc", "av1_nvenc",
    "English", "Русский", "None",
    # Technical selector tokens (audit A2 notes): precision/scene-method/encoder identifiers, not prose.
    "auto", "utvideo", "mean", "mean_segmented", "pyscenedetect", "sudo_scene_detect",
})
_PROPER_NAMES = frozenset({"REAL Video Enhancer"})


def looks_like_prose(text: str) -> bool:
    """True for human prose in English, false for data/paths/units/technical tokens/symbols."""
    if not text or not text.strip():
        return False
    stripped = text.strip()
    if stripped in _PROPER_NAMES or stripped.startswith("<html"):
        return False
    if re.fullmatch(r"[\d\s.,:%+\-×/()]+", stripped):
        return False
    if not re.search(r"[A-Za-z]", stripped):
        return False
    if re.match(r"^(?:[A-Za-z]:[\\/]|/|\.\.?/|~/|qrc:|:/|https?://|www\.|mailto:)\S*$", stripped):
        return False
    if re.fullmatch(r"--?[A-Za-z0-9][A-Za-z0-9_-]*", stripped):
        return False
    for token in (t for t in re.split(r"\s+", stripped) if t):
        cleaned = token.strip("\"'`.,;:!?()[]{}<>—–-…·«»")
        if not cleaned or not re.search(r"[A-Za-z]", cleaned):
            continue
        if cleaned in _UNIT_TECH_WORDS:
            continue
        if re.search(r"[0-9_.+:/#-]", cleaned):
            continue
        return True
    return False


def catalogue_identity_violations(table: dict[str, str], identical_by_design: frozenset[str]) -> list[str]:
    violations: list[str] = []
    for key, value in table.items():
        if not value or not value.strip():
            violations.append(f"empty RU value for key {key!r}")
            continue
        if value == key and key not in identical_by_design:
            violations.append(f"RU value equals English key {key!r} (not in IDENTICAL_BY_DESIGN)")
        if re.search(r"</?[A-Za-z][^>]*>", value):
            violations.append(f"markup in RU value for key {key!r}: {value[:80]!r}")
        if _placeholders(key) != _placeholders(value):
            violations.append(
                f"placeholder mismatch for key {key!r}: key={sorted(_placeholders(key))} ru={sorted(_placeholders(value))}"
            )
    return violations


def _catalogue_keys_in_html(text: str, table: dict[str, str]) -> list[str]:
    matches: list[str] = []
    keys = sorted(
        (k for k, v in table.items() if v != k and len(k) >= 4 and re.search(r"[A-Za-z]", k)),
        key=len,
        reverse=True,
    )
    for key in keys:
        pattern = r"(?<![A-Za-z])" + re.escape(key) + r"(?![A-Za-z])"
        if re.search(pattern, text):
            matches.append(key)
            break
    return matches


def _is_data_channel(channel: Channel) -> bool:
    """Channels whose text is data by role, not UI prose (annotated by objectName/role)."""
    # The font picker's items are the system's installed font family names (data, not labels).
    if channel.object_name == "font_family" and channel.kind.startswith("item"):
        return True
    # Backend identifiers (`pytorch (cuda)`, `ncnn`, ...) are data tokens the catalogue never translates; the combo's
    # own tooltip mirrors the selected item text.
    if channel.object_name == "backendComboBox" and (
        channel.kind.startswith("item") or channel.kind == "tooltip"
    ):
        return True
    return False


def analyze_switch(
    before: dict[str, Channel],
    after: dict[str, Channel],
    table: dict[str, str],
    stale_allow: dict[tuple[str, str], str],
    raw_allow: dict[str, str],
) -> dict[str, list]:
    """Compare two snapshots; return known debt and violations separately."""
    result: dict[str, list] = {
        "stale_known": [],
        "stale_violations": [],
        "raw_known": [],
        "raw_violations": [],
        "blanked": [],
    }
    for key in sorted(set(before) & set(after)):
        old, new = before[key], after[key]
        if old.text != new.text:
            if new.text == "":
                result["blanked"].append(old)
            continue
        # Unchanged across the switch.
        stale_key = None
        if old.text in table and table[old.text] != old.text:
            stale_key = old.text
        elif old.text.startswith("<html"):
            found = _catalogue_keys_in_html(old.text, table)
            stale_key = found[0] if found else None
        if stale_key is not None:
            if (old.object_name, old.kind) in stale_allow:
                result["stale_known"].append((old, stale_key))
            else:
                result["stale_violations"].append((old, stale_key))
        if _is_data_channel(old):
            continue
        if old.kind != "tooltip" and looks_like_prose(old.text) and old.text not in table:
            if old.text in raw_allow:
                result["raw_known"].append(old)
            else:
                result["raw_violations"].append(old)
        elif old.kind == "tooltip" and looks_like_prose(old.text) and old.text not in table:
            # A plain-text raw tooltip (not an i18n.tooltip HTML document) is prose too.
            if old.text in raw_allow:
                result["raw_known"].append(old)
            else:
                result["raw_violations"].append(old)
    return result


def analyze_dialog_channels(
    channels: dict[str, Channel], table: dict[str, str], allow: dict[str, str]
) -> tuple[list[Channel], list[Channel]]:
    """Split raw prose dialog channels into (known debt, violations)."""
    known: list[Channel] = []
    violations: list[Channel] = []
    for channel in channels.values():
        if channel.kind == "title" and channel.text in _PROPER_NAMES:
            continue
        if channel.text in table:
            continue
        if not looks_like_prose(channel.text):
            continue
        if channel.text in allow:
            known.append(channel)
        else:
            violations.append(channel)
    return known, violations


#: Model catalogue keys for user-imported models are file names (data, not prose). The scanner boundary treats a
#: basename/file-like token with a model extension as data; a prose sentence that merely mentions one still contains
#: whitespace/punctuation outside the token grammar and is not exempt.
_MODEL_DATA_FILE_RE = re.compile(
    r"^(?:\d+x[-_])?[A-Za-z0-9][A-Za-z0-9._()\-]*\.(?:pth|pt|ckpt|onnx|bin|param|safetensors)$",
    re.IGNORECASE,
)


def _is_model_data_label(key: str) -> bool:
    """True for model filename/data labels such as ``2x-LD-Anime-Compact.pth`` (never prose sentences)."""
    return bool(_MODEL_DATA_FILE_RE.fullmatch(key))


def _is_data_lookup_key(key: str) -> bool:
    if not key or not key.strip():
        return True
    if re.fullmatch(r"[\d\s.,:%+\-×/()]+", key):
        return True
    if key in _UNIT_TECH_WORDS:
        return True
    if _is_model_data_label(key):
        return True
    if re.match(r"^(?:[A-Za-z]:[\\/]|/|\.\.?/|~/|qrc:|:/|https?://|www\.|mailto:)\S*$", key):
        return True
    if re.fullmatch(r"--?[A-Za-z0-9][A-Za-z0-9_-]*", key):
        return True
    if not re.search(r"[A-Za-z]", key):
        return True
    return False


def analyze_lookup_misses(
    misses: list[str], table: dict[str, str], allowed_missing: dict[str, str]
) -> tuple[list[str], list[str]]:
    known: list[str] = []
    violations: list[str] = []
    for key in dict.fromkeys(misses):
        if key in table or _is_data_lookup_key(key):
            continue
        if key in allowed_missing:
            known.append(key)
        else:
            violations.append(f"missing translation lookup: {key!r}")
    return known, violations


# --------------------------------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------------------------------


def _settle(qapp, rounds: int = 15) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture()
def i18n_env(qapp):
    """The real i18n module at English, with the session application and toolkit theme installed."""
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


def _build_shell(qapp):
    from src.ui.shell.window import MainWindowShell

    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    _settle(qapp)
    return shell, window


def _switch_and_log_misses(i18n, qapp, language: str, table: dict[str, str]) -> list[str]:
    """Switch language while logging every non-empty missing lookup through the real translate seam."""
    original = i18n.translate
    misses: list[str] = []

    def logged(text, language_arg=None):
        result = original(text, language_arg)
        effective = language_arg or i18n.current_language()
        if (isinstance(text, str) and text.strip() and effective == "ru"
                and result == text and not table.get(text)):
            misses.append(text)
        return result

    i18n.translate = logged
    try:
        i18n.emit_language_changed(language)
        _settle(qapp)
    finally:
        i18n.translate = original
    return misses


# --------------------------------------------------------------------------------------------------------------------
# Real shell: en -> ru -> en
# --------------------------------------------------------------------------------------------------------------------


def test_real_shell_language_switch_scans_channels_with_known_debt_only(i18n_env, qapp):
    i18n = i18n_env
    table = _ru_value_table()
    shell, window = _build_shell(qapp)
    try:
        # Wire the real ProcessTab model methods onto a minimal glue (the shell alone builds pages, not the app's
        # ProcessTab glue), populate the backend/models, and register Q's retranslation hook on the live General page.
        from types import SimpleNamespace

        from src.models import ModelHandler
        from src.ui.tabs.ProcessTab import ProcessTab

        class _ModelGlue:
            populateModels = ProcessTab.populateModels
            prefer_scale_matched_model = ProcessTab.prefer_scale_matched_model
            retranslateModels = ProcessTab.retranslateModels
            _register_model_retranslate_hook = ProcessTab._register_model_retranslate_hook
            _general_settings_page = ProcessTab._general_settings_page

        backend_combo = shell.page_handles.general.backendComboBox
        backend_combo.addItem("pytorch (cuda)")
        backend_combo.setCurrentIndex(0)
        glue = _ModelGlue()
        glue.parent = SimpleNamespace(shell=shell)
        glue.page_handles = shell.page_handles
        glue.settings = SimpleNamespace(settings={"last_upscale_model": ""})
        glue._register_model_retranslate_hook()
        glue.populateModels(backend_combo.currentText())

        pages_before = (shell.procPage_page, shell.settingsPage_page, shell.downloadPage_page, shell.homePage_page)
        model_combos = {
            name: getattr(shell.page_handles.general, name)
            for name in (
                "interpolateModelComboBox",
                "upscaleModelComboBox",
                "deblurModelComboBox",
                "denoiseModelComboBox",
                "decompressModelComboBox",
            )
        }
        upscale_combo = model_combos["upscaleModelComboBox"]
        assert upscale_combo.count() > 1, "the upscale combo did not expose catalogue labels"
        upscale_combo.setCurrentIndex(1)
        english_model_items = {
            name: [combo.itemText(index) for index in range(combo.count())]
            for name, combo in model_combos.items()
        }
        model_indices = {name: combo.currentIndex() for name, combo in model_combos.items()}
        before = collect_channels(window)
        assert before, "the real shell exposed no text channels"

        misses = _switch_and_log_misses(i18n, qapp, "ru", table)
        after = collect_channels(window)
        assert set(before) == set(after), "the switch changed the widget-tree text-channel shape"

        result = analyze_switch(before, after, table, KNOWN_STALE_CHANNELS, KNOWN_UNTRANSLATED_TEXTS)
        assert not result["stale_known"], result["stale_known"]
        assert not result["stale_violations"], (
            "English catalogue strings stayed English after switching to ru: "
            + "\n".join(f"{c.label}: {text!r}" for c, text in result["stale_violations"])
        )
        assert not result["raw_violations"], (
            "raw prose stayed untranslated after switching to ru: "
            + "\n".join(f"{c.label}: {c.text!r}" for c in result["raw_violations"])
        )
        assert not result["blanked"], (
            "the language switch blanked text channels: " + ", ".join(c.label for c in result["blanked"])
        )
        # Closed known map: the only raw prose left is the explicit toolkit-owned description set.
        assert {channel.text for channel in result["raw_known"]} == set(KNOWN_UNTRANSLATED_TEXTS)
        assert KNOWN_STALE_CHANNELS == {}

        assert KNOWN_MISSING_KEYS == {}
        known_misses, miss_violations = analyze_lookup_misses(misses, table, KNOWN_MISSING_KEYS)
        assert not miss_violations, "\n".join(miss_violations)
        assert known_misses == [], known_misses
        # Numeric tile sizes now resolve from semantic pack keys; any local custom-model filenames are data
        # lookup tokens; prose misses fail above.
        assert all(_is_data_lookup_key(key) or key in table for key in misses), misses
        for size in ("64", "128", "256", "384", "512"):
            key = f"ui.settings.advanced.tile_size_{size}"
            assert i18n.translate(key, "en") == size
            assert i18n.translate(key, "ru") == size

        # Merged model-combo retranslation seam (D's getModels display view + Q's retranslateModels + O's hook):
        # the real combos carry Russian display labels, keep their selected indices and widget identity.
        for name, combo in model_combos.items():
            english_items = english_model_items[name]
            expected_ru = [ModelHandler.display_model_label(label) for label in english_items]
            ru_items = [combo.itemText(index) for index in range(combo.count())]
            assert ru_items == expected_ru, (
                f"{name} did not refresh its translated display labels after en->ru: "
                f"got={ru_items[:5]} expected={expected_ru[:5]}"
            )
            # Imported custom-model keys are filenames/data: they pass through the switch unchanged.
            for en_label, ru_label in zip(english_items, ru_items):
                if _is_model_data_label(en_label):
                    assert ru_label == en_label, f"custom model filename changed on switch: {en_label!r} -> {ru_label!r}"
            assert combo.currentIndex() == model_indices[name], f"{name} lost its selected index"
            assert getattr(shell.page_handles.general, name) is combo, f"{name} was rebuilt on switch"
        ru_upscale_items = [upscale_combo.itemText(index) for index in range(upscale_combo.count())]
        assert any(
            ru != en and not _is_model_data_label(en)
            for ru, en in zip(ru_upscale_items, english_model_items["upscaleModelComboBox"])
        ), "shipped model labels stayed English"
        assert any(re.search(r"[А-Яа-яЁё]", text) for text in ru_upscale_items), "no Russian model label rendered"

        identity = catalogue_identity_violations(table, IDENTICAL_BY_DESIGN)
        assert not identity, "\n".join(identity)

        # Spot-check the translated runtime: a live label, a tab and a catalogue-document tooltip followed the switch.
        proc = shell.procPage_page
        assert proc.label_9.text() == "Начало (секунды)"
        assert proc.processSettingsContainer.tabText(1) == "Параметры кодирования"
        assert "Предпросмотр рендера:" in proc.renderPreviewBtn.toolTip()
        assert (shell.procPage_page, shell.settingsPage_page, shell.downloadPage_page, shell.homePage_page) == pages_before

        # Switching back to English restores every channel byte-for-byte, including the model combo labels.
        i18n.emit_language_changed("en")
        _settle(qapp)
        restored = collect_channels(window)
        before_texts = {k: c.text for k, c in before.items()}
        restored_texts = {k: c.text for k, c in restored.items()}
        assert restored_texts == before_texts, "switching back to en did not restore the English text channels"
        for name, combo in model_combos.items():
            assert getattr(shell.page_handles.general, name) is combo
            assert [combo.itemText(index) for index in range(combo.count())] == english_model_items[name]
            assert combo.currentIndex() == model_indices[name]
    finally:
        i18n.emit_language_changed("en")
        window.close()


# --------------------------------------------------------------------------------------------------------------------
# Toolkit dialog chrome (non-modal instances; no download/subprocess thread)
# --------------------------------------------------------------------------------------------------------------------


def test_toolkit_dialog_chrome_raw_strings_are_known_debt_and_new_ones_fail(i18n_env, qapp):
    from src.ui.dialogs.toolkit_dialogs import (
        ConfirmPopup,
        DisplayCommandOutputPopup,
        DownloadProgressPopup,
        RegularQTPopup,
        SetupDownloadPopup,
        TextOutputPopup,
    )

    i18n = i18n_env
    table = _ru_value_table()
    i18n.emit_language_changed("ru")
    _settle(qapp)

    channels: dict[str, Channel] = {}
    dialogs = [
        RegularQTPopup(message="", blocking=False),
        ConfirmPopup(message="", blocking=False),
        DownloadProgressPopup(link="https://example.invalid/x", downloadLocation="/tmp/unused", blocking=False),
        TextOutputPopup(message="", blocking=False),
        DisplayCommandOutputPopup(command="", blocking=False),
        SetupDownloadPopup(jobs=[], blocking=False),
    ]
    try:
        for index, dialog in enumerate(dialogs):
            for key, channel in collect_channels(dialog).items():
                channels[f"dialog{index}:{key}"] = channel
        known, violations = analyze_dialog_channels(channels, table, KNOWN_DIALOG_CHROME)
        assert KNOWN_DIALOG_CHROME == {}
        assert not violations, "new raw dialog chrome strings:\n" + "\n".join(
            f"{c.label}: {c.text!r}" for c in violations
        )
        assert known == [], "raw dialog chrome is still allowed by the closed allow map: " + repr(
            [(c.label, c.text) for c in known]
        )

        # A synthetic dialog with a brand-new raw message fails the same detector.
        synthetic = RegularQTPopup(message="Brand new raw dialog string", blocking=False)
        try:
            synthetic_channels = collect_channels(synthetic)
            _known2, violations2 = analyze_dialog_channels(synthetic_channels, table, KNOWN_DIALOG_CHROME)
            assert any(c.text == "Brand new raw dialog string" for c in violations2), (
                "a newly added raw dialog string was not flagged"
            )
        finally:
            synthetic.close()
    finally:
        for dialog in dialogs:
            dialog.close()


# --------------------------------------------------------------------------------------------------------------------
# Synthetic widget fixtures: stale, raw and translated cases
# --------------------------------------------------------------------------------------------------------------------


def test_synthetic_widgets_prove_new_stale_and_raw_strings_fail(i18n_env, qapp):
    i18n = i18n_env
    table = _ru_value_table()
    host = QWidget()
    stale_label = Text("Encoder Options", host)
    stale_label.setObjectName("staleLabel")
    raw_label = Text("Brand new raw string", host)
    raw_label.setObjectName("rawLabel")
    try:
        before = collect_channels(host)
        i18n.emit_language_changed("ru")
        _settle(qapp)
        after = collect_channels(host)
        result = analyze_switch(before, after, table, KNOWN_STALE_CHANNELS, KNOWN_UNTRANSLATED_TEXTS)
        stale_texts = [text for _channel, text in result["stale_violations"]]
        raw_texts = [channel.text for channel in result["raw_violations"]]
        assert "Encoder Options" in stale_texts, stale_texts
        assert "Brand new raw string" in raw_texts, raw_texts
    finally:
        i18n.emit_language_changed("en")
        host.deleteLater()


def test_synthetic_bound_page_translates_and_is_not_flagged(i18n_env, qapp):
    from src.ui.text import i18n

    table = _ru_value_table()
    host = QWidget()
    label = Text("Encoder Options", host)
    label.setObjectName("boundLabel")

    class _Page:
        def retranslate(self, language=None):
            label.setText(i18n.translate("ui.shell.process_page.tab_encoder_options", language))

    i18n.bind_page(_Page(), host)
    i18n.install(host)
    try:
        before = collect_channels(host)
        i18n.emit_language_changed("ru")
        _settle(qapp)
        after = collect_channels(host)
        result = analyze_switch(before, after, table, {}, {})
        assert not result["stale_violations"] and not result["raw_violations"], result
        assert any(channel.text == "Параметры кодирования" for channel in after.values())
    finally:
        i18n.emit_language_changed("en")
        host.deleteLater()


def test_model_file_data_labels_are_not_missing_translation_keys():
    samples = [
        "2x-LD-Anime-Compact.pth",
        "realesr-animevideov3(1).pth",
        "2x_ModernSpanimationV1.pth",
        "Archivist_AntiLines.pth",
        "2x_Ani4K_Compact_35000.pth",
        "2x-Futsuu-Anime(1).pth",
        "2x-AniScale.pth",
    ]
    for sample in samples:
        assert _is_model_data_label(sample), sample
        assert _is_data_lookup_key(sample), sample

    table = {"Known": "Известно"}
    known, violations = analyze_lookup_misses(samples + ["Known", "512", ""], table, {})
    assert known == []
    assert violations == []

    # A prose sentence that happens to contain a model extension is NOT data and still fails as a missing key.
    prose = "Please choose 2x-LD-Anime-Compact.pth before rendering"
    assert not _is_model_data_label(prose)
    assert not _is_data_lookup_key(prose)
    known2, violations2 = analyze_lookup_misses([prose, "Some untranslated prose"], table, {})
    assert known2 == []
    assert len(violations2) == 2
    assert any("Some untranslated prose" in violation for violation in violations2)
    assert any(prose in violation for violation in violations2)


def test_catalogue_identity_and_lookup_miss_detectors_catch_bad_values():
    bad_table = {
        "Empty": "",
        "Same": "Same",
        "Markup": "<b>Привет</b>",
        "Hello {name}": "Привет",
        "5 %": "5 %",
    }
    violations = catalogue_identity_violations(bad_table, frozenset({"5 %"}))
    joined = "\n".join(violations)
    assert "Empty" in joined
    assert "Same" in joined
    assert "Markup" in joined
    assert "Hello {name}" in joined
    assert "5 %" not in joined

    table = {"Known": "Известно"}
    assert KNOWN_MISSING_KEYS == {}
    known, miss_violations = analyze_lookup_misses(
        ["Known", "512", "", "Idle", "Brand new missing key"], table, KNOWN_MISSING_KEYS
    )
    assert known == []
    assert len(miss_violations) == 2
    assert any("Idle" in violation for violation in miss_violations)
    assert any("Brand new missing key" in violation for violation in miss_violations)
    # The allowance path itself stays strict when a caller explicitly supplies a reasoned map.
    known_allowed, allowed_violations = analyze_lookup_misses(["Idle"], table, {"Idle": "explicit test"})
    assert known_allowed == ["Idle"] and allowed_violations == []
