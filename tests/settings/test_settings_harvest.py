"""The settings page's one harvest point: the widgets are the pending edit, Apply is where it reaches the store.

The model this file pins (the sibling app's shape, reported in `BLINKTABLE-SETTINGS.md`):

* there is NO draft object. The `Settings` store is the only authority, and a control the user touches holds the
  not-yet-applied value itself.
* no row handler writes the store, `settings.txt` or an applied effect. A row edit is invisible to every reader.
* `applySettings()` harvests every settings control once, compares each value with the store, writes ONLY the
  differences, saves once, and then applies the effects (theme, face, interface scale, language, preview toggle).
* Discard re-seeds the widgets from the store with signals blocked and changes nothing.
* the leave prompt asks the same comparison; a clean form asks nothing and an unchanged Apply is a no-op.

Everything is offscreen. The prompt is replaced (a modal in a suite is a hang). The shell effect entries are the
REAL `MainWindowShell` methods (bound to a stand), so the effects are exercised through the same code the window uses.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.settings.settings_store import Settings  # noqa: E402

#: Page roots are windowless here; parking them on the page keeps Qt's C++ side from outliving its Python owner.
_ROOTS: list[object] = []


@pytest.fixture(autouse=True)
def _restore_process_state():
    """The language and the interface factor are process-wide singletons; a test must not leak either."""
    from sli_ui_toolkit.managers import UiScale
    from src.ui.text import i18n

    language = i18n.current_language()
    factor = UiScale.get_instance().factor()
    yield
    i18n.configure_i18n(language)
    UiScale.get_instance().set_factor(factor)


class _Shell:
    """A stand that REUSES the real shell effect entries (a look-alike would prove nothing)."""

    from src.ui.shell.window import MainWindowShell as _Real

    _theme_chosen = _Real._theme_chosen
    _font_family_chosen = _Real._font_family_chosen
    _ui_scale_changed = _Real._ui_scale_changed
    _ui_scale_readout = _Real._ui_scale_readout

    def __init__(self, page, general):
        self.settingsPage_page = page
        self.procPage_page = types.SimpleNamespace(generalSettings_page=general)


class _FakeWindow:
    def __init__(self, handles, store, page, general):
        self.page_handles = handles
        self.settings = store
        self.shell = _Shell(page, general)
        self.paints = 0

    def updateVideoGUIText(self):
        # The real method paints the card and does NOT re-read `settings.txt` any more (2026-12-10).
        self.paints += 1

    def switchToSettingsPage(self):
        pass


def _glue(qapp, tmp_path, monkeypatch):
    """The real settings glue over the shipped pages, offscreen, with a windowless owner."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.encoder_options import EncoderOptionsPage
    import src.ui.system.GPUDetect as GPUDetect

    # The card's int8 policy is not this file's subject; the real probe shells out to nvidia-smi / torch.
    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "the test card runs int8"))

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)

    general = GeneralSettingsPage()
    _ROOTS.append(general.build())
    settings_page = SettingsPagePage()
    _ROOTS.append(settings_page.build())
    tab6 = EncoderOptionsPage()
    _ROOTS.append(tab6.build())
    download = DownloadPagePage()
    _ROOTS.append(download.build())

    handles = types.SimpleNamespace(
        general=general._handles,
        settings=settings_page._handles,
        output=settings_page.output_settings_page._handles,
        render_settings=settings_page.render_settings_page._handles,
        app_settings=settings_page.rve_settings_page._handles,
        advanced=settings_page.advancedSettings_page._handles,
        encoder=tab6._handles,
        download=download._handles,
    )
    # `DownloadTab` (outside this cell) fills these two from the build list; the page builds them empty.
    handles.download.pytorch_version.addItems(["2.9.0", "2.8.0", "2.6.0"])
    handles.download.pytorch_backend.addItems(["CUDA", "ROCm", "xpu"])

    store = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder="/fixed/Videos")

    window = _FakeWindow(handles, store, settings_page, general)
    from src.ui.tabs.SettingsTab import SettingsTab

    tab = SettingsTab(
        window,
        halfPrecisionSupport=True,
        pytorch_gpu_count=1,
        ncnn_gpu_count=1,
    )
    return tab, store, settings_page, window


def _answers(monkeypatch, values):
    """Replace the prompt: answers are consumed in order, and the call count is the assertion."""
    from src.ui.tabs import SettingsTab as settings_tab_module

    calls: list[dict] = []

    def fake(*_args, **kwargs):
        calls.append(kwargs)
        return values.pop(0)

    monkeypatch.setattr(settings_tab_module, "ask_unsaved_settings", fake)
    return calls


def _spy_writes(monkeypatch, store):
    """Record every `writeSetting(key, value, save=...)` call, kwargs included."""
    writes: list[tuple[str, str, bool]] = []
    original = store.writeSetting

    def spy(setting, value, **options):
        writes.append((setting, value, options.get("save", True)))
        return original(setting, value, **options)

    monkeypatch.setattr(store, "writeSetting", spy)
    return writes


def _toggle_preview(page) -> None:
    box = page.rve_settings_page._handles.preview_enabled
    box.setChecked(not box.isChecked())


def _flip(preview: str) -> str:
    return "False" if preview == "True" else "True"


# -- the Preflight row is a pending widget edit like every other row ---------------------------------------------

def test_preflight_starts_auto_and_apply_writes_the_chosen_mode(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    combo = page.render_settings_page._handles.preflight
    assert combo.currentData() == "auto"
    assert combo.currentText() == "Auto"

    combo.setCurrentIndex(combo.findData("fast"))
    assert tab.pending_changes() == {"preflight": "fast"}
    assert page._handles.applySettingsBtn.isEnabled()

    tab.applySettings()
    assert store.settings["preflight"] == "fast"
    assert "preflight,fast\n" in (tmp_path / "settings.txt").read_text(encoding="utf-8")
    assert not tab.is_dirty()

    # Discard re-seeds the widget from the store.
    combo.setCurrentIndex(combo.findData("best"))
    tab.connectSettingText()
    assert combo.currentData() == "fast"


# -- a row edit is widget state only -------------------------------------------------------------------------------

def test_a_row_edit_touches_neither_the_store_nor_the_file_and_emits_no_write(qapp, tmp_path, monkeypatch):
    """The old code rewrote `settings.txt` from the control's own signal; the widget must hold the edit instead."""
    tab, store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    before = path.read_bytes()
    applied = store.settings["preview_enabled"]
    writes = _spy_writes(monkeypatch, store)

    _toggle_preview(page)

    assert writes == [], f"a row edit emitted a setting write: {writes}"
    assert store.settings["preview_enabled"] == applied, "a row edit reached the store's memory"
    assert path.read_bytes() == before, "a row edit reached settings.txt without Apply"
    assert tab.is_dirty()
    assert tab.pending_changes() == {"preview_enabled": _flip(applied)}
    assert page._handles.applySettingsBtn.isEnabled(), "Apply must enable on the first pending change"


def test_a_re_read_does_not_roll_the_pending_edit_back(qapp, tmp_path, monkeypatch):
    """The old draft had to guard `updateVideoGUIText`'s re-read; with the edit in the widget, a re-read is harmless.

    This pins the property the window's removed re-read relied on: `Settings.readSettings()` cannot touch a widget,
    so the harvest still sees the user's value and Apply writes THAT value, not the file's.
    """
    tab, store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    applied = store.settings["preview_enabled"]
    _toggle_preview(page)
    assert tab.is_dirty()

    store.readSettings()

    assert tab.is_dirty(), "a re-read made the form look clean"
    assert tab.pending_changes() == {"preview_enabled": _flip(applied)}
    writes = _spy_writes(monkeypatch, store)
    tab.applySettings()
    assert ("preview_enabled", _flip(applied), False) in writes


# -- Apply: only the differences, one save, then the effects -------------------------------------------------------

def test_apply_writes_only_the_keys_that_differ_and_saves_once(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    _toggle_preview(page)
    tab.page_handles.output.scene_change_detection_threshold.setValue(8.0)
    writes = _spy_writes(monkeypatch, store)

    saves = {"count": 0}
    original_save = store.writeOutCurrentSettings

    def counted():
        saves["count"] += 1
        original_save()

    monkeypatch.setattr(store, "writeOutCurrentSettings", counted)

    tab.applySettings()

    assert {key for key, _value, _save in writes} == {
        "preview_enabled", "scene_change_detection_threshold"
    }, writes
    assert all(save is False for _key, _value, save in writes), (
        "Apply saved once per key instead of batching the write")
    assert saves["count"] == 1, f"Apply saved {saves['count']} times, not once"
    assert not tab.is_dirty()
    assert not page._handles.applySettingsBtn.isEnabled()


def test_apply_applies_the_four_effects_and_the_preview_toggle_in_order(qapp, tmp_path, monkeypatch):
    """The theme, the face, the interface scale, the language and the preview toggle are pending, then applied."""
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.managers import UiScale
    from src.ui.text import i18n
    from src.ui.text import typography

    tab, _store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    tab4 = page.rve_settings_page
    calls: list[str] = []

    monkeypatch.setattr(ThemeManager, "set_theme",
                        lambda self, name, app=None, **kwargs: calls.append("theme"))
    monkeypatch.setattr(typography, "apply_font_family",
                        lambda family, available: (calls.append("font"), family)[1])
    monkeypatch.setattr(UiScale.get_instance(), "set_factor",
                        lambda factor: calls.append("scale"))
    monkeypatch.setattr(i18n, "emit_language_changed",
                        lambda language: (calls.append("language"), language)[1])
    monkeypatch.setattr(tab, "_apply_preview_enabled", lambda: calls.append("preview"))

    # Five pending edits, one per effect.
    other_theme = "light" if tab4.theme.currentData() != "light" else "dark"
    tab4.theme.setCurrentIndex(tab4.theme.findData(other_theme))
    tab4.font_family.setCurrentIndex(1 if tab4.font_family.count() > 1 else 0)
    tab4.ui_scale.setValue(125 if tab4.ui_scale.value() != 125 else 130)
    other_language = "ru" if tab4.language.currentData() != "ru" else "en"
    tab4.language.setCurrentIndex(tab4.language.findData(other_language))
    _toggle_preview(page)

    assert calls == [], f"a row change applied an effect before Apply: {calls}"

    tab.applySettings()

    assert calls == ["theme", "font", "scale", "language", "preview"], calls


# -- Discard and the leave prompt ask the same comparison ----------------------------------------------------------

def test_discard_reseeds_the_widgets_and_leaves_the_store_and_the_file_untouched(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    box = page.rve_settings_page._handles.preview_enabled
    applied = box.isChecked()
    _toggle_preview(page)
    before = path.read_bytes()
    _answers(monkeypatch, ["discard"])

    page.tabWidget.setCurrentIndex(1)

    assert page.tabWidget.currentIndex() == 1, "Discard did not let the switch happen"
    assert box.isChecked() == applied, "Discard left the control showing the discarded value"
    assert path.read_bytes() == before, "Discard wrote the discarded edit"
    assert not tab.is_dirty()


def test_leaving_with_a_differing_harvest_asks_and_stay_reverts_the_tab(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    _toggle_preview(page)
    before = path.read_bytes()
    calls = _answers(monkeypatch, ["stay"])

    page.tabWidget.setCurrentIndex(1)

    assert len(calls) == 1, "leaving with a pending edit must ask exactly once"
    assert page.tabWidget.currentIndex() == 0, "Stay left the tab"
    assert path.read_bytes() == before, "Stay wrote the pending edit"
    assert tab.is_dirty(), "Stay dropped the pending edit"


def test_leaving_clean_asks_nothing(qapp, tmp_path, monkeypatch):
    _tab, _store, page, _window = _glue(qapp, tmp_path, monkeypatch)
    calls = _answers(monkeypatch, [])

    page.tabWidget.setCurrentIndex(1)

    assert calls == [], "the prompt appeared with nothing pending"
    assert page.tabWidget.currentIndex() == 1


# -- an unchanged form is a genuine no-op --------------------------------------------------------------------------

def test_an_unchanged_forms_apply_is_a_noop(qapp, tmp_path, monkeypatch):
    tab, store, page, window = _glue(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    before = path.read_bytes()
    writes = _spy_writes(monkeypatch, store)
    saves = {"count": 0}
    original_save = store.writeOutCurrentSettings
    monkeypatch.setattr(
        store, "writeOutCurrentSettings",
        lambda: (saves.__setitem__("count", saves["count"] + 1), original_save())[1],
    )
    paints = window.paints

    assert not tab.is_dirty(), "the fresh form is dirty: the seed and the store disagree"
    tab.applySettings()

    assert writes == [], f"an unchanged Apply wrote {writes}"
    assert saves["count"] == 0, "an unchanged Apply saved the file"
    assert path.read_bytes() == before
    assert window.paints == paints, "an unchanged Apply ran the derived-row refresh"
