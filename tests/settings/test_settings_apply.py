"""The settings tab's Apply button and the unsaved-changes warning under the HARVEST model.

`test_settings_harvest.py` owns the comparison itself (what counts as pending, what Apply writes, the effects).
This file pins the surface around it:

* the Apply button is enabled exactly when the harvest differs from the store - on the first change, disabled again
  once the form shows the store again, disabled after Apply;
* leaving the settings strip with pending edits asks, and each answer does its own thing: Stay leaves the current tab
  (and reverts the index without asking again), Discard re-seeds the widgets and writes nothing, Apply writes before
  the switch; with nothing pending the question is not asked at all;
* Reset Settings writes the defaults once, re-seeds the controls and disables Apply;
* the language, the theme and the interface scale are PENDING now: a row pick does not apply or persist until Apply.

Everything is offscreen. The prompt is replaced (a modal in a suite is a hang), so the three answers are exercised
through the same handler the strip uses.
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
    """The language and the interface factor are process-wide; a test that switches one must not leak it."""
    from sli_ui_toolkit.managers import UiScale
    from src.ui.text import i18n

    language = i18n.current_language()
    factor = UiScale.get_instance().factor()
    yield
    i18n.configure_i18n(language)
    UiScale.get_instance().set_factor(factor)


class _Shell:
    """A stand that REUSES the real shell effect entries (the row pick alone applies nothing)."""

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
        self.switches = 0

    def updateVideoGUIText(self):
        pass

    def switchToSettingsPage(self):
        self.switches += 1


def _tab(qapp, tmp_path, monkeypatch):
    """The real settings glue over the shipped pages, offscreen, with a windowless owner."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.encoder_options import EncoderOptionsPage
    import src.ui.system.GPUDetect as GPUDetect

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


def test_apply_backend_report_refreshes_precision_and_gpu_rows(qapp, tmp_path, monkeypatch):
    tab, _store, settings_page, _window = _tab(qapp, tmp_path, monkeypatch)
    precision = tab.page_handles.render_settings.precision

    tab.apply_backend_report(
        half_precision_support=False, pytorch_gpu_count=0, ncnn_gpu_count=0
    )
    assert precision.findText("float16") < 0
    assert settings_page.render_settings_page._gpu_counts == (0, 0)

    tab.apply_backend_report(
        half_precision_support=True, pytorch_gpu_count=2, ncnn_gpu_count=1
    )
    assert precision.findText("float16") >= 0
    assert settings_page.render_settings_page._gpu_counts == (1, 2)


def _answers(monkeypatch, values):
    from src.ui.tabs import SettingsTab as settings_tab_module

    calls: list[dict] = []

    def fake(*_args, **kwargs):
        calls.append(kwargs)
        return values.pop(0)

    monkeypatch.setattr(settings_tab_module, "ask_unsaved_settings", fake)
    return calls


def _values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(",")
        if key:
            values[key] = value
    return values


def _toggle_preview(page) -> None:
    box = page.rve_settings_page._handles.preview_enabled
    box.setChecked(not box.isChecked())


# -- the button follows the harvest -------------------------------------------------------------------------------

def test_the_apply_button_is_enabled_exactly_when_the_harvest_differs(qapp, tmp_path, monkeypatch):
    _settings_tab, _store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    button = page._handles.applySettingsBtn
    assert not button.isEnabled(), "Apply is enabled on a fresh form"

    _toggle_preview(page)
    assert button.isEnabled(), "Apply did not enable on the first pending change"

    _toggle_preview(page)   # back to the stored value
    assert not button.isEnabled(), "Apply stayed enabled when the form matched the store again"


# -- Apply: one write, then clean ---------------------------------------------------------------------------------

def test_apply_writes_once_clears_the_pending_edit_and_disables_the_button(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    applied = _values(path)["preview_enabled"]
    _toggle_preview(page)

    writes = {"count": 0}
    original = store.writeOutCurrentSettings

    def counted():
        writes["count"] += 1
        original()

    monkeypatch.setattr(store, "writeOutCurrentSettings", counted)
    tab.applySettings()

    assert writes["count"] == 1, f"Apply rewrote the file {writes['count']} times, not once"
    assert not tab.is_dirty()
    assert not page._handles.applySettingsBtn.isEnabled(), "Apply stays enabled on a clean form"
    assert _values(path)["preview_enabled"] == ("False" if applied == "True" else "True")


# -- leaving the strip with pending edits -------------------------------------------------------------------------

def test_stay_keeps_the_current_tab_and_keeps_the_pending_edit(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    _toggle_preview(page)
    before = path.read_bytes()
    calls = _answers(monkeypatch, ["stay"])

    page.tabWidget.setCurrentIndex(1)

    assert len(calls) == 1, "leaving with a pending edit must ask exactly once"
    assert page.tabWidget.currentIndex() == 0, "Stay left the tab"
    assert path.read_bytes() == before, "Stay wrote the pending edit"
    assert tab.is_dirty(), "Stay dropped the pending edit"


def test_discard_restores_the_stored_values_and_switches_without_a_write(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    box = page.rve_settings_page._handles.preview_enabled
    applied = box.isChecked()
    _toggle_preview(page)
    before = path.read_bytes()
    _answers(monkeypatch, ["discard"])

    page.tabWidget.setCurrentIndex(1)

    assert page.tabWidget.currentIndex() == 1, "Discard did not let the switch happen"
    assert path.read_bytes() == before, "Discard wrote the discarded edit"
    assert box.isChecked() == applied, "Discard left the control showing the discarded value"
    assert not tab.is_dirty()


def test_apply_writes_then_lets_the_switch_happen(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    applied = _values(path)["preview_enabled"]
    _toggle_preview(page)
    _answers(monkeypatch, ["apply"])

    page.tabWidget.setCurrentIndex(1)

    assert page.tabWidget.currentIndex() == 1, "Apply did not let the switch happen"
    assert _values(path)["preview_enabled"] == ("False" if applied == "True" else "True")
    assert not tab.is_dirty()


def test_leaving_with_nothing_pending_asks_nothing(qapp, tmp_path, monkeypatch):
    _settings_tab, _store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    calls = _answers(monkeypatch, [])

    page.tabWidget.setCurrentIndex(1)

    assert calls == [], "the prompt appeared with nothing pending"
    assert page.tabWidget.currentIndex() == 1


def _click_second_strip_tab(page) -> None:
    """A real user-gesture switch: the tab button's own click, not setCurrentIndex."""
    page.tabWidget.tab_bar._tabs[1].button.click()


def test_a_click_asks_before_the_switch_and_stay_never_leaves(qapp, tmp_path, monkeypatch):
    """The prompt runs while the OLD tab is still current; Stay refuses the gesture outright.

    Regression: the guard used to sit on currentChanged, so a mouse switch landed on the new
    page first (flicker), asked there, and Stay reverted the index afterwards.
    """
    from src.ui.tabs import SettingsTab as settings_tab_module

    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    _toggle_preview(page)
    seen_at_ask: list[int] = []

    def fake(*_args, **_kwargs):
        seen_at_ask.append(page.tabWidget.currentIndex())
        return "stay"

    monkeypatch.setattr(settings_tab_module, "ask_unsaved_settings", fake)

    _click_second_strip_tab(page)

    assert seen_at_ask == [0], "the prompt must be asked before the switch, on the old tab"
    assert page.tabWidget.currentIndex() == 0, "Stay switched anyway"
    assert tab.is_dirty(), "Stay dropped the pending edit"


def test_a_click_apply_writes_then_switches(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    applied = _values(path)["preview_enabled"]
    _toggle_preview(page)
    _answers(monkeypatch, ["apply"])

    _click_second_strip_tab(page)

    assert page.tabWidget.currentIndex() == 1, "Apply did not let the click switch"
    assert _values(path)["preview_enabled"] == ("False" if applied == "True" else "True")
    assert not tab.is_dirty()


def test_a_click_discard_switches_without_a_write(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    box = page.rve_settings_page._handles.preview_enabled
    applied = box.isChecked()
    _toggle_preview(page)
    before = path.read_bytes()
    _answers(monkeypatch, ["discard"])

    _click_second_strip_tab(page)

    assert page.tabWidget.currentIndex() == 1, "Discard did not let the click switch"
    assert path.read_bytes() == before, "Discard wrote the discarded edit"
    assert box.isChecked() == applied, "Discard left the control showing the discarded value"
    assert not tab.is_dirty()


# -- Reset: defaults once, widgets re-seeded, Apply disabled -------------------------------------------------------

def test_reset_settings_writes_the_defaults_reseeds_and_disables_apply(qapp, tmp_path, monkeypatch):
    tab, store, page, window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    _toggle_preview(page)
    assert tab.is_dirty()

    saves = {"count": 0}
    original = store.writeDefaultSettings

    def counted():
        saves["count"] += 1
        original()

    monkeypatch.setattr(store, "writeDefaultSettings", counted)

    tab.resetSettings()

    assert saves["count"] == 1, f"Reset wrote the defaults {saves['count']} times"
    assert not tab.is_dirty()
    assert not page._handles.applySettingsBtn.isEnabled()
    assert _values(path)["preview_enabled"] == "True", "Reset did not write the defaults"
    assert window.switches == 1


# -- nothing is live: the rows are pending until Apply -------------------------------------------------------------

def test_the_language_row_is_pending_until_apply(qapp, tmp_path, monkeypatch):
    from src.ui.text import i18n

    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    combo = page.rve_settings_page._handles.language
    before_language = i18n.current_language()
    other = "ru" if combo.currentData() != "ru" else "en"
    index = combo.findData(other)
    assert index >= 0, f"the language row does not offer {other!r}"

    combo.setCurrentIndex(index)

    assert i18n.current_language() == before_language, "the language switched before Apply"
    assert _values(path)["language"] == before_language, "the language row persisted before Apply"
    assert tab.is_dirty()

    tab.applySettings()

    assert i18n.current_language() == other, "Apply did not switch the language"
    assert _values(path)["language"] == other, "Apply did not persist the language"


def test_the_theme_and_the_scale_are_pending_until_apply(qapp, tmp_path, monkeypatch):
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.managers import UiScale

    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    tab4 = page.rve_settings_page
    before_theme = ThemeManager.get_instance().get_current_theme()
    before_factor = UiScale.get_instance().factor()
    other = "light" if tab4.theme.currentData() != "light" else "dark"

    tab4.theme.setCurrentIndex(tab4.theme.findData(other))
    tab4.ui_scale.setValue(125 if tab4.ui_scale.value() != 125 else 130)

    assert ThemeManager.get_instance().get_current_theme() == before_theme, "the theme switched before Apply"
    assert UiScale.get_instance().factor() == pytest.approx(before_factor, abs=1e-6), (
        "the interface scale applied before Apply")
    assert tab.is_dirty()

    tab.applySettings()

    assert ThemeManager.get_instance().get_current_theme() == other, "Apply did not switch the theme"
    assert UiScale.get_instance().factor() == pytest.approx(1.25 if tab4.ui_scale.value() == 125 else 1.30)


# -- RVE Settings: the show/hide checkbox for the reuse mode selector ------------------------------------------

def test_reuse_selector_is_visible_and_auto_by_default(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    switch = page.rve_settings_page._handles.show_reuse_selector
    combo = tab.page_handles.general.reuseMode
    assert switch.isChecked() is True
    assert combo.isHidden() is False
    assert combo.currentData() == "auto"
    assert store.settings["show_reuse_selector"] == "True"


def test_unchecking_show_reuse_selector_hides_the_control_pending_until_apply(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    switch = page.rve_settings_page._handles.show_reuse_selector
    combo = tab.page_handles.general.reuseMode
    path = Path(store.settingsFile)
    before = path.read_bytes()

    switch.setChecked(False)

    assert combo.isHidden() is True, "the selector stayed visible after unchecking the RVE Settings box"
    assert tab.pending_changes() == {"show_reuse_selector": "False"}
    assert store.settings["show_reuse_selector"] == "True"
    assert path.read_bytes() == before

    tab.applySettings()

    assert combo.isHidden() is True
    assert store.settings["show_reuse_selector"] == "False"
    assert _values(path)["show_reuse_selector"] == "False"
    assert not tab.is_dirty()

    # Discard/restore re-seeds both the checkbox and the control; the stored mode stayed auto all along.
    switch.setChecked(True)
    assert combo.isHidden() is False
    tab.connectSettingText()
    assert switch.isChecked() is False
    assert combo.isHidden() is True
    assert combo.currentData() == "auto"


def test_reset_settings_shows_the_reuse_selector_again(qapp, tmp_path, monkeypatch):
    tab, store, page, _window = _tab(qapp, tmp_path, monkeypatch)
    switch = page.rve_settings_page._handles.show_reuse_selector
    combo = tab.page_handles.general.reuseMode
    switch.setChecked(False)
    tab.applySettings()
    assert combo.isHidden() is True

    tab.resetSettings()

    assert switch.isChecked() is True
    assert combo.isHidden() is False
    assert _values(Path(store.settingsFile))["show_reuse_selector"] == "True"
