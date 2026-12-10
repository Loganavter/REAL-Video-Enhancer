"""The settings tab's Apply button, the draft seam behind it, and the unsaved-changes warning.

The settings page used to write `settings.txt` on every control change, so "unsaved" did not exist. These tests pin
the three answers the new seam has to give, each with the reason it can regress:

* a control change is DRAFTED - the file is byte-identical until Apply (a regression here is "settings save
  themselves again", the old behaviour);
* the Apply button follows the draft (enabled on the first change, disabled once the draft is clean), and Apply
  writes ONCE, clears the pending keys and disables the button;
* leaving the settings strip with pending edits asks, and each answer does its own thing: Stay leaves the current
  tab (and reverts the index without asking again), Discard restores the controls from the applied values without a
  write, Apply writes before the switch; with nothing pending the question is not asked at all;
* Reset Settings drops the draft: nothing pending, Apply disabled, the file holds the defaults.

The interface scale and the language are deliberately NOT part of the draft - they apply as the user picks them -
so they are not exercised here; `SettingsDraft.LIVE_KEYS` states the exclusion and
`test_a_live_setting_keeps_its_immediate_write` proves it for the language row (the one live key that writes through
this tab).

Everything is offscreen. The prompt is replaced (a modal in a suite is a hang), so the three answers are exercised
through the same handler the button path uses.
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

from src.ui.settings_store import Settings  # noqa: E402

#: Page roots are windowless here; parking them on the page keeps Qt's C++ side from outliving its Python owner (the
#: same reason `test_settings_three_answers.py` keeps its roots in a module list).
_ROOTS: list[object] = []


@pytest.fixture(autouse=True)
def _restore_language():
    """The language is a process-wide setting; a test that switches it must not leak into the next file."""
    from src.ui import i18n

    before = i18n.current_language()
    yield
    i18n.configure_i18n(before)


def _tab(qapp, tmp_path, monkeypatch):
    """The real settings glue over the shipped pages, offscreen, with a windowless owner.

    Mirrors `test_settings_three_answers._glue`: the pages are the app's own builders, the fake window supplies the
    typed handle surface, the one settings object and the two page-switch calls `SettingsTab` makes.
    """
    from src.ui import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale
    from src.ui.pages.download_page import DownloadPagePage
    from src.ui.pages.general_settings import GeneralSettingsPage
    from src.ui.pages.settings_page import SettingsPagePage
    from src.ui.pages.tab_6 import Tab6Page
    import src.ui.GPUDetect as GPUDetect

    # The card's int8 policy is not this file's subject; the real probe shells out to nvidia-smi / torch.
    monkeypatch.setattr(GPUDetect, "int8_body_available", lambda: (True, "the test card runs int8"))

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)

    general = GeneralSettingsPage()
    _ROOTS.append(general.build())
    settings_page = SettingsPagePage()
    _ROOTS.append(settings_page.build())
    tab6 = Tab6Page()
    _ROOTS.append(tab6.build())
    download = DownloadPagePage()
    _ROOTS.append(download.build())

    handles = types.SimpleNamespace(
        general=general._handles,
        settings=settings_page._handles,
        output=settings_page.tab_2_page._handles,
        render_settings=settings_page.tab_3_page._handles,
        app_settings=settings_page.tab_4_page._handles,
        advanced=settings_page.advancedSettings_page._handles,
        encoder=tab6._handles,
        download=download._handles,
    )
    # `DownloadTab` (outside this cell) fills these two from the build list; the page builds them empty.
    handles.download.pytorch_version.addItems(["2.9.0", "2.8.0", "2.6.0"])
    handles.download.pytorch_backend.addItems(["CUDA", "ROCm", "xpu"])

    store = Settings(settings_file=str(tmp_path / "settings.txt"), default_output_folder="/fixed/Videos")

    class _FakeWindow:
        def __init__(self):
            self.page_handles = handles
            self.settings = store
            self.shell = types.SimpleNamespace(
                settingsPage_page=settings_page,
                procPage_page=types.SimpleNamespace(generalSettings_page=general),
            )

        def updateVideoGUIText(self):
            self.settings.readSettings()
            general.set_video_info({})

        def switchToSettingsPage(self):
            pass

    from src.ui.SettingsTab import SettingsTab

    window = _FakeWindow()
    tab = SettingsTab(
        window,
        halfPrecisionSupport=True,
        pytorch_gpu_count=1,
        ncnn_gpu_count=1,
    )
    return tab, store, settings_page


def _answers(monkeypatch, values):
    """Replace the prompt: answers are consumed in order, and the call count is the assertion."""
    from src.ui import SettingsTab as settings_tab_module

    calls: list[dict] = []

    def fake(*_args, **kwargs):
        calls.append(kwargs)
        return values.pop(0)

    monkeypatch.setattr(settings_tab_module, "ask_unsaved_settings", fake)
    return calls


def _values(path: Path) -> dict[str, str]:
    """The `key,value` pairs the file holds (first comma partitions, as the store reads them)."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(",")
        if key:
            values[key] = value
    return values


def _toggle_preview(page) -> None:
    box = page.tab_4_page._handles.preview_enabled
    box.setChecked(not box.isChecked())


# -- the draft: a change is memory only until Apply ---------------------------------------------------------------

def test_a_control_change_does_not_touch_the_file_until_apply(qapp, tmp_path, monkeypatch):
    """The old code rewrote `settings.txt` from the control's own signal; the draft must leave every byte alone."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    before = path.read_bytes()

    _toggle_preview(page)

    assert path.read_bytes() == before, "a control change reached settings.txt without Apply"
    assert tab.settings.is_dirty()
    assert tab.settings.pending() == ("preview_enabled",)
    assert page._handles.applySettingsBtn.isEnabled(), "Apply must enable on the first pending change"


def test_a_live_setting_keeps_its_immediate_write(qapp, tmp_path, monkeypatch):
    """The language applies (and persists) as the user picks it - a draft there would hide the choice behind Apply."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    combo = page.tab_4_page._handles.language
    other = "ru" if combo.currentData() != "ru" else "en"
    index = combo.findData(other)
    assert index >= 0, f"the language row does not offer {other!r}"

    combo.setCurrentIndex(index)

    assert _values(path)["language"] == other, "the language row stopped persisting immediately"
    assert not tab.settings.is_dirty(), "a live setting must not make the draft dirty"


# -- Apply: one write, then clean ---------------------------------------------------------------------------------

def test_apply_writes_once_clears_the_draft_and_disables_the_button(qapp, tmp_path, monkeypatch):
    """`apply()` is a batch: one file write for every pending key, not one write per row."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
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
    assert not tab.settings.is_dirty()
    assert tab.settings.pending() == ()
    assert not page._handles.applySettingsBtn.isEnabled(), "Apply stays enabled on a clean draft"
    assert _values(path)["preview_enabled"] == ("False" if applied == "True" else "True")


# -- leaving the strip with pending edits -------------------------------------------------------------------------

def test_stay_keeps_the_current_tab_and_keeps_the_draft(qapp, tmp_path, monkeypatch):
    """Stay is the answer that changes nothing: no write, no switch, the pending edit survives."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    host = page.tabWidget
    _toggle_preview(page)
    before = path.read_bytes()
    calls = _answers(monkeypatch, ["stay"])

    host.setCurrentIndex(1)

    assert len(calls) == 1, "leaving with pending edits must ask exactly once"
    assert host.currentIndex() == 0, "Stay left the tab"
    assert path.read_bytes() == before, "Stay wrote the draft"
    assert tab.settings.is_dirty(), "Stay dropped the pending edit"


def test_discard_restores_the_applied_values_and_switches_without_a_write(qapp, tmp_path, monkeypatch):
    """Discard puts the applied value back in the control with signals blocked, and the switch then stands."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    host = page.tabWidget
    box = page.tab_4_page._handles.preview_enabled
    applied = box.isChecked()
    _toggle_preview(page)
    before = path.read_bytes()
    _answers(monkeypatch, ["discard"])

    host.setCurrentIndex(1)

    assert host.currentIndex() == 1, "Discard did not let the switch happen"
    assert path.read_bytes() == before, "Discard wrote the discarded draft"
    assert box.isChecked() == applied, "Discard left the control showing the discarded value"
    assert not tab.settings.is_dirty()


def test_apply_writes_then_lets_the_switch_happen(qapp, tmp_path, monkeypatch):
    """Apply commits the draft, and only then does the strip move to the tab the user asked for."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    host = page.tabWidget
    applied = _values(path)["preview_enabled"]
    _toggle_preview(page)
    _answers(monkeypatch, ["apply"])

    host.setCurrentIndex(1)

    assert host.currentIndex() == 1, "Apply did not let the switch happen"
    assert _values(path)["preview_enabled"] == ("False" if applied == "True" else "True")
    assert not tab.settings.is_dirty()


def test_leaving_with_nothing_pending_asks_nothing(qapp, tmp_path, monkeypatch):
    """A clean draft is the normal case; an unconditional prompt would interrupt every ordinary tab switch."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    calls = _answers(monkeypatch, [])

    page.tabWidget.setCurrentIndex(1)

    assert calls == [], "the prompt appeared with nothing pending"
    assert page.tabWidget.currentIndex() == 1


# -- Reset: the draft is dropped ---------------------------------------------------------------------------------

def test_reset_settings_clears_the_draft(qapp, tmp_path, monkeypatch):
    """Reset already writes the defaults; it must also empty the draft so Apply starts disabled again."""
    tab, store, page = _tab(qapp, tmp_path, monkeypatch)
    path = Path(store.settingsFile)
    _toggle_preview(page)
    assert tab.settings.is_dirty()

    tab.resetSettings()

    assert not tab.settings.is_dirty()
    assert tab.settings.pending() == ()
    assert not page._handles.applySettingsBtn.isEnabled()
    assert _values(path)["preview_enabled"] == "True", "Reset did not write the defaults"
