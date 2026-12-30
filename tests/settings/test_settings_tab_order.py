"""The two strip moves the user reported on 2026-12-04, asserted on the REAL shell.

* "вкладку advanced нужно из инференса увести в настройки" - the inference strip keeps General, Encoder Options,
  Render Queue and Logs; Advanced is built by the settings page, last on its strip, and still exposes the same
  `AdvancedSettingsHandles` object the window reads as `page_handles.advanced`.
* "RVE settings должен быть первым табом в настройках" - the settings strip is RVE Settings, Output Settings,
  Render Settings, Advanced, with every tab's text bound to its widget.

The page and strip assertions use tab TEXT and widget IDENTITY (`host.widget(index) is page.rveSettings`), never a bare
index literal on its own, so a later reorder fails with the widget named rather than passing by coincidence.

Runs offscreen on the shell the other tests build (`MainWindowShell.build` in a bare `QMainWindow`); the live window
walk is left to the supervisor (`LIVE-PROOF WANTED` in `DONE.md`).
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


def _labels(host) -> list[str]:
    return [host.tabText(index) for index in range(host.count())]


def _pages(host) -> list:
    return [host.widget(index) for index in range(host.count())]


@pytest.fixture()
def shell(qapp):
    """The real `MainWindowShell`, built and closed per test."""
    from PySide6.QtWidgets import QMainWindow

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale
    from src.ui.shell.window import MainWindowShell

    i18n.configure_i18n("en")
    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    built = MainWindowShell()
    built.build(window)
    yield built
    window.close()


def test_the_inference_strip_keeps_its_four_tabs_and_has_no_advanced(shell):
    """Advanced left the inference strip; the remaining four keep their order."""
    proc = shell.procPage_page
    host = proc.processSettingsContainer

    assert _labels(host) == ["General", "Encoder Options", "Render Queue", "Logs"]
    assert "Advanced" not in _labels(host)
    assert shell.settingsPage_page.advancedSettings not in _pages(host), (
        "Advanced is still a page of the inference strip")
    assert not hasattr(proc, "advancedSettings_page"), (
        "the moved page still has an owner on the inference page - one owner, no second construction")


def test_rve_settings_is_the_first_settings_tab_by_text_and_identity(shell):
    settings = shell.settingsPage_page
    host = settings.tabWidget

    assert host.widget(0) is settings.rveSettings, "the first settings tab is not the RVE Settings page"
    assert host.tabText(host.indexOf(settings.rveSettings)) == "RVE Settings"
    assert _labels(host) == ["RVE Settings", "Output Settings", "Render Settings", "Advanced"]
    # The other two keep their relative order behind the new first tab.
    assert host.indexOf(settings.outputSettings) < host.indexOf(settings.renderSettings)


def test_advanced_is_the_last_settings_tab_and_keeps_the_windows_handles(shell):
    settings = shell.settingsPage_page
    host = settings.tabWidget

    last = host.widget(host.count() - 1)
    assert last is settings.advancedSettings, "Advanced is not the last settings tab"
    assert host.tabText(host.indexOf(settings.advancedSettings)) == "Advanced"
    assert settings.advancedSettings.objectName() == "advancedSettings"
    # The instance the window reads is the instance the settings strip built - not a second construction.
    assert settings.advancedSettings_page._handles is shell.page_handles.advanced
    assert shell.page_handles.advanced.advancedSettings is settings.advancedSettings


def test_the_settings_nav_rows_include_the_moved_pages_controls(shell):
    from qt_test_helpers import nav_flat_widgets, nav_owning_rows, nav_page_regions, nav_region_rows

    settings = shell.settingsPage_page
    host = settings.tabWidget
    host.setCurrentIndex(host.indexOf(settings.advancedSettings))

    moved = nav_owning_rows(settings.advancedSettings_page.navigation_regions())
    assert moved, "the moved page declares no rows"
    moved_controls = set(nav_flat_widgets(moved))
    builder_regions = settings.navigation_regions()
    builder_controls = set(nav_flat_widgets(nav_region_rows(builder_regions, "settings-body")))
    assert moved_controls <= builder_controls, "the moved page's controls are missing from the settings body"
    # The widget-level provider the shell actually registers answers the same live rows.
    widget_controls = set(nav_flat_widgets(
        nav_region_rows(nav_page_regions(settings.settingsPage), "settings-body")))
    assert moved_controls <= widget_controls

    # Every control of the moved page is declared - the rows are the page, not a subset.
    assert settings.advancedSettings_page.tilingCheckBox in moved_controls
    assert settings.advancedSettings_page.tileSizeComboBox in moved_controls
    assert settings.advancedSettings_page.benchmarkModeCheckBox in moved_controls


def test_the_inference_page_still_maps_every_remaining_tab_to_a_builder(shell):
    """No row list points at the removed tab: every index of the four-tab strip has a page builder."""
    proc = shell.procPage_page
    host = proc.processSettingsContainer
    for index in range(host.count()):
        assert proc._tab_page(index) is not None, f"the inference strip's tab {index} has no page builder"
    assert proc._tab_page(host.count()) is None


def test_the_rail_buttons_name_their_pages_in_tooltips(shell):
    """(2026-12-04) the four rail buttons carry a one-word tooltip naming their page."""
    from src.ui.text import i18n

    expected = {
        "homeBtn": "Home",
        "processBtn": "Process",
        "settingsBtn": "Settings",
        "downloadBtn": "Download",
    }
    russian = {"homeBtn": "Главная", "processBtn": "Процесс", "settingsBtn": "Настройки",
               "downloadBtn": "Загрузки"}
    buttons = {name: getattr(shell, name) for name in expected}
    for name, word in expected.items():
        assert buttons[name].objectName() == name
        assert buttons[name].toolTip() == i18n.translate(word)
        assert buttons[name].toolTip() == word
    # The words are catalogue keys, so the one language switch repaints every tooltip through `retranslate`.
    try:
        i18n.emit_language_changed("ru")
        for name, word in russian.items():
            assert buttons[name].toolTip() == word, f"{name} kept the language it was built in"
    finally:
        i18n.emit_language_changed("en")
        for name, word in expected.items():
            assert buttons[name].toolTip() == word

