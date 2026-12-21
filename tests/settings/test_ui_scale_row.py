"""The interface-scale control: the sibling app's slider, in RVE's Settings.

(2026-12-04) and then "лучше сделать контрол этого
как у the sibling app". the sibling app's control is a FREE slider over the factor (range 50..250 hundredths, the same
0.50..2.50 `UiScale.set_factor` clamps to) with a persistent readout of the factor beside the track — not a preset
list. This file pins the same shape here: the row, the readout, the apply path, the drag/release split, and the
startup restore.

Red-before: the App Settings page had no `ui_scale` control at all, `settings.txt` had no `ui_scale` key, and nothing
applied a stored factor at startup.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

pytest.importorskip("PySide6")

from sli_ui_toolkit.managers import MAX_FACTOR, MIN_FACTOR, UiScale

from src.ui.settings.settings_store import DEFAULT_UI_SCALE, UI_SCALE_MAX, UI_SCALE_MIN, validate_ui_scale


class _Settings:
    """The slice of `Settings` the shell reads and writes (`settings` dict + `writeSetting`)."""

    def __init__(self, **values):
        self.settings = dict(values)
        self.written: list[tuple[str, str]] = []

    def writeSetting(self, key, value):  # noqa: N802 - the store's spelling
        self.settings[key] = value
        self.written.append((key, value))


@pytest.fixture(autouse=True)
def restore_factor():
    """A factor is GLOBAL state: a test that leaves 1.25 behind rescales every test after it."""
    before = UiScale.get_instance().factor()
    yield
    UiScale.get_instance().set_factor(before)


@pytest.fixture()
def page(qapp):
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.pages.settings_page import SettingsPagePage

    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    builder = SettingsPagePage()
    root = builder.build()
    i18n.install(root)
    root.resize(900, 700)
    root.show()
    for _ in range(6):
        qapp.processEvents()
    yield builder
    root.close()
    root.deleteLater()
    qapp.processEvents()


class _ShellBase:
    """A stand that REUSES the real shell methods instead of re-implementing them (a look-alike would prove nothing)."""

    from src.ui.shell.window import MainWindowShell as _Real

    _apply_saved_ui_scale = _Real._apply_saved_ui_scale
    _install_ui_scale_row = _Real._install_ui_scale_row
    _ui_scale_readout = _Real._ui_scale_readout
    _ui_scale_changed = _Real._ui_scale_changed

    def __init__(self, page=None, settings=None):
        self.settingsPage_page = page
        self.settings = settings


class _Shell(_ShellBase):
    pass


def _shell(page, **values):
    return _Shell(page=page, settings=_Settings(**values))


def test_the_row_is_a_free_slider_over_the_factor(page):
    tab = page.rve_settings_page
    slider = tab.ui_scale
    assert slider.objectName() == "ui_scale"
    # the sibling app's range, in hundredths, and it must agree with the clamp `UiScale` enforces.
    assert (slider.minimum(), slider.maximum()) == (int(round(MIN_FACTOR * 100)), int(round(MAX_FACTOR * 100)))
    assert (slider.minimum(), slider.maximum()) == (int(UI_SCALE_MIN * 100), int(UI_SCALE_MAX * 100))
    assert slider.singleStep() > 0, "a keyboard user needs a step"
    assert tab.uiScaleLabel.text() == "Interface Scale"
    # The readout is the factor, not the raw 50..250 step: this is what the sibling app's hint_formatter does.
    assert tab.uiScaleValue.objectName() == "uiScaleValue"


def test_the_row_shows_the_factor_in_force_and_writes_nothing(page):
    from src.ui.shell.window import MainWindowShell

    shell = _shell(page, ui_scale="1.25")
    UiScale.get_instance().set_factor(1.25)

    shell._install_ui_scale_row(shell)

    assert page.rve_settings_page.ui_scale.value() == 125
    assert page.rve_settings_page.uiScaleValue.text() == "1.25"
    assert shell.settings.written == [], "opening the window rewrote the setting"


def test_a_keyboard_step_moves_the_readout_and_waits_for_apply(page):
    """The row is the pending edit: the step moves the readout, and only the Apply effect changes the factor."""
    from src.ui.shell.window import MainWindowShell

    shell = _shell(page, ui_scale="1.00")
    shell._install_ui_scale_row(shell)

    page.rve_settings_page.ui_scale.setValue(125)          # what an arrow key / a page step does

    assert page.rve_settings_page.uiScaleValue.text() == "1.25", "the readout follows the step"
    assert UiScale.get_instance().factor() == pytest.approx(1.0, abs=1e-6), (
        "a row change resized the window before Apply")
    assert shell.settings.written == [], "a row change persisted the factor"

    shell._ui_scale_changed(shell)                  # the Apply effect

    assert UiScale.get_instance().factor() == pytest.approx(1.25)
    assert shell.settings.written == [], "the effect wrote the store"


def test_a_drag_moves_the_readout_and_applies_only_on_release(page, monkeypatch):
    """One relayout per slider step would stutter under the pointer: the sibling app applies at OK, RVE at release."""
    from src.ui.shell.window import MainWindowShell

    shell = _shell(page, ui_scale="1.00")
    shell._install_ui_scale_row(shell)
    slider = page.rve_settings_page.ui_scale
    monkeypatch.setattr(slider, "isSliderDown", lambda: True)

    slider.setValue(140)
    shell._ui_scale_changed(shell)

    assert page.rve_settings_page.uiScaleValue.text() == "1.40", "the readout follows the thumb while dragging"
    assert shell.settings.written == [], "a drag in flight must not persist or relayout the window"
    assert UiScale.get_instance().factor() == pytest.approx(1.0, abs=1e-6)


def test_a_stored_factor_is_applied_at_startup():
    from src.ui.shell.window import MainWindowShell

    shell = SimpleNamespace()
    window = SimpleNamespace(settings=_Settings(ui_scale="1.25"))

    assert _Shell()._apply_saved_ui_scale(window) == pytest.approx(1.25)
    assert UiScale.get_instance().factor() == pytest.approx(1.25)


@pytest.mark.parametrize("stored", [None, "", "abc", "10", "0.1", "2.51"])
def test_an_unusable_stored_factor_opens_at_the_design_size(stored):
    from src.ui.shell.window import MainWindowShell

    shell = SimpleNamespace()
    values = {} if stored is None else {"ui_scale": stored}
    window = SimpleNamespace(settings=_Settings(**values))

    assert _Shell()._apply_saved_ui_scale(window) == pytest.approx(1.0)
    assert UiScale.get_instance().factor() == pytest.approx(1.0)


def test_the_validator_is_a_free_factor_inside_the_clamp():
    assert validate_ui_scale("1.0") == "1.00"
    assert validate_ui_scale("1.234") == "1.23", "the readout has two decimals; the store follows it"
    assert validate_ui_scale("0.5") == "0.50"
    assert validate_ui_scale("2.5") == "2.50"
    assert validate_ui_scale("2.6") == DEFAULT_UI_SCALE
    assert validate_ui_scale("0.49") == DEFAULT_UI_SCALE


def test_the_reset_path_restores_the_row_and_the_factor(page):
    """"Reset Settings" writes the defaults and restores the controls with signals BLOCKED; this row is reached
    through the page object, so the reset states it here - and the factor has to be re-applied or the window stays
    scaled until a restart."""
    from src.ui.shell.window import MainWindowShell

    class _ShellWithReset(_ShellBase):
        reset_ui_scale = MainWindowShell.reset_ui_scale

    settings = _Settings(ui_scale="1.25")
    shell = _ShellWithReset(page=page, settings=settings)
    UiScale.get_instance().set_factor(1.25)
    shell._install_ui_scale_row(shell)

    settings.writeSetting("ui_scale", "1.00")       # what `writeDefaultSettings` does
    shell.reset_ui_scale(shell)

    assert page.rve_settings_page.ui_scale.value() == 100
    assert page.rve_settings_page.uiScaleValue.text() == "1.00"
    assert UiScale.get_instance().factor() == pytest.approx(1.0)
