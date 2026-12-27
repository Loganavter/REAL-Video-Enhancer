"""The interface face is a setting: one key, one selector, one apply path through the toolkit's `UiFont`.

`tests/window/test_window_typography.py` already proves the mechanism - `UiFont.set_family` reaches an already-built
`Text` and `Button`. This file pins the feature built on it: RVE Settings offers the families this machine can render
(the bundled face first) above the app's own default, the choice is persisted as `font_family`, a restart opens in it,
and a live switch repaints the built tree without rebuilding it.

The default (`font_family` empty) links to the bundled Fira Mono Medium face. The explicit System entry
(`SYSTEM_FONT_FAMILY`) clears the override and follows the application face `toolkit_theme.install` states; other
installed families are listed after those two entries.

Red before the change: `grep -n "font" src/ui/*.py` found no selector, no persisted key and no apply, so on the
pre-change tree `DEFAULT_FONT_FAMILY` does not import, `RveSettingsPage` has no `font_family` control, and `UiFont.family()`
never changes when the combo does. Every test below fails there for that reason (measured on the pre-change tree with
the same file: 10 failed; after: 10 passed).

All of it is offscreen and reads the resolved `QFontInfo` family - the requested string would have been green even
while Qt painted a fallback face (the trap `test_bundled_fonts.py` documents). Pixels are a leased-display proof.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

#: The body label the live switch is read from - a toolkit `Text` the shell builds on the General tab.
BODY_LABEL = "customModelImportLabel"

#: A shot at a face every desktop build carries; only used to pick a *resolvable* second family, never asserted.
FAMILY_PREFERENCES = ("DejaVu Sans", "Liberation Sans", "Noto Sans", "FreeSans")
#: The bundled face Default links to.
DEFAULT_FACE = "Fira Mono Medium"
#: Windows/Qt reports the bundled TTF's typographic family as the legacy alias while Linux/fontconfig reports
#: DEFAULT_FACE; both resolve to the one bundled face.
BUNDLED_FACE_ALIASES = ("Fira Mono",)


def _is_default_face(name: str) -> bool:
    """Whether a resolved QFontInfo family names the bundled Medium face (its alias included)."""
    return name == DEFAULT_FACE or name in BUNDLED_FACE_ALIASES


def _settings(tmp_path):
    """The app's settings owner over a temp file, exactly as the window's owner constructs it."""
    from src.core.settings_store import Settings

    return Settings(
        settings_file=str(tmp_path / "settings.txt"),
        default_output_folder=str(tmp_path / "Videos"),
    )


def _build(qapp, settings=None):
    """The real shell in a bare `QMainWindow`, offscreen, resources stubbed (the `test_window_geometry_persist` shape)."""
    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    if settings is not None:
        # The app sets this before `MainWindowShell.build`; the shell reads the face from the window's owner.
        window.settings = settings
    builder = MainWindowShell()
    builder.build(window)
    window.show()
    _settle(qapp)
    return builder, window


def _settle(qapp, turns: int = 8) -> None:
    for _ in range(turns):
        qapp.processEvents()


@pytest.fixture()
def font_state():
    """Leave the process-wide face where it was: the `UiFont` singleton outlives every test's window."""
    from sli_ui_toolkit.managers import UiFont

    from src.ui.text import i18n

    ui_font = UiFont.get_instance()
    language_before = i18n.current_language()
    yield ui_font
    from src.ui.text.typography import apply_font_family, available_families
    apply_font_family("", available_families())
    i18n.configure_i18n(language_before)


def _other_family(qapp, default: str) -> str:
    """An installed family Qt actually resolves, other than `default` - the live switch's target."""
    available = set(QFontDatabase.families())
    bundled = {default, *BUNDLED_FACE_ALIASES}
    candidates = [name for name in FAMILY_PREFERENCES if name in available and name not in bundled]
    candidates += [name for name in sorted(available) if name and name not in bundled and name not in candidates]
    for family in candidates:
        if QFontInfo(QFont(family)).family() == family:
            return family
    pytest.skip("this interpreter registers only one resolvable font family")


def _combo(builder):
    return builder.settingsPage_page.rve_settings_page.font_family


def _find_in_shell(window, cls, name: str):
    """Find a widget in the window tree OR in a stage card's parentless panel (DeckTile attaches on first open)."""
    from PySide6.QtWidgets import QWidget

    widget = window.findChild(cls, name)
    if widget is not None:
        return widget
    deck = window.findChild(QWidget, "pipelineDeck")
    for tile in (deck.tiles() if deck is not None else ()):
        panel = tile.panel()
        if panel is not None:
            widget = panel.findChild(cls, name)
            if widget is not None:
                return widget
    return None


def _body_label(window):
    from sli_ui_toolkit.widgets import Text

    label = _find_in_shell(window, Text, BODY_LABEL)
    assert label is not None, f"the shell did not build the {BODY_LABEL!r} label"
    return label


def _resolved_family(widget) -> str:
    """The family Qt actually resolves for the widget's font - what the user sees."""
    return QFontInfo(widget.font()).family()


def _application_family() -> str:
    """The face name the application font carries - what "no family chosen" means to `UiFont`."""
    return QApplication.instance().font().family()


def _resolved_application_family() -> str:
    """The family Qt actually resolves for the application font ("Sans Serif" is an alias, not a face name)."""
    return QFontInfo(QApplication.instance().font()).family()


# --- the validator is the store's, and it refuses instead of crashing ---------------------------------------------


def test_the_default_links_to_the_bundled_medium_face(qapp, font_state):
    """An absent value is Default: it applies the bundled Fira Mono Medium face, not the system face."""
    from src.core.settings_store import DEFAULT_FONT_FAMILY, validate_font_family
    from src.ui.text.typography import apply_font_family, available_families

    assert DEFAULT_FONT_FAMILY == ""
    for absent in (None, "", "   "):
        assert validate_font_family(absent) == DEFAULT_FONT_FAMILY
    assert apply_font_family("", available_families()) == ""
    assert _is_default_face(font_state.family())


def test_an_installed_family_is_kept():
    from src.core.settings_store import validate_font_family

    assert validate_font_family("DejaVu Sans", ("DejaVu Sans", DEFAULT_FACE)) == "DejaVu Sans"


def test_an_unknown_family_is_refused_and_named(monkeypatch):
    """The refusal is a log line naming the value: a settings file from another machine must not silently choose."""
    from src.core import settings_store

    messages: list[str] = []
    monkeypatch.setattr(settings_store, "log", messages.append)

    got = settings_store.validate_font_family("No Such Face 12345", (DEFAULT_FACE,))
    assert got == settings_store.DEFAULT_FONT_FAMILY
    assert any("No Such Face 12345" in message for message in messages), messages


def test_the_key_round_trips_through_the_settings_file(tmp_path):
    from src.core.settings_store import DEFAULT_FONT_FAMILY, Settings

    settings = _settings(tmp_path)
    assert settings.settings["font_family"] == DEFAULT_FONT_FAMILY
    assert "font_family,\n" in (tmp_path / "settings.txt").read_text(encoding="utf-8")

    reread = Settings(
        settings_file=str(tmp_path / "settings.txt"),
        default_output_folder=str(tmp_path / "Videos"),
    )
    assert reread.settings["font_family"] == DEFAULT_FONT_FAMILY


# --- the restart path: a saved value is applied at build -----------------------------------------------------------


def test_the_window_opens_in_the_saved_family(qapp, tmp_path, font_state):
    """The row is restored from `settings.txt` and the built labels are painted in it."""
    family = _other_family(qapp, DEFAULT_FACE)
    settings = _settings(tmp_path)
    settings.writeSetting("font_family", family)

    builder, window = _build(qapp, settings)
    try:
        assert font_state.family() == family, "the builder did not apply the saved family through UiFont"
        assert _combo(builder).currentData() == family, "the selector does not show the family in force"
        assert _resolved_family(_body_label(window)) == family, "a built label is not painted in the saved face"
    finally:
        window.close()


def test_a_window_without_settings_opens_in_the_default_face(qapp, font_state):
    """A bare `QMainWindow` (tests, live harness) has no store; that is the first launch, not a missing face."""
    builder, window = _build(qapp, None)
    try:
        assert _is_default_face(font_state.family())
        assert _combo(builder).currentData() == ""
        assert _is_default_face(_resolved_family(_body_label(window)))
    finally:
        window.close()


def test_a_garbled_stored_family_falls_back_to_the_default(qapp, tmp_path, font_state, monkeypatch):
    """A settings file from another machine cannot ask Qt for a face nobody has - and the log names the refusal."""
    from src.core import settings_store

    messages: list[str] = []
    monkeypatch.setattr(settings_store, "log", messages.append)

    settings = _settings(tmp_path)
    settings.writeSetting("font_family", "No Such Face 12345")

    builder, window = _build(qapp, settings)
    try:
        assert _is_default_face(font_state.family())
        assert _combo(builder).currentData() == ""
        assert any("No Such Face 12345" in message for message in messages), messages
    finally:
        window.close()


# --- the live path: the selector repaints the built tree, no rebuild ----------------------------------------------


def test_the_selector_lists_default_system_and_the_machines_families(qapp, tmp_path, font_state):
    """Default (bundled Medium), System, then the other installed families - the bundled face is not repeated."""
    from src.core.settings_store import SYSTEM_FONT_FAMILY
    from src.ui.text.typography import available_families

    builder, window = _build(qapp, _settings(tmp_path))
    try:
        combo = _combo(builder)
        listed = [combo.itemData(index) for index in range(combo.count())]
        other_families = [f for f in available_families() if not _is_default_face(f)]
        assert listed[0] == "", "the first entry is Default"
        assert listed[1] == SYSTEM_FONT_FAMILY, "the second entry is System"
        assert listed[2:] == other_families, (
            "the row does not offer exactly the non-bundled families after Default and System")
        assert combo.currentData() == ""
        assert DEFAULT_FACE not in listed[2:] and not any(name in BUNDLED_FACE_ALIASES for name in listed[2:]), (
            "Default already links to the bundled face")
        if other_families:
            assert len(listed) > 3
        else:
            assert len(listed) == 2, (
                "no second family is reported, so the selector offers only Default and System")
    finally:
        window.close()


def test_a_row_choice_is_pending_and_the_apply_effect_repaints_the_built_tree(qapp, tmp_path, font_state):
    """The combo is the pending edit; only the Apply effect (`_font_family_chosen`) reaches `UiFont`.

    The page objects and the label must be the SAME objects afterwards: this is `UiFont.set_family` repainting the
    tree, not a rebuild. The effect writes nothing - the settings tab's harvest stores the value.
    """
    from sli_ui_toolkit.widgets import Text
    from src.core.settings_store import DEFAULT_FONT_FAMILY

    settings = _settings(tmp_path)
    builder, window = _build(qapp, settings)
    try:
        combo = _combo(builder)
        page_root = builder.settingsPage
        page = builder.settingsPage_page
        tab = builder.settingsPage_page.rve_settings_page
        label = _body_label(window)
        assert _is_default_face(_resolved_family(label))

        family = _other_family(qapp, DEFAULT_FACE)
        combo.setCurrentIndex(combo.findData(family))
        _settle(qapp)

        assert _is_default_face(font_state.family()), "a row change applied the face before Apply"
        assert _is_default_face(_resolved_family(label))
        assert settings.settings["font_family"] == DEFAULT_FONT_FAMILY, "a row change persisted the face"
        assert "font_family,\n" in (tmp_path / "settings.txt").read_text(encoding="utf-8")

        builder._font_family_chosen(window)   # the Apply effect
        _settle(qapp)

        assert font_state.family() == family, "the effect did not reach UiFont"
        assert _resolved_family(label) == family, "an already-built label kept the old face"
        assert _body_label(window) is label, "the label was rebuilt instead of repainted"
        assert builder.settingsPage is page_root
        assert builder.settingsPage_page is page
        assert builder.settingsPage_page.rve_settings_page is tab
        assert _combo(builder) is combo
        assert settings.settings["font_family"] == DEFAULT_FONT_FAMILY, "the effect wrote the store"
    finally:
        window.close()


def test_choosing_the_default_again_returns_to_the_bundled_face(qapp, tmp_path, font_state):
    """The first entry is a real choice too: it applies the bundled Fira Mono Medium face."""
    settings = _settings(tmp_path)
    family = _other_family(qapp, DEFAULT_FACE)
    settings.writeSetting("font_family", family)

    builder, window = _build(qapp, settings)
    try:
        combo = _combo(builder)
        label = _body_label(window)
        assert font_state.family() == family
        assert _resolved_family(label) == family

        combo.setCurrentIndex(combo.findData(""))
        _settle(qapp)
        assert font_state.family() == family, "a row change applied the face before Apply"

        builder._font_family_chosen(window)   # the Apply effect
        _settle(qapp)

        assert _is_default_face(font_state.family()), "the default entry did not return to the bundled face"
        assert _is_default_face(_resolved_family(label)), "the built label kept the old face"
        assert settings.settings["font_family"] == family, "the effect wrote the store"
    finally:
        window.close()


def test_choosing_system_follows_the_application_face(qapp, tmp_path, font_state):
    """The System entry clears the UiFont override and follows QApplication.font()."""
    from src.core.settings_store import SYSTEM_FONT_FAMILY

    builder, window = _build(qapp, _settings(tmp_path))
    try:
        combo = _combo(builder)
        label = _body_label(window)
        assert _is_default_face(_resolved_family(label))

        combo.setCurrentIndex(combo.findData(SYSTEM_FONT_FAMILY))
        _settle(qapp)
        builder._font_family_chosen(window)
        _settle(qapp)

        assert font_state.family() == _application_family()
        assert _resolved_family(label) == _resolved_application_family()
    finally:
        window.close()
