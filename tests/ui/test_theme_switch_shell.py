"""The shell's own surfaces follow a live theme switch - and the border sweep runs once per switch, not per polish.

`ThemeManager.set_theme` swaps the application palette and emits `theme_changed`; it does NOT restate a palette a host
copied for itself (`_reference/THEME_SWITCH_REPORT.md` §0, §2 item 1). The shell states its own surfaces in one writer:
the window backdrop `MainWindow.paintEvent` fills, the page-stack gutter, and (since 2026-12-09) the ONE rounded
`surface.page` plate under the stack that all four nav pages share. A widget-level `setPalette()` wins over the
application one, so before this pin a dark band framed a paper page after dark->light until restart (report rank 1).
This file builds the REAL shell and drives the real signal twice each way, asserting the resolved palettes AND the
painted bands, because a palette that agrees while the painter uses a frozen colour would pass a palette-only pin.

Two more host duties of the same pass are pinned here:

* **rank 9** - `ThemeManager` rebuilds the application palette with `q_palette.setColor(role, colour)`, an overload that
  writes EVERY colour group, so the `Disabled` group a theme ships is gone after the first apply and an "off" control
  reads as on. The host restates it after every switch, on the application palette and on the two the shell owns.
* **rank 8** - the light look's control hairline is applied by an app-wide sweep (`_SurfaceBorderFilter.apply_all`), and
  a widget's own `QEvent.Polish` used to redo the per-widget work for anything repolished. The sweep must run exactly
  once per theme change; a polish only fills in a control built after it.

Everything is offscreen. The live window walk (the user's screen, the compositor) is the supervisor's instrument, not
this file's - `LIVE-PROOF WANTED:` lines are in `DONE.md`.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtCore import QEvent, QPoint  # noqa: E402
from PySide6.QtGui import QColor, QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The size every shell pin measures at (`test_page_geometry_pins.py`).
WINDOW_SIZE = (1163, 900)

#: The band the deleted window sheet used to paint (`QStackedWidget{padding:5px 10px}`): a point inside the stack's
#: own contents margin is painted by the stack's `autoFillBackground` fill, i.e. by the surface this file is about.
GUTTER_POINT = QPoint(2, 2)

#: A point at the window's own corner - the backdrop `MainWindow.paintEvent` fills.
CORNER_POINT = QPoint(1, 1)

#: Two full round trips: the user's switch is not one-way, and a hook that only works on the first flip is the bug.
THEME_SEQUENCE = ("light", "dark", "light", "dark")

#: The dimmed roles whose ink a user reads; the plates are checked through the same helper.
DISABLED_INK_ROLES = ("Text", "WindowText", "ButtonText")


def _settle(app: QApplication, rounds: int = 4) -> None:
    for _ in range(rounds):
        app.processEvents()


@pytest.fixture
def shell():
    """The real window, built with `dark` in force; the look in force is restored afterwards.

    The theme manager is a process-wide singleton: a test that leaves the paper look in force changes every later
    file's pixels (and the border filter's `light` branch), so the previous look is put back in teardown.
    """
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.managers import UiScale

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    app = QApplication.instance() or QApplication([])
    manager = ThemeManager.get_instance()
    previous = manager.get_current_theme()
    toolkit_boot.ensure()
    i18n.configure_i18n("en")
    UiScale.get_instance().set_factor(1.0)
    toolkit_theme.install(app, "dark")
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(*WINDOW_SIZE)
    window.show()
    _settle(app, 8)
    yield app, window, shell
    manager.set_theme(previous, app, await_ripples=False)
    window.close()


def _backdrop_token() -> QColor:
    """The colour the theme in force says the WINDOW BODY is - never a literal this file could freeze.

    The shell frames the pages with `dialog.background` (the original's `#centralwidget`, #1f232a in the dark look),
    not with `surface.page`: the pages are `#16191d` and the window edge one step lighter, which is what the user's
    2.4.x screenshot shows (2026-12-09).
    """
    from src.ui.theme import toolkit_theme

    colour = toolkit_theme.token_color("dialog.background") or toolkit_theme.token_color("surface.page")
    assert colour is not None, "the installed palette has neither `dialog.background` nor `surface.page`"
    return colour


def _switch(app: QApplication, theme: str) -> None:
    from sli_ui_toolkit.theme import ThemeManager

    ThemeManager.get_instance().set_theme(theme, app, await_ripples=False)
    _settle(app)


def _grab_colour(window: QMainWindow, widget, point_in_widget: QPoint) -> str:
    """The painted pixel at a point of `widget`, offscreen - the band/corner as the painter leaves it."""
    target = widget.mapTo(window, point_in_widget)
    image = window.grab().toImage()
    x = min(max(target.x(), 0), image.width() - 1)
    y = min(max(target.y(), 0), image.height() - 1)
    return image.pixelColor(x, y).name()


def test_the_gutter_and_the_backdrop_follow_a_live_switch_without_a_resize(shell):
    """Two full round trips, asserted on the resolved palette AND on the painted band."""
    app, window, shell_obj = shell
    stack = shell_obj.stackedWidget
    plate = shell_obj.page_plate
    sizes = (window.size(), stack.size(), plate.size())
    tokens: dict[str, str] = {}

    for theme in THEME_SEQUENCE:
        _switch(app, theme)
        from sli_ui_toolkit.theme import ThemeManager

        from src.ui.theme import toolkit_theme

        assert ThemeManager.get_instance().get_current_theme() == theme
        token = _backdrop_token()
        tokens[theme] = token.name()
        for name, palette in (("window backdrop", window.palette()), ("page gutter", stack.palette())):
            actual = palette.color(QPalette.ColorRole.Window).name()
            assert actual == token.name(), (
                f"after switching to {theme!r} the {name} palette is {actual}, but the window body is "
                f"{token.name()} - the previous look's palette copy outlived the switch")
        assert window._backdrop_colour.name() == token.name(), (  # noqa: SLF001 - the value paintEvent fills with
            "MainWindow.paintEvent would fill the window with the previous theme's colour")
        assert (window.size(), stack.size(), plate.size()) == sizes, (
            "a surface was restated by a resize (or the switch changed the geometry), not by the theme hook")
        # The pixels, not only the palette: the stack's own inset band and the window corner both show the body.
        assert _grab_colour(window, stack, GUTTER_POINT) == token.name(), (
            f"the gutter band painted the old theme after switching to {theme!r}")
        assert _grab_colour(window, window, CORNER_POINT) == token.name(), (
            f"the window corner painted the old theme after switching to {theme!r}")
        # The shared page plate is the third shell surface: its inside follows `surface.page` and its rounded
        # corner still reveals the body, on every flip.
        page_colour = toolkit_theme.token_color("surface.page").name().lower()
        assert plate.background_token() == "surface.page", "the page plate lost its token on a switch"
        assert _grab_colour(window, plate, QPoint(20, 20)) == page_colour, (
            f"the page plate painted the previous look's page inside after switching to {theme!r}")
        assert _grab_colour(window, plate, QPoint(0, 0)) == token.name(), (
            f"the page plate's corner stopped showing the body after switching to {theme!r}")

    assert tokens["light"] != tokens["dark"], "the two looks resolve `surface.page` to one colour - nothing to pin"


def test_the_disabled_palette_group_follows_the_switch(shell):
    """Rank 9: an "off" control must read as off in both looks, on every palette the shell owns."""
    app, window, shell_obj = shell
    stack = shell_obj.stackedWidget
    page = stack.currentWidget()
    # A label parented to the window resolves its palette through the shell's palettes - the ink a disabled control
    # actually gets, not just the dictionary this file also reads.
    probe_label = QLabel("disabled probe", window)

    for theme in THEME_SEQUENCE:
        _switch(app, theme)
        from src.ui.theme import toolkit_theme

        expected = toolkit_theme.disabled_roles(theme)
        palettes = {
            "application": app.palette(),
            "window": window.palette(),
            "page gutter": stack.palette(),
            "a widget under the shell": page.palette(),
            "a label parented to the window": probe_label.palette(),
        }
        for owner, palette in palettes.items():
            for role in DISABLED_INK_ROLES:
                actual = palette.color(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role)).name()
                assert actual == QColor(expected[role]).name(), (
                    f"{owner}: disabled {role} is {actual} in the {theme!r} look, expected {expected[role]} - "
                    "the toolkit's setColor(role, colour) rewrote the Disabled group with the enabled ink")
        enabled_ink = app.palette().color(QPalette.ColorRole.Text).name()
        disabled_ink = app.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text).name()
        assert enabled_ink != disabled_ink, f"in the {theme!r} look disabled text is full-strength ink"

    assert (QColor(toolkit_theme.disabled_roles("light")["Text"]).name()
            != QColor(toolkit_theme.disabled_roles("dark")["Text"]).name()), (
        "both looks state the same disabled ink - the group cannot be following the theme")


def test_the_border_sweep_runs_once_per_switch_and_never_for_a_polish(shell):
    """Rank 8: the sweep is the theme change's work; a repolish must not redo it (or reapply a stamped button)."""
    app, window, shell_obj = shell
    from sli_ui_toolkit.widgets import Button

    from src.ui.theme import toolkit_theme

    filter_ = getattr(app, "_rve_border_filter", None)  # noqa: SLF001 - the one app-wide filter `install` owns
    assert filter_ is not None, "toolkit_theme.install() no longer installs the border filter"

    applied: list = []
    original = filter_.apply

    def counting(widget):
        applied.append(widget)
        return original(widget)

    filter_.apply = counting  # type: ignore[method-assign] - a Python-level spy on the instance
    try:
        sweep_before = getattr(filter_, "_sweep", 0)
        _switch(app, "light")
        assert applied, "the sweep did not reach any button - the light hairline is not restated"
        button = next(b for b in shell_obj.stackedWidget.findChildren(Button))

        applied.clear()
        for target in (button, window, shell_obj.stackedWidget, shell_obj.stackedWidget.currentWidget()):
            app.sendEvent(target, QEvent(QEvent.Type.Polish))
        assert applied == [], (
            "an unrelated QEvent.Polish re-ran the border work for widgets the sweep had already stated")

        assert filter_._sweep == sweep_before + 1, (  # noqa: SLF001 - the stamp every Button is compared against
            "the theme change must sweep the tree exactly once, and a polish must not re-run it")
        assert button.property(filter_.STAMP_PROPERTY) == filter_._sweep, (
            "a Button the sweep visited is not stamped - the polish path cannot tell it is already stated")

        # The polish branch still has one job: a control built AFTER the sweep was never visited by it.
        late = Button(parent=shell_obj.stackedWidget.currentWidget(), variant="surface", size=(40, 24), text="late")
        late.show()
        _settle(app)
        assert applied == [late], "a button built after the sweep was not picked up by its own polish"
        hairline = toolkit_theme.token_color("button.dialog.default.border")
        assert hairline is not None
        assert late.borderColor() is not None and late.borderColor().name() == hairline.name(), (
            "a button built after the sweep did not get the light look's hairline")
    finally:
        filter_.apply = original


# ---------------------------------------------------------------------------------------------------------------
# Declarative theme data contract (`src/ui/theme/themes.json` + `theme_data.py`)
# ---------------------------------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
THEMES_JSON = REPO_ROOT / "src" / "ui" / "theme" / "themes.json"
THEME_NAMES = ("dark", "light")
DISABLED_ROLE_NAMES = ("Base", "Text", "Button", "ButtonText", "Window", "WindowText")
HEX_COLOUR = re.compile(r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")

# Targeted probes only: a token read is a direct string literal passed to one of the toolkit palette getters or a
# surface/text token keyword. Variable/constant token names (e.g. `get_color(CONSTANT_TOKEN)`) are runtime-resolved
# and not matched here; `None` and empty literals are intentional unthemed surfaces and are skipped. The facade module
# itself is excluded because it owns the palette builder, not a consumer probe.
_TOKEN_CALL = re.compile(
    r"\b(?:get_color|try_get_color|resolve_theme_color|token_color)\("
    r"\s*(?P<quote>['\"])(?P<token>[^'\"]*)(?P=quote)"
)
_TOKEN_KEYWORD = re.compile(
    r"\b(?:color_token|background_token|border_token)\s*=\s*"
    r"(?P<quote>['\"])(?P<token>[^'\"]*)(?P=quote)"
)


def _load_themes_json():
    def _no_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise AssertionError(f"duplicate JSON key in themes.json: {key!r}")
            result[key] = value
        return result

    return json.loads(THEMES_JSON.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)


def _clone_base_document():
    return json.loads(json.dumps(_load_themes_json()))


def _literal_source_tokens():
    from src.ui.theme import toolkit_theme  # noqa: F401 - ensure the theme package resolves

    facade = (REPO_ROOT / "src" / "ui" / "theme" / "toolkit_theme.py").resolve()
    found: dict[str, list[str]] = {}
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        if path.resolve() == facade:
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in (_TOKEN_CALL, _TOKEN_KEYWORD):
            for match in pattern.finditer(text):
                token = match.group("token")
                if not token:
                    continue
                line = text.count("\n", 0, match.start()) + 1
                found.setdefault(token, []).append(
                    f"{path.relative_to(REPO_ROOT).as_posix()}:{line}"
                )
    return found


def test_themes_json_parses_without_duplicates_and_covers_both_palettes():
    """The shipped file is strict JSON, has both looks, equal key sets and complete disabled role maps."""
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT

    data = _load_themes_json()
    assert data["schema"] == 1
    themes = data["themes"]
    assert set(themes) == set(THEME_NAMES)

    dark_tokens = themes["dark"]["tokens"]
    light_tokens = themes["light"]["tokens"]
    assert set(dark_tokens) == set(light_tokens), "dark/light token key sets must be identical"
    assert set(FLUENT_DARK) <= set(dark_tokens), "dark theme is missing shipped FLUENT_DARK keys"
    assert set(FLUENT_LIGHT) <= set(light_tokens), "light theme is missing shipped FLUENT_LIGHT keys"

    for name in THEME_NAMES:
        theme = themes[name]
        assert set(theme) == {"tokens", "disabled_roles"}
        assert theme["tokens"], f"{name} tokens are empty"
        for token, value in theme["tokens"].items():
            assert isinstance(token, str) and token
            assert isinstance(value, str) and HEX_COLOUR.fullmatch(value), (
                f"{name}.tokens[{token!r}] is not a hex colour: {value!r}")
        roles = theme["disabled_roles"]
        assert set(roles) == set(DISABLED_ROLE_NAMES), f"{name} disabled roles are incomplete"
        for role, value in roles.items():
            assert isinstance(value, str) and HEX_COLOUR.fullmatch(value), (
                f"{name}.disabled_roles[{role!r}] is not a hex colour: {value!r}")


def test_every_literal_source_token_exists_in_both_theme_palettes():
    """Every literal consumer token probe in ``src/**/*.py`` is present in both themes' token maps.

    Scanned shapes: direct string literals passed to ``get_color``/``try_get_color``/``resolve_theme_color``/
    ``token_color`` calls and ``color_token=``/``background_token=``/
    ``border_token=`` keywords. Excluded: the theme facade module itself (it builds the palette rather than consuming
    it), ``None``/empty literals (intentional unthemed surfaces), and non-literal token names (variable/constant
    lookups are resolved at runtime by the toolkit). Targeted regexes avoid false positives from prose.
    """
    themes = _load_themes_json()["themes"]
    dark_keys = set(themes["dark"]["tokens"])
    light_keys = set(themes["light"]["tokens"])
    found = _literal_source_tokens()

    # Guard the scanner itself: a regex that stops matching would otherwise make the subset check vacuous.
    assert "dialog.background" in found, "literal token scanner missed a known shell token probe"
    assert "label.text.muted" in found, "literal token scanner missed a known widget token probe"

    missing = {
        token: locations
        for token, locations in sorted(found.items())
        if token not in dark_keys or token not in light_keys
    }
    assert not missing, f"source token probes missing from themes.json dark/light palettes: {missing}"


@pytest.mark.parametrize(
    "kind,match",
    [
        ("duplicate_keys", "duplicate JSON key"),
        ("missing_theme", "missing theme"),
        ("key_mismatch", "token keys differ"),
        ("empty_colour", "empty colour"),
        ("non_hex_colour", "invalid hex colour"),
        ("non_string_colour", "must be a string"),
        ("unknown_palette_role", "unknown QPalette role token"),
        ("missing_disabled_role", "missing disabled role"),
        ("extra_disabled_role", "unexpected disabled role"),
        ("bad_schema", "unsupported schema"),
        ("unknown_theme", "unknown theme name"),
    ],
)
def test_theme_data_loader_rejects_invalid_documents(tmp_path, kind, match):
    """The loader fails loudly for duplicate keys, missing pieces, bad colours and unknown roles."""
    from src.ui.theme import theme_data

    path = tmp_path / "themes.json"
    if kind == "duplicate_keys":
        path.write_text('{"schema": 1, "schema": 2, "themes": {}}', encoding="utf-8")
    else:
        document = _clone_base_document()
        if kind == "missing_theme":
            del document["themes"]["light"]
        elif kind == "key_mismatch":
            del document["themes"]["dark"]["tokens"]["accent"]
        elif kind == "empty_colour":
            document["themes"]["dark"]["tokens"]["accent"] = ""
        elif kind == "non_hex_colour":
            document["themes"]["dark"]["tokens"]["accent"] = "not-a-colour"
        elif kind == "non_string_colour":
            document["themes"]["dark"]["tokens"]["accent"] = 42
        elif kind == "unknown_palette_role":
            document["themes"]["dark"]["tokens"]["BogusRole"] = "#ffffff"
            document["themes"]["light"]["tokens"]["BogusRole"] = "#ffffff"
        elif kind == "missing_disabled_role":
            del document["themes"]["dark"]["disabled_roles"]["Window"]
        elif kind == "extra_disabled_role":
            document["themes"]["dark"]["disabled_roles"]["Light"] = "#ffffff"
        elif kind == "bad_schema":
            document["schema"] = 2
        elif kind == "unknown_theme":
            document["themes"]["auto"] = document["themes"]["light"]
        else:  # pragma: no cover - parametrization guard
            raise AssertionError(kind)
        path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        theme_data.load_theme_data(path)


def test_facade_palettes_roles_and_fallback_match_theme_data(monkeypatch):
    """``palette()``, ``qt_palette()`` and ``disabled_roles()`` come straight from the JSON; unknown tokens raise."""
    from src.ui.theme import theme_data, toolkit_theme

    data = _load_themes_json()["themes"]
    assert toolkit_theme.TOKENS == data["dark"]["tokens"]
    assert toolkit_theme.TOKENS_LIGHT == data["light"]["tokens"]
    assert theme_data.TOKEN_MAPS == {name: data[name]["tokens"] for name in THEME_NAMES}
    assert theme_data.DISABLED_ROLE_MAPS == {
        name: data[name]["disabled_roles"] for name in THEME_NAMES}

    for name in THEME_NAMES:
        resolved = toolkit_theme.palette(name)
        tokens = data[name]["tokens"]
        assert set(resolved) == set(tokens)
        for token, hex_value in tokens.items():
            assert resolved[token].name(QColor.NameFormat.HexArgb).lower() == (
                QColor(hex_value).name(QColor.NameFormat.HexArgb).lower()
            ), f"{name} token {token!r} differs from themes.json"
        assert toolkit_theme.disabled_roles(name) == data[name]["disabled_roles"]

    # Unknown theme still falls back to the default dark look.
    assert set(toolkit_theme.palette("does-not-exist")) == set(toolkit_theme.palette("dark"))
    assert toolkit_theme.disabled_roles("does-not-exist") == toolkit_theme.disabled_roles("dark")
    assert toolkit_theme.picture_surface_colour("dark") == toolkit_theme.PICTURE_MATTE
    assert toolkit_theme.picture_surface_colour("light") == data["light"]["tokens"]["dialog.background"]

    QApplication.instance() or QApplication([])
    fallback = toolkit_theme.qt_palette()
    dark_tokens = data["dark"]["tokens"]
    for role_name, token in theme_data.QT_PALETTE_ROLE_TOKENS:
        actual = fallback.color(getattr(QPalette.ColorRole, role_name))
        assert actual.name(QColor.NameFormat.HexArgb).lower() == (
            QColor(dark_tokens[token]).name(QColor.NameFormat.HexArgb).lower()
        ), f"qt_palette() enabled role {role_name} does not match dark token {token!r}"
    for role_name, hex_value in data["dark"]["disabled_roles"].items():
        actual = fallback.color(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role_name))
        assert actual.name(QColor.NameFormat.HexArgb).lower() == (
            QColor(hex_value).name(QColor.NameFormat.HexArgb).lower()
        ), f"qt_palette() disabled role {role_name} does not match themes.json"

    # A token outside the shipped toolkit palette is refused, never silently skipped.
    monkeypatch.setitem(toolkit_theme.TOKENS, "not.a.toolkit.token", "#123456")
    with pytest.raises(ValueError, match="not in the toolkit palette"):
        toolkit_theme.palette("dark")
    monkeypatch.setitem(toolkit_theme.TOKENS_LIGHT, "not.a.toolkit.token", "#123456")
    with pytest.raises(ValueError, match="not in the toolkit palette"):
        toolkit_theme.palette("light")
