"""Load and validate RVE's declarative theme data from ``themes.json``.

The JSON file is the single source of truth for the two looks this app ships. Its schema is versioned::

    {"schema": 1,
     "themes": {"dark": {"tokens": {...}, "disabled_roles": {...}},
                "light": {"tokens": {...}, "disabled_roles": {...}}}}

Each theme's ``tokens`` map is the COMPLETE effective palette (every key of the shipped toolkit palette,
including the QPalette role names such as ``Window``/``Text``/``Base``), with RVE's values already applied.
Both themes therefore have identical key sets and runtime code never relies on a toolkit fallback for a
colour RVE chose. ``disabled_roles`` is the dimmed ``QPalette`` group the host restates after each theme
apply. Keeping the values in data (instead of hand-written row tables in ``toolkit_theme``) makes a token
read, a loader check and a packaging check one contract.

This module owns loading and validation only; it does not import the toolkit palettes or install anything
on a Qt application. The compatibility facade and Qt palette construction live in ``toolkit_theme``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

#: Schema version understood by this loader.
SCHEMA_VERSION = 1

#: The looks the app ships, in the order the facade registers them.
THEME_NAMES: tuple[str, ...] = ("dark", "light")

#: The look used when no valid choice is given (also the theme-off fallback palette's look).
DEFAULT_THEME: str = "dark"

#: Tokens RVE owns itself - present in ``themes.json`` but NOT required from the toolkit's shipped palettes.
#: ``deck.plate`` moved here with the tile deck package: the deck is product UI, so RVE's data supplies its
#: colour even after the toolkit drops the token (W2b). ``toolkit_theme.palette()`` accepts these from the
#: overlay without demanding a toolkit base entry.
RVE_OWNED_TOKENS: tuple[str, ...] = ("deck.plate",)

#: The data file sits next to this module so the frozen bundle resolves it via ``__file__``.
DEFAULT_THEMES_PATH = Path(__file__).with_name("themes.json")

#: Dimmed QPalette roles every theme must state in full (no partial group).
REQUIRED_DISABLED_ROLES: tuple[str, ...] = (
    "Base",
    "Text",
    "Button",
    "ButtonText",
    "Window",
    "WindowText",
)

#: QPalette role -> toolkit token for the theme-off fallback palette (``qt_palette()``).
#: ``Link`` is the one role whose toolkit token has a different spelling (``link``).
QT_PALETTE_ROLE_TOKENS: tuple[tuple[str, str], ...] = (
    ("Window", "Window"),
    ("WindowText", "WindowText"),
    ("Base", "Base"),
    ("AlternateBase", "AlternateBase"),
    ("ToolTipBase", "ToolTipBase"),
    ("ToolTipText", "ToolTipText"),
    ("Text", "Text"),
    ("Button", "Button"),
    ("ButtonText", "ButtonText"),
    ("BrightText", "BrightText"),
    ("Link", "link"),
    ("Highlight", "Highlight"),
    ("HighlightedText", "HighlightedText"),
)

#: A colour is ``#rrggbb`` (opaque) or Qt's ``#aarrggbb`` (with alpha).
_HEX_COLOUR = re.compile(r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


class ThemeDataError(ValueError):
    """Invalid theme data; a ``ValueError`` so callers can treat every rejection alike."""


def _no_duplicate_keys(pairs, source_name: str = "themes.json"):
    """``object_pairs_hook``: reject a key repeated inside any JSON object."""
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ThemeDataError(f"duplicate JSON key {key!r} in {source_name}")
        result[key] = value
    return result


def _palette_role_names() -> frozenset[str] | None:
    """Known ``QPalette.ColorRole`` names, or ``None`` when Qt cannot be imported."""
    try:
        from PySide6.QtGui import QPalette
    except Exception:
        return None
    return frozenset(
        role.name for role in QPalette.ColorRole if role.name and role.name != "NColorRoles"
    )


def _validate_colour(value, where: str) -> str:
    if not isinstance(value, str):
        raise ThemeDataError(f"{where}: colour must be a string, got {type(value).__name__}")
    if not value:
        raise ThemeDataError(f"{where}: empty colour value")
    if not _HEX_COLOUR.fullmatch(value):
        raise ThemeDataError(f"{where}: invalid hex colour {value!r} (expected #rrggbb or #aarrggbb)")
    return value


def _validate_tokens(raw, theme: str, role_names: frozenset[str] | None) -> dict[str, str]:
    where = f"themes.{theme}.tokens"
    if not isinstance(raw, dict):
        raise ThemeDataError(f"{where}: must be an object")
    if not raw:
        raise ThemeDataError(f"{where}: must not be empty")
    tokens: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ThemeDataError(f"{where}: token key must be a non-empty string")
        if key[0].isupper() and role_names is not None and key not in role_names:
            raise ThemeDataError(f"{where}: unknown QPalette role token {key!r}")
        tokens[key] = _validate_colour(value, f"{where}.{key}")
    return tokens


def _validate_disabled_roles(raw, theme: str, role_names: frozenset[str] | None) -> dict[str, str]:
    where = f"themes.{theme}.disabled_roles"
    if not isinstance(raw, dict):
        raise ThemeDataError(f"{where}: must be an object")
    required = set(REQUIRED_DISABLED_ROLES)
    actual = set(raw)
    missing = sorted(required - actual)
    extra = sorted(actual - required)
    if missing:
        raise ThemeDataError(f"{where}: missing disabled role(s): {missing}")
    if extra:
        raise ThemeDataError(f"{where}: unexpected disabled role(s): {extra}")
    roles: dict[str, str] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name:
            raise ThemeDataError(f"{where}: role name must be a non-empty string")
        if role_names is not None and name not in role_names:
            raise ThemeDataError(f"{where}: unknown QPalette role {name!r}")
        roles[name] = _validate_colour(value, f"{where}.{name}")
    return roles


def validate_theme_data(data) -> dict:
    """Validate a parsed ``themes.json`` document and return a normalized copy."""
    if not isinstance(data, dict):
        raise ThemeDataError("themes.json root must be an object")
    expected_top = {"schema", "themes"}
    if set(data) != expected_top:
        raise ThemeDataError(
            f"themes.json root keys must be {sorted(expected_top)}, got {sorted(data)}"
        )
    schema = data["schema"]
    if isinstance(schema, bool) or not isinstance(schema, int) or schema != SCHEMA_VERSION:
        raise ThemeDataError(f"unsupported schema {schema!r} (expected {SCHEMA_VERSION})")

    raw_themes = data["themes"]
    if not isinstance(raw_themes, dict):
        raise ThemeDataError("themes must be an object")
    expected_themes = set(THEME_NAMES)
    actual_themes = set(raw_themes)
    missing_themes = sorted(expected_themes - actual_themes)
    extra_themes = sorted(actual_themes - expected_themes)
    if missing_themes:
        raise ThemeDataError(f"missing theme(s): {missing_themes}")
    if extra_themes:
        raise ThemeDataError(f"unknown theme name(s): {extra_themes}")

    role_names = _palette_role_names()
    if role_names is not None:
        for role, token in QT_PALETTE_ROLE_TOKENS:
            if role not in role_names:
                raise ThemeDataError(f"QT_PALETTE_ROLE_TOKENS names unknown QPalette role {role!r}")

    normalized_themes: dict[str, dict] = {}
    for theme in THEME_NAMES:
        raw_theme = raw_themes[theme]
        if not isinstance(raw_theme, dict):
            raise ThemeDataError(f"themes.{theme}: must be an object")
        expected_keys = {"tokens", "disabled_roles"}
        if set(raw_theme) != expected_keys:
            raise ThemeDataError(
                f"themes.{theme}: keys must be {sorted(expected_keys)}, got {sorted(raw_theme)}"
            )
        normalized_themes[theme] = {
            "tokens": _validate_tokens(raw_theme["tokens"], theme, role_names),
            "disabled_roles": _validate_disabled_roles(
                raw_theme["disabled_roles"], theme, role_names
            ),
        }

    token_sets = {theme: set(normalized_themes[theme]["tokens"]) for theme in THEME_NAMES}
    reference = token_sets[DEFAULT_THEME]
    for theme in THEME_NAMES:
        if token_sets[theme] != reference:
            only_reference = sorted(reference - token_sets[theme])
            only_theme = sorted(token_sets[theme] - reference)
            raise ThemeDataError(
                f"token keys differ between themes: {theme} lacks {only_reference}, has extra {only_theme}"
            )

    for theme in THEME_NAMES:
        tokens = normalized_themes[theme]["tokens"]
        for _role, token in QT_PALETTE_ROLE_TOKENS:
            if token not in tokens:
                raise ThemeDataError(
                    f"themes.{theme}.tokens: missing QPalette role token {token!r}"
                )
        for token in RVE_OWNED_TOKENS:
            if token not in tokens:
                raise ThemeDataError(
                    f"themes.{theme}.tokens: missing RVE-owned token {token!r}"
                )

    return {"schema": SCHEMA_VERSION, "themes": normalized_themes}


def load_theme_data(path: str | Path | None = None) -> dict:
    """Parse and validate ``themes.json`` (default: next to this module)."""
    source = Path(path) if path is not None else DEFAULT_THEMES_PATH
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ThemeDataError(f"cannot read theme data {source}: {exc}") from exc
    try:
        parsed = json.loads(
            text, object_pairs_hook=lambda pairs: _no_duplicate_keys(pairs, source.name)
        )
    except ThemeDataError:
        raise
    except json.JSONDecodeError as exc:
        raise ThemeDataError(f"invalid JSON in {source.name}: {exc}") from exc
    return validate_theme_data(parsed)


#: Loaded once at import; the facade reads these maps instead of its own tables.
_THEME_DATA = load_theme_data()
TOKEN_MAPS: dict[str, dict[str, str]] = {
    theme: dict(_THEME_DATA["themes"][theme]["tokens"]) for theme in THEME_NAMES
}
DISABLED_ROLE_MAPS: dict[str, dict[str, str]] = {
    theme: dict(_THEME_DATA["themes"][theme]["disabled_roles"]) for theme in THEME_NAMES
}
