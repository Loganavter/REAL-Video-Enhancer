"""RVE's look as toolkit tokens, loaded from the declarative ``themes.json`` data.

Why this module exists: RVE's look was not a stylesheet in one place. It was 22 inline `setStyleSheet` blocks the
Designer wrote into `mainwindow.py`, one `styleSheet()` shared by the seven popups (`src/ui/QTstyle.py`, deleted when
the shell's last QSS went), and a QPalette applied in `main()`. The toolkit's look is named tokens. Under the user's
decision of 2026-11-21 ("the theme owns the whole look"), each colour belongs to a named toolkit token; the two looks
(`dark` and `light`) and their complete effective token maps now live in ``themes.json``, validated once by
``theme_data``. This module is the compatibility facade: it exposes the palette/role data, builds the stock QPalette
fallback, applies the light border filter, registers the `bare` variant and installs the theme.

What the data means:

* each theme's ``tokens`` map is the COMPLETE effective palette - every key of ``sli_ui_toolkit.palettes`` for that
  look, including the `QPalette` role names (`Window`, `Text`, `Base`, `Highlight`, ...), with RVE's values overlaid on
  the FLUENT defaults. Every key is explicit, so no token on screen relies on a toolkit fallback;
* ``disabled_roles`` is the dimmed `QPalette` group the host restates after every theme apply (`apply_disabled_roles`).

Two measured facts shape it:

* a ticket that names a token the palette does not define is a **silent no-op**. The old table asked for
  `dialog.button.background.hover` and `dialog.button.background.checked`, which FLUENT_DARK does not have - so hover
  and checked were never applied and the page looked "almost right" for a reason nobody could see in the log. The data
  file is validated against the shipped palettes (both themes share the same key set) and `palette()` refuses an
  unknown token instead of skipping it;
* importing the toolkit subtree (`sli_ui_toolkit.theme`, `sli_ui_toolkit.widgets`) runs
  `scrollbar_policy._register_builtin_policies()` at import time, and `register_widget_policy` immediately sweeps
  every widget that already exists. Imported after `setupUi`, it retrofits 68 of RVE's 69 stock scrollbars with
  `MinimalistScrollBar`; imported before the window exists, it touches nothing (measured both ways, 2026-11-21). So
  the import order is part of the look, which is why `install()` is called from `main()` before `MainWindow` is
  constructed and why the structural harness is the judge of it rather than an eyeball.

The dark look is the original 2.4.x ladder; the light look is warm paper and ink (measured 2026-12-04) where the
deepened blue accent (`#134b8f`) passes AA on the selected tab chip. Stage accents are theme-independent and live in
`stage_accents.py`.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QColor

from . import theme_data

#: Colours RVE's stylesheet still owns because the widget that paints them is still stock: the page/nav surfaces,
#: the scroll areas, the tab widget, the list and the text edits. They become tokens when those widgets migrate (W6),
#: and naming them here is the honest alternative to dropping the audit - a rule that vanishes from the table without a
#: reason is exactly how a colour gets lost.
QSS_OWNED: dict[str, str] = {
    "#16191d": "page/nav surfaces (#leftMenuSubContainer, #bottomMenuSubContainer, QStackedWidget) - stock until W6",
    "#cccccc": "tooltip/disabled text in rich-text labels - stock until W4 finishes",
}


#: `QPalette` roles the token table cannot map. `Link` moved into the data as the `link` token (the toolkit palette
#: carries `link`), so this compatibility table is empty; kept so the fallback palette builder mirrors the old shape.
FALLBACK_ROLES: dict[str, str] = {}

#: The dimmed `QPalette` group per look, from `themes.json`. `ThemeManager._apply_theme_to_app_unlocked` writes every
#: ENABLED role with `q_palette.setColor(role, colour)`, and that overload sets ALL colour groups - the Disabled one
#: included - so whichever group the palette carried is gone after the first `set_theme` and a disabled control keeps
#: full-strength ink (report rank 9). The host restates this group after every apply (`apply_disabled_roles`).
DISABLED_ROLES: dict[str, dict[str, str]] = {
    theme: dict(theme_data.DISABLED_ROLE_MAPS[theme]) for theme in theme_data.THEME_NAMES
}

#: The theme-off fallback's dimmed group (`qt_palette()`): the dark look, which is what the fallback was written for.
FALLBACK_DISABLED_ROLES: dict[str, str] = DISABLED_ROLES[theme_data.DEFAULT_THEME]


def qt_palette():
    """The stock `QPalette` RVE applies when the toolkit theme is off - `main()`'s fallback.

    The enabled roles and the dimmed group come from :mod:`theme_data`'s dark theme, so the data, `palette()` and the
    theme-off palette cannot disagree about a colour. This replaced `QTstyle.Palette()`; the audit compares the token
    data against this function, which is what the app actually applies.
    """
    from PySide6.QtGui import QPalette

    palette = QPalette()
    tokens = theme_data.TOKEN_MAPS[theme_data.DEFAULT_THEME]
    for role_name, token in theme_data.QT_PALETTE_ROLE_TOKENS:
        palette.setColor(getattr(QPalette.ColorRole, role_name), QColor(tokens[token]))
    for name, hex_value in FALLBACK_ROLES.items():
        palette.setColor(getattr(QPalette.ColorRole, name), QColor(hex_value))
    for name, hex_value in FALLBACK_DISABLED_ROLES.items():
        palette.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, name), QColor(hex_value))
    return palette


#: The colour the DARK look puts behind a picture: the preview pane's own dark plate, one step below the page it sits on
#: (#16191d), so an empty pane reads as a recessed well and a video reads as a lit picture in a dark room.
#:
#: The LIGHT look does NOT use it. A dark matte inside a paper app was the user's report of 2026-12-05 ("сделай
#: превьюверу светлую тему") - the whole previewer still read dark inside a light window. In light the pane follows the
#: theme's own plate (see :func:`picture_surface_colour`); only the picture's own pixels are theme-independent.
PICTURE_MATTE = "#1f232a"

#: token -> hex, complete effective maps loaded from `themes.json`.
TOKENS: dict[str, str] = dict(theme_data.TOKEN_MAPS["dark"])
TOKENS_LIGHT: dict[str, str] = dict(theme_data.TOKEN_MAPS["light"])

#: The two looks this app ships. `dark` is the original (2026-11-21), `light` is the paper one.
THEMES: tuple[str, ...] = theme_data.THEME_NAMES
DEFAULT_THEME: str = theme_data.DEFAULT_THEME


def disabled_roles(theme: str = DEFAULT_THEME) -> dict[str, str]:
    """The dimmed `QPalette` group for `theme`; an unknown or missing name answers the default look."""
    return dict(DISABLED_ROLES[theme if theme in THEMES else DEFAULT_THEME])


def apply_disabled_roles(palette, theme: str | None = None):
    """Write `theme`'s dimmed group onto `palette` and return it - the host duty `set_theme` leaves open.

    Every apply rebuilds the application palette with `q_palette.setColor(role, colour)`, which sets the Disabled group
    as well, so a group written once at build stops saying "disabled" after the first switch (rank 9). `theme` None
    reads the look in force. A widget-level palette copied from the application palette carries the same stale group,
    so the shell restates it on the two palettes it owns too (`src/ui/shell/window.py::_restate_shell_surfaces`).
    """
    from PySide6.QtGui import QPalette

    name = theme
    if name not in THEMES:
        from sli_ui_toolkit.theme import ThemeManager

        try:
            name = ThemeManager.get_instance().get_current_theme()
        except Exception:
            name = DEFAULT_THEME
    for role, hex_value in disabled_roles(name).items():
        palette.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role), QColor(hex_value))
    return palette


def enabled() -> bool:
    """The theme is NOT optional any more - it always installs.

    `RVE_TOOLKIT_THEME=off` used to skip the install for an A/B against the stock look. Every page is built on toolkit
    widgets now, and those paint from TOKENS: with the theme off, a `SurfacePanel` has no colour and paints nothing, so
    a compositing WM shows the DESKTOP through the page (measured 2026-11-22 on the user's screen), stock controls paint
    black, and dialogs fall back to the light Fusion palette. There is no half-themed state left to choose, so the
    switch is gone; the env var is ignored.
    """
    return True


def _hexargb(value: str) -> str:
    """`#rrggbb`, `#aarrggbb` and Qt's `.name()` spellings compared in one space (alpha included)."""
    color = QColor(value)
    return color.name(QColor.NameFormat.HexArgb).lower()


def token_color(name: str) -> QColor | None:
    """A toolkit token as a `QColor`, or `None` when the palette does not define it.

    For the few containers that are plain `QWidget`s with no toolkit counterpart (a `QStackedWidget` painting the gutter
    around its pages): reading the token keeps the colour theme-owned instead of a hex in the shell.
    """
    from sli_ui_toolkit.theme import ThemeManager

    try:
        value = ThemeManager.get_instance().try_get_color(name)
    except Exception:
        return None
    return QColor(value) if value is not None and value.isValid() else None


def palette(theme: str = DEFAULT_THEME) -> dict[str, QColor]:
    """The toolkit's base palette for `theme` with RVE's values on top - complete on purpose.

    Every toolkit token is painted, so a control that asks for a token RVE never named still gets its base value
    instead of `#808080` and an "unknown theme token" log line. The shipped data states every base key explicitly;
    a token RVE DOES name must exist in the base palette - that check is what caught the two hover/checked keys the
    old table asked for in vain.
    """
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT

    name = theme if theme in THEMES else DEFAULT_THEME
    base = FLUENT_LIGHT if name == "light" else FLUENT_DARK
    overlay = TOKENS_LIGHT if name == "light" else TOKENS
    resolved = {token: QColor(value) for token, value in base.items()}
    unknown = sorted(set(overlay) - set(resolved))
    if unknown:
        raise ValueError(f"tokens not in the toolkit palette: {unknown}")
    for token, hex_value in overlay.items():
        resolved[token] = QColor(hex_value)
    return resolved


def picture_surface_colour(theme: str | None = None) -> str:
    """The colour the preview pane paints where no frame is drawn: behind a picture and around an empty pane.

    One answer per theme, because the pane is a SURFACE of the window, not a lightbox that ignores it:

    * **dark** - :data:`PICTURE_MATTE`. It is one step below the page (#16191d) so the pane reads as a recessed well,
      and the transport's ghost glyphs are picked against it (``preview/widgets/controls.glyph_ink``);
    * **light** - the theme's window-body plate (`dialog.background`), matching the plate around the pane so its
      square corners never cut the plate's rounded edge; the paper look of the page surface made the previewer read
      dark inside a light window when it kept the matte (measured 2026-12-05, 2026-12-10).

    `theme` None reads the look in force, which is what the built pane and the page builder need: the stored theme is
    applied in `install()` before any window exists, so the first build must not guess the default look.

    Only the pane's PLATE follows this. The picture's own pixels are never touched by a theme switch - the pane paints
    the frame through its own shader with the texture's colours, and this function only feeds the clear that shows
    through the letterbox.
    """
    name = theme
    if name is None:
        try:
            from sli_ui_toolkit.theme import ThemeManager

            name = ThemeManager.get_instance().get_current_theme()
        except Exception:
            name = DEFAULT_THEME
    if name not in THEMES:
        name = DEFAULT_THEME
    if name == "light":
        return TOKENS_LIGHT.get("dialog.background", TOKENS_LIGHT.get("surface.page", PICTURE_MATTE))
    return PICTURE_MATTE


def stored_theme() -> str:
    """The theme the settings file asks for - the ONE value `main()` needs before a window exists."""
    try:
        from ...core.settings_store import Settings, validate_theme

        return validate_theme(Settings().settings.get("theme"))
    except Exception:
        return DEFAULT_THEME


#: RVE's own button variant: a control that paints NO background plate in ANY state - idle, hover, pressed and
#: checked alike. The toolkit's `ghost` is transparent at rest but tints on hover/pressed, which is the right feedback
#: for a title-bar control or a menu trigger, and the wrong one for a cell that already sits on a card or a row inside a
#: table: hovering it washes a plate over what the control is made of.
#:
#: It has to be a VARIANT, not a per-button colour. Two things stop the obvious shortcuts, both measured in the
#: toolkit (2026-12-02): `set_hover_color(transparent)` still paints the ghost tint on a CHECKED button, because
#: `background.py` returns the resolver's full-state plate before `hover_color` is consulted; and changing `ghost`
#: itself is a toolkit contract - `tests/test_button_bg_resolve.py::test_ghost_idle_has_no_opaque_base` asserts a
#: hovered ghost DOES paint (menustrip triggers and window controls rely on it). The registry is the sanctioned way out
#: (`buttons/variants.py`'s own docstring says so), a variant is resolved at PAINT time, and an app-level variant keeps
#: the other hosts' ghost as it is.
#:
#: Nothing is lost from a checkable control: its active state is the checked RING (`CheckedOutlineLayer`, wired in
#: `ui/preview/actions.py`), which is a layer of its own, not a background fill.
BARE_VARIANT = "bare"


#: The toolkit's `surface`/`default` buttons stroke their border from `button.dialog.default.border` / the variant's
#: own `.border` row - EXCEPT when the button is painted as a region composite, where `BackgroundLayer.draw` skips the
#: stroke entirely (`if border_color is not None and not is_subregion`). Every RVE page button goes through that path,
#: so the light theme's hairline was never painted: a white plate on white paper measured 1.02:1 (measured 2026-12-04). `Button.set_border_color` paints through the `BorderLayer`, which
#: DOES run on a region composite (measured: the same token renders #cfc7b7 solid), so the app re-states the theme's
#: hairline through that API. The dark theme is untouched: it has no `button.*.border` row of its own and the pass
#: only runs for the light look.
BORDERED_VARIANTS: dict[str, str] = {
    "surface": "button.dialog.default.border",
    "default": "button.toggle.border",
}


class _SurfaceBorderFilter(QObject):
    """Apply the light look's control hairline through the toolkit's border API.

    Two entry points, one sweep: `apply_all` walks the tree once per `theme_changed` and stamps every `Button` it
    visits with the sweep it belongs to; a widget's own `QEvent.Polish` only fills in what that sweep could not have
    seen yet - a control built after it (a queue row, a dialog's button). A polish for a button the current sweep has
    already stated is one property read and returns, so the repolish pass a palette apply provokes cannot re-run the
    per-widget work (report rank 8). `apply_all` stays on the signal because a switch emits no `QEvent.Polish` at all
    (measured 2026-12-05: zero polish events, 574 widgets swept) - the sweep is the only thing that restates existing
    buttons, and the polish branch is the only thing that catches the later ones.
    """

    #: Dynamic property carrying the id of the sweep a `Button` was last restated in.
    STAMP_PROPERTY = "rveBorderSweep"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._sweep = 0
        self._button_type = None

    def _button(self):
        """The toolkit `Button` class, resolved once - the import stays out of module scope (scrollbar policy)."""
        if self._button_type is None:
            from sli_ui_toolkit.widgets import Button

            self._button_type = Button
        return self._button_type

    def eventFilter(self, watched, event):  # noqa: N802 - Qt spelling
        if event.type() == QEvent.Type.Polish:
            self._polished(watched)
        return False

    def _polished(self, widget) -> None:
        """Fill in a control the current sweep never saw; a stamped button is already right."""
        if not isinstance(widget, self._button()):
            return
        if widget.property(self.STAMP_PROPERTY) == self._sweep:
            return
        self.apply(widget)

    def apply(self, widget) -> None:
        from sli_ui_toolkit.theme import ThemeManager

        if not isinstance(widget, self._button()):
            return
        widget.setProperty(self.STAMP_PROPERTY, self._sweep)
        manager = ThemeManager.get_instance()
        colour = None
        if manager.get_current_theme() == "light":
            token = BORDERED_VARIANTS.get(str(widget.property("variant") or "default"))
            # A button that paints its OWN fill (the accent play button) already contrasts with its neighbours.
            if token and widget.getBackgroundColor() is None:
                colour = token_color(token)
        if widget.borderColor() == colour:
            return
        widget.set_border_color(colour)
        widget.update()

    def apply_all(self, *_args) -> None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return
        self._sweep += 1
        for widget in app.allWidgets():
            self.apply(widget)


def _bare_background(states, theme) -> QColor:
    """No plate, whatever the state - the content IS the control."""
    return QColor(0, 0, 0, 0)


def register_variants() -> None:
    """Register RVE's own button variants. Idempotent (the registry is a dict keyed by name)."""
    from sli_ui_toolkit.widgets import VariantSpec, register_variant

    register_variant(VariantSpec(BARE_VARIANT, "button.toggle", resolve_bg=_bare_background))


def install(app, theme: str | None = None) -> list[str]:
    """Register BOTH looks, apply the chosen one, and return the applied lines (token = value).

    `theme` None means "whatever `settings.txt` says" - `main()` calls this before the window exists, so the stored
    choice has to be read here (the window's own `Settings` comes later).
    """
    from sli_ui_toolkit.theme import ThemeManager

    # Before any page exists: `main()` and the live harness both call this ahead of `MainWindow`, and a variant is read
    # when a button PAINTS, so the registration has to be in place before the ribbon's cells are built.
    register_variants()
    theme_manager = ThemeManager.get_instance()
    chosen = theme if theme in THEMES else (theme or stored_theme())
    chosen = chosen if chosen in THEMES else DEFAULT_THEME
    theme_manager.register_palettes(palette("light"), palette("dark"))
    theme_manager.set_theme(chosen, app, await_ripples=False)
    # The light look's control hairline: stated through the toolkit's border API because its background layer skips the
    # theme border on a region composite (see `BORDERED_VARIANTS`). Installed once; re-run on every theme switch.
    if getattr(app, "_rve_border_filter", None) is None:
        app._rve_border_filter = _SurfaceBorderFilter(app)      # noqa: SLF001 - one app, one filter
        app.installEventFilter(app._rve_border_filter)
        theme_manager.theme_changed.connect(app._rve_border_filter.apply_all)
    app._rve_border_filter.apply_all()
    # Tooltips are the toolkit's own bubble: a rounded plate with a soft shadow painted from tokens
    # (`tooltip.background` / `tooltip.text`). The stock QToolTip paints a square, unshadowed rectangle on some
    # platforms, and it is a separate top-level window that ignores the app palette on others - installing the
    # interceptor makes every `setToolTip` in the app use the themed bubble.
    from sli_ui_toolkit.widgets import install_application_tooltips

    install_application_tooltips(app)

    # RVE's CONTROLS are 12 px while its labels are 12 pt (16 px at 96 dpi): the compatibility layer forced that pixel
    # size in each adapter's constructor, and without it every toolkit control inherited the 16 px application font -
    # measured as the single largest parity delta after the layer went (controls +33 % text, every row taller). Labels
    # keep their own `typography.apply(..., BODY_PT)`. The size comes from `typography.CONTROL_PX` and stays at its
    # DESIGN value here: `UiFont.base_font` multiplies the application font by `UiScale` at resolution time.
    from ..text.typography import application_font

    app.setFont(application_font(app.font()))
    # The GUTTERS. A layout that never states a spacing asks the style for one (6 px on this host), and a style metric
    # is a constant - so at 160 % the controls grew and the gaps did not (measured 2026-12-04). The walk lives in
    # `src/ui/layout/layout_metrics.py`: it is connected here (once) and the window CAPTURES its layouts at build, because a
    # style-wide fix also rescaled the inside of toolkit controls and broke the shell's own boxes.
    from ..layout import layout_metrics

    layout_metrics.install()
    tokens = TOKENS_LIGHT if chosen == "light" else TOKENS
    return [f"themes.json:{chosen} -> {token} = {hex_value}" for token, hex_value in sorted(tokens.items())]
