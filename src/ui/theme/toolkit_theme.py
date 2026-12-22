"""RVE's look as toolkit tokens: the only place a colour is mapped.

Why this file exists: RVE's look was not a stylesheet in one place. It was 22 inline `setStyleSheet` blocks the
Designer wrote into `mainwindow.py`, one `styleSheet()` shared by the seven popups (`src/ui/QTstyle.py`, deleted when
the shell's last QSS went), and a QPalette applied in `main()`. The toolkit's look is named tokens. Under the user's
decision of 2026-11-21 ("the theme owns the whole look"), this module is the single translation: each entry names the
place in RVE that requires the colour, the toolkit token that replaces it, and the value.

Two measured facts shape it:

* a ticket that names a token the palette does not define is a **silent no-op**. The previous table asked for
  `dialog.button.background.hover` and `dialog.button.background.checked`, which FLUENT_DARK does not have - so hover
  and checked were never applied and the page looked "almost right" for a reason nobody could see in the log;
* importing the toolkit subtree (`sli_ui_toolkit.theme`, `sli_ui_toolkit.widgets`) runs
  `scrollbar_policy._register_builtin_policies()` at import time, and `register_widget_policy` immediately sweeps
  every widget that already exists. Imported after `setupUi`, it retrofits 68 of RVE's 69 stock scrollbars with
  `MinimalistScrollBar`; imported before the window exists, it touches nothing (measured both ways, 2026-11-21). So
  the import order is part of the look, which is why `install()` is called from `main()` before `MainWindow` is
  constructed and why the structural harness is the judge of it rather than an eyeball.

`TOKENS` is built from `LOOK` so a token cannot be added to the palette without saying which rule asked for it, and
`install()` refuses unknown token names instead of skipping them.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QColor

# provenance -> (token, hex). The provenance is either a literal QSS selector RVE used to carry, or a QPalette role from
# the `QPalette` this module builds (`qt_palette()`, the theme-off fallback that used to live in `QTstyle.py`). Keep the
# spelling exact: the audit in `harness/scripts` matches these keys against that palette, so a rule that changes there
# fails instead of drifting.
LOOK: dict[str, tuple[str, str]] = {
    # --- QPalette roles: what stock widgets paint from when QSS says nothing -------------------------------
    "Palette().Window": ("Window", "#1f232a"),
    "Palette().WindowText": ("WindowText", "#ffffff"),
    "Palette().Base": ("Base", "#191919"),
    "Palette().AlternateBase": ("AlternateBase", "#353535"),
    "Palette().ToolTipBase": ("ToolTipBase", "#000000"),
    "Palette().ToolTipText": ("ToolTipText", "#ffffff"),
    "Palette().Text": ("Text", "#ffffff"),
    "Palette().Button": ("Button", "#353535"),
    "Palette().ButtonText": ("ButtonText", "#ffffff"),
    "Palette().BrightText": ("BrightText", "#ff0000"),
    # A link is the one place a monochrome look cannot stay monochrome: RVE's own link blue (the Qt palette role and the
    # toolkit token are the same row, so the panes can ask for `link` and the dialogs get the same colour).
    "Palette().Link": ("link", "#4da3ff"),
    "Palette().Highlight": ("Highlight", "#2a82da"),
    "Palette().HighlightedText": ("HighlightedText", "#000000"),
    # --- surfaces ----------------------------------------------------------------------------------------
    "MainWindow / #centralwidget{background-color}": ("dialog.background", "#1f232a"),
    # The page/nav body. It was QSS-owned ("stock until W6") until the toolkit gained a container that paints a token
    # (`SurfacePanel`); now a page is that container and the colour is a token with one meaning.
    "QStackedWidget page surfaces{background-color}": ("surface.page", "#16191d"),

    # The page's COLUMN plates - the nav rail and the working column beside it.
    #
    # In the DARK look both are the PAGE colour, because that is what the original does: measured on the user's 2.4.x
    # screenshots the rail (`#leftMenuSubContainer`) and the settings column body are both #16191d, and #2c313c appears
    # only on the CONTROLS and on the bottom block. Reading `#bottomMenuSubContainer: #2c313c` as "the column" is what
    # put the column one accent too high. In the LIGHT look the plates keep their paper recess - there is no original
    # to match there. A research cell re-derives the whole map; these values are what the screenshots show (2026-12-09).
    "Page column plates{background-color}": ("surface.column", "#16191d"),
    # A plate sunk into the page. The original states it twice and both are the third accent: `#renderOutput` (the log
    # console) and `#previewLabel` (the picture's own mat). Ours were `dialog.background` (#1f232a) and the picture
    # matte `#14161a`, i.e. two different colours where the original has one.
    "Inset plates{background-color}": ("surface.inset", "#343b47"),
    # The rail is the page colour too - the original's `#leftMenuSubContainer` is #16191d, i.e. the rail has no plate of
    # its own and the four buttons stand on the page.
    "Nav rail plate{background-color}": ("surface.rail", "#16191d"),
    "QPushButton{background-color}": ("dialog.button.background", "#2c313c"),
    # The toolkit button paints its plate from `button.dialog.default.*` (variant "surface"), so RVE's rule is stated
    # on those tokens; mapping only `dialog.button.background` left the plate at FLUENT's #3c3c3c (measured: the
    # migrated button had no visible plate against the page).
    "QPushButton{background-color} (surface variant)": ("button.dialog.default.background", "#2c313c"),
    "QPushButton:hover{background-color} (surface variant)": ("button.dialog.default.background.hover", "#343b47"),
    "QPushButton:pressed{background-color} (surface variant)": ("button.dialog.default.background.pressed", "#676e7b"),
    "QPushButton:disabled{background-color} (surface variant)": ("button.dialog.default.background.disabled", "#676e7b"),
    "QPushButton:hover{background-color}": ("dialog.button.hover", "#343b47"),
    "QPushButton:checked / :disabled{background-color}": ("button.toggle.background.checked", "#676e7b"),
    "QPlainTextEdit / QTextEdit{background-color}": ("surface.list", "#2c313c"),
    # The toolkit's combo field paints from `surface.background` (no per-widget override exists), and RVE's control
    # plate is #2c313c, so that token is RVE's CONTROL surface. The page/nav background (#16191d) stays with the page
    # QSS until W6 rebuilds those containers; mapping it here as well would give one token two meanings, which this
    # table refuses by design. A field-specific token is a toolkit row for later, not a second colour here.
    "QComboBox{background-color} (toolkit field token)": ("surface.background", "#2c313c"),
    "QLineEdit / dialog inputs{background-color}": ("dialog.input.background", "#2c313c"),
    # --- text ----------------------------------------------------------------------------------------------
    "QLabel / QLineEdit / QPushButton{color}": ("dialog.text", "#ffffff"),
    # The MUTED caption (the run card's phase word, the queue's captions, the ribbon's off stages) asks for
    # `label.text.muted`, a token this table never named - so it painted FLUENT_DARK's #9a9a9a, which measures 4.15:1 on
    # the card's `surface.list` (#2c313c) once the label is antialiased: a caption under AA, i.e. barely there. RVE's
    # value is the same grey a few steps brighter - it has to clear AA on the LIGHTEST plate a muted caption lands on,
    # which is the ribbon cell's hover plate (#444444: 4.04:1 with #a8aeb6, 4.8:1 with this one). The muted rank stays:
    # it is still well under `dialog.text`.
    "muted caption{color}": ("label.text.muted", "#b6bbc2"),
    # --- controls -----------------------------------------------------------------------------------------
    # The stock checkbox is a white 1px outline with a white fill when checked (the app's own stylesheet, now deleted).
    # The toolkit's indicator paints its outline from `dialog.border` and its checked fill from `accent`, so RVE's
    # monochrome look lands on those two tokens - and `accent` is also what a toolkit progress/toast fill uses, which
    # is consistent with RVE's white `QProgressBar::chunk`.
    # The toolkit's CheckBox strokes its box from `checkbox.border` - the old row named `dialog.border`, a token the
    # painter never reads, so the dark box kept FLUENT's #8a8a8a outline (2.79:1 on the page, measured 2026-12-04) while
    # the table claimed it was white. The intent was the check-square look, so the row now names the token that paints.
    "QCheckBox::indicator{border}": ("checkbox.border", "#ffffff"),
    # `dialog.border` is also the general page's hairline (`SurfacePanel(background_token="dialog.border")`); it keeps
    # its own row so moving the checkbox to its real token does not drop the separator to FLUENT's grey.
    "row separator / hairline{background-color}": ("dialog.border", "#ffffff"),
    # RVE's checked box is the `check-square.svg` icon: a white outline and a white tick on the page background, i.e.
    # NO fill. The toolkit now takes those two colours from tokens (`checkbox.check`, `checkbox.background.checked`);
    # a fully transparent fill is how an outline-only box is asked for.
    "QCheckBox::indicator::checked{background-color}": ("checkbox.background.checked", "#00ffffff"),
    "QCheckBox::indicator::checked{image: check-square.svg}": ("checkbox.check", "#ffffff"),
    "QProgressBar::chunk{background-color}": ("accent", "#ffffff"),
    "QProgressBar{background-color}": ("slider.track.background", "#2c313c"),
    # The Process page's own rule (`#progressBar{background-color:#343b47}`) - a PER-WIDGET override of the global bar
    # colour. It was deleted with the page stylesheet and is stated as its own token so the widget can carry it.
    "#progressBar{background-color}": ("progress.track.background", "#343b47"),
    "QPushButton::toolTip / menus{background-color}": ("tooltip.background", "#676e7b"),
    "QToolTip{color}": ("tooltip.text", "#ffffff"),
# NOTE (measured 2026-12-09): tokens for controls the ORIGINAL never had are not stated here at all. A slider, a toast and
# a text caret do not exist in 2.4.x, so "match the original" says nothing about them and pinning them to the five-step
# ladder is a repaint nobody asked for (the Interface Scale slider went from its blue to a grey). They keep the toolkit's
# own value; when one of them needs a look, it gets a designed value with a reason, not a borrowed step.
# --- toolkit tokens RVE did not name (measured 2026-12-09, research cell rve-token-gap) --------------------------
#
# The toolkit ships 137 palette tokens; this table named 39 of them and every other one fell back to FLUENT's default.
# Two of those defaults were measurably on screen: `#2b2b2b` (up to 3.14% of the Process page) and `#263844`. A token
# nobody states is not "the toolkit's business" - it is a colour in the app that no one chose.
#
# The rows below are the tokens that a widget RVE actually BUILDS reads (46 survive the intersection; 12 of them were
# FLUENT pins that change nothing, so they are not listed). Everything not listed paints no RVE widget: 23 tokens belong
# to widgets this app never constructs (Switch, TextListWidget, SidebarNavList, flyouts, the colour dialog, the custom
# title bar) and 29 have no paint read at all (the dead `button.default`/`button.primary` families and the menu/flyout
# literals).
#
# Roles are the original 2.4.x ladder: controls `#2c313c`, page `#16191d`, window body `#1f232a`, hover `#343b47`,
# checked/selected `#676e7b`, ink `#ffffff`; a toolkit-only affordance (focus ring, caret selection) keeps FLUENT.

    # hairline inside cards/lists (the page's own HLine rule stays white)
    "separator.color (toolkit token)": ("separator.color", "#343b47"),
    # row hover
    "list_item.background.hover (toolkit token)": ("list_item.background.hover", "#343b47"),
    # control hairline
    "input.border.thin (toolkit token)": ("input.border.thin", "#676e7b"),
    # field underline family: solid steps on the input plate (no token = alpha-60 button-edge fallback)
    "input.underline (toolkit token)": ("input.underline", "#676e7b"),
    "input.underline.focused (toolkit token)": ("input.underline.focused", "#ffffff"),
    "input.underline.disabled (toolkit token)": ("input.underline.disabled", "#4a4a4a"),
    # toggle hover
    "button.toggle.background.hover (toolkit token)": ("button.toggle.background.hover", "#343b47"),
    # field text
    "input.text (toolkit token)": ("input.text", "#ffffff"),
    # disabled field text
    "input.text.disabled (toolkit token)": ("input.text.disabled", "#cccccc"),
    # toggled (checked)
    "button.toggle.background.pressed (toolkit token)": ("button.toggle.background.pressed", "#676e7b"),
    # checkbox hover
    "checkbox.background.hover (toolkit token)": ("checkbox.background.hover", "#343b47"),
    # checkbox checked
    "checkbox.background.pressed (toolkit token)": ("checkbox.background.pressed", "#676e7b"),
    # checkbox label
    "checkbox.text (toolkit token)": ("checkbox.text", "#ffffff"),
    # disabled checkbox label
    "checkbox.text.disabled (toolkit token)": ("checkbox.text.disabled", "#cccccc"),
    # the toolkit's OWN field token (combos, line edits)
    "input.background (toolkit token)": ("input.background", "#2c313c"),
    # queue row with keyboard focus
    # A row's SELECTION is its own surface, and its own token: `list_item.background.focused` is the toolkit's list-focus
    # colour read by the fps chip as well, so using it here repainted an unrelated widget blue (measured 2026-12-09). A quiet step above the row, not a hue.
    # The tab's selection step above dialog.background. The card sits on surface.list (#2c313c - this very
    # colour), so the card's resolver steps above this token per host; see `queue_row_colors`.
    "Queue row selection{background-color}": ("queue.row.selected", "#2c313c"),
    # A control plate laid OVER the picture (the transport strip and the two top capsules). Its own role, not a
    # button's fill: the bar's members paint `button.dialog.default.background` themselves, and in the light look the
    # pane is white too, so a plate in that colour dissolved into it (measured 2026-12-10). `overlay.plate` is the
    # toolkit's name for "a ground over content that is not the page": paper here, a raised card in the dark look.
    "Overlay control plate{background-color}": ("overlay.plate", "#2c313c"),
    # The run card's fps chip: a chip on the card, one step above it. Its own name too - it used to borrow the list token.
    "Run card fps chip{background-color}": ("card.chip.background", "#343b47"),
    "list_item.background.focused (toolkit token)": ("list_item.background.focused", "#676e7b"),
    # menu row text
    "menu.text (toolkit token)": ("menu.text", "#ffffff"),
    # toast text
    "toast.text (toolkit token)": ("toast.text", "#ffffff"),
    # button hairline
    "button.dialog.default.border (toolkit token)": ("button.dialog.default.border", "#343b47"),
    # checked + hover
    "button.toggle.background.checked.hover (toolkit token)": ("button.toggle.background.checked.hover", "#676e7b"),
    # disabled toggle
    "button.toggle.background.disabled (toolkit token)": ("button.toggle.background.disabled", "#676e7b"),
    # rich-text table hairline
    "help.separator (toolkit token)": ("help.separator", "#343b47"),
    # disabled field plate
    "input.background.disabled (toolkit token)": ("input.background.disabled", "#2c313c"),
    # field hover
    "input.background.hover (toolkit token)": ("input.background.hover", "#343b47"),
    # disabled control hairline
    "input.border.thin.disabled (toolkit token)": ("input.border.thin.disabled", "#676e7b"),
    # text engine ink
    "label.text (toolkit token)": ("label.text", "#ffffff"),
    # menu row hover
    "menu.background.hover (toolkit token)": ("menu.background.hover", "#343b47"),
    # disabled menu row
    "menu.text.disabled (toolkit token)": ("menu.text.disabled", "#cccccc"),
    # progress chunk (the original's QProgressBar::chunk is white)
    "progress.fill (toolkit token)": ("progress.fill", "#ffffff"),
    # progress caption
    "progress.text (toolkit token)": ("progress.text", "#ffffff"),
    # overlay scrollbar handle: RVE now owns these tokens (previously fell through to FLUENT's defaults). Kept at the
    # toolkit's dark alpha ramp so the bar reads as an overlay over any surface; change here / ThemeManager.set_color
    # to restyle dynamically.
    "Overlay scrollbar handle{background-color}": ("scrollbar.handle", "#3cffffff"),
    "Overlay scrollbar handle hover{background-color}": ("scrollbar.handle.hover", "#5affffff"),
    # tooltip plate edge
    "tooltip.border (toolkit token)": ("tooltip.border", "#676e7b"),

}


#: Colours RVE's stylesheet still owns because the widget that paints them is still stock: the page/nav surfaces,
#: the scroll areas, the tab widget, the list and the text edits. They become tokens when those widgets migrate (W6),
#: and naming them here is the honest alternative to dropping the audit - a rule that vanishes from the table without a
#: reason is exactly how a colour gets lost.
QSS_OWNED: dict[str, str] = {
    "#16191d": "page/nav surfaces (#leftMenuSubContainer, #bottomMenuSubContainer, QStackedWidget) - stock until W6",
    "#cccccc": "tooltip/disabled text in rich-text labels - stock until W4 finishes",
}


#: `QPalette` roles the token table cannot map: the toolkit palette has no token for "a disabled control" or "a link",
#: so these are facts of the fallback look rather than colours a toolkit painter reads. They are the half of the old
#: `QTstyle.Palette()` that `LOOK` does not cover - kept here because this module now owns that palette.
FALLBACK_ROLES: dict[str, str] = {
    # `Link` moved to LOOK: it is a theme token now (the toolkit palette carries `link`), so the table owns it and the
    # audit compares one source instead of two.
}

#: The dimmed `QPalette` group, one table per look. `ThemeManager._apply_theme_to_app_unlocked` writes every ENABLED
#: role with `q_palette.setColor(role, colour)`, and that overload sets ALL colour groups - the Disabled one included -
#: so whichever group the palette carried is gone after the first `set_theme` and a disabled control keeps
#: full-strength ink (report rank 9). The host restates this group after every apply (`apply_disabled_roles`), which is
#: why it has to be stated per theme rather than only for the fallback palette:
#:
#: * dark keeps the QTstyle numbers: `Base`/`Window` a step ABOVE the enabled plate, `Button` a step below it, and the
#:   three inks at one shared grey;
#: * light is the enabled ink (#1b1d21) greyed toward the paper, with the plates one small step off the enabled ones
#:   (#ffffff / #ece7db): "off" reads as off without becoming a second palette.
DISABLED_ROLES: dict[str, dict[str, str]] = {
    "dark": {
        "Base": "#313131",
        # The original's own disabled rule is `*:disabled { color: gray }` (mainwindow.py:694, :2883), i.e. #808080; the
        # QTstyle palette's #5a5a5a is the palette row, not the ink the stylesheet paints.
        "Text": "#808080",
        "Button": "#2a2a2a",
        "ButtonText": "#808080",
        "Window": "#313131",
        "WindowText": "#808080",
    },
    "light": {
        "Base": "#f4f1ea",
        "Text": "#a9a49b",
        "Button": "#f0ece4",
        "ButtonText": "#a9a49b",
        "Window": "#e7e1d4",
        "WindowText": "#a9a49b",
    },
}

#: The theme-off fallback's dimmed group (`qt_palette()`): the dark look, which is what the fallback was written for.
FALLBACK_DISABLED_ROLES: dict[str, str] = DISABLED_ROLES["dark"]


def qt_palette():
    """The stock `QPalette` RVE applies when the toolkit theme is off - `main()`'s fallback.

    The enabled roles are read from :data:`LOOK` (so the table and the palette cannot disagree about a colour), the
    disabled group and the link colour from the two tables above. This replaced `QTstyle.Palette()`: the audit used to
    compare the token table against that file, and it now compares it against this function, which is what the app
    actually applies.
    """
    from PySide6.QtGui import QPalette

    palette = QPalette()
    for rule, (_token, hex_value) in LOOK.items():
        match = re.fullmatch(r"Palette\(\)\.(\w+)", rule)
        if match:
            palette.setColor(getattr(QPalette.ColorRole, match.group(1)), QColor(hex_value))
    for name, hex_value in FALLBACK_ROLES.items():
        palette.setColor(getattr(QPalette.ColorRole, name), QColor(hex_value))
    for name, hex_value in FALLBACK_DISABLED_ROLES.items():
        palette.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, name), QColor(hex_value))
    return palette


def _build_tokens() -> dict[str, str]:
    tokens: dict[str, str] = {}
    for rule, (token, hex_value) in LOOK.items():
        previous = tokens.get(token)
        if previous is not None and previous.lower() != hex_value.lower():
            # Two rules asking for different colours under one token is a decision the table cannot make silently:
            # either the token is wrong for one of them, or RVE's look has two colours here and the toolkit needs a
            # second token name.
            raise ValueError(f"token {token!r} mapped to both {previous} and {hex_value} ({rule})")
        tokens[token] = hex_value
    return tokens


#: token -> hex, derived from :data:`LOOK`.
#: The LIGHT look: the same thirty-four answers, stated as warm paper and ink rather than as a white form.
#:
#: Why paper and not pure white (measured 2026-12-04): a #ffffff page next to
#: a video preview reads as a blank document, and every grey plate on it looks like a disabled control. A warm ground
#: (`#ece7db`) with an ink text (`#1b1d21`) and one hairline (`#cfc7b7`) keeps the same hierarchy the dark theme has
#: while making the deck's five stage accents read as PRINT on the white cards. The accents themselves are unchanged: the tiles keep
#: amber/sky/purple/emerald/rose, which is the one thread that runs through both themes.
LOOK_LIGHT: dict[str, tuple[str, str]] = {
    # --- QPalette roles ------------------------------------------------------------------------------------
    "Palette().Window": ("Window", "#ece7db"),
    "Palette().WindowText": ("WindowText", "#1b1d21"),
    "Palette().Base": ("Base", "#ffffff"),
    "Palette().AlternateBase": ("AlternateBase", "#ece7db"),
    # The stock tooltip is not what the app shows (the toolkit's in-window bubble is), but the palette row must not
    # contradict it: the bubble's plate is `surface.background` (white) and its ink is `tooltip.text`, so a stock
    # tooltip gets white-on-dark-ink too instead of the inverted pair the table used to carry.
    "Palette().ToolTipBase": ("ToolTipBase", "#ffffff"),
    "Palette().ToolTipText": ("ToolTipText", "#1b1d21"),
    "Palette().Text": ("Text", "#1b1d21"),
    "Palette().Button": ("Button", "#ffffff"),
    "Palette().ButtonText": ("ButtonText", "#1b1d21"),
    "Palette().BrightText": ("BrightText", "#b3261e"),
    "Palette().Link": ("link", "#134b8f"),
    # The selected tab's WORD is the accent on a beige chip (`TopTabBar._sync_tab_chrome`). On paper `#2a82da` read
    # 4.2:1 there - below AA for a 12 pt label - so the light accent is the same blue deepened until it passes.
    "Palette().Highlight": ("Highlight", "#134b8f"),
    "Palette().HighlightedText": ("HighlightedText", "#ffffff"),
    # --- surfaces ------------------------------------------------------------------------------------------
    # The window gutter and the page are ONE paper (`dialog.background` is also the stage cards' and the run card's
    # plate), and white is what sits ON paper: cards, buttons, fields. The old pair (#f1eee7 gutter, #fbfaf6 page) put
    # every plate within 1.06:1 of its ground, which is the user's "контрол plate on a plate of the same colour".
    "MainWindow / #centralwidget{background-color}": ("dialog.background", "#ffffff"),
    "QStackedWidget page surfaces{background-color}": ("surface.page", "#ece7db"),

    # One surface for both column plates: a warm recess under the paper, the same relation the dark look states upward.
    "Page column plates{background-color}": ("surface.column", "#e5dfd2"),
    "Inset plates{background-color}": ("surface.inset", "#ffffff"),
    "Nav rail plate{background-color}": ("surface.rail", "#e5dfd2"),
    "QPushButton{background-color}": ("dialog.button.background", "#ffffff"),
    "QPushButton{background-color} (surface variant)": ("button.dialog.default.background", "#ffffff"),
    "QPushButton:hover{background-color} (surface variant)": ("button.dialog.default.background.hover", "#f7f4ed"),
    "QPushButton:pressed{background-color} (surface variant)": ("button.dialog.default.background.pressed", "#ddd5c4"),
    "QPushButton:disabled{background-color} (surface variant)": ("button.dialog.default.background.disabled", "#efece5"),
    # The toolkit's `surface` variant paints its stroke from `button.dialog.default.border`; the light table mapped
    # only the FILL, so every button kept FLUENT's 12 %-black hairline (#fdfdfb on white, 1.02:1) - no edge at all.
    "QPushButton{border} (surface variant)": ("button.dialog.default.border", "#cfc7b7"),
    "QPushButton:hover{background-color}": ("dialog.button.hover", "#f7f4ed"),
    "QPushButton:checked / :disabled{background-color}": ("button.toggle.background.checked", "#e8e2d6"),
    "QPlainTextEdit / QTextEdit{background-color}": ("surface.list", "#ffffff"),
    "QComboBox{background-color} (toolkit field token)": ("surface.background", "#ffffff"),
    "QLineEdit / dialog inputs{background-color}": ("dialog.input.background", "#ffffff"),
    "QLineEdit / dialog inputs{border}": ("input.border.thin", "#bdb5a6"),
    # The general page's hairline rows are a `SurfacePanel` painted from `dialog.border` (not a QSS border), and the
    # tab strip's separator reads `separator.color`: both were FLUENT's #e5e5e5 on paper (1.07:1), i.e. "rows without
    # separators" in the user's report.
    "QFrame HLine / row separators{background-color}": ("dialog.border", "#cfc7b7"),
    "QTabBar separator{color}": ("separator.color", "#cfc7b7"),
    # --- text ----------------------------------------------------------------------------------------------
    "QLabel / QLineEdit / QPushButton{color}": ("dialog.text", "#1b1d21"),
    # The MUTED caption (the run card's phase word, the queue's Exports/Properties/Status band) asks for
    # One step darker than the first answer (#5f5a51, measured 2026-12-09): the phase word now sits on the COLUMN plate
    # (#e5dfd2), not on a white card, and the rendered ink blended to 4.46:1 - under AA. The token carries the margin
    # (#575147 -> 5.19:1 on that plate, 7.86:1 on white), because a caption that cannot be read is not a caption.
    # `label.text.muted`, a token this table never named - so it painted FLUENT_LIGHT's 50 % grey (#7f7f7f) on a white
    # card: 3.49:1 measured on the phase word, below AA for a 12 pt label, which reads as "a caption that is not there"
    # on paper. Both tables name the token; this is the warm half of it.
    "muted caption{color}": ("label.text.muted", "#575147"),
    # --- controls -----------------------------------------------------------------------------------------
    # The toolkit checkbox paints its OUTLINE from `checkbox.border` and its tick from `checkbox.check`; the old rule
    # named `dialog.border` (a token the painter never reads) and copied the dark tick, so the checked box was a white
    # glyph on a 16 %-blue wash (`#2a82daff` is Qt's #aarrggbb - alpha 0x2a - not #rrggbbaa).
    "QCheckBox::indicator{border}": ("checkbox.border", "#1b1d21"),
    "QCheckBox::indicator::checked{background-color}": ("checkbox.background.checked", "#00ffffff"),
    "QCheckBox::indicator::checked{image}": ("checkbox.check", "#1b1d21"),
    "QProgressBar::chunk{background-color}": ("accent", "#134b8f"),
    "QProgressBar{background-color}": ("slider.track.background", "#e8e3d8"),
    "#progressBar{background-color}": ("progress.track.background", "#cfc7b7"),
    # The application tooltip bubble paints its PLATE from `surface.background`, not from `tooltip.background` - the
    # supervisort's note that the light table's dark `tooltip.background` would be the bubble's plate is wrong, and
    # keeping it dark beside `tooltip.text` #f7f5f0 is what painted white ink on the WHITE bubble.
    "QPushButton::toolTip / menus{background-color}": ("tooltip.background", "#ffffff"),
    "QToolTip{color}": ("tooltip.text", "#1b1d21"),
    "QToolTip{border}": ("tooltip.border", "#cfc7b7"),
# --- toolkit tokens RVE did not name (measured 2026-12-09, research cell rve-token-gap) --------------------------
#
# The toolkit ships 137 palette tokens; this table named 39 of them and every other one fell back to FLUENT's default.
# Two of those defaults were measurably on screen: `#2b2b2b` (up to 3.14% of the Process page) and `#263844`. A token
# nobody states is not "the toolkit's business" - it is a colour in the app that no one chose.
#
# The rows below are the tokens that a widget RVE actually BUILDS reads (46 survive the intersection; 12 of them were
# FLUENT pins that change nothing, so they are not listed). Everything not listed paints no RVE widget: 23 tokens belong
# to widgets this app never constructs (Switch, TextListWidget, SidebarNavList, flyouts, the colour dialog, the custom
# title bar) and 29 have no paint read at all (the dead `button.default`/`button.primary` families and the menu/flyout
# literals).
#
# Roles are the original 2.4.x ladder: controls `#2c313c`, page `#16191d`, window body `#1f232a`, hover `#343b47`,
# checked/selected `#676e7b`, ink `#ffffff`; a toolkit-only affordance (focus ring, caret selection) keeps FLUENT.

    # hairline inside cards/lists (the page's own HLine rule stays white)
    "separator.color (toolkit token)": ("separator.color", "#cfc7b7"),
    # row hover
    "list_item.background.hover (toolkit token)": ("list_item.background.hover", "#f7f4ed"),
    # control hairline
    "input.border.thin (toolkit token)": ("input.border.thin", "#bdb5a6"),
    # field underline family: solid steps on the input plate (no token = alpha-60 button-edge fallback)
    "input.underline (toolkit token)": ("input.underline", "#bdb5a6"),
    "input.underline.focused (toolkit token)": ("input.underline.focused", "#134b8f"),
    "input.underline.disabled (toolkit token)": ("input.underline.disabled", "#cfc7b7"),
    # toggle hover
    "button.toggle.background.hover (toolkit token)": ("button.toggle.background.hover", "#f7f4ed"),
    # field text
    "input.text (toolkit token)": ("input.text", "#1b1d21"),
    # disabled field text
    "input.text.disabled (toolkit token)": ("input.text.disabled", "#a9a49b"),
    # toggled (checked)
    "button.toggle.background.pressed (toolkit token)": ("button.toggle.background.pressed", "#ddd5c4"),
    # checkbox hover
    "checkbox.background.hover (toolkit token)": ("checkbox.background.hover", "#f7f4ed"),
    # checkbox checked
    "checkbox.background.pressed (toolkit token)": ("checkbox.background.pressed", "#ddd5c4"),
    # checkbox label
    "checkbox.text (toolkit token)": ("checkbox.text", "#1b1d21"),
    # disabled checkbox label
    "checkbox.text.disabled (toolkit token)": ("checkbox.text.disabled", "#a9a49b"),
    # the toolkit's OWN field token (combos, line edits)
    "input.background (toolkit token)": ("input.background", "#ffffff"),
    # queue row with keyboard focus
    "Queue row selection{background-color}": ("queue.row.selected", "#e8e3d8"),
    "Overlay control plate{background-color}": ("overlay.plate", "#ece7db"),
    "Run card fps chip{background-color}": ("card.chip.background", "#f7f4ed"),
    "list_item.background.focused (toolkit token)": ("list_item.background.focused", "#ddd5c4"),
    # menu row text
    "menu.text (toolkit token)": ("menu.text", "#1b1d21"),
    # toast text
    "toast.text (toolkit token)": ("toast.text", "#1b1d21"),
    # button hairline
    "button.dialog.default.border (toolkit token)": ("button.dialog.default.border", "#cfc7b7"),
    # checked + hover
    "button.toggle.background.checked.hover (toolkit token)": ("button.toggle.background.checked.hover", "#ddd5c4"),
    # disabled toggle
    "button.toggle.background.disabled (toolkit token)": ("button.toggle.background.disabled", "#e8e2d6"),
    # rich-text table hairline
    "help.separator (toolkit token)": ("help.separator", "#cfc7b7"),
    # disabled field plate
    "input.background.disabled (toolkit token)": ("input.background.disabled", "#efece5"),
    # field hover
    "input.background.hover (toolkit token)": ("input.background.hover", "#f7f4ed"),
    # disabled control hairline
    "input.border.thin.disabled (toolkit token)": ("input.border.thin.disabled", "#cfc7b7"),
    # text engine ink
    "label.text (toolkit token)": ("label.text", "#1b1d21"),
    # menu row hover
    "menu.background.hover (toolkit token)": ("menu.background.hover", "#f7f4ed"),
    # disabled menu row
    "menu.text.disabled (toolkit token)": ("menu.text.disabled", "#a9a49b"),
    # progress chunk (the original's QProgressBar::chunk is white)
    "progress.fill (toolkit token)": ("progress.fill", "#134b8f"),
    # progress caption
    "progress.text (toolkit token)": ("progress.text", "#1b1d21"),
    # overlay scrollbar handle: RVE now owns these tokens (previously fell through to FLUENT's defaults). Kept at the
    # toolkit's light alpha ramp so the bar reads as an overlay over any surface; change here / ThemeManager.set_color
    # to restyle dynamically.
    "Overlay scrollbar handle{background-color}": ("scrollbar.handle", "#46000000"),
    "Overlay scrollbar handle hover{background-color}": ("scrollbar.handle.hover", "#64000000"),
    # tooltip plate edge
    "tooltip.border (toolkit token)": ("tooltip.border", "#cfc7b7"),

}

#: The colour the DARK look puts behind a picture: the preview pane's own dark plate, one step below the page it sits on
#: (#16191d), so an empty pane reads as a recessed well and a video reads as a lit picture in a dark room.
#:
#: The LIGHT look does NOT use it. A dark matte inside a paper app was the user's report of 2026-12-05 ("сделай
#: превьюверу светлую тему") - the whole previewer still read dark inside a light window. In light the pane follows the
#: theme's own page surface (see :func:`picture_surface_colour`); only the picture's own pixels are theme-independent.
PICTURE_MATTE = "#1f232a"


def _look_tokens(look: dict[str, tuple[str, str]]) -> dict[str, str]:
    return {token: hex_value for _rule, (token, hex_value) in look.items()}


TOKENS: dict[str, str] = _build_tokens()
TOKENS_LIGHT: dict[str, str] = _look_tokens(LOOK_LIGHT)

#: The two looks this app ships. `dark` is the original (2026-11-21), `light` is the paper one.
THEMES: tuple[str, ...] = ("dark", "light")
DEFAULT_THEME: str = "dark"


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
    instead of `#808080` and an "unknown theme token" log line. A token RVE DOES name must exist in the base palette -
    that check is what caught the two hover/checked keys the old table asked for in vain.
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
      and the transport's ghost glyphs are picked against it (``preview/controls.glyph_ink``);
    * **light** - the theme's page surface (`surface.page`), i.e. the paper the page around the pane is painted on.
      Keeping the matte here is what made the previewer read dark inside a paper app (measured 2026-12-05).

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
        # The pane and the plate around it are ONE surface. The plate is `dialog.background`; a pane on the page's beige
        # inside a white plate showed its square corners cutting the plate's rounded edge (measured 2026-12-10 on the
        # Process page: a #ece7db pane inside a #ffffff plate). Matching the plate makes the corners invisible the way
        # they already are in the dark look, where both are #1f232a. The picture's own pixels are untouched.
        return TOKENS_LIGHT.get("dialog.background", TOKENS_LIGHT.get("surface.page", PICTURE_MATTE))
    return PICTURE_MATTE


def stored_theme() -> str:
    """The theme the settings file asks for - the ONE value `main()` needs before a window exists."""
    try:
        from ..settings.settings_store import Settings, validate_theme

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
    """Register BOTH looks, apply the chosen one, and return the applied lines (provenance -> token = value).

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
    return [f"{rule} -> {token} = {hex_value}" for rule, (token, hex_value) in LOOK.items()]
