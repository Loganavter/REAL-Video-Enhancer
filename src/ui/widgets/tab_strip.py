"""RVE's tab strips: one style, shared by every page that has tabs.

The process and settings pages paint their strips with the toolkit's painted-tab path (`painted_tabs=True`, no per-tab
child Button widgets); `TabStyle` states their plates, inks and geometry. `tab_button`/`TabButtonFactory` remain the
child-button compatibility path for the queue-properties dialog and the legacy strip tests.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy

from sli_ui_toolkit.widgets import Button, TabStyle

#: Height of a strip's row. The button is `TAB_INSET` shorter, which is the air under the plate.
TAB_HEIGHT = 34
TAB_INSET = 4


def tab_style() -> TabStyle:
    """The one strip style: flat buttons, a plate on the selected tab, a gap under the strip.

    The pages paint this strip in the toolkit's painted-tab path (no child tab Buttons); the style states both
    plates (resting/selected/hover) and the readable selected-ink guard so that path matches the child-button look.
    """
    return TabStyle(
        flat=True,
        border=False,
        gap=8,
        # The old host-built Button never applied a minimum width; keep painted natural widths identical.
        min_width=1,
        padding=12,
        spacing=4,
        radius=8,
        scroll_policy=Qt.ScrollBarPolicy.ScrollBarAsNeeded,
        reserve_scroll_row=True,
        selected_token="button.dialog.default.background.pressed",
        resting_token=TAB_RESTING_PLATE_TOKEN,
        hover_token="button.dialog.default.background.hover",
        selected_text_token=TAB_SELECTED_INK_TOKEN,
        selected_text_fallback_token=TAB_INK_TOKEN,
        selected_text_contrast=TAB_TEXT_BAR,
        tab_inset=TAB_INSET,
        painted_width_extra=0,
        # The RVE light look's control hairline (the app's `_SurfaceBorderFilter` gave every surface Button it).
        outline_token="button.dialog.default.border",
        outline_theme="light",
    )


def tab_button(text: str, tab_height: int, style) -> Button:
    """A tab as a plain toolkit button: rounded plate, its own checked state, its own height."""
    tab = Button(
        text=text or " ",
        toggle=True,
        variant="surface",
        size=(0, max(1, tab_height - TAB_INSET)),
        corner_radius=8,
        content_padding=(12, 4, 12, 4),
    )
    tab.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    return tab


# --- the strip's INK ---------------------------------------------------------------------------------------------
#
# A tab paints its WORD, and the word is a colour the strip owes the theme - the plate is the host's (`selected_token`)
# and the text is the widget style's `foreground_color`, which the toolkit's bar writes from `accent` for the SELECTED
# tab and leaves unset for the rest. One colour, two owners - and a chip whose word is the colour of the chip under it is
# a label nobody can read, which is the class of defect the owner reported on the Settings strip (2026-12-04).
#
# So the host states BOTH inks from tokens (`TabStripHost._paint_selection`), on every refresh - which is connected to
# the theme change - and the selected one is guarded: `accent` is RVE's FILL token (a progress chunk, white in the dark
# theme), so the selected chip's word is `accent` only while it still reads against the chip, and the theme's text ink
# otherwise. No colour literal lives here; both are token names.

#: A resting tab's PLATE. The original 2.4.2 look states `QTabBar::tab { background: #1f232a }` on a column of
#: `#2c313c`, i.e. an unselected chip is DARKER than the column it sits on; the toolkit's `surface` button would paint
#: `button.dialog.default.background` (#2c313c), which makes the chip the same colour as the column and the strip read
#: inverted against the original (measured 2026-12-09). In the light look the token is the paper white - the same plate
#: the chips already had there.
TAB_RESTING_PLATE_TOKEN = "dialog.background"
#: A resting tab's word - the theme's own text ink.
TAB_INK_TOKEN = "dialog.text"
#: A selected tab's word - the design's accent, kept only when it clears the bar against the selected plate.
TAB_SELECTED_INK_TOKEN = "accent"
#: WCAG AA for body text: the bar a tab's word is held to (a 12 pt label, not a decoration).
TAB_TEXT_BAR = 4.5


def _luminance(rgb) -> float:
    """Relative luminance of an (r, g, b) triple, WCAG 2.x (0..1)."""

    def channel(value) -> float:
        c = max(0.0, min(1.0, float(value) / 255.0))
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    red, green, blue = (channel(value) for value in rgb[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first, second) -> float:
    """WCAG contrast between two (r, g, b) triples."""
    one, other = _luminance(first), _luminance(second)
    lighter, darker = max(one, other), min(one, other)
    return (lighter + 0.05) / (darker + 0.05)


def readable_ink(plate, preferred, fallback, *, bar: float = TAB_TEXT_BAR):
    """``preferred`` when it clears ``bar`` against ``plate``, else ``fallback``.

    Pure on purpose (three tuples in, one out, no Qt): the guard that keeps a tab's word off its own plate is the part
    a palette move cannot verify, so it is stated as a function and pinned without a display.
    """
    if contrast_ratio(plate, preferred) >= bar:
        return preferred
    return fallback
