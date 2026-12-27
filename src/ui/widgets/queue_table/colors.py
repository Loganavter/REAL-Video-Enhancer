"""Resolved row palette read from the active toolkit theme tokens."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor

# =====================================================================================================================
# the row widget: one Button, every painted part a region of it
# =====================================================================================================================


@dataclass(frozen=True)
class QueueRowColors:
    """The QColors a row paints with.

    A `ButtonRow.color` is a QColor taken once (a `Text(color_token=...)` would follow the theme by itself, a row does
    not), so the page resolves these from the palette and restates them when the theme or the scale moves.
    """

    label: QColor | None = None
    muted: QColor | None = None
    accent: QColor | None = None
    selected: QColor | None = None
    thumb_bg: QColor | None = None
    badge_bg: QColor | None = None
    #: The plate ONE of the row's two sub-controls paints under the pointer (`button.toggle.background.hover` is the
    #: toolkit's own hover fill): the folder glyph and the "..." only. The row itself paints nothing under the
    #: pointer - the plate region carries the SELECTION colour and no hover at all (measured 2026-12-02).
    hover: QColor | None = None
    #: The "..." at rest wears a NORMAL button's plate, not a ghost ((measured 2026-12-03)
    #: цвета обычной кнопки"*). `dialog.button.background` is exactly the token a `QPushButton` paints its face with in
    #: this app's theme (`toolkit_theme.py` maps it), so the glyph sits on the same plate as every ordinary button.
    menu_bg: QColor | None = None


def queue_row_colors(*, surface_token: str | None = "dialog.background") -> "QueueRowColors":
    """The app's palette for a queue row, read from the toolkit tokens - ONE mapping for both hosts.

    `surface_token` is the ground the rows sit on: the tab's own `dialog.background`, or `None` for the card,
    whose plate is the host's `surface.list`. The selection and badge plates are picked as steps CLEAR of
    that ground (and of each other): the shipped selected step IS the card's ground in the dark look, so at
    the card's ground the resolver steps up a rung instead - each host gets a selection plate that reads on
    its own underlay (measured 2026-12-13: card selected plate RGB == card surface RGB).

    A `ButtonRow.color` is a QColor taken once (a `Text(color_token=...)` would follow the theme by itself, a row cannot),
    so the palette has to be resolved somewhere and restated when the theme moves. It used to be the General page's
    private call, which meant the CARD had colours and the TAB did not - the same widget in two hosts with two looks.
    Both hosts call this now, and `RenderQueueTable` re-resolves it on `theme_changed` (it is a QObject, so the
    connection dies with it).

    Absent toolkit (a bare unit test) or an uninstalled palette answers the plain defaults: a row paints in the
    theme's own text colour instead of failing to build.

    THE BADGE'S PLATE IS ITS OWN COLOUR, not the selection's ((measured 2026-12-02)
    процентов пока не выбрать весь элемент целиком выделением"*). It used to borrow `list_item.background.focused`,
    which is ALSO `selected` here and is tuned for `list_item.background.normal` (#383838) - on RVE's surfaces
    (#1f232a / #2c313c) that chip was a couple of luminance steps from the row and therefore invisible, and under the
    selection plate it was the very same colour, so the only plate ever seen under a percent was the ROW's. The badge
    takes a step clear of the host ground and of the selection plate (see the surface step above), so the
    chip stays a chip in every state, on either host.
    """
    try:
        from sli_ui_toolkit.theme import ThemeManager
    except Exception:  # pragma: no cover - the toolkit is a hard dependency in the app; a double may lack it
        return QueueRowColors()
    manager = ThemeManager.get_instance()

    def token(name: str) -> QColor | None:
        try:
            colour = manager.try_get_color(name)
        except Exception:  # pragma: no cover - a manager without a theme installed
            return None
        return QColor(colour) if colour is not None else None

    def stepped(candidates: list[str], taken: list[QColor | None]) -> QColor | None:
        """First candidate clearing every taken colour by a lightness step; the last resolvable as fallback."""
        fallback = None
        for name in candidates:
            colour = token(name)
            if colour is None:
                continue
            fallback = colour
            if all(other is None or abs(colour.lightness() - other.lightness()) >= 8 for other in taken):
                return colour
        return fallback

    ground = token(surface_token) if surface_token else token("surface.list")
    # The row's OWN selection surface: one token, one meaning per host ground (see the docstring). Two widgets
    # painted this before and a change for one repainted the other.
    selected = stepped(["queue.row.selected", "dialog.button.hover", "button.toggle.background.pressed"], [ground])
    # The badge's own chip: a step clear of the ground AND of the selection plate (see the docstring).
    badge_bg = stepped(["dialog.button.hover", "button.toggle.background.pressed",
                        "list_item.background.focused"], [ground, selected])

    return QueueRowColors(
        label=token("dialog.text"),
        muted=token("label.text.muted"),
        accent=token("accent"),
        selected=selected or token("list_item.background.focused"),
        thumb_bg=token("dialog.background"),
        badge_bg=badge_bg or token("dialog.background"),
        # The plate the whole row lights up under the pointer (`button.toggle.background.hover` is the toolkit's own
        # hover fill) - the only region that paints a background on hover.
        hover=token("button.toggle.background.hover"),
        # A NORMAL button's face (the `QPushButton` mapping above), so the "..." reads as a button and not as a ghost.
        menu_bg=(token("dialog.button.background") or token("dialog.background")),
    )
