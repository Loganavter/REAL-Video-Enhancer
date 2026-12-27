"""The action catalog: one spec per control, and nothing else decides how a control is wired.

Owner direction (2026-11-25): *"заранее продумай архитектуру всех этих кнопок чтобы они не через магию работали, а
через профессиональный паттерн."* The pattern is a registry. Every control is one `ActionSpec`, and adding a control
means adding a spec here plus (when it is a new verb) one dispatch case in `PreviewController` - never a lambda in a
third file, never a `setEnabled` in a signal handler.

An `ActionSpec` carries what a widget needs (`text`, `tip`, `icon`, `checkable`, `group`, `hold`, `bar`) and what the
state decides (`visible_when`, `checked_when`, `icon_when`); whether its VERB may run is not a field - `enabled_for`
asks `verbs.can_run` (W3.5). The view builds the widgets from these specs once; `PreviewControls.set_state` walks the
same list to apply the predicates in one pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

from PySide6.QtGui import QColor, QIcon

from sli_ui_toolkit.widgets import Button, Layer

from ...ui.theme.toolkit_theme import BARE_VARIANT
from ...ui.text import i18n

from ..state import PreviewCommand, PreviewState
from ..verbs import can_run

#: The app's own SVG set (compiled into `resources_rc`): the same icons the page's buttons carry.
ICON_PREFIX = ":/icons/icons/"

TOP = "top"
BOTTOM = "bottom"


def _key(text: str) -> str:
    """Mark an English source string as the reference label whose pack key is stated beside it."""
    return text


def icon(name: str) -> QIcon:
    """The app's glyph as a THEMED VECTOR: `QIcon(path)` answers every size with its own raster size (asked 48, got 24),
    which is how a glyph ends up small inside its control (measured 2026-12-05). The resolver renders at the requested size
    and tints with the theme ink; `themed_glyph` then applies the bar's own ink on top."""
    from ...ui.theme.icons import themed_icon

    return themed_icon(f"{ICON_PREFIX}{name}.svg")



@dataclass(frozen=True)
class ActionSpec:
    """One control: its identity, its verb, and the state predicates that decide how it paints.

    Enablement is deliberately NOT a field: `enabled_for` asks `verbs.can_run` for the spec's verb, so a control cannot
    carry a second gate of its own (W3.5). `visible_when`/`checked_when`/`icon_when` stay because they are about the
    control's look, not about whether its verb may run.
    """

    id: str
    command: PreviewCommand
    value: object = None
    text: str = ""
    tip: str = ""
    #: Semantic pack keys resolved through `i18n` when the control is built/retranslated.
    text_key: str = ""
    tip_key: str = ""
    icon: QIcon | None = None
    icon_size: int = 16
    #: toggle buttons carry `value` to the command; a plain button emits its command on release.
    checkable: bool = False
    #: exclusive visual group (the toolkit's `ButtonGroup` is a container; the exclusivity is a `QButtonGroup`).
    group: str | None = None
    #: the keyboard route for the verb (the pane's `WidgetShortcut`; the slider keeps its own arrows).
    shortcut: str | None = None
    variant: str = "surface"
    #: DESIGN px, and `icon_size` below too: `Button` resolves both through `scaled_px()` itself, so this file must
    #: never pre-scale them (the same rule as the shell's `NAV_ICON_PX`, `shell/window.py:73-80`). Width 0 lets the
    #: toolkit size the button from its content (text buttons).
    size: tuple[int, int] = (0, 30)
    bar: str = TOP
    #: overflow order: the HIGHEST priority survives a narrow pane; lower ones collapse into the "…" menu.
    priority: int = 0
    visible_when: Callable[[PreviewState], bool] | None = None
    checked_when: Callable[[PreviewState], bool] | None = None
    #: the glyph follows the state (a player's play/pause button: the icon is the ACTION a press performs).
    icon_when: Callable[[PreviewState], QIcon | None] | None = None


#: The catalog. One list for both bars: `bar` puts a control in the picture's top row or the transport below it.
ACTIONS: tuple[ActionSpec, ...] = (
    # The glyph boxes are OPTICAL sizes: the bundled 24-unit viewBox carries 3 units of inset per side, so a 24 px
    # box paints ~20 px of ink (the earlier 20 px box painted 16 px, visibly smaller than the 12 px labels beside it
    # and smaller than the same controls on Linux where the glyphs read at their full size (measured 2026-12-19).
    ActionSpec(
        id="mode_single", command=PreviewCommand.SET_MODE, value="single", tip=_key("Single picture (1)"),
        tip_key="ui.preview.actions.tip_mode_single",
        icon=icon("square"), icon_size=24, checkable=True, group="view_mode", variant="ghost", bar=TOP, size=(30, 30), priority=70,
        shortcut="1",
        visible_when=lambda s: s.has_pair,
        checked_when=lambda s: s.mode == "single",
    ),
    ActionSpec(
        id="mode_sbs", command=PreviewCommand.SET_MODE, value="sbs", tip=_key("Side by side: source | result (2)"),
        tip_key="ui.preview.actions.tip_mode_sbs",
        icon=icon("columns"), icon_size=24, checkable=True, group="view_mode", variant="ghost", bar=TOP, size=(30, 30), priority=70,
        shortcut="2",
        visible_when=lambda s: s.has_pair,
        checked_when=lambda s: s.mode == "sbs",
    ),
    ActionSpec(
        id="mode_split", command=PreviewCommand.SET_MODE, value="split", tip=_key("Split: source left of the divider (3)"),
        tip_key="ui.preview.actions.tip_mode_split",
        icon=icon("divide-square"), icon_size=24, checkable=True, group="view_mode", variant="ghost", bar=TOP, size=(30, 30), priority=70,
        shortcut="3",
        visible_when=lambda s: s.has_pair,
        checked_when=lambda s: s.mode == "split",
    ),
    ActionSpec(
        id="zoom_out", command=PreviewCommand.ZOOM_OUT, tip=_key("Zoom out (-)"), tip_key="ui.preview.actions.tip_zoom_out",
        icon=icon("zoom-out"),
        icon_size=20, variant=BARE_VARIANT, group="zoom", bar=TOP, size=(28, 30), priority=30,
        shortcut="-",
    ),
    # The two captions inside the zoom capsule: a WORD beside the glyphs is what lets the row state the fitted
    # scale instead of only nudging it (`Fit` / `1:1`, measured 2026-12-09 - the bare row lost the two verbs). The four
    # members wear the stage ribbon's `bare` variant, so the capsule's plate is the only surface under them.
    ActionSpec(
        id="zoom_fit", command=PreviewCommand.ZOOM_FIT, text=_key("Fit"), tip=_key("Fit the picture to the pane (0)"),
        text_key="ui.preview.actions.text_zoom_fit", tip_key="ui.preview.actions.tip_zoom_fit",
        checkable=True, group="zoom", variant=BARE_VARIANT, bar=TOP, size=(0, 30), priority=40,
        checked_when=lambda s: s.zoom_fit, shortcut="0",
    ),
    ActionSpec(
        id="zoom_one", command=PreviewCommand.ZOOM_ONE, text=_key("1:1"), tip=_key("One source pixel per screen pixel (9)"),
        text_key="ui.preview.actions.text_zoom_one", tip_key="ui.preview.actions.tip_zoom_one",
        checkable=True, group="zoom", variant=BARE_VARIANT, bar=TOP, size=(0, 30), priority=40,
        shortcut="9",
        checked_when=lambda s: (not s.zoom_fit) and abs(float(s.zoom) - 1.0) < 1e-3,
    ),
    ActionSpec(
        id="zoom_in", command=PreviewCommand.ZOOM_IN, tip=_key("Zoom in (+)"),
        tip_key="ui.preview.actions.tip_zoom_in", icon=icon("zoom-in"),
        icon_size=20, variant=BARE_VARIANT, group="zoom", bar=TOP, size=(28, 30), priority=30,
        shortcut="Shift+=",   # the "+" key on a US layout; the pane also takes bare "="
    ),
    ActionSpec(
        id="step_back", command=PreviewCommand.STEP_BACK, tip=_key("One frame back (,)"),
        tip_key="ui.preview.actions.tip_step_back", icon=icon("skip-back"),
        icon_size=20, variant="ghost", bar=BOTTOM, size=(28, 32), priority=50, shortcut=",",
    ),
    ActionSpec(
        id="play", command=PreviewCommand.PLAY_PAUSE, tip=_key("Play / pause"),
        tip_key="ui.preview.actions.tip_play",
        icon=icon("play"), icon_size=22, bar=BOTTOM, size=(36, 36), priority=100,
        shortcut="Space",
        icon_when=lambda s: icon("pause") if s.playing() else icon("play"),
    ),
    ActionSpec(
        id="step_forward", command=PreviewCommand.STEP_FORWARD, tip=_key("One frame forward (.)"),
        tip_key="ui.preview.actions.tip_step_forward", icon=icon("skip-forward"),
        icon_size=20, variant="ghost", bar=BOTTOM, size=(28, 32), priority=50, shortcut=".",
    ),
)


def actions_for(bar: str) -> tuple[ActionSpec, ...]:
    """The specs of one bar, in catalog order."""
    return tuple(spec for spec in ACTIONS if spec.bar == bar)


#: The play control's plate is a toolkit VARIANT, not a stored colour: a variant's `resolve_bg` is called by the
#: painter on every paint, with the state it is about to draw, so it reads the accent token the theme has NOW.
PLAY_PLATE_VARIANT = "rve_play_plate"

#: A bar MEMBER's plate: the page ground. The capsule behind it is the standalone button's fill
#: (`button.dialog.default.background`), so the member must be the OTHER colour of the pair - the user's rule
#: (2026-12-07: "верни цвет подложки у групп кнопок, и тогда смени цвет у самих кнопок").
BAR_MEMBER_VARIANT = "rve_bar_member"

#: Both member plates are FILLED members - the soft one only changes the rest colour, so every rule that asks "is this a
#: bar member?" (the checked wash, the hover wash, the glyph ink) reads this pair, never one name.
MEMBER_VARIANTS = (BAR_MEMBER_VARIANT, "rve_bar_member_soft")

#: The SOFT sibling, used by the view-mode capsule: the same member at REST, mixed half-way to the capsule's own plate,
#: so the group reads as one soft shape instead of three tiles sitting on a plate (measured 2026-12-09). Hover, press
#: and checked keep the hard palette, so the marks stay as loud as they were.
SOFT_BAR_MEMBER_VARIANT = "rve_bar_member_soft"

#: The transport strip's and the capsules' ground, in both bars: `overlay.plate`, the toolkit's role for a plate laid
#: over content that is not the page. It cannot be a button's fill - a `surface` member paints that very token, so the
#: plate and its members would be one colour (and in the light look the picture pane is white too - measured 2026-12-10).
BAR_PLATE_TOKEN = "overlay.plate"
BAR_PLATE_BORDER_TOKEN = "button.dialog.default.border"


def bar_member_palette(theme_manager=None):
    """The member's plate per state: the PAGE GROUND, with the app's own wash for hover and press.

    Not `derive_custom_palette`: that derivation is written for an ACCENT seed (it tints a surface from a saturated
    colour), and fed the light page it inverted - the light look's members came out dark and the glyph ink flipped to
    white on beige. The idle plate is the token itself, and hover/press are the token blended a little toward the text
    colour, which is the relationship the rest of the app already uses (`list_item.background.hover`).
    """
    from sli_ui_toolkit.theme import ThemeManager

    manager = theme_manager or ThemeManager.get_instance()
    base = QColor(manager.get_color("surface.page"))
    # The INK a wash blends toward, from the theme's own text token. `text.primary` is not in this theme's palette and
    # asking for it (or for a bare "text") logged `unknown theme token: text` on every paint (user's log, 2026-12-07) -
    # the token that exists is `dialog.text`, with the label's muted tone as the fallback.
    ink = manager.try_get_color("dialog.text") or manager.try_get_color("label.text.muted") or base.darker(200)

    def blend(amount: float) -> QColor:
        return QColor(
            round(base.red() + (ink.red() - base.red()) * amount),
            round(base.green() + (ink.green() - base.green()) * amount),
            round(base.blue() + (ink.blue() - base.blue()) * amount),
        )

    # The three states a bar member must show on a light ground: hover is a visible wash (6 % was invisible on beige),
    # the ACTIVE control is DARKER than the rest (measured 2026-12-07), and press is the deepest, sitting between them.
    # The CHECKED base is deeper than the visual target on purpose: the toolkit's checked layer stacks its own light
    # overlay over a member's custom plate (measured: a 0.16 base painted #efebe1, LIGHTER than the idle #ece7db), so
    # the base is chosen until the PAINTED result darkens. `test_the_bar_shows_hover_and_the_active_control_as_a_darkening`
    # measures the pixels, not these numbers.
    return SimpleNamespace(
        normal=QColor(base),
        hover=blend(0.12),
        checked=blend(0.34),
        checked_hover=blend(0.42),
        pressed=blend(0.40),
        disabled=QColor(base),
    )


def _bar_member_plate(states, theme_manager) -> QColor:
    """The painter hook: the toolkit calls it with the states it is about to draw.

    CHECKED is a state like the others, and it is the one the user reads as "the active control": darker than its
    neighbours, not marked by an outline (the ring was removed with the ghost look). A checked member under the pointer
    doubles the darkening so a hover on the active mode still answers.
    """
    from sli_ui_toolkit.widgets import ButtonState

    palette = bar_member_palette(theme_manager)
    if ButtonState.DISABLED in states:
        return palette.disabled
    if ButtonState.PRESSED in states:
        return palette.pressed
    if ButtonState.CHECKED in states:
        return palette.checked_hover if ButtonState.HOVERED in states else palette.checked
    if ButtonState.HOVERED in states:
        return palette.hover
    return palette.normal


def _soft_bar_member_plate(states, theme_manager) -> QColor:
    """The SOFT capsule's member at REST: its own plate mixed half-way to the capsule's, so the group reads as one soft
    shape.

    Only the rest state softens: hover, press and checked answer through `_bar_member_plate`, because the marks an
    interaction paints must stay as loud as they were (the user asked for softer colours in the NORMAL state).
    """
    from sli_ui_toolkit.widgets import ButtonState

    if states & {ButtonState.HOVERED, ButtonState.PRESSED, ButtonState.CHECKED}:
        return _bar_member_plate(states, theme_manager)
    palette = bar_member_palette(theme_manager)
    base = palette.normal
    plate = theme_manager.try_get_color(BAR_PLATE_TOKEN)
    if plate is None or not plate.isValid():
        return base
    return QColor(round((base.red() + plate.red()) / 2),
                  round((base.green() + plate.green()) / 2),
                  round((base.blue() + plate.blue()) / 2))


def _register_bar_member_variant() -> None:
    """Register the member plates - the hard one and its soft sibling (idempotent: the registry is keyed by name)."""
    from sli_ui_toolkit.widgets import VariantSpec, register_variant

    register_variant(VariantSpec(BAR_MEMBER_VARIANT, "button.dialog.default", resolve_bg=_bar_member_plate))
    register_variant(VariantSpec(SOFT_BAR_MEMBER_VARIANT, "button.dialog.default", resolve_bg=_soft_bar_member_plate))


def play_plate_palette(theme_manager=None):
    """The play control's plate per state, derived from the live accent token.

    `Button.set_background_color()` takes a `QColor` and stores it as a token override, so the old call here froze the
    theme the button was built under while `glyph_ink` (`preview/widgets/controls.py`) re-read the accent on every paint -
    after a switch the glyph and its plate came from two different themes. This is the same "surface" custom-background
    tint the toolkit derived for that override, but the seed is read from the theme manager when the painter asks.
    """
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import derive_custom_palette

    manager = theme_manager or ThemeManager.get_instance()
    return derive_custom_palette(QColor(manager.get_color("accent")), "surface")


def _play_plate(states, theme_manager) -> QColor:
    """The play plate's painter hook: the toolkit calls it with the states it is about to draw."""
    from sli_ui_toolkit.widgets import ButtonState

    palette = play_plate_palette(theme_manager)
    if ButtonState.DISABLED in states:
        return palette.disabled
    if ButtonState.PRESSED in states:
        return palette.pressed
    if ButtonState.HOVERED in states:
        return palette.hover
    return palette.normal


def _register_play_plate_variant() -> None:
    """Register the paint-time plate variant (idempotent: the toolkit registry is a dict keyed by name)."""
    from sli_ui_toolkit.widgets import VariantSpec, register_variant

    register_variant(VariantSpec(PLAY_PLATE_VARIANT, "button.dialog.default", resolve_bg=_play_plate))


def build_button(spec: ActionSpec, parent=None, *,
                 corner_radii: tuple[int, int, int, int] | None = None,
                 extra_layers: list[Layer] | None = None) -> Button:
    """One toolkit Button from one spec. No QSS, no stock widget: the toolkit owns the visuals.

    The spec's `size` and `icon_size` are DESIGN px and are handed to `Button` untouched: the toolkit multiplies them
    (`setFixedSize(scaled_px(w), scaled_px(h))`, `scaled_px(ctx.region_icon_size_px)`) and re-applies the design values
    on every `scale_changed`. Pre-scaling here made a 30 px mode button 120 device px at factor 2.0 instead of 60
    (measured 2026-11-28).

    `corner_radii` (design px, tl/tr/br/bl) nests the button into its group capsule; `extra_layers` are the toolkit's
    own paint hooks, used for the checked ring.

    A control emits exactly ONE verb: a toggle emits its command when it is checked (the family unchecks the rest), and
    a plain button on release. There is no hold/press-and-release pair any more - the compare is the pane's LMB gesture
    (`VideoPreviewSurface.mousePressEvent`), not a bar button (measured 2026-11-25).
    """
    width, height = spec.size
    variant = spec.variant
    if variant in (BAR_MEMBER_VARIANT, SOFT_BAR_MEMBER_VARIANT):
        # The member plate is PAINT-TIME (derived from `surface.page` per state), so it must be registered before the
        # first button is built - otherwise the toolkit falls back to `default` and the member paints the plate's fill.
        _register_bar_member_variant()
    if spec.id == "play":
        # The transport's one accent control. Its plate must follow a live theme switch like its glyph does, so it is a
        # variant the PAINTER resolves from the accent token (idle/hover/pressed/disabled from the same tint the toolkit
        # derived for `set_background_color`); nothing theme-derived is stored on the button.
        _register_play_plate_variant()
        variant = PLAY_PLATE_VARIANT
    button = Button(
        icon=spec.icon,
        text=i18n.translate(spec.text_key or spec.text),
        toggle=spec.checkable,
        variant=variant,
        icon_size=spec.icon_size,
        size=(width, height),
        corner_radii=corner_radii,
        extra_layers=extra_layers,
        parent=parent,
    )
    if spec.tip:
        # The app installs the toolkit's tooltip filter at start-up (`install_application_tooltips`), so this string is
        # rendered by the toolkit's own tooltip system - no hand-rolled tooltip widget.
        button.setToolTip(i18n.translate(spec.tip_key or spec.tip))
    # A stable name for the control channel and the tests: `preview_<id>` addresses the button without coordinates.
    button.setObjectName(f"preview_{spec.id}")
    return button


def retranslate_action_button(button: Button, spec: ActionSpec) -> None:
    """Restate one built control's text and tooltip in the language in force, keeping the widget and its state."""
    button.setText(i18n.translate(spec.text_key or spec.text))
    if spec.tip:
        button.setToolTip(i18n.translate(spec.tip_key or spec.tip))


def checked_for(spec: ActionSpec, state: PreviewState) -> bool:
    return bool(spec.checked_when(state)) if spec.checked_when is not None else False


def enabled_for(spec: ActionSpec, state: PreviewState) -> bool:
    """Whether the spec's button may be clicked: the ONE predicate's answer for its verb (W3.5)."""
    return can_run(spec.command, state, spec.value)


def visible_for(spec: ActionSpec, state: PreviewState) -> bool:
    return bool(spec.visible_when(state)) if spec.visible_when is not None else True
