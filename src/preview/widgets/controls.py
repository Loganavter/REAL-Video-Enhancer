"""The two preview bars: floating tools over the picture, the transport in the letterbox.

Layout E (approved mockup, 2026-11-25; produced pill removed 2026-11-26):

* **top** - the three view modes and the zoom row (`-` Fit `1:1` `+`) are each a CAPSULE (one SurfacePanel behind the
  group's buttons). The three mode buttons wear the SAME rounded outline (one recipe for the group, user 2026-11-28),
  while the checked view mode wears its wash, so the current mode reads as a mark, not only as a fill. The zoom row
  keeps the nested recipe: its first/last buttons round their outer corners by the plate's radius minus its inset, so
  the capsule's corners share one shape. The compare is NOT a button: holding LMB on the picture is the gesture.
  (The row was bare for one day, 2026-12-08; its plate, stroke and Fit/1:1 captions came back on 2026-12-09.)
* **bottom** - video transport only: play/pause, step, content time `m:ss.mmm / m:ss.mmm`, and the scrubber - all on
  ONE plate (`SurfacePanel`), so nothing in the row paints on the picture (measured 2026-12-07). The members are the app's normal FILLED buttons, not ghosts (owner, same day, with a
  screenshot of the two top capsules: *"нужно сделать чтобы кнопки на этих контролах были не ghost, а обычного режима
  с заливкой"*), and the plate is the ground those fills read on (`BOTTOM_PLATE_TOKEN`). The run's own numbers (frame,
  percent, ETA, fps, status, elapsed) are the video-info pane's run card, not a repeat here.

Both bars are normal child widgets of the pane (the toolkit's time readout precedent: children of a `QRhiWidget`
composite above it). They sit in the pane's top/bottom inset and never in the middle. The overlay spans the pane but is
MASKED to the two bars, so the buttons take their presses and the picture's middle stays the pane's compare/pan.

`set_state(state)` is the ONE paint pass: it walks the catalog, applies `visible`/`enabled`/`checked` with signals
blocked (a state write must never look like a click), updates the time readout and hands the timeline its numbers.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QRegion, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QWidget

from sli_ui_toolkit.i18n import translatable_callback
from sli_ui_toolkit.managers import scaled_px
from sli_ui_toolkit.widgets import SurfacePanel
from sli_ui_toolkit.widgets import ButtonState, outline_width, rounded_rect_path
from sli_ui_toolkit.widgets import Button, ButtonFamily, Layer, Text

from ...ui.theme.weak_signals import connect_weak_slot

from .actions import (
    ACTIONS,
    ActionSpec,
    actions_for,
    build_button,
    checked_for,
    enabled_for,
    play_plate_palette,
    retranslate_action_button,
    visible_for,
)
from ..state import PreviewCommand, PreviewState
from .timeline import (FrameStepGuard, PreviewTimeline, _clock_only_change, format_content_time,
                       frame_step_for_event, not_ready, output_missing, output_unfinished)
from ..verbs import can_run
from ...ui.layout.layout_metrics import scale_layout
from ...ui.text import i18n
from .actions import (BAR_MEMBER_VARIANT, BAR_PLATE_BORDER_TOKEN, BAR_PLATE_TOKEN,
                      MEMBER_VARIANTS, SOFT_BAR_MEMBER_VARIANT)

#: Design px: the bars' inset from the pane edge, their gap, and their heights.
BAR_MARGIN = 12
BAR_GAP = 8
#: The top bar holds the group capsules, and a plate needs room for its pad above and below its buttons. It is one
#: design point taller than the 32 it was, on each side, so both backings grow by that point (measured 2026-11-28).
TOP_HEIGHT = 40
#: The transport row is one design point taller than the top bar: its tallest member is the 36 px play control, and the
#: plate keeps `CAPSULE_PAD` above and below it (36 + 2 * 5 = 46). A plate that is shorter than its content clips the
#: controls it is the backing of, so this number follows the play button, not the other way round.
BOTTOM_HEIGHT = 46
#: Design px: a group capsule's plate radius, the gutter between its buttons, and the pad it keeps around them.
#: `GROUP_INSET` is the gutter *and* the base of the radius nesting: a nested button's outer corner is the difference
#: `GROUP_RADIUS - GROUP_INSET`, so its arc shares the plate's centre and the corner stays even. `CAPSULE_PAD` is the
#: plate's own padding - one design point more than the gutter, so each plate is `2 * scaled_px(1)` wider and taller
#: than with the old pad while the buttons keep their size (measured 2026-11-28).
GROUP_RADIUS = 10
GROUP_INSET = 2
#: The plate's padding around its buttons. It is NOT the gutter: `GROUP_INSET` keeps the buttons apart, `CAPSULE_PAD`
#: is the reserve between the buttons and the plate's edge. (measured 2026-11-28) - 3 design px read as "exactly
#: fitting" (a 30 px button left 1 px inside a 34 px bar), so the reserve is 5 and `TOP_HEIGHT` grew with it.
CAPSULE_PAD = 5
NESTED_RADIUS = GROUP_RADIUS - GROUP_INSET

#: The transport row's plate: the same ground the top capsules wear, not a capsule of its own.
#:
#: The pair (plate, member fill) has to READ: the members paint `BAR_MEMBER_VARIANT` themselves, so the plate can never
#: be that token - the two halves would be one colour. The plate is `overlay.plate` (the toolkit's role for a ground
#: laid over content that is not the page): paper in the light look, a raised card in the dark one. The tokens live in
#: `actions`, so the soft member's idle colour is derived from the very plate it sits on.
BOTTOM_PLATE_TOKEN = BAR_PLATE_TOKEN
#: The plate's stroke: the capsule's own hairline token, so the bottom plate shares the top capsules' edge language
#: (#cfc7b7 on paper, #26FFFFFF in dark) instead of inventing a second line colour.
BOTTOM_PLATE_BORDER_TOKEN = BAR_PLATE_BORDER_TOKEN

#: The ACTIVE bar member's wash, the ONE place both alphas live (`MemberCheckedWash` is their only reader).
#:
#: The toolkit's CHECKED path stacks its own LIGHT overlay over a custom plate, so the checked member needs a darkening
#: of its own to read as active (measured 2026-12-07). The first pair was 34 idle / 52 hovered, which read as a
#: near-black button next to its neighbours (measured 2026-12-08): the mark should be one step away from them, not a
#: different control. The pair keeps the RELATIVE relationship it always had - the hovered active member is about
#: 1.5x the idle alpha, i.e. still deeper under the pointer (52 / 34 = 1.53, 18 / 12 = 1.5).
#: The floor is what the toolkit's own light checked overlay leaves visible: much below ~10 the wash is swallowed and
#: the member stops reading as active at all (`test_the_bar_shows_hover_and_the_active_control_as_a_darkening`
#: measures the painted pixels, not these numbers).
CHECKED_WASH_ALPHA = 12
CHECKED_WASH_ALPHA_HOVER = 18

#: The transport members' paint variant: `ActionSpec`'s own default, the app's NORMAL filled button (`surface`).
#: A ghost is right INSIDE a capsule, where the group's plate is the backing and a per-button fill would draw the plate
#: twice; the transport row is ONE plate holding three controls plus the scrubber, so each control carries its own fill
#: to read as a button (measured 2026-12-07). The play control is unaffected: `build_button` gives it its accent plate.
TRANSPORT_VARIANT = BAR_MEMBER_VARIANT

#: How a capsule's buttons are rounded inside their plate. The recipe belongs to the GROUP and is chosen once when the
#: capsule is built - never per index in the loop that adds the buttons.
#: `NESTED` - only the first and last buttons round their OUTER corners, the inner edges stay flat, so the row reads as
#: one capsule with a single outline.
#: `UNIFORM` - every button carries the SAME four radii, so each member reads as an identical pill inside the plate
#: (measured 2026-11-28).
CORNER_NESTED = "nested"
CORNER_UNIFORM = "uniform"


def group_corner_radii(count: int, recipe: str = CORNER_NESTED) -> list[tuple[int, int, int, int] | None]:
    """One capsule's corner recipe for every button: design px, tl/tr/br/bl, computed once for the whole group.

    `_add_group` builds its buttons from this list, so a member's shape is a property of its capsule, not of its index.
    A lone button gets `None` - the toolkit's own radius - because there is no neighbour to nest against.
    """
    if count <= 1:
        return [None]
    if recipe == CORNER_UNIFORM:
        return [(NESTED_RADIUS, NESTED_RADIUS, NESTED_RADIUS, NESTED_RADIUS)] * count
    if recipe != CORNER_NESTED:
        raise ValueError(f"unknown corner recipe: {recipe!r}")
    radii: list[tuple[int, int, int, int] | None] = [(0, 0, 0, 0)] * count
    radii[0] = (NESTED_RADIUS, 0, 0, NESTED_RADIUS)
    radii[-1] = (0, NESTED_RADIUS, NESTED_RADIUS, 0)
    return radii


#: The time readout keeps a stable width, so a changing number cannot reflow the row.
TIME_MIN_WIDTH = 148


def transport_spec(spec: ActionSpec) -> ActionSpec:
    """The transport row's presentation of a catalog entry: its wiring, on a normal FILLED button.

    `actions.ACTIONS` stays the one registry of what a control IS (verb, value, predicates, shortcut); this says how
    the BOTTOM row PAINTS it, and nothing else about it changes. The row states the variant itself because the same
    presentation rule is the row's own: a filled member is what a plate holding three mixed controls plus the scrubber
    needs (see `TRANSPORT_VARIANT`).
    """
    if spec.variant == TRANSPORT_VARIANT:
        return spec
    return replace(spec, variant=TRANSPORT_VARIANT)


def _catalogue_key(text: str) -> str:
    """Mark an English source string as the reference text whose pack key is stated beside it."""
    return text


#: What the pane states at a moment the upscaler has not produced yet (measured 2026-12-04).
UNPROCESSED_NOTE = _catalogue_key("Video is not processed yet")
UNPROCESSED_NOTE_KEY = "ui.preview.controls.note_unprocessed"

#: What the same plate says when the shown item's job FAILED: the row's status and the pane's sentence must not
#: contradict each other (user's report 2026-12-09: a "Failed" row under "Video is not processed yet").
FAILED_NOTE = _catalogue_key("The render failed - no output was produced")
FAILED_NOTE_KEY = "ui.preview.controls.note_failed"

#: The screen-reader sentences of the bars and the overflow affordance (pack keys, translated per switch).
CONTROL_DESCRIPTION = (
    "Preview control. Left/Right or Home/End move along the bar; Enter/Space activate; "
    "Up/Down leave the bar."
)
CONTROL_DESCRIPTION_KEY = "ui.preview.controls.description_control"
OVERFLOW_DESCRIPTION = (
    "More preview tools. Left/Right or Home/End move along the bar; Enter/Space open; "
    "Up/Down leave."
)
OVERFLOW_DESCRIPTION_KEY = "ui.preview.controls.description_overflow"
OVERFLOW_TOOLTIP_KEY = "More preview tools"
OVERFLOW_TOOLTIP_PACK_KEY = "ui.preview.controls.tooltip_overflow"
PANE_DESCRIPTION = (
    "Preview. Space plays or pauses; Left/Right seek one second back or forward, "
    "Shift+Left/Right ten; comma and period step one frame; Home and End go to the ends; "
    "1, 2 and 3 choose single, side by side or split; plus and minus zoom, 0 fits, "
    "9 is one to one; F11 toggles full screen."
)
PANE_DESCRIPTION_KEY = "ui.preview.controls.description_pane"


#: The two inks a bar glyph may take. Two literals, ONE decision: `glyph_ink` picks between them from the lightness of
#: the plate the glyph actually sits on, which is why no caller states a colour.
INK_ON_LIGHT = "#1b1d21"
INK_ON_DARK = "#ffffff"


def _plate_behind(parent: QWidget | None) -> QColor:
    """The plate a glyph sits on when its member paints no fill of its own.

    A member of a `SurfacePanel` sits on THAT panel's own token - the capsule's `button.dialog.default.background`, the
    transport row's `BOTTOM_PLATE_TOKEN` - read from the panel rather than assumed, so a plate that changes its token
    changes its ink with it. A standalone control (no panel around it) sits on the PANE'S PICTURE SURFACE
    (`toolkit_theme.picture_surface_colour`), which a theme switch restates.
    """
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import SurfacePanel

    from ...ui.theme.toolkit_theme import picture_surface_colour

    if isinstance(parent, SurfacePanel):
        token = parent.background_token()
        colour = ThemeManager.get_instance().try_get_color(token) if token else None
        if colour is not None:
            return QColor(colour)
    return QColor(picture_surface_colour())


def _log(message: str, level: str = "info") -> None:
    """One line through the preview package's own seam (`diagnostics`), so this module imports without the app's deps."""
    from ..diagnostics import log

    log(message, level=level)


def _member_plate(variant: str | None) -> QColor | None:
    """The idle fill a member's OWN variant paints, or `None` when it paints no plate at all.

    Read from the toolkit's variant registry, not from a table here: a ghost answers nothing (transparent at rest), a
    `surface` member answers `button.dialog.default.background`, and a variant the app registers later is answered
    without this module learning its tokens. `resolve_background_layers` is the call the painter itself makes, with the
    IDLE state set, so the colour is the one the button will paint.

    `variant=None` means "the caller did not state one" and answers `None` on purpose: an unstated presentation is the
    plate-behind rule (a ghost member of a capsule, a standalone control over the picture), never the toolkit's
    `default` fallback, which would silently claim a `surface.list` fill the button may not paint.
    """
    if not variant:
        return None
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import get_variant, resolve_background_layers

    manager = ThemeManager.get_instance()
    spec = get_variant(variant)
    # A variant that PAINTS its fill (`resolve_bg`, the app's own accent plate and page-ground member) answers through
    # that hook first: `resolve_background_layers` resolves the BASE variant's layers and reported the member's plate as
    # the raw page seed while the painter drew the derived tint (measured: #16191d vs #282c36), which made the ink
    # decision read a colour that is not on screen.
    resolver = getattr(spec, "resolve_bg", None)
    if callable(resolver):
        try:
            colour = QColor(resolver(frozenset(), manager))
        except Exception:
            colour = None
        if colour is not None and colour.isValid() and colour.alpha() > 0:
            return colour
        # A variant that paints NOTHING (`_bare_background` answers a fully transparent colour) has no plate of its
        # own, so the glyph sits on what is BEHIND the button - the rule a ghost member already follows. Returning the
        # transparent colour instead made `bare` read as opaque black, and the zoom glyphs were painted white on a light
        # capsule and vanished (measured 2026-12-09).
        return None
    layers = resolve_background_layers(spec, frozenset(), manager)
    return QColor(layers[-1]) if layers else None


def composite_over(tint: QColor, ground: QColor) -> QColor:
    """What a translucent plate paints over `ground` - the toolkit's own tint model, alpha in 0..1."""
    alpha = tint.alphaF()
    return QColor(
        round(alpha * tint.red() + (1.0 - alpha) * ground.red()),
        round(alpha * tint.green() + (1.0 - alpha) * ground.green()),
        round(alpha * tint.blue() + (1.0 - alpha) * ground.blue()),
    )


def glyph_ink(spec_id: str, parent: QWidget | None = None, *, variant: str | None = None) -> QColor:
    """The ink a bar glyph is painted in, chosen against the plate it actually sits on.

    Three plates live in these bars, and the glyph colour is one decision per plate:

    * a **filled member** (the transport row's `surface` buttons) paints its OWN plate -
      `button.dialog.default.background`, white in the light theme and #2c313c in the dark one - so the glyph is read
      against the button's fill, not against the plate the button lies on. `variant` is the presentation the button
      actually carries (`ActionSpec.variant`), never a copy of the rule;
    * a **ghost member** (the mode and zoom capsules) paints nothing at rest, so its glyph sits on the panel's own
      token (read from the `SurfacePanel`, see `_plate_behind`);
    * a **standalone control** over the pane (no panel) sits on the PICTURE SURFACE: the dark matte in the dark look,
      the page's paper in the light one (`toolkit_theme.picture_surface_colour`, restated on a theme switch);
    * **play** paints `play_plate_palette`'s 18 % accent tint OVER whatever is behind it - the transport plate now,
      the picture surface for a play control built outside a bar - so the ink is chosen against that COMPOSITE, and
      `play_plate_palette` stays the one place that decides the plate's colour.

    The old copy used one colour for every bar glyph (`dialog.text`), which is white in dark and dark in light: the
    light theme's step arrows became dark-on-matte (1.0:1) - the user's "white glyphs on a white plate" read from the
    other side of the same mistake. The fixed matte had the same defect once the pane itself followed the light theme:
    white glyphs on paper, which is why the surface is read from the theme rather than from `PICTURE_MATTE`.
    """
    from sli_ui_toolkit.theme import ThemeManager

    manager = ThemeManager.get_instance()
    behind = _plate_behind(parent)
    if spec_id == "play":
        # The tint's ground is the plate the control lies on, not the picture: the play button is a member of the
        # transport row now, and its 18 % accent paints over that row's plate.
        plate = composite_over(play_plate_palette(manager).normal, behind)
    else:
        plate = _member_plate(variant) or behind
    ink = QColor(INK_ON_LIGHT) if plate.lightness() > 140 else QColor(INK_ON_DARK)
    # The SOFT capsule's PLATE at rest is the calm one (`SOFT_BAR_MEMBER_VARIANT` in `actions`); its glyph is NOT
    # softened. Pulling this ink 35% toward the plate made the view-mode glyphs paint #b2 on dark / #666 on light
    # while the right capsule's zoom glyphs painted #fff / #1b1d21, and on the checked mode's lighter plate the grey
    # stopped reading at all - the owner's 2026-12-22 "left controls half-blurry, right group crisp" screenshot
    # (`.agent/reference/preview-left-controls-blur.png`). The full ink keeps identical stroke contrast on both
    # capsules; the rest plate still carries the softness.
    return ink


def themed_glyph(source: QIcon, ink: QColor) -> QIcon:
    """The action glyph as a vector icon painted in `ink` - the app's ONE resolver, `src.ui.theme.icons.tinted`."""
    from ...ui.theme.icons import tinted

    return tinted(source, ink)


def bar_glyph(spec: ActionSpec, plate: QWidget, source: QIcon | None = None):
    """The bar glyph as a PAINT-TIME handle: ink resolved from the plate and the theme on every paint.

    A lazy handle instead of an eager icon is what makes a live theme switch work with no re-tint pass: the toolkit's
    `Button` repaints on `theme_changed`, the content layer calls `resolve_icon`, and the provider below re-reads
    `glyph_ink` (a token) against the PLATE the glyph sits on - the member's own fill (a filled transport button), the
    panel behind it (a ghost member of a capsule), or the picture surface for a standalone control over the pane. The
    spec carries the presentation the button is built with, so the ink follows the variant actually painted. The plate
    is captured, not the button, so no handle outlives a child and asks a destroyed widget for its parent. `source`
    overrides `spec.icon` for the state glyph (play/pause).
    """
    from ...ui.theme.icons import IconHandle

    glyph_source = spec.icon if source is None else source
    return IconHandle(lambda: themed_glyph(glyph_source, glyph_ink(spec.id, plate, variant=spec.variant)))


class CheckedOutlineLayer(Layer):
    """The checked toggle's accent ring, painted through the toolkit's own layer pipeline.

    `Button` paints its states through layers (`BackgroundLayer`, `BorderLayer`, ...); the toolkit's border layer is a
    *static* override, while a mode row needs the ring to follow the check. This layer is that stroke gated on
    `ButtonState.CHECKED` - the state `Button.setChecked` already writes - so hover/press keep the variant's fills and
    only the current group member is ringed. The colour is the theme accent; the width honours the toolkit's
    `borderWidth` property, exactly as `BorderLayer` reads it.
    """

    scope = "widget"

    def applies(self, ctx) -> bool:
        # A checked ring on a control that has nothing to act on is a promise: an empty pane has no mode, no zoom, so the
        # ring is suppressed while `outlineAllowed` is false (measured 2026-11-26).
        widget = getattr(ctx, "widget", None)
        if widget is not None and widget.property("outlineAllowed") is False:
            return False
        return ButtonState.CHECKED in ctx.states

    def draw(self, ctx, tm) -> None:
        painter = ctx.painter
        if not isinstance(painter, QPainter):
            return
        width = outline_width(ctx.widget)
        inset = width / 2.0
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(tm.get_color("accent"), width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(
                rounded_rect_path(QRectF(ctx.rect).adjusted(inset, inset, -inset, -inset), ctx.corner_radii))
        finally:
            painter.restore()


class MemberCheckedWash(Layer):
    """The ACTIVE bar member's darkening, painted through the toolkit's own layer pipeline.

    (measured 2026-12-07).
    The variant's plate answers hover and press, but the toolkit's CHECKED path stacks its own LIGHT overlay over a
    custom plate (measured: a member's checked fill painted #efebe1 against an idle #ece7db - lighter than its
    neighbours), so the checked mark is a wash this layer paints itself: a translucent black over the member's fill,
    deeper under the pointer. No outline - that was the ghost look's mark.
    """

    scope = "widget"

    def applies(self, ctx) -> bool:
        return ButtonState.CHECKED in ctx.states and ButtonState.DISABLED not in ctx.states

    def draw(self, ctx, tm) -> None:
        painter = ctx.painter
        if not isinstance(painter, QPainter):
            return
        hovered = ButtonState.HOVERED in ctx.states
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, CHECKED_WASH_ALPHA_HOVER if hovered else CHECKED_WASH_ALPHA))
            painter.drawPath(rounded_rect_path(QRectF(ctx.rect), ctx.corner_radii))
        finally:
            painter.restore()


class UnprocessedScreen(QWidget):
    """The DARK SCREEN of an unprocessed moment - the other half of the "video is not processed yet" plate.

    The plate and the dark screen used to be two independent painters: the page cleared the pane in
    `ProcessTab._show_unprocessed`, while the bars toggled the caption from `position_unprocessed(state)`. Either could
    be up alone - the caption over the item's INPUT picture, or a cleared pane with no caption after a stop. They are
    one state now (`PreviewControls._show_unprocessed`): this widget paints the pane's own picture-surface matte over
    the picture whenever the caption is up, so the sentence never stands over a picture and the picture never stands
    where the sentence claims nothing was produced.

    A widget instead of `pane.set_result(None)` on purpose: the overlay is the finest owner of the picture's VISIBLE
    state, and clearing the pane from here would fight the sink's source gate on every 100 ms tick.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("previewUnprocessedScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setVisible(False)
        try:
            from sli_ui_toolkit.theme import ThemeManager

            connect_weak_slot(ThemeManager.get_instance().theme_changed, self, "update")
        except Exception:
            pass

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        from ...ui.theme.toolkit_theme import picture_surface_colour

        painter = QPainter(self)
        if not painter.isActive():
            return
        try:
            painter.fillRect(self.rect(), QColor(picture_surface_colour()))
        finally:
            painter.end()


#: Input events that can change a toolkit control's painted state (hover, focus, press, ripple, drag). When the bars
#: are composited inside the pane's RHI pass, ``updatesEnabled`` is off so the widgets never dirty the window's raster
#: backing store; these events schedule an offscreen re-render instead.
_OVERLAY_INPUT_EVENTS = frozenset({
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
    QEvent.Type.MouseMove, QEvent.Type.Enter, QEvent.Type.Leave, QEvent.Type.Wheel,
    QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.FocusIn, QEvent.Type.FocusOut,
    QEvent.Type.ContextMenu, QEvent.Type.HoverEnter, QEvent.Type.HoverMove, QEvent.Type.HoverLeave,
    QEvent.Type.TabletPress, QEvent.Type.TabletMove, QEvent.Type.TabletRelease,
    QEvent.Type.TouchBegin, QEvent.Type.TouchUpdate, QEvent.Type.TouchEnd,
})


class PreviewControls(QWidget):
    """Both bars, built from the catalog and driven by `set_state`."""

    commandRequested = Signal(object, object)      # PreviewCommand, value

    def __init__(self, parent: QWidget, *, pane: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pane = pane if pane is not None else parent
        # The overlay spans the pane but only its two BARS may take the mouse: a widget mask (set in `_place`) is the
        # clip that keeps the picture's middle clickable. `WA_TransparentForMouseEvents` would make the bars and every
        # button in them dead (measured live 2026-11-25: the top tools and the transport ignored the pointer).
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._state = PreviewState()
        #: Whether the structural pass has run: `apply_clock` before it initializes through the full pass.
        self._has_state = False
        #: The last RELATIVE keyboard seek this bar asked for while the picture is still catching up:
        #: `(target_seconds, monotonic_stamp, direction)`. Rapid arrow steps compose on this target instead of on the
        #: last painted frame, so holding Left/Right scrubs at the key-repeat rate and the decoder only has to chase
        #: the latest moment (measured 2026-12-19: every auto-repeat re-asked the
        #: same target because the picture had not moved yet, superseding itself dozens of times per second).
        self._seek_intent: tuple[float, float, int] | None = None
        #: The pane's frame-step keys are handled in `eventFilter` (character-first, on every layout) so one guard
        #: can keep a held comma/period key's direction across a Shift release; see FrameStepGuard.
        self._frame_step_guard = FrameStepGuard()
        self._buttons: dict[str, Button] = {}
        #: The focusable bar buttons in VISUAL order (top row then transport row). One ring row: Left/Right and
        #: Home/End walk this list, Enter/Space activate. Hidden (overflowed) buttons are filtered out at walk time.
        self._nav_buttons: list[Button] = []
        self._specs: dict[str, ActionSpec] = {spec.id: spec for spec in ACTIONS}
        self._hidden_top: list[ActionSpec] = []
        self._groups: dict[str, ButtonFamily] = {}
        #: The buttons that wear the checked ring; `set_state` gates it on `state.has_picture()`.
        self._outline_buttons: list[Button] = []
        #: The visual capsules: one SurfacePanel per group, with the specs it holds (hidden together when it empties).
        self._group_panels: dict[str, SurfacePanel] = {}
        #: The top bar's own buttons (both groups): the bar is on screen only while one of them can be clicked.
        self._top_members: list[Button] = []
        self._group_specs: dict[str, tuple[str, ...]] = {}
        #: The region the bars were last shaped to. The mask and the bars' geometry are written ONLY when they change:
        #: a state pass happens 10x/second (and once per seek during a drag), and reshaping the overlay under the
        #: pointer on every pass is a window-system change in the middle of the gesture - the one thing a drag must
        #: not see. `_place` is still the only writer; it just says nothing when the answer is the same one.
        self._mask = QRegion()
        #: RHI overlay compositing (see `enable_surface_compositing`). A QRhiWidget repaints every raster widget
        #: intersecting it whenever any of them updates, so the bars are rendered offscreen and composited by the
        #: pane's RHI pass instead of painting into the window backing store.
        self._overlay_setter = None
        self._overlay_layer_of: dict[int, str] = {}
        self._overlay_specs: dict[str, tuple[QImage, QRectF, int]] = {}
        #: Metadata of the last layer list handed to the pane setter (no image refs, so the buffer pool can reuse
        #: images once the pane drops them): an identical list need not be published again.
        self._overlay_published: list[tuple[str, int, QRectF, int]] | None = None
        self._overlay_dirty: set[str] = set()
        self._overlay_generation = 0
        self._overlay_compose_timer: QTimer | None = None
        self._overlay_compose_in_progress = False
        #: Cached static part of the bottom bar (plate + play button); the clock-only frames repaint just the time
        #: readout and the timeline over a persistent copy of it.
        self._overlay_bottom_base: QImage | None = None
        #: Epoch of the cached static base, bumped whenever it is rebuilt; a working canvas whose marker differs is
        #: restored from the whole base instead of only the dynamic cells.
        self._overlay_bottom_base_epoch = 0
        #: Persistent per-layer ARGB32_Premultiplied working canvases (one per layer, keyed by layer name). They stay
        #: ARGB32_Premultiplied for their whole life: painting happens here, and a reused canvas never converts back
        #: from the published buffer's RGBA8888 format.
        self._overlay_work_buffers: dict[str, QImage] = {}
        #: Persistent published RGBA8888 buffers (two per layer, ping-pong). A buffer still referenced by the
        #: published specs (or an external holder) is never overwritten; steady-state clock ticks allocate nothing.
        self._overlay_buffers: dict[str, list[QImage]] = {}
        self._overlay_buffer_cursor: dict[str, int] = {}
        #: Base epoch each working canvas was last seeded against; a mismatch copies the whole static base once.
        self._overlay_buffer_base_epoch: dict[int, int] = {}
        self._overlay_anim_timer: QTimer | None = None
        self._overlay_anim_until = 0.0
        self._overlay_anim_layers: set[str] = set()
        self._overlay_anim_base = False

        # THE DARK SCREEN and the caption are ONE state (see `UnprocessedScreen` and `_apply_unprocessed`). Created
        # before the bars so the bars and the caption always paint above it.
        self.dark_screen = UnprocessedScreen(self)
        self.top_bar = self._make_bar()
        self.bottom_bar = self._make_bar(plate=True)
        self.top_bar.setObjectName("preview_top_bar")
        self.bottom_bar.setObjectName("preview_bottom_bar")
        self._build_top()
        self._build_bottom()
        # The top-right groups start HIDDEN: a pane is built before any state exists, and a bar that waits for its first
        # `set_state` sat on the empty pane until then (measured 2026-12-07). `set_state`
        # shows it as soon as a member can be clicked.
        self.top_bar.setVisible(False)
        #: The pane's empty state for an unproduced moment (`position_unprocessed`): a plate over the picture that says
        #: so at any position, and leaves when the frames arrive. Parented to this overlay (the pane itself belongs to
        #: another lane); its rect joins the widget mask only while it is shown, so the picture's middle stays the
        #: pane's compare/pan everywhere else.
        self._unprocessed_shown = False
        self.unprocessed_note = self._make_unprocessed_note()
        self._build_shortcuts()

        # The glyph ink is a token and the plates differ (a capsule, the matte), so every bar glyph is a paint-time
        # handle (`bar_glyph`): the toolkit resolves it on each paint and re-inks it after a theme switch with no
        # handler here. (`theme_changed` used to drive a `_retint_glyphs` pass; it read an undefined name and raised.)

        self._pane.installEventFilter(self)
        self.setGeometry(self._pane.rect())
        # NOT `self.top_bar.show()`: that line undid the hide three lines up, so a pane built before any state existed
        # showed three disabled modes and four disabled zoom controls over an empty picture (user's screenshot,
        # 2026-12-09) - and a pane that never ticks never took them away. `set_state` shows the bar the moment a member
        # can be clicked; until then its absence is the truth.
        self.bottom_bar.show()
        self.show()
        self.raise_()
        self._place()
        # Language switches restate the bars' words/descriptions in place (toolkit signal, widget lifetime).
        translatable_callback(self, self._retranslate_texts)

    def _settle_navigation_layers(self) -> None:
        """Refresh the host surface and drop stale widget base layers outside a key event."""
        from sli_ui_toolkit.managers import NavigationManager

        from sli_ui_toolkit.managers import NavigationManager
        from PySide6.QtWidgets import QApplication

        self._refresh_host_navigation()
        app = QApplication.instance()
        focused = app.focusWidget() if app is not None else None
        _ = NavigationManager.get_instance().layers
        if (focused is not None and focused.isVisible()
                and app is not None and app.focusWidget() is not focused):
            focused.setFocus(Qt.FocusReason.OtherFocusReason)

    def _refresh_host_navigation(self) -> None:
        """Put the owning page's canonical surface above toolkit widget base layers created with this overlay."""
        parent = self.parentWidget()
        while parent is not None:
            getter = getattr(parent, "navigation_regions", None)
            if callable(getter):
                from sli_ui_toolkit.managers import NavigationManager

                manager = NavigationManager.get_instance()
                if any(layer.owner is parent for layer in manager.layers):
                    manager.declare_surface(parent, getter(), kind="base")
                return
            parent = parent.parentWidget()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        self._refresh_host_navigation()
        super().showEvent(event)
        if self._overlay_setter is not None:
            self._overlay_bottom_base = None
            self._mark_overlay_dirty("top", "bottom", "full")
            self._schedule_overlay_compose()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        super().resizeEvent(event)
        if self._overlay_setter is not None:
            self._overlay_bottom_base = None
            self._mark_overlay_dirty("top", "bottom", "full")
            self._schedule_overlay_compose()

    # -- RHI overlay compositing -------------------------------------------------------------------

    def enable_surface_compositing(self) -> bool:
        """Paint the bars through the pane's RHI pass instead of as raster children of a QRhiWidget.

        A raster widget update that intersects a QRhiWidget makes Qt repaint every widget inside the pane's rect -
        the page ancestors and the whole control tree - on every video frame (measured 2026-12-21: 25 fps against
        60 fps with no control updates). With updates disabled on this overlay the widgets still own geometry,
        focus, mouse and keyboard, and are rendered offscreen to small RGBA layers that the pane composites after
        the picture. Returns False when the pane has no `set_overlay_layers` (a plain QWidget host and the tests).
        """
        setter = getattr(self._pane, "set_overlay_layers", None)
        if not callable(setter):
            return False
        if self._overlay_setter is not None:
            return True
        self._overlay_setter = setter
        # Stop the whole overlay from scheduling raster paints (any raster update over a QRhiWidget repaints the
        # pane's rect). Qt's `render(..., DrawChildren)` skips children whose updates are disabled, so
        # `_paint_overlay_tree` paints each widget individually into the offscreen layer instead.
        self.setUpdatesEnabled(False)
        already_filtered = {id(button) for button in self._nav_buttons}
        overflow = getattr(self, "overflow_button", None)
        if overflow is not None:
            already_filtered.add(id(overflow))
        for bar, layer in ((self.top_bar, "top"), (self.bottom_bar, "bottom")):
            for widget in [bar, *bar.findChildren(QWidget)]:
                self._overlay_layer_of[id(widget)] = layer
                if id(widget) not in already_filtered:
                    widget.installEventFilter(self)
        try:
            from sli_ui_toolkit.theme import ThemeManager

            connect_weak_slot(ThemeManager.get_instance().theme_changed, self, "_on_overlay_theme_changed")
        except Exception:
            pass
        self._overlay_compose_timer = QTimer(self)
        self._overlay_compose_timer.setSingleShot(True)
        self._overlay_compose_timer.setInterval(0)
        self._overlay_compose_timer.timeout.connect(self._flush_overlay_compose)
        self._overlay_dirty.update(("top", "bottom", "full"))
        self._flush_overlay_compose()
        return True

    def _on_overlay_theme_changed(self, *_args) -> None:
        if self._overlay_setter is not None:
            self._overlay_bottom_base = None
            self._mark_overlay_dirty("top", "bottom", "full")
            self._schedule_overlay_compose()

    def _animate_overlay(self, layer: str, *, base: bool = False) -> None:
        """Follow a pressed/released button's ripple for one feedback window.

        The controls' raster updates are disabled while the overlay is composited, so the toolkit ripple's own
        ``update()`` calls schedule nothing. A short 30 ms timer re-renders the pressed layer until the process-wide
        ripple duration has elapsed, then stops - the idle playback path pays nothing for it.
        """
        try:
            from sli_ui_toolkit.ui.widgets.buttons.feedback import get_ripple_duration_ms

            duration = max(1.0, float(get_ripple_duration_ms())) / 1000.0
        except Exception:
            duration = 0.35
        self._overlay_anim_until = max(self._overlay_anim_until, time.monotonic() + duration + 0.05)
        self._overlay_anim_layers.add(layer)
        self._overlay_anim_base = self._overlay_anim_base or bool(base)
        timer = self._overlay_anim_timer
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(30)
            timer.timeout.connect(self._tick_overlay_animation)
            self._overlay_anim_timer = timer
        if not timer.isActive():
            timer.start()

    def _tick_overlay_animation(self) -> None:
        if self._overlay_setter is None:
            self._overlay_anim_timer.stop()
            return
        if time.monotonic() >= self._overlay_anim_until:
            self._overlay_anim_timer.stop()
            self._overlay_anim_layers.clear()
            self._overlay_anim_base = False
            return
        if self._overlay_anim_base:
            self._overlay_bottom_base = None
        self._mark_overlay_dirty(*self._overlay_anim_layers)
        self._flush_overlay_compose()

    def _mark_overlay_dirty(self, *layers: str) -> None:
        if self._overlay_setter is not None:
            self._overlay_dirty.update(layers)

    def _schedule_overlay_compose(self) -> None:
        timer = self._overlay_compose_timer
        if timer is not None and self._overlay_setter is not None and self._overlay_dirty:
            timer.start()

    def _refresh_overlay_now(self, *layers: str) -> None:
        if self._overlay_setter is None:
            return
        self._overlay_dirty.update(layers)
        self._flush_overlay_compose()

    def _flush_overlay_compose(self) -> None:
        if self._overlay_setter is None or not self._overlay_dirty:
            return
        layers = set(self._overlay_dirty)
        self._overlay_dirty.clear()
        if self._overlay_compose_in_progress:
            self._overlay_dirty.update(layers)
            return
        self._overlay_compose_in_progress = True
        try:
            self._compose_overlay_layers(layers)
        finally:
            self._overlay_compose_in_progress = False
            if self._overlay_dirty:
                self._schedule_overlay_compose()

    def _settle_overlay_widget(self, widget: QWidget) -> None:
        """Polish and activate pending layouts before an offscreen render (updates are disabled on the overlay)."""
        widget.ensurePolished()
        layout = widget.layout()
        if layout is not None:
            layout.activate()
        for child in widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
            self._settle_overlay_widget(child)

    def _new_overlay_image(self, widget: QWidget) -> QImage:
        width = max(1, int(widget.width()))
        height = max(1, int(widget.height()))
        dpr = float(widget.devicePixelRatioF() or 1.0)
        image = QImage(int(round(width * dpr)), int(round(height * dpr)), QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.transparent)
        return image

    def _paint_overlay_tree(self, widget: QWidget, root: QWidget, painter: QPainter,
                            skip_ids: frozenset[int] = frozenset()) -> None:
        """Render one widget's own surface, then its direct children in z/creation order.

        Qt's ``QWidget::render(..., DrawChildren)`` skips children when updates are disabled (the state that keeps
        the bars out of the raster backing store), so the tree is walked here instead. Each widget paints through
        the same paint events an on-screen paint would run.
        """
        if widget.isHidden() or id(widget) in skip_ids:
            return
        painter.save()
        try:
            offset = widget.mapTo(root, QPoint(0, 0))
            widget.render(painter, offset, widget.rect(),
                          QWidget.RenderFlag(0) | QWidget.RenderFlag.IgnoreMask)
        finally:
            painter.restore()
        for child in widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
            self._paint_overlay_tree(child, root, painter, skip_ids)

    def _bottom_overlay_base(self) -> QImage:
        base = self._overlay_bottom_base
        if base is None:
            widget = self.bottom_bar
            self._settle_overlay_widget(widget)
            base = self._new_overlay_image(widget)
            painter = QPainter(base)
            try:
                self._paint_overlay_tree(widget, widget, painter,
                                         skip_ids=frozenset({id(self.time_text), id(self.timeline)}))
            finally:
                painter.end()
            self._overlay_bottom_base = base
            self._overlay_bottom_base_epoch += 1
        return base

    @staticmethod
    def _overlay_buffer_matches(image: QImage, width: int, height: int, dpr: float) -> bool:
        return (image.width() == width and image.height() == height
                and abs(float(image.devicePixelRatioF() or 1.0) - dpr) < 1e-6)

    def _overlay_work_buffer(self, key: str, widget: QWidget) -> QImage:
        """The persistent ARGB32_Premultiplied work canvas for `key`, sized to `widget` at its DPR.

        A work canvas is never format-converted: it is allocated ARGB32_Premultiplied, painted into (and for the
        bottom bar restored from the cached static base), and left in that format for its whole life. Publishing
        goes through a separate RGBA8888 buffer pool below.
        """
        width = max(1, int(widget.width()))
        height = max(1, int(widget.height()))
        dpr = float(widget.devicePixelRatioF() or 1.0)
        pixel_width = int(round(width * dpr))
        pixel_height = int(round(height * dpr))
        image = self._overlay_work_buffers.get(key)
        if image is None or not self._overlay_buffer_matches(image, pixel_width, pixel_height, dpr):
            if image is not None:
                self._overlay_buffer_base_epoch.pop(id(image), None)
            image = self._new_overlay_image(widget)
            self._overlay_work_buffers[key] = image
        return image

    def _next_overlay_published_buffer(self, key: str, widget: QWidget) -> QImage:
        """A free publication buffer for `key`, sized to `widget` at its DPR.

        Two buffers are preallocated per layer so steady-state ticks allocate nothing. A buffer referenced by the
        published specs or an external holder is skipped and a fresh one is allocated only for that rare case; the
        published image stays intact for whoever still holds it.
        """
        width = max(1, int(widget.width()))
        height = max(1, int(widget.height()))
        dpr = float(widget.devicePixelRatioF() or 1.0)
        pixel_width = int(round(width * dpr))
        pixel_height = int(round(height * dpr))
        pool = self._overlay_buffers.get(key)
        if not pool or not self._overlay_buffer_matches(pool[0], pixel_width, pixel_height, dpr):
            pool = [self._new_overlay_image(widget), self._new_overlay_image(widget)]
            self._overlay_buffers[key] = pool
            self._overlay_buffer_cursor[key] = 0
        published = {id(entry[0]) for entry in self._overlay_specs.values()}
        start = self._overlay_buffer_cursor.get(key, 0)
        for offset in range(len(pool)):
            index = (start + offset) % len(pool)
            candidate = pool[index]
            if id(candidate) in published:
                continue
            if sys.getrefcount(candidate) <= 3:
                self._overlay_buffer_cursor[key] = (index + 1) % len(pool)
                return candidate
        image = self._new_overlay_image(widget)
        index = start % len(pool)
        pool[index] = image
        self._overlay_buffer_cursor[key] = (index + 1) % len(pool)
        return image

    @staticmethod
    def _copy_overlay_image(target: QImage, source: QImage) -> None:
        """Copy every pixel of `source` into same-size/same-format `target` in one contiguous byte copy."""
        if (target.isNull() or source.isNull() or target.size() != source.size()
                or target.format() != source.format()):
            return
        length = source.bytesPerLine() * source.height()
        target.bits()[:length] = source.constBits()[:length]

    @staticmethod
    def _convert_overlay_rgba_inplace(image: QImage) -> None:
        """The one format conversion per published tick: ARGB32_Premultiplied -> RGBA8888."""
        image.convertToFormat_inplace(QImage.Format.Format_RGBA8888, Qt.ImageConversionFlag.AutoColor)

    def _publish_overlay_image(self, key: str, widget: QWidget, work: QImage) -> QImage:
        """Copy the ARGB work canvas into a pooled buffer and convert it once to RGBA8888.

        A reused publication buffer may carry its RGBA8888 tag from the tick it was last published. Reinterpreting
        it as ARGB32_Premultiplied before overwriting every byte with the work canvas avoids an RGBA -> ARGB
        conversion; the bytes are replaced wholesale and then converted once ARGB -> RGBA for the pane.
        """
        target = self._next_overlay_published_buffer(key, widget)
        if target.format() != QImage.Format.Format_ARGB32_Premultiplied:
            if not target.reinterpretAsFormat(QImage.Format.Format_ARGB32_Premultiplied):
                target.convertToFormat_inplace(QImage.Format.Format_ARGB32_Premultiplied,
                                               Qt.ImageConversionFlag.AutoColor)
        self._copy_overlay_image(target, work)
        self._convert_overlay_rgba_inplace(target)
        target.setDevicePixelRatio(float(widget.devicePixelRatioF() or 1.0))
        return target

    @staticmethod
    def _copy_overlay_pixels(target: QImage, source: QImage, rect: QRect | None = None) -> None:
        """Copy `source` pixels into `target`, whole image or one logical rect (Dpr-aware), byte-exact."""
        if (target.isNull() or source.isNull() or target.size() != source.size()
                or target.format() != source.format()):
            return
        width = target.width()
        height = target.height()
        if rect is None:
            x0, y0, x1, y1 = 0, 0, width, height
        else:
            if rect.isEmpty():
                return
            dpr = float(target.devicePixelRatioF() or 1.0)
            # A small margin absorbs fractional-DPR edge rounding; restoring extra static pixels is harmless.
            x0 = max(0, int(rect.x() * dpr) - 2)
            y0 = max(0, int(rect.y() * dpr) - 2)
            x1 = min(width, int((rect.x() + rect.width()) * dpr) + 3)
            y1 = min(height, int((rect.y() + rect.height()) * dpr) + 3)
            if x1 <= x0 or y1 <= y0:
                return
        target_bits = target.bits()
        source_bits = source.constBits()
        target_stride = target.bytesPerLine()
        source_stride = source.bytesPerLine()
        row_bytes = (x1 - x0) * 4
        for y in range(y0, y1):
            target_start = y * target_stride + x0 * 4
            source_start = y * source_stride + x0 * 4
            target_bits[target_start:target_start + row_bytes] = \
                source_bits[source_start:source_start + row_bytes]

    def _render_bottom_overlay(self) -> QImage:
        """Clock-only bottom bar: static plate/play button cached, only text + timeline repainted per frame."""
        base = self._bottom_overlay_base()
        work = self._overlay_work_buffer("bottom", self.bottom_bar)
        epoch = self._overlay_bottom_base_epoch
        if self._overlay_buffer_base_epoch.get(id(work)) != epoch:
            # First use of this canvas against this base: seed the whole bar once.
            self._copy_overlay_image(work, base)
            self._overlay_buffer_base_epoch[id(work)] = epoch
        else:
            # Only the dynamic cells changed: restore those rects from the base and repaint them.
            for dynamic in (self.time_text, self.timeline):
                rect = QRect(dynamic.mapTo(self.bottom_bar, QPoint(0, 0)), dynamic.size())
                self._copy_overlay_pixels(work, base, rect)
        painter = QPainter(work)
        try:
            for dynamic in (self.time_text, self.timeline):
                self._paint_overlay_tree(dynamic, self.bottom_bar, painter)
        finally:
            painter.end()
        return self._publish_overlay_image("bottom", self.bottom_bar, work)

    def _render_overlay_image(self, widget: QWidget) -> QImage:
        if widget is self.bottom_bar:
            return self._render_bottom_overlay()
        self._settle_overlay_widget(widget)
        key = "top" if widget is self.top_bar else "full"
        work = self._overlay_work_buffer(key, widget)
        work.fill(Qt.GlobalColor.transparent)
        painter = QPainter(work)
        try:
            self._paint_overlay_tree(widget, widget, painter)
        finally:
            painter.end()
        return self._publish_overlay_image(key, widget, work)

    def _store_overlay(self, key: str, image: QImage, rect: QRectF) -> None:
        previous = self._overlay_specs.get(key)
        if previous is not None:
            old_image, old_rect, old_generation = previous
            same_pixels = (old_image.width() == image.width()
                           and old_image.height() == image.height()
                           and old_image.format() == image.format()
                           and abs(float(old_image.devicePixelRatioF() or 1.0)
                                   - float(image.devicePixelRatioF() or 1.0)) < 1e-6
                           and old_image == image)
            if same_pixels:
                if old_rect != rect:
                    # Same pixels moved/resized: keep the generation (no re-upload) but publish the new rect.
                    self._overlay_specs[key] = (image, rect, old_generation)
                return
        self._overlay_generation += 1
        self._overlay_specs[key] = (image, rect, self._overlay_generation)

    def _compose_overlay_layers(self, dirty: set[str]) -> None:
        setter = self._overlay_setter
        if setter is None:
            return
        unprocessed = bool(getattr(self, "_unprocessed_shown", False))
        if unprocessed:
            if (dirty & {"top", "bottom", "full"}) or "full" not in self._overlay_specs:
                image = self._render_overlay_image(self)
                self._store_overlay("full", image, QRectF(0, 0, self.width(), self.height()))
            for stale in ("top", "bottom"):
                self._overlay_specs.pop(stale, None)
            keys = ["full"]
        else:
            self._overlay_specs.pop("full", None)
            keys = []
            for name, bar in (("top", self.top_bar), ("bottom", self.bottom_bar)):
                if bar.isHidden() or bar.width() <= 0 or bar.height() <= 0:
                    self._overlay_specs.pop(name, None)
                    continue
                if name in dirty or name not in self._overlay_specs:
                    image = self._render_overlay_image(bar)
                    origin = bar.mapTo(self._pane, QPoint(0, 0))
                    rect = QRectF(origin.x(), origin.y(), bar.width(), bar.height())
                    self._store_overlay(name, image, rect)
                keys.append(name)
        specs = []
        for key in keys:
            entry = self._overlay_specs.get(key)
            if entry is not None:
                image, rect, generation = entry
                specs.append((key, image, rect, generation))
        published = [(key, id(image), rect, generation) for key, image, rect, generation in specs]
        if published != self._overlay_published:
            self._overlay_published = published
            setter(specs)

    # -- construction -----------------------------------------------------------------------------

    def _make_bar(self, *, plate: bool = False) -> QWidget:
        """One bar, with a layout named `_row` that the builders fill.

        `plate=True` makes the bar the toolkit's own `SurfacePanel` - the backing the transport row sits on - painted
        from `BOTTOM_PLATE_TOKEN` with the capsule's radius and hairline, and padded by `CAPSULE_PAD` so its row lives
        in the plate's CONTENT and nothing in it paints on the picture. The top bar stays a transparent widget: its
        backing is per GROUP (each capsule is its own plate), which is why the two bars do not share one.
        """
        if plate:
            bar = SurfacePanel(self,
                               background_token=BOTTOM_PLATE_TOKEN,
                               border_token=BOTTOM_PLATE_BORDER_TOKEN,
                               radius=scaled_px(GROUP_RADIUS))
        else:
            bar = QWidget(self)
        bar.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        layout = QHBoxLayout(bar)
        # The pad is the plate's reserve (`CAPSULE_PAD`, the capsules' own number), stated in DESIGN px so the layout
        # metrics layer re-applies it on a scale change; a plain bar states zero.
        pad = CAPSULE_PAD if plate else 0
        scale_layout(layout, margins=(pad, pad, pad, pad))
        layout.setSpacing(scaled_px(BAR_GAP))
        bar._row = layout                     # noqa: SLF001 - the row is this module's private detail
        return bar

    def _presented(self, spec: ActionSpec) -> ActionSpec:
        """The spec as a BAR presentations it: every member is a normal FILLED button, never a ghost.

        (measured 2026-12-07)
        обычного режима с заливкой"), then the top capsules ("почему кнопки ты так и не сделал не гост режима
        сверху-справа у превьювера? Они всё ещё с голубой обводкой и невидимой заливкой. Нам нужно использовать режим
        отображения кнопки самый стандартный из тулкита"). One rule for both bars: a member is the toolkit's standard
        `surface` button, and the plate it sits on is a ground (`BAR_PLATE_TOKEN`) - never the same token the member
        itself paints.
        """
        return transport_spec(spec)

    def _add_button(self, layout: QHBoxLayout, spec: ActionSpec, *,
                    alignment: Qt.AlignmentFlag | None = None) -> Button:
        button = self._prepare_button(spec, layout.parentWidget())
        if alignment is None:
            layout.addWidget(button)
        else:
            layout.addWidget(button, 0, alignment)
        return button

    def _prepare_button(self, spec: ActionSpec, parent: QWidget, *,
                        corner_radii: tuple[int, int, int, int] | None = None,
                        outline_when_checked: bool = False) -> Button:
        """Build + wire one catalog entry. The layout that hosts it is the caller's (a bar row or a group capsule).

        `corner_radii` nests the button into its capsule (design px, tl/tr/br/bl); `outline_when_checked` installs the
        state-gated accent ring the group's current member wears.
        """
        extra_layers = [CheckedOutlineLayer()] if outline_when_checked else None
        if spec.variant in MEMBER_VARIANTS:
            # The checked mark of a filled member (see `MemberCheckedWash`): the toolkit's checked overlay LIGHTENS a
            # custom plate (measured: #efebe1 against an idle #ece7db), so the darkening is the member's own layer.
            extra_layers = list(extra_layers or []) + [MemberCheckedWash()]
        button = build_button(spec, parent=parent, corner_radii=corner_radii, extra_layers=extra_layers)
        # Named by the spec id: the bars are the pane's own controls, and a live probe has to address them by NAME
        # (measured 2026-12-09: `state:zoom_fit` answered "widget not found" while the capsule was on screen).
        button.setObjectName(spec.id)
        # The bundled glyphs are white (the dark theme's look); the plate they sit on is a token, so the ink is one
        # too. A paint-time handle: the plate can be a capsule or the pane's picture surface, and both the plate's token
        # and the theme change, so the ink is resolved on every paint rather than pinned at build.
        source = spec.icon
        if source is not None and not source.isNull():
            button.setIcon(bar_glyph(spec, parent))
        if outline_when_checked:
            # The ring follows the STATE, through one property the painter reads: `set_state` is its only writer.
            button.setProperty("outlineAllowed", False)
            self._outline_buttons.append(button)
            # The ring's weight is the toolkit's own `borderWidth` property (read by `outline_width`); 2 design px is
            # visible over the picture without turning the control into a plate.
            button.setProperty("borderWidth", float(scaled_px(2)))
        # StrongFocus, NOT NoFocus: a bar you can click but cannot Tab/arrow to is an island. The toolkit's Button
        # already carries FocusLayer, so the ring paints for keyboard focus only; the picture keeps its own chords
        # because the shortcuts in `_build_shortcuts` are WidgetShortcut on the pane (they fire when the PANE has
        # focus, not when a child button does).
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setAccessibleDescription(i18n.translate(CONTROL_DESCRIPTION_KEY))
        self._nav_buttons.append(button)
        button.installEventFilter(self)
        if spec.checkable:
            if spec.group:
                # The toolkit's Button is a QWidget, not a QAbstractButton, so a `QButtonGroup` cannot hold it. The
                # toolkit's own exclusive policy for standalone toggle buttons is `ButtonFamily.setExclusive(True)`
                # (the rank-pill idiom in BUTTON_API): checking one member unchecks the rest. The STATE is still the
                # source of truth (`set_state` re-applies `checked` every pass); the family is only widget exclusivity.
                family = self._groups.get(spec.group)
                if family is None:
                    family = ButtonFamily()
                    family.setExclusive(True)
                    self._groups[spec.group] = family
                family.addButton(button)
            button.toggled.connect(self._make_toggle_handler(spec))
        else:
            button.clicked.connect(lambda _=False, s=spec: self._emit(s))
        self._buttons[spec.id] = button
        return button

    def _add_group(self, layout: QHBoxLayout, name: str, spec_ids: tuple[str, ...], *,
                   corner_recipe: str = CORNER_NESTED, outline_checked: bool = False,
                   plate: bool = True, filled_members: bool = True,
                   member_variant: str | None = None) -> SurfacePanel:
        """A group capsule: one toolkit surface behind ghost buttons - the backing the user asked for.

        `plate=False` builds a BARE group: the same container and spacing, but no fill and no stroke. No row uses it now
        - the zoom row wore it for one day (2026-12-08) and went back to its capsule on 2026-12-09.

        `filled_members=False` keeps the capsule and leaves its members as the catalog's GHOSTS: the plate is the only
        surface, so the glyphs and the Fit/1:1 words sit straight on it instead of reading as four raised buttons
        (measured 2026-12-09: the capsule was right, the filled members were not).

        `member_variant` states which presentation a filled member wears; the view-mode capsule asks for the SOFT one,
        whose rest colour is mixed half-way to the plate (the user asked for softer colours in the normal state).

        The group is ONE unit for the overflow too: a capsule with half its buttons in a menu and half on the bar is
        not a control a person can read. The corners come from `group_corner_radii`, so the shape of every member is
        decided once for the capsule (`corner_recipe`), not per index: `UNIFORM` is the mode row's identical pills,
        `NESTED` is the zoom row's one-outline capsule.

        The plate's padding is `CAPSULE_PAD` (one design point more than the gutter, user 2026-11-28): the row's
        margins carry that value and the gutter between the buttons stays `GROUP_INSET`, so the plate widens by exactly
        one point on each side while the buttons keep their size and their distance. The top bar grew by the same point
        on each side (`TOP_HEIGHT`), so each plate is two design points wider AND two design points taller than before;
        at scale 1.0 it renders the full 3 design px of horizontal pad and what the 34-px bar leaves vertically around
        a 30-px button.
        """
        # The plate wears the STANDALONE surface button's own fill and stroke (the fullscreen button's variant), not the
        # flyout colour: the modes and the zoom row are the same kind of control as the button beside them, and the user
        # read the difference as two visual languages in one bar (2026-11-26: "2 группы контролов сверху нужно перекрасить
        # подложку в стиль кнопки fullscreen"). The tokens are the toolkit's, so a theme change moves both together.
        # A capsule whose MEMBERS ARE FILLED cannot wear the fill they paint: a `surface` button is
        # `button.dialog.default.background` itself, so the group plate becomes the page ground the bottom bar uses
        # (`BAR_PLATE_TOKEN`) and the members read as controls on it (measured 2026-12-07).
        panel = SurfacePanel(self.top_bar,
                             background_token=BAR_PLATE_TOKEN if plate else None,
                             border_token=BAR_PLATE_BORDER_TOKEN if plate else None,
                             radius=scaled_px(GROUP_RADIUS) if plate else 0)
        row = QHBoxLayout(panel)
        pad = scaled_px(CAPSULE_PAD) if plate else 0
        row.setContentsMargins(pad, pad, pad, pad)
        row.setSpacing(scaled_px(GROUP_INSET))
        # Corners shape a FILL: a ghost or bare member has none of its own, so it keeps the toolkit's own radius and
        # the capsule's corners are the plate alone.
        radii = (group_corner_radii(len(spec_ids), corner_recipe) if (plate and filled_members)
                 else [None] * len(spec_ids))
        for spec_id, radii_for_member in zip(spec_ids, radii):
            if plate and filled_members:
                spec = self._presented(self._specs[spec_id])
                if member_variant:
                    spec = replace(spec, variant=member_variant)
            else:
                spec = self._specs[spec_id]
            member = self._prepare_button(spec, panel, corner_radii=radii_for_member,
                                          outline_when_checked=outline_checked)
            row.addWidget(member)
            # The top bar's own membership, for `_top_bar_wanted`: the groups leave the pane together when none of
            # their members can be clicked.
            self._top_members.append(member)
        self._group_panels[name] = panel
        self._group_specs[name] = tuple(spec_ids)
        layout.addWidget(panel)
        return panel

    def _make_toggle_handler(self, spec: ActionSpec):
        def handle(checked: bool) -> None:
            if not checked:
                return
            self._emit(spec)
        return handle

    def _make_unprocessed_note(self) -> SurfacePanel:
        """The "not processed yet" plate: a toolkit surface with one caption line, above the picture, inert to the mouse."""
        plate = SurfacePanel(self, background_token="dialog.background", border_token="dialog.border",
                             radius=scaled_px(6))
        plate.setObjectName("previewUnprocessedNote")
        plate.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row = QHBoxLayout(plate)
        pad = scaled_px(CAPSULE_PAD)
        row.setContentsMargins(pad, scaled_px(2), pad, scaled_px(2))
        row.setSpacing(0)
        self.unprocessed_text = Text(
            i18n.translate(UNPROCESSED_NOTE_KEY), variant="caption", color_token="label.text", parent=plate)
        self.unprocessed_text.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self.unprocessed_text)
        plate.setVisible(False)
        return plate

    def _build_top(self) -> None:
        layout = self.top_bar._row                   # noqa: SLF001
        layout.addStretch(1)
        # No accent OUTLINE on the checked mode: with filled members the toolkit's own checked state is the mark, and
        # the outline was what the user read as "голубая обводка" around a button that had no fill at all.
        self._add_group(layout, "view_mode", ("mode_single", "mode_sbs", "mode_split"),
                        corner_recipe=CORNER_UNIFORM, member_variant=SOFT_BAR_MEMBER_VARIANT)
        # The zoom row is a CAPSULE again: `-` Fit `1:1` `+` on one plate with its own stroke (measured 2026-12-09;
        # the bare row of 2026-12-08 left two glyphs floating over the picture and no way to read which scale is
        # fitted). It keeps its own corner recipe, so the capsule's outer corners share one shape.
        self._add_group(layout, "zoom", ("zoom_out", "zoom_fit", "zoom_one", "zoom_in"),
                        filled_members=False)

        # The overflow affordance for a narrow pane: the lowest-priority tools collapse here instead of shrinking.
        self.overflow_button = Button(text="\u2026", variant="surface", size=(scaled_px(30), scaled_px(30)),
                                      parent=self.top_bar)
        self.overflow_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.overflow_button.setAccessibleDescription(i18n.translate(OVERFLOW_DESCRIPTION_KEY))
        self._nav_buttons.append(self.overflow_button)
        self.overflow_button.installEventFilter(self)
        self.overflow_button.setToolTip(i18n.translate(OVERFLOW_TOOLTIP_PACK_KEY))
        self.overflow_button.clicked.connect(self._show_overflow_menu)
        self.overflow_button.setVisible(False)
        layout.addWidget(self.overflow_button)

    def _build_bottom(self) -> None:
        layout = self.bottom_bar._row                # noqa: SLF001
        # The row lives in the plate's CONTENT box (`CAPSULE_PAD` on every side), and each member is a normal FILLED
        # button centred in that box: the plate is the ground, the buttons are controls on it, and nothing paints on the
        # picture. The play control keeps its accent plate (`build_button` gives it the paint-time variant).
        for spec_id in ("play",):
            self._add_button(layout, self._presented(self._specs[spec_id]),
                             alignment=Qt.AlignmentFlag.AlignVCenter)

        self.time_text = Text(format_content_time(0.0), variant="caption", minimum_width=scaled_px(TIME_MIN_WIDTH))
        self.time_text.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self.time_text, 0, Qt.AlignmentFlag.AlignVCenter)

        self.timeline = PreviewTimeline(self.bottom_bar)
        #: Named for the control surface: a strip is a custom-painted widget, so a probe can only reach it by name and
        #: a point (`click:preview_timeline@x,y`) - and a seek is exactly the gesture that must be provable live, not
        #: inferred from a screenshot (2026-11-25: an unnamed strip made "the press did nothing" indistinguishable
        #: from "the press never landed").
        self.timeline.setObjectName("preview_timeline")
        self.timeline.seekRequested.connect(self._on_seek_requested)
        # The focused scrubber's own transport map (the pane's WidgetShortcuts only fire when the PANE has focus):
        # every route lands on the same predicate-gated emit or the same clamped seek helper as the pane's keys.
        self.timeline.playPauseRequested.connect(self._on_timeline_play_pause)
        self.timeline.seekByRequested.connect(self.seek_by)
        self.timeline.seekEdgeRequested.connect(self._on_timeline_seek_edge)
        self.timeline.stepRequested.connect(self._on_timeline_step)
        layout.addWidget(self.timeline, 1)

    def _build_shortcuts(self) -> None:
        """The catalog's keyboard routes, on the pane itself - the transport's keyboard contract.

        `WidgetShortcut` (not `WidgetWithChildren`): the slider keeps its own arrow navigation, and the pane only
        answers when it has the focus, exactly as it did for the strip's presses.
        """
        # The map is a contract, so the pane states it where a screen reader and a live probe can read it.
        self._pane.setAccessibleDescription(i18n.translate(PANE_DESCRIPTION_KEY))
        self._shortcuts: list[QShortcut] = []
        for spec in ACTIONS:
            if not spec.shortcut:
                continue
            if spec.command in (PreviewCommand.STEP_BACK, PreviewCommand.STEP_FORWARD):
                # Frame steps are answered by `eventFilter` on the pane (character-first: `.`/`,` on any layout),
                # not by a QShortcut: a QShortcut fires before the filter and cannot see the native key release, so
                # a Russian comma (Shift+period key) whose Shift is released mid-hold would then fire STEP_FORWARD
                # and cancel the STEP_BACK (FrameStepGuard keeps the held gesture's direction).
                continue
            shortcut = QShortcut(QKeySequence(spec.shortcut), self._pane)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(lambda s=spec: self._emit(s))
            self._shortcuts.append(shortcut)
        # The pane's own transport keys, beyond the catalog's one-route-per-button. They are `WidgetShortcut` on the
        # PANE, so they fire when the preview holds the keyboard and never while a text field elsewhere has it: typing
        # a path must not pause a playing preview.
        for keys, handler in (
            ("Left", lambda: self.seek_by(-self.SEEK_STEP)),
            ("Right", lambda: self.seek_by(self.SEEK_STEP)),
            ("Shift+Left", lambda: self.seek_by(-self.SEEK_JUMP)),
            ("Shift+Right", lambda: self.seek_by(self.SEEK_JUMP)),
            ("Home", self.seek_to_start),
            ("End", self.seek_to_end),
            # The unshifted key next to Backspace: on a US layout "+" is Shift+=, so a viewer who presses the key the
            # cap shows must get the same zoom as one who presses "=".
            ("=", lambda: self._emit_verb(PreviewCommand.ZOOM_IN)),
            # `0` and `9` are NOT here: Fit and 1:1 are controls in the bar again, so their keys ride on their own
            # catalog entries. Binding them twice made Qt refuse both as ambiguous (measured 2026-12-09: the keys
            # stopped working the moment the captions came back).
            ("F11", lambda: self._emit_verb(PreviewCommand.TOGGLE_FULLSCREEN)),
        ):
            shortcut = QShortcut(QKeySequence(keys), self._pane)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(handler)
            self._shortcuts.append(shortcut)

    # -- geometry ---------------------------------------------------------------------------------

    def focus_chain(self) -> list[Button]:
        """The reachable bar buttons, in visual order (hidden overflow tools drop out)."""
        return [button for button in self._nav_buttons if button.isVisible() and button.isEnabled()]

    def bar_navigation_controls(self) -> list:
        """Canonical controls for the transport bar: horizontal row + Home/End endpoints."""
        from PySide6.QtCore import Qt
        from sli_ui_toolkit.managers import ControlCapability, NavigationControl

        chain = self.focus_chain()

        def idle(key: int) -> None:
            if not chain:
                return
            target = chain[-1] if int(key) == int(Qt.Key.Key_End) else chain[0]
            target.setFocus(Qt.FocusReason.OtherFocusReason)

        return [
            NavigationControl(
                button,
                capabilities={ControlCapability.IDLE_ARROWS},
                idle_keys={int(Qt.Key.Key_Home), int(Qt.Key.Key_End)},
                on_idle_key=idle,
            )
            for button in chain
        ]

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt spelling
        layer = self._overlay_layer_of.get(id(watched))
        if layer is not None and event.type() in _OVERLAY_INPUT_EVENTS:
            if layer == "bottom" and watched is not self.time_text and watched is not self.timeline:
                self._overlay_bottom_base = None
            if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
                self._animate_overlay(layer, base=layer == "bottom"
                                      and watched is not self.time_text and watched is not self.timeline)
            self._mark_overlay_dirty(layer)
            self._schedule_overlay_compose()
        if watched is self._pane and event.type() == QEvent.Type.KeyRelease:
            # A release of the physical key ends the held gesture; the next press (even the opposite direction on
            # the same key, e.g. comma then period on the Russian layout) is a new deliberate step.
            self._frame_step_guard.release(event)
        if watched is self._pane and event.type() == QEvent.Type.KeyPress:
            # The pane's one frame-step route, layout-proof and character-first (see frame_step_for_event): `.` steps
            # forward, `,` back, on the US and Russian layouts alike (no catalog QShortcut for these two keys).
            step = frame_step_for_event(event)
            if step is not None:
                if not self._frame_step_guard.allow(event, step):
                    _log(f"[nav-timeline] -> step suppressed frames={step:+d} (same key still held, modifier changed; "
                         f"key={event.key()} mods={event.modifiers()} text={event.text()!r})")
                else:
                    self._emit_verb(PreviewCommand.STEP_BACK if step < 0 else PreviewCommand.STEP_FORWARD)
                event.accept()
                return True
        if watched is self._pane and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.setGeometry(QRect(0, 0, self._pane.width(), self._pane.height()))
            self._place()
            if self._overlay_setter is not None:
                self._mark_overlay_dirty("top", "bottom", "full")
                self._schedule_overlay_compose()
        return super().eventFilter(watched, event)

    # -- the bars own their presses -----------------------------------------------------------------
    #
    # The overlay spans the pane and is masked to the two bars, but a bar's PLATE area (the transport's padding, the
    # time readout, a capsule's reserve) is not a child that consumes a mouse event. Qt then walks up the parent chain
    # to the pane, where an LMB press armed the compare/drag path outside the picture and a move turned it into a pan
    # with the hand cursor (measured 2026-12-08: a press on the transport plate arrived at the pane with the plate's
    # own coordinates). The overlay is the bars' own surface, so it accepts these events and the picture never sees
    # them. The bars stay inert to the picture for press, drag, double click and wheel.

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt spelling
        event.accept()

    def _unprocessed_caption(self) -> str:
        """The plate's sentence in the language in force, following the state's failed flag."""
        state = getattr(self, "_state", None)
        key = FAILED_NOTE_KEY if bool(getattr(state, "failed", False)) else UNPROCESSED_NOTE_KEY
        return i18n.translate(key)

    def _retranslate_texts(self, language: str | None = None) -> None:
        """Restate every catalogued word of the bars in place (no widget rebuilt, no state reset)."""
        for spec_id, button in self._buttons.items():
            spec = self._specs.get(spec_id)
            if spec is not None:
                retranslate_action_button(button, spec)
            button.setAccessibleDescription(i18n.translate(CONTROL_DESCRIPTION_KEY))
        overflow = getattr(self, "overflow_button", None)
        if overflow is not None:
            overflow.setAccessibleDescription(i18n.translate(OVERFLOW_DESCRIPTION_KEY))
            overflow.setToolTip(i18n.translate(OVERFLOW_TOOLTIP_PACK_KEY))
        pane = getattr(self, "_pane", None)
        if pane is not None:
            pane.setAccessibleDescription(i18n.translate(PANE_DESCRIPTION_KEY))
        label = getattr(self, "unprocessed_text", None)
        if label is not None:
            caption = self._unprocessed_caption()
            if label.text() != caption:
                label.setText(caption)
                label.adjustSize()

    def _show_unprocessed(self, shown: bool) -> None:
        """THE one writer of the "not processed" state: the dark screen AND the caption together, or neither.

        Measured 2026-12-08: the two were painted by separate paths and could appear alone. A caller states one
        boolean (`not_ready` of the state it is painting, formatted from the verdict's winner); this method is the
        only place the two widgets are toggled, and it re-asserts both on every pass so a widget whose visibility
        was changed elsewhere cannot drift from the other one. On the seek side this writer is reached ONLY from
        the `park-unproduced` verdict, never from an askable route.
        """
        shown = bool(shown)
        # The sentence follows the state: a failed job must not promise an output that is not coming.
        caption = self._unprocessed_caption()
        label = getattr(self, "unprocessed_text", None)
        if label is not None and label.text() != caption:
            label.setText(caption)
            label.adjustSize()
        note = getattr(self, "unprocessed_note", None)
        screen = getattr(self, "dark_screen", None)
        if note is None:
            return
        changed = shown != self._unprocessed_shown
        # TRACE A DRIFT, not only a change: the user reports the two coming APART now and then ("иногда получается, что
        # они разъединяются"), and when they do, the flag has not changed - one widget was hidden by something else. The
        # check reads each widget's OWN flag (`isHidden`) rather than `isVisible()`, because a hidden overlay makes
        # every child read invisible without anything having drifted. The re-assert below is what repairs it; the line
        # says which one moved and in which direction, so the next report has a timestamp and a name.
        note_own = note.isHidden()
        screen_own = None if screen is None else screen.isHidden()
        # A TRANSITION is not a drift: on hidden -> shown both widgets are still hidden for one instant, and the very
        # next lines show them. Only a pass whose state did not change can report a widget that moved behind the flag's
        # back - the first version of this line cried wolf on every transition (measured 2026-12-09 on the user's log).
        if (not changed) and (note_own != (not shown) or (screen is not None and screen_own != (not shown))):
            _log(f"preview unprocessed DRIFT (want_shown={int(shown)}, note_hidden={int(note_own)}, "
                 f"screen_hidden={-1 if screen_own is None else int(screen_own)}) - re-asserting both")
        self._unprocessed_shown = shown
        if note.isHidden() != (not shown):
            note.setVisible(shown)
        if screen is not None and screen.isHidden() != (not shown):
            screen.setVisible(shown)
        if shown and screen is not None and screen.geometry() != QRect(0, 0, self.width(), self.height()):
            # The OTHER way the pair can come apart visually: the sentence is up while the matte does not cover the
            # pane, so a bright picture stands behind the words. `_place` repairs the geometry on this same pass; the
            # line is what says it had to (2026-12-09, user's report).
            _log(f"preview unprocessed DRIFT (screen {screen.geometry().width()}x{screen.geometry().height()} "
                 f"of {self.width()}x{self.height()}) - re-asserting the matte")
        if shown:
            # Order matters: the screen covers the picture, the caption stands on the screen, the bars on both.
            if screen is not None:
                screen.raise_()
            note.raise_()
            self.top_bar.raise_()
            self.bottom_bar.raise_()
        first = not getattr(self, "_unprocessed_traced", False)
        self._unprocessed_traced = True
        if changed or first:
            # TRACE, same shape as the top bar's: one line per CHANGE with the numbers that decided it (and one on the
            # FIRST pass, so the log always carries a starting point), so "why is the sentence up" is answerable from
            # log.txt alone (2026-12-09).
            state = getattr(self, "_state", None)
            _log(f"preview unprocessed -> {'shown' if shown else 'hidden'}{' (first pass)' if first and not changed else ''} "
                 f"(not_ready={int(bool(shown))}, picture={int(bool(getattr(state, 'picture', False)))}, "
                 f"duration={getattr(state, 'duration', 0.0)}, produced={getattr(state, 'produced', 0.0)}, "
                 f"playhead={getattr(state, 'playhead', 0.0)}, failed={int(bool(getattr(state, 'failed', False)))}, "
                 f"says={'failed' if bool(getattr(state, 'failed', False)) else 'not-processed-yet'})")
            self._place()
        elif screen is not None and screen.geometry() != QRect(0, 0, self.width(), self.height()):
            self._place()

    def _top_bar_wanted(self, state: PreviewState) -> bool:
        """Whether the TOP-RIGHT groups belong on screen: only while one of them can be CLICKED.

        (measured 2026-12-07)
        просматривается - ещё не обработано", then the rule that covers every such case: "они в целом должны быть всегда
        скрыты, когда некликабельны". So the bar is not tied to one symptom - it follows the ENABLED state the pass just
        wrote: with no picture, an unprocessed queue item, or anything else that disables every member (`_picture`/
        `_timeline` in `actions.py`), the groups are controls for nothing and leave the pane. The overflow counts: it is
        the bar's own way into the hidden tools.
        """
        if output_missing(state):
            # The queue item has written nothing: the picture on screen is the INPUT and there is no result to compare
            # or zoom against, even though a frame exists (the user's "видео ... ещё не обработано").
            return False
        members = [button for button in self._top_members if button is not None]
        # `isHidden()` is the member's OWN flag: `isVisible()` is False while an ancestor (this bar) is hidden, which
        # made the bar unable to ever come BACK once a state had hidden it - the bar would ask its children "are you
        # visible?" while hiding them.
        if any(button.isEnabled() and not button.isHidden() for button in members):
            return True
        # The overflow is the bar's way into the tools this width pushed into the menu, so it keeps the bar alive only
        # while one of THOSE can be used. Counting it unconditionally kept the whole bar on the pane at startup, where
        # every member is disabled and the collapsed zoom row was the only thing holding it (measured 2026-12-09).
        return any(self._buttons[spec.id].isEnabled() for spec in self._hidden_top)

    def _place(self) -> None:
        width = max(0, self.width())
        height = max(0, self.height())
        margin = scaled_px(BAR_MARGIN)
        span = max(0, width - 2 * margin)
        self._apply_overflow(span)
        top_rect = QRect(margin, margin, span, scaled_px(TOP_HEIGHT))
        # The bottom bar is the transport PLATE, so this rect is the plate's own: the mask below is the plate's hit area
        # and the row lives in its content margins, inside this rect on every side.
        bottom = max(scaled_px(BOTTOM_HEIGHT), height - margin - scaled_px(BOTTOM_HEIGHT))
        bottom_rect = QRect(margin, bottom, span, scaled_px(BOTTOM_HEIGHT))
        # Only what actually changed is written (see `_mask`): the state pass runs ten times a second and once per
        # seek, and an unchanged layout written again is a pure churn - the bars' geometry and the overlay's mask are
        # window-system facts, not paint state.
        geometry_changed = False
        if top_rect != self.top_bar.geometry():
            self.top_bar.setGeometry(top_rect)
            geometry_changed = True
        if bottom_rect != self.bottom_bar.geometry():
            self.bottom_bar.setGeometry(bottom_rect)
            geometry_changed = True
        screen = getattr(self, "dark_screen", None)
        if screen is not None:
            # The dark screen is the whole pane: it is the matte the "not processed" sentence describes, so it must
            # cover the picture (and the letterbox) rather than sit in a corner.
            full = QRect(0, 0, width, height)
            if screen.geometry() != full:
                screen.setGeometry(full)
        self.top_bar.raise_()
        self.bottom_bar.raise_()
        # The note sits in the picture's middle (it is only up while the pane's output does not exist); `_place` is the
        # only writer of its geometry, like the bars'.
        note_rect = QRect()
        note = getattr(self, "unprocessed_note", None)
        if note is not None:
            note.adjustSize()
            hint = note.size()
            note_rect = QRect(max(0, (width - hint.width()) // 2), max(0, (height - hint.height()) // 2),
                              hint.width(), hint.height())
            if note.geometry() != note_rect:
                note.setGeometry(note_rect)
            note.raise_()
        # Only the VISIBLE bars take the mouse; the rest of the overlay is a hole the pane's compare/pan sees through.
        # A hidden top bar leaves no rect in the mask, so a click over where it would have been reaches the picture.
        mask = QRegion(bottom_rect)
        if getattr(self, "_unprocessed_shown", False):
            # The plate and the dark screen are ONE state: while the screen covers the pane, the whole overlay is its
            # surface, so the sentence is visible where it stands and the picture beneath is not clickable through it.
            mask = QRegion(QRect(0, 0, width, height))
        elif self.top_bar.isVisible():
            mask = mask | QRegion(top_rect)
        if mask != self._mask:
            self._mask = mask
            self.setMask(mask)
        if geometry_changed and self._overlay_setter is not None:
            self._overlay_bottom_base = None
            self._mark_overlay_dirty("top", "bottom", "full")
            self._schedule_overlay_compose()

    def _top_specs(self) -> list[ActionSpec]:
        return list(actions_for("top"))

    def _apply_overflow(self, available: int) -> None:
        """Collapse the lowest-priority tools into the "…" button when the row cannot hold them at this scale."""
        if available <= 0:
            return
        for spec in self._top_specs():
            self._buttons[spec.id].setVisible(visible_for(spec, self._state))
        for name, panel in self._group_panels.items():
            # A group whose every member has left (the whole view-mode capsule on a cell with no pair) leaves with
            # them: an empty plate is a control group for nothing. The zoom capsule stays.
            members = [self._buttons[spec_id] for spec_id in self._group_specs[name]]
            any_visible = any(not button.isHidden() for button in members)
            panel.setVisible(any_visible)
            if not any_visible:
                continue
            # A member whose `visible_when` changed invalidates the capsule's layout; without an explicit re-fit the
            # plate kept the width it had when its buttons were hidden (measured 2026-12-14).
            row = panel.layout()
            if row is not None:
                row.invalidate()
            panel.adjustSize()
        self._hidden_top = []
        needed = self.top_bar.sizeHint().width()
        if needed <= available:
            self.overflow_button.setVisible(False)
            return
        # Collapse by UNIT (a whole exclusive group moves together - half a mode row in a menu and half on the bar is
        # not a choice a person can read). Highest priority survives; zoom goes first, the modes last.
        units: dict[str, list[ActionSpec]] = {}
        for spec in self._top_specs():
            units.setdefault(spec.group or spec.id, []).append(spec)
        for _unit, specs in sorted(units.items(), key=lambda item: min(spec.priority for spec in item[1])):
            if needed <= available:
                break
            visible = [spec for spec in specs if not self._buttons[spec.id].isHidden()
                       and visible_for(spec, self._state)]
            if not visible:
                continue
            for spec in visible:
                self._buttons[spec.id].setVisible(False)
                self._hidden_top.append(spec)
            panel = self._group_panels.get(_unit)
            if panel is not None:
                panel.setVisible(False)     # the whole capsule went with its last visible button
            needed = self.top_bar.sizeHint().width()
        self.overflow_button.setVisible(bool(self._hidden_top))

    def _show_overflow_menu(self) -> None:
        """The collapsed tools, as a toolkit context menu anchored to the "…" button."""
        if not self._hidden_top:
            return
        from sli_ui_toolkit.widgets import entries_from_callbacks, popup_context_menu_for_anchor

        entries = []
        for spec in self._hidden_top:
            label = spec.text or spec.tip or spec.id
            entries.append((label, self._make_menu_handler(spec)))
        popup_context_menu_for_anchor(self.window(), self.overflow_button, entries_from_callbacks(entries))

    def _make_menu_handler(self, spec: ActionSpec):
        def handle() -> None:
            self._emit(spec)
        return handle

    # -- the ONE gate every emit passes ------------------------------------------------------------

    def _emit(self, spec: ActionSpec) -> None:
        """Start a catalog verb only if the one predicate allows it (button, shortcut and menu all come here)."""
        self._emit_verb(spec.command, spec.value)

    def _emit_verb(self, command: PreviewCommand, value: object = None) -> bool:
        """The single guarded emit: a disabled button, its shortcut and a menu entry ask the same question.

        The button is already disabled by `set_state`; this guard exists because the key chord and the overflow menu are
        not widgets that Qt disables, and before W3.5 they emitted regardless (C7). Answers whether the command was
        emitted, so a relative seek can remember only an accepted target.
        """
        if not can_run(command, self._state, value):
            return False
        if command is not PreviewCommand.SEEK_TO:
            # Any other transport/view command ends a pending relative-arrow run: the next arrow must start from the
            # fresh position, not from an intent issued before a play/step/mode change.
            self._seek_intent = None
        self.commandRequested.emit(command, value)
        return True

    # -- the one state pass ------------------------------------------------------------------------

    def set_state(self, state: PreviewState) -> None:
        """Apply the state to every widget in ONE pass; signals blocked while `checked` is written.

        A pass that changes only the clock fields (`playhead`/`produced`/`played`) goes through `apply_clock`, which
        updates the time readout and scrubber numbers without walking the action catalog or rebuilding the play/pause
        glyph. A structural change still runs the full pass below.
        """
        if self._has_state and self._controls_clock_only(self._state, state):
            self.apply_clock(state)
            self._settle_navigation_layers()
            return
        self._apply_full_state(state)
        self._settle_navigation_layers()

    @staticmethod
    def _controls_clock_only(previous: PreviewState, state: PreviewState) -> bool:
        """`_clock_only_change` plus the plate decision the controls paint from the same numbers."""
        if not _clock_only_change(previous, state):
            return False
        return bool(PreviewControls._plate_shown(previous)) == bool(PreviewControls._plate_shown(state))

    @staticmethod
    def _plate_shown(state: PreviewState) -> bool:
        reported = getattr(state, "not_ready", None)
        return not_ready(state) if reported is None else bool(reported)

    def _bottom_overlay_signature(self) -> tuple:
        """Everything the bottom bar's dynamic cells paint from; equal signatures mean identical pixels."""
        timeline = self.timeline
        state = timeline._preview_state()
        return (
            self.time_text.text(),
            int(timeline.value()),
            float(getattr(timeline, "_produced_fraction", 0.0)),
            bool(getattr(timeline, "_state_finished", False)),
            bool(output_unfinished(state)),
            bool(timeline.isEnabled()),
            int(timeline.width()), int(timeline.height()),
            float(timeline.devicePixelRatioF() or 1.0),
            int(self.time_text.width()), int(self.time_text.height()),
            float(self.time_text.devicePixelRatioF() or 1.0),
        )

    def apply_clock(self, state: PreviewState) -> None:
        """Clock-only fast path: time readout + timeline numbers, without the action loop or glyph rebuild.

        Safe before the first structural `set_state` (and if handed a structural change): it takes the full pass
        instead, never emitting a command and never leaving a widget stale. A clock state that renders the same
        text and timeline pixels as the current one does not re-render or republish the overlay layer.
        """
        if self._has_state and state == self._state:
            return
        if not self._has_state or not self._controls_clock_only(self._state, state):
            self._apply_full_state(state)
            return
        before_signature = self._bottom_overlay_signature()
        self._state = state
        text = f"{format_content_time(state.playhead)} / {format_content_time(state.duration)}"
        if self.time_text.text() != text:
            self.time_text.setText(text)
        self.timeline.apply_clock(state)
        if self._bottom_overlay_signature() == before_signature:
            return
        self._refresh_overlay_now("bottom")

    def _apply_full_state(self, state: PreviewState) -> None:
        """The structural pass: every widget, every catalog action, the plate and the layout."""
        self._has_state = True
        self._state = state
        # The ring is a claim about the CURRENT mode; with nothing on the pane there is no mode to claim. One property
        # write per pass, read by `CheckedOutlineLayer.applies` (the painter's own gate).
        for outlined in self._outline_buttons:
            outlined.setProperty("outlineAllowed", bool(state.picture))
        for spec in ACTIONS:
            button = self._buttons.get(spec.id)
            if button is None:
                continue
            button.setVisible(visible_for(spec, state))
            button.setEnabled(enabled_for(spec, state))
            if spec.checkable:
                checked = checked_for(spec, state)
                blocked = button.blockSignals(True)
                try:
                    if button.isChecked() != checked:
                        button.setChecked(checked)
                finally:
                    button.blockSignals(blocked)
            if spec.icon_when is not None:
                glyph = spec.icon_when(state)
                if glyph is not None:
                    # The state glyph is re-inked against the plate the button is actually built on, so the row's
                    # presentation (a filled transport member) is the spec passed here - not the catalog's ghost.
                    button.setIcon(bar_glyph(self._presented(spec), button.parentWidget(), source=glyph))

        self.time_text.setText(
            f"{format_content_time(state.playhead)} / {format_content_time(state.duration)}")
        self.timeline.set_state(state)
        # THE PANE'S EMPTY STATE AT AN UNPRODUCED MOMENT: nothing has been upscaled at this position, so the plate says
        # so instead of leaving the input's picture to read as the result. The same fact disables the transport: there
        # is no timeline of produced frames to play (the queue item whose job has written nothing).
        # The top-right groups are a claim about a picture, so they leave with it (see `_top_bar_wanted`). The mask is
        # rebuilt in `_place`, which `set_state` ends with, so a hidden bar cannot keep taking the mouse.
        wanted = self._top_bar_wanted(state)
        if self.top_bar.isVisible() != wanted:
            # TRACE the decision with every input it read: "why is the bar still there" was unanswerable from the
            # screenshot alone (2026-12-09), and this line is written only when the answer CHANGES - once per switch,
            # not ten times a second.
            members = ", ".join(
                f"{button.objectName() or '?'}:enabled={int(button.isEnabled())},hidden={int(button.isHidden())}"
                for button in self._top_members if button is not None)
            _log(f"preview top bar -> {'shown' if wanted else 'hidden'} "
                 f"(picture={int(state.has_picture())}, output_missing={int(output_missing(state))}, "
                 f"overflow_visible={int(self.overflow_button.isVisible())}, "
                 f"overflow_enabled={int(self.overflow_button.isEnabled())}, "
                 f"hidden_tools={[spec.id for spec in self._hidden_top]}, members=[{members}])")
            self.top_bar.setVisible(wanted)
        # The ENGINE's answer rides the state (rule 10, one decision); `None` is "not reported" and the same rule
        # over this snapshot is the fallback - never a second decision for a state that did report.
        reported = getattr(state, "not_ready", None)
        self._show_unprocessed(not_ready(state) if reported is None else bool(reported))
        # Visibility changes above can widen the row; re-run the collapse so the bars keep their place in the pane.
        self._place()
        self._overlay_bottom_base = None
        self._refresh_overlay_now("top", "bottom", "full")

    # -- transport ---------------------------------------------------------------------------------

    #: One arrow press moves this far; Shift moves ten times as far. Seconds, because the preview's clock is content
    #: time and the timeline reports it that way (`SEEK_TO` takes seconds).
    SEEK_STEP = 1.0
    SEEK_JUMP = 10.0
    #: How long a relative arrow step keeps leading the next step while the picture catches up, seconds. Matches the
    #: scrubber's own ask-hold window: an ask nothing answers must not own the next arrow for ever.
    SEEK_INTENT_HOLD_S = 3.0

    def _playhead(self) -> float:
        """Where the viewer is: the frame on SCREEN when known, else the requested position."""
        state = self._state
        if state.played is not None:
            return float(state.played)
        return float(state.playhead)

    def _pending_seek_target(self, playhead: float, now: float) -> float | None:
        """The still-open relative-arrow target, or `None` once the picture has answered it / it expired.

        Same three closers the scrubber uses for its own pending ask: the picture reached the target, a forward ask
        was passed, or the ask stood unanswered past `SEEK_INTENT_HOLD_S`. A target outside the clip is also dropped.
        """
        intent = self._seek_intent
        if intent is None:
            return None
        target, stamp, direction = intent
        if (now - float(stamp)) > self.SEEK_INTENT_HOLD_S:
            return None
        duration = float(self._state.duration)
        tolerance = max(0.05, 2.0 * self._state.frame_interval())
        if duration > 0.0 and (target < 0.0 or target > duration + 1e-6):
            return None
        # A growing file cannot show past its produced edge: an intent there was refused, not answered; do not let
        # it carry the next Left/Right further past the edge.
        if target > self._state.seekable_ceiling() + tolerance:
            return None
        if abs(playhead - target) <= tolerance:
            return None
        if direction > 0 and playhead > target:
            return None
        return float(target)

    def seek_by(self, delta: float) -> None:
        """Move the view by `delta` seconds through the session, which is the only place a target is clamped.

        The pane's key route and the scrubber share this method, and it asks the one predicate: a keyboard seek must not
        outrun the disabled scrubber (W3.5, C7's neighbour).

        RELATIVE steps compose on the still-open arrow target, not on the last painted frame: while a seek is in
        flight (a keyframe rewind of a 1 s GOP takes ~100-300 ms) the picture has not moved yet, so computing from
        `state.played` turned every auto-repeat into the SAME target - each press superseded the previous one without
        moving the viewer further. Holding an arrow now walks the target at the key-repeat rate; the decoder's single
        pending-seek slot coalesces the intermediate moments and lands on the latest one.
        """
        now = time.monotonic()
        playhead = self._playhead()
        pending = self._pending_seek_target(playhead, now)
        if pending is None:
            self._seek_intent = None
            base = playhead
        else:
            base = pending
        target = max(0.0, base + float(delta))
        if self._state.duration > 0.0:
            target = min(target, float(self._state.duration))
        # Holding an arrow against a clip edge asks for the same moment again: one open ask already covers it, and
        # minting a fresh press/ticket per auto-repeat only churns the gate.
        if pending is not None and abs(target - pending) <= 1e-9:
            return
        direction = 1 if target > playhead else (-1 if target < playhead else 0)
        if self._emit_verb(PreviewCommand.SEEK_TO, target):
            self._seek_intent = (float(target), now, direction)
        else:
            self._seek_intent = None

    def seek_to_start(self) -> None:
        self._seek_intent = None
        self._emit_verb(PreviewCommand.SEEK_TO, 0.0)

    def seek_to_end(self) -> None:
        self._seek_intent = None
        self._emit_verb(PreviewCommand.SEEK_TO, float(self._state.duration))

    def _on_seek_requested(self, seconds: float) -> None:
        # A direct strip click/drag is an absolute ask: the next arrow starts from where the viewer lands, not from a
        # previous keyboard intent.
        self._seek_intent = None
        self._emit_verb(PreviewCommand.SEEK_TO, float(seconds))

    # -- the focused scrubber's transport map (see PreviewTimeline.keyPressEvent) ---------------------

    def _on_timeline_play_pause(self) -> None:
        self._emit_verb(PreviewCommand.PLAY_PAUSE)

    def _on_timeline_seek_edge(self, edge: str) -> None:
        if edge == "start":
            self.seek_to_start()
        elif edge == "end":
            self.seek_to_end()

    def _on_timeline_step(self, frames: int) -> None:
        if frames < 0:
            self._emit_verb(PreviewCommand.STEP_BACK)
        elif frames > 0:
            self._emit_verb(PreviewCommand.STEP_FORWARD)

    def button(self, spec_id: str) -> Button | None:
        """The widget behind an id (tests and the live proof read the real button, not a look-alike)."""
        return self._buttons.get(spec_id)

    def hidden_tools(self) -> list[str]:
        return [spec.id for spec in self._hidden_top]
