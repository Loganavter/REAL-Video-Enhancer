"""The deck: a grid of tiles, one of which opens into a stage beside a rail.

Why this exists (owner, 2026-12-03: *"иди думай как сделать хорошо наподобие этого"*, with a page of tiles that
morphs into a mini rail plus one large panel). A settings page that states six pipelines as six stacked forms reads
as a wall of rows; the same six as TILES read at a glance (what is on, which model, how much), and the parameters of
one stage are one click away.

The reference is a browser page using CSS grid plus the Web Animations API. Qt has neither, so this widget is built
from the two things Qt does have:

* **absolute placement.** A `QLayout` cannot animate its children, so the deck places its tiles itself and animates
  their `geometry`. That is what makes the rail slide and the stage grow instead of snapping;
* **one state machine.** `grid` (all tiles, equal) → `open` (one stage + a mini rail) → `grid`. Nothing else exists,
  so there is no third "in between" state to get stuck in.

What it deliberately does NOT do: SCALE a tile's CONTENT. The reference scales a DOM node; a Qt widget is painted at
its own size, and scaling a form would scale its font hinting into mush. Instead ONE scalar - the tile's `morph` -
paints the face's icon scale, the name block's alpha, the plate radius and the stage band while the box grows: the
content fades and re-corners in place, it is never scaled or swapped, and every control stays legible at every
moment. Painted alpha means no `QGraphicsOpacityEffect` offscreen pass per frame. `morph` is derived from the tile's
own geometry animation, so a tile has exactly one clock and frame 0 paints exactly what the frame before it painted.

Hosted children (a preview, the stage panel) are placed ONCE per transition, at the box they will occupy when the
frame arrives; the moving card clips them (`kcollapsiblegroupbox.cpp` pins the layout to the target height and clips).

API (a host builds tiles, then listens):

    deck = TileDeck(parent)
    deck.add_tile("upscale", title="Upscale", detail="2x", icon=icon, accent=QColor("#0ea5e9"))
    deck.tile("upscale").set_panel(form_widget)      # the real controls, reparented into the body scroller
    deck.tile("upscale").set_face_picture(preview)   # host-owned preview, placed by the deck
    deck.tile("upscale").set_header_picture(preview) # ... and its mate in the open stage's header
    deck.tile("upscale").set_face_image(pixmap)      # static image the DECK paints and clips itself
    deck.tile("upscale").set_header_image(pixmap)    # ... in the stage header's slot
    deck.opened.connect(on_opened)                    # tile id
    deck.open("upscale") / deck.close() / deck.toggle("upscale")

The mockup (`tiles(1).html`) supplies the geometry: a 190 wide grid card at 24 px radius, 96x96 mini tiles, a
SQUARE picture slot above a bottom-centred name block, a 126x84 stage-header slot, and 20 px of body padding. The
card's height is derived from that square slot plus the pads and the name strip (`TILE_HEIGHT`), so a 1:1 preview
fits whole. The card is ONE design box resolved at the live `UiScale` factor: the deck's own width picks how many
cards fit a row (and leaves the rest as margin), it never stretches or squashes one. Both picture slots are rounded 16/12 px plates, and
a hosted preview is masked to its slot so a child widget cannot paint square corners over the plate. The deck
strokes ONE 1 px border last, after every fill, so all four edges read the same width; and a panel taller than
the stage cap scrolls inside a frame-less `OverlayScrollArea` instead of being clipped at the bottom.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, NamedTuple, cast

from PySide6.QtCore import (Property, QEasingCurve, QEvent, QLineF, QPoint, QPointF, QPropertyAnimation, QRect, QRectF,
                            QSize, Qt, QTimer, Signal)
from PySide6.QtGui import (QColor, QFontMetrics, QIcon, QLinearGradient, QPainter, QPen, QPixmap,
                           QRegion)
from PySide6.QtWidgets import QGraphicsOpacityEffect, QWidget

from sli_ui_toolkit.theme import ThemeManager
from sli_ui_toolkit.ui.managers.nav_rows import group_visual_rows
from sli_ui_toolkit.ui.managers.ui_font import ui_font
from sli_ui_toolkit.ui.managers.ui_metrics import connect_ui_metrics
from sli_ui_toolkit.ui.managers.ui_scale import scaled_px
from sli_ui_toolkit.ui.widgets.atomic.focus_ring import paint_focus_ring
from sli_ui_toolkit.ui.widgets.atomic.minimalist_scrollbar import OverlayScrollArea
from sli_ui_toolkit.ui.widgets.helpers.icon_pixmap import normalized_icon_pixmap
from sli_ui_toolkit.ui.widgets.helpers.motion import motion_duration_ms
from sli_ui_toolkit.ui.widgets.helpers.paint_contract import (
    rounded_rect_path,
    set_rounded_clip,
)
from sli_ui_toolkit.ui.widgets.helpers.paint_device import painter_dpr
from sli_ui_toolkit.ui.widgets.helpers.snapshot_alpha import (
    SnapshotAlphaOverlay,
    render_widget_snapshot,
)
from sli_ui_toolkit.ui.widgets.text.elide import elide_to_width
from sli_ui_toolkit.ui.widgets.text.plain import paint_plain_block
from sli_ui_toolkit.ui.widgets.helpers.token_overrides import (
    TokenOverrideMixin,
    resolve_optional_token,
)

from ...text import i18n

if TYPE_CHECKING:
    from sli_ui_toolkit.ui.widgets.buttons import Button

# -- design geometry (design px, multiplied through `scaled_px`, never cached at import) -----------------
#: The mockup's grid slot (`tiles(1).html`): 190 wide at its own column, 24 radius. ONE card box for every tile of
#: the deck, resolved through `scaled_px` at the live `UiScale` factor and NEVER from the deck's own width or height:
#: a wider settings column changes how many cards stand in a row and leaves the excess as margin, while the card
#: itself changes only when the UI factor does (owner decision 2026-12-04).
TILE_WIDTH = 190
#: The rail's width while one tile is open: a mini tile plus the deck's own padding.
RAIL_WIDTH = 112
#: A mini tile in the rail. SQUARE since 2026-12-07: a mini's picture fills its plate, and the shipped square
#: renders are 240x240 / 96x96, so the old 96x88 box gave 8 px of the clip away top and bottom (owner: "в столбце
#: место для ассета почему-то не квадратное"). The slot inside the plate is 96 - 2 * 8 = 80 px wide and is now as
#: tall, so a 1:1 render lands whole.
MINI_SIZE = 96
MINI_HEIGHT = 96
#: Between tiles, and around the deck.
GAP = 16
#: Corner radii, all design px (mockup `tiles(1).html`).
TILE_RADIUS = 24
MINI_RADIUS = 16
FACE_PICTURE_RADIUS = 16
HEADER_PICTURE_RADIUS = 12
BODY_CARD_RADIUS = 16
#: Face: 8 px sides, 8 px top, 10 px bottom, 8 px between the picture slot and the name block, and a 38 px strip
#: reserved for the name line, its 2 px gap and the detail line (20 + 2 + 15 at the default metrics, plus one spare
#: pixel so a taller hinted face cannot push the detail baseline into the bottom pad).
FACE_PAD_X = 8
FACE_PAD_TOP = 8
FACE_PAD_BOTTOM = 10
FACE_GAP = 8
FACE_NAME_BLOCK = 38
#: The face's picture slot is SQUARE: its side is the card's inner width (`190 - 2 * 8 = 174`), so a 1:1 preview
#: fits whole instead of being covered and cut top and bottom (owner decision 2026-12-05). The card's height is
#: DERIVED from that side plus the strip
#: below it - never a separate magic number, so the slot can never drift back out of square.
FACE_SLOT = TILE_WIDTH - 2 * FACE_PAD_X
TILE_HEIGHT = FACE_PAD_TOP + FACE_SLOT + FACE_GAP + FACE_NAME_BLOCK + FACE_PAD_BOTTOM
#: Stage header: `padding: 18px 20px` (vertical/horizontal), 14 px gaps, a 126x84 picture, a 22 px title and a
#: 40 px circular close control on a surface plate.
HEADER_PAD_X = 20
HEADER_PAD_Y = 18
HEADER_GAP = 14
#: The picture slot is 3:2 - the wide loop's OWN ratio (240x160), not the mockup's 128x80 (1.6). With 128x80 a
#: covering fit threw away 5 px of the clip's height (owner decision 2026-12-07); at 126x84 the
#: 240x160 render scales to exactly the slot, so one uniform scale shows all of it. Keep the ratio exact:
#: `HEADER_PICTURE_W * 160 == HEADER_PICTURE_H * 240` (gated in `test_tile_deck_shell.py`).
HEADER_PICTURE_W = 126
HEADER_PICTURE_H = 84
HEADER_TITLE_PX = 22
#: The RAIL's ADD control: a small plate in the mini card's top-right corner, shown only while the card is hovered
#: (owner decision 2026-12-07).
ADD_SIZE = 24
ADD_ICON = 14
ADD_PAD = 4

CLOSE_SIZE = 36
#: The close control's glyph: a 24 px viewBox drawn at 18 px inside a 36 px circular plate.
CLOSE_ICON = 18
#: Stage body padding; cards inside it own a 16 px radius and their own plate (see BODY_CARD_RADIUS).
BODY_PAD = 20
#: Accent wash over the surface: 10 % on a resting face (the mockup's gradient, which mostly shows in the name
#: strip because the picture covers the slot), 8 % more on hover, 12 % for the header band.
FACE_ACCENT = 0.10
FACE_HOVER_ACCENT = 0.08
HEADER_ACCENT = 0.12
#: The stage never renders shorter than this even when a panel's hint is tiny (a form with one row would collapse).
STAGE_MIN_HEIGHT = 176
#: ... and never narrower than this: with the rail, it is the deck's narrowest open box (`minimumSizeHint`).
STAGE_MIN_WIDTH = 180
#: ... and never longer than this: a taller panel scrolls inside itself (the deck does that now, in an
#: internal overlay scroll area), the deck does not grow without bound and push the page off screen.
STAGE_MAX_HEIGHT = 420
#: The style hint's 200 ms desktop default maps here. The LIVE duration is derived from
#: `QStyle.SH_Widget_Animation_Duration` and clamped to 320-400 ms (plan-tile-deck-motion-2026-12-04, P1); this
#: constant is the documented budget for hosts that quote it, not a hard-coded duration.
ANIM_MS = 360
#: The point of a flight at which the hosted face and the stage header swap (and a closing card drops its
#: body). Near the end on purpose: the wide stage picture/body stays until the card has almost arrived, and
#: an opening card keeps its face until it has almost become the stage (owner, 2026-12-05).
HANDOVER_AT = 0.97
#: The face content's own fade, as the mockup states it: 35 % of the flight (`face.animate` 0..DURATION*.35).
FACE_FADE = 0.35
#: The hosted picture's travel into (or out of) the stage header's slot is done by this point of the flight.
PICTURE_TRAVEL = 0.5
#: The closing card's BODY (the panel) goes a little earlier than the face arrives: at 0.97 the card is
#: already a grid tile, and a stage panel clipped by it read as a stray white box inside the card
#: (measured live 2026-12-05: a lone "On" row over the dark plate at ~0.95).
BODY_HANDOVER_AT = 0.85
#: The panel's opacity on the first frame of an open; it reaches 1.0 at the end of the animation.
PANEL_ALPHA_START = 0.8
#: Steps of the panel's fade while a flight runs - 24 is one step per ~25 ms at a 60 Hz flight.
PANEL_FADE_STEPS = 24
MOTION_MIN_MS = 320
MOTION_MAX_MS = 400

#: Semantic catalogue keys for the deck chrome (RVE owns these strings with the tile deck).
DECK_ACCESSIBLE_DESCRIPTION_KEY = "ui.process.general_settings.deck_accessible_description"
DECK_CLOSE_KEY = "ui.process.general_settings.deck_close"
DECK_ADD_ANOTHER_KEY = "ui.process.general_settings.deck_add_another"
DECK_ADD_KEY = "ui.process.general_settings.deck_add"


def _motion_curve(*, opening: bool = True) -> QEasingCurve:
    """The curve for one direction: the mockup's cubic-bezier(.22, 1, .36, 1) growing, `OutCubic` shrinking.

    Direction-dependent easing is a deliberate choice, not one curve for both ways (R11, Plasma `panelview.cpp`
    1756-1759). Opening decelerates into place. CLOSING is front-loaded (`OutCubic`): the card collapses quickly and
    the grid fills in behind it, because the neighbours' own curve is HELD until the card has left the space - an
    `InCubic` close (slow start) would read as the card hanging over the grid it is supposed to release.

    The bezier's end point must stay exactly (1, 1) or Qt warns and falls back to linear. `OutQuint` where
    PySide6 predates 6.12's static factory.
    """
    if not opening:
        return QEasingCurve(QEasingCurve.Type.OutCubic)
    if hasattr(QEasingCurve, "fromCubicBezier"):
        # PySide6-stubs predates 6.12's static factory; the runtime has it (guarded by hasattr above).
        return QEasingCurve.fromCubicBezier(QPointF(0.22, 1.0), QPointF(0.36, 1.0))  # type: ignore[attr-defined]
    return QEasingCurve(QEasingCurve.Type.OutQuint)

def _deferred_curve() -> QEasingCurve:
    """The same mockup curve, held near zero for the first ~40 % of the clock.

    Used by the card that is morphing while its neighbours travel to the rail (open) or back to the grid (close):
    they leave/arrive first, and only then does the card take the space - otherwise the four cards' whole path runs
    UNDER the growing card, which is what the owner saw on 2026-12-05 ("сейчас весь их путь идет прямо под
    раскрывающейся карточкой"). One animation per tile still: this is a curve, not a second clock.
    """
    if hasattr(QEasingCurve, "fromCubicBezier"):
        return QEasingCurve.fromCubicBezier(QPointF(0.45, 0.0), QPointF(0.80, 1.0))  # type: ignore[attr-defined]
    return QEasingCurve(QEasingCurve.Type.InOutQuint)



class _PaintForm(NamedTuple):
    """One tile's painted state as SCALARS - the painter never reads a `_state` flag (R7, R12).

    `morph` blends two of these (the look the tile had when the transition started, and the form of its
    destination state), so every painted number is a function of the one scalar: the frame moves and the
    radius, the name block, the face content, the stage band and the mini layout move with it.

    * `name`   - name/detail block alpha (1 on a grid card, 0 on a mini and on the stage)
    * `face`   - face content alpha (plate, picture placeholder, accent wash)
    * `header` - stage band + header content alpha
    * `mini`   - 0 = grid card layout, 1 = rail mini layout (the face slot fills the box, no name strip)
    """

    name: float
    face: float
    header: float
    mini: float


#: The painted form of each resting state. `open` keeps the grid radius (a stage is a 24 px card, not a mini).
_GRID_FORM = _PaintForm(name=1.0, face=1.0, header=0.0, mini=0.0)
_MINI_FORM = _PaintForm(name=0.0, face=1.0, header=0.0, mini=1.0)
_OPEN_FORM = _PaintForm(name=0.0, face=0.0, header=1.0, mini=0.0)
_FORM_BY_STATE = {"grid": _GRID_FORM, "mini": _MINI_FORM, "open": _OPEN_FORM}
#: How long the form stays COMPLETELY invisible at the start of an open (and, mirrored, vanishes that early on a
#: close). Owner decision 2026-12-07.
FADE_HOLD = 0.30


def panel_fade_alpha(progress: float, opening: bool) -> float:
    """The form's opacity for a flight *progress* (0..1 of the LINEAR clock): invisible for a while, opaque at the end.

    Owner decision 2026-12-07: the curve holds ZERO through the first `FADE_HOLD` of the flight and then climbs as a
    quadratic ease-in over what is left: p = 0.30 -> 0.00, 0.5 -> 0.08, 0.8 -> 0.51, 0.95 -> 0.86, 1.0 -> 1.00. The
    form is on the card's own plate until it starts to appear, and the last stretch carries the approach to opaque.

    A close walks the SAME path backwards (its curve is this one mirrored in time), so the two gestures stay mirror
    images. `BODY_HANDOVER_AT` still decides when the body stops being painted at all - the curve only governs the
    opacity while it is.
    """
    p = max(0.0, min(1.0, float(progress)))
    x = p if opening else 1.0 - p
    if x <= FADE_HOLD:
        return 0.0
    t = (x - FADE_HOLD) / (1.0 - FADE_HOLD)
    return t * t


#: A tile nothing has been shown on yet: morph 0 paints this, so `morph` still gates content on a fresh tile.
_BLANK_FORM = _PaintForm(name=0.0, face=0.0, header=0.0, mini=0.0)


def _blend_form(start: _PaintForm, end: _PaintForm, fraction: float) -> _PaintForm:
    """`start` -> `end` at *fraction*, clamped; the one place a painted scalar is derived from `morph`."""
    f = max(0.0, min(1.0, float(fraction)))
    return _PaintForm(*(a + (b - a) * f for a, b in zip(start, end)))


def _blend_rect(start: QRect, end: QRect, fraction: float) -> QRect:
    """Both corners blend, so a slot grows/shrinks toward the box it will occupy instead of jumping."""
    f = max(0.0, min(1.0, float(fraction)))
    left = int(round(start.left() + (end.left() - start.left()) * f))
    top = int(round(start.top() + (end.top() - start.top()) * f))
    width = int(round(start.width() + (end.width() - start.width()) * f))
    height = int(round(start.height() + (end.height() - start.height()) * f))
    return QRect(left, top, max(0, width), max(0, height))


def _tint(surface: QColor, accent: QColor, fraction: float) -> QColor:
    """The mockup's wash: *fraction* of `accent` over an opaque `surface`.

    Both tokens are opaque, so a plain channel lerp IS the composite - there is no transparency to resolve. Alpha
    stays 255: a translucent fill would let the page behind the tile change the wash between themes.
    """
    amount = max(0.0, min(1.0, float(fraction)))
    return QColor(
        int(round(surface.red() + (accent.red() - surface.red()) * amount)),
        int(round(surface.green() + (accent.green() - surface.green()) * amount)),
        int(round(surface.blue() + (accent.blue() - surface.blue()) * amount)),
    )


def _set_shown(widget: QWidget | None, shown: bool) -> None:
    """Show or hide a CHILD by its OWN flag, never by `isVisible()`.

    `isVisible()` is False for every child of a window that is not up yet, so a hide gated on `isVisible() != shown`
    is silently skipped and Qt then shows the child the moment the window appears - and `_sync_*` runs once at build,
    so nothing corrects it until the next state flip. Measured 2026-12-09: every grid card carried its stage header's
    picture (a second copy of the artwork at the header slot) until a card was opened and closed.
    """
    if widget is None:
        return
    if shown == (not widget.isHidden()):
        return
    widget.setVisible(shown)


class DeckTile(QWidget, TokenOverrideMixin):
    """ONE tile: a face that opens it, and the panel it opens into.

    The tile paints its own shell (surface, one 1 px stroke LAST, rounded) and its face (picture slot, bottom-centred
    name and detail). When it opens, the host's form is placed in a frame-less scroller under a header with a picture
    slot, a title and a close button. The tile never reaches into that form: it is reparented, and every signal the
    host already connected keeps working.
    """

    #: Emitted when the face is activated (a click, Space or Return). The deck answers by opening this tile.
    activated = Signal(str)
    #: Emitted when the panel's close button is pressed.
    closed = Signal(str)
    #: Emitted when the RAIL card's add control is pressed: open this tile IN ADDITION to the ones already open. The
    #: card's own click stays a swap (owner decision 2026-12-07).
    add_requested = Signal(str)
    #: The pointer entered/left the tile. A host that owns the face/header picture uses it to play the artwork only
    #: while the card is pointed at (owner, 2026-12-04).
    hovered_changed = Signal(bool)

    def __init__(self, tile_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._id = str(tile_id)
        self._title = ""
        self._detail = ""
        self._hover_facts = ""          # the ONE line a host adds under the name in a rail card's hover
        self._icon: QIcon | None = None
        self._accent: QColor | None = None
        self._state = "grid"            # grid | mini | open
        self._panel: QWidget | None = None
        #: The host panel lives inside this frame-less, transparent scroll area. The DECK positions it against the
        #: final box; the AREA only provides scrolling when the panel is taller than the stage body.
        self._scroll: OverlayScrollArea | None = None
        #: The flight's linear fraction (clock time); the panel fade follows it, not the eased `morph`.
        self._flight_progress: float | None = None
        #: Every content alpha the fade applied during the current flight - a host trace reads it back.
        self._alpha_trace: list[float] = []
        #: The same list kept after the flight (a late relayout clears the live one).
        self._alpha_flight: list[float] = []
        #: True while the LIVE panel is expected to paint (the snapshot, when up, must be the only one).
        self._panel_paint_live = True
        #: Any frame where the live panel and the fade's snapshot could both paint - an audit trail for the harness.
        self._paint_violations: list[tuple[float, str]] = []
        #: True while the last progress came from the clock (see `set_flight_progress`).
        self._progress_from_clock = False
        #: One record per painted tick - a rolling JOURNAL, never cleared by a new flight. A late relayout after a
        #: close starts another blend, and a per-flight list then held a single tick (measured 2026-12-06); a reader
        #: slices the journal by `wall`.
        self._flight_ticks: list[tuple] = []
        #: The panel's own rendering, composited at an opacity while a flight runs (a snapshot, not an effect).
        self._snapshot: SnapshotAlphaOverlay | None = None
        #: The body's picture taken at the START of a transition, while the form is certainly on screen.
        self._preflight_frame: QPixmap | None = None
        #: The 0-opacity effect that keeps the live form from painting under its picture (it stays visible).
        self._panel_suppress: QGraphicsOpacityEffect | None = None
        self._snapshot_frame: QPixmap | None = None
        self._snapshot_alpha = 1.0
        #: Painted blend ticks and the wall clock of the first/last of them - `flight_report` reads them (a trace).
        self._morph_ticks = 0
        self._flight_t0: float | None = None
        self._flight_last: float | None = None
        #: Preview widgets are the host's; the deck parents and positions them, never paints or animates them.
        self._face_picture: QWidget | None = None
        self._header_picture: QWidget | None = None
        #: A static face/header IMAGE is painted by the deck itself, through the same rounded slots as a hosted
        #: preview. No pixmap cache: the slot, its radius and the device ratio are resolved at paint time, so a theme,
        #: scale, DPR, radius or size change is always reflected (there is no stale key to invalidate).
        self._face_image: QPixmap | None = None
        self._header_image: QPixmap | None = None
        #: The box the deck is animating this tile toward. The panel is laid out against THIS (once), never
        #: against an intermediate frame - otherwise a form re-wraps its text on every tick.
        self._final_geometry: QRect | None = None
        #: The look the tile has when a transition starts; `morph` blends from it to `_state`'s own form. Painted
        #: state is therefore a function of ONE scalar, and frame 0 paints exactly what frame -1 painted (R12).
        self._paint_from: _PaintForm = _BLANK_FORM
        #: A host override for the plate behind the hosted pictures (`label.image.background` otherwise). A loop with
        #: cut corners reads against a white plate as a halo; a host may state the colour the artwork expects.
        self._plate_colour: QColor | None = None
        #: A host override for the CARD's surface (the plate the face and the name strip sit on). A host that wants
        #: its artwork on a black plate states it here; the name/detail ink flips to light on a dark surface.
        self._surface_colour: QColor | None = None
        #: The tile whose card is morphing right now (open: the tile opening, close: the one leaving). Its frame
        #: waits for its neighbours on open and leads them on close, so the others' path is never under the card.
        self._transition_tile: str | None = None
        self._morph = 1.0
        self._hover = False
        #: Local hover sources: the tile itself and its child add control. Logical hover is their OR, so the
        #: parent/child sandwich needs no global pointer lookup.
        self._hover_card = False
        self._hover_add = False
        #: True while a press landed during a transition: its release is swallowed too, so a press-before/settle-
        #: after pair cannot activate a tile the pointer started on mid-flight (R21).
        self._press_gated = False
        #: Ring modality: set by focusInEvent through the shared resolver, never by a literal (mouse focus must not
        #: light a ring on a card). The tile paints its own ring with `paint_focus_ring`, the same helper Slider and
        #: Switch use — there is no second ring implementation here.
        self._keyboard_focus = False
        #: The stage header's close control and the rail's add control are LAZY. A card that has never opened owns
        #: neither Button - each one carries its own event filter, tooltip, focus and icon - and a closed grid of tiles
        #: is just painters, not a row of hidden stage machines. The first need builds the control AND places it in the
        #: same pass (`_set_state` before `set_final_geometry`), so no paint ever sees it at its default (0, 0).
        self._close: Button | None = None
        self._add: Button | None = None
        #: A panel handed over at build time stays with its host until the tile first opens. Reparenting it into a scroll
        #: area nobody can see was the other half of the hidden stack (viewport, two custom bars, edge fade).
        self._panel_attached = False
        self._name_font = ui_font(pixel_size=15, weight=600)
        self._detail_font = ui_font(pixel_size=11)
        self._header_font = ui_font(pixel_size=HEADER_TITLE_PX, weight=600)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # The keymap is a fact about the control, not about its current title (timeline_widget does the same).
        self.setAccessibleDescription(i18n.tr(DECK_ACCESSIBLE_DESCRIPTION_KEY))
        # The cursor follows the card's STATE: a closed/rail card is clickable (hand), the open stage is a form
        # (arrow). It never follows hover or the global pointer; `_set_state` flips it on the state transition.
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        try:
            ThemeManager.get_instance().theme_changed.connect(self.update)
        except Exception:  # pragma: no cover - a manager without a theme
            pass
        connect_ui_metrics(self, self._metrics_changed)

    def retranslate(self, language: str | None = None) -> None:
        """Restate the deck chrome's own strings after a language switch."""
        self.setAccessibleDescription(i18n.translate(DECK_ACCESSIBLE_DESCRIPTION_KEY, language))
        if self._close is not None:
            self._close.setAccessibleName(i18n.translate(DECK_CLOSE_KEY, language))
        if self._add is not None:
            self._add.setAccessibleName(i18n.translate(DECK_ADD_ANOTHER_KEY, language))
            self._add.setToolTip(i18n.translate(DECK_ADD_KEY, language))

    # -- content -------------------------------------------------------------------------------------

    def tile_id(self) -> str:
        return self._id

    def state(self) -> str:
        return self._state

    def set_content(self, *, title: str, detail: str = "", icon: QIcon | None = None,
                    accent: QColor | None = None) -> None:
        """State what the face says. `detail` is the one line under the name (a model, a factor, "off")."""
        self._title = str(title or "")
        self._detail = str(detail or "")
        self._icon = icon
        self._accent = QColor(accent) if accent is not None else None
        self.setAccessibleName(self._title)
        self._sync_tooltip()
        self.update()

    def set_title(self, title: str) -> None:
        """Restate only the name - a host whose captions come from a catalogue sets it on every language pass."""
        title = str(title or "")
        if title == self._title:
            return
        self._title = title
        self.setAccessibleName(title)
        self._sync_tooltip()
        self.update()

    def _hover_text(self) -> str:
        """What this card says on hover - and the ONE place that decides whether it says anything.

        Only a RAIL card needs a hover. Its `mini` form paints no name block, so a column of minis beside an open stage
        has no way to tell one stage from another (owner decision 2026-12-07). A
        GRID card paints its name under the artwork, and an OPEN stage paints it in the band: a popup that repeats what
        is already on screen teaches the reader to ignore tooltips, and on an open card it surfaced over the CLOSE
        button (owner decision 2026-12-07).
        """
        if self._state != "mini":
            return ""
        return "\n".join(part for part in (self._title.strip(), self._hover_facts.strip()) if part)

    def _sync_tooltip(self) -> None:
        """State the card's hover, on the card and on the hosted picture the cursor is actually over.

        The text is composed here rather than by the host, so a host only states its facts (`set_hover_facts`) and the
        grid/open silence follows the card's own STATE - a host pass that ran while the deck was in the grid cannot
        leave a hover behind on a card that later became a rail mini, and a card that returns to the grid loses the
        rail's hover at the same moment it becomes a grid card. The toolkit's application-wide filter
        (`install_application_tooltips`) renders it as its themed bubble.
        """
        text = self._hover_text()
        self.setToolTip(text)
        # The FACE picture is a host widget that covers the rail card, so the cursor is over IT: Qt asks it first and
        # never reaches the tile's own line. The stage HEADER is deliberately left alone - it is chrome of the open
        # card, where the name is painted, and it sits under the close button.
        if self._face_picture is not None:
            self._face_picture.setToolTip(text)
        if self._header_picture is not None:
            self._header_picture.setToolTip("")

    def title(self) -> str:
        """The card's name - the string a host composes its hover text from."""
        return self._title

    def set_detail(self, detail: str) -> None:
        """Restate only the detail line - the live fact a host keeps up to date (a factor, a model, on/off)."""
        detail = str(detail or "")
        if detail == self._detail:
            return
        self._detail = detail
        self.update()

    def set_hover_facts(self, facts: str) -> None:
        """State the ONE line a host adds under the card's name in a rail hover (a stage's parameters).

        The card owns the rule: the facts are shown only while it is a rail mini, and the name is put first by the card,
        so a host never composes the whole text and never has to know the card's state.
        """
        facts = str(facts or "")
        if facts == self._hover_facts:
            return
        self._hover_facts = facts
        self._sync_tooltip()

    def set_picture_plate(self, colour) -> None:
        """State the colour behind this tile's hosted pictures (`None` restores the theme token)."""
        self._plate_colour = QColor(colour) if colour is not None else None
        self.update()

    def set_surface_colour(self, colour) -> None:
        """State the card's own surface colour (`None` restores the theme token)."""
        self._surface_colour = QColor(colour) if colour is not None else None
        self.update()

    def _surface(self) -> QColor:
        return self._surface_colour or self._colour("surface.background", "#2c313c")

    def painted_surface_colour(self) -> QColor:
        """The exact colour ``paintEvent`` fills the card surface with."""
        return QColor(self._surface())

    def _ink(self) -> QColor:
        """The name/detail ink: the theme's TEXT role, flipped to white on a host's dark surface.

        A deck is a composite the palette does not give a family of its own, so it reads the neutral roles only
        (`Text`, `separator.color`, `surface.background`) - the host gate rejects a family token in a file that
        declares no family, and a dialog token here was borrowing another widget's palette.
        """
        if self._surface_colour is not None and self._surface_colour.lightness() < 128:
            return QColor("#ffffff")
        return self._colour("Text", "#1f1f1f")

    #: The "well" a hosted picture sits in - `#161922` in BOTH themes, as the mockup states it
    #: (`.fx { background: #161922; border-radius: 16px }`). The theme token `label.image.background` is WHITE in the
    #: light theme, so the picture's rounded corners showed a sharp white wedge inside a dark artwork (owner,
    #: 2026-12-05: "никакого внезапного белого быть не должно"). A host may still override it per tile.
    PLATE = "#161922"

    def _plate(self) -> QColor:
        """The host's override, then the `deck.plate` token, then the constant.

        The constant stays as the last resort so a host running against an older palette keeps the same colour instead
        of painting nothing; the token exists because a literal here was a colour no table owned (2026-12-09).
        """
        if self._plate_colour is not None:
            return self._plate_colour
        colour = resolve_optional_token(self, "deck.plate")
        return QColor(colour) if colour is not None else QColor(self.PLATE)

    def set_panel(self, panel: QWidget | None) -> None:
        """Hand the stage widget over; it is reparented into the internal scroll area on FIRST OPEN, identity preserved.

        `QScrollArea.setWidget` deletes the previous widget, so take it back first: a host that swaps a panel must
        still own the old one. Building the scroll area here used to give every closed card a viewport, two custom
        bars and an edge fade nobody could see; the panel now stays with its host until the tile actually opens.
        The scroll area is frame-less and transparent, so visually the panel is still a child of the tile - it just
        scrolls instead of being cut when it is taller than the stage body.

        Host contract while the stage is closed: the panel stays parentless (and hidden if it was shown) until the
        tile first opens, then it is reparented into the tile's scroll area before the opening layout is measured, so
        it inherits the deck's font/theme on that first frame. Because a window-wide `findChildren` walk cannot see a
        parentless panel, a host that installs typography or theme hooks across its window must apply them to each
        tile panel explicitly at build time as well.
        """
        if self._panel is not None and self._panel is not panel:
            if self._scroll is not None and self._scroll.widget() is self._panel:
                self._scroll.takeWidget()
            self._panel.hide()
            self._panel.setParent(None)
        self._panel = panel
        self._panel_attached = False
        if panel is None:
            if self._scroll is not None:
                self._scroll.hide()
        elif self._state == "open":
            # A host that fills the panel while the stage is ALREADY open needs it attached now, not on the next flip.
            self._ensure_panel_attached()
        else:
            # The panel is detached until first open; a host that hands over an already-shown widget must not leave a
            # stray top-level window on screen (the old eager attach handled this via panel.setVisible(False)).
            panel.setVisible(False)
        self.updateGeometry()

    def _ensure_panel_attached(self) -> None:
        """Reparent the stored panel into the scroll area the first time this tile opens (once per panel)."""
        panel = self._panel
        if panel is None or self._panel_attached:
            return
        scroll = self._ensure_scroll()
        if scroll.widget() is not panel:
            scroll.takeWidget()         # never let Qt destroy the host's previous widget
            scroll.setWidget(panel)
        panel.setVisible(self._state == "open")
        panel.installEventFilter(self)  # its own LayoutRequest re-states the stage's height (see eventFilter)
        self._panel_attached = True
        self._place_panel()

    def reset_panel_scroll(self) -> None:
        """A stage opens at the TOP-LEFT of its form, whatever offset a previous stage or a focus scroll left."""
        if self._scroll is None:
            return
        self._scroll.horizontalScrollBar().setValue(0)
        self._scroll.verticalScrollBar().setValue(0)

    def panel(self) -> QWidget | None:
        """The EXACT widget the host passed in - reparenting into the scroll area does not wrap its identity."""
        return self._panel

    def prepare_stage_measure(self) -> None:
        """Force the panel's layout CHAIN to answer its real size hint before the deck measures the stage.

        A `QWidget` that has never been laid out answers from widgets whose own layouts never ran; the panel a host
        hands over at build time is exactly that. Measured on the live window (2026-12-04): the same panel answered
        106 px on the first measure and 232 px one event-loop turn later, so the stage opened with every card row
        compressed to zero until something else resized it. Activating the chain is cheap - the open tile only, and
        only while measuring - and makes the first answer the true one.
        """
        panel = self._panel
        if panel is None:
            return
        panel.ensurePolished()
        for widget in (panel, *panel.findChildren(QWidget)):
            layout = widget.layout()
            if layout is not None:
                layout.activate()

    def scroll_area(self) -> OverlayScrollArea | None:
        """The internal body scroller (exposed so a host/test can inspect the overflow without guessing)."""
        return self._scroll

    def _ensure_scroll(self) -> OverlayScrollArea:
        if self._scroll is None:
            scroll = OverlayScrollArea(self, widget_resizable=False,
                                       reserve_scrollbar_space=False, corner_radius=0)
            scroll.setObjectName(f"deckScroll_{self._id}")
            scroll.setAutoFillBackground(False)
            scroll.hide()
            self._scroll = scroll
        return self._scroll

    def _ensure_close_control(self) -> Button:
        """Build the header's close control on first open, then place it before the first paint.

        A real Button, not a painted disc: the round surface plate and its 1 px border come from the dialog tokens,
        the radius is half the control, and the glyph is the bundled SVG close stroke rather than a text character
        (the text face rendered at the wrong weight, measured 2026-12-04). No tooltip: the cross is its own label and
        a bubble hung over the header it belongs to; the accessible name still says "Close" for screen readers.
        """
        if self._close is None:
            from sli_ui_toolkit.ui.widgets.buttons import Button

            close = Button(icon="close", parent=self, variant="surface",
                           size=(CLOSE_SIZE, CLOSE_SIZE), icon_size=CLOSE_ICON,
                           corner_radius=CLOSE_SIZE // 2)
            # Square, not "as tall as the text": the button's own hint came out 34x32, which reads as a mistake.
            close.setFixedSize(scaled_px(CLOSE_SIZE), scaled_px(CLOSE_SIZE))
            close.setObjectName(f"deckClose_{self._id}")
            close.setAccessibleName(i18n.tr(DECK_CLOSE_KEY))
            # Refuse a host tooltip STRUCTURALLY: the toolkit's filter skips widgets carrying this flag, so no parent
            # can make the card's own name surface over the cross (measured 2026-12-07).
            setattr(close, "_disable_custom_tooltip", True)
            close.clicked.connect(lambda _checked=False: self.closed.emit(self._id))
            close.hide()
            self._close = close
            # First open: the destination box lands on this same pass, but place NOW so no event loop turn can paint
            # a control at (0, 0) before `set_final_geometry` puts it in the header.
            self._place_close()
        return self._close

    def _ensure_add_control(self) -> Button:
        """Build the rail's add control on first need (a hover, or a host reading `add_control()`).

        The rail card's own click SWAPS the open stage; this control ADDS a card beside it, and it belongs only to the
        `mini` form where the click is ambiguous. It appears on HOVER: a 96 px mini cannot carry a permanent button
        over its artwork (measured 2026-12-07).
        """
        if self._add is None:
            from sli_ui_toolkit.ui.widgets.buttons import Button

            add = Button(icon="open_new", parent=self, variant="surface",
                         size=(ADD_SIZE, ADD_SIZE), icon_size=ADD_ICON, corner_radius=ADD_SIZE // 2)
            add.setFixedSize(scaled_px(ADD_SIZE), scaled_px(ADD_SIZE))
            add.setObjectName(f"deckAdd_{self._id}")
            add.setAccessibleName(i18n.tr(DECK_ADD_ANOTHER_KEY))
            # A small glyph on artwork names itself; a host translates it through the control it reaches.
            add.setToolTip(i18n.tr(DECK_ADD_KEY))
            add.clicked.connect(lambda _checked=False: self.add_requested.emit(self._id))
            add.installEventFilter(self)
            add.hide()
            self._add = add
            self._place_add()
        return self._add

    # -- picture slots -------------------------------------------------------------------------------

    def set_face_image(self, image: QPixmap | None) -> None:
        """State a STATIC picture for the face slot; the deck paints and clips it itself.

        Unlike `set_face_picture`, no host widget is parented or animated: this is a pixmap the deck draws through the
        same rounded slot, plate and morph geometry, so a host with a still image needs no preview widget. `None`
        clears it. There is deliberately NO pixmap cache - the slot, its radius, the theme colour under it and the
        device ratio are all read at paint time, so there is no cache key that could go stale on a scale/DPR/theme
        change. A hosted widget preview, when one is set, still paints over the image and keeps its own contract.
        """
        self._face_image = image if image is not None and not image.isNull() else None
        self.update()

    def face_image(self) -> QPixmap | None:
        """The static face image (None when the face has only a hosted preview or a placeholder)."""
        return self._face_image

    def face_image_source_size(self) -> QSize:
        """The face image's LOGICAL source size (device pixels divided by its own DPR tag)."""
        image = self._face_image
        return image.deviceIndependentSize().toSize() if image is not None else QSize()

    def set_header_image(self, image: QPixmap | None) -> None:
        """State a STATIC picture for the stage header's 126x84 slot; shown while the tile is open.

        The deck's own clipped paint is the identity here: the source may be any size or ratio, it is cover-fitted to
        the slot and cut to the header's radius. `set_header_picture` stays the path for animated/GPU host previews.
        """
        self._header_image = image if image is not None and not image.isNull() else None
        self.update()

    def header_image(self) -> QPixmap | None:
        """The static header image (None when the header has only a hosted preview or a placeholder)."""
        return self._header_image

    def header_image_source_size(self) -> QSize:
        """The header image's LOGICAL source size (device pixels divided by its own DPR tag)."""
        image = self._header_image
        return image.deviceIndependentSize().toSize() if image is not None else QSize()

    def set_face_picture(self, widget: QWidget | None) -> None:
        """Host-owned preview for the face slot; the deck parents, positions and CUTS it, never paints it.

        The slot is the mockup's rounded plate, so the deck owns its SHAPE too: the hosted widget is masked to the
        slot's rounded rect (`_clip_picture`). A painter clip would not do - the picture is a child widget and
        paints itself after this tile's `paintEvent` returns, so an unmasked child covers the plate's corners with
        its own square ones (owner, 2026-12-04: the first frame reads square and only the playing artwork looks
        clipped).
        """
        if widget is self._face_picture:
            return
        if widget is not None:
            widget.setToolTip(self._hover_text())
        if self._face_picture is not None:
            self._face_picture.removeEventFilter(self)
            self._face_picture.hide()
            self._face_picture.setParent(None)
        self._face_picture = widget
        if widget is not None:
            widget.setParent(self)
            # A preview that paints its own corners must cut them at THIS slot's radius: a
            # larger own radius leaves a crescent of the dark well showing inside its arc.
            setter = getattr(widget, "set_corner_radius", None)
            if callable(setter):
                setter(FACE_PICTURE_RADIUS)
            widget.installEventFilter(self)      # its OWN resize rebuilds the mask (`eventFilter`)
            # A click anywhere on the face must still activate the tile - the preview is decoration, not a target.
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            widget.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
            widget.show()
        self._place_face_picture()
        self._sync_picture_visibility()
        self.update()

    def face_picture(self) -> QWidget | None:
        return self._face_picture

    def set_header_picture(self, widget: QWidget | None) -> None:
        """Host-owned preview for the stage header's 126x84 slot; shown only while the tile is open."""
        if widget is self._header_picture:
            return
        if widget is not None:
            widget.setToolTip("")          # the open card paints its name in the band; no hover on its chrome
        if self._header_picture is not None:
            self._header_picture.removeEventFilter(self)
            self._header_picture.hide()
            self._header_picture.setParent(None)
        self._header_picture = widget
        if widget is not None:
            widget.setParent(self)
            setter = getattr(widget, "set_corner_radius", None)
            if callable(setter):
                setter(HEADER_PICTURE_RADIUS)
            widget.installEventFilter(self)      # its OWN resize rebuilds the mask (`eventFilter`)
            widget.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
            widget.raise_()
        self._place_header_picture()
        self._sync_picture_visibility()
        self.update()

    def header_picture(self) -> QWidget | None:
        return self._header_picture

    # -- picture slot clipping -----------------------------------------------------------------------

    def face_picture_radius(self) -> int:
        """The face slot's corner radius: the ONE number `_paint_face` fills and the child's mask cuts."""
        return scaled_px(FACE_PICTURE_RADIUS)

    def header_picture_radius(self) -> int:
        """The stage-header slot's corner radius - the mockup's smaller 12 px preview."""
        return scaled_px(HEADER_PICTURE_RADIUS)

    @staticmethod
    def _rounded_region(rect: QRect, radius: int) -> QRegion:
        """*rect* as a rounded `QRegion`, for `QWidget.setMask` on a host-owned child.

        Qt has no rounded-rect `QRegion` constructor, so the path is rasterized to its fill polygon: the region is
        pixel-exact to the arc and its bounding rect stays the slot, which is what a mask needs (it clips the
        child's own paint; a parent painter clip cannot).
        """
        if rect.isEmpty():
            return QRegion()
        if radius <= 0:
            return QRegion(rect)
        r = float(radius)
        path = rounded_rect_path(QRectF(rect), (r, r, r, r))
        return QRegion(path.toFillPolygon().toPolygon())

    def _clip_picture(self, widget: QWidget, radius: int) -> None:
        """Cut *widget* to its own rounded slot; called wherever the slot is re-placed or the scale changes.

        A `QWidget` mask is a 1-BIT region: it cuts the arc into hard steps. A host preview that paints its own
        rounded plate with an antialiased path (`paints_own_corners`) keeps that edge - masking it again threw the
        antialiasing away and the owner saw jagged corners on every preview (2026-12-05). BlinkTable's shelf solved
        the same problem the same way (`ui/widgets/shelf/corner_cover.py`: "no binary mask"). A host widget that
        does not paint its own corners still gets the mask.
        """
        if getattr(widget, "paints_own_corners", False):
            if not widget.mask().isEmpty():
                widget.clearMask()
            return
        region = self._rounded_region(widget.rect(), radius)
        if widget.mask() != region:
            widget.setMask(region)

    def _face_plate_visible(self) -> bool:
        """The face's plate/placeholder are the FACE's content: they appear and go with the face itself.

        A closing card's picture is still the stage header until `HANDOVER_AT`; the face content meanwhile faded in
        across the whole flight (`form.face` 0 -> 1), so a semi-transparent dark plate crept up under the travelling
        header - the owner's "полупрозрачный черный призрак" (2026-12-05).
        """
        deck = self.parentWidget()
        if (isinstance(deck, TileDeck) and deck._transition_tile == self._id and self._state != "open"
                and self._morph < HANDOVER_AT):
            return False
        return True

    def _sync_panel_visibility(self) -> None:
        """A CLOSING card keeps its body until the band has gone, instead of blanking on frame 0.

        On open the panel is shown (and the host focuses it) the moment the state flips - that is the app's
        synchronous contract. On close the opposite happens: the state becomes `grid` at t = 0, which used to hide the
        panel while the card was still a full stage, so the card collapsed around an empty box. Here the panel and
        its scroller follow the same halfway rule as the pictures: visible while the painted band is still on.
        """
        if self._state == "open":
            shown = True                 # the open path owns its own visibility (the host focuses the panel)
        else:
            deck = self.parentWidget()
            is_card = isinstance(deck, TileDeck) and deck._transition_tile == self._id
            # The body lives through the WHOLE flight: the fade (the picture's alpha) is what takes it away, and a
            # visibility cut at BODY_HANDOVER_AT deleted the form at ~40% of a close while the card was still large
            # (owner decision 2026-12-07).
            shown = bool(is_card) and self._morph < 1.0 - 1e-6
        _set_shown(self._panel, shown)
        _set_shown(self._scroll, shown)

    def _sync_panel_alpha(self) -> None:
        """Fade the stage's CONTENT by compositing its own snapshot at an alpha - no effect, no coloured plate.

        A subtree cannot fade through its own paint, and a graphics effect re-renders it on every change. The panel
        is STATIC during a flight, so one `grab()` at its start plus `QPainter.setOpacity` on that snapshot IS the
        fade - the technique the toolkit's flyouts already use (`composite/base_flyout/animation.py`).

        The alpha follows the flight's LINEAR clock fraction: an eased scalar is already ~0.85 a third of the way
        through, so a fade keyed to it is over before the eye reads one. An OPENING card is on screen from the first
        frame, slightly transparent, and lands opaque; a CLOSING one goes the other way over the whole flight.
        """
        panel = self._panel
        if panel is None:
            return
        deck = self.parentWidget()
        is_card = isinstance(deck, TileDeck) and deck._transition_tile == self._id
        animated = bool(getattr(deck, "_animated", False)) and bool(deck.isVisible())
        if not (is_card and animated) or self._morph >= 1.0:
            self._drop_panel_snapshot()
            return
        progress = self._flight_progress if self._flight_progress is not None else self._morph
        self._show_panel_snapshot(panel_fade_alpha(progress, self._state == "open"))

    def _show_panel_snapshot(self, alpha: float) -> None:
        """Composite the panel's snapshot at *alpha*; grab it once per flight."""
        if self._scroll is None or self._panel is None:
            return
        if self._snapshot is None:
            self._snapshot = SnapshotAlphaOverlay(self)
            self._snapshot_frame = None
        if self._preflight_frame is not None and (
                self._snapshot_frame is None
                or self._snapshot_frame.deviceIndependentSize().toSize() != self._scroll.size()):
            self._snapshot_frame = self._preflight_frame
            self._preflight_frame = None
        if self._snapshot_frame is None or self._snapshot_frame.deviceIndependentSize().toSize() != self._scroll.size():
            # The FIRST call can arrive before the panel is placed at its destination (the state flips one pass
            # earlier); a grab taken then is the GRID panel, and drawn into the stage box it doubled the content at
            # twice the size (owner, 2026-12-06). Place, grab, and accept the frame ONLY if its logical size matches
            # the box it will be drawn into; a mismatch leaves no fade for that tick and retries on the next one.
            self._place_panel()
            self._scroll.clearMask()
            frame = self._grab_body()
            if frame.deviceIndependentSize().toSize() != self._scroll.size():
                # Refusing the frame is not enough: a snapshot from an earlier tick may still be up while the
                # scroller's mask was just cleared, so both would paint (audit, 2026-12-06). Take the snapshot down
                # and let the live panel carry this frame.
                self._snapshot_frame = None
                self._snapshot.hide()
                self._paint_violations.append((round(alpha, 3), "picture refused: the live form carries this frame"))
                self._panel_paint_live = True
                self._apply_blend_mask()
                return
            self._snapshot_frame = frame
            _dump = os.environ.get("DECK_FADE_DUMP")
            if _dump:
                self._dump_index = getattr(self, "_dump_index", 0) + 1
                _dump = _dump.replace(".png", f"-{self._dump_index:02d}.png")
                self._snapshot_frame.save(_dump, "PNG")
                print(f"deck-fade-dump: {_dump} {frame.size().toTuple()} "
                      f"panel={self._panel.geometry().getRect()} scroll={self._scroll.geometry().getRect()} "
                      f"panel_vis={self._panel.isVisible()} scroll_vis={self._scroll.isVisible()}", flush=True)
        incoming = self._header_picture if self._state == "open" else self._face_picture
        outgoing = self._face_picture if self._state == "open" else self._header_picture
        for widget in (outgoing, incoming, self._close):
            if widget is not None:
                widget.raise_()
        self._snapshot.setGeometry(self._scroll.geometry())
        self._snapshot.set_frame(self._snapshot_frame, alpha)
        if not self._snapshot.isVisible():
            self._snapshot.show()
        # The picture is raised LAST. Raised before the travelling face, the face painted over the upper half of the
        # form for the whole close - the reference has the form there, so the harness read "the form is missing" and
        # the eye read a picture sliding across the content (measured 2026-12-06, a frame of the close).
        self._snapshot.raise_()
        # The live form must not paint under its own picture. A mask cannot do it: `setMask(QRegion())` does not stop
        # a widget's CHILDREN from painting (Qt 6.12 - a masked parent still renders its label), which is why the
        # form painted at full opacity under the fade and the close read alpha 1.0 where the deck applied 0.3.
        # Hiding it costs the host its focus (14 app tests), so it is suppressed with a 0-opacity effect instead:
        # visible, focusable, laid out - and it paints nothing.
        self._suppress_panel_paint()
        self._scroll.setMask(QRegion())
        self._panel_paint_live = False
        if self._snapshot.geometry() != self._scroll.geometry():
            self._paint_violations.append((round(alpha, 3), "snapshot rect != scroller rect"))
        self._snapshot_alpha = alpha
        # Clip the snapshot to the card's rounded frame NOW: `_show_panel_snapshot` is also called from `_set_state`
        # and `set_final_geometry`, where no mask pass follows in the same turn, and an unclipped snapshot paints its
        # RECTANGLE - the card's corner arc is cut and the page shows through it (owner decision 2026-12-06).
        self._apply_blend_mask()
        if not self._alpha_trace or abs(self._alpha_trace[-1] - alpha) > 1e-3:
            self._alpha_trace.append(round(alpha, 3))

    def _suppress_panel_paint(self) -> None:
        """Keep the live form from painting without hiding it: an opacity-0 effect leaves focus and geometry alone."""
        panel = self._panel
        if panel is None:
            return
        effect = self._panel_suppress
        if effect is not None:
            try:
                if panel.graphicsEffect() is effect:
                    return
            except RuntimeError:
                pass
        effect = QGraphicsOpacityEffect(panel)
        effect.setOpacity(0.0)
        panel.setGraphicsEffect(effect)
        self._panel_suppress = effect

    def _release_panel_paint(self) -> None:
        """The form paints itself again (the picture is gone, or it is being taken)."""
        if self._panel is not None and self._panel_suppress is not None:
            try:
                if self._panel.graphicsEffect() is self._panel_suppress:
                    self._panel.setGraphicsEffect(None)  # type: ignore[arg-type]  # PySide6-stubs reject the Qt null effect
            except RuntimeError:
                pass
        self._panel_suppress = None

    def _grab_body(self) -> QPixmap:
        """The stage body's picture: the FORM rendered into a transparent pixmap of the body.

        Not `QWidget.grab()`: it fills a widget's unpainted parts with the WINDOW background, and the form and its
        scroller are transparent by design - so the picture carried the PAGE in every gap of the form (measured
        2026-12-06 on the live app: 17 003 page-coloured pixels out of 284 428 in one picture, and the harness found
        up to 3 545 of them inside the card's rounded body). Compositing that over the card painted the desktop
        colour between the form's rows - the owner's "something punches a hole in our backing".

        `render_widget_snapshot` renders DrawChildren only (no palette/window background), over the card's surface
        fill, so the gaps show the card's own plate and the picture is complete even on the first tick, when the card
        is still a grid tile. The deck keeps its own show/restore workaround for a hidden form and its no-panel empty
        frame; the generic helper owns the pixmap/DPR/fill/render mechanics.
        """
        body = self._scroll.geometry() if self._scroll is not None else self.body_rect()
        ratio = self.devicePixelRatioF()
        if body.width() <= 0 or body.height() <= 0:
            # Nothing to render. A folding card's body shrinks to zero (88 px of card, a 98 px header + padding), and
            # `QPixmap(0, 0)` is NULL: `QPainter(frame)` cannot begin on it, so Qt printed
            # `Paint device returned engine == 0`, `Cannot render with an inactive painter` and `Painter not active,
            # aborted` for every tick of a close's tail - three lines per frame with no visual defect at all (owner,
            # 2026-12-07: "вроде визуальных багов нет, но в логах это пишется"). The picture is optional: the caller
            # refuses any frame whose size does not match the scroller, so an EMPTY pixmap is the honest answer.
            return QPixmap()
        if self._panel is None:
            # No form to render: the card's own surface fill is still the honest opaque picture.
            frame = QPixmap(int(round(body.width() * ratio)), int(round(body.height() * ratio)))
            frame.setDevicePixelRatio(ratio)
            frame.fill(self._surface())
            return frame
        self._release_panel_paint()          # a suppressed form renders nothing - release it for the picture
        # The picture must contain the FORM even when the flight's own rule has just hidden it (a close hides the
        # body once the band is gone, and a grab of a hidden form is an empty picture - measured: the closing card's
        # first frames showed no text at all). Show it for the render, restore after.
        restore: list[QWidget] = []
        for widget in (self._scroll, self._panel):
            if widget is not None and not widget.isVisible():
                widget.setVisible(True)
                restore.append(widget)
        try:
            frame = render_widget_snapshot(
                self._panel,
                logical_size=body.size(),
                dpr=ratio,
                fill=self._surface(),
            )
        finally:
            for widget in restore:
                widget.setVisible(False)
        _dump = os.environ.get("DECK_FADE_DUMP")
        if _dump:
            self._dump_index = getattr(self, "_dump_index", 0) + 1
            path = _dump.replace(".png", f"-{self._dump_index:02d}.png")
            frame.save(path, "PNG")
            print(f"deck-fade-body: {path} {frame.deviceIndependentSize().toSize().toTuple()} "
                  f"panel={self._panel.size().toTuple()} "
                  f"vis={self._panel.isVisible()} restored={len(restore)} state={self._state}", flush=True)
        return frame

    def _drop_panel_snapshot(self) -> None:
        """The flight is over (or never started): the real panel paints again."""
        self._panel_paint_live = True
        if self._alpha_trace:
            self._alpha_flight = list(self._alpha_trace)
        if self._snapshot is not None:
            self._snapshot.hide()
            self._snapshot_frame = None
            self._snapshot_alpha = 1.0
        self._release_panel_paint()
        if self._scroll is not None and self._scroll.mask() is not None:
            self._scroll.clearMask()

    def panel_content_alpha(self) -> float:
        """The fade's current content opacity (1 = fully visible) - a host trace reads it."""
        return 1.0 if self._snapshot is None or not self._snapshot.isVisible() else self._snapshot.alpha()

    def _sync_picture_visibility(self) -> None:
        """Who paints the picture right now: a dissolve over the WHOLE flight, or a static swap.

        The face and the stage header are two different widgets, and during a flight they sit in the SAME rect (the
        travelling one lands where the other waits). A host preview that implements `set_paint_alpha` therefore gets
        a DISSOLVE across the whole gesture: the outgoing content fades out while the incoming fades in, both painted
        in the travelling rect (owner, 2026-12-05: the fade must run through the animation, not flash on its last
        frames). A host without the hook gets the instant swap at `HANDOVER_AT`, and a tile that is not the card (a
        neighbour, a settled tile) always shows its face - a mini has no stage header.
        """
        deck = self.parentWidget()
        is_card = isinstance(deck, TileDeck) and deck._transition_tile == self._id
        if is_card and self._can_dissolve():
            self._dissolve_pictures()
            return
        header_shown, face_shown = self._static_picture_roles(is_card)
        self._show_picture(self._face_picture, face_shown)
        self._show_picture(self._header_picture, header_shown)

    def _static_picture_roles(self, is_card: bool) -> tuple[bool, bool]:
        """(header shown, face shown) when the host cannot ramp an alpha."""
        if is_card:
            if self._state == "open":
                header = self._morph >= HANDOVER_AT
            else:
                header = self._morph < HANDOVER_AT
            return header, not header
        if self._state == "open":
            return True, False
        return False, True

    def _show_picture(self, widget: QWidget | None, shown: bool) -> None:
        _set_shown(widget, shown)
        setter = getattr(widget, "set_paint_alpha", None)
        if setter is not None and shown:
            setter(1.0)

    def _can_dissolve(self) -> bool:
        """Both pictures, still hosted, and a preview that paints at an alpha the deck can ramp."""
        face, header = self._hosted(self._face_picture), self._hosted(self._header_picture)
        return (
            face is not None
            and header is not None
            and hasattr(face, "set_paint_alpha")
            and hasattr(header, "set_paint_alpha")
        )

    def _dissolve_pictures(self) -> None:
        """Both pictures in the travelling rect, their alphas crossing with the flight's own progress.

        The alpha is the SAME scalar the geometry runs on, so the dissolve cannot drift out of step with the card and
        needs no timer of its own. At the last frame the incoming picture is fully opaque and the outgoing one is
        hidden; the pictures never share a picture with a stale alpha into the next gesture.
        """
        face, header = self._hosted(self._face_picture), self._hosted(self._header_picture)
        if face is None or header is None:
            return
        progress = max(0.0, min(1.0, self._morph))
        if self._state == "open":
            incoming, outgoing = header, face
        else:
            incoming, outgoing = face, header
        for picture in (incoming, outgoing):
            if not picture.isVisible():
                picture.setVisible(True)
        incoming.set_paint_alpha(progress)  # type: ignore[attr-defined]  # hosted pictures implement the toolkit blend hook
        outgoing.set_paint_alpha(1.0 - progress)  # type: ignore[attr-defined]
        incoming.raise_()
        if progress >= 1.0:
            # Hidden at zero: the next flight sets both alphas explicitly on its first tick, so no stale value is
            # carried over - and keeping the zero makes the last painted state of the gesture readable.
            outgoing.setVisible(False)

    def _picture_travel_fraction(self) -> float:
        """How far the travelling picture has moved toward its destination slot (0..1)."""
        if self._state == "open":
            return max(0.0, min(1.0, self._morph / PICTURE_TRAVEL))
        return max(0.0, min(1.0, (self._morph - (1.0 - PICTURE_TRAVEL)) / PICTURE_TRAVEL))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        """A hosted picture's rounded mask follows the WIDGET's own size, not the slot it was placed in.

        `_place_pictures` places and masks in one pass, so a tile-driven resize is always aligned. A host preview
        that corrects its own size after placement (an aspect-fit surface, a decoder that rounds to even
        dimensions) kept the OLD, larger mask: its right/bottom corners then fell inside the stale region's straight
        edges and painted square over the card (owner, 2026-12-05, circled bottom corners of the face picture).
        Rebuild the mask whenever the child itself resizes; never touch a widget the host has taken back.
        """
        if event.type() == QEvent.Type.Resize and obj.parentWidget() is self:
            if obj is self._face_picture:
                self._clip_picture(obj, self.face_picture_radius())
            elif obj is self._header_picture:
                self._clip_picture(obj, self.header_picture_radius())
        _deck = self.parentWidget()
        if (obj is self._panel and event.type() == QEvent.Type.LayoutRequest
                and self._state == "open"
                and (isinstance(_deck, TileDeck)
                     and not _deck.isAnimating() and _deck._transition_tile is None)):
            # The stage form changed its own hint AFTER the open settled (a deferred row, a custom-model combo). The panel
            # was placed once at the old `sizeHint`, and the tile and the deck kept that number: measured 2026-12-09, a
            # row added after settle left the panel 23 px shorter than its own hint and the tile 8 px below its
            # `target_rects` box, with nothing re-syncing any of the three (row rve-deck-stage-height-2026-12-05).
            # ONE measured number drives panel, tile and deck: re-place the panel, then lay the deck out again.
            self._place_panel()
            deck = self.parentWidget()
            if isinstance(_deck, TileDeck) and not _deck._place_guard:
                _deck._relayout(animate=False)
            return False
        if obj is self._add and event.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            # The add control is one of the card's two local hover sources: entering it keeps the card hovered even
            # when the tile got a Leave for the child takeover; leaving it drops only that source, and the tile's own
            # Leave (or MouseMove back onto the card) decides the rest.
            self._hover_add = event.type() == QEvent.Type.Enter
            self._refresh_hover()
        return super().eventFilter(obj, event)

    # -- morph ---------------------------------------------------------------------------------------

    def _flying(self) -> bool:
        """Whether this tile is mid-flight RIGHT NOW: it is the deck's transition tile AND its blend is unfinished.

        `_transition_tile` outlives the flight by one idle pass (the settle clears it), and every slot that follows the
        flight - the picture's travel into the stage header above all - must stop the moment the blend has landed.
        Without this, a card that came back from a stage kept the HEADER's slot on a rail card: a small
        picture inside a big blank card (owner decision 2026-12-07).
        """
        deck = self.parentWidget()
        if not (isinstance(deck, TileDeck) and deck._transition_tile == self._id):
            return False
        # The blend is unfinished (the flight is still running) or the clock itself is still stepping: the LAST tick of
        # a live flight must still land the picture in the target slot, and the pass after it must not.
        return self._morph < 1.0 - 1e-6 or bool(deck.isAnimating())

    def _morph_value(self) -> float:
        return self._morph

    def set_flight_progress(self, progress: float) -> None:
        """The flight's LINEAR fraction (clock time), which the fades follow while the geometry uses the easing.

        `morph` is the EASED scalar the geometry runs on: with the gesture's curve it is already ~0.85 when a third of
        the time has passed, so a fade keyed to it is over before the eye reads a fade (owner decision 2026-12-06).
        The panel's fade is a function of TIME, so it gets this instead.
        """
        self._flight_progress = max(0.0, min(1.0, float(progress)))
        self._progress_from_clock = True

    def paint_violations(self) -> list[tuple[float, str]]:
        """Frames where the content could have been painted twice (live panel + snapshot) - the doubling's tell."""
        return list(self._paint_violations)

    def flight_ticks(self) -> list[tuple]:
        """One record per painted tick, oldest first.

        ``(ms, wall, progress, alpha, snapshot, snapshot_rect, card_rect, body_rect, radius)``

        * ``ms`` - milliseconds since the flight's first tick (the deck's clock);
        * ``wall`` - the same instant as a system-wide `time.monotonic()` stamp, so a recorder in another process can
          join a frame to this tick by time;
        * ``progress`` - the flight's LINEAR fraction the fade used;
        * ``alpha`` - the content opacity the deck applied on this tick (1.0 when the form paints live);
        * ``snapshot`` - True when the fade's own picture was the paint of this tick;
        * ``snapshot_rect`` / ``card_rect`` / ``body_rect`` - global rects of the picture, the card and the VISIBLE
          stage body (the scroller's real placement clipped by the card);
        * ``radius`` - the painted corner radius of this tick;
        * ``deck_height`` - the room the DECK holds on this tick. The row under the deck follows this number, so a deck
          that hands its room over before the cards have moved crops them and lets that row ride up over the animation
          (owner, 2026-12-07) - the harness judges it from the flight's own record, not from a screenshot.

        A harness pairs a recorded frame with the tick it was painted in and judges that frame against this number.
        """
        return list(self._flight_ticks)

    def flight_start_wall(self) -> float | None:
        """`time.monotonic()` of the flight's first tick - the join key a recorder in another process uses."""
        return self._flight_t0

    def _record_flight_tick(self) -> None:
        """Append this painted tick's state. Read by `flight_ticks()`; costs one tuple per frame."""
        if self._flight_t0 is None:
            return
        now = time.monotonic()
        origin = self.mapToGlobal(QPoint(0, 0))
        card = (origin.x(), origin.y(), self.width(), self.height())
        snapshot = self._snapshot
        visible = bool(snapshot is not None and snapshot.isVisible())
        snapshot_rect = (0, 0, 0, 0)
        if snapshot is not None and snapshot.isVisible():
            snap_origin = snapshot.mapToGlobal(QPoint(0, 0))
            snapshot_rect = (snap_origin.x(), snap_origin.y(), snapshot.width(), snapshot.height())
        # The body the eye can see: the SCROLLER's actual placement clipped by the card. Not `body_rect()`, which
        # describes the DESTINATION box - on a close that is the grid tile, and it reported a 150x82 corner while the
        # form was still the whole stage body (measured 2026-12-06).
        deck_widget = self.parentWidget()
        deck: TileDeck | None = deck_widget if isinstance(deck_widget, TileDeck) else None
        placed = self._scroll.geometry() if self._scroll is not None else self.body_rect()
        body = placed.intersected(QRect(0, 0, self.width(), self.height()))
        if body.isEmpty():
            body_rect = (0, 0, 0, 0)
        else:
            body_origin = self.mapToGlobal(body.topLeft())
            body_rect = (body_origin.x(), body_origin.y(), body.width(), body.height())
        self._flight_ticks.append((
            int(round((now - self._flight_t0) * 1000.0)),
            round(now, 4),
            round(float(self._flight_progress or 0.0), 3),
            round(float(self.panel_content_alpha()), 3),
            visible,
            snapshot_rect,
            card,
            body_rect,
            int(round(self.painted_radius())),
            int(deck.height()) if deck is not None else 0,
        ))
        if len(self._flight_ticks) > 400:
            del self._flight_ticks[: len(self._flight_ticks) - 400]

    def alpha_trace(self) -> list[float]:
        """The content opacity the fade applied on each painted frame - the flight's own ramp.

        A relayout after the flight (the deck stepping its height) starts a new blend and clears the live list, so the
        ramp is kept when the snapshot is dropped and served from there.
        """
        return list(self._alpha_trace or self._alpha_flight)

    def flight_report(self) -> tuple[int, float]:
        """(blend ticks painted, wall milliseconds between the first and the last of them)."""
        if self._flight_t0 is None or self._flight_last is None:
            return self._morph_ticks, 0.0
        return self._morph_ticks, (self._flight_last - self._flight_t0) * 1000.0

    def setMorph(self, value: float) -> None:  # noqa: N802 - a Qt-style property setter
        """Blend progress toward the destination form, clamped to [0, 1].

        It is a real Qt property (a host or a test may drive it) but the DECK derives it from the geometry
        animation's own clock, so there is one running animation per tile (R1, R8): the box and everything
        painted inside it are the same scalar. No `QGraphicsOpacityEffect`: that would render the whole panel
        subtree to an offscreen pixmap on every frame (Qt Creator and KMessageWidget both paint opacity
        themselves for this reason).
        """
        value = max(0.0, min(1.0, float(value)))
        if value == self._morph:
            self._progress_from_clock = False    # a clock tick that did not move the blend is spent
            return
        self._morph = value
        if not self._progress_from_clock:
            self._flight_progress = value       # a host (or a test) driving the scalar directly: same fraction
        self._progress_from_clock = False
        self._morph_ticks += 1
        now = time.monotonic()
        if self._flight_t0 is None:
            self._flight_t0 = now
        self._flight_last = now
        self._sync_picture_visibility()   # the face/header swap happens mid-blend, not on frame 0
        self._sync_panel_visibility()     # a closing card keeps its body until the band has gone
        self._sync_panel_alpha()          # and its content fades with the flight, not only by the growing clip
        self._place_pictures()      # the slot follows the blend (a GIF scales with the card)
        self._apply_blend_mask()
        self._record_flight_tick()
        self.update()

    morph = Property(float, _morph_value, setMorph)

    def _apply_blend_mask(self) -> None:
        """Clip the card's BODY children to the frame - or hide the live ones while the snapshot fades them.

        A hosted panel is laid out ONCE at the destination box (R20), so mid-flight it is larger than the card and Qt
        would cut it with a straight edge across the rounded frame. The body's children therefore carry the frame's
        inner region (one pixel inside, radius - 1); the card itself is NOT masked - a QWidget mask is a 1-bit region
        and would cut its antialiased corners into steps (owner, 2026-12-05/06).

        While the fade's snapshot is painting, the live scroller is masked to an EMPTY region instead: it must not
        draw at full opacity over the fade, and an empty mask keeps it focusable and measurable for the host.
        """
        deck = self.parentWidget()
        is_card = isinstance(deck, TileDeck) and deck._transition_tile == self._id
        snapshot = self._snapshot if (self._snapshot is not None and self._snapshot.isVisible()) else None
        if is_card and 0.0 <= self._morph < 1.0:
            radius = int(round(self.painted_radius()))
            inner = self._rounded_region(self.rect().adjusted(1, 1, -1, -1), max(0, radius - 1))
            children = [child for child in (self._scroll, snapshot) if child is not None]
            for child in children:
                child.setMask(inner.translated(-child.x(), -child.y()))
            if snapshot is not None and self._scroll is not None:
                self._scroll.setMask(QRegion())          # the snapshot IS the body's paint now
                self._panel_paint_live = False
            elif self._state == "open" and self._morph < FACE_FADE and self._scroll is not None:
                self._scroll.setMask(QRegion())          # the card's face is still on screen
            return
        for remaining in (self._scroll, snapshot):
            if remaining is not None and remaining.mask() is not None:
                remaining.clearMask()

    def begin_paint_blend(self) -> None:
        """Freeze the look the tile has RIGHT NOW as the start of the next blend.

        Called by the deck once per transition, before the state flips. Nothing discrete happens at t = 0
        (R12): the frame, the radius, the name block and the face content are all still the old form on the
        first frame, because `morph` restarts at 0 pointing at that very look. A retarget captures the
        MID-flight blend, so a second click continues from what is on screen instead of snapping back to the
        previous resting form.
        """
        self._paint_from = self.painted()
        # The start of a transition is the one moment the PREVIOUS look is certainly on screen and laid out. A close
        # needs exactly that: by its first painted tick the body is past `BODY_HANDOVER_AT` and hidden, and a picture
        # taken then is empty (measured 2026-12-06: the closing card's first frames carried no text, and the screen
        # read alpha 0.02 where the deck applied 0.87).
        self._preflight_frame = None
        if self._panel is not None and self._panel.isVisible() and self._scroll is not None:
            self._preflight_frame = self._grab_body()
        if self._snapshot is not None:
            self._snapshot.hide()
        self._snapshot_frame = None
        self._morph = 0.0
        self._flight_progress = 0.0
        self._progress_from_clock = False
        self._alpha_trace = []
        self._paint_violations = []
        self._morph_ticks = 0
        self._flight_t0 = None
        self._flight_last = None

    def painted(self) -> _PaintForm:
        """The scalars the painter uses: `_paint_from` blended toward `_state`'s form by `morph` (R7)."""
        form = _blend_form(self._paint_from, _FORM_BY_STATE[self._state], self._morph)
        if self._state == "open" and form.face > 0.0:
            # The face content (the artwork's plate, its wash, the placeholder) leaves in the FIRST 35 % of the open,
            # as the mockup fades it - not across the whole flight. Interpolated linearly the dark plate sat at half
            # opacity half way through and read as a grey veil flickering over the growing card (owner, 2026-12-05:
            # "фейд угасания видимости этой темной подложки тоже исключительно долгий и выглядит как мерцание").
            form = form._replace(face=form.face * max(0.0, 1.0 - self._morph / FACE_FADE))
        return form

    def painted_radius(self) -> float:
        """The corner radius actually painted, in widget px: the grid plate shrunk to the mini plate (R7/R12).

        A state flag used to pick 24 or 16 at frame 0, so a tile that was still a full card painted a mini
        corner while its box had not moved yet (owner: "огромные скачки интерфейса"). The radius now rides the
        same blend as the box, so it is 24 on the first frame and reaches 16 only when the tile HAS arrived at
        the rail.
        """
        grid, mini = float(scaled_px(TILE_RADIUS)), float(scaled_px(MINI_RADIUS))
        return grid + (mini - grid) * self.painted().mini

    def name_alpha(self) -> float:
        """The name/detail block's alpha - 1 on a grid card, 0 on a mini and on the stage, blended in between.

        Painted for EVERY state instead of dropped when the tile stops being a grid card: a neighbour that
        becomes a mini dissolves its name while it shrinks, and the card being closed brings it back on the
        inverse path, so no name disappears on frame 0.
        """
        return self.painted().name

    # -- state ---------------------------------------------------------------------------------------

    def _set_state(self, state: str) -> None:
        """Flip the tile's HIT-TEST/NAVIGATION state; it never decides what the tile paints (R7, R12).

        `_state` still means what it always meant - `mouseReleaseEvent`, `nav_rows`, the picture slots' visible
        member - but every painted number comes from `painted()`/`painted_radius()`. Placement is NOT done
        here: `set_final_geometry` follows on the same pass and places the hosted children once, against the
        destination box (R20).
        """
        if state == self._state:
            return
        self._state = state
        # Only the closed/rail card is a click target; the open stage is a form and shows the normal arrow.
        # State-driven (called by `_set_state`), never hover-driven or derived from the global pointer.
        self.setCursor(Qt.CursorShape.PointingHandCursor if state != "open" else Qt.CursorShape.ArrowCursor)
        if state == "open":
            # First need: build the stage chrome and attach the panel BEFORE the visibility/alpha passes below and
            # before `set_final_geometry` settles the box on this same transition pass. No paint can see a bare tile.
            self._ensure_panel_attached()
            self._ensure_close_control()
        # The BODY follows the blend on a close (`_sync_panel_visibility`): hiding it here, on frame 0, emptied
        # the card while it was still a full stage (measured 2026-12-05).
        self._sync_panel_visibility()
        self._sync_panel_alpha()
        if self._close is not None:
            self._close.setVisible(state == "open")
        self._sync_tooltip()          # the name is stated only where the card cannot paint it
        self._sync_add_visibility()   # the rail's add control belongs to the `mini` form and to the hover
        self._sync_picture_visibility()
        self.update()

    # -- geometry ------------------------------------------------------------------------------------

    def header_height(self) -> int:
        """The mockup's band: 80 px picture + 18 px padding above and below."""
        return scaled_px(HEADER_PICTURE_H) + 2 * scaled_px(HEADER_PAD_Y)

    def face_picture_rect(self) -> QRect:
        """The picture slot on a face, in tile coordinates, at the box the card has RIGHT NOW.

        A picture is a RENDER, not a layout: it must scale with the card, or the GIF snaps to its rail size on
        frame 0 while the card is still a full card (owner decision 2026-12-05). So this resolves against the live `rect()` and the
        blended mini-ness, and `resizeEvent` re-places the picture every frame - the panel and its layout are the
        things that must NOT follow the frame (they would re-wrap), and they are placed once at the destination.
        """
        slot = self._face_parts(self.rect(), self.painted().mini)[0]
        if self._flying():
            # The morphing card's picture TRAVELS into the stage header's slot (top-left, 126x84) instead of being
            # scaled to the whole card: at t = 0 it is the face slot, at t = 1 it is exactly where the wide stage
            # picture will appear, so the handover is a content swap in place (owner decision 2026-12-05). On a close the same path runs
            # backwards.
            target = self.header_picture_rect()
            progress = self._morph      # an opening card only; a closing one's header does the travelling
            # The picture ARRIVES at the header slot by the HALF of the flight and waits there: an interpolation
            # over the whole duration kept it growing until the very end, which read as slow (owner, 2026-12-05:
            # "ресайзить заметно быстрее ... уже на половине размеры сошлись с шапкой").
            fraction = max(0.0, min(1.0, progress / PICTURE_TRAVEL))
            slot = QRect(
                round(slot.x() + (target.x() - slot.x()) * fraction),
                round(slot.y() + (target.y() - slot.y()) * fraction),
                max(0, round(slot.width() + (target.width() - slot.width()) * fraction)),
                max(0, round(slot.height() + (target.height() - slot.height()) * fraction)),
            )
        return slot

    def face_name_rect(self) -> QRect:
        """The bottom name strip - the mockup puts the caption under the picture, not over it."""
        return self._face_parts(self.rect(), self.painted().mini)[1]

    def header_picture_rect(self) -> QRect:
        """The 126x84 preview slot inside the stage header, in tile coordinates.

        While a card CLOSES the wide stage picture travels out of this slot into the card's own face slot, but in the
        SECOND half of the flight (owner, 2026-12-05): the picture keeps its stage size while the card is still
        mostly a stage, then lands on the grid face slot, exactly where the face appears - a content swap in place.
        Shrinking it in the first half snapped it small while the card was still large. An opening card's header
        stays put - it only appears at `HANDOVER_AT`.
        """
        slot = QRect(scaled_px(HEADER_PAD_X), scaled_px(HEADER_PAD_Y),
                     scaled_px(HEADER_PICTURE_W), scaled_px(HEADER_PICTURE_H))
        deck = self.parentWidget()
        if self._flying() and self._state != "open":
            # The DESTINATION box AND its form: `_state` already names where the card is going. Closing to the rail
            # gives a mini (its picture fills the plate); closing the LAST stage gives a GRID card, whose picture sits
            # above the name strip - narrower and higher than the plate's centre (owner decision 2026-12-07).
            target = self._face_parts(self._box(), _FORM_BY_STATE[self._state].mini)[0]
            # The close travels in its SECOND half: 0 until half way, 1 at the end (`PICTURE_TRAVEL` is the share of
            # the flight the travel itself takes, as it is for the opening picture).
            fraction = max(0.0, min(1.0, (self._morph - (1.0 - PICTURE_TRAVEL)) / PICTURE_TRAVEL))
            slot = QRect(
                round(slot.x() + (target.x() - slot.x()) * fraction),
                round(slot.y() + (target.y() - slot.y()) * fraction),
                max(0, round(slot.width() + (target.width() - slot.width()) * fraction)),
                max(0, round(slot.height() + (target.height() - slot.height()) * fraction)),
            )
        return slot

    def body_rect(self) -> QRect:
        """The stage body box (20 px padding on every side), in tile coordinates."""
        box = self._box()
        pad = scaled_px(BODY_PAD)
        top = self.header_height()
        return QRect(pad, top + pad,
                     max(0, box.width() - 2 * pad),
                     max(0, box.height() - top - 2 * pad))

    def _box(self) -> QRect:
        """The final SIZE in TILE coordinates, for every slot laid out ONCE against the target box.

        The host panel and its scroller use it (a form re-wraps its text at every intermediate width, so it is
        measured at the box it will occupy and the growing frame merely clips it), and so do the hosted picture
        slots (`face_picture_rect`): a preview placed at the box the card is heading for needs no per-frame
        placement, and the moving card clips it (R20).

        NOT the deck-space `_final_geometry`: the slot it produces is handed to `setGeometry` on CHILD widgets,
        whose coordinates are local to this tile. Returning the deck-space box put every tile's preview at its
        deck X inside itself - the first tile (x = 0) looked right and every other one was clipped away (measured
        live 2026-12-04: tile at x = 289 px, its preview asked for x = 168 px inside it).
        """
        if self._final_geometry is not None:
            return QRect(0, 0, self._final_geometry.width(), self._final_geometry.height())
        return QRect(self.rect())

    def _face_parts(self, box: QRect, mini: float = 0.0) -> tuple[QRect, QRect, QRect]:
        """(picture slot, name strip, detail strip) for the face at *box*, blended to the mini layout by *mini*.

        The slot is SQUARE and its side is the face's inner width, unless the box is too short to hold the slot and
        the name strip - then the height is the limit and the square shrinks with it. Anchoring the name block below
        the slot (instead of growing the slot up from the card's bottom) is what keeps a 1:1 preview whole: the old
        bottom-anchored name strip left a 174x156 slot, and a square loop covered it with ~10 px cut off each edge
        (owner decision 2026-12-05).

        `mini` is the painted blend's mini-ness (0 = grid card, 1 = rail mini): a tile entering the rail grows its
        slot onto the whole plate while the name block shrinks away, and the same path runs backwards when the
        deck closes. It comes from `painted()`, never from `_state` (R7).
        """
        px, pt = scaled_px(FACE_PAD_X), scaled_px(FACE_PAD_TOP)
        pb, gap = scaled_px(FACE_PAD_BOTTOM), scaled_px(FACE_GAP)
        name_h = QFontMetrics(self._name_font).height()
        dfm = QFontMetrics(self._detail_font)
        detail_h = dfm.height() if self._detail else 0
        line_gap = scaled_px(2)
        block_h = name_h + (line_gap + detail_h if detail_h else 0)
        available = max(0, box.height() - pt - pb - gap - block_h)
        side = min(max(0, box.width() - 2 * px), available)
        slot = QRect(box.left() + px, box.top() + pt, side, side)
        block_top = slot.bottom() + 1 + gap
        name_rect = QRect(box.left() + px, block_top, side, name_h)
        detail_rect = (QRect(name_rect.left(), name_rect.bottom() + 1 + line_gap, name_rect.width(), detail_h)
                       if detail_h else QRect())
        if mini <= 0.0:
            return slot, name_rect, detail_rect
        # A mini's picture fills its plate; there is no name strip to reserve a bottom band.
        full = QRect(box.left() + px, box.top() + pt,
                     max(0, box.width() - 2 * px), max(0, box.height() - 2 * pt))
        if mini >= 1.0:
            return full, QRect(), QRect()
        shrink = 1.0 - mini
        faded_detail = (QRect(detail_rect.left(), detail_rect.top(), detail_rect.width(),
                              int(round(detail_rect.height() * shrink)))
                        if not detail_rect.isEmpty() else QRect())
        return (_blend_rect(slot, full, mini),
                QRect(name_rect.left(), name_rect.top(), name_rect.width(),
                      int(round(name_rect.height() * shrink))),
                faded_detail)

    def set_final_geometry(self, rect: QRect) -> None:
        """The box this tile is heading for; called once per transition by the deck, before the clock starts.

        Everything hosted is positioned against THIS box, once: the panel at the final body, the close control at
        the final header edge, the previews at the slots they will occupy when the frame arrives. The growing (or
        shrinking) tile then simply CLIPS them - the KDE pattern (`kcollapsiblegroupbox.cpp:284-291` pins the
        layout to the target height and lets the container clip). Nothing is re-placed on an intermediate frame
        (R20), which is what made every tick of the old model write ~3 child geometries and ~4 masks.
        """
        self._final_geometry = QRect(rect)
        if self._state == "open":
            # The panel is fitted to the STAGE body. On a close the destination is the grid tile, and fitting the
            # panel to that box squeezed the form into a couple of rows (owner decision 2026-12-05).
            self._place_panel()
        # The panel is larger than the card until the frame arrives, and the card is NOT masked (its corners stay
        # antialiased): the scroller has to carry its clip and the fade from the FIRST painted frame of EITHER
        # gesture, not from the first blend tick - otherwise the first frames show the form's square white plate
        # over the card's rounded body (owner, 2026-12-06).
        self._apply_blend_mask()
        self._sync_panel_alpha()
        self._place_close()
        if self._deck_is_animating():
            # A mid-flight retarget (the host filled its panel inside `opened`, so the stage box moved): the
            # destination changed, but a hosted child is still never written while the clock runs (R20). The idle
            # pass after the wave slots it at the box that landed.
            deck = self.parentWidget()
            if isinstance(deck, TileDeck):
                deck._place_when_idle()
        else:
            self._place_pictures()
        self.update()

    def final_geometry(self) -> QRect | None:
        """The box this tile is heading for (None before the first transition), in the DECK's coordinates."""
        return QRect(self._final_geometry) if self._final_geometry is not None else None

    def add_rect(self) -> QRect:
        """The add control's plate in tile coordinates: the card's top-right corner, inside its radius."""
        size = self._add.width() if self._add is not None else 0
        size = size or scaled_px(ADD_SIZE)
        pad = scaled_px(ADD_PAD)
        width = self.width() or (self._final_geometry.width() if self._final_geometry is not None else 0)
        return QRect(max(pad, width - size - pad), pad, size, size)

    def _place_add(self) -> None:
        if self._add is not None:
            self._add.move(self.add_rect().topLeft())

    def _sync_add_visibility(self) -> None:
        """The add control is the RAIL's hover affordance, and nothing else.

        A grid card is one of five in a plain gallery - a click there opens exactly that card, so there is no open stage
        to add it to. An open stage is already a card. Only a rail mini sits BESIDE another stage, where the card's own
        click swaps and this control adds (owner, 2026-12-07).
        """
        # A card that is STILL FLYING is not a rail card yet: the pointer sits on the cross that closed it (the cross is
        # inside the card, so the tile counts as hovered), and showing the control there put a button on a card that was
        # folding away (owner decision 2026-12-07). The
        # settle re-states it - `_end_transition` runs this pass once the flight is over.
        wanted = self._state == "mini" and self._hover and not self._flying()
        if wanted:
            add = self._ensure_add_control()
            self._place_add()
            _set_shown(add, wanted)
            add.raise_()
        elif self._add is not None:
            _set_shown(self._add, False)

    def add_control(self) -> QWidget | None:
        """The rail's add control - the control a host or harness addresses.

        The control is lazy, but this accessor is a point of NEED: reading it realizes the same Button a card that
        has been hovered in the rail would own, so callers still receive a stable widget with unchanged signals and
        can translate its tooltip before the card is ever hovered. A closed, untouched tile has no child controls.
        """
        return self._ensure_add_control()

    def _place_close(self) -> None:
        close = self._close
        if close is None:
            return
        pad = scaled_px(HEADER_PAD_X)
        size = close.width() or scaled_px(CLOSE_SIZE)
        width = self._final_geometry.width() if self._final_geometry is not None else self.width()
        close.move(max(pad, width - size - pad),
                   max(0, (self.header_height() - size) // 2))

    def _place_face_picture(self) -> None:
        picture = self._hosted(self._face_picture)
        if picture is not None:
            slot = self.face_picture_rect()
            picture.setGeometry(slot)
            self._clip_picture(picture, self.face_picture_radius())
            self._note_picture_overflow(slot)

    def _note_picture_overflow(self, slot: QRect) -> None:
        """Record a picture placed outside the card it belongs to.

        A hosted picture is a render: it may be larger than the card while the card is still growing (the tile clips
        it), but a picture sitting OUTSIDE its own rect is a slot computed for the wrong box - exactly what a screenshot
        of a reflow shows as cards' artwork sliding over their neighbours (owner decision 2026-12-07). The deck states
        it; the harness fails on the list.
        """
        if slot.isEmpty() or not self.rect().contains(slot):
            self._paint_violations.append((round(self._morph, 3), f"picture outside the card: {slot.getRect()} in "
                                                                   f"{self.rect().getRect()}"))

    def _place_header_picture(self) -> None:
        picture = self._hosted(self._header_picture)
        if picture is not None:
            picture.setGeometry(self.header_picture_rect())
            self._clip_picture(picture, self.header_picture_radius())
            picture.raise_()

    def _hosted(self, widget: QWidget | None) -> QWidget | None:
        """*widget* while it is still this tile's child, else None - the tile places what it parents only.

        A host owns its preview and may take it back (an artwork player reparents itself into the page, a card hands
        the same widget to another surface). Writing this tile's LOCAL slot into a widget that now lives elsewhere
        puts it at a meaningless offset in its new parent, so the deck stops placing it the moment it is adopted.
        """
        if widget is None or widget.parentWidget() is not self:
            return None
        return widget

    def _place_pictures(self) -> None:
        """Slot every hosted picture at the card's CURRENT box and rebuild its rounded mask.

        A picture is a render: it scales with the card, so this runs from `resizeEvent` (every animation frame) as
        well as from `set_final_geometry`, the settle, a metrics change and a new preview. It is TWO child widgets
        per tile, not the panel: the panel and its layout are placed ONCE at the destination box and clipped
        (`_place_panel`), because re-fitting them every frame re-wraps the form. The mask is rebuilt in the same
        pass as the placement because a child masked to the previous slot paints square corners over the new one.

        During a flight BOTH pictures sit in the TRAVELLING rect: they dissolve from one into the other, so they must
        occupy one slot - placed in their own slots the outgoing face (nearly the whole card on an open stage) would
        balloon over the body while it faded (owner, 2026-12-05).
        """
        if self._flying() and self._can_dissolve():
            self._place_dissolve_pictures()
            return
        self._place_face_picture()
        self._place_header_picture()

    def _place_dissolve_pictures(self) -> None:
        """Both pictures in the TRAVELLING rect while they dissolve - one slot, so no double image can appear."""
        opening = self._state == "open"
        slot = self.face_picture_rect() if opening else self.header_picture_rect()
        fraction = self._picture_travel_fraction()
        near = self.face_picture_radius() if opening else self.header_picture_radius()
        far = self.header_picture_radius() if opening else self.face_picture_radius()
        radius = int(round(near + (far - near) * fraction))
        for picture in (self._hosted(self._face_picture), self._hosted(self._header_picture)):
            if picture is not None:
                picture.setGeometry(slot)
                self._clip_picture(picture, radius)

    def _place_panel(self) -> None:
        """Give the host panel its FINAL width and natural height inside the body scroller.

        A hidden widget still runs its layout, and its children keep the DEFAULT 640x480 they were built with: a
        host's fit rules read those widths (measured 2026-12-03: a label inside a closed stage reported 520 px in a
        470 px column). Using the final box (not the live `self.width()`) means the form is laid out ONCE; the
        growing frame merely clips it. With `widgetResizable=False` the panel keeps its own height, so a panel that
        outgrows the body becomes scrollable instead of losing its bottom rows.
        """
        if self._panel is None or self._scroll is None:
            return
        deck = self.parentWidget()
        is_card = isinstance(deck, TileDeck) and deck._transition_tile == self._id
        if is_card and self._state != "open":
            # A CLOSING card keeps the box the open gave it: `body_rect()` describes the DESTINATION, and a close's
            # destination is the grid slot - placing the form there shrank the stage's content into a 150x82 corner
            # and grabbed THAT as the fade's picture (measured 2026-12-06).
            return
        body = self.body_rect()
        self._scroll.setGeometry(body)
        width = max(1, body.width())
        self._panel.resize(width, max(1, self._panel.sizeHint().height()))
        # Lay the form out AT THAT WIDTH now: `resize` only posts a LayoutRequest, so a panel that was laid out for
        # another width (the grid's hint measured at build, a previous stage, a resized column) painted its rows at
        # the OLD width until the next pass - the owner saw the card's content at the wrong coordinates and only
        # settling after the animation (2026-12-05).
        layout = self._panel.layout()
        if layout is not None:
            layout.activate()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        # An animation frame IS a resize: the clip must follow the box in the SAME frame, or the panel and the veil
        # poke a few pixels out of the rounded frame (owner, 2026-12-06).
        self._apply_blend_mask()
        # An animation frame IS a resize. The PICTURES follow it (a GIF must scale with the card, not snap to its
        # rail size on frame 0); the PANEL does not - it is placed once at the destination box and clipped, because
        # re-fitting a form every frame re-wraps it (R20). During a flight the placement is left to the blend tick
        # (`setMorph`): this resize fires with the PREVIOUS form still in `_morph`, and placing twice per frame for
        # a value that is one tick stale would be pure waste. The clip is the tile's own rounded mask: the panel is
        # larger than the card until the box has arrived.
        deck = self.parentWidget()
        if not (isinstance(deck, TileDeck) and deck.isAnimating()):
            self._place_pictures()
        self._place_add()
        self._apply_blend_mask()

    # -- input ---------------------------------------------------------------------------------------

    def _take_hover(self) -> None:
        """Make this the deck's one hovered tile: release any sibling that missed its Leave.

        Hover is one owner across the deck, not one independent boolean per card. A missed Leave (a fast pointer move,
        a child takeover, a programmatic event order) used to leave the previous card hovered while the next one lit,
        so two cards played/painted as active at once (owner report 2026-12-29). Entering a card closes the previous
        owner first; the toolkit owns the whole transition here, hosts do not re-implement it.
        """
        deck = self.parentWidget()
        if not isinstance(deck, TileDeck):
            return
        for other in deck.tiles():
            if other is self or not other._hover:
                continue
            other._hover_card = False
            other._hover_add = False
            other._hover = False
            other._sync_add_visibility()
            other.update()
            other.hovered_changed.emit(False)

    def _refresh_hover(self) -> None:
        """Recompute hover from the local sources and report only a real edge."""
        hovered = self._hover_card or self._hover_add
        if hovered == self._hover:
            return
        if hovered:
            self._take_hover()
        self._hover = hovered
        self._sync_add_visibility()
        self.update()
        self.hovered_changed.emit(hovered)

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hover_card = True
        self._refresh_hover()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hover_card = False
        self._refresh_hover()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Mouse tracking is local input: the tile moves under the add control without a new Enter when the pointer
        # returns from the control to the interior, and a Move over the child is propagated with tile coordinates.
        pos = event.position().toPoint()
        control = self._add
        on_add = control is not None and control.isVisible() and control.geometry().contains(pos)
        self._hover_add = on_add
        self._hover_card = self.rect().contains(pos)
        self._refresh_hover()
        super().mouseMoveEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Same modality path as Slider/Switch/Button: the input device is the source of truth, the reason only a
        # hint. A keyboard arrow into a mini tile must remember that mini as the rail's cursor for Right from the
        # stage; a pointer click must not paint a ring.
        reason = cast(Qt.FocusReason, getattr(event, "reason", lambda: None)())
        try:
            from sli_ui_toolkit.ui.managers.navigation_manager import resolve_keyboard_focus

            self._keyboard_focus = resolve_keyboard_focus(reason)
        except Exception:  # pragma: no cover - degraded, no manager
            self._keyboard_focus = reason not in (
                Qt.FocusReason.MouseFocusReason,
                Qt.FocusReason.MenuBarFocusReason,
                Qt.FocusReason.PopupFocusReason,
            )
        if self._state == "mini":
            deck = self.parentWidget()
            if isinstance(deck, TileDeck):
                deck._rail_focus = self._id
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._keyboard_focus = False
        self.update()
        super().focusOutEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The pointer is gated for the flight, the keyboard is not (R21, R22).

        A press during a transition is swallowed here, at the animated surface itself: the deck stays enabled
        and focusable, so a host that focuses and measures the panel inside its `opened` handler keeps working,
        and a navigation key still moves focus exactly where it would after the flight. Only the pointer would
        act on a frame that is not where it will be.
        """
        if event.button() == Qt.MouseButton.LeftButton and self._deck_is_animating():
            self._press_gated = True
            event.accept()
            return
        self._press_gated = False
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        gated, self._press_gated = self._press_gated, False
        if event.button() == Qt.MouseButton.LeftButton and (gated or self._deck_is_animating()):
            # A click mid-flight changes nothing: the frame is on its way somewhere, so acting on it would
            # toggle a SECOND card from a rectangle that is already leaving (R14, R21). The release is swallowed
            # even when the flight ended between press and release (`gated`), so a press that started mid-flight
            # cannot activate on landing either.
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._state != "open" and self.rect().contains(event.position().toPoint()):
            self.activated.emit(self._id)
        super().mouseReleaseEvent(event)

    def _deck_is_animating(self) -> bool:
        deck = self.parentWidget()
        return isinstance(deck, TileDeck) and deck.isAnimating()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        key = event.key()
        if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._state != "open":
            self.activated.emit(self._id)
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                   Qt.Key.Key_Home, Qt.Key.Key_End):
            # Arrows move focus only; they never activate a tile. A move with no target INSIDE the deck must be an
            # explicit ignore — never left to super(), which may accept it — so NavigationManager can route the key
            # out to a neighbouring section (docs/dev/NAVIGATION.md §1).
            deck = self.parentWidget()
            if isinstance(deck, TileDeck) and deck._move_focus(self, key):
                event.accept()
            else:
                event.ignore()
            return
        super().keyPressEvent(event)

    # -- paint ---------------------------------------------------------------------------------------

    def _colour(self, token: str, fallback: str) -> QColor:
        colour = resolve_optional_token(self, token)
        return QColor(colour) if colour is not None else QColor(fallback)

    def _on_token_overrides_changed(self) -> None:
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        # The ONE painted scalar (R7): radius, face content, name block, stage band and the mini layout all come
        # from it, so no `_state` flag can change the look at t = 0 while the box is still moving (R12).
        form = self.painted()
        radius = self.painted_radius()
        # The OPEN stage keeps the same surface token as a grid tile. Using `surface.page` here made the card
        # blend into the page (owner decision 2026-12-04); the hierarchy comes from the tinted
        # header band and the cards' own plates inside the body, not from a dimmer shell.
        surface = self._surface()
        accent = self._accent or self._colour("accent", "#4aa3ff")
        border = self._colour("separator.color", "#c0c0c0")

        # THE BORDER IS A FILLED RING, not a stroked path - BlinkTable's `SourceInsetFrame` idiom
        # (tabs/image_gallery/ui/quick_look/overlay_build/inset_frame.py: an outer path, an inner path inset by half
        # the pen, and the border painted as the difference). A 1 px STROKE on a 24 px arc spreads its coverage over
        # the curve and reads thinner at the corners than along the straight edges (owner decision 2026-12-04); a ring
        # is exactly one pixel wide everywhere, by construction.
        outer = QRectF(0.0, 0.0, max(0, width), max(0, height))
        inner = outer.adjusted(1.0, 1.0, -1.0, -1.0)
        inner_radius = max(0.0, radius - 1.0)
        inner_path = rounded_rect_path(
            inner, (inner_radius, inner_radius, inner_radius, inner_radius)
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(border)
        p.drawRoundedRect(outer, radius, radius)

        p.save()
        set_rounded_clip(p, inner_path)
        p.setBrush(surface)
        p.drawRoundedRect(inner, inner_radius, inner_radius)

        if form.header > 0.0:
            # The band is the card's own tinted strip, clipped to the inner plate so the ring stays clean. It
            # arrives on the same scalar as the card's growth, so an opening card does not wear a stage band in
            # its first frame.
            p.save()
            p.setOpacity(form.header)
            band = QRectF(inner.left(), inner.top(), inner.width(), max(0.0, self.header_height() - 1))
            p.save()
            p.setClipRect(band)
            p.setBrush(_tint(surface, accent, HEADER_ACCENT))
            p.drawRoundedRect(inner, inner_radius, inner_radius)
            p.restore()
            # One pixel separator under the band - the contrast edge between the stage head and its body.
            separator_y = self.header_height() - 0.5
            p.setPen(QPen(self._colour("separator.color", "#c0c0c0"), 1))
            p.drawLine(QLineF(inner.left(), separator_y, max(inner.left(), inner.right()), separator_y))
            p.restore()

        if form.face > 0.0:
            if self._hover:
                p.save()
                p.setOpacity(form.face)
                p.setBrush(_tint(surface, accent, FACE_HOVER_ACCENT))
                p.drawRoundedRect(inner, inner_radius, inner_radius)
                p.restore()
            self._paint_face(p, self.rect(), accent, form)
        if form.header > 0.0:
            self._paint_header(p, self.rect(), accent, form)
        p.restore()
        if self._keyboard_focus and self.hasFocus():
            # Outside the clipped inner plate: the ring wraps the card's own corner radius, matching FocusLayer.
            paint_focus_ring(self, p, corner_radius=float(radius))
        p.end()

    def _draw_picture_placeholder(self, p: QPainter, slot: QRect, accent: QColor, base_px: float,
                                  *, has_picture: bool, scale: float) -> None:
        """When the host supplies no preview, the reserved slot still carries the tile's icon or accent dot."""
        if has_picture:
            return
        if self._icon is not None and not self._icon.isNull():
            drawn = max(1, min(int(base_px * scale), slot.width(), slot.height()))
            icon_rect = QRect(slot.center().x() - drawn // 2, slot.center().y() - drawn // 2, drawn, drawn)
            # Rasterize at the PAINT DEVICE's ratio, not the application's (QIcon.pixmap's default).
            p.drawPixmap(icon_rect, normalized_icon_pixmap(self._icon, drawn, dpr=painter_dpr(p)))
        else:
            dot = scaled_px(5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(accent)
            p.drawEllipse(slot.center(), dot, dot)

    def _paint_static_image(self, p: QPainter, slot: QRect, image: QPixmap, radius: int) -> None:
        """Draw a static image into *slot*, cut to the slot's rounded plate by the DECK itself.

        This is the image API's identity: the corner arc is the slot's radius, resolved at paint time, not a radius
        baked into the source or borrowed from a hosted widget's mask. The source is cover-fitted from its LOGICAL
        size (device pixels / its own DPR tag). `drawPixmap` takes the source rect in DEVICE pixels even for a tagged
        pixmap (verified 2026-12-15), so the logical crop is scaled with that same tag - no assumed or truncated ratio.
        No intermediate pixmap is built here, so there is no cache to key by theme/scale/DPR/radius/size.
        """
        if slot.isEmpty() or image.isNull():
            return
        source_logical = image.deviceIndependentSize()
        if source_logical.width() <= 0 or source_logical.height() <= 0:
            return
        scale = max(slot.width() / source_logical.width(), slot.height() / source_logical.height())
        crop_w = slot.width() / scale
        crop_h = slot.height() / scale
        crop = QRectF((source_logical.width() - crop_w) / 2.0,
                      (source_logical.height() - crop_h) / 2.0, crop_w, crop_h)
        ratio = image.devicePixelRatio()
        source = QRectF(crop.x() * ratio, crop.y() * ratio, crop.width() * ratio, crop.height() * ratio)
        r = float(radius)
        path = rounded_rect_path(QRectF(slot), (r, r, r, r))
        p.save()
        set_rounded_clip(p, path)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawPixmap(QRectF(slot), image, source)
        p.restore()

    def _paint_face(self, p: QPainter, rect: QRect, accent: QColor, form: _PaintForm) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        slot, name_rect, detail_rect = self._face_parts(rect, form.mini)
        # The PLATE follows the HOSTED picture, not the face's resting slot: while the morphing card's picture
        # travels into the stage header's slot, a plate left on the face slot showed as a dark ghost around and
        # behind the artwork (owner decision 2026-12-05).
        plate_slot = (self.face_picture_rect()
                      if self._face_picture is not None or self._face_image is not None else slot)
        p.save()
        try:
            # The face is painted at the blend's face alpha; its icon grows 0.7 -> 1.0 as the content settles.
            # Painting alpha ourselves is what keeps this a single pass - a QGraphicsOpacityEffect would render
            # the subtree offscreen on every tick.
            p.setOpacity(form.face)
            if form.name > 0.0 and not name_rect.isEmpty():
                # The accent lives in the NAME STRIP, not behind the picture. The mockup washes the whole face,
                # but behind the rounded canvas that wash fills the corner wedge outside the picture's 16 px
                # corner - with a blue/purple asset and its matching accent the picture then reads as having
                # square corners (owner, 2026-12-04, circling exactly the Denoise tile). The strip keeps the
                # colour identity; the slot keeps a neutral plate, so the picture's own corner is visible.
                p.save()
                p.setOpacity(form.face * form.name)
                # The wash covers the WHOLE card, not just the name strip (owner decision 2026-12-05). With the plate
                # rounded to
                # the picture's own mask it is invisible under the artwork, so the wash shows exactly where the
                # mockup shows it: the strip, the 8 px ring, and the picture's rounded corners.
                wash_rect = QRectF(rect.left() + 1.0, rect.top() + 1.0, max(0.0, rect.width() - 2.0),
                                   max(0.0, rect.height() - 2.0))
                wash = QColor(accent)
                wash.setAlphaF(FACE_ACCENT)
                # The mockup's wash is `linear-gradient(160deg, ...)`: almost straight DOWN, with a small
                # leftward lean (sin 20 deg of the length). Spanning the corners instead - left-top to
                # right-bottom - made it nearly horizontal on the ~38 px name strip, so the left half of every
                # card was tinted and the right half clean (owner: "левая и правая несимметричны, сам проверь";
                # measured 234 -> 252 across one strip). Same colour, the mockup's direction.
                lean = (wash_rect.height() * 0.34) / 2.0      # sin(20 deg): the mockup's 160 deg lean
                centre = wash_rect.center().x()
                # The accent sits at the BOTTOM of the card and fades upward (owner decision 2026-12-05).
                gradient = QLinearGradient(QPointF(centre - lean, wash_rect.bottom()),
                                           QPointF(centre + lean, wash_rect.top()))
                gradient.setColorAt(0.0, wash)
                gradient.setColorAt(1.0, QColor(0, 0, 0, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(gradient)
                p.drawRect(wash_rect)
                p.restore()
            # The mockup's plate: a rounded slot that fills the face above the name block. The host's preview is
            # a CHILD placed here by `_place_face_picture` and masked to this same radius, so the plate's corner is
            # what shows through the picture's cut corner.
            radius = self.face_picture_radius()
            # The plate is the picture's WELL, rounded to the picture's own mask: under a preview that fills the slot
            # it is invisible, and the picture's rounded corner shows whatever the CARD shows there - now the accent
            # wash that covers the whole card (the mockup's `.fx` on `.tile__face`). A host may still state its own
            # plate (`set_picture_plate`) for artwork that needs a well. It is the FACE's content, so it appears with
            # the face (`_face_plate_visible`), never as a ghost under a still-travelling header.
            if self._face_plate_visible():
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self._plate())
                p.drawRoundedRect(QRectF(plate_slot), radius, radius)
                image = self._face_image
                self._draw_picture_placeholder(
                    p, plate_slot, accent, 26.0 - 6.0 * form.mini,
                    has_picture=self._face_picture is not None or image is not None,
                    scale=0.7 + 0.3 * form.face)
                if image is not None:
                    self._paint_static_image(p, plate_slot, image, radius)
            if form.name <= 0.001:
                return                  # a mini tile is its picture only; the header names it when it opens
            p.setOpacity(form.face * form.name)
            p.setFont(self._name_font)
            p.setPen(self._ink())
            title, _ = elide_to_width(
                self._title, self._name_font, name_rect.width(), Qt.TextElideMode.ElideRight
            )
            paint_plain_block(
                p, name_rect, self._name_font, title,
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                wrap=False,
            )
            if self._detail and not detail_rect.isEmpty():
                p.setFont(self._detail_font)
                p.setPen(self._ink())
                p.setOpacity(form.face * form.name * 0.65)      # the muted secondary line, from the neutral ink
                detail, _ = elide_to_width(
                    self._detail, self._detail_font, detail_rect.width(), Qt.TextElideMode.ElideRight
                )
                paint_plain_block(
                    p, detail_rect, self._detail_font, detail,
                    Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                    wrap=False,
                )
        finally:
            p.restore()

    def _paint_header(self, p: QPainter, rect: QRect, accent: QColor, form: _PaintForm) -> None:
        height = self.header_height()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.save()
        try:
            # The header's content fades in on the same blend as the face it replaces; the tinted band itself is
            # painted in `paintEvent` before this, so neither the plate nor the title can ever sit on top of the
            # border.
            p.setOpacity(form.header)
            slot = self.header_picture_rect()
            radius = self.header_picture_radius()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self._plate())
            p.drawRoundedRect(QRectF(slot), radius, radius)
            image = self._header_image
            self._draw_picture_placeholder(p, slot, accent, 26.0,
                                           has_picture=self._header_picture is not None or image is not None,
                                           scale=1.0)
            if image is not None:
                self._paint_static_image(p, slot, image, radius)

            gap = scaled_px(HEADER_GAP)
            text_x = slot.right() + gap
            # The close control is built on the first open; a card that has never opened never paints this header.
            close = self._close
            close_left = close.geometry().left() if close is not None else rect.right()
            text_right = max(text_x + 1, close_left - gap)
            text_rect = QRect(text_x, rect.top(), text_right - text_x, height)
            p.setFont(self._header_font)
            p.setPen(self._ink())
            title, _ = elide_to_width(
                self._title, self._header_font, text_rect.width(), Qt.TextElideMode.ElideRight
            )
            paint_plain_block(
                p, text_rect, self._header_font, title,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                wrap=False,
            )
        finally:
            p.restore()

    # -- scale ---------------------------------------------------------------------------------------

    def _metrics_changed(self, _axes=None) -> None:
        self._name_font = ui_font(pixel_size=15, weight=600)
        self._detail_font = ui_font(pixel_size=11)
        self._header_font = ui_font(pixel_size=HEADER_TITLE_PX, weight=600)
        self._place_panel()
        self._place_pictures()
        self.updateGeometry()
        self.update()


class TileDeck(QWidget):
    """The grid, the rail and the stage: one open tile at a time, and the frames that move between them.

    The deck owns the geometry; the host owns the CONTENT (each tile's `set_panel`). Nothing here reads a form's
    values - a host listens to `opened`/`closed` if it needs to refresh something when a stage comes up. The rail is
    a fixed column of mini tiles BESIDE the stage (`target_rects`), not an overlay on it - Qt has no `position: sticky`,
    and a sibling column is the surveyed Qt pattern.
    """

    #: A tile was opened (its id).
    opened = Signal(str)
    #: The deck went back to the grid; the id is the tile that was open.
    closed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._escape: object | None = None
        self._watched: list = []
        self._tiles: list[DeckTile] = []
        self._columns = 5
        #: The open stages, in the order they were opened. Several may be open at once (stacked); `_open`
        #: reads as the primary - the last one opened, i.e. the one a gesture is about.
        self._opens: list[str] = []
        self._stacking = False
        #: Which mini holds the rail's cursor while a stage is open. Left from a mini enters the stage; Right from
        #: the stage comes back to THIS mini, not an arbitrary first one.
        self._rail_focus: str | None = None
        self._animated = True
        #: Optional host override of the stage cap, in WIDGET px (no design scaling - it is an override).
        self._stage_max: int | None = None
        #: ONE animation per tile - a `QPropertyAnimation` on `geometry`, created once and RETARGETED. A parallel
        #: group that is `clear()`ed and refilled was the first version and it is what produced
        #: `QAnimationGroup::animationAt: index is out of bounds`: a `setFixedHeight` inside the relayout fired
        #: `resizeEvent`, which re-entered the layout and cleared the group while it was starting. Nothing here is
        #: ever deleted mid-flight, so that class of warning cannot happen. The painted blend is DERIVED from this
        #: one clock (`_drive_morph`), never from a second animation (R1, R8).
        self._tile_anims: dict[str, QPropertyAnimation] = {}
        #: Re-entrancy guard: a geometry change asks the deck's layout to re-run while it already IS running.
        self._place_guard = False
        #: A flight has not given the deck's room back yet: `_relayout` defers a SHRINK to the settle, and both
        #: `sizeHint` (what the page lays out from) and `_settle_tile` read this flag.
        self._height_sync_pending = False
        #: One placement pass is queued for the settled wave (see `_place_when_idle`). A child QTimer, so a deck
        #: destroyed between the last frame and the pass takes the callback with it instead of firing into a
        #: deleted C++ object.
        #: The tile whose card is morphing right now (open: the tile opening, close: the one leaving). Its frame
        #: waits for its neighbours on open and leads them on close; the hosted pictures use it too (the opening
        #: card drops its face, a neighbour never does).
        self._transition_tile: str | None = None
        self._place_queued = False
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(0)
        self._place_timer.timeout.connect(self._place_settled)
        connect_ui_metrics(self, lambda _axes=None: self._relayout(animate=False))

    # -- composition ---------------------------------------------------------------------------------

    def add_tile(self, tile_id: str, *, title: str = "", detail: str = "", icon: QIcon | None = None,
                 accent: QColor | None = None) -> DeckTile:
        """Add one tile. `title` may be empty: a host whose captions come from a translation catalogue fills the
        faces in its own `retranslate` (`set_content`), so the first language pass is not a second build."""
        tile = DeckTile(str(tile_id), self)
        # A name the control channel and the tests can address: a face is not a Button, so `click:` needs the widget.
        tile.setObjectName(f"deckTile_{tile_id}")
        tile.set_content(title=title, detail=detail, icon=icon, accent=accent)
        # A click on the card itself: exclusive by default (one stage at a time). A host that stacks stages turns
        # `set_stacking(True)` on and every click adds a card instead of replacing the open one.
        tile.activated.connect(lambda _checked=False, _id=tile.tile_id(): self.toggle(
            _id, exclusive=not self._stacking))
        # The tile names ITSELF: with several stages open, closing whatever the deck considers primary closed the
        # wrong card (owner decision 2026-12-07).
        tile.closed.connect(lambda tile_id: self.close(tile_id))
        # The rail's add control stacks; the card's own click stays whatever the deck's `stacking` says (a swap).
        tile.add_requested.connect(lambda tile_id: self.open(tile_id, exclusive=False))
        tile.show()
        self._tiles.append(tile)
        self._relayout(animate=False)
        return tile

    def tile(self, tile_id: str) -> DeckTile | None:
        for tile in self._tiles:
            if tile.tile_id() == str(tile_id):
                return tile
        return None

    def tiles(self) -> list[DeckTile]:
        return list(self._tiles)

    @property
    def _open(self) -> str | None:
        """The primary open stage: the last one opened (None when the deck is a grid)."""
        return self._opens[-1] if self._opens else None

    def open_stages(self) -> list[str]:
        """Every open stage, in the order they were opened - the deck's stacking order."""
        return list(self._opens)

    def is_open(self, tile_id: str) -> bool:
        return str(tile_id) in self._opens

    def current(self) -> str | None:
        return self._open

    def set_columns(self, columns: int) -> None:
        self._columns = max(1, int(columns))
        self._relayout(animate=False)

    def set_stacking(self, stacking: bool) -> None:
        """Whether a click on a card ADDS it under the open ones instead of replacing them.

        Off by default: a host that shows one stage at a time keeps the swap it always had (owner decision 2026-12-07).
        """
        self._stacking = bool(stacking)

    def stacking(self) -> bool:
        return self._stacking

    def set_animated(self, animated: bool) -> None:
        """Turn the frames off (tests, and a host that must rebuild geometry in one pass)."""
        self._animated = bool(animated)
        if not self._animated:
            # Settle any in-flight frame AND its morph: a tile must not be left half-faded.
            self._relayout(animate=False)

    def set_stage_max_height(self, px: int | None) -> None:
        """Override the stage cap in widget pixels; `None` restores the design cap.

        A panel taller than the cap scrolls in the tile's internal overlay area, it is never clipped.
        """
        self._stage_max = None if px is None else max(scaled_px(STAGE_MIN_HEIGHT), int(px))
        if self._open is not None:
            # A host re-states this cap to force a re-measure after it changed a panel (RVE's custom-model row does
            # it right after `opened`), so it can land MID-FLIGHT. Placing at once there killed the transition 41 ms
            # after it started - measured live 2026-12-05: `open()` at .129 animated, this call at .170 with
            # `animate=False`, then a 17-tick wave on the remaining 87 px. A cap change is a retarget, not a snap.
            self._relayout(animate=self.isAnimating())

    def stage_max_height(self) -> int:
        """The live cap in widget pixels (the design cap scaled, or the host's override)."""
        return self._stage_max if self._stage_max is not None else scaled_px(STAGE_MAX_HEIGHT)

    # -- state ---------------------------------------------------------------------------------------

    def nav_contain(self) -> bool:
        """May an arrow leave the deck horizontally right now?

        While a stage is open the panel is the surface: its own controls end at its edge, and leaving there is Escape's
        or the close button's job, not an arrow's. Answering true makes the nested section consume the edge move.
        """
        return self._open is not None

    def nav_rows(self):
        """The deck's walkable rows RIGHT NOW: the open stage's panel, or the tiles.

        While a stage is open it is the surface. Without this the island scanned every focusable inside the deck - the
        panel and the tiles behind it - and an arrow from the panel landed on another tile or on the page behind it
        (measured 2026-12-04: 30 leaks over the five stages). Leaving the panel is the deck's own edge decision.

        Both modes answer GROUPED rows - the exact shape `group_visual_rows` produces - so every composite row inside
        an open card is ONE keyboard row: a side-by-side pair used to come back as a flat list sorted by (y, x), which
        made the pair two vertical stops (measured 2026-12-05: a bare deck with one QHBoxLayout pair answered two rows
        while `group_visual_rows([a, b])` answered one). A flat list is still accepted by the section for backwards
        compatibility, but the deck stopped emitting one.
        """
        if self._open is not None:
            tile = self.tile(self._open)
            panel = tile.panel() if tile is not None else None
            # The open TILE is the surface, not just the panel: the stage's close button and the panel widget itself sit
            # beside the panel inside the tile, and declaring only the panel left them outside the rows - an arrow from
            # the close button reached the neighbouring stage (measured 2026-12-04: two leaks at the right edge).
            if tile is not None and tile.isVisible():
                # The card's ROWS are its leaves' VISUAL BANDS, not the tile as one lump: declared as one row, Down
                # from the close button left the card on the first press (measured 2026-12-04, the walk "top to bottom
                # through the open Upscale card" never entered it).
                from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

                # The candidates are the card's focusable LEAVES: the panel holds six controls stacked vertically, and
                # declaring the panel as one row let Down leave the card after the first control inside it (measured
                # 2026-12-04). `group_visual_rows` then bands them, so a vertical stack is one row per control and a
                # side-by-side pair is ONE row (owner, 2026-12-05).
                # THE SURFACE'S CHROME IS NOT THE ENTRY (contract §2.4, review 10.2): the tile's close button and its
                # plate are focusable, and sorting by y put the close button first - entering the card landed on "close"
                # instead of on the first control the card is made of (measured 2026-12-04 by the traversal's entry).
                # They stay focusable for Tab, and Escape is the contract's way out; the ROWS start at the content.
                chrome = set()
                close_button = getattr(tile, "_close", None)   # lazy: None until the first open
                if close_button is not None:
                    chrome.add(id(close_button))
                plate = panel
                leaves = [child for child in tile.findChildren(QWidget)
                          if accepts_keyboard_focus(child) and child.isVisible()
                          and id(child) not in chrome
                          and child is not plate
                          # A scroll pane is not a keyboard stop: its arrows scroll it, and as a row it swallowed Down
                          # and the card could not be walked past it (measured 2026-12-04).
                          and not callable(getattr(child, "verticalScrollBar", None))]
                if leaves:
                    # The band tolerance comes from the SMALLEST leaf, not the median height across the card:
                    # `group_visual_rows`'s default (median / 2) widened to 16.5 px when a 33 px combo sat in the
                    # same card and merged the 22 px stacked pair whose centres are 16 px apart, so Down skipped
                    # the second button to the next row (measured 2026-12-29). The smallest height/2 still bands a
                    # taller control beside a button (centres differ by a few px) and splits a vertical stack.
                    tolerance = max(4, min(max(1, leaf.height()) for leaf in leaves) // 2)
                    return group_visual_rows(leaves, tolerance=tolerance)
                return [[tile]]
            if panel is not None and panel.isVisible():
                return [[panel]]
        # CLOSED: the tiles as VISUAL rows, not one row per tile. A row per tile made Down step the list index, so from
        # the top-left tile it went to the tile beside it instead of the one below, and Left/Right did nothing at all
        # (measured 2026-12-04 with the 3-column grid: `nav_rows()` -> 5 rows, one per tile).
        tiles = [tile for tile in self._tiles if tile.isVisible()]
        return group_visual_rows(tiles) or [[tile] for tile in self._tiles]

    def open(self, tile_id: str, *, exclusive: bool = True) -> None:
        """Open a stage. `exclusive` (the default) makes it the ONLY one open - a swap; a host that stacks stages
        passes `exclusive=False` and the previous ones stay open, above this one."""
        tile_id = str(tile_id)
        if self.tile(tile_id) is None or tile_id in self._opens:
            return
        if exclusive:
            self._opens = [tile_id]
        else:
            self._opens.append(tile_id)
        # Attach the stage panel before measuring the open layout: it inherits the
        # deck's font/theme on attach, and measuring while it is still parentless
        # gave the first target box the application font and a visible retarget.
        opening = self.tile(tile_id)
        if opening is not None:
            opening._ensure_panel_attached()
        self._watch_panel(tile_id)
        rail = [tile for tile in self._tiles if tile.tile_id() not in self._opens]
        self._rail_focus = rail[0].tile_id() if rail else None
        self._transition_tile = tile_id
        self._relayout(animate=True)
        opened = self.tile(tile_id)
        if opened is not None:
            opened.reset_panel_scroll()      # a stage opens at the top of its form
        self.opened.emit(tile_id)
        # ONE deferred re-measure. A host fills its panel in `opened` (a card's rows, a preview's picture) and that
        # work lands AFTER the measure above, so the stage can be a face too short until something else resizes it.
        # The settle runs once NOW (the host's work is synchronous, and the frame has not been ticked yet, so the
        # stage height and the destination are corrected before the first painted frame) and once more on the next
        # turn for a host that fills its panel from a zero timer. Retarget continues the running frame instead of
        # snapping, and neither call re-schedules itself.
        self._settle_open_stage()
        QTimer.singleShot(0, self._settle_open_stage)

    def _settle_open_stage(self) -> None:
        """Re-measure the open stage once the host's `opened` work has landed; retarget, never re-schedule.

        Also re-installs the Escape filter: the host builds the panel's controls in its `opened` handler, i.e. AFTER
        `open()` ran, so a filter installed there covered a panel with no children yet (measured 2026-12-04: five
        `no_escape` findings offscreen while the running app closed the stage).

        A re-measure that lands on the SAME destination box does nothing: a retarget mid-flight restarts the curve,
        which reads as a hitch at the start of the flight, and the hosted children must not be re-placed while the
        clock runs (R20). Only a genuinely different stage box retargets.
        """
        if self._open is not None:
            self._watch_panel(self._open)
        if self._open is None or self._place_guard:
            return
        tile = self.tile(self._open)
        if tile is None:
            return
        target = self.target_rects().get(self._open)
        if target is not None and tile.final_geometry() != target:
            self._relayout(animate=bool(self._animated and self.isVisible()))

    def close(self, tile_id: str | None = None) -> None:  # type: ignore[override]  # QWidget.close takes no stage id
        """Close one stage (default: the primary) - the others stay open and re-stack."""
        target = str(tile_id) if tile_id is not None else self._open
        if target is None or target not in self._opens:
            return
        self._opens = [open_id for open_id in self._opens if open_id != target]
        self._transition_tile = target
        self._watch_panel(self._opens[-1] if self._opens else None)
        self._relayout(animate=True)
        self.closed.emit(target)

    def toggle(self, tile_id: str, *, exclusive: bool = True) -> None:
        if str(tile_id) in self._opens:
            self.close(tile_id)
        else:
            self.open(tile_id, exclusive=exclusive)

    # -- geometry ------------------------------------------------------------------------------------

    def _grid_columns(self) -> int:
        """The grid's column count: the host's wish, reduced until a whole card fits the deck's width.

        A card is a FIXED design box (`TILE_WIDTH` at the live UI scale), so the deck's width may only change HOW
        MANY cards stand in a row - never how wide one is. A fixed five-across row was the first version and clipped
        the last tile in RVE's ~500 px settings column (measured live 2026-12-03); shrinking the card to fill the
        width was the second and made every card grow with the window (owner, 2026-12-04).
        """
        wanted = max(1, min(self._columns, len(self._tiles) or 1))
        if not self.width() or wanted == 1:
            return wanted
        gap = scaled_px(GAP)
        card = scaled_px(TILE_WIDTH)
        fits = (self.width() + gap) // (card + gap)
        return max(1, min(wanted, int(fits)))

    def _tile_size(self) -> tuple[int, int]:
        """The card box: the mockup's design numbers at the live `UiScale` factor, nothing else.

        `target_rects` reads this same box for every tile, so a window resize re-flows the columns and the margin
        around them, not the card. `UiScale` (through `scaled_px`) is the ONE allowed scaler - a deck that grew its
        cards with its own width is exactly the defect the owner reported (2026-12-04).
        """
        return scaled_px(TILE_WIDTH), scaled_px(TILE_HEIGHT)

    def _stage_height(self, tile: DeckTile | None = None) -> int:
        """Header + the panel's content hint + the body's 20 px padding on both sides, clamped to the cap.

        The panel is not cut when it outgrows this: `DeckTile` wraps it in a frame-less overlay scroll area, so
        the extra rows live inside the stage body instead of under the tile edge.
        """
        if tile is None:
            tile = self.tile(self._open) if self._open is not None else None
        panel = tile.panel() if tile is not None else None
        if tile is not None:
            # A panel that has never been laid out answers the height of widgets whose own layouts never ran -
            # measured live 2026-12-04: 106 px at the first measure and 232 px one event-loop turn later, so the
            # stage opened too short and the cards' rows were compressed to zero. Activation makes the first
            # measure the real one instead of opening short and fixing it a frame later.
            tile.prepare_stage_measure()
        hint = 0
        if tile is not None and panel is not None:
            hint = (panel.sizeHint().height() + tile.header_height() + 2 * scaled_px(BODY_PAD))
        minimum = scaled_px(STAGE_MIN_HEIGHT)
        return max(minimum, min(self.stage_max_height(), max(hint, minimum)))

    def target_rects(self) -> dict[str, QRect]:
        """Where every tile belongs RIGHT NOW, in the deck's own coordinates (`resizeEvent` and `_relayout` use it;
        a test reads it without waiting for an animation)."""
        gap = scaled_px(GAP)
        if self._open is None:
            width, height = self._tile_size()
            columns = self._grid_columns()
            rects = {}
            for index, tile in enumerate(self._tiles):
                row, column = divmod(index, columns)
                rects[tile.tile_id()] = QRect(column * (width + gap), row * (height + gap), width, height)
            return rects
        rail = scaled_px(RAIL_WIDTH)
        mini = scaled_px(MINI_SIZE)
        mini_height = scaled_px(MINI_HEIGHT)
        stage_left = rail + gap
        stage_width = max(scaled_px(STAGE_MIN_WIDTH), self.width() - stage_left)
        # Several stages stack DOWN the deck, in the order they were opened, each at its own panel's height; the
        # closed ones keep the rail column (owner decision 2026-12-07).
        rects = {}
        # The STAGE column follows the order they were opened, which is the order the deck says it stacks in
        # (`open_stages()`): a card added from the rail lands UNDER the ones already open, whatever slot it has in the
        # grid. The RAIL keeps the deck's own tile order - it is a fixed column of the closed stages.
        stage_top = 0
        for open_id in self._opens:
            stage_tile = self.tile(open_id)
            if stage_tile is None:
                continue
            height = self._stage_height(stage_tile)
            rects[open_id] = QRect(stage_left, stage_top, stage_width, height)
            stage_top += height + gap
        rail_index = 0
        for tile in self._tiles:
            if tile.tile_id() in self._opens:
                continue
            rects[tile.tile_id()] = QRect((rail - mini) // 2, rail_index * (mini_height + gap), mini, mini_height)
            rail_index += 1
        return rects

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        """Height from the mode, WIDTH from the host - never the other way round.

        A hint that named the grid's own width fed the page's scroll content (measured 2026-12-03: content 648 px in a
        470 px viewport, and every row inside the opened stage clipped). A deck fills the column it is given and
        reduces its columns to fit; it must not ask for a width. The one width it does declare is the card floor in
        `minimumSizeHint`.
        """
        rects = self.target_rects().values()
        if not rects:
            return QSize(0, 0)
        bottom = max(r.bottom() for r in rects)
        wanted = bottom + 1
        if getattr(self, "_height_sync_pending", False) and wanted < self.height():
            # A flight has not given its room back yet. The page lays itself out from this hint, so answering the
            # DESTINATION here lets the row under the deck ("Add to Render Queue") ride up over cards that are still
            # where they were - the page would hold 400 px while the deck still draws 492 (owner decision 2026-12-07).
            # The step down lands with the settle, when the
            # pending flag is already cleared.
            wanted = self.height()
        return QSize(0, wanted)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        """The narrowest box the deck can draw in the CURRENT mode, so a layout never squeezes the cards.

        A card's box is fixed (`_tile_size`), so a column narrower than one card has nowhere to put it: the deck
        asks for the card's own design width at the live UI scale instead of squashing the card, which is exactly
        the window scaling the owner asked to remove (2026-12-04). With a stage open the same rule is the rail plus
        the stage's own floor. The height stays the drawn hint's - it follows the mode's rows, not the cards.
        """
        if self._open is not None:
            width = scaled_px(RAIL_WIDTH) + scaled_px(GAP) + scaled_px(STAGE_MIN_WIDTH)
        else:
            width = scaled_px(TILE_WIDTH)
        return QSize(width, self.sizeHint().height())

    def _relayout(self, *, animate: bool) -> None:
        """Place every tile at its target - through its own geometry animation, or in one pass.

        The order is the contract (R16, R20): freeze each tile's current look, stop the frames that are landing,
        flip the states, place the hosted children ONCE at the destination box, set the deck's height for the
        destination BEFORE the clock starts, and only then start the geometry animations. `setFixedHeight` used
        to be the last statement of this method - i.e. inside the clock - and the page reflowed twice per
        transition because of it.

        The guard covers the HEIGHT change too: `setFixedHeight` resizes this widget, `resizeEvent` asks for a layout,
        and a layout started from inside a layout used to clear a running animation group (the `animationAt` warning,
        measured 2026-12-03). One pass, one owner.
        """
        if self._place_guard:
            return
        self._place_guard = True
        try:
            targets = self.target_rects()
            moving = bool(self._animated and animate and self.isVisible() and self._duration_ms() > 0)
            # Pass 1: freeze the look every tile has RIGHT NOW and stop the frames that are landing. A tile that is
            # already heading for the same box keeps its running frame (and its blend) untouched - restarting a
            # running animation to the same end value is what makes a second click flash the frame.
            heading: set[str] = set()
            for tile in self._tiles:
                target = targets.get(tile.tile_id())
                if target is None:
                    continue
                anim = self._tile_anims.get(tile.tile_id())
                if (moving and not tile.geometry().isEmpty() and tile.geometry() != target
                        and anim is not None and anim.state() == QPropertyAnimation.State.Running
                        and anim.endValue() == target):
                    heading.add(tile.tile_id())
                    continue
                tile.begin_paint_blend()
                if anim is not None:
                    anim.stop()
            # Pass 2: the destination state, then the destination box. The flip comes FIRST because the hosted
            # slot follows the layout the tile will have when it arrives; placement is one pass per tile, never
            # per frame (R20).
            for tile in self._tiles:
                if tile.tile_id() in self._opens:
                    tile._set_state("open")
                elif self._opens:
                    tile._set_state("mini")
                else:
                    tile._set_state("grid")
            # The stage is the TOPMOST tile: its neighbours travel from their grid slots to the rail across the
            # area the stage now occupies, and a sibling that is later in the child list paints over it (seen live
            # 2026-12-05: the Denoise card floated across the open stage's body). Raising the open tile once per
            # layout puts every travelling card behind the stage, which is where the rail lives anyway.
            for open_id in self._opens:
                open_tile = self.tile(open_id)
                if open_tile is not None:
                    open_tile.raise_()
            for tile in self._tiles:
                target = targets.get(tile.tile_id())
                if target is not None:
                    tile.set_final_geometry(target)
            # Pass 3: the deck's own room. The height follows the DESTINATION, but a FLIGHT never takes room away:
            # a GROWTH (a stage taller than the grid under it) is set BEFORE the clock, because the card needs the room
            # it is about to fill; a SHRINK is handed over only when nothing is moving. Every tile keeps its old box
            # for the first frames, so a deck that shrank up front under a still-tall layout cropped the cards with its
            # own bottom edge and the row stacked under it jumped up over the animation: on a CLOSE (owner decision 2026-12-05)
            # AND on an OPEN whose stage is shorter than the grid it came from (owner decision 2026-12-07).
            # The direction is HEIGHTS, not the open set: with a stack `_open` is not None while one stage closes, and
            # a stage may be shorter than a grid card (measured: a 176 px stage in a 900 px deck with three columns).
            wanted = int(self.sizeHint().height())
            held = self.height()
            if moving and 0 < wanted < held:
                self._height_sync_pending = True
            elif wanted > 0 and wanted != held:
                self._sync_height()
                self._height_sync_pending = False
            else:
                self._height_sync_pending = moving
            flying = self.tile(self._transition_tile) if self._transition_tile is not None else None
            if flying is not None:
                self._fade_panel(flying, animate=moving)
            # Pass 4: the clock.
            for deck_tile in self._tiles:
                target = targets.get(deck_tile.tile_id())
                if target is None:
                    continue
                if deck_tile.tile_id() in heading:
                    continue
                if not moving or deck_tile.geometry().isEmpty() or deck_tile.geometry() == target:
                    deck_tile.setGeometry(target)
                    deck_tile.setMorph(1.0)          # a settled tile shows all its content
                    continue
                anim = self._tile_animation(deck_tile)
                current = QRect(deck_tile.geometry())
                # RETARGET: a resize or a second click mid-flight continues from where the tile IS. `start()` on a
                # running animation is a NO-OP in Qt - the clock keeps its fraction and the tile jumps - so the stop
                # is not politeness, it is the correctness (verified against Qt 6.12 and lxqt-panel/flameshot, which
                # both retarget exactly this way). An unset start value is the one from CREATION (`setEndValue` alone
                # re-interpolates from it and jumps), so `setStartValue(current)` is load-bearing.
                anim.stop()
                # Direction-dependent easing (R11), chosen for the TRANSITION, not the tile: Plasma applies the
                # direction to its one `floatingness` scalar, and a per-tile choice mixed curves inside one gesture -
                # the rail shrank with InCubic while the stage grew with the bezier, so the neighbours hung for
                # ~100 ms and then rushed (the cell's own review of the first cut). One gesture, one curve.
                # The card that changes state waits for the others (open) or goes first (close): its neighbours'
                # path must not run under it. Same clock, a held curve - see `_deferred_curve`.
                is_card = deck_tile.tile_id() == self._transition_tile
                opening = self._open is not None
                if is_card == opening:
                    # Opening: the card waits, the neighbours go. Closing: the card goes first, the grid fills in.
                    anim.setEasingCurve(_deferred_curve())
                else:
                    anim.setEasingCurve(_motion_curve(opening=opening))
                # Rewind BEFORE the values are written: `setStartValue` re-evaluates the current value at the time
                # the stopped animation last stood at, and emits one valueChanged for it - on the first frame of a
                # CLOSE the previous open's end (t == duration) read as morph 1.0, so the face was swapped in
                # before the card had moved and a close played face -> header -> face.
                anim.setCurrentTime(0)
                anim.setStartValue(current)
                anim.setEndValue(target)
                anim.start()
            if not moving and not self.isAnimating() and self._transition_tile is not None:
                # A STATIC pass (animations off, or a resize) lands every box at once: there is no flight to keep the
                # travelling slots alive for, so the role ends here with the same placement. NOT while the clock is
                # still running: the deck's own height change re-lays out mid-close, and ending the role then snapped
                # the picture to the header's 126x84 while the card was still a whole stage - ~4x too small for the
                # last frames (owner, 2026-12-07).
                self._end_transition(self.tile(self._transition_tile))
        finally:
            self._place_guard = False

    def _tile_animation(self, tile: DeckTile) -> QPropertyAnimation:
        """The tile's ONE animation: a geometry animation, parented to the deck, retargeted for ever after.

        There is no second `QPropertyAnimation` on `morph` (R1): the painted blend is DERIVED from this animation's
        own clock in `_drive_morph`, so a tile cannot get two clocks that disagree, and a test can assert one
        running animation object per tile. `finished` is the settle: the card has arrived, so the hosted pictures
        are slotted at the box it actually has and the content is fully shown.
        """
        anim = self._tile_anims.get(tile.tile_id())
        if anim is None:
            anim = QPropertyAnimation(tile, b"geometry", self)
            anim.setDuration(self._duration_ms())
            anim.setEasingCurve(_motion_curve())
            anim.valueChanged.connect(lambda _value, t=tile: self._drive_morph(t))
            anim.finished.connect(lambda t=tile: self._settle_tile(t))
            self._tile_anims[tile.tile_id()] = anim
        return anim

    def _drive_morph(self, tile: DeckTile) -> None:
        """Painted blend = the geometry clock's own eased progress: one animation, one scalar (R1, R7, R8)."""
        anim = self._tile_anims.get(tile.tile_id())
        if anim is None:
            return
        duration = int(anim.duration())
        if duration <= 0:
            tile.setMorph(1.0)
            return
        linear = anim.currentTime() / float(duration)
        tile.set_flight_progress(linear)
        tile.setMorph(anim.easingCurve().valueForProgress(linear))

    def _settle_tile(self, tile: DeckTile) -> None:
        """The card has arrived: full content, and the placement pass is queued for when the whole wave is idle.

        Per-tile `finished` is NOT a placement boundary: the other tiles of the same wave are still running for a
        few more ticks, so placing here would write child geometry while `isAnimating()` is still true (R20's
        acceptance). The pass is deferred to the first idle turn of the loop instead.
        """
        tile.setMorph(1.0)
        if not self.isAnimating():
            self._end_transition(tile)        # the role goes AND the pictures come back to their own slots
            tile._drop_panel_snapshot()       # the flight is over: the real panel paints
            if self._height_sync_pending:
                self._height_sync_pending = False
                self._sync_height()
        self._place_when_idle()

    def _end_transition(self, tile: "DeckTile | None") -> None:
        """The flight is over: the tile stops being the deck's transition, so nothing may still follow the flight.

        Re-placing the pictures HERE is the point: the slot resolvers blend toward the travelling rect while the tile
        is the transition, so without this pass a card that just landed keeps the OTHER form's slot - a 126x84 header
        slot on a 96x96 rail card, i.e. a small picture inside a big blank card (owner decision 2026-12-07).
        """
        if tile is not None and self._transition_tile == tile.tile_id():
            self._transition_tile = None
        if tile is not None:
            tile._place_pictures()
            tile._sync_add_visibility()      # the card is a rail mini NOW: its hover affordance is legal again
            tile.update()

    def _place_when_idle(self) -> None:
        """Queue ONE placement pass for the settled wave (idempotent; skipped if a new transition starts first)."""
        if self._place_queued:
            return
        self._place_queued = True
        self._place_timer.start()

    def _place_settled(self) -> None:
        """Slot every hosted child at the box the wave landed on - only once nothing is running."""
        self._place_queued = False
        if self.isAnimating():
            # The wave was still flying when the timer fired: the last tile's `finished` re-arms this, so a
            # mid-flight retarget still gets its placement on the box that landed.
            return
        for tile in self._tiles:
            tile._place_pictures()

    @staticmethod
    def _duration_ms() -> int:
        """Derive the morph budget through the toolkit's generic motion policy, with this deck's 320-400 ms budget.

        The hint is 200 in Qt's desktop styles; the mockup's 520 ms is a web convention, so the desktop budget is
        scaled (200 -> 360) and the reference's RATIOS are kept. A hint of 0 means "animations disabled" (a
        reduced-motion desktop or a platform that wants none): return 0 so `_relayout` places in one pass.
        """
        return motion_duration_ms(reference_ms=ANIM_MS, min_ms=MOTION_MIN_MS, max_ms=MOTION_MAX_MS)

    def isAnimating(self) -> bool:  # noqa: N802 - the toolkit's camelCase for a query
        """Is any tile's frame still running? One animation per tile, so this is the whole deck's clock."""
        return any(anim.state() == QPropertyAnimation.State.Running for anim in self._tile_anims.values())

    def _fade_panel(self, tile: DeckTile, *, animate: bool) -> None:
        """Reveal the stage's content; the FADE over it is `_sync_panel_alpha`'s job.

        Clipping alone only wipes the form as the frame grows. The opacity effect costs an offscreen pass per repaint,
        which is why it is installed for the flight and removed at rest, and why the pictures keep their own painted
        alpha instead (`set_paint_alpha`).
        """
        panel = tile.panel()
        if panel is None:
            return
        panel.setVisible(True)
        panel.raise_()

    def _sync_height(self) -> None:
        """The deck's own height follows the mode: a grid is rows of tiles, an open deck is its stage."""
        wanted = int(self.sizeHint().height())
        if wanted > 0 and wanted != self.height():
            self.setFixedHeight(wanted)
            # Move the host's column in the SAME event turn. `setFixedHeight` only posts a LayoutRequest, so a widget
            # stacked under the deck (RVE's "Add to Render Queue" row) stayed where the GRID ended for the first
            # frames of the flight, painting over the travelling cards and cropping them (owner, 2026-12-05).
            parent = self.parentWidget()
            layout = parent.layout() if parent is not None else None
            if layout is not None:
                layout.activate()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        # A resize is placed at once (no frames): the layout must follow the pointer, and an idle resize has no
        # transition to keep. ONE case is the exception: a resize that lands BEFORE the flight has drawn a single
        # frame. The deck's own height change at the first open of a card reflows the page, and on some window widths
        # that toggles the page's scrollbar and the deck's width - that resize arrived in the same event turn as
        # `open()`, and placing at once killed the transition before its first frame, which is why the FIRST open of
        # a card sometimes arrived with no animation while every later open played (owner, 2026-12-05). Before the
        # first frame there is nothing to snap: retarget from where the tiles are.
        if self._place_guard:
            return
        running = [a for a in self._tile_anims.values() if a.state() == QPropertyAnimation.State.Running]
        if not running and self._open is None and not self._height_sync_pending and self._transition_tile is None:
            # A grid's tile boxes depend on the column count, not on the deck's width: a splitter drag changes
            # the width every pixel while the columns only change at a breakpoint. Re-placing/updating every tile
            # (and its hosted previews) when the computed boxes are already in force repaints the whole deck for
            # nothing. An actual target change (column breakpoint, open stage width, animation) falls through.
            targets = self.target_rects()
            matched = bool(targets)
            for tile_id, rect in targets.items():
                tile = self.tile(tile_id)
                if tile is None or tile.geometry() != rect or tile.final_geometry() != rect:
                    matched = False
                    break
            if matched:
                return
        self._relayout(animate=bool(running) and all(a.currentTime() == 0 for a in running))

    # -- input during the flight ----------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Swallow a left press on the deck's own surface while a transition runs (R21).

        The gate lives at the animated surface and NOT in `setEnabled(False)`: the deck stays enabled and
        focusable, because the host's `opened` handler focuses and measures the panel synchronously inside the
        flight. Keys are deliberately not gated (R22) - a navigation key does exactly what it will do after the
        flight, and RVE presses Right/Left the moment a card opens. A press on a child tile is gated in
        `DeckTile.mousePressEvent`; this covers the deck's margins.
        """
        if event.button() == Qt.MouseButton.LeftButton and self.isAnimating():
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton and self.isAnimating():
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # -- keyboard navigation --------------------------------------------------------------------------

    def _rail_tiles(self) -> list[DeckTile]:
        """The mini column beside an open stage, in the deck's construction (== visual) order."""
        return [tile for tile in self._tiles if tile.tile_id() != self._open]

    @staticmethod
    def _center_x(tile: DeckTile) -> float:
        """Screen x of a tile's centre — the same reference `ToolbarRowsSection._focus_near_x` uses."""
        return float(tile.mapToGlobal(tile.rect().center()).x())

    def _focus_target(self, tile: DeckTile, key: int) -> DeckTile | None:
        """The tile an arrow/Home/End from *tile* lands on, or None to yield the key to navigation.

        The grid is the shared centre-y rows with an x sort inside each row (`group_visual_rows`), so Up/Down use
        the 2-D rule: land on the tile in the neighbouring row whose x is closest to the departing tile's. A stage
        swaps the grid for one mini column: Up/Down walk that column, Left enters the stage, Right leaves it back
        to the mini the rail was on.
        """
        if self._open is not None:
            rail = self._rail_tiles()
            if tile.tile_id() == self._open:
                if key == Qt.Key.Key_Right:
                    if self._rail_focus is not None:
                        target = self.tile(self._rail_focus)
                        if target is not None and target in rail:
                            return target
                    return rail[0] if rail else None
                # The stage is not part of the rail walk; Left/Up/Down here are the deck's edges.
                return None
            if tile not in rail:
                return None
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                index = rail.index(tile)
                step = 1 if key == Qt.Key.Key_Down else -1
                target_index = index + step
                return rail[target_index] if 0 <= target_index < len(rail) else None
            if key == Qt.Key.Key_Left:
                return self.tile(self._open)
            if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
                return rail[0] if key == Qt.Key.Key_Home else rail[-1]
            return None

        rows = cast(list[list[DeckTile]], group_visual_rows(self._tiles))
        if not rows:
            return None
        if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
            row = rows[0] if key == Qt.Key.Key_Home else rows[-1]
            return row[0] if key == Qt.Key.Key_Home else row[-1]
        row_index = next((index for index, row in enumerate(rows) if tile in row), None)
        if row_index is None:
            return None
        row = rows[row_index]
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            index = row.index(tile)
            target_index = index + (1 if key == Qt.Key.Key_Right else -1)
            return row[target_index] if 0 <= target_index < len(row) else None
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            target_row = row_index + (1 if key == Qt.Key.Key_Down else -1)
            if not 0 <= target_row < len(rows):
                return None
            ref_x = self._center_x(tile)
            return min(rows[target_row], key=lambda candidate: abs(self._center_x(candidate) - ref_x))
        return None

    def _move_focus(self, tile: DeckTile, key: int) -> bool:
        """Move the keyboard cursor to the target; False means the key must be yielded at the deck's edge."""
        target = self._focus_target(tile, key)
        if target is None or target is tile:
            return False
        from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

        target.setFocus(focus_reason())
        if self._open is not None and target.state() == "mini":
            self._rail_focus = target.tile_id()
        return True

    def _escape_shortcut(self) -> None:
        """Escape closes the open stage from ANY descendant.

        `keyPressEvent` below runs only while the DECK holds focus; with focus inside the open panel - a checkbox, the
        model combo, a spin field - Escape went to that child and the panel stayed open, which the audit reported as
        `no_escape` on all five stages (measured 2026-12-04). A `WidgetWithChildrenShortcut` reaches the deck from its
        own subtree, which is exactly the TV rule: a surface closes from anywhere inside it.
        """
        from PySide6.QtGui import QKeySequence, QShortcut

        if getattr(self, "_escape", None) is not None:
            return
        shortcut = QShortcut(QKeySequence("Escape"), self)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self._close_from_anywhere)
        self._escape = shortcut

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        """Escape from ANY descendant closes the open stage.

        A `QShortcut` was the first attempt and it never fired, neither offscreen nor on a leased instance (measured
        2026-12-04: the panel stayed visible after Escape with focus on its checkbox) - the panel's widgets are not in
        the shortcut's widget chain. A filter installed on them when the stage opens is the mechanism that does not
        depend on where the panel is parented.
        """
        from PySide6.QtCore import QEvent, Qt

        if self._open is not None and event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self._close_from_anywhere()
            return True
        return super().eventFilter(watched, event)

    def _watch_panel(self, tile_id: str | None) -> None:
        """Install/uninstall the Escape filter on the open panel's descendants."""
        from PySide6.QtWidgets import QWidget

        if self._watched:
            for widget in self._watched:
                try:
                    widget.removeEventFilter(self)
                except RuntimeError:
                    pass
            self._watched = []
        if tile_id is None:
            return
        tile = self.tile(tile_id)
        panel = tile.panel() if tile is not None else None
        if panel is None:
            return
        for widget in [panel, *panel.findChildren(QWidget)]:
            widget.installEventFilter(self)
            self._watched.append(widget)

    def _close_from_anywhere(self) -> None:
        """Close the open stage and give focus back to the tile that opened it (the opener rule)."""
        if self._open is None:
            return
        previous = self._open
        self.close()
        opener = self.tile(previous)
        if opener is not None and not opener.hasFocus():
            from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

            opener.setFocus(focus_reason())

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() == Qt.Key.Key_Escape and self._open is not None:
            previous = self._open
            self.close()
            opener = self.tile(previous)
            if opener is not None and not opener.hasFocus():
                from sli_ui_toolkit.ui.managers.nav_graph import focus_reason

                opener.setFocus(focus_reason())
            event.accept()
            return
        super().keyPressEvent(event)
