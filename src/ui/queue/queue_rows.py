"""One queue row = one toolkit `Button`, and ONE table widget that shows those rows in both hosts.

`RenderQueue` is the one owner of the rows, their job states and the render lock. This module is the VIEW half:

* `RenderQueueTable` - the app widget. It owns the column-caption band, the scrolling row area and the rows, and it
  states one API for a host: `bind(source)`, `set_rows(names)`, `refresh()`, `select(index)` / `selection()`,
  `set_selection_mode(...)`, `set_colors` / `set_metrics` / `set_language`, `count()` / `row_at(index)` /
  `row_height()`, plus `selection_changed`, `context_menu_requested` and `row_activated`. Its BODY is a fixed
  `queue_row_columns()` layout, so the same class works at the compact card's ~480 px and at the tab's full width -
  the narrow case is the defined one and the wide case is what happens when there is room left over.
* `QueueRowsView` - the table's body: the scroll area and the `QueueRowButton`s inside it.
* `QueueHeaderStrip` - the captions band, on the rows' own columns (and the page's "all" pin at its right edge).
* `queue_row_painter` / `queue_tooltip` - kept for the model's own handle: the glue builds ONE painter, the painter
  carries the queue it paints (`QueueRowPainter.source`), and the table binds to that handle. That is how both hosts
  are guaranteed to read the same queue instead of two copies of its names.

Why one widget (measured 2026-12-02): *"ты на вкладке render queue оставил прошлый
дизайн ... Это что за выполнение двойной работы? Нужно исправлять и выделять это в отдельный виджет в аппе с апи
каким-никаким"*. The tab used to paint `TextListWidget` rows through a painter while the card drew Buttons - two
renderers of one model. There is one renderer now, and `RenderQueueTable` keeps the old list's call surface
(`count`, `selectedRows`, `setItems`, `addItem`, `clear`, `currentRow`, `currentRowChanged`, `update`, the context
menu signal) so the model, the capture channel and the probes did not have to move with it.

The card's own geometry is the point of the exercise, because the pane is ~480 px at 1.0 and narrower after a splitter
drag. So the NARROW case is defined first and the wide case is what happens when there is room left over:

* the thumbnail is fixed (it never shrinks - it is what makes a row a row at a glance);
* the title block (title over "1944 × 2160px, 60 FPS") takes `title_share` of the flexible middle, never less than
  `title_min`;
* the properties column (the pipeline line over the source path, with the folder glyph) takes the REST of the middle -
  it grows with the row and is not capped - and is dropped when what is left cannot hold a readable path;
* the status (ETA over fps), the percentage badge and the "..." are fixed: they never shrink and never elide.

`queue_row_columns()` is that decision as plain arithmetic, and it is what the row's regions, the header captions and
the tests all read - one answer for one question.
"""

from __future__ import annotations

import dataclasses
import html as _html
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRect, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QRegion
from PySide6.QtWidgets import QFrame, QSizePolicy, QVBoxLayout, QWidget
from sli_ui_toolkit.widgets import MarqueeBandWidget, MarqueeState
from sli_ui_toolkit.widgets import Button, ButtonRegion, ButtonRow, SurfaceScrollArea

from ...render_jobs import fps_text, percentage, short_duration, state_text, task_rate
from .queue_previews import (PREVIEW_PRIORITY_BACKGROUND, PREVIEW_PRIORITY_VISIBLE, QueuePreviewCache,
                             QueueThumbnailCache)  # noqa: F401 - the old cache name is part of the API
from . import queue_trace
from ..theme.toolkit_theme import BARE_VARIANT
from ..layout.layout_metrics import scale_layout
from ..theme.icons import themed_icon, themed_lazy
from ..theme.stage_accents import stage_accent

# -- the row's design geometry (DESIGN px; resolved through `scaled_px` at build/scale time) ---------------------
#: The row: two text lines and a thumbnail, so the height is the thumb plus the row's own 4 px air top and bottom.
QUEUE_ROW_HEIGHT_PX = 44
#: The thumbnail ("a ~64 px rounded thumbnail", user 2026-12-02), a 16:9 crop of that width.
QUEUE_THUMB_W_PX = 64
QUEUE_THUMB_H_PX = 36
QUEUE_THUMB_RADIUS_PX = 6
QUEUE_THUMB_ICON_PX = 16
#: The row's own left/right inset, and the gap between the fixed columns.
QUEUE_ROW_INSET_PX = 6

#: The VERTICAL air the rows keep from the plate's edges (design px): the space above the first card and below the last
#: one. Horizontally the rows span the plate - a row IS the plate's full width, minus the scrollbar's strip (reported
#: 2026-12-10: two side margins read as content that never reaches the plate, and the edge fade then washes that
#: margin). The row's own `metrics.inset` is a different number again: it is the region inset INSIDE a card.
QUEUE_CONTENT_INSET_PX = 10
#: The SPAN a row keeps from the plate's left and right edges (design px). Small on purpose: the cells read as cards
#: inside the plate, not as a flush block (reported 2026-12-10), and the captions band takes the same span so a caption
#: still stands over its column. Vertical air is `QUEUE_CONTENT_INSET_PX`.
QUEUE_ROW_SPAN_PX = 6
#: The gap between two rows (design px): a card's space from its neighbour. Its own number, not the content inset -
#: the air around the list and the air between two cards are two decisions, and a list whose cells touch reads as one
#: painted block with nowhere to start a rubber band (measured 2026-12-10 against the user's report).
QUEUE_ROW_GAP_PX = 6
#: The line that states where a dragged block will land (design px). It sits in the GAP between two cards, so the row
#: it belongs to is visible on both sides of it; taller than the gap would cover a card's own edge.
QUEUE_DROP_LINE_PX = 3
#: How close to the viewport's edge a drag must come before the list scrolls itself under the cursor (design px).
QUEUE_DRAG_EDGE_PX = 28
QUEUE_COLUMN_GAP_PX = 8
#: The minimum air between two neighbouring region RECTS, and the inner vertical air around the three fixed controls
#: (status, badge, "...") and the folder glyph. (measured 2026-12-02) (crop of the card's row): *"почему здесь нет пада
#: между виджетами? Ячейка в притык к контроллам расположена"*. The row's edges keep `QUEUE_ROW_INSET_PX` (6), the
#: title/properties columns keep `QUEUE_COLUMN_GAP_PX` (8) from each other, and the fixed block steps by
#: `QUEUE_STATUS_GAP_PX`/`QUEUE_BADGE_GAP_PX` (6) - every one of those is >= `QUEUE_REGION_GAP_PX`, which is what the
#: tests pin. Vertically each control is inset by `QUEUE_REGION_PAD_PX`, so its plate does not touch the row's edge.
QUEUE_REGION_GAP_PX = 6
QUEUE_REGION_PAD_PX = 4
QUEUE_TITLE_FONT_PX = 12
QUEUE_META_FONT_PX = 10
#: The status is TWO rows in ONE column (the estimate over the rate). One line of "1h55m 3.0fps" cost ~90 px of a
#: 448 px row; stacked, the widest row it can state ("12h34m" / "999.9fps") is ~46 px, and the title - the column that
#: has to identify the job - gets those ~44 px back. The mockup draws it on one line because the mockup is ~1400 px
#: wide; at the pane's real width the same two numbers cost half the space stacked.
QUEUE_STATUS_FONT_PX = 10
QUEUE_STATUS_W_PX = 46
QUEUE_STATUS_GAP_PX = 6
QUEUE_BADGE_FONT_PX = 10
#: The percentage badge is a SQUARE with its own rounded corners, not a pill ((measured 2026-12-02), crop 1: *"текст
#: смещён, а плашка - пилюля"*). The side is what `100%` needs in the mono face plus a small pad, so the text never
#: clips and the plate is never wider than it is tall. Its radius is its own number: the row's 6 px on an 18 px pill
#: was half the height, and 9 px on a 38 px square still reads as a rounded square rather than a capsule.
QUEUE_BADGE_SIZE_PX = 38
QUEUE_BADGE_PAD_PX = 6
QUEUE_BADGE_GAP_PX = 6
QUEUE_BADGE_RADIUS_PX = 9
QUEUE_MENU_W_PX = 22
QUEUE_MENU_ICON_PX = 12
#: The properties column: the rest of the flexible middle after the title's share, kept only while it can hold a path.
#: There is no upper bound on purpose (measured 2026-12-02): the wide tab has room the card does not, and a capped column
#: left the extra space as a hole between the path and the status. `props_min` is the width the PIPELINE LINE needs; a
#: narrower column still paints the path (which needs only `path_min`) and drops the pipeline line.
QUEUE_PROPS_MIN_PX = 88
#: The source-path line's folder glyph and the text it must keep to be worth painting.
QUEUE_PATH_ICON_PX = 12
QUEUE_PATH_GAP_PX = 4
QUEUE_PATH_MIN_PX = 56
#: The title column's floor and its share of the flexible middle. Half is the card's own balance - and it is what keeps
#: the row's documented thresholds (410 px for the pipeline line, 374 px for the path) exactly where they were.
QUEUE_TITLE_MIN_PX = 96
QUEUE_TITLE_SHARE = 0.5
#: How many lines the "1440 × 1080px, 23.976 FPS" line may use before it elides. The title column is the flexible
#: one, and at the card's real row width (~428 px) the meta line does not fit beside the pipeline column - the user
#: (2026-12-02, crop 3) sees `1440 x 1080px, 23.976...` elided while two short lines would fit. Two lines are what
#: the row's 44 px band holds beside the name; past that the single line elides.
QUEUE_META_MAX_LINES = 2
#: How wide a tooltip's file path may be before the tooltip trims it (design px). The row's own path line elides at
#: its column (a hundred px); a tooltip has the screen, so it states the path in full unless the path is genuinely
#: huge - the user asked for "полный путь с разумной обрезкой", not for the same 100 px budget twice.
QUEUE_TOOLTIP_PATH_PX = 620
#: The card's own scrollbar: thin, and RESERVED (an overlay bar would float over the row's "..." button).
#: The bar's DRAWN thickness in its widest state (drag; idle is 4, hover 6 - `MinimalistScrollBar`). The reserve is
#: the strip the rows keep clear of, so reserving the IDLE width let a hovered or dragged bar sit on the "..." column
#: (user's report, 2026-12-09: no room kept for the scrollbar).
QUEUE_SCROLLBAR_W_PX = 10
#: The radius of the two small hover plates (the "..." and the folder glyph). Half the row's own 6 px: a
#: 3 px box on a 16 px glyph reads as a pressed-key, not as a second card.
QUEUE_ICON_PLATE_RADIUS_PX = 3

#: The row plate's radius (the card's own 6 px, so a selected row nests inside the card's corners).
QUEUE_ROW_RADIUS_PX = 6

#: The glyphs a row paints. `resources_rc` is loaded by the page that builds the card (`general_settings.py`).
QUEUE_THUMB_ICON = ":/icons/icons/film.svg"
QUEUE_FOLDER_ICON = ":/icons/icons/folder.svg"
QUEUE_MENU_ICON = ":/icons/icons/more-horizontal.svg"

#: Region ids: one row is one Button, so every painted part is a region of it.
#:
#: `QUEUE_REGION_PLATE` is the row's ONE background: its rect is the whole row, it paints first (`z_index` below every
#: content region) and it is the only region that carries the SELECTION colour. It carries no hover colour: the row
#: paints nothing under the pointer (measured 2026-12-02). A BUTTON-level
#: `set_override_bg_color` is inherited by every region (`DrawContext.effective_override_bg`), which is what painted one
#: capsule per column - the user's "а нахер оно всё выделяется когда контекстное меню открыто?".
QUEUE_REGION_PLATE = "plate"
QUEUE_REGION_THUMB = "thumb"
QUEUE_REGION_TITLE = "main"
QUEUE_REGION_PROPS = "props"
QUEUE_REGION_PATH_ICON = "path.icon"
QUEUE_REGION_PATH = "path"
QUEUE_REGION_STATUS = "status"
QUEUE_REGION_BADGE = "badge"
QUEUE_REGION_MENU = "menu"

#: The title block is ONE region (`QUEUE_REGION_TITLE`): the job's name over its resolution line. The two lines are
#: separate FACTS for a tooltip, so the tooltip map addresses the second line under this id - it is not a painted
#: region and has no `ButtonRegion` of its own.
QUEUE_REGION_META = "main.meta"

#: The row's group: the plate and the content regions share it, so the pointer anywhere on the cell mirrors HOVERED
#: onto the whole set and moving from the title to the status is not a reach/clear pair (the toolkit skips that
#: repaint when the pointer stays in one group). Nothing in the group paints on hover - the pointer over the cell
#: shows no plate at all (measured 2026-12-02). The two sub-controls (the folder glyph and the "...") are NOT in this
#: group: each owns its hover plate, and a group of its own is what keeps the pointer on the title from lighting them.
QUEUE_ROW_GROUP = "row"

#: The three column captions (semantic JSON-pack keys, resolved by the page).
QUEUE_CAPTION_EXPORTS = "ui.queue.rows.caption_exports"
QUEUE_CAPTION_PROPERTIES = "ui.queue.rows.caption_properties"
QUEUE_CAPTION_STATUS = "ui.queue.rows.caption_status"
#: The row's title when the job has no name at all (semantic JSON-pack key).
QUEUE_UNTITLED = "ui.queue.rows.untitled"

#: Internal stage identifiers (kept for accents and comparisons) -> their semantic label keys.
_QUEUE_STAGE_LABEL_KEYS = {
    "Decompress": "ui.queue.rows.stage_decompress",
    "Denoise": "ui.queue.rows.stage_denoise",
    "Deblur": "ui.queue.rows.stage_deblur",
    "Interpolate": "ui.queue.rows.stage_interpolate",
    "Upscale": "ui.queue.rows.stage_upscale",
}


def _english_translate(key: str) -> str:
    """The default translator for the pure helpers: resolves a dotted key through the English pack."""
    from ..text import i18n

    return i18n.translate(key, "en")


# =====================================================================================================================
# geometry: one answer for "where is every column", read by the rows, the header and the tests
# =====================================================================================================================


@dataclass(frozen=True)
class QueueRowMetrics:
    """The row's geometry at the factor in force, in PIXELS.

    `resolve()` is the only builder that matters: it reads the factor through `scaled_px` and measures the status
    column in the face it is painted in, so a bigger UI or a wider font moves the whole row instead of clipping the
    numbers. The defaults are the 1.0 numbers, so a test can state its own without touching the theme.
    """

    height: int = QUEUE_ROW_HEIGHT_PX
    inset: int = QUEUE_ROW_INSET_PX
    gap: int = QUEUE_COLUMN_GAP_PX
    region_gap: int = QUEUE_REGION_GAP_PX
    pad: int = QUEUE_REGION_PAD_PX
    thumb_w: int = QUEUE_THUMB_W_PX
    thumb_h: int = QUEUE_THUMB_H_PX
    thumb_radius: int = QUEUE_THUMB_RADIUS_PX
    thumb_icon: int = QUEUE_THUMB_ICON_PX
    title_font: int = QUEUE_TITLE_FONT_PX
    meta_font: int = QUEUE_META_FONT_PX
    status_font: int = QUEUE_STATUS_FONT_PX
    status_w: int = QUEUE_STATUS_W_PX
    status_gap: int = QUEUE_STATUS_GAP_PX
    badge_font: int = QUEUE_BADGE_FONT_PX
    badge_w: int = QUEUE_BADGE_SIZE_PX
    badge_h: int = QUEUE_BADGE_SIZE_PX
    badge_gap: int = QUEUE_BADGE_GAP_PX
    badge_radius: int = QUEUE_BADGE_RADIUS_PX
    menu_w: int = QUEUE_MENU_W_PX
    menu_icon: int = QUEUE_MENU_ICON_PX
    props_min: int = QUEUE_PROPS_MIN_PX
    path_icon: int = QUEUE_PATH_ICON_PX
    path_gap: int = QUEUE_PATH_GAP_PX
    path_min: int = QUEUE_PATH_MIN_PX
    title_min: int = QUEUE_TITLE_MIN_PX
    title_share: float = QUEUE_TITLE_SHARE

    @property
    def fixed_w(self) -> int:
        """Everything the flexible columns can never have, gaps included: the middle is `width - fixed_w`.

        inset + thumb + gap + [gap] + status + status_gap + badge + badge_gap + menu + inset - stated as one number so
        a reader can check any width by hand (`480 - 214 = 266` of middle) and the thresholds read as arithmetic.
        """
        return (self.inset + self.thumb_w + 2 * self.gap + self.status_w + self.status_gap
                + self.badge_w + self.badge_gap + self.menu_w + self.inset)

    @classmethod
    def resolve(cls) -> "QueueRowMetrics":
        """The live metrics: design px through `scaled_px`, the status column measured in the mono face."""
        from sli_ui_toolkit.managers import scaled_px

        def scaled(value: int) -> int:
            try:
                return max(1, int(scaled_px(value)))
            except Exception:  # pragma: no cover - a scale manager that is not up yet
                return max(1, int(value))

        status_w = max(scaled(QUEUE_STATUS_W_PX), _advance("999.9fps", QUEUE_STATUS_FONT_PX) + 2)
        # The badge is a SQUARE: one side, the widest text it must hold. Its height is the same number, so the plate
        # cannot be a pill again (a badge_h smaller than badge_w is exactly what made one).
        badge_side = max(scaled(QUEUE_BADGE_SIZE_PX),
                         _advance("100%", QUEUE_BADGE_FONT_PX) + 2 * scaled(QUEUE_BADGE_PAD_PX))
        return cls(
            height=scaled(QUEUE_ROW_HEIGHT_PX),
            inset=scaled(QUEUE_ROW_INSET_PX),
            gap=scaled(QUEUE_COLUMN_GAP_PX),
            region_gap=scaled(QUEUE_REGION_GAP_PX),
            pad=scaled(QUEUE_REGION_PAD_PX),
            thumb_w=scaled(QUEUE_THUMB_W_PX),
            thumb_h=scaled(QUEUE_THUMB_H_PX),
            thumb_radius=scaled(QUEUE_THUMB_RADIUS_PX),
            thumb_icon=scaled(QUEUE_THUMB_ICON_PX),
            title_font=QUEUE_TITLE_FONT_PX,
            meta_font=QUEUE_META_FONT_PX,
            status_font=QUEUE_STATUS_FONT_PX,
            status_w=status_w,
            status_gap=scaled(QUEUE_STATUS_GAP_PX),
            badge_font=QUEUE_BADGE_FONT_PX,
            badge_w=badge_side,
            badge_h=badge_side,
            badge_gap=scaled(QUEUE_BADGE_GAP_PX),
            badge_radius=scaled(QUEUE_BADGE_RADIUS_PX),
            menu_w=scaled(QUEUE_MENU_W_PX),
            menu_icon=scaled(QUEUE_MENU_ICON_PX),
            props_min=scaled(QUEUE_PROPS_MIN_PX),
            path_icon=scaled(QUEUE_PATH_ICON_PX),
            path_gap=scaled(QUEUE_PATH_GAP_PX),
            path_min=scaled(QUEUE_PATH_MIN_PX),
            title_min=scaled(QUEUE_TITLE_MIN_PX),
        )


def _advance(text: str, font_px: int) -> int:
    """How wide `text` is in the mono face a row's numbers are painted in (0 when no font can be resolved)."""
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        from ..theme.toolkit_boot import MONO_ROLE

        return int(QFontMetrics(ui_font(pixel_size=font_px, family=MONO_ROLE)).horizontalAdvance(text))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return 0


@dataclass(frozen=True)
class QueueRowColumns:
    """Where one row's parts sit, and whether the properties column and its path line are drawn at all.

    An EMPTY `QRectF` means "not drawn": the row's region still exists (the layout is one list of regions) but has no
    area, so it paints nothing. `properties` is the pipeline line, `source` the path line - the path survives one step
    longer than the properties line, because it says WHERE the job reads from and the properties line only repeats the
    plan the card already shows above it.
    """

    thumb: QRectF
    title: QRectF
    props: QRectF
    path_icon: QRectF
    path: QRectF
    status: QRectF
    badge: QRectF
    menu: QRectF
    properties: bool
    source: bool

    def rect(self, region_id: str) -> QRectF:
        return {
            QUEUE_REGION_THUMB: self.thumb,
            QUEUE_REGION_TITLE: self.title,
            QUEUE_REGION_PROPS: self.props,
            QUEUE_REGION_PATH_ICON: self.path_icon,
            QUEUE_REGION_PATH: self.path,
            QUEUE_REGION_STATUS: self.status,
            QUEUE_REGION_BADGE: self.badge,
            QUEUE_REGION_MENU: self.menu,
        }[region_id]


def queue_row_columns(width: int, height: int, metrics: QueueRowMetrics,
                      share_a: float | None = None, share_b: float | None = None) -> QueueRowColumns:
    """The row's column geometry at `width` x `height`, narrow case first.

    `share_a` and `share_b` are optional FRACTIONS OF THE ROW'S WIDTH: `a` is the Exports/Properties boundary (the end
    of the title column), `b` the Properties/Status boundary - the properties column's right edge AND the status
    column's left edge, one `gap` of air between them. Both ``None`` is the shipped arithmetic, byte for byte - the
    default is not a change. When present, the same rules hold: the title never below `title_min`, the properties
    column dropped when it cannot hold a path, the badge and the menu keep their width AND their right-aligned
    position, the status column is the FLEXIBLE part of the right side (its left edge is `b`, its width runs to the
    badge and never drops below `status_w`, so a long state word like "Canceled" fits whole when `b` is dragged
    left), and `a < b` with at least one `gap` of air between them - plus, whenever the row has room for every
    floor, the properties span between the splitters keeps its visible minimum (`props_min`, where the
    properties line itself is painted): a splitter dragged toward the other stops short of it instead of
    swallowing the column (and merging the two grab points).
    Absurd shares (0.0, 1.0, `a > b`) are clamped into that space, never raised.

    The order of the decisions is the design: the fixed parts are placed first (thumbnail, then the badge and menu,
    which never shrink, and the status column at its floor width), the middle is whatever is left, the title takes
    `title_share` of it (never less than `title_min`), and the properties column takes the REST - no cap, so a wide
    row gives the pipeline and the path the room the card does not have. When that rest is narrower than `path_min`
    the column is dropped entirely and the title takes the whole middle; when it can hold the path but not the
    pipeline line (`props_min`), only the path is painted.

    At 1.0 (metrics resolved from the shipped font: 214 px of fixed parts, both gaps and the two 6/8 px insets
    included) the ROW's thresholds are:

    * ``>= 410 px``  - title + properties line + path line;
    * ``374..409 px`` - title + path line (the properties line is dropped);
    * ``< 374 px``   - title only, beside the fixed thumbnail, status, badge and "...".

    The shipped card's row is 428 px wide with its scrollbar reserved and 444 without it, so the normal case is the
    widest one; 410 px is the first width that keeps the properties line and 374 px the first that keeps the path.

    AIR (measured 2026-12-02): every gap between two neighbouring region
    rects is at least `metrics.region_gap` (the title/properties steps are `metrics.gap`, the fixed block's are
    `status_gap`/`badge_gap`, both >= it), the row's two edges keep `metrics.inset` (>= `region_gap`), and the three
    fixed controls plus the folder glyph are inset vertically by `metrics.pad` so their plates do not touch the row's
    top and bottom. The thumbnail is the exception: it keeps its own `thumb_w`x`thumb_h` crop.

    Every rect is CLAMPED to the row's box. A row narrower than its fixed block used to place the badge (and the
    "..." past it) at x beyond the row's own width - one more badge-shaped region off the plate; now no region can
    leave the cell, whatever width a splitter drag asks for.
    """
    width = max(0, int(width))
    height = max(0, int(height))
    empty = QRectF()
    if width <= 0 or height <= 0:
        return QueueRowColumns(empty, empty, empty, empty, empty, empty, empty, empty, False, False)

    def clamp(rect: QRectF) -> QRectF:
        """The rect inside the row's box - a region never paints (or hit-tests) outside its own cell."""
        x = min(max(0.0, rect.x()), float(width))
        y = min(max(0.0, rect.y()), float(height))
        return QRectF(x, y, max(0.0, min(rect.width(), width - x)),
                      max(0.0, min(rect.height(), height - y)))

    inset, gap, pad = metrics.inset, metrics.gap, metrics.pad
    thumb_y = max(0, (height - metrics.thumb_h) // 2)
    thumb = QRectF(inset, thumb_y, min(metrics.thumb_w, width), min(metrics.thumb_h, height))

    band = max(0, height - 2 * pad)
    # The badge and the menu are the fixed right block. The STATUS column left of the badge is flexible: with
    # shares its left edge is the `b` boundary, so dragging `b` left widens it instead of leaving dead air before
    # a fixed-width status whose text then elides ("Canceled" did not fit its 46px). Its floor is the shipped
    # `status_w`, which is also where it sits with no shares - the default stays byte-identical.
    status_min = metrics.status_w
    badge_x = max(0, width - inset - metrics.menu_w - metrics.badge_gap - metrics.badge_w)
    badge = QRectF(badge_x, max(0, (height - metrics.badge_h) // 2), metrics.badge_w, metrics.badge_h)
    menu_x = badge_x + metrics.badge_w + metrics.badge_gap
    menu = QRectF(menu_x, pad, metrics.menu_w, band)
    status_x_default = badge_x - metrics.status_gap - status_min
    status = QRectF(status_x_default, pad, status_min, band)

    left = inset + metrics.thumb_w + gap
    middle = max(0, status_x_default - gap - left)
    title = QRectF(left, 0, middle, height)
    props = empty
    path_icon = empty
    path = empty
    properties = False
    source = False

    # The title takes its share of the middle (its floor when that share is smaller); the properties column gets the
    # rest, and is worth a column at all only when the rest can paint a path.
    if share_a is None and share_b is None:
        # THE shipped arithmetic. Kept intact on purpose: no saved shares must be byte-identical, not merely similar.
        title_w = max(metrics.title_min, int(round(metrics.title_share * middle)))
        column_w = middle - gap - title_w
    else:
        # The two boundaries as fractions of the ROW's width. The badge stays put, so `b` (the properties column's
        # right edge and the status column's left edge, minus its air) can never pass the status floor:
        # `status_x_default - gap`; `a` keeps a `gap` of air before it.
        default_title_w = max(metrics.title_min, int(round(metrics.title_share * middle)))
        limit = max(0, status_x_default - gap)

        def boundary(value: float | None, fallback: float) -> float:
            if value is None:
                return float(fallback)
            try:
                fraction = float(value)
            except (TypeError, ValueError):
                return float(fallback)
            if not 0.0 <= fraction <= 1.0:
                return float(fallback)
            return fraction * width

        a_x = boundary(share_a, left + default_title_w)
        b_x = boundary(share_b, limit)
        # Clamp a into the flexible span (title keeps its floor), then b after it - with the properties column's
        # VISIBLE minimum between the two splitters: dragged toward each other they stop `props_min` short
        # instead of swallowing the column between them (the grab points merged into one and the column vanished
        # under the drag, props line and caption first). `props_min` is the smallest width the properties LINE
        # is painted at all (the drop rules below); `path_min` would keep the path while the line and its
        # caption disappear - a half-vanished column (measured 2026-12-13). A row too narrow for every floor
        # keeps the drop rules.
        span_min = gap + metrics.props_min
        a_min = left + metrics.title_min
        a_hi = limit - span_min
        a_x = min(max(a_x, a_min), a_hi if a_hi >= a_min else limit)
        b_x = (min(max(b_x, a_x + span_min), limit) if limit >= a_x + span_min
               else min(max(b_x, a_x + gap), limit))
        if b_x - a_x < gap:  # a > b, or both pinned at the limit - keep the order and the air
            a_x = max(a_min, b_x - gap)
        title_w = min(max(metrics.title_min, int(round(a_x - left))), middle)
        column_w = int(round(b_x)) - left - title_w - gap
    # The status column starts at the `b` boundary (plus its air) and runs to the badge; with no shares that is
    # the shipped fixed cell. A dropped properties column leaves the title the whole span up to the status air.
    status_x = status_x_default if share_a is None and share_b is None else int(round(b_x)) + gap
    status = QRectF(status_x, pad, max(0, badge_x - metrics.status_gap - status_x), band)
    middle = max(0, status_x - gap - left)
    title = QRectF(left, 0, middle, height)
    if column_w >= metrics.path_min:
        title = QRectF(left, 0, max(0, title_w), height)
        column_x = left + title.width() + gap
        half = height / 2.0
        props = QRectF(column_x, 0, column_w, half)
        properties = column_w >= metrics.props_min
        if not properties:
            props = empty
        # the folder glyph keeps its centre but gets the row's vertical air, like the fixed controls
        glyph_h = max(1.0, min(float(metrics.path_icon), half - 2 * pad))
        path_icon = QRectF(column_x, half + (half - glyph_h) / 2.0, metrics.path_icon, glyph_h)
        path = QRectF(column_x + metrics.path_icon + metrics.path_gap, half,
                      max(0, column_w - metrics.path_icon - metrics.path_gap), half)
        source = True

    return QueueRowColumns(thumb=clamp(thumb), title=clamp(title), props=clamp(props),
                           path_icon=clamp(path_icon), path=clamp(path), status=clamp(status),
                           badge=clamp(badge), menu=clamp(menu), properties=properties, source=source)


# =====================================================================================================================
# the row's text: every string a row paints, derived from the job (and its state) - no widget, no queue
# =====================================================================================================================


@dataclass(frozen=True)
class QueueRowText:
    """What one row says. Immutable on purpose: a refresh compares two of these and restates only what moved."""

    title: str = ""
    meta: str = ""
    #: The pipeline with every stage's model file - what the tooltip states, and what the row paints when it fits.
    props: str = ""
    #: The same pipeline without the model files: what the row paints when the full line does not fit its column.
    props_short: str = ""
    #: Accent hex per stage in `props` order (the HTML properties cell colours each leading dot with these).
    props_accents: tuple[str, ...] = ()
    path: str = ""
    status_top: str = ""
    status_bottom: str = ""
    percent: str = ""
    # The tooltip is compared by the row's own `set_row_text` (it only calls QWidget.setToolTip), never by
    # `QueueRowText` equality: a language switch that changes only the hover line does not rebuild a row.
    tooltip: str = dataclasses.field(default="", compare=False)
    #: Per-REGION tooltip facts: `(region_id, text)` pairs, the second line of the title block addressed as
    #: `QUEUE_REGION_META`. A region that is not in the map states the row's own `tooltip` (the job's state line),
    #: which is what the whole cell showed before the user asked each region to state its own fact.
    region_tooltips: tuple[tuple[str, str], ...] = ()
    selected: bool = False
    key: str = ""


def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _number(value: Any) -> str:
    """`24`, `23.976` - a rate as short as it is, never `24.000` and never `24.0` twice."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    text = f"{number:.3f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-") else ""


def _estimate(seconds: float) -> str:
    """An ETA as short as the unit allows, capped at two digits of hours (`12h34m`) - the status column's budget."""
    seconds = max(1.0, float(seconds))
    if seconds < 60:
        return f"{int(round(seconds))}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{rest}s" if rest else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def queue_row_title(job: Any, untitled: str | None = None) -> str:
    """The job's name without its folder and extension - "Untitled" when the job carries no name at all."""
    path = str(getattr(job, "inputFile", "") or "")
    stem = os.path.splitext(os.path.basename(path.replace("\\", "/")))[0].strip()
    if stem:
        return stem
    return _english_translate(QUEUE_UNTITLED) if untitled is None else untitled


def queue_row_meta(job: Any) -> str:
    """`1944 × 2160px, 60 FPS` - only the parts the job actually states (a placeholder job states few)."""
    width = _as_int(getattr(job, "videoWidth", 0))
    height = _as_int(getattr(job, "videoHeight", 0))
    rate = _number(getattr(job, "videoFps", 0))
    parts = []
    if width > 0 and height > 0:
        parts.append(f"{width} × {height}px")
    if rate:
        parts.append(f"{rate} FPS")
    return ", ".join(parts)


def _line_height(font_px: int) -> int:
    """How tall one painted line of `font_px` is, so a two-row block can split a band by real line heights."""
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        return max(1, int(QFontMetrics(ui_font(pixel_size=font_px)).lineSpacing()))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return max(1, font_px + 2)


def _meta_lines(text: str, width: int, font_px: int = QUEUE_META_FONT_PX) -> list[str]:
    """`text` on the fewest lines that fit `width`, up to `QUEUE_META_MAX_LINES`; it stays ONE line otherwise.

    A short column used to elide `1440 × 1080px, 23.976...` while the row has height for two lines ((measured 2026-12-02),
    crop 3). The rule is: one line when it fits, two when the words break into two lines that both fit, and a single
    line (which the row then elides) when even two would not - never three lines in a 44 px cell. A `, ` boundary is
    preferred over a word break, so the "1440 × 1080px," / "23.976 FPS" pair stays two whole facts.
    """
    text = str(text or "")
    width = max(0, int(width))
    if not text:
        return []
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        metrics = QFontMetrics(ui_font(pixel_size=font_px))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return [text]
    if width <= 0 or metrics.horizontalAdvance(text) <= width:
        return [text]
    # The line is a list of facts separated by ", " ("1440 × 1080px, 23.976 FPS"). Prefer that boundary over a word
    # break: it keeps a fact whole ("23.976 FPS") instead of orphaning its unit on a line of its own.
    facts = [part.strip() for part in text.split(",") if part.strip()]
    if len(facts) == 2:
        pair = [f"{facts[0]},", facts[1]]
        if all(metrics.horizontalAdvance(line) <= width for line in pair):
            return pair
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}".strip()
        if current and metrics.horizontalAdvance(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) > QUEUE_META_MAX_LINES or any(metrics.horizontalAdvance(line) > width
                                                for line in lines[:QUEUE_META_MAX_LINES]):
        return [text]
    return lines


def _tooltip_path(path: str) -> str:
    """The full path for a tooltip, trimmed only when it is genuinely huge - the row's own elision rule.

    The row's path line elides to its ~100 px column; the tooltip is not that column, so it states the path in full
    until it passes `QUEUE_TOOLTIP_PATH_PX` (design px, measured in the same meta face the row paints it in). Past
    that it elides with `Qt`'s own rule, exactly like the row's line does.
    """
    path = str(path or "")
    if not path:
        return ""
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        metrics = QFontMetrics(ui_font(pixel_size=QUEUE_META_FONT_PX))
        return metrics.elidedText(path, Qt.TextElideMode.ElideRight, QUEUE_TOOLTIP_PATH_PX)
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return path


def _row_file_name(path: str) -> str:
    """The file's own name (extension included) - the title region's tooltip fact."""
    return os.path.basename(str(path or "").replace("\\", "/"))


def _model_file_name(path: Any) -> str:
    """The model's file name (extension included), so a properties line names WHICH model will run."""
    return _row_file_name(str(path or ""))


def queue_row_region_tooltips(job: Any, *, text: "QueueRowText") -> tuple[tuple[str, str], ...]:
    """Each region's own fact, as `(region_id, text)` pairs - one tooltip per region, not one for the whole cell.

    (measured 2026-12-02)... На кнопке с разрешением -
    разрешение"*. The row used to answer the job's state line for every point of the cell (`queue_tooltip`), so the
    path showed a status and the resolution showed nothing. The map is: the name over the file's own name, the
    resolution over the resolution and rate, the path over the full path (the two ACTION captions - the glyph's "open
    the folder" and the "..."'s "queue menu" - are answered by the row itself, translated at display time, so this map
    stays a set of JOB facts and a language switch does not rewrite every row's text). A region missing from the map
    falls back to `QueueRowText.tooltip` (the row's own line).
    """
    facts: list[tuple[str, str]] = []
    source = str(getattr(job, "inputFile", "") or "")
    title = _row_file_name(source) or text.title
    if title:
        facts.append((QUEUE_REGION_TITLE, title))
    if text.meta:
        facts.append((QUEUE_REGION_META, text.meta))
    if text.props:
        # The tooltip always names the models, even when the row had to drop them to fit (`_props_rows`).
        facts.append((QUEUE_REGION_PROPS, text.props))
    if text.path:
        facts.append((QUEUE_REGION_PATH, _tooltip_path(text.path)))
    if text.percent:
        facts.append((QUEUE_REGION_BADGE, text.percent))
    return tuple(facts)


def queue_row_effective_scale(job: Any) -> int:
    """The upscale factor the job will actually RENDER at: its override when set, the model's native factor else.

    `overrideUpscaleScale` is what `render_command` hands the backend (`--override_upscale_scale`) and what the
    properties dialog states as the override; `modelScale` is the model's own factor, which for a custom entry is a
    tabled placeholder (4x) rather than what the user asked for. The row must print the job's decision, not the
    model's table value (measured 2026-12-02).
    """
    override = _as_int(getattr(job, "overrideUpscaleScale", 0))
    if override > 0:
        return override
    return max(1, _as_int(getattr(job, "modelScale", 1)) or 1)


def queue_row_stage_entries(job: Any, translate: Callable[[str], str] | None = None, *,
                            models: bool = True) -> list[tuple[str, str]]:
    """The row's pipeline as `(stage_key, word)` entries, in render order.

    The stage_key is the catalogue key (`Denoise`, `Upscale`, ...); the word carries the stage name, its factor and -
    when `models` - its model file. One builder for both forms, so the short line can never drift from the full one:
    the row paints the variant that fits and the tooltip always states the full one. `models=False` answers stage
    names and factors only. A model is named by its FILE, not by a table caption: two entries can share an
    "Upscale 4x" label and only the file says which one will run (defect 12, measured 2026-12-08) - and the row used
    to name the upscaler alone, so Denoise and Deblur ran unnamed while the pane said they were on (reported
    2026-12-11). The upscale factor is the job's EFFECTIVE one (`queue_row_effective_scale`).
    """
    tr = translate or _english_translate

    def named(stage: str, path: Any, extra: str = "") -> tuple[str, str]:
        word = f"{tr(_QUEUE_STAGE_LABEL_KEYS[stage])}{extra}"
        return stage, (f"{word} ({_model_file_name(path)})" if models and path else word)

    entries: list[tuple[str, str]] = []
    if getattr(job, "decompressModelFile", None):
        entries.append(named("Decompress", job.decompressModelFile))
    if getattr(job, "denoiseModelFile", None):
        entries.append(named("Denoise", job.denoiseModelFile))
    if getattr(job, "deblurModelFile", None):
        entries.append(named("Deblur", job.deblurModelFile))
    times = max(1, _as_int(getattr(job, "interpolateTimes", 1)) or 1)
    if getattr(job, "interpolateModelFile", None):
        entries.append(named("Interpolate", job.interpolateModelFile, f" {times}x"))
    if getattr(job, "upscaleModelFile", None):
        entries.append(named("Upscale", job.upscaleModelFile, f" {queue_row_effective_scale(job)}x"))
    return entries


def queue_row_stage_words(job: Any, translate: Callable[[str], str] | None = None, *,
                          models: bool = True) -> list[str]:
    """The row's pipeline as words (the text half of `queue_row_stage_entries`)."""
    return [word for _key, word in queue_row_stage_entries(job, translate, models=models)]


#: The properties line: each stage entry carries a coloured dot on its LEFT (the HTML cell wraps the dot
#: glyph in a span coloured from `QueueRowText.props_accents`), entries are separated by plain spaces - no arrows -
#: and the output container is set off by a middle dot.
QUEUE_PROPS_DOT = "\u25cf"
QUEUE_PROPS_ITEM_GAP = "  "
QUEUE_PROPS_CONTAINER_SEP = " \u00b7 "


def _properties_line(words: list[str], job: Any) -> str:
    suffix = os.path.splitext(str(getattr(job, "outputPath", "") or ""))[1].lstrip(".").upper()
    stages = QUEUE_PROPS_ITEM_GAP.join(f"{QUEUE_PROPS_DOT} {word}" for word in words)
    if suffix:
        return f"{stages}{QUEUE_PROPS_CONTAINER_SEP}{suffix}" if stages else suffix
    return stages


def queue_row_properties(job: Any, translate: Callable[[str], str] | None = None, *,
                         models: bool = True) -> str:
    """The pipeline the job will run plus its output container:
    `● Denoise (drunet_color.pth)  ● Upscale 2x (m.pth) · MKV`.

    `models=True` names every stage's model file, which is what the row paints when it fits and what its tooltip always
    states; `models=False` is the short form the row falls back to when the names do not fit the column - stage names,
    factors and the container, no model files (2026-12-11: the line elided a model mid-name instead).
    The container is the outcome file's own suffix, uppercased, and is simply absent when the output path has none.
    """
    return _properties_line(queue_row_stage_words(job, translate, models=models), job)

def queue_row_status(job: Any, state: Any, *, translate: Callable[[str], str] | None = None) -> tuple[str, str]:
    """`(time, word)` for the status column - the time the job states, and WHAT happened under it.

    Pending says `—` (nothing to estimate yet) and no word; a running row states its estimate over the measured rate;
    a terminal row states the time it ran over its state word - `Finished`, `Failed` or `Cancelled` - because a stopped
    row used to state a duration and nothing about what had happened (measured 2026-12-08). The words go through the
    row's `translate` callable, so a Russian row says them in Russian.

    The numbers come from the job's own `JobState` - its clock and the rate the PROCESSING CORE published into
    `state.fps`; below a second of elapsed time (or before any progress) the estimate is noise, so the row states the
    elapsed time instead of a fabricated ETA. Nothing here measures a rate: `job` is kept for the call surface both
    views share, not read for arithmetic.
    """
    tr = translate or _english_translate
    if state is None or getattr(state, "status", "pending") == "pending":
        return ("\u2014", "")
    elapsed = float(state.elapsed()) if hasattr(state, "elapsed") else 0.0
    status = getattr(state, "status", "pending")
    if status in ("done", "failed"):
        key = "ui.queue.rows.status_finished" if status == "done" else "ui.queue.rows.status_failed"
        return (short_duration(elapsed), tr(key))
    if status == "cancelled":
        # A stopped job stays in the queue (measured 2026-12-03) and can be put back: the column states the time it ran
        # and the word for what happened. A job stopped before it ever started has no time to state, so the word keeps
        # the only slot instead of a fabricated `0s`.
        word = tr("ui.queue.rows.status_cancelled")
        return (short_duration(elapsed), word) if elapsed > 0 else (word, "")
    progress = float(getattr(state, "progress", 0.0) or 0.0)
    if progress >= 1.0:
        # EVERY frame is produced and the backend is finalising: the row must not divide a frozen frame count by a
        # clock that keeps running (that is how the rate decayed for seconds after 100 % - (measured 2026-12-02)). The
        # honest statement is the elapsed time, exactly as a finished row states it.
        return (short_duration(elapsed), "")
    # The rate is the CORE's, never this module's arithmetic (defect 3, 2026-12-08): `JobState.fps` is written from
    # the render-status block where a frame is actually finished. The row used to divide `progress * frames / elapsed`
    # here, so one moment read 24.6 fps on the row and 24 on the card. No frame has arrived -> the core states 0, and
    # the row states no rate (a build's few seconds against the job's whole count read as "99.9fps").
    rate = task_rate(state)
    if elapsed < 1.0:
        return (short_duration(elapsed), fps_text(rate))
    if progress <= 0.0:
        return (short_duration(elapsed), "")
    return (_estimate(elapsed * (1.0 - progress) / max(progress, 1e-6)), fps_text(rate))


def queue_row_text(job: Any, *, untitled: str | None = None, translate: Callable[[str], str] | None = None,
                   selected: bool = False, tooltip: str | None = None,
                   tr: Callable[[str], str] | None = None,
                   trf: Callable[..., str] | None = None) -> QueueRowText:
    """One row's whole text, from the job and its own state.

    `tooltip` is the caller's state line when it has one (the card reads the tab's ONE tooltip provider); omitted, the
    row spells the state out itself through the injected `tr`/`trf` translators, which is what a card built without
    the glue has (English identity when none is given).
    """
    path = str(getattr(job, "inputFile", "") or "")
    state = getattr(job, "state", None)
    top, bottom = queue_row_status(job, state, translate=translate)
    percent = ""
    if state is not None and getattr(state, "status", "pending") not in ("pending", "cancelled"):
        # A cancelled job's bar is not a measurement of anything current: the chip is absent, like a pending row's.
        percent = f"{percentage(state)}%"
    entries = queue_row_stage_entries(job, translate)
    short_words = [word for _key, word in queue_row_stage_entries(job, translate, models=False)]
    accents = tuple(stage_accent(key) or "" for key, _word in entries)
    text = QueueRowText(
        title=queue_row_title(job, untitled),
        meta=queue_row_meta(job),
        props=_properties_line([word for _key, word in entries], job),
        props_short=_properties_line(short_words, job),
        props_accents=accents,
        path=path,
        status_top=top,
        status_bottom=bottom,
        percent=percent,
        tooltip=state_text(state, tr=tr, trf=trf) if tooltip is None else str(tooltip),
        selected=bool(selected),
        key=path,
    )
    return dataclasses.replace(text, region_tooltips=queue_row_region_tooltips(job, text=text))


# =====================================================================================================================
# the painter pair: the tab's rows (unchanged) and the handle on the model both views share
# =====================================================================================================================


def _reveal_folder(directory: str) -> None:
    """Open `directory` in the platform's file manager - the app's one opener, behind a replaceable hook."""
    from ...Util import open_folder

    open_folder(directory)


def _show_tooltip(widget: QWidget, global_pos, text: str) -> None:
    """Show ONE region's tooltip at `global_pos` (module function, so a test can replace the popup).

    Goes through the toolkit's `PathTooltip` bubble like every other tooltip in the app (same offset, same themed
    plate, same hide-on-move rule); native `QToolTip.showText` had its own OS offset and square look.
    """
    from sli_ui_toolkit.ui.widgets.atomic.tooltips import PathTooltip

    PathTooltip.get_instance().show_tooltip(global_pos, text)


@dataclass(frozen=True)
class QueueRowSource:
    """The glue's one handle on the queue: the model the painter paints, handed to the card as well.

    The card used to be a second `TextListWidget` fed by the SAME painter factory. Rows are toolkit Buttons now, so
    the card needs the model itself rather than a paint function - and re-reading the tab's painted text would be a
    second source of truth. `QueueRowPainter.source` carries exactly the queue the painter draws from, so
    `installQueueRows` (which already builds one painter and gives it to both views) wires both without a second
    entry point.
    """

    queue: Any

    def jobs(self) -> list[Any]:
        queue = self.queue
        if queue is None:
            return []
        try:
            return list(queue.getQueue())
        except Exception:  # pragma: no cover - a model double without the accessor
            return []

    def current_task_state(self):
        """The state the run card describes - the task in flight, else the one that finished last.

        The page's card is a READER of the queue's one task state (defect 3/10): it asks the model here instead of
        having the tick hand it a second, differently rounded set of numbers. ``None`` when the model cannot answer
        (a double, an empty queue), and the card then paints what the tick handed it.
        """
        queue = self.queue
        getter = getattr(queue, "current_task_state", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:  # pragma: no cover - a model double that raises
            return None

    def selected(self) -> set[int]:
        queue = self.queue
        if queue is None:
            return set()
        try:
            return {int(row) for row in queue.selectedRows()}
        except Exception:  # pragma: no cover
            return set()

    def row_path(self, row: int) -> str:
        """The file a row stands for, as the row itself names it (`inputFile`), or ``""``.

        One reader for the queued file, so the folder reveal and anything else that needs the path do not each grow
        their own idea of which attribute holds it.
        """
        jobs = self.jobs()
        try:
            index = int(row)
        except (TypeError, ValueError):
            return ""
        if not 0 <= index < len(jobs):
            return ""
        return str(getattr(jobs[index], "inputFile", "") or "")

    def open_folder(self, row: int) -> bool:
        """Reveal the row's own file in the file manager; answer whether a folder was opened.

        The folder glyph is the row's second sub-control. It opens the DIRECTORY of the queued file - the path the row
        prints under its properties - and it is a no-op when there is no path or the directory is gone (a queued file on
        a disconnected drive must not launch a file manager at a path that does not exist).

        The platform call is `_reveal_folder`, which defers to `Util.open_folder` - the app's one opener
        (`ProcessTab.openOutputFolderInExplorer` had its own copy of the same three-way branch). It is behind a module
        function because `Util` drags the runtime's optional imports (`requests`, `psutil`, `cpuinfo`, `distro`) and this
        module is imported by widget tests that stub only some of them: a test replaces `_reveal_folder`, the app calls
        the real one.
        """
        path = self.row_path(row)
        if not path:
            return False
        directory = os.path.dirname(path)
        if not directory or not os.path.isdir(directory):
            return False
        _reveal_folder(directory)
        return True

    def list_widget(self):
        queue = self.queue
        getter = getattr(queue, "list_widget", None)
        if callable(getter):
            try:
                widget = getter()
            except Exception:        # pragma: no cover - a queue double without a usable view
                widget = None
            if widget is not None:
                return widget
        return getattr(queue, "qlistwidget", None)

    def select(self, row: int, *, toggle: bool = False, modifiers=None) -> None:
        """Select `row` in the MODEL's own list, which is what every context-menu action reads.

        The list is a `RenderQueueTable`, whose `select()` takes the modifiers of the press that caused it (Ctrl
        toggles, Shift extends). A bare `QListWidget`-shaped double only has `setCurrentRow`, which is the same thing
        for a single click - so the fallback stays.

        `toggle` is a plain press on the row's OWN area in the compact card ((measured 2026-12-07)
        клик по выделенной карточке queue - убирал выделение"*): the row that is ALREADY the only selected one is
        cleared instead of re-selected. It is off by default on purpose - `open_menu` selects the row its menu acts on
        through this same call, and clearing there would remove the menu's own subject; the Render Queue tab never
        passes it either, because its extended selection keeps plain/Ctrl/Shift.

        `modifiers` are the press's own. They used to be DROPPED here, so a Shift press on the compact card reached the
        tab's list as a plain click and the range depended on whatever modifiers the tab's last press carried - "shift
        sometimes extends, sometimes collapses" (user's report, 2026-12-09).
        """
        try:
            index = int(row)
        except (TypeError, ValueError):
            return
        if toggle and self.selected() == {index}:
            self.clear_selection()
            return
        widget = self.list_widget()
        if widget is None:
            return
        selector = getattr(widget, "select", None)
        try:
            if callable(selector):
                try:
                    selector(index, modifiers=modifiers)
                except TypeError:      # a list double whose select() takes only the index
                    selector(index)
            else:
                widget.setCurrentRow(index)
        except Exception:  # pragma: no cover - a list double without selection
            pass

    def move_rows(self, rows, target: int) -> bool:
        """Move a dragged block to the slot the line showed; `False` when the model refuses (a locked queue).

        The model owns the order, so the gesture goes through it exactly like the menu's Move Up/Down does - the view
        never reorders its own names.
        """
        queue = self.queue
        mover = getattr(queue, "move_rows_to", None)
        if not callable(mover):
            return False
        try:
            return bool(mover(rows, int(target)))
        except Exception:  # pragma: no cover - a model double without the call
            return False

    def clear_selection(self) -> None:
        """Clear the MODEL's selection AND its cursor: nothing stays "current" for the pane to follow.

        `setCurrentRow(-1)` is the list's own "nothing is current": it empties the selection and announces
        `currentRowChanged(-1)`, which `QueuePane.on_row_changed` reads as "no row" (it keeps the picture instead of
        seeking a row that is no longer selected). `clearSelection()` alone would leave the model's `_current` on the
        row that was just cleared - the stale cursor this call exists to avoid. A list double without `setCurrentRow`
        falls back to `clearSelection()`, the most such a double can answer.
        """
        widget = self.list_widget()
        if widget is None:
            return
        mover = getattr(widget, "setCurrentRow", None)
        try:
            if callable(mover):
                mover(-1)
                return
            clearer = getattr(widget, "clearSelection", None)
            if callable(clearer):
                clearer()
        except Exception:  # pragma: no cover - a list double without selection
            pass

    def set_selected(self, rows) -> None:
        """Set the MODEL's selection to exactly `rows` - the marquee band's commit path for a bound card.

        A click goes through `select` above, but a band drag computes a SET, and on the card the selection
        lives in the model (the tab's list), not in the card's local `_selected`: without this the band
        selected rows nowhere the plates or the preview could see (2026-12-13). `setSelectedRows` is the
        list's own API; a double without it falls back to clearing + `select`ing the first row.
        """
        widget = self.list_widget()
        if widget is None:
            return
        wanted = sorted({int(row) for row in rows})
        setter = getattr(widget, "setSelectedRows", None)
        try:
            if callable(setter):
                setter(wanted)
            elif wanted:
                self.select(wanted[0])
        except Exception:  # pragma: no cover - a list double without selection
            pass

    def open_menu(self, row: int, anchor: QWidget, point=None) -> None:
        """Ask the tab's list for its context menu AT this row: one menu implementation, not a second one.

        The card does not know the queue menu (that is `ProcessTab.installQueueMenu`'s); it selects the row and emits
        the list's own `customContextMenuRequested` at the point the list would have reported, so the existing handler
        builds the existing menu at the same screen position - and every entry applies to the row the card picked.

        `point` is the press, in the ANCHOR's own coordinates. It matters: the menu opens from this point, so an anchor
        that says "the row's centre" opened the menu from the middle of the 500 px column - inside it, never over the
        preview (measured live 2026-12-02: a click on the row's "..." at global 572,136 emitted 356,135, and the menu
        landed at 358,137). The row passes the pressed REGION's centre; a caller with no point (a synthetic open) keeps
        the row's centre, which is the answer it always had.
        """
        # Opening the menu changes NOTHING about the model: no selection, no current row. The menu is addressed to
        # THIS row through the host-written `_last_queue_menu_row` below; the host's actions read that subject, while
        # the selection/current-row stay exactly where the person left them (the preview still follows the cursor).
        widget = self.list_widget()
        if widget is None:
            return
        try:
            # The HOST needs to know WHICH row's "..." asked: a second press on the same one must close the menu it
            # opened, not open a second one (measured 2026-12-04).
            widget._last_queue_menu_row = int(row)
            # AND WHICH WIDGET asked. The emit happens on the MODEL's list even when the press landed on the compact
            # card's row (`self.list_widget()` is the model's list for both hosts), so the row index alone names the
            # TAB's row - and the press guard then looked for the press inside a rect the user never touched: a second
            # click on the CARD's "..." could not close its menu (measured 2026-12-07). The anchor is the row that
            # asked; the sibling app keys its context menu by source widget for the same reason.
            widget._last_queue_menu_anchor = anchor
        except Exception:  # pragma: no cover - a list double without attribute writes
            pass
        try:
            if point is None:
                point = anchor.rect().center()
            global_point = anchor.mapToGlobal(QPoint(int(point.x()), int(point.y())))
            widget.customContextMenuRequested.emit(widget.mapFromGlobal(global_point))
        except Exception:  # pragma: no cover - a list double without the signal
            pass
        # The asking host's plates read the model, and this sync arrives without currentRowChanged (the
        # signal a mirrored card rides for foreign restates) - restate the asking table itself, as the
        # band commit does, or its row keeps painting the pre-menu selection.
        owner = getattr(anchor, "_key_owner", None)
        body = getattr(owner, "_body", None) if owner is not None and owner is not widget else None
        if body is not None:
            try:
                body.restate()
            except Exception:  # pragma: no cover - a host double without a body
                pass


class QueueRowPainter:
    """The tab's row painter (a `TextListWidget` callback) that also carries the model it paints.

    Called exactly like the plain function it replaced - `paint(painter, index, rect, metrics, text, selected,
    hovered)` - so the list's contract does not move; `source` is the extra the card binds to.
    """

    def __init__(self, queue: Any):
        self.source = QueueRowSource(queue)

    def __call__(self, painter, index: int, rect: QRectF, metrics, text: str, selected: bool,
                 hovered: bool) -> None:
        from sli_ui_toolkit.theme import ThemeManager

        manager = ThemeManager.get_instance()

        def token(name: str, fallback: str) -> QColor:
            try:
                colour = QColor(manager.get_color(name))
            except Exception:
                colour = QColor()
            return colour if colour.isValid() else QColor(fallback)

        jobs = self.source.jobs()
        state = getattr(jobs[index], "state", None) if 0 <= index < len(jobs) else None
        text_colour = token("dialog.text", "#ffffff")
        painter.setPen(text_colour)

        trailing = ""
        if state is not None and state.status in ("rendering", "done", "failed"):
            trailing = f"{percentage(state)}%"
        trailing_width = 0
        if trailing:
            trailing_width = metrics.horizontalAdvance(trailing) + 8
            painter.drawText(
                QRectF(rect.x() + rect.width() - trailing_width, rect.y(), trailing_width, rect.height()),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                trailing,
            )
        bar_room = max(0.0, rect.width() - trailing_width)
        painter.drawText(
            QRectF(rect.x(), rect.y(), bar_room, rect.height()),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, int(bar_room)),
        )

        if state is None or state.status == "pending":
            return
        fraction = 1.0 if state.status == "done" else max(0.0, min(1.0, float(state.progress or 0.0)))
        thickness = 2
        track = QRectF(rect.x(), rect.y() + rect.height() - thickness, rect.width(), thickness)
        painter.fillRect(track, token("input.border.thin", "#2d3138"))
        if fraction > 0.0:
            accent = token("accent", "#0078d4")
            if state.status == "failed":
                accent = token("BrightText", "#ff0000")
            painter.fillRect(QRectF(track.x(), track.y(), track.width() * fraction, thickness), accent)


def queue_row_painter(queue) -> QueueRowPainter:
    """The tab's row painter, and (through `source`) the model handle the compact card binds to.

    `TextListWidget` row painters stay QUIET widgets painting from the model on `update()`, which is why the tab keeps
    this one: it is called from the render thread too, and a painter that only reads the model is safe there.
    """
    return QueueRowPainter(queue)


def queue_tooltip(queue, *, tr: Callable[[str], str] | None = None,
                  trf: Callable[..., str] | None = None):
    """A `TextListWidget` tooltip provider: the job's state line for the row under the cursor.

    The provider resolves the catalogue on every call: with no explicit translator it uses the app's i18n seam in the
    language currently in force, so an en -> ru -> en switch changes and restores the row's hover line.
    """

    def tip(index: int) -> str:
        jobs = queue.getQueue()
        if not 0 <= int(index) < len(jobs):
            return ""
        translate = tr
        translate_template = trf
        if translate is None or translate_template is None:
            from ..text import i18n

            if translate is None:
                translate = i18n.translate
            if translate_template is None:
                translate_template = i18n.trf
        return state_text(getattr(jobs[int(index)], "state", None), tr=translate, trf=translate_template)

    return tip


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


def _thumb_pixmap(metrics: "QueueRowMetrics", colors: "QueueRowColors", frame: Any = None):
    """The row's thumbnail: the decoded frame when there is one, else a plate the SIZE OF THE REGION.

    The mockup draws a 64 px rounded crop of the frame, and the user (2026-12-02) wants the REAL middle frame of the
    row's own input file, not a placeholder: *"нужно убрать заглушки на ячейках очереди и ставить реальное превью-кадр
    из например середины оригинального видео"*. `frame` is that decode (a `QImage`/`QPixmap` from the injected
    provider); the region paints it with `image_fill="cover"`, so the 64x36 crop stays exact. While there is none - a
    job whose frame has not arrived yet, or whose path is gone - the same-size plate with the film glyph is painted
    instead, which is what makes a row read as a row at a glance.
    """
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QPainter, QPixmap

    if frame is not None:
        return frame
    width = max(1, int(metrics.thumb_w))
    height = max(1, int(metrics.thumb_h))
    from PySide6.QtGui import QPen

    pixmap = QPixmap(width, height)
    plate = colors.thumb_bg if isinstance(colors.thumb_bg, QColor) else QColor(0, 0, 0, 0)
    pixmap.fill(plate)
    icon = themed_icon(QUEUE_THUMB_ICON)
    size = max(1, int(round(height * 0.8)))
    glyph = icon.pixmap(size, size)
    painter = QPainter(pixmap)
    try:
        # The plate's token is close to the card's own surface (both are dark), so on its own the 64x36 area was
        # invisible and the row read as a floating glyph (measured live 2026-12-02). The outline states the tile; the
        # radius matches the region's corner_radii so the border and the clip agree.
        edge = QColor(colors.muted) if isinstance(colors.muted, QColor) else QColor(120, 120, 120)
        edge.setAlpha(90)
        painter.setPen(QPen(edge, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(0.5, 0.5, width - 1, height - 1),
                                QUEUE_THUMB_RADIUS_PX, QUEUE_THUMB_RADIUS_PX)
        painter.setOpacity(0.6)
        target = QRectF((width - size) / 2.0, (height - size) / 2.0, size, size)
        painter.drawPixmap(target, glyph, QRectF(glyph.rect()))
    finally:
        painter.end()
    return pixmap


def _row(region_id: str, metrics: QueueRowMetrics,
         split: tuple[float | None, float | None] = (None, None)) -> Callable[[QRectF], QRectF]:
    """The `rect_fn` that puts `region_id` where `queue_row_columns()` says, for the row's CURRENT size.

    `split` is the table's `(a, b)` share pair; the default `(None, None)` is the shipped arithmetic.
    """

    def rect_fn(rect: QRectF) -> QRectF:
        return queue_row_columns(int(rect.width()), int(rect.height()), metrics, split[0], split[1]).rect(region_id)

    return rect_fn


def _full_row(rect: QRectF) -> QRectF:
    """The plate's rect: the row's WHOLE box, not a column - one background for the cell."""
    return QRectF(rect)


def _title_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors,
                width: int = 0) -> list[ButtonRow]:
    """The job's name over its resolution line - the row's identity, and the only column that takes what is left.

    The resolution line is `_meta_lines`' decision: ONE row when the text fits the column, TWO when the words break
    into two lines that both fit (the card's ~110 px title column is where `1440 × 1080px, 23.976 FPS` needs two), and
    a single elided row when even two would not. `ratio` is each line's share of the band, measured from the faces the
    rows paint in - not 0.5/0.5, which clipped a 17 px name into a 22 px half and pushed the 10 px line down.
    """
    lines = _meta_lines(text.meta, width, metrics.meta_font) if text.meta else []
    title_h = _line_height(metrics.title_font)
    meta_h = _line_height(metrics.meta_font)
    total = title_h + len(lines) * meta_h
    title_ratio = (title_h / total) if total else 0.5
    meta_ratio = (meta_h / total) if total else 0.5
    rows = [ButtonRow(text=text.title, size=metrics.title_font, elide=True, ratio=title_ratio,
                      h_align=Qt.AlignmentFlag.AlignLeft, color=colors.label)]
    for line in lines:
        rows.append(ButtonRow(text=line, size=metrics.meta_font, elide=True, ratio=meta_ratio,
                              h_align=Qt.AlignmentFlag.AlignLeft, color=colors.muted))
    return rows


def _props_line_fits(text: str, width: int, font_px: int) -> bool:
    """Whether the pipeline line would be painted WHOLE at `width` (a `ButtonRow` elides with an ellipsis otherwise).

    The instrument is `_meta_lines`' - `QFontMetrics` of the toolkit's own font at the row's size - and it is measured
    against the column the row HAS, not a design minimum: the compact card's column is a third of the tab's.
    """
    width = int(width)
    if width <= 0 or not str(text or ""):
        return False
    try:
        from PySide6.QtGui import QFontMetrics
        from sli_ui_toolkit.managers import ui_font

        metrics = QFontMetrics(ui_font(pixel_size=font_px))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return True
    # 2 px of slack: the button's own content is inset, and a line that only fits by a hair would still elide.
    return metrics.horizontalAdvance(str(text)) <= max(0, width - 2)


def _split_top_level(text: str, separator: str) -> list[str]:
    """Split `text` on `separator` outside parentheses (a model file can contain ` (1) `-style parentheses)."""
    parts: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, index):
            parts.append(text[start:index])
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(text[start:])
    return parts


def _rfind_top_level(text: str, separator: str) -> int:
    """Index of the last `separator` outside parentheses, or -1."""
    depth = 0
    found = -1
    index = 0
    while index < len(text):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, index):
            found = index
            index += len(separator)
            continue
        index += 1
    return found


def _props_parts(full: str) -> tuple[list[tuple[str, str | None]], str | None]:
    """Split `● Stage (model)  ● Stage (model) · MKV` into `([(head, model|None), ...], container|None)`.

    Stages are separated by the dot marker (`QUEUE_PROPS_DOT`) outside parentheses, so a model file named like
    `2x-Custom-Anime(1).pth` stays one segment. The container after the last middle dot is fixed text. A bare stage
    or the container has `model=None`.
    """
    text = str(full or "")
    container = None
    cut = _rfind_top_level(text, QUEUE_PROPS_CONTAINER_SEP)
    if cut >= 0:
        container = text[cut + len(QUEUE_PROPS_CONTAINER_SEP):].strip() or None
        text = text[:cut]
    parsed: list[tuple[str, str | None]] = []
    for segment in _split_top_level(text, QUEUE_PROPS_DOT):
        segment = segment.strip()
        if not segment:
            continue
        open_at = segment.find(" (")
        if open_at > 0 and segment.endswith(")"):
            parsed.append((segment[:open_at], segment[open_at + 2:-1]))
        else:
            parsed.append((segment, None))
    return parsed, container


def _props_join(stage_parts: list[str], container: str | None) -> str:
    """Reassemble a properties line with the dot grammar (dot left of every stage, `·` before the container)."""
    stages = QUEUE_PROPS_ITEM_GAP.join(
        f"{QUEUE_PROPS_DOT} {part}" for part in stage_parts if part
    )
    if container:
        return f"{stages}{QUEUE_PROPS_CONTAINER_SEP}{container}" if stages else container
    return stages


def _strip_model_extensions(full: str) -> str:
    """`full` with each model file's extension cut (`2x-AniScale.pth` -> `2x-AniScale`), stages untouched."""
    stages, container = _props_parts(full)
    parts = [f"{head} ({os.path.splitext(name)[0]})" if name is not None else head
             for head, name in stages]
    return _props_join(parts, container)


def _fit_props_line(full: str, width: int, font_px: int) -> str | None:
    """`full` with the model names elided greedily, left to right, into the width the stage words leave.

    The user asked for the names to be cut with an ellipsis instead of
    deleted wholesale (2026-12-13): when one model did not fit, BOTH model
    names used to vanish into the short form. Every stage keeps its name
    (factor included) and the container. The width is spent in order: a
    model that fits whole keeps its full name untouched, only the one the
    budget runs out on is elided (`● Deblur (nafnet_gopro1x)  ● Upscale 2x
    (2x-AniS…) · MKV`), and stages after it lose their model (not even the
    ellipsis fits) while keeping their stage word. `None` when the stage
    words alone do not fit - the caller falls back to the short form then.
    """
    width = int(width)
    if width <= 0 or not str(full or ""):
        return None
    try:
        from PySide6.QtGui import QFontMetrics

        from sli_ui_toolkit.managers import ui_font

        fm = QFontMetrics(ui_font(pixel_size=font_px))
    except Exception:  # pragma: no cover - no Qt font under a stubbed toolkit
        return None

    available = max(0, width - 2)  # the same 2px slack as `_props_line_fits`
    # The painted line drops the model files' extension (`2x-AniScale.pth` -> `2x-AniScale`): the tooltip keeps
    # the full file name, the cell does not spend its width on `.pth` (2026-12-13).
    stages, container = _props_parts(full)
    if not any(name is not None for _head, name in stages):
        return full

    def assemble(shown: list[str | None]) -> str:
        parts = [f"{head} ({name})" if name is not None else head
                 for (head, _model), name in zip(stages, shown)]
        return _props_join(parts, container)

    ellipsis_w = fm.horizontalAdvance("…")
    # The fixed cost keeps each model's parentheses too (`Head ()`); budgeting only the bare words made the greedy
    # pass overshoot and return None for every width between the short form and the full line.
    fixed = _props_join([f"{head} ()" if model is not None else head for head, model in stages], container)
    budget = available - fm.horizontalAdvance(fixed)
    if budget < ellipsis_w:
        return None

    # Greedy left to right (2026-12-13): a model that fits whole keeps its full name; only the one the
    # remaining budget runs out on is elided, and stages after it lose their model entirely.
    shown: list[str | None] = []
    remaining = budget
    for _head, name in stages:
        if name is None:
            shown.append(None)
            continue
        clean = os.path.splitext(name)[0]
        advance = fm.horizontalAdvance(clean)
        if advance <= remaining:
            shown.append(clean)
            remaining -= advance
        elif remaining >= ellipsis_w:
            # Do not paint a bare `(…)` when only the ellipsis fits: drop the model file instead, keeping the stage
            # word clean (the tooltip still states the whole line).
            elided = fm.elidedText(clean, Qt.TextElideMode.ElideRight, remaining)
            if elided and elided != "…":
                shown.append(elided)
            else:
                shown.append(None)
            remaining = 0
        else:
            shown.append(None)

    fitted = assemble(shown)
    return fitted if fm.horizontalAdvance(fitted) <= available else None


def _props_html(line: str, accents: tuple[str, ...]) -> str | None:
    """Inline HTML for the stage-marked properties line: each `●` becomes an accent-coloured span."""
    if QUEUE_PROPS_DOT not in line or not accents:
        return None
    parts = line.split(QUEUE_PROPS_DOT)
    out = [_html.escape(parts[0])]
    for index, part in enumerate(parts[1:]):
        accent = accents[index] if index < len(accents) else ""
        if accent:
            out.append(f'<span style="color:{accent}">{QUEUE_PROPS_DOT}</span>')
        else:
            out.append(QUEUE_PROPS_DOT)
        out.append(_html.escape(part))
    return "".join(out)


def _props_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors,
                width: int | None = None) -> list[ButtonRow]:
    """The pipeline line, over the path inside the properties column.

    When the full line does not fit the column, the model names are elided
    greedily left to right (`_fit_props_line`): every stage and the container
    stay, a model that fits whole keeps its full name, and only the one the
    width runs out on is cut with an ellipsis - deleting every name because
    one did not fit was reported 2026-12-13. Only when
    even the stage words alone do not fit does the row fall back to the
    short form (stage names, factors, container; the model files stay in
    the region's tooltip, which always states the full line).
    """
    full = text.props
    if not full:
        return []
    # Painted without the model files' extensions (see `_fit_props_line`); the tooltip states `text.props` whole.
    line = _strip_model_extensions(full)
    if width is not None and not _props_line_fits(line, width, metrics.meta_font):
        fitted = _fit_props_line(full, width, metrics.meta_font)
        if fitted is not None:
            line = fitted
        elif text.props_short:
            line = text.props_short
    return [ButtonRow(text=line, html=_props_html(line, text.props_accents),
                      size=metrics.meta_font, elide=True, ratio=1.0,
                      h_align=Qt.AlignmentFlag.AlignLeft, color=colors.muted)]


def _path_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors) -> list[ButtonRow]:
    """The source path, under the folder glyph - elided right, as the mockup draws it ("D:/vIDEOS/...").

    `ratio=1.0` is what centres the text in the path band: the default 0.5 gave the single row the TOP HALF of a
    half-height region, so the text sat ~5 px above the folder glyph beside it (measured 2026-12-02).
    """
    if not text.path:
        return []
    return [ButtonRow(text=text.path, size=metrics.meta_font, elide=True, ratio=1.0,
                      h_align=Qt.AlignmentFlag.AlignLeft, color=colors.muted)]


def _status_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors) -> list[ButtonRow]:
    """The estimate over the rate, right-aligned in the status column - two short rows, one narrow column.

    Both rows elide like every other text line in the cell: the column is flexible (the `b` splitter is its left
    edge), but at its floor width - or on a narrow row, or in a language whose state word is long ("Cancelled",
    «Отменено») - a non-eliding row was hard-clipped mid-glyph at the region edge with no ellipsis to say so.
    """
    from ..theme.toolkit_boot import MONO_ROLE

    rows = [ButtonRow(text=text.status_top, size=metrics.status_font, elide=True,
                      h_align=Qt.AlignmentFlag.AlignRight, color=colors.label, family=MONO_ROLE)]
    if text.status_bottom:
        rows.append(ButtonRow(text=text.status_bottom, size=metrics.status_font, elide=True,
                              h_align=Qt.AlignmentFlag.AlignRight, color=colors.muted, family=MONO_ROLE))
    return rows


#: One screen of OVERSCAN around the visible rows: the rows just outside the viewport are built too, so a one-row
#: scroll builds nothing. Measured 2026-12-10: one row costs ~21 ms to build (16 Button children, the profile dominated
#: by `queue_row_columns` through `_row`'s `rect_fn`), and the table used to build EVERY row of the model in both hosts -
#: a folder add of 300 files therefore spent ~10 s of GUI time on rows nobody was looking at.
VISIBLE_RANGE_OVERSCAN_SCREENS = 0.5

#: Whether the list PAINTS its rows instead of compositing one widget per row, DEFAULT OFF.
#:
#: Measured 2026-12-10 (300 rows, 1200x700, offscreen): a scroll event cost ~22.4 ms, ~12-16 ms of it paint, and Button's
#: `paintEvent` ran 14.2 times per event - even when the scroll moved the window not at all. The cause is structural: the
#: rows are child widgets of a content widget as tall as the model, and `QScrollArea` scrolls by MOVING that widget, which
#: cannot be blitted, so the whole viewport repaints.
#:
#: The painted path keeps the same row widgets (so the look, the geometry and every text builder stay one answer) but
#: never shows them: they are renderers, and the VIEW paints them into one canvas pixmap that it blits on scroll, so an
#: event repaints one exposed strip. A host chooses it at construction (`QueueRowsView(painted=True)` /
#: `RenderQueueTable(painted=True)`); the shipped widget path is untouched while this is False.
#:
#: The hidden rows are not pointer/focus targets, so the view forwards the pointer, hover, per-region tooltips and the
#: keyboard walk to the row under the point (the rows stay the ONE gesture implementation; see `QueueRowsView`). It is
#: still off by default until the real-window drag and focus-ring look are proven live.
PAINTED_ROWS = False


def _badge_rows(text: QueueRowText, metrics: QueueRowMetrics, colors: QueueRowColors) -> list[ButtonRow]:
    """The percentage badge's own text - empty (and unpainted) when the job has nothing to report.

    `ratio=1.0` + `AlignHCenter`: the single row owns the whole square and is centred in it, both ways. With the
    default 0.5 the text was drawn into the top half of the plate, which is the "text is off-centre" in crop 1.
    """
    from ..theme.toolkit_boot import MONO_ROLE

    if not text.percent:
        return []
    return [ButtonRow(text=text.percent, size=metrics.badge_font, elide=True, ratio=1.0,
                      h_align=Qt.AlignmentFlag.AlignHCenter, color=colors.accent, family=MONO_ROLE)]


def _queue_row_key(row: "QueueRowButton", event) -> bool:
    """The row's key map. True means this function answered the key (accept OR ignore); False asks the base.

    One path for click and keyboard: the ROW is the leaf that holds focus after a click, so it is also the leaf that
    walks the rows. The table used to answer Up/Down/Escape itself, which made the click outcome (focus on a row) and
    the key outcome (a private cursor on the table) disagree. An edge arrow and Escape with no selection are
    explicitly IGNORED, so a nesting section above/below - or the page - can still receive them (NAVIGATION.md §1).
    """
    owner = getattr(row, "_key_owner", None)
    if owner is None:
        return False
    key = event.key()
    modifiers = event.modifiers()
    count = int(owner.count())
    if not count:
        return False
    index = int(row._index)

    if (modifiers & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_A:
        if owner.selectionMode() != "single":
            owner.selectAll()
            event.accept()
            return True
        return False
    if key == Qt.Key.Key_Escape:
        if owner.selectedRows():
            owner.clearSelection()
            event.accept()
        else:
            event.ignore()          # nothing to clear: this region has no answer, let the section leave it
        return True
    if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
        if not event.isAutoRepeat():
            # Activation is the click path, not a second selection mechanism: select THIS row, then announce the
            # activation a double click would announce. The toolkit button's own `clicked` is not wired to selection.
            owner.select(index)
            owner.row_activated.emit(index)
        event.accept()
        return True

    if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
        target = index + (-1 if key == Qt.Key.Key_Up else 1)
        if not 0 <= target < count:
            event.ignore()          # the first/last row yields to the section above/below
            return True
    elif key == Qt.Key.Key_Home:
        target = 0
    elif key == Qt.Key.Key_End:
        target = count - 1
    elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
        page = max(1, int(owner.visible_rows()))
        step = page if key == Qt.Key.Key_PageDown else -page
        target = index + step
    else:
        return False
    target = max(0, min(count - 1, target))
    owner.move_current(target, extend=bool(modifiers & Qt.KeyboardModifier.ShiftModifier))
    # Focus follows the key: the next arrow starts from the row that now carries the selection, which is what makes
    # a click (focus) and a keyboard walk (focus) the same path.
    next_row = owner.row_at(target)
    if next_row is not None:
        body = getattr(owner, "_body", None)
        if body is not None and callable(getattr(body, "is_painted", None)) and body.is_painted():
            # The painted path's rows are hidden renderers, so a hidden widget cannot hold keyboard focus; the view
            # owns the focus and tracks the active row for the next key.
            body.set_active_row(target)
        else:
            next_row.setFocus(Qt.FocusReason.OtherFocusReason)
    event.accept()
    return True


class QueueRowButton(Button):
    """ONE job as a toolkit `Button`: thumbnail, title block, properties column, status, badge, "...".

    Why a Button and not a painted row (measured 2026-12-02): the row is a control - it selects, it opens the queue's
    menu, its "..." and folder open things - and every part of it is a REGION of that one control. The geometry is
    `queue_row_columns()`; this class only states what each region paints, and re-states it when the text, the palette
    or the width moved.

    The row wears RVE's `bare` variant, not the toolkit's `ghost`: a ghost hover washes a plate over the whole control,
    content included. `QUEUE_REGION_PLATE` is the full-row plate BEHIND the content and it carries ONLY the selection
    colour. The pointer paints nothing on the cell ((measured 2026-12-02)
    отрисовывался"*): the two sub-controls - the folder glyph and the "..." - own a hover plate each instead, which is
    the only hover the row has. Each is its own region group, so pointing at the title or the status never lights them,
    and the group's HOVERED state on the rest of the row resolves to no background at all.
    """

    def __init__(self, parent: QWidget, *, index: int, metrics: QueueRowMetrics, text: QueueRowText,
                 colors: QueueRowColors, source: QueueRowSource | None,
                 split: tuple[float | None, float | None] = (None, None)):
        # The regions are built from the ARGUMENTS (not from `self`): the base constructor already asks the rect
        # functions for a rect, so nothing here may depend on state that only exists after it returns.
        # NOTE: `_col_split` (not `_split` - the toolkit Button owns that name for its SplitLayout).
        self._col_split = (split[0], split[1])
        regions = [
            # THE plate: the row's whole box, painted before every content region (`z_index=-1`) and the only region
            # that carries the selection colour. NO hover colour: the cell paints nothing under the pointer (owner,
            # 2026-12-02). It is also what a press in a GAP between regions hits, so a click anywhere in the cell
            # selects the row.
            ButtonRegion(id=QUEUE_REGION_PLATE, rect_fn=_full_row,
                         override_bg_color=colors.selected if text.selected else None,
                         hover_color=None,
                         corner_radii=(QUEUE_ROW_RADIUS_PX,) * 4, group=QUEUE_ROW_GROUP, z_index=-1,
                         # NO press wash: it is drawn over the GROUP's united rect, i.e. over the whole row and
                         # everything in it - the percentage chip included - and on fast clicks that read as a
                         # flicker of the chip's plate (measured 2026-12-03). The row selects on the press instead.
                         ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_THUMB, rect_fn=_row(QUEUE_REGION_THUMB, metrics, split),
                         # A PIXMAP, not a 16 px icon in the middle of a 64x36 box: the region is a thumbnail of that
                         # size (measured 2026-12-02), so the plate it paints must
                         # fill it. `_thumb_pixmap` composes the frame when the job has one and a same-size plate with
                         # the film glyph otherwise; `image_fill="cover"` keeps the crop exact at any factor.
                         pixmap=_thumb_pixmap(metrics, colors),
                         image_fill="cover",
                         override_bg_color=colors.thumb_bg, corner_radii=(QUEUE_THUMB_RADIUS_PX,) * 4,
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_TITLE, rect_fn=_row(QUEUE_REGION_TITLE, metrics, split),
                         rows=_title_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_PROPS, rect_fn=_row(QUEUE_REGION_PROPS, metrics, split),
                         rows=_props_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_PATH_ICON, rect_fn=_row(QUEUE_REGION_PATH_ICON, metrics, split),
                         # A paint-time handle: `set_row_colors` restates the row's QColors on a theme switch but does
                         # not rebuild every region, so an eager glyph here kept the old theme's ink (the same defect
                         # the bar had before `themed_lazy`). The toolkit resolves it per paint.
                         icon=themed_lazy(QUEUE_FOLDER_ICON), icon_size_px=QUEUE_PATH_ICON_PX,
                         # A pressable sub-control (reveal the file) WITH its own hover plate - one of the row's two
                         # (measured 2026-12-02). It is NOT in
                         # the row's group, so the pointer elsewhere on the cell cannot light it, and its radii keep
                         # the small rounded shape the press ripple had.
                         hover_color=colors.hover,
                         corner_radii=(QUEUE_ICON_PLATE_RADIUS_PX,) * 4,
                         group=None, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_PATH, rect_fn=_row(QUEUE_REGION_PATH, metrics, split),
                         rows=_path_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_STATUS, rect_fn=_row(QUEUE_REGION_STATUS, metrics, split),
                         rows=_status_rows(text, metrics, colors),
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_BADGE, rect_fn=_row(QUEUE_REGION_BADGE, metrics, split),
                         rows=_badge_rows(text, metrics, colors),
                         override_bg_color=colors.badge_bg if text.percent else None,
                         corner_radii=(QUEUE_BADGE_RADIUS_PX,) * 4,
                         group=QUEUE_ROW_GROUP, ripple=False, clip_content=True),
            ButtonRegion(id=QUEUE_REGION_MENU, rect_fn=_row(QUEUE_REGION_MENU, metrics, split),
                         icon=themed_lazy(QUEUE_MENU_ICON), icon_size_px=QUEUE_MENU_ICON_PX,
                         # A NORMAL button's plate at rest (measured 2026-12-03) - the "..." is a control, not a ghost
                         # glyph - and its own hover plate, in a group of its own so only a pointer ON it lights it.
                         override_bg_color=colors.menu_bg,
                         hover_color=colors.hover,
                         corner_radii=(QUEUE_ICON_PLATE_RADIUS_PX,) * 4,
                         group=None, clip_content=True),
        ]
        super().__init__(parent=parent, variant=BARE_VARIANT, size=(0, metrics.height), content_padding=0.0,
                         content_align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         corner_radius=QUEUE_ROW_RADIUS_PX, regions=regions)
        # A stable name per row: the control channel is point-free where it can be, and a live probe has to address
        # ONE row to read its hover/regions (`hover:queueRow0@x,y`, `probe:` over the inventory). Named after the
        # model position, never the title, so a restate keeps the same widget answerable.
        self.setObjectName(f"queueRow{int(index)}")
        self._metrics = metrics
        self._text = text
        self._colors = colors
        self._source = source
        self._index = int(index)
        #: The `(percent, plate)` the badge region was last stated with, so `_restate_badge` can skip a no-op and
        #: still catch a palette move at an unchanged percent.
        self._stated_badge: tuple[str, QColor | None] | None = (text.percent, colors.badge_bg if text.percent else None)
        #: The decoded middle frame the table handed over (None until the provider answers) - the thumbnail region
        #: paints it with `image_fill="cover"`, and the film-glyph plate stays while it is None.
        self._thumb_frame: Any = None
        #: The content key this row's file was last looked up under (`QueuePreviewCache.key`). The key is two `stat`
        #: calls, and a scroll asks every visible row for it on EVERY event: on a mounted folder those calls cost
        #: milliseconds, and the flick in the measured log spent 3 ms a pass in them alone (measured 2026-12-10). A
        #: rebound row stands for another file, so `rebind` drops this and the key is looked up once per binding.
        self._preview_key: Any = None
        #: Which of the two optional columns were painted last: a dropped column's rows are cleared, because Qt
        #: answers a zero-width elide with an ellipsis - a stray glyph in a column the row does not show.
        self._shown = (True, True)
        # `Ignored` horizontally: a title is long and the row must take the width the card gives it, never vote on it
        # (`test_general_settings_info` / `test_pipeline_pane_fit` both measure the column's minimum width).
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))
        self.setMinimumWidth(0)
        self.setFixedHeight(metrics.height)
        self.regionClicked.connect(self._on_region)
        self.setToolTip(text.tooltip)
        #: The table that owns the selection and the row widgets. Set by `RenderQueueTable._on_rows_rebuilt`; a row
        #: built alone has no owner and simply leaves keys to Qt, which is the honest answer for a detached leaf.
        self._key_owner = None
        self._restate(force=True)

    def set_key_owner(self, owner) -> None:
        """Hand the row the table it belongs to (the one place its Up/Down/Escape keys can be answered)."""
        self._key_owner = owner

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Walk the rows from the FOCUSED row; Up/Down at an edge and Escape with no selection leave."""
        if _queue_row_key(self, event):
            return
        super().keyPressEvent(event)

    # -- what the regions paint (module-level builders, so the pre-constructor build and a repaint agree) ---------

    def _rows_for(self, region_id: str):
        text, metrics, colors = self._text, self._metrics, self._colors
        return {
            QUEUE_REGION_PROPS: lambda: _props_rows(text, metrics, colors, self._props_column_width()),
            QUEUE_REGION_TITLE: lambda: _title_rows(text, metrics, colors, self._title_column_width()),
            QUEUE_REGION_PATH: lambda: _path_rows(text, metrics, colors),
            QUEUE_REGION_STATUS: lambda: _status_rows(text, metrics, colors),
            QUEUE_REGION_BADGE: lambda: _badge_rows(text, metrics, colors),
        }.get(region_id, list)()

    def region_rows(self, region_id: str) -> list[ButtonRow]:
        """The rows one region paints right now - the title block's meta lines included (a test/probe reads this)."""
        return list(self._rows_for(region_id))

    # -- state ------------------------------------------------------------------------------------

    def columns(self) -> QueueRowColumns:
        """The live column geometry of this row (what a test reads instead of re-deriving it)."""
        return queue_row_columns(self.width(), self.height(), self._metrics, self._col_split[0], self._col_split[1])

    def split(self) -> tuple[float | None, float | None]:
        """This row's `(a, b)` share pair - the table's choice, not a per-row one."""
        return self._col_split

    def set_split(self, a: float | None, b: float | None) -> None:
        """Restate the two boundaries: new `rect_fn`s on every column region, in ONE region pass.

        A drag moves the boundary on every mouse move, so this is the live row repaint - the header re-places its
        captions from the same shares, and neither can drift from the other.
        """
        split = (a, b)
        if split == self._col_split:
            return
        self._col_split = split
        ids = (QUEUE_REGION_THUMB, QUEUE_REGION_TITLE, QUEUE_REGION_PROPS, QUEUE_REGION_PATH_ICON,
               QUEUE_REGION_PATH, QUEUE_REGION_STATUS, QUEUE_REGION_BADGE, QUEUE_REGION_MENU)
        changes: dict[str, dict] = {region: {"rect_fn": _row(region, self._metrics, split)} for region in ids}
        # Merge FIELD-wise, not by region key: _restate's rows for TITLE/
        # PROPS/PATH used to overwrite the rect_fn just staged here, pinning
        # those regions to the shipped (None, None) geometry forever - the
        # folder glyph (not restated) followed the drag, the text columns
        # did not (measured 2026-12-13 on a live drag).
        for region_id, fields in self._restate_changes(force=True).items():
            changes.setdefault(region_id, {}).update(fields)
        self._replace_regions(changes)

    def _props_column_width(self) -> int:
        """The properties column's live width, or 0 before the row has one (then the full line is kept unmeasured)."""
        try:
            return max(0, int(self.columns().props.width()))
        except Exception:  # pragma: no cover - a row before its first layout
            return 0

    def _title_column_width(self) -> int:
        """The title column's live width: what `_meta_lines` measures the resolution line against."""
        try:
            return max(0, int(self.columns().title.width()))
        except Exception:  # pragma: no cover - a row before its first layout
            return 0

    def scrub_report(self) -> dict:
        """This row's own coordinates for a probe: where its "..." region actually is, and its size.

        `state:queueRow0` used to answer only size/global; a live check of the "..." needs the POINT the row itself
        would have hit-tested, because the trailing regions are computed from the row's width and a click a few pixels
        off lands on the title instead (measured 2026-12-04).
        """
        try:
            centre = self.region_rect(QUEUE_REGION_MENU).center()
            return {"index": int(self._index), "size": [self.width(), self.height()],
                    "menu": [round(float(centre.x())), round(float(centre.y()))]}
        except Exception:  # pragma: no cover - a row double without the region map
            return {"index": int(getattr(self, "_index", -1))}

    def row_text(self) -> QueueRowText:
        """The text this row currently paints ("Untitled" and the state line included, unelided)."""
        return self._text

    def thumbnail_frame(self):
        """The decoded middle frame this row paints, or None while the plate stands in for it."""
        return self._thumb_frame

    def set_thumbnail(self, frame) -> None:
        """Paint the decoded middle frame in the 64x36 region; None puts the film-glyph plate back."""
        if frame is self._thumb_frame:
            return
        self._thumb_frame = frame
        self.update_region(QUEUE_REGION_THUMB, pixmap=_thumb_pixmap(self._metrics, self._colors, frame))

    # -- the pool: one widget, many model rows ---------------------------------------------------------

    def rebind(self, *, index: int, text: QueueRowText, source: QueueRowSource | None = None,
               frame: Any = None) -> None:
        """Point a POOLED row at another model index: no new widget, no new regions.

        The row is a VIEW of the model, so nothing it shows belongs to it: the title block, the properties and path
        columns, the status, the badge and its plate, the tooltip and the selection wash are all restated from `text`,
        and the picture is the one the table hands over for the NEW row (`frame`, `None` for the placeholder). That
        last part is what makes recycling safe - a row that leaves the window and comes back as another file must not
        carry the previous file's frame into its thumbnail region.

        The two width-dependent caches are dropped rather than diffed: a recycled row's previous column widths say
        nothing about this row's, and a stale `_shown`/`_title_width` would keep a dropped column painting into an
        empty rect.
        """
        self._index = int(index)
        self.setObjectName(f"queueRow{self._index}")
        self._text = text
        self._source = source
        self._thumb_frame = frame
        self._preview_key = None
        self._shown = None
        self._title_width = None
        self._stated_badge = None
        self.setToolTip(text.tooltip)
        self._restate_all()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """A row's own paint, timed by the trace: the widget path repaints every row the scroll moves."""
        with queue_trace.span("paints"):
            super().paintEvent(event)

    def _restate_all(self) -> None:
        """State every region from `_text`/`_colors`/`_thumb_frame` - the one entry point a rebind uses.

        ONE reconcile, not twelve. `Button.update_region` rebuilds every region's geometry, paths and capabilities on
        each call, so restating the nine regions one by one cost nine full passes: a jump from one end of the queue to
        the other measured 0.53 ms per call and 114 ms of a 150 ms stall (measured 2026-12-10), of which the text
        shaping itself was 6 ms. The changes are collected here and handed over as one list, which is the same set of
        fields `set_regions` would have seen twelve times.
        """
        queue_trace.count("restates")
        colors = self._colors
        changes = {
            QUEUE_REGION_STATUS: {"rows": self._rows_for(QUEUE_REGION_STATUS)},
            QUEUE_REGION_THUMB: {"pixmap": _thumb_pixmap(self._metrics, colors, self._thumb_frame),
                                 "override_bg_color": colors.thumb_bg},
            # The row's plate owns ONLY the selection fill; the two sub-controls own the row's only hover plates (the
            # `ButtonRow.color` and `hover_color` are QColors taken once, not read from tokens at paint time).
            QUEUE_REGION_PLATE: {"override_bg_color": self._plate_override(bool(self._text.selected)),
                                 "hover_color": None},
            QUEUE_REGION_PATH_ICON: {"hover_color": colors.hover},
            QUEUE_REGION_MENU: {"override_bg_color": colors.menu_bg, "hover_color": colors.hover},
        }
        changes.update(self._badge_changes())
        # The width-driven regions (the title block and the two columns) come from the ONE derivation `_restate` uses,
        # with `force`: a recycled row's previous column widths say nothing about this row's.
        changes.update(self._restate_changes(force=True))
        with queue_trace.span("restate"):
            self._replace_regions(changes)


    def _plate_override(self, selected: bool) -> QColor | None:
        """The plate's base fill: the exact selection colour, or nothing at all."""
        return self._colors.selected if selected else None

    # -- the badge's plate: stated with its text, from ONE place ---------------------------------------

    def _badge_plate(self) -> QColor | None:
        """The badge's own plate colour - and None exactly while the row states no percentage.

        The plate and the text are one fact: `_badge_rows` is empty without a percent and the chip is not painted
        without one either, so a row that has nothing to report shows neither.
        """
        text = getattr(self, "_text", None)
        colors = getattr(self, "_colors", None)
        if text is None or colors is None or not text.percent:
            return None
        return colors.badge_bg

    def _restate_badge(self) -> None:
        """State the badge's text AND its plate together, whenever either could have moved.

        Why one writer ((measured 2026-12-02)
        целиком выделением"*): the plate used to be written in two places that each knew only half the fact - the
        constructor (`override_bg_color=colors.badge_bg if text.percent else None`) and the percent-CHANGE branch of
        `set_row_text`. A row built while its job was pending therefore carried `None`, and every later restate that
        did not change the percent string (a selection, a resize, a scale pass) left it at `None`. The text and the
        plate now come from this one call, so the chip appears the moment a percent exists - including the first
        restate after the row is built - and a percent that does not move does not drop it.
        """
        percent = getattr(getattr(self, "_text", None), "percent", "")
        plate = self._badge_plate()
        if getattr(self, "_stated_badge", None) == (percent, plate):
            return
        self._stated_badge = (percent, plate)
        self.update_region(QUEUE_REGION_BADGE, rows=self._rows_for(QUEUE_REGION_BADGE), override_bg_color=plate)

    def _badge_changes(self) -> dict:
        """`_restate_badge` as data, so a batch can carry the chip along with the rest of the row."""
        percent = getattr(getattr(self, "_text", None), "percent", "")
        plate = self._badge_plate()
        if getattr(self, "_stated_badge", None) == (percent, plate):
            return {}
        self._stated_badge = (percent, plate)
        return {QUEUE_REGION_BADGE: {"rows": self._rows_for(QUEUE_REGION_BADGE), "override_bg_color": plate}}

    # -- tooltips: one fact per region -----------------------------------------------------------------

    def tooltip_for_region(self, region_id: str | None) -> str:
        """What `region_id` states under the pointer: its own fact, or the row's line when it has none.

        The row carries ONE widget tooltip (`QueueRowText.tooltip`, the job's state line) and a map of per-region
        facts. The folder glyph says what it does and the "..." says what it opens - both translated HERE, at display
        time, so a language switch changes the tooltip without rewriting the row's text. The path states the full
        path, the resolution line states the resolution and rate, the name states the file's name.
        """
        from ..text import i18n

        if region_id == QUEUE_REGION_PATH_ICON:
            return i18n.tr("ui.queue.rows.tooltip_open_folder")
        if region_id == QUEUE_REGION_MENU:
            return i18n.tr("ui.queue.rows.tooltip_queue_menu")
        facts = dict(self._text.region_tooltips)
        if region_id in facts:
            return facts[region_id]
        return self._text.tooltip

    def _title_meta_boundary(self) -> float:
        """The y where the title block's name row ends and its resolution line begins, from the rows' own ratios."""
        rect = self.region_rect(QUEUE_REGION_TITLE)
        rows = self._rows_for(QUEUE_REGION_TITLE)
        ratio = rows[0].ratio if len(rows) > 1 else 1.0
        return float(rect.y()) + int(rect.height() * ratio)

    def tooltip_at(self, point) -> str:
        """The fact a point in the row states: the title block splits into name and resolution line."""
        if isinstance(point, (tuple, list)):
            point = QPointF(float(point[0]), float(point[1]))
        else:
            point = QPointF(point)
        region_id = self._region_at(point)
        if region_id == QUEUE_REGION_TITLE and self._text.meta:
            region_id = QUEUE_REGION_META if point.y() >= self._title_meta_boundary() else QUEUE_REGION_TITLE
        return self.tooltip_for_region(region_id)

    def event(self, event) -> bool:
        """Per-REGION tooltips: one button, one tooltip per fact (the toolkit's tooltip is per widget)."""
        if event.type() == QEvent.Type.ToolTip:
            text = self.tooltip_at(QPointF(event.pos()))
            if text:
                _show_tooltip(self, event.globalPos(), text)
                return True
            return False
        return super().event(event)

    def set_row_text(self, text: QueueRowText) -> bool:
        """Restate the row from a new `QueueRowText` - only the parts that moved are rebuilt.

        Answers whether anything moved: the painted path re-renders exactly the rows whose text changed, and a widget
        path ignores the answer (its own `update()` is what repaints).
        """
        previous = self._text
        if text == previous and text.tooltip == previous.tooltip:
            return False
        self._text = text
        changes: dict = {}
        if (previous.title, previous.meta) != (text.title, text.meta):
            changes[QUEUE_REGION_TITLE] = {"rows": self._rows_for(QUEUE_REGION_TITLE)}
        if previous.props != text.props:
            changes[QUEUE_REGION_PROPS] = {"rows": self._rows_for(QUEUE_REGION_PROPS)}
        if previous.path != text.path:
            changes[QUEUE_REGION_PATH] = {"rows": self._rows_for(QUEUE_REGION_PATH)}
        if (previous.status_top, previous.status_bottom) != (text.status_top, text.status_bottom):
            changes[QUEUE_REGION_STATUS] = {"rows": self._rows_for(QUEUE_REGION_STATUS)}
        # The percent is the badge's text AND its plate (see `_restate_badge`): one call states both, and the plate
        # survives a restate that leaves the number alone.
        changes.update(self._badge_changes())
        if previous.selected != text.selected:
            # ONE region changes: the plate. A button-level override would be inherited by every region of the row.
            changes[QUEUE_REGION_PLATE] = {"override_bg_color": self._plate_override(text.selected)}
        if previous.tooltip != text.tooltip:
            self.setToolTip(text.tooltip)
        changes.update(self._restate_changes())
        # One reconcile for everything that moved: a scroll event used to pay a full region pass per field.
        with queue_trace.span("set_row_text"):
            self._replace_regions(changes)
        return True

    def set_row_colors(self, colors: QueueRowColors) -> None:
        """Re-resolve the palette: the rows carry QColors, so a theme switch has to restate them.

        One reconcile, like `_restate_all`: every region takes the new colours in the same pass (measured 2026-12-10 -
        nine separate `set_regions` calls per row per theme switch).
        """
        self._colors = colors
        # A new palette restates the badge's text AND its chip, even at an unchanged percent.
        self._stated_badge = None
        changes = {
            QUEUE_REGION_TITLE: {"rows": self._rows_for(QUEUE_REGION_TITLE)},
            QUEUE_REGION_PROPS: {"rows": self._rows_for(QUEUE_REGION_PROPS)},
            QUEUE_REGION_PATH: {"rows": self._rows_for(QUEUE_REGION_PATH)},
            QUEUE_REGION_STATUS: {"rows": self._rows_for(QUEUE_REGION_STATUS)},
            QUEUE_REGION_THUMB: {"override_bg_color": colors.thumb_bg,
                                 "pixmap": _thumb_pixmap(self._metrics, colors, self._thumb_frame)},
            # The row's plate owns ONLY the selection fill; the two sub-controls own the row's only hover plates (the
            # `ButtonRow.color` and `hover_color` are QColors taken once, not read from tokens at paint time).
            QUEUE_REGION_PLATE: {"override_bg_color": self._plate_override(bool(self._text.selected)),
                                 "hover_color": None},
            QUEUE_REGION_PATH_ICON: {"hover_color": colors.hover},
            QUEUE_REGION_MENU: {"override_bg_color": colors.menu_bg, "hover_color": colors.hover},
        }
        changes.update(self._badge_changes())
        self._replace_regions(changes)

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        """A scale change: the row's height moves, and every column with it."""
        self._metrics = metrics
        self.setFixedHeight(metrics.height)
        self.set_row_colors(self._colors)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._restate()

    def _replace_regions(self, changes: dict) -> None:
        """Apply several regions' field changes in ONE `set_regions` (see `_restate_all` for why).

        `changes` is `{region id: {field: value, ...}}`; an id this row does not have is ignored, exactly as a
        `dataclasses.replace` over the row's own list would.
        """
        if not changes:
            return
        regions = list(self._controller.regions)
        replaced = False
        for index, region in enumerate(regions):
            replacement = changes.get(region.id)
            if replacement:
                regions[index] = dataclasses.replace(region, **replacement)
                replaced = True
        if replaced:
            self.set_regions(regions)

    def _restate(self, force: bool = False) -> None:
        """Re-state what the CURRENT width decides: a dropped column must not paint into its empty rect.

        The title block is width-dependent as well: the resolution line wraps to a second row only where the column
        is short enough to need it, so a resize re-splits it (and a `force` re-split on a scale change).
        """
        self._replace_regions(self._restate_changes(force))

    def _restate_changes(self, force: bool = False) -> dict:
        """The region changes `_restate` applies, as data - so a caller with more to state can batch them into one.

        The caches (`_shown`, `_title_width`) are written HERE, not by the applier: they answer "what does this row
        already state", which is the same question whichever pass asks it.
        """
        changes: dict = {}
        try:
            columns = self.columns()
        except Exception:  # pragma: no cover - a row before its first layout
            return changes
        shown = (columns.properties, columns.source)
        if shown != self._shown or force:
            self._shown = shown
            changes[QUEUE_REGION_PROPS] = {"rows": self._rows_for(QUEUE_REGION_PROPS) if shown[0] else []}
            changes[QUEUE_REGION_PATH] = {"rows": self._rows_for(QUEUE_REGION_PATH) if shown[1] else []}
        title_width = int(columns.title.width())
        if title_width != getattr(self, "_title_width", None) or force:
            self._title_width = title_width
            changes[QUEUE_REGION_TITLE] = {"rows": self._rows_for(QUEUE_REGION_TITLE)}
        # The badge's plate is part of the badge's text, so every restate (a resize, a scale pass, the FIRST one after
        # the row was built) re-states it - a no-op unless the percent or the palette moved.
        changes.update(self._badge_changes())
        return changes

    def _toggles_selection(self) -> bool:
        """Whether a press on this row's own area TOGGLES: in the single-selection card the second click clears.

        The row asks the table that owns it (`_key_owner`, set by `RenderQueueTable._on_rows_rebuilt`) rather than the
        model, because the MODEL's list is always the Render Queue tab's `"extended"` table even when this row belongs
        to the card: reading the model's mode would put the toggle on the tab as well, where a plain click must keep
        collapsing the selection to one row.
        """
        owner = getattr(self, "_key_owner", None)
        if owner is None:
            return False
        # A MODIFIED press is a range/toggle gesture, never the card's clear-on-second-click: with Shift held the
        # press must extend, and Ctrl must toggle one row (measured 2026-12-09: a shift-click on the card cleared it).
        mods = getattr(owner, "_press_modifiers", Qt.KeyboardModifier.NoModifier)
        if mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier):
            return False
        try:
            return owner is not None and owner.selectionMode() == "single"
        except Exception:  # pragma: no cover - an owner double without the selection mode
            return False

    def _on_region(self, region_id: str) -> None:
        """A press on a region: the row's job is selection, except the two sub-controls it carries.

        The "..." asks the queue for its menu and the folder glyph reveals the file's folder ((measured 2026-12-02)
        папки (её надо будет настроить чтобы по клику отправляло в папку с видео)"). Both are presses on the ROW, which is
        one control: the sub-control's job is decided here, by its region, not by a second widget. `QUEUE_REGION_PLATE`
        is the row's own background, so a press in a GAP between the columns lands on it and selects the row too -
        which is what makes a click anywhere in the cell one gesture.

        The row's own regions are also where the card's toggle lives: on a `"single"` table a press on the row that is
        already the only selected one CLEARS the selection (measured 2026-12-07). It is deliberately not in `select()` -
        the "..." asks for the menu through `open_menu`, which selects the row the menu acts on before emitting, so a
        toggle there would remove the menu's own subject.
        """
        if self._source is None:
            return
        if region_id == QUEUE_REGION_MENU:
            # The REGION is the anchor: its centre is where the menu must open from (see `open_menu`).
            self._source.open_menu(self._index, self, self.region_rect(QUEUE_REGION_MENU).center())
        elif region_id == QUEUE_REGION_PATH_ICON:
            self._source.open_folder(self._index)
        else:
            # The plate and every content region: the row is one selectable cell. The press's MODIFIERS travel with it
            # (Shift extends, Ctrl toggles) - a press that reaches the model's list without them is a plain click.
            owner = getattr(self, "_key_owner", None)
            mods = Qt.KeyboardModifier.NoModifier if owner is None else getattr(
                owner, "_press_modifiers", Qt.KeyboardModifier.NoModifier)
            self._source.select(self._index, toggle=self._toggles_selection(), modifiers=mods)


class QueueRowsView(SurfaceScrollArea):
    """The table's BODY: the queued jobs the viewport shows, as `QueueRowButton`s, inside the table's row box.

    Four things are worth stating because they are what the table must not lose:

    * **the model is the user.** Rows are built from `QueueRowSource.jobs()` and refreshed from it; nothing is parsed
      back out of a painted line, and no row stores a status of its own.
    * **selection goes through the model.** A press selects the row in `RenderQueue`'s own list, so `selectedRows()` -
      what the context menu's Properties/Pause/Cancel/Remove read - answers for a click on the card too.
    * **the render thread never writes a widget.** `refresh()` may arrive from the render pass (`refreshQueueRows`);
      off the GUI thread it only posts `refresh_requested`, and the queued slot does the restating.
    * **only what is in view exists.** The body is as tall as the MODEL (`content_height()` is
      `count * row_height`, so the bar reaches the last of 300 rows), and the widgets inside it cover the visible page
      plus one screen of overscan (`window_range()`). A scroll REBINDS the rows that left to the indices that arrived
      (`QueueRowButton.rebind`), so the same objects are reused instead of rebuilt - one row costs ~21 ms to build
      (measured 2026-12-10) and a folder add used to pay it for every file in the folder.

    Model index and widget position are therefore different facts: a row is placed at `index * row_height` in the
    body's own coordinate space, which is what keeps a press hit-test (`_index_at`), a drag band, `content_height()`
    and every index-addressed answer (`row_at`, `currentRow`, `itemText`, `selectedRows`) reading MODEL indices.

    THE PAINTED PATH (`PAINTED_ROWS`, `painted=True` at construction; measured 2026-12-10) keeps the same rows but never
    shows them: the body is a hidden extent carrier, the rows are renderers, and this view paints them into one canvas
    pixmap that it BLITS on scroll (`scrollContentsBy`), so a scroll event renders one exposed strip (0.9 row paints and
    ~2.6 ms against the widget path's 14.2 and ~21 ms on the same box). The pixel contract is the row's own: the same
    `QueueRowButton`, rendered onto the host's grabbed backdrop, is identical to the composited row within 8 levels in
    both looks (`tests/test_queue_virtualisation.py`).

    The painted path forwards the pointer, hover, per-region tooltips and the keyboard walk from the viewport to the
    hidden Renderer row under the pointer (the view owns keyboard focus on this path, since a hidden widget cannot).
    The row widgets stay the ONE implementation of each gesture; the view only maps viewport coordinates to the row
    and marks its canvas cell dirty. Wheel scrolling is the scroll area's own.
    """


    refresh_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, metrics: QueueRowMetrics | None = None,
                 surface_token: str = "dialog.background", fade_token: str | None = None,
                 corner_radius: int = 0, reserve_scrollbar: bool = True, painted: bool | None = None):
        # Stated BEFORE the base constructor: the base installs this widget as its viewport's event filter, and a paint
        # or resize event can reach `eventFilter` while `super().__init__` is still running.
        #: The painted path (`PAINTED_ROWS`): this view paints the rows into ONE canvas and blits it on scroll. The row
        #: widgets still exist and still own their text, geometry and look - they are just never shown, so Qt never
        #: composites them into the window.
        self._painted = PAINTED_ROWS if painted is None else bool(painted)
        #: The canvas the painted path blits: viewport-sized pixels, transparent where nothing is painted. `_canvas_key`
        #: is the (width, height, scroll value) it was built for - a mismatch means it must be rebuilt from scratch.
        self._canvas: Any = None
        self._canvas_key: tuple[int, int, int] | None = None
        #: Model indices whose pixels in `_canvas` are stale; empty means the canvas already states them.
        self._dirty: set[int] = set()
        #: A full canvas pass is owed (a rebuild, a resize, a restate of every row).
        self._canvas_full = True
        #: The host's own pixels behind the viewport (the plate a row sits on), grabbed once per canvas rebuild; the
        #: rows' cells start from it so their antialiasing sees the surface they will actually be composited onto.
        self._backdrop: Any = None
        #: Set while the backdrop is being grabbed: the viewport's own paint produces nothing then, which is what makes
        #: the grab a picture of the HOST and not of the rows.
        self._grabbing_backdrop = False
        #: The table's logical "the rows area is shown" answer: the painted path keeps its extent widget hidden and
        #: records the answer here instead (`rows_area_visible`).
        self._rows_shown = True
        #: Painted-path input state: the row under the pointer (hover), the row that took the press, and the row the
        #: keyboard walk is on (the view itself owns focus; hidden row widgets cannot hold it).
        self._hover_index: int | None = None
        self._pressed_index: int | None = None
        self._active_index: int | None = None
        super().__init__(parent, surface_token=surface_token, fade_token=fade_token,
                         corner_radius=corner_radius,
                         reserve_scrollbar_space=reserve_scrollbar,
                         scrollbar_width=QUEUE_SCROLLBAR_W_PX, widget_resizable=True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if self._painted:
            # The host's backdrop is grabbed between paints, on a timer that dies with this widget.
            self._backdrop_timer = QTimer(self)
            self._backdrop_timer.setSingleShot(True)
            self._backdrop_timer.timeout.connect(self._refresh_backdrop)
            # The view is the pointer/keyboard target on this path: its rows are hidden renderers. A non-empty
            # placeholder tooltip makes Qt deliver the ToolTip event here; the viewport filter answers it per region.
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.viewport().setMouseTracking(True)
            self.viewport().setToolTip("queue")
            # The app's own tooltip interceptor (`install_application_tooltips`) reads this per-point hook off the
            # widget it is about to show a tooltip for; the viewport is that widget on this path, so it answers with
            # the hidden row's region fact.
            self.viewport().tooltip_at = self._tooltip_at_viewport
        #: The table's answer to "which rows are selected": a table that OWNS the model's list answers from its own
        #: selection, the mirrored one reads the model. Set by `RenderQueueTable`; a body built alone reads its source.
        self.selection_provider: Callable[[], set[int]] | None = None
        #: Called whenever a row WIDGET was created - the table hooks its own event filters there (and nowhere else: a
        #: filter or a `rightClicked` connection installed on every scroll would double up).
        self.row_hook: Callable[[], None] | None = None
        #: Called whenever the WINDOW of built rows changed - the table re-asks the preview cache there, so a picture
        #: is fetched for the rows a person can see and for nothing else.
        self.window_hook: Callable[[], None] | None = None
        self._metrics = metrics or QueueRowMetrics.resolve()
        #: The table's `(a, b)` share pair, passed to every row it builds. `(None, None)` is the shipped arithmetic.
        self._col_split: tuple[float | None, float | None] = (None, None)
        # A body built on its own (a probe or a test) resolves the app's palette too; the table overrides it through
        # `set_colors` with the same answer.
        self._colors = queue_row_colors(surface_token=surface_token)
        self._source: QueueRowSource | None = None
        self._jobs: list[Any] = []
        self._keys: list[str] = []
        self._language: str | None = None
        #: The model index -> widget map of the rows that EXIST right now. It is the only row list: `rows()` is this
        #: map in model order, and a model index with no widget has no row on screen.
        self._bound: dict[int, QueueRowButton] = {}
        #: Rows taken out of the window, kept for the next index (`rebind`) instead of being destroyed.
        self._pool: list[QueueRowButton] = []
        #: The `(first, last)` model indices the built rows stand for; `(-1, -1)` while there are none.
        self._window: tuple[int, int] = (-1, -1)
        self._body = QWidget()
        # NO layout: the rows are children of the body, placed by `_layout_rows` at `index * row_height` in the MODEL's
        # own coordinate space. That is what keeps the band, the press hit-test and the scroll extent answering in
        # model indices instead of in widget positions.
        self.setWidget(self._body)
        if self._painted:
            # The body is the EXTENT CARRIER only: it keeps the scrollbar's range (`content_height()`), and it stays
            # hidden because a visible child of the viewport is moved by the scroll area - the repaint-per-event this
            # path exists to remove. The rows are its children too, held as renderers (`_render_row`).
            self._body.hide()
            self.viewport().installEventFilter(self)
        self.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        self.refresh_requested.connect(self._apply)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))


    # -- the painted path: ONE canvas, blitted on scroll -------------------------------------------------

    def is_painted(self) -> bool:
        """Whether this view paints its rows itself (`PAINTED_ROWS`, or the host's construction choice)."""
        return bool(getattr(self, "_painted", False))

    def set_rows_visible(self, visible: bool) -> None:
        """The table's "there is something to show" switch - without showing the painted path's extent carrier."""
        self._rows_shown = bool(visible)
        if self._painted:
            self._body.setHidden(True)
        else:
            self._body.setVisible(self._rows_shown)

    def rows_area_visible(self) -> bool:
        """Whether the rows area is logically shown (the painted path keeps its carrier hidden by construction)."""
        return bool(getattr(self, "_rows_shown", True))

    def invalidate_row(self, index: int) -> None:
        """Ask the painted path to re-render one row (a landed thumbnail, a restated text). No-op on the widget path."""
        if not self._painted:
            return
        index = int(index)
        self._dirty.add(index)
        rect = self._row_viewport_rect(index).intersected(self.viewport().rect())
        if not rect.isEmpty():
            self.viewport().update(rect)

    def _row_hit(self, pos):
        """`(index, row, row_local)` for a viewport point on the painted path, or None over the air."""
        if not self._painted:
            return None
        point = QPointF(pos)
        content_y = point.y() + int(self.verticalScrollBar().value())
        index = self.index_at(int(content_y))
        if index is None:
            return None
        row = self._bound.get(index)
        if row is None:
            return None
        local = QPointF(point.x() - row.x(), content_y - row.y())
        if not row.rect().contains(local.toPoint()):
            return None
        return index, row, local

    def _dispatch_mouse(self, hit, event) -> None:
        """Deliver a pointer event to the hidden renderer row, in its own local coordinates.

        Dispatched to the row's own handler rather than through `sendEvent`: Qt drops a synthetic MouseMove for a hidden
        widget before its `mouseMoveEvent` runs, while the handler is the same one the widget path uses.
        """
        from PySide6.QtGui import QMouseEvent

        index, row, local = hit
        before = getattr(row, "_hovered_region", None)
        forwarded = QMouseEvent(event.type(), local, QPointF(event.globalPosition()),
                                event.button(), event.buttons(), event.modifiers())
        kind = event.type()
        if kind == QEvent.Type.MouseMove:
            row.mouseMoveEvent(forwarded)
        elif kind == QEvent.Type.MouseButtonPress:
            row.mousePressEvent(forwarded)
        elif kind == QEvent.Type.MouseButtonRelease:
            row.mouseReleaseEvent(forwarded)
        elif kind == QEvent.Type.MouseButtonDblClick:
            row.mouseDoubleClickEvent(forwarded)
        after = getattr(row, "_hovered_region", None)
        if kind == QEvent.Type.MouseMove and before != after:
            self.invalidate_row(index)

    def _set_hover(self, hit) -> None:
        """Move the row hover to the row under the pointer (or clear it over the air)."""
        new_index = hit[0] if hit is not None else None
        if new_index == self._hover_index:
            return
        old_index, self._hover_index = self._hover_index, new_index
        if old_index is not None:
            old = self._bound.get(old_index)
            if old is not None:
                old.leaveEvent(QEvent(QEvent.Type.Leave))
                self.invalidate_row(old_index)

    def _handle_pointer(self, event) -> bool:
        """Forward the painted path's pointer events to the row under the pointer; False lets the viewport have it."""
        kind = event.type()
        if kind == QEvent.Type.Leave:
            self._set_hover(None)
            return False
        hit = self._row_hit(event.position())
        if kind == QEvent.Type.MouseMove:
            self._set_hover(hit)
            if hit is not None:
                self._dispatch_mouse(hit, event)
            return False
        if kind == QEvent.Type.MouseButtonPress:
            if hit is None:
                return False
            self._set_hover(hit)
            self._pressed_index = hit[0]
            self._active_index = hit[0]
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._dispatch_mouse(hit, event)
            self.invalidate_row(hit[0])
            return True
        if kind == QEvent.Type.MouseButtonRelease:
            pressed = self._pressed_index
            self._pressed_index = None
            if pressed is not None:
                row = self._bound.get(pressed)
                if row is None:
                    return False
                point = QPointF(event.position())
                content_y = point.y() + int(self.verticalScrollBar().value())
                hit = (pressed, row, QPointF(point.x() - row.x(), content_y - row.y()))
            if hit is None:
                return False
            self._dispatch_mouse(hit, event)
            self.invalidate_row(hit[0])
            return True
        if kind == QEvent.Type.MouseButtonDblClick:
            if hit is None:
                return False
            self._dispatch_mouse(hit, event)
            self.invalidate_row(hit[0])
            return True
        return False

    def _tooltip_at_viewport(self, point) -> str:
        """The per-region tooltip fact for a viewport point (what the app tooltip interceptor and the event use)."""
        hit = self._row_hit(QPointF(point))
        if hit is None:
            return ""
        _index, row, local = hit
        return str(row.tooltip_at(local) or "")

    def _handle_tooltip(self, event) -> bool:
        """Answer the viewport's ToolTip event with the hidden row's per-region fact."""
        text = self._tooltip_at_viewport(QPointF(event.pos()))
        if text:
            hit = self._row_hit(QPointF(event.pos()))
            _show_tooltip(hit[1], event.globalPos(), text)
        return True

    def set_active_row(self, index: int) -> None:
        """The painted keyboard walk's current row (the view owns focus because the row widgets are hidden)."""
        self._active_index = int(index)

    def _keyboard_row(self):
        """The hidden renderer the painted keyboard walk starts from: active row, else model cursor, else the page."""
        total = len(self._keys)
        if total <= 0:
            return None
        candidates: list[int] = []
        if self._active_index is not None:
            candidates.append(self._active_index)
        owner = self.parentWidget()
        current = getattr(owner, "currentRow", None)
        if callable(current):
            try:
                candidates.append(int(current()))
            except Exception:
                pass
        selected = sorted(self.selected_rows()) if callable(getattr(self, "selected_rows", None)) else []
        candidates.extend(selected)
        first, _last = self.visible_range()
        if first >= 0:
            candidates.append(int(first))
        candidates.append(0)
        for index in candidates:
            row = self._bound.get(int(index))
            if row is not None:
                return row
        for index in sorted(self._bound):
            return self._bound[index]
        return None

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        """Paint the viewport from the canvas and route its input to the row under the pointer (painted path only)."""
        if self._painted and watched is self.viewport():
            kind = event.type()
            if kind == QEvent.Type.Paint:
                if self._grabbing_backdrop:
                    return True
                self._paint_viewport(event)
                return True
            if kind == QEvent.Type.Resize:
                # The canvas is viewport-sized: a new size means a new canvas (and a full pass).
                self._canvas = None
                self._canvas_key = None
                self._backdrop = None
                self._canvas_full = True
                return super().eventFilter(watched, event)
            if kind == QEvent.Type.ToolTip:
                return self._handle_tooltip(event)
            if kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                        QEvent.Type.MouseButtonDblClick, QEvent.Type.Leave):
                if self._handle_pointer(event):
                    return True
        return super().eventFilter(watched, event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """No op on the painted path: the rows are painted into the canvas, not into this widget's own backing store."""
        if self._painted:
            return
        super().paintEvent(event)

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 - Qt API
        """The painted path BLITS: the canvas moves with the content, and only the exposed strip is repainted.

        `QScrollArea`'s own handler moves the content widget, and a widget move cannot be blitted - which is the measured
        reason one scroll event repainted 14 row widgets whatever the scroll did. Here the widget carrying the extent is
        never shown, so the pixels are the canvas's: one row-height strip is re-rendered per event and the rest is a
        shift of the pixmap.
        """
        if not self._painted:
            super().scrollContentsBy(dx, dy)
            return
        value = int(self.verticalScrollBar().value())
        # The body keeps stating CONTENT space (it is what `mapFromGlobal`, the band and `row_top` read), placed exactly
        # where the scroll area would have placed it; a hidden widget's move paints nothing.
        self._body.move(0, -value)
        changed = self._refresh_window()
        self._invalidate_for_scroll(dy, changed)
        self.viewport().update()

    def _invalidate_for_scroll(self, dy: int, changed: set[int]) -> None:
        """State what the scroll made stale: the rows that changed widget, plus the strip the blit exposed."""
        self._dirty.update(changed)
        canvas = self._canvas
        if canvas is None or self._canvas_key is None or not dy or abs(int(dy)) > self.row_height():
            # No canvas yet, a jump of more than a row, or a scroll that is not a scroll of the canvas: render it all.
            self._canvas_full = True
            return
        width, height, old = self._canvas_key
        if old != int(self.verticalScrollBar().value()) + int(dy):
            self._canvas_full = True
            return
        canvas.scroll(0, int(dy), QRect(0, 0, width, height))
        strip = (QRect(0, height + int(dy), width, -int(dy)) if dy < 0
                 else QRect(0, 0, width, int(dy)))
        self._canvas_key = (width, height, int(self.verticalScrollBar().value()))
        self._dirty.update(self._indices_touching(strip))

    def _paint_viewport(self, event) -> None:
        """The painted path's ONE paint: bring the canvas up to date, then blit the damaged region out of it."""
        from PySide6.QtGui import QPainter

        canvas = self._ensure_canvas()
        if canvas is None:
            return
        self._flush_canvas()
        painter = QPainter(self.viewport())
        try:
            rect = QRect(event.rect()).intersected(self.viewport().rect())
            if not rect.isEmpty():
                painter.drawPixmap(rect, canvas, rect)
        finally:
            painter.end()

    def _ensure_canvas(self):
        """The canvas for the CURRENT viewport size and scroll offset, built (and cleared) when either moved."""
        from PySide6.QtGui import QPixmap

        size = self.viewport().size()
        if size.width() <= 0 or size.height() <= 0:
            return None
        key = (int(size.width()), int(size.height()), int(self.verticalScrollBar().value()))
        if self._canvas is not None and self._canvas_key == key:
            return self._canvas
        if self._canvas is None or self._canvas.size() != size:
            self._canvas = QPixmap(size)
            self._canvas.fill(Qt.GlobalColor.transparent)
            # The backdrop is the HOST's pixels, and a grab cannot run inside this paint (`host.grab()` re-enters the
            # paint machinery: "Recursive repaint detected", measured 2026-12-10). It is asked for on the next turn and
            # the cells paint on plain transparency until it lands - one frame, on a resize, not a steady state.
            self._backdrop = None
            self._request_backdrop()
        else:
            # The offset moved without a `scrollContentsBy` (a bar write inside a layout pass): nothing was blitted.
            self._canvas_full = True
        self._canvas_key = key
        return self._canvas

    def _request_backdrop(self) -> None:
        """Ask for the host's pixels on the next event-loop turn (never inside a paint)."""
        timer = getattr(self, "_backdrop_timer", None)
        if timer is not None:
            timer.start(0)

    def _refresh_backdrop(self) -> None:
        """Grab (again) the pixels the host paints behind the viewport, and repaint the page onto them."""
        if not self._painted:
            return
        try:
            size = self.viewport().size()
            if size.width() <= 0 or size.height() <= 0:
                return
            backdrop = self._grab_backdrop(size)
            if backdrop is None:
                return
            self._backdrop = backdrop
            self._canvas_full = True
            self.viewport().update()
        except RuntimeError:  # pragma: no cover - a timer that outlived its widget
            return

    def _grab_backdrop(self, size):
        """The pixels the host paints BEHIND the viewport, once per rebuild - what a row is composited onto.

        A row paints transparent where it has nothing to say, and its text is antialiased against whatever sits under
        it; rendering it onto an empty canvas therefore produces the wrong fringes (measured 2026-12-10: ~9.5k pixels,
        up to 70 levels, all of them on glyph edges). The host's own plate is that "whatever", so it is grabbed rather
        than guessed from a token: the painted path has no second opinion about the page's palette. Only the rows' own
        cells read it (`_render_row`), so an overlay the host paints above the viewport (a floating scrollbar) never
        enters the canvas.
        """
        host = self.parentWidget()
        viewport = self.viewport()
        if host is None or viewport is None:
            return None
        try:
            region = QRect(viewport.mapTo(host, QPoint(0, 0)), size)
            self._grabbing_backdrop = True
            try:
                pixmap = host.grab(region)
            finally:
                self._grabbing_backdrop = False
            return pixmap if pixmap is not None and pixmap.size() == size else None
        except Exception:  # pragma: no cover - a host that cannot be rendered (a probe with no window)
            return None

    def _flush_canvas(self) -> None:
        """Render the stale rows into the canvas - the visible page after a rebuild, the damaged rows after a scroll."""
        if self._canvas is None or (not self._dirty and not self._canvas_full):
            return
        from PySide6.QtGui import QPainter

        indices = self._visible_indices() if self._canvas_full else sorted(self._dirty)
        painter = QPainter(self._canvas)
        try:
            for index in indices:
                self._render_row(painter, index)
        finally:
            painter.end()
        self._dirty.clear()
        self._canvas_full = False

    def _render_row(self, painter, index: int) -> None:
        """Paint MODEL row `index` where the widget path puts it: the cell's span, at its content offset minus the scroll.

        The row is the SAME `QueueRowButton` the widget path builds, rendered rather than composited: `render()` runs its
        own `paintEvent` into `painter`, so the row's look, its regions and its texts are one implementation. The cell
        starts as the HOST's own pixels rather than as an empty square: a row paints nothing where it has nothing to
        say, and its glyph antialiasing has to see the surface it will actually sit on (measured 2026-12-10: an empty
        cell cost ~9.5k pixels of difference on glyph edges in each look, up to 70 levels).
        """
        from PySide6.QtGui import QPainter

        row = self._bound.get(int(index))
        if row is None:
            return
        box = self._row_viewport_rect(index)
        if not box.intersects(self.viewport().rect()):
            return
        painter.save()
        try:
            painter.setClipRect(box)
            backdrop = self._backdrop
            if backdrop is not None:
                painter.drawPixmap(box, backdrop, box)
            else:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                painter.fillRect(box, Qt.GlobalColor.transparent)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            # `DrawChildren` only: the default `DrawWindowBackground` fills the cell with the widget's palette colour,
            # which a live row never paints - the row is bare and the plate behind it shows through.
            row.render(painter, box.topLeft(), QRegion(), QWidget.RenderFlag.DrawChildren)
        finally:
            painter.restore()

    def _row_viewport_rect(self, index: int) -> QRect:
        """A MODEL row's box in VIEWPORT pixels: the span, and its content offset minus the current scroll value."""
        top = self.row_top(index) - int(self.verticalScrollBar().value())
        return QRect(self.span(), top, self._row_width_px(), self.row_height())

    def _visible_indices(self) -> list[int]:
        """The built rows the viewport shows right now."""
        view = self.viewport().rect()
        return [index for index in sorted(self._bound) if self._row_viewport_rect(index).intersects(view)]

    def _indices_touching(self, rect: QRect) -> set[int]:
        """The built rows whose viewport box overlaps `rect` (the strip a blit exposed)."""
        return {index for index in self._bound if self._row_viewport_rect(index).intersects(rect)}

    def _invalidate_all(self) -> None:
        """Every built row's pixels are stale (a palette, a scale or a language pass): render the page again."""
        if not self._painted:
            return
        self._canvas_full = True
        self._dirty.update(self._bound)
        # A palette or a scale pass moves what the HOST paints behind the rows too, so the backdrop is re-grabbed.
        self._request_backdrop()
        self.viewport().update()

    # -- wiring ------------------------------------------------------------------------------------

    def set_row_painter(self, painter) -> None:
        """The glue's ONE painter (built for the tab's list) is this card's handle on the model as well.

        `ProcessTab.installQueueRows` builds one painter and hands it to both views of the queue. The tab still calls
        it to paint its rows; the card does not paint with it - its rows are toolkit Buttons - but the painter carries
        the queue it draws from (`QueueRowPainter.source`), and binding to that handle is what makes the card a view
        of the SAME model instead of a second reader of the tab's painted text.
        """
        self._row_painter = painter
        source = getattr(painter, "source", None)
        if source is not None:
            self.attach(source)

    def row_painter(self):
        """The painter object the glue handed over (one factory call feeds both views)."""
        return getattr(self, "_row_painter", None)

    def set_row_tooltip_provider(self, provider) -> None:
        """The tab's tooltip provider - one provider for both views, like the painter."""
        self._tooltip_provider = provider
        self._apply()

    def row_tooltip(self, index: int) -> str:
        """The state line the tab's provider states for `index` (empty when the glue did not hand one over)."""
        provider = getattr(self, "_tooltip_provider", None)
        if provider is None:
            return ""
        try:
            return provider(int(index))
        except Exception:  # pragma: no cover - a provider double
            return ""

    def attach(self, source: QueueRowSource | None, *, selected_handler: bool = True) -> None:
        """Bind (or unbind) the model: the SAME `QueueRowSource` the tab's painter carries."""
        if source is self._source:
            return
        self._source = source
        widget = source.list_widget() if source is not None else None
        if selected_handler and widget is not None:
            signal = getattr(widget, "currentRowChanged", None)
            if signal is not None:
                try:
                    signal.connect(self._on_model_selection)
                except Exception:  # pragma: no cover - a list double without the signal
                    pass
        self.set_names([str(getattr(job, "inputFile", "") or "") for job in (source.jobs() if source else [])])

    def detach(self) -> None:
        """Drop the model handle but KEEP the rows: the names belong to the model's own writes, not to the painter."""
        self._source = None

    def set_colors(self, colors: QueueRowColors) -> None:
        self._colors = colors
        for row in self._bound.values():
            row.set_row_colors(colors)
        self._invalidate_all()

    def set_split(self, a: float | None, b: float | None) -> None:
        """Move both boundaries on every built row (and give pooled rows the same pair when they rebind)."""
        split = (a, b)
        if split == self._col_split:
            return
        self._col_split = split
        for row in self._bound.values():
            row.set_split(a, b)
        self._invalidate_all()

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        self._metrics = metrics
        for row in self._bound.values():
            row.set_metrics(metrics)
        self._sync_extent()
        self._refresh_window(force=True)
        self._invalidate_all()


    def set_language(self, language: str | None) -> None:
        self._language = language
        self._apply(force=True)

    # -- the model ---------------------------------------------------------------------------------

    def set_names(self, names) -> None:
        """The glue's one content writer: the model's names, in order.

        The names are what the caller has (they are the tab's rows too); the JOBS come from the attached model, so a
        row's resolution, properties and status are the queue's own fields and not a re-parse of a painted line. With
        no model attached (a card built alone) the names are all there is, and a row states its title and path.
        """
        names = [str(name) for name in (names or ())]
        in_gui = self._on_gui_thread()
        if not in_gui:
            self.refresh_requested.emit()
            return
        if names == list(self._keys):
            self._apply()
            return
        jobs = self._source.jobs() if self._source is not None else []
        if [str(getattr(job, "inputFile", "") or "") for job in jobs] != names:
            jobs = [SimpleNamespace(inputFile=name) for name in names]
        self._set_jobs(jobs)

    def refresh(self) -> None:
        """Repaint the card's rows from the model - GUI thread applies now, anything else posts."""
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return
        if self._source is not None:
            jobs = self._source.jobs()
            if [str(getattr(job, "inputFile", "") or "") for job in jobs] != list(self._keys):
                self._set_jobs(jobs)
                return
            self._jobs = jobs
        self._apply()

    def count(self) -> int:
        """The MODEL's row count: rows are built for the window on screen, and the model is the list's length."""
        return len(self._keys)

    def rows(self) -> list["QueueRowButton"]:
        """The row widgets that EXIST right now, in model order (the table's own rows are the same objects).

        This is the window, not the model: with 300 queued files a 20-row box answers ~20 (a page plus its overscan).
        `count()` is the model's length; `row_at(i)` answers by MODEL index and is None for a row that is not built.
        """
        return [self._bound[index] for index in sorted(self._bound)]

    def row_widget(self, index: int) -> QueueRowButton | None:
        """The built row standing for MODEL index `index`, or None while that row is outside the window."""
        return self._bound.get(int(index))

    def indexed_rows(self) -> list[tuple[int, "QueueRowButton"]]:
        """The built rows as `(model index, widget)` pairs, in model order - what a priority lane needs."""
        return [(index, self._bound[index]) for index in sorted(self._bound)]

    def row_at(self, index: int) -> QueueRowButton | None:
        """`row_widget` under the table API's name: the row at `index`, index-addressed, never a y coordinate."""
        return self.row_widget(index)

    def row_height(self) -> int:
        return int(self._metrics.height)

    def content_inset(self) -> int:
        """The air the rows keep from the plate's edges, on every side (design px, scaled)."""
        from sli_ui_toolkit.managers import scaled_px

        return max(0, int(scaled_px(QUEUE_CONTENT_INSET_PX)))

    def row_gap(self) -> int:
        """The gap two neighbouring rows keep from each other (design px, scaled)."""
        from sli_ui_toolkit.managers import scaled_px

        return max(0, int(scaled_px(QUEUE_ROW_GAP_PX)))

    def row_pitch(self) -> int:
        """One row plus its gap: the distance between two row TOPS."""
        return max(1, self.row_height() + self.row_gap())

    def row_top(self, index: int) -> int:
        """Where MODEL row `index` starts in content space: the inset, then one pitch per row."""
        return self.content_inset() + max(0, int(index)) * self.row_pitch()

    def row_rect(self, index: int) -> "QRect":
        """The box of MODEL row `index` in the body's content space: the span, then the content box."""
        return QRect(self.span(), self.row_top(index), self._row_width_px(), self.row_height())

    def index_at(self, y: int) -> int | None:
        """The MODEL row under a content-space `y`; None in the inset above the first row and in every gap."""
        total = len(self._keys)
        if total <= 0:
            return None
        local = int(y) - self.content_inset()
        if local < 0:
            return None
        index = local // self.row_pitch()
        if index < 0 or index >= total:
            return None
        if local - index * self.row_pitch() >= self.row_height():
            return None                      # between two cards
        return index

    def content_height_for(self, count: int) -> int:
        """The height `count` rows occupy in content space, air included: the ONE formula (see `content_height`).

        The air is part of the extent on purpose: a bottom inset that is not in the height is air the scrollbar cannot
        reach, i.e. a last row the viewport can never fully show.
        """
        count = max(0, int(count))
        if count <= 0:
            return 0                      # no rows, no air: an empty list has nothing to keep it away from
        return (2 * self.content_inset() + count * self.row_height()
                + (count - 1) * self.row_gap())

    def content_height(self) -> int:
        """The scroll extent: the MODEL's height plus the air it holds - the bar must reach the last of 300 rows."""
        return self.content_height_for(len(self._keys))

    def rows_height(self) -> int:
        """The row BOX height: how much of the body the rows ask for (the host may fix it lower to scroll)."""
        return self.content_height()

    def visible_rows(self) -> int:
        """How many whole rows the box holds - FOUR unless the card is laid out smaller."""
        height = self.viewport().height()
        return max(0, height // self.row_height()) if height > 0 else 0

    def page_rows(self) -> int:
        """The rows one screen needs, rounded UP: a row scrolled half out of the viewport still needs a widget."""
        height = self.viewport().height()
        if height <= 0:
            return 1
        return max(1, -(-int(height) // max(1, self.row_height())))

    def overscan_rows(self) -> int:
        """How many rows of overscan the window adds around the page (one screen, split above and below)."""
        return max(0, int(round(self.page_rows() * VISIBLE_RANGE_OVERSCAN_SCREENS)))

    def visible_range(self) -> tuple[int, int]:
        """The MODEL indices of the rows the viewport shows, `(first, last)` inclusive; `(-1, -1)` when empty."""
        total = len(self._keys)
        if not total:
            return (-1, -1)
        # The scroll offset is in CONTENT space, so the inset above the first row has to come off before the pitch is
        # divided out; without it every index is short by the inset's worth of pixels after the first screen.
        offset = max(0, int(self.verticalScrollBar().value()) - self.content_inset())
        top = offset // self.row_pitch()
        first = min(total - 1, top)
        last = min(total - 1, first + self.page_rows() - 1)
        return (first, last)

    def window_range(self) -> tuple[int, int]:
        """The MODEL indices that get a widget: the visible page plus one screen of overscan, clipped to the list."""
        total = len(self._keys)
        first, last = self.visible_range()
        if total <= 0 or first < 0:
            return (-1, -1)
        overscan = self.overscan_rows()
        above = overscan // 2
        below = overscan - above
        return (max(0, first - above), min(total - 1, last + below))

    def scroll_maximum(self) -> int:
        return int(self.verticalScrollBar().maximum())

    def scroll_to(self, index: int) -> None:
        """Bring MODEL index `index` into the viewport by moving the BAR (its row may not exist yet).

        `ensureWidgetVisible` needs a widget, and a row outside the window has none - asking for one would mean
        building it, which is exactly what the window exists to avoid. The bar is the model's, so its value is what
        decides which rows are built next.
        """
        index = int(index)
        if not 0 <= index < len(self._keys):
            return
        height = self.row_height()
        bar = self.verticalScrollBar()
        top = self.row_top(index)
        bottom = top + height
        value = int(bar.value())
        view = max(1, int(self.viewport().height()))
        if top < value:
            bar.setValue(top)
        elif bottom > value + view:
            bar.setValue(min(int(bar.maximum()), bottom - view))


    def selected_rows(self) -> set[int]:
        provider = getattr(self, "selection_provider", None)
        if provider is not None:
            try:
                return {int(row) for row in provider()}
            except Exception:  # pragma: no cover - a provider double
                return set()
        return self._source.selected() if self._source is not None else set()

    def restate(self) -> None:
        """Re-state the rows' text and plates from the current model state, WITHOUT rebuilding them."""
        self._apply()

    # -- internals ---------------------------------------------------------------------------------

    def _set_jobs(self, jobs: list[Any]) -> None:
        """The model changed: keep the pool, hand every bound row back, and build the new window.

        A pooled row is REBOUND, never rebuilt (`rebind` restates text, plate and picture), so a folder of 300 files
        builds at most one window's worth of widgets and a scroll reuses the same objects.
        """
        with queue_trace.span("set_jobs"):
            self._jobs = list(jobs)
            self._keys = [str(getattr(job, "inputFile", "") or "") for job in self._jobs]
            for index in list(self._bound):
                self._release(self._bound.pop(index))
            self._window = (-1, -1)
            self._sync_extent()
            self._refresh_window(force=True)
        # Every row is a NEW binding: the canvas cannot keep a single pixel of the previous list.
        self._invalidate_all()
        if self.row_hook is not None:
            self.row_hook()
        self._apply()

    def _sync_extent(self) -> None:
        """State the body's MINIMUM height as the model's: the scroll area grows the widget past it, never below."""
        self._body.setMinimumHeight(self.content_height())

    def span(self) -> int:
        """The span a CELL keeps from the plate's left and right edges (design px, scaled)."""
        from sli_ui_toolkit.managers import scaled_px

        return max(0, int(scaled_px(QUEUE_ROW_SPAN_PX)))

    def _row_width_px(self) -> int:
        """The width a row is laid out at: the body's, less the span it keeps on both sides."""
        width = int(self._body.width())
        if width <= 1:
            width = int(self.viewport().width())
        return max(1, width - 2 * self.span())

    def _job_at(self, index: int) -> Any:
        if 0 <= index < len(self._jobs):
            return self._jobs[index]
        return SimpleNamespace(inputFile=self._keys[index])

    def _release(self, row: "QueueRowButton") -> None:
        """Take a row out of the window without destroying it: it is hidden and offered to the next index."""
        row.hide()
        self._pool.append(row)

    def _trim_pool(self) -> None:
        """Keep the pool no larger than the window: a rebuilt queue does not accumulate dead widgets."""
        cap = max(1, self.page_rows() + self.overscan_rows())
        while len(self._pool) > cap:
            row = self._pool.pop()
            row.setParent(None)
            row.deleteLater()

    def _bind(self, index: int) -> tuple["QueueRowButton", bool]:
        """The widget for MODEL index `index`: a pooled row rebound, else a new one. Answers (row, created)."""
        selected = index in self.selected_rows()
        text = self._row_text(index, self._job_at(index), selected)
        if self._pool:
            row = self._pool.pop()
            row.rebind(index=index, text=text, source=self._source)
            return row, False
        with queue_trace.span("create"):
            row = QueueRowButton(self._body, index=index, metrics=self._metrics, text=text, colors=self._colors,
                                 source=self._source, split=self._col_split)
        if self._painted:
            # Painted-path rows are hidden renderers: the view forwards pointer moves to them itself, so the
            # app-wide hover coordinator must not also reconcile (and clear) them as hidden widgets on every move.
            from sli_ui_toolkit.ui.widgets.helpers import unregister_hover_widget

            unregister_hover_widget(row)
        return row, True

    def _layout_rows(self) -> None:
        """Place the bound rows at their MODEL offsets: the inset, then one pitch per row, in the content box."""
        width = self._row_width_px()
        height = self.row_height()
        span = self.span()
        with queue_trace.span("layouts"):
            for index, row in self._bound.items():
                row.setGeometry(span, self.row_top(index), width, height)

    def _refresh_window(self, force: bool = False) -> set[int]:
        """`_rebuild_window`, with the trace's timer around it and its row count on the burst.

        Split for the instrument only: `RVE_QUEUE_TRACE=1` makes this module answer "where did the milliseconds go" from
        one line per interaction (see `queue_trace`), and the pass that rebuilds the window is the first of its phases.
        """
        with queue_trace.span("refresh"):
            changed = self._rebuild_window(force)
        if changed:
            # Only a pass that MOVED rows extends the burst: `_refresh_window` runs on every scroll event, and a
            # mark that always fires held the burst open through idle seconds - the user's own log carried an
            # 11-second burst with `bound=0` (measured 2026-12-10).
            queue_trace.mark()
        # Bound and released apart: `changed` holds both, and "how many rows now state a file" is the denominator a
        # millisecond figure needs (a jump releases the page it leaves as well as binding the one it enters).
        bound = sum(1 for index in changed if index in self._bound)
        queue_trace.count("bound", bound)
        queue_trace.count("released", len(changed) - bound)
        return changed

    def _rebuild_window(self, force: bool = False) -> set[int]:
        """Bring the built rows in line with the window: release what left, bind what arrived, place them all.

        Answers the MODEL indices whose widget the pass created or rebound. The painted path re-renders exactly those
        (their pixels are the ones the canvas cannot keep while the row stands for another file).
        """
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return set()
        first, last = self.window_range()
        if (first, last) == self._window and not force:
            return set()
        self._window = (first, last)
        changed: set[int] = set()
        wanted = set(range(first, last + 1)) if first >= 0 else set()
        # The phases the trace splits this pass into (`RVE_QUEUE_TRACE=1`): a released row, a bound row, the placement,
        # the visibility sweep and the hooks each answer differently, and "the window pass costs 600 ms" is not an
        # answer (measured 2026-12-10 on the user's own flick).
        with queue_trace.span("release"):
            for index in [index for index in self._bound if index not in wanted]:
                self._release(self._bound.pop(index))
                changed.add(index)
        created = False
        with queue_trace.span("bind"):
            for index in sorted(wanted):
                if index in self._bound:
                    continue
                row, is_new = self._bind(index)
                self._bound[index] = row
                changed.add(index)
                created = created or is_new
        self._layout_rows()
        with queue_trace.span("show"):
            for row in self._bound.values():
                if self._painted:
                    # A renderer, never a composited widget: a shown row is exactly the repaint this path removes.
                    row.hide()
                else:
                    row.show()
        with queue_trace.span("trim"):
            self._trim_pool()
        if created and self.row_hook is not None:
            # ONLY a new widget needs its filters and its `rightClicked`: a rebound one keeps both.
            with queue_trace.span("row_hook"):
                self.row_hook()
        if self.window_hook is not None:
            with queue_trace.span("window_hook"):
                self.window_hook()
        if self._painted and changed:
            # A rebound row stands for another file: its canvas pixels are stale even where the strip did not move.
            self._dirty.update(changed)
            self.viewport().update()
        return changed

    def _on_scrolled(self, *_args) -> None:
        """The bar moved: the window moved with it."""
        queue_trace.count("scrolls")
        self._refresh_window()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        """A resize changes the page and the row width: re-place the built rows and re-decide the window."""
        super().resizeEvent(event)
        self._layout_rows()
        self._refresh_window()
        if self.window_hook is not None:
            self.window_hook()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The first show is when the viewport finally has a height: the window exists from here."""
        super().showEvent(event)
        self._layout_rows()
        self._refresh_window()

    def _apply(self, force: bool = False) -> None:
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return
        if self._source is not None and not self._jobs:
            self._jobs = self._source.jobs()
        selected = self.selected_rows()
        restated: set[int] = set()
        for index, row in self._bound.items():
            if row.set_row_text(self._row_text(index, self._job_at(index), index in selected)):
                restated.add(index)
        if force:
            for row in self._bound.values():
                row.set_row_colors(self._colors)
            # A forced pass restates the palette on EVERY row: the whole page is stale, not just `restated`.
            self._invalidate_all()
            return
        if self._painted and restated:
            self._dirty.update(restated)
            self.viewport().update()


    def _on_model_selection(self, _row: int = -1) -> None:
        """The model's own list moved its cursor: restate the card's plates (cheap - only `selected` differs)."""
        if not self._on_gui_thread():
            self.refresh_requested.emit()
            return
        self._apply()

    def _on_gui_thread(self) -> bool:
        try:
            return QThread.currentThread() is self.thread()
        except Exception:  # pragma: no cover - a widget whose C++ object is gone
            return False

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Never let the scroll area turn a yielded row key into a scroll.

        QAbstractScrollArea accepts Up/Down/Home/End/Page keys itself. With focusable row Buttons, an ignored edge
        arrow travels through the viewport to THIS widget, so its native handler was what actually scrolled the list -
        the second, key-only path the rows replaced. Yield them all; the focused row has already answered the ones it
        owns, and everything left belongs to the surrounding navigation section.
        """
        if self._painted:
            row = self._keyboard_row()
            if row is not None and _queue_row_key(row, event):
                return
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Home, Qt.Key.Key_End,
                           Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            event.ignore()
            return
        super().keyPressEvent(event)

    def _row_text(self, index: int, job: Any, selected: bool) -> QueueRowText:
        """One row's text with the tab's own tooltip line - one provider, so the two views cannot disagree."""
        provider = getattr(self, "_tooltip_provider", None)
        tooltip = None
        if provider is not None:
            try:
                tooltip = provider(int(index))
            except Exception:  # pragma: no cover - a provider double
                tooltip = None
        return queue_row_text(job, untitled=self._translate(QUEUE_UNTITLED), translate=self._translate,
                              selected=selected, tooltip=tooltip, tr=self._translate,
                              trf=self._translate_template)


    def _translate(self, key: str) -> str:
        from ..text import i18n

        return i18n.translate(key, self._language)

    def _translate_template(self, template: str, **fields) -> str:
        from ..text import i18n

        translated = i18n.translate(template, self._language)
        try:
            return translated.format(**fields)
        except (KeyError, IndexError, ValueError):
            try:
                return template.format(**fields)
            except (KeyError, IndexError, ValueError):
                return template


class QueueHeaderStrip(QWidget):
    """The card's column captions, on the SAME columns as the rows, with the card's one action at the band's right.

    The three names are what the user's mockup heads the table with (Exports / Properties / Status). They are placed
    by `queue_row_columns()` at the band's own width - the band spans the card and the rows span the card, so a caption
    cannot drift off its column. The action widget (the page's "all" button) is a CHILD of the band: it is positioned
    at the right edge, which is also why no caption is right-aligned past the badge column.

    The band is also WHERE A PERSON GRABS A BOUNDARY: it paints the captions over the two splits, so a press a few px
    either side of one starts a drag, motion moves that share live (the table restates the rows on every move), and the
    release emits `split_changed(a, b)` ONCE. The header owns the gesture; the table owns the shares and the rows.
    """

    #: Once per drag END, not per mouse move: a host writes settings here, not on every pixel of motion.
    split_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None, *, metrics: QueueRowMetrics | None = None):
        super().__init__(parent)
        self._metrics = metrics or QueueRowMetrics.resolve()
        self._captions: dict[str, Any] = {}
        self._language: str | None = None
        self._action: QWidget | None = None
        self._captions_visible = False
        #: The `(a, b)` shares this band places its captions with; `(None, None)` is the shipped arithmetic.
        self._split: tuple[float | None, float | None] = (None, None)
        #: The table (or a probe) that applies a share pair to the rows on every move.
        self._controller: Any = None
        self._drag: str | None = None
        #: Whether the app-level drag filter is installed (see `eventFilter`).
        self._split_filter_on = False
        #: Whether this band currently holds an app-wide override cursor for a split drag (see `_set_split_override_cursor`).
        self._split_override_on = False
        #: The inputs the last `_place()` ran on; a repeat with the same key is a no-op (see `_place`).
        self._placed_key: tuple | None = None
        self.setMouseTracking(True)
        from ..text.typography import CAPTION_PT, apply
        from sli_ui_toolkit.widgets import Text

        for key in (QUEUE_CAPTION_EXPORTS, QUEUE_CAPTION_PROPERTIES, QUEUE_CAPTION_STATUS):
            # elide=True: the default `body` variant does not elide, so a caption in a dragged-narrow column was
            # hard-clipped at its label's edge ("Propert") instead of ending in an ellipsis like the cell lines
            # below it (measured 2026-12-13). The label's width is its column's width (see `_place_label`).
            label = Text(parent=self, color_token="label.text.muted", elide=True)
            # Captions are display-only: mouse-transparent so hover/drag hit-testing and the splitter cursor
            # belong to the band even where a caption covers a boundary zone (its edge sits on the splitter).
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            apply(label, CAPTION_PT)
            label.setVisible(False)
            self._captions[key] = label
        #: The cells' span: the band keeps the plate's width but its captions step in with the rows (see `_place`).
        self._row_span = 0
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))
        self.set_captions_visible(False)
        self.setFixedHeight(self.heightHint())
        self._place()

    def set_reserve(self, width: int) -> None:
        """Keep `width` px of the band clear on the right - the fallback used while no row exists yet."""
        width = max(0, int(width))
        if width == getattr(self, "_reserve", None):
            return
        self._reserve = width
        self._place()

    def set_row_span(self, span: int) -> None:
        """State the cells' span, so a caption stands over the column it names (the rows step in by it)."""
        span = max(0, int(span))
        if span != self._row_span:
            self._row_span = span
            self._place()

    def set_row_width_source(self, source) -> None:
        """Ask the ROWS for their width instead of deriving it: the caption must land on the row's own column.

        The body keeps the scrollbar's strip clear on its right, and how much that is belongs to the body (its frame,
        its reserve, its gap). A number copied here drifted the moment either changed - the first version of this used
        `scrollbar_width() + scrollbar_gap()` and put every caption five pixels right of its column (measured 2026-12-09).
        """
        self._row_width_source = source
        self._place()

    def set_action(self, action: QWidget | None) -> None:
        """Hand the band its action (the page's "all" button): it is placed at the right edge, above the menu column."""
        self._action = action
        if action is not None:
            action.setParent(self)
            action.show()
        self.setFixedHeight(self.heightHint())
        self._place()

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        self._metrics = metrics
        self.updateGeometry()
        self.setFixedHeight(self.heightHint())
        self._place()

    def set_language(self, language: str | None) -> None:
        self._language = language
        for key, label in self._captions.items():
            label.setText(self._translate(key))

    def set_captions_visible(self, visible: bool) -> None:
        for label in self._captions.values():
            label.setVisible(bool(visible))
        self._captions_visible = bool(visible)
        self._place()

    def captions_visible(self) -> bool:
        """Whether the band states the three column names (it does not while the queue is empty)."""
        return bool(getattr(self, "_captions_visible", False))

    def caption_labels(self) -> dict[str, Any]:
        """The three caption widgets by catalogue key - what a test reads instead of poking at children."""
        return dict(self._captions)

    # -- the two draggable boundaries ------------------------------------------------------------------

    def set_split_controller(self, controller: Any) -> None:
        """Hand the band the object that applies a share pair to the rows (the table owns both)."""
        self._controller = controller

    def set_column_split(self, a: float | None, b: float | None) -> None:
        """Place the captions at these shares; never announces or writes anything (the table does that)."""
        split = (a, b)
        if split == self._split:
            return
        self._split = split
        self._place()

    def column_split(self) -> tuple[float | None, float | None]:
        """The shares this band is currently placing its captions with."""
        return self._split

    def relayout(self) -> None:
        """Re-place the captions at the CURRENT row width (memoised in `_place`).

        The table asks after every body resize/window rebuild: a layout pass
        resizes this band before the rows take their new width, so its own
        `resizeEvent` placed the captions at the pre-resize geometry and
        nothing corrected them after (measured 2026-12-13).
        """
        self._place()

    def _band_width(self) -> int:
        """The width the captions are computed at (the rows' width when there is a row to ask)."""
        width = None
        source = getattr(self, "_row_width_source", None)
        if callable(source):
            try:
                width = source()
            except Exception:
                width = None
        return int(width) if width and int(width) > 1 else max(1, self.width())

    def _columns(self) -> "QueueRowColumns":
        """The row geometry at the band's width and the CURRENT shares - one answer for captions and hit tests."""
        return queue_row_columns(self._band_width(), max(1, self.height()), self._metrics,
                                 self._split[0], self._split[1])

    def _boundaries(self) -> tuple[float, float]:
        """The two grab points in BAND coordinates: `a` at the title's end, `b` at the properties' end."""
        columns = self._columns()
        shift = float(getattr(self, "_row_span", 0))
        a = float(columns.title.right()) if not columns.title.isEmpty() else float(columns.title.x())
        # `b` is one boundary: the properties column's right edge and the status column's left edge minus its air.
        b = (float(columns.props.right()) if not columns.props.isEmpty()
             else float(columns.status.x()) - float(self._metrics.gap))
        return a + shift, b + shift

    def _hit_boundary(self, x: float) -> str | None:
        """Which boundary is within a few px of `x`, or None. `a` wins a tie (the leftmost one)."""
        a, b = self._boundaries()
        zone = max(4, int(self._metrics.inset))
        if abs(x - a) <= zone:
            return "a"
        if abs(x - b) <= zone:
            return "b"
        return None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        hit = self._hit_boundary(float(event.position().x()))
        if hit is None:
            super().mousePressEvent(event)
            return
        # Make BOTH boundaries concrete at press: a `float, float` signal cannot carry None, and emitting the other
        # (undragged) boundary as 0.0 would collapse the properties column on release. The materialised values are
        # today's boundaries, so accepting a drag never changes the layout before the first move.
        width = float(max(1, self._band_width()))
        shift = float(getattr(self, "_row_span", 0))
        a_px, b_px = self._boundaries()
        pair = ((a_px - shift) / width, (b_px - shift) / width)
        controller = self._controller
        if controller is not None:
            controller.set_column_split(pair[0], pair[1])
        else:
            self.set_column_split(pair[0], pair[1])
        self._drag = hit
        # App-wide override cursor for the drag's duration: the band's own cursor only shows while the pointer
        # is over this thin strip, so mid-drag outside it flickered back to the arrow underneath (and a widget
        # cursor left set could stick after a lost release - measured 2026-12-13).
        self._set_split_override_cursor(True)
        # No grabMouse (the plugins support it only for popups and warn per
        # call): an app-level filter carries the drag instead, so moves keep
        # arriving after the pointer leaves this thin band - without it the
        # drag died the moment the cursor left the header strip.
        self._set_split_filter(True)
        event.accept()

    def _set_split_override_cursor(self, on: bool) -> None:
        """Hold (`True`) or release (`False`) the app-wide SplitH override cursor, restoring exactly once."""
        if on is self._split_override_on:
            return
        self._split_override_on = bool(on)
        try:
            if on:
                QGuiApplication.setOverrideCursor(Qt.CursorShape.SplitHCursor)
            else:
                QGuiApplication.restoreOverrideCursor()
        except Exception:
            self._split_override_on = False

    def _set_split_filter(self, on: bool) -> None:
        if on is self._split_filter_on:
            return
        self._split_filter_on = bool(on)
        app = QCoreApplication.instance()
        if app is None:
            return
        try:
            if on:
                app.installEventFilter(self)
            else:
                app.removeEventFilter(self)
        except Exception:
            self._split_filter_on = False

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if not self._split_filter_on or obj is self or self._drag is None:
            return False
        etype = event.type()
        if etype == QEvent.Type.MouseMove:
            local = self.mapFromGlobal(event.globalPosition().toPoint())
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._split_drag_to(float(local.x()))
            else:
                # A move with no button held while a drag is live means the release was lost (released
                # outside the window, focus stolen): end the drag here instead of leaving the filter,
                # the override cursor and `_drag` stuck on forever.
                self._split_drag_end(float(local.x()))
            return False
        if etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            local = self.mapFromGlobal(event.globalPosition().toPoint())
            self._split_drag_end(float(local.x()))
            return False
        return False

    def _split_drag_to(self, x: float) -> None:
        share = (x - float(getattr(self, "_row_span", 0))) / float(max(1, self._band_width()))
        a, b = self._split
        pair = (share, b) if self._drag == "a" else (a, share)
        controller = self._controller
        if controller is not None:
            controller.set_column_split(pair[0], pair[1])
        else:
            self.set_column_split(pair[0], pair[1])

    def _split_drag_end(self, x: float) -> None:
        if self._drag is None:
            return
        share = (x - float(getattr(self, "_row_span", 0))) / float(max(1, self._band_width()))
        a, b = self._split
        pair = (share, b) if self._drag == "a" else (a, share)
        self._drag = None
        self._set_split_filter(False)
        self._set_split_override_cursor(False)
        # Hover shape for the widget itself (the override above owned the screen during the drag): if the
        # pointer ends the drag on a boundary it stays SplitH, anywhere else it is the standard arrow again.
        self.setCursor(Qt.CursorShape.SplitHCursor if self._hit_boundary(x) is not None
                       else Qt.CursorShape.ArrowCursor)
        self.split_changed.emit(pair[0], pair[1])

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        x = float(event.position().x())
        if self._drag is None:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._hit_boundary(x) is not None
                           else Qt.CursorShape.ArrowCursor)
            super().mouseMoveEvent(event)
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            # Lost release (see `eventFilter`): finish the drag instead of dragging on buttonless hover.
            self._split_drag_end(x)
            return
        self._split_drag_to(x)
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        # The hover SplitH is this widget's own cursor; clear it on the way out so it cannot stick after
        # a fast diagonal exit that never delivered a miss move inside the band. (During a drag the
        # app-wide override owns the cursor, so there is nothing to clear here.)
        if self._drag is None:
            self.unsetCursor()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        self._split_drag_end(float(event.position().x()))
        event.accept()

    def heightHint(self) -> int:
        """The band's height: the captions' line, or the action's own height when that is taller."""
        line = 0
        label = self._captions[QUEUE_CAPTION_EXPORTS]
        try:
            line = label.fontMetrics().lineSpacing() + 2 * self._metrics.inset
        except Exception:  # pragma: no cover
            line = self._metrics.height
        action = 0
        if self._action is not None:
            # The action's own height, not its hint: the pin is built with the shared control height, and a hint is
            # allowed to be taller than the button the layout will actually get.
            action = max(self._action.height(), self._action.minimumHeight())
        return max(line, action, self._metrics.inset * 2)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        height = max(1, self.height())
        # The ROWS live in a body that keeps the scrollbar's strip clear on its right; the band spans the table, so it
        # must give up the same strip or every caption sits that many pixels right of its own column (user's report,
        # 2026-12-09).
        width = self._band_width()
        # Memo: the table re-asks for a place on every body resize/scroll (see
        # `relayout`), and a layout pass resizes the band BEFORE the rows take
        # their new width - so the key, not the call count, decides. Measured
        # 2026-12-13: at the band's resize event `_band_width()` still read the
        # pre-resize row width, and nothing placed the captions again after.
        key = (width, height, self._split, float(getattr(self, "_row_span", 0)),
               self._captions_visible, id(self._metrics))
        if key == self._placed_key:
            return
        self._placed_key = key
        columns = queue_row_columns(width, height, self._metrics, self._split[0], self._split[1])
        # The rows are placed `_row_span` px inside the body, so every caption moves with them - the band itself keeps
        # the plate's width (the bar's strip stays on the plate's edge).
        shift = float(getattr(self, "_row_span", 0))
        exported = self._captions[QUEUE_CAPTION_EXPORTS]
        self._place_label(exported, columns.title.translated(shift, 0))
        # The caption names the whole properties COLUMN: in the path-only band [path_min, props_min) the props
        # rect is empty while the path still shows, and the caption used to vanish with the line (measured
        # 2026-12-13) - place it over the path rect there instead.
        props_caption = columns.props if not columns.props.isEmpty() else columns.path
        self._place_label(self._captions[QUEUE_CAPTION_PROPERTIES], props_caption.translated(shift, 0))
        status = columns.status
        badge_right = columns.badge.right() if not columns.badge.isEmpty() else status.right()
        self._place_label(self._captions[QUEUE_CAPTION_STATUS],
                          QRectF(status.x() + shift, 0, max(0.0, badge_right - status.x()), height))
        if self._action is not None:
            width = self._action.width() or self._action.sizeHint().width()
            width = max(width, self._action.sizeHint().width())
            self._action.setFixedWidth(width)
            band = columns.menu
            x = (max(int(band.right()) - width, 0) + int(getattr(self, "_row_span", 0))
                 if not band.isEmpty() else max(self.width() - width, 0))
            self._action.move(x, max(0, (height - self._action.height()) // 2))

    def _place_label(self, label, rect: QRectF) -> None:
        if rect.isEmpty() or not self._captions_visible:
            label.setGeometry(0, 0, 0, 0)
            return
        label.setGeometry(QRect(int(rect.x()), 0, max(0, int(rect.width())), self.height()))

    def _translate(self, key: str) -> str:
        from ..text import i18n

        return i18n.translate(key, self._language)


# =====================================================================================================================
# the row drag: the plate that follows the cursor, and the line that states where the block lands
# =====================================================================================================================


def _queue_drag_ghost_pixmap(text: str, count: int, metrics: "QueueRowMetrics", colors: "QueueRowColors"):
    """The plate a drag carries: the file's name, or the COUNT of a travelling block.

    Drawn, never captured. A snapshot of a toolkit Button row is not usable here (measured 2026-12-10: the pipeline's
    static-region capture renders every sampled pixel transparent, and a warm cache painted 195 dark pixels where the
    live row had 122), and what a drag has to say is which file is moving - or, when the whole selection travels, how
    many rows are in the hand. The look is the gallery's count badge: a rounded slot with an accent bar down its left
    edge, so the ghost reads as a row being carried rather than as a tooltip.
    """
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
    from sli_ui_toolkit.managers import ui_font

    pad = max(4, int(round(metrics.inset)))
    accent_strip = max(2, int(round(metrics.inset / 2)))
    height = max(20, int(metrics.height))
    font = ui_font(pixel_size=int(metrics.title_font))
    label = str(int(count)) if int(count) > 1 else str(text or "")
    metrics_px = QFontMetrics(font)
    if int(count) > 1:
        width = max(height + 2 * pad, int(round(metrics.badge_w * 1.6)))
    else:
        width = max(int(round(metrics.thumb_w * 2.2)),
                    min(int(round(metrics.thumb_w * 5.5)), metrics_px.horizontalAdvance(label) + 3 * pad + accent_strip))

    pixmap = QPixmap(int(width), int(height))
    pixmap.fill(Qt.GlobalColor.transparent)
    plate = colors.hover if isinstance(colors.hover, QColor) else None
    if plate is None:
        plate = colors.menu_bg if isinstance(colors.menu_bg, QColor) else QColor(60, 66, 76)
    plate = QColor(plate)
    plate.setAlpha(246)
    accent = QColor(colors.accent) if isinstance(colors.accent, QColor) else QColor()
    # A theme's `accent` can be the same tone as the plate it sits on (measured 2026-12-10: the light theme answers
    # 255,255,255 for `accent`), and a strip nobody can see is not an accent - fall back to the gallery's brand blue.
    if not accent.isValid() or abs(accent.lightness() - plate.lightness()) < 60:
        accent = QColor("#0078D4")
    ink = QColor(colors.label) if isinstance(colors.label, QColor) else QColor(230, 232, 236)

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        body = QRectF(1.0, 1.0, width - 2.0, height - 2.0)
        radius = min(float(pad) + 2.0, height / 2.0)
        shape = QPainterPath()
        shape.addRoundedRect(body, radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(plate)
        painter.drawPath(shape)
        # The accent edge is the gallery's count-slot look: it names the side a row arrives from.
        painter.save()
        painter.setClipPath(shape)
        painter.setBrush(accent)
        painter.drawRect(QRectF(0.0, 0.0, float(accent_strip), height))
        painter.restore()
        edge = QColor(accent)
        edge.setAlpha(150)
        painter.setPen(QPen(edge, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(shape)
        painter.setFont(font)
        painter.setPen(ink)
        text_rect = body.adjusted(accent_strip + pad, 0, -pad, 0)
        if metrics_px.horizontalAdvance(label) > text_rect.width():
            label = metrics_px.elidedText(label, Qt.TextElideMode.ElideMiddle, int(text_rect.width()))
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), label)
    finally:
        painter.end()
    return pixmap


class _QueueDragGhost(QWidget):
    """The plate a drag carries: an IN-WINDOW child that never takes the mouse.

    The shape is the app's own gallery ghost (`ui/widgets/drag_ghost_widget.py`): a translucent child of the window,
    `WA_TransparentForMouseEvents`, moved to the cursor on every event and raised above its siblings. A `Qt.Popup` (or
    any other top-level) buys nothing here - the drag never leaves the window - and this machine has already paid for a
    popup fighting the compositor (see the precedent on `Qt.Popup` parented to the main window).
    """

    def __init__(self, host: QWidget):
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._pixmap = None
        self.hide()

    def set_pixmap(self, pixmap) -> None:
        self._pixmap = pixmap
        if pixmap is not None and not pixmap.isNull():
            self.setFixedSize(pixmap.size())
        self.update()

    def place(self, global_pos: QPoint) -> None:
        """Hold the plate at the cursor's LEFT-CENTRE, so the row it covers stays readable beside it."""
        host = self.parentWidget()
        if host is None or self._pixmap is None or self._pixmap.isNull():
            return
        from sli_ui_toolkit.managers import scaled_px

        local = host.mapFromGlobal(QPoint(global_pos))
        self.move(local.x() + max(1, int(scaled_px(6))), local.y() - self.height() // 2)
        self.show()
        self.raise_()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._pixmap is None or self._pixmap.isNull():
            return
        from PySide6.QtGui import QPainter

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self.rect(), self._pixmap)
        finally:
            painter.end()


class _QueueDropLine(QWidget):
    """The line that states WHERE a dragged block will land.

    Parented to the scroll viewport, exactly like the marquee band, because it has to float ABOVE the cards (a card
    paints its own opaque plate) while staying inside the visible area. Its geometry is VIEWPORT space: the table
    converts the content-space gap on every move, so a scroll can never leave a stale line behind.
    """

    def __init__(self, viewport: QWidget, accent: QColor | None = None):
        super().__init__(viewport)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self._accent = QColor(accent) if isinstance(accent, QColor) else QColor("#0078D4")
        self.hide()

    def set_accent(self, accent) -> None:
        if isinstance(accent, QColor) and accent.isValid():
            self._accent = QColor(accent)
            self.update()

    def set_line(self, rect: QRect) -> None:
        """Show the line at a viewport-space rect (an empty rect hides it)."""
        if rect.isEmpty() or not rect.isValid():
            self.hide()
            return
        self.setGeometry(rect)
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter, QPainterPath

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._accent)
            radius = max(1.0, self.height() / 2.0)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), radius, radius)
            painter.drawPath(path)
        finally:
            painter.end()


# =====================================================================================================================
# the app widget: ONE queue table, for the Render Queue tab and the video-info pane's compact card
# =====================================================================================================================


class RenderQueueTable(QWidget):
    """The queue as ONE widget: a column band, a scrolling row area and one `QueueRowButton` per job.

    The user (2026-12-02): the Render Queue tab still painted `TextListWidget` rows while the video-info card drew
    Buttons - *"Это что за выполнение двойной работы? Нужно исправлять и выделять это в отдельный виджет в аппе с апи
    каким-никаким"*. This is that widget, and both hosts build it: the tab passes a size policy and nothing else, the
    card fixes it to four visible rows. There is one row layout (`queue_row_columns()`), so the 480 px card and the
    full-width tab are the same table at two widths, not two renderers.

    The API a host uses (and nothing else):

    ``bind(source)``                 the `QueueRowSource` the glue already carries;
    ``set_rows(names)``              mirror the model's names; an unchanged list is a no-op;
    ``refresh()``                    restate progress/status in place, never rebuild the rows;
    ``select(i)`` / ``selection()``  move the selection (the model's own list reads it back);
    ``set_selection_mode(mode)``     ``"single"`` (the card) or ``"extended"`` (the tab);
    ``set_colors`` / ``set_metrics`` / ``set_language``;
    ``count()`` / ``row_at(i)`` / ``row_height()``.

    Signals: ``selection_changed(int)``, ``context_menu_requested(QPoint)``, ``row_activated(int)``.

    Selection is always the MODEL's: a row press in the card asks the model's own list (`QueueRowSource.select`), and
    in a `"single"` table a plain press on the row that is ALREADY the only selected one clears the selection instead
    (`QueueRowButton._on_region` passes ``toggle=True``; `QueueRowSource.clear_selection` also clears the model's
    cursor, so the pane has no stale row to follow). The tab's ``"extended"`` selection keeps plain/Ctrl/Shift.

    It also KEEPS the `TextListWidget` call surface the app grew around the old tab list - `count`, `selectedRows`,
    `setSelectedRows`, `setItems`, `addItem`, `insertItem`, `clear`, `currentRow`, `setCurrentRow`, `itemText`,
    `currentRowChanged`, `customContextMenuRequested`, `update`, `set_row_painter` - because the model writes its rows
    straight into this widget (`RenderQueue.qlistwidget`) and the capture channel reads them back by that name. Keeping
    the surface is what makes the model, `move:`, `select:renderQueueListWidget@…` and the probes work unchanged; a
    second adapter widget would have been a third renderer of one model.

    THE FRAME ((measured 2026-12-02), a tall crop of the tab's table: the plate is square and the rows sit flush against
    its edges). Two decisions, both here and nowhere else:

    * **who paints the plate.** This widget does, and only when a host asked for one (`surface_token` not None). The
      BODY is a `SurfaceScrollArea`, whose own square stylesheet fill is exactly what read as a hard-cornered frame;
      it is handed `surface_token=None` so the ancestor's plate shows through, which is the same mechanism the card
      already used for its `SurfacePanel`. The plate is a ROUNDED fill at the card's own radius
      (`INFO_CARD_RADIUS_PX` through `scaled_px`, the number every card on the General page uses) - not a new number.
      The card passes `surface_token=None`, so it keeps its single plate (a plate inside a plate is what the previous
      wave removed).
    * **the rows sit INSIDE the frame.** The layout keeps `metrics.inset` of air on the left and right, and the band
      shares that inset, so the captions stay on the columns they name: both the band and the rows compute
      `queue_row_columns()` from the SAME narrowed width. The inset narrows the row box; it never shifts a region.
    """

    #: The one selection announcement a host listens to. `int` is the current row (-1 when nothing is current).
    selection_changed = Signal(int)
    #: A context menu was asked for at this table-local point (a right press on a row, or the row's "..." region).
    context_menu_requested = Signal(QPoint)
    #: A row was activated by a double click.
    row_activated = Signal(int)
    #: The old list's spelling, kept because `ProcessTab.QConnect` connects to it and the model relies on it.
    currentRowChanged = Signal(int)
    #: The old list's selection announcement (`TextListWidget.selectionChanged`).
    selectionChanged = Signal()
    #: The two column shares after ONE completed header drag `(a, b)`. A host writes settings on this, never on motion.
    split_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None, *, metrics: QueueRowMetrics | None = None,
                 header: bool = True, selection_mode: str = "single", visible_rows: int | None = None,
                 surface_token: str = "dialog.background", fade_token: str | None = None,
                 painted: bool | None = None, settings: Any = None):
        super().__init__(parent)
        self._metrics = metrics or QueueRowMetrics.resolve()
        # Resolved here, not by the host: the tab and the card are the same widget and must not depend on one of them
        # remembering to hand the palette over. A host may still `set_colors(...)` an explicit snapshot. The
        # surface is this table's own ground (the card's `None` selects its plate-relative steps).
        self._colors = queue_row_colors(surface_token=surface_token)
        self._items: list[str] = []
        self._current = -1
        self._selected: set[int] = set()
        self._anchor: int | None = None
        self._selection_mode = "single"
        self._visible_rows = visible_rows
        self._language: str | None = None
        #: The two column boundaries as shares of the ROW width; `(None, None)` is the shipped arithmetic.
        self._split_a: float | None = None
        self._split_b: float | None = None
        #: The settings owner a host handed over (or found on its window at first show). None = no persistence.
        self._settings: Any = None
        self._source: QueueRowSource | None = None
        self._model_list: Any = None
        self._foreign_list: Any = None
        self._press_modifiers = Qt.KeyboardModifier.NoModifier
        self._suppress_click = False
        self._band_base: set[int] = set()
        self._band_additive = False
        self._refreshing = False
        self._action: QWidget | None = None
        # The table is a SELECTABLE control: it takes focus for the keyboard selection and it states its own plate, so
        # the empty area below the rows is the table's, not whatever sits behind it.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # ONE context-menu path, stated below: the rows' `rightClicked` signal. Leaving the policy at Custom would let
        # the platform's own ContextMenu event emit `customContextMenuRequested` a second time and open two menus.
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred))
        # One context-menu emission, two spellings: the old list's signal is what the app connects to, and the table's
        # API mirrors it, so `QueueRowSource.open_menu` and a right press reach a host by either name.
        self.customContextMenuRequested.connect(self.context_menu_requested.emit)

        self._layout = QVBoxLayout(self)
        # The frame's own air: the rows (and the captions band above them) keep `metrics.inset` from the left and right
        # edges, so the row box is INSIDE the plate instead of flush against it. The band shares it, so both compute
        # `queue_row_columns()` from the same narrowed width and the captions stay on their columns.
        self._layout.setContentsMargins(self._inset(), 0, self._inset(), 0)
        scale_layout(self._layout, spacing=0)
        self._header = QueueHeaderStrip(self, metrics=self._metrics) if header else None
        if self._header is not None:
            self._layout.addWidget(self._header)
            # The band owns the gesture; the table owns the shares, the rows and the persistence.
            self._header.set_split_controller(self)
            self._header.split_changed.connect(self._on_split_drag_end)
        # The plate is THIS widget's (see the class docstring): the body is transparent so one rounded fill shows
        # behind the band and the rows instead of the body's own square one.
        self._surface_token = surface_token
        #: The body is transparent over this table's rounded plate. It derives the edge ramp's colour through the
        #: toolkit helper's ancestor walk (`painted_surface_colour()` below returns the exact colour `paintEvent`
        #: fills), so no colour is threaded down here and a theme switch restates automatically. `fade_token` stays
        #: an optional host escape hatch for a plate the walk cannot see.
        self._body = QueueRowsView(self, metrics=self._metrics, surface_token=None,
                                   fade_token=fade_token,
                                   corner_radius=self.plate_radius(), painted=painted)
        if self._header is not None:
            # The band reads the ROWS' width (the body owns the scrollbar strip), so a caption stands over its own
            # column by construction; the reserve is only the fallback while no row exists.
            try:
                self._header.set_reserve(self._body.scrollbar_width() + self._body.scrollbar_gap())
                self._header.set_row_width_source(self._row_width)
                self._header.set_row_span(self._body.span())
            except Exception:
                pass
        # A QObject receiver: the connection is dropped with the widget, so a test that builds tables in a loop does not
        # accumulate callbacks on the theme singleton. A theme switch re-resolves the tokens the rows took as QColors.
        try:
            from sli_ui_toolkit.theme import ThemeManager

            ThemeManager.get_instance().theme_changed.connect(self._on_theme_changed)
        except Exception:  # pragma: no cover - a double without a theme
            pass
        self._layout.addWidget(self._body, 1)
        self._body.selection_provider = self._rows_selection
        self._body.row_hook = self._on_rows_rebuilt
        # A WINDOW change (a scroll, a resize) is not a rebuild: the rows are the same objects, only WHICH model rows
        # they stand for moved - so the previews follow the window, and the filters stay where they were installed.
        self._body.window_hook = self._on_window_changed
        # One frame cache per table: the glue injects the decoder (`set_thumb_provider`), the cache runs it on its own
        # pool and only for the rows in view. No decoder is imported here.
        self._thumbnails = QueuePreviewCache(parent=self, size=(QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX))
        self._thumbnails.key_ready.connect(self._on_preview_ready)
        self._thumbnails.key_resolved.connect(self._on_key_resolved)

        # The drag: the toolkit's ONE marquee mechanism tracks the band, the table hit-tests the rows and owns the
        # selection (the file-manager gesture the user asked for on 2026-11-22, kept because the rows are Buttons and
        # a Button's own press would otherwise be the only thing a drag did).
        self._marquee = MarqueeState(self._body.widget(), on_update=self._on_band_update,
                                     on_finish=self._on_band_finish)
        self._band = MarqueeBandWidget(self._body.viewport())
        self._band.hide()

        # The ROW DRAG (reorder): a press on a card arms it, the platform's drag distance starts it, and then the
        # ghost follows the cursor while the line states the landing. Both visuals are children (the ghost of this
        # table's window, the line of the body's viewport), never popup windows.
        self._drag_row: int | None = None
        self._drag_origin = QPoint()
        self._drag_travel: set[int] = set()
        self._dragging = False
        self._drag_landing: int | None = None
        self._ghost: _QueueDragGhost | None = None
        self._drop_line = _QueueDropLine(self._body.viewport())
        self._drop_line.set_accent(self._colors.accent)
        self._drop_line.hide()

        # The BODY keeps its own palette and builds every row from it, so the table's palette has to reach it before the
        # first row exists - a row built from the body's defaults wore no colours at all (measured 2026-12-02: the tab's
        # rows had no `hover` plate on the "..." and the folder while the card's did). After the band exists, because
        # `set_colors` restates the band's accent too.
        self.set_colors(self._colors)
        self._install_filters()
        self.setSelectionMode(selection_mode)
        self.set_visible_rows(visible_rows)
        # Restored AFTER the body exists: `set_column_split` restates every built row through it.
        if settings is not None:
            self.set_settings(settings)

    # -- the two draggable boundaries: state, restore, persistence --------------------------------------

    def set_settings(self, settings: Any) -> None:
        """Hand the table the settings owner, and restore the two saved shares on the spot.

        A host (the Render Queue tab) hands the same `Settings` the window uses; a table built bare finds it on its
        window at first show (`showEvent`), which is how the app's tab restores without the page builder having to
        thread a new argument through it.
        """
        self._settings = settings
        values = getattr(settings, "settings", None) or {}
        from ..settings.settings_store import (QUEUE_COL_SHARE_A_KEY, QUEUE_COL_SHARE_B_KEY,
                                               queue_col_share)

        a = queue_col_share(values.get(QUEUE_COL_SHARE_A_KEY, ""), QUEUE_COL_SHARE_A_KEY)
        b = queue_col_share(values.get(QUEUE_COL_SHARE_B_KEY, ""), QUEUE_COL_SHARE_B_KEY)
        if a is not None or b is not None:
            self.set_column_split(a, b)

    def settings(self) -> Any:
        """The settings owner this table reads/writes, or None (no persistence)."""
        return self._settings

    def set_column_split(self, a: float | None, b: float | None) -> None:
        """Move both boundaries without announcing or writing - the API a host or a test drives with no mouse.

        The rows and the captions both read these shares through `queue_row_columns()`, so neither can drift from the
        other, and a call during a drag (every mouse move) costs one region pass per row and no file write.
        """
        self._split_a = a
        self._split_b = b
        self._body.set_split(a, b)
        if self._header is not None:
            self._header.set_column_split(a, b)

    def column_split(self) -> tuple[float | None, float | None]:
        """The current `(a, b)` shares; `(None, None)` means the shipped geometry (never dragged)."""
        return self._split_a, self._split_b

    def _on_split_drag_end(self, a: float, b: float) -> None:
        """One completed drag: write both keys in ONE file write, then announce it to the host.

        The announced shares are ROUNDED to the four decimals written to the file, so memory and a restart agree
        exactly - no "0.338445..." here against "0.3384" in `settings.txt`.
        """
        a, b = round(float(a), 4), round(float(b), 4)
        self.set_column_split(a, b)
        settings = self._settings
        if settings is not None:
            from ..settings.settings_store import (QUEUE_COL_SHARE_A_KEY, QUEUE_COL_SHARE_B_KEY)

            settings.writeSetting(QUEUE_COL_SHARE_A_KEY, f"{a:.4f}", save=False)
            settings.writeSetting(QUEUE_COL_SHARE_B_KEY, f"{b:.4f}", save=False)
            settings.writeOutCurrentSettings()
        self.split_changed.emit(a, b)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The window owns the settings; find them once when this full-width table first becomes visible.

        The four-row card (`visible_rows` is a number) deliberately does NOT discover them: it stays on the design
        geometry, as too narrow for a saved drag to mean anything. The tab fixes its height from the layout
        (`visible_rows is None`), which is the other host.
        """
        super().showEvent(event)
        if self._settings is None and self._visible_rows is None:
            window = self.window()
            # A bare table's `window()` is ITSELF, which has a `settings()` accessor of its own: never mistake that
            # for the app's settings owner. The real owner is a separate object with a `writeOutCurrentSettings`.
            candidate = getattr(window, "settings", None) if window is not self else None
            if candidate is not None and not callable(candidate) and hasattr(candidate, "writeOutCurrentSettings"):
                self.set_settings(candidate)

    # -- the two parts a host may reach for -------------------------------------------------------------

    def _row_width(self) -> int:
        """The width a row is built at (the body's content width), or 0 while there is no row yet."""
        try:
            rows = self._body.rows()
        except Exception:
            rows = []
        for row in rows:
            width = int(row.width())
            if width > 1:
                return width
        # NO row to ask (an empty queue): 0, and the band places its captions on its own width. `body.width()` and the
        # viewport were both tried and both lie before the first layout (100 px and 90 px against a 966 px band), which
        # left the captions zero-width and unmeasurable (2026-12-09).
        return 0

    def header(self) -> "QueueHeaderStrip | None":
        """The captions band - the card puts its "all" pin on it (`set_action`)."""
        return self._header

    def body(self) -> QueueRowsView:
        """The scrolling row area (only a probe should need it; hosts use `refresh`/`set_rows`)."""
        return self._body

    # -- the frame: one rounded plate, and the air between it and the rows -----------------------------

    def _inset(self) -> int:
        """The frame's horizontal air: NONE. The span belongs to the CELLS, not to the content box.

        Narrowing the table's layout took the scrollbar's strip and the captions band in with the rows, so the bar no
        longer sat on the plate's edge (reported 2026-12-10). The body and the band keep the plate's width; the rows
        are what step in by `QUEUE_ROW_SPAN_PX`, and the band shifts its captions by the same span (its own
        `set_row_span`).
        """
        return 0

    def plate_radius(self) -> int:
        """The radius of the table's plate: THE CONTENT PLATE's number (`CONTENT_PLATE_RADIUS_PX`), scaled.

        The plate wraps content, so it takes the same corner as the log's console frame - two tabs' content plates
        read as one object (2026-12-10: the queue derived 6 from the row card while the console carried 10, and the
        corners disagreed by eye). The ROWS keep their own card radius; the plate's corners sit outside the row inset.
        """
        from sli_ui_toolkit.managers import scaled_px

        from ..layout.layout_metrics import CONTENT_PLATE_RADIUS_PX

        try:
            return max(0, int(scaled_px(CONTENT_PLATE_RADIUS_PX)))
        except Exception:  # pragma: no cover - no scale manager under a stubbed toolkit
            return max(0, int(QUEUE_ROW_RADIUS_PX))

    def _plate_colour(self) -> "QColor | None":
        """The exact colour ``paintEvent`` fills the table's rounded plate with, or ``None`` without a plate.

        Shared by the paint pass and the toolkit's edge-fade resolver
        (`painted_surface_colour`), so the ramp can never end in a
        different colour from the plate the rows sit on.
        """
        if self._surface_token is None:
            return None
        try:
            from PySide6.QtGui import QColor
            from sli_ui_toolkit.theme import ThemeManager

            colour = QColor(ThemeManager.get_instance().get_color(self._surface_token))
        except Exception:  # pragma: no cover - a table built before a palette is installed
            return None
        return colour if colour.isValid() else None

    def painted_surface_colour(self) -> "QColor | None":
        """Surface protocol consumed by the toolkit edge-fade helper.

        The transparent body's ancestor walk asks the nearest painting
        ancestor for its actual fill; this table paints its rounded plate
        itself, or is transparent (`surface_token=None`) so the walk continues
        to the card/page that paints one.
        """
        return self._plate_colour()

    def paints_plate(self) -> bool:
        """Whether this table paints its own frame (`surface_token`): the card lets ITS card paint one instead."""
        return self._surface_token is not None

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        """The table's frame: ONE rounded fill at the card's radius, behind the band and the rows.

        A `QAbstractScrollArea` cannot paint in its own paint event (Qt special-cases it), which is why the body used to
        carry the fill as a stylesheet - a SQUARE plate. This widget is a plain `QWidget`, so the plate can be the
        rounded shape the rest of the page uses, and the body is transparent over it.
        """
        super().paintEvent(event)
        colour = self._plate_colour()
        if colour is None:
            return
        from PySide6.QtGui import QPainter

        radius = self.plate_radius()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour)
            painter.drawRoundedRect(QRectF(self.rect()), float(radius), float(radius))
        finally:
            painter.end()

    @property
    def strip(self) -> "QueueHeaderStrip | None":
        """`header()` under the card's old attribute name (`infoQueueStrip`)."""
        return self._header

    # -- wiring ----------------------------------------------------------------------------------------

    def bind(self, source: QueueRowSource | None) -> None:
        """Bind the model: the SAME `QueueRowSource` the tab's painter carries.

        Two cases, one widget: the table that IS the model's own list (`RenderQueue.qlistwidget`) answers selection
        from itself, because it is where the model writes its rows; the mirrored one (the card) follows the model's
        list, so a click on either view lights both. Binding the source is also what gives a row its resolution,
        properties and status - a row never re-parses a painted line.

        `None` unbinds the model WITHOUT touching the rows: a painter that carries no source must not wipe the tab's
        names (the model writes those, not the painter).
        """
        if source is None:
            self._source = None
            self._model_list = None
            self._foreign_list = None
            self._body.detach()
            return
        self._source = source
        model_list = source.list_widget()
        foreign = model_list is not None and model_list is not self
        self._model_list = model_list
        self._body.attach(source, selected_handler=foreign)
        self._body.selection_provider = self._rows_selection
        signal = getattr(model_list, "currentRowChanged", None) if foreign else None
        if signal is not None and model_list is not self._foreign_list:
            try:
                signal.connect(self._on_foreign_selection)
                self._foreign_list = model_list
            except Exception:  # pragma: no cover - a list double without the signal
                pass
        elif not foreign:
            self._foreign_list = None
        self._body.restate()

    def attach(self, source: QueueRowSource | None) -> None:
        """`bind()` under the glue's old name (`QueueRowsView.attach`)."""
        self.bind(source)

    def source(self) -> QueueRowSource | None:
        """The model this table reads, or None - the page's handle on the task state the card describes."""
        return self._source

    def set_row_painter(self, painter) -> None:
        """A SHIM that carries the model, never a second painting path.

        The glue builds ONE painter and hands the same object to both hosts (`ProcessTab.installQueueRows`); the painter
        carries the queue it draws from (`QueueRowPainter.source`). This method takes that handle and `bind()`s it - it
        does not call the painter, does not store a paint callback and has no code path that draws a row with it. The
        object itself is kept so `row_painter()` can prove both hosts were handed the SAME one. A painter with no
        `source` binds None (see `bind`).
        """
        self._row_painter = painter
        self.bind(getattr(painter, "source", None))

    def row_painter(self):
        """The painter object the glue handed over (one factory call feeds both views)."""
        return getattr(self, "_row_painter", None)

    def set_row_tooltip_provider(self, provider) -> None:
        """The tab's tooltip provider - one provider for both views, like the painter."""
        self._body.set_row_tooltip_provider(provider)

    def row_tooltip(self, index: int) -> str:
        """The state line the glue's provider states for `index`."""
        return self._body.row_tooltip(int(index))

    # -- the thumbnails: the glue's decoder, one frame per path, off the GUI thread ---------------------

    def set_thumb_provider(self, provider) -> None:
        """Hand the rows the glue's middle-frame decoder: ``provider(path) -> QImage | None``.

        The provider is injected, never imported: a video decode needs the app's `VideoDecoder`/media imports, and a
        widget module that pulled them in at import time would drag them into every widget test. The contract is the
        frame at the file's middle (`duration / 2` in the implementing glue), capped to the row's 64x36 box, or None
        when the file is gone. Each path is decoded ONCE (the cache keeps the answer, None included), on a pool
        thread, and the row repaints its thumbnail region when the frame arrives ((measured 2026-12-02)
        while a real middle frame is available).
        """
        self._thumbnails.set_provider(provider)
        self._apply_thumbnails()

    def thumb_provider(self):
        """The decoder the glue handed over, if any."""
        return self._thumbnails.provider()

    def thumbnail_cache(self) -> "QueuePreviewCache":
        """The frame cache (a probe/test reads `frame`/`cached`; hosts only use `set_thumb_provider`)."""
        return self._thumbnails

    def _apply_thumbnails(self) -> None:
        """Ask for the picture of every row IN VIEW, and of no other row.

        `begin_window` is what makes this "on demand": the cache remembers which rows are current, so a decode queued
        for a row that scrolled away is dropped before it spends an ffmpeg call (measured 2026-12-10: the table used
        to ask for every queued file the moment the folder was added).

        The rows are asked in TWO lanes: the ones the viewport actually shows go out at the visible priority, and the
        overscan rows the window built - they are one scroll away, so they are worth a picture, but only after the
        screen is filled. One `QueuePreviewCache` serves both hosts, so the lanes are what keeps a fast scroll from
        starving the rows a person is looking at.
        """
        body = self._body
        pairs = body.indexed_rows()
        first, last = body.visible_range()
        on_screen = set(range(first, last + 1)) if first >= 0 else set()

        # ONE content lookup per row per window. The key carries `(path, mtime_ns, size)`, i.e. two stats; asking it for
        # the window and again for each frame made a 24-row window cost 232 lookups on a single scroll event (measured
        # 2026-12-10). The map built here is also what a landed frame reads: `_on_preview_ready` then costs NO lookup.
        triples = []
        window_paths = []
        for index, row in pairs:
            name = str(row.row_text().key or "")
            window_paths.append(name)
            # ONE lookup per BINDING, not per scroll: the row remembers the key its file got, and `rebind` is what
            # invalidates it (it is another file then). The key's own promise - a re-encoded file gets a new key - holds
            # for the moment the row was bound, which is when its picture is decided.
            key = getattr(row, "_preview_key", None)
            if key is None:
                # The content key is two `stat` calls. They run on the preview pool, NEVER on the GUI thread: on a
                # mounted/network input a stalled stat froze add/refresh and tab activation (the reason the key task
                # exists). A row whose key is still resolving is skipped this pass and painted when `key_resolved`
                # brings the table back here.
                key = self._thumbnails.known_key(name)
                if key is None:
                    self._thumbnails.request_key_for_path(
                        name,
                        priority=(PREVIEW_PRIORITY_VISIBLE if index in on_screen
                                  else PREVIEW_PRIORITY_BACKGROUND),
                    )
                else:
                    row._preview_key = key
            if key is not None:
                triples.append((index, row, key))
        window_index: dict[Any, list[int]] = {}
        for index, _row, key in triples:
            window_index.setdefault(key, []).append(index)
        self._window_index = window_index
        self._thumbnails.begin_window_keys([key for _index, _row, key in triples], paths=window_paths)

        # The VIEWPORT's rows are asked for now; the overscan rows one screen away only take a picture that is already
        # decoded. A decode is hundreds of milliseconds of CPU on a real file, so a first display that queued the whole
        # window at once was seconds of the machine for pictures nobody was looking at yet (see
        # `QueuePreviewCache.cached_frame_for`); they are asked for as soon as a scroll puts them on screen.
        with queue_trace.span("thumbnails"):
            for index, row, key in triples:
                if index in on_screen:
                    row.set_thumbnail(self._thumbnails.frame_for(key, priority=PREVIEW_PRIORITY_VISIBLE))
                else:
                    row.set_thumbnail(self._thumbnails.cached_frame_for(key))


    def _on_window_changed(self) -> None:
        """The built window moved (a scroll or a resize): the pictures follow the rows that are actually on screen."""
        self._apply_thumbnails()
        if self._header is not None:
            # The band's own resize ran before the rows took their new width,
            # so its captions still stand at the pre-resize columns; re-place
            # them now that `_layout_rows` has run (memoised - a pure scroll
            # re-asks with the same key and costs one comparison).
            self._header.relayout()

    def _on_key_resolved(self, key) -> None:
        """A row's content key landed off the GUI thread: remember it on the bound row and paint what can be painted."""
        try:
            path = str(getattr(key, "path", "") or "")
            for row in self._body.rows():
                if row._preview_key is None and str(row.row_text().key or "") == path:
                    row._preview_key = key
            self._apply_thumbnails()
        except Exception:  # pragma: no cover - a table torn down with a key task in flight
            pass

    def _on_preview_ready(self, key, frame) -> None:
        """A decode landed: paint the row(s) whose CURRENT content is exactly this key, drop everything else.

        The comparison is on the content key, not on the path: a row that scrolled away has been rebound to another
        file (its key differs), and a file replaced on disk has a new key. Either way the arrival is stale, and the
        row must keep showing its placeholder rather than another file's frame.
        """
        queue_trace.count("arrivals")
        queue_trace.mark()
        with queue_trace.span("arrivals"):
            for index in getattr(self, "_window_index", {}).get(key, ()):
                row = self._body.row_at(index)
                if row is not None:
                    row.set_thumbnail(frame)
                    self._body.invalidate_row(index)


    # -- the content -----------------------------------------------------------------------------------

    def set_rows(self, names) -> None:
        """The glue's one content writer: the model's names, in order. An unchanged list is a NO-OP.

        A progress tick calls this on every pass, so it must not reset the scroll position or rebuild the rows; the
        row text/status is restated by `refresh()` from the model. The names are what the caller already has (they are
        the model's own rows); a table bound to a source reads the jobs from that source.
        """
        names = [str(name) for name in (names or ())]
        if names == self._items:
            self._body.set_names(names)
            self._place_band()
            return
        self._replace_items(names, announce=False)
        self._place_band()

    def refresh(self) -> None:
        """Restate every row's live state (progress, ETA, status) WITHOUT rebuilding the rows.

        Safe from the render thread: the body posts the restating to the GUI thread instead of writing a widget from a
        worker (the old painted list only needed `update()`, which was thread-safe by construction).
        """
        self._body.refresh()

    def _place_band(self) -> None:
        """Re-place the captions on the rows' CURRENT width (the body owns the scrollbar strip).

        The band reads the row width rather than a copy of it, and the width changes when rows are rebuilt, when the
        table resizes or when the queue grows past the visible box - every one of those ends with a content write, so
        the band is re-placed from the same three places (measured 2026-12-09: the "all" pin stood six pixels right of
        the column it sits above until a rebuild happened to follow).
        """
        band = getattr(self, "_header", None)
        if band is None:
            return
        placer = getattr(band, "set_row_width_source", None)
        if callable(placer):
            try:
                placer(self._row_width)
            except Exception:
                pass

    def count(self) -> int:
        return len(self._items)

    def row_at(self, index: int) -> QueueRowButton | None:
        """The row widget at `index` (the model's position), or None."""
        return self._body.row_at(int(index))

    def row_widget(self, index: int) -> QueueRowButton | None:
        """`row_at` under the card's old name (`infoQueueRows.row_widget(i)`)."""
        return self._body.row_widget(int(index))

    def rows(self) -> list[QueueRowButton]:
        return self._body.rows()

    def row_height(self) -> int:
        return int(self._metrics.height)

    def rows_height(self) -> int:
        """The row BOX: the rows themselves plus the air they hold (four rows in the card, whatever fits in the tab)."""
        return self._body.content_height_for(len(self._items))

    def visible_rows(self) -> int:
        return self._body.visible_rows()

    def scroll_maximum(self) -> int:
        return self._body.scroll_maximum()

    def scroll_to(self, index: int) -> None:
        self._body.scroll_to(int(index))

    def rows_visible(self) -> bool:
        """Whether the rows area is shown - a table with no rows hides it and leaves the band (and the pin)."""
        return self._body.rows_area_visible()

    def itemText(self, index: int) -> str:  # noqa: N802 - QListWidget spelling
        return self._items[index] if 0 <= index < len(self._items) else ""

    # -- selection -------------------------------------------------------------------------------------

    def select(self, index: int, *, modifiers=None) -> None:
        """Select `index` the way the press that caused it meant: plain, Ctrl (toggle) or Shift (extend).

        A mirrored table (the card) does not own the model's selection: it asks the model's own list, which is what
        every context-menu action reads back.
        """
        index = int(index)
        if not 0 <= index < len(self._items) or self._suppress_click:
            return
        if self._model_list is not None and self._model_list is not self and self._source is not None:
            self._source.select(index)
            return
        mods = self._press_modifiers if modifiers is None else modifiers
        additive = bool(mods & Qt.KeyboardModifier.ControlModifier) and self._selection_mode != "single"
        extend = (bool(mods & Qt.KeyboardModifier.ShiftModifier)
                  and self._anchor is not None and self._selection_mode != "single")
        previous = self._current
        self._current = index
        if additive:
            toggled = set(self._selected)
            toggled.symmetric_difference_update({index})
            self._set_selected(toggled)
            self._anchor = index
        elif extend:
            low, high = sorted((self._anchor, index))
            self._set_selected(set(range(low, high + 1)))
        else:
            self._set_selected({index})
            self._anchor = index
        self._body.scroll_to(index)
        # A press on the row that is already current changes NOTHING, and the pane follows currentRowChanged by seeking
        # its decoder: re-emitting here made every left click on a row - the "..." included - advance the picture a
        # frame or two (measured live 2026-12-02). Only a real move is a selection.
        if index != previous:
            self.currentRowChanged.emit(index)
            self.selection_changed.emit(index)

    def selection(self) -> list[int]:
        """The selected rows, ascending - the same answer the model's `selectedRows()` gives."""
        return self.selectedRows()

    def set_selection_mode(self, mode) -> None:
        """``"single"`` (the card) or ``"extended"`` (the tab): Ctrl toggles and Shift extends in extended only;
        an air drag draws the selection band in both (the band is the widget's, the mode is the host's click policy)."""
        self.setSelectionMode(mode)

    # -- the palette / the scale / the catalogue -------------------------------------------------------

    def _on_theme_changed(self, *_args) -> None:
        """Restate the row palette from the new tokens (the rows carry QColors, not token names)."""
        self.set_colors(queue_row_colors(surface_token=getattr(self, "_surface_token", "dialog.background")))

    def set_colors(self, colors: QueueRowColors) -> None:
        self._colors = colors
        self._body.set_colors(colors)
        accent = getattr(colors, "accent", None)
        if isinstance(accent, QColor):
            self._band.set_accent(accent)
            self._marquee.set_accent(accent)
            drop_line = getattr(self, "_drop_line", None)
            if drop_line is not None:
                drop_line.set_accent(accent)

    def set_metrics(self, metrics: QueueRowMetrics) -> None:
        self._metrics = metrics
        # The frame's air is a metric too: a scale change moves the inset, and the band follows the same margin.
        self._layout.setContentsMargins(self._inset(), 0, self._inset(), 0)
        if self._header is not None:
            self._header.set_metrics(metrics)
        self._body.set_metrics(metrics)
        self._sync_height()

    def set_language(self, language: str | None) -> None:
        self._language = language
        if self._header is not None:
            self._header.set_language(language)
        self._body.set_language(language)

    def language(self) -> str | None:
        return self._language

    # -- the band and the fixed-height box -------------------------------------------------------------

    def set_action(self, action: QWidget | None) -> None:
        """Hand the band its action widget (the card's "all" pin): it is placed at the band's right edge."""
        self._action = action
        if self._header is not None:
            self._header.set_action(action)
        self._sync_height()

    def set_captions_visible(self, visible: bool) -> None:
        """The card's old switch; the table derives it from its own rows and keeps it for the page."""
        if self._header is not None:
            self._header.set_captions_visible(bool(visible) and bool(self._items))

    def captions_visible(self) -> bool:
        return bool(self._header is not None and self._header.captions_visible())

    def set_visible_rows(self, rows: int | None) -> None:
        """Fix the row box to `rows` rows (the card's four); `None` lets the layout hand it the whole height."""
        self._visible_rows = None if rows is None else max(0, int(rows))
        self._body.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
                                             if self._visible_rows is None else QSizePolicy.Policy.Fixed))
        if self._visible_rows is None:
            # Back to the layout's hand: undo a fixed box a previous host decision left on this widget.
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
        self._sync_height()

    def header_height(self) -> int:
        if self._header is None or self._header.isHidden():
            return 0
        return max(1, int(self._header.height() or self._header.heightHint()))

    def _sync_height(self) -> None:
        """Keep the parts and the host's box in step: hidden rows, the band, and a card grown by its items.

        The box is `min(items, visible_rows)` rows - grown by what the queue actually holds, capped by the
        host's limit, never padded out to the cap ((measured 2026-12-04)
        plate). The body and the card's own fixed height read the SAME number, so an overflow scrolls
        inside a box the rows fill instead of leaving a hole below the last row.
        """
        has_rows = bool(self._items)
        rows = min(len(self._items), self._visible_rows) if self._visible_rows is not None and has_rows else 0
        self._body.set_rows_visible(has_rows)
        if self._visible_rows is not None:
            if has_rows:
                self._body.setFixedHeight(self._body.content_height_for(rows))
            else:
                self._body.setMinimumHeight(0)
        if self._header is not None:
            self._header.set_captions_visible(has_rows)
            self._header.setVisible(has_rows or self._action is not None)
        if self._visible_rows is not None:
            total = self.header_height()
            if has_rows:
                total += self._body.content_height_for(rows)
            self.setFixedHeight(total)

    # -- the model's own list surface (`RenderQueue.qlistwidget`) --------------------------------------

    def setItems(self, items) -> None:  # noqa: N802 - QListWidget spelling
        """Replace the rows from the model: a `-1` announcement, exactly like the list this replaced."""
        self._replace_items([str(item) for item in items], announce=True)

    def addItem(self, text: str) -> None:  # noqa: N802
        self.insertItem(len(self._items), text)

    def addItems(self, texts) -> None:  # noqa: N802 - QListWidget spelling
        """Append several rows with ONE rebuild (`RenderQueue.add_many`).

        `insertItem` restates the body's names, and the body rebuilds every row widget when the list changes - correct
        for a single interactive insert, quadratic for a folder. Appending keeps the cursor, the selection and the
        anchor where they are, so nothing but the tail changes.
        """
        names = [str(text) for text in (texts or ())]
        if not names:
            return
        self._items.extend(names)
        self._body.set_names(self._items)
        self._sync_height()

    def insertItem(self, index: int, text: str) -> None:  # noqa: N802
        index = max(0, min(int(index), len(self._items)))
        self._items.insert(index, str(text))
        if self._current >= index:
            self._current += 1
        self._selected = {row + 1 if row >= index else row for row in self._selected}
        if self._anchor is not None and self._anchor >= index:
            self._anchor += 1
        self._body.set_names(self._items)
        self._sync_height()

    def takeItem(self, index: int) -> str | None:  # noqa: N802
        index = int(index)
        if not 0 <= index < len(self._items):
            return None
        removed = self._items.pop(index)
        self._selected.discard(index)
        self._selected = {row - 1 if row > index else row for row in self._selected}
        if self._anchor is not None and self._anchor > index:
            self._anchor -= 1
        if self._current == index:
            self._current = -1
            self.currentRowChanged.emit(-1)
        elif self._current > index:
            self._current -= 1
        self._body.set_names(self._items)
        self._sync_height()
        return removed

    def clear(self) -> None:
        self._items.clear()
        self._current = -1
        self._selected.clear()
        self._anchor = None
        self._body.set_names([])
        self._sync_height()
        self.currentRowChanged.emit(-1)

    def currentRow(self) -> int:  # noqa: N802 - QListWidget spelling
        return self._current

    def setCurrentRow(self, index: int) -> None:  # noqa: N802
        index = int(index)
        if index < -1 or index >= len(self._items):
            return
        previous_current = self._current
        self._current = index
        if index >= 0:
            self._set_selected({index})
            self._anchor = index
            self._body.scroll_to(index)
        else:
            self._set_selected(set())
            self._anchor = None
        self._body.restate()
        if index != previous_current:
            self.currentRowChanged.emit(index)

    def selectedRows(self) -> list[int]:  # noqa: N802 - QListWidget spelling
        if self._model_list is not None and self._model_list is not self and self._source is not None:
            return sorted(self._source.selected())
        return sorted(self._selected)

    def setSelectedRows(self, rows) -> None:
        wanted = {int(row) for row in rows if 0 <= int(row) < len(self._items)}
        if wanted == self._selected:
            return
        self._selected = wanted
        self._body.restate()
        self.selectionChanged.emit()
        self.selection_changed.emit(self._current)

    def selectAll(self) -> None:  # noqa: N802 - QListWidget spelling
        self.setSelectedRows(range(len(self._items)))

    def clearSelection(self) -> None:  # noqa: N802 - QListWidget spelling
        """Clear the selection where it LIVES: the MODEL's list when this table mirrors one.

        A card's rows paint what `QueueRowSource.selected()` answers, so emptying the card's own `_selected` would leave
        the selection plate on screen. The model's list is the user, and this is its own call - the same one the tab's
        Escape key makes - not a second selection mechanism.
        """
        self._anchor = None
        model_list = getattr(self, "_model_list", None)
        if model_list is not None and model_list is not self:
            clearer = getattr(model_list, "clearSelection", None)
            if callable(clearer):
                try:
                    clearer()
                except Exception:  # pragma: no cover - a list double without the call
                    pass
            self._selected = set()
            self._body.restate()
            self.selectionChanged.emit()
            self.selection_changed.emit(self._current)
            return
        self.setSelectedRows(())


    def selectedCount(self) -> int:  # noqa: N802 - QListWidget spelling
        return len(self.selectedRows())

    def selectionMode(self) -> str:  # noqa: N802 - QListWidget spelling
        return self._selection_mode

    def setSelectionMode(self, mode) -> None:  # noqa: N802 - QListWidget spelling
        """``Single``/``Multi``/``Extended`` as Qt enums or strings; anything unrecognised means single."""
        name = getattr(mode, "name", None) or str(mode)
        name = name.lower().replace("selection", "")
        self._selection_mode = name if name in ("single", "multi", "extended") else "single"
        if self._selection_mode == "single" and len(self._selected) > 1:
            keep = self._current if self._current in self._selected else max(self._selected)
            self._selected = {keep}
        self._body.restate()

    def update(self, *args) -> None:
        """`QWidget.update()` is the app's "repaint the queue" call (`ProcessTab.refreshQueueRows`, `job:` in the
        capture channel). A painted list re-read the model on a repaint; Button rows carry their own text, so an
        explicit repaint restates them first - otherwise the state the model just changed would not reach the plate.
        """
        if not args and not getattr(self, "_refreshing", True) and getattr(self, "_body", None) is not None:
            self._refreshing = True
            try:
                self.refresh()
            finally:
                self._refreshing = False
        super().update(*args)

    # -- internals -------------------------------------------------------------------------------------

    def _replace_items(self, names: list[str], *, announce: bool) -> None:
        changed = names != self._items
        self._items = list(names)
        self._current = -1
        self._selected.clear()
        self._anchor = None
        if changed or announce:
            self._body.set_names(self._items)
        self._sync_height()
        if announce:
            self.currentRowChanged.emit(-1)

    def _rows_selection(self) -> set[int]:
        """What the rows paint as selected: this table's own when it IS the model's list, the model's otherwise."""
        model_list = getattr(self, "_model_list", None)
        if model_list is None or model_list is self:
            return set(self._selected)
        if self._source is None:
            return set()
        return {int(row) for row in self._source.selected()}

    def _set_selected(self, rows) -> None:
        wanted = {int(row) for row in rows if 0 <= int(row) < len(self._items)}
        if wanted == self._selected:
            return
        self._selected = wanted
        self._body.restate()
        self.selectionChanged.emit()

    def _on_foreign_selection(self, row: int = -1) -> None:
        """The model's own list moved its cursor: restate the mirrored rows and announce it under the table's API."""
        self._body.restate()
        self.selection_changed.emit(int(row))

    def _install_filters(self) -> None:
        for target in (self._body, self._body.viewport(), self._body.widget()):
            if target is not None:
                target.installEventFilter(self)

    def _on_rows_rebuilt(self) -> None:
        """A row WIDGET was created: watch it for the press that starts a band, and for its right click.

        Called only when the view created a widget (never on a scroll: a rebound row keeps its filters), and idempotent
        anyway - the view may announce a batch that still contains rows wired by an earlier batch, and a second
        `rightClicked` connection would emit the queue menu twice for one press.
        """
        for row in self._body.rows():
            if getattr(row, "_queue_wired", False):
                continue
            row.installEventFilter(self)
            # A pooled row keeps its owner across a rebind; a fresh one needs it before its arrow keys can answer.
            row.set_key_owner(self)
            try:
                row.rightClicked.connect(self._on_row_right_clicked)
            except Exception:  # pragma: no cover - a row double without the signal
                pass
            row._queue_wired = True
        # The pictures are asked for by the WINDOW hook, which runs on every window refresh - including this one
        # (`_refresh_window` calls it after `row_hook`). Asking here as well built the same window twice per scroll
        # (measured 2026-12-10), for the same answer.
        # ... and a new row has a new WIDTH: the captions band reads the rows' width, so it must re-place after a
        # rebuild or it keeps the width of the row that is gone (measured 2026-12-09: the "all" pin stood six pixels
        # right of the column it sits above).
        band = getattr(self, "_header", None)
        if band is not None and callable(getattr(band, "set_row_width_source", None)):
            band.set_row_width_source(self._row_width)


    # -- the gestures (press / band / context menu / keyboard) ----------------------------------------

    def eventFilter(self, watched, event) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Resize:
            # The body owns the scrollbar strip, so its width is the row's width: a resize re-places the captions.
            self._place_band()
            return False
        if etype == QEvent.Type.MouseButtonPress:
            self._press_modifiers = event.modifiers()
            self._suppress_click = False
            if event.button() == Qt.MouseButton.LeftButton:
                pos = self._content_pos(event)
                index = self._index_at(pos)
                additive = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                # The WHOLE air is the list's "click nothing" - the gap between two cards, the cells' span, the inset
                # above the first one and the empty tail - so one press there takes the selection off (reported
                # 2026-12-10). Only the empty tail below the rows did that before, and a click between two cards left
                # the plate behind. Ctrl keeps it: an additive press in the air is still a press on the list.
                if index is None and not additive:
                    # `clearSelection()` is the model's own call - see its docstring.
                    self.clearSelection()
                # A press ON a row belongs to that row (select it, open it, drag it as a file) - the ruler only starts
                # in the air: the cells' span, the gap between two cards, the inset above the first one or the empty
                # tail (reported 2026-12-10: a drag from a cell painted a band over its neighbours). The band itself
                # is mode-independent (the card is the same widget as the tab; only its click semantics are single),
                # so an air drag draws the selection band on the card too (2026-12-13).
                if index is None:
                    self._band_base = set(self._selected) if additive else set()
                    self._band_additive = additive
                    self._marquee.start(pos)
                # ... and a press ON a card ARMS the row drag: the platform's distance decides whether it was a click.
                self._arm_drag(index, pos)
            elif event.button() == Qt.MouseButton.RightButton:
                # A right press outside the selection moves it to the row under the cursor (file-manager behaviour),
                # so the menu acts on what the user pointed at - and, like the list this replaced, it does NOT
                # announce a selection: a right click opens a menu, it does not open the file in the pane. A right
                # press INSIDE a multi-selection must keep it: the menu's actions read `selectedRows`, and collapsing
                # there left one row for Pause/Cancel/Remove (defect 5, 2026-12-08).
                index = self._index_at(self._content_pos(event))
                if index is not None and index not in self.selectedRows():
                    self._current = index
                    self._anchor = index
                    self._selected = {index}
                    self._body.restate()
            return False
        if etype == QEvent.Type.MouseButtonDblClick:
            index = self._index_at(self._content_pos(event))
            if index is not None:
                self.row_activated.emit(index)
                return True
            return False
        if etype == QEvent.Type.ContextMenu:
            # Consumed: the row's own `rightClicked` is the ONE path that emits the menu, so the platform event
            # cannot produce a second one.
            return True
        if etype == QEvent.Type.MouseMove:
            # The move events of the PRESSED row arrive here (the table filters every row), so the drag costs no second
            # mechanism: the press armed it, the platform's distance starts it, and from then on the ghost follows the
            # cursor and the line states the landing. The move is NOT swallowed - the card still paints its hover.
            if self._drag_row is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                if not self._dragging:
                    self._maybe_start_drag(event.globalPosition().toPoint())
                if self._dragging:
                    self._update_drag(event.globalPosition().toPoint())
            return False
        if etype == QEvent.Type.MouseButtonRelease:
            if self._dragging:
                self._finish_drag()
            self._drag_row = None
            return False
        return False

    # -- the row drag: a ghost under the cursor and a line at the landing ---------------------------------

    def _arm_drag(self, index: int | None, pos: QPoint) -> None:
        """Remember what a press could drag; nothing is shown until the pointer leaves the click."""
        self._drag_row = index
        self._drag_origin = QPoint(pos)
        self._drag_travel = set()
        self._dragging = False
        self._drag_landing = None

    def _drag_rows(self) -> set[int]:
        """What travels: the whole selection when the press landed inside it, else only the pressed row."""
        row = self._drag_row
        if row is None:
            return set()
        selection = {int(item) for item in self._rows_selection()}
        if row in selection and len(selection) > 1:
            return selection
        return {int(row)}

    def _can_reorder(self) -> bool:
        """Rows move even while a pass runs - except the rendering row itself, which is
        anchored while its pass runs (the model refuses it too, so no ghost for a no-op)."""
        queue = getattr(self._source, "queue", None) if self._source is not None else None
        try:
            items = queue.getQueue() if queue is not None else []
            return not any(
                0 <= row < len(items)
                and getattr(getattr(items[row], "state", None), "status", "pending") == "rendering"
                for row in self._drag_rows()
            )
        except Exception:  # pragma: no cover - a model double without the queue surface
            return True

    def _maybe_start_drag(self, global_pos: QPoint) -> None:
        if self._drag_row is None or self._dragging or not self._can_reorder():
            return
        from PySide6.QtWidgets import QApplication as _QA

        content = self._body.widget()
        origin = content.mapToGlobal(self._drag_origin) if content is not None else QPoint()
        if (QPoint(global_pos) - origin).manhattanLength() < int(_QA.startDragDistance()):
            return
        self._dragging = True
        self._drag_travel = self._drag_rows()
        # The release of a real drag must not collapse the selection to the row it started on (the row would handle it
        # as a plain click), and a band that was still on screen belongs to the gesture that already ended.
        self._suppress_click = True
        self._band.set_active(False)
        self._show_ghost(global_pos)

    def _show_ghost(self, global_pos: QPoint) -> None:
        rows = sorted(self._drag_travel)
        host = self.window() or self
        if self._ghost is None or self._ghost.parentWidget() is not host:
            self._drop_ghost()
            self._ghost = _QueueDragGhost(host)
        count = len(rows)
        title = ""
        if count == 1:
            index = rows[0]
            title = _row_file_name(self._items[index]) if 0 <= index < len(self._items) else ""
        pixmap = _queue_drag_ghost_pixmap(title, max(1, count), self._metrics, self._colors)
        self._ghost.set_pixmap(pixmap)
        self._ghost.place(global_pos)

    def _update_drag(self, global_pos: QPoint) -> None:
        self._autoscroll_drag(global_pos)
        if self._ghost is not None:
            self._ghost.place(global_pos)
        viewport = self._body.viewport()
        self._show_drop_line(viewport.mapFromGlobal(QPoint(global_pos)))

    def _autoscroll_drag(self, global_pos: QPoint) -> None:
        """Scroll when the cursor reaches the list's edge: a row dragged past the window must keep travelling."""
        from sli_ui_toolkit.managers import scaled_px

        bar = self._body.verticalScrollBar()
        viewport = self._body.viewport()
        local = viewport.mapFromGlobal(QPoint(global_pos))
        edge = max(1, int(scaled_px(QUEUE_DRAG_EDGE_PX)))
        step = max(1, self._body.row_pitch() // 2)
        if local.y() < edge:
            bar.setValue(max(bar.minimum(), int(bar.value()) - step))
        elif local.y() > viewport.height() - edge:
            bar.setValue(min(bar.maximum(), int(bar.value()) + step))

    def _landing_index(self, viewport_y: int) -> int:
        """The insertion slot under a VIEWPORT y: the number of cards whose vertical middle is above the cursor.

        Slot `i` means "in front of row i", `len(items)` means "behind the last row" - the same convention the model's
        `move_rows_to` takes, so no arithmetic happens between the picture and the move.
        """
        content_y = int(viewport_y) + int(self._body.verticalScrollBar().value())
        body = self._body
        half = self.row_height() // 2
        total = len(self._items)
        landing = 0
        while landing < total and content_y > body.row_top(landing) + half:
            landing += 1
        return landing

    def _show_drop_line(self, viewport_pos: QPoint) -> None:
        """Paint the landing as a line in the GAP it belongs to; hide it when the block would not move."""
        from sli_ui_toolkit.managers import scaled_px

        total = len(self._items)
        if total <= 0 or not self._drag_travel:
            self._drag_landing = None
            self._drop_line.hide()
            return
        landing = self._landing_index(viewport_pos.y())
        block = sorted(int(row) for row in self._drag_travel)
        # A landing at either end of the block's own span leaves every row where it is: show nothing, because a line
        # there would promise a move the release does not make.
        if block[0] <= landing <= block[-1] + 1:
            self._drag_landing = None
            self._drop_line.hide()
            return
        self._drag_landing = landing
        gap = max(1, self._body.row_gap())
        if landing < total:
            top = self._body.row_top(landing) - gap // 2
        else:
            top = self._body.row_top(total - 1) + self.row_height() + gap // 2
        thickness = max(1, int(scaled_px(QUEUE_DROP_LINE_PX)))
        span = self._body.span()
        width = max(0, self._body._row_width_px())
        y = top - int(self._body.verticalScrollBar().value())
        self._drop_line.set_line(QRect(span, y - thickness // 2, width, thickness))

    def _finish_drag(self) -> None:
        """Drop: the block lands where the line stood, through the MODEL's own order (never a second list)."""
        landing = self._drag_landing
        rows = sorted(self._drag_travel)
        self._drop_ghost()
        self._drop_line.hide()
        self._dragging = False
        self._drag_row = None
        self._drag_travel = set()
        self._drag_landing = None
        if landing is None or not rows or self._source is None:
            return
        mover = getattr(self._source, "move_rows", None)
        if not callable(mover):
            return
        try:
            mover(rows, int(landing))
        except Exception:  # pragma: no cover - a model that refuses the gesture
            pass

    def _drop_ghost(self) -> None:
        ghost, self._ghost = self._ghost, None
        if ghost is not None:
            try:
                ghost.hide()
                ghost.deleteLater()
            except RuntimeError:  # pragma: no cover - a ghost already collected with its window
                pass

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        # A page that goes away mid-drag must not leave the ghost and the line floating on the window.
        if self._dragging:
            self._drop_ghost()
            self._drop_line.hide()
            self._dragging = False
            self._drag_row = None
            self._drag_travel = set()
            self._drag_landing = None
        super().hideEvent(event)

    def _on_row_right_clicked(self) -> None:
        """A right click on a row OPENS THE MENU FOR THAT ROW: the row under the cursor is selected first.

        The menu's Pause/Cancel/Remove act on the selection (`queue_menu_entries` reads `selectedRows`), and a right
        click used to arrive without touching it - so right-clicking an unselected row opened the menu with the
        transport rows disabled and every action aimed at somebody else's row ((measured 2026-12-03)
        rows "missing" from the menu). The card's `open_menu` always selected first; this is the tab's half of the
        same rule.
        """
        from PySide6.QtGui import QCursor

        point = self.mapFromGlobal(QCursor.pos())
        try:
            content = self._body.widget().mapFromGlobal(QCursor.pos())
        except Exception:  # pragma: no cover - a body whose content widget is gone
            content = point
        index = self._index_at(content)
        if index is not None and index not in self.selectedRows():
            # Select ONLY a row that is not already part of the selection. A right click on one of several selected
            # rows used to call `select(index)` unconditionally, which is a plain press and collapsed the block to
            # the clicked row before the menu opened - so Pause/Cancel/Remove acted on one row, not the selection
            # (defect 5, 2026-12-08). The menu reads `selectedRows`, so the selection is the menu's subject.
            self.select(index)
        # A right-click menu's subject is the SELECTION (the existing contract). Clear any kebab-row subject left by
        # an earlier "..." open so this request cannot inherit it.
        try:
            self._last_queue_menu_row = None
            self._last_queue_menu_anchor = None
        except Exception:  # pragma: no cover - a list double without attribute writes
            pass
        self._emit_context_menu(point)

    def _emit_context_menu(self, point: QPoint) -> None:
        point = QPoint(point)
        # The signal `ProcessTab.installQueueMenu` connects to - the old list's spelling, emitted on purpose (this is
        # the compat surface, and the card's "..." region reaches the menu through `QueueRowSource.open_menu`).
        # `context_menu_requested` mirrors it (wired in `__init__`), so there is one emission, whichever path asked.
        self.customContextMenuRequested.emit(point)

    def _content_pos(self, event) -> QPoint:
        try:
            return self._body.widget().mapFromGlobal(event.globalPosition().toPoint())
        except Exception:  # pragma: no cover - a body whose content widget is gone
            return QPoint(0, 0)

    def _index_at(self, pos: QPoint) -> int | None:
        """The MODEL row under a content-space point, or None in the air (the inset and every gap).

        The body owns the arithmetic: rows sit on a PITCH (row + gap) inside the content inset, so a press between two
        cards is nobody's row - which is what lets a rubber band start there.
        """
        if not self._items:
            return None
        index = self._body.index_at(pos.y())
        if index is None or not 0 <= index < len(self._items):
            return None
        # The card is a BOX, not a row of pixels: a press in the cells' span or between two cards is air, so a drag can
        # start there (reported 2026-12-10) and a click there selects nothing.
        span = self._body.span()
        if not (span <= pos.x() < span + self._body._row_width_px()):
            return None
        return index

    def _rows_touched_by(self, rect: QRect) -> set[int]:
        """The rows the band's box actually COVERS (a zero-height band still takes the row under it).

        It used to fall back to the first and last row whenever an end of the band was outside a card, so a drag that
        began in the air above the list selected everything from the top down - "all the cells in one direction"
        (reported 2026-12-10). The band is a rectangle now: a row is touched when its own box overlaps the band's
        vertical span, and a band that reaches no row touches nothing.
        """
        if rect.isEmpty() or not rect.isValid():
            return set()
        total = len(self._items)
        if total <= 0:
            return set()
        top, bottom = sorted((int(rect.top()), int(rect.bottom())))
        inset, pitch, height = self._body.content_inset(), self._body.row_pitch(), self.row_height()
        if bottom < inset:
            return set()                     # the whole band lives in the air above the first card
        first = max(0, (top - inset) // max(1, pitch))
        last = min(total - 1, (bottom - inset) // max(1, pitch))
        touched = set()
        for index in range(first, last + 1):
            row_top = self._body.row_top(index)
            if row_top + height > top and row_top <= bottom:
                touched.add(index)
        return touched

    def _show_band(self, rect: QRect) -> None:
        """Paint the drag band, CLIPPED to the list's viewport - it never draws outside the visible area.

        (measured 2026-12-02)
        выделения умеет выходить за пределы видимой области"*. The band is a child of the body's viewport, but its rect
        came straight from the drag's own points, so a drag that left the viewport asked the widget to cover the page
        around the list. the sibling app's rule is the one copied here: the BAND's geometry is the drag rect intersected with
        the viewport rect. The SELECTION is untouched - `_on_band_update`/`_on_band_finish` hit-test the raw rect, so a
        drag past the edge still selects every row it passed.
        """
        if rect.isEmpty() or not rect.isValid():
            self._band.set_active(False)
            return
        vertical = int(self._body.verticalScrollBar().value())
        horizontal = int(self._body.horizontalScrollBar().value())
        self._band.set_active(True)
        viewport = QRect(self._body.viewport().rect())
        self._band.set_band(QRect(rect).translated(-horizontal, -vertical).intersected(viewport))

    def _on_band_update(self, rect: QRect) -> None:
        self._show_band(rect)
        # A press alone must not touch the selection: the click logic already decided it (a Ctrl+click toggles a row
        # OFF, and re-applying the one-pixel band would put it back). The threshold is the PLATFORM's drag distance, not
        # three pixels: a click that wobbled by four selected a whole range, which is how "several rows got selected
        # without shift" (user's report, 2026-12-09).
        from PySide6.QtWidgets import QApplication as _QA

        minimum = int(_QA.startDragDistance())
        if rect.width() < minimum and rect.height() < minimum:
            return
        touched = set(self._band_base) if self._band_additive else set()
        touched.update(self._rows_touched_by(rect))
        self._set_selected(touched)
        self._sync_band_to_model(touched)

    def _sync_band_to_model(self, touched: set[int]) -> None:
        """Land a band's selection in the MODEL's list when this table only mirrors it (the card).

        The tab IS the model's list, so its local `_selected` IS the model selection and its plates follow
        the band live. The card's plates read the model through its source, so a band that only writes the
        card's local set shows nothing during the drag and a stale plate after it (measured live
        2026-12-13) - hence the sync on every update, not just at finish. `setSelectedRows` does not move
        the model's cursor, so this does not seek the preview per move; that follows `currentRowChanged`.
        The restate is ours to make: the sync announces `selectionChanged`, not the `currentRowChanged`
        this card rides for foreign restates.
        """
        if self._source is not None and self._model_list is not None and self._model_list is not self:
            self._source.set_selected(touched)
            self._body.restate()

    def _on_band_finish(self, rect: QRect) -> None:
        """Commit the band; a tiny drag is a CLICK and leaves the press-time selection alone."""
        from PySide6.QtWidgets import QApplication as _QA

        minimum = int(_QA.startDragDistance())
        if rect.width() >= minimum or rect.height() >= minimum:
            touched = set(self._band_base) if self._band_additive else set()
            touched.update(self._rows_touched_by(rect))
            self._set_selected(touched)
            self._sync_band_to_model(touched)
            # The row that took the press still gets its release and would collapse the band to one row.
            self._suppress_click = True
        self._band.set_active(False)
        self._band_base = set()
        self._band_additive = False

    def move_current(self, index: int, *, extend: bool = False) -> None:
        """Move the cursor to `index` for a row's key, extending from the anchor when Shift is held.

        Only the focused row calls this (see `_queue_row_key`). A mirrored table (the video-info card) has no
        selection of its own - it asks the model's list through `select()`, exactly as a click does - so both hosts
        keep one selection path.
        """
        index = int(index)
        if not 0 <= index < len(self._items):
            return
        if self._model_list is not None and self._model_list is not self:
            modifiers = Qt.KeyboardModifier.ShiftModifier if extend else Qt.KeyboardModifier.NoModifier
            self.select(index, modifiers=modifiers)
            return
        if extend and self._anchor is not None:
            self._current = index
            low, high = sorted((self._anchor, index))
            self._set_selected(set(range(low, high + 1)))
            self.currentRowChanged.emit(index)
            return
        self.setCurrentRow(index)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Ctrl+A stays a table command; the row walk and Escape now belong to the FOCUSED row.

        Leaving Up/Down/Escape unaccepted here is deliberate: a row at its edge has already said `event.ignore()`,
        and the table must not turn that refusal back into a scroll or a selection clear.
        """
        key = event.key()
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_A:
            if self._selection_mode != "single":
                self.selectAll()
                event.accept()
                return
        super().keyPressEvent(event)


def render_queue(rows: int | None = None, *, parent: QWidget | None = None,
                 selection_mode: str = "extended", header: bool = True,
                 surface_token: str | None = "dialog.background",
                 fade_token: str | None = None,
                 painted: bool | None = None, settings: Any = None) -> RenderQueueTable:
    """Build THE render-queue widget: one class, one place its box is stated (defect 4, 2026-12-08).

    `rows` is how many rows are visible before the scrollbar, not a cap on the queue: `None` lets the table take the
    height its rows need (the Render Queue tab's page), a number fixes the box to that many rows and the rest scroll
    (the video-info card's four). Both hosts used to restate the constructor's arguments - metrics, selection mode,
    surface - and a change had to be made in each; a host now says only which box it wants.

    Keyword-only on purpose: `rows` is the one thing a caller usually decides, and a bare `True` in the first
    positional slot would be a header toggle nobody means.
    """
    return RenderQueueTable(parent, metrics=QueueRowMetrics.resolve(), header=header,
                            selection_mode=selection_mode, visible_rows=rows,
                            surface_token=surface_token, fade_token=fade_token,
                            painted=painted, settings=settings)
