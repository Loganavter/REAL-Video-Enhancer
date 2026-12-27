"""Queue row geometry: the resolved metrics and the column decision shared by rows and captions."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRectF

from .constants import (
    QUEUE_BADGE_FONT_PX,
    QUEUE_BADGE_GAP_PX,
    QUEUE_BADGE_PAD_PX,
    QUEUE_BADGE_RADIUS_PX,
    QUEUE_BADGE_SIZE_PX,
    QUEUE_COLUMN_GAP_PX,
    QUEUE_MENU_ICON_PX,
    QUEUE_MENU_W_PX,
    QUEUE_META_FONT_PX,
    QUEUE_PATH_GAP_PX,
    QUEUE_PATH_ICON_PX,
    QUEUE_PATH_MIN_PX,
    QUEUE_PROPS_MIN_PX,
    QUEUE_REGION_BADGE,
    QUEUE_REGION_GAP_PX,
    QUEUE_REGION_MENU,
    QUEUE_REGION_PAD_PX,
    QUEUE_REGION_PATH,
    QUEUE_REGION_PATH_ICON,
    QUEUE_REGION_PROPS,
    QUEUE_REGION_STATUS,
    QUEUE_REGION_THUMB,
    QUEUE_REGION_TITLE,
    QUEUE_ROW_HEIGHT_PX,
    QUEUE_ROW_INSET_PX,
    QUEUE_STATUS_FONT_PX,
    QUEUE_STATUS_GAP_PX,
    QUEUE_STATUS_W_PX,
    QUEUE_THUMB_H_PX,
    QUEUE_THUMB_ICON_PX,
    QUEUE_THUMB_RADIUS_PX,
    QUEUE_THUMB_W_PX,
    QUEUE_TITLE_FONT_PX,
    QUEUE_TITLE_MIN_PX,
    QUEUE_TITLE_SHARE,
)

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

        from ...theme.toolkit_boot import MONO_ROLE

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
