"""Design geometry, painted-region ids, caption keys and glyph paths for the queue table package."""

from __future__ import annotations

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


#: The properties line: each stage entry carries a coloured dot on its LEFT (the HTML cell wraps the dot
#: glyph in a span coloured from `QueueRowText.props_accents`), entries are separated by plain spaces - no arrows -
#: and the output container is set off by a middle dot.
QUEUE_PROPS_DOT = "\u25cf"
QUEUE_PROPS_ITEM_GAP = "  "
QUEUE_PROPS_CONTAINER_SEP = " \u00b7 "
