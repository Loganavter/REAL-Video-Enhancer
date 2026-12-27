"""Queue table widget package: render-queue rows, header, scrolling view and table widget.

Public widget-level surface only; implementation modules hold the details.
"""

from __future__ import annotations

from .constants import (
    QUEUE_BADGE_RADIUS_PX,
    QUEUE_CAPTION_EXPORTS,
    QUEUE_CAPTION_PROPERTIES,
    QUEUE_CAPTION_STATUS,
    QUEUE_CONTENT_INSET_PX,
    QUEUE_REGION_BADGE,
    QUEUE_REGION_MENU,
    QUEUE_REGION_PATH,
    QUEUE_REGION_PATH_ICON,
    QUEUE_REGION_PLATE,
    QUEUE_REGION_PROPS,
    QUEUE_REGION_STATUS,
    QUEUE_REGION_THUMB,
    QUEUE_REGION_TITLE,
    QUEUE_ROW_GAP_PX,
    QUEUE_ROW_GROUP,
    QUEUE_ROW_RADIUS_PX,
    QUEUE_ROW_SPAN_PX,
    QUEUE_THUMB_H_PX,
    QUEUE_THUMB_W_PX,
)

from .metrics import (
    QueueRowMetrics,
    queue_row_columns,
)

from .text import (
    QueueRowText,
    queue_row_properties,
    queue_row_status,
    queue_row_text,
)

from .colors import (
    QueueRowColors,
    queue_row_colors,
)

from .adapter import (
    QueueRowSource,
    queue_row_painter,
    queue_tooltip,
)

from .row import (
    QueueRowButton,
)

from .view import (
    VISIBLE_RANGE_OVERSCAN_SCREENS,
    PAINTED_ROWS,
)

from .header import (
    QueueHeaderStrip,
)

from .table import (
    RenderQueueTable,
    render_queue,
)

__all__ = [
    "QUEUE_BADGE_RADIUS_PX",
    "QUEUE_CAPTION_EXPORTS",
    "QUEUE_CAPTION_PROPERTIES",
    "QUEUE_CAPTION_STATUS",
    "QUEUE_CONTENT_INSET_PX",
    "QUEUE_REGION_BADGE",
    "QUEUE_REGION_MENU",
    "QUEUE_REGION_PATH",
    "QUEUE_REGION_PATH_ICON",
    "QUEUE_REGION_PLATE",
    "QUEUE_REGION_PROPS",
    "QUEUE_REGION_STATUS",
    "QUEUE_REGION_THUMB",
    "QUEUE_REGION_TITLE",
    "QUEUE_ROW_GAP_PX",
    "QUEUE_ROW_GROUP",
    "QUEUE_ROW_RADIUS_PX",
    "QUEUE_ROW_SPAN_PX",
    "QUEUE_THUMB_H_PX",
    "QUEUE_THUMB_W_PX",
    "QueueRowMetrics",
    "queue_row_columns",
    "QueueRowText",
    "queue_row_properties",
    "queue_row_status",
    "queue_row_text",
    "QueueRowColors",
    "queue_row_colors",
    "QueueRowSource",
    "queue_row_painter",
    "queue_tooltip",
    "QueueRowButton",
    "VISIBLE_RANGE_OVERSCAN_SCREENS",
    "PAINTED_ROWS",
    "QueueHeaderStrip",
    "RenderQueueTable",
    "render_queue",
]
