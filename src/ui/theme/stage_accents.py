"""Per-stage accent colours shared by the tile deck, the ribbon and the queue row.

The values come from the mockup's per-stage accents (`projects/rve/docs/design/mockups/tiles/tiles(1).html`);
they are strings (not QColor) so no module-level QColor is constructed at import time.
"""

from __future__ import annotations

#: Tile-id -> accent hex.
STAGE_ACCENTS: dict[str, str] = {
    "interpolate": "#f59e0b",
    "decompress": "#0ea5e9",
    "denoise": "#a855f7",
    "deblur": "#10b981",
    "upscale": "#f43f5e",
}

#: Catalogue stage key (what the ribbon and the queue row name) -> tile id.
_STAGE_KEY_TO_TILE: dict[str, str] = {
    "Interpolate": "interpolate",
    "Decompress": "decompress",
    "Denoise": "denoise",
    "Deblur": "deblur",
    "Upscale": "upscale",
}


def stage_accent(stage_key: str) -> str | None:
    """Accent hex for a catalogue stage key (`Denoise`, ...), or the tile id itself, or None if unknown."""
    return STAGE_ACCENTS.get(_STAGE_KEY_TO_TILE.get(stage_key, stage_key))
