"""Compatibility shim: `stage_cards` moved to `src/ui/pages/stage_cards.py`.

Import from the moved module; this path only re-exports its surface.
"""

from ..pages.stage_cards import STAGE_CARDS, keep_stage_cards_operable

__all__ = ["STAGE_CARDS", "keep_stage_cards_operable"]
