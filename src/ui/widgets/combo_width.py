"""Compatibility shim: the combo width cap policy lives in ``src.ui.layout.combo_policy``."""

from __future__ import annotations

from ..layout.combo_policy import (
    _RowWidthCap,
    _pane_anchor,
    _pane_content_width,
    cap_combo_to_row,
)

__all__ = ["_RowWidthCap", "_pane_anchor", "_pane_content_width", "cap_combo_to_row"]
