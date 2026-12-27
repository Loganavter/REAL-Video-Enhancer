"""Compatibility shim: the combo height policy lives in ``src.ui.layout.combo_policy``."""

from __future__ import annotations

from ..layout.combo_policy import COMBO_HEIGHT_PX, apply_combo_height

__all__ = ["COMBO_HEIGHT_PX", "apply_combo_height"]
