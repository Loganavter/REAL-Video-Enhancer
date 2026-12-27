"""Compatibility shim: `quality_preset` moved to `src.system.quality_preset` (Qt-free exit).

Import from `src.system.quality_preset`; this module only re-exports the former path's names.
"""

from ..system.quality_preset import (
    INT8_BACKENDS as INT8_BACKENDS,
    QualityPresetAvailability as QualityPresetAvailability,
    architecture_supports_int8 as architecture_supports_int8,
    backend_token as backend_token,
    quality_preset_applicability as quality_preset_applicability,
    upscale_model_architecture as upscale_model_architecture,
)

__all__ = [
    "INT8_BACKENDS",
    "QualityPresetAvailability",
    "backend_token",
    "architecture_supports_int8",
    "quality_preset_applicability",
    "upscale_model_architecture",
]
