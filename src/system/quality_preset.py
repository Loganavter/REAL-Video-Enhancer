"""Single source of truth for whether the Fast/Best quality preset applies.

Fast selects the int8 body instead of the fp16 engine. That body is only wired into the whole-frame
Compact upsample path of the PyTorch/TensorRT backends, so a Fast/Best picker is meaningful only when
all of the following hold:

* the card can run the int8 kernels (Ampere+ NVIDIA + Triton, checked by ``GPUDetect.int8_body_available``);
* the backend is PyTorch or TensorRT (NCNN/ONNX ignore the preset);
* tiling is off (the int8 body is never used on the tiled branch);
* the selected upscale model is a Compact architecture (``Int8Body`` needs ``model.body``).

Everything that shows, hides or clamps the preset goes through :func:`quality_preset_applicability`.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Backends whose upscale path can run the int8 body.
INT8_BACKENDS = frozenset({"pytorch", "tensorrt"})


@dataclass(frozen=True)
class QualityPresetAvailability:
    available: bool
    reason: str = ""


def backend_token(backend: str) -> str:
    """The first word of the backend combo label ("pytorch (cuda)" -> "pytorch"), like ``getModels``."""
    text = str(backend or "").strip()
    return text.split(" ", 1)[0].strip().lower() if text else ""


def architecture_supports_int8(architecture: str) -> bool:
    """True for the Compact family: the only architecture ``Int8Body`` can wrap."""
    return "compact" in str(architecture or "").lower()


def quality_preset_applicability(
    *,
    card_available: bool,
    card_reason: str = "",
    backend: str = "",
    architecture: str = "",
    tiling_enabled: bool = False,
) -> QualityPresetAvailability:
    """Decide whether the Fast/Best row is applicable for this configuration."""
    if not card_available:
        return QualityPresetAvailability(
            False, str(card_reason or "int8 body is unavailable on this card")
        )
    token = backend_token(backend)
    if token not in INT8_BACKENDS:
        return QualityPresetAvailability(
            False,
            f"the {token or 'selected'} backend does not run the int8 body "
            "(only PyTorch and TensorRT do)",
        )
    if tiling_enabled:
        return QualityPresetAvailability(
            False,
            "tiling renders tiles; the int8 body is wired into the whole-frame path only",
        )
    if not architecture:
        return QualityPresetAvailability(
            False, "the selected upscale model architecture is unknown"
        )
    if not architecture_supports_int8(architecture):
        return QualityPresetAvailability(
            False,
            f"model architecture {architecture} is not a Compact int8-body model",
        )
    return QualityPresetAvailability(True, "")


def upscale_model_architecture(model_name: str, backend: str) -> str:
    """The selected upscale model's architecture, catalog or measured for a custom file."""
    name = str(model_name or "").strip()
    backend_text = str(backend or "").strip()
    if not name or not backend_text:
        return ""
    from ..models.ModelHandler import model_facts

    facts = model_facts("upscale", name, backend_text)
    if facts is None:
        return ""
    if facts.arch and facts.arch != "custom":
        return facts.arch
    return facts.architecture
