from __future__ import annotations

from .registry import ArchRegistry, ArchSupport

MAIN_REGISTRY = ArchRegistry()
"""
The main architecture registry of spandrel.

Modifying this registry will affect all `ModelLoader` instances without a custom registry.
"""

# (architecture id, architecture display name override or None)
# The module is `..architectures.<id>` and the class is `<id>Arch`.
# Entries are resolved on first detection/load, so plain imports never load a
# concrete architecture package.
_MAIN_ARCHITECTURES: tuple[tuple[str, str | None], ...] = (
    ("ArtCNN", "ArtCNN"),
    ("Compact", "RealESRGAN Compact"),
    ("SwiftSRGAN", "Swift-SRGAN"),
    ("HAT", None),
    ("GRL", None),
    ("Swin2SR", None),
    ("SwinIR", None),
    ("GFPGAN", None),
    ("RestoreFormer", None),
    ("LaMa", None),
    ("OmniSR", None),
    ("SCUNet", None),
    ("FBCNN", None),
    ("Uformer", None),
    ("RGT", None),
    ("DAT", None),
    ("CRAFT", None),
    ("KBNet", None),
    ("DITN", None),
    ("MMRealSR", None),
    ("SPAN", None),
    ("RealCUGAN", None),
    ("SAFMN", None),
    ("SAFMNBCIE", "SAFMN BCIE"),
    ("DCTLSA", None),
    ("FFTformer", None),
    ("NAFNet", None),
    ("ATD", "ATD"),
    ("MixDehazeNet", None),
    ("DRUNet", None),
    ("DnCNN", None),
    ("IPT", None),
    ("DRCT", None),
    ("ESRGAN", None),
    ("PLKSR", None),
    ("RetinexFormer", None),
    ("HVICIDNet", "HVI-CIDNet"),
    ("SeemoRe", None),
    ("MoSR", None),
    ("sudo_SPANPlus", None),
    ("SPANPlus", None),
    ("Sebica", "Sebica"),
    ("RTMoSR", "Real Time MoSR"),
    ("RCAN", None),
)

MAIN_REGISTRY.add(
    *(
        ArchSupport.lazy(
            id=arch_id,
            module=f"..architectures.{arch_id}",
            class_name=f"{arch_id}Arch",
            name=display_name,
        )
        for arch_id, display_name in _MAIN_ARCHITECTURES
    )
)
