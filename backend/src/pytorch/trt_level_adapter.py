"""Automatic TensorRT builder optimization level selection from the measured map.

The map (harness/docs/wsp/verified/trt-opt-levels.txt, records TL001-TL144, RTX 4060 Ti /
TensorRT 10.12 / fp16, levels 3 vs 5, same-session interleaved rounds) says:

- ESRGAN (both measured configs, 64nf23nb and 32nf12nb) and RealESRGAN Compact (the catalog
  603532-param graph, both checkpoints) gain +12%..+47% median runtime at level 5 - worth the
  wider search despite builds costing 2-17x level 3.
- SPAN (both configs), DRUNet, DnCNN, PLKSR, OmniSR and RIFE 4.6 gain ~0% (DRUNet @1920x1080:
  +0.0% for a 206s -> 2161s build). SCUNet @854x480 measured 83% SLOWER at level 5.
- DAT and SwinIR do not build through the shipped path at all (wrapper/export failures), so no
  level applies to them today.

So "auto" resolves by detected architecture: the two measured winner families get 5, everything
else - including architectures the map did not reach (NAFNet, RTMoSR, the other RIFE classes;
the fallback follows the measured restorations' ~0% pattern) - gets the cheap build at 3.
Resolution happens in the lane constructors (UpscaleTorch / InterpolateRifeTorch) BEFORE the
engine cache name is built from the resolved integer, so cached engines stay keyed by the level
that actually built them. The handler still guards an unresolved "auto" defensively.
"""

LEVEL5_ARCHITECTURES = frozenset({"ESRGAN", "RealESRGAN Compact"})
FALLBACK_LEVEL = 3


def resolve_level(requested, arch_name: str | None = None) -> int:
    """The concrete builder level for one engine build.

    `requested` is the setting value: "auto", or an explicit "0".."5" (a number is returned
    unchanged). Under "auto" the detected spandrel architecture name decides; an architecture
    outside the measured winner families - or an unknown one - takes the fallback.
    """
    if requested == "auto" or requested is None:
        return 5 if arch_name in LEVEL5_ARCHITECTURES else FALLBACK_LEVEL
    return int(requested)
