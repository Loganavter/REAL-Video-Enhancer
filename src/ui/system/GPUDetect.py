"""Compatibility shim: `GPUDetect` moved to `src.system.gpu_detect` (Qt-free exit).

Import from `src.system.gpu_detect`; this module only re-exports the former path's names.
"""

from ...system.gpu_detect import (
    _DRM_VENDOR_NAMES as _DRM_VENDOR_NAMES,
    _parse_vendor_names as _parse_vendor_names,
    _runtime_probe_env as _runtime_probe_env,
    _windows_registry_gpu_names as _windows_registry_gpu_names,
    GPUDetect as GPUDetect,
    INT8_MIN_CAPABILITY as INT8_MIN_CAPABILITY,
    compute_capability as compute_capability,
    host_gpu_vendors as host_gpu_vendors,
    int8_body_available as int8_body_available,
    int8_decision as int8_decision,
    render_node_vendors as render_node_vendors,
    triton_available as triton_available,
)

__all__ = [
    "GPUDetect",
    "INT8_MIN_CAPABILITY",
    "_DRM_VENDOR_NAMES",
    "render_node_vendors",
    "_parse_vendor_names",
    "_windows_registry_gpu_names",
    "host_gpu_vendors",
    "_runtime_probe_env",
    "compute_capability",
    "int8_decision",
    "triton_available",
    "int8_body_available",
]
