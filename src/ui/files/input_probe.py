"""Compatibility shim: `input_probe` moved to `src/ui/tasks/input_probe.py`.

Import from the moved module; this path only re-exports its surface.
"""

from ..tasks.input_probe import InputProbeThread

__all__ = ["InputProbeThread"]
