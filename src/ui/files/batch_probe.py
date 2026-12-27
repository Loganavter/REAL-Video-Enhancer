"""Compatibility shim: `batch_probe` moved to `src/ui/tasks/batch_probe.py`.

Import from the moved module; this path only re-exports its surface.
"""

from ..tasks.batch_probe import BatchProbeThread

__all__ = ["BatchProbeThread"]
