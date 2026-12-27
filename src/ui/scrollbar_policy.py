"""Compatibility shim: `scrollbar_policy` moved to `src/ui/theme/scrollbar_policy.py`.

Import from the moved module; this path only re-exports its surface.
"""

from .theme.scrollbar_policy import RVE_SCROLLBAR_POLICY

__all__ = ["RVE_SCROLLBAR_POLICY"]
