"""Pure manifest and host-selector layer for RVE runtime channels.

This package intentionally imports only the standard library: no Qt, no subprocess, no
network.  ``manifest`` parses and validates the versioned runtime manifest data, and
``select`` chooses a channel from a :class:`HostProbe` without touching the host.
"""

from .manifest import (
    Channel,
    ManifestError,
    RuntimeManifest,
    Stack,
    WhenPredicate,
    load_manifest,
    manifest_digest,
    resolve_manifest_path,
)
from .select import HostProbe, SelectionResult, select_channel

__all__ = [
    "Channel",
    "HostProbe",
    "ManifestError",
    "RuntimeManifest",
    "SelectionResult",
    "Stack",
    "WhenPredicate",
    "load_manifest",
    "manifest_digest",
    "resolve_manifest_path",
    "select_channel",
]
