"""Windows-safe file handoff for PyTorch's C++ file APIs.

``torch.jit.load`` / ``torch.jit.save`` pass the file name into C++, which on
Windows resolves it through the ANSI code page. A path outside that page fails
with ``errno 2`` or ``RuntimeError: Parent directory ... does not exist`` for a
file that exists (measured 2026-12-11 on Windows 11 for
``C:\\Users\\<non-ascii>`` after a 387 s TensorRT build). ``open()`` in Python
is Unicode-safe on every platform and both APIs accept a file object, so the
handoff is: open here, pass the handle.

Scope: this covers the C++ path lookups that take a file object. ``torch.load``
already reads through Python I/O, and ``cv2``/``ncnn`` build their own paths -
those are a separate question, recorded in the audit rather than routed here.
"""
from __future__ import annotations

import os
from typing import Any, Callable

__all__ = ["needs_python_handoff", "load_jit"]


def needs_python_handoff(path: Any, *, _windows: bool | None = None) -> bool:
    """True when a C++ path lookup cannot resolve ``path`` on this host.

    ``_windows`` exists for tests: the defect is a Windows one, and faking
    ``os.name`` would change the platform for everything else in the process.
    """
    windows = os.name == "nt" if _windows is None else _windows
    if not windows:
        return False
    return any(ord(char) > 127 for char in str(path))


def load_jit(
    path: Any,
    load: Callable[..., Any] | None = None,
    *,
    _windows: bool | None = None,
    **kwargs: Any,
) -> Any:
    """``torch.jit.load`` for any path.

    ``load`` is the loader to call (defaults to ``torch.jit.load``, imported
    lazily so this module costs nothing to import and cannot cycle through
    ``torch``); a test passes a stub instead.
    """
    if load is None:
        import torch

        load = torch.jit.load
    if needs_python_handoff(path, _windows=_windows):
        with open(str(path), "rb") as handle:
            return load(handle, **kwargs)
    return load(str(path), **kwargs)
