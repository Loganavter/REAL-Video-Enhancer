"""Unicode-safe adapters for PyTorch file APIs on Windows.

PyTorch's C++ file helpers (`torch.jit.save` / `torch.jit.load`) open a path with the
narrow CRT API. On a Windows account whose profile path is non-ASCII
(``C:\\Users\\<кириллица>\\...``) they either claim the parent directory does not exist
or fail with ``errno 2``. Python's own ``open`` uses the wide API, so handing PyTorch a
Python file object bypasses the broken path lookup. Saving a script module goes through
an ASCII temporary path first and moves the finished bytes with Python's shutil/os.

Keep this helper path-only and torch-import lazy so tests can import it without torch.
"""

from __future__ import annotations

import os


def has_non_ascii(path) -> bool:
    """Whether ``path`` contains a character outside ASCII."""
    return any(ord(char) > 127 for char in os.fspath(path))


def load_jit(path, **kwargs):
    """``torch.jit.load`` that also works with a non-ASCII Windows path."""
    import torch

    if has_non_ascii(path):
        with open(path, "rb") as handle:
            return torch.jit.load(handle, **kwargs)
    return torch.jit.load(os.fspath(path), **kwargs)


def save_torchscript(save_callable, path, *args, **kwargs) -> None:
    """Call ``save_callable(target, *args, **kwargs)`` for ``path``, Unicode-safe.

    ``save_callable`` is ``torch_tensorrt.save`` (or ``torch.jit.save``): it receives a
    temporary ASCII path when the destination is non-ASCII, and the finished file is
    then moved to ``path``. The destination directory is created when missing.
    """
    destination = os.fspath(path)
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if not has_non_ascii(destination):
        save_callable(destination, *args, **kwargs)
        return
    import shutil
    import tempfile

    fd, temp_path = tempfile.mkstemp(prefix="rve-trt-", suffix=".engine")
    os.close(fd)
    try:
        save_callable(temp_path, *args, **kwargs)
        try:
            os.replace(temp_path, destination)
        except OSError:
            # Different volume (TEMP on C:, project on D:): copy through Python's wide API.
            shutil.copyfile(temp_path, destination)
            os.remove(temp_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
