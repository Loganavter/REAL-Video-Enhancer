"""Windows-safe file handoff for the C++ file APIs (torch, ncnn, OpenCV).

``torch.jit.load`` / ``torch.jit.save`` pass the file name into C++, which on
Windows resolves it through the ANSI code page. A path outside that page fails
with ``errno 2`` or ``RuntimeError: Parent directory ... does not exist`` for a
file that exists (measured 2026-12-11 on Windows 11 for
``C:\\Users\\<non-ascii>`` after a 387 s TensorRT build). ``open()`` in Python
is Unicode-safe on every platform and both APIs accept a file object, so that
handoff is: open here, pass the handle (``load_jit``).

``ncnn`` (``Net.load_param`` / ``load_model``) and ``cv2.VideoCapture`` take a
file NAME only - the handle is not an option, and both build the path in their
own C++. For those the handoff is a staged ASCII path (``staged_path`` /
``staged_paths``): the same file, hardlinked (or copied) to an ASCII name, so
the narrow C++ lookup finds it.

Scope: this covers the C++ path lookups. ``torch.load`` already reads through
Python I/O, and every ``subprocess`` argv is Unicode-safe by construction -
those are not routed here.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

__all__ = ["needs_python_handoff", "load_jit", "staged_path", "staged_paths"]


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


def _staging_root(_temp_root: str | os.PathLike[str] | None) -> str | None:
    """An ASCII directory the staged files can live in, or ``None``.

    The system temp directory is the obvious choice, but on Windows it lives
    under the same user profile that made the path non-ASCII in the first
    place (``C:\\Users\\<non-ascii>\\AppData\\Local\\Temp``), so staging there
    would reproduce the defect. The candidates are tried in order and the
    first ASCII one wins; ``SystemRoot\\Temp`` is the machine-wide fallback
    that does not carry the profile name.

    ``_temp_root`` is a test seam: when given it is the ONLY candidate, so a
    row can force the "no ASCII root" fallback without touching the host env.
    """
    if _temp_root is not None:
        candidates: Sequence[str] = [str(_temp_root)]
    else:
        candidates = [tempfile.gettempdir()]
        system_root = os.environ.get("SystemRoot")
        if system_root:
            candidates.append(os.path.join(system_root, "Temp"))
    for candidate in candidates:
        # The decision function is the single rule, forced to its Windows
        # branch: "is this name reachable by a narrow lookup".
        if not needs_python_handoff(candidate, _windows=True):
            return candidate
    return None


def _staged_name(index: int, source: str) -> str:
    """An ASCII name that keeps the source's suffix.

    The suffix matters to the consumers: OpenCV's capture backends pick a
    demuxer partly by extension. An extension that is itself non-ASCII cannot
    help anyone, so it is dropped rather than staged.
    """
    suffix = os.path.splitext(source)[1]
    if needs_python_handoff(suffix, _windows=True):
        suffix = ""
    return f"{index}{suffix}"


def _link_or_copy(source: str, target: str) -> None:
    """Hardlink when the filesystem allows it, copy otherwise.

    A model pair is hundreds of megabytes; the link costs nothing and only the
    copy needs the file to be read twice.
    """
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


@contextmanager
def staged_paths(
    *paths: Any,
    _windows: bool | None = None,
    _temp_root: str | os.PathLike[str] | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Yield ``paths``, each replaced by an ASCII path a C++ caller can open.

    A LIST, not a staged directory, because both halves of the rename are
    wrong for a directory: the file NAME can be non-ASCII too (staging the
    directory would keep ``модель.param`` inside it), and the caller would
    have to rebuild the ``<base>.param`` / ``<base>.bin`` names from the
    staged base. The list keeps the caller's own naming in the caller: it
    passes the two paths it was already going to pass and receives the two
    paths to use instead.

    On a POSIX host, or when every path is ASCII on Windows, the arguments
    come back unchanged and nothing is created - the zero-behaviour-change
    rule that keeps the Linux suite meaningful. Otherwise each affected file
    is hardlinked (copied when a link is refused) into one ASCII staging
    directory in the system temp tree, and the whole staging directory is
    removed on exit.

    A file that cannot be staged falls back to its original path: the C++
    caller then fails to open it, which is an honest failure it reports, not a
    silently skipped frame or model.
    """
    if not any(needs_python_handoff(path, _windows=_windows) for path in paths):
        yield tuple(paths)
        return

    root = _staging_root(_temp_root)
    if root is None:
        yield tuple(paths)
        return

    try:
        staging_dir = tempfile.mkdtemp(prefix="rve-ascii-", dir=root)
    except OSError:
        yield tuple(paths)
        return

    staged: list[Any] = []
    created: list[str] = []
    try:
        for index, path in enumerate(paths):
            source = os.fspath(path)
            if not needs_python_handoff(source, _windows=_windows):
                staged.append(path)
                continue
            target = os.path.join(staging_dir, _staged_name(index, source))
            try:
                _link_or_copy(source, target)
            except OSError:
                staged.append(path)          # the honest fallback: C++ reports it
                continue
            created.append(target)
            staged.append(target)
        yield tuple(staged)
    finally:
        for target in created:
            try:
                os.unlink(target)
            except OSError:
                pass
        try:
            os.rmdir(staging_dir)
        except OSError:
            pass


@contextmanager
def staged_path(
    path: Any,
    *,
    _windows: bool | None = None,
    _temp_root: str | os.PathLike[str] | None = None,
) -> Iterator[Any]:
    """``staged_paths`` for ONE file; see that docstring for the rules."""
    with staged_paths(path, _windows=_windows, _temp_root=_temp_root) as (staged,):
        yield staged
