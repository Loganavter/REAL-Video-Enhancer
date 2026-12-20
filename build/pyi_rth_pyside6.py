"""PyInstaller runtime hook: make Qt's plugins and shared libraries findable.

On Windows, Qt DLLs loaded from the bundle need an ``os.add_dll_directory``
entry as well as PATH directories. On every platform the plugin and
translation directories collected by ``build/rve.spec`` are pointed at
explicitly, so a frozen build finds the xcb/offscreen/cocoa platform plugins
regardless of the host's Qt environment.
"""

import os
import sys
from pathlib import Path


def _existing_dirs(candidates):
    for candidate in candidates:
        if candidate and candidate.is_dir():
            yield candidate


def _bundle_roots():
    roots = []
    if getattr(sys, "frozen", False):
        roots.append(Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)))
        roots.append(Path(sys.executable).resolve().parent)
        app_contents = roots[-1].parent
        roots.extend(
            [
                app_contents / "Frameworks",
                app_contents / "Resources",
            ]
        )
    else:
        try:
            import PySide6  # pylint: disable=import-outside-toplevel

            roots.append(Path(PySide6.__file__).resolve().parent)
        except Exception:
            pass
    return roots


def _configure():
    roots = _bundle_roots()
    plugin_dirs = []
    platform_dirs = []
    for root in roots:
        plugin_dirs.extend(
            [
                root / "PySide6" / "plugins",
                root / "PySide6" / "Qt6" / "plugins",
                root / "PySide6" / "Qt" / "plugins",
                root / "Qt6" / "plugins",
                root / "Qt" / "plugins",
                root / "plugins",
            ]
        )
        platform_dirs.extend(
            [
                root / "PySide6" / "plugins" / "platforms",
                root / "PySide6" / "Qt6" / "plugins" / "platforms",
                root / "PySide6" / "Qt" / "plugins" / "platforms",
                root / "Qt6" / "plugins" / "platforms",
                root / "Qt" / "plugins" / "platforms",
                root / "plugins" / "platforms",
                root / "platforms",
            ]
        )

    plugins = next(_existing_dirs(plugin_dirs), None)
    platforms = next(_existing_dirs(platform_dirs), None)
    if plugins is not None:
        os.environ.setdefault("QT_PLUGIN_PATH", str(plugins.resolve()))
    if platforms is not None:
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(platforms.resolve()))

    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    dll_candidates = []
    for root in roots:
        dll_candidates.extend(
            [
                root,
                root / "PySide6",
                root / "PySide6" / "Qt6" / "bin",
                root / "PySide6" / "Qt" / "bin",
                root / "Qt6" / "bin",
                root / "Qt" / "bin",
                root / "plugins",
                root / "platforms",
            ]
        )

    seen = set()
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for directory in _existing_dirs(dll_candidates):
        resolved = str(directory.resolve())
        key = resolved.lower()
        if key in seen:
            continue
        seen.add(key)
        os.add_dll_directory(resolved)
        if resolved not in path_entries:
            path_entries.insert(0, resolved)
    os.environ["PATH"] = os.pathsep.join(path_entries)


_configure()
