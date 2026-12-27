"""Pure data-collection helpers shared by the PyInstaller spec, builder and validator.

Nothing here imports PyInstaller or PySide6 at module import time: the goal is
that the collection list (which source files land in the bundle and at what
relative path) can be computed and unit-tested without running a real build.

Bundle layout (PyInstaller 6 onedir): every ``(source, dest_dir)`` pair is
placed under the bundle's ``_internal/`` directory at ``dest_dir/<file name>``
(the macOS app bundle keeps the same layout under ``Contents/Frameworks`` or
``Contents/Resources``; the validator probes every candidate root). The frozen
app resolves its data from ``__file__`` (``src/ui/text/fonts``,
``src/ui/text/i18n_packs``, ``src/ui/theme/themes.json``,
``src/preview/widgets/shaders``) or from
``sys._MEIPASS`` (``src/resources/tiles``), so the destination paths mirror the
repository layout exactly. ``CHANGELOG.md`` and ``LICENSE`` are *also* copied
next to the executable by ``build_app.py`` because the frozen app reads
``os.path.join(CWD, "CHANGELOG.md")`` where ``CWD`` is the executable's folder.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

#: Repository root and default PyInstaller output directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = REPO_ROOT / "dist" / "REAL-Video-Enhancer"

#: Product/executable name, one spelling for the spec, builder and validator.
APP_NAME = "REAL-Video-Enhancer"

#: Files shipped from ``src/ui/text/fonts``. Only the Medium face is bundled;
#: README.md documents the choice and OFL.txt is the upstream licence that must
#: travel with the font. Regular/Bold (and any stray font) are excluded.
FONT_FILES = ("FiraMono-Medium.ttf", "README.md", "OFL.txt")

#: Source-relative paths the app reads at runtime.
SHADERS_SOURCE = "src/preview/widgets/shaders"
FONTS_SOURCE = "src/ui/text/fonts"
TILES_SOURCE = "src/resources/tiles"
I18N_PACKS_SOURCE = "src/ui/text/i18n_packs"
#: Declarative theme data read by ``src/ui/theme/theme_data.py`` via ``Path(__file__).with_name("themes.json")``.
THEMES_SOURCE = "src/ui/theme"
THEMES_FILE = "themes.json"
#: Manifest + hashed lock files: frozen builds resolve `<sys._MEIPASS>/runtime/manifest.json`
#: and `<sys._MEIPASS>/runtime/locks/...` via `resolve_manifest_path`.
RUNTIME_SOURCE = "runtime"
RUNTIME_MANIFEST_SOURCE = "runtime/manifest.json"
RUNTIME_LOCKS_SOURCE = "runtime/locks"

#: Data at the bundle root (destinated into ``_internal`` by the spec and
#: copied next to the frozen executable by ``build_app.py``).
ROOT_FILES = ("CHANGELOG.md", "LICENSE")

#: Explicit hidden imports for modules resolved dynamically at runtime. Static
#: imports are found by PyInstaller's analysis; these are the ones it can miss.
APP_HIDDENIMPORTS = [
    "resources_rc",
    "PySide6",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
    "PySide6.QtNetwork",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtDBus",
    "shiboken6",
    "markdown",
    "sli_ui_toolkit",
    "sli_ui_toolkit.i18n",
    "sli_ui_toolkit.icons",
    "sli_ui_toolkit.managers",
    "sli_ui_toolkit.widgets",
    "src.devtools",
    "src.ui.tabs",
    "src.ui.pages",
    "src.ui.theme.toolkit_boot",
    "src.ui.theme.toolkit_theme",
    "src.ui.text.i18n",
    "src.ui.text.bundled_fonts",
]


def collect_tree(
    source_dir,
    dest_dir,
    *,
    include_suffixes=None,
    include_names=None,
    exclude_dirs=None,
):
    """Collect files under ``source_dir`` as ``(source_path, dest_dir)`` pairs.

    ``dest_dir`` is the destination directory inside the bundle, not including
    ``_internal``. The relative directory structure below ``source_dir`` is
    preserved: a file at ``source_dir/a/b.webp`` lands in ``dest_dir/a``.
    """
    source_path = Path(source_dir)
    if not source_path.is_dir():
        return []

    suffixes = (
        None
        if include_suffixes is None
        else {suffix.lower() for suffix in include_suffixes}
    )
    names = None if include_names is None else set(include_names)
    excluded_dirs = set(exclude_dirs or ())

    collected = []
    for file_path in sorted(source_path.rglob("*")):
        if not file_path.is_file():
            continue
        if suffixes is not None and file_path.suffix.lower() not in suffixes:
            continue
        if names is not None and file_path.name not in names:
            continue
        relative_parent = file_path.relative_to(source_path).parent
        if excluded_dirs and any(part in excluded_dirs for part in relative_parent.parts):
            continue
        dest = Path(dest_dir)
        if str(relative_parent) not in ("", "."):
            dest = dest / relative_parent
        dest_text = dest.as_posix()
        collected.append((str(file_path), dest_text))
    return collected


def collect_file(path, dest_dir):
    """Collect a single file if it exists."""
    source_path = Path(path)
    if not source_path.is_file():
        return []
    return [(str(source_path), Path(dest_dir).as_posix())]


def collect_runtime_data(repo_root):
    """Collect ``runtime/manifest.json`` and every file under ``runtime/locks/**``.

    Destinations mirror the repository layout (``runtime/...``), so a frozen
    PyInstaller bundle resolves ``_MEIPASS/runtime/manifest.json`` and the
    declared lock paths relative to the bundle root.
    """
    repo = Path(repo_root)
    collected = []
    collected.extend(
        collect_file(repo / RUNTIME_MANIFEST_SOURCE, Path(RUNTIME_MANIFEST_SOURCE).parent.as_posix())
    )
    collected.extend(
        collect_tree(repo / RUNTIME_LOCKS_SOURCE, RUNTIME_LOCKS_SOURCE)
    )
    return collected


def collect_app_data(repo_root):
    """Return the RVE runtime data list for the PyInstaller spec."""
    repo = Path(repo_root)
    collected = []
    collected.extend(
        collect_tree(
            repo / SHADERS_SOURCE,
            SHADERS_SOURCE,
            include_suffixes={".qsb"},
        )
    )
    collected.extend(
        collect_tree(
            repo / FONTS_SOURCE,
            FONTS_SOURCE,
            include_names=FONT_FILES,
        )
    )
    collected.extend(
        collect_tree(
            repo / TILES_SOURCE,
            TILES_SOURCE,
            include_suffixes={".webp"},
        )
    )
    collected.extend(
        collect_tree(
            repo / I18N_PACKS_SOURCE,
            I18N_PACKS_SOURCE,
            include_suffixes={".json"},
        )
    )
    collected.extend(collect_file(repo / THEMES_SOURCE / THEMES_FILE, THEMES_SOURCE))
    for name in ROOT_FILES:
        collected.extend(collect_file(repo / name, "."))
    collected.extend(collect_file(repo / "src" / "resources" / "icons" / "logo-v2.ico", "icons"))
    collected.extend(collect_file(repo / "build" / "qt.conf", "."))
    collected.extend(collect_runtime_data(repo))
    return collected


def _toolkit_package_dir(toolkit_root):
    root = Path(toolkit_root)
    if (root / "sli_ui_toolkit").is_dir():
        return root / "sli_ui_toolkit"
    if (root / "__init__.py").is_file():
        return root
    if root.name == "sli_ui_toolkit" and root.is_dir():
        return root
    return None


def collect_toolkit_data(toolkit_root):
    """Collect the installed sli-ui-toolkit icon and shader package data.

    The toolkit resolves its SVG icons and GPU-fill shaders relative to its
    package directory, so both are placed under ``sli_ui_toolkit/`` at their
    package-relative paths.
    """
    package_dir = _toolkit_package_dir(toolkit_root)
    if package_dir is None:
        return []

    collected = []
    collected.extend(
        collect_tree(
            package_dir / "resources" / "assets" / "icons",
            "sli_ui_toolkit/resources/assets/icons",
            include_suffixes={".svg"},
        )
    )
    collected.extend(
        collect_tree(
            package_dir / "ui" / "widgets" / "composite" / "gpu_fill" / "shaders",
            "sli_ui_toolkit/ui/widgets/composite/gpu_fill/shaders",
            include_suffixes={".qsb"},
        )
    )
    # The vendored markdown-it/mdurl sources live under sli_ui_toolkit/_vendor, a
    # directory without __init__.py (a PEP 420 namespace package). collect_submodules
    # cannot discover a namespace dir, so the frozen app crashed at HomeTab with
    # "No module named 'sli_ui_toolkit._vendor'". Ship the tree as loose package files
    # under sli_ui_toolkit/ so PathFinder resolves it from the frozen package __path__.
    collected.extend(
        collect_tree(
            package_dir / "_vendor",
            "sli_ui_toolkit/_vendor",
            exclude_dirs={"__pycache__"},
        )
    )
    return collected


def discover_project_submodules(repo_root, package_roots=("src",)):
    """Return dotted module names for every Python module under ``package_roots``.

    This is a filesystem walk (no imports), so collecting hidden imports never
    executes application code at spec-evaluation time. It covers dynamically
    imported packages such as ``src.ui.tabs``/``src.ui.pages``/``src.devtools``
    as well as namespace-package directories (the tree has no ``__init__.py``
    at ``src/`` or ``src/devtools/``).
    """
    repo = Path(repo_root)
    modules = []
    for package_root in package_roots:
        root = repo / package_root
        if not root.is_dir():
            continue
        for directory in sorted(root.rglob("*")):
            if not directory.is_dir():
                continue
            if not any(child.suffix == ".py" for child in directory.rglob("*.py")):
                continue
            relative = directory.relative_to(repo)
            parts = list(relative.parts)
            if parts and all(part.isidentifier() for part in parts):
                modules.append(".".join(parts))
        for file_path in sorted(root.rglob("*.py")):
            relative = file_path.relative_to(repo)
            parts = list(relative.with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts or not all(part.isidentifier() for part in parts):
                continue
            modules.append(".".join(parts))
    return sorted(set(modules))


def required_app_data(repo_root):
    """Return category -> tuple of source-relative paths the bundle must contain.

    Used by ``build/ci/validate_bundle_data.py`` to enumerate expected files
    from the source tree instead of hardcoding a handful of names.
    """
    repo = Path(repo_root)

    def _relative(paths):
        return tuple(
            Path(path).relative_to(repo).as_posix() for path in paths
        )

    shaders = [
        source
        for source, _dest in collect_tree(
            repo / SHADERS_SOURCE, SHADERS_SOURCE, include_suffixes={".qsb"}
        )
    ]
    fonts = [
        source
        for source, _dest in collect_tree(
            repo / FONTS_SOURCE, FONTS_SOURCE, include_names=FONT_FILES
        )
    ]
    tiles = [
        source
        for source, _dest in collect_tree(
            repo / TILES_SOURCE, TILES_SOURCE, include_suffixes={".webp"}
        )
    ]
    i18n_packs = [
        source
        for source, _dest in collect_tree(
            repo / I18N_PACKS_SOURCE, I18N_PACKS_SOURCE, include_suffixes={".json"}
        )
    ]
    themes = [
        source
        for source, _dest in collect_file(
            repo / THEMES_SOURCE / THEMES_FILE, THEMES_SOURCE
        )
    ]
    root_files = [
        repo / name for name in ROOT_FILES if (repo / name).is_file()
    ]
    runtime = [
        source for source, _dest in collect_runtime_data(repo)
    ]
    return {
        "shaders": _relative(shaders),
        "fonts": _relative(fonts),
        "tiles": _relative(tiles),
        "i18n_packs": _relative(i18n_packs),
        "themes": _relative(themes),
        "runtime": _relative(runtime),
        "changelog": ("CHANGELOG.md",) if (repo / "CHANGELOG.md").is_file() else (),
        "license": ("LICENSE",) if (repo / "LICENSE").is_file() else (),
        "root_files": _relative(root_files),
    }


def required_toolkit_data(toolkit_root):
    """Return toolkit icon/shader bundle-relative paths.

    Keys mirror the two toolkit data categories; values are paths relative to
    the bundle's internal root (``sli_ui_toolkit/...``).
    """
    package_dir = _toolkit_package_dir(toolkit_root)
    if package_dir is None:
        return {
            "toolkit_icons": (),
            "toolkit_shaders": (),
        }
    # Reconstruct bundle-relative paths from each source's path inside the
    # package; nested icon subdirectories (dark/, light/) are preserved.
    collected = collect_toolkit_data(toolkit_root)
    icons = []
    shaders = []
    for source, _dest in collected:
        relative = Path(source).relative_to(package_dir).as_posix()
        rel = f"sli_ui_toolkit/{relative}"
        if relative.startswith("resources/assets/icons/"):
            icons.append(rel)
        elif relative.startswith("ui/widgets/composite/gpu_fill/shaders/"):
            shaders.append(rel)
    return {
        "toolkit_icons": tuple(sorted(icons)),
        "toolkit_shaders": tuple(sorted(shaders)),
    }


def find_toolkit_root():
    """Locate the installed ``sli_ui_toolkit`` package directory.

    Uses ``importlib.util.find_spec`` so an editable install, a wheel install
    and a plain site-packages install all resolve the same way; no sibling
    checkout path is hardcoded.
    """
    spec = importlib.util.find_spec("sli_ui_toolkit")
    if spec is None:
        return None
    if spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            candidate = Path(location)
            if candidate.is_dir():
                return candidate
    if spec.origin:
        origin = Path(spec.origin).resolve()
        return origin.parent if origin.name == "__init__.py" else origin
    return None


def find_pyside6_root():
    """Locate the installed PySide6 package directory without importing it."""
    spec = importlib.util.find_spec("PySide6")
    if spec is None:
        raise RuntimeError("Unable to locate installed PySide6 for packaging.")
    if spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            candidate = Path(location)
            if candidate.is_dir():
                return candidate
    if spec.origin:
        return Path(spec.origin).resolve().parent
    raise RuntimeError("Unable to locate installed PySide6 for packaging.")


def find_qt_root(pyside6_root):
    """Return the directory that holds Qt's plugins/translations/bin folders."""
    root = Path(pyside6_root)
    for candidate in (root / "Qt6", root / "Qt", root):
        if (candidate / "plugins").is_dir():
            return candidate
    return root / "Qt6" if (root / "Qt6").exists() else root


def collect_pyside6_data(pyside6_root):
    """Collect Qt plugins and translations explicitly."""
    qt_root = find_qt_root(pyside6_root)
    collected = []
    collected.extend(collect_tree(qt_root / "plugins", "PySide6/plugins"))
    collected.extend(collect_tree(qt_root / "translations", "PySide6/translations"))
    return collected


def collect_pyside6_binaries(pyside6_root):
    """Collect Qt/PySide6 shared libraries and Windows extension modules."""
    root = Path(pyside6_root)
    qt_root = find_qt_root(root)
    collected = []
    collected.extend(
        collect_tree(
            root,
            "PySide6",
            include_suffixes={".dll", ".pyd", ".so", ".dylib"},
        )
    )
    if qt_root != root:
        collected.extend(
            collect_tree(
                qt_root / "bin",
                "PySide6",
                include_suffixes={".dll", ".so", ".dylib"},
            )
        )
    return collected


def bundle_exe_name(platform_name: str) -> str:
    return f"{APP_NAME}.exe" if platform_name == "win32" else APP_NAME


def dist_dir_for(repo_root):
    return Path(repo_root) / "dist" / APP_NAME
