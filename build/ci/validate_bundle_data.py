#!/usr/bin/env python3
"""Validate that a built RVE bundle contains every required runtime data file.

Checks the concrete files discovered from the source tree and the installed
toolkit (not just directory names): QRhi ``.qsb`` shaders, the bundled Fira
Mono Medium font plus its README/OFL, tile preview ``.webp`` loops, i18n pack
JSON files, ``CHANGELOG.md``/``LICENSE`` and the toolkit's SVG icons and
GPU-fill ``.qsb`` shaders.

Exit codes: 0 = complete bundle; 1 = missing data or unreadable source tree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT_DEFAULT = BUILD_DIR.parent
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

from spec_data import (  # noqa: E402  (needs BUILD_DIR on sys.path)
    DIST_DIR,
    find_toolkit_root,
    required_app_data,
    required_toolkit_data,
)


def bundle_roots(bundle_root):
    """Candidate directories that may hold PyInstaller datas for this bundle.

    PyInstaller 6 onedir puts data under ``_internal/``; older layouts put it
    next to the executable; a macOS ``.app`` bundle may use
    ``Contents/Frameworks`` or ``Contents/Resources``. Any candidate where the
    expected relative path exists satisfies the check.
    """
    root = Path(bundle_root)
    candidates = [
        root,
        root / "_internal",
        root / "Contents" / "MacOS",
        root / "Contents" / "Frameworks",
        root / "Contents" / "Frameworks" / "_internal",
        root / "Contents" / "Resources",
        root / "Contents" / "Resources" / "_internal",
    ]
    return tuple(candidate for candidate in candidates if candidate.is_dir())


def required_groups(repo_root, toolkit_root=None):
    """Return ``{category: tuple(bundle_relative_paths)}`` for validation."""
    repo = Path(repo_root)
    groups = dict(required_app_data(repo))

    resolved_toolkit = toolkit_root if toolkit_root is not None else find_toolkit_root()
    if resolved_toolkit is None:
        groups["toolkit_root"] = ()
    else:
        groups.update(required_toolkit_data(resolved_toolkit))
    return groups


def validate_bundle(bundle_root, repo_root=None, toolkit_root=None):
    """Return a list of human-readable problems; empty list means the bundle is complete."""
    bundle = Path(bundle_root)
    repo = Path(repo_root) if repo_root is not None else REPO_ROOT_DEFAULT
    problems = []

    if not bundle.is_dir():
        return [f"bundle directory not found: {bundle}"]
    roots = bundle_roots(bundle)
    if not roots:
        return [f"bundle has no readable data root: {bundle}"]

    if toolkit_root is None and find_toolkit_root() is None:
        problems.append(
            "sli_ui_toolkit is not importable/discoverable; cannot validate toolkit icons/shaders "
            "(pass --toolkit-root or install requirements-gui.txt)"
        )

    groups = required_groups(repo, toolkit_root)
    for category, relative_paths in groups.items():
        if category == "root_files":
            continue
        if not relative_paths:
            problems.append(
                f"{category}: no source files discovered (check the source tree before packaging)"
            )
            continue
        missing = []
        for relative in relative_paths:
            if not any((root / relative).is_file() for root in roots):
                missing.append(relative)
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "" if len(missing) <= 5 else f" (+{len(missing) - 5} more)"
            problems.append(
                f"{category}: missing {len(missing)}/{len(relative_paths)} file(s) in bundle: {preview}{suffix}"
            )
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Path to the PyInstaller onedir bundle (default: <repo>/dist/REAL-Video-Enhancer)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT_DEFAULT,
        help="Repository root used to enumerate expected source data",
    )
    parser.add_argument(
        "--toolkit-root",
        type=Path,
        default=None,
        help="Installed sli_ui_toolkit package/root (default: resolved via importlib.util.find_spec)",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    bundle = args.bundle.resolve() if args.bundle is not None else DIST_DIR.resolve()

    problems = validate_bundle(bundle, repo_root=repo_root, toolkit_root=args.toolkit_root)
    if problems:
        print("ERROR: bundle data validation failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    groups = required_groups(repo_root, args.toolkit_root)
    summary = ", ".join(
        f"{category}={len(paths)}"
        for category, paths in groups.items()
        if category != "root_files"
    )
    print(f"OK: bundle data complete in {bundle} ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
