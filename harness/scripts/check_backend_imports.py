#!/usr/bin/env python3
"""Static import guard for the backend after the PEP 8 module rename.

The cell (and any CI box without torch) cannot import the backend, so the
honest check is static: every import that names a backend module must name a
module that exists on disk.

Three shapes are resolved:

* absolute ``backend.src.*`` (``harness/tests``, the Qt app): target lives
  under ``backend/src/``;
* absolute ``src.*`` from a file under ``backend/``: the backend is run with
  ``backend/`` as its working directory, so ``src.x`` also means
  ``backend/src/x``. Files under the app's ``src/`` resolve to ``src/``;
* relative imports inside ``backend/``: resolved against the importing
  module's own package.

A module target is valid when ``<root>/<parts>.py``, ``<root>/<parts>/__init__.py``
or the directory ``<root>/<parts>/`` exists (namespace package).

Exit 0 when every import resolves, 1 with one line per stale import.
Usage: ``python3 harness/scripts/check_backend_imports.py [--root DIR]``
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

BACKEND_SRC = Path("backend") / "src"
APP_SRC = Path("src")


def module_exists(root: Path, parts: list[str]) -> bool:
    if not parts:
        return False
    base = root.joinpath(*parts)
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file() or base.is_dir()


def resolve_relative(module_parts: list[str], level: int, module: str | None) -> list[str]:
    """Package of the importing file minus (level - 1); a module's package is its directory."""
    package = list(module_parts)
    if level > 1:
        package = package[: len(package) - (level - 1)]
    if module:
        package = package + module.split(".")
    return package


def check_file(path: Path, root: Path) -> list[tuple[int, str, list[str]]]:
    rel = path.relative_to(root)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(rel))
    except SyntaxError as exc:  # a syntax error is a failure of its own, report it as stale
        return [(exc.lineno or 1, f"<syntax error: {exc.msg}>", [])]

    under_backend = rel.parts[0] == "backend"
    own_parts = list(rel.with_suffix("").parts)
    is_package = own_parts[-1] == "__init__"
    if is_package:
        own_parts = own_parts[:-1]
    package_parts = own_parts if is_package else own_parts[:-1]

    stale: list[tuple[int, str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[:2] == ["backend", "src"]:
                    target = BACKEND_SRC.joinpath(*parts[2:])
                    if not module_exists(root, list(target.parts)):
                        stale.append((node.lineno, alias.name, list(target.parts)))
                elif under_backend and parts[0] == "src":
                    target = BACKEND_SRC.joinpath(*parts[1:])
                    if not module_exists(root, list(target.parts)):
                        stale.append((node.lineno, alias.name, list(target.parts)))
                elif not under_backend and parts[0] == "src":
                    target = APP_SRC.joinpath(*parts[1:])
                    if not module_exists(root, list(target.parts)):
                        stale.append((node.lineno, alias.name, list(target.parts)))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                module = node.module or ""
                parts = module.split(".")
                if parts[:2] == ["backend", "src"]:
                    target = BACKEND_SRC.joinpath(*parts[2:])
                    if not module_exists(root, list(target.parts)):
                        stale.append((node.lineno, module, list(target.parts)))
                elif under_backend and parts[0] == "src":
                    target = BACKEND_SRC.joinpath(*parts[1:])
                    if not module_exists(root, list(target.parts)):
                        stale.append((node.lineno, module, list(target.parts)))
                elif under_backend and parts[0] == "backend":
                    # `from backend.src.x import y` with backend/ NOT on sys.path is already
                    # covered above; nothing else can be resolved statically.
                    continue
                elif not under_backend and parts[0] == "src":
                    target = APP_SRC.joinpath(*parts[1:])
                    if not module_exists(root, list(target.parts)):
                        stale.append((node.lineno, module, list(target.parts)))
            else:
                if not under_backend:
                    continue
                if not module_exists(root, package_parts):
                    continue
                package = resolve_relative(package_parts, node.level, node.module)
                if package and not module_exists(root, package):
                    stale.append((node.lineno, "." * node.level + (node.module or ""), package))
                elif not package:
                    for alias in node.names:
                        target = resolve_relative(package_parts, node.level, alias.name)
                        if not module_exists(root, target):
                            stale.append((node.lineno, "." * node.level + alias.name, target))
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root (default: two levels above this script)",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    targets = sorted(
        path
        for base in (BACKEND_SRC, APP_SRC)
        for path in (root / base).rglob("*.py")
        if "__pycache__" not in path.parts
    )
    problems = 0
    for path in targets:
        for lineno, name, target in check_file(path, root):
            problems += 1
            where = "/".join(target) if target else "?"
            print(f"{path.relative_to(root)}:{lineno}: {name}  ->  {where} (missing)")

    if problems:
        print(f"FAIL: {problems} import(s) name a module that does not exist")
        return 1
    print(f"OK: {len(targets)} files, every backend/src|src import resolves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
