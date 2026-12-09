#!/usr/bin/env python3
"""Static import guard for the backend module tree (post PEP 8 rename).

The cell (and any CI box without torch) cannot import the backend, so the
honest check is static: every import that names an in-tree module must name a
module that exists.

Shapes resolved:

* absolute ``backend.src.*`` (``harness/tests``, the Qt app): the target lives
  under ``backend/src/``;
* absolute ``src.*``: the backend is run with ``backend/`` as its working
  directory and ``harness/tests/conftest.py`` puts both the repo root and
  ``backend/`` on ``sys.path``, so for a file under ``backend/`` or ``harness/``
  ``src.x`` means ``backend/src/x``. Files under the app's ``src/`` resolve to
  ``src/``;
* relative imports inside ``backend/``: resolved against the importing
  module's own package.

A module target is valid when ``<root>/<parts>.py``, ``<root>/<parts>/__init__.py``
or the directory ``<root>/<parts>/`` exists (namespace package).

Exit 0 when every import resolves, 1 with one line per stale import.

    python3 harness/scripts/check_backend_imports.py              # worktree
    python3 harness/scripts/check_backend_imports.py --rev HEAD   # a git tree
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

BACKEND_SRC = "backend/src"
APP_SRC = "src"
#: Directories whose ``*.py`` files are checked. The first two are the contract;
#: the suites are here because they import the backend by module name too.
SCAN_ROOTS = ("backend/src", "src", "harness", "backend/tests")


def module_exists(files: dict[str, bytes], parts: list[str]) -> bool:
    if not parts:
        return False
    base = "/".join(parts)
    if base + ".py" in files:
        return True
    if base + "/__init__.py" in files:
        return True
    # namespace package: any file (or directory marker) below the path
    return any(name.startswith(base + "/") for name in files)


def is_package_dir(files: dict[str, bytes], parts: list[str]) -> bool:
    """A directory that can hold submodules (not a plain module file)."""
    if not parts or "/".join(parts) + ".py" in files:
        return False
    return any(name.startswith("/".join(parts) + "/") for name in files)


def resolve_relative(package_parts: list[str], level: int, module: str | None) -> list[str]:
    package = list(package_parts)
    if level > 1:
        package = package[: len(package) - (level - 1)]
    if module:
        package = package + module.split(".")
    return package


def check_file(rel: str, text: str, files: dict[str, bytes]) -> list[tuple[int, str, list[str]]]:
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [(exc.lineno or 1, f"<syntax error: {exc.msg}>", [])]

    parts = rel.split("/")
    under_backend = parts[0] == "backend"
    src_prefix = BACKEND_SRC if (under_backend or parts[0] == "harness") else APP_SRC

    own_parts = list(Path(rel).with_suffix("").parts)
    is_package = own_parts[-1] == "__init__"
    if is_package:
        own_parts = own_parts[:-1]
    package_parts = own_parts if is_package else own_parts[:-1]

    stale: list[tuple[int, str, list[str]]] = []

    def candidates_for(module: str) -> list[list[str]]:
        if module.split(".")[:2] == ["backend", "src"]:
            return [BACKEND_SRC.split("/") + module.split(".")[2:]]
        if module.split(".")[0] == "src":
            target = module.split(".")[1:]
            # `src` is a namespace package over both trees when the root and backend/
            # are on sys.path (see harness/tests/conftest.py), so either root answers.
            return [BACKEND_SRC.split("/") + target, APP_SRC.split("/") + target]
        return []

    def is_symbol(package: list[str], name: str) -> bool:
        """Whether the package PROVIDES `name`: a def/class/assignment in its `__init__`, or `__all__`.

        A substring test is not enough - it passes when the name is only mentioned in a comment or a
        docstring, which is how a stale module import once certified itself. An attribute created at
        runtime (a loop that assigns into globals()) is reported as stale; that is the accepted cost of
        catching `from <package> import <stale module>` after a rename.
        """
        init = "/".join(package) + "/__init__.py"
        blob = files.get(init)
        if blob is None:
            return False
        text = blob.decode("utf-8", "replace")
        return bool(
            re.search(rf"^\s*(?:def|class)\s+{re.escape(name)}\b", text, re.M)
            or re.search(rf"^\s*{re.escape(name)}\s*(?::[^=]*)?=", text, re.M)
            or re.search(rf"['\"]{re.escape(name)}['\"]", text)
        )

    def absolute(lineno: int, name: str) -> None:
        module = name.split(".")
        if module[:2] == ["backend", "src"]:
            candidates = [BACKEND_SRC.split("/") + module[2:]]
        elif module[0] == "src":
            target = module[1:]
            # `src` is a namespace package over both trees when the root and backend/
            # are on sys.path (see harness/tests/conftest.py), so either root answers.
            candidates = [
                BACKEND_SRC.split("/") + target,
                APP_SRC.split("/") + target,
            ]
        else:
            return
        if not any(module_exists(files, parts) for parts in candidates):
            stale.append((lineno, name, candidates[0]))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                absolute(node.lineno, alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    absolute(node.lineno, node.module)
                    # `from <package> import Task` can name a module too (`from src import
                    # FFmpegBuffers`): a CamelCase name that is neither a submodule of the
                    # package nor a symbol its __init__ exports is a stale module name.
                    packages = [p for p in candidates_for(node.module) if is_package_dir(files, p)]
                    if not packages:
                        continue
                    for alias in node.names:
                        if any(module_exists(files, p + [alias.name]) or is_symbol(p, alias.name)
                               for p in packages):
                            continue
                        stale.append((node.lineno, f"{node.module}.{alias.name}",
                                      packages[0] + [alias.name]))
            elif under_backend:
                if not module_exists(files, package_parts):
                    continue
                package = resolve_relative(package_parts, node.level, node.module)
                if package and not module_exists(files, package):
                    stale.append((node.lineno, "." * node.level + (node.module or ""), package))
                elif not package:
                    for alias in node.names:
                        target = resolve_relative(package_parts, node.level, alias.name)
                        if not module_exists(files, target):
                            stale.append((node.lineno, "." * node.level + alias.name, target))
                elif node.module is None:
                    # `from . import Frame` names a submodule: same CamelCase rule as above.
                    for alias in node.names:
                        if not alias.name[:1].isupper():
                            continue
                        if module_exists(files, package + [alias.name]) or is_symbol(package, alias.name):
                            continue
                        stale.append((node.lineno, "." * node.level + alias.name,
                                      package + [alias.name]))
    return stale


def load_worktree(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for scan in SCAN_ROOTS:
        base = root / scan
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def load_rev(root: Path, rev: str) -> dict[str, bytes]:
    names = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", rev, "--", *SCAN_ROOTS],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    files: dict[str, bytes] = {}
    for name in names:
        if not name.endswith(".py"):
            continue
        blob = subprocess.run(
            ["git", "-C", str(root), "show", f"{rev}:{name}"],
            check=True, capture_output=True,
        ).stdout
        files[name] = blob
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2],
        help="repository root (default: three levels above this script)",
    )
    parser.add_argument("--rev", help="check a git revision instead of the working tree")
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    files = load_rev(root, args.rev) if args.rev else load_worktree(root)

    problems = 0
    for rel in sorted(files):
        for lineno, name, target in check_file(rel, files[rel].decode("utf-8", "replace"), files):
            problems += 1
            print(f"{rel}:{lineno}: {name}  ->  {'/'.join(target) or '?'} (missing)")

    if problems:
        print(f"FAIL: {problems} import(s) name a module that does not exist")
        return 1
    print(f"OK: {len(files)} files, every in-tree import resolves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
