#!/usr/bin/env python3
"""Static checks for the packaging tooling (no PyInstaller run required).

Fails when build.py / build/build_app.py reintroduce a silent failure pattern
(unchecked subprocess, ``os.system``), a hardcoded virtualenv path, or when
requirements/CI drift away from the ported build entry point.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_APP = REPO_ROOT / "build" / "build_app.py"
BUILD_PY = REPO_ROOT / "build.py"
REQUIREMENTS = REPO_ROOT / "requirements.txt"
REQUIREMENTS_GUI = REPO_ROOT / "requirements-gui.txt"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "prerelease.yml"

FORBIDDEN_TEXT = (
    "os.system(",
    "venv\\\\Scripts",
    "venv/bin/python",
    ".split()",
)


def _fail(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def _subprocess_run_nodes(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "run"
                and isinstance(func.value, ast.Name)
                and func.value.id == "subprocess"
            ):
                yield node


def check_python_sources() -> int:
    for path in (BUILD_PY, BUILD_APP):
        text = path.read_text(encoding="utf-8")
        for needle in FORBIDDEN_TEXT:
            if needle in text:
                return _fail(f"{path.relative_to(REPO_ROOT)} contains forbidden pattern {needle!r}")
        tree = ast.parse(text, filename=str(path))
        for node in _subprocess_run_nodes(tree):
            keywords = {kw.arg for kw in node.keywords}
            if "check" not in keywords:
                line = getattr(node, "lineno", "?")
                return _fail(
                    f"{path.relative_to(REPO_ROOT)}:{line} subprocess.run without an explicit check= argument"
                )
    return 0


def check_requirements() -> int:
    req_text = REQUIREMENTS.read_text(encoding="utf-8")
    lines = [line.strip() for line in req_text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if "sli-ui-toolkit==2026.12.20" not in lines:
        return _fail("requirements.txt must pin sli-ui-toolkit==2026.12.20")
    if not any(line.startswith("markdown>=") for line in lines):
        return _fail("requirements.txt must include markdown>=3.4")
    if "PySide6-essentials==6.8.0.2" not in lines:
        return _fail("requirements.txt lost its PySide6-essentials==6.8.0.2 pin")
    if not REQUIREMENTS_GUI.is_file():
        return _fail("requirements-gui.txt is missing")
    gui_text = REQUIREMENTS_GUI.read_text(encoding="utf-8")
    if "requirements.txt" not in gui_text:
        return _fail("requirements-gui.txt must include requirements.txt")
    if "pyinstaller==6.16.0" not in gui_text.lower():
        return _fail("requirements-gui.txt must pin pyinstaller==6.16.0")
    return 0


def check_workflow() -> int:
    text = WORKFLOW.read_text(encoding="utf-8")
    if "cx_freeze" in text:
        return _fail("prerelease.yml still references cx_freeze")
    if "brew install pyside" in text.lower():
        return _fail("prerelease.yml still installs a duplicate system PySide6 via brew")
    jobs = (
        "build-Windows",
        "build-Linux",
        "build-Linux_arm64",
        "build-MacOS_x86_64",
        "build-MacOS_arm64",
    )
    for job in jobs:
        marker = f"\n  {job}:\n"
        start = text.find(marker)
        if start < 0:
            return _fail(f"prerelease.yml is missing job {job}")
        rest = text[start + len(marker):]
        next_job = rest.find("\n  build-")
        if next_job < 0:
            next_job = rest.find("\n  Release:")
        block = rest if next_job < 0 else rest[:next_job]
        if "build/build_app.py" not in block:
            return _fail(f"job {job} does not run build/build_app.py")
        if "requirements-gui.txt" not in block and "requirements.txt" not in block:
            return _fail(f"job {job} does not install Python requirements")
    return 0


def main() -> int:
    for check in (check_python_sources, check_requirements, check_workflow):
        if check() != 0:
            return 1
    print("build tooling checks OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
