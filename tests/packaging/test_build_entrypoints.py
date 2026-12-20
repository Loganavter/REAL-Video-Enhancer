from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import build_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_py_retired_builders_fail_loudly():
    for builder in ("cx_freeze", "nuitka"):
        completed = subprocess.run(
            [sys.executable, str(REPO_ROOT / "build.py"), "--build", builder],
            cwd=str(REPO_ROOT),
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 2, (builder, completed.stdout, completed.stderr)
        combined = completed.stdout + completed.stderr
        assert "retired" in combined.lower()
        assert "--build pyinstaller" in combined


def test_build_py_gui_default_is_safe_noop():
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "build.py")],
        cwd=str(REPO_ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "No build requested" in completed.stdout


def test_build_app_pyinstaller_run_wires_spec_and_validation():
    text = (REPO_ROOT / "build" / "build_app.py").read_text(encoding="utf-8")
    assert "rve.spec" in text or "SPEC_PATH" in text
    assert "validate_bundle_data.py" in text
    assert "--copy-backend" in text
    assert "REAL-Video-Enhancer.nsi" in text
    tree = ast.parse(text, filename="build/build_app.py")
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
    ]
    assert calls
    for call in calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert "check" in keywords, f"subprocess.run without check at line {call.lineno}"


def test_find_rcc_prefers_environment_pyside6_tree(scratch):
    pyside_root = scratch() / "PySide6"
    rcc = pyside_root / "Qt" / "libexec" / "rcc"
    rcc.parent.mkdir(parents=True)
    rcc.write_text("#!/bin/sh\n", encoding="utf-8")
    assert build_app.find_rcc(pyside_root) == rcc


def test_compile_resources_uses_failure_checked_rcc(scratch, monkeypatch):
    # A synthetic root lets the compile path be exercised without touching the real repo file.
    pyside_root = scratch() / "PySide6"
    rcc = pyside_root / "Qt" / "libexec" / "rcc"
    rcc.parent.mkdir(parents=True)
    rcc.write_text("#!/bin/sh\n", encoding="utf-8")

    repo = scratch() / "repo"
    (repo / "build").mkdir(parents=True)
    (repo / "resources.qrc").write_text("<RCC/>", encoding="utf-8")

    calls = []

    def fake_run(args, *, cwd=repo):
        calls.append([str(arg) for arg in args])
        return 1

    monkeypatch.setattr(build_app, "REPO_ROOT", repo)
    monkeypatch.setattr(build_app, "find_pyside6_root", lambda: pyside_root)
    monkeypatch.setattr(build_app, "run_checked", fake_run)

    assert build_app.compile_resources() == 1
    assert calls and str(rcc) == calls[0][0]
    assert not (repo / "resources_rc.py").exists()


def test_supported_python_check_accepts_current_interpreter():
    assert build_app.ensure_supported_python() == 0
