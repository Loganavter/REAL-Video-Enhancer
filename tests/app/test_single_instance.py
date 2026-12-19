"""One RVE instance per user session, with documented launch-key/env escape hatches.

The old QLockFile block in `REAL-Video-Enhancer.py::main` was commented out, so every start opened another window.
These pin the helper: exclusive lock, release, `--allow-multiple` / `--unlock` / env override, headless test bypass,
and that main() actually wires the guard and unlocks before its hard exit.
"""

from __future__ import annotations

import ast
from pathlib import Path

from PySide6.QtCore import QLockFile

from src.ui.use_cases import single_instance

ROOT = Path(__file__).resolve().parents[2]


def test_launch_flags_and_env_allow_multiple():
    script = ["REAL-Video-Enhancer.py", "clip.mov"]
    assert single_instance.alternative_allowed(argv=script, env={}) is False
    assert single_instance.alternative_allowed(argv=[*script, "--allow-multiple"], env={}) is True
    assert single_instance.alternative_allowed(argv=[*script, "--unlock"], env={}) is True
    for value in ("1", "true", "YES", "on"):
        assert single_instance.alternative_allowed(argv=script, env={single_instance.ENV_VAR: value}) is True
    assert single_instance.alternative_allowed(argv=script, env={single_instance.ENV_VAR: "0"}) is False


def test_headless_test_platforms_skip_the_guard():
    assert single_instance.headless_session(env={"QT_QPA_PLATFORM": "offscreen"}) is True
    assert single_instance.headless_session(env={"QT_QPA_PLATFORM": "minimal"}) is True
    assert single_instance.headless_session(env={"QT_QPA_PLATFORM": "windows"}) is False
    assert single_instance.headless_session(env={}) is False


def test_second_acquire_is_refused_until_the_first_unlocks(tmp_path):
    path = str(tmp_path / "rve-instance.lock")
    first = single_instance.acquire(path)
    try:
        assert isinstance(first, QLockFile), "the first instance must own the lock"
        assert single_instance.acquire(path) is None, "a second instance must be refused while the lock is held"
        first.unlock()
        second = single_instance.acquire(path)
        try:
            assert isinstance(second, QLockFile), "after the first instance exits the lock is available again"
        finally:
            second.unlock()
    finally:
        if first is not None:
            try:
                first.unlock()
            except Exception:
                pass


def test_main_wires_the_single_instance_guard_and_unlocks_before_exit():
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "main")
    called = "\n".join(ast.unparse(node) for node in ast.walk(main) if isinstance(node, ast.Call))
    assert "single_instance.alternative_allowed" in called
    assert "single_instance.acquire" in called
    assert "instance_lock.unlock" in called
    assert "single_instance.headless_session" in called
    # Refusal uses RVE's own themed message window, never a stock QMessageBox.
    assert "RegularQTPopup" in called
    assert "QMessageBox" not in called
    imports = "\n".join(ast.unparse(node) for node in ast.walk(main)
                        if isinstance(node, (ast.Import, ast.ImportFrom)))
    assert "QMessageBox" not in imports
    exec_line = next(node.lineno for node in ast.walk(main)
                     if isinstance(node, ast.Call) and ast.unparse(node).endswith("app.exec()"))
    unlock_line = next(node.lineno for node in ast.walk(main)
                       if isinstance(node, ast.Call) and "instance_lock.unlock" in ast.unparse(node))
    assert unlock_line > exec_line, "the instance lock must be released after the event loop ends"
