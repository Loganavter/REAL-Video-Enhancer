"""The debug keys stay environment-gated, and they keep both halves of the diagnosis.

`Ctrl+Shift+R` (repaint the window) and `Ctrl+Shift+H` (hide the widget under the cursor, log its chain) answer the two
opposite questions a stray rectangle can raise: "is it a stale frame?" and "is it painted by this widget?". They are
instruments for a bug report, not a user feature - so the app must arm them only under `RVE_UI_DEBUG_KEYS=1`, exactly
like the inspector.

The flag/shortcut checks are pure AST (the portable harness interpreter has no PySide6); the
service-path probes below use `qapp` and skip where PySide6 is missing.
"""

from __future__ import annotations

import ast
import os
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "REAL-Video-Enhancer.py"
MODULE = ROOT / "src" / "ui" / "devtools" / "debug_keys.py"


def test_the_debug_keys_module_keeps_its_flag_and_both_shortcuts() -> None:
    assert MODULE.is_file(), "src/ui/devtools/debug_keys.py is gone - the app imports it behind the flag"
    source = MODULE.read_text(encoding="utf-8")
    for needle in ("RVE_UI_DEBUG_KEYS", "Ctrl+Shift+R", "Ctrl+Shift+H", "def install", "def enabled"):
        assert needle in source, f"the debug keys lost {needle!r}"


def test_the_app_arms_the_debug_keys_only_when_asked() -> None:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    installs = [node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "install"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "debug_keys"]
    assert installs, "the app no longer installs the debug keys - the flag would do nothing"

    def guarded_by_debug_keys(node: ast.AST) -> bool:
        if not isinstance(node, ast.If):
            return False
        return any(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                   and call.func.attr == "enabled"
                   and isinstance(call.func.value, ast.Name) and call.func.value.id == "debug_keys"
                   for call in ast.walk(node.test))

    guards = [node for node in ast.walk(tree) if guarded_by_debug_keys(node)]
    assert guards, "the debug keys are installed without an enabled() guard - they would arm for every user"
    for node in guards:
        body_ids = {id(inner) for statement in node.body for inner in ast.walk(statement)}
        assert any(id(install) in body_ids for install in installs), (
            "the enabled() guard does not wrap the install call")


@pytest.fixture
def isolated_cache(monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    for name in ("RVE_CACHE_ROOT", "RVE_LOG_FILE", "RVE_TERMINAL_LOG_FILE", "RVE_PREVIEW_LOG_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return xdg / "real-video-enhancer" / "logs"


@pytest.fixture
def window(qapp):
    from PySide6.QtWidgets import QWidget

    widget = QWidget()
    widget.setObjectName("servicePathProbe")
    widget.resize(200, 100)
    return widget


def test_layout_audit_and_probe_default_into_service_logs(isolated_cache, window, tmp_path):
    from src.ui.devtools import layout_audit

    path = layout_audit.write(window)
    assert Path(path).parent == isolated_cache, path
    assert Path(path).name.startswith("layout-audit-") and Path(path).name.endswith(".txt")
    assert Path(path).read_text(encoding="utf-8").startswith("layout audit ")

    probe = layout_audit.write_probe(window)
    assert Path(probe).parent == isolated_cache, probe
    assert Path(probe).name.startswith("layout-probe-")
    assert not list(tmp_path.glob("layout-audit-*.txt")), "the audit landed in cwd"
    assert not list(tmp_path.glob("layout-probe-*.txt")), "the probe landed in cwd"
    assert not list(ROOT.glob("layout-audit-*.txt")), "the audit landed in the app root"


def test_layout_audit_explicit_directory_still_wins(isolated_cache, window, tmp_path):
    from src.ui.devtools import layout_audit

    override = tmp_path / "override"
    path = layout_audit.write(window, str(override))
    assert Path(path).parent == override
    probe = layout_audit.write_probe(window, str(override))
    assert Path(probe).parent == override


def test_debug_keys_fallback_and_audit_calls_use_service_paths(isolated_cache, monkeypatch, tmp_path):
    from src.ui.devtools import debug_keys

    # Force the fallback branch (when `src.Util.log` cannot be imported).
    monkeypatch.setitem(sys.modules, "src.Util", None)
    root_log = ROOT / "log.txt"
    existed_before = root_log.exists()
    debug_keys._log(None, "fallback line")
    text = (isolated_cache / "log.txt").read_text(encoding="utf-8")
    assert "[debug-keys] fallback line" in text, text
    assert root_log.exists() == existed_before, "the fallback wrote into the app root"

    source = Path(debug_keys.__file__).read_text(encoding="utf-8")
    assert "layout_audit.write(window)" in source, "the hotkey still passes _app_root()"
    assert "layout_audit.write_probe(window)" in source, "the probe hotkey still passes _app_root()"
    assert "_app_root" not in source, "the app-root path helper is still present"


def test_fault_stack_default_uses_service_logs_and_app_root_calls_are_redirected(isolated_cache, monkeypatch, tmp_path):
    from src.ui.devtools import fault_stack

    expected = isolated_cache / fault_stack.DUMP_DIRNAME
    assert expected.parent == isolated_cache, "fault-stack dumps must live under logs/"
    assert fault_stack.dump_dir() == str(expected)
    if not hasattr(signal, "SIGUSR1"):
        monkeypatch.delattr(sys, fault_stack.INSTALLED_ATTR, raising=False)
        assert fault_stack.install() is None, "without SIGUSR1 the fault stack must be a no-op"
        assert not getattr(sys, fault_stack.INSTALLED_ATTR, False)
        return
    monkeypatch.delattr(sys, fault_stack.INSTALLED_ATTR, raising=False)
    try:
        first = fault_stack.install()
        assert first is not None
        assert Path(first).parent == expected, first
        assert Path(first).name.startswith("hang-stack-")

        # The entry points pass the app root or cwd; those must not send dumps back to the app root.
        monkeypatch.delattr(sys, fault_stack.INSTALLED_ATTR, raising=False)
        second = fault_stack.install(os.getcwd())
        assert second is not None
        assert Path(second).parent == expected, second

        stale = expected / "hang-stack-19990101-000000.txt"
        stale.write_text("", encoding="utf-8")
        assert str(stale) in fault_stack.prune_empty()
        assert not stale.exists()

        explicit = tmp_path / "explicit-dumps"
        monkeypatch.delattr(sys, fault_stack.INSTALLED_ATTR, raising=False)
        third = fault_stack.install(str(explicit))
        assert third is not None
        assert Path(third).parent == explicit / fault_stack.DUMP_DIRNAME, third
    finally:
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, signal.SIG_DFL)
        monkeypatch.delattr(sys, fault_stack.INSTALLED_ATTR, raising=False)


def test_fault_stack_install_is_a_noop_when_sigusr1_is_unavailable(isolated_cache, monkeypatch):
    from src.ui.devtools import fault_stack

    expected = isolated_cache / fault_stack.DUMP_DIRNAME
    monkeypatch.delattr(sys, fault_stack.INSTALLED_ATTR, raising=False)
    monkeypatch.delattr(signal, "SIGUSR1", raising=False)
    assert fault_stack.install() is None
    assert not getattr(sys, fault_stack.INSTALLED_ATTR, False)
    assert not expected.exists(), "a unavailable-signal no-op must not create the dump directory"
