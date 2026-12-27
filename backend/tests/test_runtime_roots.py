"""Hermetic tests for backend runtime-root bootstrap (W2B).

No real torch / torchvision / tensorrt / torch_tensorrt / GPU / pip / network is used:
channel and stack roots are temporary directories with W2A-style ``runtime.json``
markers, and module resolution uses fake packages written into those roots.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
ROOTS_SOURCE = BACKEND / "rve_backend" / "utils" / "runtime_roots.py"

rr = importlib.import_module("backend.rve_backend.utils.runtime_roots")


@pytest.fixture(autouse=True)
def _restore_sys_path_and_state():
    original = list(sys.path)
    rr.reset_active_roots()
    try:
        yield
    finally:
        sys.path[:] = original
        rr.reset_active_roots()


def _marker_payload(kind: str, entry_id: str, *, requires_channel: str | None = None,
                    install_dir: str | None = None) -> dict:
    payload = {
        "schema": 1,
        "kind": kind,
        "id": entry_id,
        "manifest_digest": "a" * 64,
        "lock_target": "linux-x86_64-py312",
        "lock_path": f"runtime/locks/{entry_id}/linux-x86_64-py312.txt",
        "lock_sha256": "b" * 64,
        "packages": [{"name": "torch", "version": "2.15.0", "sha256": "c" * 64}],
        "installed_at": "2026-12-22T00:00:00+00:00",
        "source_distributions": [],
        "verified": True,
    }
    if kind == "stack":
        payload["requires_channel"] = requires_channel
        payload["install_dir"] = install_dir
    return payload


def _write_marker(root: Path, payload: dict | str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    marker = root / rr.MARKER_NAME
    if isinstance(payload, str):
        marker.write_text(payload, encoding="utf-8")
    else:
        marker.write_text(json.dumps(payload), encoding="utf-8")
    return marker


def _make_channel(app: Path, channel_id: str, *, marker: dict | str | None = None,
                  write_marker: bool = True) -> Path:
    root = app / "runtimes" / channel_id
    root.mkdir(parents=True, exist_ok=True)
    if write_marker:
        _write_marker(root, _marker_payload("channel", channel_id) if marker is None else marker)
    return root


def _make_stack(app: Path, flavor: str, channel_id: str, *, marker: dict | str | None = None,
                write_marker: bool = True) -> Path:
    root = app / "vendor" / rr.STACK_VENDOR_DIR_NAMES[flavor]
    root.mkdir(parents=True, exist_ok=True)
    if write_marker:
        payload = marker if marker is not None else _marker_payload(
            "stack",
            rr.STACK_IDS[flavor],
            requires_channel=channel_id,
            install_dir=f"vendor/{rr.STACK_VENDOR_DIR_NAMES[flavor]}",
        )
        _write_marker(root, payload)
    return root


def _write_fake_package(root: Path, name: str, code: str = "") -> Path:
    package = root / name
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(code, encoding="utf-8")
    return package


# --- channel_root validation ----------------------------------------------------------------------
def test_channel_root_resolves_marker_and_rejects_missing_or_traversal(tmp_path):
    app = tmp_path / "app"
    channel = _make_channel(app, "pytorch-cuda-cu132")
    assert rr.channel_root("pytorch-cuda-cu132", app) == str(channel)

    with pytest.raises(rr.RuntimeRootError, match="missing"):
        rr.channel_root("absent-channel", app)
    for bad in ("../escape", "/abs/path", "a/b", "..", ".", "a\\b", "", "UPPER", "a b"):
        with pytest.raises(rr.RuntimeRootError):
            rr.channel_root(bad, app)
    assert not (app / "escape").exists()


def test_channel_root_rejects_missing_corrupt_wrong_kind_and_symlink_markers(tmp_path):
    app = tmp_path / "app"

    missing = _make_channel(app, "missing-marker", write_marker=False)
    with pytest.raises(rr.RuntimeRootError, match="marker file is missing"):
        rr.channel_root("missing-marker", app)
    assert missing.is_dir()

    _make_channel(app, "bad-json", marker="{not json")
    with pytest.raises(rr.RuntimeRootError, match="invalid marker JSON"):
        rr.channel_root("bad-json", app)

    wrong_kind = _marker_payload("channel", "wrong-kind")
    wrong_kind["kind"] = "stack"
    _make_channel(app, "wrong-kind", marker=wrong_kind)
    with pytest.raises(rr.RuntimeRootError, match="kind"):
        rr.channel_root("wrong-kind", app)

    wrong_id = _marker_payload("channel", "other-id")
    _make_channel(app, "wrong-id", marker=wrong_id)
    with pytest.raises(rr.RuntimeRootError, match="id"):
        rr.channel_root("wrong-id", app)

    unverified = _marker_payload("channel", "unverified")
    unverified["verified"] = False
    _make_channel(app, "unverified", marker=unverified)
    with pytest.raises(rr.RuntimeRootError, match="verified"):
        rr.channel_root("unverified", app)

    truncated = _marker_payload("channel", "truncated")
    del truncated["packages"]
    _make_channel(app, "truncated", marker=truncated)
    with pytest.raises(rr.RuntimeRootError, match="missing required field"):
        rr.channel_root("truncated", app)

    # symlinked marker (the target lives outside the root)
    outside_marker = tmp_path / "outside-runtime.json"
    outside_marker.write_text(json.dumps(_marker_payload("channel", "symlink-marker")), encoding="utf-8")
    symlink_marker_root = _make_channel(app, "symlink-marker", write_marker=False)
    os.symlink(outside_marker, symlink_marker_root / rr.MARKER_NAME)
    with pytest.raises(rr.RuntimeRootError, match="symlink"):
        rr.channel_root("symlink-marker", app)

    # symlinked channel root
    real_root = _make_channel(tmp_path / "elsewhere", "symlink-root")
    os.symlink(real_root, app / "runtimes" / "symlink-root")
    with pytest.raises(rr.RuntimeRootError, match="symlink"):
        rr.channel_root("symlink-root", app)


def test_channel_root_rejects_symlinked_runtimes_directory(tmp_path):
    app = tmp_path / "app"
    real = tmp_path / "real-runtimes"
    _make_channel(tmp_path / "real-app", "chan")
    # Build the real runtimes tree beside the app, then symlink runtimes/ to it.
    real.mkdir()
    (real / "chan").mkdir()
    _write_marker(real / "chan", _marker_payload("channel", "chan"))
    app.mkdir()
    os.symlink(real, app / "runtimes")
    with pytest.raises(rr.RuntimeRootError, match="symlink"):
        rr.channel_root("chan", app)


def test_channel_root_honours_rve_app_dir_and_meipass_defaults(tmp_path, monkeypatch):
    app = tmp_path / "env-app"
    channel = _make_channel(app, "chan")
    monkeypatch.setenv("RVE_APP_DIR", str(app))
    assert rr.channel_root("chan") == str(channel)

    bundle = tmp_path / "bundle"
    bundle_channel = _make_channel(bundle, "chan")
    monkeypatch.delenv("RVE_APP_DIR", raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    assert rr.channel_root("chan") == str(bundle_channel)


# --- activate_roots ordering / scrubbing / state --------------------------------------------------
def test_activate_roots_orders_channel_then_stack_scrubs_other_roots_and_is_idempotent(tmp_path):
    app = tmp_path / "app"
    channel = _make_channel(app, "chan")
    other_channel = _make_channel(app, "other-chan")
    standard = _make_stack(app, "standard", "chan")
    rtx = _make_stack(app, "rtx", "chan")
    old_rx = app / "vendor" / "trt-rtx-2.14.0"
    old_rx.mkdir(parents=True)
    legacy_site = tmp_path / "legacy-site-packages"
    legacy_site.mkdir()

    original_entries = [
        str(other_channel),
        str(standard),
        str(rtx),
        str(old_rx),
        str(channel),
        "/unrelated/path",
        str(legacy_site),
    ]
    sys.path[:] = original_entries
    result = rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    assert result == [str(channel), str(rtx)]
    assert sys.path[:2] == [str(channel), str(rtx)]
    assert sys.path.count(str(channel)) == 1
    assert sys.path.count(str(rtx)) == 1
    assert str(other_channel) not in sys.path
    assert str(standard) not in sys.path
    assert str(old_rx) not in sys.path
    assert "/unrelated/path" in sys.path
    # Legacy site-packages stays behind the selected roots as last fallback.
    assert sys.path.index(str(legacy_site)) > sys.path.index(str(rtx))
    assert rr.active_roots() == [str(channel), str(rtx)]
    assert rr.active_channel_id() == "chan"
    assert rr.active_channel_root() == str(channel)
    assert rr.active_stack_flavor() == "rtx"
    assert rr.active_stack_root() == str(rtx)
    assert rr.active_app_root() == str(app.resolve())
    assert rr.active_state()["roots"] == [str(channel), str(rtx)]

    snapshot = list(sys.path)
    again = rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    assert again == result and sys.path == snapshot

    switched = rr.activate_roots("chan", stack_flavor="standard", app_root=app)
    assert switched == [str(channel), str(standard)]
    assert sys.path[:2] == [str(channel), str(standard)]
    assert str(rtx) not in sys.path

    channel_only = rr.activate_roots("chan", stack_flavor=None, app_root=app)
    assert channel_only == [str(channel)]
    assert sys.path[0] == str(channel)
    assert str(standard) not in sys.path and str(rtx) not in sys.path
    assert rr.active_stack_flavor() is None and rr.active_stack_root() is None

    cleared = rr.activate_roots(None, app_root=app)
    assert cleared == []
    assert str(channel) not in sys.path
    assert rr.active_roots() == []
    assert rr.active_state()["channel_id"] is None
    assert "/unrelated/path" in sys.path


def test_activate_roots_channel_root_stays_active_when_other_channel_was_selected(tmp_path):
    app = tmp_path / "app"
    first = _make_channel(app, "first")
    second = _make_channel(app, "second")
    sys.path[:] = [str(first), str(second), "/keep"]
    assert rr.activate_roots("second", app_root=app) == [str(second)]
    assert sys.path[0] == str(second)
    assert str(first) not in sys.path
    assert rr.activate_roots("first", app_root=app) == [str(first)]
    assert sys.path[0] == str(first)
    assert str(second) not in sys.path


def test_activate_roots_rejects_missing_or_corrupt_stack_markers_and_bad_flavor(tmp_path):
    app = tmp_path / "app"
    _make_channel(app, "chan")
    _make_stack(app, "standard", "chan", write_marker=False)
    bad = _marker_payload("stack", rr.STACK_IDS["rtx"], requires_channel="chan",
                          install_dir=f"vendor/{rr.STACK_VENDOR_DIR_NAMES['rtx']}")
    bad["packages"] = []
    _make_stack(app, "rtx", "chan", marker=bad)

    with pytest.raises(rr.RuntimeRootError, match="marker file is missing"):
        rr.activate_roots("chan", stack_flavor="standard", app_root=app)
    with pytest.raises(rr.RuntimeRootError, match="packages"):
        rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    with pytest.raises(rr.RuntimeRootError, match="unknown TensorRT stack flavor"):
        rr.activate_roots("chan", stack_flavor="auto", app_root=app)
    with pytest.raises(rr.RuntimeRootError):
        rr.activate_roots("../escape", app_root=app)

    # Stack marker bound to a different channel is refused.
    _make_stack(app, "rtx", "other-channel")
    with pytest.raises(rr.RuntimeRootError, match="requires channel"):
        rr.activate_roots("chan", stack_flavor="rtx", app_root=app)


def test_legacy_stack_only_activation_and_corrupt_marker_refusal(tmp_path):
    app = tmp_path / "app"
    legacy_rtx = _make_stack(app, "rtx", "chan", write_marker=False)
    sys.path[:] = ["/before"]
    assert rr.activate_roots(None, stack_flavor="rtx", app_root=app) == [str(legacy_rtx)]
    assert sys.path[0] == str(legacy_rtx)
    assert rr.active_roots() == [str(legacy_rtx)]
    assert rr.active_channel_id() is None
    assert rr.active_stack_flavor() == "rtx"

    # A marker that is present must still be valid even in legacy stack-only mode.
    _write_marker(legacy_rtx, "{broken")
    with pytest.raises(rr.RuntimeRootError, match="invalid marker JSON"):
        rr.activate_roots(None, stack_flavor="rtx", app_root=app)


# --- Windows DLL directory hook -------------------------------------------------------------------
def test_dll_directory_registration_is_windows_guarded_and_idempotent(tmp_path, monkeypatch):
    app = tmp_path / "app"
    channel = _make_channel(app, "chan")
    standard = _make_stack(app, "standard", "chan")
    rtx = _make_stack(app, "rtx", "chan")
    calls: list[str] = []

    def fake_add_dll_directory(path):
        calls.append(path)
        return object()

    monkeypatch.setattr(rr.os, "add_dll_directory", fake_add_dll_directory, raising=False)

    monkeypatch.setattr(rr.os, "name", "posix")
    rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    assert calls == []

    monkeypatch.setattr(rr.os, "name", "nt")
    rr.reset_active_roots()
    rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    assert calls == [str(channel), str(rtx)]
    rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    assert calls == [str(channel), str(rtx)]
    rr.activate_roots("chan", stack_flavor="standard", app_root=app)
    assert calls == [str(channel), str(rtx), str(standard)]


# --- import purity and selected-root resolution ---------------------------------------------------
def test_runtime_roots_module_imports_no_runtime_or_network_packages():
    source = ROOTS_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {
        "torch", "torchvision", "torch_tensorrt", "tensorrt",
        "PySide6", "qtpy", "subprocess", "socket", "http", "urllib", "requests",
    }
    assert imported.isdisjoint(forbidden), imported & forbidden
    assert "torch" not in imported


def test_activate_roots_resolves_critical_modules_under_selected_roots(tmp_path):
    app = tmp_path / "app"
    channel = _make_channel(app, "chan")
    rtx = _make_stack(app, "rtx", "chan")
    _write_fake_package(channel, "torch", "__version__ = '2.15.0'\n")
    _write_fake_package(channel, "torchvision", "__version__ = '0.29.1'\n")
    _write_fake_package(rtx, "torch_tensorrt", "__version__ = '2.15.0'\n")
    _write_fake_package(rtx, "tensorrt", "__version__ = '11.4.0'\n")
    legacy_site = tmp_path / "legacy-site-packages"
    _write_fake_package(legacy_site, "legacy_only_module", "VALUE = 1\n")
    sys.path.append(str(legacy_site))
    rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    importlib.invalidate_caches()
    names = ("torch", "torchvision", "torch_tensorrt", "tensorrt", "legacy_only_module")
    try:
        torch = importlib.import_module("torch")
        torchvision = importlib.import_module("torchvision")
        tt = importlib.import_module("torch_tensorrt")
        trt = importlib.import_module("tensorrt")
        legacy = importlib.import_module("legacy_only_module")
        assert Path(torch.__file__).resolve().is_relative_to(channel.resolve())
        assert Path(torchvision.__file__).resolve().is_relative_to(channel.resolve())
        assert Path(tt.__file__).resolve().is_relative_to(rtx.resolve())
        assert Path(trt.__file__).resolve().is_relative_to(rtx.resolve())
        # Embedded site-packages remains only as the last fallback for legacy modules.
        assert Path(legacy.__file__).resolve().is_relative_to(legacy_site.resolve())
        assert sys.path.index(str(legacy_site)) > sys.path.index(str(rtx))
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_ensure_active_roots_on_path_restores_recorded_order(tmp_path):
    app = tmp_path / "app"
    channel = _make_channel(app, "chan")
    rtx = _make_stack(app, "rtx", "chan")
    rr.activate_roots("chan", stack_flavor="rtx", app_root=app)
    sys.path.remove(str(channel))
    sys.path.remove(str(rtx))
    sys.path.insert(0, str(app / "runtimes" / "stale"))
    restored = rr.ensure_active_roots_on_path()
    assert restored == [str(channel), str(rtx)]
    assert sys.path[:2] == [str(channel), str(rtx)]
    assert str(app / "runtimes" / "stale") not in sys.path


# --- backend CLI parser / channel activation error path -------------------------------------------
def _run_backend_cli(args: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    full_env["PYTHONDONTWRITEBYTECODE"] = "1"
    full_env.pop("RVE_APP_DIR", None)
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, "rve-backend.py", *args],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=120,
        env=full_env,
    )


def test_cli_help_exposes_runtime_channel_flag():
    result = _run_backend_cli(["--help"])
    assert result.returncode == 0, result.stderr
    assert "--runtime-channel" in result.stdout


def test_cli_parser_runtime_channel_default_is_none_and_explicit_value_parses():
    code = (
        "import importlib.util, json, sys\n"
        "payload = json.loads(sys.argv[1])\n"
        "spec = importlib.util.spec_from_file_location('rve_backend_cli', 'rve-backend.py')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "app = object.__new__(mod.HandleApplication)\n"
        "sys.argv = ['rve-backend.py'] + payload\n"
        "args = app.handleArguments()\n"
        "print(json.dumps({'runtime_channel': args.runtime_channel, 'backend': args.backend, "
        "'preflight': args.preflight, 'tilesize': args.tilesize, 'list_backends': args.list_backends}))\n"
    )
    for payload in ([], ["--runtime-channel", "pytorch-cuda-cu132"]):
        result = subprocess.run(
            [sys.executable, "-c", code, json.dumps(payload)],
            cwd=BACKEND,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert result.returncode == 0, result.stderr
        parsed = json.loads(result.stdout.strip().splitlines()[-1])
        if payload:
            assert parsed["runtime_channel"] == "pytorch-cuda-cu132"
        else:
            assert parsed["runtime_channel"] is None
            # Legacy defaults are unchanged when the new flag is omitted.
            assert parsed["backend"] == "pytorch"
            assert parsed["preflight"] == "auto"
            assert parsed["tilesize"] == 0
            assert parsed["list_backends"] is False


def test_cli_missing_or_traversal_runtime_channel_fails_structured_nonzero(tmp_path):
    app = tmp_path / "empty-app"
    app.mkdir()
    missing = _run_backend_cli(
        ["--runtime-channel", "missing-chan", "--list_backends"],
        env={"RVE_APP_DIR": str(app)},
    )
    assert missing.returncode != 0
    assert "ERROR: RVE runtime channel 'missing-chan' could not be activated" in missing.stderr
    assert "Traceback" not in missing.stderr

    traversal = _run_backend_cli(
        ["--runtime-channel", "../escape", "--list_backends"],
        env={"RVE_APP_DIR": str(app)},
    )
    assert traversal.returncode != 0
    assert "ERROR: RVE runtime channel '../escape' could not be activated" in traversal.stderr
    assert "traversal" in traversal.stderr
    assert "Traceback" not in traversal.stderr
