"""W3 service-path contract: one owner for service paths, no backend path drift.

`src/app_paths.py` is the ONLY module that builds service/cache paths or reads the cache-root env
overrides. W3 wires the backend's remaining four path consumers through CLI args resolved by
`src/ui/render/render_command.py` (`--gpu_profile_path`, `--ffmpeg_log_file`, `--mpv_log_file`,
`--int8_calib_cache`), so the backend never invents a cache root or writes a service file beside
`settings.txt`.

Two halves:
* a STATIC no-drift scanner over `src/**/*.py` and non-third-party `backend/**/*.py` (code string
  literals and cache-root env reads, docstrings/comments excluded), with a tiny reason-annotated
  allowlist and a self-test on synthetic violating snippets;
* RUNTIME contract tests for roots, accessors, env overrides, session isolation, legacy read
  fallback, sidecar parity and the W3 frontend -> backend wiring.
"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_REL = "src/app_paths.py"

#: Service filenames / cache-dir literals that may only appear in `src/app_paths.py` code.
#: Specific names come first so a hit reports the exact service file rather than the generic `log.txt`.
SERVICE_LITERALS = (
    "logs-terminal.txt", "preview-log.txt", "ffmpeg_log.txt", "mpv_log.txt",
    "layout-audit-", "fault-stack-", "log.txt", "backends.json",
    "changelog_cache.md", "engine-build-times.json", "gpu-profile.json",
    "int8-calib", ".report.json", ".srcpts", ".cache",
)

#: Env names only `src/app_paths.py` may read to construct a cache root.
ROOT_ENV_NAMES = ("XDG_CACHE_HOME", "RVE_CACHE_ROOT")

#: Directories excluded from the static scan (third-party / tests / generated runtime trees).
EXCLUDED_PARTS = frozenset({"tests", "__pycache__", "spandrel", "runtimes", "vendor", "kernels"})

#: Every pre-existing code literal outside app_paths, with its one-line justification.
#: A new entry must include a reason; a stale entry fails the real-tree test.
ALLOWED_CODE_LITERALS: dict[tuple[str, str], str] = {
    ("src/preview/transport/frame_names.py", ".srcpts"):
        "sidecar suffix constant; the path itself is built by sidecar_paths/app_paths",
    ("src/preview/transport/telemetry.py", "preview-log.txt"):
        "filename constant joined under app_paths.logs_dir(), never a root-relative path",
    ("src/sidecar_paths.py", ".report.json"):
        "sidecar suffix constant; the path itself is built by app_paths",
    ("src/sidecar_paths.py", ".srcpts"):
        "sidecar suffix constant; the path itself is built by app_paths",
    ("src/ui/devtools/nav_debug.py", "log.txt"):
        "display-only fallback string when Util.log_file is unavailable; never opens a file",
    ("src/ui/render/render_log.py", "engine-build-times.json"):
        "unused BUILD_HISTORY_FILE constant; the live path comes from app_paths",
    ("src/ui/render/terminal_log.py", "logs-terminal.txt"):
        "filename constant joined under app_paths.logs_dir(), never a root-relative path",
    ("backend/src/io/ffmpeg_write.py", "ffmpeg_log.txt"):
        "direct library caller default; Render/rve-backend always pass the resolved contract path",
    ("backend/src/pytorch/gpu_profile.py", "gpu-profile.json"):
        "DEFAULT_FILENAME data-container constant; callers supply the path",
    ("backend/src/render_video.py", ".srcpts"):
        "legacy inline suffix beside an output video, used only when srcpts_path is absent",
}


def _docstring_lines(source: str) -> set[int]:
    lines: set[int] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr):
                    lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def _scan_source(source: str) -> list[tuple[int, str, str]]:
    """Code-string hits `(line, kind, text)`; comments and docstrings are ignored."""
    doc_lines = _docstring_lines(source)
    hits: list[tuple[int, str, str]] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.STRING or token.start[0] in doc_lines:
            continue
        value = token.string.strip("rRuUbBfF")
        for literal in SERVICE_LITERALS:
            if literal in value:
                hits.append((token.start[0], literal, value))
                break
        for env in ROOT_ENV_NAMES:
            if env in value:
                hits.append((token.start[0], env, value))
    return hits


def _scan_tree(tree_root: Path) -> list[tuple[str, int, str, str]]:
    """Scan `src/**/*.py` and non-third-party `backend/**/*.py` under an arbitrary root."""
    violations: list[tuple[str, int, str, str]] = []
    for base in (tree_root / "src", tree_root / "backend"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(tree_root).as_posix()
            if rel == CONTRACT_REL or EXCLUDED_PARTS & set(path.relative_to(tree_root).parts):
                continue
            try:
                hits = _scan_source(path.read_text(encoding="utf-8", errors="replace"))
            except (SyntaxError, tokenize.TokenError):
                continue
            violations.extend((rel, line, kind, text) for line, kind, text in hits)
    return violations


def test_static_no_drift_scan_on_real_tree():
    """No service literal or cache-root env read outside app_paths without a documented reason."""
    hits = _scan_tree(ROOT)
    unexpected = [h for h in hits if (h[0], h[2]) not in ALLOWED_CODE_LITERALS]
    assert not unexpected, f"service path drift (no allowlist reason): {unexpected}"
    seen = {(rel, kind) for rel, _line, kind, _text in hits}
    stale = set(ALLOWED_CODE_LITERALS) - seen
    assert not stale, f"stale allowlist entries (remove them): {sorted(stale)}"


def test_static_scanner_turns_red_on_synthetic_violations(tmp_path):
    """A new root `log.txt` write or `~/.cache/foo` / XDG_CACHE_HOME root construction must fail."""
    (tmp_path / "src").mkdir()
    (tmp_path / "backend" / "src").mkdir(parents=True)
    (tmp_path / "src" / "app_paths.py").write_text('"log.txt"\n', encoding="utf-8")  # exempt owner
    (tmp_path / "src" / "new_helper.py").write_text(
        '"""Mentions log.txt and ~/.cache in a docstring on purpose."""\n'
        'def write():\n'
        '    with open("log.txt", "w") as handle:\n'
        '        handle.write("x")\n', encoding="utf-8")
    (tmp_path / "backend" / "src" / "new_backend.py").write_text(
        'import os\n'
        'root = os.environ.get("XDG_CACHE_HOME", "~/.cache")\n'
        'with open("mpv_log.txt", "w") as handle:\n'
        '    handle.write(root)\n', encoding="utf-8")
    hits = _scan_tree(tmp_path)
    pairs = {(rel, kind) for rel, _line, kind, _text in hits}
    assert ("src/new_helper.py", "log.txt") in pairs
    assert ("backend/src/new_backend.py", "mpv_log.txt") in pairs
    assert ("backend/src/new_backend.py", ".cache") in pairs
    assert ("backend/src/new_backend.py", "XDG_CACHE_HOME") in pairs
    assert ("src/app_paths.py", "log.txt") not in pairs, "the owner is exempt"


# --- runtime contract ------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_service_env(monkeypatch, tmp_path):
    """Every test in this file points the whole service root at a disposable temp dir."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for name in ("RVE_CACHE_ROOT", "RVE_LOG_FILE", "RVE_TERMINAL_LOG_FILE",
                 "RVE_PREVIEW_LOG_FILE", "RVE_INT8_CALIB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_service_root_and_every_accessor():
    from src import app_paths

    root = Path(app_paths.cache_root())
    assert root.name == "real-video-enhancer"
    assert root.parent == Path(os.environ["XDG_CACHE_HOME"])
    assert app_paths.logs_dir() == str(root / "logs")
    assert app_paths.reports_dir() == str(root / "reports")
    assert app_paths.cache_dir() == str(root / "cache")
    assert app_paths.state_dir() == str(root / "state")

    logs = app_paths.logs_dir()
    assert app_paths.log_file() == os.path.join(logs, "log.txt")
    assert app_paths.terminal_log_file() == os.path.join(logs, "logs-terminal.txt")
    assert app_paths.preview_log_file() == os.path.join(logs, "preview-log.txt")
    assert app_paths.layout_audit_path("20261225-120000") == os.path.join(logs, "layout-audit-20261225-120000.txt")
    assert app_paths.fault_stack_dir() == os.path.join(logs, "fault-stack")
    assert app_paths.ffmpeg_log_file() == os.path.join(logs, "ffmpeg_log.txt")
    assert app_paths.mpv_log_file() == os.path.join(logs, "mpv_log.txt")

    cache, state = app_paths.cache_dir(), app_paths.state_dir()
    assert app_paths.backends_file() == os.path.join(cache, "backends.json")
    assert app_paths.changelog_cache_file() == os.path.join(cache, "changelog_cache.md")
    assert app_paths.engine_build_times_file() == os.path.join(state, "engine-build-times.json")
    assert app_paths.gpu_profile_file() == os.path.join(state, "gpu-profile.json")
    assert app_paths.int8_calib_dir() == os.path.join(cache, "int8-calib")


def test_env_overrides_and_call_time_session_reset(monkeypatch, tmp_path):
    from src import app_paths

    explicit = tmp_path / "service-root"
    monkeypatch.setenv("RVE_CACHE_ROOT", str(explicit))
    assert app_paths.cache_root() == str(explicit)
    assert app_paths.gpu_profile_file() == str(explicit / "state" / "gpu-profile.json")
    assert app_paths.ffmpeg_log_file() == str(explicit / "logs" / "ffmpeg_log.txt")
    assert app_paths.mpv_log_file() == str(explicit / "logs" / "mpv_log.txt")
    assert app_paths.int8_calib_dir() == str(explicit / "cache" / "int8-calib")

    custom = tmp_path / "custom-calib"
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", str(custom))
    assert app_paths.int8_calib_dir() == str(custom)
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "0")
    assert app_paths.int8_calib_dir() == ""
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "off")
    assert app_paths.int8_calib_dir() == ""
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "")
    assert app_paths.int8_calib_dir() == str(explicit / "cache" / "int8-calib")

    monkeypatch.setenv("RVE_CACHE_ROOT", "  ")
    assert app_paths.cache_root() == str(tmp_path / "xdg" / "real-video-enhancer")


def test_legacy_read_fallback_and_settings_stay_in_app_root(tmp_path):
    from src import app_paths

    settings = tmp_path / "settings.txt"
    settings.write_text("precision,auto\n", encoding="utf-8")
    assert app_paths.legacy_app_root(str(settings)) == str(tmp_path)
    assert app_paths.legacy_gpu_profile_file(str(settings)) == str(tmp_path / "gpu-profile.json")
    assert app_paths.legacy_engine_build_times_file(str(settings)) == str(tmp_path / "engine-build-times.json")
    assert app_paths.legacy_backends_file().startswith(app_paths.legacy_cache_dir() + os.sep)
    assert app_paths.legacy_changelog_cache_file().startswith(app_paths.legacy_cache_dir() + os.sep)
    assert settings.parent == tmp_path
    assert not str(settings).startswith(app_paths.cache_root())


def test_sidecar_api_parity():
    from src import app_paths, sidecar_paths

    for output in ("/out/clip.mkv", "/other/clip.mkv", "relative.mkv"):
        assert os.path.basename(app_paths.sidecar_report_path(output)) == os.path.basename(
            sidecar_paths.report_path_for_output(output))
        assert os.path.basename(app_paths.sidecar_srcpts_path(output)) == os.path.basename(
            sidecar_paths.srcpts_path_for_output(output))
        assert app_paths.sidecar_report_path(output).startswith(app_paths.reports_dir() + os.sep)
        assert app_paths.sidecar_srcpts_path(output).startswith(app_paths.reports_dir() + os.sep)


def test_session_reset_in_a_fresh_process_never_writes_the_app_root(tmp_path):
    """A new process resolves under XDG_CACHE_HOME and leaves app-root service files untouched."""
    root_files = {name: (ROOT / name).exists()
                  for name in ("log.txt", "ffmpeg_log.txt", "mpv_log.txt",
                               "gpu-profile.json", "engine-build-times.json")}
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg")
    for name in ("RVE_CACHE_ROOT", "RVE_LOG_FILE", "RVE_TERMINAL_LOG_FILE",
                 "RVE_PREVIEW_LOG_FILE", "RVE_INT8_CALIB_CACHE"):
        env.pop(name, None)
    code = (
        "import sys; sys.path.insert(0, %r); from src import app_paths; "
        "from src import Util; Util.log('w3 isolated session'); "
        "print(app_paths.ffmpeg_log_file()); print(app_paths.mpv_log_file()); "
        "print(app_paths.gpu_profile_file()); print(app_paths.int8_calib_dir())"
    )
    result = subprocess.run([sys.executable, "-c", code % str(ROOT)],
                            cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    lines = result.stdout.strip().splitlines()
    service = tmp_path / "xdg" / "real-video-enhancer"
    assert lines == [
        str(service / "logs" / "ffmpeg_log.txt"),
        str(service / "logs" / "mpv_log.txt"),
        str(service / "state" / "gpu-profile.json"),
        str(service / "cache" / "int8-calib"),
    ]
    assert (service / "logs" / "log.txt").read_text(encoding="utf-8").strip() == "w3 isolated session"
    for name, existed in root_files.items():
        assert (ROOT / name).exists() == existed, f"the app root gained {name}"


def _flags(command: list[str], name: str) -> list[str]:
    return [command[index + 1] for index, item in enumerate(command) if item == name]


def test_build_command_passes_resolved_service_paths_and_int8_disable(monkeypatch, tmp_path):
    from test_render_command import FakeSettings, options

    from src import app_paths
    from src.ui.render.render_command import RenderPaths, build_command

    paths = RenderPaths(
        python="/opt/rve/python/bin/python",
        backend_path="/opt/rve/backend",
        cwd="/opt/rve",
        ffmpeg_path="/opt/rve/bin/ffmpeg",
        models_path="/opt/rve/models",
        custom_models_path="/opt/rve/models/custom",
        paused_shared_memory_id="paused_state_shm",
    )

    def _cmd():
        return build_command(options(), FakeSettings(), paths=paths, notice=lambda _m: None)

    command = _cmd()
    assert _flags(command, "--gpu_profile_path") == [app_paths.gpu_profile_file()]
    assert _flags(command, "--ffmpeg_log_file") == [app_paths.ffmpeg_log_file()]
    assert _flags(command, "--mpv_log_file") == [app_paths.mpv_log_file()]
    assert _flags(command, "--int8_calib_cache") == [str(tmp_path / "xdg" / "real-video-enhancer"
                                                          / "cache" / "int8-calib")]

    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "0")
    assert _flags(_cmd(), "--int8_calib_cache") == ["0"]
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "off")
    assert _flags(_cmd(), "--int8_calib_cache") == ["0"]
    custom = tmp_path / "custom-calib"
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", str(custom))
    assert _flags(_cmd(), "--int8_calib_cache") == [str(custom)]
    monkeypatch.setenv("RVE_CACHE_ROOT", str(tmp_path / "service"))
    command = _cmd()
    assert _flags(command, "--gpu_profile_path") == [str(tmp_path / "service" / "state" / "gpu-profile.json")]
    assert _flags(command, "--ffmpeg_log_file") == [str(tmp_path / "service" / "logs" / "ffmpeg_log.txt")]
    assert _flags(command, "--mpv_log_file") == [str(tmp_path / "service" / "logs" / "mpv_log.txt")]
    assert _flags(command, "--int8_calib_cache") == [str(custom)]


def test_backend_cli_accepts_the_four_service_path_flags(monkeypatch, tmp_path):
    """Run the real `HandleApplication.handleArguments` parser without importing torch/cv2."""
    import argparse

    namespace = {"argparse": argparse, "os": os}
    _extract_method(ROOT / "backend" / "rve-backend.py", None, "parse_size", namespace)
    handle_arguments = _extract_method(
        ROOT / "backend" / "rve-backend.py", "HandleApplication", "handleArguments", namespace,
    )
    argv = ["rve-backend.py",
            "--gpu_profile_path", str(tmp_path / "state" / "gpu-profile.json"),
            "--ffmpeg_log_file", str(tmp_path / "logs" / "ffmpeg_log.txt"),
            "--mpv_log_file", str(tmp_path / "logs" / "mpv_log.txt"),
            "--int8_calib_cache", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    args = handle_arguments(None)
    assert args.gpu_profile_path == str(tmp_path / "state" / "gpu-profile.json")
    assert args.ffmpeg_log_file == str(tmp_path / "logs" / "ffmpeg_log.txt")
    assert args.mpv_log_file == str(tmp_path / "logs" / "mpv_log.txt")
    assert args.int8_calib_cache == "0"


def _extract_method(source_path: Path, class_name: str | None, method_name: str, namespace: dict):
    """Compile one real function/method out of a torch-gated module for an offscreen path-only test."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    owner = (next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
             if class_name else tree)
    method = next(node for node in owner.body
                  if isinstance(node, ast.FunctionDef) and node.name == method_name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace[method_name]


def test_int8_cache_path_honours_explicit_dir_and_disable_tokens(monkeypatch, tmp_path):
    """Run the real `Int8Body._cache_path` source without importing torch/triton."""
    cache_path = _extract_method(
        ROOT / "backend" / "src" / "pytorch" / "compact" / "int8_body.py",
        "Int8Body", "_cache_path", {"os": os},
    )

    from src import app_paths

    class _Body:
        _model_digest = lambda self: "model1234"

    body = _Body()
    # The frontend passes app_paths.int8_calib_dir() on --int8_calib_cache, so the backend sees
    # an explicit path rather than constructing a cache root of its own.
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", app_paths.int8_calib_dir())
    path = cache_path(body, "fingerprint")
    assert path.endswith("model1234-fingerprint.pt")
    assert Path(path).parent == tmp_path / "xdg" / "real-video-enhancer" / "cache" / "int8-calib"

    custom = tmp_path / "custom-calib"
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", str(custom))
    assert cache_path(body, "fingerprint") == str(custom / "model1234-fingerprint.pt")
    for token in ("0", "off", ""):
        monkeypatch.setenv("RVE_INT8_CALIB_CACHE", token)
        assert cache_path(body, "fingerprint") == ""


def test_mpv_output_uses_the_contract_log_file(tmp_path):
    from src.io.mpv_output import MPVOutput

    class _Writer:
        inputFile = "/in/clip.mkv"
        writeProcess = None

    target = tmp_path / "logs" / "mpv_log.txt"
    output = MPVOutput(_Writer(), 64, 64, 24, 1, log_file=str(target))
    assert output.log_file == str(target)
    assert not target.exists(), "constructing MPVOutput must not open the log file"
    default = MPVOutput(_Writer(), 64, 64, 24, 1)
    assert default.log_file == os.devnull, "direct callers without a path never write root mpv_log.txt"


def test_render_legacy_gpu_profile_read_fallback_is_read_only(tmp_path):
    """Run the real `Render._gpu_profile_read_path` source without importing torch/cv2."""
    read_path = _extract_method(
        ROOT / "backend" / "src" / "render_video.py", "Render", "_gpu_profile_read_path",
        {"os": os, "GPU_PROFILE_FILENAME": "gpu-profile.json"},
    )

    class _Render:
        _gpu_profile_read_path = read_path

    contract = tmp_path / "state" / "gpu-profile.json"
    legacy = tmp_path / "gpu-profile.json"
    legacy.write_text("{}", encoding="utf-8")
    render = _Render()
    render.cwd = str(tmp_path)
    render.gpu_profile_path = str(contract)

    assert render._gpu_profile_read_path() == str(legacy)
    assert legacy.read_text(encoding="utf-8") == "{}" and not contract.exists()
    contract.parent.mkdir(parents=True)
    contract.write_text('{"new": 1}', encoding="utf-8")
    assert render._gpu_profile_read_path() == str(contract)
