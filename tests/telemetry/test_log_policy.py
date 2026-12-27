"""The Logs block's policy: two levels, a bounded progress cadence, once-per-job phases.

The module is pure Python (stdlib only) so it runs on the cell interpreter, without Qt, torch or a GPU.
The backend's ``log()`` is exercised through the real function: the gate has to be at the emitter, not
only in the helper the emitter calls. The second half pins `src/app_paths.py`, the service-path contract
that owns the moved log defaults and env overrides.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

from backend.rve_backend.utils import LogPolicy


class _Clock:
    """A monotonic clock a test moves by hand."""

    def __init__(self, now: float = 0.0):
        self.now = float(now)

    def __call__(self) -> float:
        return self.now


def test_info_is_the_default_and_debug_is_off(monkeypatch):
    monkeypatch.delenv(LogPolicy.DEBUG_ENV, raising=False)
    assert LogPolicy.level_enabled(LogPolicy.LEVEL_INFO)
    assert LogPolicy.level_enabled(LogPolicy.LEVEL_WARN)
    assert LogPolicy.level_enabled(LogPolicy.LEVEL_ERROR)
    assert not LogPolicy.debug_enabled()
    assert not LogPolicy.level_enabled(LogPolicy.LEVEL_DEBUG)


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
def test_debug_switch_restores_debug_lines(monkeypatch, value):
    monkeypatch.setenv(LogPolicy.DEBUG_ENV, value)
    assert LogPolicy.debug_enabled()
    assert LogPolicy.level_enabled(LogPolicy.LEVEL_DEBUG)


@pytest.mark.parametrize("value", ["0", "false", "", "off", "no", "2"])
def test_falsey_debug_values_keep_debug_off(monkeypatch, value):
    monkeypatch.setenv(LogPolicy.DEBUG_ENV, value)
    assert not LogPolicy.debug_enabled()


def test_backend_log_gates_debug_at_the_emitter(monkeypatch, capsys):
    from backend.rve_backend.utils.util import log

    monkeypatch.delenv(LogPolicy.DEBUG_ENV, raising=False)
    log("per-frame detail: int8 tail", level=LogPolicy.LEVEL_DEBUG)
    assert "per-frame detail" not in capsys.readouterr().err

    log("phase: reader open 12.0 ms", level=LogPolicy.LEVEL_INFO)
    assert "BACKEND: phase: reader open 12.0 ms" in capsys.readouterr().err

    monkeypatch.setenv(LogPolicy.DEBUG_ENV, "1")
    log("per-frame detail: int8 tail", level=LogPolicy.LEVEL_DEBUG)
    assert "BACKEND: per-frame detail: int8 tail" in capsys.readouterr().err


def test_app_log_writes_debug_only_with_the_switch(monkeypatch, tmp_path):
    """The app side of the same rule: `src.Util.log` is the channel the pane's per-call lines go to (`seek: press`,
    `preview command`, `compare: the source frame ...`), and it must honour the switch the backend does."""
    from src import Util

    target = tmp_path / "log.txt"
    monkeypatch.setenv(Util.LOG_FILE_ENV, str(target))
    monkeypatch.delenv(LogPolicy.DEBUG_ENV, raising=False)

    Util.log("app: info line")
    Util.log("app: seek press", level=LogPolicy.LEVEL_DEBUG)
    text = target.read_text(encoding="utf-8")
    assert "app: info line" in text, "an info line is the record and must survive"
    assert "app: seek press" not in text, "a per-call line is off by default"

    monkeypatch.setenv(LogPolicy.DEBUG_ENV, "1")
    Util.log("app: seek press", level=LogPolicy.LEVEL_DEBUG)
    assert "app: seek press" in target.read_text(encoding="utf-8"), "the switch brings it back unchanged"


def test_progress_limiter_emits_once_per_second_window():
    clock = _Clock()
    limiter = LogPolicy.ProgressLimiter(interval_s=1.0, clock=clock)
    assert limiter.allow()
    clock.now = 0.25
    assert not limiter.allow()
    clock.now = 0.99
    assert not limiter.allow()
    clock.now = 1.0
    assert limiter.allow()


def test_progress_limiter_default_cadence_is_one_second():
    # Seconds, not percent: frame rate spans 3-1000 fps, so a percent cadence is unbounded in lines/s.
    assert LogPolicy.DEFAULT_PROGRESS_INTERVAL_S == 1.0
    limiter = LogPolicy.ProgressLimiter()
    assert limiter.interval_s == 1.0


def test_a_new_job_starts_a_new_progress_window():
    clock = _Clock(now=5.0)
    first = LogPolicy.ProgressLimiter(interval_s=1.0, clock=clock)
    assert first.allow()
    assert not first.allow()

    second = LogPolicy.ProgressLimiter(interval_s=1.0, clock=clock)
    assert second.allow()

    first.reset()
    assert first.allow()


def test_progress_limiter_maybe_emits_only_when_allowed():
    clock = _Clock()
    limiter = LogPolicy.ProgressLimiter(interval_s=1.0, clock=clock)
    emitted: list[str] = []
    assert limiter.maybe(lambda: emitted.append("first"))
    clock.now = 0.3
    assert not limiter.maybe(lambda: emitted.append("second"))
    assert emitted == ["first"]


def test_once_per_job_helper():
    phases = LogPolicy.JobPhases()
    assert phases.first("reader-open")
    assert not phases.first("reader-open")
    assert phases.first("writer-init")
    assert not phases.first("reader-open")
    assert phases.seen() == ("reader-open", "writer-init")

    # A new job is a new instance: the same key is emitted again.
    assert LogPolicy.JobPhases().first("reader-open")

    phases.reset()
    assert phases.first("reader-open")


CONTRACT = ROOT / "src" / "app_paths.py"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for name in ("RVE_CACHE_ROOT", "RVE_LOG_FILE", "RVE_TERMINAL_LOG_FILE", "RVE_PREVIEW_LOG_FILE"):
        monkeypatch.delenv(name, raising=False)


def _subprocess(code: str, env: dict[str, str]):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_app_paths_imports_only_the_stdlib():
    """No Qt, torch or app module may be pulled in just to find a service path."""
    tree = ast.parse(CONTRACT.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), f"non-stdlib imports: {imported - set(sys.stdlib_module_names)}"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["XDG_CACHE_HOME"] = str(ROOT / ".rve-subprocess-cache")
    _subprocess(
        "import sys; import src.app_paths as p; "
        "assert 'PySide6' not in sys.modules and 'torch' not in sys.modules; "
        "assert isinstance(p.log_file(), str)", env)


def test_xdg_cache_home_sets_the_root_at_call_time(monkeypatch, tmp_path):
    from src import app_paths

    assert app_paths.cache_root() == str(tmp_path / "xdg" / "real-video-enhancer")
    assert app_paths.logs_dir() == os.path.join(app_paths.cache_root(), "logs")
    assert app_paths.reports_dir() == os.path.join(app_paths.cache_root(), "reports")
    assert app_paths.cache_dir() == os.path.join(app_paths.cache_root(), "cache")
    assert app_paths.state_dir() == os.path.join(app_paths.cache_root(), "state")

    moved = tmp_path / "other-xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(moved))
    assert app_paths.cache_root() == str(moved / "real-video-enhancer")
    assert app_paths.logs_dir() == str(moved / "real-video-enhancer" / "logs")


def test_rve_cache_root_overrides_xdg_and_empty_means_default(monkeypatch, tmp_path):
    from src import app_paths

    explicit = tmp_path / "explicit-root"
    monkeypatch.setenv("RVE_CACHE_ROOT", str(explicit))
    assert app_paths.cache_root() == str(explicit)
    assert app_paths.logs_dir() == str(explicit / "logs")
    monkeypatch.setenv("RVE_CACHE_ROOT", "   ")
    assert app_paths.cache_root() == str(tmp_path / "xdg" / "real-video-enhancer")
    monkeypatch.delenv("RVE_CACHE_ROOT")
    assert app_paths.cache_root() == str(tmp_path / "xdg" / "real-video-enhancer")


@pytest.mark.parametrize("platform,localappdata,expected", [
    ("darwin", None, "home/Library/Caches/real-video-enhancer"),
    ("win32", "LOCALAPPDATA", "LocalAppData/real-video-enhancer"),
    ("win32", None, "home/AppData/Local/real-video-enhancer"),
    ("linux", None, "home/.cache/real-video-enhancer"),
])
def test_platform_cache_root_defaults(monkeypatch, tmp_path, platform, localappdata, expected):
    from src import app_paths

    home = tmp_path / "home"
    # POSIX `expanduser("~")` reads HOME; Windows `ntpath.expanduser` reads USERPROFILE. Stage both so the
    # simulated platform branches resolve to tmp_path/home on every host.
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(app_paths.sys, "platform", platform)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("RVE_CACHE_ROOT", raising=False)
    if localappdata:
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    else:
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert app_paths.cache_root() == str(tmp_path / expected)


def test_every_service_file_lives_under_the_service_root():
    from src import app_paths

    logs = app_paths.logs_dir()
    reports = app_paths.reports_dir()
    assert app_paths.log_file() == os.path.join(logs, "log.txt")
    assert app_paths.terminal_log_file() == os.path.join(logs, "logs-terminal.txt")
    assert app_paths.preview_log_file() == os.path.join(logs, "preview-log.txt")
    assert app_paths.layout_audit_path("20261225-120000") == os.path.join(logs, "layout-audit-20261225-120000.txt")
    assert app_paths.fault_stack_dir() == os.path.join(logs, "fault-stack")
    assert app_paths.sidecar_report_path("/out/clip.mkv").startswith(reports + os.sep)
    assert app_paths.sidecar_srcpts_path("/out/clip.mkv").startswith(reports + os.sep)


def test_file_env_overrides_win_over_the_service_root(monkeypatch, tmp_path):
    from src import app_paths

    monkeypatch.setenv("RVE_CACHE_ROOT", str(tmp_path / "service"))
    custom = tmp_path / "custom"
    monkeypatch.setenv("RVE_LOG_FILE", str(custom / "app.log"))
    monkeypatch.setenv("RVE_TERMINAL_LOG_FILE", str(custom / "terminal.log"))
    monkeypatch.setenv("RVE_PREVIEW_LOG_FILE", str(custom / "preview.log"))
    assert app_paths.log_file() == str(custom / "app.log")
    assert app_paths.terminal_log_file() == str(custom / "terminal.log")
    assert app_paths.preview_log_file() == str(custom / "preview.log")
    monkeypatch.setenv("RVE_LOG_FILE", "")
    assert app_paths.log_file() == str(tmp_path / "service" / "logs" / "log.txt")


def test_sidecar_names_match_the_existing_hash_contract():
    from src import app_paths, sidecar_paths

    for output in ("/out/clip.mkv", "/other/clip.mkv", "relative.mkv"):
        assert os.path.basename(app_paths.sidecar_report_path(output)) == os.path.basename(
            sidecar_paths.report_path_for_output(output))
        assert os.path.basename(app_paths.sidecar_srcpts_path(output)) == os.path.basename(
            sidecar_paths.srcpts_path_for_output(output))


def test_ensure_parent_creates_nested_dirs(tmp_path):
    from src import app_paths

    target = tmp_path / "deep" / "logs" / "log.txt"
    assert app_paths.ensure_parent(target) == str(target)
    assert target.parent.is_dir()


def test_default_app_log_and_session_reset_never_touch_the_app_root(tmp_path):
    """A fresh process resets the previous session under the service root, not `<app root>/log.txt`."""
    root_log = ROOT / "log.txt"
    existed_before = root_log.exists()
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg")
    for name in ("RVE_CACHE_ROOT", "RVE_LOG_FILE", "RVE_TERMINAL_LOG_FILE", "RVE_PREVIEW_LOG_FILE"):
        env.pop(name, None)
    log = tmp_path / "xdg" / "real-video-enhancer" / "logs" / "log.txt"
    code = "import sys; sys.path.insert(0, %r); from src import Util; Util.log(%r)"

    _subprocess(code % (str(ROOT), "session one line"), env)
    assert log.read_text(encoding="utf-8").strip() == "session one line"
    assert root_log.exists() == existed_before, "the app root gained a log.txt"

    _subprocess(code % (str(ROOT), "session two line"), env)
    text = log.read_text(encoding="utf-8")
    assert "session two line" in text
    assert "session one line" not in text, "the previous session's app log survived the import-time reset"
    assert root_log.exists() == existed_before


def test_default_terminal_log_uses_the_service_root_and_resets_per_process(monkeypatch, tmp_path):
    from src.render import terminal_log as module

    monkeypatch.setattr(module, "_RESET", set())
    monkeypatch.chdir(tmp_path)
    expected = tmp_path / "xdg" / "real-video-enhancer" / "logs" / "logs-terminal.txt"
    assert module.log_path() == expected

    for index in (1, 2):
        monkeypatch.setattr(module, "_RESET", set())
        writer = module.TerminalLog()
        writer.write(f"run {index}")
        writer.close()

    text = expected.read_text(encoding="utf-8")
    assert "run 2" in text and "run 1" not in text
    assert not (tmp_path / "logs-terminal.txt").exists(), "the terminal log landed in cwd"


def test_default_preview_log_uses_the_service_root_and_resets_per_session(monkeypatch, tmp_path):
    from src.preview.transport import telemetry

    monkeypatch.chdir(tmp_path)
    expected = tmp_path / "xdg" / "real-video-enhancer" / "logs" / "preview-log.txt"
    assert telemetry.log_path() == str(expected)
    telemetry.set_writer(None)
    telemetry._session_paths.clear()
    telemetry._open_file = None
    telemetry._opened_path = None
    try:
        telemetry.session_start(pane_w=500, pane_h=372, mode="single")
        assert expected.read_text(encoding="utf-8").startswith("# preview telemetry session ")
    finally:
        handle = telemetry._open_file
        if handle is not None:
            handle.close()
        telemetry._open_file = None
        telemetry._opened_path = None
    assert not (tmp_path / "preview-log.txt").exists(), "the preview log landed in cwd"


def test_all_three_writers_honour_their_env_overrides(monkeypatch, tmp_path):
    from src import Util
    from src.preview.transport import telemetry
    from src.render import terminal_log as terminal

    custom = tmp_path / "overrides"
    monkeypatch.setenv("RVE_CACHE_ROOT", str(tmp_path / "service"))
    monkeypatch.setenv("RVE_LOG_FILE", str(custom / "a.log"))
    monkeypatch.setenv("RVE_TERMINAL_LOG_FILE", str(custom / "b.log"))
    monkeypatch.setenv("RVE_PREVIEW_LOG_FILE", str(custom / "c.log"))
    assert Util.log_file() == str(custom / "a.log")
    assert str(terminal.log_path()) == str(custom / "b.log")
    assert telemetry.log_path() == str(custom / "c.log")
