"""Progress parser, failure classifier, hash-retry and subprocess-runner tests."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.runtime.runner import (  # noqa: E402
    CommandResult,
    HASH_MISMATCH_MARKER,
    MAX_HASH_MISMATCH_ATTEMPTS,
    ProgressParser,
    RuntimeEvent,
    STAGE_DOWNLOADING,
    STAGE_INSTALLING,
    STAGE_PREPARING,
    SubprocessRunner,
    classify_failure,
    run_with_hash_retry,
)
from src.runtime.verify import _run_probe_with_tick, build_verify_argv, verify_staging_root  # noqa: E402


def _path_join(*parts: str) -> str:
    return os.pathsep.join(parts)


def test_progress_parser_aggregates_bytes_across_downloads():
    parser = ProgressParser()
    first = parser.feed("Downloading artifact-one.whl\n")
    assert first and first[0].stage == STAGE_DOWNLOADING
    assert first[0].message == "Downloading runtime packages"
    assert "artifact-one" not in first[0].message

    p1 = parser.feed("Progress 50 of 100\n")
    assert p1[0].done_bytes == 50 and p1[0].total_bytes == 100
    assert p1[0].stage == STAGE_DOWNLOADING

    p2 = parser.feed("Progress 100 of 100\n")
    assert p2[0].done_bytes == 100 and p2[0].total_bytes == 100

    second = parser.feed("Downloading artifact-two.whl\n")
    assert second[0].done_bytes == 100 and second[0].total_bytes == 100

    p3 = parser.feed("Progress 10 of 200\n")
    assert p3[0].done_bytes == 110 and p3[0].total_bytes == 300
    assert p3[0].done_bytes >= p2[0].done_bytes
    assert p3[0].total_bytes >= p2[0].total_bytes

    # A new total without a fresh Downloading line also folds the previous artifact.
    p4 = parser.feed("Progress 5 of 50\n")
    assert p4[0].done_bytes == 305 and p4[0].total_bytes == 350


def test_progress_parser_maps_install_stage_once():
    events = []
    parser = ProgressParser(emit=events.append)
    assert parser.stage == STAGE_PREPARING
    parser.feed("Downloading wheel.whl\n")
    parser.feed("Progress 10 of 20\n")
    first_install = parser.feed("Installing collected packages: demo\n")
    assert first_install and first_install[0].stage == STAGE_INSTALLING
    again = parser.feed("Installing collected packages: other\n")
    assert again == ()
    assert events[-1].stage == STAGE_INSTALLING
    assert events[-1].done_bytes == 10 and events[-1].total_bytes == 20


@pytest.mark.parametrize(
    ("output", "returncode", "expected"),
    [
        (
            "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE.",
            1,
            "hash_mismatch",
        ),
        (
            "ERROR: Could not find a version that satisfies the requirement certifi==2026.11.20 "
            "(from versions: 2022.12.7)\nERROR: No matching distribution found for certifi==2026.11.20",
            1,
            "installation_error",
        ),
        ("ERROR: No matching distribution found for torch", 1, "installation_error"),
        ("ERROR: No matching distribution found for cuda", 1, "installation_error"),
        ("NewConnectionError: Failed to establish a new connection", 1, "network"),
        ("Temporary failure in name resolution", 1, "network"),
        ("Read timed out.", 1, "network"),
        ("SSLError: certificate verify failed", 1, "network"),
        ("Connection refused", 1, "network"),
        ("OSError: [Errno 28] No space left on device", 1, "disk_space"),
        ("ERROR: CUDA driver version is insufficient for CUDA runtime version", 1, "unsupported_gpu"),
        ("ERROR: unsupported GPU architecture", 1, "unsupported_gpu"),
        ("ERROR: some unrelated pip failure", 2, "installation_error"),
        ("", 3, "installation_error"),
    ],
)
def test_classify_failure_kinds(output, returncode, expected):
    kind, message = classify_failure(output, returncode)
    assert kind == expected
    assert message
    assert "\n" not in message


def test_classify_hash_mismatch_keeps_structured_marker_meaning():
    kind, message = classify_failure(f"ERROR: {HASH_MISMATCH_MARKER} FROM THE REQUIREMENTS FILE", 1)
    assert kind == "hash_mismatch"
    assert "hash" in message.lower()


def test_classify_resolution_failure_is_installation_error_with_actionable_message():
    output = (
        "Looking in indexes: https://pypi.org/simple, https://download.pytorch.org/whl/cu132\n"
        "ERROR: Could not find a version that satisfies the requirement certifi==2026.11.20 "
        "(from versions: 2022.12.7)\n"
        "ERROR: No matching distribution found for certifi==2026.11.20\n"
    )
    kind, message = classify_failure(output, 1)
    assert kind == "installation_error"
    assert "No matching distribution found" in message
    assert "certifi==2026.11.20" in message


def test_run_with_hash_retry_retries_only_hash_mismatch_once():
    seen = []
    retries = []

    def run_once(attempt):
        seen.append(attempt)
        if attempt == 1:
            return CommandResult(1, False, "out", "hash_mismatch", "bad hash", 1, True)
        return CommandResult(0, False, "ok", "", "done", 1, False)

    result = run_with_hash_retry(run_once, on_retry=lambda attempt, res: retries.append((attempt, res.error_kind)))
    assert result.returncode == 0
    assert result.attempts == 2
    assert seen == [1, 2]
    assert retries == [(1, "hash_mismatch")]
    assert MAX_HASH_MISMATCH_ATTEMPTS == 2


@pytest.mark.parametrize("kind", ["network", "installation_error", "disk_space", "unsupported_gpu", "cancelled"])
def test_run_with_hash_retry_does_not_retry_other_kinds(kind):
    calls = []

    def run_once(attempt):
        calls.append(attempt)
        return CommandResult(1, kind == "cancelled", "", kind, "failed", 1, False)

    result = run_with_hash_retry(run_once)
    assert calls == [1]
    assert result.error_kind == kind
    assert result.attempts == 1


def test_run_with_hash_retry_never_allows_more_than_two_attempts():
    calls = []

    def run_once(attempt):
        calls.append(attempt)
        return CommandResult(1, False, "", "hash_mismatch", "still bad", 1, True)

    result = run_with_hash_retry(run_once, max_attempts=99)
    assert calls == [1, 2]
    assert result.attempts == 2
    assert result.error_kind == "hash_mismatch"


def test_subprocess_runner_streams_progress_and_succeeds():
    events = []
    script = (
        "import sys\n"
        "sys.stdout.write('Downloading demo.whl\\n')\n"
        "sys.stdout.write('Progress 10 of 40\\n')\n"
        "sys.stdout.write('Progress 40 of 40\\n')\n"
        "sys.stdout.write('Installing collected packages: demo\\n')\n"
        "sys.stdout.write('Successfully installed demo\\n')\n"
    )
    runner = SubprocessRunner(sys.executable, poll_interval=0.01)
    result = runner.run([sys.executable, "-c", script], on_event=events.append)
    assert result.returncode == 0
    assert result.error_kind == ""
    assert result.cancelled is False
    stages = [event.stage for event in events]
    assert STAGE_DOWNLOADING in stages
    assert STAGE_INSTALLING in stages
    assert events[-1].done_bytes == 40 and events[-1].total_bytes == 40
    assert all(event.stage != "Done" for event in events)


def test_subprocess_runner_uses_shell_false_and_structured_failure():
    popen_calls = []

    class FakeProc:
        pid = -1
        returncode = 1

        def __init__(self, *args, **kwargs):
            popen_calls.append((args, kwargs))
            self.stdout = iter(["ERROR: THESE PACKAGES DO NOT MATCH THE HASHES\n"])
            self._done = False

        def poll(self):
            if not self._done:
                self._done = True
                return 1
            return 1

        def wait(self, timeout=None):
            return 1

        def terminate(self):
            pass

        def kill(self):
            pass

    runner = SubprocessRunner("/opt/python/bin/python3", popen_factory=FakeProc, poll_interval=0.01)
    result = runner.run(["/opt/python/bin/python3", "-m", "pip", "install", "x"])
    assert len(popen_calls) == 1
    _args, kwargs = popen_calls[0]
    assert kwargs["shell"] is False
    assert isinstance(kwargs["env"], dict)
    assert kwargs["env"]["PIP_NO_INPUT"] == "1"
    assert result.returncode == 1
    assert result.error_kind == "hash_mismatch"
    assert result.hash_mismatch is True


def test_subprocess_runner_cancel_terminates_process_group():
    cancel = threading.Event()
    timer = threading.Timer(0.25, cancel.set)
    timer.start()
    runner = SubprocessRunner(sys.executable, poll_interval=0.01, terminate_timeout=1.0, kill_timeout=1.0)
    try:
        result = runner.run(
            [sys.executable, "-c", "import time; print('Downloading x', flush=True); time.sleep(30)"],
            cancel_event=cancel,
        )
    finally:
        timer.cancel()
    assert result.cancelled is True
    assert result.error_kind == "cancelled"
    assert result.returncode != 0


def test_subprocess_runner_timeout_is_structured():
    runner = SubprocessRunner(sys.executable, poll_interval=0.01, terminate_timeout=0.5, kill_timeout=0.5)
    result = runner.run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout=0.2,
    )
    assert result.cancelled is False
    assert result.error_kind == "installation_error"
    assert "timed out" in result.message


def test_subprocess_runner_run_with_retry_retries_hash_mismatch_once(tmp_path):
    marker = tmp_path / "count.txt"
    script = (
        "from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "if n == 1:\n"
        "    print('ERROR: THESE PACKAGES DO NOT MATCH THE HASHES')\n"
        "    raise SystemExit(1)\n"
        "print('ok')\n"
    )
    runner = SubprocessRunner(sys.executable, poll_interval=0.01)
    retries = []
    result = runner.run_with_retry(
        [sys.executable, "-c", script],
        retry_hook=lambda attempt, res: retries.append((attempt, res.error_kind)),
    )
    assert result.returncode == 0
    assert result.attempts == 2
    assert marker.read_text() == "2"
    assert retries == [(1, "hash_mismatch")]


def test_subprocess_runner_missing_executable_is_structured(tmp_path):
    runner = SubprocessRunner(str(tmp_path / "does-not-exist-python"), poll_interval=0.01)
    result = runner.run([str(tmp_path / "does-not-exist-python"), "-c", "pass"])
    assert result.returncode == 127
    assert result.error_kind == "installation_error"
    assert "failed to start" in result.message


def test_subprocess_runner_on_tick_fires_while_child_is_quiet():
    ticks: list[int] = []
    runner = SubprocessRunner(sys.executable, poll_interval=0.01)
    result = runner.run(
        [sys.executable, "-c", "import time; time.sleep(0.15); print('ok')"],
        on_tick=lambda: ticks.append(1),
    )
    assert result.returncode == 0
    assert result.error_kind == ""
    assert "ok" in result.output
    assert len(ticks) >= 1


def test_subprocess_runner_on_tick_callback_exception_is_swallowed():
    calls: list[int] = []

    def broken_tick():
        calls.append(1)
        raise RuntimeError("ui pump exploded")

    runner = SubprocessRunner(sys.executable, poll_interval=0.01)
    result = runner.run(
        [sys.executable, "-c", "import time; time.sleep(0.08); print('ok')"],
        on_tick=broken_tick,
    )
    assert result.returncode == 0
    assert "ok" in result.output
    assert len(calls) >= 1


def test_verify_staging_root_on_tick_fires_and_preserves_outcomes(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "slowmod.py").write_text(
        "import time\ntime.sleep(0.25)\nVALUE = 1\n",
        encoding="utf-8",
    )
    (staging / "badmod.py").write_text(
        "raise ImportError('boom')\n",
        encoding="utf-8",
    )

    ticks: list[int] = []
    ok = verify_staging_root(
        sys.executable,
        staging,
        ("slowmod",),
        timeout=10,
        on_tick=lambda: ticks.append(1),
    )
    assert ok.ok is True
    assert "slowmod" in ok.modules
    assert len(ticks) >= 1

    failing_ticks: list[int] = []
    failed = verify_staging_root(
        sys.executable,
        staging,
        ("badmod",),
        timeout=10,
        on_tick=lambda: failing_ticks.append(1),
    )
    assert failed.ok is False
    assert failed.error_kind == "installation_error"
    assert "cannot import badmod" in failed.message
    assert len(failing_ticks) >= 1

    timeout_ticks: list[int] = []
    timed = verify_staging_root(
        sys.executable,
        staging,
        ("slowmod",),
        timeout=0.05,
        on_tick=lambda: timeout_ticks.append(1),
    )
    assert timed.ok is False
    assert timed.error_kind == "installation_error"
    assert "timed out" in timed.message
    assert len(timeout_ticks) >= 1

    swallowed = verify_staging_root(
        sys.executable,
        staging,
        ("slowmod",),
        timeout=10,
        on_tick=lambda: (_ for _ in ()).throw(RuntimeError("broken pump")),
    )
    assert swallowed.ok is True


def _clear_frozen(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)


def _set_frozen(monkeypatch, meipass="/opt/rve/_internal"):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", meipass, raising=False)


def test_default_and_build_env_sanitize_frozen_library_path(monkeypatch):
    _set_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
        "KEEP": "yes",
    })

    env = SubprocessRunner.default_env()
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["KEEP"] == "yes"
    assert env["PIP_NO_INPUT"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"

    explicit = SubprocessRunner.default_env({
        "LD_LIBRARY_PATH": _path_join("/usr/lib", "/opt/rve/_internal"),
        "KEEP": "yes",
    })
    assert explicit["LD_LIBRARY_PATH"] == "/usr/lib"
    assert explicit["PIP_NO_INPUT"] == "1"

    runner = SubprocessRunner(base_env={"LD_LIBRARY_PATH_ORIG": "/original/lib", "KEEP": "yes"})
    built = runner.build_env()
    assert built["LD_LIBRARY_PATH"] == "/original/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in built
    assert runner.build_env({"LD_LIBRARY_PATH_ORIG": "/override/lib"})["LD_LIBRARY_PATH"] == "/override/lib"


def test_default_and_build_env_keep_non_frozen_semantics(monkeypatch):
    _clear_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {
        "LD_LIBRARY_PATH": _path_join("/usr/lib", "/opt/rve/_internal"),
        "LD_LIBRARY_PATH_ORIG": "/untouched/lib",
        "KEEP": "yes",
    })

    env = SubprocessRunner.default_env()
    assert env["LD_LIBRARY_PATH"] == _path_join("/usr/lib", "/opt/rve/_internal")
    assert env["LD_LIBRARY_PATH_ORIG"] == "/untouched/lib"
    assert env["KEEP"] == "yes"
    assert env["PIP_NO_INPUT"] == "1"

    base = {"LD_LIBRARY_PATH": "/usr/lib", "LD_LIBRARY_PATH_ORIG": "/keep/lib"}
    copied = SubprocessRunner.default_env(base)
    assert copied["LD_LIBRARY_PATH_ORIG"] == "/keep/lib"
    assert copied is not base
    runner = SubprocessRunner(base_env=base)
    assert runner.build_env()["LD_LIBRARY_PATH_ORIG"] == "/keep/lib"
    assert runner.build_env({"KEEP": "yes"})["KEEP"] == "yes"


def test_runner_run_hands_sanitized_env_to_fake_child_when_frozen(monkeypatch):
    _set_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
        "KEEP": "yes",
    })
    calls = []

    class FakeProc:
        pid = -1
        returncode = 0

        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            self.stdout = iter(["ok\n"])
            self._done = False

        def poll(self):
            if not self._done:
                self._done = True
                return 0
            return 0

        def wait(self, timeout=None):
            return 0

    runner = SubprocessRunner("/opt/python/bin/python3", popen_factory=FakeProc, poll_interval=0.01)
    result = runner.run(["/opt/python/bin/python3", "-m", "pip", "install", "x"])
    assert result.returncode == 0
    _, kwargs = calls[0]
    assert kwargs["env"]["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in kwargs["env"]
    assert kwargs["env"]["KEEP"] == "yes"
    assert kwargs["env"]["PIP_NO_INPUT"] == "1"


def _verify_frozen_env(monkeypatch, staging, *, with_orig=True):
    """Run verify_staging_root with frozen state and a fake subprocess.run, returning captured env."""
    _set_frozen(monkeypatch)
    env_values = {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "KEEP": "yes",
    }
    if with_orig:
        env_values["LD_LIBRARY_PATH_ORIG"] = "/usr/local/lib"
    monkeypatch.setattr(os, "environ", env_values)
    calls: list[dict] = []

    class FakeCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def capture(**run_kwargs):
        calls.append(dict(run_kwargs))
        return FakeCompleted()

    monkeypatch.setattr("src.runtime.verify.subprocess.run", lambda argv, **kw: capture(**kw))
    result = verify_staging_root(sys.executable, staging, ("demo",), timeout=5)
    assert result.ok is True
    assert len(calls) == 1
    return calls[0]["env"]


def test_verify_staging_root_sanitizes_frozen_env_for_subprocess_run(monkeypatch, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    env = _verify_frozen_env(monkeypatch, staging)
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["KEEP"] == "yes"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"


def test_verify_staging_root_sanitizes_frozen_env_for_explicit_mapping(monkeypatch, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    _set_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {"KEEP": "from-parent"})
    calls: list[dict] = []

    class FakeCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **run_kwargs):
        calls.append(dict(run_kwargs))
        return FakeCompleted()

    monkeypatch.setattr("src.runtime.verify.subprocess.run", fake_run)
    explicit = {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "LD_LIBRARY_PATH_ORIG": "/explicit/lib",
        "CUSTOM": "1",
    }
    result = verify_staging_root(sys.executable, staging, ("demo",), timeout=5, env=explicit)
    assert result.ok is True
    env = calls[0]["env"]
    assert env["LD_LIBRARY_PATH"] == "/explicit/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["CUSTOM"] == "1"
    assert "KEEP" not in env


def test_verify_staging_root_sanitizes_frozen_env_for_tick_popen(monkeypatch, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    _set_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
        "KEEP": "yes",
    })
    calls: list[dict] = []

    class FakeProc:
        returncode = 0

        def __init__(self, argv, **popen_kwargs):
            calls.append(dict(popen_kwargs))
            self.stdout = type("S", (), {"read": lambda self: "", "close": lambda self: None})()
            self.stderr = type("S", (), {"read": lambda self: "", "close": lambda self: None})()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("src.runtime.verify.subprocess.Popen", FakeProc)
    result = verify_staging_root(
        sys.executable, staging, ("demo",), timeout=5, on_tick=lambda: None,
    )
    assert result.ok is True
    assert len(calls) == 1
    env = calls[0]["env"]
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["KEEP"] == "yes"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"


def test_run_probe_with_tick_passes_env_to_popen_unchanged(monkeypatch, tmp_path):
    """_run_probe_with_tick forwards the env supplied by verify_staging_root."""
    staging = tmp_path / "staging"
    staging.mkdir()
    calls: list[dict] = []

    class FakeProc:
        returncode = 0

        def __init__(self, argv, **popen_kwargs):
            calls.append(dict(popen_kwargs))
            self.stdout = type("S", (), {"read": lambda self: "", "close": lambda self: None})()
            self.stderr = type("S", (), {"read": lambda self: "", "close": lambda self: None})()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("src.runtime.verify.subprocess.Popen", FakeProc)
    argv = build_verify_argv(sys.executable, staging, ())
    result = _run_probe_with_tick(argv, {"KEEP": "yes"}, 5, lambda: None)
    assert result.returncode == 0
    assert calls[0]["env"] == {"KEEP": "yes"}


def test_verify_staging_root_sanitizes_frozen_env_for_subprocess_runner(monkeypatch, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    calls: list[dict] = []

    class FakeCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_runner(argv, **run_kwargs):
        calls.append(dict(run_kwargs))
        return FakeCompleted()

    _set_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
        "KEEP": "yes",
    })
    result = verify_staging_root(sys.executable, staging, ("demo",), timeout=5, subprocess_runner=fake_runner)
    assert result.ok is True
    assert len(calls) == 1
    env = calls[0]["env"]
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert calls[0]["shell"] is False


def test_verify_staging_root_non_frozen_env_semantics(monkeypatch, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    _clear_frozen(monkeypatch)
    parent_env = {
        "LD_LIBRARY_PATH": _path_join("/usr/lib", "/opt/rve/_internal"),
        "LD_LIBRARY_PATH_ORIG": "/untouched/lib",
        "KEEP": "yes",
    }
    monkeypatch.setattr(os, "environ", parent_env)
    calls: list[dict] = []

    class FakeCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **run_kwargs):
        calls.append(dict(run_kwargs))
        return FakeCompleted()

    monkeypatch.setattr("src.runtime.verify.subprocess.run", fake_run)
    result = verify_staging_root(sys.executable, staging, ("demo",), timeout=5)
    assert result.ok is True
    env = calls[0]["env"]
    assert env["LD_LIBRARY_PATH"] == _path_join("/usr/lib", "/opt/rve/_internal")
    assert env["LD_LIBRARY_PATH_ORIG"] == "/untouched/lib"
    assert env["KEEP"] == "yes"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env is not parent_env

    explicit = {"LD_LIBRARY_PATH": "/only/lib", "CUSTOM": "1"}
    result = verify_staging_root(sys.executable, staging, ("demo",), timeout=5, env=explicit)
    assert result.ok is True
    env = calls[1]["env"]
    assert env["LD_LIBRARY_PATH"] == "/only/lib"
    assert env["CUSTOM"] == "1"
    assert "KEEP" not in env


def test_verify_staging_root_frozen_bundle_strip_without_orig(monkeypatch, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    _set_frozen(monkeypatch)
    monkeypatch.setattr(os, "environ", {
        "LD_LIBRARY_PATH": _path_join("/opt/rve/_internal", "/usr/lib"),
        "KEEP": "yes",
    })
    env = _verify_frozen_env(monkeypatch, staging, with_orig=False)
    assert env["LD_LIBRARY_PATH"] == "/usr/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["KEEP"] == "yes"
