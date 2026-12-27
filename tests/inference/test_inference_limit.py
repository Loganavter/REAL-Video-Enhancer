"""The backend's leash: inference may not take every core away from the UI.

(2026-12-07).

These rows pin the three levers `src/render/inference_limit.py` applies to the render process: the thread pools every math
library on both systems reads from the environment, the below-normal priority, and the one-core-free CPU mask. The
spawn rows use a real child, so a platform that silently refuses `nice`/affinity shows up here instead of on the
user's desktop.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from src.render.inference_limit import (
    DEFAULT_CPU_PERCENT,
    THREAD_ENV_KEYS,
    backend_environment,
    cpu_percent,
    limit_process,
    thread_cap,
)


def test_the_cap_leaves_one_core_for_the_ui():
    """A 12-thread machine gives the backend 11, an 8-thread one 7 - the UI's core is never in the budget."""
    assert thread_cap(12) == 11
    assert thread_cap(8) == 7
    assert thread_cap(4) == 3
    assert thread_cap(2) == 1
    assert thread_cap(1) == 1


def test_the_percentage_is_a_ceiling_and_a_share():
    """50 % of 10 is 5; 100 % is the whole machine on purpose (the measurement switch)."""
    assert thread_cap(10, percent=50) == 5
    assert thread_cap(10, percent=100) == 10
    assert thread_cap(32, percent=95) == 30   # 95 % rounds to 30, and 32 - 1 = 31 is the other bound


def test_the_percentage_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("RVE_INFERENCE_CPU_PERCENT", "50")
    assert cpu_percent() == 50
    assert thread_cap(8) == 4
    monkeypatch.setenv("RVE_INFERENCE_CPU_PERCENT", "nonsense")
    assert cpu_percent() == DEFAULT_CPU_PERCENT


def test_every_thread_pool_is_capped_and_a_lower_user_value_survives():
    """`OMP_NUM_THREADS=2` on a big machine must stay 2 - the cap is a ceiling, not an assignment."""
    env = backend_environment({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "64", "KEEP": "yes"}, cap=7)
    assert env["OMP_NUM_THREADS"] == "2", "a user's lower value was raised"
    assert env["MKL_NUM_THREADS"] == "7", "a user's higher value was not clamped"
    assert env["KEEP"] == "yes", "the rest of the environment was dropped"
    for key in THREAD_ENV_KEYS:
        assert env[key], f"{key} was not set"
        assert int(env[key]) <= 7


def test_the_child_really_reads_the_capped_pool():
    """The env reaches the backend interpreter: torch sizes its pool from `OMP_NUM_THREADS` at import."""
    env = backend_environment(cap=3)
    out = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ['OMP_NUM_THREADS'])"],
        env=env, capture_output=True, text=True, timeout=30, check=True,
    ).stdout.strip()
    assert out == "3"


def test_frozen_backend_environment_sanitizes_library_path_and_still_caps(monkeypatch):
    """A frozen build must not leak PyInstaller's bundled libs into the backend, while the thread cap still applies."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", "/opt/rve/_internal", raising=False)
    base = {
        "LD_LIBRARY_PATH": "/opt/rve/_internal:/usr/lib",
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
        "OMP_NUM_THREADS": "64",
        "KEEP": "yes",
    }
    env = backend_environment(base, cap=5)

    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["OMP_NUM_THREADS"] == "5"
    assert env["KEEP"] == "yes"
    assert base["LD_LIBRARY_PATH"] == "/opt/rve/_internal:/usr/lib", "the caller's mapping was mutated"


def test_non_frozen_backend_environment_is_identical_for_an_explicit_mapping(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    base = {"LD_LIBRARY_PATH": "/usr/lib", "LD_LIBRARY_PATH_ORIG": "/ignored", "KEEP": "yes"}
    env = backend_environment(base, cap=4)
    assert env["LD_LIBRARY_PATH"] == "/usr/lib"
    assert env["LD_LIBRARY_PATH_ORIG"] == "/ignored"
    assert env["KEEP"] == "yes"
    assert env["OMP_NUM_THREADS"] == "4"


def test_a_fake_process_is_a_no_op():
    """A test double with no `pid` (the render-job fakes) must not raise."""
    limit_process(object())


def test_the_backend_is_started_below_normal_on_its_own_cpus():
    """A real child: BELOW NORMAL / nice 10, and one fewer CPU than the parent could use."""
    psutil = pytest.importorskip("psutil")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        limit_process(child)
        process = psutil.Process(child.pid)
        if os.name == "nt":
            assert process.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
        else:
            assert process.nice() == 10
        try:
            cores = process.cpu_affinity()
        except (AttributeError, NotImplementedError):  # macOS: priority only
            cores = None
        if cores is not None:
            parent = len(psutil.Process().cpu_affinity())
            assert len(cores) == max(1, parent - 1), (
                f"the backend kept {len(cores)} of the parent's {parent} CPUs")
    finally:
        child.kill()
        child.wait()
