"""Keep the render backend from taking the whole machine while it infers.

(measured 2026-12-07) and "нужно
что-то что будет работать и на винде и на линухе".

The backend is a separate process (`python backend/rve-backend.py ...`, spawned by `src/jobs/render_job.py`), so the
throttle is applied to that process and inherited by everything it spawns (ffmpeg included). Three independent levers,
all cross-platform:

* **Thread pools.** OpenMP/MKL/OpenBLAS/NumExpr read their thread count from the environment at import, on Windows and
  Linux alike, and torch sizes its intra-op pool from them. The cap leaves the UI one logical core (`thread_cap`); the
  share is `RVE_INFERENCE_CPU_PERCENT` (default 95, `100` disables the cap).
* **Scheduling priority.** The backend runs BELOW NORMAL on Windows and `nice 10` on POSIX (macOS included), so the
  desktop wins even when every core is busy.
* **CPU affinity.** On Linux and Windows the backend is pinned to all but one logical CPU, so the UI always has a core
  of its own. macOS has no affinity, only the priority.

Why not a cgroup quota: `CPUQuota` needs systemd (Linux only) and a `%` there is a share of ONE core, not of the
machine; a 95 % quota of all cores still lets the scheduler fill every core between the UI's wake-ups. Threads +
priority + one free core is what actually keeps a desktop responsive, and it is the same code on both systems.

A benchmark must disable it (`RVE_INFERENCE_CPU_PERCENT=100` and no affinity), or it measures the leash: see
`harness/docs/CODE_PATTERNS.md`.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

#: The share of the machine inference may use, in percent. Kept below 100 so the UI keeps a core even when the
#: thread count and the CPU mask cannot be applied (a restricted container, an OS without affinity).
DEFAULT_CPU_PERCENT = 95
#: The environment variables the math libraries read at import. `OMP_NUM_THREADS` is the one torch sizes itself
#: from; the others stop a BLAS/NumExpr pool from re-expanding behind torch's back.
THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
#: The CPU video encoder's thread budget (read by the backend's ffmpeg writer). `0` disables the cap; an unset,
#: empty or unparseable value falls back to the computed default.
ENCODER_THREADS_ENV = "RVE_ENCODER_THREADS"


def cpu_percent() -> int:
    """The configured share, clamped to 1..100; `100` means "no cap"."""
    raw = os.environ.get("RVE_INFERENCE_CPU_PERCENT", "")
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return DEFAULT_CPU_PERCENT
    return max(1, min(100, value))


def thread_cap(cpu_count: int | None = None, percent: int | None = None) -> int:
    """How many threads the backend may run: the share's worth, never ALL logical CPUs.

    Leaving at least one core free is the point (the UI, the compositor and the input stack live there). Above ~20
    logical CPUs a 95 % share already rounds to one core short, so the two rules agree; below that the one-core
    headroom wins, because a percentage that rounds back up to the full machine is no leash at all.
    """
    count = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    count = max(1, int(count))
    if count == 1:
        return 1
    share = cpu_percent() if percent is None else max(1, min(100, int(percent)))
    if share >= 100:
        return count
    return max(1, min(count - 1, round(count * share / 100)))


def _parse_encoder_threads(raw) -> int | None:
    """The explicit encoder thread value in *raw*, or None when unset, empty, invalid or negative.

    `0` is a valid explicit value here: it disables the encoder cap.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = int(text)
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None
    return value


def _default_encoder_thread_cap(cpu_count: int) -> int:
    count = max(1, int(cpu_count))
    if count <= 1:
        return 1
    return max(1, min(count - 1, count // 2 + 1))


def encoder_thread_cap(cpu_count: int | None = None) -> int:
    """How many threads a CPU video encoder (ffmpeg) may use; `0` means the cap is disabled.

    The default for N logical CPUs (N > 1) is `max(1, min(N - 1, N // 2 + 1))` - at least one logical CPU stays
    free for the UI and the encoder is kept off the whole machine (12 -> 7, 8 -> 5, 4 -> 3, 2 -> 1, 1 -> 1).

    `RVE_ENCODER_THREADS` overrides the default:
    * unset, empty or unparseable => the computed default;
    * a positive integer => that value, clamped to 1..N;
    * `0` => the cap is disabled and the helper returns `0`; consumers then add no `-threads` option.
    """
    count = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    explicit = _parse_encoder_threads(os.environ.get(ENCODER_THREADS_ENV))
    if explicit is None:
        return _default_encoder_thread_cap(count)
    if explicit == 0:
        return 0
    return max(1, min(count, explicit))


def backend_environment(base: Mapping[str, str] | None = None, cap: int | None = None) -> dict[str, str]:
    """`os.environ` (or *base*) with the thread pools capped, keeping any value the user set LOWER than the cap.

    A user's `OMP_NUM_THREADS=4` must survive on a 32-core machine: the cap is a ceiling, not an assignment.
    The CPU video encoder's `RVE_ENCODER_THREADS` budget is propagated too: a valid explicit value already in the
    environment (a positive integer or `0` to disable the cap) is preserved, anything else is replaced by the
    computed default as a decimal string. The backend passes this environment on to ffmpeg unchanged.
    In a frozen PyInstaller build the library path is sanitized first (see `frozen_child_environment`) so the
    external backend never inherits the app's bundled library directory; non-frozen output is unchanged.
    """
    from ..runtime.runner import frozen_child_environment

    env = frozen_child_environment(base)
    if env is None:
        env = dict(os.environ)
    ceiling = thread_cap() if cap is None else max(1, int(cap))
    for key in THREAD_ENV_KEYS:
        current = env.get(key, "").strip()
        if current.isdigit() and int(current) <= ceiling:
            continue
        env[key] = str(ceiling)
    if _parse_encoder_threads(env.get(ENCODER_THREADS_ENV)) is None:
        env[ENCODER_THREADS_ENV] = str(_default_encoder_thread_cap(os.cpu_count() or 1))
    return env


def limit_process(process) -> None:
    """Run the spawned backend below normal on all but one CPU, in place. Never raises.

    Children inherit both properties (priority class / nice and the affinity mask), so the backend's ffmpeg encodes
    are covered without a second call. A fake process (a test double with no `pid`) is a no-op, and so is an OS that
    refuses the call (macOS has no affinity; a container may deny the mask).
    """
    pid = getattr(process, "pid", None)
    if not pid:
        return
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a hard dependency of the app
        return
    try:
        child = psutil.Process(int(pid))
    except psutil.Error:  # pragma: no cover - the child exited between Popen and this call
        return
    try:
        if os.name == "nt":
            child.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            child.nice(10)
    except (psutil.Error, OSError, ValueError, AttributeError):  # pragma: no cover - denied by the OS
        pass
    try:
        cores = child.cpu_affinity()
    except (psutil.Error, AttributeError, NotImplementedError):  # pragma: no cover - macOS, restricted container
        return
    if len(cores) <= 1:
        return
    try:
        child.cpu_affinity(cores[:-1])
    except (psutil.Error, OSError, ValueError):  # pragma: no cover - denied by the OS
        pass
