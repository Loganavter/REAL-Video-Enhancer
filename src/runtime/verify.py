"""Staging-root import verification helpers for the RVE runtime manager.

The helpers here are deliberately small and side-effect free: they build a standalone
Python snippet, run it as a subprocess with the staging directory inserted at
``sys.path[0]`` and prove that every critical module resolves to a file *inside* the
staging root (never to the embedded interpreter's shared site-packages).  No Qt, no
package mutation and no writes outside the caller's own temporary process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

from .runner import frozen_child_environment

# Distribution (PEP 503 canonical) name -> importable top-level module name.
# Only packages whose import is a safe, meaningful runtime probe are listed; meta
# packages such as cuda-toolkit or nvidia-* are intentionally not import probes here.
DIST_MODULES: dict[str, tuple[str, ...]] = {
    "torch": ("torch",),
    "torchvision": ("torchvision",),
    "numpy": ("numpy",),
    "opencv-python-headless": ("cv2",),
    "opencv-python": ("cv2",),
    "opencv-contrib-python-headless": ("cv2",),
    "pillow": ("PIL",),
    "ncnn": ("ncnn",),
    "torch-tensorrt": ("torch_tensorrt",),
    "torch-tensorrt-rtx": ("torch_tensorrt",),
    "tensorrt": ("tensorrt",),
    "tensorrt-cu13": ("tensorrt",),
    "tensorrt-rtx": ("tensorrt_rtx",),
    "tensorrt-rtx-cu13": ("tensorrt_rtx",),
    "sympy": ("sympy",),
    "requests": ("requests",),
    "safetensors": ("safetensors",),
    "einops": ("einops",),
}


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of a staging import verification probe."""

    ok: bool
    message: str
    modules: tuple[str, ...] = ()
    error_kind: str = ""


def canonicalize_name(name: str) -> str:
    """PEP 503 canonical distribution name."""

    return "-".join(part for part in str(name or "").strip().lower().replace("_", "-").replace(".", "-").split("-") if part)


def distribution_name_from_pin(pin: str) -> str:
    """Return the canonical distribution name from a manifest ``name==version`` pin."""

    text = str(pin or "").strip()
    if "==" not in text:
        return canonicalize_name(text)
    name = text.split("==", 1)[0]
    if "[" in name:
        name = name.split("[", 1)[0]
    return canonicalize_name(name)


def critical_modules_for_entry(entry: object) -> tuple[str, ...]:
    """Return ordered, de-duplicated critical import names for a manifest channel/stack."""

    pins = getattr(entry, "pins", ()) or ()
    modules: list[str] = []
    for pin in pins:
        dist = distribution_name_from_pin(str(pin))
        for module in DIST_MODULES.get(dist, ()):
            if module not in modules:
                modules.append(module)
    return tuple(modules)


def is_within_root(root: str | os.PathLike, path: str | os.PathLike) -> bool:
    """Pure containment check using real paths (false when either value is empty)."""

    if not root or not path:
        return False
    root_real = os.path.realpath(os.fspath(root))
    path_real = os.path.realpath(os.fspath(path))
    try:
        return os.path.commonpath([root_real, path_real]) == root_real
    except ValueError:
        return False


_VERIFY_SCRIPT = r"""
import importlib, json, os, sys
staging = os.path.realpath(sys.argv[1])
modules = json.loads(sys.argv[2])
extra_roots = [os.path.realpath(item) for item in json.loads(sys.argv[3])]
for extra in extra_roots:
    if not os.path.isdir(extra) or os.path.islink(extra):
        sys.stderr.write("extra runtime root is not a plain directory: %r\n" % (extra,))
        sys.exit(12)
search_roots = list(extra_roots) + [staging]
for root_entry in reversed(search_roots):
    sys.path.insert(0, root_entry)
for name in modules:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:
        sys.stderr.write("cannot import %s: %s: %s\n" % (name, type(exc).__name__, exc))
        sys.exit(10)
    path = getattr(mod, "__file__", None)
    if not path:
        paths = list(getattr(mod, "__path__", []) or [])
        path = paths[0] if paths else None
    real = os.path.realpath(path) if path else None
    inside = False
    if real:
        try:
            inside = os.path.commonpath([staging, real]) == staging
        except ValueError:
            inside = False
    if not real or not inside:
        sys.stderr.write("%s resolved outside staging root: %r\n" % (name, path))
        sys.exit(11)
sys.exit(0)
"""


def _validate_extra_root(raw: str | os.PathLike) -> str:
    """Validate one raw extra runtime root without resolving symlinks.

    Returns the normalized absolute path only after proving the raw path exists,
    is a directory, and neither it nor any existing ancestor is a symlink.
    """

    raw_text = os.fspath(raw)
    if not raw_text:
        raise ValueError("extra runtime root path is empty")
    if any(part == ".." for part in raw_text.replace("\\", "/").split("/")):
        raise ValueError(f"extra runtime root contains traversal: {raw_text}")
    abs_path = os.path.abspath(raw_text)
    chain: list[str] = []
    current = abs_path
    while True:
        chain.append(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    for prefix in reversed(chain):
        if os.path.islink(prefix):
            raise ValueError(f"extra runtime root has a symlink path component: {raw_text}")
    if not os.path.exists(abs_path):
        raise ValueError(f"extra runtime root is missing: {raw_text}")
    if not os.path.isdir(abs_path):
        raise ValueError(f"extra runtime root is not a directory: {raw_text}")
    return abs_path


def build_verify_argv(
    python_executable: str | os.PathLike,
    staging_root: str | os.PathLike,
    modules: Iterable[str],
    extra_roots: Iterable[str | os.PathLike] = (),
) -> list[str]:
    """Return the subprocess argv used for a staging import probe (shell-free list).

    ``extra_roots`` are ordered search roots prepended before the staging root in
    Phase 3 bootstrap order (selected channel root, then stack overlay).  Critical
    modules are still required to resolve inside ``staging_root``.  Every extra root
    is validated raw before use; symlinked/missing/non-directory roots raise
    ``ValueError`` instead of being silently resolved.
    """

    module_list = sorted({str(item) for item in modules if str(item)})
    extra_list = [_validate_extra_root(item) for item in extra_roots]
    return [
        os.fspath(python_executable),
        "-c",
        _VERIFY_SCRIPT,
        os.path.realpath(os.fspath(staging_root)),
        json.dumps(module_list),
        json.dumps(extra_list),
    ]


def _run_probe_with_tick(
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout: float,
    on_tick: Callable[[], None],
) -> subprocess.CompletedProcess:
    """Run the probe subprocess while periodically invoking ``on_tick``.

    Mirrors ``subprocess.run(..., capture_output=True, text=True, timeout=timeout)``:
    returns a ``CompletedProcess``, raises ``TimeoutExpired`` after killing the
    child, and lets ``OSError``/other startup failures propagate unchanged.
    Callback exceptions are swallowed so a UI pump can never fail verification.
    """

    proc = subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(env),
        shell=False,
    )
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _drain(stream, chunks: list[str]) -> None:
        try:
            chunks.append(stream.read())
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    stdout_thread = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    stderr_thread = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    stdout_thread.start()
    stderr_thread.start()

    deadline = None if timeout is None else time.monotonic() + float(timeout)
    timed_out = False
    try:
        while True:
            try:
                on_tick()
            except Exception:
                pass
            if proc.poll() is not None:
                break
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                timed_out = True
                break
            wait = 0.05 if remaining is None else max(0.0, min(0.05, remaining))
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass

        if not timed_out:
            for thread in (stdout_thread, stderr_thread):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    if thread.is_alive():
                        timed_out = True
                        break
                    continue
                thread.join(timeout=remaining)
                if thread.is_alive():
                    timed_out = True
                    break
    finally:
        if timed_out:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass

    if timed_out:
        raise subprocess.TimeoutExpired(
            list(argv),
            timeout,
            output="".join(stdout_chunks),
            stderr="".join(stderr_chunks),
        )

    return subprocess.CompletedProcess(
        list(argv),
        proc.returncode,
        "".join(stdout_chunks),
        "".join(stderr_chunks),
    )


def verify_staging_root(
    python_executable: str | os.PathLike,
    staging_root: str | os.PathLike,
    modules: Iterable[str] = (),
    extra_roots: Iterable[str | os.PathLike] = (),
    *,
    timeout: float = 120.0,
    env: Mapping[str, str] | None = None,
    subprocess_runner=None,
    on_tick: Callable[[], None] | None = None,
) -> VerifyResult:
    """Run a subprocess import probe with ordered runtime roots on ``sys.path``.

    Search order is ``[*extra_roots, staging_root]`` (Phase 3 bootstrap order: the
    installed channel root first, then the stack staging root).  Every critical
    module in ``modules`` must still resolve to a file inside ``staging_root``;
    extra roots only satisfy imports of shared dependencies (for example a stack
    module importing torch from its required channel root).  The probe never
    writes into the base interpreter or app dirs.
    """

    module_tuple = tuple(sorted({str(item) for item in modules if str(item)}))
    root = os.fspath(staging_root)
    if not os.path.isdir(root) or os.path.islink(root):
        return VerifyResult(False, f"staging root is not a plain directory: {root}", module_tuple, "installation_error")
    extra_paths: list[str] = []
    for item in extra_roots:
        raw = os.fspath(item)
        try:
            extra_paths.append(_validate_extra_root(raw))
        except ValueError:
            return VerifyResult(
                False,
                f"extra runtime root is not a plain directory: {raw}",
                module_tuple,
                "installation_error",
            )
    extra_tuple = tuple(extra_paths)
    try:
        argv = build_verify_argv(python_executable, root, module_tuple, extra_roots=extra_tuple)
    except ValueError:
        return VerifyResult(
            False,
            f"extra runtime root is not a plain directory: {extra_tuple!r}",
            module_tuple,
            "installation_error",
        )
    sanitized = frozen_child_environment(env)
    probe_env = dict(os.environ if sanitized is None else sanitized)
    probe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_env["PYTHONNOUSERSITE"] = "1"
    probe_env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        if subprocess_runner is not None:
            completed = subprocess_runner(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=probe_env,
                shell=False,
            )
        elif on_tick is not None:
            completed = _run_probe_with_tick(argv, probe_env, timeout, on_tick)
        else:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=probe_env,
                shell=False,
            )
    except subprocess.TimeoutExpired:
        return VerifyResult(
            False,
            f"staging verification timed out after {timeout:g}s",
            module_tuple,
            "installation_error",
        )
    except OSError as exc:
        return VerifyResult(
            False,
            f"staging verification could not start interpreter: {exc}",
            module_tuple,
            "installation_error",
        )
    except Exception as exc:  # defensive: converted to structured action by callers
        return VerifyResult(
            False,
            f"staging verification failed to run: {type(exc).__name__}: {exc}",
            module_tuple,
            "installation_error",
        )
    returncode = int(getattr(completed, "returncode", 1))
    if returncode == 0:
        return VerifyResult(
            True,
            f"verified {len(module_tuple)} critical module(s) inside staging root",
            module_tuple,
            "",
        )
    detail = ""
    for stream in (getattr(completed, "stderr", ""), getattr(completed, "stdout", "")):
        if stream and str(stream).strip():
            lines = [line.strip() for line in str(stream).splitlines() if line.strip()]
            if lines:
                detail = lines[-1]
                break
    if not detail:
        detail = f"verification interpreter exited with code {returncode}"
    return VerifyResult(False, detail[:600], module_tuple, "installation_error")


__all__ = [
    "DIST_MODULES",
    "VerifyResult",
    "build_verify_argv",
    "canonicalize_name",
    "critical_modules_for_entry",
    "distribution_name_from_pin",
    "is_within_root",
    "verify_staging_root",
]

# Keep ``sys`` import referenced for tooling that reads declarations from this module.
_ = sys
