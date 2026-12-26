"""Subprocess runner, pip progress parser and structured error classifier.

Only the standard library is used: no Qt, no network calls, no package mutation of
shared site-packages.  The runner streams a child command's combined stdout/stderr,
maps raw pip ``Progress N of M`` lines to aggregate byte progress as
:class:`RuntimeEvent` values, stops a cancelled child through its process group and
returns a structured :class:`CommandResult`.  Raw pip output never goes to a log;
only a concise structured failure message is kept for the UI.
"""

from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

#: Library search path variables PyInstaller rewrites for the frozen bootloader on Linux/AIX; on other platforms it
#: uses DYLD_LIBRARY_PATH/LIBPATH or PATH-style variables, and the documented escape hatch is the matching ``_ORIG``.
_FROZEN_LIBRARY_VARS = ("LD_LIBRARY_PATH", "LIBPATH")


def _is_frozen() -> bool:
    """Whether this process is running from a PyInstaller bundle (no Qt/constants import; pure stdlib)."""
    return bool(getattr(sys, "frozen", False)) or bool(getattr(sys, "_MEIPASS", None))


def _bundle_library_roots() -> list[str]:
    """Directories whose library paths a frozen bootloader may prepend (the _MEIPASS dir, or the app dir)."""
    roots: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(os.path.normpath(os.fspath(meipass)))
    else:
        executable = getattr(sys, "executable", "")
        if executable:
            roots.append(os.path.normpath(os.path.dirname(os.fspath(executable))))
    return roots


def _under_any_root(entry: str, roots: list[str]) -> bool:
    normalized = os.path.normpath(entry)
    for root in roots:
        if normalized == root or normalized.startswith(root + os.sep):
            return True
    return False


def frozen_child_environment(base: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """The environment to hand to an external child process, sanitized for a PyInstaller frozen parent.

    PyInstaller's bootloader prepends its bundled library directory to ``LD_LIBRARY_PATH`` (Linux) / ``LIBPATH``
    and saves the unmodified value in the matching ``_ORIG`` variable.  An external portable Python/backend child
    must not inherit bundled libraries from the frozen app (they can shadow the child's own or the GPU stack's
    libraries), so in a frozen build the original is restored and the marker dropped, or - when no marker exists -
    the bundle directory entries are stripped from the path variable.  Unrelated variables (thread caps, user
    settings) are untouched.

    In a normal (non-frozen) checkout the environment is passed through unchanged: ``None`` for ``base=None`` so a
    caller's ``Popen(env=None)`` keeps inheriting the parent environment, and a shallow copy for an explicit mapping.
    """
    if not _is_frozen():
        return None if base is None else dict(base)

    env = dict(os.environ if base is None else base)
    roots = _bundle_library_roots()
    for variable in _FROZEN_LIBRARY_VARS:
        original_key = f"{variable}_ORIG"
        if original_key in env:
            original = env.pop(original_key)
            if original == "":
                env.pop(variable, None)
            else:
                env[variable] = original
            continue
        if variable not in env:
            continue
        value = env[variable]
        if not value:
            env.pop(variable, None)
            continue
        kept = [
            entry
            for entry in value.split(os.pathsep)
            if entry and not _under_any_root(entry, roots)
        ]
        if kept:
            env[variable] = os.pathsep.join(kept)
        else:
            env.pop(variable, None)
    return env


HASH_MISMATCH_MARKER = "DO NOT MATCH THE HASHES"
MAX_HASH_MISMATCH_ATTEMPTS = 2

PROGRESS_LINE_RE = re.compile(r"^Progress\s+(?P<done>\d+)\s+of\s+(?P<total>\d+)\s*$")

STAGE_PREPARING = "Preparing"
STAGE_DOWNLOADING = "Downloading"
STAGE_INSTALLING = "Installing"
STAGE_VERIFYING = "Verifying"
STAGE_DONE = "Done"
STAGE_FAILED = "Failed"
STAGE_CANCELLED = "Cancelled"

EVENT_STAGES = frozenset({
    STAGE_PREPARING,
    STAGE_DOWNLOADING,
    STAGE_INSTALLING,
    STAGE_VERIFYING,
    STAGE_DONE,
    STAGE_FAILED,
    STAGE_CANCELLED,
})

ERROR_KINDS = frozenset({
    "network",
    "hash_mismatch",
    "unsupported_gpu",
    "disk_space",
    "installation_error",
    "cancelled",
})


@dataclass(frozen=True)
class RuntimeEvent:
    """The only progress contract exposed by the runtime manager/runner."""

    stage: str
    message: str
    done_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class CommandResult:
    """Structured outcome of one child command invocation."""

    returncode: int
    cancelled: bool = False
    output: str = ""
    error_kind: str = ""
    message: str = ""
    attempts: int = 1
    hash_mismatch: bool = False


class ProgressParser:
    """Map pip ``--progress-bar raw`` output to aggregate byte progress events.

    ``Progress N of M`` is per downloaded artifact.  When a new ``Downloading`` line
    starts another artifact (or a progress line moves to a different total), the
    previous artifact's bytes are folded into ``finished_bytes`` so ``done_bytes``
    and ``total_bytes`` grow monotonically across the whole install.
    """

    def __init__(self, emit: Callable[[RuntimeEvent], None] | None = None) -> None:
        self._emit = emit
        self.finished_bytes = 0
        self.current_total = 0
        self.current_done = 0
        self.last_done = 0
        self.last_total = 0
        self.stage = STAGE_PREPARING
        self._installing_seen = False

    def _event(self, stage: str, message: str, done: int, total: int) -> tuple[RuntimeEvent, ...]:
        done = max(0, int(done))
        total = max(done, int(total))
        if done < self.last_done:
            done = self.last_done
        if total < self.last_total:
            total = self.last_total
        self.last_done = done
        self.last_total = total
        self.stage = stage
        event = RuntimeEvent(stage=stage, message=message, done_bytes=done, total_bytes=total)
        if self._emit is not None:
            self._emit(event)
        return (event,)

    def _finish_current(self) -> None:
        if self.current_total > 0:
            self.finished_bytes += self.current_total
        elif self.current_done > 0:
            self.finished_bytes += self.current_done
        self.current_total = 0
        self.current_done = 0

    def feed(self, line: str) -> tuple[RuntimeEvent, ...]:
        text = str(line or "").rstrip("\r\n")
        stripped = text.strip()
        if not stripped:
            return ()

        if stripped.startswith("Downloading ") or stripped.startswith("Downloading:"):
            self._finish_current()
            return self._event(
                STAGE_DOWNLOADING,
                "Downloading runtime packages",
                self.finished_bytes,
                self.finished_bytes,
            )

        match = PROGRESS_LINE_RE.match(stripped)
        if match:
            done = int(match.group("done"))
            total = int(match.group("total"))
            if total <= 0:
                return ()
            if self.current_total > 0 and total != self.current_total:
                self._finish_current()
            self.current_total = total
            self.current_done = done
            aggregate_done = self.finished_bytes + done
            aggregate_total = self.finished_bytes + total
            return self._event(
                STAGE_DOWNLOADING,
                f"Downloading {aggregate_done} of {aggregate_total} bytes",
                aggregate_done,
                aggregate_total,
            )

        if (
            stripped.startswith("Installing collected packages")
            or stripped.startswith("Building wheel")
            or stripped.startswith("Successfully built")
            or stripped.startswith("Successfully installed")
        ):
            if not self._installing_seen or self.stage != STAGE_INSTALLING:
                self._installing_seen = True
                return self._event(
                    STAGE_INSTALLING,
                    "Installing runtime packages",
                    self.last_done,
                    self.last_total,
                )
        return ()

    @property
    def done_bytes(self) -> int:
        return self.last_done

    @property
    def total_bytes(self) -> int:
        return self.last_total


_NETWORK_PATTERNS = (
    "failed to establish a new connection",
    "temporary failure in name resolution",
    "temporary failure resolving",
    "name or service not known",
    "nodename nor servname",
    "newconnectionerror",
    "connectionerror",
    "connection reset",
    "connection refused",
    "connection timed out",
    "read timed out",
    "connect timeout",
    "sslerror",
    "ssl: certificate",
    "proxyerror",
    "proxy error",
    "network is unreachable",
    "max retries exceeded",
    "urlopen error",
    "retrying (retry",
)

_DISK_PATTERNS = (
    "no space left on device",
    "errno 28",
    "enospc",
    "there is not enough space",
    "not enough space on the disk",
    "not enough disk space",
)

_UNSUPPORTED_GPU_PATTERNS = (
    "unsupported gpu",
    "gpu is not supported",
    "no cuda gpus are available",
    "cuda driver version is insufficient",
    "cuda driver",
    "nvidia driver",
    "no nvidia",
    "requires a cuda",
    "cuda is not available",
    "compute capability",
    "unsupported compute",
    "not a supported wheel on this platform",
)


def _condense(failure_text: str, returncode: int) -> str:
    lines = [line.strip() for line in str(failure_text or "").splitlines() if line.strip()]
    chosen = ""
    for line in lines:
        lowered = line.lower()
        if "error:" in lowered or "exception" in lowered or "failed" in lowered:
            chosen = line
    if not chosen and lines:
        chosen = lines[-1]
    if not chosen:
        return f"command failed with exit code {returncode}"
    if len(chosen) > 500:
        chosen = chosen[:497] + "..."
    return f"command failed with exit code {returncode}: {chosen}"


def classify_failure(output: str, returncode: int) -> tuple[str, str]:
    """Classify a failed pip/verify command output into a structured error kind."""

    text = str(output or "")
    lowered = text.lower()
    if HASH_MISMATCH_MARKER in text or "hash mismatch" in lowered or "hashes do not match" in lowered:
        return (
            "hash_mismatch",
            "wheel hash mismatch: pip refused a downloaded artifact whose hash did not match the lock",
        )
    if any(pattern in lowered for pattern in _DISK_PATTERNS):
        return ("disk_space", "insufficient disk space while installing runtime packages")
    if any(pattern in lowered for pattern in _UNSUPPORTED_GPU_PATTERNS):
        return ("unsupported_gpu", "host GPU/driver is not supported by the selected runtime packages")
    if any(pattern in lowered for pattern in _NETWORK_PATTERNS):
        return ("network", "network error while downloading runtime packages")
    return ("installation_error", _condense(text, returncode))


def run_with_hash_retry(
    run_once: Callable[[int], CommandResult],
    *,
    max_attempts: int = MAX_HASH_MISMATCH_ATTEMPTS,
    on_retry: Callable[[int, CommandResult], None] | None = None,
) -> CommandResult:
    """Run ``run_once`` and retry exactly once only after a hash mismatch.

    Hash checks themselves are never relaxed: the retry simply asks the caller to
    prepare a fresh staging directory and lets pip download the artifact again.
    """

    limit = max(1, min(int(max_attempts), MAX_HASH_MISMATCH_ATTEMPTS))
    first = run_once(1)
    if isinstance(first, CommandResult):
        first = replace(first, attempts=1)
    if (
        limit > 1
        and not first.cancelled
        and first.error_kind == "hash_mismatch"
    ):
        if on_retry is not None:
            on_retry(1, first)
        second = run_once(2)
        if isinstance(second, CommandResult):
            second = replace(second, attempts=2)
        return second
    return first


class SubprocessRunner:
    """Shell-free subprocess runner with streamed progress parsing and cancellation."""

    def __init__(
        self,
        python_executable: str | os.PathLike | None = None,
        *,
        popen_factory: Callable[..., object] | None = None,
        base_env: Mapping[str, str] | None = None,
        poll_interval: float = 0.05,
        terminate_timeout: float = 5.0,
        kill_timeout: float = 2.0,
        parser_factory: Callable[[Callable[[RuntimeEvent], None] | None], ProgressParser] | None = None,
    ) -> None:
        self.python_executable = os.fspath(python_executable) if python_executable is not None else ""
        self._popen = popen_factory or subprocess.Popen
        self._base_env = dict(base_env) if base_env is not None else None
        self.poll_interval = max(0.005, float(poll_interval))
        self.terminate_timeout = max(0.01, float(terminate_timeout))
        self.kill_timeout = max(0.01, float(kill_timeout))
        self._parser_factory = parser_factory or (lambda emit: ProgressParser(emit=emit))

    @staticmethod
    def default_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
        sanitized = frozen_child_environment(base)
        env = dict(os.environ if sanitized is None else sanitized)
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PIP_NO_INPUT", "1")
        env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        return env

    def build_env(self, env: Mapping[str, str] | None = None) -> dict[str, str]:
        if env is not None:
            return self.default_env(env)
        if self._base_env is not None:
            return self.default_env(self._base_env)
        return self.default_env()

    def _signal_process(self, proc: object, sig: int | None, *, hard: bool = False) -> None:
        pid = getattr(proc, "pid", None)
        if os.name == "posix" and isinstance(pid, int) and pid > 0:
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL if hard else (sig or signal.SIGTERM))
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        try:
            if hard:
                proc.kill()  # type: ignore[attr-defined]
            else:
                proc.terminate()  # type: ignore[attr-defined]
        except Exception:
            pass

    def _stop_process(self, proc: object) -> None:
        poll = getattr(proc, "poll", None)
        if callable(poll) and poll() is not None:
            return
        self._signal_process(proc, signal.SIGTERM if os.name == "posix" else None)
        try:
            proc.wait(timeout=self.terminate_timeout)  # type: ignore[attr-defined]
            return
        except Exception:
            pass
        self._signal_process(proc, signal.SIGKILL if os.name == "posix" else None, hard=True)
        try:
            proc.wait(timeout=self.kill_timeout)  # type: ignore[attr-defined]
        except Exception:
            pass

    def run(
        self,
        argv: Sequence[str | os.PathLike],
        *,
        env: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        on_event: Callable[[RuntimeEvent], None] | None = None,
        timeout: float | None = None,
        on_tick: Callable[[], None] | None = None,
    ) -> CommandResult:
        """Run ``argv`` (never a shell string), streaming output into progress events."""

        command = [os.fspath(part) if isinstance(part, os.PathLike) else str(part) for part in argv]
        runtime_env = self.build_env(env)
        parser = self._parser_factory(on_event)

        popen_kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "errors": "replace",
            "bufsize": 1,
            "env": runtime_env,
            "shell": False,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        try:
            proc = self._popen(command, **popen_kwargs)
        except OSError as exc:
            message = f"failed to start command {command[0] if command else '<empty>'}: {exc}"
            return CommandResult(127, False, "", "installation_error", message, 1, False)

        stream = getattr(proc, "stdout", None)
        line_queue: "queue.Queue[str | None]" = queue.Queue()
        collected: list[str] = []

        def _reader() -> None:
            try:
                if stream is not None:
                    for line in stream:
                        line_queue.put(str(line))
            except Exception:
                pass
            finally:
                line_queue.put(None)

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()

        started = time.monotonic()
        cancelled = False
        timed_out = False
        reader_done = False

        while True:
            if on_tick is not None:
                try:
                    on_tick()
                except Exception:
                    pass
            if cancel_event is not None and cancel_event.is_set() and not cancelled:
                cancelled = True
                self._stop_process(proc)
            if timeout is not None and not timed_out and not cancelled:
                if time.monotonic() - started >= timeout:
                    timed_out = True
                    self._stop_process(proc)
            try:
                item = line_queue.get(timeout=self.poll_interval)
            except queue.Empty:
                poll = getattr(proc, "poll", None)
                if callable(poll):
                    if poll() is not None and not reader.is_alive():
                        break
                elif reader_done:
                    break
                continue
            if item is None:
                reader_done = True
                break
            collected.append(item)
            parser.feed(item)
            if not reader.is_alive() and line_queue.empty():
                # Let the outer loop observe the process exit on the next tick.
                continue

        try:
            returncode = int(proc.wait(timeout=max(self.terminate_timeout, self.kill_timeout)))
        except Exception:
            self._stop_process(proc)
            try:
                returncode = int(getattr(proc, "returncode", -1) or -1)
            except Exception:
                returncode = -1

        try:
            if stream is not None and hasattr(stream, "close"):
                stream.close()
        except Exception:
            pass

        output = "".join(collected)
        if cancelled:
            return CommandResult(
                returncode if returncode is not None else -1,
                True,
                output,
                "cancelled",
                "runtime installation cancelled",
                1,
                False,
            )
        if timed_out:
            return CommandResult(
                returncode if returncode is not None else -1,
                False,
                output,
                "installation_error",
                f"command timed out after {timeout:g}s",
                1,
                False,
            )
        if returncode == 0:
            return CommandResult(0, False, output, "", "runtime installation succeeded", 1, False)
        kind, message = classify_failure(output, returncode)
        return CommandResult(
            returncode,
            False,
            output,
            kind,
            message,
            1,
            kind == "hash_mismatch",
        )

    def run_with_retry(
        self,
        argv: Sequence[str | os.PathLike],
        *,
        env: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        on_event: Callable[[RuntimeEvent], None] | None = None,
        retry_hook: Callable[[int, CommandResult], None] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run once and, only on a hash mismatch, prepare fresh state and run once more."""

        def run_once(_attempt: int) -> CommandResult:
            return self.run(
                argv,
                env=env,
                cancel_event=cancel_event,
                on_event=on_event,
                timeout=timeout,
            )

        return run_with_hash_retry(run_once, on_retry=retry_hook)


# Backwards-friendly descriptive alias used in documentation/tests.
PipRunner = SubprocessRunner

__all__ = [
    "CommandResult",
    "ERROR_KINDS",
    "EVENT_STAGES",
    "HASH_MISMATCH_MARKER",
    "MAX_HASH_MISMATCH_ATTEMPTS",
    "PROGRESS_LINE_RE",
    "PipRunner",
    "ProgressParser",
    "RuntimeEvent",
    "STAGE_CANCELLED",
    "STAGE_DONE",
    "STAGE_DOWNLOADING",
    "STAGE_FAILED",
    "STAGE_INSTALLING",
    "STAGE_PREPARING",
    "STAGE_VERIFYING",
    "SubprocessRunner",
    "classify_failure",
    "frozen_child_environment",
    "run_with_hash_retry",
]
