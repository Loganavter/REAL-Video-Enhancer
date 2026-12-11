"""Where a scroll's milliseconds go: an opt-in line per interaction, for a person to read in `log.txt`.

Why a module and not the existing reports: `QueueRowButton.scrub_report()` and the preview session answer "what is on
screen" - counts and geometry - and they are read by tests after the fact. The question "what just cost 40 ms" is a
different one: it needs a timer around each phase of the pass that runs, and it has to be OFF in the shipped app
(a timer pair per row paint is real work on a list that rebinds twenty rows per jump).

Enable it with `RVE_QUEUE_TRACE=1` before starting the app; every interaction (a scroll event, a jump, a landed
thumbnail) extends the current BURST, and one line is written when the burst goes quiet (`QUIET_MS`). The line is
`[queue-trace]` + the burst's wall time + one `<phase>=<count>/<ms>` field per phase + the decode counters:

    [queue-trace] burst wall=412.3ms scrolls=9 bound=54 released=40 refresh=3/22.4ms restate=54/17.2ms
                  thumbnails=3/0.4ms arrivals=16/3.2ms paints=120/48.1ms decodes=16 landed=16 dropped=4

Read it as: the burst took 412 ms of wall time, nine scroll events arrived, 54 rows were bound (and 40 released),
three of the events changed the window and the pass cost 22.4 ms in total, the rows were restated 54 times (17.2 ms),
16 frames landed (3.2 ms to place them), the rows painted 120 times (48.1 ms), 16 decodes started and 16 frames came
back; `dropped` counts decodes whose row had already left the window - a fast flick earns those, and they are free
because they never reach the decoder.

`refresh` CONTAINS `release`, `bind`, `show`, `trim`, `hooks`, `restate` and `layouts` - it is the window pass, and
those are its segments (a rebind restates the row inside it). `paints`, `thumbnails` and `arrivals` are independent.
Read the phases as a tree, not as a sum: when `refresh` is the biggest number, its own children say which segment owns
it - a released row and a bound row do not cost the same, and the visibility sweep is a third thing again.

The line goes through the app's own `Util.log`, i.e. `log.txt` beside the code (or `RVE_LOG_FILE`), at `info` level -
`RVE_LOG_DEBUG` is not needed.

The burst is keyed to the GUI thread on purpose: every phase below runs there, so one module-level accumulator cannot
race. A worker thread's decode is NOT timed here - `decodes` counts starts, and the arrival is timed where the frame is
placed.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

#: The env flag. A value of "0", "false", "no" or "" is off; anything else (usually "1") is on.
ENABLE_ENV = "RVE_QUEUE_TRACE"

#: How long the queue must be quiet before the burst is printed. A scroll's events are tens of milliseconds apart;
#: 350 ms puts one flick, one jump and one thumbnail wave in ONE line.
QUIET_MS = 350

#: The phase table's order: the shape of a pass, from the window to the pixels.
_PHASES = ("refresh", "release", "bind", "create", "show", "trim", "row_hook", "window_hook", "restate",
           "set_row_text", "thumbnails",
           "arrivals", "paints", "layouts", "set_jobs")


class _State:
    """The burst being accumulated: one `(count, ms)` per phase, plus the events a count alone describes."""

    def __init__(self) -> None:
        self.started = 0.0
        self.phases: dict[str, list[float]] = {}
        self.counters: dict[str, int] = {}

    def reset(self) -> None:
        self.started = time.perf_counter()
        self.phases = {}
        self.counters = {}


_state = _State()
_state.reset()

#: The cached answer to "is the trace on" - read once, because it is asked on every row paint.
_enabled: bool | None = None

#: The sink the line is written to. `Util.log` in the app; tests replace it to read the line back.
_writer = None


def _default_writer(line: str) -> None:
    """Append one line to the app's own log (`Util.log`), never through a print."""
    try:
        from ...Util import log
    except Exception:  # pragma: no cover - a checkout without the app's logger
        return
    log(line)


def configure(enabled: bool | None = None, *, writer=None) -> None:
    """Pin the flag and/or the sink (tests). `enabled=None` re-reads `RVE_QUEUE_TRACE` on the next question."""
    global _enabled, _writer
    _enabled = None if enabled is None else bool(enabled)
    if writer is not None:
        _writer = writer
    _state.reset()


def enabled() -> bool:
    """Whether the trace is on. Cached: a row paint must not re-read the environment."""
    global _enabled
    if _enabled is None:
        raw = os.environ.get(ENABLE_ENV, "").strip().lower()
        _enabled = bool(raw and raw not in ("0", "false", "no", "off"))
    return bool(_enabled)


@contextmanager
def span(phase: str):
    """Time one phase of the pass. A no-op context when the trace is off (one `enabled()` per call)."""
    if not enabled():
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        entry = _state.phases.get(phase)
        if entry is None:
            entry = _state.phases[phase] = [0.0, 0.0]
        entry[0] += 1.0
        entry[1] += (time.perf_counter() - started) * 1000.0
        mark()


def count(name: str, amount: int = 1) -> None:
    """Add to an event counter of the burst (`scrolls`, `rebound`, `decodes`, ...)."""
    if not enabled():
        return
    _state.counters[name] = _state.counters.get(name, 0) + int(amount)


def mark() -> None:
    """Say that an interaction is in progress: the burst is printed once it goes quiet.

    The timer is created on first use, on the GUI thread (every caller lives there), so a module-level accumulator
    needs no lock and a second table in the same process shares one burst - which is what a person reading the log
    wants: one line per flick, not one per host.
    """
    if not enabled():
        return
    if _state.started <= 0.0:
        _state.started = time.perf_counter()
    _ensure_timer().start(QUIET_MS)


def flush(*_args) -> str:
    """Write the burst and start a new one; answers the line (an empty string when nothing was measured)."""
    if not _state.phases and not _state.counters:
        _state.reset()
        return ""
    wall_ms = (time.perf_counter() - _state.started) * 1000.0 if _state.started > 0.0 else 0.0
    parts = [f"wall={wall_ms:.1f}ms"]
    for name, amount in _state.counters.items():
        parts.append(f"{name}={amount}")
    for phase in _PHASES:
        entry = _state.phases.get(phase)
        if entry:
            parts.append(f"{phase}={int(entry[0])}/{entry[1]:.1f}ms")
    line = "[queue-trace] burst " + " ".join(parts)
    _state.reset()
    writer = _writer or _default_writer
    try:
        writer(line)
    except Exception:  # pragma: no cover - a sink that refuses must not break a paint
        pass
    return line


def _ensure_timer():
    """The quiet-timer, created on first use (GUI thread) and reused by every table in the process."""
    global _timer
    if _timer is None:
        from PySide6.QtCore import QTimer

        _timer = QTimer()
        _timer.setSingleShot(True)
        _timer.setInterval(QUIET_MS)
        _timer.timeout.connect(flush)
    return _timer


_timer = None
