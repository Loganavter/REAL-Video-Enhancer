"""Compatibility shim: `render_jobs` moved to `src/ui/queue/render_jobs.py`.

Import from the moved module; this path only re-exports its surface (its own queue-row helpers plus the
`src.render_jobs` functions it re-exported).
"""

from ..queue.render_jobs import (
    _KEY_MISSING_INPUT,
    _KEY_NO_INPUT,
    _identity,
    failure_reason,
    fps_number,
    fps_text,
    missing_input,
    no_pending_job,
    percentage,
    queue_tooltip,
    short_duration,
    state_text,
    task_rate,
)

__all__ = [
    "failure_reason",
    "fps_number",
    "fps_text",
    "missing_input",
    "no_pending_job",
    "percentage",
    "queue_tooltip",
    "short_duration",
    "state_text",
    "task_rate",
]
