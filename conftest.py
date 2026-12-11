"""Test-session isolation for the app's two log files (owner report, 2026-12-03).

Every pytest run happens in the checkout, and the app writes its own record into the CURRENT directory: `log.txt`
(`src/Util.py::log`) and `preview-log.txt` (`src/preview/transport/telemetry.py`). A test that drives a render therefore
appended to the same two files the owner's own session uses, and a seek diagnosis read a test double's
`/out/render.mkv` as his output path. The suite now points both at a per-session temp directory.

The environment is set HERE, at conftest import time, and not in a fixture: `src.Util` rotates its file while it is
being IMPORTED and the telemetry resolves its path on first use, both before the first fixture runs.
"""

from __future__ import annotations

import os
import tempfile

_LOG_DIR = tempfile.mkdtemp(prefix="rve-test-logs-")
os.environ["RVE_LOG_FILE"] = os.path.join(_LOG_DIR, "log.txt")
os.environ["RVE_PREVIEW_LOG_FILE"] = os.path.join(_LOG_DIR, "preview-log.txt")


def pytest_report_header(config):  # noqa: ARG001 - pytest API
    """Say where the run's logs went, so a reader knows they are not the owner's files."""
    return f"logs: {_LOG_DIR}"
