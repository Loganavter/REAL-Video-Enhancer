#!/usr/bin/env bash
# Run the navigation sweep with the app's interpreter and an isolated log, from inside the repo.
#
# Review of `inv-navmap-crossing-review-2026-12-04` (2026-12-04): the repro used to live in `/tmp/opencode/*.sh`, which
# is a dangling citation for a public reader. This wrapper is the committed entry point; artefacts default to
# `harness/artifacts/nav/` so a measurement is not lost with the temp dir.
#
#   harness/scripts/nav_run.sh                                  # current size, all 16 states
#   harness/scripts/nav_run.sh --sizes 1280x900,1163x700        # two windows
#   harness/scripts/nav_run.sh --only proc --no-stages          # one page
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 2

VENV="${RVE_VENV:-/home/jorj/Загрузки/REAL-2/REAL-Video-Enhancer-RVE-2.4.2/venv}"
PYTHON="$VENV/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "nav_run: no interpreter at $PYTHON (set RVE_VENV)" >&2
    exit 2
fi

# A live DISPLAY makes the RHI preview build a GLX context and the process aborts on this host.
unset DISPLAY WAYLAND_DISPLAY
export QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1
export LIBGL_ALWAYS_SOFTWARE=1
export PYTHONPATH="$ROOT:$ROOT/src:$ROOT/../sli-ui-toolkit/src:$ROOT/harness/scripts"
# The app's log is truncated at import; a sweep must not rotate the owner's log.txt away.
export RVE_LOG_FILE="${RVE_LOG_FILE:-$ROOT/harness/artifacts/nav/log.txt}"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${NAV_OUT:-$ROOT/harness/artifacts/nav/$STAMP.json}"
mkdir -p "$(dirname "$OUT")"

exec "$PYTHON" harness/scripts/nav_scenarios.py --json "$OUT" "$@"
