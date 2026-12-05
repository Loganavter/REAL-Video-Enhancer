#!/usr/bin/env bash
# Run the harness suite in parallel shards and report one verdict.
#
# Why: a full run is ~207 s and the tail is broad, not one monster - the 25 slowest tests together are ~65 s of it, so
# trimming or marking files buys a little while a second process buys the whole wall time back. The suite is a set of
# independent files (each one builds its own pages; nothing shares state across files), so N processes over disjoint
# file lists is exactly what a single run does, in parallel.
#
# Usage:
#   harness/scripts/run_suite_shards.sh [shards] [-- extra pytest args]
#   harness/scripts/run_suite_shards.sh 4
#   harness/scripts/run_suite_shards.sh 3 -- harness/tests/test_splitter_live_preview.py
#
# Defaults: shards = 4 (the host has 6 cores; every extra process is a QApplication over the same offscreen platform).
# Balanced by FILE SIZE, not by count: one 40 KB file is worth ten small ones.
set -uo pipefail

SHARDS="${1:-4}"
shift || true
if [ "${1:-}" = "--" ]; then shift; fi
EXTRA_ARGS=("$@")

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 2

RESULTS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rve-suite-XXXXXX")" || exit 2
trap 'rm -rf "$RESULTS_DIR"' EXIT

mapfile -t FILES < <(ls harness/tests/test_*.py)
[ "${#FILES[@]}" -gt 0 ] || { echo "no test files under harness/tests" >&2; exit 2; }

# Round-robin over files largest-first: the biggest file lands in the emptiest shard.
mapfile -t SORTED < <(for f in "${FILES[@]}"; do printf '%s %s\n' "$(stat -c %s "$f")" "$f"; done | sort -rn | cut -d' ' -f2-)

BUCKETS=()
for ((i = 0; i < SHARDS; i++)); do BUCKETS[i]=""; done
index=0
for f in "${SORTED[@]}"; do
    BUCKETS[index]="${BUCKETS[index]} $f"
    index=$(( (index + 1) % SHARDS ))
done

start=$(date +%s)
pids=()
export QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1
for ((i = 0; i < SHARDS; i++)); do
    # shellcheck disable=SC2086
    python3 -m pytest ${BUCKETS[i]} -q -o addopts="" -p no:cacheprovider "${EXTRA_ARGS[@]}" \
        > "$RESULTS_DIR/shard-$i.log" 2>&1 &
    pids[i]=$!
done

failed=0
for ((i = 0; i < SHARDS; i++)); do
    if ! wait "${pids[i]}"; then failed=$((failed + 1)); fi
    tail -1 "$RESULTS_DIR/shard-$i.log" | sed "s/^/[shard $i] /"
done
wall=$(( $(date +%s) - start ))

echo "suite: $SHARDS shards, wall ${wall}s, failed shards: $failed"
if [ "$failed" -ne 0 ]; then
    echo "--- failures ---"
    grep -hE "^FAILED|^ERROR" "$RESULTS_DIR"/shard-*.log | sort -u | head -40
    echo "A lone failure may be load-timing or leaked state, not a regression: re-run each named test by itself"
    echo "(and journal both runs with test-journal.sh) before calling it one; logs were in $RESULTS_DIR"
    exit 1
fi
exit 0
