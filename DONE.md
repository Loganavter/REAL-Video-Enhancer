STATUS: done

PR: none (supervisor opens PRs)

TESTS:
The lane's own runs (cell clone, `QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o addopts="" -p no:cacheprovider`):
- the measured table's pinning test and the per-file runs after each batch (the cell's log records `25 passed`, `5 passed`
  and the like; several mutation checks ended in a Qt teardown dump - the environment flake this machine has shown in
  every lane, restored with `cp` from the cell's backup each time).
The supervisor's runs:
- an isolated clone at `03e0afcb` (eight files of the wave, the last test commit excluded) - the run is in
  `/tmp/opencode/w5c-full.log`; the tip adds `05e7da9a` (a test) and `a3c5b2a9` (REPORT.md, +7 lines), verified
  separately.
- baseline `b1b1613f` = 3403 passed / 65 skipped / 1 xfailed (journaled).

INTERFACE:
- `src/preview/decision.py` (or wherever the decision object lives): the runtime write-registry the wave replaced the two
  single-writer greps with - the count is read at the one write site, and the AST gate stays as its red proof.
- tests: the 31 rewrites assert outcomes (`owner_of(inputs)`, `step(state, event)`, the facts) instead of call shapes,
  call counts and source text; the 4 name-pins are gone (their subject was a deleted name, so they were green by
  construction); the 2 replaces are the runtime registry above.

KNOWLEDGE:
`REPORT.md` section `<!-- wave-w5c-pins -->` - the measured table (31 rewrite / 4 delete / 2 replace) with, per row, what
the assertion pinned and what it pins now, plus `a3c5b2a9`'s note on which rewrites changed a body.

SELF-REVIEW:
Supervisor read the table and the deletion commit, checked the deletion's demonstration (`previewPauseButton` exists only
in a comment in `capture_server.py` - the assertion could not fail), verified the branch is tests/decision-object only,
and re-ran the suite on an isolated clone. The cell's turn ended without `DONE.md` after a Qt teardown dump, so the
close-out is the supervisor's, as with the earlier salvaged lanes.

SUMMARY:
Eight commits on `agent/rve-w5c-pins/work`: the measured 37-pin table (31 rewrite, 4 delete, 2 replace), the four
name-pin deletions (-81 lines), three rewrite batches (host/owner, module-hygiene/call-shape, schema) and the runtime
write-registry that replaces the two single-writer greps, plus the report note. 18 files, +456/-177 before the last two
commits.
