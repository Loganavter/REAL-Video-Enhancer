STATUS: done

PR: none (supervisor opens PRs; this cell has no GitHub remote)

TESTS:
Baseline confirmed on `b1b1613f` before the first edit:
`QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 python3 -m pytest tests -q -o addopts="" -p no:cacheprovider`
= 3402 passed / 66 skipped / 1 xfailed. (The supervisor's journal run records 3403/65/1; the difference is the
one-skip environment delta W4b-W5b already record, not a test.)

The final full run of this tree (`/tmp/opencode/w5c/full-final.log`) is **3399 passed / 66 skipped / 1 xfailed**:
the 3402 baseline minus the 7 deleted pins plus the 4 marker-gate tests. The
supervisor's run at `03e0afcb` found 3 failed / 3400 passed (the host's registry on a `PreviewHost.__new__` double, and
the W4b table's moved `_shown_time` citations). `db7607d7` fixes both (the registry is a lazy property; the row now says
14 mentions at the moved lines); the three files were then re-run locally: `test_preview_baselines.py`,
`test_preview_w4c2_facts.py`, `test_preview_host.py`, `test_preview_picture_ownership.py` = 40 passed.

Per-file acceptance after each batch (same flags): host 6, owner 25, controls 78, seek_ceiling 11, session 17, engine
135, yuv 22, inputs 5, pins 4, pair_writer 18, pair_commit_counter 4, playback_strip 4, view_switch 5,
pause_answers_requests 10, picture_ownership 7. Every rewrite below was also shown RED by mutating the behaviour it
asserts, then restored.

The journaled `test_preview_ui_image` flake was not touched and passed in these runs; it is not "fixed" here.

INTERFACE:
- `src/preview/decision.py::WriteRegistry` - `record(fact, writer)`, `record_many(facts, writer)`, `writes(fact)`,
  `writers(fact)`, `clear()`. One registry per decision object: `PreviewHost.write_registry` (lazy property, so a
  `PreviewHost.__new__` harness double is not an AttributeError), `VideoPreviewSurface.write_registry`,
  `PairWriter.write_registry`.
- No other source interface changed. The two single-writer greps became runtime records at the one write site; the AST
  gates stay as the registry's red-proof.

KNOWLEDGE:
`REPORT.md` section `<!-- wave-w5c-pins -->`: the 37-row table (28 rewrite / 7 delete / 2 replace), each row's
implementation-shaped assertion, the behaviour it should pin and its verdict, plus the note on which rewrites changed a
body and why 15 were re-read and kept. The marker is pinned by `tests/preview/test_preview_pins.py`, which reads the
table back out and fails on a moved test, a missing verdict or a summary count that is not the table's.

SELF-REVIEW:
Re-read the registry write sites (`host.set_held`, `_accept_result`, `_apply_source_picture`, `PairWriter._paint`) and
the rewritten assertions; re-ran each touched file; ran the full suite on this tree. The five-host `write_registry`
reconcile (`db7607d7`) was re-read and its three target files re-run. The report's locator gate
(`harness/scripts/check_report_locators.py`) is green. `DONE.md` lists the deletions and their demonstrations below.

SUMMARY:
Nine commits (plus the supervisor's `db7607d7` reconcile) on `agent/rve-w5c-pins/work`:

1. `docs(report)` - the 37-pin table + `test_preview_pins.py` marker gate.
2. `test(preview)` - delete the 4 recon name-pins.
3. `test(preview)` - host/owner rewrites read outcomes (hold it leaves; one decision made visible; the session's
   closing and the page's untouched press fields).
4. `test(preview)` - Qt-free proofs by subprocess import (session, engine) and the host's documented call shape.
5. `test(preview)` - dump/scrub keys are required subsets, not exact schemas; the snapshot default is read off the
   object it builds.
6. `feat(preview)` - the runtime write-registry over the pane, host and pair writer; the two greps replaced.
7. `test(preview)` - the renderer's one feeder by caller file; the toolkit handle at call time; no scale notice off
   the pane's children; delete the 3 review-note source-shape pins.
8. `test(preview)` - discover every effect class instead of a sample of five.
9. `docs(report)` - record which rewrites changed a body.

Counts: **28 rewrite** (13 changed the body: rows 2, 4, 6, 13, 14, 15, 16, 19, 20, 21, 24, 27, 30; 15 re-read and kept:
rows 7-11, 17, 18, 26, 28, 29, 31-33, 35, 36), **7 delete** (rows 3, 5, 12, 37 and 22, 25, 34), **2 replace**
(rows 1, 23). Source changes are confined to the decision objects' write sites plus `decision.py`; no behaviour
changed.

DELETION DEMONSTRATIONS (the rule: delete the guarded name / add the same decision under another name, the test stays
green, so it was not a guard):

- **Row 5, `test_no_gate_method_survives_in_the_page`.** Restored the pre-deletion test body and added a RENAMED
  wrapper holding the deleted gate's decision (`_display_paints_this_pane_v2`) to `ProcessTab`; the test passed
  (`1 passed`). It pins six literal names, not the page's number of gates.
- **Row 37, `test_the_deleted_push_has_no_receiver_left`.** Restored the pre-deletion body and added a RENAMED push
  (`_apply_seek_ceiling_v2`); the test passed (`1 passed`). `hasattr` on the old spellings cannot see the second
  authority under a new name.
- **Rows 3 and 12, `previewPauseButton` / `_strip_visible` / `seekRequested`.** Restored both pre-deletion bodies and
  added a differently named second organ (`pauseToggleControlV2` in `ProcPageHandles`, `_strip_visibility_v2` and
  `seekWantedV2` on the pane); both tests passed (`2 passed`). The names were already absent from the tree
  (`previewPauseButton` survives only in a comment in `capture_server.py`), so the assertions were green by
  construction.
- **Rows 22, 25, 34 (review-note deletions).** Their subject is a source shape - a `force=True` call site, a literal
  four-float colour, the render loop's line order - that no behaviour test in the fast suite can express without
  re-implementing the source. The behaviours are pinned elsewhere (`test_a_half_flip_re_hands_the_shared_texture_without_force`,
  `test_every_strip_token_resolves_through_the_theme_manager`, and the paused render path has no seam). Deleted and
  named in REPORT.md rather than kept green.

LIVE-PROOF WANTED: none - this wave changes tests and diagnostic counters only; no behaviour to replay in a window.
