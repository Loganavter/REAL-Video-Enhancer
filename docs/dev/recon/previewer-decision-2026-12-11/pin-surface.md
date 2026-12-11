# Recon 4 — the pin surface: what the previewer's tests actually protect

RESEARCH cell, read-only. Tree: `/home/jorj/.cache/opencode/clones/rv-arch-pins/REAL-Video-Enhancer`
at `686588e7`. Nothing here was executed; every claim is read from the tree and cited.
"Not recorded" means the tree does not answer it.

## Method notes (they change how the plan's own commands read)

1. **`git log -- src/preview --grep="fix"` answers almost nothing.** That path exists in only
   three commits — `a086ae27`, `a94fea41`, `8a124e8f`, all refactors of the 2026-12-11 package
   move (`git log --oneline -- src/preview` prints exactly those three). Preview history lives in
   the pre-move paths (`src/ui/preview/`, `src/ui/video/`, `src/ui/widgets/video_preview.py`,
   `src/ui/ProcessTab.py`): 263 non-merge commits touch `src/ui/preview` + `src/ui/video` since
   2026-11-24. The plan's "171 commits in 17 days" cannot be re-derived from `-- src/preview`; the
   figure I can confirm is 263 under the pre-move paths.
2. **`harness/tests/` does not exist.** The suite was regrouped into `tests/<type>/` (`59849a47`;
   `pytest.ini:testpaths = tests`). `tests/runtime/` and `tests/compare/` do not exist either. The
   preview surface is `tests/preview/` plus one file in `tests/ui/` and five in `tests/seek/`.
3. **The one decision already exists in two forms.** `src/preview/owner.py:62` (`owner_of`) is a pure
   table over `PreviewInputs`; `src/preview/engine.py:360` (`step`) is a pure transition table that
   the page now consults through `ProcessTab._decide_frame` (`ProcessTab.py:1981`). The page's own
   gates survive only as the fallback when there is no engine (`ProcessTab.py:1987-1989`).
4. Counts are test **functions** by AST, not parametrised cases: 567 in 48 files. A
   `@pytest.mark.parametrize` row is one function.

## A. Inventory

Mode: **pure** = no `QApplication`/widget; **offscreen** = real `QApplication` and widgets, no GPU;
**display** = needs a real QRhi/GL context (skips on `offscreen`, `minimal`, `minimalegl` —
`test_preview_minify_rhi.py:46`, `test_two_surfaces_rhi.py:81`). Class: B = behaviour, I = invariant,
M = implementation assertion inside the file.

| # | file | tests | pins what (one line) | mode | class |
|---|------|------:|----------------------|------|-------|
| 1 | `tests/preview/test_compare_controller.py` | 6 | compare ask record, its generation, and the presentation hand-off | pure | B |
| 2 | `tests/preview/test_compare_presentation.py` | 8 | source half is handed over at the pane's own moment, else a gap | pure | B |
| 3 | `tests/preview/test_compare_source_lag.py` | 11 | which arrival answers the compare ask; walk frames, generations, refusals | pure | B |
| 4 | `tests/preview/test_display_bridge.py` | 3 | one wanted byte, two admission gates, one commit path | pure | I |
| 5 | `tests/preview/test_draw_half_truth.py` | 4 | the draw line's `half=` is derived from the two pictures | offscreen | I |
| 6 | `tests/preview/test_file_bridge.py` | 3 | tail/file split: followers own the decoder, the page owns the picture path | pure | B |
| 7 | `tests/preview/test_pair_commit_counter.py` | 4 | pair counted at commit; exactly one caller | pure | I |
| 8 | `tests/preview/test_pair_distance_cadence.py` | 4 | pair distance in frames at any rate, no div-by-zero | pure | B |
| 9 | `tests/preview/test_pair_writer.py` | 18 | compare paints a pair or holds; the hard limit | offscreen | B |
| 10 | `tests/preview/test_parked_moment_production.py` | 10 | a press past the band parks and is answered when production reaches it | pure | B |
| 11 | `tests/preview/test_pause_answers_requests.py` | 6 | a paused pane's seek/box are served before the pause test | pure | B |
| 12 | `tests/preview/test_playback_strip.py` | 4 | strip colours are theme tokens resolved at paint | offscreen | B |
| 13 | `tests/preview/test_preview_after_start.py` | 19 | start holds frame 0; finish opens held; flash and pan | offscreen | B |
| 14 | `tests/preview/test_preview_band.py` | 4 | band is 16:9 of its width; collapse; sticky render row | offscreen | B |
| 15 | `tests/preview/test_preview_capsule_geometry.py` | 5 | one capsule outline for three modes; both plates one design point bigger | offscreen | B |
| 16 | `tests/preview/test_preview_contracts.py` | 14 | what reached the PANE, in order, and was it allowed | offscreen | I |
| 17 | `tests/preview/test_preview_controls.py` | 77 | control verbs, one state writer, both bars | offscreen | B |
| 18 | `tests/preview/test_preview_empty_gestures.py` | 7 | an empty pane arms no pan, no hand, no original | offscreen | B |
| 19 | `tests/preview/test_preview_engine.py` | 24 | `step(state, event)` as a table plus two invariants | pure | I |
| 20 | `tests/preview/test_preview_facts.py` | 27 | each derived number: band, reach, frame readout | pure | B |
| 21 | `tests/preview/test_preview_feed.py` | 19 | one picture, its identity, drop count and seek slot | pure | B |
| 22 | `tests/preview/test_preview_frame_on_demand.py` | 10 | a press past the band asks nothing and shows the dark screen | offscreen | B |
| 23 | `tests/preview/test_preview_gesture_zone.py` | 2 | the gesture zone is the drawn picture, not the pane | offscreen | B |
| 24 | `tests/preview/test_preview_host.py` | 7 | one hold writer, one presenter, one page delegator | pure | I |
| 25 | `tests/preview/test_preview_inputs.py` | 4 | one adapter, one read per field, no hidden defaults | pure | I |
| 26 | `tests/preview/test_preview_keyboard.py` | 10 | the viewer's key map | offscreen | B |
| 27 | `tests/preview/test_preview_minify_rhi.py` | 1 | fit minification is not black; two phase grabs differ | display | B |
| 28 | `tests/preview/test_preview_owner.py` | 15 | the owner table; one owner read per snapshot | pure | I |
| 29 | `tests/preview/test_preview_picture_ownership.py` | 7 | one writer per pane picture fact; counter where the pair commits | pure | I |
| 30 | `tests/preview/test_preview_playhead_held.py` | 4 | a held pane reports its held moment, not the produced edge | pure | B |
| 31 | `tests/preview/test_preview_session.py` | 17 | one clamp, one ticket, one epoch per press | pure | I |
| 32 | `tests/preview/test_preview_shadow.py` | 24 | the engine speaks only where the page and the engine disagree | pure | I |
| 33 | `tests/preview/test_preview_sink.py` | 14 | one presenter, one policy, the poster fallback | pure | I |
| 34 | `tests/preview/test_preview_state_matrix.py` | 8 | one test per pane state (pair, gap, cleared) | offscreen | B |
| 35 | `tests/preview/test_preview_state_tick.py` | 5 | the 100 ms tick publishes state; which thread owns it | offscreen | B |
| 36 | `tests/preview/test_preview_stop_clears_pane.py` | 15 | stop empties, pause keeps; the status row is written not replaced | offscreen | B |
| 37 | `tests/preview/test_preview_ui_image.py` | 2 | page tick with no picture; changelog panel | offscreen | B |
| 38 | `tests/preview/test_preview_view_switch.py` | 5 | a mode change re-settles zoom and pan | offscreen | B |
| 39 | `tests/preview/test_preview_yuv.py` | 23 | plane packing, matrices, upload arithmetic and call shape | offscreen | B |
| 40 | `tests/preview/test_rhi_backend_ladder.py` | 9 | backend choice: env, persisted value, probe ladder | pure | B |
| 41 | `tests/preview/test_rhi_standdown.py` | 2 | no-RHI pane names the failure once and stands down | offscreen | B |
| 42 | `tests/preview/test_seek_past_band_shows_unprocessed.py` | 2 | one frame of tolerance at the band edge; page empties the pane | pure | B |
| 43 | `tests/preview/test_tail_plays_at_original_speed.py` | 3 | file-rate playback; edge freeze/stop; resume | offscreen | B |
| 44 | `tests/preview/test_two_surfaces_rhi.py` | 3 | the pixels of `single`, `sbs`, `split` | display | B |
| 45 | `tests/preview/test_unprocessed_preview.py` | 13 | no output: white track, dark screen, caption | offscreen | B |
| 46 | `tests/preview/test_use_case_present.py` | 21 | the presenter asks the pane for its moment; one ask in flight | pure | B |
| 47 | `tests/preview/test_video_preview_math.py` | 31 | fit/1:1/zoom/pan/divider geometry | offscreen | B |
| 48 | `tests/preview/test_video_preview_two_surfaces.py` | 33 | two-surface rects, guards and the draw line | offscreen | B |

**Preview-related cases outside `tests/preview/`** (the plan named `tests/ui`, `tests/runtime`,
`tests/seek`, `tests/compare`; only two exist):

| file | tests | pins what | mode | class |
|------|------:|-----------|------|-------|
| `tests/ui/test_theme_switch_preview.py` | 4 | pane plate, ORIGINAL pill, play plate re-derive on a live theme switch | offscreen | B |
| `tests/seek/test_press_ticket.py` | 6 | one decision/one outcome per press; every terminal path named | pure | I |
| `tests/seek/test_preview_seek_held.py` | 8 | a held strip seek lands on its target and stays | offscreen | B |
| `tests/seek/test_preview_timeline_drag.py` | 9 | the thumb has one authority; the ask survives the release | offscreen | B |
| `tests/seek/test_seek_ceiling.py` | 10 | who decides the reach; seconds authority on the bar | pure | B |
| `tests/seek/test_use_case_seek.py` | 23 | seek/transport/job use cases over a namespace owner | pure | B |

Adjacent surfaces the plan did not name, all preview behaviour:
`tests/video/test_display_wiring.py` (59), `tests/telemetry/test_preview_telemetry.py` (24),
`tests/control/test_control_preview_verb.py` (16), `tests/splitter/test_preview_splitter.py` (13),
`tests/queue/test_queue_preview_card.py` (11), `tests/render/test_preview_container.py` (9),
`tests/queue/test_queue_previews.py` (8), `tests/nav/test_preview_column_rows.py` (6),
`tests/seek/test_seek_display_close.py` (5), `tests/video/test_tail_resume_from_playhead.py` (6),
`tests/video/test_tail_seek_atomic.py` (2).

Totals: 48 files / 567 test functions; 23 pure, 23 offscreen, 2 display.

## B. Classes — counts and the worst implementation pins

**File-dominant split (567 tests):**

- **behaviour** — 36 files, 430 tests (76 %). The user-visible promise: a picture paints or does not,
  the pair is one moment, the bar moves, the band/plate geometry is the design.
- **invariant** — 12 files, 137 tests (24 %). The seam: one owner, one writer, one sink, one ticket,
  one passport, the shadow's agreement.
- **implementation** — no file is implementation-dominant, but **37 test functions (6.5 %)** inside
  both groups make at least one assertion a behaviour-preserving refactor may legitimately
  invalidate. The 30 worst, all verified:

| file:line | what it pins | why it is implementation, not behaviour |
|---|---|---|
| `tests/preview/test_preview_host.py:116` | a regex `_preview_paused\s*=` finds exactly one hit in `src/` | blind to `setattr(page, "_preview_paused", …)` (`host.py:63`), `self.__dict__["_preview_paused"] = …` (`ProcessTab.py:1265`), and `_set_host("_preview_paused", True)` (`render_job.py:280,656`). It pins one spelling, not one writer. |
| `test_preview_host.py:213` | the page's pause handler reaches the host with `[True, False]` | a call-shape pin; the behaviour ("the transport moved once") survives a different delegation |
| `test_preview_host.py:235` | `previewPauseButton` absent from a dataclass and from four files' text | a deleted name; a new name with the same second transport would pass |
| `test_preview_owner.py:538` | `owner_of` is called exactly once per snapshot | a call count; a pure function taking a cached snapshot fails while the pane is correct |
| `test_preview_owner.py:619` | the eight deleted gate names are absent from `ProcessTab`'s class body (AST) | a renamed wrapper holding the same decision passes |
| `test_preview_owner.py:685` | the page's landing is ordered exactly `["session"]` | call order, not outcome |
| `test_preview_controls.py:348` | exactly one `stateChanged` per change | signal count; a coalesced emit is still one repaint |
| `test_preview_controls.py:362` | action ids unique | registry shape |
| `test_preview_controls.py:367` | every `PreviewCommand` is in the catalog | registry shape; a new verb needs a new table row, not a behaviour |
| `test_preview_controls.py:387` | the two bars are split by id sets | layout decision expressed as sets |
| `test_preview_controls.py:1227` | no control is a `ghost` variant | a toolkit variant name |
| `test_preview_controls.py:1472` | no `previewPauseButton`, no `_strip_visible`, no `seekRequested` | deleted private names |
| `test_preview_controls.py:1890` | the dump's `owner` dict has exactly six keys | schema equality; a diagnostic key fails |
| `test_preview_controls.py:1913` | the scrub report's keys and value types | schema equality |
| `test_preview_engine.py:656` | `engine.py` imports only `__future__`, `dataclasses`, `enum` | module hygiene |
| `test_preview_engine.py:668` | every effect has a unique `kind` string | log schema |
| `test_preview_engine.py:676` | state and effects are frozen dataclasses | implementation shape |
| `test_preview_facts.py:442` | `facts.py` imports without Qt | module hygiene |
| `test_preview_session.py:255` | `session.py` carries no Qt | module hygiene |
| `test_preview_yuv.py:354` | `set_frame` keeps its exact signature (`inspect.signature`) | adding a keyword argument fails |
| `test_pair_writer.py:481` | the pair writer is the only code that feeds the renderer (source scan) | a legitimate second consumer fails |
| `test_pair_writer.py:581` | no call site forces a paint (source scan) | source text |
| `test_pair_commit_counter.py:85` | the pair writer has exactly one caller (source scan) | call graph as text |
| `test_playback_strip.py:77` | the toolkit's playhead constant is read, not copied (`inspect`/`getsource`) | source text |
| `test_playback_strip.py:106` | the strip path has no literal four-float colour | source text |
| `test_preview_inputs.py:104` | `inputs_of` reads each page field exactly once | a call count on a test double |
| `test_preview_inputs.py:114` | only `panning` has a default | dataclass declaration shape |
| `test_preview_state_tick.py:147` | the tick body runs on the GUI thread | mechanism; a different delivery that still paints correctly fails |
| `test_preview_stop_clears_pane.py:367` | N status rows one second apart are all kept | log retention internals |
| `test_preview_view_switch.py:120` | the pane's paint method has no fit/1:1 notice (`getsource`) | source text |

Same kind, also counted: `test_pause_answers_requests.py:130` (loop order via `ast`),
`test_preview_state_tick.py:194` (which thread owns the tick), `test_preview_stop_clears_pane.py:385`
(status-window bound), `tests/seek/test_seek_ceiling.py:156` (a deleted push has no receiver),
`test_preview_picture_ownership.py:251` (single-writer AST gate — the invariant is right, the enforcer
is source text), `test_preview_feed.py:494` and `:530` (the shared block's field layout).

## C. What would break if the page's gates were deleted and one pure function decided

The gates that still exist on the page: `_decide_frame` (`ProcessTab.py:1981`), `sink_accepts`
(`ProcessTab.py:5171`), `_owner_table_source` (`ProcessTab.py:2036`), and the `_active_picture_source`
mapping (`ProcessTab.py:2007`). `_can_seek_any` / `_display_can_seek_any_frame` are already deleted;
their only guard is the name pin at `test_preview_owner.py:619`, not a behaviour pin.

**(a) Would go red, for the right reason (they exercise the fallback).** Every hand-built
`object.__new__(ProcessTab)` double has no `_host` and no `_shadow`, so `_decide_frame` returns
`None` (`ProcessTab.py:1987-1989`) and the three routes fall back to the page's own gates
(`display_bridge.py:388-402`, `ProcessTab.py:541-546`, `ProcessTab.py:611-615`). Delete the fallback
and these files stop painting:

- `tests/preview/test_preview_contracts.py` (builder at `:242`), 14 tests — the contract ledger
- `tests/preview/test_preview_controls.py`, the page-level rows (`:1434-1830`), ~15 tests
- `tests/preview/test_preview_after_start.py` (`:195`), 19 — hold at frame 0, hand-over, flash
- `tests/preview/test_preview_stop_clears_pane.py` (`:141`), 15 — stop/pause/status rows
- `tests/seek/test_seek_ceiling.py` (`:303`), 6 page rows — reach and box
- `tests/preview/test_preview_facts.py`, 27 — numbers read off the page
- `tests/preview/test_preview_frame_on_demand.py` (`:229`), 10 — the dark screen and the marker
- `tests/preview/test_preview_state_matrix.py` (`:266`), 8 — pane states
- `tests/video/test_display_wiring.py`, up to 59 — the byte/flag wiring
- `tests/preview/test_preview_host.py:87`, `test_unprocessed_preview.py:312`,
  `test_parked_moment_production.py:80`, `test_compare_controller.py:157`,
  `test_compare_source_lag.py:330,436`, `test_pause_answers_requests.py:178`

That is ~200 of 567 functions. They are red because a *double* is no longer a page, not because the
user-visible promise changed — they would be rewritten against the pure function, not deleted.

**(b) Would go red for the wrong reason** (private field, call count, dump key, snapshot shape):

- `test_preview_owner.py:538` (one `owner_of` call), `:270` (`inputs_of` maps the page's fields one
  by one), `test_preview_inputs.py:104,114` — they pin the adapter, not the decision
- `test_preview_controls.py:1890,1913` — the dump's key sets
- `test_preview_owner.py:619`, `test_preview_host.py:116,235`, `test_preview_controls.py:1472`,
  `tests/seek/test_seek_ceiling.py:156` — they pin the *absence* of deleted names; a pure-function
  adoption keeps them green by construction, which is worse than red
- `test_preview_shadow.py` (24) — it compares two decisions; if the page's side becomes the pure
  function there is nothing left to compare, so the file must be re-scoped or deleted, not repaired

**(c) Would not break at all — a gate with no pin.** `ProcessTab.sink_accepts` (`ProcessTab.py:5171`)
is used only by `QueuePaneController._may_paint` (`queue_pane.py:514-518`). No test constructs the real
page method: `tests/queue/test_queue_pane_controller.py:261` supplies a fake that returns `True`.
Deleting the gate changes no test. Likewise the owner table's `may_seek_any` is asserted through
`owner_of` directly (`tests/seek/test_seek_ceiling.py:182-193,219,240,262`), so moving the reach into
the pure function is invisible to every pin.

## D. Unpinned behaviours — rule, commit, why no test covers it

All five are `fix(preview)` commits that changed no test file (checked with
`git show --name-only <sha>`), and a later grep still finds no test naming the rule.

1. **A RESULT's full-resolution box is the size in the output file's own name, not `videoWidth ×
   modelScale`.** `ea529e7c` (2026-12-10), now `ProcessTab._size_from_output_name`
   (`ProcessTab.py:3153`) and `_pane_picture_size` (`ProcessTab.py:3172`). *Why uncovered:* no test in
   the tree names `_size_from_output_name` or `_pane_picture_size`; the commit touched only
   `src/ui/ProcessTab.py`. The visible symptom (a 5760×4320 box for a 2880×2160 output) can return at
   full green.
2. **Reopening the queue item's decoder holds the moment the PANE stands on, not the queue clock.**
   `4a714766` (2026-12-10), `queue_pane.py:469-490`. *Why uncovered:* the only pin,
   `tests/seek/test_seek_ceiling.py:348-365`, asserts `reopened == [True]` — that a reopen happened,
   never at which position. Every other `reopen_at_current` in the suite is a no-op
   (`tests/preview/test_pause_answers_requests.py:188`, `tests/preview/test_parked_moment_production.py:85`).
3. **The tail loop sleeps only when a poll presented nothing; a presenting poll goes straight back to
   reading.** `63fa023b` (2026-12-08), `src/preview/transport/tail.py:1068`. *Why uncovered:*
   `tests/video/test_tail_pacing_thread.py` pins *which thread* runs the pacing, not when the loop
   sleeps; no test mentions the idle interval or the 20 ms addition that caused the measured lag.
4. **The drop tolerance is 4 frame intervals, outside the measured jitter.** `2ea44a75` (2026-12-08),
   `LATE_TOLERANCE_FRAMES = 4.0` in `src/preview/transport/tail.py:711`. *Why uncovered:* the commit rewrote
   the pin to drive 0.4 s of wall per frame (`tests/video/test_video_tail.py:795-800`), i.e. far past
   both the old 1.5 and the new 4.0, so the threshold value itself is pinned by nothing — reverting the
   constant keeps the suite green.
5. **Showing a queue item re-asserts the renderer's request byte.** `421681d8` (2026-12-03),
   `queue_pane.py:399-400` (the re-assert at the end of `show_item`). *Why uncovered:* the queue-tab pin
   stubs `_update_display_wanted` (`tests/preview/test_preview_contracts.py:292`), and the only
   page-side wanted-byte pin asserts an *empty* call list in a refusal
   (`tests/preview/test_compare_source_lag.py:487`). The reader-side re-assert after a frame
   (`tests/video/test_display_wiring.py:246`) is a different rule.

## E. Question 5 — the engine's transition table: examples, not the table

`tests/preview/test_preview_engine.py` has 27 transitions in `TABLE` (`:100-296`) plus two sweeps
(`:312-323`, `:334-363`). It is a good *sample*, and the sample is honest — every row names the rule
it pins. It is not complete. Missing branches, by `src/preview/engine.py` line:

- `_job_finished` branch `state.source is Source.QUEUE` (`engine.py:604-611`): only a TAIL finish
  (`TABLE` row at `:227`) and a FEED finish (`:591`) are pinned; a finish **while the queue tab owns
  the pane** is not.
- `_tab_changed` leaving with `covered == Source.TAIL` (`engine.py:541-548`): the table pins a restore
  to FILE (`:210`), FEED (`:215`) and NONE (`:221`), never to TAIL — the "preview still writing" case.
- `_frame_admitted`, `loan_pending` true but `loan_source` different (`engine.py:420`): a held FEED
  with a loan to TAIL, refused without spending the loan, is not a row.
- `_load_asked` with `source is Source.NONE` (`engine.py:458-459`, the no-op): not a row.
- `_pressed` carrying `event.seek` into `loan_seek` (`engine.py:488-490`): `Press(..., seek=7)` exists
  only in `EVERY_EVENT` (`:79`), whose sweep checks the moment, not the loan's generation.
- `_owner_named` when `source` is not QUEUE (`engine.py:505`, the `queue_empty` carry-over is
  QUEUE-only): only QUEUE and "same painter" are pinned (`:174-178`, `:706-724`).
- `_job_started` with `preview=True, display_attached=False` (`engine.py:557-558`): the preview shape is
  TAIL regardless of the block, but only the attached variant is asserted (`:250`).
- `_job_started` with `queue_owns=True` while `state.source is QUEUE` (`engine.py:571` before `:580`):
  the queue-owns row starts from a fresh state (`:694`).
- `SourceOpened(Source.QUEUE)` asserted anywhere: only `EVERY_EVENT` (`:92`), and that sweep does not
  assert `open_frame`.
- `_serial_minted` with an equal serial (`engine.py:467-468`): only "older" is a row (`:288`); equal is
  not.
- `_pause_toggled` on an empty queue field / with an outstanding loan on a *different* source: no row.

So the pin set describes the engine as **a table of representative rows and two invariants**, not a
transition-cover table. A single-decision adoption needs the missing rows before the engine becomes
the only reader, or the uncovered branches become the next audit's regression list.

## F. What the pin set should become (5–10 lines)

1. **Keep** the file-level split that already works: `contracts`, `state_matrix`, `sink`, `owner`,
   `session`, `facts` — these pin the promise or the seam, not the wiring.
2. **Rewrite** the 37 implementation assertions against the decision: `owner_of(inputs)` for "who
   paints", `step(state, event)` for "may this picture land", `facts` for the numbers. A pin that
   cannot be expressed that way is a review note, not a test.
3. **Delete** the source-text pins whose subject is a name (`host.py:116`, `owner.py:619`,
   `controls.py:1472`, `seek_ceiling.py:156`). They go green when the thing they guard is deleted;
   that is the opposite of a guard.
4. **Replace** the single-writer greps (`picture_ownership.py:251`, `pair_commit_counter.py:85`) with
   one runtime write-registry over the one decision object; the AST gates stay only as the
   red-proof of that registry.
5. **Add** the five pins in §D first: output-name box, reopen position, tail sleep rule, tolerance
   value, queue-item wanted byte. Each is a one-assertion test over the function the fix already
   named.
6. **Complete** the engine table before adoption: the eleven branches in §E, each as one row.
7. **Retire** `test_preview_shadow.py` on the day the page stops having its own gates — it proves two
   decisions agree, and with one decision there is nothing to compare.
8. **Keep the two display files out of the fast gate** (`test_two_surfaces_rhi.py`,
   `test_preview_minify_rhi.py`); they already skip cleanly offscreen and are the only pins that can
   see a GPU pass.
