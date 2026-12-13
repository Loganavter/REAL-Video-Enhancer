# The Logs block: emitter audit and policy

The Logs tab (`src/ui/pages/tab_5.py` -> `ConsoleView`) is a **pure consumer**. `RenderJobController.worker`
reads the backend child's merged stdout/stderr line by line (`src/jobs/render_job.py:336`), runs every line
through `src/ui/render/render_log.py:RenderLogFilter`, and appends what survives to `renderLogLines`; `syncRenderConsole`
(`src/ui/tabs/ProcessTab.py:6277`) paints them. The app's own `src/Util.log()` writes `log.txt`, not the block. So a
policy for the block belongs at the backend emitters, and that is where this change puts it.

One shared module, `backend/src/utils/LogPolicy.py`, is imported by both processes (`src/Util.py` loads it by path
next to the backend it launches). It is pure Python - no Qt, no torch, no numpy.

## Levels and cadence

| rule | value | why |
|---|---|---|
| default level | `info` | lifecycle, phases and per-job summaries are what a person reads |
| detail level | `debug` | per-frame / per-call rows; off unless `RVE_LOG_DEBUG=1` (`true`/`yes`/`on` also count) |
| progress cadence | one line per **second** of wall clock (`DEFAULT_PROGRESS_INTERVAL_S = 1.0`) | frame rate spans ~3-1000 fps here, so a percent cadence is hundreds of lines/s on a short fast clip and looks stalled on a long slow one; seconds bound the block at ~1 line/s whatever the render is doing |
| once per job | `JobPhases.first(key)` | one `RenderVideo` per job; a repeated mark in a loop cannot print a phase twice |

Nothing is deleted: the same call prints again with `RVE_LOG_DEBUG=1`.

## What the block was actually showing

`src/ui/render/render_log.py` already dropped the live progress line, `host timeline:`, `fp16 engine GPU:` and
`int8 body engine GPU:`. It did **not** match the int8 body's per-8-frame rows, so at ~30 fps the pane received
`int8 phases: ...` and `int8 tail: ...` about 3.75 times a second each - the "full per-frame timing breakdown every
second" in the report. `int8 body GPU:` (a different prefix from the one the filter matches) leaked as well.

## Emitter matrix

Frequency legend: **once** = per process; **job** = once per render job; **pass** = once per render pass; **req** =
per seek/preview request; **2/s** = the 0.5 s progress writer; **frame** = every rendered frame; **8f** = every 8th
frame/body call; **250f** = every 250 rendered frames.

### `backend/src/render_video.py` (the render job's lifecycle)

| line | what it prints | frequency | level now |
|---|---|---|---|
| 119/131 | `borders: ...` / machine `BORDERS ...` record | job | info |
| 278/281/285 | working directory, invalid input | job | info |
| 358 | **new** `phase: video probe N ms (WxH, frames, fps)` | job | info |
| 326/348/351 | 10-bit / 8-bit pipe decisions | job | info |
| 430 | `Detecting borders` | job | info |
| 442 | `Detected borders: ...` | job | info |
| 452 | `Using backend: ...` | job | info |
| 461 | **new** `phase: model load upscale '<name>' N ms` | job | info |
| 463 | `Using Upscaling Model: ...` | job | info |
| 475/478 | `Using Extra Restoration Model` + **new** `phase: model load restoration '<name>' N ms` | job, per model | info |
| 485/487 | **new** `phase: model load interpolation '<name>' N ms` + `Using Interpolation Model` | job | info |
| 491 | `debug: after hotReload ...` (was `DEBUG after hotReload`) | job | **debug** |
| 423-430 | override/model scale/config lines | job | info |
| 549 | **new** `phase: reader open N ms` | job | info |
| 589 | **new** `phase: writer/encoder init N ms` | job | info |
| 519-545 | display / seek channel setup | job | info |
| 573-635 | reuse gate, auto-gate and correction config | job | info |
| 811 | **new** `phase: backend init N ms (backend, device, precision); N s since process start` | job | info |
| 725-730 | tile probe stats / reason / failure | job | info |
| 764-779 | int8 probe stats / verdict / failure | job | info |
| 839/976/987/1001/1010/1021 | auto-gate calibration and tuner summaries | job | info |
| 1042/1046/1374/1382 | reuse/correction/calibration failures | job (on failure) | info |
| 1115/1117 | run report written / failed | job | info |
| 1165/1226/1232/1252/1254 | seek request/preview lines | req | info |
| 1938 | `startup: first frame enqueued N s after process start` | job (guarded by `JobPhases`) | info |
| 1946 | `reuse: ...` progress | 250f, **now rate-limited to <=1/s** | info |
| 1993 | `render loop: N s for M frames (N ms/frame), total ...` | job (guarded) | info |
| 1465/1467/1487/1503 | temporal-reuse, tuner, tile and seek-reader summaries | job | info |
| 2013 | `profile over N frames: gate ... model wall ... unaccounted ...` | job | **debug** |
| 1512 | pyinstrument dump (inside a `"""` block, dead) | never | - |
| 2195/2203/2326 | `Setting up ...` | job | info |
| 1611/1617 | int8 calibration frames / forced fit | job | info |
| 1637/1648/1651 | determinism diagnostics (`RVE_DIAG_*`) | job, env-gated | info |
| 2299 | `debug: after assign ...` (was `DEBUG after assign`) | job | **debug** |
| 1692/1695 | scene detection on/off | job | info |

### `backend/src/utils/util.py`

| line | what it prints | frequency | level now |
|---|---|---|---|
| 67 | `warnAndLog()` -> `WARNING: ...` | on warning | info |
| 76 | `log_error()` -> `ERROR: ...` | on error | info |
| 134 | `log(message, show_backend, level)` - the one backend emitter | every backend line | info; **debug gated here** |
| 15-20 | `PROCESS_START` / `process_uptime()` (new, not a line) | - | - |

### `backend/src/ffmpeg.py`

| line | what it prints | frequency | level now |
|---|---|---|---|
| 146 | `FPS: N Current Frame: N ETA: h:mm:ss` (in-place `\r`) | 2/s | info (the pane drops the copy and shows FPS/ETA from the same line) |

### `backend/src/pytorch/compact/int8_body.py`

| line | what it prints | frequency | level now |
|---|---|---|---|
| 231/323/328/346 | calibration cache / layout notes | job | info |
| 474/478/486 | calibration/grid notes | job | info |
| 628/637 | non-contiguous input, `RVE_DEBUG_INPUT` dump | once, env-gated | info |
| 763 | `int8 body GPU: N ms/frame (last 8), frame N` | 8f | **debug** |
| 782 | `int8 phases: head ... quantise ... hops ... tail ... SUM ... BODY-TOTAL ...` | 8f | **debug** |
| 793 | `int8 tail: dequant ... conv ... shuffle ... residual ... SUM ... ms` | 8f (per tail call) | **debug** |
| 810 | `int8 head FUSED: ...` | once | info |
| 723/776/818/826/843/851 | branch notes / certification / refusals | job | info |

### `backend/src/pytorch/tensor_rt_handler.py`

| line | what it prints | frequency | level now |
|---|---|---|---|
| 181 | `TensorRT engine built in N s (raw builder).` | per engine build | info, **now `BACKEND:`-prefixed** |
| 193 | `Building TensorRT engine <name>. This may take a while...` | per engine build | info, **now `BACKEND:`-prefixed** |
| 254 | `TensorRT engine built in N s.` | per engine build | info, **now `BACKEND:`-prefixed** |
| 267 | `raw TensorRT plan kept at ...` | per engine save | info |
| 290 | `TensorRT engine already loaded in this process: ...` | per cached load | info |
| 295/297 | **new** `Loading raw TensorRT plan from ...` + `TensorRT engine loaded in N s (...)` | per engine load | info |
| 301/303 | **new** `Loading TensorRT engine from ...` + `TensorRT engine loaded in N s (...)` | per engine load | info |
| 308 | `TensorRT partitioning (loaded): N sub-engine(s)` | per load | info |

The four build/load prints used bare `print(..., file=sys.stderr)`. They reached the pane (stderr is merged) but
without the `BACKEND: ` prefix the pane's phase colouring and any prefix-keyed reader miss them; they now go through
`log()`, and load has a duration where before only build did.

### `backend/src/pytorch/upscale_torch.py` (out of this task's file scope - listed for completeness)

| line | what it prints | frequency | pane filter | policy verdict |
|---|---|---|---|---|
| 563 | `fp16 INPUT shape/dtype/mean...` | once, `RVE_DEBUG_INPUT=1` | not dropped | debug-only already |
| 597 | `fp16 engine GPU: N ms/frame (last 8); alloc_retries N` | 8f | dropped (`_PER_FRAME`) | candidate for `debug` |
| 653 | `host timeline: upload ... model-call ... total ... ms` | first 3 + 8f | dropped (`_PER_FRAME`) | candidate for `debug` |
| 662-767 | `int8: start/built/refused/calibration/grid/sanity` | job | not dropped | info |

These per-frame rows never reach the block today because the pane filter drops them. They are the remaining
emitter-level debt: the same `debug` gate should be applied when that file is next touched.

### `backend/src/utils/TemporalReuse.py`

| line | what it prints | frequency | level now |
|---|---|---|---|
| 128/675 | `reuse frame=N depth=N share=...` | frame, only `RVE_DEBUG_DEPTH=1` | debug-only already |
| 1034-1040 | `[tuner] ...` | job, only `RVE_TUNER_DEBUG=1` | debug-only already |

### Other backend prints that can reach the pane

| file:line | what | frequency |
|---|---|---|
| `backend/src/utils/scene_detect.py:150` | `Transition Mismatch ... skipping` | per mismatch |
| `backend/src/io/ffmpeg_write.py:790` | `Failed to read FFmpeg log file` | job failure |
| `backend/src/utils/frame.py:39` | `Initialized Frame PyTorch utils` | once |
| `backend/src/utils/util.py:63` | `Failed to remove file!` | on failure |
| `backend/src/utils/get_ffmpeg.py:18-30` | download progress | startup only |
| `backend/src/utils/video_info.py:338-343` | `--print_video_info` CLI output | CLI mode, not a render |

### App side (`src/`)

| file:line | what it prints | frequency | destination |
|---|---|---|---|
| `src/Util.py:223` `log()` | every app event (downloads, settings, render notices) | event | `log.txt`; now `level=`-gated (`debug` needs `RVE_LOG_DEBUG=1`) |
| `src/ui/tabs/ProcessTab.py:871` | the backend command line | job | `log.txt` + block (via `log`) |
| `src/ui/tabs/ProcessTab.py:972` | each backend line the pane kept | per kept line | `log.txt` |
| `src/ui/tabs/ProcessTab.py:964/999/1001` | render failed / all completed / return codes | pass | `log.txt` |
| `src/ui/tabs/ProcessTab.py:1019/1154/1157/1167/1195/1212/1225/1229/1235/1241` | preview/queue pane events | event/req | `log.txt` |
| `src/ui/tabs/ProcessTab.py:1311/1330/1332/1344/1394/1477/1479/1492/1499/1512` | preview/queue decoder events | event | `log.txt` |
| `src/ui/tabs/ProcessTab.py:1582/1590/1656/1663/1673/1678/1683/1734` | seek events | req | `log.txt` |
| `src/ui/tabs/ProcessTab.py:1803/1813/1816/1821/1852/1863/1912` | compare/source-decode events | event | `log.txt` |
| `src/ui/render/render_log.py` | not an emitter - the consumer filter that classifies what survives | per line | block |

The pane itself needed no change: it paints whatever text it is given and already maps `phase`/`warn`/`error` to
colours. One optional follow-up is recorded below.

## Phases added (one line each, at `info`, with a duration)

| phase | where the timer lives | line |
|---|---|---|
| process start -> backend ready | `Util.PROCESS_START` (import time) to the end of `RenderVideo.__init__` | `phase: backend init ...; N s since process start` |
| video probe (input open/metadata) | around `OpenCVInfo` | `phase: video probe N ms (WxH, frames, fps)` |
| model load, upscale (by name) | around `setupUpscale()` + `hotUnload()` | `phase: model load upscale '<name>' N ms` |
| model load, restoration (by name) | around each `setupExtraRestoration()` | `phase: model load restoration '<name>' N ms` |
| model load, interpolation (by name) | around `setupInterpolate()` | `phase: model load interpolation '<name>' N ms` |
| TensorRT build / load | existing `start_time` in `build_engine`, new timer in `load_engine` | `TensorRT engine built/loaded in N s ...` |
| reader open | around `FFmpegRead(...)` | `phase: reader open N ms` |
| writer/encoder init | around `FFmpegWrite(...)` | `phase: writer/encoder init N ms` |
| first frame | existing `_T0` mark, now `JobPhases`-guarded | `startup: first frame enqueued N s ...` |
| total and ms/frame | existing render-loop summary | `render loop: N s for M frames (N ms/frame), total ...` |

Still not timed because the code has no such point: **device/context creation** (CUDA context and cuDNN handle are
created lazily by the first model call inside `setupUpscale`, so it is inside the model-load phase rather than a
separate line); **ffmpeg/NVENC encoder open** (the writer process is spawned in `FFmpegWrite.__init__`, but its
first frame is only accepted after `start()`, which this file never calls separately - the writer-init phase covers
the spawn and the pipe setup); **the encoder's own first-frame latency** (reported only as part of first-frame ->
render-loop).

## Follow-up the pane would need (not done here)

`src/ui/render/render_log.py` drops `host timeline:` / `fp16 engine GPU:` unconditionally, so `RVE_LOG_DEBUG=1` restores the
int8 and profile rows in the block but not those two (they are emitted by `upscale_torch.py`, outside this task's
scope). When that file is gated, the filter should also read `RVE_LOG_DEBUG` and stop dropping the per-frame class.

## W2 — the producer identity: the interpolation answer and the open edges

This section is wave W2's record (`docs/dev/recon/previewer-decision-2026-12-11/`), not part of the Logs audit above.

### Does an interpolated frame's display publication carry the same index as its `.srcpts` line?

No, not when interpolation is on. The two identities are minted for different pictures, and the condition is exact:

* **The display publication carries the BASE picture of an input iteration, never an interpolated one.** The render
  loop calls `_publish_display` once per iteration (render_video.py, the call at line 2008), after the model/upscale
  path and before the override resize. The interpolated frames yielded by `interpolateOption` are only written to the
  export (the loop at lines 1862-1877); they are never offered to the display channel. A REUSED picture is the base
  one: `_reuse_picture` replaces `frame` before the publish, so the publication still names one picture.
* **The index the stager receives is the output counter BEFORE this block's pictures are queued:**
  `original_index=frames_rendered` (render_video.py line 2009), and `frames_rendered` advances by
  `ceilInterpolateFactor` only after the block is written (line 2091). `DisplayStager.submit_pair` copies that number
  with the payload it staged (DisplayStager.py lines 240-242), and `_publish_display` publishes the PREVIOUS staged
  picture (lines 1560-1570), so the number always travels with the picture it belongs to - the one-frame staging
  delays which block is published, not what its index means.
* **The `.srcpts` line index is the picture's ordinal in the FILE, in write order.** One line is appended per queued
  picture: each interpolated frame at line 1877, the base picture at line 2052, each held CFR filler at line 2075.
  The readers resolve a picture by that ordinal (`tail.py` `_name_for(index)` and `decode.py`'s
  `self._names[index]`), i.e. by the sidecar's line number.

So with `interpolateFactor = F > 1` the base picture of a block is written to the file AFTER its `F - 1` interpolated
predecessors: its sidecar line index is `frames_rendered + (F - 1)`, while the header published `frames_rendered`.
With `F == 1` the two agree. The CFR filler keeps the *counter* in step (it advances `frames_rendered` by the same
number of lines it appends), so it does not add a second mismatch; the interpolation ordering does.

The mismatch is in the COMPARE's source-half index (`PreviewFeed.original_index`, used to pair the result with the
input frame it was composited from), not in the preview picture's own identity: W2's stamp is the frame's content
time and the producer instance's epoch, and no gate CHECKS what `original_index` names - four test files read it
(`tests/video/test_display_wiring.py`, `test_display_channel.py`, and two neighbours) and every one of them only
asserts that the pair crosses the wire, never that the number matches the `.srcpts` line its picture was written
to. It is therefore recorded here and not
fixed in this wave - fixing it means publishing the interpolated pictures or naming them from the block's first
ordinal, both outside W2's identity stamp. A forced (seek) publication passes no `original_index` and writes no
`.srcpts` line at all (it is not written to the export); that is correct by design.

### What W2 changed, and the edge that is still open

* Every app-side producer stamps its pictures with the epoch of the INSTANCE that produced them: the live tail at
  `TailBridge.ensure`, the finished file at `FileBridge.start` (after the open's mint), the queue decoder at
  `QueueItem.show_item`, and the poster when its decode is REQUESTED. The delivery funnel (`_pane_result`,
  `_pane_result_planes`, `commit_planes`, `show_picture`) uses the stamp instead of minting the page's current
  generation, and `next_result_generation` re-stamps the instances the page still paints from - so a REPLACED
  instance can never carry a live epoch, and its queued frame is refused before it paints or moves the playhead.
* The held picture is now reconciled against the epoch and the source: a seek's mint keeps it (same file, same
  source), a new source drops it. The poster's epoch is the one it was requested in, so a cached frame is never
  re-committed under a newer number.
* **Open edge:** the tail's epoch is read from the instance's field at HANDOVER (the signal is queued cross-thread),
  so a frame emitted just before a seek-mint but delivered after it is stamped with the new epoch although it was
  produced under the old one. The same instance and file are still the pane's, and the pane's moment gate remains the
  content guard; a true production-time stamp would have to be written inside the tail loop
  (`src/preview/transport/tail.py`), which is outside this wave's file set.
* No field was needed on the display wire: the backend already packs `time`, `seek_generation` and `original_index`,
  and the app-side identity is assembled from them plus the epoch the app mints. `display_layout.py` is untouched.

## Previewer wave W3b: there is no "no presenter" page

`ProcessTab._decide_frame` used to answer `None` for a page with no `ShadowEngine`, and the frame routes then kept the
page's older gates. A hand-built harness page took that branch silently, so a double that never built a presenter read
exactly like a migrated one. W3b deletes that third answer: a page that paints owns the engine, `PreviewHost.decide`
answers `True`/`False`, and a page without an engine raises `preview.host.NoPresenter`.

**The measured surface** replaces the plan's "~200 doubles" estimate. On this tree (2026-12-11): 43
`object.__new__(ProcessTab)` calls over 28 files plus 9 more spellings (`ProcessTab.__new__`, bare `__new__(ProcessTab)`)
= **52 page-double sites over 32 test files**. Of those, **30 test functions over 8 files actually reached the
fallback** in a full run (38 fallback calls: `tests/preview/test_preview_contracts.py` 9 functions, 
`tests/queue/test_queue_pane.py` 9, `tests/video/test_display_wiring.py` 6, `tests/preview/test_preview_frame_on_demand.py`
2, and one each in `test_preview_seek_held`, `test_preview_owner`, `test_preview_state_matrix`, `test_preview_shadow`);
the rest build a page but never call a frame route. The plan's other counting unit (tests) and its estimate (doubles)
were both wrong in different directions.

* **Migration:** `tests/preview/page_presenter.py` installs the shipped `ShadowEngine` on a page double and primes it
  from the page's own owner table, epoch and hold, so the double reads as a page resumed mid-session. Frames then
  take the engine's verdict, not the old gates. Two display rows that seeded a pending seek by hand now write the
  loan the page really writes (`LoanAsked`/`OwnerNamed`) and let the answer name its generation.
* **Visibility before deletion:** a process counter plus a per-directory session gate (3a) and a shrink-only
  `__new__(ProcessTab)` ratchet in `tests/contracts/test_preview_boundary.py` (3b). Both gate mechanisms were shown
  red before they were relied on; the counter and the session gate were deleted with the fallback, the ratchet stays
  (50 sites / 31 files after `test_preview_shadow.py` is retired with its subject).
* **Deleted:** `tests/preview/test_preview_shadow.py` (24 tests). It compared the page's old decision with the
  engine's; with one decision left there is nothing to compare. The engine's own rules stay pinned by
  `test_preview_decision.py`, the boundary gates and the sink/pane suites.
* **Gate:** the full suite is green with no `_decide_frame` fallback - 3254 passed / 66 skipped / 1 xfailed - and no
  page double reaches `None` (a missing presenter is now an exception, not a quiet second decision).

## Previewer wave W3.5: one owner for the verbs

The plan estimated "six sites". Measured on `edbcf67e` there are **seven** places that can start a pane verb, because the
bar's buttons and its per-button keyboard routes are two different paths in `controls.py` (the button is disabled by the
state pass; its `QShortcut` is not), and the control channel has two spellings of its own (`mode:` dispatches through the
controller, `click:` goes through Qt's own hit test). The table below is the wave's specification: every row is one site,
the verbs it can start, and what it reads today.

<!-- wave-w3.5-sites -->
| site | answers (verbs) | gate at edbcf67e | gate after W3.5 |
|---|---|---|---|
| `actions.py` catalog predicates (the bar's buttons) | `SET_MODE` x3, `ZOOM_IN/OUT/FIT/ONE`, `STEP_BACK/FORWARD`, `PLAY_PAUSE` | `_picture` = `has_picture()`; `_timeline` = `has_picture() and duration > 0`; `CLOSED` | `enabled_for` asks `verbs.can_run(spec.command, state, spec.value)` |
| `controls.py set_state` (widget disables) | `PLAY_PAUSE` (a second write on top of the catalog) | `output_missing()` after `enabled_for` had already answered | deleted: `enabled_for` is the only writer of a bar button's enabled state |
| `timeline.py set_state` (the scrubber) | `SEEK_TO` | `has_picture() and duration > 0 and not output_missing()` | `can_run(SEEK_TO, state)` |
| catalog shortcuts (`_build_shortcuts`, first loop) | every spec carrying `shortcut` (`Space`, `,`, `.`, `1/2/3`, `0/9`, `+`/`-`) | none - the shortcut emitted whatever the button's enabled state said (C7) | `_emit(spec)` asks `can_run` |
| pane shortcuts (`_build_shortcuts`, second loop) | `SEEK_TO` (`Left/Right/Shift/Home/End`), `ZOOM_IN` (`=`), `TOGGLE_FULLSCREEN` (`F11`) | none for the seek and the zoom; `End` checked `duration > 0` only | `_emit_verb` / the seek methods ask `can_run` |
| overflow menu (`_show_overflow_menu` / `_make_menu_handler`) | every hidden top spec | none - a menu entry fired a verb whose button was disabled | `_emit(spec)` |
| control channel (`capture_server.py`): `mode:` and `click:` | `SET_MODE` (`mode:`); every catalog verb (`click:<preview_id>`) | `mode:` dispatched straight to the controller (its only gate was `phase in (IDLE, CLOSED)`); `click:` inherits the button's enabled state | `preview_mode_report` asks `can_run` before dispatching; `click:` keeps inheriting the button's `enabled_for` answer |

Not a row, and named so the gap is a decision: the queue row's **reveal/open-folder** verbs are the row's own (they read
the row's output path, not `PreviewState`), and the pane's **LMB compare** is a gesture the page sends as
`COMPARE_DOWN/UP` with no widget and no shortcut (the controller still answers it). Neither is one of the seven sites.

### The one predicate

`src/preview/verbs.py::can_run(verb, state, value=None)` is the only reader. The rule is a table over the state:

| verb group | commands | may run iff |
|---|---|---|
| transport | `PLAY_PAUSE`, `STEP_BACK`, `STEP_FORWARD`, `SEEK_TO`, `SEEK_FRACTION` | a picture is up, the clip has a duration, and its output is not missing (`not output_missing`) |
| picture | `SET_MODE`, `ZOOM_IN`, `ZOOM_OUT`, `ZOOM_FIT`, `ZOOM_ONE` | `state.has_picture()` |
| window | `TOGGLE_FULLSCREEN` | always (the pane can go fullscreen empty; it has no clip to need) |

`CLOSED` refuses every verb, as the catalog predicate did. An unknown command is refused: the controller already answers
one status line for it, and the gate must not invent a yes.

C7 is the transport row on a queue item whose job has written nothing: `output_missing` is a state the buttons did not
know, so `Space` (and the comma/period steps, and the arrows) started a transport the bar itself would not let a pointer
start. With one predicate the shortcut, the menu and the button cannot disagree.

### What W3.5 changed, and what it proved

* **One module, one answer:** `src/preview/verbs.py::can_run(verb, state, value=None)` (with `verdict(...)` for the
  reason). `actions.enabled_for` asks it for a spec's verb; the scrubber's `setEnabled` asks it for `SEEK_TO`; every
  catalog shortcut, pane key and overflow entry goes through `PreviewControls._emit`/`_emit_verb`; the control channel's
  `mode:` asks `preview_mode_report` before dispatching.
* **Deleted, not shadowed:** the catalog's `_picture`/`_timeline` predicates and its per-spec `enabled_when` field; the
  extra `if output_missing(state): play.setEnabled(False)` write in `set_state`; the shortcut, pane-key and menu handlers
  that emitted without a gate; the direct `SET_MODE` dispatch in `set_view_mode`. `output_missing` moved into `verbs.py`
  and is re-exported by `timeline`, so the transport gate and the "not processed yet" plate read one definition.
* **C7 first:** `test_an_unprocessed_queue_item_answers_no_transport_key` was committed red on `edbcf67e` - Space, `,`,
  `.`, Right and End all emitted while the play button was disabled - and is green with the predicate.
* **The gate:** `tests/contracts/test_preview_boundary.py::test_no_module_spells_its_own_verb_gate` scans every module
  under `src/` and fails a second `can_run`/`output_missing`/`_picture`/`_timeline` definition, a `setEnabled` that is not
  `enabled_for`/`can_run`, a `commandRequested.emit` outside `_emit_verb`, or a `SET_MODE` dispatch outside
  `preview_mode_report`; its sibling shows every spelling red on a synthetic probe. The behavioural half is
  `tests/preview/test_preview_verbs.py`: the `(verb, state)` matrix (8 states x 11 site verbs) plus one parity test per
  site, including the control channel's `mode:` report and Qt's refusal of a click on a disabled play button.
* **Suite on this tree:** 3279 passed / 66 skipped / 1 xfailed (journaled `w3.5-full`; baseline `edbcf67e` was
  3254 passed / 65 skipped / 1 xfailed, and the extra file is the new test module). The README's test-file count moved
  292 -> 293 with it.
* **Deviations from the plan's wording:** (1) the shortcuts are not in `ProcessTab.py` - both the catalog chords and the
  pane's transport keys are built in `src/preview/controls.py::_build_shortcuts`, so the wiring changed there and
  `ProcessTab` needed no edit; (2) the control channel's `click:<preview_id>` cannot ask `can_run` separately - it goes
  through Qt to the widget, which `enabled_for` already disabled, so that row's answer IS the button's; `mode:` is the
  channel's own direct path and asks the predicate itself; (3) two catalog specs (`step_back`, `step_forward`) are
  keyboard-only (the transport row kept one control on 2026-12-09), so their parity is `enabled_for` and their keys, with
  no widget; (4) the queue row's reveal/open-folder and the pane's LMB compare are not pane verbs - the first reads the
  row, the second is a gesture the controller answers - and the table names them as such instead of inventing gates.

## Previewer wave W4a: a finish says whether the pass COMPLETED, not whether a file exists

`JobFinished` carried one fact, `readable` ("a file is there"), and rule 6 read it as "hand the pane over to that
file". The page read a different fact: `render_job.pane_keeps_its_frame` over the pass's exit codes. A pass killed
from outside (`-15`), cancelled, or crashed still leaves a PARTIAL file at the output path, so the two answered one
question two ways: the engine painted the fragment as the result while the page cleared it and showed the job's input.
B.3's event payload and C6's agreement are the same change.

**The event.** `JobFinished` gains `completed: bool` (the page's verdict, computed by `pane_keeps_its_frame`), and
rule 6 hands over only when `readable and completed`. `readable` stays: it is the separate file fact the hand-over
still needs. `RenderJobController.finish` reads the verdict **once** (`render_job.py`, the pass's own exit codes) and
uses that one value for the log line, the stop-clear and the event, so the three cannot drift.

**The gate** (`tests/preview/test_preview_stop_clears_pane.py`) sweeps the exit-code sets `[]`, `[0]`, `[0, 0]`,
`[-15]`, `[1]`, `[3221225477]`, `[0, -15]`, asserting for every row that the engine's answer (does the source become
`FILE`?) equals `pane_keeps_its_frame`. Red-before on the W3.5 tip: `[-15]`, `[1]` and `[0, -15]` failed with
`AssertionError` - the engine handed over, the page cleared. Green after: the engine refuses those rows and the
subsequent `Cleared` (the page's own stop path) drops its picture, which is the page's answer.

**The second spelling, retired.** `use_cases/job.py`'s export branch re-spelled the exit-code rule
(`all(code == 0 or code == 3221225477) or user_killed`) although it had already computed `completed`. It now asks
`completed`, so a stopped export no longer opens its fragment for a moment before the stop-clear replaces it with the
job's input. That retires the only caller of `PreviewHostPort.user_killed`, so the method and its `READS` entry go -
the port-liveness gate fails on a method nobody calls, and deleting a dead surface is its shrink direction.

**Acceptance.** `tests/preview tests/contracts`: 721 passed / 4 skipped. Full suite: **3293 passed / 66 skipped /
1 xfailed** (baseline W3.5 tip 3279/66/1; +14 tests: 7 gate rows, 5 finish-verdict rows, 2 engine table rows).

**Deviations from the brief's file list.** (1) The finish route that emits `JobFinished` and consults the rule lives
in `src/jobs/render_job.py::RenderJobController.finish` (phase 5b-4 moved it out of `ProcessTab`), so `ProcessTab.py`
needed no edit; `_shadow_job_readable` stays the file fact there. (2) `src/preview/port.py` lost the now-dead
`user_killed` method (two lines + its `READS` entry) to keep gate 3 honest, as above. (3) The pause adjacency, named
not fixed: the page's stop-hold is written through `PreviewHost.set_held` (state only, no `PauseToggled`), so on a
pass killed while PLAYING the shadow can log one `event=finish paused` line even though the exit-code verdict agrees.
That is the hold's own state fact (B.2/B.4 territory, W4b/W4c), not the hand-over; `LIVE-PROOF WANTED` in DONE.md.

## Previewer wave W4b: the open ask is an event, and the moment has ONE baseline

Wave W4a made a finish carry the page's verdict. W4b does that for the two facts that decide what a held pane may
paint: the ask a press writes (`seek_pending`) and the moment the picture on screen stands at. Both were ambient.
`_display_seek_pending` is a page field written from six sites in five modules, and "the moment on screen" is kept in
**five** places on this tree (the plan counted three) with two different tolerances for the same question.

Everything below is measured on `0ed74f1a`; the counts are source LINES naming the field (a line that names it twice
counts once), so a table entry can be checked against the tree with one grep.

### The moment baselines

<!-- wave-w4b-baselines -->
The one-owner wave (2026-12-12) found that `ProcessTab._preview_playhead` carried THREE facts under one name: SHOWN (the
moment of the picture the pane accepted), ASKED (the moment a held press asked for before any answer exists) and
POSITION (where a hand-over opens the finished file). The wave split them: SHOWN keeps the old name and is written only
by `PreviewHostPort.set_shown_moment`; ASKED is `_preview_asked_moment`, written only by `use_cases/seek.set_display_ask`;
POSITION is `_preview_open_position`, written only by `use_cases/job.set_open_position`. The table below therefore names
three fields where it used to name one - the code is the source and the table follows it, rather than freezing the older
shape. The three lifecycle resets (job start, a new row, hold-at-start) that used to write the old name directly in
`render_job.py` now go through `port.set_shown_moment(0.0, why=...)`; the three exceptions that declared them in
`tests/contracts/preview_ownership_allow.txt` are gone and the census is green without them (W8, 2026-12-12). No row was
deleted: the counts below were re-measured on the routed tree.

| baseline | role | mentions | written at | read by | answers |
|---|---|---|---|---|---|
| `VideoPreviewSurface._shown_time` | owner | 14 | `src/preview/widgets/video_preview.py:252`, `src/preview/widgets/video_preview.py:441`, `src/preview/widgets/video_preview.py:449`, `src/preview/widgets/video_preview.py:456` | `src/preview/widgets/video_preview.py` | "which moment is the picture on screen?" - THE owner: `shown_moment()` feeds the pane's refusal (`decision.may_paint`), the compare's clock, `_result_playhead` and (through `_note_shown_moment`) the page's playhead and the engine |
| `EngineState.moment` | derived | 10 | `src/preview/engine.py:745`, `src/preview/engine.py:758`, `src/preview/engine.py:761`, `src/preview/engine.py:1143`, `src/preview/engine.py:1146` | `src/preview/engine.py` | the engine's COPY of the row above: written by an admission (`FrameArrived`) and corrected to the pane's own moment (`FrameShown`); its rule is `decision.older_than` and its tolerance is `FrameArrived.half_frame` - the pane's, at that picture |
| `ProcessTab._preview_playhead` | derived | 34 | `src/preview/port.py:164`, `src/ui/tabs/ProcessTab.py:1521` | `src/preview/backends.py`, `src/preview/compare.py`, `src/preview/file_bridge.py`, `src/preview/port.py`, `src/preview/queue_pane.py`, `src/preview/use_cases/job.py`, `src/preview/use_cases/present.py`, `src/preview/use_cases/seek.py`, `src/ui/tabs/ProcessTab.py` | "where does the transport stand?" - the SHOWN half only: the pane's accepted moment, read back from the owner by `_note_shown_moment` and written by `port.set_shown_moment`. Play and the marker fall back to it. The three lifecycle resets now call that setter with reasons `job-start`, `new-row` and `hold-at-start`, and the ASKED/POSITION halves live in their own fields |
| `SeekUseCase._preview_asked_moment` | derived | 3 | `src/preview/use_cases/seek.py:92` | `src/preview/use_cases/job.py`, `src/preview/use_cases/seek.py` | "what moment did a held press ask for, before any answer existed?" - the ASKED half, stamped by the ask's one writer; a parked press and a held display ask name it here instead of overwriting SHOWN |
| `JobUseCase._preview_open_position` | position | 2 | `src/preview/use_cases/job.py:34` | `src/preview/port.py`, `src/preview/use_cases/job.py` | "where should a hand-over open the finished file?" - the POSITION half, passed as a fact of its own to `FileBridge.start` instead of being smuggled through the pane's SHOWN moment |
| `QueueItem._queue_pane_position` | position | 18 | `src/preview/queue_pane.py:54`, `src/preview/queue_pane.py:80`, `src/preview/queue_pane.py:401`, `src/preview/queue_pane.py:521` | `src/preview/queue_pane.py`, `src/ui/tabs/ProcessTab.py`, `src/preview/use_cases/seek.py`, `src/preview/port.py`, `src/ui/capture/capture_server.py` | "where does the QUEUE item's picture stand?" - a position in the item's own file, a DIFFERENT timeline, not the refusal's baseline |

Before the wave the table had five rows: `VideoPreviewSurface._result_moment` was the pane's SECOND copy of its own
`_shown_time` (same number, same writer, read only by the refusal), the engine kept a third copy with a tolerance of its
own (`EngineState.half_frame`, written only by `LoanAsked`, so `0.0` until a press), and the page copied the READER's
`shown_time()` into its playhead without asking the pane whether it had accepted the picture. W4b deletes the pane's
copy and makes the other two derive: `_shown_time` is the one owner, `EngineState.moment` follows it, and the page's
playhead reads it back.

Three of those rows answer ONE question ("is this picture older than the one on screen"). `_preview_playhead` and
`_queue_pane_position` are not the refusal's baselines: they are the transport's position and the queue item's own file
time, and the table says so instead of deleting them.

The measured `_shown_time` count is scoped to the widget: `PreviewFeed` carries a field of the same name for the
picture IT accepted off the wire, a different object and a different fact.

### The open ask's write sites

Before the wave there were SIX transitions (`0ed74f1a`): the press opened the ask in `request_display_seek` (line 415
of `use_cases/seek.py` then) and told the engine (`LoanAsked`); the held answer closed it in `DisplayBridge.present`
(line 395 of `display_bridge.py`) and the engine learned from `FrameArrived`; and `start_loan` (line 451),
`clear_pending` (line 469, called twice from `render_job`) and a transport toggle (line 95 of
`use_cases/transport.py`) each wrote `False` in a module that knows nothing about the engine.

Four closes told the engine nothing, so `EngineState.loan_pending` outlived the page's ask on the
`start_loan`/`clear_pending`/pause paths, and `ProcessTab._admit_picture` read it back
(`if not seek_pending and shadow.state.loan_pending and shadow.state.loan_source is Source.FEED: seek_pending = True`):
a closed ask was resurrected for the next picture and refused it as "not this ask's answer".

After the wave the field has ONE writer and two assignment sites in the whole tree:

| site | writes | announces to the engine |
|---|---|---|
| `src/preview/use_cases/seek.py:113` (`set_display_ask`) | `True` (a press arms the ask, then names its generation) and `False` (an answer, a new job's loan, a clear, a transport toggle) | `LoanAsked` (open, with the generation) / `LoanClosed` (close) - one fact, one announcement; the ASKED moment moved to `_preview_asked_moment` without moving this write surface |
| `src/preview/display_bridge.py:82` | `False` (the constructor's default: a fresh block has no ask) | nothing - a block that has never been asked cannot close an ask |

The four closes and the open all call `set_display_ask`; none of them touches the field. `ProcessTab._admit_picture`
keeps its read of the engine's loan (a hand-built page whose start effects were only observed needs it), and the read is
now safe: a close reaches both copies, so there is nothing stale to resurrect.

### What disagrees today (the red-before)

* **One picture, two moments.** A feed picture that lands 10 ms behind the pane's picture is REFUSED by the engine
  (its `half_frame` is `0.0`) and ADMITTED by the pane (`source_half_frame_s()` is half a learned result cadence), or
  the reverse when a `LoanAsked` left a wide tolerance in the engine. The admitted picture then moves
  `EngineState.moment` and `_preview_playhead` (which copies the reader's `shown_time()`, not the pane's
  `shown_moment()`) to a moment the pane never accepted.
* **One ask, two states.** `start_loan`/`clear_pending` close the page's ask and leave the engine's loan open;
  `_admit_picture` reads the engine's copy, so the next streaming frame is refused by an ask nobody still holds.

### What disagreed (the red-before, and how it was shown)

* **One picture, two moments.** The engine judged a picture with `EngineState.half_frame`, a copy written only by
  `LoanAsked` - so a tolerance recorded at a press (or the `0.0` a fresh engine starts with) decided pictures long
  after the pane's cadence had changed. `tests/preview/test_preview_moment.py` builds that state on `0ed74f1a`: the ask
  records the pane's 24 fps half frame, the pane learns a 6 fps cadence, and a picture 50 ms behind the standing one is
  **refused by the engine and admitted by the pane**. The second red is the page's marker: a picture the pane REFUSED
  moved `_preview_playhead` to the producer's number (the page copied the reader's `shown_time()`, not the pane's
  `shown_moment()`), so the marker named a moment no picture stood at.
* **One ask, two states.** `start_loan`/`clear_pending` closed the page's ask and left the engine's loan open, and
  `_admit_picture` read the engine's copy back - so the next streaming frame was refused by an ask nobody held. On
  `0ed74f1a` five rows of `tests/preview/test_preview_ask.py` fail, all on an assertion: the engine's `loan_pending`
  stays `True` after `clear_pending`, `start_loan` and a pause, and a closed ask answers the next streaming frame
  `'seek'` where the hold is the only open refusal.

### What W4b changed

* **The ask.** `use_cases/seek.py::set_display_ask(tab, pending=..., generation=..., fraction=..., why=..., holder=...)`
  is the one writer: it writes the field (and the generation it names), announces `LoanAsked` on the open and the new
  engine event `LoanClosed` on every close. `request_display_seek` (twice: the arm before the block's write, then the
  generation), `DisplayBridge.present` (the answer), `start_loan`, `clear_pending` and `on_preview_pause_toggled` all
  call it; the field is assigned in TWO places in the tree. The "is there an engine" guard lives on the page
  (`ProcessTab._shadow_loan_closed`), where the engine is owned, and it is in `port.REPORTS` because a use case calls
  it.
* **The moment.** `decision.older_than(moment, pane_moment, half_frame)` is the one spelling of "the pane has passed
  this picture"; `may_paint`, `engine._not_passed` and `engine._at_or_after_the_ask` call it. `FrameArrived.half_frame`
  carries the pane's tolerance at that picture. `FrameShown(moment)` lets the pane's accepted moment correct the
  engine's baseline after a page refusal the engine does not model. `video_preview` deletes `_result_moment` - the
  pane's `_shown_time` is the owner, which is what `shown_moment()` has always answered. `ProcessTab._note_shown_moment`
  is the page's one picture-moment write: it reads the pane's `shown_moment()` (not the producer's number), moves the
  playhead and announces `FrameShown`; a QUEUE picture moves the engine's baseline only (the render's marker is not the
  item's position).
* **What stays.** `_preview_playhead` is still the transport's position (a job start/stop, a parked moment, a held
  ask), and `_queue_pane_position` is still the queue item's own file time: the table names both as positions, not as
  the refusal's baseline. `ProcessTab._admit_picture` keeps its read of the engine's loan - the close reaches both
  copies now, so there is nothing stale to resurrect.

### Acceptance

`tests/preview tests/contracts`: **737 passed / 4 skipped** (721 before the wave; the 16 new tests are the six baseline
rows, the six ask rows and the four moment rows). Full suite: **3309 passed / 66 skipped / 1 xfailed** on this tree, exit 0 (`/tmp/opencode/rve-w4b-final.log`), after
the gate entries below. W4a recorded 3293 / 66 / 1 on the commit this wave branches from; the brief's baseline for
`0ed74f1a` reads 3294 / 65 / 1, i.e. the same environment differs by one skip, and this wave adds exactly the 16 new
tests (collected 3360 -> 3376).

Gates the wave had to move, each named instead of absorbed:

* `tests/conftest.py::TYPE_MARKERS` gained three rows (`test_preview_ask`, `test_preview_baselines`,
  `test_preview_moment`): the tier gate refuses an untyped test file.
* `tests/contracts/test_preview_boundary.py`: the page-double ratchet gained the two new gate files (one double each),
  and `GETATTR_READ_BASELINE` 167 -> 169 with `GETATTR_FIELD_BASELINE` 85 -> 86 (the ask's writer reads the page's
  current ask and calls the page's close seam; `_shadow_loan_closed` is a new field name).
* `src/preview/port.py`: `use_cases.seek`'s allowlist gained `_display_seek_pending` (the writer reads it), and
  `REPORTS` gained `_shadow_loan_closed`.
* `harness/README.md` test counts: 293/291 -> 296/294 (`check_report_locators.py --fix`).

## Previewer wave W4c1: the phase is the engine's

Wave W4a made a finish carry the page's exit-code verdict; W4b made the open ask an event and the moment one
baseline. This part moves the **phase**. `BUFFERING` was declared a state in `state.py` and derived from
`PreviewState`'s numbers in `PreviewController._derived_phase` (on the pre-wave tree, `916e1e7c`) - a
page-side rule over a page-side snapshot. The engine, which is supposed to be the one decision, could not name it at
all: it had `has_picture`, `paused` and `source`, and no band, no length, no reach. The phase is now
`engine.phase_of`, and `EngineState` carries the facts it reads.

### What the phase needs, and where it lived

<!-- wave-w4c1-phase -->
| fact | read today | written by | engine has it? |
|---|---|---|---|
| `produced` | `src/ui/tabs/ProcessTab.py:4868` `produced_fraction = self._live_produced_fraction()` | `ProcessTab._live_produced_fraction` over `currentFrame/max_value`, then `preview.facts.produced_seconds` | **yes** - `EngineState.produced`, one writer `Progressed` |
| `duration` | `src/ui/tabs/ProcessTab.py:4867` `duration = float(self._clip_duration(owner) or 0.0)` | `ProcessTab._clip_duration` over the probe's/decoder's own length | **yes** - `EngineState.duration`, one writer `Progressed` |
| the reach | `src/ui/tabs/ProcessTab.py:4956` `reach = self._preview_seek_ceiling(owner, duration)` | `ProcessTab._preview_seek_ceiling` -> `preview.facts.reach_seconds` | **yes** - `EngineState.reach` (`None` = the produced edge), one writer `Progressed` |
| the buffering edge | `src/ui/tabs/ProcessTab.py:4959` `playhead=max(0.0, playhead)` | `ProcessTab._push_preview_state`'s playhead and the probe's fps | **yes** - `EngineState.playhead` and `EngineState.fps`, one writer `Progressed` |
| `failed` | `src/ui/tabs/ProcessTab.py:4957` `failed = bool(self._queue_pane_failed() or _pass_failed_here(self))` | `ProcessTab._queue_pane_failed` over the row's own status, by input path | **yes** - `EngineState.failed`, one writer `Progressed` |

The edge comparison itself was page-side too: `PreviewState.at_produced_edge` measured the playhead against
`seekable_ceiling()` with half a frame of slack. That reading is now `phase_of`'s, and the method is deleted: a second
spelling of one rule is how two definitions start. Its "half a frame" is the same `state.frame_interval()` number both
readers call (one helper, `state.frame_interval(fps)`).

### The red (measured before the change, on `8dff7e05` - `916e1e7c` plus one docs commit)

The disagreeing moment: a preview's tail playing at the produced edge (`produced=12.0`, `duration=20.0`,
`playhead=12.0`, 24 fps). The page said `BUFFERING`; the engine's own facts - all it owned - could only say
`PLAYING`:

```
E       AssertionError: one moment, two phases: page=buffering engine=playing
E       assert <PreviewPhase.BUFFERING: 'buffering'> == <PreviewPhase.PLAYING: 'playing'>
```

That is the wave's whole subject: the engine could not express the state, so two names for one moment were possible
by construction.

### The shape

* **`EngineState` gained the facts** (`produced`, `duration`, `reach`, `playhead`, `fps`, `failed`) and one derived
  reading, `phase()` -> `phase_of(...)` -> `IDLE`/`READY`/`PLAYING`/`BUFFERING`. `showable` carries the PAGE's
  `has_picture` ("a host exists or a frame is up"), which is deliberately NOT the engine's `has_picture` ("an
  admitted picture is on screen"): the phase's IDLE is the broader question, and the page remains the fact's source.
* **`Progressed` is the ONE writer** of those facts (rule 9 in `engine.py`): the page reports the clip's numbers and
  the row's failure; the event performs nothing. A tick that changes no number returns the SAME state object.
* **`phase_of` is the ONE place `BUFFERING` is returned.** `BUFFERING` = playing a growing file (`source is TAIL`)
  that still has frames to write (`produced < duration - SEEK_SLACK`, the session's one slack) with the playhead no
  more than half a frame behind the reach - `decision.older_than(playhead, reach, half)`, the one comparison.
* **`controller.py` stopped deriving it.** `_derived_phase` now applies `engine.phase_of` to the controller's own
  snapshot (the command-between-pushes and no-engine path); the shipped page passes the ENGINE's answer to
  `observe(phase=...)`, read from `PreviewHost.phase()`. `PreviewPhase.BUFFERING` is not named in `controller.py` at
  all. `CLOSED` stays the controller's lifecycle latch: a late state push cannot reopen a released pane.
* **`failed` (B.4)** is a state fact now, not a caption's private copy: the same `Progressed` writes it. Nothing in
  the engine paints from it - the recon's B.4 is page-owned - so it is carried for the reader that will need it.
* The page-side hold is still the engine's `paused` (one writer `PauseToggled`; a start/stop hold is followed by
  `JobStarted`/`JobFinished`). A hold written through `PreviewHost.set_held` (state only, by design: it may run on the
  render's worker thread) is now RECONCILED at the next state push (`ProcessTab._shadow_hold_sync`) instead of staying
  invisible: the stopped pass's hand-over is exactly that gap (`hold(tab, True)` then a file open, whose
  `JobFinished` carries no completed result), and the phase reads `paused`. The reconcile announces the page's own
  value, so the shadow's `pause` comparison stays silent; the live proof is named in `DONE.md`.

### Acceptance

`tests/preview tests/contracts`: **746 passed / 4 skipped** (737 before the wave; the nine new tests are the table
and its three gates, the page/engine phase pair, the two derived-reading rows, the failed fact, and the engine's own
`Progressed` sweep row). Full suite: **3318 passed / 66 skipped / 1 xfailed**, exit 0
(`/tmp/opencode/w4c1-full-final2.log`), the nine new tests being exactly the delta on W4b's final 3309 / 66 / 1. The
journaled `test_preview_ui_image` flake passed in this run and is not "fixed" by the wave.

Gates the wave had to move, each named instead of absorbed:

* `tests/conftest.py::TYPE_MARKERS` gained `test_preview_phase.py: preview` (the tier gate refuses an untyped file).
* `REPORT.md`'s W4b baseline row for `EngineState.moment` and `ProcessTab._preview_playhead` had their cited write
  sites re-measured (the engine and page grew above them); the Logs block's `syncRenderConsole` locator moved with
  them. `harness/scripts/check_report_locators.py --fix` rewrote both and the `harness/README.md` test counts
  (296/294 -> 297/295).

## Previewer wave W4c2: the four facts and effects the engine was still missing

Wave W4a made a finish carry the page's verdict, W4b made the open ask an event and the moment one baseline, and W4c1
moved the phase. W4c2 closes the four gaps the recon's engine.md names as remaining facts for the pane's decision:
`source_preview` (B.5), the queue item's remembered playhead (B.10), the renderer's request byte as an effect (B.6),
and the display block that attaches after a job started (B.8). Each row below is the measured state BEFORE its item.

<!-- wave-w4c2-facts -->
| item | where it lives today | who writes it | who reads it | what the engine owns |
|---|---|---|---|---|
| `B.5` | `src/ui/tabs/ProcessTab.py:4724` `def _queue_source_preview(self) -> bool:` | the page's predicate - the item has no output AND the render is idle - announced once per push | `ProcessTab._preview_seek_ceiling` (the reach) and the state push, both through the engine's copy | **yes** - `EngineState.source_preview`, one writer `SourcePreview`, read by `reachable()` |
| `B.10` | `src/preview/queue_pane.py:352` `remembered = self._queue_pane_positions.get(path)` | `QueuePaneController.show_item` (each admitted picture, and `_remember_queue_position` on the way out) | `QueuePaneController.show_item`'s own seek - and now the engine's tab ask, through `TabChanged.position` | **yes** - `EngineState.loan_target` / the `AskLoan` target of `_tab_changed`, named by `TabChanged.position` |
| `B.6` | `src/preview/use_cases/seek.py:519` `arm_display_wanted(tab, True)` (was a bare `chain.set_wanted(True)`) | `ProcessTab._write_display_wanted` - the one writer - fed by the owner read (`may_want` AND the pane being on screen) | the renderer's block, through `DisplayBridge.set_wanted` | **yes** - `EngineState.wanted`, one writer `Wanted`, answered as the `SetWanted(bool)` effect the page performs |
| `B.8` | `src/jobs/render_job.py:675` `display_attached=display.installed(),` (a START-time snapshot) | the block itself: `inputs_of` reads `display.attached` and the process every state push, and `_shadow_display_attached` reports it | the phase (`pictured()`) and rule 8's fallback in `_tail_changed` | **yes** - `EngineState.feed`, one writer `DisplayAttached`, and the painter it names when `source` is `NONE` |

The red, measured on this tree with the real page predicate and the engine's own facts for one pane: the page's
ceiling answered `20.0` (the item's whole clip) and `EngineState.reachable()` answered `0.0` (the produced edge of an
item nobody upscaled). One question - "how far may a press reach?" - had two answers because the fact that separates
an idle queue item from one mid-pass was not on the engine. `SourcePreview(active)` carries it and `reachable()`
returns the clip's length while it holds.

The other three reds, each measured on the tree before its own change:

* **B.10.** `queue_pane.show_item` re-opens the item at `_queue_pane_positions[path]` (12.5 s in the test), while the
  engine's `TabChanged` ask named `state.moment` - 8.4 s, where the COVERED painter stood. One re-opened item, two
  moments, and the engine's loan recorded `None` for the moment its own effect named. `TabChanged.position` carries the
  page's number; the ask and `loan_target` both use it, and `None` keeps the historical fallback.
* **B.6.** The request byte had four page-side writers (`_update_display_wanted`, the 100 ms `_tick_display`, a bare
  `chain.set_wanted(True)` in the seek use case, and the bridge's own answer close) and no effect. Measured on a page
  whose feed paints and whose pane is about to be emptied: `_update_display_wanted` wrote `True` for the live render,
  `_clear_pane` emptied the picture and wrote nothing, and the renderer kept staging for a pane whose publications the
  page refuses. `Wanted` reports the owner's answer and `SetWanted` answers the byte from the engine's own state - a
  clear or an empty queue field is "nobody paints", so the byte goes off with the picture - and the page writes it in
  one method (`_write_display_wanted`).
* **B.8.** `JobStarted.display_attached` is the block's state at the START, and the block is built tens of seconds
  later. For a PREVIEW the owner table answers `NONE` for it by construction (`display_attached and not is_preview`),
  so the engine stayed at `source=NONE` for the job's whole life; the press that followed wrote a display ask the
  engine refused (`source=feed` against `NONE`) and the pane stayed empty. `DisplayAttached` keeps the fact live: the
  block names the painter when `source` is `NONE`, the phase's `pictured()` reads it (IDLE -> READY), and a tail that
  fails to build falls back to it instead of to nothing. Measured on the pre-change engine (`86088034`): a preview
  started with no block is `source=NONE feed=False phase=idle`, and the tick's `OwnerNamed(NONE)` leaves it NONE; on
  this tree the block that can serve keeps its painter (`source=feed feed=True`).

### What the wave changed, item by item

* **B.5 - `source_preview`.** A `SourcePreview(active)` event (a smaller event, not a `Progressed` field: the reach is
  reported in the same `Progressed`, so the fact has to be readable before the tick that carries the ceiling).
  `EngineState.source_preview` and `reachable()`'s exception: a source preview reaches the clip's length. The page
  computes the rule once per push and `_preview_seek_ceiling`/the state push read the engine's copy; a page with no
  engine keeps its own predicate.
* **B.10 - the remembered playhead.** `TabChanged.position` carries the number `queue_pane.show_item` will seek the
  item to; the entering ask and `loan_target` name it. `None` keeps the historical fallback (`state.moment`, no
  recorded target). The leaving direction still names no moment (that is B.9, page-owned).
* **B.6 - `SetWanted(bool)`.** `Wanted(page_wants)` reports the owner table's answer; `EngineState.wanted` holds the
  last byte and `SetWanted` answers a change, with the engine's own state as the last word (a pane nobody may paint or
  an empty queue field wants nothing). This is the ONE effect the page performs (`PreviewHost.wanted`), and
  `ProcessTab._write_display_wanted` is the single write; the press arm and the bridge's answer close route through it,
  and a hand-built harness tab keeps its chain write. Panning and the pane's visibility are page-only facts, still
  ANDed at that one site (B.7, out of this wave).
* **B.8 - the late display attach.** `DisplayAttached(available, rendering)` is the live fact behind the start's
  snapshot; idempotent, it names the painter only when `source` is `NONE`, and the state push reports it from the
  block itself. `OwnerNamed(NONE)` from the tick no longer takes a painter the block owns.

### Acceptance

`tests/preview tests/contracts`: **767 passed / 4 skipped** (751 after the first item; 21 new tests: the table and its
five rows, the reach pair, the three ask rows, the six byte rows, and the six late-attach rows). Full suite:
**3339 passed / 66 skipped / 1 xfailed**, exit 0 (`/tmp/opencode/w4c2-full.log`), 21 new tests over the brief's 3319
baseline; the extra skip is the environment's (`torch`/QRhi), the same one-skip delta W4b recorded.

Gates the wave had to move, each named instead of absorbed:

* `tests/conftest.py::TYPE_MARKERS` gained `test_preview_w4c2_facts.py: preview`.
* `tests/contracts/test_preview_boundary.py`: `PAGE_DOUBLE_BASELINE` gained the new file (one page), and the getattr
  surface grew by two reads (170 -> 171, 87 distinct fields) for the byte's one writer on `display_bridge.py` and
  `use_cases/seek.py`; `ALLOWED_PAGE_READS` gained the name on both modules.
* `src/preview/port.py`: `_write_display_wanted` is a page callback the package reads with `getattr` (not a direct
  call), so it lives in the two allowlist entries rather than `REPORTS` - the liveness gate would call it dead there.
* The W4b baseline table and the W4b ask table's write sites, and the W4c1 table's read sites, were re-measured as the
  engine and the page grew above them; `check_report_locators.py --fix` rewrote the Logs locator and the README counts
  (297/295 -> 298/296).

## Previewer wave W4c3: the four decisions the page keeps

The plan's W4 tail records B.9, B.12, B.13 and B.14 as **deliberately page-owned**. This is a record plus a gate, not a
refactor: nothing in this wave moved into the engine. Each row was re-read on this tree (2026-12-12) instead of copied
from the recon, because `engine.py` has grown since that recon was written (`feed`, `wanted`, `source_preview`, the
`phase_of` reading). The gate is `tests/contracts/test_preview_boundary.py`'s gate 9, and each row's subject is a symbol
the gate checks - a rename or a deletion makes the row stale, not green.

<!-- wave-w4c3-owned -->
| item | the fact | where it lives today | why it stays page-owned | what would have to change for it to move |
|---|---|---|---|---|
| `B.9` | the tab hand-back, and the moment the restored painter is seeked to | `src/preview/queue_pane.py:173` `leave` (pause, remember the item's position, announce `TabChanged`, stop the queue decoder, repaint); `src/preview/queue_pane.py:220` `repaint_render_owner` (tail `:236-250`, finished-file decoder `:251-258`, released playback `:259-267`, display feed `:268-274`) | the engine names the source to restore (`EngineState.covered`, rule 4 at `src/preview/engine.py:987-1001`) but names **no moment**: its own comment says the leaving ask's `state.moment` is the covered painter's content time, a different file's clock, so it "would be a guess the engine cannot check". The actual position is the render's `_preview_playhead`, a page fact, and the restored painter is chosen among four page-owned owners (tail, decoder, released file, feed). Admission has already been decided - the engine holds the pane and names the painter - so this is a seek on the page's own transport, not a paint permission. | the engine would need the render's own position as a fact with one identity (the way B.10 gave `TabChanged.position` the queue item's own number), and the four hand-back branches would have to collapse to one seek the engine can name. Until then a `handback_moment` field/event would encode a guess, which is what the gate refuses. |
| `B.12` | zoom / view mode | `src/preview/controller.py:241` `_on_set_mode`, `:257-263` zoom in/out, `:266` zoom fit, `:283` 1:1; `src/preview/state.py:84-87` `mode` / `zoom_fit` / `zoom`; the page reads the pane's own values at `src/ui/tabs/ProcessTab.py:4858` and `:4861` | a view fact: `phase_of` reads `pictured`, `playing`, `growing`, `produced`, `duration`, `reach`, `playhead`, `fps` (`src/preview/engine.py:296-315`) and the pane's `set_source` guard compares moment and generation (`src/preview/widgets/video_preview.py:725`), never zoom or mode. The controller stores the answer for the widgets and the surface port applies it to the pane. | admission or the engine's phase would have to depend on the view mode/zoom (for example a mode that changes which pixels answer a press), or the compare's picture selection would have to become the engine's decision instead of the pane's. Until then the fact is a display setting with one writer (`PreviewController`) and one storage (`PreviewState`). |
| `B.13` | keyboard transport (Space, arrows, `.`, compare digits) gated by the phase | the keys are built in `src/preview/controls.py:744` `_build_shortcuts` and emitted through `:1062` `_emit_verb` -> `commandRequested`; wired at `src/ui/tabs/ProcessTab.py:4490`; `PreviewController.dispatch` gates at `src/preview/controller.py:148-158`; the stored phase is written at `:134` from `_resolve_phase(phase)`, and the page passes `phase=self._engine_phase()` at `src/ui/tabs/ProcessTab.py:4922`; the no-push fallback `_derived_phase` applies `engine.phase_of` at `src/preview/controller.py:364` | the widget-to-command map is page-owned INPUT (Qt chords, focus, the bar's shortcuts), but its gate is the phase. Since W4c1 the phase is `engine.phase_of`'s answer, so `dispatch` reads the stored answer (`state.phase`) and must not derive its own; a local derivation is the second rule W4c1 removed, even though `_derived_phase` still exists for command re-emits and a no-engine page. | the engine would have to own the key map or dispatch itself (it knows nothing about widgets), or the page would have to stop passing `_engine_phase()` and re-derive locally. The gate below catches the second case because that is the silent migration: `dispatch` would still compile, but the phase would no longer be the engine's. |
| `B.14` | the compare mode switch and the compare hold | `src/preview/controller.py:241` `_on_set_mode` (forces the hold off when `single`, `:252-254`), `:297` compare down, `:309` compare up; `src/preview/state.py:87` `compare`; `src/preview/compare.py:67` `CompareController`; the source half is `src/preview/use_cases/present.py:34` `sync_compare_source` and `:234` `paint_publication_pair`; the page's surface port clears it at `src/ui/tabs/ProcessTab.py:352-372` | the compare's SOURCE half is the pane's own `set_source` snapshot for the moment the pane itself shows; the sink publishes the RESULT half and has no source API. No engine field or event carries the mode or the hold: `Source` names who may paint the result, and the pair writer's source/result policy lives on the pane (`compare.py`/`present.py`). The controller's switch is a view command; the hold is a decode/pair decision the pane already owns. | the engine would have to model the two halves and carry the source snapshot's identity (so an admission could accept or refuse a source half), or the sink would have to become the source-half painter. Either is a new admission design, not a rename; until then the named allowance below is the whole source-half surface. |

### The gate

`tests/contracts/test_preview_boundary.py` gate 9 holds four checks, each with a red probe:

* **The engine's vocabulary.** `_engine_foreign_problems` parses every dataclass in `src/preview/engine.py` and fails a
  class or field name carrying `zoom`, a view mode (`mode`/`*_mode`), `compare`, or a hand-back moment (a hand-back verb
  plus `moment`/`seek`/`target`/`position`/`time`). `moment` and `covered` are still legal on their own; the red probe
  adds `zoom`, `mode`, `CompareHeld` and `QueueLeaveMoment` and every one is caught.
* **`dispatch`'s phase.** `_phase_chain_problems` fails a `dispatch` that calls `_derived_phase`/`phase_of`, fails a
  gate that does not read `state.phase`, and separately pins that the page's state push still passes
  `phase=self._engine_phase()`, `observe` stores `_resolve_phase(phase)`, `_resolve_phase` prefers the caller's
  (engine) phase, `_derived_phase` calls `engine.phase_of`, and the controller imports it. The red probes are a
  `dispatch` that calls `_derived_phase()` - W4c1 left that function as the same `phase_of`, so a grep for the engine
  function would have passed it - and a page that passes `phase=None`.
* **The compare's source half.** `_source_half_problems` names the modules allowed to spell the pane's `set_source`
  (`ALLOWED_SOURCE_HALF_EDGES`: `present`, `transport`'s capability check, and the page's surface-port clear) and fails
  any other module that spells it. `PreviewSink` is asserted to spell it not at all. The red probe puts a `set_source`
  in `src/preview/sink` and a stale allowance with no spelling.
* **The record's rot.** `_record_problems` checks every cited subject symbol (`QueuePaneController.leave`,
  `PreviewController.dispatch`, `sync_compare_source`, the `PreviewState` fields, `engine.phase_of`, ...). The red probe
  deletes the hand-back and the row for `B.9` fails naming `leave` and `repaint_render_owner`. The marker itself is
  pinned exactly once, and the marked section must still carry all four rows and the four column headings.

**Acceptance.** `tests/contracts`: **44 passed** (all green, including the nine new gate rows). Full suite: **3348
passed / 66 skipped / 1 xfailed**, exit 0 - nine tests over the brief's 3340 / 65 / 1 baseline, with the environment's
one-skip delta W4b/W4c1/W4c2 recorded (a source checkout skips one more than the isolated journal run). The journaled
`test_preview_ui_image` flake passed in this run and was not "fixed".

## Previewer wave W5a: the transition table becomes a cover

The recon's verdict (`pin-surface.md` §E) was that `tests/preview/test_preview_engine.py` is "a table of representative
rows and two invariants", not a transition cover, and that a single-decision adoption needs the missing rows before the
engine becomes the only reader. This wave turns the sample into a cover: the measurement below is its spec, the rows it
names are the work, and a tracer gate keeps the two in step.

<!-- wave-w5a-cover -->
### The measurement: which row reaches which branch

Method, on this tree (`7c03b8f5`), before any row was added. Two stdlib passes, no plugin:

1. an AST walk over `src/preview/engine.py` lists every branch ENTRY line of every module-level rule function - the
   first line of each `if` body and of each `else` body, with `elif` counted as the `else` of the `if` above it;
2. the table's rows were run through `step()` under `sys.settrace`, recording the engine's executed lines per row.

`step()` is in scope as the dispatch registry: its 18 arms are one event each, so the map also answers "which event has
no row at all". `phase_of` (rule 9) and the state readers (`reachable`, `pictured`, `phase`) are out of the row cover by
construction - no event reaches them from `step` - and are named in the gate's `NOT_A_TRANSITION` set with the tests
that do pin them (`tests/preview/test_preview_phase.py`). The functions in scope and their branch entries:

| function | branch entries (engine line) -> the rows that reach them (row numbers below) |
|---|---|
| `step` | `659` FrameArrived -> 1-7; `661` FrameShown -> none; `663` Press -> 8,9,10; `665` OwnerNamed -> 15; `667` PauseToggled -> 11,12,13; `669` TabChanged -> 16,17,18,20,21,22,23; `671` JobStarted -> 29,30,34,35,36,37,38; `673` JobFinished -> 24,25,26; `675` Cleared -> 19,27,28; `677` SerialMinted -> 14,39,40; `679` SourceOpened -> 41; `681` SourcePreview -> none; `683` LoanAsked -> none; `685` LoanClosed -> none; `687` TailChanged -> 31,32,33; `689` Wanted -> none; `691` DisplayAttached -> none; `693` Progressed -> none |
| `_frame_arrived` | `701` refusal -> 2,3,4,5,6 |
| `_frame_shown` | `714` no picture -> none; `717` same moment -> none |
| `_frame_admitted` | `725` empty queue field -> none; `727` passport -> 2,3,4,5; `729` playing -> 1; `732` open frame -> none; `738` decoder -> 7; `740` other owner's loan -> 6; `744` unnamed display answer -> none; `745` -> none; `749` named display answer -> none |
| `_tolerance` | `766` the pane's number -> none |
| `_not_passed` | `773` nothing on screen -> none; `776` previous epoch -> none |
| `_loan_asked` | `788` nobody's ask -> none |
| `_loan_closed` | `800` another owner's / no loan -> none |
| `_serial_minted` | `809` a non-raising mint -> 40 |
| `_source_preview` | `826` the same answer twice -> none |
| `_tail_changed` | `835` queue-owned: an available tail -> none; `836` -> none; `837` -> none; `840` -> none; `843` already the tail -> 31; `844` -> none; `849` never named -> 33 |
| `_display_attached` | `868` an unchanged fact -> none; `872` a block names the pane -> none; `875` -> none; `877` -> none; `878` -> none; `879` -> none |
| `_wanted` | `893` an unchanged byte -> none |
| `_progressed` | `914` an unchanged reading -> none |
| `_pressed` | `921` a refused press -> 10; `929` a held press is the ask -> 8 |
| `_owner_named` | `952` the table's NONE over a block that paints -> none; `954` the same painter -> none |
| `_pause_toggled` | `967` no change -> 13 |
| `_tab_changed` | `974` entering -> 16,17,18; `984` entering a playing pane -> 17; `999` leaving a playing pane -> none |
| `_job_started` | `1015` preview shape -> 29,30,36,37; `1016` export, no preview -> 34,35,38; `1017` -> 34,38; `1019` -> 35; `1030` the queue owns at the start -> none; `1034` -> none; `1039` the queue still owns -> 38; `1043` -> none; `1049` -> 29,34,37; `1051` -> 37 |
| `_job_finished` | `1060` no result -> 25,26; `1063` the queue owns the pane -> none; `1067` -> none; `1073` -> 24; `1075` -> 24 |
| `_pane_cleared` | `1094` a byte that was on -> none; `1100` the empty field keeps its name -> 19 |

The rows the map cites, by index (the table's own order): 1 minted serial admitted, 2 old serial, 3 newer serial,
4 another source, 5 a source that may not paint, 6 a held FEED stream, 7 the answered loan, 8 a served press, 9 a
served press while playing, 10 a refused press, 11 a pause, 12 a resume, 13 an idle pause, 14 the page's mint,
15 the field filling, 16 the queue tab enters, 17 a playing pane enters, 18 an empty field enters, 19 a clear on an
empty field, 20 leaving an empty field, 21 leaving to FILE, 22 leaving to FEED, 23 leaving to NONE, 24 a completed
finish, 25 an incomplete finish, 26 an unreadable finish, 27 a clear with an ask, 28 a clear while playing, 29 a
preview start with a block, 30 a preview start with none, 31 the tail names itself, 32 a failed tail falls back,
33 a failed tail that was never named, 34 an export start with a block, 35 an export start with none, 36 a start with
nothing rendering, 37 a start keeps the picture, 38 a start under the queue tab, 39 the page's mint, 40 a late older
mint, 41 an opened source earns one frame.

**Measured: 84 branch entries in 24 functions (19 rule functions, the `step` dispatch, and the three `EngineState`
readers), and 49 have no row.** The table's 41 rows (the recon counted 27 on `686588e7`; the table grew by 14 rows in
W4a-W4c3) pin 35 entries in 11 functions. The uncovered set is the wave's work list; the gate at the end of this wave fails if a later
branch joins it.

| rule function | branch entries the 41 rows do NOT reach |
|---|---|
| `phase_of`, `reachable`, `pictured` | a reading, not a transition (7 branches) - named in the gate's exclusion with the tests that pin them; `phase` only derives `phase_of` and has no branch |
| `step` | FrameShown, SourcePreview, LoanAsked, LoanClosed, Wanted, DisplayAttached, Progressed: the event has no row |
| `_frame_shown`, `_tolerance`, `_not_passed`, `_loan_asked`, `_loan_closed`, `_source_preview`, `_wanted`, `_progressed`, `_owner_named` | every branch - the function is reached by `EVERY_EVENT` or a unit test, never by a table row |

### The recon's eleven, re-verified on this tree

Every line reference in `pin-surface.md` §E is pre-wave (the recon tree was `686588e7`). Re-derived here against
`src/preview/engine.py` at `7c03b8f5`:

| recon item | today | verdict |
|---|---|---|
| `_job_finished` while `state.source is Source.QUEUE` | `1061-1068`, a real branch | **missing** - row added |
| `_tab_changed` leaving with `covered == Source.TAIL` | `994` (`source = state.covered`), one restore for every value | **missing as a row**; the branch is the same one as FILE/FEED/NONE, the VALUE was never pinned - row added |
| `_frame_admitted` with `loan_pending` and a different `loan_source` | `739-740` | **missing** - row added |
| `_loan_asked` with `source is Source.NONE` | `787-788` | **missing** - row added |
| `_pressed` carrying `event.seek` into `loan_seek` | `929-931` | **missing** - row added |
| `_owner_named` when `source` is not QUEUE | `946` (the `else state.queue_empty`) | **missing** - row added |
| `_job_started` with `preview=True, display_attached=False` | `1014-1015`, and a row already at the table's row 30 | **gone** - pinned since the recon (`source=NONE`, `feed=False`) |
| `_job_started` with `queue_owns=True` while `state.source is QUEUE` | `1028-1036` (the `queue_owns` arm runs before the `source is QUEUE` arm at `1037`) | **missing** - row added (the queue-owns pin starts from a fresh engine) |
| `SourceOpened(Source.QUEUE)` with its `open_frame` asserted | `813-815` | **missing** - only `EVERY_EVENT` names it, and that sweep asserts no field - row added |
| `_serial_minted` with an EQUAL serial | `808-809` (`serial <= state.serial`) | **missing** - only "older" is a row - row added |
| `_pause_toggled` on an empty queue field, and with an outstanding loan on a different source | `958-968` | **missing** - rows added |

Two of the recon's line references no longer name a branch at all: the `_job_started` preview shape moved from "TAIL
regardless of the block" (the recon's words) to `FEED`/`NONE` by the block's own permission (W4a), and the
`_job_finished` queue branch is now also the `completed` gate (W4a). Both were re-read, not carried over.

### The outcome: 85 rows, 77 of 84 branch entries, and the gate that keeps it

Forty-four rows were added, in five groups: admission (10), the ask/close/mint/open (10), the tab/owner/hold (7), the
start/finish/tail under the queue tab (10), the late block/byte/phase tick/clear (7). The table is now **85 rows**, and
they reach **77 of the engine's 84 branch entries**. The seven that remain are the readings' (`phase_of`'s four,
`EngineState.reachable`'s two, `EngineState.pictured`'s one), and they are exempt by name, not by silence: `NOT_A_TRANSITION` in `tests/contracts/test_preview_boundary.py` carries a reason for each
(`phase_of`, `EngineState.reachable`, `EngineState.pictured`), points at the tests that pin them
(`tests/preview/test_preview_phase.py`, `tests/preview/test_preview_w4c2_facts.py`), and fails if an entry names no
function or a function with no branch.

**No row exposed a defect.** Every one of the 44 added rows passes against `7c03b8f5`'s behaviour, so each is a pin, not
a fix: `src/preview/engine.py` is unchanged by this wave. The one value a row had to move is its own: the held-FEED
"answer" row carries the pane's half frame on the `FrameArrived` (`half_frame=0.02`) instead of on the state, because
the EVENT's number is the one `_tolerance` reads when it is supplied (W4b), and a row that put it only on the state
would have left `_tolerance`'s first branch unpinned.

### The gate

`tests/contracts/test_preview_boundary.py::test_every_branch_of_the_engine_rules_is_reached_by_a_table_row` is the
tenth gate beside the boundary's nine. It has two stdlib halves and no plugin:

* `_engine_functions`/`_branch_entries` parse `engine.py` and name every function (module-level and method) and every
  branch ENTRY - the first line of each `if` body and of each `else` body, `elif` counted as the `else` of the `if`
  above it;
* `_table_reached_lines` runs the table's rows under `sys.settrace` and records the engine's executed lines.

`_cover_problems` is their difference, as a pure function so the red probe is a probe of the gate itself. The red
proof, measured on this tree by inserting one unreachable branch into `_serial_minted` (`if serial < 0: return state,
()`), was exactly:

```
engine.py:810: _serial_minted - the body of `if` at 808 is reached by no table row: return state, ()
```

and deleting the probe made the gate green again. The gate also fails a stale exemption (`_exemption_problems`), and
`test_the_engine_cover_gate_can_be_shown_red` pins both directions on synthetic source, so the gate cannot degrade into
a no-op without a red test.

## Previewer wave W5c: the pins that pass when their subject is deleted

The recon's pin surface (`pin-surface.md` §B, §F) splits the previewer's 567 test functions into behaviour (430),
invariant (137) and **37 functions (6.5 %) that make at least one assertion a behaviour-preserving refactor may
legitimately invalidate**. This wave is the work on those 37, measured on the W5b merge tip (`b1b1613f`). The file-level
split that works (`contracts`, `state_matrix`, `sink`, `owner`, `session`, `facts`) is kept; the 37 are dispositioned
one row per function.

The test rule for membership is the recon's: *would a behaviour-preserving refactor legitimately invalidate this
assertion?* A row whose answer is "no" is not in the table. Rows 1-30 are the recon's 30 worst, re-measured here (their
line numbers moved with W4a-W5b, so the function name is the key). Rows 31-37 are the same kind found by the same rule
(three table gates and four source-text/AST pins that the recon counted as "same kind, also counted" but did not put in
its table).

<!-- wave-w5c-pins -->
**Verdicts: 28 rewrite, 7 delete, 2 replace.**

| # | test (current line) | the implementation-shaped assertion | what it really pins | verdict |
|---|---|---|---|---|
| 1 | `test_preview_host.py:116` `test_the_transport_hold_is_recorded_by_its_one_write_site` | a regex `_preview_paused\s*=` finds exactly ONE hit in `src/` | one writer for the transport hold; blind to `setattr`, `self.__dict__[...]` and `_set_host(...)` spellings | replace |
| 2 | `test_preview_host.py:214` `test_the_page_pause_handler_lands_on_the_hold` | the page calls the host with exactly `[True, False]` | the transport moved once, and to the requested value | rewrite |
| 3 | `test_preview_host.py:235` `test_the_hidden_pause_button_is_gone_from_the_page_tree_and_its_glue` | `previewPauseButton` is absent from a dataclass and from four files' source text | the bar is the only transport | delete |
| 4 | `test_preview_owner.py:539` `test_the_page_answers_the_backend_and_the_reach_from_one_decision` | `owner_of` is called EXACTLY once per snapshot | one decision read per snapshot, not its call count | rewrite |
| 5 | `test_preview_owner.py:619` `test_no_gate_method_survives_in_the_page` | the eight deleted gate NAMES are absent from `ProcessTab`'s class body (AST) | the page has no second gate; a renamed wrapper with the old body passes | delete |
| 6 | `test_preview_owner.py:681` `test_a_painted_frame_is_closed_by_the_session_and_not_by_the_page` | the page's landing call order is exactly `["session"]` | the session is the only closer of a painted frame | rewrite |
| 7 | `test_preview_controls.py:348` `test_one_state_signal_per_change` | exactly one `stateChanged` per change | a coalesced emit is still one repaint | rewrite |
| 8 | `test_preview_controls.py:362` `test_action_ids_are_unique` | action ids are unique | two controls cannot share one id (the toolkit's wiring key) | rewrite |
| 9 | `test_preview_controls.py:367` `test_every_command_is_covered` | every `PreviewCommand` is in the catalog by set equality | every verb is reachable by SOME route | rewrite |
| 10 | `test_preview_controls.py:387` `test_the_bars_are_split_by_function` | the bars are split by exact id SETS | transport verbs on the bottom bar, view verbs on the top | rewrite |
| 11 | `test_preview_controls.py:1227` `test_no_transport_control_is_a_ghost` | no control is the toolkit's `ghost` variant | every transport control is a filled member of its plate | rewrite |
| 12 | `test_preview_controls.py:1472` `test_installing_the_controls_retires_the_old_strip_and_leaves_one_transport` | no `previewPauseButton`, no `_strip_visible`, no `seekRequested` in the tree | the bar is the only transport; the pane paints no strip | delete |
| 13 | `test_preview_controls.py:1824` `test_the_page_feeds_the_dump_the_state_it_paints` | the dump's `owner` dict has exactly six keys | the dump carries the pane's own answer | rewrite |
| 14 | `test_preview_controls.py:1865` `test_the_widget_state_scrub_block_keeps_its_keys_and_types` | the scrub report's keys and value types by exact equality | the scrubber's diagnosis is readable and typed | rewrite |
| 15 | `test_preview_engine.py:974` `test_the_engine_imports_without_qt` | `engine.py` imports only `__future__`, `dataclasses`, `enum` (AST) | the decision is readable with no window | rewrite |
| 16 | `test_preview_engine.py:987` `test_every_effect_has_its_own_kind_string` | the five sample effects have unique `kind` strings | the log reads each effect off its `kind` | rewrite |
| 17 | `test_preview_engine.py:995` `test_the_state_and_the_effects_are_frozen` | `EngineState` and the effects are frozen dataclasses | `step` is a function: nobody edits the state in place | rewrite |
| 18 | `test_preview_facts.py:442` `test_the_facts_module_imports_without_qt` | subprocess import with a PySide6 blocker | the numbers module is importable with no Qt | rewrite |
| 19 | `test_preview_session.py:280` `test_the_session_module_imports_without_qt` | the word `QtCore`/`QtWidgets` is absent from the source text | the press session imports on an interpreter without PySide6 | rewrite |
| 20 | `test_preview_yuv.py:338` `test_the_pane_accepts_the_hosts_documented_call` | `inspect.signature` names are exactly the seven | the pane accepts the documented call shapes (additively) | rewrite |
| 21 | `test_pair_writer.py:481` `test_the_renderers_ingestion_has_one_writer_at_runtime` | a source scan finds no `set_frame`/`set_original` call outside `pair.py` | one code path feeds the renderer | rewrite |
| 22 | `test_pair_writer.py:581` `test_no_call_site_forces_a_paint` | a source scan finds no `.paint(force=True)` | a hand-over is the identity's invariant, not a per-call promise | delete |
| 23 | `test_pair_commit_counter.py:85` `test_the_pair_commit_is_recorded_by_its_one_write_site` | a source scan finds one `_pair.offer_result(`/`offer_source(` caller | the pane is the pair writer's one caller | replace |
| 24 | `test_playback_strip.py:77` `test_the_toolkit_playhead_constant_is_read_not_copied` | `getsource` names `HANDLE_SIZE` | the handle size is the toolkit's, not a copy | rewrite |
| 25 | `test_playback_strip.py:106` `test_the_strip_path_has_no_literal_four_float_colour` | a source scan finds no four-float colour tuple in the strip path | the strip's colours come from theme tokens | delete |
| 26 | `test_preview_inputs.py:104` `test_inputs_of_reads_each_page_field_exactly_once` | a call COUNT on a test double: each page field is read once | a field cannot change between two reads in one frame | rewrite |
| 27 | `test_preview_inputs.py:114` `test_only_panning_has_a_default` | the dataclass' declared defaults are exactly `{panning: False}` | a page that never heard of the gesture answers "not panning" explicitly | rewrite |
| 28 | `test_preview_state_tick.py:147` `test_the_tick_body_runs_on_the_gui_thread` | the tick body runs on the GUI thread (mechanism) | widget writes from the tick land on the GUI thread | rewrite |
| 29 | `test_preview_stop_clears_pane.py:374` `test_n_status_rows_one_second_apart_are_all_kept` | three status rows one second apart are all kept | the status history is written, not replaced | rewrite |
| 30 | `test_preview_view_switch.py:120` `test_the_pane_paints_no_fit_or_one_to_one_notice` | `getsource` finds no `previewZoomBadge`/`_zoom_badge` | no scale plate is painted | rewrite |
| 31 | `test_preview_phase.py:81` `test_every_cited_read_site_still_carries_its_line` | the W4c1 table's `read today` cells are live `file:line` citations | a fact's read site is still where the table says | rewrite |
| 32 | `test_preview_baselines.py:179` `test_every_cited_write_site_is_a_real_one_and_no_other_exists` | the W4b table's `written at` cells are the complete file:line write-site list | one owner per moment baseline | rewrite |
| 33 | `test_preview_baselines.py:203` `test_no_fourth_moment_field_is_born` | a moment/playhead field in `__init__` must be in the table (AST) | no second moment baseline is born | rewrite |
| 34 | `test_pause_answers_requests.py:93` `test_the_loop_serves_a_seek_and_a_box_BEFORE_it_tests_the_pause` | the loop's `ast` line order puts the calls before the pause test | a paused render still answers the pane's press and box | delete |
| 35 | `test_preview_state_tick.py:194` `test_the_tick_is_owned_by_the_update_thread_and_stops_with_it` | the tick is owned by `UpdateGUIThread` and its 100 ms constant | the page's clock keeps the measured period and stops with it | rewrite |
| 36 | `test_preview_stop_clears_pane.py:392` `test_the_status_window_is_bounded` | the window keeps exactly `LOG_STATUS_ROWS_KEPT` rows | a long run cannot grow the model without bound | rewrite |
| 37 | `test_seek_ceiling.py:156` `test_the_deleted_push_has_no_receiver_left` | `_apply_seek_ceiling` and `set_seek_ceiling` are absent | one reach authority, and it is the pure function's | delete |

Rows 3, 5, 12 and 37 are the recon's own delete list (§F.3): each is a source-text pin whose subject is a NAME, so
it goes GREEN when the thing it guards is deleted. Rows 22, 25 and 34 are the review-note deletions: their subject is
a SOURCE SHAPE (a `force=True` call site, a literal colour tuple, the loop's line order) that no behaviour test can
express without re-implementing the source, and the behaviour each stood for is pinned elsewhere (`a_half_flip`
re-hands the texture, the strip-token test resolves every colour through the theme, and the paused answer is a
functional path of the render loop with no seam in the fast suite). Each deletion in W5c carries its demonstration in
`DONE.md` (delete the guarded name, the test still passes, so it was not a guard). Rows 1 and 23 are §F.4's "two single-writer greps"
(the transport hold's source regex and the pair writer's one-caller scan): both become one runtime write-registry over
the decision objects' one write site, with the AST gates kept only as that registry's red-proof.

Of the 28 rewrites, **13 changed the body** (rows 2, 4, 6, 13, 14, 15, 16, 19, 20, 21, 24, 27, 30) and each was
shown red on a mutation of the behaviour it now asserts. **15 were re-read and kept** (rows 7-11, 17, 18, 26, 28, 29,
31-33, 35, 36): their assertion already states the outcome or the seam - a signal contract, a frozen state, a call
count that is the only way to prove one read, a measurement gate - and rewriting them would only move the same words.
The 2 replaces are rows 1 and 23: the transport hold and the pair commit now read the decision objects' write
registry, and the pane's picture-fact row (the second half of the pair grep) moved with them.

Rows 31-33 are three TABLE gates (`test_preview_phase.py` and `test_preview_baselines.py`) the recon did not put in its
30 but which meet the same rule: they compare `REPORT.md`'s W4 tables against source-line counts and file:line lists, so
any legitimate refactor that moves a write or read site turns them red for a reason that is not a behaviour. Row 33 is
the same rule in the other direction (a NEW moment field must edit the table to pass). Row 34-36 are the three the recon
listed as "same kind, also counted" without a table row.

