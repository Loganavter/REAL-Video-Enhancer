# Recon 7 — the coverage audit: what the six recons did not look at

RESEARCH ONLY. Tree: `/home/jorj/.cache/opencode/clones/rv-arch-coverage/REAL-Video-Enhancer`,
`686588e7` (HEAD). Static reading only: no test, app or probe was run. Every claim is a
`file:line` in this tree; a statement the six recons made but this audit could not re-derive is
marked **not re-derived**.

## Method, and what "covered" means

The six recon artifacts are **not on HEAD** (`docs/` does not exist at the repo root). They are
commits `d5717bc8` (four reports) and `e5c669a2` (two) on branch `fix/win-port-2026-12-11`, under
`docs/dev/recon/previewer-decision-2026-12-11/`; read with `git show <sha>:<path>`. Each report's
own header names `686588e7` as its tree, which is this HEAD, and its numbers re-derive here
(`src/preview` is 42 files / 18 925 lines, `ProcessTab.py` 5 966, `DisplayStager.py` 264,
`DisplayChannel.py` 634 — `wc -l`). Filenames below are R1–R6:

| id | artifact | subject | its own scope/limits |
|---|---|---|---|
| R1 | `decision-surface.md` | the decision surface | 57 decision sites, 14 duplicates, 16 fallbacks; **"Not audited: `src/preview/controls.py`, `timeline.py`, `compare.py`'s drawing, `session.py` internals, the backend render loop beyond that gate"** (§Scope) |
| R2 | `producer-surface.md` | the producers | five producers + fallback; every `file:line`; static only |
| R3 | `engine.md` | the engine | `engine.py` + eight named modules; two stale plan premises corrected |
| R4 | `pin-surface.md` | the pins | 48 preview test files / 567 functions; 37 implementation pins; five unpinned fixes |
| R5 | `components.md` | the component inventory | all modules, import graph, 10 fields' writers/readers, the page's share |
| R6 | `boundary.md` | the process/thread boundary | processes, five shared blocks, thread crossings, transport |

Two claims in the artifacts were checked against the tree and are stale, which is why coverage below is
re-derived rather than quoted:

* `engine.py:82` says "nothing imports this module yet"; `host.py:172-190` imports/uses it and
  `ProcessTab.py:1981-1995` routes through it (R1 A13 and R3 both correct this).
* `git log -- src/preview` sees only the three package-move commits (`a086ae27`, `a94fea41`,
  `8a124e8f`), so the history below is read on the pre-move paths too (`src/ui/preview/`,
  `src/ui/video/`, `src/ui/ProcessTab.py`), as R4's method note says.

Labels used in A: **covered** = a recon maps that group's decision/state/contract; **partly** = the
group is inventoried, or one slice of it is mapped, but a decision surface remains unmapped;
**not covered** = no recon maps it. "State owned" is read off the code, not off R5.

---

## A. Subsystem list

Grouped by responsibility, not by directory. All 42 `src/preview` modules are placed once
(`find src/preview -name '*.py'` = 42). R1..R6 are the six recon artifacts above.

| # | group | modules (lines) | state owned (writer) | contract | historical failure (fix commit) | covered? |
|---|---|---|---|---|---|---|
| G1 | **Admission policy (pure)** | `state.py` 186, `engine.py` 644, `facts.py` 111, `inputs.py` 131, `owner.py` 173, `shadow.py` 263, `frame.py` 34 | none in the pure modules (frozen dataclasses / state passed in, `state.py:68-186`, `engine.py:130-168`); `shadow` owns the engine copy + mismatch log (`shadow.py:117-263`) | one snapshot `PreviewInputs` → `owner_of` (`owner.py:42-173`); one `step(state,event)` (`engine.py:360-644`); `FrameRef(source,serial,seq,pts,index,path_key)` (`frame.py:19-34`) | a queue field filling after its tab was entered was not told to the engine (`86f2981e`); "an owner change without a tab switch is an engine event" (`71541819`); no autoplay (`27b0a15d`) | **covered** (R1 A1-A13, R3, R4 E) |
| G2 | **Pane presenter** | `sink.py` 297, `host.py` 198, `pair.py` 476, `source_register.py` 267 | sink: `_current_source`, `_generation`, drop counters, poster cache/path/failed, `_cleared` (`sink.py:75-206,239-297`); host: the hold, sink, shadow (`host.py:83-198`); pair: committed/pending halves, flash, hold clock, `_lone_result`, `_cleared` (`pair.py:107-476`); register: capacity/held/generation/anchor/refusal/trace (`source_register.py:54-90`) | producers hand `FrameRef` to one sink (`sink.py:179-206`); `paint()` is the one pair decision and commits at `pair.py:264,450-458`; the register answers one moment, never nearest (`source_register.py:54-90`) | an explicit clear beats an in-flight poster (`3f38dc23`); "a clear drops the painter" (`ebb47cb3`); LMB flash re-hands its texture (`287ba6e6`) | **covered** (R1 A14-A20/A55-A57, R2, R5) |
| G3 | **Display transport (shared block)** | `transport/channel.py` 603, `transport/feed.py` 323, `display_bridge.py` 501, `transport/frame_names.py` 65 | channel reader: last seq/want/attached; feed: newest/shown/drop/want byte; bridge: 12 fields incl. `_display_seek_pending`, `_seek_generation`, six loan facts (`display_bridge.py:85-101`); names sidecar writer | 27-byte header + two slots, seq-after-payload (`channel.py:34-59,258-264,521-581`); newest-wins feed; one loan at a time (`display_bridge.py:363-500`) | a paused render still answers the pane's seek and box (`adaa85dd`); one accepted seq, an explicit latest_seq (`392c4bb4`); a tail frame is a MOMENT, frame 0 included (`b088b39f`) | **covered** (R6 A-C, R2 A/B/D, R5) |
| G4 | **File/tail decode** | `transport/tail.py` 1074, `transport/decode.py` 774, `transport/fast_seek.py` 62, `transport/frames.py` 590, `transport/clock.py` 88, `file_bridge.py` 411 (7 incl. `transport/__init__.py` 41) | tail reader/thread: path, size, demuxer, edge, backlog, pause, pending seek, present anchor, late stats (`tail.py:88-1074`); decoder: container/stream/iter, pts, held, pending seek, buffers (`decode.py:101-774`); followers: decoder/path/duration/follow clock (`file_bridge.py:38-411`) | tail paces at media rate in its own thread (`tail.py:839-874`); `.srcpts` names override container PTS (`decode.py:506-518`); the follower owns the decoder, the page owns the path | the loop stops adding an idle interval (`63fa023b`); drop tolerance is 4 frame intervals (`2ea44a75`); a late run catches up (`a9923365`); playback is 1x and stops at the produced edge (`3804dc6d`) | **covered** (R2 A/B, R6 C-D, R4 D) |
| G5 | **Compare / supply ladder** | `compare.py` 621, `use_cases/present.py` 371, `use_cases/supply.py` 446, `use_cases/modes.py` 79, `use_cases/__init__.py` 17 | 11 fields: register, source decoder+path+thread+relay, ask watch/at/generation, fill stats, one-ask-in-flight/tries/gave-up/last, `_press`, seek facts, `_source_open_failure`, `_ask_failure_seen` (`compare.py:75-111`) | both producers OFFER to one register, `sync()` is the only hand-over (`compare.py:163-182`); `source_fill` chooses target/span from strict/covered × moving/paused × before/after (`supply.py:149-305`) | the sbs switch asks its own moment and the fill gets its own budget (`93a095a5`); an ask is answered at its moment, not the walk's first (`8a5d8453`); budget scoped to generation (`c931cf49`); supply stands down for a queue input with no result (`3f4619ee`) | **partly** — R1 A55-A58 maps present/pair/supply as sites; **R1 excludes `compare.py`'s drawing**, R5 only inventories the 11 fields |
| G6 | **Seek / press session** | `session.py` 474, `transport/press.py` 199, `use_cases/seek.py` 466, `use_cases/transport.py` 403 | session: press ticket, epoch, clamp, duration/reach/frame interval, last painted, refusal, deadline (`session.py:112-474`); press: asked/target/route/produced/edge/generation/outcome (`press.py:82-199`); seek: route only; transport: pause effects | one clamp and one press record (`session.py:278-401`); one terminal path per press (settled/refused/abandoned/superseded, `press.py:82-199`) | no `fix*` commit touches `session.py`/`press.py` directly (11 commits, 0 fix); the press fixes live in the page/seek: a paused render answers the seek (`adaa85dd`), the seek arms the want before the write (`b0667b0b`), a queue press mints (`b88ea869`) | **partly** — R1 A59/A11 + R3 B.9/B.13; **R1 excludes "`session.py` internals"**; `press.py` is unmapped |
| G7 | **Controller / state machine** | `controller.py` 382, `backends.py` 457 | controller: `_state`, `_playing`, `_has_picture`, `_backends`, `_backend`, `_session`, `_last_emitted` (`controller.py:100-140`); one strategy per backend kind (`backends.py:33-457`) | `dispatch` refuses only in IDLE/CLOSED (`controller.py:147-158`); 13 handlers; `observe` raises on an unknown field (`controller.py:117-136`); phase derived at `controller.py:341-354` | 1:1 is the frame's own size (`072ae718`); 1:1 reaches actual size when the source is smaller (`47c38a1d`); 1:1 is one source pixel per device pixel (`c22eac6d`) | **partly** — R5 inventories it, R3 B.2/B.13 names the phase gate; no map of the 13 handlers or the five backend adapters |
| G8 | **Queue pane lifecycle** | `queue_pane.py` 578 | 11 fields: path, input, output, positions, position, duration, decoder, decoder path, owns, released playback, compare-no-result (`queue_pane.py:53-79`) | the controller is the one writer; `inputs()` freezes five facts (`queue_pane.py:84-91`); the pane has one owner — render or queue-item — and every switch hands it over (`queue_pane.py:41-45`) | a stopped pass shows the whole clip in the original, never the partial output (`9786641e`); a cancelled item shows the placeholder and reads no file (`ca6f8d58`); a failed row shows it too (`f07f7f97`); reopening holds the PANE's moment (`4a714766`) | **partly** — R1 A44-A46 maps only admission; R2 B maps producer order; R5 declares "one writer, pass" without a per-field map; the lifecycle (`enter`/`leave`/`take_the_empty_field`/`show_item`/`job_paths`) is unmapped |
| G9 | **Controls / timeline → command** | `controls.py` 1152, `actions.py` 361, `timeline.py` 593 | controls: `_state`, `_buttons`, `_nav_buttons`, `_hidden_top`, `_groups`, `_outline_buttons`, `_group_panels`, `_top_members`, `_group_specs`, `_mask`, `_unprocessed_shown` (`controls.py:430-495`); timeline: thumb authority `_pending_ask`, `_asked`, applied values, drag ticks, recent ring, last paint (`timeline.py:207-240`); actions: module registry of 10 specs (`actions.py:84-143`) | one `commandRequested(command, value)` (`controls.py:428`); `set_state` is one pass (`controls.py:1057-1117`); predicates `visible_for`/`enabled_for`/`checked_for` (`actions.py:350-361`); the thumb has one authority at a time (`timeline.py:282-316`) | 14 fix commits / 50 total: top bar no longer shows before it knows (`e7e85383`); top-right groups start hidden (`c1e97520`); the plates are one ground (`7520229b`); a transition is not a drift (`bf3393ce`); the pane's plate follows the theme (`e57e4533`) | **not covered** — **R1 excludes `controls.py` and `timeline.py` by name**; R5 only inventories; R4 only lists test files/pins |
| G10 | **Render job / backend phases / export hand-over** | `render_job.py` 686, `use_cases/job.py` 142; `backend/src/render_video.py` 2554, `DisplayStager.py` 264, `DisplayChannel.py` 634 | job: process, options, return codes, `_result_generation`, live status, run-card snapshot (`render_job.py:82`); `pane_keeps_its_frame` is a pure rule (`render_job.py:49-61`); stager: box, device/torch, one pinned buffer, one CUDA event, pending metadata (`DisplayStager.py:46-264`); channel: block/seq/wanted/box/seek/status (`DisplayChannel.py:233-607`) | 8 phase codes (`DisplayChannel.py:157-164`); `_write_status` once per frame/phase (`render_video.py:1455-1505`); publish at most one staged frame (`render_video.py:1508-1571`); hand-over order: tail → block → loan (`render_job.py:601-618`) | a stopped pass shows the whole clip (`9786641e`); a paused render answers seek/box (`adaa85dd`); a stop empties the pane (`59762c8d`); a finished queue item is re-shown once its file exists (`8dbfaa16`) | **partly** — R2 B (orderings), R6 A-C (processes/blocks), R1 A12/A42b; the **phase machine** and the `DisplayStager` copy path are unmapped |
| G11 | **Telemetry contract** | `transport/telemetry.py` 613 | module counters/windows: frames, paints, pair total/off/strict/lone/commits/ahead-behind, uploads, bytes, last stats, snapshot window, file handle (`telemetry.py:261-302`) | `key=value` records, quoting/parse round-trip (`telemetry.py:197-236`); levels 0/1/2 (`telemetry.py:82-94`); one `snapshot`/s and one aggregate/s (`telemetry.py:490-607`); 32 MB rotation (`telemetry.py:70,116-142`) | rotate the log inside a session; one poster attempt per path (`2cb15862`) — 1 fix / 19 commits | **partly** — R5 has a one-line inventory ("counters, aggregate window, log file handle"); R4 lists `tests/telemetry/` but no recon maps the record kinds, their 16 consumers or the acceptance statistic |
| G12 | **Widgets / GPU pass** | `widgets/video_preview.py` 2304, `widgets/preview_renderer.py` 1269 | video_preview: 123 fields (picture/planes, zoom/target/fit, pan, mode, split, pair writer, result generation/moment/cadence/gap, source identity, ask reason); renderer: every QRhi resource, dirty flags, textures/SRBs/pipelines/HUD | `set_result`/`set_source` gates (`video_preview.py:319-363,709-770`); per-pass uploads and pipelines (`preview_renderer.py:261-1242`) | the full-resolution box takes the result's size from the output's own name (`ea529e7c`); 1:1 fixes (`072ae718`, `47c38a1d`, `c22eac6d`) | **partly** — R1 A51-A54 maps the result/source gates; R4 lists the tests; R5 inventories; the **GPU pass and the 123 fields beyond the gate** are unmapped |
| G13 | **Page host slice + control surface** | `src/ui/tabs/ProcessTab.py` 5966; `src/ui/capture/capture_server.py`, `src/ui/pages/proc_page.py` (constructor) | ~40 field aliases, `_preview_playhead`, `_preview_zoom(_fit)`, `_pane_moment_known`, `_pane_panning`, `_source_crop*`, `_result_generation` façade | host injection + `getattr`: R5 B.3 measured 182 reads over 87 page attributes and 24 fields written from the package; `capture_server.preview_state_answer` reads `session.dump()` + `owner_of(inputs_of(tab))` (R5 A.4) | a stopped pass shows the whole clip (`9786641e`); the queue field filling told to the engine (`86f2981e`); the output-name box (`ea529e7c`) | **partly** — R5 §D maps 69.6 % of the tab as preview-path groups; R1 maps the routes; `capture_server` is 2 lines in R5, no decision map |
| G14 | **Tests and doubles** | `tests/preview/` 48 files, plus the adjacent preview tests; `_FrameRelay` (`ProcessTab.py:129-165`) | test-only | doubles: `object.__new__(ProcessTab)` (41 uses / 27 files), `SimpleNamespace` field bags (185 lines / 28 files); `_FrameRelay` exists because a plain page is not a `QObject` (`ProcessTab.py:129-137`) | the suite moved to `tests/<type>/` (`59849a47`); two order-dependent tests state the globals they read (`79ca610f`); the stop rule got tests (`9786641e`) | **partly** — R4 §C counts the ~200 fallback-dependent tests and the implementation pins; R5 notes 28/48 files import `ProcessTab`; R6 describes the relay; **no inventory of what each double fakes** |

Count check: G1 7 + G2 4 + G3 4 + G4 7 + G5 5 + G6 4 + G7 2 + G8 1 + G9 3 + G10 2 + G11 1 +
G12 2 + G13 (page, not a `src/preview` module) + G14 (tests) = the 42 package files + the page,
the backend files and the tests. The package-only groups are 42.

### The two surfaces the six recons name but do not map

1. **G9 is the only group with no decision map at all.** R1's scope line excludes `controls.py` and
   `timeline.py` by name; R5 lists their fields without a writer/reader map; R4 lists their test
   files and 12 implementation pins. The group is 2 106 lines — 11.1 % of `src/preview` — and it is
   where every user verb is issued.
2. **G11 is the other.** It is not excluded; it is simply inventoried in one row. Yet it is the file
   a live session is judged by (R1's own "the lines a live session is judged by", PLAN Q1), and it
   has 16 consumer modules (grep `telemetry.` in `src/preview` + `ProcessTab.py`).

---

## B. Blind spots

Only G9 is **not covered** in the strict sense. The other entries below are **partly** covered
groups whose unmapped core is a real blind spot: each gets the three questions a recon would have
to answer before a change could be made safely.

### B1. Controls / actions / timeline: the UI-to-command path (G9) — not covered

The code has **four emitters of the same verb** (button click `controls.py:602`, overflow menu
`controls.py:1052`, catalog shortcut `controls.py:761`, pane shortcut `controls.py:783`) and
**three gates**: the `ActionSpec` predicate (`actions.py:350-361`), the widget's own
`set_state` disable (`controls.py:1057-1117`, e.g. `output_missing` disables play at
`:1108-1112`), and the controller's phase gate (`controller.py:147-158`). The shortcut and the
overflow paths emit `commandRequested` directly and never read `enabled_for` or the
`output_missing` disable. A concrete divergence: with an item whose output is missing, the play
button is disabled at `controls.py:1108-1112` and the timeline is disabled at `timeline.py:266`,
but Space still emits `PLAY_PAUSE` at `controls.py:761`; the controller only refuses IDLE/CLOSED
(`controller.py:155-157`) and does not know `output_missing` (`timeline.py:141-157`).

Three questions:

1. For each of the 10 specs (`actions.py:84-143`), which gate is authoritative when the button,
   the catalog shortcut, the pane shortcut and the overflow disagree — and can the four be made
   to read one predicate?
2. Who owns the composite facts the widgets derive (`output_missing`, `not_ready`,
   `_top_bar_wanted`'s "a member is enabled and not hidden", `_apply_overflow`'s width/priority),
   and are they computed from the same `PreviewState` the controller dispatches on?
3. What is the contract between `PreviewTimeline._pending_ask` (a local, time-bounded thumb
   authority with four termination conditions, `timeline.py:282-316`), `PreviewSession`'s ticket
   (`session.py:328-401`) and `PreviewState.playhead` — which one wins after a release, a refusal
   and a hand-over?

### B2. Queue pane lifecycle (G8) — partly

R1 maps only `_may_paint` (`queue_pane.py:514-519`) and the empty-field refusal; R5 says "one
writer, pass" over the 11 fields. The lifecycle itself — `enter`/`leave` (`:141-179`),
`take_the_empty_field` (`:185`), `on_row_changed` (`:274`), `show_item` (`:304`), `job_paths`
(`:100`), `reopen_at_current` (`:469`) — has no decision map, and six of the 11 fields are not in
`inputs()` (`_queue_pane_positions`, `_queue_pane_position`, `_queue_pane_duration`,
`_queue_pane_decoder_path`, `_queue_pane_released_playback`, `_queue_compare_no_result_for`).

Three questions:

1. Who is the single writer of `_queue_pane_owns` across enter, leave, row change, job finish and
   stop, and which of the 11 fields is read outside `inputs()`?
2. What is the contract for `_queue_pane_positions` and `_queue_pane_released_playback` when the
   job behind the item is replaced — when is a remembered position still valid, and when is it a
   position in a different file?
3. What decision does `job_paths` make for each job state (queued/running/done/cancelled/failed),
   and is the "stopped shows input, done shows output" rule pinned at the position level? (It is
   not: `4a714766` reopened at the wrong position and the only pin asserts that a reopen happened,
   not where — see C2.)

### B3. Session / press (G6) — partly

R1 excludes "`session.py` internals"; `press.py` is not mentioned by any recon. The press's facts
are split across three objects (R5's own finding): the session's ticket, the compare's `_press`,
and the display bridge's `_seek_generation` (`session.py:328-401`, `compare.py:107,602-621`,
`display_bridge.py:95`).

Three questions:

1. What are the exact writers/readers of the session's clamp/epoch/deadline fields versus the
   compare's `_press` and the bridge's `_seek_generation` — and which one is read at the commit?
2. Which terminal path (settled/refused/abandoned/superseded, `press.py:82-199`) can a press take,
   and which of them write a line versus nothing?
3. Does the session's deadline use the same clock as the timeline's `ASK_HOLD_WINDOW_S`
   (`timeline.py:313`, `time.monotonic`) and the bridge's loan re-ask (`display_bridge.py:460-501`)?

### B4. Controller / backends (G7) — partly

R5 inventories the module; R3 names the phase gate. The 13 handlers (`controller.py:240-331`) and
the five adapters (`backends.py:235-457`) have no map, and the controller is the declared only
writer of `PreviewState` (`controller.py:100-140`) while the page also mirrors pane fields every
tick (R5 C).

Three questions:

1. Which of the 13 handlers is reachable in each phase, and does the phase gate
   (`controller.py:155-157`) agree with the catalog's `enabled_when` for every spec?
2. Which backend is selected for each owner (`backend_for`, `backends.py`), and what do its
   `produced()`/`duration()` mean while a file is still growing (`LiveTailBackend`, `:245-291`)?
3. Who is the one writer of `PreviewState` — the controller, or the page's per-tick `observe`
   (`controller.py:117-136`) — and what does the control channel's `preview_state_answer` read?

### B5. Backend job phases and export hand-over (G10) — partly

R2 maps the hand-over order and R6 maps the process/blocks, but the phase machine is only a set of
constants (`DisplayChannel.py:157-164`) and eight write sites (`render_video.py:371,454,497,1791,
1844,2308,2312,2315`). The completion contract is split: `pane_keeps_its_frame` uses exit codes
(`render_job.py:49-61`), while the engine is told `JobFinished(readable=...)` from the output
file's existence/size (`ProcessTab.py:3824-3833`, `render_job.py:597`).

Three questions:

1. Which phase code does each write site produce, and what does the pane do with a phase it does
   not expect (`PHASE_PAUSED` has no write site in `render_video.py`)?
2. What is the completion contract — exit codes, output readability, or both — and where is a
   stopped-but-readable pass decided?
3. When does the first finished-file frame publish relative to `JobFinished` and `end_painters`
   (`render_job.py:583-597,601-618`), and is that order a guard or an assumption?

### B6. Telemetry contract (G11) — partly

R5's row is "counters, aggregate window, log file handle"; the record kinds, the 16 consumer
modules and the acceptance statistic are unmapped. The module itself documents the distinction
that matters (`draw` is a delta at levels 0/1, a paint at level 2, `telemetry.py:8-40`), but no
recon says which fields a report may quote.

Three questions:

1. Who writes each record kind (`event`, `note_frame`, `note_upload`, `note_pair*`, `note_seek`,
   `snapshot`, `maybe_stats`) and which module consumes it — and which are decision-bearing versus
   counters?
2. What is the acceptance statistic for "the pane is healthy" (drops, `pair_off/pair_total`,
   `pair_commits`, `seek_ms`), and which level must a session run at to produce it?
3. What is the cross-process join with the backend log (`wall()` at `telemetry.py:238-245` versus
   monotonic), and which keys are guaranteed present in every record?

### B7. Tests and doubles (G14) — partly

R4 counts ~200 tests that would go red if the engine fallback were deleted and 37 implementation
pins; it does not inventory the doubles themselves. `object.__new__(ProcessTab)` appears 41 times
in 27 files and `SimpleNamespace` field bags 185 times in 28 files.

Three questions:

1. What surface does each double fake, and which real decision does the double bypass (the
   fallback `_decide_frame` returning `None` is the biggest, `ProcessTab.py:1981-1995`)?
2. Which of the ~200 fallback-dependent tests are behaviour pins to rewrite against `step()` and
   which are wiring pins to delete (R4 §C separates them by reason)?
3. Is `_FrameRelay` (`ProcessTab.py:129-165`) production or a test seam, and who else relies on
   its thread hop?

---

## C. Failure classes without a gate

Method: for each fix commit, ask what a current test would assert and search `tests/` and
`harness/tests/` for it. Five are R4 §D's; I re-derived each against this tree and added two
design gaps. (The queue stop/cancel/fail fixes `9786641e`, `ca6f8d58`, `f07f7f97`, `86f2981e` are
**not** in this list: they added or have tests — `tests/queue/test_queue_pane_controller.py`,
`tests/preview/test_preview_stop_clears_pane.py`, `tests/preview/test_preview_engine.py`.)

| # | fix commit | what a gate would assert | does one exist? |
|---|---|---|---|
| C1 | `ea529e7c` — the full-resolution box takes the result's size from the output's own name | `_pane_picture_size()` for a 2880×2160 output named with a model scale must be (2880,2160), not (5760,4320) (`ProcessTab.py:3153,3172`) | **No.** No test names `_size_from_output_name` or `_pane_picture_size` (grep `tests/`, empty). The commit touched only `src/ui/ProcessTab.py`. |
| C2 | `4a714766` — reopening the item's decoder holds the moment the PANE stands on | `reopen_at_current()` with `_queue_pane_position=0.0` and a host playhead of 3.670 must call `show_item(path, 3.670)` (`queue_pane.py:469-490`) | **No position gate.** `tests/seek/test_seek_ceiling.py:348-365` asserts `reopened == [True]` only; the two other call sites stub the method (`test_pause_answers_requests.py:188`, `test_parked_moment_production.py:85`). |
| C3 | `63fa023b` — the loop stops adding an idle interval on top of the pacing | a presenting poll must go straight back to reading; only an idle/held poll sleeps (`tail.py:1058-1068`) | **No.** `tests/video/test_tail_pacing_thread.py:87-98` pins *which thread* runs `_present`, not the sleep rule; no test names the idle interval. |
| C4 | `2ea44a75` — the drop tolerance is 4 frame intervals, not 1.5 | either `LATE_TOLERANCE_FRAMES == 4.0` (`tail.py:711`) or a lateness between 1.5 and 4 frame intervals is **presented**, not dropped | **No value gate.** `tests/video/test_video_tail.py:790-800` drives 0.4 s/frame (0.36 s late), which is beyond both thresholds; the constant is named only in a comment (`:797`). Reverting to 1.5 stays green. |
| C5 | `421681d8` — showing a queue item re-asserts the renderer's request byte | `show_item()` must call `host.update_wanted()` once after installing the decoder (`queue_pane.py:399-400`) | **No.** The queue controller's host double makes `update_wanted` a no-op (`tests/queue/test_queue_pane_controller.py:219`); no test asserts the call. |
| C6 | design gap (R3 B.3), no single commit | a stopped-but-readable pass must make the engine's `readable` and the page's `completed` agree | **No cross-check.** Both sides are tested alone: `pane_keeps_its_frame` at `tests/preview/test_preview_stop_clears_pane.py:167-172`; the readable path at `tests/render/test_render_job.py:294`. No test feeds one stopped-but-readable pass through both. |
| C7 | design gap (G9), no single commit | with `output_missing(state)`, a catalog shortcut (Space, `+`, `,`) must not emit a verb the disabled button cannot, or `dispatch` must refuse it | **No.** `set_state` disables the button (`controls.py:1108-1112`) and the timeline (`timeline.py:266`); the shortcut path emits unconditionally (`controls.py:761`); the controller does not read `output_missing` (`controller.py:147-158`). `tests/preview/test_preview_keyboard.py` drives the keys, but only from a READY state with a picture (`:25-27,58-64`); no row sets `output_missing`. |

Two commits that are sometimes cited as ungated but **are** gated now: `e7e85383` (top bar hidden)
by `test_the_top_bar_leaves_the_pane_while_nothing_can_be_clicked`
(`tests/preview/test_preview_controls.py:639-660`), and `c931cf49` (compare budget scoped to
generation) by `tests/preview/test_compare_controller.py:317-343`. That is the shape a gate for
C1–C7 would take: one assertion on the function the fix already named.

---

## D. Order — the next two recon questions, ranked

**1. The controls/timeline → command path (G9).** Map, for every one of the 10 specs, the four
emitters (button, catalog shortcut, pane shortcut, overflow) plus the control channel, and the three
gates, and name the one predicate that should win. The first concrete deliverable is the
disagreement matrix and the `output_missing` row C7. This is first because it is the only group with
**no** map (R1 excludes it), because it is 2 106 lines / 11.1 % of the package, because 14 of its 50
commits are fixes, and because a wrong gate here issues a verb the engine and the presenter cannot
honour — the failure lands before any of the admission policy R1/R3 mapped.

**2. The queue pane lifecycle (G8).** Map the 11 fields' writers/readers across
`enter`/`leave`/`take_the_empty_field`/`on_row_changed`/`show_item`/`job_paths`/`reopen_at_current`,
and pin the two remembered-position rules (C2 and the released-playback path). Second because the
queue item is the one non-render owner that changes the pane's source, it has 8 fix commits in 17,
and R1 mapped only its admission line.

### The single subsystem I would map next, and why that one

**G9, the controls/timeline command path.** Over G8 and G11 it wins on three counts that are
measurable in this tree: it is the largest unmapped surface (2 106 lines against G8's 578 and
G11's 613), it has the most fix history per line (14 fix commits / 50 against G8's 8/17 and G11's
1/19), and it is the only one of the three that can issue a command with **no** downstream gate to
catch the mistake (`controller.dispatch` refuses only IDLE/CLOSED, `controller.py:155-157`). The
queue pane's mistakes at least pass through the engine and the sink mapped in G1–G3; a shortcut
that fires on an unprocessed item passes through nothing that knows the widget was disabled.

The most expensive blind spot, stated as one sentence: **the previewer has no single owner of
"may this verb run"** — the button's predicate, the widget's disable, the catalog shortcut, the
pane shortcut, the overflow menu and the control channel each answer it separately, and the only
recon that looked at the pane's decisions was scoped to exclude the file where four of those six
answers live.

---

## E. What this audit did not do

* No test, app, render or probe was run: this is static reading, like R2 and R3. The one number I
  re-derived is the file/line inventory (`wc -l`), and it matches R5's header (42 / 18 925).
* The six recon artifacts are not in HEAD; they were read from commits `d5717bc8` / `e5c669a2` on
  `fix/win-port-2026-12-11`. Their claims are propositions, not evidence: where this audit repeats
  one (e.g. the five unpinned fixes in C) it re-checked the tree.
* R1's "not re-derived" claims (the engine's live mismatch lines, the shadow's silence) are not
  re-derived here either; no live session was run.
* Coverage labels are about the **six recons' scope**, not about test coverage. A group marked
  "partly" can still be well tested (G11 has 90 telemetry test functions across `tests/telemetry/`)
  — the point is that no recon maps it, so the next change to it has no decision map to read.
