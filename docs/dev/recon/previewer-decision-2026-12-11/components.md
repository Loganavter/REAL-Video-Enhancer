# Recon 5 — where the previewer actually lives

Read-only recon of `REAL-Video-Enhancer` at the clone's branch tip. Every claim below carries a
`file:line` from the tree; where a number came from a script, the script and its rule are stated so it can
be re-run. "Not recorded" means the tree does not say.

## Method (so the numbers can be re-derived)

* Line counts: `wc -l` over `src/preview/**/*.py`, `src/ui/tabs/ProcessTab.py`,
  `backend/src/utils/DisplayStager.py`, `backend/src/utils/DisplayChannel.py`.
* Reference counts: `grep -n '_preview' src/ui/tabs/ProcessTab.py` (163 lines), `grep -oi preview` (416
  occurrences on 388 lines). The plan's "163 preview-related references" is exactly the number of **lines
  containing the token `_preview`**; the wider reading (any spelling of "preview") is 388.
* Classification of those 163 lines: a Python AST pass that tags each line as comment/docstring (AST
  docstring nodes + `#` lines), wiring (`def`/`@`/`class`, `.connect(`, `_bridge_field(`), state-write
  (assignment whose target names a `_preview*` name), gate (the name inside an `if`/`while`/`and`/`or`/`not`
  expression) or read-out (everything else).
* Import graph: AST `Import`/`ImportFrom` over `src/**`, resolved to module paths; function-body imports are
  counted and labelled separately because they change the call-time graph, not the import-time one.
* Import probes: one subprocess per module, `PYTHONDONTWRITEBYTECODE=1 python3 -c "import src.preview.<m>"`,
  reporting whether `PySide6` and `src.ui.tabs.ProcessTab` ended up in `sys.modules`. System interpreter
  here is Python 3.14.10 with PySide6 6.12.1; the clone has no `venv/`.
* Page-coupling count: `getattr(page|tab|host|self._host, "<name>")` occurrences inside `src/preview`.

Measured today: `src/preview` is **42 files, 18 925 lines** (plan says 42 / 18 933 — 8 lines of drift,
2 304+1 269 of which are the two widget files alone). `ProcessTab.py` is 5 966 lines,
`DisplayStager.py` 264, `DisplayChannel.py` 634.

---

## A. Component table

### A.1 `src/preview` — every module

Layer key: **P** pure policy/data (no Qt), **T** transport/I/O, **C** controller (QObject, host-injected),
**V** view/widget. "State owned" = instance/class fields this module is the writer of.

| path | lines | layer | state owned | responsibilities |
|---|---|---|---|---|
| `src/preview/state.py` | 186 | P | none (frozen dataclasses) | `PreviewPhase`, `PreviewBackendKind`, `PreviewCommand`, `PreviewState` (phase, backend, mode, zoom, compare, playhead, picture, played, produced, duration, frame counts, fps, seek_ceiling, fullscreen, failed, source_preview) and the derived read-outs `has_picture`, `playing`, `seekable_ceiling`, `played_fraction`, `finished`, `at_produced_edge`, `frame_ratio` (`state.py:68-186`). |
| `src/preview/engine.py` | 644 | P | none (state is passed in) | The one pure `step(state, event)` (`engine.py:360`) over 14 event types and 13 transitions; the "may the pane show this now" decision in a form a test can drive with no window. |
| `src/preview/facts.py` | 111 | P | none | Four derived numbers in one place each: clip length, produced seconds, press reach, `f done / total` (`facts.py:27,50,77,99`). |
| `src/preview/inputs.py` | 131 | P | none | `PreviewInputs` (11 required fields + 6 object slots + `panning`) and the ONE adapter `inputs_of(page)` that reads each page fact once (`inputs.py:33-131`). |
| `src/preview/owner.py` | 173 | P | none | `Owner` (`kind`, `may_paint`, `clock`, `surface`, …) from `owner_of(inputs)` — "which single thing paints this pane" (`owner.py:42-173`). |
| `src/preview/frame.py` | 34 | P | none | `FrameRef` passport: source, serial, seq, pts, index, `path_key` realpath (`frame.py:20`). |
| `src/preview/session.py` | 474 | P | the press ticket, the epoch, clock/duration/reach/frame interval, last painted moment, refusal words, deadline | ONE seek clamp and ONE press record (`session.py:112-474`); `seek_to` (`:265`), `press` (`:330`), `observe`/`check_deadline`/`abandon` (`:353-398`). Dataclasses `Painted`, `JobChanged`, `Settled`. |
| `src/preview/shadow.py` | 263 | P | the engine state + one mismatch line per disagreement | Runs `engine.step` beside the page and logs where the two disagree, performing nothing (`shadow.py:117-263`). |
| `src/preview/pair.py` | 476 | P | committed pair, pending halves, flash, hold clock, `_lone_result`, `_cleared`, `_cleared_moment`, `_result_seen`, `_source_alive`, mode, tolerance | ONE writer of what the renderer holds: `Half`, `CommittedPair`, `PairWriter.paint()` as the single decision point (`pair.py:107-476`). |
| `src/preview/backends.py` | 457 | P | the strategy chosen per `PreviewBackendKind` | `PlaybackBackend` protocol + `NoBackend` + five adapters (host, live tail, finished file, queue file, display feed) and `backend_for(host, kind)` (`backends.py:33-457`); the adapter is the clock the session binds. |
| `src/preview/host.py` | 198 | C | the hold `_preview_paused`, the sink, the shadow engine | `PreviewHost`: `paused/set_held/set_paused/toggle_paused`, `sink()`, `shadow()/set_shadow`, `owner()`, `decide()`, `observe()` (`host.py:83-198`). One writer of the transport hold. |
| `src/preview/sink.py` | 297 | C | `_current_source`, `_generation`, per-source drop counters, poster cache/path/failed set, `_cleared` | The pane's only presenter: policy gate + serial gate, `present()` (`sink.py:179`), `accepts()` (`:165`), `clear()` (`:225`), frame-0 poster fallback on the thread pool (`:239-297`). |
| `src/preview/display_bridge.py` | 501 | C | 12 fields: reader, feed, box, box writer, announced box, `_display_seek_pending`, `_seek_generation`, six loan facts (`display_bridge.py:85-101`) | The export pane's display block: admission gates for the feed, the one-frame loan (`start_loan`/`paid`), the announced box, the pending seek, the commit callback into the page (`display_bridge.py:58-501`). |
| `src/preview/file_bridge.py` | 411 | C | decoder, path, duration, follow clock, progress for the live tail and for the finished file (`_FileFollower`) | `TailBridge` (follow the file being written) and `FileBridge` (play a finished file) — the page's old slot bodies, moved (`file_bridge.py:38-411`). |
| `src/preview/queue_pane.py` | 578 | C | 11 `_queue_pane_*` fields + `_queue_compare_no_result_for` | Owns the pane while the Render Queue tab is current: selected path/input/output, remembered positions, one decoder, "owns the pane", released playback (`queue_pane.py:38-578`, fields at `:53-79`). |
| `src/preview/render_job.py` | 686 | C | process, options, return codes, `_result_generation`, live status, run-card snapshot (`render_job.py:82`) | The render job: `run`, the worker thread body, `_set_host` for page-owned facts (`:129-131`), completion, the run card's frozen numbers, `generation()` (`:144`). |
| `src/preview/compare.py` | 621 | C | 11 fields: `_source_register`, `_source_decoder(+path/thread)`, relay, watch, ask generation, fill stats/budget, `_press`, `_seek_watch`, `_seek_pressed_at`, `_seek_target_s`, `_seek_target_frame` (`compare.py:75-111`) | The compare's owner: source decoder on its own thread, the register, one ask in flight, the fill's retry budget, the press ticket the seek routes (`compare.py:66-621`). |
| `src/preview/source_register.py` | 267 | P+T | bounded register: capacity, held pictures, generation, anchor, last refusal, trace | Named pictures by moment; producers `offer`, the presenter asks for one moment (`source_register.py:26-267`). Imports `QImage` (`:20`) — the only "policy" module that does. |
| `src/preview/controller.py` | 382 | C | the one `PreviewState`, `_playing`, `_has_picture`, `_backends`, `_backend`, `_session`, `_last_emitted` | Command/state machine: `dispatch` (`controller.py:147`), 13 handlers, `observe` (`:117`), derived phase (`:341`), one `stateChanged` per real change (`:356`). The declared only writer of `PreviewState`. |
| `src/preview/actions.py` | 361 | V | the `ActionSpec` registry (module data) | One spec per control plus the state→appearance functions (`visible_when/enabled_when/checked_when/icon_when`) and `build_button` (`actions.py:52,144,301`). |
| `src/preview/controls.py` | 1 152 | V | widget state (button groups, capsules, hover/fade), none of the model | `PreviewControls`: the top capsule row + the transport bar in the letterbox, emitting `PreviewCommand`s (`controls.py:425-1152`). |
| `src/preview/timeline.py` | 593 | V | thumb authority after a release (`_pending_ask`), applied values, recent-ring, last paint report | `PreviewTimeline(Slider)`: produced band, render head, played fill, thumb, `seekRequested` in content seconds (`timeline.py:189-593`). |
| `src/preview/widgets/video_preview.py` | 2 304 | V | 123 fields: picture/planes, zoom(+target, is_fit), pan, view mode, split fraction, pair writer, result generation/moment/cadence/gap, source identity, ask reason | `VideoPreviewSurface(QRhiWidget)` — the pane's public API (`set_result`, `set_source`, `set_view_mode` `:881`, `set_zoom`, `shown`, `shown_time`, `has_frame`) and the gesture handling. |
| `src/preview/widgets/preview_renderer.py` | 1 269 | V | every QRhi resource, mode, dirty flags, textures/samplers/SRBs/pipelines/HUD buffers | The GPU pass: per-frame uploads (RGB + planar YUV), the frame and HUD pipelines, the scissor mapping (`preview_renderer.py:261-1242`). |

### A.2 `src/preview/transport` — 11 files, 3 722 lines

| path | lines | layer | state owned | responsibilities |
|---|---|---|---|---|
| `transport/clock.py` | 88 | P | media time, playing, frozen | PTS clock with `due_pts` rounding down (`clock.py:23`). |
| `transport/frames.py` | 590 | P | `FrameQueue` policy (bounded, drop oldest/keep newest), pack buffers | `FrameRef`, `frame_pts`, `pack_frame`, `pack_planes` (planar YUV), `frame_geometry`, colour tags (`frames.py:150-590`). |
| `transport/frame_names.py` | 65 | P | none | The per-frame SOURCE-moment names the renderer writes next to the output (`frame_names.py:26-65`). |
| `transport/press.py` | 199 | P | one `PressTicket`: asked/target/route/produced/edge/generation/outcome | The press record with `settled/refused/abandoned/superseded` and one log line per terminal state (`press.py:82-199`). |
| `transport/telemetry.py` | 613 | P | counters, aggregate window, log file handle | Permanent greppable log (`RVE_PREVIEW_LOG`), `event`, `note_*`, `snapshot`, per-second aggregate (`telemetry.py:82-613`). |
| `transport/channel.py` | 603 | T | reader: `_last_seq`, `_want`, `attached`, last seek answer, original index/image; writer: box request | The pane's end of the shared block: `DisplayReader`, `DisplayBoxWriter`, `DISPLAY_HEADER` `<IHHBBBI d I`, seek/status structs, `format_eta` (`channel.py:41-603`). |
| `transport/feed.py` | 323 | T | newest picture, `_shown`/`_shown_time`/`_shown_seek`, `_original`(+index), drop counter, want byte | The pane's feed: newest-wins take, identity, drop count, seek request (`feed.py:44-323`). |
| `transport/decode.py` | 774 | T | container/stream/iter, pts, duration/fps, `_playing`, `_held`, `_pending_seek`, packed buffers | `VideoDecoder(QObject)` on CPU PyAV, one tick at a time, keyframe seek, exact `exact=` step, names (`decode.py:101-774`). |
| `transport/tail.py` | 1 074 | T | `TailReader`: path, size, demuxer, edge, backlog, failures; `LiveTailThread`: pause, pending seek, present anchor, late-frame stats | Follow a file still being appended at 4K without blocking the writer, present at media rate (`tail.py:88-1074`). |
| `transport/fast_seek.py` | 62 | T | none | One still at one moment by ffmpeg's own seek (`fast_seek.py:42`). |
| `transport/__init__.py` | 41 | P/T | — | Re-exports the pure half, lazy-imports `VideoDecoder`/`TailReader` (`__init__.py:14-41`). |

### A.3 `src/preview/use_cases` — 7 files, 1 520 lines, all plain functions on the tab

| path | lines | owns | responsibilities |
|---|---|---|---|
| `use_cases/job.py` | 142 | the generation mint + the hand-over policy | `next_result_generation` (`job.py:32`), `on_job_finished` (`:46`). |
| `use_cases/modes.py` | 79 | the mode POLICY only | `set_view_mode` forwards, `pair_required` (`modes.py:30,64`); explicitly does not own the mode state (`modes.py:8-9`). |
| `use_cases/present.py` | 371 | presentation rules | `sync_compare_source` (`present.py:34`), `paint_pair` (`:220`), `paint_publication_pair` (`:234`), gap logging. |
| `use_cases/seek.py` | 466 | routing only (the clamp is the session's) | `on_preview_seek` (`seek.py:91`), `request_display_seek` (`:348`), `settle_display_answer` (`:419`), `ping_source_half` (`:35`). |
| `use_cases/supply.py` | 446 | the decoder warm/lead/one-ask policy | `supply_compare_source` (`supply.py:91`), `source_fill` (`:149`), `warm_source_decoder`, `rearm_source_fill`, `source_tolerance`. |
| `use_cases/transport.py` | 403 | the pause effects + the cross-thread push | `sync_preview_transport` (`:61`), `on_preview_pause_toggled` (`:86`), `on_original_frame` (`:163`). |
| `use_cases/__init__.py` | 17 | — | Deliberately re-exports nothing (`__init__.py:13-15`). |

### A.4 The page side

| path | lines | layer | state owned | responsibilities |
|---|---|---|---|---|
| `src/ui/tabs/ProcessTab.py` | 5 966 | host | see §D: ~40 field aliases + `_preview_playhead`, `_preview_zoom`, `_preview_zoom_fit`, `_preview_strip_wired_for`, `_pane_moment_known`, `_pane_panning`, `_source_crop*` | Hosts every controller, keeps the compat names, runs the frame-publication helpers, the display block, the still/fast-seek path, the job painters, the queue-pane section and the host port. Detail in §D. |
| `src/ui/pages/proc_page.py` | — | view host | — | Constructs the pane: `VideoPreviewSurface` at `:665`, with `ImageLabel` as the raster fallback at `:652`; `previewLabel` object name at `:666`. |
| `src/ui/pages/handles.py` | — | contract | — | `previewLabel: "QWidget"` in `ProcPageHandles` (`handles.py:145`). |
| `src/ui/capture/capture_server.py` | — | control surface | none of the pane's | Second entry point: `preview_state_answer` reads `session.dump()` + the `preview_timeline` widget + `owner_of(inputs_of(tab))` (`:938-976`), and `mode:` dispatches `PreviewCommand.SET_MODE` (`:1321-1333`). |

### A.5 The backend side — a producer, not a channel

| path | lines | layer | state owned | responsibilities |
|---|---|---|---|---|
| `backend/src/utils/DisplayStager.py` | 264 | backend producer | box, device/torch handle, one pinned buffer, one CUDA event, pending frame metadata | Resize into the pane's box and copy back one frame late: `busy/take/submit/submit_pair/set_box` (`DisplayStager.py:46-264`); `fit_box` (`:37`). Imported by the render loop at `backend/src/render_video.py:608-613`, driven at `:1546-1591`. |
| `backend/src/utils/DisplayChannel.py` | 634 | backend transport | the block, seq, wanted/attached, `DisplayBoxState`, `SeekState`, `StatusChannel` | The writer's half of the same byte contract: `HEADER "<IHHBBBI d I"` (`:96`), `SEEK_STRUCT "<dI"` (`:115`), `BOX_STRUCT "<IHHHHBBxx"` (`:123`), `STATUS "<IIIffBB2xII"` (`:133`), `write_seek` (`:625`). |

The struct formats match the reader's copies field for field (`src/preview/transport/channel.py:41,63,167,69`).
`PreviewStager` and `PreviewChannel` exist only as a reference in a docstring (`DisplayStager.py:11`);
neither class is in the tree.

---

## B. Import graph

### B.1 What the tree does

262 internal edges among the 42 modules; 43 edges from outside into `src/preview` (37 of them from
`ProcessTab.py`); 46 out, of which the load-bearing ones are `src.Util` ×11 and the page modules below.

```
                    ProcessTab.py  (host, 5966)
                   /      |       \            \
        controller  compare  render_job      queue_pane ...
              \       |        |              /
               host / sink / display_bridge / file_bridge     (controllers, host-injected)
                        |
                transport/*  (channel, feed, decode, tail)
                        |
        state, engine, facts, inputs, owner, frame, session, shadow, pair   (pure)
                        ^
      ui.pages.proc_page ── builds the widget; ui.capture.capture_server ── drives controller.dispatch
```

* Module-level imports point **down**: page → controllers → transport → pure. No module in `src/preview`
  imports `ProcessTab` at module scope (probe: `ProcessTab` absent from `sys.modules` after importing any
  preview module).
* The package holds **no `__init__.py`** (`python3 -c "import src.preview"` → `__file__` is `None`,
  `__path__` is a `_NamespacePath`, zero attributes): there is no aggregation point and therefore no single
  surface a caller could depend on. `transport/__init__.py` re-exports six names and lazy-imports two
  (`transport/__init__.py:14-41`); `use_cases/__init__.py` deliberately exports nothing (`:13-15`).
* `ProcessTab.py` imports 18 preview modules at module level (`:59-77`) plus `transport` (`:34`) and
  `transport.channel` (`:42`), and three more lazily (`backends` `:4580`, `controller` `:4230`, `controls`
  `:4245`).

### B.2 Violations (each with a line)

| # | edge | line | why it violates the direction the tree claims |
|---|---|---|---|
| V1 | `preview.compare` → `src.ui.tabs.ProcessTab` (`_FrameRelay`) | `compare.py:460` | A preview controller reaching **up** into the page module. Function-body import, so it costs the import graph nothing and the call graph everything. |
| V2 | `preview.use_cases.transport` → `ProcessTab.crop_region` | `use_cases/transport.py:182` | A use case importing the host's parser; the comment admits the cycle (`:180-181`). |
| V3 | `preview.transport.fast_seek` → `src.ui.tabs.ProcessTab.FFMPEG_PATH` | `transport/fast_seek.py:25-27` | The **transport** layer reads a constant off the page class. |
| V4 | `preview.transport.channel` → `src.ui.render.shared_flag` | `channel.py:185,225,347,435` | The transport layer depends on a GUI-side shared-memory helper for attach/release. |
| V5 | `preview.render_job` → `src.ui.files.output_path`, `src.ui.render.{inference_limit,render_failure,render_log,terminal_log}` | `render_job.py:30-34,414` | A preview controller is also the render job's owner and depends on the page's render package — i.e. `src/preview` contains a module that is not about the previewer. |
| V6 | `preview.*` → `src.Util` (11 modules: compare, controller, controls, display_bridge, file_bridge, queue_pane, render_job, use_cases/{job,modes,seek,transport}) | e.g. `compare.py:32`, `queue_pane.py:31` | The package logs through the app's util, which pulls `cpuinfo`/`pypresence`. Measured: `compare`, `display_bridge`, `file_bridge`, `queue_pane`, `render_job` **cannot be imported at all** on an interpreter without the app's requirements (`ModuleNotFoundError: cpuinfo`), and 6 modules need PySide6 (`sink`, `source_register`, `host`, `controller`, `timeline`, both widgets). |
| V7 | one package, five layers | `actions.py:21,23,38`; `timeline.py:35-36`; `controls.py:34-54` | The widget layer imports `sli_ui_toolkit`; nothing separates it from the policy modules, so "the package must stay importable without Qt" is a docstring promise (`transport/__init__.py:3-11`) kept by 10 of 22 top-level modules, not by the package. |
| V8 | `source_register` imports `QImage` | `source_register.py:20` | The register stores a picture type, so the "pure data" half is Qt-typed. |
| V9 | docstrings name modules that do not exist | `DisplayChannel.py:8` (`src/ui/video/channel.py`), `render_video.py:525` (`src/ui/video/frame_names.py`), `ProcessTab.py:1416-1417` (`video.channel`, `video.feed`) | The reader's copy lives at `src/preview/transport/channel.py`. `src/ui/video/` does not exist. The rule in the tree is right; the prose about it is stale. |

### B.3 The rule the tree actually follows

Not "the preview package does not know the page". The rule is **host injection + `getattr`**: every
controller takes the page in `__init__` and reads it by name, and the pure modules take frozen snapshots.
Measured inside `src/preview`: **182 `getattr(host|page|tab, …)` reads over 87 distinct page attributes**,
and **24 distinct page fields written** from the package (26 assignment sites, 22 of them direct attribute
writes and one via `setattr` in `host.py:63`). The five most-read page facts are `_preview_paused` (12),
`_result_generation` (10), `_preview_playhead` (9), `page_handles` (8), `_source_register` (7).

So the package is a *set of collaborators on one owner object*, not a component with a boundary. The one
place that is a real boundary is the sink: producers hand it a `FrameRef` and it never learns which module
made the picture (`sink.py:75-206`).

---

## C. State ownership

Ten fields from the plan. "Writers" are assignment sites, not callers.

| field | writers (file:line) | readers | verdict |
|---|---|---|---|
| **paused** | `PreviewHost.set_held` → `host.py:115`; `set_paused` `host.py:117-127`; `hold()` fallback `host.py:63`; page setter fallback `ProcessTab.py:1259-1265` (only before a host exists); `render_job.py:280,656` via `_set_host` | `host.paused` `host.py:103`; `inputs.py:122`; `backends.py:120`; `ProcessTab.py:1885,3740,3970,4072,4320,4612,4883`; `use_cases/transport.py:65-…` | **one writer** in the shipped page (the host), two fallbacks for harness pages. This is the cleanest field in the tree; the harness fallback is what makes `getattr(page,"_preview_paused", True)` and `…, False)` disagree in the same file (`ProcessTab.py:3740` vs `3970`). |
| **playhead** | `ProcessTab.py:818` (display commit), `:1401` (init), `:3889` (`_show_unprocessed`), `:4056` (`_clear_incomplete_job_pane`); `use_cases/job.py:81,128`; `use_cases/seek.py:414`; `render_job.py:281,324,657` → **10 sites in 4 modules**; plus the tail's own `_present_anchor` (`transport/tail.py`) and `PreviewState.playhead` (`controller.py:237`, fed from `ProcessTab.py:4650`) | `backends.py:127`; `compare.py:280,350,589`; `ProcessTab.py:3731,4194,4368,4565,4573,4804,4867,5199`; `use_cases/*` | **finding — 10 writers across page, use cases and job controller**, plus two other representations (`PreviewState.playhead`, `PreviewSession.playhead` at `session.py:184-193` which is the ticket-else-painted answer). |
| **shown moment** | `PreviewFeed._shown_time` (`feed.py`, accepted picture); `VideoPreviewSurface._shown`/`_shown_time` (drawn picture); `PreviewSession._last_painted` (`session.py:124`); `PreviewState.played` (published, `ProcessTab.py:4651`) | `ProcessTab.py:4567` (reads the pane), `present.py` (asks the register for the pane's own moment), `state.played_fraction` (`state.py:141-151`) | **finding — four representations, deliberately**: accepted ≠ drawn ≠ painted ≠ published. Each is defensible alone; nothing in the tree names the pair ("is the picture on screen the frame that was asked for") in one object. |
| **shown source** | `PreviewSink.present` → `sink.py:204`; poster path `sink.py:296`; `clear()` `sink.py:227` | `host.sink_source` `host.py:149-158`; `ProcessTab.py:1865-1873` (shadow), `5515` (compare poster rule) | **one writer** (`PreviewSink`); the page only reads. Pass. |
| **the pair** | `PairWriter` (`pair.py:107-476`): `offer_result`/`offer_source` record, `paint()` commits (`:456-460`) | pane `painted_pair()`, `_pair.refresh()` (`video_preview.py:911`), `pair_required` (`use_cases/modes.py:64`) | **one writer of what is committed** — pass. Its *inputs* are not its own: mode arrives from three other owners (next row), tolerance from the pane, generation from the page. |
| **compare mode** | `PreviewState.mode` (`controller.py:253`); `VideoPreviewSurface._view_mode` (`video_preview.py:226`, written again at `:908`); `PreviewRenderer._mode` (`preview_renderer.py:353`); `PairWriter._mode` (`pair.py:156`); plus the bypass `use_cases/modes.set_view_mode` (`modes.py:30-61`) | `_push_preview_state` reads `pane.view_mode()` (`ProcessTab.py:4614`); controls render `state.mode`; `pair_required` | **finding — four stored copies of one fact**, three of them written from one `set_view_mode` call chain, plus a second entry point (`modes.set_view_mode`) that reaches the pane without the controller. The docstring says the pane owns it (`modes.py:8-9`) and `PreviewState` also claims it (`state.py:3-4`). |
| **zoom / view** | pane `_zoom`, `_zoom_target`, `_zoom_is_fit` (`video_preview.py:188-192`); page `_preview_zoom`, `_preview_zoom_fit` (`ProcessTab.py:4261-4262,4271,4285,4624`); `PreviewState.zoom/zoom_fit` (`controller.py:293`) | `_push_preview_state` reads the pane's applied zoom every tick and copies it into the page (`ProcessTab.py:4617-4624`); controls render `state.zoom` | **finding — three copies, one of them a per-tick mirror**. `_preview_zoom` is written from three places in the page and from the controller's own handler path indirectly. |
| **queue field** | `QueuePaneController`: `_queue_pane_path` `:298,327,345`; `_queue_pane_input` `:133,296,322`; `_queue_pane_owns` `:145,172`; `_queue_pane_decoder` `:377,529`; `_queue_pane_position` `:392,503`; `_queue_pane_released_playback` `:199,229`; `_queue_compare_no_result_for` `:382` | `inputs.py:72-83` via `queue.inputs()`; page delegator properties `ProcessTab.py:1494-1578`; `_queue_field_is_empty` `:442-462` | **one writer** (`QueuePaneController`); the page exposes 11 write-through properties, which is the compatibility seam, not a second writer. Pass — with the caveat that the seam is 86 lines (`ProcessTab.py:1480-1579`). |
| **result generation** | `use_cases/job.next_result_generation` → `job.py:39` (reached via `render_job.generation()` `:151` and `ProcessTab._next_result_generation` `:3761`); reset `render_job.py:82` | `host.py:76` (`current_serial` for the sink), `ProcessTab.py:546,616,634,1887,1970,1992,2074,2141,3466,3581,3607,5330`; register clear in `job.py:40-42` | **one mint site** (plus the init) — pass. The *read* is `getattr(page,"_result_generation",0)` on a property that forwards to the job controller (`ProcessTab.py:1594`). |
| **seek ticket** | `PreviewSession._begin` `session.py:400-410`, `press()` `:330-350`, `abandon()` `:398`; `CompareController._press` `compare.py:107`, written from `use_cases/seek.py:192`, reset `compare.py:618`; seek facts `_seek_pressed_at/_seek_target_s/_seek_target_frame` (`compare.py:109-111`) written at `use_cases/seek.py:127,138,150`; `_seek_generation` is a **third** home on the display bridge (`ProcessTab.py:1112`, `display_bridge.py:95`) written at `use_cases/seek.py:392` | `ProcessTab.py:866,904,3718,3972,4639,5465`; `display_bridge.py:487`; `seek.py:393,433` | **finding — one ticket object with two homes** (the session's `_ticket` and the compare's `_press`), and the press's facts split across three objects (session: clamp/epoch/deadline; compare: target/stamp; bridge: seek generation). The coordination is correct (`compare.reset_press` tells the session, `compare.py:602-621`) but "where is the press" has three answers. |

Summary: **3 of 10 fields have one writer and no rival representation** (shown source, queue field,
result generation); paused has one writer plus harness fallbacks; **6 are findings** (playhead, shown moment,
compare mode, zoom, seek ticket — and the pair's inputs).

---

## D. The tab's share

`ProcessTab.py` is 5 966 lines. Measured mechanically, **231 of its methods touch at least one preview name**
(`_preview*`, `previewLabel`, `_pane*`, `_display*`, `_feed`, `_sink`, `_shadow*`, `_press`, `_result_generation`,
`_compare`, `_tail_bridge`, `_file_bridge`, `_live_tail`, `_queue_pane*`), spanning **3 820 lines**. That
count includes mixed functions (QConnect, `updateProcessTab`, the queue menu), so the hand-grouped slice
below is the honest figure.

### D.1 The 163 `_preview` lines, by class

| class | count | line ranges (clustered, gap ≤ 10) |
|---|---|---|
| comment / docstring | 27 | (1251,1265) mostly `_preview_paused`'s docstring; (2002), (2591,2600), (2841,2846), (2984), (3272,3286), (3683,3688), (4187), (4433,4445), (4703), (5053), (5302), (5860) |
| **read-out** | **67** | **(5234,5265)=5, (4034,4058)=4, (4867,4893)=4, (5198,5201)=3, (1257,1265)=2, (2599,2600)=2**, then singletons/pairs at 409, 478, 1239, 1649, 1885, 2140, 2514, 2583, 2845, 3272, 3630, 3646, 3701, 3731, 3803, 3901, 4014, 4019, 4194, 4215, 4235, 4257, 4293, 4368, 4401, 4545, 4565, 4617, 4628, 4659, 4662, 4684, 4804, 5054, 5091, 5122, 5219, 5245, 5255, 5265, 5278, 5333, 5509, 5876, 5886, 5930 |
| wiring (defs, `@property`, `.connect`) | 29 | (4254,4268)=5, (4204,4219)=3, (1259,1260)=2, (4395,4403)=2, (4716,4720)=2, then 1247, 1847, 2569, 4133, 4243, 4698, 5211, 5228, 5247, 5276, 5291, 5323, 5542 |
| state-write | 26 | (1391,1401)=6, (4250,4271)=5, (1149,1151)=3, (4234,4236)=2, then 818, 1378, 3806, 3889, 4056, 4285, 4624, 4666, 4714, 5224 |
| decision gate | 14 | (3733,3740)=2, then 547, 617, 3970, 4072, 4320, 4419, 4573, 4600, 4612, 4707, 4883, 5058 |
| **total** | **163** | |

The four classes the plan asked for sum to 136; the remaining 27 lines are prose. **The biggest group is
read-outs (67, half of the code-bearing lines)**, and its largest clusters are the session/dump block
(`5234-5265`), the `_clear_incomplete_job_pane`/`_sync_preview_transport` block (`4034-4058`) and the
inner-tab-change/playhead block (`4867-4893`). The second is wiring (29) — one delegator or connection per
line. Only **14 lines are actual gates**: the decision logic has already moved into `src/preview`
(`owner.py`, `engine.py`, `use_cases/*`), which is why the tab reads mostly to *feed* the package.

### D.2 Handler groups (name → line range → lines)

| group | range | lines |
|---|---|---|
| `_PreviewSurfacePort` (module-level port object) | 313-439 | 127 |
| frame-publication helpers: `_queue_field_is_empty` 442, `_frame_path_key` 465, `_pane_is_panning` 488, `_mirror_pane_panning` 500, `_end_pane_pan` 510, `_pane_result` 519, `_publication_pair` 572, `_pane_result_planes` 600, `_owner_table_source` 645, `_owner_of` 667, `_bridge_for` 681, `_follower_for` 694, `_bridge_field` 708, `_job_field` 722, `_compare_field` 737, `_sync_publication` 753, `_display_commit` 768, `_note_stream_refusal` 902 | 442-910 | 469 |
| bridge seam: 12 display field aliases + 6 tail/file aliases (`_display_bridge` 1096 … `_preview_duration` 1151) | 1091-1152 | 62 |
| host accessors the bridges call (`pane`, `commit_planes`, `commit`, `policy_source`, `paused`, `generation`, `sink_source`, `pane_visible`) | 1153-1223 | 71 |
| presenter state + `__init__` preview block (`_ensure_host` 1226, `_preview_paused` 1246-1265, `_sink` 1267, `_shadow` 1283, `_host` 1387, controller/controls/surface/zoom 1391-1401) | 1224-1479 | 256 |
| queue/job/compare field aliases (22 queue, 6 job, 5 compare) | 1480-1632 | 153 |
| job host surface (`display`, `tail`, `file`, `sink`, `pane`, `update_page`, `log_line`, `spawn_render_worker`, `borders_box`, `notify_failure`, run-card three) | 1633-1682 | 50 |
| job delegators (`_start_run_card` … `_update_run_card`) | 1683-1844 | 162 |
| sink + shadow engine + commit (`_preview_sink` 1847, `_shadow_*` 1865-1980, `_decide_frame` 1981, `_owner` 1997, `_active_picture_source` 2007, `_commit_result` 2045, `_commit_result_planes` 2062) | 1845-2160 | 316 |
| display channel block (`_pane_display_box` 3105 … `_on_display_frame` 3523-3555) | 3103-3555 | 453 |
| still / fast seek / playhead / generation / compare supply (`_seek_fast_frame` 3556 … `_supply_compare_source` 3785) | 3556-3787 | 232 |
| job painters, unprocessed screen, tail start/stop, pause effects (`renderToPipeThread` 3789 … `_resume_tail_at_the_pane` 4178-4216) | 3789-4216 | 428 |
| control surface (`_on_preview_pause_toggled` 4204 … `_reask_held_moment` 4340, `_set_preview_paused` 4395, `_preview_seek_ceiling` 4403) | 4217-4394 | 178 |
| state push / bands / strip (`_produced_for_band` 4426 … `_stop_preview_playback` 4720) | 4395-4723 | 329 |
| queue pane section (`_queue_owns_pane` 4731 … `_clear_pane` 4993) | 4724-5035 | 312 |
| host port for the controllers + press session (`pause` 5038 … `_on_preview_seek` 5323, `_tick_press_deadline` 5295) | 5036-5437 | 402 |
| compare source half (`_live_timeline` 5362 … `_on_preview_frame` 5542-5590) | 5438-5590 | 153 |
| **sum of the groups** | | **4 153** |

4 153 / 5 966 = **69.6 %** of the tab is preview-path code by these groups. The remaining 30 % is the
render pipeline ribbon, the model/backend combos, the console, the queue menu and the run card's non-preview
halves — with a handful of mixed functions (`QConnect` 2765-2856, `installQueueRows` 2452-2515,
`updateProcessTab` 5855-5930) carrying ~150 more preview lines outside the groups above.

---

## E. Verdict — is `src/preview` one module?

**No.** It is one *package of five layers* plus a 4 200-line host that is still the owner of the pane's
lifecycle, and the package's own boundary is a `getattr` surface on that host.

### E.1 Can it be imported and driven without `ProcessTab` and without a window?

**Imported, yes.** No preview module imports `ProcessTab` at module scope, and the probe confirms
`src.ui.tabs.ProcessTab` never lands in `sys.modules` on a plain import. But:

* **10 of 22 top-level modules import with no Qt at all**: `engine`, `state`, `facts`, `inputs`, `owner`,
  `frame`, `pair`, `session`, `shadow`, `backends` (probe: `PySide6 not in sys.modules`). Counted over the
  whole package, 20 of the 42 files are importable with no Qt (the ten above plus `transport/__init__`,
  `clock`, `frame_names`, `frames`, `press`, `telemetry`, `use_cases/{__init__,modes,supply,transport}`).
* **6 need PySide6** (`sink`, `source_register`, `host`, `controller`, `timeline`, and both widgets’ package).
* **5 cannot be imported on an interpreter without the app's requirements** (`compare`, `display_bridge`,
  `file_bridge`, `queue_pane`, `render_job` → `ModuleNotFoundError: cpuinfo` through `src.Util`). Those are
  exactly the modules that do the pane's real work.

**Driven, no.** Every controller takes a host object and reads it by name: 182 reads over 87 distinct page
attributes, and writes 24 page fields back. The test suite confirms the shape: **28 of the 48 files in
`tests/preview/` import `ProcessTab`** — as a field bag (`object.__new__` / `SimpleNamespace`) rather than a
window, e.g. `tests/preview/test_preview_host.py:1-12` ("no window, no GPU, only the fields the host reads"),
which also has to stub `cpuinfo` and `pypresence` (`:54-60`). The 20 that do not import it drive the pure
modules and the pane widget only.

So the honest statement is: **`src/preview` runs headless, but not without the tab.** The tab is the
interface; the package is a set of implementations against it.

### E.2 What would have to move out of the tab, and how many lines

To make `src/preview` driveable by a plain host object (no `ProcessTab`, no `getattr`), the following have
to leave `ProcessTab.py`. Figures are the groups in §D.2:

| move | lines | where it belongs |
|---|---|---|
| `_PreviewSurfacePort` (313-439) + host accessors (1153-1223) | 198 | a `preview/pane_port.py` implementing `PreviewSurfacePort` (`controller.py:47-64`) — the port interface already exists, the implementation is the page's. |
| frame-publication helpers (442-910) + `_display_commit` | 469 | `preview/publish.py`; they are pure functions over `(page, source, moment, image)` and already module-level for exactly that reason (`ProcessTab.py:523-526`). |
| display channel block (3103-3555) | 453 | `preview/display_bridge.py` — the bridge already owns the reader/feed/loan; only the *gates* are on the page. |
| still/fast-seek/playhead/generation/compare supply (3556-3787) | 232 | `preview/use_cases/{seek,supply}.py` — the bodies exist; the trampolines are the page's. |
| job painters, unprocessed screen, tail start/stop (3789-4216) | 428 | `preview/use_cases/job.py` + `file_bridge.py`. |
| control surface + state push + bands (4217-4723) | 507 | `preview/controller.py` (observe) + a `preview/snapshot.py`. |
| queue pane section (4724-5035) + its field aliases (1480-1579) | 398 | `queue_pane.py` already owns the fields; the 86 property lines are the seam. |
| host port + press session (5036-5437) + compare half (5438-5590) | 555 | a `preview/host_protocol.py` (the six methods `queue_pane.py:10-16` already names) and `compare.py`. |
| bridge seam + presenter state + job host surface/delegators (1091-1479, 1633-1844) | 530 | the compat properties disappear once nothing reads the old names — that is a *deletion*, not a move. |

**Total that would have to move or be deleted: ≈ 3 770 lines of the 4 153**; what legitimately stays is the
`__init__` preview wiring (~90 lines), `_wire_preview_strip` (20), `_install_preview_controls` (40), the
`QTimer` tick that calls `_push_preview_state`, and the pane/commit callbacks the port needs.

The single cheapest step, in evidence terms: the package already has the port *interface*
(`PreviewSurfacePort`, `controller.py:47-64`), the host protocol (`queue_pane.py:10-16`), the frozen inputs
(`inputs.py:33-58`) and the pure decision (`owner.py`, `engine.py`). What it lacks is an *implementation* of
the host protocol that is not `ProcessTab` — which is why every test builds one with `object.__new__`.

---

## Corrections to the working numbers

* `src/preview` is **42 files / 18 925 lines** today (plan: 42 / 18 933). The 8-line gap is drift, not a
  missing file: the file count matches.
* The plan's "163 preview-related references" is the count of **lines containing `_preview`**. The
  whole-word reading is 388 lines / 416 occurrences (`preview` appears in `_sync_queue_preview`,
  `previewLabel`, `PreviewCommand`, docstrings, etc.).
* "the backend's former `PreviewChannel`/`PreviewStager` are gone and `DisplayStager.py` succeeded them":
  the *stager* role is succeeded by `DisplayStager.py` (264 lines); the *channel* role is
  `DisplayChannel.py` (634 lines), which is a second file the plan's inventory question 1 has to include —
  its byte layout is the contract the whole display path is built on, and its docstring names a reader path
  that no longer exists (`DisplayChannel.py:8`).
* The previewer is not only "package + a slice of the tab + something on the backend". It is also the
  widget's construction site (`proc_page.py:652-666`), the control channel's dump/`mode:` verbs
  (`capture_server.py:938-976,1321-1333`), and a 55-alias compatibility seam inside the tab
  (`ProcessTab.py:1091-1632`: 19 `_bridge_field`, 4 `_job_field`, 18 `_compare_field`, 11 queue properties,
  `_preview_paused`/`_sink`/`_shadow`).
