# Recon 6 — the runtime boundary

Scope: what actually crosses process, thread and shared-memory boundaries when a preview is shown. Read-only recon
over this clone; every claim is cited to `file:line`, and anything the tree does not record is marked **not recorded**
rather than inferred.

Two facts frame everything below:

* The app and the backend are two interpreters with **two independent `src` packages**. `backend/rve-backend.py:6-7,209`
  imports `src.version` / `src.utils.util` / `src.render_video` from `backend/src`; the app imports its own `src/…`.
  The backend is shipped with its own interpreter (`src/constants.py:106,116-119`) and copied as a directory
  (`build.py:160-171`). There is no module both sides import.
* Therefore the display contract is **two verbatim copies**: `src/preview/transport/channel.py:3-8` says so, and the
  backend's copy repeats it at `backend/src/utils/DisplayChannel.py:1-8,92-107`. Each side's tests pin its own literals
  (`tests/video/test_display_channel.py:70-84`, `backend/tests/test_display_pair_publish.py:57`); no test compares the
  two modules with each other.

---

## A. Processes and threads

| who | created at | produces | consumes |
|---|---|---|---|
| **app process** (GUI + all app decoding) | `REAL-Video-Enhancer.py` (entry; not read in this pass) | the Qt loop, the shared-memory blocks (owner), seek/box/pause/wanted requests, pictures on the pane | the display header+payload, the status record, frames from its own threads, the render's stdout |
| **render worker thread** (not a process) | `ProcessTab.py:1669` `Thread(target=target).start()`, target from `render_job.py:286` | one `subprocess.Popen` per queue row (`render_job.py:369-372`), the log stream, the job's exit codes | the child's stdout (`render_job.py:424`), the queue rows (`render_job.py:309`) |
| **backend render process** | `render_job.py:369`, argv assembled in `src/ui/render/render_command.py:110-303` | the output/preview file, `<output>.srcpts` (`render_video.py:1746-1762`), display publications (`1508-1571`), status records (`1455-1506`), seek answers (`1650+`), log lines | argv (`render_command.py`), the five shared blocks, its own ffmpeg children |
| **ffmpeg read child** | `backend/src/io/ffmpeg_read.py:92` | decoded raw frames into `readQueue` (`:98`) | the input file, the reader's command (`:106+`) |
| **ffmpeg write child** | `backend/src/io/ffmpeg_write.py:262` | the encoded output file | payloads from `writeQueue` (`:262-269`) |
| **ffmpeg seek child** (resident, one per render) | `RenderVideo._seek_reader` builds `SeekReader` → `FFmpegRead` (`render_video.py:1622-1648`; `utils/SeekReader.py:150+`) | one forced frame per request | the input file, newest-wins seek requests |
| **ffmpeg grid-probe child** | `utils/SeekReader.py:96` inside `probe_frame_grid`, launched from a thread by `GridProbe` (`:117-134`) | `(first_pts, pitch)` of the source grid | the input file, 13 frames |
| **one-shot ffmpeg** (app side) | `src/preview/transport/fast_seek.py:51-56` `subprocess.run`, dispatched from a `QThreadPool` runnable at `ProcessTab.py:3586-3597` | one RGB24 frame at one moment | the output file |
| **backend parent-watchdog thread** | `rve-backend.py:924-931` | an `os._exit(3)` when the GUI is gone | `os.getppid()` |

Backend worker threads, all started at `render_video.py:832-835`: `render` (`:807`), `reader` (`:816`), `writer`
(`:822`), the information printer (`:828`), the upload-prefetch thread (`:795`), optional MPV output (`:842`).

Notes:

* **The preview file is a third channel that is not shared memory.** The live picture is decoded by the app from the
  file the backend is still writing (`transport/tail.py:1-45`), so the file itself crosses the boundary — plus the
  sidecar `.srcpts`, written one line per queued picture and flushed (`render_video.py:1746-1762`, calls at
  `1839,1877,2052,2075`), read incrementally (`tail.py:489-506`, `transport/decode.py:212-214,512-518`).
* The app never spawns a *decoder* process: every app-side decode is a thread in the app process (§C).

---

## B. Shared-memory blocks

All five names are pid-scoped to the **GUI** process, and the GUI creates every one of them; the backend only attaches
(`channel.py:135-152,245-248`; `ProcessTab.py:3094`; `display_bridge.py:243-263`).

| block | layout | writer | reader | completion signal | torn read |
|---|---|---|---|---|---|
| `/paused_state<pid>` | 1 byte, `0`/`1` (`constants.py:136`) | app GUI: `shmbuf[0]=1` `ProcessTab.py:2954`, `=0` `:2964` | backend, **via the information thread**: `PauseManager.pause_manager()` `backend/src/ffmpeg.py:52-54`, sampled in the 0.5 s loop `:142-152`; the render loop only asks `informationHandler.get_is_paused()` (`render_video.py:1825`, `ffmpeg.py:92-93`) | none — one byte | impossible (one byte); the cost is **staleness up to ~0.5 s** (`ffmpeg.py:152`), on top of the loop's 50 ms paused sleep (`render_video.py:2145`) |
| `/image_display<pid>` | 27-byte header `"<IHHBBBI d I"` + two slots, each `2 × w*h*3` bytes (result then original): `channel.py:34-59,353-355`; `DisplayChannel.py:92-107,228-230` | backend render thread only: `DisplayChannel.publish` `DisplayChannel.py:302-376`, from `RenderVideo._publish_display` `render_video.py:1508-1571` (called at `2008`) | app GUI, once per 33 ms tick: `DisplayReader.poll` `channel.py:521-581` via `DisplayBridge.poll` `display_bridge.py:354-359` ← `ProcessTab.py:3496-3521` | `seq` is written **after** the payload, so the newest complete slot is `(seq-1)&1` (`channel.py:258-264`); the reader re-reads `seq` after the copy and drops if it moved (`channel.py:569-571`; writer contract `DisplayChannel.py:45-47`) | **detected, not prevented**: a third publication can overwrite the slot being copied; the payload is discarded (`channel.py:570`), so the cost is a skipped frame, never a mixed picture. A refused format/size also answers `None` (`channel.py:543-544,558-559`) |
| `/seek_state<pid>` | 16 bytes, `"<dI"` = seconds (double) + generation (uint32) (`channel.py:61-64`) | app GUI: `DisplayReader.request_seek` `channel.py:590-596` | backend render thread: `SeekState.pending` `DisplayChannel.py:507-516` (baseline = generation at attach, `:499-500`), read in the render loop `render_video.py:1820-1824` | a generation change vs the last generation acted on; newest wins, one slot (`DisplayChannel.py:480-488`) | **no guard at all.** Neither side brackets the 12-byte read/write with a sequence check, so a torn read can pair new seconds with the old generation (press silently ignored) or old seconds with the new generation (wrong target acted on). Whether this has ever happened: **not recorded** |
| `/display_box<pid>` | 16 bytes `"<IHHHHBBxx"`: gen, req_w/req_h, real_w/real_h, state, flags (`channel.py:155-172`) | app GUI writes a REQUEST (`DisplayBoxWriter.announce` `channel.py:205-216`); backend answers READY/FAILED (`DisplayBoxState.answer` `DisplayChannel.py:456-462`, applied at `render_video.py:1573-1597`) | backend: `DisplayBoxState.pending` `DisplayChannel.py:442-454`, with a generation re-read guard (`:446-449`) | generation bump on each announcement; the writer acts once per generation (`:451-454`) | the backend refuses a record written while it unpacks (next frame boundary instead). **The app never reads the answer in production** — `answer()` appears only in tests (`tests/video/test_display_box.py:54,68,75,87`); the pane infers the real fit from the payload header instead (`channel.py:545-554`) |
| `/status_state<pid>` | 32 bytes `"<IIIffBB2xII"`: seqlock generation, frames, ETA, FPS, phase, engine, reuse counters (`channel.py:66-85`) | backend, from **two threads**: the render thread (`render_video.py:2097,2308-2315`) and the writer thread on encoder failure (`render_video.py:2245` ← `_run_writer` `:2247,2259-2264`); `StatusChannel.set` serialises with a `threading.Lock` (`DisplayChannel.py:578-605`) | app GUI, once per 100 ms readout tick: `DisplayReader.status` `channel.py:475-517` ← `ProcessTab._sync_render_status` `:3332-3387` | seqlock: generation odd while writing, next even written last (`DisplayChannel.py:585-605`; reader `channel.py:491-502`, up to 4 retries) | odd generation or one that moved → `None`, and the pane keeps the previous readouts (`ProcessTab.py:3336-3354`) |

The removed `/image_source<pid>` block survives only as history in a comment (`DisplayChannel.py:40-43`); no
`grep` hit outside it. The pair now rides in the display slot (`DISPLAY_FLAG_HAS_ORIGINAL`, `channel.py:52-57`).

Two contract details worth naming:

* **Publication is gated by a byte the reader owns.** The renderer publishes nothing when `wanted == 0`
  (`DisplayChannel.py:326-327`); the GUI writes that byte every picture tick (`ProcessTab.py:3517`) and the writer
  re-reads it *after* copying so the byte survives its header write (`DisplayChannel.py:367-369`). A forced (seek)
  frame bypasses the gate because the request itself is proof of a listener (`render_video.py:1526-1532`).
* **The frame's identity fields are in the header, not in the payload**: `seq`, media `time` (`-1` = unnamed), seek
  generation it answers (`flags` bit 0), and `original_index`, the source frame of the original half (`flags` bit 1)
  (`channel.py:36-57,275-311`).

---

## C. Thread crossings

| writer | reader | mechanism | risk |
|---|---|---|---|
| GUI (`pauseRender/resumeRender`) | backend info thread → render loop | 1-byte shm, sampled at 0.5 s | pause is not immediate; measured cadence is in code (`ffmpeg.py:152`), not a measurement of user latency |
| GUI (strip press) | backend render loop | 16-byte request struct, newest-wins | no torn-read guard (§B) |
| GUI (`announce_box`, every tick) | backend render loop | 16-byte record + generation | answer unused by the app (§B) |
| GUI (33 ms `_tick_display`) | backend render loop | `wanted` byte + `seq`/payload read | a 33 ms poll vs a faster writer → drops by design (`feed.py:7-14`) |
| backend render thread | GUI (33 ms poll) | display header+payload copy, then `picture_changed` **same thread** (`feed.py:53-56`, `display_bridge.py:354-359`) | a third publication during the copy → frame dropped (`channel.py:570`) |
| backend (render + writer threads) | GUI (100 ms tick) | status seqlock | a write in flight → previous readouts stay (`channel.py:491-502`) |
| backend stdout | render worker thread | `Popen.stdout.readline` loop (`render_job.py:419-424`) | none at the Qt level: the loop is a plain thread |
| **render worker thread** | GUI | plain Python fields, read by the 100 ms tick; `QTimer.singleShot(0, pane, …)` for the start hold (`render_job.py:620-633`) | see the field list below — the worker writes facts the pane reads with no lock |
| **render worker thread** | GUI-owned `QThread`s | direct calls: `host._stop_preview_playback()` / `host._stop_live_tail()` (`render_job.py:253-254`) → `TailBridge.stop` → `stop_and_wait()` (`file_bridge.py:296-306`), `FileBridge.stop` → `decoder.close()` (`file_bridge.py:385-396`) | a **join of a QThread from a non-GUI thread**, and decoder `close()` from it; any error is swallowed (`file_bridge.py:302-305,392-395`). Whether this ever blocked the render worker: **not recorded** |
| live tail `QThread` (`tail.py:668`, loop `:955-1069`) | GUI | `frame_ready` → lambda (`file_bridge.py:253-255`), documented as queued (`ProcessTab.py:5552-5556`) | pacing is kept in the tail thread by an explicit `DirectConnection` (`tail.py:960-967`) — measured 2026-12-03 that a queued hop froze the GUI |
| GUI → live tail loop | tail thread | `_seek_lock` + `_pending_seek` (`tail.py:768-775,812-815`), `_paused` bool (`:821-830`) | acknowledged as safe under the GIL (`tail.py:838-841`) |
| compare source decoder `QThread` (`compare.py:482-485`) | GUI | `_FrameRelay` (a `QObject` living on the GUI thread, `ProcessTab.py:129-165`); `trace` relayed too (`compare.py:489-493`) | the relay exists because a bound-method connection to the plain page runs in the emitting thread (`ProcessTab.py:129-137`) |
| finished-file decoder (**GUI thread**, no `moveToThread`: `file_bridge.py:352-358`) | GUI | `QMetaObject.invokeMethod(..., QueuedConnection)` self-pump (`decode.py:762-767`) | the pump runs wherever the object lives, i.e. on the GUI thread; the file explicitly relies on that (`file_bridge.py:352-355`) |
| `QThreadPool` poster decode (`sink.py:58-72`) | GUI | `_PosterSignals.ready` signal (`sink.py:52-55`) | a pool thread emitting into a torn-down sink is a recorded segfault (`sink.py:105-107`) |
| `QThreadPool` one-shot seek (`ProcessTab.py:3586-3597`) | GUI | `QTimer.singleShot(0, pane, …)` with the widget as context (`:3592-3595`) | epoch checked before painting (`:3607-3612`) |
| live tail thread, GUI tick, pool threads | the pane's telemetry file | module-level append writer, **no lock** (`telemetry.py:180-190,248-257`) | one `write`+`flush` per record, but several threads share the handle; interleaving of buffered writes is **not recorded** either way. The decoder's trace is deliberately a *signal*, because writing telemetry from its thread segfaulted the suite (`decode.py:112-115`) |

Where the render worker writes state the pane reads (all plain fields, no lock, no signal):

`max_value` (`render_job.py:337`), `isPreview`/`currentRenderOptions` (`:315-316`), `_preview_playhead`/`_preview_duration`
(`:324-325`, `:656-657`), `_source_crop`/`_source_crop_path` (`:438-442`), `_backend_last_error`/`_backend_reason`
(`:408-409,447,455-456`), `_gpu_name` (`:431`), `renderTextOutputList`/`renderLogLines` (`:470`, `:469`), `status` via
`setStatus` (a plain string field, `ProcessTab.py:1723`), `_render_started_mono`, `_log_status_rows`,
`_source_warm_tried`, `_render_failures` (`:491-493`), `_preview_paused` (`:656`), and the result-generation mint
`_next_result_generation()` (`:327` → `job.py:32-43`). The worker also calls `display().clear_pending()` (`:330`) and
`refreshQueueRows()` (`:504`), which does `widget.update()` — documented as safe from the render thread
(`ProcessTab.py:2585-2600`).

Not recorded anywhere in the tree: which thread runs `QRhiWidget.initialize()/render()`. Neither
`src/preview/widgets/video_preview.py` nor `src/preview/widgets/preview_renderer.py` mentions a thread (grep for
`thread`/`Thread` returns nothing), so the RHI pass's thread affinity is Qt's choice and is unnamed here.

---

## D. Transport

| module | hands what | to whom | identity available there |
|---|---|---|---|
| `transport/channel.py` | the layout + `DisplayReader` (poll → `QImage`, `media_time`, `seek_answer`, `original_index`, `seq`, `latest_seq`), the status reader, `DisplayBoxWriter` | to `PreviewFeed` and `DisplayBridge`, i.e. the GUI | the block's own ids: `seq`, header `time`, seek generation, `original_index` (`channel.py:274-323,521-581`) |
| `transport/feed.py` | one accepted picture + its identity (`seq`, `shown_time`, `shown_seek`, `original_index`), a drop count, the seek write | the pane, one tick at a time (`feed.py:44-56`) | `seq` proves "new", `time` says "which"; `seek_answer` says "which request" (`feed.py:7-15`) |
| `transport/decode.py` | `FrameRef(buffer, w, h, format, stride, pts, index, planes…)` (`frames.py:150-175`); `opened(duration,fps,frames)`; `seeked(t)` | whatever thread the decoder lives on (it owns no thread, `decode.py:9-12`) → `frame_ready` to the connected receiver | `pts` is **overridden by the renderer's `.srcpts` name** when present (`decode.py:512-518`), else the container PTS minus the file origin (`:506`); `index` is the frame's ordinal on the container's own grid (`:507-512`) |
| `transport/tail.py` | `FrameRef` in presentation order, media-time paced; `grew`, `error`, `seek_unavailable`, `reached_edge` | its own `QThread` loop → queued to the GUI | `_name_for(index)` returns the renderer's source time from the sidecar (`:489-506`); otherwise the container's PTS, origin-subtracted (`:301-310`) |
| `transport/telemetry.py` | one `key=value` line per event/second; a drain of the pane's own decisions | the pane's `preview-log.txt` (`:29-31,56-70`) | carries wall clock (`:238-245`) for joining with the backend's log, and a once-a-second `snapshot` line of the preview state's own numbers (`kind, duration, produced, played, playhead, finished, ticket.open, epoch`, `:14-17`) — its **reader** is `telemetry.parse` (`:212-235`) |

Identity at the source of truth, module by module:

* **The backend knows the most about a picture**: output counter (`frames_rendered`), the source PTS of the frame it
  drew (`getattr(frame,"pts")`, `render_video.py:1999-2001`), and the source frame index it hands the pair
  (`original_index=frames_rendered`, `:2008-2009`). All three are packed into the header, not into a struct with a name.
* **The tail knows the file's frame index and its PTS**, and can look up the renderer's own source name by index
  (`tail.py:489-506`). This is the one app-side producer that sees the same naming the backend wrote.
* **The finished-file decoder** gets its names from the same sidecar (`decode.py:212-214,510-518`), so file and tail
  agree on "what moment is this picture".
* **The pane's passport today is minted app-side, at the publication site**: `FrameRef(source, serial=page generation,
  seq, pts, index, path_key)` at `ProcessTab.py:554-556` and `:621-622` (type at `src/preview/frame.py:19-34`), with
  `serial` from `_result_generation` (`preview/use_cases/job.py:32-43`). Note there are **two classes named
  `FrameRef`** in the same package: the passport (`preview/frame.py:20`) and the decoder's picture
  (`transport/frames.py:150`). The passport never crosses the process boundary.

---

## E. The boundary a contract would need

1. Today the identity is minted on the **app side, at the pane** (`ProcessTab.py:554-556`): the backend contributes
   `seq`, `time_s`, `original_index`, `seek_generation` (`render_video.py:2008-2009`; `DisplayChannel.py:302-376`) and
   nothing else — no job serial, no path, no epoch.
2. The producers that could mint it at the moment of truth are exactly two: the backend render loop, which knows the
   output counter and the source PTS it is drawing, and the app decoders/tail, which know the file, the frame index and
   the PTS they decoded.
3. A core both sides could be described against cannot be an import: the backend has its own `src` package and its own
   interpreter (`rve-backend.py:6-7,209`; `constants.py:106,116-119`; `build.py:160-171`). It has to be a **file/format
   shipped into both trees** (the way the 27-byte struct is duplicated today) or a generated artifact — with one
   cross-side test, which does not exist now (`tests/video/test_display_channel.py` pins the app copy,
   `backend/tests/test_display_pair_publish.py` the backend copy).
4. Physically, the natural home is `backend/src/utils/` beside `DisplayChannel.py`, because the backend is the side that
   sees the write order (publish at `2008` precedes the queue+`.srcpts` at `2051-2052`), and the app-side copy would be
   the vendored one. The alternative (core in `src/preview/transport/`, vendored into `backend/`) reverses the
   dependency: the backend would then depend on the UI package's release cadence.
5. **The side that must carry an identity it does not carry today is the backend.** It has no notion of the app's
   epoch (`_result_generation`, `job.py:32-43`), the file's `realpath` (`preview/frame.py:26,33`), or the job/seek that
   requested the picture — and `seek_generation` is per-request, not an epoch (`channel.py:47-51`).
6. Consequence for the contract's two ends: the app end can mint the epoch (it is the only side that knows a new job or
   seek started), the backend end must mint the per-picture identity (output index + source time + the seek generation
   it answers) and must do so *before* the frame leaves `_publish_display`, since the header is the only thing that
   survives the boundary.
7. Anything not written into the header or the sidecar is unrecoverable on the other side: the display block has no
   room for a path and no field for a job id, and `original_index` is the render's own output-frame counter
   (`frames_rendered`), not the source file's decoded frame number (`channel.py:36-44`; `DisplayChannel.py:23-24`).

---

## F. What this recon did not verify

* No live run: every latency/cadence statement is a constant in the code, not a measurement (except where a measured
  date is quoted from a comment).
* Whether the unguarded seek struct has ever lost a press — **not recorded**.
* Whether `_stop_live_tail()`/`_stop_preview_playback()` called from the render worker ever deadlocked or blocked —
  **not recorded**.
* Which Qt thread runs the pane's RHI pass — **not recorded** in this tree.
* Whether an interpolated frame's display publication and its `.srcpts` line carry the same index — see `DONE.md`.
