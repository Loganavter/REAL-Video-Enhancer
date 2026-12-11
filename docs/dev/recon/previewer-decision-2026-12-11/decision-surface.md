# Recon 1 — the decision surface: every place that decides what the pane may show

Read-only recon of `REAL-Video-Enhancer` at `686588e7` (clean tree). Every claim below is a `file:line` in this
clone; nothing is inferred from module docstrings alone where the body contradicts them (see B8, C9).

**Why `REPORT.md` is not this file.** `.agent/PLAN.md` asks for `REPORT.md`, but `git ls-files REPORT.md` reports a
**tracked** repo document (the Logs-block emitter audit) and the tree is clean. Writing there would be a doc edit and a
dirty tree, both forbidden by the mandate; the supervisor was asked by mail (`.agent/mail/outbox/001.md`) and this
report is written beside it instead.

Scope actually audited: `src/preview/**` (owner, inputs, engine, shadow, sink, host, display_bridge, file_bridge,
queue_pane, pair, source_register, facts, use_cases/*), `src/ui/tabs/ProcessTab.py`, `src/preview/widgets/video_preview.py`,
plus one writer-side gate in `backend/` (A42) because it is the last thing that can stop a feed picture existing.
Not audited: `src/preview/controls.py`, `timeline.py`, `compare.py`'s drawing, `session.py` internals, the backend
render loop beyond that gate.

---

## A. Decision sites

`file:line` | reads | answers | **what it would answer if its fact were one event old**

### Ownership (who is allowed to paint at all)

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A1 | `src/preview/inputs.py:112-130` | 11 booleans + 6 objects, each read once (`queue.inputs()` at :74, `_live_tail`, `_preview_decoder`, `_display.attached`, `renderProcess.poll()`, `_preview_paused`, `_display_seek_pending`, `_pane_panning`) | the frozen `PreviewInputs` the policy may look at | the whole snapshot is a photograph of the GUI thread; a pause, a selection or a job end landing after it is answered one picture late. `rendering` is read here **and again** in A21, which is the page admitting this is not enough |
| A2 | `src/preview/owner.py:112-124` | `queue_owns/queue_has_item/queue_is_live_job/rendering`, `has_finished_decoder`, `has_tail`, `display_attached/is_preview` | `kind` — which object is this pane's clock/painter | a queue selection landing after A1 leaves `kind=LIVE_TAIL` for one frame, so the tail paints over the item just selected |
| A3 | `src/preview/owner.py:126-154` | `display_attached`, `is_preview`, `has_tail`, `paused`, `seek_pending`, `panning`, `rendering`, `has_finished_decoder` | `may_paint`, `may_want`, `may_seek_any` | a pan starting after the snapshot lets one full-size upload paint a picture the eye is not looking at (the gesture rule at :143 is one event late by construction) |
| A4 | `src/preview/owner.py:139` | `has_tail and not paused` | export: the feed paints unless a *playing* tail is the timeline | a pause toggled between the tail's check and the feed's publish admits both painters for one frame — the two-painter race the line exists to stop |
| A5 | `src/preview/owner.py:142` | `seek_pending` | preview: the feed may paint **only** the frame a press asked for | a press answered in this tick clears `seek_pending` after the snapshot, so a tail frame in the same tick paints over the answer; cleared one tick earlier and the answer itself is refused |
| A6 | `src/preview/owner.py:166-172` | the same snapshot | `clock` (transport) and `surface` (who may take the picture) | a hand-over landing after the snapshot names the previous owner's clock, so the transport drives the wrong object for one decision |

### The engine (adopted in shadow, performing admission)

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A7 | `src/preview/engine.py:402-408` | `state.serial`, `state.source`, `event.serial`, `event.source`, `state.queue_empty` | passport: same epoch **and** same source | engine state moves only on events (`OwnerNamed` at `ProcessTab:1915-1936`, `TabChanged`/`JobFinished`, `SerialMinted` at `render_job.py:681`), so a tab switch or a hand-over one event behind refuses the new painter's first frame and admits the old painter's last one |
| A8 | `src/preview/engine.py:409-421` | `state.paused`, `open_frame`, `loan_pending`, `loan_source` | held pane: one frame per ask — **for FEED only**; tail/file/queue paint while held (`:414-419`) | a `SourceOpened` event one frame old admits one extra decoder picture over a held pane |
| A9 | `src/preview/engine.py:422-433` | `event.seek_answer`, `state.loan_seek`, `loan_target`, `half_frame` | is this publication the answer to the open ask (exact generation equality) | a re-ask (new generation) landing after the picture was produced makes that picture "an answer to an older ask" — refused, exactly the case `_renew_start_loan` documents (`display_bridge:463-468`) |
| A10 | `src/preview/engine.py:439-446` | `state.has_picture/moment/picture_serial`, `event.moment/serial`, `half_frame` | moment monotone within the epoch; a mint resets the baseline | the baseline is the engine's `moment`, updated only on admitted frames: a picture the page admitted but the engine refused does not move it, so the next picture is judged against a moment the pane never showed |
| A11 | `src/preview/engine.py:477-491` | `event.served/serial/target_s/seek`, `state.paused` | a served press mints the next epoch; a refused press is a no-op | the page mints *inside* the route (`seek.py:122-126`, `:219`, `:297`) before the `Press` event arrives (`ProcessTab:5339`), so a frame published in between carries the new number while the engine still holds the old one |
| A12 | `src/preview/engine.py:599-621` | `state.moment`, `state.source`, `event.readable` | a finish hands the pane to the file **at the moment the picture stood** | the moment is the last frame the engine *admitted*, not the last the tail *published*; the hand-over's ask then names a moment behind the pane's, and the finished file's first frame is refused by A10/A51 |
| A13 | `src/preview/engine.py:82` | — | "nothing imports this module yet" | **false today**: `host.py:172-186` (`decide`) and `ProcessTab:1981-1995` import/route through it, and its verdict is enforced at `display_bridge:388-396` and `_pane_result:540-545` |

### The sink (the one presenter)

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A14 | `src/preview/sink.py:128-138` | the page callable `_active_picture_source` | the one name a picture must carry | the name it logs as "changed" may already be gone; the `pane owner` line describes the previous decision |
| A15 | `src/preview/sink.py:165-177` | A14 | may this producer present **now** | a producer whose ownership ended this event is still counted as refused/active for one picture; the drop line names the old `active` |
| A16 | `src/preview/sink.py:179-206` | A15 + `frame.serial` + `_page_serial()` (`:208-216`) | may **this picture** land: named source, epoch match | the epoch is read at commit, not carried from production: `FrameRef` is built from `_result_generation` at `ProcessTab:546` and compared to a *second* read at `:191`. A mint between the two paints a picture into the wrong epoch |
| A17 | `src/preview/sink.py:239-267` | `path`, `_current_source is None`, `_poster_failed`, `_poster_pending`, `POSTER_AFTER_S` | should the local frame-0 fallback be decoded | nothing painted *yet* is not nothing *soon*: a source that painted 1 s ago and is quiet now re-arms the poster (the gate is `_current_source`, which a `clear()` nils) |
| A18 | `src/preview/sink.py:269-283` | `_cleared`, the decoded image | may a late poster paint | a clear landing during the decode drops it (correct) but leaves `_poster_at` untouched, so the same path is not retried until a **new** path arrives (`:252-259`) — the "poster completing after a clear" window |
| A19 | `src/preview/sink.py:285-297` | `_cleared`, `_current_source`, `_poster_frame` | paint the fallback with the poster's own passport | POSTER is not in `SOURCES` (`:49`), so this picture bypasses A15 by design: a second admission path for the one source that is not a source |
| A20 | `src/preview/sink.py:225-231` | the page's explicit clear | the only emptying | `_cleared` is a latch with no event; the next real picture clears it at `:202` before the page has decided it should |

### The page's routes

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A21 | `ProcessTab:645-664` `_owner_table_source` | `owner_of` snapshot **and a second `poll()` at :652-653`** | the owner table's painter as a sink source name; FEED only while `may_paint and rendering` | the second read is the page distrusting A1: a job that just ended says "still rendering" to A1 and "gone" here (or vice versa), and this is the site that decides which one wins for the next frame |
| A22 | `ProcessTab:1981-1995` `_decide_frame` | `_shadow` presence, `_result_generation`, `moment` | the engine's verdict, or `None` = "this page has no presenter" | `None` is the fallback switch (C4): whether the engine exists is read per call, so a page mid-construction (or a harness tab) silently uses the older gates |
| A23 | `ProcessTab:2007-2034` `_active_picture_source` | engine `state.source` first, else A21; **FEED re-ANDed with `may_paint` at :2032** | the name the sink must match | two answers to one question, ordered by a `None` check: whichever is one event stale becomes the pane's painter. This is the site the `engine mismatch` line exists to watch |
| A24 | `ProcessTab:2045-2060` `_commit_result` | the pane handle, the image | one QImage into `set_result` | exceptions are swallowed (`:2059`), so a refused commit is indistinguishable from a painted one at this level |
| A25 | `ProcessTab:2062-2082` `_commit_result_planes` | the pane setter, **`_result_generation` re-read at :2074** | one YUV picture into `set_frame_planes` | a third read of the epoch in the same picture's path (A16 already read it twice) |
| A26 | `ProcessTab:519-569` `_pane_result` | `_queue_field_is_empty`, engine verdict (unless `decided`), `_result_generation`, sink presence | is this picture allowed to reach the pane (QImage) | every fact here is read at publication, so a queue selection landing after the producer's callback is answered by the *old* field for this picture |
| A27 | `ProcessTab:600-642` `_pane_result_planes` | the same set, **without the `decided` skip** | the same question for a YUV picture | a duplicate of A26 that asks the engine on the display path too — safe today only because the display commit passes QImage (`_display_commit:777-789`), i.e. the duplication is latent, not exercised |
| A28 | `ProcessTab:442-462` `_queue_field_is_empty` | `_queue_pane_owns`, `_queue_pane_path`, `_queue_pane_decoder`, **a second `poll()`** | may the pane be emptied / must a picture be refused | a requeue or a selection landing after the read is answered by the previous field; the second poll is A21's pattern again |
| A29 | `ProcessTab:4993-5043` `_clear_pane` | the pane handle, `_sink` | the explicit empty (sink + pane + pair) | a frame in flight is not stopped by it — the sink's `_cleared`, the pane's `_result_generation` and the tail's `_live_tail is None` are the three things that must each refuse it (A18, A51, A45) |
| A30 | `ProcessTab:3876-3897` `_show_unprocessed` | the press target | paint the dark plate and **park** the moment | the parked moment is a fourth kind of "wanted": it is re-asked by `_reask_parked_moment` when the produced edge reaches it, so a press past the band is a request the renderer never received |
| A31 | `ProcessTab:3600-3625` `_paint_fast_frame` | `_result_generation` vs the generation captured when ffmpeg was launched | may the one-shot still paint | a mint during the ffmpeg run drops the still (`seek one-shot dropped reason=epoch`) and the press closes on the decoder instead |
| A32 | `ProcessTab:5171-5178` `sink_accepts` | `_sink` | the sink's answer, `False` on any exception | an exception in the policy is read as "no painter", i.e. the same value as a decision — a swallowed error refuses quietly |
| A33 | `ProcessTab:5542-5590` `_on_preview_frame` | `_owner_of`, `_sink`, `source` from the connection | may a tail/file frame paint, and which follower gets it | the name travels with the signal (`:5561` fallback), so a queued frame keeps its producer — but the owner snapshot is taken at **delivery**, not at production |
| A34 | `ProcessTab:3296-3299`, `3315-3324`, `3496-3521` | `pane.isVisible()`, `may_want`, `bridge.installed()` | may the renderer be asked for a frame, and is one polled | `may_want` is a permission to *pay* for a picture nobody may paint; one event stale and the renderer stages for a hidden/held pane (cost, not corruption) |

### Display chain

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A35 | `src/preview/display_bridge.py:363-413` `present` | `_decide_frame` verdict first, else `policy.accepts(FEED)` + `holding` + `pending` + `picture_answers_seek()` | may this display picture land | the `else` branch re-states in the page what the engine states in A7-A9; whichever exists decides, and `None` is what selects it |
| A36 | `src/preview/display_bridge.py:187-227` `picture_answers_seek` | `shown_seek`, `_seek_generation` | does this picture answer the ask — **`answer >= wanted`** | differs from A9's **`==`** (B4); a page with no engine accepts an answer to a *superseded* ask, an engine page refuses it |
| A37 | `src/preview/display_bridge.py:417-430`, `460-500` `ask`/`_renew_start_loan` | `_display_loan_fraction/_at/_asks/_paid`, `currentFrame > 0`, `_press.open`, `_seek_pressed_at` | re-ask the held pane's one frame, at most 3 times, 1 s apart | `_display_loan_paid` is set at A35's commit, so a re-ask already written can supersede its own answer |
| A38 | `src/preview/transport/feed.py:177-224` `_accept` | reader `seq`, `media_time`, `seek_answer`, `original_*` | which picture is "the newest", and its identity | identity is pinned at accept (`:195`), so a later publication cannot rename it — but `_taken` (read vs unread) makes the same picture a "drop" or not depending on poll timing |
| A39 | `src/preview/transport/channel.py:275-291`, `533` | header flags/payload | the picture's media time and the seek generation it answers | the reader reports the **slot** it last accepted; a publication landing between the header read and the copy is the next poll's picture (documented at `:317-322`) |
| A40 | `src/preview/transport/feed.py:142-175` | the block's `wanted` byte | is the pane asking at all | the chain's `wanted` is written by A34 and re-read by the writer (A42); one event stale and the renderer stages one picture for a pane that stopped asking |

### File followers and the queue

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A41 | `src/preview/file_bridge.py:309-323` `TailBridge.on_frame` | `_live_tail is None`, `_tail_origin_logged` | is this queued tail frame still owned, and what is its content time | a tail stopped at the job's end can deliver a frame it emitted before the stop; the `None` check is the only thing refusing it |
| A42 | `src/preview/file_bridge.py:407-411` `FileBridge.on_frame` | `_preview_decoder is None` | same, for the finished file | a closed decoder's queued frame is dropped here and refused again at A16/A51 — three gates, one picture |
| A43 | `src/preview/file_bridge.py:152-207` `_on_frame` | the frame, the hold, `renderProcess.poll()` | commit, playhead, `_pane_moment_known`, `Painted` | the playhead is written **after** the commit (`:160`) and `_compare_playhead` prefers the pane's own time (`ProcessTab:5465-5477`), so the two clocks agree only after the fact |
| A44 | `src/preview/queue_pane.py:514-520` `_may_paint` | `facts.has_sink` → `sink_accepts(QUEUE)` else `owns()` | does this queue picture still have a painter | `owns()` is a raw flag while every other decision reads `kind` (A2) — two spellings of "the queue tab is the pane's owner" |
| A45 | `src/preview/queue_pane.py:447-467`, `492-512` | A44, then `show_picture` | paint the decoder's frame / the one-shot still | the still path (`seek.py:229-236`) paints through the same gate, so a press answered by `ffmpeg -ss` is admitted by A44 while the decoder that will follow is admitted by A33's sink name |
| A46 | `ProcessTab:5042-5050` `show_picture` | the pane API | the queue's publication point | identical to A26 but reached through the controller; the queue is the only producer with a second entry into the same funnel |

### The pane's own gate

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A51 | `src/preview/widgets/video_preview.py:319-363` `set_result`/`_result_refusal` | the result's `generation`/`moment`, `_result_generation`, `_result_moment`, `source_half_frame_s()` | may this result enter the widget | the moment baseline is the last **accepted** picture; a mint (`:419-430`) resets it, so a late frame of the new epoch is compared against nothing |
| A52 | `src/preview/widgets/video_preview.py:384-460` `_accept_result` | generation vs `_result_generation`, the delta of consecutive moments | the pane's clock, the learned cadence, the pair's halves | the cadence is learned from the last two paints; one event old and the source tolerance (`source_half_frame_s`) is the previous clip's |
| A53 | `src/preview/widgets/video_preview.py:709-753` `set_source` | snapshot generation/moment, `shown_moment()`, `_pair.cleared` | does the compare's source half belong here | after a clear `shown_moment()` is `None`, so the moment check cannot run — the `_pair.cleared` latch is the only guard (the 2026-11-27 hole, fixed by a flag) |
| A54 | `src/preview/widgets/video_preview.py:755-770` `set_original` | the same guards | the legacy adapter | it re-derives the generation from the pane, i.e. it trusts the caller's picture to be the current epoch |

### Compare and seek (what moment is being asked for)

| # | site | reads | answers | one-event-old |
|---|---|---|---|---|
| A55 | `src/preview/pair.py:264-335` `paint` | pending result/source, `_committed`, `_hold_started`, `_source_alive`, `_lone_result` | pair / hold / lone half | the hold's deadline is wall clock (`MAX_PAIR_STALE_S`), so a source that arrives just after it is a picture the pane already replaced |
| A56 | `src/preview/pair.py:429-435` `_pairs` | both halves' `generation` and `moment`, `_tolerance` | are these two halves one moment | `_tolerance` is set "before every decision" by the pane; one event stale and a neighbour is either accepted or a true pair refused |
| A57 | `src/preview/use_cases/present.py:34-50`, `314-338` | `shown_moment()`, the register, `sink_source()` | which source picture the pane shows (or a gap) | the poster question is asked of the sink (`current_source`), not of the pane, so a picture the sink painted and the pane refused still suppresses the compare half |
| A58 | `src/preview/use_cases/supply.py:224-305` | register contents, `paused`, the playhead's motion, the ask budget | what moment to decode next | eight branches over "strict/covered × moving/paused × before/after"; each is a clock assumption that is one event old the moment it is taken |
| A59 | `src/preview/use_cases/seek.py:193-207`, `261-273`, `274-290` | the target, `edge_s`, `live.produced_seconds`, `isPreview`, `may_seek_any` | which route takes a press, or the grey band refuses it | the produced band is computed from `currentFrame/max_value` **and** the tail's own edge (`:257`) — two edges for one band (B6) |
| A60 | `src/preview/use_cases/transport.py:86-160` | `paused`, `_playback_tail`, the three owners | the pause's effect on each owner | the effects run against the owner that existed when the signal was emitted; a hand-over in between leaves the new owner playing |
| A42b | `backend/src/render_video.py:1526` | `channel.wanted()` | may the renderer publish a feed picture at all | the writer's `wanted` is the pane's (A34/A40); a stand-down written after the writer's read publishes one more picture |

---

## B. Duplicates

| # | pair | the shared question | divergence |
|---|---|---|---|
| B1 | `sink.accepts` (`sink.py:165-177`) ↔ `display_bridge._OwnerPolicy.accepts` (`display_bridge.py:49-50`) | may this producer paint | they are the same two lines (`owner_of(inputs_of(host)).may_paint`) under two names; the bridge's version exists only for a page with no sink, and it re-reads the page instead of asking A14 |
| B2 | `ProcessTab._active_picture_source:2032` ↔ `sink.py:165-177` | may the FEED paint | the page ANDs `may_paint` into the *name*, then the sink asks the policy again for the same picture: `may_paint` is consulted up to three times per display frame (owner → name → sink) |
| B3 | engine rule 1 (`engine.py:407`) ↔ sink's source gate (`sink.py:173-175`) | is this picture from the pane's painter | same question, two state stores: `engine.state.source` (event-driven) and `sink.active_source` (callable, which itself reads the engine — so agreement is by construction until A23's fallback fires) |
| B4 | engine answer rule (`engine.py:427-430`, `==`) ↔ `display_bridge.picture_answers_seek` (`:219-226`, `>=`) | does this picture answer the ask | **two different inequalities for one question**; the `>=` one is only reached when the engine returns `None` (A22) — so the divergence is latent on shipped pages and live on harness ones |
| B5 | `_pane_result:532` ↔ `_pane_result_planes:604` ↔ `queue_pane._may_paint:514` ↔ `owner.py:112` | may the empty queue field paint | four answers: two module helpers, one controller method, one policy branch. `_queue_field_is_empty` re-reads `poll()` and does not know about `_queue` (the controller is the field's one writer per `inputs.py:68-72`) |
| B6 | `facts.reach_seconds` (`facts.py:77-96`) ↔ `owner.may_seek_any` (`owner.py:150-154`) ↔ `seek._past_the_produced_band:76-88` ↔ `seek.py:257-260` | how far may a press reach, what has been produced | the docstring at `owner.py:151-154` claims one authority; the seek route recomputes the band from two different edges (`currentFrame/max_value` and `tail.produced_seconds`) and then checks the band twice in the same call (`:195`, `:261`) |
| B7 | `ProcessTab:442-462` ↔ `inputs.py:83` | is there an item in the queue field | `queue_has_item = path or decoder` from the controller vs `path or decoder` from the page's raw fields — the same rule twice, one reading the controller, one the legacy attributes |
| B8 | `ProcessTab:2062-2082` ↔ `sink._page_serial` (`:208-216`) ↔ `_pane_result:546` | which epoch does this picture belong to | the epoch is read three times per YUV picture (`:616` FrameRef, `:2074` commit, `sink:191` compare); only the sink's read is authoritative |
| B9 | `pair._pairs` (`:429-435`) ↔ pane `set_source` (`:734-740`) ↔ `present.paint_publication_pair:274-280` | are these two pictures the same moment | three tolerances: pair's `_tolerance` (set from the pane), the pane's `source_half_frame_s()`, and present's `_source_half_frame_s` (which falls back to the **tab's** `_source_tolerance`). Same number in practice, three owners |
| B10 | `_on_preview_frame:5574-5584` ↔ `sink.accepts` | may a tail frame paint | the `else` branch is a hand-written copy of the sink's two gates for pages with no sink (`may_paint` and `kind in (NONE, QUEUE_FILE)`) — a fourth spelling of "the feed wins" |
| B11 | `render_job.py:385-391` ↔ `owner.may_paint` (`owner.py:136-139`) | should this job start a tail at all | the job start asks `isPreview or not may_seek_any`; the policy says a playing tail stands the feed down. Same rule, opposite directions, two owners — the reason a completed export can end up with both a tail and an attached block |
| B12 | `_display_commit:831-832` reads `_display_seek_pending` **inside** the commit callback ↔ `display_bridge.present:411` clears it **after** the commit | may this press be closed | ordering, not equality: the settlement works only because the flag is still set during the commit. Reorder (an engine-first clear) and every display press silently stops closing |
| B13 | `_pane_result:540-545` (skips the engine when `decided`) ↔ `_pane_result_planes:610-615` (never skips) | ask the engine once per picture | the display route passes `decided=True`; the planes route cannot, so the same picture would be judged twice if a planes producer ever used it |
| B14 | `seek.py:209` (`tab._queue_pane_decoder`) ↔ `inputs.py:74` (`queue.inputs()[4]`) | which decoder owns the queue pane | the seek route reads the raw page attribute the adapter stopped trusting — the "read once" contract is broken only here |

---

## C. Fallbacks

| # | `file:line` | why it exists | what would remove it |
|---|---|---|---|
| C1 | `sink.py:88-90`, `208-216` | `current_serial=None` keeps "the pre-passport behaviour" for a host with no epoch | require the epoch: every page has `_result_generation`; the `None` branch exists for duck-typed hosts only |
| C2 | `sink.py:285-297` (+ `:49`) | POSTER is not a real source, so the policy gate would refuse it | one source list including POSTER, and let the policy answer "poster only while nothing painted" |
| C3 | `host.py:172-186` | `decide` returns `None` = "there is no engine on this page, the caller must fall back to its own gates" | make the engine mandatory (it can be constructed for any page — `host.py:99`) and delete `None` |
| C4 | `ProcessTab:540-545`, `610-615` | the caller's own gates when the verdict is `None` (C3's other half) | same as C3 |
| C5 | `ProcessTab:654-659` | "after the job the block may still be attached and the owner still says the feed may paint, but the process that wrote it is gone" | `rendering` already in the snapshot (A1); the fallback is a second read, not a missing fact |
| C6 | `ProcessTab:2034` | the engine's name falls through to the owner table when the engine names `none` | name "nobody" as a value and let the sink refuse, instead of `None` meaning "ask the table" |
| C7 | `ProcessTab:5574-5584` | no sink → hand-written `may_paint`/`kind` gates | the sink is built on first use (`host.py:135-139`); a page without one never painted anything |
| C8 | `ProcessTab:563-569`, `639-642`, `2056-2058`; `file_bridge.py:111-113`, `122-125`; `present.py:121-128`; `transport.py:336-342`; `video_preview.py:755-770` | `set_frame`/`set_original`/`setPixmap` adapters for panes and hosts "from before the API" | one pane API (`set_result`/`set_frame_planes`/`set_source`); the raster `ImageLabel` path is the only real second consumer |
| C9 | `engine.py:82` | "this wave does NOT wire it into `ProcessTab` … nothing imports this module yet" | already stale: it is imported and enforced (A13). Delete the sentence or the shadow framing, or the next reader will treat the engine as inert |
| C10 | `ProcessTab:1847-1861` `_preview_sink` | lazily built "once the page handles exist"; the refusal reason is wired only if it is not already set | construct it with the host; the lazy build is why every route needs `getattr(page, "_preview_sink", None)` and a `None` branch |
| C11 | `ProcessTab:681-705` `_bridge_for`/`_follower_for`, `display_bridge.py:75-101` `host_backed`, `file_bridge.py:46-49`, `129-148` | "a hand-built harness tab has plain fields instead of a bridge; give the same rules a view over them" | build the real object on the harness tab too (they are plain `QObject`s) — the `_field`/`_set`/`_host_backed` triple is the second implementation |
| C12 | `inputs.py:72-82` | a page double without a controller still answers the four queue fields directly | one reader (`queue.inputs()`) and a constructor for test doubles |
| C13 | `render_job.py:627-633` | "a harness double: there is no second thread", so the hold is applied inline | the same `QTimer.singleShot` with a null context works on any thread with an event loop |
| C14 | `display_bridge.py:49-55` `_OwnerPolicy` | "the sink-less half of `policy_source()`" — the page used to spell this inline | one policy object that is a sink or a table, not two types with one method each |
| C15 | `sink.py:121-122`, `250`, `272-274` | `_cleared` latch so "a late poster must not paint the empty field" | state the pane's emptiness as an epoch (a clear mints) instead of a boolean a second path must respect |
| C16 | `ProcessTab:488-497` (`_pane_is_panning` → "a double whose pane cannot say is 'not panning'") and `:500-507` | the gesture is mirrored into `_pane_panning` rather than passed as an argument | pass the gesture with the frame decision (it is a widget read, so it belongs at the call site that already runs on the GUI thread) |

---

## D. Numbers

**Booleans × modules × sites.** Counting *distinct predicates that must all hold for one picture to paint*, not lines:

| route | predicates | count |
|---|---|---|
| display feed (export, held) | chain attached (A40) · queue field non-empty (A28) · engine serial (A7) · engine source (A7) · engine loan pending/source (A8) · engine seek equality (A9) · engine moment (A10) · sink names feed (A15/A23) · sink serial (A16) · pane generation (A51) · pane moment (A51) | **11** |
| tail / finished file (preview) | queue field · engine serial · engine source · engine moment · sink source · sink serial · follower still open (A41/A42) · pane generation · pane moment | **9** |
| queue item | `_may_paint`/sink source (A44) · queue field · engine serial · engine source · engine moment · sink serial · pane generation · pane moment | **8** |
| poster | `_current_source is None` · `_cleared` · not failed · 1 s elapsed (A17-A19) | **4**, and it bypasses the policy |

Distinct predicates across routes: **11** (`queue_owns`, `queue_has_item`, `queue_is_live_job`, `queue_has_decoder`,
`has_tail`, `has_finished_decoder`, `display_attached`, `is_preview`, `rendering`, `paused`+`seek_pending` as one loan
pair, `panning`) plus 5 identity predicates (`serial`, `source`, `generation`, `moment`, `seek_generation`) = **16**.

Modules owning them: `owner.py` (+`inputs.py`) · `engine.py` (via `shadow.py`) · `sink.py` · `display_bridge.py` ·
`ProcessTab.py` (module helpers + routes) · `widgets/video_preview.py` = **6 on the paint gate**, plus `pair.py` and
`use_cases/present.py` owning the compare half and `use_cases/seek.py` owning the reach = **9 in the decision surface**.

Sites in table A: **57 rows**, 17 files (`inputs`, `owner`, `engine`, `sink`, `display_bridge`, `feed`, `channel`,
`file_bridge`, `queue_pane`, `ProcessTab`, `video_preview`, `pair`, `present`, `supply`, `seek`, `transport`,
`render_video`). Duplicates in B: **14**. Fallbacks in C: **16**.

**The three windows I would fix first.**

1. **`seek_pending` — five readers, three writers, no event** (`inputs.py:123` → `owner.py:142`; `display_bridge.py:387`
   and `:401-405`; `seek.py:389`; `display_bridge.py:411`; cleared again at `transport.py:95`; read **inside the commit
   callback** at `ProcessTab:831-832`). It is simultaneously (a) the preview's feed permission, (b) the held pane's
   refusal of streamed frames, (c) the route trigger that parks the transport, (d) the condition that closes a press,
   and (e) the loan's arming flag. Every one of the "flicker" commits in the docstrings is a place where two of those
   five disagreed for one frame, and the one-event-old answer is always "the other producer paints".
2. **Two names for one painter** — `engine.state.source` (`engine.py:407`) versus the live owner table
   (`ProcessTab:2036-2043`), reconciled at `_active_picture_source:2019-2034` by a `None` check. An event-driven name
   and a computed name are compared nowhere; the sink simply uses whichever is available. A tab switch, a job end or a
   queue row filling is one event old on the engine side, which is exactly the `frame engine=refuse page=admit` line
   the code quotes (`ProcessTab:1920`).
3. **Three moment baselines** — engine `state.moment` (`engine.py:446`, only moves on **admitted** frames), pane
   `_result_moment` (`video_preview.py:359-363`, reset on every mint at `:419-430`), and the sink, which has **no**
   moment gate at all (`sink.py:179-206` compares the epoch only). The same late frame can be legal for one, illegal
   for another, and invisible to the third; the documented "poster after a clear" (A18) and "hand-back asks for the
   moment it stood on" (A12) are both this window.

---

## E. The minimal predicate

A picture may paint iff **one value travels with it from the producer to the pane** — `(source, epoch, target_moment)`,
minted where the picture is produced — and that value **equals the pane's single current decision**, read once at
commit, with the additional rule that the picture's content time is not behind the moment the pane already shows by
more than half a frame *of that epoch*.

In words: *the pane has exactly one (who, which run, which moment) triple, and a picture paints only if it was made for
that triple; a hold, a loan, a pan, an empty field, a queue hand-back and a poster are not extra permission checks but
the different values that triple can take, and an epoch change is the only thing that resets the "behind" baseline.*

If that held at every paint, then A2/A3 (owner), A7-A10 (engine), A14-A16 (sink), A21-A23 and A26-A28 (page gates),
A35-A36 (bridge), A44 (queue) and A51-A52 (pane) all become the *same* comparison read from one place, and the
one-event-old column becomes empty by construction: a stale fact can no longer answer differently at two sites,
because there is only one site. What does **not** collapse, and must stay explicit, is the producer side — which
route can serve a moment at all (`seek.py`, `facts.reach_seconds`, `supply.py`'s decode ladder) — because that is a
statement about what exists, not about what may be shown.
