# Recon 2 — the producer surface: every asynchronous source of a picture, and its timing

RESEARCH ONLY. Tree: `/home/jorj/.cache/opencode/clones/rv-arch-producers/REAL-Video-Enhancer`
at `686588e7` (clean). No commits, no code or doc edits. Every claim below cites `file:line`;
where the tree has no answer I write **not recorded** rather than infer.

---

## 0. The one funnel (needed to read the tables)

Every picture, whatever produced it, passes the same three gates in the same order. This is the
shape the rest of the report is about.

1. **The engine's `FrameArrived`**, built by `ProcessTab._decide_frame` (`src/ui/tabs/ProcessTab.py:1981-1994`)
   and adopted at the picture's own funnel — `decide(...)` is called in `_pane_result`
   (`ProcessTab.py:540-545`), `_pane_result_planes` (`ProcessTab.py:609-614`) and inside the display
   bridge (`src/preview/display_bridge.py:388-396`). A `False` verdict returns before anything paints.
2. **The sink's `present`** (`src/preview/sink.py:179-206`): the policy name must equal the source
   (`accepts`, `sink.py:165-177`), then `frame.serial` must equal the page's `_result_generation`
   (`sink.py:190-201`).
3. **The pane's `set_result`** (`src/preview/widgets/video_preview.py:319-351`): a generation *older*
   than the one on screen is refused (`video_preview.py:355-356`); within one generation a `moment`
   older than the standing picture by more than `source_half_frame_s()` is refused
   (`video_preview.py:359-362`, half of the pane's learned result cadence, `video_preview.py:365-372`).

The passport is `FrameRef(source, serial, seq, pts, index, path_key)` (`src/preview/frame.py:19-34`).
**`serial` is assigned by the consumer, at delivery**, in `_pane_result` (`ProcessTab.py:546`) and
`_pane_result_planes` (`ProcessTab.py:616`) — never by a producer. That single fact drives most of
what follows; see §C.

The "picture's own moment" written into the page is `_preview_playhead`, set by the follower on every
painted tail/file frame (`src/preview/file_bridge.py:160`) and by the queue pane on its own commits
(`src/preview/queue_pane.py:502-506`).

---

## A. Producers

Five real producers plus one fallback and two non-frame writes. "Transport" is the Qt signal or the
call that carries the picture; "sink" is the object whose method the page's slot ends in.

| # | Producer | Emitter (file:line) | Transport | Identity the picture carries (and where assigned) | Guard before it paints |
|---|---|---|---|---|---|
| 1 | **Export display feed** (the renderer's composited frame in the display block) | writer is the backend; GUI side `PreviewFeed.picture_changed = Signal()` (`src/preview/transport/feed.py:56`), emitted from `PreviewFeed._accept` (`feed.py:224`) | polled on the picture clock `PICTURE_TICK_MS = 33` (`ProcessTab.py:3403`, timer `3405-3415`, `_picture_tick` `3417-3435` → `_tick_display` `3502-3520` → `DisplayBridge.poll` `display_bridge.py:354-359`) → direct signal to `_on_display_frame` (`ProcessTab.py:3523`, connected at `3271`) | `seq` (publication counter, per pass, read in `feed.py:190-195` from `DisplayReader.seq`), `media_time` (writer's stamp, `feed.py:201-205`), **`seek_answer`** — the seek generation this picture answers, read from the same header unpack (`channel.py:521-533`) | engine `FrameArrived(FEED, …, seek_answer)` at `display_bridge.py:388-389`; the held-pane loan: `picture_answers_seek` requires `answer >= wanted` and `None` (streaming) fails closed (`display_bridge.py:208-225`); then sink (`_pane_result` `decided=True`, `ProcessTab.py:546-560`) |
| 2 | **Live tail** (the still-growing preview output file) | `TailReader.frame_ready = Signal(object)` (`src/preview/transport/tail.py:92`), re-emitted by the loop thread `LiveTailThread.frame_ready` (`tail.py:687`) in `_hand_on` (`tail.py:913-917`) | queued cross-thread signal, connected to `_on_preview_frame(frame, source=TAIL)` in `TailBridge.ensure` (`src/preview/file_bridge.py:255`) | `pts` = **content** time (file pts − the file's own first timestamp, `tail.py:305-319`, `tail.py:551-552`) and `index`. No file, job, pass or decoder identity | sink source name (`ProcessTab.py:5563-5575`); `TailBridge.on_frame` refuses only while `_live_tail is None` (`file_bridge.py:312-313`); engine `FrameArrived(TAIL, …)` (`ProcessTab.py:540-545`, `609-614`) |
| 3 | **Finished-file decoder** (a render's output, or a hand-back re-open) | `VideoDecoder.frame_ready = Signal(object)` (`src/preview/transport/decode.py:105`), emitted from the pump (`decode.py:473`, `620-622`, `673`, `694`, `706`) | queued, connected to `_on_preview_frame(frame, source=FILE)` in `FileBridge.start` (`file_bridge.py:358`) | `pts` (content time, `content_time=True` at `file_bridge.py:356`) and `index`. **No path**: the path is read at the funnel from the page's *current* `_preview_playback_path` (`_frame_path_key`, `ProcessTab.py:465-485`) | sink source name; `FileBridge.on_frame` refuses only while `_preview_decoder is None` (`file_bridge.py:407-411`); engine |
| 4 | **Queue item's own decoder** (the Render Queue tab's picture) | same `VideoDecoder.frame_ready` (`decode.py:105`) | connected straight to the controller: `decoder.frame_ready.connect(self.on_frame)` (`src/preview/queue_pane.py:423`) | `pts`/`index` only; the path is read at the funnel from the page's current `_queue_pane_decoder_path` / `_queue_pane_path` (`ProcessTab.py:474-476`) | `_may_paint()` = sink accepts `queue` (`queue_pane.py:514-519`); the empty-field refusal `_queue_field_is_empty` (`ProcessTab.py:442-462`) at the funnel |
| 5 | **Poster / still — poster half** (local frame 0 of the input) | `_PosterSignals.ready = Signal(object)` (`src/preview/sink.py:55`), emitted from the pool runnable (`sink.py:72`) | slot `PreviewSink._on_poster` (`sink.py:269-283`) → `_show_poster` (`sink.py:285-297`) | `FrameRef(source=POSTER, serial=generation, pts=0.0, index=0)` (`sink.py:294`) — `serial` is captured by `ensure_poster` (`sink.py:251`) and **re-captured on every tick**, `ensure_poster` being called from `_update_run_card` while a process is alive (`ProcessTab.py:2138-2142`) | **not the sink's `present`**: `_show_poster` commits through `poster_commit` = `page._commit_result` directly (`src/preview/host.py:78`); its only gates are `_cleared`, `_current_source is not None` (`sink.py:292`) and the pane's own generation/moment rules |
| 6 | **Poster / still — still half** (one ffmpeg `-ss` still for a paused press) | `_seek_fast_frame` (`ProcessTab.py:3556-3598`) → pool runnable → `QTimer.singleShot(0, pane, …)` | `_paint_fast_frame` (`ProcessTab.py:3600-3621`) → `show_still` (queue) or `_pane_result` | the **generation captured before the async decode** (`ProcessTab.py:3578`) and compared after it (`ProcessTab.py:3607`) — the only producer-side epoch in the tree that is actually *checked* | that equality check; then sink + pane as usual |

**The finding on identity (question 2).** Only two producers bring an identity of their own to a gate:
the display feed (`seq`, `media_time`, `seek_answer` — and only `seek_answer`/`media_time` are ever
compared) and the one-shot still (a captured `_result_generation`). The tail, the finished-file decoder,
the queue decoder and the poster carry **no producer identity at all**: their `FrameRef.serial` is the
page's `_result_generation` read at delivery (`ProcessTab.py:546`, `616`), so the sink's serial gate
(`sink.py:190-201`) and the engine's rule 1 (`engine.py:407-408`) are satisfied by construction for every
one of them; their `path_key` is read from the page's *current* field (`ProcessTab.py:465-485`), and no
gate reads `seq`/`index`/`path_key` at all. The only thing that stops a picture from the wrong moment is
the pane's `pts` monotonicity (`video_preview.py:359-362`) — a *content-time* rule, which cannot tell two
jobs apart, and which a fresh generation resets.

The hand-over is not a producer; it is the order in which producers are installed/stopped:

* at a job start the page stops the previous painters (`preview/render_job.py:253-254`), then decides
  who follows this job: a preview, or an export whose block is unusable, gets the tail; an export with
  a usable block gets the feed and explicitly stops any tail (`render_job.py:385-397`);
* at a *preview* job the feed is still allocated and still polled, and the only thing that keeps it off
  the pane is the policy (`owner.py:126-150`, `_active_picture_source` `ProcessTab.py:2007-2042`);
* at the finish the tail is stopped **before** the display block is released and the loan is reset
  (`render_job.py:601-618`), and the hand-over to the file (`use_cases/job.py:46-142`,
  `FileBridge.start` `file_bridge.py:334-383`) runs *before* the engine is told `JobFinished`
  (`render_job.py:583` vs `597`).

Two writers that empty the pane are **not** producers, and both bypass the sink:

* the "unprocessed" dark plate: `_show_unprocessed` (`ProcessTab.py:3876-3901`) writes `pane.set_frame(None)`
  and does **not** call `sink.clear()`;
* the page's explicit clear: `_clear_pane` (`ProcessTab.py:4992-5034`), which does call `sink.clear()`.

---

## B. Orderings

"Possible?" is about the shipped app, not about theory. The colour of every row: a producer's *name*
travels with its pictures, its *instance* does not.

| Pair | Possible? | What protects it today | The window it leaves |
|---|---|---|---|
| **tail (job A) → tail (job B)** | yes — every job change; `TailBridge.stop` clears `_live_tail` (`file_bridge.py:296-307`) but a frame already emitted sits in the GUI event queue (the signal is queued, `tail.py:687`) | `TailBridge.on_frame` refuses while `_live_tail is None` (`file_bridge.py:311-313`) | a successor tail satisfies that check. The frame is then named `TAIL`, stamped with job B's generation at the funnel (`ProcessTab.py:614-616`) and admitted by the engine's **open allowance** (`engine.py:411-413`, granted by `SourceOpened(TAIL)` at `file_bridge.py:271`), which is not bound to a decoder instance. **No guard.** |
| **file (A) → file (B)** | yes — each hand-back / finish re-opens the finished file (`file_bridge.py:343-364`); `stop()` sets `_preview_decoder = None` (`file_bridge.py:385-396`) and a late frame of A arrives after B's decoder is installed | `FileBridge.on_frame` refuses while `_preview_decoder is None` (`file_bridge.py:409-411`) | same shape: B's decoder satisfies it. A's picture is stamped with **B's** `path_key` (`_frame_path_key` reads the current `_preview_playback_path`, `ProcessTab.py:478-479`). The engine's source gate (`SourceOpened(FILE)` at `file_bridge.py:367` + `_frame_admitted` source equality) admits it. **No guard.** |
| **queue item (A) → queue item (B)** | yes — a row change or a re-open at a new box: `show_item` closes the old decoder (`queue_pane.py:358-377`, `526-535`) and opens the next in the same call | `QueuePaneController._may_paint()` = sink accepts `queue` (`queue_pane.py:514-519`) | the source name is the same for both items, so B's item satisfies it; A's picture is stamped with B's path (`ProcessTab.py:474-476`). **No guard.** |
| **queue item → feed/tail** (or back) | yes — the queue tab is entered/left by a gesture (`queue_pane.py:141-179`) | `_queue_field_is_empty` (`ProcessTab.py:442-462`) plus the sink source name (`_active_picture_source`) and, for a frame arriving after the tab left, `_may_paint` | while the queue owns an item, a render frame is refused by name; while the tab is empty and a render is live, the feed is re-admitted (`ProcessTab.py:456-462`). A queued frame from the item's closed decoder arriving in that state is refused by `_may_paint`. Window is closed **by name**, which is why it holds. |
| **feed ↔ tail** | yes — a preview with an attached block has both live; an export gets a tail when the block is unusable (`render_job.py:385-397`) | owner table `may_paint` (`owner.py:133-150`), the sink's source gate, and the engine's own `source` | on a **preview**, the adopted engine names `TAIL` from the job start (`engine.py:557-558`), so `_active_picture_source` returns `TAIL` (`ProcessTab.py:2019-2039`) even when the owner table grants the feed exactly one frame (`owner.py:141-142`, `_owner_table_source` `ProcessTab.py:656-659`). A feed frame for a pending ask is refused by the engine **before** the sink (`display_bridge.py:388-396`) — see D2. |
| **feed ↔ finished file** | at the finish only | `end_painters` releases the block (`render_job.py:601-618`) before the hand-over opens the file (`render_job.py:583`), so `bridge.installed()` is false (`display_bridge.py:162-165`) and no feed poll can land | **an ordering assumption, not a guard**: the file decoder's first frame is queued (`decode.py:762-767`), so it cannot arrive inside the `finish()` turn — but `JobFinished` is observed *last* (`render_job.py:597`), after the file was opened and minted (`job.py:82`/`137`, `file_bridge.py:345`, `400`). If any producer ever published synchronously there, the engine would still say `FEED` and refuse the picture (`engine.py:407-408`). |
| **a decoder's seek walk ↔ the one-shot still** | yes — a paused press can be answered by `ffmpeg -ss` (`ProcessTab.py:229-236`, `305-316`) while the decoder is also repositioned (`_reposition_after_still`, `ProcessTab.py:3623+`) | the still's captured generation (`ProcessTab.py:3607`) and the pane's moment gate (`video_preview.py:359-362`) | a decoder frame **forward** of the still (a playing pane) or within half a frame of it paints over/after the still; a frame behind it is refused by the pane. Ordering converges, identity does not: two roads publish the same moment twice. |
| **poster ↔ any real source** | yes | `_current_source is not None` blocks the fallback (`sink.py:248-249`), `_cleared` blocks a late decode (`sink.py:272-274`), `_show_poster` re-checks both (`sink.py:292-293`); the pane's generation gate refuses a poster minted under an older epoch | `ensure_poster` **re-captures the generation every tick** (`sink.py:251`) and `_show_poster` re-commits a cached frame with it (`sink.py:283`). For the same input path queued twice, a poster decoded for the first job can be committed under the second job's serial — the picture carries no epoch of its own any more. Narrow (path equality + a cleared sink), and the only producer where the epoch is captured before the picture exists. |
| **the "unprocessed" plate ↔ any producer** | yes — any press past the produced band (`use_cases/seek.py:195-207`) | the press mints (`seek.py:204`) and the parked moment is re-asked from the tick (`ProcessTab.py:3878-3893`, `PARKED_ASKS = 3` at `3905`) | the plate empties the pane **without** `sink.clear()`, so the sink still names a painter and the poster fallback stays off (`sink.py:248-249`); recovery depends on `_reask_parked_moment`'s bounded asks. **No guard** that the emptied pane and the sink's named painter agree. |
| **two mints on one file open** | always | `SerialMinted` is monotone (`engine.py:464-469`); a press mints `max(state.serial, event.serial + 1)` (`engine.py:483`) | `FileBridge.start` mints (`file_bridge.py:345`) and `on_opened` mints again (`file_bridge.py:400`). Not a frame race (stamps are read at delivery), but it is why the engine's serial can advance twice for one hand-over and why any *captured* epoch (poster, one-shot) must be treated as a lower bound. |

---

## C. Event coverage

What the engine (`src/preview/engine.py`) is told today, per producer, and the gaps.

| Producer | Engine event that carries it | Where emitted | Gap |
|---|---|---|---|
| display feed | `FrameArrived(FEED, serial, moment, seek_answer)` | `_decide_frame(FEED, …)` inside `DisplayBridge.present` (`display_bridge.py:388-389`) → `_pane_result(decided=True)` | it is the **only** producer whose seek generation reaches the engine (`seek_answer`), and the only one whose admission while held depends on the ask (`engine.py:420-433`). Good. |
| live tail | `FrameArrived(TAIL, serial, moment, seek_answer=None)` + `SourceOpened(TAIL)` | `ProcessTab.py:540-545`/`609-614`; `SourceOpened` at `file_bridge.py:271` | `SourceOpened` sets a **source-wide** allowance (`engine.py:472-474` → `411-413`). Any `TAIL` frame consumes it; nothing says *which* tail. |
| finished file | `FrameArrived(FILE, …)` + `SourceOpened(FILE)` | same; `file_bridge.py:367` | same shape; also `JobFinished(readable)` is observed **after** the file was already opened (`render_job.py:583` vs `597`), so the engine's source is `FILE` only after the first frames were already refused-by-source if they had been synchronous. |
| queue item | `FrameArrived(QUEUE, …)` + `SourceOpened(QUEUE)` + `OwnerNamed(QUEUE, queue_empty)` + `TabChanged(queue_shows_item, queue_empty)` | `ProcessTab.py:540-545`; `observe_source_opened` `ProcessTab.py:5099-5100`; `queue_pane.py:333`, `341`, `155`, `176` | `OwnerNamed.queue_empty` is filled by only one of the two emitters: `queue_pane.py:333` sends `queue_empty=True`, while `ProcessTab._shadow_owner_named` constructs `OwnerNamed(source=…)` with no `queue_empty` (`ProcessTab.py:1936`) and returns early when the *name* did not move (`ProcessTab.py:1934-1935`). The field-empties case therefore travels only through `show_item`'s empty branch. |
| **poster** | **none** | `sink.py:285-297` never builds an event and never enters `present` | the engine has no state in which the poster may paint (`shadow.py:70-72` says so in words), so the fallback is outside every rule the engine models — including rule 1 (the serial it carries is the one the page handed it at request time). |
| one-shot still | `FrameArrived(FILE or QUEUE, …)` (indistinguishable from a decoder frame) | `_paint_fast_frame` → `show_still`/`_pane_result` (`ProcessTab.py:3609-3620`) | the *only* epoch check on it happens before the engine (`ProcessTab.py:3607`); the engine cannot tell a still from a decoded frame, so "the press was answered by a still" is not a fact the engine can hold. |
| the "unprocessed" plate | none (a `Press(served=True)` + `SerialMinted` describe the *press*, not the pane) | `ProcessTab._show_unprocessed` `3876-3901`; `Press` observed at `ProcessTab.py:5339` | the pane is emptied and no `Cleared` is emitted, so the engine keeps `has_picture=True` with the plate's moment while the sink keeps `_current_source` set. Neither side of the reported state is true. |
| `_clear_pane` (explicit empty) | `Cleared()` | `ProcessTab.py:5006`, `5034` | covered. Note the engine's `_pane_cleared` keeps `source` unless `queue_empty` (`engine.py:624-644`) while the sink's `clear()` drops its painter (`sink.py:225-231`): the engine has no event for "the sink's painter was dropped", which is the third mechanism `engine.py:44-56` admits it does not model. |

**Which producer has no event at all: the poster.** (The unprocessed plate is a written *empty pane*,
not a picture, and it also has no event — but it is not one of the five.)

Two supporting facts for §C:

* `PREVIEWER_RULES.md` is cited by five modules (`engine.py:22`, `sink.py:25`, `compare.py`,
  `use_cases/modes.py`, `tests/preview/test_use_case_present.py`) and **is not in this tree** — the
  rules the engine's docstring quotes are not readable here. **not recorded** what they say beyond the
  quotes.
* the `FrameRef` fields `seq`, `index` and `path_key` are written at the two funnels
  (`ProcessTab.py:554-556`, `621-623`) and **read by no gate**: the sink reads `frame.serial` and,
  when no commit callable is given, `frame.pts` (`sink.py:190`, `203`). `path_key` has no reader in
  `src/` at all.

---

## D. Three reproductions (cheapest deterministic, offscreen)

Ranked by how likely I judge the ordering to produce a wrong frame or an empty pane. Each names the
existing harness the test should be built on, so the recipe is a few lines, not a new fixture.

### D1 — a superseded producer's queued frame paints on its successor (wrong frame, then a pinned moment)

Most likely: the queue item is the frequent case (a row click, a re-open at a new box) and needs no
render process at all.

**Recipe** (`tests/preview/` , the `_Host`/`_Decoder`/`_Pane` doubles of `test_file_bridge.py:49-240`
are exactly the seam, or `QueuePaneController` with a `SimpleNamespace` host):

1. build the controller with a host whose `sink_accepts` returns `True` and whose `show_picture`
   records `(source, pts)`;
2. `show_item("/q/a.mkv")`, keep `decoder_a`; `show_item("/q/b.mkv")`;
3. emit `decoder_a.frame_ready` with a `_Frame(pts=9.0)`;
4. assert **no** `show_picture` happened. Today it happens (queue_pane.py:447-455 → 492-501 → the page's
   `_pane_result`, ProcessTab.py:546).

The same three lines with `TailBridge` (`file_bridge.py:309-323`) and `FileBridge`
(`file_bridge.py:407-411`) reproduce the tail and file instances of the same shape. For the
*consequence* (a pinned moment), add the pane: offer the successor's frame at 0.042 s after the stale
9.0 s was accepted and assert the pane refuses it (`video_preview.py:359-362`) — a 12-line test on
`VideoPreviewSurface`, no render, no GPU.

Cheapest guard the test would then pin: give each producer instance a generation and compare it —
`TailBridge.ensure`/`FileBridge.start`/`show_item` already know the moment a new instance exists
(`file_bridge.py:267`, `364`, `queue_pane.py:377`), so the identity exists; it is simply not carried.

### D2 — a preview's block is written an ask the engine will never admit (empty pane / press does nothing)

**Recipe** — pure `step()` + `owner_of`, no Qt widget (`tests/preview/test_preview_engine.py` and
`tests/preview/test_preview_owner.py` are the two tables to extend):

1. `state, _ = step(EngineState(), JobStarted(preview=True, display_attached=True, rendering=True))`
   → `state.source is Source.TAIL` (`engine.py:557-558`);
2. `snap = PreviewInputs(… is_preview=True, display_attached=True, seek_pending=True, paused=True, rendering=True …)`
   → `owner_of(snap)` answers `kind=NONE, may_paint=True, may_seek_any=True` (the row already in
   `test_preview_owner.py:220-227`);
3. `step(state, FrameArrived(source=FEED, serial=state.serial, moment=1.0, seek_answer=1))` → refused
   (`engine.py:407-408`), while the page's own seed (`_owner_table_source`, `ProcessTab.py:656-659`)
   names `FEED`.

Assert the two answers disagree, and name the live consequence: with no tail (`render_job.py:385-397`
may not start one) a press inside the produced band still writes a display ask
(`use_cases/seek.py:261-270`) that no gate will ever admit, and the press is abandoned at 1.5 s
(`session.py:51`, `362-384`). The missing fact is "the tail was not started / failed"; `JobStarted`
carries `rendering` but nothing that says a tail exists (`engine.py:174-189`), and the failure path
`TailBridge.ensure` logs and clears `_live_tail_wanted` (`file_bridge.py:292-294`) without telling the
engine.

### D3 — the held pane's start loan is lost before the renderer can answer it (empty pane, no press)

**Recipe** — `DisplayBridge` with a host double, offscreen (`tests/preview/test_display_bridge.py`):

1. build the bridge over a host with `_preview_paused=True`, `currentFrame=1`, `_display_loan_fraction=0.0`,
   `_display_loan_at=0.0`, and a `_request_display_seek` that counts calls and always returns `True`;
2. call `_renew_start_loan` four times, advancing the monotone clock by 1.1 s each time;
3. assert the writes stopped at 3 (`display_bridge.py:482-483`) while `_display_loan_paid` is still
   `False`;
4. assert `_display_seek_pending` is still `True`, i.e. the pane's hold gate refuses every published
   picture (`display_bridge.py:401-405`).

Today that is the shipped behaviour: the first write is the renderer's attach-time baseline (the
docstring says so at `display_bridge.py:66-73`), the repair is bounded to three re-asks
(`display_bridge.py:460-501`), and nothing after that re-asks until a person presses. A render whose
block attaches later than ~3 s after its first produced frame leaves the held pane empty. (The
recorded engine build alone is 62.03 s on the owner's GPU — `engine-build-times.json:3` — so the
window is not theoretical if the attach follows the build; **not recorded** whether it does.)

Named flake risk: the test must inject the clock rather than sleep; the existing rows do the same via
the `time`-free host fields.

---

## Method and limits

* Static reading only, this tree only. I did not run the app, the suite, or any probe; every "today it
  paints/refuses" statement is a claim about the code path, not a measurement.
* Paths were verified at the commit in the header (`git status` clean). Line numbers are from that tree.
* The reachability of D1 in the shipped app depends on Qt delivery order around a *synchronous*
  `stop_and_wait` (`tail.py:303` in `TailBridge.stop`, `queue_pane.py:526-535` for the queue decoder):
  whether an emission made just before the stop can still be delivered after the successor exists is a
  scheduling question static reading cannot settle. The *code path* is unguarded either way.
* `PREVIEWER_RULES.md` (cited as the source of the engine's rules) and the previewer plan
  (`plan-rve-preview-architecture-…`, cited in `session.py:5`) are **not in this tree** — not recorded.
