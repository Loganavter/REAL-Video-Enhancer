# Recon 3 — the previewer engine: what it models, what it misses, what blocks adoption

Read-only recon of `src/preview/engine.py` and the eight modules the plan names, against the page
(`src/ui/tabs/ProcessTab.py`) and its bridges. Every claim carries `file:line`. Where a plan-referenced
document is not in this tree it is marked **not recorded** rather than reconstructed.

Two premises in `.agent/PLAN.md` are already stale, and both matter for the rest of this report:

* the engine is **not** "never adopted". `3f STEP 2` wired it into the two result funnels
  (`ProcessTab.py:534-545`, `608-615`) and into the sink's painter name (`ProcessTab.py:2007-2034`), so
  `engine.step` already refuses pictures in a live session;
* `PREVIEWER_RULES.md` and `plan-previewer-engine-2026-12-03` are named by `engine.py:22,75` and
  `tests/preview/test_preview_engine.py:4` but **are not in this checkout** (`find` over the tree returns
  nothing; `docs/` does not exist at the repo root). Their content below is quoted only where the code
  quotes it, and is otherwise **not recorded**.

---

## A. Model

### A.1 State — `EngineState` (`engine.py:130-168`)

| field | meaning | line |
|---|---|---|
| `source: Source` | who may paint now: `NONE / FEED / TAIL / FILE / QUEUE` (`engine.py:115-127`) | 152 |
| `queue_empty: bool` | the queue tab owns the field but shows no item; nothing may paint | 154-156 |
| `serial: int` | the epoch the current picture was minted in; never decreases (rule 7) | 157 |
| `paused: bool` | the transport holds a frame | 158 |
| `loan_pending / loan_source / loan_seek / loan_target` | one frame was asked of `loan_source`, answering seek generation `loan_seek` (`None` = unnamed) at content time `loan_target` | 159-162 |
| `half_frame: float` | the pane's own tolerance, half of its learned result cadence | 163 |
| `open_frame: Source \| None` | a decoder that was just opened may paint its own first picture once | 164 |
| `has_picture / moment / picture_serial` | a picture is on the pane, where in content time, in which epoch | 165-167 |
| `covered: Source` | what leaving the queue tab restores (the only field the page has no name for) | 168 |

Four derived readings (`state.py` is the *view* state, not this one — see B.2): `frame_interval`
(`state.py:114-115`), `has_picture` (`117-118`), `playing` (`120-121`), `seekable_ceiling`
(`123-127`) belong to `PreviewState`, not `EngineState`. The engine has **no** `duration`, `produced`,
`playhead`, `fps`, `mode`, `zoom`, `compare`, `failed` or `source_preview` field.

### A.2 Events — eleven frozen dataclasses (`engine.py:174-304`)

| event | fields | line |
|---|---|---|
| `JobStarted` | `preview, display_attached, queue_owns, rendering` | 174-189 |
| `FrameArrived` | `source, serial, moment, seek_answer` | 192-204 |
| `Press` | `serial, target_s, served, seek` | 207-218 |
| `SerialMinted` | `serial` (the page's mint; never goes backwards) | 221-230 |
| `SourceOpened` | `source` | 233-237 |
| `LoanAsked` | `source, serial, target_s, seek, half_frame` | 240-254 |
| `OwnerNamed` | `source, queue_empty` (painter changed with no tab switch) | 257-275 |
| `PauseToggled` | `paused` | 278-282 |
| `TabChanged` | `queue_shows_item, queue_empty` | 285-291 |
| `JobFinished` | `readable` | 294-298 |
| `Cleared` | — | 301-303 |

**Defect in the declaration, not the behaviour:** the `Event` union at `engine.py:355-356` lists ten
names and **omits `OwnerNamed`**, although `step()` dispatches it (`engine.py:371-372`), `__all__` exports
it (`101`) and a test pins it (`test_preview_engine.py:706`). Any type-checker reading `Event` sees an
incomplete sum type.

### A.3 Effects — five, each with a `kind` string for the log (`engine.py:306-357`)

| effect | kind | what the caller must do | line |
|---|---|---|---|
| `SetSource` | `set_source` | the painter changed | 309-314 |
| `SetSerial` | `set_serial` | the mint moved | 317-322 |
| `SetPaused` | `set_paused` | the hold changed | 325-330 |
| `AskLoan` | `ask_loan` | ask `source` for one frame of `serial`, preferably at `target_s` | 333-345 |
| `Clear` | `clear` | empty the pane | 348-352 |

There is no effect that turns the renderer's *want/request byte* on or off, although the page has one
(`owner.py:148-150`, `display_bridge.py:350-359`) — see B.6.

### A.4 The rules, with where each is encoded

| # | rule (docstring) | encoded at | test row |
|---|---|---|---|
| 1 | acceptance = `event.serial == state.serial` **and** `event.source == state.source`; a refusal is the SAME state object and no effects | `engine.py:402-408`; identity contract `360-366` | `test_preview_engine.py:101-140` |
| 2 | a served press mints the next serial; a refused press is a no-op (no mint, no cleared loan); the page may also mint (`SerialMinted`, never backwards) | `engine.py:477-491`, `464-469` | `474-500` |
| 3 | a held pane paints one frame per ask (`loan_*`) or a just-opened decoder's first picture (`open_frame`); a resume drops the loan | `engine.py:409-436`, `456-461`, `511-521` | `436-539` |
| 3a | `FEED` is the *only* source that needs a named ask; decoders publish their own playback and are judged by the moment gate | `engine.py:414-419`, `439-446` | `436-455` |
| 3b | an unnamed ask admits a named answer only at/after the asked moment | `engine.py:449-453` | `503-521` |
| 4 | a tab switch moves the pane and never starts it; leaving restores `covered` and holds | `engine.py:524-548` | `test_preview_engine.py:684-705` |
| 5 | a clear drops the picture AND the ask, keeps `source`/`serial` (except an empty queue field, which keeps the name too) | `engine.py:624-644` | `376-400` |
| 6 | a readable finish is a hand-over at the moment the picture stood; an unreadable one keeps the state | `engine.py:599-621` | `589-600` |
| 7 | `serial` never decreases; `moment` moves only on an admitted frame or an explicit clear | `engine.py:464-469`, `397-399`, `639-644` | `314-334` sweeps |

A start is also a mint-*ask*: `JobStarted` leaves `serial` alone and returns `SetSerial(serial+1)` so the
engine cannot run ahead of the page (`engine.py:563-570`, pinned at `test_preview_engine.py:249-255`).

---

## B. Gaps — what the page must decide and the engine cannot

Classification: **fact** = the value is not in `EngineState`; **event** = the fact exists but reaches the
engine too late or not at all; **page-owned** = the decision is not about *whether a picture may paint*.

| # | missing decision | page site | kind | evidence |
|---|---|---|---|---|
| B.1 | the Render Queue field is empty vs shows an item | `_queue_field_is_empty` (`ProcessTab.py:442-467`), called **before** the engine at `532-534` and `604-607` | fact **exists**, decision duplicated | engine has `queue_empty` (`engine.py:154-156, 404-406`) and the adapter has `queue_has_item` (`inputs.py:83`), but the page's own predicate runs first and the engine never sees that frame; the fact is derived twice (page fields `_queue_pane_path/_queue_pane_decoder` vs `queue.inputs()`, `inputs.py:72-83`) |
| B.2 | the transport **phase** (`IDLE/READY/PLAYING/BUFFERING/CLOSED`) | `PreviewController._derived_phase` (`controller.py:341-354`), fed ten times a second (`ProcessTab.py:4646-4663`) | fact (partly) | the engine has `paused` (inverse of *playing*) and `has_picture`, but `BUFFERING` needs `produced < duration` **and** `at_produced_edge()` (`controller.py:349-351`, `state.py:162-169`) — no band, no duration in `EngineState` |
| B.3 | the render **completed** vs **stopped** | `render_job.py:561,564,571,583,593-596`; `pane_keeps_its_frame` (`render_job.py:49-61`); `_clear_incomplete_job_pane` (`ProcessTab.py:4015-4026`) | event payload | `JobFinished(readable)` (`engine.py:294-298`) is computed from the OUTPUT file's existence (`ProcessTab.py:3824-3833`), while the page's completion rule is the exit codes (`render_job.py:46,59-61`). A stopped pass that left a readable partial output is `readable=True` to the engine and "no result" to the page |
| B.4 | the shown queue item's job **failed** | `ProcessTab.py:4663` (`failed=self._queue_pane_failed()`), `state.py:96-99` | fact | no engine field; the state's own comment says only the caption reads it (`state.py:98`) |
| B.5 | the queue item is playing its own **source** while nothing renders | `ProcessTab.py:4664-4666` (`source_preview`), `state.py:100-104` | fact | no engine field; the produced band's rule turns on it (`facts.py:50-74` `queue_rendering`) |
| B.6 | the renderer's **want/request byte** (stop staging for a pane nobody follows) | `owner.py:148-150` (`may_want`), `display_bridge.py:350-359` (`set_wanted`), `ProcessTab.py:2027-2032` | effect | the engine's only ask is `AskLoan`; nothing maps `may_want` onto an effect |
| B.7 | a **pan gesture** stands the display feed down | `owner.py:143-147`, `inputs.py:56-58`, `ProcessTab.py:500-507` and `2027-2032` | event/fact | no engine event; the page ANDs `_owner_of(self).may_paint` back onto the engine's `feed` name (`ProcessTab.py:2032`), so a pan is decided outside the engine |
| B.8 | the **display block attached after the start** | `render_job.py:670` (`display.installed()` at start), `inputs.py:119` (live read), `owner.py:121-124` | event (partial) | `display_attached` is a start-time snapshot; a later attach reaches the engine only as `OwnerNamed(FEED)` from the 100 ms tick (`ProcessTab.py:4544` → `1915-1936`), so the start's other fields (`rendering`) stay stale for the job |
| B.9 | the **tab hand-back** and its seek moment | `queue_pane.py:141-179`; engine `covered` (`engine.py:148-149, 524-548`) | page-owned, acknowledged | the engine says so itself: "Neither direction names a MOMENT for its ask … `state.moment` would be a guess the engine cannot check" (`engine.py:537-540`) |
| B.10 | the queue item's **remembered playhead** on re-entry | `queue_pane.py:51-53` (`_queue_pane_positions`), `123-137` | fact | the engine's tab ask uses `state.moment`, the render's moment (`engine.py:533, 547`) |
| B.11 | a press **past the produced band** (the unprocessed screen) | `use_cases/seek.py:193-206` (`route="unprocessed"`, `_show_unprocessed`), `timeline.py:118`, `controls.py:388-395, 853`, `ProcessTab.py:3876` | fact | no `produced`/`duration`/reach in `EngineState`; the press's `served` flag is the page's answer (`ProcessTab.py:5339`), not the engine's |
| B.12 | **zoom / view mode** | `controller.py:240-294`, `state.py:71-73`, pane read `ProcessTab.py:4625-4640` | page-owned | a view fact; no admission depends on it |
| B.13 | **keyboard transport** (space, arrows, `.`, compare digits) | `PreviewControls` widget shortcuts → `commandRequested` (`ProcessTab.py:4249-4250`) → `controller.dispatch` (`controller.py:147-162`) | page-owned input, but gated on B.2 | `dispatch` refuses everything but fullscreen when `phase in (IDLE, CLOSED)` (`controller.py:155-157`) |
| B.14 | the **compare mode switch** and the compare hold | `controller.py:240-254` (`mode` forces `compare` off), `296-314` (compare down/up), `compare.py` (the pair) | page-owned | the compare's source half is painted by the pane's own `set_source`, not through the sink (`use_cases/present.py:117-122`, `compare.py:120-151`); no engine field or event |

---

## C. Shadow coverage — what is compared, and what is deliberately not

`shadow.py:15-29` is the authoritative list. Verbatim:

* `FrameArrived` — **nothing** (3f step 2/4): "the engine's answer IS the page's, applied once through
  `decide` at the picture's funnel, so there is no second verdict to compare against. The branch that used
  to log these was deleted with its reasons (`serial`/`source`/`paused`/`loan`) - and the live session must
  stay silent, which is the gate" (`shadow.py:16-19`).
* `JobFinished` — "the engine's HOLD vs the page's, and the source is deliberately NOT compared: this runs
  inside `on_job_finished`, before the hand-over has painted, so the sink still names the painter that is
  being replaced" (`shadow.py:24-26`).
* `SerialMinted` / `SourceOpened` / `LoanAsked` — "nothing to compare: the page announced a fact only the
  engine models" (`shadow.py:27-29`).
* every line carries `event, engine, page, why` plus `source`, `serial`, `pane_serial`, `moment`,
  `seek_answer`, `loan_seek` (`shadow.py:31-37`), deduped per key for five seconds (`shadow.py:39-40, 244-256`).

What the code actually compares (`shadow.py:187-230`):

| event | compared | line |
|---|---|---|
| `Press` | `SetSerial` in the effects vs the page's `minted` | 189-196 |
| `PauseToggled` | the hold | 197-204 |
| `TabChanged` | the source (engine name vs the sink's name mapped onto `Source`) | 205-212 |
| `JobStarted` / `Cleared` | the source, and the hold | 215-230 |
| `JobFinished` | the hold only | 219-230 |
| `OwnerNamed` | **nothing** — "a fact the page observed; nothing to compare" | 213-214 |

Three consequences for "how much of the decision is already proven equivalent":

1. **Frame admission is not shadow-tested at all.** Since the funnel asks `decide()` and skips `observe()`
   (`ProcessTab.py:534-545`, `display_bridge.py:383-397`), the engine's verdict *is* the page's; there is no
   second opinion left to log. Silence about frames in `preview-log.txt` is therefore **not evidence of
   equivalence** — it is the absence of an oracle. The only pins are the engine's own table
   (`tests/preview/test_preview_engine.py`, 36 table rows) and the "identical with and without the shadow" test
   (`test_preview_shadow.py:394-415`), which uses an accepted frame on a primed tab.
2. **The start's source comparison never runs in the shipped wiring**: the one `JobStarted` observation
   passes `host._shadow_view(source=None)` (`render_job.py:677`) with the comment "a start has not named a
   sink source yet: nothing to compare", and `_compare` skips a `None` source (`shadow.py:224`). Only the
   hold is compared at a start.
3. **`OwnerNamed` produces no line** — it is a fact the page observed, like `FrameArrived` — and the
   docstring's list does not mention it, so the header's "the seven comparisons" (`shadow.py:185`) counts
   six event kinds that can produce a line (`Press`, `PauseToggled`, `TabChanged`, `JobStarted`,
   `JobFinished`, `Cleared`) and omits this one entirely.

---

## D. Adoption blockers — every `decide()` caller that can get `None`

`decide()` returns `None` in exactly two ways (`host.py:179-185`): the host carries **no shadow**, or
`engine.step` raised (a bare `except`). On the shipped page neither is the normal case:
`PreviewHost(self)` is built in `ProcessTab.__init__` (`ProcessTab.py:1387`) and `PreviewHost.__init__`
creates a fresh `ShadowEngine()` when no engine is injected (`host.py:47-49, 99`); nothing in `src/` sets it
back to `None` — `set_shadow(None)` has exactly one caller, the `_shadow` deleter
(`ProcessTab.py:1300-1306`), documented as "a harness page may drop the shadow to pin the old no-engine
path". So the `None` branch is a **harness contract plus a silent exception handler**, not a live state.

What *is* live is the engine's **freshness**: a new engine starts `source=NONE, serial=0, paused=True`
(`engine.py:152-168`), so before any owner event every frame is refused by rule 1 (`engine.py:407`). That is
why `queue_pane.enter` announces `TabChanged` before the hand-over publishes anything
(`queue_pane.py:146-155`) and why each job start re-announces with `JobStarted(queue_owns=…)`
(`render_job.py:668-678`).

| caller | what `None` means there | what must change before the fallback can be deleted |
|---|---|---|
| `_pane_result` (`ProcessTab.py:534-545`) | "this page has no presenter": fall through to `sink.present`, whose gates are the owner table (`active_source`) and the frame's serial (`sink.py:179-207`) | the absence branch must stop existing for pages that paint (harness-only today), and the sink's two gates must either become the engine's or be proven redundant |
| `_pane_result_planes` (`ProcessTab.py:608-615`) | same | same |
| `DisplayBridge.present` (`display_bridge.py:383-397`) | same, via `getattr(self._host, "_decide_frame", None)`; `_host` here is the **page** (`ProcessTab.py:1420`), and the page has the method (`1981-1995`), so in the shipped wiring this resolves; a host without it silently means "no engine" | same; also the page-side fallback gates at `398-406` (`policy.accepts`, `holding and not pending`, `picture_answers_seek`) would have to go, and they are the only place `panning` reaches admission (B.7) |
| `_active_picture_source` (`ProcessTab.py:2007-2034`) — reads state, not `decide` | engine `source == NONE` → `_owner_table_source` seed | the engine must name a painter from the first frame of a job (it starts `NONE`, `engine.py:152`) and must be able to name `None` deliberately, which today it cannot — `NONE` is always read as "not named yet" (`ProcessTab.py:2017`) |

Also blocking, besides the callers:

* `host.decide` swallows every exception into `None` (`host.py:182-185`) — an engine bug degrades to the
  page silently, which is the opposite of what a single decision needs;
* the `may_paint` AND-on at `ProcessTab.py:2027-2032` means the page re-decides the feed's permission (pan,
  `owner.py:143-147`) after the engine has named it — the second decision the moratorium forbids;
* the "no engine" path is **pinned** for harness pages: `test_preview_shadow.py:400` deletes `_shadow` and
  asserts identical facts, `test_preview_shadow.py:677` asserts the owner table seeds the name with no
  engine, and `PreviewHost(shadow=None)` is a documented option (`host.py:47-49`). Removing the fallback
  therefore changes the harness contract even though the shipped page never takes that branch.

Not blockers, but worth naming: `_queue_field_is_empty` gates before the engine (B.1), and
`_pane_result` refuses at `_queue_field_is_empty` (`532`) even when the engine would also refuse.

---

## E. Verdict

**No: the engine cannot become the only decision without new facts.** It answers "may this picture paint,
and what must the page do about the ask" and it answers that completely for the four sources as *roles*.
What it cannot answer is anything that needs the clip's numbers, the job's outcome, or a file's identity —
and three of the page's biggest decisions (the unprocessed band, the stopped pass, the hand-back moment)
live exactly there.

The smallest set, in the order I would add it (each step is justified by a gap above and by a rule the
engine already claims to own):

1. **`produced` + `duration` (and the reach) on the state, or a `Progressed(produced, duration)` event.**
   Unblocks B.11 (the unprocessed screen), B.2 (`BUFFERING`), and makes rule 3's "produced edge" expressible
   inside the engine instead of in `state.at_produced_edge` (`state.py:162-169`). Without it the engine
   cannot decide a single press past the band.
2. **`JobFinished.completed` (the exit-code verdict), not just `readable`.** Unblocks B.3; `render_job.py:49-61`
   already isolates the rule as a pure function, so this is a field, not a design.
3. **A file identity on the FILE/QUEUE roles** — `Source` alone cannot tell the job's input from its output
   (`ProcessTab.py:465-489` computes exactly that, and `FrameRef.path_key` already carries it,
   `frame.py:25-34`, but no gate reads it). Unblocks the hand-over ambiguity behind B.3/B.9.
4. **The item's position in `TabChanged` (or a `LoanAsked` from the queue pane).** Unblocks B.9/B.10 and
   removes the engine's own admission that its ask is "a guess" (`engine.py:537-540`).
5. **`SetWanted(bool)` as an effect, fed by `may_want`.** Unblocks B.6: today the byte is pushed by
   `display_bridge.set_wanted` from the page's owner read, so "who may stage" is a second decision.
6. **A `Gesture(panning)` event (or `panning` as a state field).** Unblocks B.7; it is currently the one
   admission input that never reaches the engine.

B.4/B.5 (the failed caption, the source-preview plate), B.12/B.13 (zoom/mode, keys) and B.14 (compare) can
stay page-owned: they paint words and arrange halves, they do not admit a picture. B.13's *phase gate* does
need step 1.

Order matters only in one respect: steps 1-2 must land together, because `BUFFERING` and the unprocessed
band are two readings of the same pair of numbers, and adding one without the other would give the engine
two definitions of "produced" — the defect class `facts.py:1-14` exists to prevent.

---

## What I did not verify

* No live session was run (research cell, no display, no render): the mismatch lines quoted above are from
  the code and from the docstrings' measured notes, not from a fresh `preview-log.txt`.
* `PREVIEWER_RULES.md` §1/§7 (cited at `engine.py:22,75`) and `plan-previewer-engine-2026-12-03` (cited at
  `test_preview_engine.py:4`) are absent from this tree — **not recorded**.
* Whether the hand-over to a stopped pass's INPUT actually disagrees with the engine's `JobFinished` on a
  live run is inferred from the code order (`render_job.py:583-597`); the shadow would not log it anyway,
  because it compares only the hold at a finish (`shadow.py:219-230`).
