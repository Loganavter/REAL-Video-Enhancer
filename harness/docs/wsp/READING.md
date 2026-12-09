<!-- GENERATED FILE - do not edit by hand.
     What: the guide to the evidence corpus. Its tables are derived from
           harness/docs/wsp/verdicts.yaml and harness/docs/wsp/verified/ (records + pages);
           the prose is a template in harness/scripts/gen_wsp_reading.py.
     Regenerate, from the repository root: python3 harness/scripts/gen_wsp_reading.py
     Verify:                              python3 harness/scripts/gen_wsp_reading.py --check
     Data at generation: 50 verdicts, 150 record files, newest verdict date 2026-12-07.
-->

# Reading the evidence corpus (`harness/docs/wsp/`)

This guide is an entry point, not a conclusion. It tells you where a number lives, how to tell whether it is still current, and how to answer "did we measure or build X" without reasoning from commit dates. Every count and id in the tables below is generated from the files and pinned by `harness/tests/test_wsp_reading.py`; re-run that test after editing this page.

## 1. The four layers, and who owns truth

| layer | file | what it holds | who checks it |
|---|---|---|---|
| 1 — the numbers | `verified/records/<lane>.jsonl`, one JSON `Record` per line | value, unit, population item-set, instrument, config, session, statistic, tier, provenance | `core.Record.validate()` on emit and on use; `Store.load()` refuses a duplicate id or a forged `items_sha` |
| 2 — the page | `verified/<lane>.txt` | what was asked, the arms, the run command, the `@claim`/`@below` directives that cite record ids | `harness.cli check <page> --records <records> --bars ...` compares every directive field for field |
| 3 — the conclusion | `verdicts.yaml` | `id`, `lane`, `status`, `scope`, `date`, `statement`, `evidence`, `superseded_by` | `harness.cli verdicts` refuses an unreadable registry (no scope, bad date, a chain that does not end at a current verdict) |
| 4 — the view | `ledger.db`, `RESEARCH-LEDGER.md`'s generated `CURRENT STATE` block, `db export-md` | a queryable index and generated prose over layers 1–3 | `harness.cli db build` drops and rebuilds it from the files |

**The DB is a cache; the files are truth.** Delete `ledger.db` and `db build` recreates it from a clone with no network. `RESEARCH-LEDGER.md` is 2,400 lines of history, cited by line number from old provenance tables, so it is never rewritten: only its marked `CURRENT STATE` block is generated. Everything below that block may be superseded. Follow `superseded_by` in the registry, never the position of a line in the ledger.

Layer 2 is where people lose the thread: the page names its records in a `Records:` line and its run command, and ends with `@claim` lines. The prose can be skimmed; those directives are the load-bearing part. Records are grouper by lane name only — a record file and a page with the same stem are a convention, not a join; the join is the `@claim` id and the `Records:` line.

## 2. How to read a `Record`

A record is a tuple, not a scalar. The fields that do the work, and what each one refuses:

| field | what it protects against | what a missing value licenses |
|---|---|---|
| `value` | a free-text number with no owner | nothing; a number in prose without a record id is not evidence |
| `unit` | scale swaps (`s` vs `ms`, `pp` vs `%`): `UNITS` also fixes the *family* | nothing; a relation between different units is refused, even inside one family |
| `population.kind` + `items` → `items_sha` + `n` | two equal labels over different frames/pairs; the label is for humans and is never compared | nothing; `Store.load()` refuses a stated hash that does not match the items, and a relation across different hashes is refused |
| `instrument` | wall clock vs CUDA events, model reference vs engine render | nothing; a ratio between two instruments is refused |
| `config` | a graph or precision edit quietly changing what the number describes | nothing; a comparison across configs must be re-measured |
| `session` | machine drift between runs (larger than most effects here) | nothing; a cross-session ratio is downgraded to `assumed` by `Store.ratio` |
| `statistic` | `worst_of` divided by `median`, or n=1 certified against a worst-of bar | nothing; `below()` requires the bar's statistic and `bar.min_n` |
| `tier` = `measured` / `derived` / `assumed` | a cost model quoted as a measurement | `derived` must carry `formula` + `inputs` and is recomputed; `assumed` cannot carry a bar or a verdict |
| `artifact` + `artifact_note` | a digest that points at a scratch directory someone cleaned | a `measured` record must name a run or an artifact; an artifact must be a repo-relative path with a matching digest, otherwise the record must say in `artifact_note` that it was not retained |

Every directive on a page is a pointer into a record, not a second number. Example: `int8-window.txt` cites `R001`–`R005`; their tuples are in `records/int8-window.jsonl` (`R001` is a mean of 8 frames on the `bench_plan`-equivalent CUDA-event instrument). Read the tuple before the value.

## 3. The reading procedure: "is this number current?"

1. `PYTHONPATH=. python3 -m harness.cli verdicts` — refuse a broken registry before reading a single claim. Add `--cite <id> ...` to ask whether specific verdicts may be cited at all (a superseded one is REFUSED).
2. `PYTHONPATH=. python3 -m harness.cli db build` — rebuild the cache from the files. Skip this only if you already did it in this checkout.
3. `PYTHONPATH=. python3 -m harness.cli db current` — the lanes and their current verdicts; `PYTHONPATH=. python3 -m harness.cli db lane int8` — one lane's current verdicts and the records behind each `evidence` page.
4. Find the lane in table A below, then follow `superseded_by` with `PYTHONPATH=. python3 -m harness.cli db lineage <verdict-id>` — the *current* verdict is the last one. A number quoted from an older id is stale by construction.
5. Open that verdict's `evidence` page. Read the question, the arms and the run command; then read its `@claim` ids (and its `@below` bar ids) and look those ids up in the record file the page names. The page tells you what was compared; the record tells you on what population and with which instrument.
6. Read the verdict's `scope` sentence last and quote it with the number. It is the configuration the conclusion is true of; without it, a result about a TRT builder travels to our Triton kernel and one about a 4 Mbps re-encode travels to BD material.
7. If there is no verdict, stop calling the result a conclusion. The five verdict-less technique sets in table B and the worked example below are measurements whose prose has no `scope` and no lifetime. `db orphans` lists files no verdict's evidence page names; it cannot tell you whether a named file is load-bearing (see §5).

Each step has a ceiling. The checker's own refusal list is printed by `PYTHONPATH=. python3 -m harness.cli scope` and is reproduced verbatim here:

### What the check does not check (from `harness.cli scope`)

```text
NOT checked here (a green file is a floor, not a ceiling):
  - whether a population LABEL is true (the item-set hash is checked, the human label is not)
  - whether the item set is the one the DECISION needs
  - whether a cost model is COMPLETE
  - whether a cited pair DISCRIMINATES the mechanism (@cause checks that exactly one field
    differs, not that the mechanism is the only candidate)
  - free-text @derived lines: their arithmetic is not computable from text; only derived RECORDS
    are recomputed (see --records)
```

The item-set hash proves *which* items were used, not that they were the right ones; `harness.cli source-check` is the partial mechanical answer for clip identity (§5).

## 4. Lifetime and the ten retraction classes

`status: current` is the only citable state. `superseded` and `refuted` both require a `superseded_by` that resolves to a current verdict; `verdicts` refuses a loop or a chain ending in a non-current verdict. A refuted claim is not merely old: its premise was checked and failed. The ten classes below are the ways this corpus produced retractions; each is named by verdict id, never by a line in the ledger.

| failure class | verdict id | the corpus example (what the old reading missed) |
|---|---|---|
| population label | `gate-exceeds-bar-on-bd` | the same defect read 0.49% on a 4 Mbps re-encode labelled "BD" and reproduced on the real stream-copy cut; the label was false, not the measurement. `sources.yaml` and `source-check` now mark those two inputs `contaminated: true` |
| instrument swap | `trt-int8-two-pass` | "PReLU cannot join an int8 epilogue" was true of TRT's builder; `int8-triton-block` measured the epilogue in our own Triton kernel. Same words, different object |
| session drift | `int8-window` | a one-draw window number from `stage4` was replaced by a same-session window pair; the fp16 comparator itself moved across draws, so cross-session ratios are downgraded to `assumed` |
| mean vs worst | `gate-exceeds-acceptance-bar` | a `mean_abs` gate statistic was read as if it were the worst-frame share the acceptance bar is defined on; the replacement verdict judges the worst frame |
| calibration fork | `int8-body-built-before-calibration` | the certificate's reference called the upscaler, which built the body before the spread calibration frames existed; the body calibrated on one frame |
| graph repartition | `b3-prelu-forms` | at C=32 PReLU fuses and the a*x+(1-a)*relu rewrite is slower; at C=64 the old conclusion held. Arithmetic unchanged, partition changed |
| shared fault | `e17-prelu-rewrite` | two "different" PReLU forms agreed because they shared the same slope path; `gates.suspicious_identity` now flags five-digit agreement across instruments before it is reported as agreement |
| false refusal | `int8-restart-under-gate` | `report8-no-temporal-reuse` refused the body as unreachable under the gate; with `tilesize=0` no `tile_upscaler` is created and the branch is reachable. The refusal was refuted, not merely superseded |
| n=1 | `int8-certification-withdrawn` | the body's own first-frame certificate read a clean number on every run while the whole-clip picture was far worse; it is now a labelled gross sanity check, not an acceptance number |
| artifact outside the repo | `streams-no-overlap` | record `R001` in `records/streams.jsonl` carries only a digest and states in `artifact_note` that no file in the tree matches it; the number survives, its material does not |

## 5. The check commands: what each proves

| command | proves | does not prove |
|---|---|---|
| `PYTHONPATH=. python3 -m harness.cli check <page> --records <jsonl> --bars harness/docs/claims-bars.json` | each `@claim`/`@below`/`@ratio`/`@bar` matches a record field for field; derived records recompute; a green that leaves an expected claim kind uncovered is refused | the five things in the quoted `NOT checked` list |
| `PYTHONPATH=. python3 -m harness.cli verdicts` | the registry is readable: no duplicates, every scope/date/statement present, every supersession resolves to a current verdict | that a verdict's evidence page still exists, or that its population is the one the decision needs |
| `PYTHONPATH=. python3 -m harness.cli db build` | the index was rebuilt from the files, idempotently | that the files are right; a cache can be true about stale files |
| `PYTHONPATH=. python3 -m harness.cli db summary` | counts of records, claims, verdicts and statuses | whether any of them is load-bearing |
| `PYTHONPATH=. python3 -m harness.cli db lane <text>` | current verdicts matching the text, with the records on their evidence pages | verdict-less record files — they have no row here |
| `PYTHONPATH=. python3 -m harness.cli db lineage <id>` | the `superseded_by` chain, oldest replacement first | why the replacement was made; read the page for that |
| `PYTHONPATH=. python3 -m harness.cli db orphans` | which *record files* no verdict's `evidence` page names (`paths.resolve` resolves the page, and the page names the file) | **nothing about ownership**: see below |
| `PYTHONPATH=. python3 -m harness.cli db stale` | verdicts whose `evidence` path no longer exists | that the verdict is wrong; it only finds missing files |
| `PYTHONPATH=. python3 -m harness.cli source-check harness/docs/wsp/sources.yaml --records "harness/docs/wsp/verified/records/*.jsonl"` | bit rate, packet count, colour tags and `-c copy` proof for named clips; lists records whose population names a `contaminated` input | whether the item set is the decision's population; short cuts need the packet proof |
| `PYTHONPATH=. python3 -m harness.astcheck harness/*.py` | dead stores and use-before-assignment in the instruments | that an instrument measures the intended quantity |
| `PYTHONPATH=. python3 -m harness.migrate "harness/docs/claims-*.txt"` | refuses a decision-bearing legacy finding that still lacks the tuple | that a record-backed finding is correct |
| `PYTHONPATH=. python3 -m harness.cli scope` | prints the eight gate classes and the `NOT checked` list | any measurement; it is a declaration, not a run |

**What `db orphans` means now.** A verdict's `evidence` names a `.txt`/`.md` page, and the page names the `.jsonl` files it reads. The view resolves each evidence locator through `harness.paths.resolve` (so old `docs/...` locators and plane `projects/...` locators still work), then lists the record files whose basename no cited page names. Basenames match as whole names: `int8-window.jsonl` is not covered by a mention of `int8-window-measured.jsonl`. At this base the view reports **109 of the 132 files under `verified/records/`**; a missing evidence page is warned about and cannot cover anything. It still says **nothing about ownership**: a named file may be unused, and an unnamed one may be load-bearing. Table B below is the ownership map you actually want.

## 6. Lane map (generated from the files)

### Table A — every verdict

| id | status | lane | one line | evidence page | superseded_by |
|---|---|---|---|---|---|
| `trt-int8-two-pass` | superseded | int8 | Per-channel PReLU cannot join a TRT int8 epilogue, so each of the 16 convs pays an int8->fp16->int8 hop: 17 PointWise passes worth 32.7 ms, 21 reformats worth 5.6 ms, 68.11 ms against 55.54 fp16 (0.82x). | `harness/docs/wsp/verified/engine-int8.txt` | `int8-triton-block` |
| `summary-lower-precision-closed` | superseded | int8 | Lower precision is closed by measurement; the only route left is a plugin with its own int8 convolution. | `harness/docs/RESEARCH-LEDGER.md` | `int8-triton-block` |
| `e17-prelu-rewrite` | superseded | engine | Rewriting PReLU as a*x+(1-a)*ReLU(x) does not remove the boundary: it trades one 1.8 ms pass for two. | `harness/docs/wsp/verified/prelu-forms.txt` | `b3-prelu-forms` |
| `model-exactly-one-route` | superseded | int8 | A per-channel slope has no scalar stand-in, so there is exactly one route: a plugin with its own int8 convolution, which is weeks of CUDA against a wheel that ships no NvInfer.h. | `harness/docs/RESEARCH-LEDGER.md` | `int8-graph-launcher` |
| `report8-no-temporal-reuse` | refuted | int8 | The int8 body does not run in the shipped configuration: --no_temporal_reuse is a precondition because the gate creates a tile_upscaler and the body branch in _call_single is never taken. | `harness/model/esrgan-compact/docs/REPORT-int8-lane-2026-11-16.md` | `int8-restart-under-gate` |
| `trt-int8-rate-79` | current | int8 | The TRT int8 plan's convolutions run at a median 79.2 TOPS (min 76.2, max 119.7 over 18 conv layers), and the plan takes 67.67 ms/frame. | `harness/model/esrgan-compact/pages/int8-tactics.txt` | — |
| `int8-triton-block` | current | int8 | 1.91 ms and 79-80 TOPS for one 64->64 3x3 block with the per-channel slope AND a per-channel output scale in the epilogue, bit-exact against the int32 reference. | `harness/model/esrgan-compact/pages/int8-block.txt` | — |
| `int8-graph-launcher` | current | int8 | The 16-launch chain is bit-exact under one CUDA graph capture, with the fifth contract (the capture runs on torch's stream) satisfied. | `harness/model/esrgan-compact/pages/int8-block.txt` | — |
| `int8-window` | superseded | int8 | int8 window 42.75 ms against fp16 51.06 ms in the same session: 1.194x faster, not 0.82x slower. | `harness/model/esrgan-compact/docs/claims-int8-stage4.txt` | `int8-window-measured` |
| `int8-asymmetric` | current | int8 | Asymmetric (uint8) quantisation is implemented in our kernel - zero-point folded into the bias - and measured: 0.102% at peak 32 against 0.058% at peak 37. | `harness/model/esrgan-compact/pages/int8-block.txt` | — |
| `int8-probe-f-total` | superseded | int8 | The probe is built and measured at F_total 65.4 s, which sets break-even at 16.2 min of video (5.6 min once head and tail are fused). | `harness/model/esrgan-compact/docs/REPORT-int8-lane-2026-11-16.md` | `int8-certification-withdrawn` |
| `int8-split-calibration` | current | int8 | Calibration must be split per title: single-set calibration mis-states composition by 20x, and by 7.5x on the second title. | `harness/model/esrgan-compact/docs/REPORT-int8-lane-2026-11-16.md` | — |
| `int8-restart-under-gate` | current | int8 | With tilesize=0 the gate creates no tile_upscaler, the body branch is reachable, and int8 starts under the gate (int8Fit=int8). | `harness/model/esrgan-compact/docs/REPORT-int8-lane-2026-11-16.md` | — |
| `int8-composition-d2` | superseded | int8 | At depth 2 the passing composition reads 0.390% (Chainsaw) and 0.166% (Violet) against a 0.1% bar, so both titles refuse. | `harness/model/esrgan-compact/docs/claims-int8-stage4.txt` | `int8-d2-owner-split` |
| `int8-d2-owner-split` | superseded | int8 | The depth-2 refusal has two different owners, and the control that separated them needed no int8: on the same pairs and the same separation, fp16(t) against fp16(t-2) reads 0.191% / 0.139% / 0.158% on Chainsaw... | `harness/model/esrgan-compact/pages/int8-d2-control.txt` | `int8-fails-on-bd` |
| `gate-exceeds-acceptance-bar` | superseded | reuse | The gate's reuse moves 18 of 481 frames past the bar the gate family was certified on: the worst frame by share (164) has 0.49372% of its pixels more than 8 levels off the ungated render, and the worst peak on the... | `harness/docs/wsp/verified/gate-default-vs-ungated.txt` | `gate-exceeds-bar-on-bd` |
| `b3-prelu-forms` | current | engine | At C=32 the PReLU fuses (19 myelin, 23.51 ms); the a*x+(1-a)*relu rewrite fuses too and is 6% slower (25.06 ms); scalar-slope LeakyReLU breaks fusion (26.89 ms). | `harness/docs/wsp/verified/prelu-forms.txt` | — |
| `streams-no-overlap` | current | engine | A second stream buys 1.001x of throughput on both a 87.9 ms split plan and a 54.0 ms fused one, with SM at 100% and 155-162 W of a 165 W cap: no overlap, so the strips proposal cannot pay its halo tax. | `harness/docs/wsp/verified/streams.txt` | — |
| `pyramid-budget` | current | engine | The L2 reuse buffer is 7.5 MB at 1080p and 15.0 MB at 4K, both inside 32 MiB, but the fp16 compute floor (33.1 / 132.2 ms) sits above the unabsorbed DRAM time (29.5 / 118.0 ms), so absorbing the traffic cannot raise... | `harness/docs/wsp/verified/pyramid-budget.txt` | — |
| `cone-budget` | current | reuse | The cone is 2.54x less work than the cylinder at r=5 and 2.12x at r=10 (1-D control reproduces the ledger's 2.00x), but sixteen launches cost 0.08 ms while the work at r<=20 is below that: the prize is 0.08-0.27 ms... | `harness/docs/wsp/verified/cone-budget.txt` | — |
| `int8-window-measured` | current | int8 | The window is 36.19 ms = 27.63 fps against a same-process fp16 TensorRT plan at 48.94 ms = 20.43 fps (1.35x this draw, 1.41x on an earlier one - the fp16 plan read 48.94-55.61 ms across today's runs). | `harness/model/esrgan-compact/pages/int8-window.txt` | — |
| `int8-body-hop` | current | int8 | One hop is 1.82 ms at BLOCK_M 256 with 4 warps (84 TOPS), 2.38 ms at 128/4 and 4.06 at 64/4; BLOCK_M 512 with 4 warps collapses to 79 ms/hop (register pressure). | `harness/model/esrgan-compact/pages/int8-window.txt` | — |
| `int8-peak-unmet` | superseded | int8 | Twelve configurations were measured for the peak, and every one lands between 29 and 55 levels against bar_int8_peak = 20: margin 1.2 with per-tensor grids reads 29 levels at 0.124% share, while the hybrid that... | `harness/model/esrgan-compact/pages/int8-window.txt` | `int8-fails-on-bd` |
| `int8-live-verdicts` | superseded | int8 | The product accepts int8 where the material is easy (smoke clip: 0.003% share, peak 13 -> int8, body 37.9 ms) and refuses it on BOTH real titles on the DEPTH-2 composition: Violet d1 0.058% / d2 0.122%, Chainsaw d1... | `harness/model/esrgan-compact/pages/int8-live.txt` | `int8-fails-on-bd` |
| `e37-reachability` | current | reuse | The premise of rve-hr-reference-cache ("the gate stores ONE reference") is stale: the gate keeps a chain and certified depth 4 on Violet (p90 1.85/4.66/6.98/9.61 against a limit of 12, monotonically worse) and depth... | `harness/model/esrgan-compact/pages/int8-live.txt` | — |
| `gate-exceeds-bar-on-bd` | current | reuse | Where the luma gate engages on BD material it exceeds the acceptance bar: 0.52379% of pixels more than 8 levels off on the worst frame (219), 17 of 539 frames above 0.1%, worst 64 px block mean 11.15. | `harness/docs/wsp/verified/gate-bd.txt` | — |
| `noise-floor-rises-on-bd` | current | reuse | The noise floor RISES when the 4 Mbps re-encode is replaced by the BD: Violet's same shot reads 1.23 at 4.038 Mbps and 1.67 at 37.715 Mbps; Chainsaw's calm shot 0.66 against 1.00. | `harness/docs/wsp/verified/gate-bd.txt` | — |
| `int8-fails-on-bd` | superseded | int8 | On BD material int8's accuracy is a property of the CLIP, not of the engine, and it spans two orders of magnitude: Violet reads 0.53318% of pixels above 8 levels on the worst frame (29) with reuse OFF - 356 of 494... | `harness/docs/wsp/verified/gate-bd.txt` | `int8-body-vs-model` |
| `int8-probe-population-shifts` | current | int8 | The probe's numbers are not a function of the clip alone: on BD Violet it reads engine 0.082% / composition 0.266% / peak 25 on 7 pairs in an fp16 run and engine 0.688% / composition 0.918% / peak 68 on 7 pairs in an... | `harness/docs/wsp/verified/gate-bd.txt` | — |
| `reuse-gate-reopened` | superseded | reuse | The owner reopened frame reuse for investigation, naming the failure the closed lane never had a theory for: the gate only behaves on binary/flat-fill content, on digital noise it stops reusing, and when it does... | `harness/docs/wsp/verified/gate-bd.txt` | `reuse-correction-limit` |
| `reuse-gate-shelved` | superseded | reuse | Frame skipping (the temporal reuse gate) is shelved by owner decision AND IS OFF BY DEFAULT: on a 1080p source the gate's noise floor is almost always above its 1.5 refusal limit, because the material always carries... | `harness/docs/wsp/verified/gate-bd.txt` | `reuse-ships-on-with-correction` |
| `int8-body-vs-model` | current | int8 | Against what the weights actually compute, the int8 body is 5-25x under the 0.1% bar: 0.01684, 0.01519, 0.00505, 0.00914, 0.01917, 0.00762 and 0.00442% of pixels more than 8 levels off on frames 29, 44, 100, 169,... | `harness/model/esrgan-compact/pages/int8-scales-bd.txt` | — |
| `engine-vs-model-uncertain` | current | engine | The fp16 engine's own deviation from the weights is 0.055-0.087% of pixels above 8 levels on two frames once both sides are pushed through the same 4:2:0 round trip - under the bar, but not zero, and 3-10x larger... | `harness/model/esrgan-compact/pages/int8-scales-bd.txt` | — |
| `int8-certification-withdrawn` | current | int8 | The probe's certification is withdrawn from the evidence chain, and the probe ships as calibration only. | `harness/model/esrgan-compact/pages/int8-probe-cost-2026-11-19.txt` | — |
| `int8-picture-depends-on-warmup` | superseded | int8 | The rendered pixels are not a function of the configuration alone. | `harness/model/esrgan-compact/pages/int8-certificate-removal.txt` | `int8-body-built-before-calibration` |
| `int8-body-built-before-calibration` | current | int8 | The certificate's fp16 reference called the upscaler, the upscaler built the int8 body, and the body - having no calibration frames yet - calibrated on one frame. | `harness/model/esrgan-compact/pages/int8-calibration-ordering.txt` | — |
| `reuse-correction-limit` | current | reuse | The correction this lane now has is measured, and so is its limit. | `harness/docs/wsp/verified/reuse-mv-reference.txt` | — |
| `reuse-residual-imperceptible` | current | reuse | The residual of the shipped correction is imperceptible. | `projects/rve/docs/notes/PRIOR-ART-reuse-detail-2026-11-20.md` | — |
| `reuse-ships-on-with-correction` | current | reuse | The temporal reuse gate is ON by default and a reused frame is emitted with the frequency-split recursive correction. | `harness/docs/wsp/verified/reuse-decision-statistic.txt` | — |
| `int8-tail-epilogue` | current | int8 | The tail convolution, the pixel shuffle and the residual run in ONE kernel and the render is byte-identical: 0 of 24,883,200 values differ, and all 494 delivered frames are identical between the two arms. | `harness/model/esrgan-compact/pages/int8-tail-epilogue.txt` | — |
| `int8-head-fusion` | current | int8 | The head convolution, its bias, the PReLU and the int8 requant run in one kernel that writes the int8 codes: 5.658 ms as shipped (cuDNN conv plus a separate PReLU plus the quantise pass) against 0.662 ms, and... | `harness/model/esrgan-compact/pages/int8-head-fusion.txt` | — |
| `int8-hop-halo-chain` | current | int8 | The halo is a property of the store address, not a copy: every hop writes into the next hop's padded buffer at a (+1, +1) offset, so no hop carries a bounds mask and only the border is zeroed, once per frame (0.080 ms). | `harness/model/esrgan-compact/pages/int8-hop-halo-chain.txt` | — |
| `int8-epilogue-fold` | current | int8 | Folding the epilogue's per-element divide into the incoming rescale (k = w_scale/out_scale and c = bias/out_scale, valid because PReLU is homogeneous of degree one) is faster in 8 of 8 rounds: 1.832 to 1.772 ms per... | `harness/model/esrgan-compact/pages/int8-epilogue-fold.txt` | — |
| `int8-hop-g3` | current | int8 | Per-row weight scales are affordable if the accumulation stays in int32: three accumulators (one per kernel row), converted only after the loop, take the worst held-out frame from 0.114% to 0.0917% for 2.63 ms on... | `harness/model/esrgan-compact/pages/int8-window.txt` | — |
| `int8-hop-csplit` | current | int8 | Splitting the 64 output channels across CTAs - the last occupancy lever Triton can express on this kernel - loses in every arm: 2 x 32 ch reads 2.632 ms against 1.591 ms for the shipped 64 ch per CTA (-65.4%) at 4... | `harness/model/esrgan-compact/pages/int8-hop-csplit.txt` | — |
| `int8-wall-product` | current | int8 | int8 buys 1.4-1.7x of wall clock per frame in the product, session-dependent: 1.40x and 1.48x (11-19, Violet and Chainsaw), 1.55x (11-19, Violet, int8-wall-final), 1.68x (2026-12-07, Violet: 60.89 -> 36.28 ms, pairs... | `harness/model/esrgan-compact/pages/int8-wall-defaults.txt` | — |
| `int8-hop-index-arith` | current | int8 | The hop's ~0.59 ms/launch constant is NOT the index arithmetic: making W a tl.constexpr reads 1.6591 ms against 1.6865 (1.017x) and a 2-D tile with no division 1.6681 (1.011x), both flipping sign across rounds while... | `harness/model/esrgan-compact/pages/int8-hop-roof.txt` | — |
| `int8-smoothing` | current | int8 | SmoothQuant-style activation smoothing HURTS this body: worst-frame share 1.424154% and peak 29.07 at alpha 0.5, 0.129762% and 19.3 at alpha 0.3, against 0.000229% and peak 9.87 with the knob off (bars 0.1% and 20). | `harness/model/esrgan-compact/pages/int8-smoothing.txt` | — |
| `int8-hop-l1-bound` | current | int8 | The hop is L1/TEX-throughput bound: L1/TEX 77.06% is the busiest pipe against DRAM 59.15% and L2 46.81%, with an L1 hit rate of 22.07% and an L2 hit rate of 91.41%; 57.47% of cycles have no eligible warp and 0.75 of... | `harness/model/esrgan-compact/pages/int8-hop-ncu.txt` | — |
| `int8-hop-row-reuse-dp4a` | current | int8 | Row reuse is bit-exact and 1.6x SLOWER in dp4a: 13.840 / 14.231 / 13.959 ms for F=2/4/8 against 8.785 ms for the 9-gather reference, with 0 of 2.07 M codes differing from a same-epilogue reference. | `harness/model/esrgan-compact/pages/int8-hop-row-reuse.txt` | — |

### Table B — every record file

A page "reads" a record file when the page text names that `.jsonl` file. A verdict "rests on" a file when its `evidence` is one of those pages (or the record file itself). `—` in the last column means **no verdict does** — the measurement exists, the conclusion does not.

| file | records n | page that reads it | verdict resting on it |
|---|---|---|---|
| `records/block-mean-2x2.jsonl` | 3 | `block-mean-2x2.txt` | — |
| `records/blockmax-and-veto-cost.jsonl` | 3 | `blockmax-and-veto-cost.txt` | — |
| `records/cone-budget.jsonl` | 17 | `cone-budget.txt` | — |
| `records/control-ceiling.jsonl` | 1 | `control-ceiling.txt` | — |
| `records/eight-second-sweep.jsonl` | 6 | `eight-second-sweep.txt` | — |
| `records/engine-fp16.jsonl` | 6 | `engine-fp16.txt` | — |
| `records/engine-int8.jsonl` | 11 | `engine-int8.txt` | — |
| `records/fast-preset.jsonl` | 4 | `fast-preset-second-family.txt` | — |
| `records/flip-condition.jsonl` | 4 | `flip-condition.txt` | — |
| `records/fp16-engine.jsonl` | 17 | `fp16-engine-layers.txt` | — |
| `records/frame-pack-queue.jsonl` | 26 | — | — |
| `records/frame-pipeline.jsonl` | 16 | `frame-pipeline.txt` | — |
| `records/frame-upload.jsonl` | 12 | — | — |
| `records/gate-action-scenes.jsonl` | 6 | `gate-action-scenes.txt` | — |
| `records/gate-bd.jsonl` | 76 | `gate-bd.txt` | — |
| `records/gate-channel-max-calm.jsonl` | 6 | `gate-channel-max-calm.txt` | — |
| `records/gate-channel-max-product.jsonl` | 5 | `gate-channel-max-product.txt` | — |
| `records/gate-channel-max.jsonl` | 10 | `gate-channel-max.txt` | — |
| `records/gate-decision-vs-acceptance.jsonl` | 2 | `gate-decision-vs-acceptance.txt` | — |
| `records/gate-default-vs-ungated.jsonl` | 5 | `gate-default-vs-ungated.txt` | — |
| `records/gate-roc.jsonl` | 8 | `gate-roc.txt` | — |
| `records/hook-cost.jsonl` | 5 | `hook-cost.txt` | — |
| `records/input-path.jsonl` | 8 | `input-path.txt` | — |
| `records/luma-cell-block-mean.jsonl` | 3 | `luma-cell-block-mean.txt` | — |
| `records/payload-guard-pair.jsonl` | 4 | — | — |
| `records/pipe-ab.jsonl` | 20 | — | — |
| `records/prelu-forms.jsonl` | 4 | `prelu-forms.txt` | — |
| `records/preview-cost.jsonl` | 9 | `preview-cost.txt` | — |
| `records/preview-minify.jsonl` | 6 | — | — |
| `records/probe-adversarial.jsonl` | 4 | `probe-adversarial.txt` | — |
| `records/probe-cost.jsonl` | 5 | `int8-probe-cost-2026-11-19.txt`, `probe-cost.txt` | — |
| `records/probe-mirror-and-blockmax.jsonl` | 5 | `probe-mirror-and-blockmax.txt` | — |
| `records/probe-owner-and-scan-cost.jsonl` | 5 | `probe-owner-and-scan-cost.txt` | — |
| `records/probe-owner-split-and-band.jsonl` | 4 | `probe-owner-split-and-band.txt` | — |
| `records/probe-threshold-invariance.jsonl` | 3 | `probe-threshold-invariance.txt` | — |
| `records/product-probe-engine.jsonl` | 4 | `product-probe-engine.txt` | — |
| `records/pyramid-budget.jsonl` | 8 | `pyramid-budget.txt` | — |
| `records/ratio-floor-payload-and-peak.jsonl` | 4 | `ratio-floor-payload-and-peak.txt` | — |
| `records/residual-scale-ve.jsonl` | 6 | `residual-scale-ve.txt` | — |
| `records/residual-scale.jsonl` | 6 | `residual-scale.txt` | — |
| `records/reuse-decision-statistic.jsonl` | 42 | `reuse-decision-statistic.txt` | — |
| `records/reuse-motion-content.jsonl` | 5 | `reuse-motion-content.txt` | — |
| `records/reuse-mv-reference.jsonl` | 8 | `reuse-mv-reference.txt` | — |
| `records/reuse-structural-gate.jsonl` | 2 | `reuse-structural-gate.txt` | — |
| `records/seek-e1-stage-attribution.jsonl` | 3 | — | — |
| `records/shipped-cell-and-coverage.jsonl` | 4 | `shipped-cell-and-coverage.txt` | — |
| `records/shot-cascade.jsonl` | 1 | `shot-cascade.txt` | — |
| `records/sources-bd.jsonl` | 21 | `sources-bd.txt` | — |
| `records/splitter-stage-attribution.jsonl` | 1 | — | — |
| `records/startup-split.jsonl` | 4 | `startup-split.txt` | — |
| `records/streams.jsonl` | 2 | `streams.txt` | — |
| `records/tenbit-pipe.jsonl` | 9 | `tenbit-pipe.txt` | — |
| `records/wall-fixed-cost.jsonl` | 6 | `wall-fixed-cost.txt` | — |
| `records/int8-1440x1080-native.jsonl` | 4 | — | — |
| `records/int8-1440x1080.jsonl` | 14 | — | — |
| `records/int8-and-violet-sweeps.jsonl` | 10 | `int8-and-violet-sweeps.txt` | — |
| `records/int8-beacon-scale.jsonl` | 14 | `int8-beacon-scale.txt` | — |
| `records/int8-block-probe.jsonl` | 2 | — | — |
| `records/int8-block.jsonl` | 2 | `int8-block.txt` | — |
| `records/int8-body-ve.jsonl` | 3 | `int8-body-ve.txt` | — |
| `records/int8-calib-crops.jsonl` | 10 | `int8-calib-crops-wired.txt` | — |
| `records/int8-calib-fade.jsonl` | 4 | `int8-calib-fade.txt` | — |
| `records/int8-calib-seq.jsonl` | 4 | `int8-calib-seq.txt` | — |
| `records/int8-calibration-crops-spread.jsonl` | 4 | `int8-calibration-crops.txt` | — |
| `records/int8-calibration-crops.jsonl` | 8 | `int8-calibration-crops.txt` | — |
| `records/int8-calibration-ordering.jsonl` | 12 | `int8-calibration-ordering.txt` | — |
| `records/int8-certificate-removal.jsonl` | 16 | `int8-certificate-removal.txt` | — |
| `records/int8-d2-control.jsonl` | 18 | `int8-d2-control.txt` | — |
| `records/int8-defaults-material.jsonl` | 15 | `int8-defaults-material.txt` | — |
| `records/int8-encoder-delta.jsonl` | 16 | — | — |
| `records/int8-epilogue-fold-pair.jsonl` | 4 | — | — |
| `records/int8-epilogue-fold.jsonl` | 20 | `int8-epilogue-fold.txt` | — |
| `records/int8-frame-accounting.jsonl` | 22 | `int8-frame-accounting.txt` | — |
| `records/int8-grid-k-ladder.jsonl` | 132 | — | — |
| `records/int8-grid-k-perlayer.jsonl` | 4 | `int8-grid-k-perlayer.txt` | — |
| `records/int8-grid-k.jsonl` | 12 | — | — |
| `records/int8-grid-pick-cost.jsonl` | 2 | `int8-grid-pick-cost.txt` | — |
| `records/int8-head-conv.jsonl` | 5 | `int8-head-conv.txt` | — |
| `records/int8-head-fusion-pair.jsonl` | 4 | — | — |
| `records/int8-head-fusion.jsonl` | 16 | `int8-head-fusion.txt` | — |
| `records/int8-hop-activation-entropy.jsonl` | 4 | `int8-hop-activation-entropy.txt` | — |
| `records/int8-hop-band-schedule.jsonl` | 6 | `int8-hop-band-schedule.txt` | — |
| `records/int8-hop-batch.jsonl` | 3 | `int8-hop-batch.txt` | — |
| `records/int8-hop-cache.jsonl` | 5 | `int8-hop-smem.txt` | — |
| `records/int8-hop-constant.jsonl` | 6 | `int8-hop-constant.txt` | — |
| `records/int8-hop-csplit.jsonl` | 4 | `int8-hop-csplit.txt` | — |
| `records/int8-hop-dram.jsonl` | 6 | `int8-hop-dram.txt` | — |
| `records/int8-hop-fuse2.jsonl` | 2 | — | — |
| `records/int8-hop-graph.jsonl` | 6 | `int8-hop-graph.txt` | — |
| `records/int8-hop-halo-pair.jsonl` | 4 | — | — |
| `records/int8-hop-halo.jsonl` | 11 | `int8-hop-halo-chain.txt` | — |
| `records/int8-hop-inline-compression.jsonl` | 2 | — | — |
| `records/int8-hop-loads.jsonl` | 5 | `int8-hop-loads.txt` | — |
| `records/int8-hop-mma.jsonl` | 15 | — | — |
| `records/int8-hop-ncu.jsonl` | 17 | `int8-hop-ncu.txt` | — |
| `records/int8-hop-occupancy.jsonl` | 12 | `int8-hop-occupancy.txt` | — |
| `records/int8-hop-persistent.jsonl` | 5 | `int8-hop-persistent.txt` | — |
| `records/int8-hop-prefetch.jsonl` | 6 | `int8-hop-prefetch.txt` | — |
| `records/int8-hop-roof.jsonl` | 10 | `int8-hop-roof.txt` | — |
| `records/int8-hop-row-reuse.jsonl` | 4 | `int8-hop-row-reuse.txt` | — |
| `records/int8-hop-sensitivity.jsonl` | 16 | `int8-hop-sensitivity.txt` | — |
| `records/int8-hop-separability.jsonl` | 4 | — | — |
| `records/int8-hop-staging-async.jsonl` | 4 | `int8-hop-staging-async.txt` | — |
| `records/int8-hop-store-residency.jsonl` | 5 | `int8-hop-store-residency.txt` | — |
| `records/int8-hop-tapreuse.jsonl` | 3 | `int8-hop-tapreuse.txt` | — |
| `records/int8-hop-tile-reuse.jsonl` | 7 | `int8-hop-tile-reuse.txt` | — |
| `records/int8-hop-tile-sweep.jsonl` | 6 | — | — |
| `records/int8-hop-tiles.jsonl` | 7 | `int8-hop-tiles.txt` | — |
| `records/int8-hop-traverse.jsonl` | 3 | — | — |
| `records/int8-hop-unexplored-levers.jsonl` | 6 | `int8-hop-unexplored-levers.txt` | — |
| `records/int8-ink-lift.jsonl` | 5 | `int8-ink-lift.txt` | — |
| `records/int8-live.jsonl` | 12 | `int8-live.txt` | — |
| `records/int8-pack-ring-pair.jsonl` | 4 | — | — |
| `records/int8-pack-ring.jsonl` | 16 | `int8-pack-ring.txt` | — |
| `records/int8-pipeline-ve.jsonl` | 3 | `int8-pipeline-ve.txt` | — |
| `records/int8-price-predictor.jsonl` | 10 | `int8-price-predictor.txt` | — |
| `records/int8-probe-cost.jsonl` | 3 | `int8-probe-cost-2026-11-19.txt` | — |
| `records/int8-scales-bd.jsonl` | 9 | `int8-scales-bd.txt` | — |
| `records/int8-smoothing.jsonl` | 6 | `int8-smoothing.txt` | — |
| `records/int8-startup-split2.jsonl` | 7 | `int8-startup-split2.txt` | — |
| `records/int8-sub8-codes.jsonl` | 8 | `int8-sub8-codes.txt` | — |
| `records/int8-tactics.jsonl` | 2 | `int8-tactics.txt` | — |
| `records/int8-tail-csc.jsonl` | 20 | `fp16-engine-layers.txt`, `int8-tail-csc.txt` | — |
| `records/int8-tail-hop-pair.jsonl` | 4 | — | — |
| `records/int8-tail-hop.jsonl` | 22 | `int8-tail-hop.txt` | — |
| `records/int8-tail-layout-ratio.jsonl` | 32 | — | — |
| `records/int8-tail-layout.jsonl` | 108 | `int8-tail-layout.txt` | — |
| `records/int8-tail-shuffle-pair.jsonl` | 4 | — | — |
| `records/int8-tail-shuffle.jsonl` | 12 | `int8-tail-epilogue.txt` | — |
| `records/int8-tail-split.jsonl` | 12 | `int8-tail-split.txt` | — |
| `records/int8-triton-warm.jsonl` | 2 | `int8-triton-warm.txt` | — |
| `records/int8-ultra.jsonl` | 7 | — | — |
| `records/int8-wall-2026-12-07.jsonl` | 3 | — | — |
| `records/int8-wall-ab.jsonl` | 72 | `int8-wall-ab.txt` | — |
| `records/int8-wall-defaults.jsonl` | 63 | `int8-wall-defaults.txt` | — |
| `records/int8-wall-final.jsonl` | 16 | — | — |
| `records/int8-width.jsonl` | 20 | `int8-native-width.txt` | — |
| `records/int8-window.jsonl` | 5 | `int8-window.txt` | — |
| `records/model-fit.jsonl` | 110 | — | — |
| `records/model-prelu.jsonl` | 3 | `model-prelu.txt` | — |
| `records/peak-look.jsonl` | 4 | `peak-look.txt` | — |
| `records/prelu-form-third-model.jsonl` | 7 | — | — |
| `records/prelu-form.jsonl` | 15 | `prelu-form-int8.txt` | — |
| `records/rrdb-scope.jsonl` | 5 | `rrdb-scope.txt` | — |
| `records/span-app.jsonl` | 1 | `span-int8-scope.txt` | — |
| `records/startup-split-crops.jsonl` | 4 | `int8-calib-crops-wired.txt` | — |
| `records/trt-int8-calibrated.jsonl` | 44 | `trt-int8-calibrated.txt` | — |
| `records/trt-reference.jsonl` | 4 | `trt-reference.txt` | — |
| `records/violet-calibration-fix.jsonl` | 4 | `violet-calibration-fix.txt` | — |
| `records/violet-int8-forced.jsonl` | 4 | `violet-int8-forced.txt` | — |

The five technique sets that used to be measured with no conclusion - tail shuffle, head fusion, halo chain, epilogue fold and the g3 three-accumulator variant - were registered as verdicts on 2026-12-07 (`int8-tail-epilogue`, `int8-head-fusion`, `int8-hop-halo-chain`, `int8-epilogue-fold`, `int8-hop-g3`), each with its `scope` and the page as evidence. The channel-split experiment got one too (`int8-hop-csplit`, a negative result), so as of that date no record file is conclusion-less. A new page with records and no verdict shows up here as a `-` in the last column; the gate fails when that changes without this paragraph.

## 7. Production map (executable code, not comments)

The corpus describes measurements; production is what the program executes. This table pins each technique to a **repo-relative `path:line` holding an executable statement** — an env default, a dispatch, a call site, a guard or a `raise`. A comment, a page or a verdict is never evidence in the last column. Statuses use exactly: `shipped-on`, `shipped-opt-in-default-off`, `lab-only`, `withdrawn`, `not-in-code`. Where int8 is marked opt-in, the reason is the CLI default `best` → fp16; `--quality_preset fast` or `--int8_fit int8` selects the body (`backend/src/render_video.py:100`).

| technique / claim | verdict | page | records n | production status | code evidence |
|---|---|---|---|---|---|
| `int8-window` | `int8-window-measured` | `int8-window.txt` | 5 | shipped-opt-in-default-off | `backend/rve-backend.py:629` :: default="best", |
| `int8-triton-block` | `int8-triton-block` | `int8-block.txt` | 2 | shipped-opt-in-default-off | `backend/src/pytorch/compact/int8_body.py:890` :: hop_padded_kernel[grid](src_h, |
| `int8-tail-shuffle` | `int8-tail-epilogue` | `int8-tail-epilogue.txt` | 12 | shipped-opt-in-default-off | `backend/src/pytorch/compact/int8_body.py:967` :: tail_int8_shuffle_kernel[grid]( |
| `int8-head-fusion` | `int8-head-fusion` | `int8-head-fusion.txt` | 16 | shipped-opt-in-default-off | `backend/src/pytorch/compact/int8_body.py:188` :: self.head_fused = ( |
| `int8-hop-halo` | `int8-hop-halo-chain` | `int8-hop-halo-chain.txt` | 11 | shipped-opt-in-default-off | `backend/src/pytorch/compact/int8_body.py:170` :: self.hop_halo = str(os.environ.get("RVE_HOP_HALO", "1")) |
| `int8-epilogue-fold` | `int8-epilogue-fold` | `int8-epilogue-fold.txt` | 20 | lab-only | `backend/src/pytorch/compact/int8_body.py:162` :: self.fold = int(os.environ.get("RVE_INT8_EPILOGUE_FOLD", "0")) |
| `int8-hop-csplit` | `int8-hop-csplit` | `int8-hop-csplit.txt` | 4 | not-in-code | `backend/src/pytorch/compact/int8_body.py:892` :: BLOCK_M=self.block_m, C=self.cpad, READ_PADDED=rp, |
| `body_kernel_g3` | `int8-hop-g3` | `int8-window.txt` | 5 | lab-only | `harness/model/esrgan-compact/scripts/int8_pipeline.py:79` :: def body_kernel_g3( |
| `int8-graph-launcher` | `int8-graph-launcher` | `int8-block.txt` | 2 | lab-only | `harness/model/esrgan-compact/scripts/int8_graph.py:132` :: g = torch.cuda.CUDAGraph() |
| `int8-certification-withdrawn` | `int8-certification-withdrawn` | `int8-probe-cost-2026-11-19.txt` | 3 | withdrawn | `backend/src/render_video.py:2419` :: _certify = _forced not in |
| `int8-body-built-before-calibration` | `int8-body-built-before-calibration` | `int8-calibration-ordering.txt` | 12 | shipped-opt-in-default-off | `backend/src/pytorch/upscale_torch.py:728` :: if getattr(self, "int8Frames", None) is None: |
| `int8-split-calibration` | `int8-split-calibration` | `int8-calibration-ordering.txt` | 12 | shipped-opt-in-default-off | `backend/src/pytorch/upscale_torch.py:750` :: body.calibrate(_frames) |
| `int8-asymmetric` | `int8-asymmetric` | `int8-block.txt` | 2 | lab-only | `harness/model/esrgan-compact/scripts/int8_accuracy_sim.py:136` :: if asym: |
| `int8-tail-csc` | — | `int8-tail-csc.txt` | 20 | shipped-opt-in-default-off | `backend/src/pytorch/compact/int8_body.py:219` :: self.tail_yuv = bool(str(os.environ.get("RVE_TAIL_YUV", "1")) |
| `int8-grid-k-predict` | — | `int8-grid-k-predict.txt` | 12 | shipped-opt-in-default-off | `backend/src/pytorch/compact/int8_body.py:146` :: self.grid_auto = str(_k_env or "").lower() in ("auto", "pick") |
| `int8-body-vs-model` | `int8-body-vs-model` | `int8-scales-bd.txt` | 9 | lab-only | `harness/scripts/gate_sweep.py:190` :: ap.add_argument("--reference-kind", default="undeclared", |
| `reuse-ships-on-with-correction` | `reuse-ships-on-with-correction` | `reuse-decision-statistic.txt` | 42 | shipped-on | `backend/rve-backend.py:591` :: default=True, |
| `reuse-correction-limit` | `reuse-correction-limit` | `reuse-mv-reference.txt` | 8 | shipped-on | `backend/src/render_video.py:683` :: self.temporalCorrection = ReferenceFrameCorrector() |
| `reuse-residual-imperceptible` | `reuse-residual-imperceptible` | `reuse-motion-content.txt` | 5 | shipped-on | `backend/src/render_video.py:662` :: self.temporalReuseCorrection = bool(temporal_reuse_correction) |
| `gate-exceeds-bar-on-bd` | `gate-exceeds-bar-on-bd` | `gate-bd.txt` | 76 | shipped-on | `backend/src/render_video.py:734` :: noise_floor_refuse=(None if str(temporal_reuse_statistic) == "coarse" else 1.5), |
| `noise-floor-rises-on-bd` | `noise-floor-rises-on-bd` | `gate-bd.txt` | 76 | shipped-on | `backend/src/render_video.py:972` :: gate_max_chain=int(getattr(self, "temporalReuseMaxChain", 4)), |
| `trt-int8-rate-79` | `trt-int8-rate-79` | `int8-tactics.txt` | 2 | lab-only | `harness/model/esrgan-compact/scripts/probe_int8_tactics.py:97` :: stream = torch.cuda.Stream() |
| `streams-no-overlap` | `streams-no-overlap` | `streams.txt` | 2 | lab-only | `harness/scripts/probe_strips.py:185` :: store.emit(Record( |
| `pyramid-budget` | `pyramid-budget` | `pyramid-budget.txt` | 8 | lab-only | `harness/scripts/pyramid_budget.py:168` :: store.emit(Record( |
| `cone-budget` | `cone-budget` | `cone-budget.txt` | 17 | lab-only | `harness/scripts/cone_budget.py:140` :: rid = store.emit(Record( |
| `b3-prelu-forms` | `b3-prelu-forms` | `prelu-forms.txt` | 4 | lab-only | `harness/scripts/probe_prelu_forms.py:289` :: store.emit(Record( |

`lab-only` means the code that produced the number lives in `harness/scripts/`, not in the render path; `not-in-code` means the executable statement in the last column shows the production path doing something else (the full-width CTA at `int8_body.py:789` has no channel split). `withdrawn` is a decision about a conclusion, not an absent module: the calibration half still ships.

### LIVE-PROOF WANTED (supervisor, app interpreter)

These cannot be settled from a static read; they are not claimed here:

- `LIVE-PROOF WANTED:` `<app-python> -c "from src.pytorch.UpscaleTorch import resolve_int8_fit; print(resolve_int8_fit(None,'best'), resolve_int8_fit(None,'fast'))"` must print `fp16 int8`; that is the observation that makes the int8 rows `shipped-opt-in-default-off` rather than `shipped-on`.
- `LIVE-PROOF WANTED:` render with the app interpreter, `--quality_preset fast`, and watch the RVE log for `int8 head FUSED`, `int8 tail FUSED with shuffle+residual` and `int8 hops: ZERO-HALO buffers in use`. All three must appear on a Compact model; if one is absent, that row's code branch was not taken even though the env default is 1.
- `LIVE-PROOF WANTED:` the same log must carry `int8 calibration frames handed to the body` with a non-zero count and `int8 body first-frame sanity ... NOT an acceptance number`; the latter proves the sanity gate still runs as a gross check, not as the withdrawn probe certificate.

### Reconciling corpus and production

**Corpus says adopted, production does not do it (or only behind a default-off knob)**

- `int8-window-measured`, `int8-triton-block`, `int8-tail-epilogue`, `int8-head-fusion`, `int8-hop-halo-chain`: the pages call the chain "the shipped int8 default", but `backend/rve-backend.py:628` sets `default="best"` and `backend/src/render_video.py:100` resolves that to `fp16`. The body ships; it is opt-in.
- `int8-epilogue-fold.txt` says `fold=1` is "one environment variable away"; on the default halo path `hop_padded_kernel` (`int8_kernels.py:34`) has no `FOLD` parameter, so `RVE_INT8_EPILOGUE_FOLD=1` does not reach a kernel call while `RVE_HOP_HALO` stays at its default 1.
- `reuse-correction-limit`'s scope says "the gate ships off by default"; `backend/rve-backend.py:591` sets `--temporal_reuse` `default=True`, and `reuse-ships-on-with-correction` is the newer product verdict.

**Production does it, no page/verdict records it**

- `backend/src/pytorch/compact/int8_body.py:219-221` turns the tail's yuv420p payload on by default when the body runs (`int8-tail-csc.txt` has records but no verdict).
- `backend/src/pytorch/compact/int8_body.py:146` implements an automatic grid-K pick behind `RVE_INT8_GRID_K=auto` (off by default); `int8-grid-k-predict.txt` has no verdict.
- `backend/src/pytorch/upscale_torch.py:754` executes the first-frame sanity on every body build; no verdict covers the guard as a shipped behaviour (the verdict withdrawn is the probe certificate, not this call).

**Page and code disagree on a number or a default**

- `int8-epilogue-fold.txt:80` ("one environment variable away") vs `backend/src/pytorch/compact/int8_body.py:787` (default halo kernel has no `FOLD` argument).
- `reuse-correction-limit` scope ("ships off by default") vs `backend/rve-backend.py:591` (`default=True`). The corpus itself contradicts its own newer verdict; the executable line wins.
- `int8-hop-halo-chain.txt` reports a negative frame delta while an adjacent *comment* in `int8_body.py:165` still reads `+0.61 ms/frame net (+2.3%)`; the executable default at line 170 and the record file, not the comment, decide the shipped state. Comments are never code evidence here.

## 8. Worked example: "did we measure/build X for ESRGAN compact?"

For every X: verdict → page → records → app file. `none` on the verdict line means the conclusion was never registered, so there is no `scope` and no lifetime; it is a measurement, not a decision.

### The int8 body as shipped

- **Verdict:** `int8-triton-block` — page `int8-block.txt` → records `records/int8-block.jsonl`.
- **Also current:** `int8-window-measured` (page `int8-window.txt`, `records/int8-window.jsonl`) for the whole window, `int8-body-hop` for the swept hop, `int8-body-vs-model` for the model-referenced picture. `trt-int8-two-pass` is superseded by `int8-triton-block`: it measured TRT's builder, not this kernel.
- **Code:** `backend/src/pytorch/compact/int8_body.py` (`Int8Body.__call__`, `Int8Body._build`) and `backend/src/pytorch/compact/int8_kernels.py` (`body_prologue_kernel`, `hop_padded_kernel`). Enabled only when the render selects the fast path (§7).

### The tail epilogue: shuffle + residual

- **Verdict:** `int8-tail-epilogue` — page `int8-tail-epilogue.txt` → records `records/int8-tail-shuffle.jsonl`.
- **Code:** `backend/src/pytorch/compact/int8_kernels.py::tail_int8_shuffle_kernel`, called from `backend/src/pytorch/compact/int8_body.py:864`; the env default `RVE_TAIL_SHUFFLE=1` is at line 203. The page's byte-identity claim is about the fold; with no verdict it has no `scope` field.

### The head fusion

- **Verdict:** `int8-head-fusion` — page `int8-head-fusion.txt` → records `records/int8-head-fusion.jsonl`.
- **Code:** `backend/src/pytorch/compact/int8_kernels.py::head_int8_kernel`, selected by `RVE_HEAD_FUSED` (default 1) in `backend/src/pytorch/compact/int8_body.py:188` and called at line 701.

### The halo chain

- **Verdict:** `int8-hop-halo-chain` — page `int8-hop-halo-chain.txt` → records `records/int8-hop-halo.jsonl`.
- **Code:** `backend/src/pytorch/compact/int8_body.py::_halo_buffers` (line 588), `RVE_HOP_HALO` default at line 170, `hop_padded_kernel` call at line 787 in `backend/src/pytorch/compact/int8_kernels.py`.

### The g3 three-accumulator variant

- **Verdict:** `int8-hop-g3` — page `int8-window.txt` → records `records/int8-window.jsonl`; registered 2026-12-07 so the lab variant has a scope of its own instead of living inside another row's table.
- **Code:** `harness/model/esrgan-compact/scripts/int8_pipeline.py::body_kernel_g3` (line 79), selected with `--kernel g3` / `--g3-layers`. There is no g3 kernel in `backend/src/pytorch/compact/`; it is a lab variant, not the shipped body.

Read this the same way for any other X: find the id in table A, follow the page and its `@claim` ids into table B, then open §7 for whether the code actually runs it by default.

## 9. What a new finding must look like

1. A record file under `verified/records/` with the full tuple; a `measured` record names a run or an artifact, and an artifact is inside the repo with a matching digest (or `artifact_note` says it was not retained).
2. A page under `verified/` stating the question, the arms and the exact run command, with `@claim`/`@below` directives that cite record ids and named bars; `harness.cli check <page> --records <file> --bars harness/docs/claims-bars.json` stays green.
3. A verdict in `verdicts.yaml` with `status`, `scope`, `date`, `statement`, `evidence` pointing at that page; a superseding verdict also needs `superseded_by` resolving to a current one.
4. If the finding is about production, an executable `path:line` in the §7 table and a status from the fixed vocabulary — never a comment, page or verdict as the code evidence.
5. `PYTHONPATH=. python3 -m harness.cli verdicts` green, `python3 -m pytest harness/tests/test_wsp_reading.py -q -o addopts=""` green after updating the generated tables, and every page citation by id, never by a ledger line number.

The full rule is `harness/docs/wsp/README.md` — including the four-layer rule, the artifact rule and what the harness will never check. This guide teaches how to read that corpus; it does not replace it.
