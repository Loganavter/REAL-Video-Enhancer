# Can the sixteen hops be sped up? An audit of the closures (research note, 2026-12-07)

**Status.** Scoping note under the cell's one-file grant. It is **not** a verified page: it lives outside
`verified/`, emits no `@claim`, and this cell ran **no GPU job** (no torch/venv in a clone). Every corpus number
below cites `page:line` or a raw artifact; every literature number cites an arXiv id or a named vendor doc URL;
derived numbers show the arithmetic. Commands are written for the supervisor to run under the GPU lock.
`<PY>` means the supervisor's installed interpreter (the one with torch/Triton 3.9.0, see
`verified/records/int8-block.jsonl:1`) and `<NCU>` means `~/.local/nsight/2026.4.0/ncu` (the build named in
`verified/int8-hop-ncu.txt:64-75`); substitute both literally.

**Bottom line.** Three closures do not survive the audit: (1) the `num_stages=2/3` negative was measured on the
*2026-11-16 prologue kernel and plain masked buffers*, never on the shipped halo kernel; (2) the "stall counters
do not exist on this chip" claim used a metric family that NVIDIA's own 2026.4.0 guide does not document, and
never tried the documented `smsp__warpidsamp_*` family; (3) all six closed knob families were measured on the
**old kernel and plain `(H,W,C)` buffers**, not on the `(H+2,W+2,C)` halo layout now shipped. The largest
untested lever is not a kernel knob at all: pairwise layer fusion removes a pass, and nothing in the corpus
touches it.

---

## 0. The thing being attacked (exact, from the corpus)

| quantity | value | source |
|---|---|---|
| card | RTX 4060 Ti sm_89, 34 SM, 176 dense int8 TOPS, 288 GB/s | `harness/docs/FRAME-BUDGET.md`, the `card` row |
| frame | 38.21 ms; body 31.10 ms; hops 28.00 ms; pack+queue 3.77 ms; other 3.34 ms | `FRAME-BUDGET.md`, the `BODY TOTAL` row and the `## The frame` table |
| one hop in the wall run | 1.750 ms | `FRAME-BUDGET.md`, the `one hop, measured` row |
| one hop, isolated probe | 1.551 ms | `verified/int8-hop-roof.txt:18` (R001) |
| its store | 0.365-0.485 ms, 274 GB/s = 95% of the 288 GB/s roof | `int8-hop-roof.txt:19,26-28`; `int8-hop-occupancy.txt:12-15` |
| its epilogue | 0.112-0.120 ms = 7% | `int8-hop-occupancy.txt:14` |
| gathers+dots | 1.07 ms, of which the first tap is 0.59 ms | `int8-hop-occupancy.txt:15,19-27` |
| occupancy | 3.96 of 12 warps/scheduler, 56.21% no-eligible | `int8-hop-occupancy.txt:31-34` |
| ncu | SM 73.97%, DRAM 55.98%, L2 hit 91.32%, L1 22.3%, LSU 73.9% by instructions, L2 6.1x DRAM | `int8-hop-ncu.txt:16-24`; `int8-hop-dram.txt:18-21`; `int8-hop-tapreuse.txt:80-83` |
| the hop against its ridge | 152.9 GFLOP / 250.6 MB = 610 FLOP/B against 176/0.288 = 611 | `int8-hop-winograd.txt:27-31` |
| picture margin | worst share 0.09169% against a 0.1% bar, peak 55 | `verified/int8-window.txt:35,45-46` |

A millisecond saved in the body is worth ~2.8x a shared millisecond against the 1.2x wall bar
(`FRAME-BUDGET.md`, `## Which side of the ratio a millisecond lands on`), so the hop is the right target even where the frame has a bigger absolute number.

---

## 1. The four suspicious closures, re-audited first

### 1.1 `tl.range(0, 9, num_stages=1)` — the closure is on the WRONG BUILD

The shipped kernels all hard-code `num_stages=1` on the tap loop: `hop_padded_kernel` at
`backend/src/pytorch/compact/int8_kernels.py:52`, `body_prologue_kernel` at `:183`, the tail kernels at
`:157,243,298`.

NVIDIA/Triton primary source (Triton `python/triton/language/core.py`, `class range` docstring,
<https://github.com/triton-lang/triton/blob/main/python/triton/language/core.py>):

> `:param num_stages: pipeline the loop into this many stages (so there are num_stages iterations of the loop
> in flight at once). Note this is subtly different than passing num_stages as a kernel argument. The kernel
> argument only pipelines loads that feed into dot operations, while this attribute tries to pipeline most
> (though not all) loads in this loop.`

And the kernel option defaults to 3 (`third_party/nvidia/backend/compiler.py`, `CUDAOptions.num_stages: int = 3`).
So there are **two separate knobs**: the shipped launch passes no kernel `num_stages` (default 3) but the loop
attribute explicitly sets the *loop* pipeline depth to 1. A reader who read "1, 3 and 5 stages are flat"
(`RESEARCH-LEDGER.md:1902`; `ledger-export.md`, § "The counters are unblocked, and the int8 kernel is not at any limit") was reading a sweep of the **kernel launch argument** via
`harness/model/esrgan-compact/scripts/int8_block_probe.py:217-227`, not of `tl.range`. The same confusion is visible in
`RESEARCH-LEDGER.md:2005-2009`, which found the *kernel* flag leaves `metadata.shared` at 12 288 B for stages
1/2/3/4 — evidence about the launch option, not about `tl.range`.

What was actually tested for `tl.range` pipelining:

* `harness/model/esrgan-compact/docs/claims-int8-stage4.txt:155-156`: `tap_rolled_ms 2.198`, `tap_stages2_ms 2.497`, session
  `stage4` (2026-11-16). `PLAN-int8-graph-2026-11-15.md:1509-1513` repeats it. The kernel of that era is
  preserved in `harness/model/esrgan-compact/scripts/int8_pipeline.py:43-75`: `tl.static_range(9)` / rolled loop over a **plain
  masked `(H,W,C)` buffer**, no halo, with the head/tail not yet fused and a 2.198 ms baseline. The shipped
  hop is 1.551 ms on a zero-halo buffer (`int8-hop-roof.txt:18`), 0.485 ms store-only (`:19`), 7% epilogue
  (`int8-hop-occupancy.txt:14`). A 29% slower result on a kernel with a different prologue, layout and
  epilogue cannot be transferred.
* `verified/int8-hop-prefetch.txt:12-17` and `harness/model/esrgan-compact/scripts/hop_prefetch_probe.py:11-13`: the three arms are
  `rolled (num_stages=1)`, `tl.static_range` unrolled, and *nine explicit `tl.load`s followed by nine dots*.
  That is an explicit load hoist, not the pipeliner. All three still set `tl.range(..., num_stages=1)` in the
  rolled arm (`hop_prefetch_probe.py:80`), and they measured on plain buffers (`hop_prefetch_probe.py:186-189`).
* A repository-wide search of the `hop_*_probe.py` probes finds `num_stages=1` in every one of the 14
  older hop probes **but misses `hop_pipeline_probe.py`, which does exactly this test**: it was added by the
  supervisor on 2026-12-07 (commit `e23fb87a`, in this tree) and runs the shipped `hop_padded_kernel` against
  the same body with `tl.range(..., num_stages=NS)` on the zero-haloed buffers, codes asserted identical first.

  | arm | median of rounds 2+ | vs shipped | round pairs |
  |---|---|---|---|
  | ns1 (shipped) | 1.880 ms | — | 1.661 / 1.833 / 1.928 |
  | ns2 | 1.826 ms | **1.03x** | 0.98 / 1.065 / 1.00 |
  | ns3 | 1.923 ms | 0.98x | — |
  | ns4 | 2.438 ms | **0.77x** (spill) | — |

  Codes identical in all four arms. Measured while two worker cells ran, so the spread is inflated; the effect
  is at best 3% and inside it, and no record was emitted (the run is `verified/logs/hop-pipeline/probe.json`).
  **P1 is therefore already answered on the shipped build, and the answer is negative.**

**Verdict: `tested-valid` on the shipped build (supervisor run, unrecorded)** — the closure was wrong about
*which build* it stood on, and the right build's answer is "no win beyond noise". The prediction this section
wrote before the run ("a 2-stage loop should cut 0.2-0.4 ms/hop; if all arms stay within the arm's own spread the
closure is re-established on the right build") resolved to the second branch: ns2 1.03x, ns3 0.98x, ns4 0.77x.

**P1 — DONE, negative.** `harness/model/esrgan-compact/scripts/hop_pipeline_probe.py` is the experiment this section asked for
(commit `e23fb87a`), and the numbers are in the table above. Re-run it on an idle machine before quoting them as
a record; the direction will not change by 10x.

### 1.2 The 0.59 ms: a measured sub-linear tap profile, an UNMEASURED mechanism

Measured and valid: `int8-hop-roof.txt:18-23` (9 taps 1.551, store-only 0.485, 3 taps 1.072, 1 tap 1.073;
re-productions R001-R005 at `:74-78`), and the same shape in `int8-hop-occupancy.txt:19-27`. The claim
"tap-independent 0.59 ms" is a subtraction, `1.073 - 0.485 = 0.588` ms, not a directly timed component.

The *explanation* ("pipeline fill and drain per launch", `int8-hop-prefetch.txt:54-58`; "launch ramp and memory
system", `int8-hop-roof.txt:48`) has never been measured, and the arithmetic cuts against it:

* A launch ramp would be paid in **every** arm, including store-only (0.485 ms). It is not: the extra 0.59
  appears only when the first tap is added (`int8-hop-roof.txt:19-23`). The store-only arm already performs
  `rows // W`, `rows % W`, the epilogue and the store (`hop_roof_probe.py:64-92`), so a per-launch address or
  ramp fee is inside that 0.485, not inside the 0.588.
* "Fill/drain over 16 200 CTAs" (`int8-hop-prefetch.txt:55-57`) is wrong by an order of magnitude. At 3.96
  warps of 12 per scheduler (`int8-hop-occupancy.txt:31`) a 4-warp CTA gives ~3.96 resident CTAs/SM, so
  34 x 3.96 ~ 135 CTAs in flight against a 16 200-CTA grid (`int8-hop-persistent.txt:13`): 16 200/135 ~ 120
  waves. A one-wave fill/drain is 1.75/120 ~ **0.015 ms**, ~40x smaller than 0.59 ms. A *cold* first wave is
  excluded by the protocol itself: 20 iterations with medians of rounds 2+ (`int8-hop-roof.txt:4`,
  `hop_roof_probe.py:141-149`).
* The 1- and 3-tap arms of `hop_roof_probe.py:70-82` cannot show a pipelining effect at all: with 1 tap there
  is nothing to overlap (`tl.range(0, TAPS, num_stages=1)` at `:71`), and 3 taps have only two successors.
  They are the arms that *define* the constant, so they are not the arms that can falsify a latency story.

What separates the hypotheses (P2): add a **load-only, no-dot** one-tap arm and a **dot-only, preloaded-tile**
arm to the roof probe; also run the 9-tap arm with `num_stages=2/3` (P1). If load-only ~1.07 ms and dot-only
~0.50 ms, the 0.59 is load latency and pipelining is the lever. If both ~0.50 ms, the cost is the dot's
dependency chain and staging/ILP is the lever. If neither moves, "ramp" survives — but only then.

**P2 command:**

```bash
flock -n /var/tmp/opencode/gpu.lock <PY> harness/model/esrgan-compact/scripts/hop_roof_probe.py --rounds 3 --iters 20 \
  --out-file harness/model/esrgan-compact/logs/hop-roof-latency/probe.json   # arms LOAD1, DOT1, FULL9, STORE
```

Expected effect: LOAD1-FULL9 gap ≥0.3 ms identifies load latency; a DOT1 gap ≥0.3 ms identifies mma-chain
latency; both gaps <0.05 ms leaves the ramp hypothesis alive.

Note also: index arithmetic was **already falsified** on the shipped layout —
`verified/logs/hop-index/probe.json` gives shipped/const-W/tile-2d medians 1.686474 / 1.659061 / 1.668102 ms
(1.7% and 1.1%, inside the arm spread), codes identical (0 differing), on padded buffers via
`harness/model/esrgan-compact/scripts/hop_index_probe.py:53-108,142-174`. That closes the named lever from
`int8-hop-roof.txt:45-48`; it does not close pipelining.

### 1.3 "The stall counters do not exist on this chip" — false metric family, untried second route

`verified/int8-hop-ncu.txt:41-45` says all 20 `smsp__warps_issue_stalled_*` counters read `(!) n/a` and
`smsp__pcsamp_*` has zero entries, and concludes "a consumer Ada part does not expose SM warp-state sampling ...
by any profiler".

Two problems:

1. NVIDIA's **Nsight Compute 2026.4.0 Profiling Guide**, §2.4.7 "Warp Stall Reasons"
   (<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons>), documents
   **`smsp__pcsamp_warps_issue_stalled_<reason>`** and **`smsp__warpidsamp_warps_issue_stalled_<reason>`**
   (20 reasons each: `long_scoreboard`, `short_scoreboard`, `mio_throttle`, `math_pipe_throttle`,
   `lg_throttle`, `wait`, `no_instructions`, `not_selected`, ...). The bare `smsp__warps_issue_stalled_*`
   family the page tried is **not the documented name**. The same guide's troubleshooting section says an
   `n/a` value's "most common reason is that the requested metric does not exist ... a typo, or a missing
   suffix ... Finally, the metric might simply not exist for the targeted GPU architecture" — i.e. `n/a` is
   not by itself evidence about silicon.
2. The page profiled `body_prologue_kernel` (`int8-hop-ncu.txt:3-5`), the **old masked kernel**, not the shipped
   `hop_padded_kernel`. Even a valid negative there is on another build.

The same ncu run reports "Warp Cycles Per Issued Instruction 9.04" (`:22`) and the companion page reports
56.21% no-eligible cycles (`int8-hop-occupancy.txt:31-33`) — both are scheduler-state numbers, so an internal
contradiction needs resolving before "no sampler" is asserted.

**P3 (exact line to try).** First discover the suffixes actually present, then profile:

```bash
ncu --query-metrics | grep -E 'warpidsamp_warps_issue_stalled|pcsamp_warps_issue_stalled|tensor_op_imma|waves_per_multiprocessor'
flock -n /var/tmp/opencode/gpu.lock ~/.local/nsight/2026.4.0/ncu --target-processes all \
  -k regex:body_prologue_kernel --launch-skip 20 --launch-count 1 \
  --metrics smsp__warpidsamp_warps_issue_stalled_long_scoreboard,\
smsp__warpidsamp_warps_issue_stalled_short_scoreboard,\
smsp__warpidsamp_warps_issue_stalled_mio_throttle,\
smsp__warpidsamp_warps_issue_stalled_math_pipe_throttle,\
smsp__warpidsamp_warps_issue_stalled_lg_throttle,\
smsp__warpidsamp_warps_issue_stalled_wait,\
smsp__warpidsamp_warps_issue_stalled_no_instructions,\
smsp__warpidsamp_warps_issue_stalled_not_selected,\
smsp__inst_executed_pipe_lsu.sum,sm__inst_executed_pipe_tensor_op_imma.avg.pct_of_peak_sustained_active,\
launch__waves_per_multiprocessor,gpu__time_duration.sum \
  <PY> <body-target.py>
```

The CLI guide accepts base names ("pass the base or full name"); add suffixes from
`--query-metrics-mode suffix` only if the base form is rejected. **Deciding metric:**
`smsp__warpidsamp_warps_issue_stalled_long_scoreboard` (a global/L1TEX dependency = the latency story) against
`...mio_throttle` / `...math_pipe_throttle` / `...not_selected` (issue/pipe = the ramp story). `launch__waves_per_multiprocessor`
decides whether a wave-tail explanation is even dimensionally possible. If `warpidsamp` also reads `n/a`, the
hardware claim is finally evidenced; until then it is an inference from a wrong metric name.

### 1.4 The six closed knob families: which build, which buffer

All pages below are dated 2026-11-19/20. Their scripts allocate a **plain `(1,H,W,C)` int8 buffer** and use
masked `inside = (yy>=0)&...` loads, or launch the app's old `body_prologue_kernel` on that buffer. The zero-halo
layout was only adopted afterwards (`verified/int8-hop-halo-chain.txt:11-22,50-55`; `RVE_HOP_HALO` default 1).
The fused head, fused tail, tail-hop and tail-CSC also landed later (`FRAME-BUDGET.md`, `## What is in this frame because it was measured and adopted`). Therefore every
"shipped" arm in these pages is *not* today's shipped kernel.

| family | page / record | exact build and buffer in the probe | classification | could the conclusion have changed? |
|---|---|---|---|---|
| launch shape (BLOCK_M x warps, 9 arms) | `int8-hop-occupancy.txt:37-53`, O001-O009 | `body_prologue_kernel`, plain masked `(H,W,C)`, batch 1, BM 128/4 "shipped" | `tested-invalid-or-other-layout` | yes: mask-free loads change issue count; register count of `hop_padded_kernel` was never measured |
| tap staging / `num_stages` | `int8-hop-prefetch.txt:12-17`, P001-P003; `claims-int8-stage4.txt:154-156` | static unroll / 9 explicit loads on plain buffers; `tl.range` stages 2 on 2026-11-16 prologue | `tested-invalid-or-other-layout` | yes — P1 is the top suspect; see §1.1 |
| cache/eviction policy (5 arms) | `int8-hop-smem.txt:14-28`, C001-C005 | local masked `hop` on plain `(H,W,C)`, batch 1, BM 128/4 | `tested-invalid-or-other-layout` | partly: padded reads are unmasked with a different address sequence; `.cg` was +1%, inside spread |
| CTA tile shape (2-D, 5 arms) | `int8-hop-tiles.txt:41-49`, T003-T007 | local masked kernel on plain `(H,W,C)`, BM 128/4 | `tested-invalid-or-other-layout` | yes, and decisively for *fusion*: 2-D tiles are worse for one hop but are what makes a fused pair's halo cheap (§2, F1) |
| buffer layout (halo, 2 arms) | `int8-hop-tiles.txt:15-22`, T001-T002 | masked vs a *built* zero halo; the built copy cost 1.591 ms (`int8-hop-tiles.txt:23-27`) | `tested-valid` for the single hop; adopted later as an inline store-offset chain | no — the inline variant was adopted and bit-identical on 494 frames (`int8-hop-halo-chain.txt:31-48`) |
| output-channel split (4 arms) | `int8-hop-csplit.txt:16-28`, X001-X004 | local masked kernel, plain `(H,W,C)`, batch 1 | `tested-invalid-or-other-layout` | unlikely to flip (-65% at 2x32), but never run on the padded build |
| frame batching (3 arms) | `int8-hop-batch.txt:15-28`, Y001-Y003 | flat `B*H*W` plain codes, batch 1/2/3 frames | `tested-invalid-or-other-layout` | no: batching frames is a different axis from fusing layers; codes even differed (`:25-28`) |
| persistent grid (2 arms) | `int8-hop-persistent.txt:11-18`, N001-N003 | `body_prologue_kernel`, plain `(H,W,C)`, 34/68 CTAs | `tested-invalid-or-other-layout` | no: 2.2x slower, and a pass-removal change is not a launch-grid change |

Consequence: the ledger's "twenty-seven configurations, none better than what ships" (`int8-hop-csplit.txt:43-45`)
is literally true of the 2026-11-19 kernel and false as a statement about the 2026-12-07 kernel.

---

## 2. Candidate table

Shorthand: `tested-valid` = a run exists on the build/layout named and the result stands;
`tested-invalid-or-other-layout` = a run exists but on a different kernel/buffer/batch;
`untested` = no run found; `impossible-with-source` = a cited source forbids it on sm_89 or in this API.
Commands P1-P3 are in §1; P4-P8 in §4. For `untested` rows the command and expected effect are inline.

| candidate | mechanism + primary source | what it would change here | tested here? (page, build, buffer) | classification | smallest falsifier + expected effect |
|---|---|---|---|---|---|
| **F0. `tl.range(num_stages=2/3)` on `hop_padded_kernel`** | loop pipelining, Triton `core.py` `range` docstring: "pipeline the loop into this many stages"; distinct from kernel `num_stages` | overlap tap t+1's loads with tap t's dot; attack the 0.59 ms | only stage4 2026-11-16 (`claims-int8-stage4.txt:155-156`) on old prologue + plain masked buffer; 14 hop probes all use 1 | `tested-invalid-or-other-layout` | **P1**: if latency-bound, -0.2..-0.4 ms/hop; if flat within ±5%, close |
| **F1. pairwise layer fusion (2 hops in one launch)** | cross-layer data reuse; arXiv:2007.06000 ("straight, merge, split" fusion, 2.02x on its structures), arXiv:2505.07829 (block-level fusion models memory-tier movement), arXiv:2608.03537 (B2BGEMM fusion) | removes one of every two hops' DRAM write+read: 2 hops ~501 MB -> fused ~265 MB (numbers below) | not measured; `rve-hop-fuse2-cascade` was re-filed as tap reuse and closed via LSU arithmetic (`int8-hop-tapreuse.txt:7,106-109`); `hop_prefetch` staged ONE hop's L2-hot window, `hop_batch` batched frames, `hop_persistent` removed launch overhead | `untested` | **P4**: two-layer fused kernel vs two shipped hops, codes compared. Kill if fused pair ≥3.10 ms or if per-CTA state >48 KB smem / spills; win if ≤2.6 ms (8 pairs -> ~4 ms/frame) |
| **F2. 2-D tile as the fusion enabler** | same mechanism as `int8-hop-tiles.txt:29-55` but objective changes from one-hop time to fused-pair traffic | square tile t x t costs `(t+2)^2/t^2` halo work vs 3.05x for the shipped 128x1 tile | measured **alone** on the plain masked kernel: 64x2 -3.0%, 32x4 -3.0% (`int8-hop-tiles.txt:43-49`) | `tested-invalid-or-other-layout` | included in P4: fail if a 32x4/64x2 fused pair is slower than a 128x1 fused pair *and* both slower than 2 shipped hops |
| **F3. 0.59 ms = launch ramp** | inference in `int8-hop-prefetch.txt:54-58`, `int8-hop-roof.txt:48` | if true, no kernel change can remove it | inference only; tap arms cannot show it (§1.2) | `untested` | **P2** (LOAD1/DOT1/FULL9): ≥0.3 ms gap decides latency vs ramp; wave arithmetic already predicts only 0.015 ms for a one-wave ramp |
| **F4. ncu `warpidsamp` stall breakdown** | NVIDIA Nsight Compute 2026.4.0 Profiling Guide §2.4.7 | decides latency vs issue in one run | page tried bare `smsp__warps_issue_stalled_*` + `pcsamp_*` on old kernel (`int8-hop-ncu.txt:41-45`) | `tested-invalid-or-other-layout` | **P3**: long_scoreboard dominant ⇒ pipelining; mio/math-pipe dominant ⇒ issue; `n/a` on warpidsamp too ⇒ hardware claim stands |
| **F5. kernel-level `num_stages` (default 3)** | Triton `CUDAOptions.num_stages=3`, `compiler.py` | pipeline dot-fed loads | swept 1/3/5 flat, 1.855-1.871 ms (`RESEARCH-LEDGER.md:1902`); `metadata.shared` 12 288 B at 1-4 (`:2005-2009`); old kernel | `tested-invalid-or-other-layout` | no new run needed until F0 is measured; if F0 wins, note the two knobs are independent |
| **F6. `maxnreg` / stripped `.reqntid` + launch bounds** | Triton `CUDAOptions.maxnreg` -> `ttg.maxnreg` -> PTX `.maxnreg` (`third_party/nvidia/backend/compiler.py`); corpus's PTX experiment (`RESEARCH-LEDGER.md:1976-2009,2075-2079`) | 128 regs -> 4 CTAs/16 warps instead of 3/12; predicted 1.766-1.97 ms from a 2.355 base | old kernel, Triton 3.5/3.9; "ignored" verdict at `:2075-2079`; shipped kernel's register count not measured | `tested-invalid-or-other-layout` | **P5**: `maxnreg=128` on `hop_padded_kernel`; parity ~1.55 ms, win ≤1.40 ms, any spill in the mainloop = hypothesis not tested |
| **F7. `warp_specialize=True` on `tl.range`** | Triton `core.py` `range` docstring: "only supported on Blackwell GPUs and only works on simple matmul loops" | not applicable to sm_89 | never tried; no need | `impossible-with-source` | source: `core.py` `range` docstring + `compiler.py` `clc`/`num_ctas` gates at sm_90/sm_100 |
| **F8. `tl.make_block_ptr`** | Triton block pointers | would simplify address arithmetic | `int8-hop-loads.txt:46-48` explicitly says not used; current Triton `core.py:make_block_ptr` raises `NotImplementedError("Block pointers have been removed ...")` | `impossible-with-source` (current Triton) / `tested-valid` on the old API (index probe 1.7%) | source: `core.py:make_block_ptr`; index arithmetic already measured separately in `logs/hop-index/probe.json` |
| **F9. `tl.make_tensor_descriptor` / TMA** | Triton docs: "on NVIDIA GPUs with TMA support ... backed by TMA hardware"; PTX `cp.async.bulk` "Requires sm_90 or higher" | none: Ada sm_89 | not tried | `impossible-with-source` | source: PTX ISA `cp.async.bulk` Target ISA Notes (<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>) and Triton `core.py:make_tensor_descriptor` |
| **F10. PTX TMA `.im2col::w`** | PTX `cp.async.bulk.tensor` qualifiers | would fuse the gather into the copy on Hopper/Blackwell | not tried | `impossible-with-source` | PTX ISA: `.im2col::w` requires sm_100a; Ada has neither TMA nor that qualifier |
| **F11. CUDA `cp.async` (non-bulk)** | PTX `cp.async`: "Requires sm_80 or higher" — available on sm_89 | async global->smem copy for the three-row window | only the CUDA microbench of cooperative staging (`int8-hop-prefetch.txt:25-39`) | `untested` for the real MMA kernel | **P4/P6**: `/opt/cuda/bin/nvcc -arch=sm_89 -O3 -cubin -o /tmp/opencode/sass/hop_async.cubin hop_async.cu` then `<PY> harness/model/esrgan-compact/scripts/hop_staging_launch.py --iters 20`; kill if smem >48 KB or LSU instructions rise >15% (prior microbench -4 to -26%) |
| **F12. `__ldmatrix` + swizzled smem** | PTX ISA §9.7.16.5.15; CUTLASS-style layouts | reduce smem bank conflicts in a staged/fused kernel | no real kernel; only the 40-line scalar microbench (`int8-hop-prefetch.txt:25-35`) | `untested` | only after F1/F11 pass the smem budget; `<NCU> --metrics smsp__inst_executed_op_lds.sum,smsp__inst_executed_op_sts.sum <PY> harness/model/esrgan-compact/scripts/hop_staging_launch.py --iters 1`; kill if LSU instructions rise above 9 -> 11.26/15.09 (`int8-hop-tapreuse.txt:89-94`) |
| **F13. distributed shared memory / thread-block clusters** | CREDIT, arXiv:2609.01864 (1.466x RTX 5090, 1.318x H100, beats Triton baselines); PTX `.shared::cluster` / `mapa` "Requires sm_90 or higher" | would let neighbour CTAs share a tap window | cited as a lead in `int8-hop-tiles.txt:65-68`, never run here | `impossible-with-source` on Ada | source: PTX ISA cluster instructions require sm_90+; CREDIT's numbers are on 5090/H100, not sm_89 |
| **F14. persistent CTA grid** | one CTA/SM loops over tiles | remove launch overhead | `int8-hop-persistent.txt:11-18`: 3.709/2.251 vs 1.703, plain buffer, old kernel | `tested-invalid-or-other-layout` | no re-run needed: 2.2x slower and the launch term is 0.011 ms (`int8-hop-constant.txt:21-22`) |
| **F15. `cudaFuncAttributePreferredSharedMemoryCarveout`** | CUDA Runtime API `cudaFuncSetAttribute` doc: "preferred shared memory-L1 cache split ... only a hint" | larger L1 for the tap window | cache-policy arms (`int8-hop-smem.txt:14-28`) changed eviction, not carveout; L2 hit 91% | `untested` | **P6**: carveout 100% smem vs default; expected <1% because L1 contributes nothing either way (`.cg` +1%, inside spread) |
| **F16. `torch._int_mm` (cuBLASLt int8 GEMM)** | PyTorch `aten/src/ATen/native/cuda/Blas.cpp`: `_int_mm` requires M>16, K%8==0, N%8==0, writes int32 | replace 9 `tl.dot`s with a library GEMM | not tried; lane went straight to Triton | `impossible-with-source` | source: `_int_mm` is a 2-D GEMM with no implicit gather and no beta accumulation. 3x3 over 64 ch needs K=576: im2col codes 2.0736e6 x 576 = **1.19 GB/hop**, at 288 GB/s **4.15 ms** > 1.551 ms; nine K=64 calls each allocate a 531 MB int32 output (~1.5 GB extra traffic) |
| **F17. `torch.compile` int8 path** | PyTorch `torch/_inductor/kernel/mm.py`: `aten__int_mm = ExternKernelChoice(torch._int_mm, ...)` | same library GEMM under a compiler | not tried | `impossible-with-source` | source: inductor lowers to F16, which F16's traffic arithmetic kills; `compile` cannot fuse a 3x3 gather into `_int_mm` |
| **F18. `channels_last` / H2D layout** | torch contiguous vs NHWC; corpus fixed the 16.19 ms NCHW transpose | already in use: kernels index `pix*C+lane` | adopted (`int8-hop-loads.txt:21-26`; `FRAME-BUDGET.md`, `## What is in this frame because it was measured and adopted`) | `tested-valid` | no re-run |
| **F19. fp16 reduction flags (`allow_fp16_reduced_precision_reduction`, etc.)** | PyTorch `torch/backends/cuda/__init__.py` `__getattr__`: cuBLAS fp16/bf16 flags | nothing for int8 codes | not tried | `impossible-with-source` | source: flags are cuBLAS fp16/bf16 only; no int8 accumulator mode exposed |
| **F20. stream-K / split-K for small K** | arXiv:2301.03598 (up to 14x/6.7x over CUTLASS/cuBLAS across 32 824 shapes), arXiv:2407.00044 | balance tiles when the grid under-fills the SM | not tried | `untested` | **P7**: run a split-K variant of the roof probe with 2/4 partial CTAs; expected ~0 because K=64 per tap and the grid is 16 200 CTAs (~120 waves), i.e. the opposite of the under-filled regime the papers target. Kill if <5% win |
| **F21. int8 Winograd F(2,3)/F(4,3)** | arXiv:1509.09308; `verified/int8-hop-winograd.txt:12-21`; `RESEARCH-int8-winograd-2026-12-07.md:19-50` | 2.19x/3.79x fewer ops, but fused staging budget only 0.259/0.350 ms per hop | arithmetic + do-not-build note, no kernel | `tested-valid` (as a do-not-build verdict) | kill criterion already written: fused F2 hop ≥1.292 ms or staging ≥0.259 ms (`RESEARCH-int8-winograd-2026-12-07.md:293-304,329-332`) |
| **F22. `tl.gather` register tap reuse** | `int8-hop-tapreuse.txt:20-31`: 19.895/11.928 ms vs 1.478 | fewer reads | measured on padded `big` buffer with the app's `hop_padded_kernel` reference (`hop_tapreuse_probe.py:124-141`) | `tested-valid` | 13.5x cost; no re-run |
| **F23. 6-bit codes** | `int8-sub8-codes.txt:61,63` (S003/S005): 2.71431% of pixels vs 0.1% bar | 25% less traffic | measured | `tested-valid` | dead on the picture; no re-run |
| **F24. epilogue fold** | `int8-epilogue-fold.txt:43,65,73`: -0.655 ms but 0.029% codes after 16 hops | remove one fp32 divide/element | measured | `tested-valid` | dead on code identity; no re-run |
| **F25. inline halo (store offset)** | `int8-hop-halo-chain.txt:11-22,31-48` | -0.99 ms/frame, bit-identical 494 frames | measured and adopted | `tested-valid` | no re-run |
| **F26. reverse tile order / L2 traversal** | `FRAME-BUDGET.md`, the `reverse tile order on alternate hops` row: 26.577 vs 26.551 ms | keep previous hop's tail in L2 | measured | `tested-valid` | no re-run |
| **F27. CUDA graphs** | `int8-hop-constant.txt:24-32`: launch term 0.011 ms x 17 = 0.19 ms | remove host dispatch | measured | `tested-valid` | no re-run |
| **F28. pack ring (pinned slots)** | `int8-pack-ring.txt:32-38,52-61`: -0.06/-0.04 ms; NVENC +0.07 | overlap the 12.44 MB host payload | measured | `tested-valid` | no re-run |
| **F29. stream/pipeline the pack** | `frame-pipeline.txt:14-24`: -0.01 ms; pack is YCbCr arithmetic | hide IO behind the body | measured | `tested-valid` | no re-run |
| **F30. null writer to split pack+queue** | `frame-pipeline.txt:91-93` explicitly not covered | separate 12.44 MB transfer from ffmpeg slot consumption; floor 1.9-2.4 vs 3.77 ms (`FRAME-BUDGET.md`, the `pack + queue` row) | not measured | `untested` | **P8**: `SINK=null` with a no-op writer; if pack drops to ≤2.4 ms the remaining 1.4 ms is writer back-pressure; if it stays ≥3.5 ms the 3.77 is GPU-side YCbCr work already folded into the tail |
| **F31. PCIe 4.0 slot** | `FRAME-BUDGET.md`, the `pack + queue` row: slot negotiates gen 3 x8, 6.55 GB/s measured | ~1.2 ms off pack | hardware | `impossible-with-source` | source: motherboard slot; not a software lever |
| **F32. skip duplicate frames / static regions** | `FRAME-BUDGET.md`, the `skipping duplicate frames / static regions` row | large on anime | closed by owner policy `rve-reuse-gate-forbidden` | `impossible-with-source` | source: owner decision recorded in `FRAME-BUDGET.md`, the `skipping duplicate frames / static regions` row |

---

## 3. Ranked list: most likely to give a real speedup, in order

1. **F1 pairwise layer fusion with a halo** — the only lever that removes a pass. Two hops move ~501 MB;
   a fused pair moves ~265 MB (2 x [132.7 MB read + 132.7 MB written] vs 132.7 MB read + 132.7 MB written,
   using the 132.7 MB logical plane from `int8-hop-roof.txt:19` and the 250.6 MB/hop DRAM counter from
   `int8-hop-dram.txt:14-16`). Eight fusions save ~1.89 GB/frame, i.e. **~6.5 ms at 288 GB/s** as a pure
   traffic ceiling. The compute floor for 16 hops is 13.9 ms (`FRAME-BUDGET.md`, the `body (above)` row); with a square t x t
   halo overhead of 6% (t=64) that is ~14.7 ms, so 16-18 ms is a ceiling, not a prediction — the observed
   limiter is issue/occupancy, and doubling per-CTA live state may erase the traffic win. Falsifier P4:
   fused pair `< 3.10 ms` and codes inside the 0.1% bar; kill at `>= 3.10 ms` or >48 KB smem.
2. **F0 `tl.range(num_stages=2/3)` on the shipped halo kernel** — one-line change, plausible 0.2-0.4 ms/hop
   (3.2-6.4 ms/frame) if the 0.59 ms is exposed load latency; the only prior negative is on the wrong
   build. Falsifier P1: all arms within ±5% ⇒ close for good.
3. **F4 ncu `warpidsamp` stall breakdown** — not itself a speedup, but it decides rows 1-2 in one profiler
   run instead of more instrumentation. Falsifier P3: `long_scoreboard` vs `mio_throttle`/`math_pipe_throttle`.
4. **F2 square 2-D tile as F1's enabler** — measured negative *for a single hop*, positively disposed for a
   fused pair; only meaningful inside P4.
5. **F6 `maxnreg`/launch-bound frontier on the shipped kernel** — bounded 0 to +10% by the corpus's own
   models (`RESEARCH-LEDGER.md:2022-2038`); falsifier P5, parity 1.55 ms, win ≤1.40 ms.
6. **F7-F13 CUDA routes (cp.async, `__ldmatrix`, swizzled smem)** — only worth funding if F1 or F11 shows a
   staged tile can fit; the cheap forms are already -4 to -26% (`int8-hop-prefetch.txt:25-39`). Cluster/DSMEM
   and TMA are impossible on Ada (sources in table).
7. **F21 Winograd, F20 stream-K, F15 carveout** — low or zero expected effect at this shape; do not run
   before rows 1-5.
8. **Frame, not hop: F30 null writer to split pack+queue** — 3.77 ms against a 1.9-2.4 ms floor
   (`FRAME-BUDGET.md`, the `pack + queue` row), but a body-side ms is worth ~2.8x a shared one (`## Which side of the ratio a millisecond lands on`), so this ranks below
   every hop lever above. P8 decides whether 1.4 ms is recoverable at all.

---

## 4. Exact commands for the untested rows

**P4 — fused pair (two hops in one launch).** Write `hop_fuse2_probe.py` by extending
`hop_halo_chain_probe.py`: for one pair `(layer_k, layer_k+1)` compute a `BLOCK_M+2` row band of layer k into
registers/smem, apply the same epilogue+requant, then run layer k+1 from it; compare the pair's output codes to
two calls of `hop_padded_kernel` (must be 0 differing or the arithmetic comparison is invalid).

```bash
flock -n /var/tmp/opencode/gpu.lock <PY> hop_fuse2_probe.py --rounds 3 --iters 20 \
  --tile 64 --out-file harness/docs/wsp/verified/logs/hop-fuse2/probe.json
```

Effect: shipped pair 2 x 1.551 = 3.102 ms. Kill at fused ≥3.102 ms or codes differing; adopt only if
≤2.6 ms with 0 differing and per-CTA state inside 48 KB smem (or no spill).

**P5 — register cap on the shipped kernel.** Reuse `harness/model/esrgan-compact/scripts/hop_staging_launch.py`'s cubin path
(`:23-60`); strip `.reqntid` from the emitted PTX, patch `.maxnreg 128`, reassemble, launch with
`sharedMemBytes = metadata.shared`, compare bit-exact codes:

```bash
<PY> hop_stages_probe.py --emit-ptx --bm 128 --warps 4 \
  --patch-maxnreg 128 --out harness/docs/wsp/verified/logs/hop-maxnreg/kernel.ptx
nvcc -arch=sm_89 -cubin -o /tmp/opencode/sass/hop128.cubin <patched.ptx>
flock -n /var/tmp/opencode/gpu.lock <PY> harness/model/esrgan-compact/scripts/hop_staging_launch.py --iters 20
```

Effect: parity 1.55 ms (register-frontier model), ≤1.40 ms if warps hide the latency, >1.55 ms with mainloop
spills = hypothesis not tested (`RESEARCH-LEDGER.md:2022-2028,2065-2068`).

**P6 — carveout + cp.async variant.** Only run if P4 passes the smem budget:

```bash
flock -n /var/tmp/opencode/gpu.lock <PY> harness/model/esrgan-compact/scripts/hop_csplit_probe.py --rounds 3 --iters 20 \
  --out-file harness/docs/wsp/verified/logs/hop-carveout/probe.json
# CUDA variant: cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100)
```

Effect: <1% expected (L1 is not the binding term; `.cg` was +1% inside spread, `int8-hop-smem.txt:20-26`).

**P7 — split-K sanity check** (low priority):

```bash
flock -n /var/tmp/opencode/gpu.lock <PY> harness/model/esrgan-compact/scripts/hop_roof_probe.py --rounds 3 --iters 20 \
  --splits 2,4 --out-file harness/docs/wsp/verified/logs/hop-splitk/probe.json
```

Effect: <5% expected; ≥10% would overturn the "grid already saturated" reading of
`int8-hop-persistent.txt:20-26`.

**P8 — split pack+queue** (frame-level):

```bash
ARMS="writer0 writer1" ARM_ENV_WRITER0="RVE_WRITER=null" ARM_ENV_WRITER1="RVE_WRITER=normal" \
  CLIPS="bd_violet20s.mkv" ROUNDS=3 SINK=null harness/scripts/wall_ab.sh
```

Effect: pack line ≤2.4 ms ⇒ 1.4 ms is writer back-pressure (recoverable); ≥3.5 ms ⇒ GPU-side YCbCr, already
folded into the tail (`frame-pipeline.txt:45-56`).

All GPU jobs are one at a time under `flock -n /var/tmp/opencode/gpu.lock`, interleaved, ≥3 rounds, medians of
rounds 2+, both engines cached (skill `rve-evidence`); a single draw is a smoke test, not a measurement.

---

## 5. Sources

**Corpus:** `harness/docs/FRAME-BUDGET.md`; `harness/docs/wsp/verified/int8-hop-{roof,ncu,occupancy,dram,
prefetch,tapreuse,constant,smem,loads,tiles,csplit,batch,persistent,winograd,halo-chain}.txt`;
`int8-pack-ring.txt`; `frame-pipeline.txt`; `int8-window.txt`; `int8-epilogue-fold.txt`;
`harness/docs/RESEARCH-LEDGER.md:1884-2109`; `harness/model/esrgan-compact/docs/RESEARCH-int8-winograd-2026-12-07.md`;
`harness/model/esrgan-compact/docs/claims-int8-stage4.txt:153-176`; `harness/model/esrgan-compact/docs/PLAN-int8-graph-2026-11-15.md:1503-1513`;
`harness/model/esrgan-compact/logs/hop-index/probe.json`; kernels
`backend/src/pytorch/compact/int8_kernels.py:34-217` and probes the `hop_*_probe.py` probes.

**Vendor:** Triton `core.py` (`range`, `dot`, `make_tensor_descriptor`, `make_block_ptr`, `inline_asm_elementwise`
docstrings) and `third_party/nvidia/backend/compiler.py` (`CUDAOptions`),
<https://github.com/triton-lang/triton/blob/main/>; Triton matmul tutorial
<https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html> (autotune configs use
`num_stages=3..5` alongside `BLOCK_SIZE_K`, i.e. staged GEMM loops); Triton programming guide, "compiler ...
shared memory allocation/synchronization",
<https://triton-lang.org/main/programming-guide/chapter-1/introduction.html>; Nsight Compute 2026.4.0 CLI
<https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html> and Profiling Guide §2.4.7
<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons>; PTX ISA
<https://docs.nvidia.com/cuda/parallel-thread-execution/index.html> (`cp.async` sm_80+, `cp.async.bulk` sm_90+,
cluster instructions sm_90+, `.im2col::w` sm_100a); CUDA Runtime API
<https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html> (`cudaFuncSetAttribute` carveout);
PyTorch `aten/src/ATen/native/cuda/Blas.cpp` (`_int_mm_out_cuda`), `torch/_inductor/kernel/mm.py`,
`torch/backends/cuda/__init__.py` (fp16/bf16 reduction flags),
<https://github.com/pytorch/pytorch/tree/main/>.

**Papers (their results in their settings, never restated as ours):** arXiv:1509.09308 (Winograd),
arXiv:2007.06000 (cross-layer reuse, 2.02x), arXiv:2301.03598 and arXiv:2407.00044 (stream-K),
arXiv:2306.14316 and arXiv:2608.20725 (im2win, including tensor-core/multi-precision extension),
arXiv:2404.19331 (conv fusion), arXiv:2505.07829 / arXiv:2510.08726 / arXiv:2506.22169 / arXiv:2608.03537
(operator fusion), arXiv:2510.14719 (warp specialisation), arXiv:2608.10103 (hand-written PTX int8 on Ada
L4: 1.4-1.8x over WMMA at N=512..8192 GEMM — **not** our shape), arXiv:2609.01864 (CREDIT/DSMEM),
arXiv:2608.11693 (INT8 availability audit on Blackwell Ultra).

## F21 — "factor the filters so each input is read three times, not nine" — CLOSED BY MEASUREMENT

Every candidate above changes *how* the nine reads per output are scheduled. This one changes **how many** there are:
a 3x3 kernel is separable if its 3x3 matrix has rank 1, `M = u v^T`, and the convolution then costs two 1-D passes -
**3 reads per output instead of 9**, a 3x the cut in the L1 bytes that this whole page is about. It was not in the
table and I had not posed it, which is the point: the question "can the operator need fewer reads" is different from
"can the reads be arranged better".

Measured on the checkpoint itself (no kernel, no GPU): every one of the 18 3x3 conv layers, every (out, in) kernel,
SVD of the 3x3 matrix.

| statistic over 66,496 kernels | value |
|---|---|
| median sigma2/sigma1 | 0.478 |
| median energy lost by the best rank-1 approximation | **20.5%** |
| kernels whose rank-1 approximation loses < 1% energy | **0.8%** |
| kernels with sigma2/sigma1 > 0.5 (clearly full rank) | 45.9% |

**The framing is dead, and it died in one command.** The filters are essentially full rank: nine of ten kernels lose
20% or more of their energy when forced to rank 1, and fewer than one in a hundred survives the test. Twenty percent
of a kernel's weight energy is not a rounding-error change - this repo's accuracy bar is 0.000229% of pixels off by
more than eight levels (`int8-smoothing`'s control), and a 20% perturbation is six orders of magnitude past it. Any
version of the idea that survives would have to be *low-rank per layer with fine-tuning* (a training change on a fixed
checkpoint, which is out of scope) rather than an exact or near-exact rewrite.

So: the one reframing that attacks the read count instead of its order is closed, with numbers, and the file it lives
in is now complete on that axis too.

@claim SP01 0.478 count "kernels [f196ad9a27aaba27] n=1" measured
@claim SP02 20.5 % "kernels [f196ad9a27aaba27] n=1" measured
@claim SP03 0.8 % "kernels [f196ad9a27aaba27] n=1" measured
@claim SP04 45.9 % "kernels [f196ad9a27aaba27] n=1" measured
