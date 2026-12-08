# The hop lane: every lever measured, four new ones closed, and what is actually left

Report 2026-12-08 (supersedes the open items of `RESEARCH-hop-speed-2026-12-07.md`). For review: this page carries the
verdicts and cites records; the measurements themselves live in `verified/*.txt` and their `.jsonl` records, and
`READING.md` is the generated index over both.

## 0. The question, and the criterion

Sixteen int8 hops are ~28.9 ms of a 33.6 ms frame (86%). "Can they be cheaper?" is answerable only against a criterion,
so this is the one used throughout: **the frame time on this card (RTX 4060 Ti), and the project's picture statistic —
share of pixels more than 8 levels off, bar 0.1%, worst frame.** A lever that does not move the frame is not a win, and a
lever that moves the picture past the bar is not an optimisation of this checkpoint.

## 1. The shape of the thing, from the corpus (not restated here)

One hop = 3x3 conv, 64 -> 64 channels, 1920x1080 int8, ~76.4 G MAC, 132.7 MB of codes written and nine taps read. It is
co-limited: 77% SM, 77% L1/TEX, 56-61% DRAM, tensor 54.9% (`HP01-HP05`); its arithmetic intensity sits on this card's
ridge to one part in 611 (610 vs 611), and ncu's own verdict is "both computation and memory traffic must be reduced".
0.587 ms of every hop is a first-tap dependent round trip that does not scale with the tap count.

## 2. Closed by measurement — the whole list, with where each number lives

| lever | what it would have removed | result | unit | status | records / page |
|---|---|---|---|---|---|
| occupancy (58% arm) | latency hiding | **1.64x slower** | ratio | rejected | `OC01-OC04`, `int8-hop-occupancy.txt` |
| registers (smaller accumulator tile) | register pressure | the accumulator *is* the tile; cutting it pays in L1 | - | rejected | `int8-hop-ncu.txt` |
| row reuse (dp4a) | tap reads | bit-exact, **1.6x slower** | ratio | rejected | `int8-hop-row-reuse.txt` |
| tap reuse in Triton | 9 reads -> 3 | capped at **1.5x** by `tl.arange` | ratio | rejected | `int8-hop-tapreuse.txt` |
| vectorised loads / weight hoist | address arithmetic | **+0.9% faster** (noise - the compiler already did it) / **54% slower** | % | rejected | `int8-hop-loads.txt` |
| persistent CTA grid | launch overhead | **2.2x slower** | ratio | rejected | `int8-hop-persistent.txt` |
| `num_stages` 2-3 | the dependent gather | **2.497 / 2.635** vs 2.198 | ms/hop | rejected | `int8-hop-smem.txt` |
| cache / eviction policy | L1 pressure | flat | - | rejected | `int8-hop-cache` arm in `int8-hop-smem.txt` |
| frame batching in one launch | per-launch constant | a wash (index cost grows as fast) - and see **§3.3**: 288 launches cost the same as 16, so the constant is not per launch | ratio | rejected | `int8-hop-batch.txt` |
| 6-bit codes | 25% of the store | **2.71% of pixels** over the bar | % of pixels | rejected | `int8-sub8-codes` |
| pairwise fusion | one intermediate's store per pair | **~0.46 net**, after the fused tile's halo tax of +13.48% a pair (+0.428) against the 0.485 store it removes - see §2.1 | ms/frame | shelved (probe defective) | `int8-hop-fuse2.txt` |
| Winograd F(2,3)/F(4,3) | 2.19x / 3.79x of the taps | ceiling **4.1**, bill = the whole prize | ms/frame | rejected | `int8-hop-winograd.txt` |
| split-K / csplit / dram arms | scheduling | flat or worse | - | rejected | `int8-hop-csplit.txt`, `int8-hop-dram.txt` |
| the epilogue's divide | one pass over 132 M elements | **-0.22** | ms/frame | **unshipped** (knob at 0, §4.1) | `int8-epilogue-fold.txt` |
| tail shuffle+residual in its own kernel | two element-wise passes | **-0.8**, byte-identical on 494 frames | ms/frame | shipped | `int8-tail-epilogue.txt` |

### 2.1 The three numbers a reviewer will (rightly) challenge

**The 4.1 ms between "1.55 per hop" and "28.9 for the hops" is session drift, not a hidden pass.** 1.55 ms is
`int8-hop-roof.txt`, measured on 2026-11-19 in its own process; the 28.9 is this session's in-frame phase. The
same-session comparison is the clean chain in the band probe: **27.455 ms / 16 = 1.716 ms a hop**, i.e. the drift from
1.55 to 1.72 is +11%, inside the ±15% this corpus quotes for across-session comparisons. The residual 1.4 ms between the
probe's 27.455 and the app's 28.9 is the per-frame halo border zeroing (~0.08 ms), the host launches (~0.6 ms measured)
and the in-frame interleaving - and **no per-hop halo copy exists**: the shipped chain writes hops at a (+1, +1) offset
into zero-padded buffers, exactly so that there is no 134 MB copy per hop (`int8-hop-tiles.txt`).

**Pairwise fusion's 0.46 is ms/frame, and it is net of the halo tax, not the naive DRAM saving.** Eight fused pairs save
eight intermediate stores, but the reads already hit L2 at 91%, so the saving is the store, not the round trip: 0.485 ms
a pair. Fusing two hops needs a tile that fits 100 KB of smem, and the halo tax on that tile is +26.95% per layer,
+13.48% for the pair = +0.428 ms - leaving ~0.057 ms a pair, ~0.46 ms a frame, 1.2%. A 265.4 MB-per-pair arithmetic
(2.12 GB, ~7.3 ms) assumes both the write and the read leave for DRAM, which is not what the counter says.

**The memory roof is not 0.92 ms, because the hop's traffic is not all DRAM.** 265.4 MB at 288 GB/s is the number for a
kernel whose reads miss; ncu measured L2 hit 91.32%, DRAM 55.98% and **L1/TEX 73.97%** on the shipped hop, in the app's own
process. The hop runs at **98.6 TOPS = 56% of this card's dense int8 peak**, so the binding roofs are the L1/TEX pipe and
the tensor pipe, not DRAM. And a stock engine at this exact shape is *slower*, not faster: nine `torch._int_mm` matmuls
(2,073,600 x 64 @ 64 x 64 = one hop's 76.4 GMAC, no gathers) take **27.20 ms** - 5.6 TOPS - because the int8 GEMM path
materialises a 4-byte accumulator per tap. The Triton kernel's fused accumulate + requant + 1-byte store is not something
a stock GEMM hands you, so "compare with cuDNN implicit GEMM" is a kernel-building project (the corpus's own answer, and
the way `int8-hop-fuse2.txt` closes), not a drop-in baseline that indicts this one.

## 3. Closed this session — the four that were still open on 12-07

**3.1 Dispatch: a CUDA graph over the body is bit-exact and worth nothing.** Host dispatch 0.6041 -> 0.0052 ms per call,
0 differing of the body's **4K yuv420p output payload**, 12,441,600 bytes = 3840 x 2160 x 1.5, device flat (`GC01-GC04`;
not to be confused with the hop's 132.7 M intermediate codes); end to end the frame does not move - 33.690 against 33.675 ms
over two interleaved rounds of 495 frames, because `final-sync` absorbs exactly what the enqueue lost (`GC05-GC10`, page `int8-hop-graph.txt`). So
`model-call` in the host timeline is an overlap split, not a budget line, and any future "host work in the frame" item
must be argued against `final-sync`. The graph also produced the two traps worth keeping: a capture records rather than
computes, and `Event.elapsed_time()` inside a capture aborts it and poisons the context.

**3.2 Fewer hops: no block is droppable.** Each of the 16 blocks replaced by identity, three spread frames, **on the float model** (the int8 body owns per-block
scales, so a skip there also re-derives its neighbours' scales - the ranking is what the float run gives): the lightest
(block 3) still moves **0.5402%** of pixels more than 8 levels off, five times the bar, and blocks 2-11 are a plateau at
0.5-1.5% (`HS01-HS16`, page `int8-hop-sensitivity.txt`). The literature's route (Layer Folding, LayerMerge, DepthShrinker, LayerCollapse) all pays with
new weights, and the 3x3-into-5x5 merge is +39% MAC into a pipe already at 77% L1/TEX.

**3.3 L2 residency: the store's 3.36x does not survive the chain.** Store-only, a band that fits L2 writes 852-990 GB/s
against the full frame's 254 (`SR01-SR05`, page `int8-hop-store-residency.txt`). Inside the sixteen-hop chain (shipped 27.455 ms) the measured cost is **exactly the halo factor
and nothing else**, for bands of 60, 108, 180, 540, 1080 rows: measured **1.590 / 1.326 / 1.237 / 1.084 / 1.055** against the
halo factors 1.533 / 1.296 / 1.178 / 1.059 / 1.030 (`BS01-BS06`, page `int8-hop-band-schedule.txt`). The 1080-row arm is the control - one band, i.e.
no banding - and its factor is 1.030 rather than 1.000 because even that arm computes R+32 rows for R useful ones
(1112 / 1080 = 1.0296), which is the cost of the padding, not of the banding. A by-product: 288 launches cost the same as 16, which retires the "per-launch constant"
reading of the 0.587 ms that the batching row reasoned from. **Identity, and the defect it hid.** The first version of the schedule was not bit-exact: every band arm differed in
614,536 of 132,710,400 codes in 30 full-width rows at the frame's ends (16.7% of those rows' codes - every pixel, ~11 of its
64 channels), and an app-level ffv1 pair differed on all 96 frames at 65.82 dB. A `--hops N` bisect gave N-1 differing rows
per frame end, invariant to `RECEPTIVE_FIELD`, so it was not a halo shortfall: **the frame's padding rows were being
computed** from inside-frame data instead of staying zero, so each hop leaked one row into the next hop's boundary.
Zeroing the out-of-frame rows after every hop makes every arm **0 differing of 132.7 M**, and the re-run app pair is
**96 frames of 96 identical**. The schedule is still 1.055-1.590x slower, so the lever stays closed on cost - but it is
closed on cost only, and the record now says that instead of leaving a boundary bug in the prose.

**3.4 Staging routes: cp.async recovers the penalty and still loses.** The third physical route (async copy, double
buffered; Triton cannot express it) turns the synchronous staging penalty from -29.8% into **-3.1%** and still does not
beat the nine dependent gathers (`SA01-SA04`, page `int8-hop-staging-async.txt`). That closes the last route to Winograd's 0.259 ms/hop bill, because a
fused transform would stage more than a three-row window.

## 4. What is left, stated as decisions rather than tasks

1. **The epilogue fold, -0.22 ms/frame = 0.65% of this 33.6 ms frame** (0.76% of the 28.9 ms of hops), picture below
   the statistic's own threshold (peak 6 levels). The 0.45% on `int8-epilogue-fold.txt` is against the 48.7 ms frame it
   was measured on, not against today's. It exists and is off by default (`RVE_INT8_EPILOGUE_FOLD=0`), and the reason
   is written in its own page rather than left implicit: **the size does not reproduce across sessions** (isolated
   -0.655 / -0.255 ms, in-app -0.22 ms; only the *sign* is stable), the rewrite changes fp32 arithmetic so it is not
   bit-identical (0.029% of codes differ, worst 53, below the statistic's threshold but not zero), and the picture was
   checked on one clip. So the trade on the table is 0.65% of the frame against an unmeasured cross-clip risk, and the
   decision is the owner's, not an optimisation. This is the only measured win still unshipped.
2. **Retraining.** Four fewer blocks is **6.9 ms** at the same-session 1.716 ms a hop (20.4% of the frame) or **7.2 ms**
   (21.5%) at the in-frame 1.81; the **6.2 ms** that older notes quote comes from the cross-session 1.55 ms figure (§2.1)
   and is kept only as history. Distillation/merging is the only lever class that removes hops rather than hiding them,
   but it is a new checkpoint, so it is a new picture-acceptance question, not an optimisation of this one.
3. **Tile-level temporal reuse is now MEASURED and closed for the exact gate** (`int8-hop-tile-reuse.txt`,
   `TR01-TR07`). A tile may be skipped iff no source pixel changes inside its 16-pixel receptive field, which is exact by
   construction; on the project's own material there is no such tile: 0.0% at 32, 64, 128 and 256 px on both
   `bd_violet20s` (494 pairs, 62% of pixels changing per pair, **0 duplicate frames**) and `id_gapless` (95 pairs), and
   the `|diff| <= 1` diagnostic is also 0.0%, so it is motion, not grain. The A/A control (frame against itself) reports
   100%, so the zero is the material. The lossy form of the same idea is the one this corpus already killed on the picture
   (seams at 0.287%), so the lever is closed in both forms on this source - and a source with held backgrounds would
   still have to beat the frame-level gate, which already catches static frames whole.
4. **The intermediate compresses 2.35x for the worst hop - and there is nowhere to spend it.** Measured, then closed
   (`int8-hop-activation-entropy.txt`, `EN01-EN08`). The last hop's codes are 1.51 bits/byte (5.6x with zstd -19), but a
   codec must be sized for the worst hop, which is **hop 3 at 3.40 bits/byte = 2.35x** (`EN08`), worth ~0.28 ms/hop. A
   decompress PASS costs more than it saves: unpacking 132.7 MB takes **0.747-1.240 ms** against the 0.485 ms store it
   replaces (`EN05-EN07`). Inline consumption multiplies the decode by nine taps (1.19 GB of decoded output a hop, i.e.
   1.3-2.6 ms at the measured decode rate), and decoding once per tile into smem is the staging route that already lost at
   -3.1%. Closed, with the exception named: a fused decode-inside-the-gather kernel would have to fit 0.28 ms a hop, and
   no measured decoder is within 5x of that.
5. **Channel narrowing (64 -> 48) is a sharper retrain than dropping blocks.** It cuts the activation bytes by 25%
   (132.7 -> 99.5 MB a hop) *and* the MACs, where depth-cutting only removes whole hops; and the hop is bound by the
   activation traffic and L1, not by MACs. Still a new checkpoint, so still a picture question - but if the owner ever
   spends that budget, this is the axis the measurements point at. (2:4 structured sparsity is not: the tensor pipe is at
   54.9%, so there is nothing for it to remove.)
6. **A different card.** The wall is this card's ridge point and its 32 MB of L2; nothing in this report transfers to a
   part with different ratios without re-measuring.

## 4b. Six levers the lane had not touched - all six studied, none of them a win

`int8-hop-unexplored-levers.txt` (`UN01-UN06`) records the six candidates that existed nowhere in the corpus: an L2
persistence window, a streaming store for the payload, cross-frame overlap, the memory/clock coupling, the copy engine
for the payload, and persistence for the head's input. Their verdicts are in that page; the summary is that **four of the
six land below this machine's ~5% timing resolution** (the L2 window measures 0.988-0.992 across two runs, the payload
pollution 1.042 then 0.999), while the two solid verdicts do not rest on timing at all: cross-frame overlap is closed by
saturation (99-100% SM, 155-158 W of 165 W) and the copy engine is closed by a 7x gap (1.958 ms against 0.28 ms for the
same 12.44 MB). The clock hypothesis is refuted outright: a memory-only kernel runs at 2805 MHz, a compute-only one at
2790.

## 5. Two honesty notes a reviewer should not have to dig for

* **"No known lever remains"** is the corpus's phrase and it was true of the kernel and its schedules. It was NOT true
  of the *order* of the sixteen kernels across frame bands, nor of the async-copy staging route - both were open on
  12-07 and both are closed above, negative.
* **The band path's identity was broken and is now fixed**, and the way it was found is part of the record: the first
  report of this lane attributed a 30-row difference to "the probe's edge handling" with no evidence, which was wrong.
  The bisect showed one leaked row per hop (computed padding), the fix zeroes the out-of-frame rows, and both levels are
  now exact (0 of 132.7 M codes; 96/96 identical frames). A reader can take "the schedule is correct" from this page -
  and "it is slower" with it.

## 6. Where the numbers are, and how to re-run them

`READING.md` is the generated index (table A: verdicts, table B: pages and record files, table C: production status).
Each record id above resolves in `records/*.jsonl` with its population, instrument, config and session. The probes that
produce them are in `harness/scripts/` (`hop_band_probe.py`, `hop_store_residency.py`, `hop_sensitivity.py`,
`hop_graph_probe.py`, `hop_graph_frames.py`, plus the earlier `hop_*_probe.py` family), and each page ends with its own
`Reproduce` block. All GPU work runs under `flock -n /var/tmp/opencode/gpu.lock`.

## 7. Not covered

One card, one shape (64 -> 64, 3x3, 1920x1080), one clip for the picture statistic (BD Violet; the sensitivity runs add
two more frames), and the float model for the block-ablation ranking. Nothing here says another card, another tile
shape, or another clip behaves the same.
