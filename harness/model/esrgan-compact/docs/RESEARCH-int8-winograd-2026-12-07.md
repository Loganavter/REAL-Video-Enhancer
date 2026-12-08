# Is a custom int8 Winograd worth building for the 64-channel hop? (research note, 2026-12-07)

**Status.** This is a scoping note written under the supervisor's explicit grant for this one file. It is
**not** a verified page: it lives outside `verified/`, carries no `@claim` line, emits no record, and no GPU
job was run for it. Every number below is either computed in this note with the arithmetic shown, or cited
to a named corpus file (with line where useful) or to a paper by arXiv id. Literature results are those
papers' results in **their** settings; none is restated as our measurement. The one raw measurement quoted
here is the already-recorded `verified/logs/hop-index/probe.json` at HEAD `2210b8fc`, recomputed in §3.

**Bottom line.** Do not build now. The arithmetic case is real — F(2,3) cuts the hop's operations by
**2.19x** and F(4,3) by **3.79x** at this exact shape — but the hop's measured limiter is the exposed first
gather and an LSU/occupancy-saturated schedule, not the MAC count. Under the most favourable model the win
is **0.579 ms/hop (F2)**, and once the measured 0.590 ms fixed cost is left intact it falls to
**0.259 ms/hop**. That is the entire budget the transform staging may consume, and every staging route
measured in this corpus loses more than that. See §5 for the kill criterion.

---

## 1. What Winograd changes for this hop, in arithmetic

### 1.1 The shape and the direct baseline

One frame is 1920x1080 = **2.0736e6** output pixels; the body hop is 3x3, 64 input channels, 64 output
channels (`verified/int8-hop-roof.txt`, `verified/int8-hop-winograd.txt` Reproduce block). The shipped hop
does, per output pixel and channel pair, nine multiply-accumulates:

```
direct MACs = 2.0736e6 px x 9 taps x 64 in x 64 out
            = 76.441e9 MAC  = 152.882 GFLOP          (matches 152.9 GFLOP in int8-hop-winograd.txt)
```

### 1.2 The general rule, and F(2,3)

Lavin & Gray prove that a 1-D minimal filter algorithm F(m,r) needs `mu = m + r - 1` multiplications and
that nesting two of them gives `mu(F(m x n, r x s)) = (m+r-1)(n+s-1)` (arXiv:1509.09308, eqs. 3-4).
They also give the explicit transform matrices and instruction counts (eq. 7 and §4.1); our own
`verified/int8-hop-winograd.txt` independently computed the same counts for this shape.

For F(2x2, 3x3): `alpha = 2+3-1 = 4`, so **16 MACs compute a 2x2 output tile against the direct 36** —
**2.25x** fewer (arXiv:1509.09308 §4.1; arXiv:2209.12982 abstract states the same 2.25x for F2).

```
tiles_F2   = 2.0736e6 / 4             = 518,400 tiles
mults_F2   = 518,400 x 16 x 64 x 64   = 33.974e9 MAC = 67.948 GFLOP
data adds  = 518,400 x 64 ch x 32     =  1.062e9 adds   (B^T, both axes)
inv adds   = 518,400 x 64 ch x 24     =  0.796e9 adds   (A^T, both axes)
total adds =                             1.858e9 ops   = 1.858 Gop
total_F2   = 67.948 + 1.858           = 69.806 GFLOP
ratio      = 152.882 / 69.806         = 2.19x fewer operations
```

The 32 and 24 are per tile per channel from `verified/int8-hop-winograd.txt` ("32 adds per tile per input
channel (B^T) and 24 per tile per output channel (A^T)"); the paper gives the same figures as "data
transform uses 32 additions ... inverse transform uses 24 additions" and 28 floating-point instructions
for the filter transform (arXiv:1509.09308 §4.1). The filter transform is paid **once per layer**, not per
tile: `64 x 64 x 28 = 0.115e6` flops, negligible against 69.8 GFLOP.

### 1.3 F(4,3)

For F(4x4, 3x3): `alpha = 4+3-1 = 6`, so **36 MACs compute a 4x4 tile against the direct 144** — **4x**
fewer (arXiv:2209.12982 abstract: "reduces the required MACs by 4x"; arXiv:1509.09308 §4.3:
`6x6 = 36` versus `4x4x3x3 = 144`). The same paper gives the 2-D transform instruction counts: data
`13(6+6) = 156`, filter `8(3+6) = 72`, inverse `10(6+4) = 100` flops per tile/channel (§4.3).

```
tiles_F4   = 2.0736e6 / 16            = 129,600 tiles
mults_F4   = 129,600 x 36 x 64 x 64   = 19.110e9 MAC = 38.221 GFLOP
data ops   = 129,600 x 64 x 156       =  1.294e9 ops
inv  ops   = 129,600 x 64 x 100       =  0.829e9 ops
total ops  =                             2.123e9 ops
total_F4   = 38.221 + 2.123          = 40.344 GFLOP
ratio      = 152.882 / 40.344        = 3.79x fewer operations
```

(Filter transform: `64 x 64 x 72 = 0.295e6` flops once — negligible.)

### 1.4 Where C=64 helps and where it hurts

**Helps.** The reduction is over 64 channels, so the output transform is amortised over the reduction
(Lavin & Gray's normalised inverse-transform cost is `delta'/C`, eqs. 22-23, arXiv:1509.09308): the 0.796
Gop of F2 inverse adds is **1.2%** of its 67.9 GFLOP of multiplies. The filter transform is amortised over
518,400 tiles (F2) or 129,600 (F4). In GEMM form the multiplication stage is 16 separate `[tiles x 64] x
[64 x 64]` products for F2 — same K and N as today's int8 MMA — so there is no small-K penalty.

**Hurts.** The 16 (F2) or 36 (F4) transform positions are separate accumulators that must be live until
the inverse transform. With T output tiles per CTA the transform-domain state is
`16 x T x 64 x 2 B = 32 KB` at T=16 for F2, and `36 x 16 x 64 x 2 B = 72 KB` for F4 (T=16; same
counting as `verified/int8-hop-winograd.txt`, which reports 32 KB for F2). In int32 accumulators F2 is
64 KB and F4 144 KB. Compare the shipped hop's **32 KB** accumulator (`BLOCK_M 128 x 64 x 4 B`;
`verified/int8-hop-csplit.txt`), which is already the occupancy ceiling: 3.96 of 12 active warps per
scheduler and 56.21% no-eligible cycles (`verified/int8-hop-occupancy.txt`). F2 doubles that live state,
F4 quadruples it. Splitting it across CTAs is not an escape: the 2x32 and 4x16 channel splits lost
**29-176%** on identical codes (`int8-hop-csplit.txt`).

### 1.5 Traffic: the fused form is the only one that can be considered

Unfused Winograd writes the transform-domain intermediate. At one byte per position (int8 codes):

```
F2: 16 positions x 518,400 tiles x 64 ch = 530.84 MB
F4: 36 positions x 129,600 tiles x 64 ch = 298.60 MB
```

At the measured **274 GB/s** store rate (132.7 MB in 0.485 ms; `int8-hop-roof.txt`), that is
**+1.94 ms** (F2) or **+1.09 ms** (F4) per hop — F2 alone exceeds the whole 1.551 ms shipped hop. This
agrees with `verified/int8-hop-winograd.txt`, which reports 531 MB of intermediate and 1327 MB total
unfused traffic, and calls the unfused form strictly worse. F4's intermediate is smaller only because
its tiles are four times fewer. **Only a fused transform -> GEMM -> inverse-transform CTA is viable**, and
that is precisely the form whose per-CTA staging cost is unmeasured here.

A note on the "ridge": our Winograd page computes 152.9 GFLOP / 250.6 MB = **610 FLOP/B** against the
card's 176 TOPS / 288 GB/s = **611 FLOP/B**. The narrower claim — an unfused form trading 5x traffic for
2.1x less arithmetic loses at that balance — stands. The *general* "Winograd's arithmetic intensity makes
it unviable" objection was later withdrawn in `ledger-export.md`, § "What the literature closes, and the one item it reopens" (the fp16-range paragraph) (the transform stages are a
shared-memory/L2 cache-blocking problem, which the literature addresses, not a property of the algorithm).
This note does **not** rest its verdict on the ridge.

---

## 2. Why int8 Winograd fails numerically, and what tap-wise scales buy

### 2.1 The bound, from the cited matrices

For one transform element `v_i = sum_j b_ij d_j`, the worst case is
`|v_i| <= (sum_j |b_ij|) x max_j |d_j|`: the row L1-norm of the transform matrix is the range gain in one
axis. The matrices are given explicitly in arXiv:1509.09308 eq. (7) (F2) and eq. (15) (F4); the row
L1-norms recomputed from them are:

| matrix | F2 row L1-norms | max | F4 row L1-norms | max |
|---|---|---|---|---|
| input B^T | 2,2,2,2 | **2** | 10,10,10,6,6,10 | **10** |
| filter G | 1,1.5,1.5,1 | 1.5 | 0.25,0.5,0.5,7/24,7/24,1 | 1 |
| output A^T | 3,3 | 3 | 5,6,10,19 | **19** |

The 2-D transform applies the matrix on both axes, so the worst-case gain is the square of the one-axis
gain: **4x on the input** and **9x on the output** for F2, **100x** and **361x** for F4. (Upper bounds,
not typical values.) Our own corpus independently computed the F2 input bound: `ledger-export.md`, § "What the literature closes, and the one item it reopens"
records activation range 1.0..55.2, B^T row L1-norm 2, 2-D gain at most 4, worst intermediate about
**221** against fp16's 65504, and F4 "roughly two orders larger" near **5e3**.

The consequence for **int8 codes** — which that fp16 analysis does not address — is direct: an int8 code
can reach 127 in magnitude; a 4x gain can reach 508, and a 100x gain 12,700. The transform domain
cannot stay in int8. Our own `verified/int8-hop-winograd.txt` says the same: B^T with {1,0,-1} keeps
int8 exact **into int16**, but the weight transform G uses halves, so a production Winograd would be
int16 or fp16 in the transform stage. Lavin & Gray warn that transform-matrix magnitude grows with tile
size, reducing numeric accuracy until "for large tiles, the transforms cannot be computed accurately"
(§4.3), and that transform add complexity grows quadratically with tile size.

### 2.2 What per-tap / per-transform-element scales buy

A single scale shared by all transformed positions is sized by the highest-gain position; the low-gain
positions then carry a coarser step than the spatial domain did. Tap-wise scales give each transform
position its own scale, so each position keeps a step matched to its own gain:

- **Andri et al., arXiv:2209.12982 (MICRO 2022)** address exactly this for F4: larger tiles introduce
  numerical issues that prevent integer-domain use, and their tap-wise quantisation makes integer-only
  inference viable, with the F4 network "almost as accurate as the FP32 baseline". Crucially for cost,
  they also present **custom hardware units** for the input/output transformations — the transform is not
  free even where the numerics are solved.
- **VS-Quant, arXiv:2102.04503** shows that a separate scale per small vector (approximately 16-64
  elements) beats coarser granularity at low precision without retraining, and that efficient hardware
  needs a two-level calibration of those scales. An F2 hop has exactly 16 transform positions, F4 has 36.
- **Fernandez-Marques et al., arXiv:2002.10711 (MLSys 2020)** show the numerical error is a property of
  the Winograd transform itself; they relax the transform matrices and train around it. That is a
  retraining path, not available to a frozen int8 body.
- **RNS Winograd, arXiv:2007.12216**, and **Meng & Brothers, arXiv:1901.01965**, make integer Winograd
  work via a residue number system and integer filter scaling respectively. Both confirm integer
  Winograd is possible, but neither is a drop-in for an int8 tensor-core MMA kernel.

**Our body already pays this cost once, in the direct domain.** `verified/int8-window.txt` describes
`body_kernel_g3`: three int32 accumulators, one per kernel row, with **three weight scales per output
channel applied after the loop**. It improved the worst share from 0.114% to 0.0917% with six of sixteen
hops on that kernel, but cost **1.82 -> 2.63 ms/hop** (+0.81 ms, +45%) at BLOCK_M 128 and spilled to
**79.76 ms** at BLOCK_M 256. Winograd F2 would need 16 scales per output channel (5.3x g3's three) and
F4 would need 36 (12x), with the same post-accumulation application pattern. The mechanism is known here;
its measured price on this kernel is already high.

---

## 3. What it must beat, and the break-even

### 3.1 The measured hop

| part | ms | source |
|---|---|---|
| whole shipped hop | **1.551** | `verified/int8-hop-roof.txt` |
| store-only arm (epilogue + 132.7 MB write) | **0.485** | same, 274 GB/s = 95% of the 288 GB/s roof |
| of which the int8 write alone | 0.365 | `verified/int8-hop-occupancy.txt` (0.485 - 0.120) |
| of which the epilogue | **0.112-0.120 (7%)** | `int8-hop-occupancy.txt` |
| nine gathers + dots | **1.066** = 1.551 - 0.485 | `int8-hop-roof.txt` |
| first gather, exposed latency (1 tap = 1.073) | **0.590** | `int8-hop-occupancy.txt` |
| remaining tap-dependent portion | **0.476** = 1.066 - 0.590 | derived |

The supervisor's bracket of 0.48-0.60 ms irreducible store+epilogue leaves **0.95-1.07 ms** attackable;
the measured decomposition puts the point estimate at 1.066 ms. The transform I/O is **new traffic**: the
fused form needs 32 KB (F2) / 72 KB (F4) of per-CTA transform state on top of the existing accumulator
(§1.4), and the unfused form adds 531 MB / 299 MB (§1.5).

The named addressing lever is closed: `verified/logs/hop-index/probe.json` gives shipped/const-W/tile-2d
medians of 1.686474 / 1.659061 / 1.668102 ms, so the speedups are **1.01652x (1.7%)** and **1.01101x
(1.1%)** — inside the round spread. Recomputed here:

```
1.6864744186401368 / 1.6590608596801757 = 1.01652354   -> 1.7%
1.6864744186401368 / 1.6681015968322754 = 1.01101421   -> 1.1%
```

### 3.2 Break-even

Let `F = 0.485 ms` (irreducible store+epilogue) and `A = 1.066 ms` (the non-store portion). For the
Winograd hop to tie today's 1.551 ms, its arithmetic plus staging must fit in `A`:

```
F2: 69.806e9 FLOP / 1.066e-3 s = 65.5 TOPS   (break-even achieved rate)
F4: 40.344e9 FLOP / 1.066e-3 s = 37.9 TOPS
Today's effective rate on that portion: 152.882e9 / 1.066e-3 = 143.4 TOPS
```

So F2 can lose **54%** of today's arithmetic-work rate and still tie; F4 can lose 74%. Equivalently,
if the whole 1.066 ms scaled with the operation cut (the optimistic ceiling, using the same 143.4 TOPS):

```
F2 hop = 0.485 + 69.806/143.4 = 0.972 ms  -> -0.579 ms/hop, -9.27 ms/frame over 16 hops
F4 hop = 0.485 + 40.344/143.4 = 0.766 ms  -> -0.785 ms/hop, -12.56 ms/frame
```

But the corpus says **0.590 ms of the 1.066 does not scale with taps** — "a large part of that does not
scale with the number of taps" (`int8-hop-roof.txt`), the first gather's round trip that staging does not
touch (`int8-hop-tapreuse.txt`). If that fixed cost survives and only the 0.476 ms tap-dependent part
shrinks by the operation ratio:

```
F2 hop = 0.485 + 0.590 + 0.476/2.19 = 1.292 ms -> -0.259 ms/hop, -4.14 ms/frame
F4 hop = 0.485 + 0.590 + 0.476/3.79 = 1.201 ms -> -0.350 ms/hop, -5.61 ms/frame
```

**That is the real budget: the entire transform + staging must cost less than 0.259 ms/hop (F2) or
0.350 ms/hop (F4).** The transform adds themselves are cheap in isolation — 1.858e9 ops at 143.4 TOPS
is 0.013 ms (F2) and 2.123e9 is 0.015 ms (F4) — so the budget is spent on staging, occupancy and LSU
work, not on the adds.

Every measured staging route in this corpus spends too much for that budget:

- 2-D tile T=32 adds **+25%** LSU instructions; a 3-row band adds **+68%** (`int8-hop-tapreuse.txt`);
  LSU is already the busiest pipe at 73.9% of issue slots.
- Triton 3.5's `tl.gather` costs **13x** the whole kernel; power-of-two `tl.arange` caps the read
  reduction at 1.5x (`int8-hop-tapreuse.txt`).
- Pipelining taps (`num_stages`) lost **12-20%**; reordered loads -101%; a CUDA microbenchmark of
  cooperative staging was **-26%** (`int8-hop-tapreuse.txt`, `int8-hop-csplit.txt`).
- The direct kernel's accumulator is 32 KB and the shipped 128/4 launch point is the optimum of nine
  launch configurations; every other point lost 6.7-80% (`int8-hop-occupancy.txt`). F2 needs 32 KB of
  transform state on top of that.

**Break-even statement.** Winograd pays for its transforms only if a fused kernel keeps the whole hop
under **1.292 ms (F2) / 1.201 ms (F4)** with identical store, or equivalently sustains more than
**65.5 / 37.9 TOPS** on the non-store portion after all staging is counted. The analytic ceiling (1.551
-> 0.972 ms) is not a prediction: it requires the 0.590 ms fixed cost to disappear, which no staging
measurement here has done.

---

## 4. Implementation cost here

**Triton on this card.** Six families of schedule knobs have been measured on the shipped hop with
identical codes — launch shape (9 points), tap staging/pipelining, cache policy, 2-D tiles, channel
split, batching — and none beat what ships (`int8-hop-csplit.txt` §"So the answer to 'what remains' is no
longer 'smem'"). The family that attacks the actual limiter is closed by mechanism: register gathers cost
13x, and staging increases the instruction count in the saturated pipe (`int8-hop-tapreuse.txt`). A fused
Winograd kernel needs both a 4x4 (F2) or 6x6 (F4) input tile per output tile and 16/36 live transform
positions — a register/shared-memory structure strictly larger than any of the measured alternatives.
Our Winograd page already notes that a CUDA microbenchmark of smem staging was -26%, and that the fused
form's 32 KB at T=16 is "the wall `int8-hop-prefetch.txt` hit twice in one afternoon". This is a
hand-written-kernel cost class, not a Triton tune.

**Head and tail stay unchanged; their byte identity does not.** The head conv/quantise and the fused
tail conv+shuffle+residual are separate kernels (`verified/int8-window.txt`,
`verified/int8-tail-epilogue.txt`). A Winograd hop would not touch them, but it would change every hop's
output codes, which feed the next hop and the tail. The tail fold was adopted precisely because it is
**byte-identical on 494 frames** (`int8-tail-epilogue.txt`); a different-arithmetic hop would invalidate
that re-baseline. For scale, a pure fp32 reassociation — the epilogue fold — already changed **0.029% of
codes after sixteen hops** (peak 6) and was left off by default for that reason
(`verified/int8-epilogue-fold.txt`). A transform-domain path would differ far more.

**Calibration is new work.** The repo's calibration paths build spatial-domain grids only (per-tensor or
per-channel; `Int8Body._build` in `backend/src/pytorch/compact/int8_body.py`, and the calibration scripts
`calibrate_qdq.py`, `trt_int8_calibrate.py`, `int8_scales_probe.py`, `calib_*`). There is no transform-domain
scale path. F2 needs 16 scales per output channel, F4 needs 36, each calibrated so a high-gain position
does not coarsen a low-gain one — exactly the VS-Quant two-level problem (arXiv:2102.04503), and exactly
what Andri et al. need to make F4 integer-only (arXiv:2209.12982). The current body's accuracy margin is
**0.09169% worst share against a 0.1% bar, peak 55 against a proposed bar of 20** (`int8-window.txt`),
so the picture test is tight before any new quantisation error is added.

**The smallest falsifying probe.** Two stages, in cost order:

1. *Numerics precheck, no GPU.* With the existing frame-169 hop codes, form the F2 transform-domain
   convolution in higher precision using the cited matrices, apply 16 per-position scales, and compare
   the output codes and the per-position dynamic range against the current 0.09169% / peak-55 result.
   If per-position int8-equivalent quantisation cannot hold the share below 0.1%, stop — F4 only makes
   this worse (row gain 10 vs 2).
2. *The decisive timing probe, one GPU job.* Time the F2 input transform + 16 GEMMs + inverse transform
   as a fused CTA at the real tile count, interleaved with the shipped hop, with the store arm identical.
   **Kill if the fused hop is >= 1.292 ms**, or if the transform+staging arm alone exceeds **0.259 ms**.
   That single threshold falsifies the idea without writing a production kernel: below it, F2 cannot
   repay its transforms even with the optimistically intact 0.590 ms fixed cost.

---

## 5. Verdict: **do not build** (not "never")

The numbers that decide it:

- F2 removes **2.19x** of the operations (69.806 vs 152.882 GFLOP) and F4 **3.79x**, but the hop's
  measured limiter is the **0.590 ms first-gather latency** on an LSU-saturated, occupancy-capped
  schedule — not the MAC count. Only **0.476 ms** of the non-store time is tap-dependent.
- The resulting realistic ceiling is **-0.259 ms/hop (F2)** — **4.14 ms of a ~30.5 ms chain** — and that
  is the *entire* budget for transform staging. F4's larger budget (**0.350 ms**) comes with 72 KB of
  per-CTA state, 36 scales, and the paper's custom transform hardware requirement.
- Every staging mechanism measured here overspends that budget: **+25%/+68% LSU instructions**,
  **13x** for `tl.gather`, **-26%** CUDA staging microbenchmark, -12 to -20% pipelining. The shipped
  32 KB accumulator is already at the occupancy optimum; F2 needs another 32 KB.
- The int8 numerics need per-position scales; the body's closest analogue, g3's three scales, already
  costs **+0.81 ms/hop** and spills at BLOCK_M 256. Sixteen or thirty-six scales multiply that cost.
- `ledger-export.md`, § "E26: Winograd is not reachable through cuDNN on this card, and the margin is 20%" (E26): cuDNN's best, with full autotune, was **3.67 ms against our 3.05 ms
  (20% slower)** at this shape (the fp16 body in that experiment). That is a statement about **tactic selection**, not about Winograd — the
  kernel name was never confirmed — and the ledger separately records that TRT *does* select a Winograd
  kernel at C=32 (`ledger-export.md`, § "Winograd exists on this card and TRT selects it - at C=32, not at C=64"). So this is corroboration, not proof of impossibility.
  The verdict above does not depend on it.

**Kill criterion.** Do not open a kernel task unless the §4 timing probe shows a fused F2 hop **below
1.292 ms** with codes inside the 0.1% share bar, and a funded answer to the byte-identity re-baseline.
If the transform+staging arm measures **>= 0.259 ms/hop**, or the numerics precheck fails the share bar,
close the row as negative and do not revisit it on arithmetic grounds alone.

**What would change it to yes.** (a) A hand-written CUDA kernel with explicit shared-memory staging
that first removes the 0.590 ms first-tap latency for the *direct* kernel — our Winograd page notes that
a fused-2 cascade at T=64 needs the same per-CTA staging infrastructure and Winograd would ride along
on it; (b) an int8 Winograd whose transform does not expand the intermediate, so no 32/72 KB CTA state;
(c) a card whose ridge is far from 611 FLOP/B. None of these exists in this checkout today.

---

## Sources

Corpus (all paths relative to `harness/docs/wsp/`): `verified/int8-hop-roof.txt`,
`verified/int8-hop-occupancy.txt`, `verified/int8-hop-csplit.txt`, `verified/int8-hop-tapreuse.txt`,
`verified/int8-hop-winograd.txt`, `verified/int8-window.txt`, `verified/int8-epilogue-fold.txt`,
`verified/int8-tail-epilogue.txt`, `verified/logs/hop-index/probe.json`, `ledger-export.md`
(lines 1388-1434, 2448-2462, 2949-2961), and `backend/src/pytorch/compact/int8_body.py`.

Papers: Lavin & Gray, *Fast Algorithms for Convolutional Neural Networks*, **arXiv:1509.09308**;
Andri et al., *Going Further With Winograd Convolutions: Tap-Wise Quantization ... 4x4 Tile*,
**arXiv:2209.12982**; LANCE, **arXiv:2003.08646** (8-bit Winograd on GPU, authors report up to 2.40x
over full-precision convolution — their setting, not ours); VS-Quant, **arXiv:2102.04503**;
Fernandez-Marques et al., **arXiv:2002.10711**; Liu & Mattina (RNS Winograd), **arXiv:2007.12216**;
Meng & Brothers, **arXiv:1901.01965**.
