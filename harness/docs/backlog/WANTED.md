# WANTED — measurements nobody on this host can run

The rule that a measurement takes the GPU lock is the project's own procedure and lives with the project's docs, not
here (a checkout of this repo has no lane to obey it). This file is the other case: items blocked by hardware **this
machine does not have**. Each entry is written so a worker sitting at the right hardware (or a rented one) can
execute it without re-deriving anything: the question, what is already known with its records, what to build, what to
measure, and what would settle it.

Add an entry only with that shape. An entry that says "investigate X" is not an entry.

---

## W1 — does int8 pay on Turing? (`mma.m8n8k16`, sm_75)

**Status:** open, blocked on a Turing card (T4, RTX 20-series, GTX 16-series).
**Chain row:** `rve-int8-dp4a-whole-body-bench-2026-12-08` (framework board), parked here 2026-12-08.
**Background note:** `projects/rve/docs/notes/int8-architectures-and-speed-2026-12-08.md` (framework checkout).

### What is known (all measured, with records)

| fact | number | record |
|---|---|---|
| int8 vs fp16 in the product, Ada | **1.4-1.7x faster** | `verified/int8-wall-defaults.txt` (1.40 / 1.48), ledger `int8-wall-product` (1.55, 1.68) |
| the frame, int8 | hops **28.00 ms**, tail 2.30, body 31.10, loop **~33.8** (pack+queue ~0.5, ring ON) | `FRAME-BUDGET.md` + `verified/frame-pack-queue.txt` |
| universal int8 (TensorRT Q/DQ) vs fp16, Ada | **0.79-0.86x — SLOWER**: 64.3-70.4 against 50-56 ms | `verified/engine-int8.txt` |
| why the universal path loses | per-channel PReLU cannot join an int8 epilogue: 19-22 reformat and 19 PointWise passes per frame | same |
| dp4a (CUDA cores) vs mma, one hop | **1.6x slower**, bit-exact | `verified/int8-hop-row-reuse.txt` |
| our Triton int8 kernels on sm_75 | **do not compile** - Triton's int8 fragment set is Ampere's (`m16n8k16`) | `projects/rve/docs/notes/int8-arch-support-2026-12-08.md` |
| Turing's int8 tensor cores | exist: `mma.m8n8k16` `.s8`, sm_75, at twice the fp16 tensor-core rate | PTX ISA, quoted in the report above |

So the Ada-class picture is: our FUSED Triton path is 1.68x, the universal one is 0.8x, and the gap (~31 ms/frame) is
five fusions plus the epilogue - of which the epilogue alone is worth -0.655 ms. Turing is unmeasured, and it is the
only card class where the question matters: int8 tensor cores are there and the fp16 path is slow enough that the answer
could go either way.

### What to build (in this order - stop when the answer is clear)

1. **The cheapest probe first: does the universal route win on Turing at all?** TensorRT 10.x already supports int8 Q/DQ
   on sm_75. Export the compact 2x ONNX exactly as `verified/engine-int8.txt` did, build the int8 Q/DQ engine there, and
   time it against the fp16 engine built from the same ONNX **on the Turing card**. If it loses like it did on Ada, the
   remaining work is a fused kernel and that is the next bullet; if it wins outright, the answer is "ship the universal
   route on Turing" and no custom kernel is needed.
2. **Only if step 1 loses: the fused hop on `mma.m8n8k16`.** Take CUTLASS (int8 tensor-op + a custom epilogue hook) or
   Triton with `tl.inline_asm_elementwise` and reproduce the shipped hop: 3x3 64->64 conv, requant, PReLU, the
   per-tensor rescale - in one kernel, one layout, as `int8_kernels.hop_padded_kernel` does for `m16n8k32`. Note the
   shape change: 8x8 per instruction instead of 16x8x32, so the tiling and the code layout change with it; this is a
   port of the kernel's structure, not a flag.
3. Keep the frame's composition identical to `FRAME-BUDGET.md` (hops / tail / pack+queue / loop) so the numbers compare.

### What to measure

- **Population named**: card, compute capability, clip, frame range, commit, session.
- One session, arms interleaved, three rounds, medians of rounds 2+, `flock -n /var/tmp/opencode/gpu.lock` around every
  run, `null` sink. The arms: fp16 engine, universal int8 (step 1), fused int8 (step 2 if reached).
- The statistic that decides: **render loop ms/frame against the fp16 engine**, plus the picture check the harness
  requires for any int8 route (share of pixels above 8 levels on a held-out frame, bar 0.1 %).
- Emit records and a page (`verified/int8-turing.txt`) and a verdict row; a green run without those is not an answer.

### What would settle it

Either "int8 on Turing is worth N x and ships", or "it is not, fp16 stays on pre-Ampere, close for good". Both outcomes
are useful; an unmeasured guess is not.

### Traps a worker will hit

- The Turing card will not be this one: `verified/*` numbers do not transfer between cards (drift up to 26 % across
  sessions), so every arm is re-measured on that card, including fp16.
- `torch._int_mm` and cuBLAS int8 already target sm_75; a first probe can be a plain int8 GEMM to confirm the units run
  before any fused kernel exists.
- Do not reuse the Ada hop's tiling constants: `BLOCK_M = 128` with `m8n8k16` fragments is a different warp layout.
