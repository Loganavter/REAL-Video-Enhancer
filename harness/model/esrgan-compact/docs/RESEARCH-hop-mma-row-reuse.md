# Can the hop's L1 bytes be cut by staging one input band and computing it with `mma.sync`? (design note, 2026-12-07)

**Status.** A design note under this cell's one-file grant. It is **not** a verified page: it lives outside
`verified/`, emits no `@claim`, and this cell ran **no GPU job, no nvcc and no torch** (no driver in a clone).
Every PTX index below is read from the cited table of the PTX ISA; every corpus number cites a `file:line`;
every derived number shows its arithmetic. The launcher (`harness/model/esrgan-compact/scripts/hop_mma_launch.py`) is the authority
for code identity: it compares one 16x64 tile element-wise against the shipped kernel and refuses to time a
mismatch. No whole-frame claim is made here.

**Bottom line.** The row reuse that dp4a could not cash in (`int8-hop-row-reuse.txt`: bit-exact but **1.6x
slower**, dp4a compute 59% / L1 72% / DRAM 12.7%) is available in the *shape of the shipped dot itself*:
Triton already emits `mma.sync.aligned.m16n8k32` s8, whose A fragment spans **16 output rows** and whose B
fragment spans **8 output channels**. Staging one `(16+2) x (64+2) x 64 B = 76,032 B` band per CTA therefore
lets nine gathers of 64 B per output become one stage of 76,032 B per 1024 outputs — **7.76x fewer global
bytes** (1.195 GB -> 153.96 MB per hop). The band fits the sm_89 100 KiB/CTA ceiling (74.25 KiB) but not the
32 KiB static limit, so it must be dynamic shared memory. The arithmetic that is *not* settled: explicit smem
fragment loads still traverse the L1/TEX pipe, so the L1/TEX throughput may stay at ~77% while the `ldg` count
and DRAM traffic drop 7.76x. The ncu comparison in §6 decides which of the two ceilings in §4 is real.

---

## 1. The fragment maps, read from the ISA (not invented)

Source: **PTX ISA 9.5** <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>,
section **9.7.16.5.10 "Matrix Fragments for mma.m16n8k32"** (A/B/C-D tables and the row/col equations under
Figures 91, 93, 95); syntax and the s8/s8/s32 example in section **9.7.16.5.14 "Multiply-and-Accumulate
Instruction: mma"**. Dense integer `.m16n8k32` is PTX ISA 7.0+ and runs on sm_89. For every lane `l`:

```
groupID = l >> 2            (0..7)     -> A row, B column, C/D row
tid     = l % 4             (0..3)     -> channel-word group, C/D column pair
```

**A (`.s8`, four `.b32` registers, elements `a0..a15`; ISA: "row = groupID for `0<=i<4 || 8<=i<12`,
groupID+8 otherwise; col = tid*4 + (i&3) for i<8, +16 for i>=8"):**

| register | A row | A column (input channel) |
|---|---|---|
| `a0` (reg0, bytes 0..3) | `groupID` | `4*tid + {0,1,2,3}` |
| `a1` (reg1) | `groupID+8` | `4*tid + {0,1,2,3}` |
| `a2` (reg2) | `groupID` | `4*tid + 16 + {0,1,2,3}` |
| `a3` (reg3) | `groupID+8` | `4*tid + 16 + {0,1,2,3}` |

16 elements/lane x 32 lanes = 512 = 16 rows x 32 K, i.e. one 16x32 k-step tile. The second k-step of a
K=64 tap adds **32** to every column (`cw += 8` in channel-words, since a channel-word holds four channels).

**B (`.s8`, two `.b32` registers, elements `b0..b7`; ISA: "row = tid*4+(i&3) for i<4, +16 for i>=4;
col = groupID"):**

| register | B row (input channel) | B column (output channel) |
|---|---|---|
| `b0` (reg0, bytes 0..3) | `4*tid + {0,1,2,3}` | `groupID` |
| `b1` (reg1) | `4*tid + 16 + {0,1,2,3}` | `groupID` |

8 elements/lane x 32 lanes = 256 = 32 K x 8 N. Second k-step adds 32 to the row.

**C/D (`.s32`, four `.s32` registers; ISA: "row = groupID for i<2, groupID+8 for i>=2;
col = tid*2 + (i&1)"):**

| register | D row (output row) | D column (output channel) |
|---|---|---|
| `c0` | `groupID` | `2*tid` |
| `c1` | `groupID` | `2*tid+1` |
| `c2` | `groupID+8` | `2*tid` |
| `c3` | `groupID+8` | `2*tid+1` |

4 elements/lane x 32 lanes = 128 = 16 x 8. Full instruction used in the `.cu` (PTX 9.5 9.7.16.5.14):

```
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
    {d0,d1,d2,d3}, {a0,a1,a2,a3}, {b0,b1}, {c0,c1,c2,c3};
```

`.satfinite` is optional and omitted: the largest accumulator is `9*64*127*127 = 9,307,584 < 2^31`, so no
saturation can occur. The launcher's `--selfcheck` re-reads these steps from `int8_kernels.py` and the `.cu`.

**CPU validation done in this cell** (no GPU): a scratch simulation of exactly these A/B/C-D formulas,
the `w[t*4096 + k*64 + n]` weight layout and the 18x66 band reproduced the shipped integer accumulator
for all 8 warps x 64 columns x 9 taps on a random 16x64 tile. It is not a GPU measurement; it removes the
index-arithmetic explanation for a future code mismatch.

### 1.1 One weight-layout correction

The Mandate shorthand writes `w[tap*C*C + lane_out*C + lane_in]`. The code says otherwise:
`int8_kernels.py:64` loads `w_ptr + tap*C*C + lanes[:,None]*C + lanes[None,:]`, where the first `lanes`
index is the reduction channel K (`in`) and the second is N (`out`); `int8_body.py:508-509` builds each tap
as `w_q[:, :, i, j].t()`, i.e. `[in, out]`. So memory is **`w[t*4096 + k*64 + n]` with `k=in`, `n=out`**.
The `.cu` uses the code form and the launcher's byte-compare against `hop_padded_kernel` is the authority.
This was posted to the supervisor as a finding before the kernel was written.

---

## 2. CTA shape and the smem arithmetic

| choice | value | why |
|---|---|---|
| output rows per CTA | **16** | exactly **one mma M**: the A fragment already spans 16 rows, so the three vertical taps `r-1,r,r+1` are three address offsets, not three row loads per output |
| output channels per warp | **8** | exactly **one mma N**: B is 32x8 and D is 16x8; `warp w` owns channels `[8w, 8w+8)` for all 64 columns |
| warps / threads | **8 / 256** | `64 / 8 = 8` n-tiles; each lane preloads 9 taps x 2 k-steps x 2 B registers = **36 `.b32`** weights and reuses them for all 64 columns, so weights never return to L1/TEX after the one-time load |
| spatial columns per CTA | **64** | the requested tile; each warp walks all 64 columns with a fresh 4-register A fragment, accumulating 9 x 2 = 18 mma per (column, warp), 9216 mma per CTA, **9 mma per output pixel** (same mma count as the shipped `tl.dot`) |
| input band | **18 x 66 x 64 B** | `(16 output rows + 2 halo rows) x (64 columns + 2 halo columns) x 64 B/channel`; covers `dy=-1..+1`, `dx=-1..+1` with no bounds mask |

```
band bytes  = 18 * 66 * 64 = 76,032 B = 74.25 KiB
  < 100 KiB per CTA on sm_89                       (fits, with 24.75 KiB headroom)
  > 32 KiB static shared memory                    (must be extern __shared__ / dynamic)
stored as 66 columns x 16 channel-words x 18 rows of .u32:
  66 * 16 * 18 * 4 = 76,032 B                       (identical size, no padding waste)
channel-word stride = 18 words = 72 B (>= BAND_ROWS, so channel-words do not overlap)
stage loads = 18 * 66 * 4 int4 = 4,752 x 16 B / 256 threads = 18.6 int4 per thread
```

The two halo rows are required even though the shipped kernel writes its result into the next hop's padded
buffer: a tile at image row `row0` reads padded rows `row0 .. row0+17`, i.e. image rows `row0-1 .. row0+16`.
The `.cu` therefore stages padded rows directly (`x[(row0+br)*(W+2) + (col0+cc)]`, `br=0..17`,
`cc=0..65`) and the launcher keeps `row0>=1`, `row0+16<=H`.

---

## 3. Loads per output, computed

The frame has `H*W = 1920*1080 = 2,073,600` output pixels; `C = 64` codes/pixel (`int8-hop-roof.txt`,
`verified/int8-hop-ncu.txt:80-83`).

**Shipped** (`hop_padded_kernel`, `READ_PADDED=1`, `int8_kernels.py:52-65`): nine vector loads of 64 B per
output pixel (3 input rows x 3 input columns), each assembled from four `ld.global.v4.b32` (16 B/lane):

```
9 * 64 B                     = 576 B / output
2,073,600 * 576              = 1,195,315,200 B = 1.195 GB through L1 / hop
1 tap (=64 B more)           =  132,710,400 B = 132.7 MB (matches int8-hop-roof.txt:19)
```

Each input row is fetched **3x** vertically (by output rows `r-1`, `r`, `r+1`) and each input column **3x**
horizontally, so the 9x gather is 9x redundancy over the 132.7 MB input plane.

**This tile**: the band is loaded once per CTA, from global into smem:

```
18 * 66 * 64 B / (16 * 64 outputs) = 76,032 / 1,024 = 74.25 B / output    (7.76x fewer global bytes)
2,073,600 * 74.25                  = 153,960,960 B = 153.96 MB / hop (whole-frame equivalent)
redundancy = 18*66 / (16*64) = 1.16x  (one halo row/col ring re-staged by each neighbouring CTA)
```

The 9 taps now read the staged band via four `ld.shared.b32` per A fragment; B fragments are in registers.
Per output pixel the smem traffic is `9 taps * 64 B * 8 warps = 4,608 B/write-group` — more bytes than the
576 B global gather it replaces, but as **36 LDS instructions/output instead of 36 LDG/output**, plus
4.6 staging LDG/output. That is the crux of §4: the lever is the `ldg` count and DRAM bytes, not obviously
the L1/TEX pipe's byte throughput.

---

## 4. Expected ceiling, with the part of the 1.07 ms that is attackable

Decomposition (all from `verified/int8-hop-roof.txt:18-23` and `int8-hop-occupancy.txt`, recomputed in
`RESEARCH-hop-speed-2026-12-07.md:184-225` and `RESEARCH-int8-winograd-2026-12-07.md:180-258`):

```
1.551 ms whole hop = 0.485 store+epilogue + 1.066 gathers+dots
1.066 ms           = 0.590 "first gather" (exposed, tap-independent) + 0.476 tap-dependent
```

The staging load is itself one global gather of every needed input row (74.25 B/output, the 1.16x ring),
so it pays the 0.590 ms term **by construction**; only the 0.476 ms tap-dependent part is removable.

* **Optimistic ceiling** — the eight redundant gathers per output become smem reads that do not consume
  the saturated global path, so all of the tap-dependent part goes:
  `1.551 - 0.476 = 1.075 ms/hop` (**1.44x**, 16 hops `28.00 -> 20.38 ms`, **-7.62 ms/frame**).
* **Pessimistic ceiling** — `ld.shared.b32` traverses the same L1/TEX pipe and the instruction count per
  output stays ~36 (LDS instead of LDG): L1/TEX throughput stays near 77%, and the only plausible gain is
  the lower smem latency raising the 42.53% eligible-warp share (`int8-hop-ncu.txt:75-79`). Then
  `1.551 -> ~1.40-1.55 ms/hop`; the lever is not proven.

This is a bracket, not a prediction. The dp4a result is the warning: a row-reuse kernel can be bit-exact and
still lose, because its new bottleneck (dp4a ALU) replaced the old one (`int8-hop-row-reuse.txt`). Here the
compute path is **unchanged** — 9 x 2 mma per output pixel, the same instruction the shipped Triton dot
emits — so a repeat of that failure would have to come from the LDS traffic, not from a new arithmetic pipe.
The ncu counters in §6 distinguish the two ceilings in one run.

---

## 5. Failure modes (and what this design does about them)

**1. `ldmatrix` bank conflicts.** PTX ISA 9.5 9.7.16.5.15 "Warp-level matrix load instruction: ldmatrix",
*Target ISA Notes*: `.b8` and shapes `.m16n16`/`.m8n16` are supported only on sm_100a/101a/120a; the sm_89
instruction is `.m8n8.x{1,2,4}.b16`. **There is no s8 `ldmatrix` on Ada**, so the A fragment must be built
with explicit `ld.shared.b32` and byte packing. With channel-word stride 18 and a row term `gid+1+dy`, the
bank of a load is `(cw*18 + gid+1+dy) % 32`; the `cw=tid` and `cw=tid+4` families overlap on five rows, a
**2-way conflict** on part of the warp. It is a cost, not a correctness bug. A conflict-free layout would
need a channel-word stride of `8 mod 32` with >=18 rows (i.e. 40 words/cw = 165 KiB/CTA), which busts the
100 KiB ceiling; the design takes the 2-way conflict instead.

**2. Fragment row-shift.** A tap needs input rows `r-1,r,r+1`, but the A fragment's rows are *fixed* by
`groupID` (0..7 and 8..15) — you cannot shift rows by renaming registers or by `__shfl_sync` across a
register tile. The band carries all 18 rows, so the shift becomes an address offset:
`br = (output row r) + 1 + dy` in `0..17` (0 at `r=0,dy=-1`, 17 at `r=15,dy=+1`), and `cc = c + 1 + dx`
in `0..65`. The CPU simulation in §1 confirmed this reproduces the shipped accumulator for all nine taps.
An earlier Triton `tl.gather` attempt at register-level reuse cost 13x (`int8-hop-tapreuse.txt:20-31`);
this route never gathers registers.

**3. The epilogue's per-channel vectors.** Each lane owns two output channels (`2*tid`, `2*tid+1`) and reads
`vec`, `bias`, `slope`, `os` and `m_next` for them once before the column loop. But `groupID` spans 0..7 for
the *same* `tid`, so each of the 64 channels is fetched **8x** per CTA (512 vector reads, ~5 KB): the band is
74 KB, so this is not the budget term, but it is a shared L2 read the production kernel would broadcast.
The arithmetic order is the shipped one (`int8_kernels.py:66-85`): FMA `acc*w_scale+bias`, PReLU,
`floor(v/out_scale+0.5)`, clamp+cast, `(q*m_next + (1<<19)) >> 20`, clamp. Triton's PTX uses
`div.full.f32` + `cvt.rmi.ftz.f32.f32`; the CUDA kernel uses `__fdiv_rn` + `floorf` (`cvt.rmi.f32.f32`),
so a value exactly on a .5 boundary can move one code. A previous probe saw a **4-code delta** from this
choice; the launcher prints the exact count and refuses to time on any nonzero count. It does not hide the
delta by absorbing the scale into `m_next` (the FOLD path), which `int8-epilogue-fold.txt:43,65,73` already
showed changes 0.029% of codes after sixteen hops.

---

## 6. What the supervisor runs (commands)

```bash
# identity first; no timing runs if codes differ
<install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py --selfcheck          # no GPU/torch/nvcc
<install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py --compile-only       # nvcc -arch=sm_89 -O3 -fmad=true
flock -n /var/tmp/opencode/gpu.lock <install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py \
    --rounds 3 --iters 10 --row0 100 --col0 100

# one ncu pass, one launch, against the shipped kernel's counters in verified/int8-hop-ncu.txt
flock -n /var/tmp/opencode/gpu.lock <ncu> --target-processes all \
    -k regex:hop_mma_tile --launch-skip 0 --launch-count 1 \
    --metrics smsp__inst_executed_op_ldg.sum \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    <install-python> harness/model/esrgan-compact/scripts/hop_mma_launch.py --rounds 1 --iters 1
```

Read together with `verified/int8-hop-ncu.txt:68-83` (L1/TEX 77.06%, DRAM 59.15%, eligible 42.53%).
`smsp__inst_executed_op_ldg.sum` must be present under that exact name on Ada; if ncu reports `n/a`, use
`--query-metrics | grep -i ldg` and name the metric that actually exists — an `n/a` is a missing counter,
not a zero. `samples` from the launcher are **tile-only** (`16*64*1024` codes, 1/2025 of a frame) and are not
a hop or frame timing.

---

## Sources

**Corpus (relative to `harness/docs/wsp/`):** `verified/int8-hop-ncu.txt:56-95`,
`verified/int8-hop-roof.txt:18-23`, `verified/int8-hop-occupancy.txt`, `verified/int8-hop-row-reuse.txt`,
`verified/int8-hop-tapreuse.txt:20-31`, `verified/int8-epilogue-fold.txt:43,65,73`,
`RESEARCH-hop-speed-2026-12-07.md:180-225`, `RESEARCH-int8-winograd-2026-12-07.md:180-258`;
kernels `backend/src/pytorch/compact/int8_kernels.py:34-92`, `int8_body.py:502-525`; probes
`harness/model/esrgan-compact/scripts/hop_rowreuse_sass.cu`, `hop_rowreuse_launch.py`.

**Vendor:** PTX ISA 9.5 <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>, sections
9.7.16.5.10 (m16n8k32 s8 A/B/C-D fragment tables and row/col equations), 9.7.16.5.14 (`mma` syntax and the
s8.s8.s32 four-A/two-B/four-C example), 9.7.16.5.15 (`ldmatrix`, `.b8` target ISA note). CUDA Runtime API:
`cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)`.

**Papers are not used here** — every claim above is a cited table, a cited measurement in this corpus, or
arithmetic shown in this note. No literature result is restated as ours.
