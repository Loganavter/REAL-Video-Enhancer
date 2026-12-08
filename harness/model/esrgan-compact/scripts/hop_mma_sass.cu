// One 16-output-row x 64-spatial-column hop tile computed with mma.sync, staging the input band once.
//
// This is a CORRECTNESS PROBE, not a production kernel. It computes exactly
//   out[r, c, n] = sum_{tap=0}^{8} sum_{k=0}^{63} x_pad[r+1+dy, c+1+dx, k] * w[tap, k, n]
// for r in [0,16), c in [0,64), n in [0,64), dy = tap/3-1, dx = tap%3-1, followed by the shipped
// epilogue. The launcher compares every one of the 16*64*64 codes against hop_padded_kernel on the
// same padded buffer and refuses to time the tile if any code differs.
//
// WHY mma CAN REUSE ROWS WHEN dp4a COULD NOT
// ------------------------------------------
// The shipped Triton kernel emits mma.sync.aligned.m16n8k32 for tl.dot: one mma covers M=16 output
// rows (the 16 spatial rows), N=8 output channels, K=32 input channels. K=64 per tap is two k-steps;
// N=64 is eight n-tiles. So the same 16x64 input tile is consumed by 2*8 = 16 mma per tap, nine taps
// = 144 mma per (spatial column, CTA). A dp4a kernel has no such register tile: each thread owns one
// output pixel and its 64-B input vector, so "reuse" can only be a per-thread rolling window
// (hop_rowreuse_sass.cu), which is arithmetic-bound and measured 1.6x slower. Here the row reuse is
// in the SHAPE of the A fragment itself: the 16 rows are one MMA operand, loaded once from a staged
// band and broadcast over the eight n-tiles.
//
// FRAGMENT MAP (PTX ISA 9.5, section 9.7.16.5.10 "Matrix Fragments for mma.m16n8k32", .s8 tables)
// <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html>
//   groupID = laneid >> 2 ; threadID_in_group = laneid % 4 ; write it tid.
//   A (.s8, 4 x .b32 registers, 16 elements a0..a15):
//     row(a_i) = groupID        for 0<=i<4 or 8<=i<12 ; groupID+8 otherwise
//     col(a_i) = tid*4 + (i&3)  for i<8 ; tid*4 + (i&3) + 16 for i>=8
//     => reg0: (row=groupID,   ch=4*tid+{0..3})      reg1: (row=groupID+8, ch=4*tid+{0..3})
//        reg2: (row=groupID,   ch=4*tid+16+{0..3})  reg3: (row=groupID+8, ch=4*tid+16+{0..3})
//     k-step 1 adds 32 to col (ch-word +8).
//   B (.s8, 2 x .b32 registers, 8 elements b0..b7):
//     row(b_i) = tid*4 + (i&3) for i<4 ; tid*4 + (i&3) + 16 for i>=4 ; col(b_i) = groupID
//     => reg0: (ch=4*tid+{0..3}, n=groupID) ; reg1: (ch=4*tid+16+{0..3}, n=groupID)
//     k-step 1 adds 32 to ch.
//   C/D (.s32, 4 x .s32 registers c0..c3):
//     row(c_i) = groupID for i<2 ; groupID+8 for i>=2 ; col(c_i) = tid*2 + (i&1)
//     => c0:(groupID,tid*2) c1:(groupID,tid*2+1) c2:(groupID+8,tid*2) c3:(groupID+8,tid*2+1)
// Every register index used below is one of these table entries; no fragment index is invented.
//
// SYNTAX: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
// (PTX ISA 9.5 9.7.16.5.14 "Multiply-and-Accumulate Instruction: mma"; dense int8 .m16n8k32 is
// PTX ISA 7.0+, available on sm_89. The example at 9.7.16.5.14 shows four A / two B / four C
// registers for s8.s8.s32; the optional .satfinite qualifier is not needed: the largest possible
// accumulator is 9*64*127*127 = 9,307,584 < 2^31.)
//
// CTA SHAPE AND BAND ARITHMETIC
// -----------------------------
//   8 warps (256 threads): warp w owns output channels [8w, 8w+8) = ONE mma N tile. B fragments
//     are loaded ONCE per thread into 9*2*2 = 36 .b32 registers and reused across all 64 columns.
//   16 output rows = ONE mma M tile. 64 spatial columns per CTA.
//   Band: (16 output rows + 2 halo rows) x (64 columns + 2 halo columns) x 64 B
//       = 18 * 66 * 64 = 76,032 B = 74.25 KiB.
//     < 100 KiB per CTA on sm_89, > 32 KiB static smem => DYNAMIC shared memory (extern __shared__).
//   Stored as 66 columns x 16 channel-words x 18 rows of .u32: 66*16*18*4 = 76,032 B (same size).
//   Channel-word stride is 18 words (= BAND_ROWS) so channel-words do not overlap. Bank index of a
//   fragment load is (cw*18 + (groupID+1+dy)) % 32; the two k=0/1 word groups give a 2-way conflict
//   on the overlapping rows (cw and cw+4 families), which is a residual cost, not a correctness bug.
//   ldmatrix cannot help on Ada: PTX ISA 9.5 9.7.16.5.15 "Target ISA Notes" lists .b8/.m16n16
//   ldmatrix only for sm_100a/101a/120a, so sm_89 must load .b32 words explicitly and pack bytes.
//
// ROW SHIFT, WITHOUT MOVING REGISTERS
// -----------------------------------
// A 3x3 tap needs input rows r-1, r, r+1. The mma A fragment's rows are FIXED by groupID (0..7 and
// 8..15); they cannot be shifted by renaming registers. Instead the band holds all 18 halo rows and
// the shift is a smem ADDRESS offset: br = (output row r) + 1 + dy, which is 0 for r=0,dy=-1 and 17
// for r=15,dy=+1. Column shift is likewise cc = c + 1 + dx in 0..65. No cross-register row movement.
//
// EPILOGUE (int8_kernels.py:66-85, non-FOLD path, exact order)
//   v = acc*w_scale + bias (FMA) -> where(v>=0, v, v*slope) -> floor(v/out_scale + 0.5) ->
//   clamp +-127 + cast -> (q*m_next + (1<<(shift-1))) >> shift -> clamp +-127.
// __fdiv_rn + floorf are used deliberately: Triton emits div.full.f32 + cvt.rmi.ftz.f32.f32.
// CUDA's IEEE divide can differ from div.full on a value sitting exactly on a .5 boundary; the
// launcher REPORTS the number of differing codes and the comparison is the authority, not this note.
// Compile WITHOUT -use_fast_math (the launcher uses -O3 -fmad=true only).
//
// No nvcc was run in the worker cell; the compile/launch/ncu commands are in hop_mma_launch.py.

#include <cstdint>
#include <cuda_runtime.h>

#define C 64
#define THREADS 256
#define WARPS 8
#define COLS 64
#define BAND_COLS (COLS + 2)        // 66
#define BAND_ROWS 18                // 16 + 2 halo
#define CW 16                       // channel-words (4 int8) per 64-B vector
// The epilogue's division. `__fdiv_rn` is the IEEE-correct intrinsic - precision-pinned by its own name, so
// -prec-div=false does NOT touch it (measured 2026-12-07: the flag moved no code). Triton emits div.full.f32,
// which is nvcc's *approximate* division, i.e. __fdividef. USE_FAST_DIV selects the arm that compares the two.
#ifdef USE_FAST_DIV
#define DIVF(a, b) __fdividef((a), (b))
#else
#define DIVF(a, b) __fdiv_rn((a), (b))
#endif

#ifndef CW_STRIDE
#define CW_STRIDE 18                // u32 words between channel-words; >= BAND_ROWS
#endif                              // override with -DCW_STRIDE=<n> to move the bank pattern
#define COL_WORDS (CW * CW_STRIDE)  // 288
#define SMEM_WORDS (BAND_COLS * COL_WORDS)  // 19008 u32 = 76032 B

extern "C" __global__ void hop_mma_tile(
        const int8_t* __restrict__ x, const int8_t* __restrict__ w,
        const float* __restrict__ vec, const float* __restrict__ bias,
        const float* __restrict__ slope, const float* __restrict__ os,
        const int32_t* __restrict__ mn, int8_t* __restrict__ out,
        int H, int W, int shift, int row0, int col0) {
    extern __shared__ uint32_t band[];   // [BAND_COLS][COL_WORDS], dynamic: 76,032 B

    const int tid = threadIdx.x;
    // ---- Stage the (18 x 66 x 64 B) input band once, 16 B per load ----
    const int n_vec = BAND_COLS * BAND_ROWS * (CW / 4);   // 66*18*4 = 4752 int4 loads
    for (int t = tid; t < n_vec; t += THREADS) {
        int cg = t & 3;                       // channel-word group: cw = 4*cg .. 4*cg+3
        int br = (t >> 2) % BAND_ROWS;
        int cc = t / (4 * BAND_ROWS);
        const int4* src = (const int4*)(x + ((size_t)(row0 + br) * (W + 2) + (col0 + cc)) * C
                                          + (size_t)(cg * 4) * 4);
        int4 v = *src;                        // 16 consecutive codes = 4 channel-words
        uint32_t wd[4] = {(uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            band[cc * COL_WORDS + (cg * 4 + j) * CW_STRIDE + br] = wd[j];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;                // groupID: A row / B column / D row
    const int tig = lane & 3;                 // threadID_in_group: channel-word group / D column pair
    const int n_base = warp * 8;

    // ---- B fragments: 9 taps x 2 k-steps x 2 registers, packed s8 into .b32 ----
    // Shipped weight memory is w[tap*C*C + k*C + n] with k = in-channel, n = out-channel
    // (int8_kernels.py:64 tl.load(w_ptr + tap*C*C + lanes[:,None]*C + lanes[None,:]);
    //  int8_body.py:508-509 builds tap[:, :, i, j] = w_q[:, :, i, j].t(), i.e. [in, out]).
    // The Mandate's shorter "lane_out*C + lane_in" spelling is the reverse of this; the byte-compare
    // against the shipped kernel is the authority, so we use the code form.
    uint32_t breg[9][2][2];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int cw = tig + r * 4 + ks * 8;
                uint32_t v = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k = 4 * cw + j;
                    v |= (uint32_t)(uint8_t)w[(size_t)(tap * C + k) * C + (n_base + gid)]
                         << (8 * j);
                }
                breg[tap][ks][r] = v;
            }
        }
    }

    // ---- Epilogue per-channel vectors: the two channels this lane owns ----
    const int n0 = n_base + tig * 2;
    const int n1 = n0 + 1;
    const float v0 = vec[n0], v1 = vec[n1];
    const float b0 = bias[n0], b1 = bias[n1];
    const float s0 = slope[n0], s1 = slope[n1];
    const float o0 = os[n0], o1 = os[n1];
    const int m0 = mn[n0], m1 = mn[n1];
    const int rnd = 1 << (shift - 1);

    // ---- One spatial column at a time: accumulate 9 taps x 2 k-steps, then epilogue+store ----
    for (int col = 0; col < COLS; ++col) {
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int dy = tap / 3 - 1;
            const int dx = tap % 3 - 1;
            const int cc = col + 1 + dx;       // 0 .. 65
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cw0 = tig + ks * 8;
                const int cw1 = cw0 + 4;
                // A fragment: row shift is a band ADDRESS offset (see ROW SHIFT above).
                a0 = band[cc * COL_WORDS + cw0 * CW_STRIDE + (gid + 1 + dy)];
                a1 = band[cc * COL_WORDS + cw0 * CW_STRIDE + (gid + 9 + dy)];
                a2 = band[cc * COL_WORDS + cw1 * CW_STRIDE + (gid + 1 + dy)];
                a3 = band[cc * COL_WORDS + cw1 * CW_STRIDE + (gid + 9 + dy)];
                uint32_t bb0 = breg[tap][ks][0], bb1 = breg[tap][ks][1];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1));
            }
        }
        // C/D fragment -> (row, channel): c0:(gid,n0) c1:(gid,n1) c2:(gid+8,n0) c3:(gid+8,n1)
        const int h0 = row0 + gid;
        const int h1 = h0 + 8;
        const size_t d0 = ((size_t)(h0 + 1) * (W + 2) + (col0 + col + 1)) * C;
        const size_t d1 = ((size_t)(h1 + 1) * (W + 2) + (col0 + col + 1)) * C;
        int q;
        float v;
        // c0 -> (h0, n0)
        v = (float)(int32_t)c0 * v0 + b0;
        v = (v >= 0.0f) ? v : v * s0;
        q = (int)fminf(fmaxf(floorf(DIVF(v, o0) + 0.5f), -127.0f), 127.0f);
        q = (q * m0 + rnd) >> shift; out[d0 + n0] = (int8_t)min(max(q, -127), 127);
        // c1 -> (h0, n1)
        v = (float)(int32_t)c1 * v1 + b1;
        v = (v >= 0.0f) ? v : v * s1;
        q = (int)fminf(fmaxf(floorf(DIVF(v, o1) + 0.5f), -127.0f), 127.0f);
        q = (q * m1 + rnd) >> shift; out[d0 + n1] = (int8_t)min(max(q, -127), 127);
        // c2 -> (h1, n0)
        v = (float)(int32_t)c2 * v0 + b0;
        v = (v >= 0.0f) ? v : v * s0;
        q = (int)fminf(fmaxf(floorf(DIVF(v, o0) + 0.5f), -127.0f), 127.0f);
        q = (q * m0 + rnd) >> shift; out[d1 + n0] = (int8_t)min(max(q, -127), 127);
        // c3 -> (h1, n1)
        v = (float)(int32_t)c3 * v1 + b1;
        v = (v >= 0.0f) ? v : v * s1;
        q = (int)fminf(fmaxf(floorf(DIVF(v, o1) + 0.5f), -127.0f), 127.0f);
        q = (q * m1 + rnd) >> shift; out[d1 + n1] = (int8_t)min(max(q, -127), 127);
    }
}
