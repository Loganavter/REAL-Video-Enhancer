// Input-row reuse across vertically adjacent hop outputs: the L1-bytes lever.
//
// The shipped int8 hop (`backend/src/pytorch/compact/int8_kernels.py:hop_padded_kernel`) gathers 9 code
// vectors of 64 B per output pixel (2.07 Mpx x 9 x 64 B = 1.19 GB through L1 per hop). The 2026-12-07 ncu
// (harness/model/esrgan-compact/pages/int8-hop-ncu.txt) puts L1/TEX at 77.06% - the busiest pipe - and the loads are
// already vectorised, so the lever is FEWER BYTES, not wider loads. An input image row is needed by output
// rows y-1, y, y+1, i.e. three times. A thread that computes F vertically adjacent outputs can load each
// required input row once and reuse its codes for the up-to-three outputs that need it.
//
// Two kernels, identical arithmetic and identical weight staging, differing ONLY in the input-load pattern:
//   hop_masked  - the reference: 9 gathers (4 x int4 = 64 B) per output pixel, one thread per output.
//   hop_rows<F> - a rolling 3-row window: each 64 B input vector is loaded ONCE per (input row, dx) and
//                 its 16 int words are dp4a'd into the up-to-3 output accumulators that need them.
//                 Instantiated F=2,4,8 by the three extern "C" entry points at the bottom.
//
// Loads/output (input code vectors only; weight staging is identical in both arms):
//   hop_masked: 9                  vectors/output = 36 int4 loads = 576 B
//   hop_rows F: 3*(F+2)/F          vectors/output -> F=2: 6.00 (9/6 = 1.50x fewer bytes)
//                                                 F=4: 4.50 (9/4.5 = 2.00x)
//                                                 F=8: 3.75 (9/3.75 = 2.40x)
// i.e. three code vectors per needed input row x (F+2) rows / F outputs, against nine per output.
//
// Budget. Weights: 9*16*64 int32 = 36 KiB of shared memory per CTA (staged from the shipped (tap,in,out)
// layout w[tap*C*C + in*C + out] into dp4a-friendly wsm[tap][in/4][out]); no input data goes to smem.
// Accumulators: a ROLLING window of 3 output rows x C=64 int32 = 192 registers, NOT F*C. Input codes:
// one 64 B vector = 4 int4 = 16 int registers live at a time. Together with weights/pointers/loop state
// that is ~215 registers/thread, inside the sm_89 255-register file for every F (2, 4 and 8). The naive
// design - F*64 accumulators - would need 512 registers at F=8 and spill; the rolling window avoids it by
// finalising output row k-2 and recycling its slot as soon as input row k has contributed to it.
//
// Arithmetic is byte-identical to the shipped epilogue (verified against hop_padded_kernel's PTX):
// one FMA for acc*w_scale+bias, PReLU select+mul, div.full -> +0.5 -> floor, float clamp, then the integer
// requant (q*mn + (1<<(shift-1))) >> shift and the final int clamp. Do NOT compile with -use_fast_math.
//
// No nvcc was run in the worker cell (no GPU there); compile/measure commands are in the launcher's
// LIVE-PROOF note and in DONE.md.

#include <cstdint>
#include <cuda_runtime.h>

#define C 64
#define WORDS 16          // C/4 int words per code vector; word g holds codes 4g..4g+3
#define VEC4 4            // 4 x int4 (16 B) = 64 B per code vector
#define TILE 128          // threads/CTA, same as the shipped block_m
#define COLS 32           // output columns per hop_rows CTA
#define GROUPS 4          // TILE/COLS vertical thread groups

__device__ __forceinline__ void stage_weights(int (*sm)[WORDS][C], const int8_t* __restrict__ w,
                                              int tid, int nt) {
    const int total = 9 * WORDS * C;                     // 9216 packed int words = 36 KiB
    for (int idx = tid; idx < total; idx += nt) {
        int t = idx / (WORDS * C);
        int g = (idx / C) % WORDS;
        int o = idx % C;
        // shipped layout: w[t*C*C + in*C + out], in = 4g .. 4g+3
        const int8_t* p = w + (size_t)(t * C + 4 * g) * C + o;
        uint32_t v = (uint32_t)(uint8_t)p[0]
                   | ((uint32_t)(uint8_t)p[C] << 8)
                   | ((uint32_t)(uint8_t)p[2 * C] << 16)
                   | ((uint32_t)(uint8_t)p[3 * C] << 24);
        sm[t][g][o] = (int)v;                            // 4 signed int8 weights for one dp4a
    }
    __syncthreads();
}

__device__ __forceinline__ void hop_epilogue(const int (&acc)[C],
        const float* __restrict__ vec, const float* __restrict__ bias,
        const float* __restrict__ slope, const float* __restrict__ os,
        const int32_t* __restrict__ mn, int8_t* __restrict__ out,
        size_t dst, int shift) {
#pragma unroll
    for (int o = 0; o < C; ++o) {
        // v = acc.to(fp32) * w_scale + bias -- one FMA, as at int8_kernels.py:66
        float v = (float)acc[o] * vec[o] + bias[o];
        // v = where(v >= 0, v, v * slope)                        int8_kernels.py:81
        v = (v >= 0.0f) ? v : v * slope[o];
        // q = floor(v / out_scale + 0.5)                        int8_kernels.py:82
        float qf = floorf(v / os[o] + 0.5f);
        // q = minimum(maximum(q, -127.0), 127.0).to(int32)      int8_kernels.py:83
        int q = (int)fminf(fmaxf(qf, -127.0f), 127.0f);
        // q = ((q * m_next) + (1 << (shift-1))) >> shift        int8_kernels.py:84
        q = (q * mn[o] + (1 << (shift - 1))) >> shift;
        // q = minimum(maximum(q, -127.0), 127.0)                int8_kernels.py:85
        q = min(max(q, -127), 127);
        out[dst + o] = (int8_t)q;                        // padded dst = ((h+1)*(W+2)+(w+1))*C + o
    }
}

// Reference access pattern: one output pixel per thread, nine 64 B gathers, dp4a accumulate, epilogue.
extern "C" __global__ void hop_masked(const int8_t* __restrict__ x, const int8_t* __restrict__ w,
        const float* __restrict__ vec, const float* __restrict__ bias,
        const float* __restrict__ slope, const float* __restrict__ os,
        const int32_t* __restrict__ mn, int8_t* __restrict__ out,
        int H, int W, int shift) {
    __shared__ int wsm[9][WORDS][C];
    stage_weights(wsm, w, threadIdx.x, blockDim.x);

    int p = blockIdx.x * TILE + threadIdx.x;
    if (p >= H * W) return;
    int h = p / W, wc = p % W;
    int acc[C];
#pragma unroll
    for (int o = 0; o < C; ++o) acc[o] = 0;

    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3 - 1, dx = tap % 3 - 1;
        int yy = h + 1 + dy, xx = wc + 1 + dx;           // padded addressing, 1-px halo, zero border
        const int4* rp = (const int4*)(x + ((size_t)yy * (W + 2) + xx) * C);
        for (int q = 0; q < VEC4; ++q) {
            int4 av = rp[q];                             // 16 B = 4 int words = 16 codes
            int aw[4] = {av.x, av.y, av.z, av.w};
            for (int j = 0; j < 4; ++j) {
                int g = q * 4 + j;
#pragma unroll
                for (int o = 0; o < C; ++o)
                    acc[o] = __dp4a(aw[j], wsm[tap][g][o], acc[o]);
            }
        }
    }
    hop_epilogue(acc, vec, bias, slope, os, mn, out, ((size_t)(h + 1) * (W + 2) + (wc + 1)) * C, shift);
}

// Row-reuse body. Thread (column `col`, vertical group `group`) owns F consecutive output rows starting
// at h0. Input padded row r = h0+k contributes to output offsets f = k-2, k-1, k (tap row s = k-f in
// 0..2); for each dx = 0..2 the 64 B vector at (r, w_out+dx) is loaded once into `avec` and dp4a'd into
// each of those accumulators. The slot for f is s (0..2), recycled after f=k-2 is finalised.
template<int F>
__device__ __forceinline__ void hop_rows_body(
        const int8_t* __restrict__ x, const int8_t* __restrict__ w, int (*wsm)[WORDS][C],
        const float* __restrict__ vec, const float* __restrict__ bias,
        const float* __restrict__ slope, const float* __restrict__ os,
        const int32_t* __restrict__ mn, int8_t* __restrict__ out,
        int H, int W, int shift) {
    stage_weights(wsm, w, threadIdx.x, blockDim.x);

    int col = threadIdx.x % COLS;
    int group = threadIdx.x / COLS;
    int w_out = blockIdx.x * COLS + col;
    int h0 = blockIdx.y * (GROUPS * F) + group * F;
    if (w_out >= W || h0 >= H) return;
    int f_end = min(F, H - h0);                          // valid output rows: f = 0 .. f_end-1
    int k_end = min(F + 1, f_end + 1);                   // last input row r = h0+k that can contribute

    int acc[3][C];                                       // 3*64 int32 rolling window, independent of F
#pragma unroll
    for (int s = 0; s < 3; ++s) {
#pragma unroll
        for (int o = 0; o < C; ++o) acc[s][o] = 0;
    }

    for (int k = 0; k <= k_end; ++k) {
        int r = h0 + k;                                  // padded input row, 0 .. H+1
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            int xx = w_out + dx;                         // padded columns w_out .. w_out+2
            const int4* rp = (const int4*)(x + ((size_t)r * (W + 2) + xx) * C);
            int4 avec[VEC4];
#pragma unroll
            for (int q = 0; q < VEC4; ++q) avec[q] = rp[q];   // ONE 64 B load, reused for up to 3 f
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                int f = k - s;
                if (f < 0 || f >= f_end) continue;
                int t = s * 3 + dx;                      // tap row = k-f = s, tap col = dx
                for (int q = 0; q < VEC4; ++q) {
                    int aw[4] = {avec[q].x, avec[q].y, avec[q].z, avec[q].w};
                    for (int j = 0; j < 4; ++j) {
                        int g = q * 4 + j;
#pragma unroll
                        for (int o = 0; o < C; ++o)
                            acc[s][o] = __dp4a(aw[j], wsm[t][g][o], acc[s][o]);
                    }
                }
            }
        }
        if (k >= 2) {
            int f = k - 2;                               // its three input rows (f, f+1, f+2) are consumed
            if (f < f_end) {
                int h = h0 + f;
                hop_epilogue(acc[2], vec, bias, slope, os, mn, out,
                             ((size_t)(h + 1) * (W + 2) + (w_out + 1)) * C, shift);
            }
        }
        // Keep slot s bound to f = k-s: at k+1 slot 1 must hold f=k (old slot 0) and slot 2 must hold
        // f=k-1 (old slot 1); slot 0 becomes the new row f=k+1. All indices stay compile-time constants.
#pragma unroll
        for (int o = 0; o < C; ++o) {
            acc[2][o] = acc[1][o];
            acc[1][o] = acc[0][o];
            acc[0][o] = 0;
        }
    }
}

// F=2,4,8 entry points: extern "C" names are stable for ctypes cuModuleGetFunction.
#define ROWREUSE_WRAPPER(FV, NAME)                                                   \
extern "C" __global__ void NAME(const int8_t* __restrict__ x,                        \
        const int8_t* __restrict__ w, const float* __restrict__ vec,                 \
        const float* __restrict__ bias, const float* __restrict__ slope,             \
        const float* __restrict__ os, const int32_t* __restrict__ mn,                \
        int8_t* __restrict__ out, int H, int W, int shift) {                         \
    __shared__ int wsm[9][WORDS][C];                                                 \
    hop_rows_body<FV>(x, w, wsm, vec, bias, slope, os, mn, out, H, W, shift);         \
}

ROWREUSE_WRAPPER(2, hop_rows_f2)
ROWREUSE_WRAPPER(4, hop_rows_f4)
ROWREUSE_WRAPPER(8, hop_rows_f8)
