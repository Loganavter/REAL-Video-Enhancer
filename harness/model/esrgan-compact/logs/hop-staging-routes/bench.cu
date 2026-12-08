// Staging routes for the hop's gather, round two: cp.async double buffering.
//
// The corpus measured two staging routes and both lost (int8-hop-prefetch.txt): nine tiles held in registers (-101%,
// occupancy collapse) and a synchronously staged 3-row window in shared memory (-26%, because the load is just as
// dependent as the gather it replaces). Neither is the standard mechanism for hiding a dependent round trip on sm_80+:
// `cp.async` copies global -> shared without going through registers, so the NEXT block's window can be in flight while
// the current block computes. That route was never measured - the direct Triton kernel cannot express it, and the CUDA
// bench staged a single buffer with a blocking load.
//
// Arms: gather9 (today's address pattern), smem9 (single-buffered staging, the -26% arm) and smem9_async (double
// buffered with cp.async). Same sums in all three; the question is only time.
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <cstdint>

#define CB 64                       // int8 channels per pixel (the real hop's C)

// A: nine dependent gathers from global, one per tap (today's pattern, no MMA)
__global__ void gather9(const int8_t* __restrict__ x, int32_t* __restrict__ out, int H, int W, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= H * W) return;
    int h = row / W, w = row % W;
    int32_t acc = 0;
    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3 - 1, dx = tap % 3 - 1;
        int yy = h + dy, xx = w + dx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        const int8_t* p = x + (size_t)(yy * W + xx) * C;
        for (int c = 0; c < C; ++c) acc += p[c];
    }
    out[row] = acc;
}

// B: one row block staged in shared memory (3 rows x (BM+2) x C), taps read from smem - the -26% arm
__global__ void smem9(const int8_t* __restrict__ x, int32_t* __restrict__ out, int H, int W, int C, int BM) {
    extern __shared__ int8_t tile[];
    int base = blockIdx.x * BM;
    int h0 = base / W, w0 = base % W;
    int TW = BM + 2;
    for (int dy = 0; dy < 3; ++dy) {
        for (int i = threadIdx.x; i < TW * C; i += blockDim.x) {
            int px = i / C, c = i % C;
            int yy = h0 + dy - 1, xx = w0 + px - 1;
            int8_t v = 0;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) v = x[(size_t)(yy * W + xx) * C + c];
            tile[(dy * TW + px) * C + c] = v;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < BM; i += blockDim.x) {
        int row = base + i;
        if (row >= H * W) continue;
        int32_t acc = 0;
        for (int tap = 0; tap < 9; ++tap) {
            int dy = tap / 3, dx = tap % 3;
            const int8_t* p = tile + ((dy * TW + i + dx) * C);
            for (int c = 0; c < C; ++c) acc += p[c];
        }
        out[row] = acc;
    }
}

// C: the same window, double buffered with cp.async. Each CTA walks blocks with a grid-stride loop: the next block's
// window is issued with cp.async, committed, and only awaited after the current block's arithmetic is done.
__device__ __forceinline__ void stage_window(int8_t* dst, const int8_t* __restrict__ x,
                                             int H, int W, int C, int h0, int w0, int TW, int tid, int nthr) {
    const int n = 3 * TW * C;                       // bytes to stage
    for (int i = tid * 16; i < n; i += nthr * 16) { // 16 B per cp.async
        int off = i / C, c = i % C;
        int dy = off / TW, px = off % TW;
        int yy = h0 + dy - 1, xx = w0 + px - 1;
        if (yy >= 0 && yy < H && xx >= 0 && xx < W && c + 16 <= C) {
            __pipeline_memcpy_async(dst + i, x + (size_t)(yy * W + xx) * C + c, 16);
        } else {                                     // edges and the tail of a pixel: scalar, and zero outside
            for (int k = 0; k < 16; ++k) {
                int cc = c + k;
                if (cc >= C) break;
                dst[i + k] = (yy >= 0 && yy < H && xx >= 0 && xx < W) ? x[(size_t)(yy * W + xx) * C + cc] : 0;
            }
        }
    }
}

__global__ void smem9_async(const int8_t* __restrict__ x, int32_t* __restrict__ out, int H, int W, int C, int BM,
                            int nblocks) {
    extern __shared__ int8_t tile2[];               // two buffers of 3 x (BM+2) x C
    const int TW = BM + 2;
    const int buf = 3 * TW * C;
    int parity = 0;
    int prev = -1;

    for (int blk = blockIdx.x; blk < nblocks; blk += gridDim.x) {
        int base = blk * BM;
        int h0 = base / W, w0 = base % W;
        int8_t* dst = tile2 + parity * buf;
        __pipeline_commit();                        // close the previous block's group (may be empty)
        stage_window(dst, x, H, W, C, h0, w0, TW, threadIdx.x, blockDim.x);
        __pipeline_commit();
        if (prev >= 0) {                            // consume the block issued one iteration ago
            int8_t* src = tile2 + (1 - parity) * buf;
            __pipeline_wait_prior(1);
            __syncthreads();
            for (int i = threadIdx.x; i < BM; i += blockDim.x) {
                int row = prev * BM + i;
                if (row >= H * W) continue;
                int32_t acc = 0;
                for (int tap = 0; tap < 9; ++tap) {
                    const int8_t* p = src + ((tap / 3 * TW + i + tap % 3) * C);
                    for (int c = 0; c < C; ++c) acc += p[c];
                }
                out[row] = acc;
            }
            __syncthreads();                        // nobody still reads `src` before it is overwritten
        }
        prev = blk;
        parity ^= 1;
    }
    if (prev >= 0) {                                // drain the last block
        int8_t* src = tile2 + (1 - parity) * buf;
        __pipeline_wait_prior(0);
        __syncthreads();
        for (int i = threadIdx.x; i < BM; i += blockDim.x) {
            int row = prev * BM + i;
            if (row >= H * W) continue;
            int32_t acc = 0;
            for (int tap = 0; tap < 9; ++tap) {
                const int8_t* p = src + ((tap / 3 * TW + i + tap % 3) * C);
                for (int c = 0; c < C; ++c) acc += p[c];
            }
            out[row] = acc;
        }
    }
}

extern "C" {
void run_gather9(const void* x, void* out, int H, int W, int C, int threads, int iters) {
    for (int i = 0; i < iters; ++i)
        gather9<<<(H * W + threads - 1) / threads, threads>>>((const int8_t*)x, (int32_t*)out, H, W, C);
}
void run_smem9(const void* x, void* out, int H, int W, int C, int BM, int threads, int iters) {
    size_t smem = (size_t)3 * (BM + 2) * C;
    for (int i = 0; i < iters; ++i)
        smem9<<<(H * W + BM - 1) / BM, threads, smem>>>((const int8_t*)x, (int32_t*)out, H, W, C, BM);
}
void run_smem9_async(const void* x, void* out, int H, int W, int C, int BM, int threads, int ctas, int iters) {
    size_t smem = 2 * (size_t)3 * (BM + 2) * C;
    cudaFuncSetAttribute(smem9_async, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int nblocks = (H * W + BM - 1) / BM;
    for (int i = 0; i < iters; ++i)
        smem9_async<<<ctas, threads, smem>>>((const int8_t*)x, (int32_t*)out, H, W, C, BM, nblocks);
}
}
