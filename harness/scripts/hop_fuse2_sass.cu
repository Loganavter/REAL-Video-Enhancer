// Fused two hops of the int8 body: layer k's intermediate stays in shared memory.
//
// Tile and shared-memory budget (C = 64, one byte per code):
//   full-width band of R output rows: (R+2)*(W+2)*C = (R+2)*1922*64 B.
//     Even R = 0 costs 2*1922*64 = 245,760 B, over the 100*1024 = 102,400 B Ada limit;
//     solving (R+2)*1922*64 <= 102400 gives R <= -0.17, so NO full-width row band fits.
//   chosen 2-D tile: TILE_W = 128 output columns, ROWS = 8 output rows, 1-px halo on BOTH axes.
//     layer-k codes kept: (ROWS+2)*(TILE_W+2)*C = 10*130*64 = 83,200 B <= 102,400 B
//     (19,200 B headroom; 83,200 > 48 KB, so the launcher must opt in with
//      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 83,200 before launching).
//   grid for a 1920x1080 frame: (1920/128, 1080/8) = (15, 135) = 2,025 CTAs, ONE launch
//     instead of two launches of 16,875 CTAs each in the shipped pair. W and rows must be
//     exact multiples of TILE_W and ROWS; partial tiles are deliberately not handled.
//
// Net arithmetic BEFORE any GPU run (the halo tax against the store this removes):
//   1300 layer-k pixels for 1024 outputs = +276 / 1024 = +26.95% on layer k = +13.48% on the pair.
//   At the shipped 1.551 ms/hop (int8-hop-roof.txt) the pair is 3.102 ms and the extra layer-k
//   work is 0.276 * 1.551 = 0.428 ms. The intermediate store removed is 0.485 ms/hop.
//   Net = 0.485 - 0.428 = 0.057 ms per pair, x8 pairs/frame = ~0.46 ms of a 25.7 ms body (~1.8%).
//   That is inside the instrument's spread: at THIS tile the fusion barely pays. Shapes with a
//   lower tax do not rescue it: 64x16 needs 18*66*64 = 76,032 B (rows must be a multiple of 16,
//   1080 is not) and 32x45 needs 47*34*64 = 102,272 B (+11% layer k), but both still face the
//   unmeasured cost of this probe's dp4a arithmetic replacing the shipped tl.dot. The GPU run
//   is therefore a falsifier of "fusion pays", not a presumed win.
//
// Halo layout: local row lr = 0..ROWS+1 and col lc = 0..TILE_W+1 hold layer-k codes at
// global PADDED coordinates (band_row + lr, tile_col + lc). Layer k+1 at output (r, c)
// reads local rows r..r+2 and cols c..c+2. The border codes are real convolutions where
// the neighbour band/tile exists, and ZERO at the frame's top/left/bottom/right border -
// exactly what the shipped zero-halo buffer holds there.
//
// Both entry points call the SAME templated body: FUSED=true writes layer k to smem;
// FUSED=false writes it to a pre-zeroed padded global buffer ("two passes through global
// memory"), so the code comparison isolates data movement, not two arithmetic implementations.
// The arithmetic is dp4a in int32 (tap 0..8, then 64 output lanes, then 4 x int4 vectors),
// and the epilogue is the byte-order epilogue of hop_padded_kernel/body_prologue_kernel:
//   v = acc*w_scale + bias -> where(v>=0, v, v*slope) -> q = floor(v/out_scale + 0.5)
//   -> clamp +-127 -> (q*m_next + (1<<(shift-1))) >> shift -> clamp.
// No `main`: this is a cubin driven by hop_fuse2_launch.py, compiled for sm_89.
#include <cstdint>
#include <cuda_runtime.h>

#define C 64
#define TILE_W 128
#define ROWS 8
#define HALO 1
#define VEC (C / 16)                                  // four int8 codes per int4
#define SMEM_BYTES ((ROWS + 2 * HALO) * (TILE_W + 2 * HALO) * C)

// Five epilogue pointers in the SAME order as hop_padded_kernel's signature in int8_kernels.py
// (w_scale, bias, slope, out_scale, m_next), followed by shift.
__device__ __forceinline__ int8_t fuse2_epilogue(int32_t acc, int lane,
                                                const float* __restrict__ w_scale,
                                                const float* __restrict__ bias,
                                                const float* __restrict__ slope,
                                                const float* __restrict__ out_scale,
                                                const int32_t* __restrict__ m_next,
                                                int32_t shift) {
    // No FMA contraction and IEEE division: the Triton epilogue is a separate mul, add and div.
    float v = __fadd_rn(__fmul_rn((float)acc, w_scale[lane]), bias[lane]);
    float sl = slope[lane];
    v = (v >= 0.0f) ? v : __fmul_rn(v, sl);
    float qf = __floorf(__fadd_rn(__fdiv_rn(v, out_scale[lane]), 0.5f));
    qf = fminf(fmaxf(qf, -127.0f), 127.0f);
    int32_t q = (int32_t)qf;
    q = ((q * m_next[lane]) + (1 << (shift - 1))) >> shift;
    q = min(max(q, -127), 127);
    return (int8_t)q;
}

// One 64-channel 3x3 dot for a padded pixel (row, col) of a buffer with (buf_W + 2) columns.
// Weight layout is w[tap*C*C + lane_out*C + lane_in] (int8_kernels.py:52-58).
__device__ __forceinline__ void fuse2_conv3x3(int32_t* acc, const int8_t* __restrict__ x,
                                             const int8_t* __restrict__ w, int row, int col,
                                             int buf_W) {
    const int4* wp = reinterpret_cast<const int4*>(w);
#pragma unroll
    for (int lane = 0; lane < C; ++lane) acc[lane] = 0;
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3 - 1, dx = tap % 3 - 1;
        const int4* rp = reinterpret_cast<const int4*>(
            x + ((size_t)(row + dy) * (buf_W + 2) + (col + dx)) * C);
        int4 a[VEC];
#pragma unroll
        for (int v = 0; v < VEC; ++v) a[v] = rp[v];
#pragma unroll
        for (int lane = 0; lane < C; ++lane) {
            const int4* wr = wp + tap * (C * C / 16) + lane * VEC;
            int32_t sum = 0;
#pragma unroll
            for (int v = 0; v < VEC; ++v) {
                int4 b = wr[v];
                sum += __dp4a(a[v].x, b.x, 0) + __dp4a(a[v].y, b.y, 0)
                     + __dp4a(a[v].z, b.z, 0) + __dp4a(a[v].w, b.w, 0);
            }
            acc[lane] += sum;
        }
    }
}

__device__ __forceinline__ int4* fuse2_smem_vec(int8_t* mid, int stride, int row, int col) {
    return reinterpret_cast<int4*>(mid + (size_t)row * stride + col * C);
}

// Shared body of both entry points. `mid` is smem when FUSED, otherwise the pre-zeroed
// padded global band; mid_stride is (TILE_W+2)*C or (W+2)*C respectively.
template <bool FUSED>
__device__ __forceinline__ void fuse2_pair(
    const int8_t* __restrict__ src, int8_t* __restrict__ mid, int mid_stride,
    const int8_t* __restrict__ w0, const int8_t* __restrict__ w1,
    const float* __restrict__ vec0, const float* __restrict__ bias0,
    const float* __restrict__ slope0, const float* __restrict__ os0,
    const int32_t* __restrict__ mn0,
    const float* __restrict__ vec1, const float* __restrict__ bias1,
    const float* __restrict__ slope1, const float* __restrict__ os1,
    const int32_t* __restrict__ mn1,
    int32_t shift, int rows, int W, int8_t* __restrict__ out) {
    const int band_row = blockIdx.y * ROWS;
    const int tile_col = blockIdx.x * TILE_W;
    int32_t acc[C];

    // Layer k: (ROWS+2)*(TILE_W+2) codes, including the real halo rows/columns.
    for (int e = threadIdx.x; e < (ROWS + 2) * (TILE_W + 2); e += blockDim.x) {
        int lr = e / (TILE_W + 2), lc = e % (TILE_W + 2);
        bool zero = (band_row == 0 && lr == 0)
                 || (band_row + ROWS == rows && lr == ROWS + 1)
                 || (tile_col == 0 && lc == 0)
                 || (tile_col + TILE_W == W && lc == TILE_W + 1);
        int4* dst = fuse2_smem_vec(mid, mid_stride, lr, lc);
        if (zero) {
            // The shipped buffer's border is zero and is never written by its hop 0.
            // Only the smem arm may write it: two global CTAs would race on a shared halo column.
            if (FUSED) {
                int4 z = make_int4(0, 0, 0, 0);
#pragma unroll
                for (int v = 0; v < VEC; ++v) dst[v] = z;
            }
            continue;
        }
        fuse2_conv3x3(acc, src, w0, band_row + lr, tile_col + lc, W);
        __align__(16) int8_t codes[C];
#pragma unroll
        for (int lane = 0; lane < C; ++lane)
            codes[lane] = fuse2_epilogue(acc[lane], lane, vec0, bias0, slope0, os0, mn0, shift);
        const int4* c4 = reinterpret_cast<const int4*>(codes);
#pragma unroll
        for (int v = 0; v < VEC; ++v) dst[v] = c4[v];
    }
    if (FUSED) __syncthreads();   // layer k+1 reads another thread's halo codes

    // Layer k+1: only the ROWS*TILE_W interior pixels, all their inputs now in `mid`.
    const int mid_W = mid_stride / C - 2;
    for (int p = threadIdx.x; p < ROWS * TILE_W; p += blockDim.x) {
        int r = p / TILE_W, c = p % TILE_W;
        // Layer k+1's output lands at padded row (band_row+r+1); its 3x3 centre in the
        // padded intermediate is that same row, i.e. local row r+1 (reads r..r+2).
        fuse2_conv3x3(acc, mid, w1, r + 1, c + 1, mid_W);
        __align__(16) int8_t codes[C];
#pragma unroll
        for (int lane = 0; lane < C; ++lane)
            codes[lane] = fuse2_epilogue(acc[lane], lane, vec1, bias1, slope1, os1, mn1, shift);
        const int4* c4 = reinterpret_cast<const int4*>(codes);
        int4* dst = reinterpret_cast<int4*>(
            out + ((size_t)(band_row + r + 1) * (W + 2) + (tile_col + c + 1)) * C);
#pragma unroll
        for (int v = 0; v < VEC; ++v) dst[v] = c4[v];
    }
}

extern "C" __global__ void fuse2_band(
    const int8_t* __restrict__ src, int8_t* __restrict__ out,
    const int8_t* __restrict__ w0, const int8_t* __restrict__ w1,
    const float* __restrict__ vec0, const float* __restrict__ bias0,
    const float* __restrict__ slope0, const float* __restrict__ os0,
    const int32_t* __restrict__ mn0,
    const float* __restrict__ vec1, const float* __restrict__ bias1,
    const float* __restrict__ slope1, const float* __restrict__ os1,
    const int32_t* __restrict__ mn1,
    int32_t shift, int rows, int W) {
    extern __shared__ int8_t mid[];
    fuse2_pair<true>(src, mid, (TILE_W + 2 * HALO) * C,
                     w0, w1, vec0, bias0, slope0, os0, mn0, vec1, bias1, slope1, os1, mn1,
                     shift, rows, W, out);
}

extern "C" __global__ void hop_pair_shipped(
    const int8_t* __restrict__ src, int8_t* __restrict__ mid, int8_t* __restrict__ out,
    const int8_t* __restrict__ w0, const int8_t* __restrict__ w1,
    const float* __restrict__ vec0, const float* __restrict__ bias0,
    const float* __restrict__ slope0, const float* __restrict__ os0,
    const int32_t* __restrict__ mn0,
    const float* __restrict__ vec1, const float* __restrict__ bias1,
    const float* __restrict__ slope1, const float* __restrict__ os1,
    const int32_t* __restrict__ mn1,
    int32_t shift, int rows, int W) {
    int8_t* band = mid + ((size_t)(blockIdx.y * ROWS) * (W + 2) + blockIdx.x * TILE_W) * C;
    fuse2_pair<false>(src, band, (W + 2) * C,
                      w0, w1, vec0, bias0, slope0, os0, mn0, vec1, bias1, slope1, os1, mn1,
                      shift, rows, W, out);
}
