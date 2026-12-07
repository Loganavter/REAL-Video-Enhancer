// Does this card charge shared-memory traffic to the same pipe as global traffic?
//
// The hop's reuse lane turned on exactly this question: moving 9 gathers per output from `ld.global` into `ld.shared`
// did not free the L1/TEX pipe (89.33 / 84.38 / 79.70% at compute 2.1-2.4%, `int8-hop-mma-tile.txt`). Inferring the
// unit from one in-kernel A/B is one step short of proof, so this stand measures it directly: the same number of
// 4-byte loads, one kernel reading them from global memory, the other from shared memory, both saturating one SM's
// pipe, profiled with the same section.
//
// Build and run (no Python, no model, no weights):
//   /opt/cuda/bin/nvcc -arch=sm_89 -O3 -Xptxas -O3 -o /tmp/opencode/lds_vs_ldg lds_vs_ldg.cu
//   ~/.local/nsight/2026.4.0/ncu --section SpeedOfLight --section MemoryWorkloadAnalysis \
//       /tmp/opencode/lds_vs_ldg --grid 64 --it 16
//
// MEASURED VERDICT 2026-12-07: this stand does NOT discriminate, and it is kept with that label so nobody rebuilds
// it hoping for a different answer. Two arms, 16-byte loads, no address arithmetic in the loop: ldg reads L1/TEX
// 25.0-25.2% and lds 28.5-30.5%, with DRAM at 57-62% in BOTH - i.e. neither arm ever made the L1 pipe the limiter,
// so the difference between them says nothing about whether they share it. Raw: harness/docs/wsp/verified/logs/
// mem-pipe/stand-run.log. The evidence for the shared pipe stays where it already is: the mma tile's two arms differ
// ONLY in the band's shared-memory bank mapping and the L1/TEX metric moves 4.95 points (int8-hop-mma-tile.txt).
//
// Fairness rules this file obeys, because a stand that is wrong manufactures the answer:
//   * both kernels issue the same COUNT of 4-byte loads per thread and the same grid/block;
//   * the shared kernel stages its block's tile ONCE (that staging is global traffic and is reported separately by
//     ncu, not hidden), then reads it `--it` times - so its per-load cost is pure LDS;
//   * the accumulator is written out under a condition the compiler cannot fold, so nothing is dead-code eliminated;
//   * no `__syncthreads` inside the timed loop except the one after staging.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define WORDS_PER_BLOCK (12 * 1024)          /* 48 KiB of int per block: inside the 48 KiB static limit */

__global__ void ldg_kernel(const int* __restrict__ src, int* __restrict__ out, int words, int it) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int base = blockIdx.x * WORDS_PER_BLOCK;
    const int4* v = (const int4*)(src + base);
    const int nvec = WORDS_PER_BLOCK / 4;
    int acc = 0;
    for (int r = 0; r < it; ++r) {
        for (int i = tid; i < nvec; i += stride) {
            int4 q = __ldg(&v[i]);                 /* one 16 B request per thread: bytes, not ALU */
            acc += q.x + q.y + q.z + q.w;
        }
    }
    if (acc == 0x7fffffff) out[0] = acc;      /* unprovable, keeps the loop alive */
}

__global__ void lds_kernel(const int* __restrict__ src, int* __restrict__ out, int words, int it) {
    __shared__ int sm[WORDS_PER_BLOCK];
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int base = blockIdx.x * WORDS_PER_BLOCK;
    const int4* v = (const int4*)(src + base);
    const int nvec = WORDS_PER_BLOCK / 4;
    int4* sv = (int4*)sm;
    for (int i = tid; i < nvec; i += stride) {                /* staged once: global traffic, reported by ncu */
        sv[i] = __ldg(&v[i]);
    }
    __syncthreads();
    int acc = 0;
    for (int r = 0; r < it; ++r) {
        for (int i = tid; i < nvec; i += stride) {
            int4 q = sv[i];                                    /* one 16 B LDS: same count as the ldg arm */
            acc += q.x + q.y + q.z + q.w;
        }
    }
    if (acc == 0x7fffffff) out[0] = acc;
}

int main(int argc, char** argv) {
    int grid = 64, it = 16, threads = 256;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--grid") && i + 1 < argc) grid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--it") && i + 1 < argc) it = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    }
    const int words = grid * WORDS_PER_BLOCK;
    size_t bytes = (size_t)words * sizeof(int);
    int *src = nullptr, *out = nullptr;
    cudaMalloc(&src, bytes);
    cudaMalloc(&out, sizeof(int));
    cudaMemset(src, 0x5a, bytes);
    printf("# grid=%d threads=%d it=%d | %zu bytes read per pass, %d passes each arm\n",
           grid, threads, it, (size_t)WORDS_PER_BLOCK * 4, it);
    /* warm both, then time each once; ncu replays the kernels themselves */
    ldg_kernel<<<grid, threads>>>(src, out, words, it);
    lds_kernel<<<grid, threads>>>(src, out, words, it);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 2; }

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float ms = 0.f;
    cudaEventRecord(a); ldg_kernel<<<grid, threads>>>(src, out, words, it); cudaEventRecord(b);
    cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    double ldg_gbs = (double)WORDS_PER_BLOCK * 4 * grid * it / (ms * 1e6);
    printf("ldg: %.3f ms  %.1f GB/s (L1-side bytes)\n", ms, ldg_gbs);
    cudaEventRecord(a); lds_kernel<<<grid, threads>>>(src, out, words, it); cudaEventRecord(b);
    cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    double lds_gbs = (double)WORDS_PER_BLOCK * 4 * grid * it / (ms * 1e6);
    printf("lds: %.3f ms  %.1f GB/s (smem bytes, staging excluded)\n", ms, lds_gbs);
    printf("# ratio lds/ldg throughput = %.2fx - if the two share one pipe this stays near 1\n", lds_gbs / ldg_gbs);
    cudaFree(src); cudaFree(out);
    return 0;
}
