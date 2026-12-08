// Lever 4: does memory traffic cost SM clock on this card? Run one of two kernels for N seconds and let the shell
// sample `nvidia-smi --query-gpu=clocks.current.sm` while it runs.
//   mem: pure bandwidth (write 133 MB per launch, repeatedly)
//   cmp: pure arithmetic (independent FMAs on registers, minimal memory)
// Build: nvcc -O3 -arch=sm_89 -o clock_probe clock_probe.cu
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>

__global__ void mem_kernel(float4* __restrict__ p, size_t n4) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    float4 v = make_float4(1.f, 2.f, 3.f, 4.f);
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) p[i] = v;
}

__global__ void cmp_kernel(float* __restrict__ out, float a, float b, float c, float d, int iters) {
    float x = threadIdx.x * a + b, y = threadIdx.x * c + d, z = a * b, w = c * d;
    for (int k = 0; k < iters; ++k) {
        x = fmaf(x, a, b); y = fmaf(y, c, d); z = fmaf(z, a, c); w = fmaf(w, b, d);
        x = fmaf(x, y, z); y = fmaf(y, z, w); z = fmaf(z, w, x); w = fmaf(w, x, y);
    }
    if (x == 12345.678f) out[threadIdx.x] = x + y + z + w;      // never true; keeps the chain alive
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "mem";
    int seconds = argc > 2 ? atoi(argv[2]) : 8;
    size_t bytes = (size_t)133 * 1024 * 1024;
    float* buf; cudaMalloc(&buf, bytes);
    float* out; cudaMalloc(&out, 1024 * sizeof(float));
    int blocks = 4096, threads = 256;
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    long launches = 0;
    while (true) {
        if (strcmp(mode, "mem") == 0) mem_kernel<<<blocks, threads>>>((float4*)buf, bytes / 16);
        else                          cmp_kernel<<<blocks, threads>>>(out, 1.0001f, 0.5f, 1.0002f, 0.25f, 20000);
        cudaDeviceSynchronize();
        ++launches;
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
        if (ms > seconds * 1000.0f) break;
    }
    printf("%s: %ld launches in ~%d s\n", mode, launches, seconds);
    return 0;
}
