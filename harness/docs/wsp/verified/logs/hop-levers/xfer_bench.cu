// Lever 5: can the copy engine move the payload faster than the SM path does?
//
// The app's payload path is a conversion kernel on `_copy_stream` (`_convert_payload`), and the profile charges it
// 0.28 ms for 12.44 MB - i.e. 44 GB/s, which is above PCIe Gen4 x16 (~25 GB/s), so either it is not a PCIe transfer or
// the number is doing something else. This measures the two candidates directly: cudaMemcpyAsync device -> pinned host
// (the copy engine) and device -> device, on the same 12,441,600 bytes.
//
// Build: nvcc -O3 -arch=sm_89 -o xfer_bench xfer_bench.cu
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdio>

#define RK(x) do { cudaError_t r_ = (x); if (r_) { printf("CUDA error %s at line %d\n", cudaGetErrorString(r_), __LINE__); return; } } while (0)

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t bytes = 12441600;                 // one 4K yuv420p payload
    void *d1, *d2, *h;
    RK(cudaMalloc(&d1, bytes));
    RK(cudaMalloc(&d2, bytes));
    RK(cudaMallocHost(&h, bytes));                  // pinned, as the pack ring allocates
    RK(cudaMemset(d1, 0x5a, bytes));
    cudaStream_t s; RK(cudaStreamCreate(&s));

    auto timeit = [&](const char* name, int kind) -> void {
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        // warm
        if (kind == 0) RK(cudaMemcpyAsync(h, d1, bytes, cudaMemcpyDeviceToHost, s));
        else           RK(cudaMemcpyAsync(d2, d1, bytes, cudaMemcpyDeviceToDevice, s));
        RK(cudaStreamSynchronize(s));
        cudaEventRecord(a, s);
        for (int i = 0; i < 20; ++i) {
            if (kind == 0) RK(cudaMemcpyAsync(h, d1, bytes, cudaMemcpyDeviceToHost, s));
            else           RK(cudaMemcpyAsync(d2, d1, bytes, cudaMemcpyDeviceToDevice, s));
        }
        cudaEventRecord(b, s);
        RK(cudaEventSynchronize(b));
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        ms /= 20.0f;
        printf("%-34s %8.3f ms   %6.1f GB/s\n", name, ms, bytes / (ms / 1000.0) / 1e9);
        cudaEventDestroy(a); cudaEventDestroy(b);
    };
    printf("payload: %zu bytes (4K yuv420p)\n", bytes);
    timeit("copy engine, D2H to pinned host", 0);
    timeit("copy engine, D2D", 1);
    printf("\nthe app's kernel path is charged 0.28 ms for the same bytes (profile: 'pack copy'), i.e. 44 GB/s.\n");
    return 0;
}
