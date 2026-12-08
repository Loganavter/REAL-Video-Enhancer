// Does the hardware compress the hop's codes on the way to DRAM? Allocate the same buffer two ways and time it.
//
// Why this exists: the intermediate is 1.5-3.4 bits/byte of entropy (int8-hop-activation-entropy.txt) and a software
// decode cannot pay for itself (a pass costs 0.75-1.24 ms against the 0.485 ms store it replaces). CUDA has a third
// option the measurement did not consider: CU_MEM_ALLOCATION_COMP_GENERIC, "inline compression", where the memory system
// compresses and decompresses transparently between DRAM and the SMs - no kernel change, no decode cost. This card
// reports CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 1, so the question is whether the driver grants it and
// whether it moves bandwidth on THIS data.
//
// Build: nvcc -O3 -arch=sm_89 -lcuda -o comp_bench comp_bench.cu
// Run:   ./comp_bench /var/tmp/opencode/entropy/codes.raw
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { CUresult _r = (x); if (_r) { printf("CUDA driver error %d at line %d\n", (int)_r, __LINE__); exit(2); } } while (0)
#define RK(x) do { cudaError_t _r = (x); if (_r) { printf("CUDA error %s at line %d\n", cudaGetErrorString(_r), __LINE__); exit(2); } } while (0)

__global__ void write_only(int8_t* __restrict__ dst, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0;
}
__global__ void read_only(const int8_t* __restrict__ src, int* __restrict__ sink, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    int v = 0;
    if (i < n) v = src[i];
    if (v == 128) atomicAdd(sink, 1);      // never true for int8, keeps the load alive
}
__global__ void copy_kernel(const int8_t* __restrict__ src, int8_t* __restrict__ dst, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

struct Buf { int8_t* ptr; size_t bytes; bool compressible_granted; const char* name; };

static float timeit(void (*launch)(void*), void* arg, int iters) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    launch(arg);
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) launch(arg);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}

int main(int argc, char** argv) {
    const char* raw = argc > 1 ? argv[1] : "/var/tmp/opencode/entropy/codes.raw";
    FILE* f = fopen(raw, "rb");
    if (!f) { printf("cannot open %s\n", raw); return 2; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<int8_t> host(n);
    if (fread(host.data(), 1, n, f) != (size_t)n) { printf("short read\n"); return 2; }
    fclose(f);
    printf("data: %ld bytes from %s\n", n, raw);
    size_t bytes = (size_t)n;

    cuInit(0);
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    int supported = 0;
    CK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev));
    printf("generic compression supported: %d\n", supported);

    // ---- plain allocation
    int8_t *plain, *plain_dst;
    RK(cudaMalloc(&plain, bytes));
    RK(cudaMalloc(&plain_dst, bytes));
    RK(cudaMemcpy(plain, host.data(), bytes, cudaMemcpyHostToDevice));

    // ---- compressible allocation through the driver's VMM
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
    size_t gran = 0;
    CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t asize = (bytes + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle handle;
    CK(cuMemCreate(&handle, asize, &prop, 0));
    CUmemAllocationProp got = {};
    CK(cuMemGetAllocationPropertiesFromHandle(&got, handle));
    int granted = (int)got.allocFlags.compressionType;
    CUdeviceptr cptr, cdst;
    CK(cuMemAddressReserve(&cptr, asize, 0, 0, 0));
    CK(cuMemMap(cptr, asize, 0, handle, 0));
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CK(cuMemSetAccess(cptr, asize, &acc, 1));
    CK(cuMemAddressReserve(&cdst, asize, 0, 0, 0));
    CUmemGenericAllocationHandle h2;
    CK(cuMemCreate(&h2, asize, &prop, 0));
    CK(cuMemMap(cdst, asize, 0, h2, 0));
    CK(cuMemSetAccess(cdst, asize, &acc, 1));
    RK(cudaMemcpy((void*)cptr, host.data(), bytes, cudaMemcpyHostToDevice));
    printf("compressible allocation: granted=%d (0 = NONE, 1 = GENERIC), granularity %zu, size %zu\n", granted, gran, asize);

    // ---- verify the copy landed
    std::vector<int8_t> back(n);
    RK(cudaMemcpy(back.data(), (void*)cptr, bytes, cudaMemcpyDeviceToHost));
    bool same = memcmp(back.data(), host.data(), bytes) == 0;
    printf("compressible buffer round-trip identical: %s\n", same ? "yes" : "NO");

    int iters = 20;
    int* sink; RK(cudaMalloc(&sink, sizeof(int)));
    int threads = 256; size_t blocks = (bytes + threads - 1) / threads;

    struct Args { int8_t* a; int8_t* b; int* s; size_t n; size_t blocks; int threads; };
    Args pa{plain, plain_dst, sink, bytes, blocks, threads};
    Args ca{(int8_t*)cptr, (int8_t*)cdst, sink, bytes, blocks, threads};

    auto run_write = [](void* p) { Args* a = (Args*)p; write_only<<<(unsigned)a->blocks, a->threads>>>(a->b, a->n); };
    auto run_read = [](void* p) { Args* a = (Args*)p; read_only<<<(unsigned)a->blocks, a->threads>>>(a->a, a->s, a->n); };
    auto run_copy = [](void* p) { Args* a = (Args*)p; copy_kernel<<<(unsigned)a->blocks, a->threads>>>(a->a, a->b, a->n); };

    const char* names[3] = {"write (zeros)", "read", "copy (read+write)"};
    void (*fns[3])(void*) = {run_write, run_read, run_copy};
    printf("\n%-18s %10s %10s %10s\n", "arm", "plain GB/s", "comp GB/s", "ratio");
    for (int k = 0; k < 3; ++k) {
        float mp = timeit(fns[k], &pa, iters);
        float mc = timeit(fns[k], &ca, iters);
        double bp = (k == 2 ? 2.0 : 1.0) * bytes / (mp / 1000.0) / 1e9;
        double bc = (k == 2 ? 2.0 : 1.0) * bytes / (mc / 1000.0) / 1e9;
        printf("%-18s %10.1f %10.1f %9.3fx\n", names[k], bp, bc, bc / bp);
    }
    printf("\nnote: zeros are the best case for compression; real codes carry 1.5-3.4 bits/byte, so the copy/read rows on the\n"
           "real data are the honest ones and the write row is an upper bound.\n");
    return 0;
}
