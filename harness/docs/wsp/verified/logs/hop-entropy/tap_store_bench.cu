// The hop's traffic pattern on a compressible allocation: nine int8 gathers + one store per pixel.
//
// `comp_bench.cu` showed that CU_MEM_ALLOCATION_COMP_GENERIC is granted on this card and moves bandwidth (read 1.45x,
// copy 1.23x). This asks the only question that matters for the hop: does the same pattern the kernel uses - nine
// 64-byte gathers per pixel plus one 64-byte store - get faster when the buffers are compressible?
//
// Build: nvcc -O3 -arch=sm_89 -lcuda -o tap_store_bench tap_store_bench.cu
// Run:   ./tap_store_bench [width=1920] [height=1080] [channels=64]
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

#define CK(x) do { CUresult _r = (x); if (_r) { printf("CUDA driver error %d at line %d\n", (int)_r, __LINE__); exit(2); } } while (0)
#define RK(x) do { cudaError_t _r = (x); if (_r) { printf("CUDA error %s at line %d\n", cudaGetErrorString(_r), __LINE__); exit(2); } } while (0)

// one thread per pixel: nine 64-byte reads and one 64-byte write, the hop's memory shape with no MMA
__global__ void taps9(const int8_t* __restrict__ x, int8_t* __restrict__ y, int H, int W, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= H * W) return;
    int h = row / W, w = row % W;
    int32_t acc[64];
    for (int c = 0; c < 64; ++c) acc[c] = 0;
    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3 - 1, dx = tap % 3 - 1;
        int yy = h + dy, xx = w + dx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        const int8_t* p = x + (size_t)(yy * W + xx) * C;
        for (int c = 0; c < 64; ++c) acc[c] += p[c];
    }
    int8_t* q = y + (size_t)row * C;
    for (int c = 0; c < 64; ++c) q[c] = (int8_t)(acc[c] >> 4);
}

struct Args { const int8_t* x; int8_t* y; int H, W, C; size_t blocks; int threads; };

static float timeit(void (*f)(void*), void* a, int iters) {
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    f(a); cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) f(a);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / iters;
}
static void run(void* p) { Args* a = (Args*)p; taps9<<<(unsigned)a->blocks, a->threads>>>(a->x, a->y, a->H, a->W, a->C); }

int main(int argc, char** argv) {
    int H = argc > 2 ? atoi(argv[2]) : 1080, W = argc > 1 ? atoi(argv[1]) : 1920, C = argc > 3 ? atoi(argv[3]) : 64;
    size_t bytes = (size_t)H * W * C;
    printf("pixels %d x %d, %d channels, %zu bytes per buffer\n", W, H, C, bytes);

    cuInit(0);
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    int sup = 0; CK(cuDeviceGetAttribute(&sup, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev));
    printf("generic compression supported: %d\n", sup);

    // plain
    int8_t *px, *py;
    RK(cudaMalloc(&px, bytes)); RK(cudaMalloc(&py, bytes));
    const char* raw = argc > 4 ? argv[4] : nullptr;
    std::vector<int8_t> host;
    if (raw) {                                  // the honest case: the hop's own codes, not a compressible fill
        FILE* f = fopen(raw, "rb");
        if (!f) { printf("cannot open %s\n", raw); return 2; }
        host.resize(bytes);
        if (fread(host.data(), 1, bytes, f) != bytes) { printf("short read\n"); return 2; }
        fclose(f);
        RK(cudaMemcpy(px, host.data(), bytes, cudaMemcpyHostToDevice));
        printf("data: real codes from %s\n", raw);
    } else {
        RK(cudaMemset(px, 0x11, bytes));
        printf("data: 0x11 fill (compressible pattern, the optimistic end)\n");
    }
    // compressible
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
    size_t gran; CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t asize = (bytes + gran - 1) / gran * gran;
    auto alloc = [&](CUdeviceptr* out) {
        CUmemGenericAllocationHandle h; CK(cuMemCreate(&h, asize, &prop, 0));
        CK(cuMemAddressReserve(out, asize, 0, 0, 0));
        CK(cuMemMap(*out, asize, 0, h, 0));
        CUmemAccessDesc acc = {}; acc.location = prop.location; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CK(cuMemSetAccess(*out, asize, &acc, 1));
    };
    CUdeviceptr cx, cy; alloc(&cx); alloc(&cy);
    RK(cudaMemcpy((void*)cx, px, bytes, cudaMemcpyDeviceToDevice));

    int iters = 10, threads = 256;
    size_t blocks = ((size_t)H * W + threads - 1) / threads;
    Args pa{px, py, H, W, C, blocks, threads};
    Args ca{(const int8_t*)cx, (int8_t*)cy, H, W, C, blocks, threads};
    float mp = timeit(run, &pa, iters);
    float mc = timeit(run, &ca, iters);
    printf("\n%-22s %10s %10s\n", "arm", "ms", "vs plain");
    printf("%-22s %10.3f %9.3fx\n", "plain cudaMalloc", mp, 1.0);
    printf("%-22s %10.3f %9.3fx\n", "compressible VMM", mc, mp / mc);
    printf("\nnote: same kernel, same data (0x11 fill - a pattern the hardware can compress). The hop's own codes carry\n"
           "1.5-3.4 bits/byte, so this is the optimistic end; the honest test is the same kernel on real codes.\n");
    return 0;
}
