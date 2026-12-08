// A PyTorch allocator that hands large blocks back as COMPRESSIBLE device memory (CU_MEM_ALLOCATION_COMP_GENERIC).
//
// Why: `int8-hop-activation-entropy.txt` measured inline compression on this card - the memory system compresses and
// decompresses transparently, no kernel change and no decode cost - and it moves DRAM-bound access (read 1.453x on the
// hop's real codes). The hop's own pattern gains 4% because its gathers come from L1/L2, but 4% of the hop is ~1 ms of
// the frame and it costs nothing at runtime: it is an allocation property.
//
// Design: PyTorch's caching allocator wraps this, so malloc is called per BLOCK, not per tensor. Blocks below the
// threshold go through plain cudaMalloc (VMM granularity is 2 MB and every cuMemCreate is a driver round trip, which
// would be ruinous for the many small blocks a torch model makes); blocks at or above it go through
// cuMemCreate + CU_MEM_ALLOCATION_COMP_GENERIC + cuMemAddressReserve/Map. Anything the driver refuses falls back to
// cudaMalloc rather than failing the render.
//
// Build: nvcc -O2 -shared -Xcompiler -fPIC -arch=sm_89 -lcuda -o compressible_alloc.so compressible_alloc.cu
// Use:   torch.cuda.memory.change_current_allocator(
//            torch.cuda.memory.CUDAPluggableAllocator(so, 'my_malloc', 'my_free'))   # before ANY cuda allocation
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// nvcc's include path can resolve an older cuda.h than the one on disk; declare the three VMM calls we need, which the
// driver exports regardless.
extern "C" {
CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size);
CUresult cuMemUnmap(CUdeviceptr ptr, size_t size);
CUresult cuMemRelease(CUmemGenericAllocationHandle handle);
}

namespace {
struct Rec {
    size_t size;
    bool vmm;
    CUmemGenericAllocationHandle handle;
};
std::mutex g_mu;
std::unordered_map<void*, Rec> g_recs;

constexpr size_t kThreshold = 8u << 20;     // 8 MB: below this the VMM granularity dominates
constexpr size_t kGranularity = 2u << 20;

inline size_t round_up(size_t v, size_t g) { return (v + g - 1) / g * g; }
}  // namespace

extern "C" void* my_malloc(size_t size, int device, cudaStream_t /*stream*/) {
    if (size >= kThreshold) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
        size_t gran = kGranularity;
        cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        size_t asize = round_up(size, gran);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, asize, &prop, 0) == CUDA_SUCCESS) {
            CUdeviceptr ptr;
            if (cuMemAddressReserve(&ptr, asize, 0, 0, 0) == CUDA_SUCCESS) {
                if (cuMemMap(ptr, asize, 0, h, 0) == CUDA_SUCCESS) {
                    CUmemAccessDesc acc = {};
                    acc.location = prop.location;
                    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    if (cuMemSetAccess(ptr, asize, &acc, 1) == CUDA_SUCCESS) {
                        std::lock_guard<std::mutex> lock(g_mu);
                        g_recs[(void*)ptr] = Rec{asize, true, h};
                        return (void*)ptr;
                    }
                }
                cuMemAddressFree(ptr, asize);
            }
            cuMemRelease(h);
        }
        // fall through: a refused compression must not fail the render
    }
    void* p = nullptr;
    if (cudaMalloc(&p, size) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lock(g_mu);
    g_recs[p] = Rec{size, false, 0};
    return p;
}

extern "C" void my_free(void* ptr, size_t /*size*/, int /*device*/, cudaStream_t /*stream*/) {
    Rec rec{0, false, 0};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_recs.find(ptr);
        if (it == g_recs.end()) { cudaFree(ptr); return; }
        rec = it->second;
        g_recs.erase(it);
    }
    if (!rec.vmm) { cudaFree(ptr); return; }
    cuMemUnmap((CUdeviceptr)ptr, rec.size);
    cuMemAddressFree((CUdeviceptr)ptr, rec.size);
    cuMemRelease(rec.handle);
}

// reported once at start-up so the log says which path the process actually took
extern "C" int compressible_allocator_probe() {
    int supported = 0;
    cuInit(0);
    CUdevice dev = 0;
    cuDeviceGet(&dev, 0);
    cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev);
    fprintf(stderr, "[compressible-alloc] generic compression supported=%d threshold=%zuB\n", supported, kThreshold);
    return supported;
}
