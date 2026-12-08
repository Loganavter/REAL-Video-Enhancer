// L2 persistence window control for the hop probe: one window per stream, plus the persisting reserve.
#include <cuda_runtime.h>
#include <cstdio>

extern "C" int l2_set_limit(size_t bytes) {
    return (int)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
}
extern "C" int l2_max_persist(void) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); return (int)p.persistingL2CacheMaxSize;
}
extern "C" int l2_max_window(void) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); return (int)p.accessPolicyMaxWindowSize;
}
extern "C" int l2_set_window(void* ptr, size_t bytes, float hit_ratio) {
    cudaStreamAttrValue a = {};
    a.accessPolicyWindow.base_ptr = ptr;
    a.accessPolicyWindow.num_bytes = bytes;
    a.accessPolicyWindow.hitRatio = hit_ratio;
    a.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaError_t e = cudaStreamSetAttribute(cudaStreamPerThread, cudaStreamAttributeAccessPolicyWindow, &a);
    if (e != cudaSuccess) printf("[l2] set_window failed: %s\n", cudaGetErrorString(e));
    return (int)e;
}
extern "C" int l2_clear_window(void) {
    cudaStreamAttrValue a = {};
    a.accessPolicyWindow.base_ptr = nullptr;
    a.accessPolicyWindow.num_bytes = 0;
    a.accessPolicyWindow.hitRatio = 0.f;
    a.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    a.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaStreamSetAttribute(cudaStreamPerThread, cudaStreamAttributeAccessPolicyWindow, &a);
    return (int)cudaCtxResetPersistingL2Cache();
}
