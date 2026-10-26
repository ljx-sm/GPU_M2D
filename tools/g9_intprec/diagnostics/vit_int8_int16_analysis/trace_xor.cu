#include <cuda_runtime.h>
#include <stdint.h>

__global__ void apply_unique(uint64_t const* addresses, uint8_t const* masks, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *reinterpret_cast<uint8_t*>(addresses[i]) ^= masks[i];
}

extern "C" int trace_xor(uint64_t const* addresses, uint8_t const* masks, int n) {
    if (n > 0) apply_unique<<<(n + 255) / 256, 256>>>(addresses, masks, n);
    return static_cast<int>(cudaDeviceSynchronize());
}
