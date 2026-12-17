// Same-SM latency controls. All test addresses are private scratch buffers.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int samples = 2048;
constexpr int record_bytes = 512;

struct Timing {
    uint32_t sm, first_ca, second_ca, warm_cg;
};

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__device__ __forceinline__ uint64_t clock_ticks() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) :: "memory");
    return value;
}

template<bool bypass_l1>
__device__ __forceinline__ uint32_t measure(const void* address, volatile uint32_t* sink) {
    uint32_t data;
    const auto start = clock_ticks();
    if constexpr (bypass_l1) {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(data) : "l"(address) : "memory");
    } else {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(data) : "l"(address) : "memory");
    }
    *sink = data;
    return clock_ticks() - start;
}

__global__ void probe(const unsigned char* bytes, Timing* out, int offset) {
    __shared__ volatile uint32_t sink;
    const auto* address = bytes + record_bytes * blockIdx.x + offset;
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    measure<true>(address, &sink);  // Populate L2 without filling L1.
    const auto first = measure<false>(address, &sink);
    const auto second = measure<false>(address, &sink);
    const auto bypass = measure<true>(address, &sink);
    out[blockIdx.x] = {sm, first, second, bypass};
}

uint32_t quantile(const std::vector<uint32_t>& values, unsigned percent) {
    return values[(values.size() - 1) * percent / 100];
}

}  // namespace

int main() try {
    int count;
    cuda_check(cudaGetDeviceCount(&count));
    if (count != 1) throw std::runtime_error("mask to physical GPU 0 before running");
    cudaDeviceProp props{};
    cuda_check(cudaGetDeviceProperties(&props, 0));
    if (props.major != 8 || props.minor != 9) throw std::runtime_error("expected the Ada device");
    unsigned char* scratch;
    Timing* output;
    cuda_check(cudaMalloc(&scratch, record_bytes * samples));
    cuda_check(cudaMalloc(&output, sizeof(Timing) * samples));
    cuda_check(cudaMemset(scratch, 0x3c, record_bytes * samples));
    std::vector<Timing> observed(samples);
    std::array<std::vector<uint32_t>, 3> all;
    std::vector<uint32_t> sm_ids;
    for (int offset : {64, 192, 320, 448}) {
        probe<<<samples, 1>>>(scratch, output, offset);
        cuda_check(cudaGetLastError());
        cuda_check(cudaMemcpy(observed.data(), output, observed.size() * sizeof(Timing),
                              cudaMemcpyDeviceToHost));
        for (const auto& row : observed) {
            all[0].push_back(row.first_ca);
            all[1].push_back(row.second_ca);
            all[2].push_back(row.warm_cg);
            sm_ids.push_back(row.sm);
        }
    }
    cuda_check(cudaFree(output));
    cuda_check(cudaFree(scratch));
    std::sort(sm_ids.begin(), sm_ids.end());
    std::cout << "M2D_L1_CALIBRATION samples=" << sm_ids.size()
              << " sms=" << std::distance(sm_ids.begin(), std::unique(sm_ids.begin(), sm_ids.end()))
              << " units=sm_cycles\n";
    const char* names[] = {"first_ca_l2_warm", "repeated_ca", "warm_cg"};
    for (unsigned i = 0; i < all.size(); ++i) {
        auto& data = all[i];
        std::sort(data.begin(), data.end());
        std::cout << names[i] << " p05=" << quantile(data, 5)
                  << " median=" << quantile(data, 50)
                  << " p95=" << quantile(data, 95) << '\n';
    }
    if (quantile(all[1], 95) >= quantile(all[2], 5))
        throw std::runtime_error("same-SM L1 latency did not separate from L2");
    std::cout << "M2D_L1_LATENCY_SEPARATION_VERIFIED\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
