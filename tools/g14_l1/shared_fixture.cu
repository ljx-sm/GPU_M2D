// Exercise CTA-local addresses, async writes, and a shared-data upset.
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>

namespace {
constexpr unsigned lanes = 32, blocks = 2;

__global__ void shared_fixture(const uint32_t* input, uint32_t* output, bool flip) {
    extern __shared__ __align__(16) uint32_t scratch[];
    const unsigned lane = threadIdx.x;
    const unsigned offset = 4 * lane;
    const auto local = static_cast<unsigned>(__cvta_generic_to_shared(scratch + offset));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n\t"
                 "cp.async.commit_group;\n\t"
                 "cp.async.wait_group 0;\n\t"
                 :: "r"(local), "l"(input + offset) : "memory");
    __syncthreads();
    uint32_t early, late, rewritten;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(early) : "r"(local) : "memory");
    __syncthreads();
    if (flip && blockIdx.x == 0 && lane == 0) {
        auto* word = reinterpret_cast<volatile uint32_t*>(scratch);
        *word = *word ^ 0x20u;
    }
    __syncthreads();
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(late) : "r"(local) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(local), "r"(early) : "memory");
    __syncthreads();
    const auto neighbor = static_cast<unsigned>(__cvta_generic_to_shared(scratch + 4*((lane+1)%lanes)));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rewritten) : "r"(neighbor) : "memory");
    const unsigned index = 3 * (blockIdx.x * lanes + lane);
    output[index] = early;
    output[index+1] = late;
    output[index+2] = rewritten;
}

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || (std::strcmp(argv[1], "trace") && std::strcmp(argv[1], "flip")) ||
            (!std::strcmp(argv[1], "trace") && argc != 3)) return 2;
        const bool trace = std::strcmp(argv[1], "trace") == 0;
        std::array<uint32_t, 4 * lanes> input{};
        std::array<uint32_t, 3 * blocks * lanes> output{};
        for (unsigned n = 0; n < input.size(); ++n) input[n] = 0xdead0000u + n;
        uint32_t *src = nullptr, *dst = nullptr;
        check(cudaMalloc(&src, sizeof(input)));
        check(cudaMalloc(&dst, sizeof(output)));
        check(cudaMemcpy(src, input.data(), sizeof(input), cudaMemcpyHostToDevice));
        auto begin = reinterpret_cast<int (*)(int, const char*)>(dlsym(RTLD_DEFAULT, "m2d_l1_begin"));
        auto end = reinterpret_cast<int (*)(const char*)>(dlsym(RTLD_DEFAULT, "m2d_l1_end"));
        if (trace && (!begin || !end || begin(3, argv[2]))) throw std::runtime_error("cannot begin capture");
        shared_fixture<<<blocks, lanes, sizeof(input)>>>(src, dst, !trace);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (trace && end(argv[2])) throw std::runtime_error("cannot end capture");
        check(cudaMemcpy(output.data(), dst, sizeof(output), cudaMemcpyDeviceToHost));
        std::array<uint32_t, 4 * lanes> readback{};
        check(cudaMemcpy(readback.data(), src, sizeof(readback), cudaMemcpyDeviceToHost));
        if (input != readback) throw std::runtime_error("source global buffer changed");
        for (unsigned n = 0; n < output.size()/3; ++n) {
            const auto word = input[4 * (n % lanes)];
            if (output[3*n] != word || output[3*n+1] != (word ^ ((!trace && n == 0) ? 0x20u : 0u)) ||
                output[3*n+2] != input[4 * ((n+1) % lanes)])
                throw std::runtime_error("unexpected shared read result");
        }
        check(cudaFree(dst));
        check(cudaFree(src));
        std::puts(trace ? "SHARED_TRACE_NEUTRAL" : "SHARED_XOR_CTA_AND_OVERWRITE_VERIFIED");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
