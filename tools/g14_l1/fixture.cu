// Minimal GPU 0 check of load-value injection and backing-memory isolation.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__global__ void cache_probe(const uint32_t* source, uint32_t* output) {
    uint32_t first, later, bypass;
    // The first load fills the modeled L1. The later load can receive a
    // fault from that replica. The bypass load witnesses the backing data.
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(first) : "l"(source) : "memory");
    __nanosleep(10000);
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(later) : "l"(source) : "memory");
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(bypass) : "l"(source) : "memory");
    output[0] = first;
    output[1] = later;
    output[2] = bypass;
}

__global__ void timed_cache_probe(const uint32_t* source, uint32_t* output) {
    if (threadIdx.x == 0) {
        uint32_t first;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(first) : "l"(source) : "memory");
        output[0] = first;
    }
    __syncthreads();
    if (threadIdx.x == 32) {
        uint32_t later, bypass;
        __nanosleep(20000);
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(later) : "l"(source) : "memory");
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(bypass) : "l"(source) : "memory");
        output[1] = later;
        output[2] = bypass;
    }
}

int main(int argc, char** argv) try {
    const bool timed = argc == 3 && std::string(argv[2]) == "--timed";
    if (argc != 2 && !timed) throw std::runtime_error("usage: m2d_l1_fixture NEW_CAPTURE_FILE [--timed]");
    using Begin = int (*)(int, const char*);
    using End = int (*)(const char*);
    auto begin = reinterpret_cast<Begin>(dlsym(RTLD_DEFAULT, "m2d_l1_begin"));
    auto end = reinterpret_cast<End>(dlsym(RTLD_DEFAULT, "m2d_l1_end"));
    if (!begin || !end) throw std::runtime_error("load the NVBit tool before starting this fixture");
    check(cudaSetDevice(0));
    uint32_t *source = nullptr, *output = nullptr;
    check(cudaMalloc(&source, sizeof(uint32_t)));
    check(cudaMalloc(&output, 3 * sizeof(uint32_t)));
    const uint32_t clean = 0x12345678;
    check(cudaMemcpy(source, &clean, sizeof clean, cudaMemcpyHostToDevice));
    const auto launch = [&] {
        if (timed) timed_cache_probe<<<1, 64>>>(source, output);
        else cache_probe<<<1, 1>>>(source, output);
    };
    // Warm up ordinary kernel launch, then capture the same kernel.
    launch();
    check(cudaDeviceSynchronize());
    if (begin(0, argv[1])) throw std::runtime_error("fixture capture begin failed");
    launch();
    check(cudaDeviceSynchronize());
    if (end(argv[1])) throw std::runtime_error("fixture capture end failed");
    uint32_t reference[3]{};
    check(cudaMemcpy(reference, output, sizeof reference, cudaMemcpyDeviceToHost));
    if (reference[0] != clean || reference[1] != clean || reference[2] != clean)
        throw std::runtime_error("instrumentation is not neutral");
    std::cout << "capture ready, fixture source range "
              << reinterpret_cast<void*>(source) << ":4" << std::endl;

    // The external controller writes a plan for this live capture, then
    // feeds its path and expected use-site XOR mask on stdin.
    std::string plan;
    uint32_t expected = 0;
    if (!(std::cin >> plan >> std::hex >> expected))
        throw std::runtime_error("expected PLAN_PATH EXPECTED_MASK_HEX");
    if (begin(1, plan.c_str())) throw std::runtime_error("fixture replay begin failed");
    launch();
    check(cudaDeviceSynchronize());
    if (end(plan.c_str())) throw std::runtime_error("fixture replay end failed");
    uint32_t observed[3]{}, backing = 0;
    check(cudaMemcpy(observed, output, sizeof observed, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&backing, source, sizeof backing, cudaMemcpyDeviceToHost));
    if (observed[0] != clean || observed[1] != (clean ^ expected) ||
        observed[2] != clean || backing != clean)
        throw std::runtime_error("fault did not stay within the selected modeled L1 read");
    check(cudaFree(output));
    check(cudaFree(source));
    std::cout << "M2D_L1_FIXTURE_PASS" << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
