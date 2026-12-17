// Static CUDA 12.4/sm_89 reference for the cp.async cache-policy encodings.
#include <cuda_runtime.h>
#include <cstdint>

__global__ void compare_async_loads(const uint4* source, uint4* output) {
    __shared__ uint4 tile[2];
    const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::
                 "r"(shared), "l"(source) : "memory");
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;" ::
                 "r"(shared + 16), "l"(source + 1) : "memory");
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    output[0] = tile[0];
    output[1] = tile[1];
}

__global__ void compare_cached_async_widths(const uint4* source, uint4* output) {
    __shared__ uint4 tile[2];
    const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 4;" ::
                 "r"(shared), "l"(source) : "memory");
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 8;" ::
                 "r"(shared + 16), "l"(source + 1) : "memory");
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    output[0].x = tile[0].x;
    output[1].x = tile[1].x;
    output[1].y = tile[1].y;
}

#ifdef G14_CHECK_ASYNC_DELIVERY
#include <cstdio>
#include <cstdlib>

enum Case : int { clean, cached_fault, late_fault, bypass_control, case_count };

__device__ __forceinline__ uint64_t tick() {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
    return now;
}

template<bool cached>
__device__ __forceinline__ void copy_and_wait(uint4* destination, const uint4* source) {
    const auto shared = static_cast<uint32_t>(__cvta_generic_to_shared(destination));
    if constexpr (cached)
        asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;" ::
                     "r"(shared), "l"(source) : "memory");
    else
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::
                     "r"(shared), "l"(source) : "memory");
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}

template<bool cached>
__global__ void check_async_delivery(const uint4* source, uint4* output, Case test) {
    __shared__ uint4 tile[2];
    copy_and_wait<true>(&tile[0], source);
    const auto early = tick() + 1;
    uint64_t issue;
    do {
        issue = tick();
    } while (issue <= early);
    const uint64_t injection = test == late_fault ? issue + 1 : early;
    copy_and_wait<cached>(&tile[1], source);
    // This controlled kernel owns the destination and explicitly waits for
    // completion before its first reader. Apply the emulated source fault
    // only to the copy that was issued after the fault time through L1.
    if (cached && test != clean && issue > injection) tile[1].x ^= 8u;
    output[2 * test] = tile[0];
    output[2 * test + 1] = tile[1];
}

static void cuda_check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

static bool same(uint4 x, uint4 y) {
    return x.x == y.x && x.y == y.y && x.z == y.z && x.w == y.w;
}

int main() {
    const uint4 original{0x12345670u, 2u, 3u, 4u};
    uint4 *source = nullptr, *output = nullptr;
    uint4 observed[2 * case_count]{};
    uint4 backing{};
    cuda_check(cudaMalloc(&source, sizeof original));
    cuda_check(cudaMalloc(&output, sizeof observed));
    cuda_check(cudaMemcpy(source, &original, sizeof original, cudaMemcpyHostToDevice));
    check_async_delivery<true><<<1, 1>>>(source, output, clean);
    check_async_delivery<true><<<1, 1>>>(source, output, cached_fault);
    check_async_delivery<true><<<1, 1>>>(source, output, late_fault);
    check_async_delivery<false><<<1, 1>>>(source, output, bypass_control);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpy(observed, output, sizeof observed, cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(&backing, source, sizeof backing, cudaMemcpyDeviceToHost));
    cuda_check(cudaFree(output));
    cuda_check(cudaFree(source));
    for (int i = 0; i < case_count; ++i) {
        auto expected = original;
        if (i == cached_fault) expected.x ^= 8u;
        if (!same(observed[2 * i], original) || !same(observed[2 * i + 1], expected)) {
            std::fprintf(stderr, "G14 async case %d failed\n", i);
            return 1;
        }
    }
    if (!same(backing, original)) return 1;
    std::puts("M2D_L1_ASYNC_FIXTURE_PASS clean=1 cached_xor=8 late=0 bypass=0 backing=unchanged");
}
#endif
