#include "gpu_m2d/probe_statistics.hpp"
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    std::vector<std::uint16_t> latency(1031);
    for (std::size_t u = 0; u < latency.size(); ++u) latency[u] = (109 * u + 17) % 1000;
    for (std::uint64_t stride : {1u, 2u, 3u, 16u, 64u, 256u}) {
        for (std::uint64_t phase = 0; phase < stride; ++phase) {
            for (std::uint64_t begin : {0u, 1u, 7u, 33u, 99u}) {
                for (std::uint64_t size : {0u, 1u, 2u, 5u, 63u, 127u, 901u}) {
                    std::uint64_t count = 0, hits = 0;
                    for (auto u = begin; u < begin + size; ++u) {
                        if (u % stride == phase) { ++count; hits += latency[u] < 440; }
                    }
                    const auto actual = gpu_m2d::observed_interval(begin, size, stride, phase);
                    if (actual.count != count || gpu_m2d::observed_hits(latency.data(), begin,
                            size, stride, phase, 440) != hits) return 1;
                    if (count && actual.first % stride != phase) return 2;
                }
            }
        }
    }
    for (int kind = 0; kind < 3; ++kind) {
        bool rejected = false;
        try {
            if (kind == 0) (void)gpu_m2d::observed_interval(0, 1, 0, 0);
            if (kind == 1) (void)gpu_m2d::observed_interval(0, 1, 2, 2);
            if (kind == 2) (void)gpu_m2d::observed_interval(std::numeric_limits<std::uint64_t>::max(), 1, 1, 0);
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) return 3;
    }
    std::cout << "GPU_M2D_PROBE_STATISTICS_TEST_PASS\n";
}
