#ifndef GPU_M2D_PROBE_STATISTICS_HPP
#define GPU_M2D_PROBE_STATISTICS_HPP

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gpu_m2d {

struct ObservedInterval { std::uint64_t first; std::uint64_t count; };

// Exactly [begin, begin + size) intersected with unit % stride == phase.
inline ObservedInterval observed_interval(std::uint64_t begin, std::uint64_t size,
                                          std::uint64_t stride, std::uint64_t phase) {
    if (stride == 0 || phase >= stride || size > std::numeric_limits<std::uint64_t>::max() - begin) {
        throw std::invalid_argument("invalid observed interval");
    }
    const auto residue = begin % stride;
    const auto delta = phase >= residue ? phase - residue : stride - (residue - phase);
    if (delta >= size) return {begin, 0};
    return {begin + delta, 1 + (size - 1 - delta) / stride};
}

inline std::uint64_t observed_hits(const std::uint16_t* latency,
    std::uint64_t begin, std::uint64_t size, std::uint64_t stride,
    std::uint64_t phase, std::uint32_t threshold) {
    const auto selected = observed_interval(begin, size, stride, phase);
    std::uint64_t hits = 0;
    auto unit = selected.first;
    for (std::uint64_t k = 0; k < selected.count; ++k, unit += stride) {
        hits += latency[unit] < threshold ? 1 : 0;
    }
    return hits;
}

}  // namespace gpu_m2d
#endif
