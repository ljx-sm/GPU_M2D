#include "abi.h"
#include "nvbit_reg_rw.h"

namespace {
__device__ __forceinline__ uint32_t linear_thread() {
    const uint32_t block = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const uint32_t lane = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    return block * (blockDim.x * blockDim.y * blockDim.z) + lane;
}

__device__ __forceinline__ uint32_t sm_id() {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    return sm;
}

__device__ __forceinline__ uint64_t gpu_tick() {
    uint64_t tick;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick) :: "memory");
    return tick;
}

__device__ __forceinline__ uint32_t logical_warp(uint32_t thread) {
    const uint32_t threads = blockDim.x * blockDim.y * blockDim.z;
    return (thread / threads) * ((threads + 31) / 32) + (thread % threads) / 32;
}

__device__ __forceinline__ void schedule_live_mask(const m2d_l1::Access& row,
                                                  m2d_l1::ThreadState& slot,
                                                  const m2d_l1::State* state,
                                                  uint32_t trace_index) {
    const auto& e = state->live;
    if (e.launch != row.launch || e.sm != row.sm || row.kind != m2d_l1::load) return;
    const bool covers_byte = e.address >= row.address && e.address - row.address < row.width;
    const auto sector_mask = ~(uint64_t{state->sector_bytes} - 1);
    if (!covers_byte && (!e.delay_ticks ||
        (row.address & sector_mask) != (e.address & sector_mask))) return;
    slot.pending = m2d_l1::live_mask_pending;
    slot.live_shift = covers_byte ? static_cast<uint32_t>(8 * (e.address - row.address) + e.bit)
                                  : UINT32_MAX;
    slot.live_index = trace_index;
}
}  // namespace

extern "C" __device__ __noinline__ void m2d_shared_capture(
    int predicate, uint64_t address, uint64_t pc, uint32_t width, uint32_t kind,
    uint32_t matrix_address_lanes, uint64_t launch, m2d_l1::State* state) {
    if (!predicate) return;
    const uint32_t local = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    if (kind == m2d_l1::shared_cta_entry && (local & 31)) return;
    if ((local & 31) >= matrix_address_lanes) return;
    if (kind & m2d_l1::generic_address) {
        auto* ptr = reinterpret_cast<const void*>(address);
        if (!__isShared(ptr)) return;
        address = __cvta_generic_to_shared(ptr);
        kind &= ~m2d_l1::generic_address;
    }
    const uint32_t sm = sm_id();
    const auto tick = gpu_tick();
    const auto index = atomicAdd(&state->emitted, 1);
    if (index >= state->capacity || sm >= m2d_l1::sm_count) {
        atomicOr(&state->error, 2);
        return;
    }
    state->capture[index] = {tick, address, pc, sm, static_cast<uint32_t>(launch),
                             linear_thread(), 0, width, kind};
}

extern "C" __device__ __noinline__ void m2d_l1_count_traffic(
    int predicate, uint32_t kind, const volatile uint32_t* launch_slot,
    m2d_l1::TrafficCounts* counters) {
    if (!predicate) return;
    const auto launch = *launch_slot;
    if (!launch) return;
    const uint32_t sm = sm_id();
    if (sm < m2d_l1::sm_count)
        atomicAdd(&counters[launch - 1].lanes[kind][sm], 1ull);
}

extern "C" __device__ __noinline__ void m2d_l1_before(
    int predicate, uint64_t address, uint64_t pc, uint32_t width,
    uint32_t kind, uint64_t launch, m2d_l1::State* state) {
    if (!predicate) return;
    if (kind & m2d_l1::generic_address) {
        if (!__isGlobal(reinterpret_cast<const void*>(address))) return;
        kind &= ~m2d_l1::generic_address;
    }
    const uint32_t thread = linear_thread(), sm = sm_id();
    if (thread >= state->thread_limit || sm >= m2d_l1::sm_count) {
        atomicOr(&state->error, 1);
        return;
    }
    auto& slot = state->threads[thread];
    slot.pending = 0;
    slot.live_index = state->capacity;
    const uint32_t ordinal = slot.ordinal++;
    const auto index = atomicAdd(&state->emitted, 1);
    if (index >= state->capacity) {
        atomicOr(&state->error, 2);
        return;
    }
    const m2d_l1::Access observed = {gpu_tick(), address, pc, sm,
        static_cast<uint32_t>(launch), thread, ordinal, width, kind};
    state->capture[index] = observed;
    slot.live_index = index;
    if (!state->replay) return;

    uint32_t lo = 0, hi = state->plan_count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (m2d_l1::earlier(state->plan[mid].access, observed)) lo = mid + 1;
        else hi = mid;
    }

    if (lo < state->plan_count && m2d_l1::same_access(state->plan[lo].access, observed)) {
        const auto& entry = state->plan[lo];
        const bool has_fault = entry.mask[0] | entry.mask[1] | entry.mask[2] | entry.mask[3];
        if (!has_fault) {
            schedule_live_mask(observed, slot, state, index);
            return;
        }
        if (entry.access.sm == sm) {
            slot.pending = lo + 1;
            return;
        }
    }
    if (!(atomicOr(&state->error, 8) & 8)) {
        state->rejected_index = lo;
        state->rejected = observed;
    }
}

extern "C" __device__ __noinline__ void m2d_l1_after(
    int predicate, uint32_t first_reg, uint32_t words, m2d_l1::State* state) {
    if (!predicate) return;
    const uint32_t thread = linear_thread();
    if (thread >= state->thread_limit) return;
    auto& slot = state->threads[thread];
    if (state->completion_clock && slot.live_index < state->capacity) {
        // The clock follows a volatile scratch write that consumes the load.
        // Use the same observation sequence in capture and timed delivery.
        auto* sink = reinterpret_cast<volatile uint32_t*>(&slot.observed_value);
        *sink = static_cast<uint32_t>(nvbit_read_reg(first_reg));
        state->capture[slot.live_index].tick = gpu_tick();
    }
    if (!state->replay) return;
    if (!slot.pending) return;
    if (slot.pending == m2d_l1::live_mask_pending) {
        slot.pending = 0;
        const auto now = state->completion_clock ? state->capture[slot.live_index].tick : gpu_tick();
        bool timing_applies = false;
        if (state->live.delay_ticks) {
            const auto origin = atomicCAS(reinterpret_cast<unsigned long long*>(&state->live_origin),
                                          0, static_cast<unsigned long long>(now));
            timing_applies = origin && now > origin && now - origin > state->live.delay_ticks;
        }
        const auto shift = slot.live_shift;
        if (shift == UINT32_MAX) return;
        const auto ordinal = atomicAdd(&state->live_seen, 1);
        if (ordinal >= m2d_l1::max_live_reads || shift >= 32 * words) {
            atomicOr(&state->error, 16);
            return;
        }
        auto& read = state->live_readers[ordinal];
        read = {state->capture[slot.live_index], logical_warp(thread), 0, 0};
        read.access.tick = now;
        const bool deliver = state->live.delay_ticks ? timing_applies : ordinal >= state->live.after_reads;
        if (deliver) {
            const auto reg = first_reg + shift / 32;
            const auto old = static_cast<uint32_t>(nvbit_read_reg(reg));
            nvbit_write_reg(reg, static_cast<int32_t>(old ^ (1u << (shift % 32))));
            read.flipped_bits = old ^ static_cast<uint32_t>(nvbit_read_reg(reg));
            read.delivered = 1;
            atomicAdd(&state->changed, 1);
        }
        return;
    }
    const auto& entry = state->plan[slot.pending - 1];
    bool changed = false;
    for (unsigned i = 0; i < words; ++i) {
        if (entry.mask[i]) {
            const auto old = static_cast<uint32_t>(nvbit_read_reg(first_reg + i));
            nvbit_write_reg(first_reg + i, static_cast<int32_t>(old ^ entry.mask[i]));
            changed = true;
        }
    }
    if (changed) atomicAdd(&state->changed, 1);
    slot.pending = 0;
}
