#pragma once
#include <cstdint>

namespace m2d_l1 {
constexpr unsigned sm_count = 256;
enum Kind : uint32_t { load = 1, bypass = 2, store = 3, async_read = 4, lookup_only = 5 };
enum SharedKind : uint32_t {
    shared_load = 6, shared_store, shared_async_store, shared_cta_entry, shared_thread_exit
};
constexpr uint32_t generic_address = 256;

enum TrafficKind : uint32_t {
    async_bypass, async_cached, async_unclassified, shared_read, global_load, traffic_kinds
};

struct TrafficCounts {
    unsigned long long lanes[traffic_kinds][sm_count];
};

struct Access {
    uint64_t tick, address, pc;
    uint32_t sm, launch, thread, ordinal, width, kind;
};

struct Entry {
    Access access;
    uint32_t mask[4];
};

struct ThreadState {
    uint32_t ordinal;
    uint32_t pending; // one-based index into the delivery plan
    uint32_t live_shift, live_index;
    uint32_t observed_value;
};

struct WorkHeader {
    char magic[8];
    uint32_t sector_bytes, sets, ways, guards, entries, live_events;
};

struct GuardedSector {
    uint64_t base;
    uint32_t sm, launch;
};

constexpr uint32_t max_live_reads = 64;
constexpr uint32_t live_mask_pending = UINT32_MAX;

struct LiveEvent {
    uint64_t address, delay_ticks;
    uint32_t sm, launch, bit, after_reads;
    uint32_t expected_reads, reserved;
};

struct LiveRead {
    Access access;
    uint32_t warp;
    uint32_t delivered;
    uint32_t flipped_bits;
};

struct State {
    Access* capture;
    Entry* plan;
    ThreadState* threads;
    uint32_t capacity, thread_limit, replay, emitted, changed, error;
    uint32_t plan_count;
    Access rejected;
    uint32_t rejected_index;
    LiveEvent live;
    uint64_t live_origin;
    uint32_t live_seen, sector_bytes, completion_clock;
    LiveRead live_readers[max_live_reads];
};

#ifdef __CUDACC__
#define M2D_HOST_DEVICE __host__ __device__
#else
#define M2D_HOST_DEVICE
#endif

M2D_HOST_DEVICE inline bool earlier(const Access& a, const Access& b) {
    if (a.launch != b.launch) return a.launch < b.launch;
    if (a.thread != b.thread) return a.thread < b.thread;
    return a.ordinal < b.ordinal;
}

M2D_HOST_DEVICE inline bool same_access(const Access& a, const Access& b) {
    return a.address == b.address && a.pc == b.pc && a.launch == b.launch &&
           a.thread == b.thread && a.ordinal == b.ordinal && a.width == b.width &&
           a.kind == b.kind;
}
#undef M2D_HOST_DEVICE

static_assert(sizeof(Access) == 48);
static_assert(sizeof(Entry) == 64);
static_assert(sizeof(WorkHeader) == 32);
static_assert(sizeof(GuardedSector) == 16);
static_assert(sizeof(LiveEvent) == 40);
}  // namespace m2d_l1
