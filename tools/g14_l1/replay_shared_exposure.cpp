#include "abi.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace m2d_l1;

struct Launch {
    uint32_t blocks, threads, bytes, shared_per_sm;
};

struct Cell {
    uint64_t written = 0, first_read = 0, last_read = 0;
    bool async = false;
};

struct Block {
    uint64_t entered = 0;
    uint32_t sm = 0, exited = 0, entered_warps = 0;
    bool inferred_entry = false;
    std::vector<Cell> cells;
    std::vector<bool> exits;
};

struct Draw {
    uint32_t launch, bit, id;
    uint64_t position;
};

class SourceSampler {
public:
    explicit SourceSampler(const char* path) {
        if (!path) return;
        std::ifstream input(path);
        for (Draw draw; input >> draw.launch >> draw.position >> draw.bit >> draw.id;) {
            if (!draw.launch || draw.bit >= 8 || (!draws_.empty() &&
                (draw.launch < draws_.back().launch ||
                 (draw.launch == draws_.back().launch && draw.position < draws_.back().position))))
                throw std::runtime_error("invalid source draw order");
            draws_.push_back(draw);
        }
        if (!input.eof()) throw std::runtime_error("cannot read source draws");
    }

    void consume(uint32_t launch, uint32_t cta, uint32_t sm, uint64_t offset, const Cell& cell,
                 uint64_t end, uint64_t previous) {
        if (next_ == draws_.size() || draws_[next_].launch != launch) return;
        const auto begin = cell.async ? cell.first_read : cell.written;
        if (!begin) return;
        while (next_ < draws_.size() && draws_[next_].launch == launch &&
               draws_[next_].position < previous + (end - begin)) {
            const auto& draw = draws_[next_++];
            const auto tick = begin + (draw.position - previous);
            std::cout << "F\t" << draw.id << '\t' << launch << '\t' << sm << '\t' << cta << '\t' << offset << '\t'
                      << draw.bit << '\t' << begin << '\t' << tick << '\t' << end << '\t'
                      << cell.last_read << '\n';
        }
    }

    void finish() const {
        if (next_ != draws_.size()) throw std::runtime_error("unresolved source draws");
    }

private:
    std::vector<Draw> draws_;
    size_t next_ = 0;
};

struct Totals {
    uint64_t issue = 0, confirmed = 0, visible = 0, allocation = 0, records = 0;
    uint64_t read_bytes = 0, prior_write_missing = 0, write_bytes = 0, async_bytes = 0;
    // Issue-anchored byte-ticks split by the first observed read: before it
    // (async data still to be consumed) and versions that are never read.
    uint64_t before_first_read = 0, never_read = 0;
    uint32_t peak_allocated_per_sm = 0, inferred_blocks = 0;

    void retire(Cell& cell, uint64_t end) {
        if (!cell.written) return;
        issue += end - cell.written;
        const auto ready = cell.async ? cell.first_read : cell.written;
        if (ready) {
            before_first_read += ready - cell.written;
            confirmed += end - ready;
            if (cell.last_read) visible += cell.last_read - ready;
        } else never_read += end - cell.written;
        cell = {};
    }
};

class Replay {
public:
    Replay(std::vector<Launch> plan, const char* draws)
        : plan_(std::move(plan)), sampler_(draws) {}

    void consume(const Access& a) {
        if (a.launch != rank_) {
            finish();
            if (a.launch <= rank_ || a.launch > plan_.size()) fail("unknown launch");
            rank_ = a.launch;
            blocks_.clear();
            blocks_.resize(config().blocks);
            first_ = a.tick;
            last_ = 0;
            totals_ = {};
            closed_ = 0;
        }
        if (!a.tick || a.tick < last_ || a.sm >= sm_count ||
            a.thread / config().threads >= config().blocks) fail("invalid event");
        last_ = a.tick;
        ++totals_.records;
        const auto cta = a.thread / config().threads;
        auto& block = blocks_[cta];
        const auto lane = a.thread % config().threads;
        if (!block.entered) {
            // A reused function can lack entry hooks if it was first seen
            // as a callee. Anchor to its first event and report that scope.
            block.entered = a.tick;
            block.sm = a.sm;
            block.exits.resize(config().threads);
            block.inferred_entry = a.kind != shared_cta_entry;
            allocated_[a.sm] += config().bytes;
            auto& peak = totals_.peak_allocated_per_sm;
            peak = std::max(peak, allocated_[a.sm]);
        }
        if (a.kind == shared_cta_entry) {
            const auto warp = uint32_t{1} << (lane / 32);
            if ((lane & 31) || (block.entered_warps & warp) ||
                (block.entered && block.sm != a.sm)) fail("duplicate or invalid CTA warp entry");
            block.entered_warps |= warp;
            return;
        }
        if (block.sm != a.sm || block.exited == config().threads)
            fail("shared access or exit outside the corresponding CTA");
        if (block.exits[lane]) fail("event after thread exit");
        if (a.kind == shared_thread_exit) {
            block.exits[lane] = true;
            if (++block.exited == config().threads) {
                const auto warps = (config().threads + 31) / 32;
                if (config().bytes && (block.inferred_entry ||
                    __builtin_popcount(block.entered_warps) != static_cast<int>(warps)))
                    ++totals_.inferred_blocks;
                for (uint64_t offset = 0; offset < block.cells.size(); ++offset)
                    retire(block, cta, offset, a.tick);
                std::vector<Cell>().swap(block.cells);
                totals_.allocation += (a.tick - block.entered) * config().bytes;
                allocated_[a.sm] -= config().bytes;
                ++closed_;
            }
            return;
        }
        if (!a.width || a.address >= config().bytes || a.width > config().bytes - a.address)
            fail("shared offset " + std::to_string(a.address) + " + " + std::to_string(a.width) +
                 " exceeds CTA allocation " + std::to_string(config().bytes));
        if (block.cells.empty()) block.cells.resize(config().bytes);
        for (auto offset = a.address; offset < a.address + a.width; ++offset) {
            auto& cell = block.cells[offset];
            if (a.kind == shared_load) {
                ++totals_.read_bytes;
                if (cell.written) {
                    if (!cell.first_read) cell.first_read = a.tick;
                    cell.last_read = a.tick;
                } else ++totals_.prior_write_missing;
            } else if (a.kind == shared_store || a.kind == shared_async_store) {
                retire(block, cta, offset, a.tick);
                cell = {a.tick, 0, 0, a.kind == shared_async_store};
                ++totals_.write_bytes;
                totals_.async_bytes += cell.async;
            } else fail("invalid shared access kind");
        }
    }

    void finish() const {
        if (!rank_) return;
        if (closed_ != config().blocks) fail("incomplete CTA entry/exit coverage");
        if (totals_.visible > totals_.confirmed || totals_.confirmed > totals_.issue ||
            totals_.issue > totals_.allocation ||
            totals_.before_first_read + totals_.never_read + totals_.confirmed != totals_.issue)
            fail("shared exposure outside expected bounds");
        std::cout << rank_ << '\t' << totals_.records << '\t' << last_ - first_ + 1 << '\t'
                  << totals_.issue << '\t' << totals_.confirmed << '\t' << totals_.visible << '\t'
                  << totals_.allocation << '\t' << totals_.read_bytes << '\t'
                  << totals_.prior_write_missing << '\t' << totals_.write_bytes << '\t'
                  << totals_.async_bytes << '\t' << totals_.peak_allocated_per_sm << '\t'
                  << totals_.inferred_blocks << '\t' << totals_.before_first_read << '\t'
                  << totals_.never_read << '\n';
    }

    void finish_sources() const { sampler_.finish(); }

private:
    void retire(Block& block, uint32_t cta, uint64_t offset, uint64_t end) {
        auto& cell = block.cells[offset];
        sampler_.consume(rank_, cta, block.sm, offset, cell, end, totals_.confirmed);
        totals_.retire(cell, end);
    }

    const Launch& config() const { return plan_[rank_ - 1]; }

    [[noreturn]] void fail(const std::string& reason) const {
        throw std::runtime_error("launch " + std::to_string(rank_) + ": " + reason);
    }

    std::vector<Launch> plan_;
    SourceSampler sampler_;
    std::vector<Block> blocks_;
    std::array<uint32_t, sm_count> allocated_{};
    Totals totals_;
    uint64_t first_ = 0, last_ = 0;
    uint32_t rank_ = 0, closed_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: replay_shared_exposure LAUNCH_TABLE [SOURCE_DRAWS] < SHARED_TRACE\n";
        return 2;
    }
    try {
        std::ios::sync_with_stdio(false);
        std::ifstream plan_file(argv[1]);
        std::vector<Launch> plan;
        for (Launch launch; plan_file >> launch.blocks >> launch.threads >> launch.bytes
                                      >> launch.shared_per_sm;) {
            if (!launch.blocks || !launch.threads || launch.threads > 1024 ||
                launch.bytes > launch.shared_per_sm || launch.shared_per_sm > 100 * 1024)
                throw std::runtime_error("invalid launch table");
            plan.push_back(launch);
        }
        if (!plan_file.eof() || plan.empty()) throw std::runtime_error("cannot read launch table");
        Replay replay(std::move(plan), argc == 3 ? argv[2] : nullptr);
        Access access;
        while (std::cin.read(reinterpret_cast<char*>(&access), sizeof(access))) replay.consume(access);
        if (!std::cin.eof() || std::cin.gcount()) throw std::runtime_error("incomplete trace record");
        replay.finish();
        replay.finish_sources();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
