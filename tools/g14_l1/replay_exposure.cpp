// Streaming implementation of model.py's exposure-only sector replay.
#include "abi.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using m2d_l1::Access;
constexpr unsigned sector = 32, sets = 64;
struct Launch {
    unsigned ways = 0, threads = 0;
};
struct Sector {
    uint64_t tag, loaded;
};
using Bank = std::vector<Sector>;
using AddressRange = std::pair<uint64_t, uint64_t>;

class Replay {
public:
    explicit Replay(std::istream& config) {
        unsigned launch, ways, threads;
        uint64_t begin, end;
        char record;
        while (config >> record) {
            if (record == 'k' && (config >> launch >> ways >> threads) &&
                launch == launches.size() && ways > 0 && threads > 0) {
                launches.push_back({ways, threads});
            } else if (record == 'r' && (config >> begin >> end) && begin < end &&
                       (ranges.empty() || ranges.back().second <= begin)) {
                ranges.emplace_back(begin, end);
            } else {
                throw std::runtime_error("invalid replay configuration");
            }
        }
        if (launches.size() < 2 || ranges.empty()) throw std::runtime_error("empty configuration");
    }

    void accept(const Access& a) {
        if (a.launch != current) {
            if (a.launch <= current || a.launch >= launches.size() || (current && a.tick <= last))
                throw std::runtime_error("unexpected launch order in L1 trace");
            finish();
            current = a.launch;
            first = a.tick;
            ways = launches[current].ways;
            ordinals.assign(launches[current].threads, 0);
        }
        if (a.sm >= m2d_l1::sm_count || a.thread >= ordinals.size() ||
            a.ordinal != ordinals[a.thread]++ || a.tick < first || (count && a.tick < last) ||
            !a.address || (a.width != 1 && a.width != 2 && a.width != 4 && a.width != 8 && a.width != 16) ||
            a.address % a.width || a.kind == 0 || a.kind >= counts.size())
            throw std::runtime_error("invalid access in launch " + std::to_string(current));
        last = last_sm[a.sm] = a.tick;
        ++count;
        ++counts[a.kind];
        if (a.kind == m2d_l1::bypass || a.kind == m2d_l1::lookup_only) return;
        for (auto tag = a.address / sector; tag <= (a.address + a.width - 1) / sector; ++tag) {
            auto& bank = banks[a.sm][tag % sets];
            auto found = std::find_if(bank.begin(), bank.end(), [tag](const auto& line) { return line.tag == tag; });
            if (found != bank.end()) {
                if (a.kind == m2d_l1::store) {
                    retire(*found, a.tick);
                    bank.erase(found);
                } else {
                    std::rotate(found, found + 1, bank.end());
                }
            } else if (a.kind != m2d_l1::store) {
                if (bank.size() == ways) {
                    retire(bank.front(), a.tick);
                    bank.erase(bank.begin());
                }
                bank.push_back({tag, a.tick});
            }
        }
    }

    void finish() {
        if (!current) return;
        for (unsigned sm = 0; sm < banks.size(); ++sm) {
            for (auto& bank : banks[sm]) {
                for (const auto& line : bank) retire(line, last_sm[sm] + 1);
                bank.clear();
            }
        }
        std::cout << current << '\t' << count << '\t' << last - first + 1 << '\t'
                  << bit_ticks << '\t' << registered_bit_ticks;
        for (unsigned i = 1; i < counts.size(); ++i) std::cout << '\t' << counts[i];
        std::cout << '\n';
        bit_ticks = registered_bit_ticks = count = 0;
        counts.fill(0);
    }

private:
    void retire(const Sector& line, uint64_t end) {
        const auto bit_time = (end - line.loaded) * sector * 8;
        bit_ticks += bit_time;
        const uint64_t base = line.tag * sector;
        const auto next = std::upper_bound(ranges.begin(), ranges.end(), base,
            [](uint64_t address, const AddressRange& range) { return address < range.first; });
        if (next != ranges.begin() && base + sector <= std::prev(next)->second)
            registered_bit_ticks += bit_time;
    }

    std::array<std::array<Bank, sets>, m2d_l1::sm_count> banks;
    std::array<uint64_t, m2d_l1::sm_count> last_sm{};
    std::array<uint64_t, 6> counts{};
    std::vector<AddressRange> ranges;
    std::vector<Launch> launches{{}};
    std::vector<uint32_t> ordinals;
    unsigned current = 0, ways = 0;
    uint64_t first = 0, last = 0, count = 0, bit_ticks = 0, registered_bit_ticks = 0;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected replay configuration and binary trace on stdin");
        std::ifstream config(argv[1]);
        if (!config) throw std::runtime_error("cannot open replay configuration");
        Replay replay(config);
        std::ios::sync_with_stdio(false);
        std::array<Access, 8192> chunk;
        do {
            std::cin.read(reinterpret_cast<char*>(chunk.data()), sizeof chunk);
            const auto bytes = std::cin.gcount();
            if (bytes % sizeof(Access)) throw std::runtime_error("truncated access record");
            const auto records = static_cast<size_t>(bytes) / sizeof(Access);
            for (size_t i = 0; i < records; ++i) replay.accept(chunk[i]);
        } while (std::cin);
        if (std::cin.bad()) throw std::runtime_error("could not read trace");
        replay.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
