#include "nvbit_tool.h"
#include "nvbit.h"
#include "abi.h"

#include <cuda_runtime_api.h>
#include <array>
#include <algorithm>
#include <cinttypes>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
using namespace m2d_l1;
struct Rule { uint32_t width, kind; };

std::mutex gate;
std::unordered_map<std::string, Rule> rules;
std::unordered_map<CUfunction, bool> instrumented;
thread_local bool inside_tool = false;
bool active = false, failed = false;
bool inventory_only = false;
bool measure_only = false;
bool measure_shared = false;
std::ofstream measured_trace;
size_t measured_records = 0;
constexpr unsigned max_traffic_launches = 4096;
TrafficCounts* traffic = nullptr;
uint32_t* traffic_launch = nullptr;
std::unordered_set<CUfunction> traffic_functions;
bool closed = false;
std::thread::id owner;
std::string failure;
std::string reference_path;
std::ostringstream inventory;
std::unordered_map<CUfunction, unsigned> inventoried;
CUcontext context = nullptr;
State host{};
State* state = nullptr;
uint32_t launches = 0, traced_launches = 0, expected_changes = 0, entries = 0;
uint32_t launch_first = 1, launch_last = 16777216;
uint32_t replay_launch = 0;
std::unordered_set<uint32_t> selected_launches;
std::map<uint32_t, std::pair<size_t, uint32_t>> reference_spans;
WorkHeader work_header{};
using SetKey = std::tuple<uint32_t, uint32_t, uint32_t>;
struct GuardLedger {
    std::unordered_set<uint64_t> sectors;
    std::vector<Access> reference;
};
std::map<SetKey, GuardLedger> guarded_sets;
std::vector<Entry> reference_entries;

struct Inside {
    Inside() { inside_tool = true; }
    ~Inside() { inside_tool = false; }
};

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda_check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

void verify_gpu_zero(int device) {
    const char* expected = std::getenv("M2D_L1_GPU0_UUID");
    expect(device == 0 && expected && *expected,
           "set M2D_L1_GPU0_UUID to the physical GPU 0 UUID");
    CUdevice native;
    CUuuid uuid;
    expect(cuDeviceGet(&native, device) == CUDA_SUCCESS &&
           cuDeviceGetUuid(&uuid, native) == CUDA_SUCCESS, "cannot resolve CUDA device UUID");
    std::string actual = "GPU-";
    for (unsigned i = 0; i < sizeof uuid.bytes; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) actual += '-';
        char pair[3];
        std::snprintf(pair, sizeof pair, "%02x", static_cast<unsigned char>(uuid.bytes[i]));
        actual += pair;
    }
    expect(actual == expected, "CUDA device 0 does not match physical GPU 0 UUID");
}

void record_failure(const char* text) {
    failed = true;
    failure = text;
    std::fprintf(stderr, "M2D_L1_REJECT %s\n", text);
}

void show_access(const char* role, const Access& row) {
    std::fprintf(stderr,
                 "M2D_L1_REPLAY_%s sm=%u launch=%u thread=%u ordinal=%u "
                 "address=0x%" PRIx64 " pc=0x%" PRIx64 " bytes=%u kind=%u\n",
                 role, row.sm, row.launch, row.thread, row.ordinal,
                 row.address, row.pc, row.width, row.kind);
}

uint32_t limit(const char* name, uint32_t fallback) {
    if (const char* value = std::getenv(name)) {
        std::size_t consumed = 0;
        auto parsed = std::stoull(value, &consumed);
        expect(consumed == std::strlen(value) && parsed > 0 && parsed <= 16777216,
               "invalid capture limit");
        return static_cast<uint32_t>(parsed);
    }
    return fallback;
}

void set_launch_scope() {
    launch_first = limit("M2D_L1_LAUNCH_FIRST", 1);
    launch_last = limit("M2D_L1_LAUNCH_LAST", 16777216);
    expect(launch_first <= launch_last, "invalid L1 launch interval");
    selected_launches.clear();
    if (const char* list = std::getenv("M2D_L1_LAUNCH_LIST")) {
        std::istringstream stream(list);
        std::string token;
        while (std::getline(stream, token, ',')) {
            size_t consumed = 0;
            const auto id = std::stoul(token, &consumed);
            expect(consumed == token.size() && id >= launch_first && id <= launch_last &&
                   selected_launches.insert(static_cast<uint32_t>(id)).second,
                   "invalid explicit L1 launch scope");
        }
        expect(!selected_launches.empty(), "empty explicit L1 launch scope");
    }
}

bool selected(uint32_t launch) {
    return launch >= launch_first && launch <= launch_last &&
           (!replay_launch || replay_launch == launch) &&
           (selected_launches.empty() || selected_launches.count(launch));
}

void policy() {
    const char* path = std::getenv("M2D_L1_OPCODE_POLICY");
    expect(path && *path, "M2D_L1_OPCODE_POLICY must specify a reviewed opcode classification");
    std::ifstream input(path);
    expect(input.good(), "cannot open opcode classification");
    rules.clear();
    for (std::string line; std::getline(input, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        std::string opcode, kind, extra;
        uint32_t width = 0;
        expect(bool(fields >> opcode >> width >> kind) && !(fields >> extra),
               "opcode policy row: OPCODE WIDTH load|bypass|store");
        expect(width == 1 || width == 2 || width == 4 || width == 8 || width == 16,
               "unsupported width in policy");
        const uint32_t id = kind == "load" ? load : kind == "bypass" ? bypass :
                            kind == "store" ? store : kind == "async-read" ? async_read :
                            kind == "lookup-only" && measure_only ? lookup_only : 0;
        expect(id != 0 && (id != load || width >= 4 || measure_only),
               "L1 load delivery requires 32/64/128-bit LDG");
        expect(rules.emplace(opcode, Rule{width, id}).second, "duplicate opcode rule");
    }
    expect(!rules.empty(), "empty opcode policy");
}

uint64_t instruction_id(const char* name, Instr* ins) {
    uint64_t hash = 14695981039346656037ull;
    for (auto p = name; *p; ++p) hash = (hash ^ static_cast<unsigned char>(*p)) * 1099511628211ull;
    return (hash ^ ins->getOffset()) * 1099511628211ull;
}

void list_kernel(CUcontext ctx, CUfunction kernel, uint64_t threads) {
    inventory << "launch\t" << launches << '\t' << threads << '\t'
              << nvbit_get_func_name(ctx, kernel, true) << '\n';
    auto functions = nvbit_get_related_functions(ctx, kernel);
    functions.push_back(kernel);
    for (const auto function : functions) {
        const auto [member, fresh] = inventoried.try_emplace(function, inventoried.size());
        inventory << "member\t" << launches << '\t' << member->second << '\n';
        if (!fresh) continue;
        using MemoryOp = std::tuple<std::string, std::string, int>;
        std::map<MemoryOp, size_t> counts;
        for (auto* ins : nvbit_get_instrs(ctx, function)) {
            const auto space = ins->getMemorySpace();
            if (space == InstrType::MemorySpace::NONE) continue;
            ++counts[{InstrType::MemorySpaceStr[static_cast<int>(space)], ins->getOpcode(),
                      ins->getSize()}];
        }
        for (const auto& [op, count] : counts) {
            const auto& [space, opcode, width] = op;
            inventory << "memory\t" << launches << '\t' << space << '\t' << opcode
                      << '\t' << width << '\t' << count << '\t'
                      << nvbit_get_func_name(ctx, function, true) << '\t' << member->second << '\n';
        }
    }
}

std::optional<TrafficKind> traffic_kind(Instr* ins) {
    using Space = InstrType::MemorySpace;
    const std::string short_opcode = ins->getOpcodeShort();
    switch (ins->getMemorySpace()) {
    case Space::GLOBAL_TO_SHARED: {
        const std::string opcode = ins->getOpcode();
        if (opcode == "LDGSTS.E.BYPASS.128" || opcode == "LDGSTS.E.BYPASS.LTC128B.128")
            return async_bypass;
        if (opcode == "LDGSTS.E.LTC128B.128") return async_cached;
        return async_unclassified;
    }
    case Space::SHARED:
        if (short_opcode == "LDS" || short_opcode == "LDSM") return shared_read;
        break;
    case Space::GLOBAL:
        if (short_opcode == "LDG") return global_load;
        break;
    default:
        break;
    }
    return std::nullopt;
}

void instrument_traffic(CUcontext ctx, CUfunction kernel, CUstream stream) {
    expect(launches <= max_traffic_launches, "traffic launch capacity exceeded");
    auto functions = nvbit_get_related_functions(ctx, kernel);
    functions.push_back(kernel);
    for (const auto function : functions) {
        if (!traffic_functions.insert(function).second) continue;
        for (auto* ins : nvbit_get_instrs(ctx, function)) {
            const auto kind = traffic_kind(ins);
            if (!kind) continue;
            nvbit_insert_call(ins, "m2d_l1_count_traffic", IPOINT_BEFORE);
            nvbit_add_call_arg_guard_pred_val(ins);
            nvbit_add_call_arg_const_val32(ins, *kind);
            nvbit_add_call_arg_const_val64(ins, reinterpret_cast<uint64_t>(traffic_launch));
            nvbit_add_call_arg_const_val64(ins, reinterpret_cast<uint64_t>(traffic));
        }
    }
    // NVBit can reuse a launch-argument slot for successive invocations
    // of the same function. Use a stream-ordered device slot instead.
    cuda_check(cudaMemcpyAsync(traffic_launch, &launches, sizeof(launches),
                               cudaMemcpyHostToDevice, stream));
    nvbit_enable_instrumented(ctx, kernel, true);
}

void write_traffic(std::ofstream& out) {
    constexpr std::array<const char*, traffic_kinds> labels{
        "async_bypass", "async_cached", "async_unclassified", "shared_read", "global_load"
    };
    std::vector<TrafficCounts> counts(launches);
    cuda_check(cudaMemcpy(counts.data(), traffic, counts.size() * sizeof(TrafficCounts),
                          cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < counts.size(); ++i) {
        for (unsigned k = 0; k < traffic_kinds; ++k) {
            unsigned sms = 0;
            unsigned long long lanes = 0;
            for (const auto n : counts[i].lanes[k]) {
                lanes += n;
                sms += n > 0;
            }
            out << "traffic\t" << i + 1 << '\t' << labels[k] << '\t' << lanes << '\t' << sms << '\n';
        }
    }
}

void instrument(CUcontext ctx, CUfunction kernel) {
    auto functions = nvbit_get_related_functions(ctx, kernel);
    functions.push_back(kernel);
    for (const auto function : functions) {
        if (const auto it = instrumented.find(function); it != instrumented.end()) {
            expect(it->second, "unsupported memory instruction in this kernel");
            continue;
        }
        auto& accepted = instrumented[function];
        const auto* name = nvbit_get_func_name(ctx, function, true);
        for (Instr* ins : nvbit_get_instrs(ctx, function)) {
            using Space = InstrType::MemorySpace;
            const auto space = ins->getMemorySpace();
            if (space == Space::NONE || space == Space::SHARED || space == Space::CONSTANT) continue;
            // Local spill traffic can perturb L1 and is outside this reference model.
            const auto found = rules.find(ins->getOpcode());
            if (space == Space::GLOBAL_TO_SHARED && found != rules.end() &&
                found->second.kind == bypass && found->second.width == 16 &&
                (std::string(ins->getOpcode()) == "LDGSTS.E.BYPASS.128" ||
                 std::string(ins->getOpcode()) == "LDGSTS.E.BYPASS.LTC128B.128")) {
                // CUDA 12.4/sm_89 disassembly ties these exact encodings to
                // cp.async.cg. They do not contribute L1 data exposure.
                continue;
            }
            const bool async = space == Space::GLOBAL_TO_SHARED && found != rules.end() &&
                               found->second.kind == async_read &&
                               ((found->second.width == 16 &&
                                 std::string(ins->getOpcode()) == "LDGSTS.E.LTC128B.128") ||
                                (measure_only && (std::string(ins->getOpcode()) == "LDGSTS.E.LTC128B" ||
                                                  std::string(ins->getOpcode()) == "LDGSTS.E.LTC128B.64")));
            const bool generic = measure_only && space == Space::GENERIC && found != rules.end() &&
                                 found->second.kind == store;
            if ((!async && !generic && space != Space::GLOBAL) || found == rules.end()) {
                throw std::runtime_error(std::string("unclassified access: ") + ins->getSass());
            }
            auto [width, kind] = found->second;
            expect(ins->getSize() == static_cast<int>(width), "opcode policy width differs from decoded width");
            const std::string opcode = ins->getOpcodeShort();
            expect(async || generic || (opcode == "LDG" && (kind == load || kind == bypass ||
                                                             kind == lookup_only)) ||
                   (opcode == "STG" && kind == store), "expected ordinary global LDG/STG");
            unsigned mrefs = 0;
            for (int i = 0; i < ins->getNumOperands(); ++i)
                mrefs += ins->getOperand(i)->type == InstrType::OperandType::MREF;
            expect(mrefs == (async ? 2u : 1u), "unexpected number of memory address operands");
            nvbit_insert_call(ins, "m2d_l1_before", IPOINT_BEFORE);
            nvbit_add_call_arg_guard_pred_val(ins);
            // LDGSTS lists the destination shared address first and source
            // global address second. Observe the source as potential L1 traffic.
            nvbit_add_call_arg_mref_addr64(ins, async ? 1 : 0);
            nvbit_add_call_arg_const_val64(ins, instruction_id(name, ins));
            nvbit_add_call_arg_const_val32(ins, width);
            nvbit_add_call_arg_const_val32(ins, kind | (generic ? generic_address : 0));
            nvbit_add_call_arg_launch_val64(ins, 0);
            nvbit_add_call_arg_const_val64(ins, reinterpret_cast<uint64_t>(state));
            if (kind == load || kind == lookup_only) {
                const auto* dest = ins->getOperand(0);
                const auto words = std::max(1u, width / 4);
                expect(dest->type == InstrType::OperandType::REG && dest->u.reg.num >= 0 &&
                       dest->u.reg.num + words <= (measure_only ? 256u : 255u),
                       "unsupported LDG destination");
                nvbit_insert_call(ins, "m2d_l1_after", IPOINT_AFTER);
                nvbit_add_call_arg_guard_pred_val(ins);
                nvbit_add_call_arg_const_val32(ins, dest->u.reg.num);
                nvbit_add_call_arg_const_val32(ins, words);
                nvbit_add_call_arg_const_val64(ins, reinterpret_cast<uint64_t>(state));
            }
        }
        accepted = true;
    }
}

void insert_shared_capture(Instr* ins, uint32_t kind, uint32_t width,
                           uint32_t matrix_address_lanes, bool use_address, uint64_t pc) {
    nvbit_insert_call(ins, "m2d_shared_capture", IPOINT_BEFORE);
    if (kind == shared_cta_entry) nvbit_add_call_arg_const_val32(ins, 1);
    else nvbit_add_call_arg_guard_pred_val(ins);
    if (use_address) nvbit_add_call_arg_mref_addr64(ins, 0);
    else nvbit_add_call_arg_const_val64(ins, 0);
    nvbit_add_call_arg_const_val64(ins, pc);
    nvbit_add_call_arg_const_val32(ins, width);
    nvbit_add_call_arg_const_val32(ins, kind);
    nvbit_add_call_arg_const_val32(ins, matrix_address_lanes);
    nvbit_add_call_arg_launch_val64(ins, 0);
    nvbit_add_call_arg_const_val64(ins, reinterpret_cast<uint64_t>(state));
}

void instrument_shared(CUcontext ctx, CUfunction kernel) {
    auto functions = nvbit_get_related_functions(ctx, kernel);
    functions.push_back(kernel);
    for (const auto function : functions) {
        auto [entry, inserted] = instrumented.try_emplace(function, false);
        if (!inserted) {
            expect(entry->second, "unsupported shared-memory instruction in this kernel");
            continue;
        }
        const auto& instructions = nvbit_get_instrs(ctx, function);
        const auto* name = nvbit_get_func_name(ctx, function, true);
        expect(!instructions.empty(), "empty function in shared-memory trace");
        if (function == kernel)
            insert_shared_capture(instructions.front(), shared_cta_entry, 0, 32, false, 0);
        for (auto* ins : instructions) {
            using Space = InstrType::MemorySpace;
            const auto space = ins->getMemorySpace();
            const std::string op = ins->getOpcode();
            const std::string op_short = ins->getOpcodeShort();
            const auto pc = instruction_id(name, ins);
            if (op_short == "EXIT") {
                insert_shared_capture(ins, shared_thread_exit, 0, 32, false, pc);
                continue;
            }
            uint32_t kind = 0, lanes = 32;
            const int width = ins->getSize();
            if (space == Space::SHARED) {
                if (op_short == "LDS") kind = shared_load;
                if (op_short == "STS") kind = shared_store;
                if (op == "LDSM.16.M88.4" || op == "LDSM.16.MT88.2" ||
                    op == "LDSM.16.M88.2" || op == "LDSM.16.M88" ||
                    op == "LDSM.16.MT88" || op == "LDSM.16.MT88.4") {
                    kind = shared_load;
                    lanes = op.back() == '4' ? 32 : op.back() == '2' ? 16 : 8;
                    expect(width == 16, "unexpected LDSM row size");
                }
            } else if (space == Space::GLOBAL_TO_SHARED) {
                if (op == "LDGSTS.E.BYPASS.128" || op == "LDGSTS.E.BYPASS.LTC128B.128" ||
                    op == "LDGSTS.E.LTC128B" || op == "LDGSTS.E.LTC128B.64" ||
                    op == "LDGSTS.E.LTC128B.128")
                    kind = shared_async_store;
            } else if (space == Space::GENERIC) {
                if (op == "ST.E" || op == "ST.E.128") kind = shared_store | generic_address;
                // These explicit strong GPU reductions target global memory.
                if (op == "RED.E.ADD.STRONG.GPU") continue;
            } else continue;
            if (!kind || (width != 1 && width != 2 && width != 4 && width != 8 && width != 16))
                throw std::runtime_error(std::string("unclassified shared access: ") + ins->getSass());
            unsigned mrefs = 0;
            for (int i = 0; i < ins->getNumOperands(); ++i)
                mrefs += ins->getOperand(i)->type == InstrType::OperandType::MREF;
            expect(mrefs == (kind == shared_async_store ? 2u : 1u),
                   "unexpected shared memory address operands");
            insert_shared_capture(ins, kind, width, lanes, true, pc);
        }
        entry->second = true;
    }
}

uint64_t sector_of(const Access& access) {
    return access.address / work_header.sector_bytes;
}

SetKey set_key(const Access& access) {
    return {access.sm, access.launch, sector_of(access) % work_header.sets};
}

bool reads_live_byte(const Access& row) {
    const auto& e = host.live;
    return row.kind == load && row.sm == e.sm && row.launch == e.launch &&
           e.address >= row.address && e.address - row.address < row.width;
}

bool writes_live_sector(const Access& row) {
    return row.kind == store && row.launch == host.live.launch &&
           sector_of(row) == host.live.address / work_header.sector_bytes;
}

void read_plan(const char* path) {
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(&work_header), sizeof work_header);
    expect(in.good() && std::memcmp(work_header.magic, "M2DL1V5", sizeof work_header.magic) == 0,
           "invalid delivery header");
    const uint32_t sector = work_header.sector_bytes;
    entries = work_header.entries;
    const bool compact = entries == 0;
    expect(sector >= 16 && (sector & (sector - 1)) == 0 && work_header.sets && work_header.ways &&
           entries <= host.capacity && (compact ? work_header.guards == 1 : work_header.guards <= entries) &&
           work_header.live_events <= 1,
           "invalid delivery geometry or size");
    expect(!compact || (host.completion_clock && work_header.live_events == 1),
           "compact work requires a completion-clock event");
    guarded_sets.clear();
    for (unsigned i = 0; i < work_header.guards; ++i) {
        GuardedSector guard{};
        in.read(reinterpret_cast<char*>(&guard), sizeof guard);
        expect(in.good() && guard.sm < sm_count && guard.launch && guard.base % sector == 0,
               "invalid guarded cache sector");
        const auto tag = guard.base / sector;
        auto& ledger = guarded_sets[{guard.sm, guard.launch, tag % work_header.sets}];
        expect(ledger.sectors.insert(tag).second, "duplicate guarded cache sector");
    }
    host.live = {};
    host.live_seen = 0;
    host.live_origin = 0;
    host.sector_bytes = sector;
    if (work_header.live_events) {
        in.read(reinterpret_cast<char*>(&host.live), sizeof host.live);
        const auto& e = host.live;
        const auto tag = e.address / sector;
        const auto guard = guarded_sets.find({e.sm, e.launch, tag % work_header.sets});
        const bool valid_clock = compact ? (e.delay_ticks && !e.after_reads)
                                          : (e.after_reads && e.expected_reads > e.after_reads);
        expect(in.good() && guarded_sets.size() == 1 && work_header.guards == 1 &&
               e.address && e.bit < 8 && !e.reserved && valid_clock &&
               e.expected_reads <= max_live_reads &&
               guard != guarded_sets.end() && guard->second.sectors.count(tag),
               "invalid live diagnostic event");
    }
    std::ifstream reference(reference_path, std::ios::binary);
    expect(reference.good(), "delivery requires a capture from this process");
    if (compact) {
        const auto span = reference_spans.find(host.live.launch);
        expect(span != reference_spans.end() && selected(host.live.launch),
               "compact plan targets a launch outside the reference");
        entries = span->second.second;
        reference.seekg(span->second.first * sizeof(Access));
        replay_launch = host.live.launch;
    }
    reference_entries.resize(entries);
    if (!compact)
        in.read(reinterpret_cast<char*>(reference_entries.data()), entries * sizeof(Entry));
    expect(in.good() && in.peek() == std::ifstream::traits_type::eof(), "invalid delivery length");
    expected_changes = 0;
    unsigned expected_readers = 0;
    for (auto& entry : reference_entries) {
        Access row{};
        reference.read(reinterpret_cast<char*>(&row), sizeof row);
        if (compact) {
            expect(row.launch == replay_launch, "reference launch span changed");
            entry = Entry{};
            entry.access = row;
        }
        expect(reference.good() && std::memcmp(&row, &entry.access, sizeof row) == 0,
               "delivery does not match live reference");
        expect(row.sm < sm_count && row.thread < host.thread_limit && row.launch && row.pc &&
               row.address && (row.width == 1 || row.width == 2 || row.width == 4 ||
                                row.width == 8 || row.width == 16) &&
               row.address % row.width == 0 &&
                (row.kind == load || row.kind == bypass || row.kind == store || row.kind == async_read),
               "invalid delivery access");
        const auto pos = guarded_sets.find(set_key(row));
        if (row.kind == async_read && pos != guarded_sets.end())
            expect(!pos->second.sectors.count(sector_of(row)),
                   "guarded sector is also read through an async copy");
        if (row.kind != bypass && pos != guarded_sets.end()) pos->second.reference.push_back(row);
        if (host.live.launch) {
            expect(!writes_live_sector(row), "live diagnostic sector is written in reference");
            expected_readers += reads_live_byte(row);
        }
        bool nonzero = false;
        for (unsigned word = 0; word < 4; ++word) {
            if (entry.mask[word]) {
                expect(row.kind == load && 4 * word + 4 <= row.width &&
                       pos != guarded_sets.end() && pos->second.sectors.count(sector_of(row)),
                       "mask needs a supported load and a guarded sector");
                nonzero = true;
            }
        }
        expected_changes += nonzero;
    }
    if (host.live.launch) {
        expect(!expected_changes && expected_readers == host.live.expected_reads,
               "live diagnostic expects a stable byte-reader set and no static masks");
        if (!host.live.delay_ticks)
            expected_changes = host.live.expected_reads - host.live.after_reads;
    }
    expect(compact || reference.peek() == std::ifstream::traits_type::eof(),
           "delivery dropped reference records");
    for (const auto& [key, ledger] : guarded_sets) {
        auto missing = ledger.sectors;
        for (const auto& row : ledger.reference)
            if (row.kind == load) missing.erase(sector_of(row));
        expect(missing.empty(), "guarded sector has no fill in the reference");
    }
    std::sort(reference_entries.begin(), reference_entries.end(),
              [](const Entry& a, const Entry& b) { return earlier(a.access, b.access); });
    for (unsigned i = 1; i < entries; ++i) {
        expect(earlier(reference_entries[i - 1].access, reference_entries[i].access),
               "duplicate reference access identity");
    }
    host.plan_count = entries;
    cuda_check(cudaMemcpy(host.plan, reference_entries.data(),
                          entries * sizeof(Entry), cudaMemcpyHostToDevice));
}

bool order_matches(const std::vector<Access>& reference, const std::vector<Access>& observed) {
    return std::equal(reference.begin(), reference.end(), observed.begin(), observed.end(),
                      same_access);
}

bool can_evict(const std::vector<Access>& accesses) {
    std::unordered_set<uint64_t> loaded;
    for (const auto& row : accesses)
        if ((row.kind == load || row.kind == async_read) && loaded.insert(sector_of(row)).second &&
            loaded.size() > work_header.ways)
            return true;
    return false;
}

std::vector<Access> access_sector(const std::vector<Access>& accesses, uint64_t sector) {
    std::vector<Access> filtered;
    for (const auto& row : accesses)
        if (sector_of(row) == sector) filtered.push_back(row);
    return filtered;
}

unsigned validate_live(const std::vector<Access>& actual) {
    const auto& event = host.live;
    expect(host.live_seen == event.expected_reads, "live byte-reader count changed");
    std::vector<Access> expected, reported;
    for (const auto& entry : reference_entries)
        if (reads_live_byte(entry.access)) expected.push_back(entry.access);
    for (const auto& row : actual)
        expect(!writes_live_sector(row), "live diagnostic sector was written");
    std::unordered_set<uint32_t> warps;
    expect(!event.delay_ticks || host.live_origin, "no observed sector fill for timed diagnostic");
    unsigned delivered = 0;
    for (unsigned rank = 0; rank < host.live_seen; ++rank) {
        const auto& reader = host.live_readers[rank];
        const auto elapsed = reader.access.tick > host.live_origin
            ? reader.access.tick - host.live_origin : 0;
        const bool due = event.delay_ticks ? elapsed > event.delay_ticks : rank >= event.after_reads;
        expect(reads_live_byte(reader.access) && warps.insert(reader.warp).second &&
               reader.delivered == due,
               "live read is not a distinct warp or its mask was not delivered as planned");
        const auto shift = 8 * (event.address - reader.access.address) + event.bit;
        const uint32_t expected_xor = reader.delivered ? (1u << (shift % 32)) : 0;
        expect(reader.flipped_bits == expected_xor, "live register readback disagrees with XOR");
        std::printf("M2D_L1_LIVE_READ rank=%u thread=%u warp=%u ordinal=%u xor=0x%08x"
                    " age_ticks=%" PRIu64 "\n",
                    rank + 1, reader.access.thread, reader.warp, reader.access.ordinal,
                    reader.flipped_bits, event.delay_ticks ? elapsed : 0);
        reported.push_back(reader.access);
        delivered += reader.delivered;
    }
    std::sort(reported.begin(), reported.end(), earlier);
    expect(order_matches(expected, reported), "live byte readers moved or changed");
    std::printf("M2D_L1_LIVE_VERIFIED sm=%u launch=%u target_byte=0x%" PRIx64
                " bit=%u clean_reads=%u faulty_reads=%u delay_ticks=%" PRIu64 "\n",
                event.sm, event.launch, event.address, event.bit, host.live_seen - delivered,
                delivered, event.delay_ticks);
    return delivered;
}

void validate_replay(std::vector<Access>& actual) {
    std::map<SetKey, std::vector<Access>> observed;
    for (const auto& row : actual) {
        if (row.kind == bypass) continue;
        const auto key = set_key(row);
        const auto guard = guarded_sets.find(key);
        if (guard == guarded_sets.end()) continue;
        if (row.kind == async_read)
            expect(!guard->second.sectors.count(sector_of(row)),
                   "live async copy read a guarded sector");
        observed[key].push_back(row);
    }
    unsigned isolated_sets = 0;
    for (const auto& [key, ledger] : guarded_sets) {
        const auto& live = observed[key];
        if (host.live.launch) {
            expect(!can_evict(ledger.reference) && !can_evict(live),
                   "live diagnostic cache set can evict the selected sector");
            const unsigned delivered = validate_live(actual);
            if (host.live.delay_ticks) expected_changes = delivered;
            ++isolated_sets;
            continue;
        }
        if (order_matches(ledger.reference, live)) continue;
        expect(!can_evict(ledger.reference) && !can_evict(live),
               "fault-bearing cache set can evict a sector and changed its access order");
        for (const auto sector : ledger.sectors)
            expect(order_matches(access_sector(ledger.reference, sector), access_sector(live, sector)),
                   "fault-bearing cache sector changed its access order");
        ++isolated_sets;
    }
    expect(actual.size() == reference_entries.size(), "incomplete reference replay");
    std::sort(actual.begin(), actual.end(), earlier);
    unsigned moved_accesses = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto& expected = reference_entries[i].access;
        expect(same_access(actual[i], expected), "changed or duplicate logical access");
        moved_accesses += actual[i].sm != expected.sm;
    }
    expect(host.changed == expected_changes, "unconfirmed load-result delivery");
    std::printf("M2D_L1_REPLAY_VERIFIED matched_accesses=%u changed_loads=%u "
                "guarded_sets=%zu non_evicting_sets=%u moved_accesses=%u\n",
                entries, host.changed, guarded_sets.size(), isolated_sets, moved_accesses);
}

void clear_allocations() {
    if (traffic) cudaFree(traffic);
    if (traffic_launch) cudaFree(traffic_launch);
    traffic = nullptr;
    traffic_launch = nullptr;
    cudaFree(host.threads);
    cudaFree(host.capture);
    cudaFree(host.plan);
    cudaFree(state);
    state = nullptr;
    host = State{};
}

void flush_measured_launch() {
    cuda_check(cudaMemcpy(&host, state, sizeof(host), cudaMemcpyDeviceToHost));
    expect(!host.error && host.emitted <= host.capacity, "L1 measurement launch overflowed or failed");
    std::vector<Access> rows(host.emitted);
    if (host.emitted) {
        cuda_check(cudaMemcpy(rows.data(), host.capture, rows.size() * sizeof(Access), cudaMemcpyDeviceToHost));
        std::stable_sort(rows.begin(), rows.end(),
                         [](const Access& a, const Access& b) { return a.tick < b.tick; });
        measured_trace.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(Access));
        expect(measured_trace.good(), "cannot write L1 measurement");
    }
    measured_records += rows.size();
    std::printf("M2D_L1_MEASURE_RECORDS launch=%u count=%zu\n", launches, rows.size());
}

template<class Params>
void launch_info(const Params& p, CUfunction& f, CUstream& stream, uint64_t& threads) {
    f = p.f;
    stream = p.hStream;
    threads = uint64_t{p.gridDimX} * p.gridDimY * p.gridDimZ * p.blockDimX * p.blockDimY * p.blockDimZ;
}

bool decode_launch(nvbit_api_cuda_t cb, void* params, CUfunction& f, CUstream& stream,
                   uint64_t& threads) {
    if (cb == API_CUDA_cuLaunchKernel || cb == API_CUDA_cuLaunchKernel_ptsz) {
        launch_info(*static_cast<cuLaunchKernel_params*>(params), f, stream, threads);
        return true;
    }
    if (cb == API_CUDA_cuLaunchKernelEx || cb == API_CUDA_cuLaunchKernelEx_ptsz) {
        const auto& p = *static_cast<cuLaunchKernelEx_params*>(params);
        f = p.f;
        stream = p.config->hStream;
        const auto& c = *p.config;
        threads = uint64_t{c.gridDimX} * c.gridDimY * c.gridDimZ * c.blockDimX * c.blockDimY * c.blockDimZ;
        return true;
    }
    return false;
}
}  // namespace

extern "C" int m2d_l1_begin(int replay, const char* path) {
    std::lock_guard<std::mutex> lock(gate);
    Inside guard;
    try {
        expect(!closed && !active && replay >= 0 && replay <= 3 && path && *path, "invalid L1 window");
        int device = -1;
        cuda_check(cudaGetDevice(&device));
        verify_gpu_zero(device);
        CUcontext current = nullptr;
        expect(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current, "L1 requires a live context");
        inventory_only = replay == 2;
        measure_only = replay == 3;
        const char* shared = std::getenv("M2D_L1_SHARED_MEASURE");
        const bool shared_mode = measure_only && shared && std::strcmp(shared, "1") == 0;
        expect(!state || measure_shared == shared_mode, "capture mode changed in one context");
        measure_shared = shared_mode;
        if (inventory_only) {
            expect(!state && (!context || context == current) && !std::ifstream(path).good(),
                   "inventory requires an unused output path and a fixed context");
            const char* counter_mode = std::getenv("M2D_L1_TRAFFIC");
            if (counter_mode && std::strcmp(counter_mode, "1") == 0) {
                const size_t bytes = max_traffic_launches * sizeof(TrafficCounts);
                if (!traffic) {
                    cuda_check(cudaMalloc(&traffic, bytes));
                    cuda_check(cudaMalloc(&traffic_launch, sizeof(*traffic_launch)));
                }
                cuda_check(cudaMemset(traffic, 0, bytes));
                cuda_check(cudaDeviceSynchronize());
            }
            context = current;
            launches = 0;
            failed = false;
            inventoried.clear();
            inventory.str("");
            owner = std::this_thread::get_id();
            active = true;
            return 0;
        }
        if (!state) {
            if (!measure_shared) policy();
            context = current;
            host.capacity = limit("M2D_L1_MAX_RECORDS", 1048576);
            host.thread_limit = limit("M2D_L1_MAX_THREADS", 1048576);
            const char* completed = std::getenv("M2D_L1_CLOCK_AFTER_LOAD");
            host.completion_clock = completed && std::strcmp(completed, "1") == 0;
            set_launch_scope();
            cuda_check(cudaMalloc(&host.threads, host.thread_limit * sizeof(ThreadState)));
            cuda_check(cudaMalloc(&host.capture, host.capacity * sizeof(Access)));
            if (!measure_only) cuda_check(cudaMalloc(&host.plan, host.capacity * sizeof(Entry)));
            cuda_check(cudaMalloc(&state, sizeof(State)));
        }
        expect(context == current, "only one CUDA context is supported");
        host.replay = replay == 1;
        host.emitted = host.changed = host.error = launches = traced_launches = 0;
        expected_changes = entries = 0;
        replay_launch = 0;
        failed = false;
        if (host.replay) read_plan(path);
        else {
            expect(!std::ifstream(path).good(), "capture file already exists");
            if (measure_only) {
                measured_records = 0;
                measured_trace.open(path, std::ios::binary);
                expect(measured_trace.good(), "cannot open L1 measurement file");
            }
        }
        cuda_check(cudaMemcpy(state, &host, sizeof(host), cudaMemcpyHostToDevice));
        owner = std::this_thread::get_id();
        active = true;
        return 0;
    } catch (const std::exception& error) {
        record_failure(error.what());
        // An allocation failure must leave no partial state. Previously
        // successful buffers stay stable for already-instrumented functions.
        if (!state) clear_allocations();
        return 1;
    }
}

extern "C" int m2d_l1_end(const char* path) {
    std::lock_guard<std::mutex> lock(gate);
    Inside guard;
    try {
        expect(active && path, "no L1 window to close");
        active = false;
        cuda_check(cudaDeviceSynchronize());
        if (failed) throw std::runtime_error(failure);
        if (inventory_only) {
            expect(launches > 0, "inventory observed no native kernels");
            std::ofstream out(path);
            out << inventory.str();
            if (traffic) write_traffic(out);
            out.close();
            expect(out.good(), "cannot commit L1 inventory");
            std::printf("M2D_L1_INVENTORY_VERIFIED launches=%u functions=%zu\n",
                        launches, inventoried.size());
            return 0;
        }
        if (measure_only) {
            expect(traced_launches > 0 && measured_records > 0, "no L1 measurement records");
            measured_trace.close();
            expect(measured_trace.good(), "cannot finalize L1 measurement");
            std::printf("M2D_L1_MEASURE_VERIFIED accesses=%zu launches=%u selected=%u\n",
                        measured_records, launches, traced_launches);
            return 0;
        }
        cuda_check(cudaMemcpy(&host, state, sizeof(host), cudaMemcpyDeviceToHost));
        if (host.error & 8) {
            if (host.rejected_index < entries)
                show_access("EXPECTED", reference_entries[host.rejected_index].access);
            show_access("OBSERVED", host.rejected);
        }
        if (host.error) throw std::runtime_error("trace/delivery mismatch or overflow, flags=" +
                                                 std::to_string(host.error));
        expect(traced_launches > 0, "no native kernels observed in selected launch interval");
        expect(host.emitted && host.emitted <= host.capacity, "empty or overflowed capture");
        std::vector<Access> records(host.emitted);
        cuda_check(cudaMemcpy(records.data(), host.capture, records.size() * sizeof(Access),
                              cudaMemcpyDeviceToHost));
        if (host.replay) {
            validate_replay(records);
        } else {
            if (host.completion_clock) {
                std::stable_sort(records.begin(), records.end(),
                    [](const Access& a, const Access& b) {
                        return std::tie(a.launch, a.tick) < std::tie(b.launch, b.tick);
                    });
            }
            // If independently executing warps reserve slots just before
            // recording timestamps, timestamps can cross; preserve issue
            // order and take its monotone time envelope per SM.
            std::array<uint64_t, sm_count> last{};
            for (auto& r : records) {
                r.tick = std::max(r.tick, last[r.sm]);
                last[r.sm] = r.tick;
            }
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(records.data()), records.size() * sizeof(Access));
            out.close();
            expect(out.good(), "cannot commit L1 capture");
            reference_path = path;
            reference_spans.clear();
            if (host.completion_clock) {
                for (size_t index = 0; index < records.size(); ++index) {
                    auto& span = reference_spans.try_emplace(records[index].launch, index, 0).first->second;
                    ++span.second;
                }
            }
            std::printf("M2D_L1_CAPTURE_VERIFIED accesses=%u launches=%u selected=%u\n",
                        host.emitted, launches, traced_launches);
        }
        return 0;
    } catch (const std::exception& error) {
        record_failure(error.what());
        return 1;
    }
}

extern "C" int m2d_l1_close() {
    std::lock_guard<std::mutex> lock(gate);
    Inside guard;
    try {
        expect(!active, "cannot close an active L1 window");
        closed = true;
        if (state) {
            cuda_check(cudaDeviceSynchronize());
            clear_allocations();
        }
        std::printf("M2D_L1_CLOSED\n");
        return 0;
    } catch (const std::exception& error) {
        record_failure(error.what());
        return 1;
    }
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cb,
                        const char* name, void* params, CUresult* status) {
    if (inside_tool) return;
    std::lock_guard<std::mutex> lock(gate);
    Inside guard;
    CUfunction func{};
    CUstream stream{};
    uint64_t threads = 0;
    if (!decode_launch(cb, params, func, stream, threads)) {
        const std::string call(name);
        if (active && (call.find("GraphLaunch") != std::string::npos ||
                       call.find("LaunchCooperative") != std::string::npos ||
                       call.find("StreamBeginCapture") != std::string::npos ||
                       call == "cuLaunch" || call.find("cuLaunchGrid") != std::string::npos))
            record_failure("unsupported launch API during L1 window");
        return;
    }
    if (!active) {
        if (!is_exit && ctx == context) {
            if (traffic && traffic_functions.count(func)) {
                // Keep NVBit's counted kernel variant enabled across image
                // windows. Untimed control launches use the zero sentinel.
                cuda_check(cudaMemsetAsync(traffic_launch, 0, sizeof(*traffic_launch), stream));
            } else if (instrumented.count(func) || traffic_functions.count(func)) {
                nvbit_enable_instrumented(ctx, func, false);
            }
        }
        return;
    }
    if (inventory_only) {
        if (!is_exit) {
            try {
                expect(ctx == context && std::this_thread::get_id() == owner,
                       "unsupported context or launch thread");
                ++launches;
                if (traffic && std::getenv("M2D_L1_TRAFFIC_PROGRESS"))
                    std::fprintf(stderr, "M2D_L1_TRAFFIC_LAUNCH %u\n", launches);
                list_kernel(ctx, func, threads);
                if (traffic) instrument_traffic(ctx, func, stream);
            } catch (const std::exception& error) {
                record_failure(error.what());
            }
        } else if ((status && *status != CUDA_SUCCESS) ||
                   (traffic && !failed && cudaDeviceSynchronize() != cudaSuccess)) {
            record_failure("kernel failed during inventory or path counting");
        }
        return;
    }
    if (is_exit) {
        if ((status && *status != CUDA_SUCCESS) ||
            (!failed && selected(launches) &&
             cudaDeviceSynchronize() != cudaSuccess))
            record_failure("instrumented native kernel failed");
        if (measure_only && !failed && selected(launches)) {
            try {
                flush_measured_launch();
            } catch (const std::exception& error) {
                record_failure(error.what());
            }
        }
        return;
    }
    try {
        expect(ctx == context && std::this_thread::get_id() == owner,
               "unsupported context or launch thread");
        expect(!failed, "earlier L1 launch failed");
        ++launches;
        if (measure_only) {
            std::printf("M2D_L1_MEASURE_LAUNCH %u %" PRIu64 " %s\n", launches, threads,
                        nvbit_get_func_name(ctx, func, true));
        }
        if (!selected(launches)) {
            if (instrumented.count(func)) nvbit_enable_instrumented(ctx, func, false);
            return;
        }
        expect(threads && threads <= host.thread_limit, "unsupported grid size");
        if (measure_shared) instrument_shared(ctx, func);
        else instrument(ctx, func);
        if (measure_only)
            cuda_check(cudaMemsetAsync(&state->emitted, 0, sizeof(state->emitted), stream));
        if (!measure_shared)
            cuda_check(cudaMemsetAsync(host.threads, 0, threads * sizeof(ThreadState), stream));
        nvbit_set_at_launch(ctx, func, static_cast<uint64_t>(launches), stream);
        nvbit_enable_instrumented(ctx, func, true);
        ++traced_launches;
    } catch (const std::exception& error) {
        record_failure(error.what());
        nvbit_enable_instrumented(ctx, func, false);
    }
}
