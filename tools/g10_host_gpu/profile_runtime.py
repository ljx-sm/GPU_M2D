#!/usr/bin/env python3
"""Read checkpoint timings and benchmark equivalent CPU work, without CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from common import DEFAULT_ROOT, MODELS, PROJECT, atomic_json, read_json, sha

BENCH = r'''
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
using Clock = std::chrono::steady_clock;
using Counts = std::pair<std::vector<std::uint64_t>, std::vector<std::uint64_t>>;
using Ranges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

// The current hits_per_range + probed_per_range loops, with the same
// runtime stride/phase tests and two complete scans of every range.
__attribute__((noinline)) Counts old_counts(const Ranges& ranges,
    const std::vector<std::uint16_t>& latency, std::uint64_t stride, std::uint64_t phase) {
    Counts out{{}, {}};
    for (const auto& r : ranges) {
        std::uint64_t hits = 0;
        for (auto u = r.first; u < r.first + r.second; ++u) {
            if (u % stride == phase) hits += latency[u] < 440;
        }
        out.first.push_back(hits);
    }
    for (const auto& r : ranges) {
        std::uint64_t count = 0;
        for (auto u = r.first; u < r.first + r.second; ++u) count += u % stride == phase;
        out.second.push_back(count);
    }
    return out;
}

// Enumerate the exact same observed indices. Counts are obtained from
// interval arithmetic; no measured unit or hit/miss datum is removed.
__attribute__((noinline)) Counts stepped_counts(const Ranges& ranges,
    const std::vector<std::uint16_t>& latency, std::uint64_t stride, std::uint64_t phase) {
    Counts out{{}, {}};
    for (const auto& r : ranges) {
        const auto end = r.first + r.second;
        const auto first = r.first + (phase + stride - r.first % stride) % stride;
        std::uint64_t hits = 0;
        for (auto u = first; u < end; u += stride) hits += latency[u] < 440;
        out.first.push_back(hits);
        out.second.push_back(first < end ? 1 + (end - 1 - first) / stride : 0);
    }
    return out;
}

int count_bench(const char* input) {
    std::ifstream file(input);
    std::uint64_t units, stride, repeats, count;
    file >> units >> stride >> repeats >> count;
    Ranges ranges(count);
    for (auto& r : ranges) file >> r.first >> r.second;
    std::vector<std::uint16_t> latency(units);
    for (std::uint64_t u = 0; u < units; ++u) latency[u] = (u * 109 + 17) % 100 < 3 ? 700 : 240;
    for (std::uint64_t phase = 0; phase < stride; ++phase) {
        if (old_counts(ranges, latency, stride, phase) != stepped_counts(ranges, latency, stride, phase))
            throw std::runtime_error("Non-equivalent count outputs");
    }
    // Also check narrow ranges and every phase, including empty intersections.
    Ranges narrow{{0,1}, {1,1}, {3,5}, {11,19}, {32,2}, {91,7}};
    for (std::uint64_t s : {1u,2u,3u,16u,64u,256u})
        for (std::uint64_t p = 0; p < s; ++p)
            if (old_counts(narrow, latency, s, p) != stepped_counts(narrow, latency, s, p))
                throw std::runtime_error("Narrow-range count mismatch");
    volatile std::uint64_t sink = 0;
    auto start = Clock::now();
    for (std::uint64_t i = 0; i < repeats; ++i) {
        const auto c = old_counts(ranges, latency, stride, i % stride);
        for (auto n : c.first) sink += n;
    }
    const double before = std::chrono::duration<double>(Clock::now() - start).count();
    start = Clock::now();
    for (std::uint64_t i = 0; i < repeats; ++i) {
        const auto c = stepped_counts(ranges, latency, stride, i % stride);
        for (auto n : c.first) sink += n;
    }
    const double after = std::chrono::duration<double>(Clock::now() - start).count();
    std::cout << "{\"equivalent\":true,\"old_seconds\":" << before
              << ",\"stepped_seconds\":" << after << ",\"repeats\":" << repeats
              << ",\"speedup\":" << before/after << ",\"sink\":" << sink << "}\n";
    return 0;
}
'''

HASH_MAIN = r'''
int main(int argc, char** argv) {
    std::cout.precision(12);
    if (std::string(argv[1]) == "counts") return count_bench(argv[2]);
    std::ifstream input(argv[2], std::ios::binary);
    input.seekg(92);
    Sha256 hasher;
    std::vector<char> buffer(1 << 20);
    std::uint64_t bytes = 0;
    double read_seconds = 0, hash_seconds = 0;
    auto start = Clock::now();
    while (input) {
        auto phase = Clock::now();
        input.read(buffer.data(), buffer.size());
        const auto got = input.gcount();
        read_seconds += std::chrono::duration<double>(Clock::now() - phase).count();
        phase = Clock::now();
        if (got > 0) { hasher.update(buffer.data(), got); bytes += got; }
        hash_seconds += std::chrono::duration<double>(Clock::now() - phase).count();
    }
    const auto digest = to_hex(hasher.digest());
    std::cout << "{\"bytes\":" << bytes << ",\"read_seconds\":" << read_seconds
              << ",\"hash_seconds\":" << hash_seconds << ",\"total_seconds\":"
              << std::chrono::duration<double>(Clock::now() - start).count()
              << ",\"sha256\":\"" << digest << "\"}\n";
}
'''


def timings(root: Path) -> list[dict]:
    result = []
    for path in sorted(root.glob("trials/*/*/t000/result.json")):
        trial = read_json(path)
        summary = read_json(Path(trial["gpu_summary"]))
        events, logs = {}, []
        for log in Path(trial["gpu_summary"]).parent.rglob("harness.log"):
            text = log.read_text(errors="replace")
            logs.append(text)
            for line in text.splitlines():
                match = re.search(r"GPU_M2D_EVENT,event=([^,]+).*?wall_time_ns=(\d+)", line)
                if match:
                    events.setdefault(match[1], int(match[2]))
        def delta(a, b):
            return (events[b] - events[a]) / 1e9 if a in events and b in events else None
        row = dict(model=trial["model"], level=trial["level"]["level"], outcome=trial["outcome"],
            total_seconds=(summary["ended_wall_time_ns"] - summary["started_wall_time_ns"]) / 1e9,
            startup_seconds=(events["PROCESS_READY"] - summary["started_wall_time_ns"]) / 1e9,
            deserialize_context_bindings_seconds=delta("CONTEXT_BEGIN", "BINDINGS_READY"),
            clean_10k_seconds=delta("CLEAN_PASS_BEGIN", "CLEAN_PASS_END"),
            l2_pass_seconds=delta("L2_PROBE_PASS_BEGIN", "L2_PROBE_PASS_END"),
            gate_plan_seconds=delta("CAMPAIGN_GATE_WAIT", "TRIAL_BEGIN"),
            fault_trial_seconds=delta("TRIAL_BEGIN", "TRIAL_END"))
        for line in "\n".join(logs).splitlines():
            if line.startswith("GPU_M2D_L2_PROBE_PASS"):
                row["l2_gpu_inference_seconds"] = float(re.search(r"infer_ms_total=(\S+)", line)[1]) / 1000
                row["l2_gpu_probe_seconds"] = float(re.search(r"probe_ms_mean=(\S+)", line)[1]) * 10
        result.append(row)
    return result


def projection(root: Path, report: dict) -> dict:
    """Explicit endpoint scenario, using measured microbenchmarks, not a GPU run."""
    digest = report["hash_microbenchmark"]
    saved_hash = digest["portable"]["total_seconds"] - digest["optimized"]["total_seconds"]
    count_saved = {r["model"]: (r["old_seconds"] - r["stepped_seconds"]) * 10000 / r["repeats"]
                   for r in report["count_microbenchmarks"]}
    readiness = read_json(root / "checkpoints/readiness.json")
    estimates = []
    for model in MODELS:
        checks = [r for r in readiness["checks"] if r["model"] == model]
        projected = []
        for check in checks:
            audit = next(r for r in report["checkpoint_timings"]
                         if r["model"] == model and r["level"] == check["level"])
            cpu_residual = max(0, (audit["l2_pass_seconds"] or 0) -
                audit.get("l2_gpu_inference_seconds", 0) - audit.get("l2_gpu_probe_seconds", 0))
            saved_counts = min(count_saved[model], cpu_residual)
            diagnostic = max(0, check["diagnostic_seconds"] - 2 * saved_hash) if check["diagnostic_seconds"] else 0
            projected.append(max(0, check["gpu_process_seconds"] - saved_hash - saved_counts) + diagnostic)
        avg_cpu = sum(r["host_dram_generation_seconds"] for r in checks) / 2
        estimates.append(dict(model=model, count_time_saved_per_10k_seconds=count_saved[model],
            projected_endpoint_seconds=projected,
            projected_average_days=max(sum(projected) / 2, avg_cpu / 4) * 700 / 86400,
            projected_slow_endpoint_days=max(max(projected),
                max(r["host_dram_generation_seconds"] for r in checks) / 4) * 700 / 86400))
    return dict(status="MICROBENCHMARK_EXTRAPOLATION_NOT_END_TO_END_MEASURED",
        hash_seconds_saved_per_trial=saved_hash, hash_saved_hours_over_4200=saved_hash * 4200 / 3600,
        per_model=estimates, endpoint_average_days=sum(r["projected_average_days"] for r in estimates),
        slower_endpoint_days=sum(r["projected_slow_endpoint_days"] for r in estimates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cpu-bench", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "performance_audit"
    out.mkdir(exist_ok=True)
    report = dict(checkpoint_timings=timings(root), formal_experiment_started=False,
                  production_code_changed=False)
    if args.cpu_bench:
        source = (PROJECT / "apps/resnet50_int8_g1_5.cpp").read_text()
        portable_sha = source[source.index("class Sha256 {"):source.index("std::array<unsigned char, 32> sha256_file")]
        cpp, binary = out / "cpu_bench.cpp", out / "cpu_bench"
        cpp.write_text(BENCH + portable_sha + HASH_MAIN)
        subprocess.run(["/usr/bin/c++", "-O3", "-DNDEBUG", "-std=c++17", str(cpp), "-o", str(binary)], check=True)
        count_results = []
        for model in MODELS:
            map_path = next((root / "trials" / model / "L1/t000/gpu").glob(
                "run_*/segment_000/g1_5_l2_residency.json"))
            residency = read_json(map_path)
            case = out / f"{model}.txt"
            case.write_text(f"{residency['units']} {residency['stride']} 128 {len(residency['ranges'])}\n" +
                "".join(f"{r['first_unit']} {r['units']}\n" for r in residency["ranges"]))
            bench = json.loads(subprocess.check_output([str(binary), "counts", str(case)], text=True))
            count_results.append(dict(model=model, stride=residency["stride"], **bench))
            print(json.dumps(count_results[-1]), flush=True)
        report["count_microbenchmarks"] = count_results
        path = next((root / "trials/resnet50/L1/t000/gpu").glob("run_*/segment_000/harness.log"))
        cache = Path(re.search(r"image-cache: HIT (\S+) \(", path.read_text())[1])
        portable = json.loads(subprocess.check_output([str(binary), "hash", str(cache)], text=True))
        fast = hashlib.sha256()
        read_seconds = hash_seconds = 0
        started = time.perf_counter()
        with cache.open("rb") as stream:
            header = stream.read(92)
            while True:
                phase = time.perf_counter()
                block = stream.read(1 << 20)
                read_seconds += time.perf_counter() - phase
                if not block:
                    break
                phase = time.perf_counter()
                fast.update(block)
                hash_seconds += time.perf_counter() - phase
        require_digest = portable["sha256"] == fast.hexdigest() == header[60:92].hex()
        if not require_digest:
            raise RuntimeError("Portable/optimized/stored SHA256 differ")
        report["hash_microbenchmark"] = dict(cache=str(cache), bytes=cache.stat().st_size - 92,
            portable=portable, optimized=dict(read_seconds=read_seconds, hash_seconds=hash_seconds,
                total_seconds=time.perf_counter() - started, sha256=fast.hexdigest()),
            all_three_digests_equal=True)
        report["source_sha256"] = {str(p): sha(p) for p in (
            PROJECT / "apps/resnet50_int8_g1_5.cpp", PROJECT / "src/injector/l2_probe.cu", cpp)}
        report["optimization_projection"] = projection(root, report)
    atomic_json(out / "runtime_profile.json", report)
    print(f"Runtime audit saved to {out / 'runtime_profile.json'}", flush=True)


if __name__ == "__main__":
    main()
