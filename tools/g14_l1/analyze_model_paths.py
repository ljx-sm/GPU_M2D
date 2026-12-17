"""Join each model's native kernel trace to its NVBit memory-path counts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

from profile_model_paths import MODELS


PATHS = ("async_bypass", "async_cached", "async_unclassified", "shared_read", "global_load")
CACHED_ASYNC = {"LDGSTS.E.LTC128B", "LDGSTS.E.LTC128B.64", "LDGSTS.E.LTC128B.128"}
BYPASS_ASYNC = {"LDGSTS.E.BYPASS.128", "LDGSTS.E.BYPASS.LTC128B.128"}


def read_inventory(path):
    launches, members, instructions, traffic = {}, defaultdict(set), defaultdict(set), defaultdict(dict)
    for line in path.read_text().splitlines():
        record, launch, *fields = line.split("\t")
        launch = int(launch)
        if record == "launch":
            launches[launch] = fields[1], int(fields[0])
        elif record == "member":
            members[launch].add(int(fields[0]))
        elif record == "memory":
            space, opcode, _, _, _, function = fields
            if space == "GLOBAL_TO_SHARED":
                instructions[int(function)].add(opcode)
        elif record == "traffic":
            category, lanes, sms = fields
            traffic[launch][category] = dict(lanes=int(lanes), sms=int(sms))
    static = {k: sorted({op for i in members[k] for op in instructions[i]}) for k in launches}
    if list(launches) != list(range(1, len(launches) + 1)) or not launches:
        raise ValueError(f"empty or noncontiguous inventory at {path}")
    return launches, static, traffic


def analyze(folder, traffic_name):
    with sqlite3.connect((folder / "native.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT k.start, k.end, k.streamId, k.sharedMemoryExecuted,
                   k.staticSharedMemory, k.dynamicSharedMemory, n.value,
                   k.gridX * k.gridY * k.gridZ * k.blockX * k.blockY * k.blockZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON k.mangledName = n.id
            ORDER BY k.start
        """).fetchall()
    # TensorRT context initialization can issue computeOffsets on a
    # separate stream before the first inference. Use the inference stream.
    if rows:
        stream = rows[-1][2]
        initialization = [row for row in rows if row[2] != stream]
        rows = [row for row in rows if row[2] == stream]
        if any(row[1] > rows[0][0] or "computeOffsetsKernel" not in row[6] for row in initialization):
            raise ValueError(f"unexpected secondary stream for {folder.name}")
    if not rows or len(rows) % 9 or "M2D_L1_CLEAN_CONTROL_VERIFIED" not in (folder / "native.log").read_text():
        raise ValueError(f"{folder.name} lacks nine verified native passes")
    count = len(rows) // 9
    groups = [rows[i:i + count] for i in range(0, len(rows), count)]
    launches = {i: row[6:8] for i, row in enumerate(groups[0], 1)}
    for group in groups:
        if [row[6:8] for row in group] != list(launches.values()):
            raise ValueError(f"native and NVBit launch signatures differ for {folder.name}")
        if len({r[2] for r in group}) != 1 or any(a[1] > b[0] for a, b in zip(group, group[1:])):
            raise ValueError(f"unexpected overlapping launches for {folder.name}")
    static, traffic = {}, {}
    for path in (folder / "inventory.tsv", traffic_name):
        if not path.is_file():
            continue
        counts, inventory, running = read_inventory(path)
        if (counts != launches or (static and static != inventory) or
                "M2D_L1_REFERENCE_NEUTRAL" not in path.with_suffix(".log").read_text()):
            raise ValueError(f"inventory does not match verified launch signatures for {folder.name}")
        static = inventory
        if path == traffic_name:
            if any(set(running[k]) != set(PATHS) for k in launches):
                raise ValueError(f"missing dynamic counters for {folder.name}")
            traffic = running
    partition_launches, partition_ns = Counter(), Counter()
    lane_totals, dynamic_launches = Counter(), Counter()
    recovered_cached = 0
    bypass_ns = 0
    kernel_rows = []
    for index, rank in enumerate(launches):
        _, _, _, shared, block_static, block_dynamic, kernel, threads = groups[0][index]
        if shared not in {size * 1024 for size in (0, 8, 16, 32, 64, 100)} or any(
            group[index][3:6] != (shared, block_static, block_dynamic) for group in groups
        ):
            raise ValueError(f"unstable shared partition in {folder.name} launch {rank}")
        for path, value in traffic.get(rank, {}).items():
            lane_totals[path] += value["lanes"]
            dynamic_launches[path] += value["lanes"] > 0
        kib = shared // 1024
        elapsed = sum(group[index][1] - group[index][0] for group in groups[1:])
        partition_launches[kib] += 1
        partition_ns[kib] += elapsed
        if rank in traffic and traffic[rank]["async_bypass"]["lanes"]:
            bypass_ns += elapsed
        if rank in traffic:
            other_async = set(static[rank]) - BYPASS_ASYNC - {"LDGSTS.E.LTC128B.128"}
            if other_async and other_async <= CACHED_ASYNC:
                recovered_cached += traffic[rank]["async_unclassified"]["lanes"]
        kernel_rows.append(dict(launch=rank, kernel=kernel, threads=threads, shared_kib_per_sm=kib,
                                max_l1_kib_per_sm=128 - kib, static_shared_bytes_per_block=block_static,
                                dynamic_shared_bytes_per_block=block_dynamic, native_total_ns=elapsed,
                                static_async_opcodes=static.get(rank), traffic=traffic.get(rank)))
    kernel_ns = sum(partition_ns.values())
    async_lanes = sum(lane_totals[path] for path in PATHS[:3])
    return dict(model=folder.name, launches=count, native_warm_repeats=8,
                shared_partition_launches=dict(sorted(partition_launches.items())),
                shared_partition_kernel_time_fraction={k: v / kernel_ns for k, v in sorted(partition_ns.items())},
                max_l1_time_weighted_kib_per_sm=sum((128 - k) * v for k, v in partition_ns.items()) / kernel_ns,
                static_async_bypass_launches=(
                    sum(any(".BYPASS." in op for op in ops) for ops in static.values()) if static else None
                ),
                dynamic_launches=dynamic_launches, predicated_lane_executions=lane_totals,
                native_time_fraction_of_dynamic_bypass_launches=bypass_ns / kernel_ns if traffic else None,
                async_bypass_lane_fraction=lane_totals["async_bypass"] / async_lanes if async_lanes else None,
                async_lanes_classified_from_narrow_cached_opcodes=recovered_cached if traffic else None,
                async_lanes_remaining_unclassified=lane_totals["async_unclassified"] - recovered_cached
                if traffic else None, kernels=kernel_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    models = [analyze(args.root / m, args.root / m / "traffic.tsv") for m in MODELS]
    report = dict(capacity_units="KiB per SM", timing="kernel duration, excluding gaps",
                  traffic_units="predicate-true lane instruction executions, not physical bytes",
                  models=models)
    (args.root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for model in models:
        print(json.dumps({key: value for key, value in model.items() if key != "kernels"}))


if __name__ == "__main__":
    main()
