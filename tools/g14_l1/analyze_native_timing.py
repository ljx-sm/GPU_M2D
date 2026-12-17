"""Summarize the initial convolution and full launch span from a CUDA trace."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


def summarize(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        launches = conn.execute("""
            SELECT k.start, k.end, k.streamId, s.value, k.sharedMemoryExecuted
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id
            ORDER BY k.start
        """).fetchall()
    if len(launches) != 9 * 57:
        raise RuntimeError(f"expected nine launches of the 57-kernel inference, got {len(launches)} kernels")
    groups = [launches[i:i + 57] for i in range(0, len(launches), 57)]
    name = "sm80_trt_conv_act_pool_v3_tile_rows_4_tile_cols_120_execute_kernel_trt"
    signatures = [[row[3] for row in group] for group in groups]
    if signatures[0][1] != name or any(s != signatures[0] for s in signatures[1:]):
        raise RuntimeError("TensorRT launch order changed")
    partitions = [row[4] for row in groups[0]]
    valid_partitions = {size * 1024 for size in (0, 8, 16, 32, 64, 100)}
    if not set(partitions) <= valid_partitions or any(
        [row[4] for row in group] != partitions for group in groups
    ):
        raise RuntimeError("missing or inconsistent Ada shared-memory partitions")
    rows = []
    for index, group in enumerate(groups):
        if len({r[2] for r in group}) != 1 or any(a[1] > b[0] for a, b in zip(group, group[1:])):
            raise RuntimeError("overlapping kernels or multiple streams in the inference")
        local = group[1][1] - group[1][0]
        span = group[-1][1] - group[0][0]
        rows.append(dict(image_pass=index, first_convolution_ns=local, total_span_ns=span,
                         selected_fraction=local / span))
    return dict(selected_kernel=name, measured_intervals=rows,
                warm_median_ns=statistics.median(r["total_span_ns"] for r in rows[1:]),
                warm_kernel_median_ns=statistics.median(r["first_convolution_ns"] for r in rows[1:]),
                warm_median_fraction=statistics.median(r["selected_fraction"] for r in rows[1:]),
                shared_memory_partition_bytes_by_launch=partitions,
                native_fraction_by_launch=[
                    statistics.median((group[i][1] - group[i][0]) / rows[j]["total_span_ns"]
                                      for j, group in enumerate(groups) if j)
                    for i in range(57)
                ])


def coverage(inventory, fractions):
    policy_file = Path(__file__).with_name("resnet50_pool_control_opcodes.txt")
    policy = dict((opcode, (int(width), kind))
                  for opcode, width, kind in (line.split() for line in policy_file.read_text().splitlines()
                                              if line.strip() and not line.startswith("#")))
    functions = defaultdict(set)
    operations = defaultdict(set)
    for line in inventory.read_text().splitlines():
        kind, launch, *fields = line.split("\t")
        if kind == "member":
            functions[int(launch)].add(int(fields[0]))
        elif kind == "memory":
            space, opcode, width, _, _, function = fields
            operations[int(function)].add((space, opcode, int(width)))
    if set(functions) != set(range(1, len(fractions) + 1)):
        raise ValueError("memory inventory does not cover the profile's launch list")

    def supported(space, op, size):
        if space in ("SHARED", "CONSTANT"):
            return True
        if space == "GLOBAL":
            return op in policy and policy[op][0] == size
        return (space == "GLOBAL_TO_SHARED" and op in
                ("LDGSTS.E.BYPASS.LTC128B.128", "LDGSTS.E.LTC128B.128") and size == 16)

    blocked, eligible = {}, []
    blockers = Counter()
    for launch, members in sorted(functions.items()):
        refused = sorted({op for function in members for op in operations[function]
                          if not supported(*op)})
        if refused:
            blocked[launch] = refused
            blockers.update(op for _, op, _ in refused)
        else:
            eligible.append(launch)
    return dict(eligible_launches=eligible, blocked_launches=blocked,
                blocker_kernel_counts=blockers,
                eligible_median_fraction=sum(fractions[i - 1] for i in eligible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    current = summarize(args.database)
    if args.inventory:
        current["static_coverage"] = coverage(args.inventory, current["native_fraction_by_launch"])
    with args.output.open("x") as out:
        json.dump(current, out, indent=2)
        out.write("\n")
    for key in ("warm_median_ns", "warm_kernel_median_ns", "warm_median_fraction"):
        print(key, current[key])


if __name__ == "__main__":
    main()
