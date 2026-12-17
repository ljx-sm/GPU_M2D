"""Pair GPU memory traces with input-specific CUPTI timings and source budgets."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
import subprocess
import tempfile

from model import allocation_ranges
from profile_model_paths import MODELS, PROJECT
from scoped_exposure import SRAM_BERS


def native_measurements(folder, kernels, image_count):
    with sqlite3.connect((folder / "native.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT k.start, k.end, k.sharedMemoryExecuted,
                   k.gridX*k.gridY*k.gridZ, k.blockX*k.blockY*k.blockZ, n.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON k.mangledName=n.id
            WHERE streamId = (SELECT streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start DESC LIMIT 1)
            ORDER BY k.start
        """).fetchall()
    n = len(kernels)
    log = (folder / "native.log").read_text()
    if len(rows) != n * 9 * image_count or log.count("M2D_L1_CLEAN_CONTROL_VERIFIED") != image_count:
        raise ValueError(f"{folder.name}: native timing lacks verified per-image repetitions")
    expected = [(k["shared_kib_per_sm"] * 1024, k["threads"], k["kernel"]) for k in kernels]
    groups = [rows[i:i+n] for i in range(0, len(rows), n)]
    launch_dimensions = [row[3:5] for row in groups[0]]
    for group in groups:
        if ([(k[2], k[3]*k[4], k[5]) for k in group] != expected or
                [row[3:5] for row in group] != launch_dimensions or
                any(a[1] > b[0] for a, b in zip(group, group[1:]))):
            raise ValueError(f"{folder.name}: native launch signature changed")
    blocks = [row[3] for row in groups[0]]
    fractions = []
    for i in range(image_count):
        warm = groups[i*9+1:i*9+9]
        spans = [group[-1][1] - group[0][0] for group in warm]
        fractions.append([median((group[k][1] - group[k][0]) / span
                                for group, span in zip(warm, spans)) for k in range(n)])
    return fractions, blocks


def capture_counts(folder, kernels, scope, image_count):
    sections = re.split(r"^M2D_L1_MEASURE_IMAGE (\d+)\n", (folder / "capture.log").read_text(), flags=re.M)
    output = {}
    expected = [(k["launch"], k["threads"], k["kernel"]) for k in kernels]
    for i, log in zip(sections[1::2], sections[2::2]):
        image = int(i)
        actual = [(int(rank), int(threads), name) for rank, threads, name in
                  re.findall(r"^M2D_L1_MEASURE_LAUNCH (\d+) (\d+) (.+)$", log, re.M)]
        measured = [(int(k), int(n)) for k, n in
                    re.findall(r"^M2D_L1_MEASURE_RECORDS launch=(\d+) count=(\d+)$", log, re.M)]
        if (actual != expected or [k for k, _ in measured] != scope or
                f"M2D_L1_REFERENCE_NEUTRAL image={image}\n" not in log or image in output):
            raise ValueError(f"{folder.name}: incomplete or non-neutral trace for image {image}")
        output[image] = dict(measured)
    if list(output) != list(range(image_count)):
        raise ValueError(f"{folder.name}: missing trace images")
    return output


def replay(folder, image, kernels, counts, fractions, blocks, scope, binary):
    registry = folder / f"measure.{image}_allocations.csv"
    with registry.open(newline="") as table:
        ids = [r["allocation_id"] for r in csv.DictReader(table)
               if r["active_at_injection"] == "1" and r["semantic_label"] != "G8_L2_PROBE_OUTPUT"]
    allocations = sorted(allocation_ranges(registry, ids).values())
    with tempfile.NamedTemporaryFile(mode="w") as config:
        for k in kernels:
            config.write(f'k {k["launch"]} {(128 - k["shared_kib_per_sm"]) // 2} {k["threads"]}\n')
        for lo, hi in allocations:
            config.write(f"r {lo} {hi}\n")
        config.flush()
        with subprocess.Popen(["zstd", "-q", "-dc", folder / f"trace.{image}.bin.zst"],
                              stdout=subprocess.PIPE) as decoder:
            stdout = subprocess.check_output([binary, config.name], stdin=decoder.stdout, text=True)
            if decoder.wait():
                raise OSError(f"{folder.name}: corrupt trace archive for image {image}")
    rows = {}
    changed_counts = []
    for line in stdout.splitlines():
        rank, count, span, all_bit_ticks, registered_bit_ticks, load, _, store, cached, nonallocating = map(int, line.split())
        if counts.get(rank) != count or rank in rows:
            raise ValueError(f"{folder.name}: replay count mismatch in launch {rank}")
        old = kernels[rank-1]["traffic"]
        if load + nonallocating != old["global_load"]["lanes"] or cached != (
            old["async_cached"]["lanes"] + old["async_unclassified"]["lanes"]
        ):
            changed_counts.append(rank)
        scale = fractions[rank-1] / span
        rows[rank] = dict(registered_bits=registered_bit_ticks * scale, all_bits=all_bit_ticks * scale,
                          launch_records=count, ordinary_loads=load + nonallocating,
                          cached_async_loads=cached, stores=store, trace_span=span)
    if list(rows) != [rank for rank, count in counts.items() if count]:
        raise ValueError(f"{folder.name}: unexpected replay launch coverage")
    capacity = [(128-k["shared_kib_per_sm"])*1024*8*min(128,b) for k,b in zip(kernels,blocks)]
    covered_ceiling = math.fsum(fractions[i-1]*capacity[i-1] for i in scope["selected"])
    omitted_ceiling = math.fsum(fractions[int(i)-1]*capacity[int(i)-1] for i in scope["blocked"])
    total = math.fsum(row["registered_bits"] for row in rows.values())
    kernel_time = math.fsum(fractions)
    partitions = {size: math.fsum(f for f,k in zip(fractions,kernels)
                                 if 128-k["shared_kib_per_sm"] == size)/kernel_time
                  for size in (28, 64, 96, 112, 120, 128)}
    if total > covered_ceiling:
        raise ValueError(f"{folder.name}: estimated occupancy exceeded capacity")
    return dict(image=image, registered_bits=total, modeled_capacity_bits=covered_ceiling,
                omitted_launch_ceiling_bits=omitted_ceiling, recorded_accesses=sum(counts.values()),
                native_kernel_time_covered=math.fsum(fractions[i-1] for i in scope["selected"])/kernel_time,
                native_kernel_fractions=fractions, native_partition_time_fractions=partitions,
                source_flips_per_trial={str(ber): round(total*ber) for ber in SRAM_BERS},
                trace_load_count_changes_vs_initial_profile=changed_counts, by_launch=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = parser.parse_args()
    selection = json.loads((args.root/"sample_selection.json").read_text())
    image_count = len(selection["labels"])
    metadata = {x["model"]: x["kernels"] for x in json.loads((args.reference/"summary.json").read_text())["models"]}
    for model in args.models:
        folder = args.root/model
        kernels = metadata[model]
        scope = json.loads((folder/"scope.json").read_text())
        fractions, blocks = native_measurements(folder, kernels, image_count)
        counts = capture_counts(folder, kernels, scope["selected"], image_count)
        results = []
        for i in range(image_count):
            data = replay(folder, i, kernels, counts[i], fractions[i], blocks, scope, args.binary)
            data.update(evaluation_index=selection["evaluation_indices"][i], label=int(selection["labels"][i]))
            results.append(data)
            print(model, data["evaluation_index"], round(data["registered_bits"]/2**23, 5),
                  data["source_flips_per_trial"]["0.0001"], data["trace_load_count_changes_vs_initial_profile"],
                  flush=True)
        with (folder/"multi_image_exposure.json").open("w") as output:
            json.dump(dict(model=model, covered_launches=len(scope["selected"]), launches=len(kernels),
                           omitted_launches=scope["blocked"], images=results), output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
