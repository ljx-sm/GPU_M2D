"""Compute native-time-weighted L1 exposure from the streamed per-SM traces."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
import subprocess

from model import ASYNC_READ, LOAD, LOOKUP_ONLY, RECORD, allocation_ranges, replay
from prepare_sparse import launch_geometries
from profile_model_paths import MODELS
from scoped_exposure import SRAM_BERS, iter_records, read_records


def capture_records(raw, archive):
    if raw.is_file():
        yield from read_records(raw)
        return
    with subprocess.Popen(["zstd", "-q", "-dc", archive], stdout=subprocess.PIPE) as decoder:
        yield from iter_records(decoder.stdout)
        if decoder.wait():
            raise OSError(f"Cannot decompress {archive}")


def native_fractions(folder, kernels):
    with sqlite3.connect((folder / "native.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT start, end, gridX * gridY * gridZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE streamId = (SELECT streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start DESC LIMIT 1)
            ORDER BY start
        """).fetchall()
    count = len(kernels)
    if len(rows) != 9 * count:
        raise ValueError(f"{folder.name}: unexpected native launch count")
    groups = [rows[i:i + count] for i in range(count, len(rows), count)]
    spans = [group[-1][1] - group[0][0] for group in groups]
    return (
        [median((group[i][1] - group[i][0]) / span
                for group, span in zip(groups, spans)) for i in range(count)],
        [row[2] for row in groups[0]],
    )


def observed_records(folder, expected, kernels):
    log = (folder / "capture.log").read_text()
    if "M2D_L1_REFERENCE_NEUTRAL image=0" not in log:
        raise ValueError(f"{folder.name}: capture output neutrality was not verified")
    actual = [(int(rank), int(threads), kernel) for rank, threads, kernel in
              re.findall(r"^M2D_L1_MEASURE_LAUNCH (\d+) (\d+) (.+)$", log, re.M)]
    if actual != [(row["launch"], row["threads"], row["kernel"]) for row in kernels]:
        raise ValueError(f"{folder.name}: traced launch order differs from native baseline")
    measured = list(re.findall(r"^M2D_L1_MEASURE_RECORDS launch=(\d+) count=(\d+)$", log, re.M))
    counts = {int(rank): int(count) for rank, count in measured}
    if list(counts) != expected or len(measured) != len(counts):
        raise ValueError(f"{folder.name}: capture omitted or duplicated selected launches")
    return counts


def analyze(folder, reference, kernels):
    trace = Path((folder / "trace_path.txt").read_text().strip())
    registry = folder / "measure_allocations.csv"
    scope = json.loads((folder / "scope.json").read_text())
    selected = scope["selected"]
    counts = observed_records(folder, selected, kernels)
    if trace.is_file() and trace.stat().st_size != sum(counts.values()) * RECORD.size:
        raise ValueError(f"{folder.name}: raw trace length does not match the verified count")
    with registry.open(newline="") as source:
        ids = [row["allocation_id"] for row in csv.DictReader(source)
               if row["active_at_injection"] == "1" and row["semantic_label"] != "G8_L2_PROBE_OUTPUT"]
    ranges = sorted(allocation_ranges(registry, ids).values())
    starts = [lo for lo, _ in ranges]
    fractions, blocks = native_fractions(reference, kernels)
    geometries = launch_geometries(dict(
        native_fraction_by_launch=fractions,
        shared_memory_partition_bytes_by_launch=[row["shared_kib_per_sm"] * 1024 for row in kernels],
    ))
    results = {}
    archive = folder / "reference.bin.zst"
    for launch, group in groupby(capture_records(trace, archive), key=lambda access: access.launch):
        sector, sets, ways = geometries[launch - 1]
        bits_ticks = registered_ticks = 0
        observed = Counter()

        def checked_records():
            for access in group:
                observed[access.kind] += 1
                yield access

        def emit(line):
            nonlocal bits_ticks, registered_ticks
            duration = (line.end - line.start) * sector * 8
            bits_ticks += duration
            index = bisect_right(starts, line.base) - 1
            if index >= 0 and line.base + sector <= ranges[index][1]:
                registered_ticks += duration

        _, span = replay(checked_records(), sector, sets, ways, on_close=emit)
        previous = kernels[launch - 1]["traffic"]
        expected_async = previous["async_cached"]["lanes"] + previous["async_unclassified"]["lanes"]
        if (launch in results or counts.get(launch) != observed.total() or
                observed[ASYNC_READ] != expected_async or
                observed[LOAD] + observed[LOOKUP_ONLY] != previous["global_load"]["lanes"]):
            raise ValueError(f"{folder.name}: launch {launch} did not match reference load counts: {observed}")
        scale = fractions[launch - 1] / span
        results[launch] = dict(native_span_fraction=fractions[launch - 1], recorded_accesses=counts[launch],
                               trace_ticks=span, max_l1_bytes_per_sm=sector * sets * ways,
                               all_bits=bits_ticks * scale, registered_bits=registered_ticks * scale,
                               records_by_kind=observed)
    if list(results) != [k for k, v in counts.items() if v]:
        raise ValueError(f"{folder.name}: recorded launch order did not match")
    for launch, count in counts.items():
        previous = kernels[launch - 1]["traffic"]
        if not count and any(previous[key]["lanes"] for key in ("global_load", "async_cached", "async_unclassified")):
            raise ValueError(f"{folder.name}: selected launch {launch} reported no observed loads")
    total = math.fsum(row["registered_bits"] for row in results.values())
    unmeasured_ceiling = 0
    for k in scope["blocked"]:
        i = int(k) - 1
        unmeasured_ceiling += fractions[i] * min(128, blocks[i]) * math.prod(geometries[i]) * 8
    return dict(model=folder.name, launches=len(fractions), captured_launches=len(selected),
                native_inference_span_covered=math.fsum(fractions[k - 1] for k in selected),
                native_kernel_time_covered=math.fsum(fractions[k - 1] for k in selected) / math.fsum(fractions),
                registered_bits=total, all_observed_bits=math.fsum(row["all_bits"] for row in results.values()),
                unmeasured_launch_ceiling_bits=unmeasured_ceiling, recorded_accesses=sum(counts.values()),
                process_allocations=registry.name, trace_archive_source=str(trace),
                source_flips_per_trial={str(ber): round(ber * total) for ber in SRAM_BERS},
                blocked=scope["blocked"], by_launch=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS[1:])
    args = parser.parse_args()
    models = {item["model"]: item for item in json.loads((args.reference / "summary.json").read_text())["models"]}
    for model in args.models:
        folder = args.output / model
        report = analyze(folder, args.reference / model, models[model]["kernels"])
        (folder / "exposure.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "by_launch"}), flush=True)


if __name__ == "__main__":
    main()
