"""Estimate ResNet-50's scoped L1 exposure from the timed trace and native launch durations."""
import argparse
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path

from model import ASYNC_READ, Access, LOAD, RECORD, STORE, allocation_ranges, replay, require


SRAM_BERS = (1e-6, 5e-6, 1e-5, 3e-5, 5e-5, 7e-5, 1e-4)


def iter_records(source):
    while packet := source.read(RECORD.size * 4096):
        yield from (Access(*row) for row in RECORD.iter_unpack(packet))


def read_records(path):
    with path.open("rb") as source:
        yield from iter_records(source)


def analyze_launch(records, ranges, geometry):
    sector_bytes, sets, ways = geometry
    loaded = defaultdict(set)
    stores = set()
    async_targets = set()
    for row in records:
        tag = row.address // sector_bytes
        if row.kind in (LOAD, ASYNC_READ):
            loaded[(row.sm, tag % sets)].add(tag)
            if row.kind == ASYNC_READ:
                async_targets.add((row.sm, tag))
        elif row.kind == STORE:
            stores.add(tag)
    periods, duration = replay(records, sector_bytes, sets, ways)
    exposure, count, reuse = 0, 0, 0
    for line in periods:
        tag = line.base // sector_bytes
        if tag in stores or (line.sm, tag) in async_targets or len(loaded[(line.sm, tag % sets)]) > ways:
            continue
        if not any(lo <= line.base and line.base + sector_bytes <= hi for lo, hi in ranges):
            continue
        exposure += 8 * sector_bytes * (line.end - line.start)
        count += 1
        reuse += any(access.tick > line.start for access in line.reads)
    return dict(accesses=len(records), residence_periods=count, periods_with_later_load=reuse,
                bit_ticks=exposure, traced_span_ticks=duration,
                average_in_scope_bits=exposure / duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("native_profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    registry = args.checkpoint / "check_allocations.csv"
    with registry.open(newline="") as stream:
        ids = [row["allocation_id"] for row in csv.DictReader(stream) if
               row["active_at_injection"] == "1" and row["semantic_label"] != "G8_L2_PROBE_OUTPUT"]
    ranges = allocation_ranges(registry, ids)
    native = json.loads(args.native_profile.read_text())
    launch_fractions = native["native_fraction_by_launch"]
    geometry = 32, 64, 16
    results = {}
    for launch, group in groupby(read_records(args.checkpoint / "trace.bin"), key=lambda row: row.launch):
        require(1 <= launch <= len(launch_fractions) and launch not in results,
                "trace must be grouped by valid launch")
        row = analyze_launch(list(group), tuple(ranges.values()), geometry)
        row["native_inference_fraction"] = launch_fractions[launch - 1]
        row["weighted_effective_bits"] = row["average_in_scope_bits"] * row["native_inference_fraction"]
        results[launch] = row
    require(bool(results), "trace is empty")
    effective = sum(row["weighted_effective_bits"] for row in results.values())
    out = dict(overall_eligible_bits_estimate=effective, launch_count=len(results),
               launches_with_nonzero_exposure=sum(row["bit_ticks"] > 0 for row in results.values()),
               diagnostic_rounded_budgets={str(ber): round(ber * effective) for ber in SRAM_BERS},
               geometry=dict(sector_bytes=geometry[0], sets=geometry[1], ways=geometry[2]),
               basis="Completion-clock reference, read-only modeled non-evicting sets, native launch weighting",
               per_launch=results)
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in out.items() if key != "per_launch"}, indent=2))


if __name__ == "__main__":
    main()
