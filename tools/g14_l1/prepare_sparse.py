"""Sample sparse timed L1 sources for a joint ResNet-50 segment."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
import random

from model import ASYNC_READ, GUARD, HEADER, LIVE, LOAD, STORE, allocation_ranges, replay, require
from scoped_exposure import read_records


SECTOR_BYTES, SETS = 32, 64
UNIFIED_SRAM_BYTES = 128 * 1024
MAX_READERS = 64


def launch_geometries(profile):
    fractions = profile["native_fraction_by_launch"]
    partitions = profile["shared_memory_partition_bytes_by_launch"]
    valid_partitions = {size * 1024 for size in (0, 8, 16, 32, 64, 100)}
    require(bool(fractions) and len(fractions) == len(partitions) and
            set(partitions) <= valid_partitions, "invalid native L1 partition profile")
    return [
        (SECTOR_BYTES, SETS, (UNIFIED_SRAM_BYTES - shared) // (SECTOR_BYTES * SETS))
        for shared in partitions
    ]


def source_pool(records, ranges, fractions, geometries, *, exposure=None):
    candidates, prefix = [], []
    cumulative = 0.0
    seen = set()
    for launch, batch in groupby(records, key=lambda row: row.launch):
        require(launch not in seen and 1 <= launch <= len(fractions), "unexpected reference launch")
        seen.add(launch)
        sector, sets, ways = geometries[launch - 1]
        traffic = defaultdict(set)
        loads = defaultdict(list)
        stores, async_targets = set(), set()
        rows = list(batch)
        for row in rows:
            base = row.address // sector * sector
            tag = base // sector
            if row.kind == STORE:
                stores.add(base)
            elif row.kind in (LOAD, ASYNC_READ):
                traffic[(row.sm, tag % sets)].add(base)
                if row.kind == ASYNC_READ:
                    async_targets.add((row.sm, base))
                else:
                    loads[(row.sm, base)].append(row)
        periods, span = replay(rows, sector, sets, ways)
        time_scale = fractions[launch - 1] / span
        all_bits = registered_bits = registered_async_bits = 0.0
        starting_budget = cumulative
        for line in periods:
            base = line.base
            has_async = (line.sm, base) in async_targets
            weight_per_byte = 8 * (line.end - line.start) * time_scale
            all_bits += sector * weight_per_byte
            if not any(lo <= base and base + sector <= hi for lo, hi in ranges):
                continue
            registered_bits += sector * weight_per_byte
            if has_async:
                registered_async_bits += sector * weight_per_byte
            if (base in stores or has_async or
                    len(traffic[(line.sm, base // sector % sets)]) > ways):
                continue
            readers = loads[(line.sm, base)]
            edges = {base, base + sector}
            for row in readers:
                edges.update((row.address, row.address + row.width))
            edges = sorted(edges)
            for low, high in zip(edges, edges[1:]):
                consuming = [row for row in readers if row.address <= low < row.address + row.width]
                if len(consuming) > MAX_READERS or len({r.thread // 32 for r in consuming}) != len(consuming):
                    continue
                weight = (high - low) * weight_per_byte
                if weight <= 0:
                    continue
                cumulative += weight
                prefix.append(cumulative)
                candidates.append((line.sm, launch, base, low, high, line.end - line.start, len(consuming)))
        if exposure is not None:
            exposure[launch] = dict(l1_capacity_bytes_per_sm=sector * sets * ways,
                                    all_bits=all_bits, registered_bits=registered_bits,
                                    registered_async_bits=registered_async_bits,
                                    eligible_bits=cumulative - starting_budget)
    require(bool(candidates), "no eligible L1 exposure")
    return candidates, prefix


def compact_plan(path, source, geometry):
    sector, sets, ways = geometry
    with path.open("xb") as output:
        output.write(HEADER.pack(b"M2DL1V5\0", sector, sets, ways, 1, 0, 1))
        output.write(GUARD.pack(source["base"], source["sm"], source["launch"]))
        output.write(LIVE.pack(source["address"], source["delay_ticks"], source["sm"],
                               source["launch"], source["bit"], 0, source["reference_readers"], 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("ber", type=float)
    parser.add_argument("trials", type=int)
    parser.add_argument("images", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("first_trial", type=int)
    args = parser.parse_args()
    require(0 <= args.ber <= 1 and args.trials > 0 and args.images > 0, "invalid sparse run parameters")
    with (args.work / "g1_5_allocations.csv").open(newline="") as stream:
        ids = [r["allocation_id"] for r in csv.DictReader(stream) if
               r["active_at_injection"] == "1" and r["semantic_label"] != "G8_L2_PROBE_OUTPUT"]
    ranges = allocation_ranges(args.work / "g1_5_allocations.csv", ids)
    profile = json.loads(args.profile.read_text())
    fractions = profile["native_fraction_by_launch"]
    geometries = launch_geometries(profile)
    exposure = {}
    candidates, prefix = source_pool(read_records(args.work / "l1_reference.bin"),
                                     tuple(ranges.values()), fractions, geometries, exposure=exposure)
    budget = round(args.ber * prefix[-1])
    require(budget <= args.images, "one source per image limit exceeded")
    scheduled = []
    with (args.work / "l1_schedule.csv").open("x") as index:
        index.write("trial_index,image_index\n")
        for trial in range(args.trials):
            rng = random.Random(f"g14-l1-v1-{args.seed}-{args.first_trial + trial}")
            for image in sorted(rng.sample(range(args.images), budget)):
                draw = min(bisect_right(prefix, rng.random() * prefix[-1]), len(candidates) - 1)
                sm, launch, base, low, high, time_ticks, readers = candidates[draw]
                source = dict(trial=trial, image=image, launch=launch, sm=sm, base=base,
                              address=rng.randrange(low, high), bit=rng.randrange(8),
                              delay_ticks=max(1, rng.randrange(time_ticks)), reference_readers=readers)
                compact_plan(args.work / f"trial_{trial}_image_{image}.l1plan", source,
                             geometries[launch - 1])
                index.write(f"{trial},{image}\n")
                scheduled.append(source)
    result = dict(ber=args.ber, trials=args.trials, images=args.images, source_bits=budget,
                  estimated_effective_bits=prefix[-1], sources=scheduled,
                  profile=str(args.profile), exposure_by_launch=exposure)
    with (args.work / "l1_schedule.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"G14 sparse plan effective bits {prefix[-1]:.0f}; {budget} L1 events per trial", flush=True)


if __name__ == "__main__":
    main()
