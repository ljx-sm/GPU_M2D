"""Replay modeled GPU L1D lifetime and compile fault delivery at load results.

Time is measured in reference-trace ticks. The trace must be complete for the
claimed scope. All address-bearing accesses participate in replay, while only
explicitly supplied allocation ranges contribute to radiation exposure.
"""
import argparse
from bisect import bisect_right
from collections import OrderedDict, defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import struct

# Fixed little-endian ABI shared by the optional NVBit tool.
RECORD = struct.Struct("<QQQIIIIII")
HEADER = struct.Struct("<8s6I")
GUARD = struct.Struct("<QII")
LIVE = struct.Struct("<QQ6I")
LOAD, BYPASS, STORE, ASYNC_READ, LOOKUP_ONLY = 1, 2, 3, 4, 5
MAX_SMID = 256


@dataclass(frozen=True)
class Access:
    tick: int
    address: int
    pc: int
    sm: int
    launch: int
    thread: int
    ordinal: int
    width: int
    kind: int


@dataclass
class Resident:
    sm: int
    launch: int
    base: int
    start: int
    end: int = 0
    reads: list = field(default_factory=list)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_trace(path):
    blob = Path(path).read_bytes()
    require(blob and len(blob) % RECORD.size == 0, "missing or truncated capture")
    return [Access(*row) for row in RECORD.iter_unpack(blob)]


def replay(records, sector_bytes, sets, ways, *, on_close=None):
    """Conservative sector-LRU proxy, reset at each observed kernel boundary."""
    require(sector_bytes >= 16 and sector_bytes & (sector_bytes - 1) == 0,
            "sector bytes must be a power of two and cover the widest load")
    require(sets > 0 and ways > 0, "positive sets and ways required")
    by_sm = defaultdict(list)
    keys = set()
    for access in records:
        key = (access.launch, access.thread, access.ordinal)
        require(key not in keys and 0 <= access.sm < MAX_SMID and access.launch > 0
                and access.width in (1, 2, 4, 8, 16)
                and access.kind in (LOAD, BYPASS, STORE, ASYNC_READ, LOOKUP_ONLY)
                and access.address > 0 and access.address % access.width == 0,
                f"unsupported or duplicate trace record: {access}")
        keys.add(key)
        by_sm[access.sm].append(access)
    periods, launches = [], defaultdict(list)
    emit = periods.append if on_close is None else on_close
    for sm, group in by_sm.items():
        banks = [OrderedDict() for _ in range(sets)]
        current_launch, last_tick, start_tick = None, 0, 0
        for access in group:
            require(access.tick >= last_tick, f"nonmonotonic reference clock on SM {sm}")
            if access.launch != current_launch:
                if current_launch is not None:
                    require(access.launch > current_launch, f"overlapping or reordered kernels on SM {sm}")
                    launches[current_launch].append((start_tick, last_tick + 1))
                    close_cache(banks, emit, last_tick + 1)
                current_launch, start_tick = access.launch, access.tick
            last_tick = access.tick
            # Exposure traces preserve timing for non-allocating loads, but
            # do not assign them cache fills or replacement-state changes.
            if access.kind in (BYPASS, LOOKUP_ONLY):
                continue
            first = access.address // sector_bytes
            final = (access.address + access.width - 1) // sector_bytes
            for sector in range(first, final + 1):
                cache = banks[sector % sets]
                base = sector * sector_bytes
                if access.kind == STORE:
                    if base in cache:
                        close_line(cache.pop(base), emit, access.tick)
                    continue
                if base not in cache:
                    if len(cache) == ways:
                        close_line(cache.popitem(last=False)[1], emit, access.tick)
                    # This read fills the modeled sector and sees the lower-level value.
                    cache[base] = Resident(sm, access.launch, base, access.tick)
                else:
                    cache.move_to_end(base)
                    if on_close is None:
                        cache[base].reads.append(access)
        if current_launch is not None:
            launches[current_launch].append((start_tick, last_tick + 1))
            close_cache(banks, emit, last_tick + 1)
    bounds = sorted((min(t[0] for t in ranges), max(t[1] for t in ranges), launch)
                    for launch, ranges in launches.items())
    require(all(a[1] <= b[0] and a[2] < b[2] for a, b in zip(bounds, bounds[1:])),
            "overlapping or reordered kernels in reference trace")
    return periods, sum(end - start for start, end, _ in bounds)


def close_line(line, emit, tick):
    line.end = tick
    if line.end > line.start:
        emit(line)


def close_cache(banks, emit, tick):
    for cache in banks:
        for line in cache.values():
            close_line(line, emit, tick)
        cache.clear()


def plan(records, ranges, ber, seed, sector_bytes, sets, ways):
    require(0 <= ber <= 1, "BER must be in [0, 1]")
    ranges = sorted(ranges)
    require(ranges and all(0 < a < b for a, b in ranges)
            and all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])),
            "target allocation ranges must be nonempty and disjoint")
    periods, duration = replay(records, sector_bytes, sets, ways)
    async_sectors = {(a.launch, a.sm, a.address // sector_bytes)
                     for a in records if a.kind == ASYNC_READ}
    surface = []
    cumulative = []
    exposure = 0
    for line in periods:
        if (line.launch, line.sm, line.base // sector_bytes) in async_sectors:
            continue
        for lo, hi in ranges:
            lo, hi = max(lo, line.base), min(hi, line.base + sector_bytes)
            if lo < hi:
                exposure += (hi - lo) * 8 * (line.end - line.start)
                surface.append((line, lo, hi))
                cumulative.append(exposure)
    require(duration > 0 and exposure > 0, "reference trace contains no eligible L1 exposure")
    budget = round(ber * exposure / duration)
    rng = random.Random(seed)
    events, used = [], set()
    masks = defaultdict(int)
    for _ in range(budget):
        # L2 source convention: sample uniformly in eligible bit-time and
        # exclude overlapping events on the same bit of the same replica.
        for _attempt in range(10000):
            rank = rng.randrange(exposure)
            index = bisect_right(cumulative, rank)
            line, lo, hi = surface[index]
            tick_delta, bit_index = divmod(rank - (cumulative[index - 1] if index else 0),
                                           (hi - lo) * 8)
            address = lo + bit_index // 8
            bit = bit_index % 8
            key = (line.sm, line.launch, line.base, line.start, address, bit)
            if key not in used:
                used.add(key)
                break
        else:
            raise ValueError("cannot place unique SBU within modeled exposure")
        start = line.start + tick_delta
        consumers = []
        for access in line.reads:
            if access.tick > start and access.address <= address < access.address + access.width:
                key = (access.launch, access.thread, access.ordinal)
                masks[key] ^= 1 << ((address - access.address) * 8 + bit)
                consumers.append(key)
        events.append(dict(sm=line.sm, launch=line.launch, address=address, bit=bit,
                           start=start, end=line.end, consumers=consumers))
    return dict(ber=ber, seed=seed, duration_ticks=duration, exposure_bit_ticks=exposure,
                effective_bits=exposure / duration, planned_events=budget,
                read_visible_events=sum(bool(event["consumers"]) for event in events),
                events=events), masks


def write_delivery(path, records, masks, *, guards=(), sector_bytes=32, sets=1,
                   ways=1, live_event=None):
    # Preserve the capture order in the file. The tool indexes by logical
    # access ID for delivery and independently audits the guarded sets.
    guards = sorted(set(guards))
    if any(masks.values()):
        require(bool(guards), "nonzero masks need guarded cache sets")
        require(live_event is None, "live diagnostics cannot mix with reference masks")
    with Path(path).open("xb") as out:
        out.write(HEADER.pack(b"M2DL1V5\0", sector_bytes, sets, ways, len(guards), len(records),
                              int(live_event is not None)))
        for key in guards:
            out.write(GUARD.pack(*key))
        if live_event is not None:
            out.write(LIVE.pack(*live_event, 0))
        for access in records:
            mask = masks.get((access.launch, access.thread, access.ordinal), 0)
            out.write(RECORD.pack(access.tick, access.address, access.pc, access.sm,
                                  access.launch, access.thread, access.ordinal, access.width, access.kind))
            out.write(mask.to_bytes(16, "little"))


def write_zero_delivery(output, trace):
    size = trace.stat().st_size
    require(size and size % RECORD.size == 0, "missing or truncated capture")
    launches = set()
    with output.open("xb") as dst, trace.open("rb") as src:
        dst.write(HEADER.pack(b"M2DL1V5\0", 32, 1, 1, 0, size // RECORD.size, 0))
        while data := src.read(RECORD.size * 4096):
            packet = bytearray()
            for i, row in enumerate(RECORD.iter_unpack(data)):
                launches.add(row[4])
                offset = i * RECORD.size
                packet.extend(data[offset:offset + RECORD.size])
                packet.extend(b"\0" * 16)
            dst.write(packet)
    return launches


def allocation_ranges(registry, ids):
    with registry.open(newline="") as source:
        rows = list(csv.DictReader(source))
    targets = {}
    for row in rows:
        name = row["allocation_id"]
        if row["active_at_injection"] == "1" and name in ids:
            require(name not in targets and row["device"] == "0"
                    and row["semantic_label"] != "G8_L2_PROBE_OUTPUT",
                    f"ambiguous or out-of-scope allocation: {name}")
            base, size = int(row["gpu_va"], 16), int(row["size_bytes"])
            targets[name] = (base, base + size)
    require(set(ids) == set(targets), "target allocations missing from registry")
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--range", action="append", default=[], metavar="BASE:BYTES")
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--allocation", action="append", default=[])
    parser.add_argument("--dram-ber", type=float, required=True)
    parser.add_argument("--rho", type=float, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sector-bytes", type=int, required=True)
    parser.add_argument("--sets", type=int, required=True)
    parser.add_argument("--ways", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New delivery-plan file")
    args = parser.parse_args()
    require(bool(args.registry) == bool(args.allocation),
            "--registry and at least one --allocation must be provided together")
    targets = allocation_ranges(args.registry, args.allocation) if args.registry else {}
    live_ranges = list(targets.values())
    for item in args.range:
        base, size = (int(x, 0) for x in item.split(":"))
        live_ranges.append((base, base + size))
    records = read_trace(args.trace)
    report, masks = plan(records, live_ranges, args.dram_ber * args.rho, args.seed,
                         args.sector_bytes, args.sets, args.ways)
    guards = {(e["address"] // args.sector_bytes * args.sector_bytes, e["sm"], e["launch"])
              for e in report["events"]}
    report.update(schema="m2d-l1-sector-replay-v5", dram_ber=args.dram_ber, rho=args.rho,
                  geometry=dict(sector_bytes=args.sector_bytes, sets=args.sets, ways=args.ways),
                  guarded_sectors=sorted(guards),
                  target_allocations=targets,
                  trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    report_path = args.output.with_suffix(args.output.suffix + ".json")
    require(not report_path.exists(), f"report already exists: {report_path}")
    write_delivery(args.output, records, masks, guards=guards, sector_bytes=args.sector_bytes,
                   sets=args.sets, ways=args.ways)
    with report_path.open("x") as out:
        json.dump(report, out, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "events"}))


if __name__ == "__main__":
    main()
