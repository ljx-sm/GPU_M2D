"""Prepare a fixture control plan from a completed capture without using CUDA."""
import argparse
from pathlib import Path

from model import BYPASS, LOAD, read_trace, require, write_delivery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zero", action="store_true", help="Emit the zero-mask control")
    args = parser.parse_args()
    accesses = read_trace(args.capture)
    reads = [a for a in accesses if a.kind in (LOAD, BYPASS)]
    require(len(reads) == 3 and [a.kind for a in reads] == [LOAD, LOAD, BYPASS],
            "fixture capture must have two L1 loads and a bypass load")
    require(len({(a.address, a.sm, a.launch, a.thread, a.width) for a in reads}) == 1
            and reads[0].width == 4 and reads[0].tick < reads[1].tick,
            "fixture loads do not share a valid replica and time window")
    hit = reads[1]
    mask = 0 if args.zero else 0x08
    guards = [(hit.address // 32 * 32, hit.sm, hit.launch)] if mask else []
    write_delivery(args.output, accesses, {(hit.launch, hit.thread, hit.ordinal): mask},
                   guards=guards)
    print(f"{args.output} {mask:08x}")


if __name__ == "__main__":
    main()
